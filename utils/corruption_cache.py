"""Local versioned training corruption cache. No pickle or legacy path fallback."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np


# Bump when the generator or its interpretation of an input changes.
VERSION = 2
INPUTS = ("observations", "actions", "rewards", "terminals", "timeouts", "next_observations")


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def array_digest(arrays):
    """Include names, shapes, dtypes and row order, independent of memory layout."""
    digest = hashlib.sha256()
    for name, array in arrays:
        data = np.ascontiguousarray(array)
        if data.dtype.kind not in "biuf":
            raise ValueError(f"Expected a numeric array for {name}")
        digest.update(_json([name, data.dtype.str, data.shape]).encode())
        if data.size:
            digest.update(memoryview(data).cast("B"))
    return digest.hexdigest()


def input_digest(dataset):
    return array_digest((key, dataset[key]) for key in INPUTS if key in dataset)


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class CorruptionCache:
    """One shared entry per exact corruption input, independent of the learner."""

    def __init__(self, root, spec):
        self.metadata = _json(dict(spec, version=VERSION))
        self.key = hashlib.sha256(self.metadata.encode()).hexdigest()
        self.directory = Path(root).expanduser() / "log_attack_data" / f"v{VERSION}" / spec["env"]
        filename = f"{spec['mode']}_{spec['component']}_seed{spec['corruption_seed']}_{self.key}.npz"
        self.path = self.directory / filename

    @staticmethod
    def _check(values, indices, field):
        if values.dtype != field.dtype or values.shape != (len(indices),) + field.shape[1:]:
            raise ValueError("wrong value shape or dtype")
        if not np.isfinite(values).all():
            raise ValueError("non-finite corruption values")

    def _read(self, indices, field):
        # Compare with the mask recomputed for the requested seed. The clean
        # complement is derived directly from that mask, never from disk.
        try:
            with np.load(self.path, allow_pickle=False) as entry:
                if entry["metadata"].item() != self.metadata:
                    raise ValueError("metadata mismatch")
                stored = entry["indices"]
                if stored.dtype != indices.dtype or not np.array_equal(stored, indices):
                    raise ValueError("unexpected corruption indices")
                values = entry["values"]
                self._check(values, indices, field)
                if entry["digest"].item() != array_digest([("values", values)]):
                    raise ValueError("corruption values checksum mismatch")
                return values
        except (ValueError, KeyError, TypeError, EOFError, OSError, BadZipFile) as exc:
            raise ValueError(
                f"Invalid corruption cache {self.path.name}: {exc}. "
                "Inspect the entry before rebuilding it with --froce_attack 1."
            ) from exc

    def _publish(self, indices, values):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as stream:
                temporary = Path(stream.name)
                np.savez(stream, metadata=self.metadata, indices=indices, values=values,
                         digest=array_digest([("values", values)]))
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def get(self, indices, field, generate, *, force=False):
        """Return values and cache status. Serialize writers per key on Linux."""
        if not force and self.path.is_file():
            return self._read(indices, field), "hit"

        import fcntl

        self.directory.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not force and self.path.is_file():
                return self._read(indices, field), "hit"
            # Persist exactly the dtype visible after assignment into the data.
            values = np.asarray(generate(), dtype=field.dtype)
            self._check(values, indices, field)
            self._publish(indices, values)
            return values, "forced" if force else "created"
