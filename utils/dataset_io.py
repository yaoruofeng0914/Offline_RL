"""One clean input order for training, evaluation and reference statistics."""

import codecs
import os
from contextlib import closing

import gym
import numpy as np
import torch


def resolve_dataset_path(config, env_name=None):
    """Use the saved subset below 100% and the original row order at 100%."""
    name = config.env if env_name is None else env_name
    if config.dataset_path is None:
        if config.sample_ratio < 1.0:
            raise ValueError("A dataset root is required for a sampled dataset")
        return None  # Preserve D4RL's explicit default for full datasets.
    root = os.path.expanduser(config.dataset_path)
    if config.sample_ratio < 1.0:
        return os.path.join(root, "datasets", f"{name}_ratio_{config.sample_ratio}.pt")
    return os.path.join(root, "original", f"{name}.hdf5")


def _load_subset(path):
    # ratio_dataset.py saves NumPy arrays. Scope the numeric array constructors
    # to this read, preserving any allowlist the caller already had.
    core = getattr(np, "_core", None) or np.core
    reconstruct = core.multiarray._reconstruct
    # Protocol 2 represents array bytes via _codecs.encode on Python 3.
    allowed = [reconstruct, np.ndarray, np.dtype, codecs.encode]
    allowed.extend(type(np.dtype(t)) for t in (
        np.float16, np.float32, np.float64, np.bool_, np.uint8, np.int32, np.int64
    ))
    # NumPy 2 renamed the pickle module. PyTorch 2.6 supports explicit aliases.
    if tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 6):
        other = "numpy.core" if reconstruct.__module__.startswith("numpy._core") else "numpy._core"
        allowed.append((reconstruct, other + ".multiarray._reconstruct"))

    previous = list(torch.serialization.get_safe_globals())
    extra = [item for item in allowed if item not in previous]
    scope = getattr(torch.serialization, "safe_globals", None)
    if scope is not None:
        with scope(extra):
            return torch.load(path, weights_only=True)

    # PyTorch 2.4 exposes the list API without a context manager.
    torch.serialization.add_safe_globals(extra)
    try:
        return torch.load(path, weights_only=True)
    finally:
        torch.serialization.clear_safe_globals()
        torch.serialization.add_safe_globals(previous)


def load_clean_dataset(config, *, env=None, env_name=None):
    """Read fresh arrays each time, since training corruption modifies them in place."""
    name = config.env if env_name is None else env_name
    path = resolve_dataset_path(config, name)
    if config.sample_ratio < 1.0:
        return _load_subset(path)
    if env is not None:
        return env.get_dataset(h5path=path)
    with closing(gym.make(name)) as source:
        return source.get_dataset(h5path=path)
