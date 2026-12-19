"""Verify the ten policies against the checkpoint index or diagnostic scores."""

import csv
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import torch

from utils import fixed_eval, score_history


def preflight(config):
    """Catch invalid benchmark schedules before touching the dataset."""
    if config.checkpoint_only:
        if not config.save_model or config.eval_only or config.debug_eval or config.eval_attack:
            raise ValueError("Checkpoint-only training requires saving and disables evaluation")
    if not config.save_model:
        return
    score_history.schedule(config.num_epochs, config.eval_final, config.eval_every)
    if config.checkpoint_only:
        return
    if hasattr(config, "target_returns"):
        targets = config.target_returns
        if len(targets) != 2 or len(set(targets)) != 2 or not all(map(math.isfinite, targets)):
            raise ValueError("Expected two distinct, finite training targets")
    if (config.n_episodes if hasattr(config, "target_returns") else config.eval_episodes) < 1:
        raise ValueError("Expected at least one episode per training score")


def _check_params(root, config, sequence):
    params = json.loads((root / "params.json").read_text(encoding="utf-8"))
    fields = ("alg_type", "env", "seed", "corruption_seed", "corruption_mode", "corruption_tag",
              "eval_attack", "eval_attack_mode", "test_attack_mode", "num_epochs", "eval_final",
              "eval_every", "save_model")
    if config.checkpoint_only:
        fields += ("checkpoint_only",)
    fields += ("target_returns", "n_episodes") if sequence else ("eval_episodes",)
    for name in fields:
        if name not in params or str(params[name]) != str(getattr(config, name)):
            raise ValueError(f"Training params.json mismatch: {name}")


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _check_episodes(row, count, where):
    episodes = row["episode_scores"]
    if len(episodes) != count or [e["episode"] for e in episodes] != list(range(1, count + 1)):
        raise ValueError(f"Missing or duplicate episodes at {where}")
    for metric, kind in product(("reward", "normalized_score"), ("raw", "att")):
        values = [e[f"{metric}_{kind}"] for e in episodes]
        if not all(map(_finite, values)):
            raise ValueError(f"Invalid episode score at {where}")
        for stat, reduce in (("mean", np.mean), ("std", np.std)):
            key = f"{metric}_{stat}_{kind}"
            # Evaluators may have reduced float32 or float64 arrays before JSON conversion.
            if not _finite(row[key]) or not any(
                math.isclose(row[key], reduce(np.asarray(values, dtype=dtype)), rel_tol=1e-6, abs_tol=1e-8)
                for dtype in (np.float64, np.float32)
            ):
                raise ValueError(f"Inconsistent {key} at {where}")


def _check_scores(root, config, rounds, targets, count):
    condition = "clean"
    if config.eval_attack:
        condition = "drift" if config.test_attack_mode == "nsaop" else config.eval_attack_mode
    expected = list(product(rounds, targets))
    with (root / "training_scores.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        headers = reader.fieldnames or []
    lines = (root / "training_scores.jsonl").read_text(encoding="utf-8").splitlines()
    if len(rows) != len(expected) or len(lines) != len(expected):
        raise ValueError(f"Expected {len(expected)} training scores in both CSV and JSONL")
    digests = {}
    for (epoch, target), summary, line in zip(expected, rows, lines):
        where = f"epoch {epoch}, target {target}"
        row = json.loads(line)
        metadata = dict(algorithm=config.alg_type, env=config.env, train_seed=config.seed,
                        corruption_seed=config.corruption_seed, corruption_mode=config.corruption_mode,
                        corruption_tag=config.corruption_tag, epoch=epoch, target_return=target,
                        condition=condition, eval_seed=None, episodes=count)
        fields = set(metadata) | set(score_history.METRICS) | {"sha256"}
        if (len(headers) != len(fields) or set(headers) != fields
                or set(row) != fields | {"episode_scores"}):
            raise ValueError(f"Invalid score fields at {where}")
        for key, value in metadata.items():
            if row[key] != value:
                raise ValueError(f"Unexpected {key} at {where}")
        if summary != {k: "" if row[k] is None else str(row[k]) for k in fields}:
            raise ValueError(f"CSV and JSONL disagree at {where}")
        if digests.setdefault(epoch, row["sha256"]) != row["sha256"]:
            raise ValueError(f"Conflicting checkpoint hashes at {where}")
        _check_episodes(row, count, where)
    return digests


def verify(config, logger, model):
    """Fail the training entry point on incomplete, mismatched or unreadable output."""
    if not config.save_model:
        return
    root = Path(logger.get_dir())
    sequence = hasattr(config, "target_returns")
    _check_params(root, config, sequence)
    rounds = score_history.schedule(config.num_epochs, config.eval_final, config.eval_every)
    targets = config.target_returns if sequence else (None,)
    count = config.n_episodes if sequence else config.eval_episodes
    paths = {i: root / f"policy_{i}.pth" for i in rounds}
    actual = {p for p in root.glob("policy_*.pth") if p.is_file()}
    diff = sorted(p.name for p in actual.symmetric_difference(paths.values()))
    if diff:
        raise ValueError("Missing or unexpected checkpoints: " + ", ".join(diff))
    if config.checkpoint_only:
        digests = score_history.checkpoint_index(root, rounds)
    else:
        digests = _check_scores(root, config, rounds, targets, count)
    # Check the exact trained architecture. Preserve final weights even on a failed load.
    original = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    try:
        for epoch, path in paths.items():
            try:
                digest = fixed_eval.load_weights(config, model, sequence, path)
            except Exception as exc:
                raise ValueError(f"Cannot load {path.name}") from exc
            if digest != digests[epoch]:
                raise ValueError(f"Checkpoint hash mismatch: {path.name}")
            if config.checkpoint_only:
                # No rollout will expose invalid policy parameters during training.
                finite = [torch.isfinite(p.detach()).all() for p in model.parameters()]
                if finite and not torch.stack(finite).all().item():
                    raise ValueError(f"Non-finite policy parameters: {path.name}")
    finally:
        model.load_state_dict(original, strict=True)
    scores = 0 if config.checkpoint_only else len(paths) * len(targets)
    logger.info(f"Verified {len(paths)} checkpoints and {scores} training scores")
