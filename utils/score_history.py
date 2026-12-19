"""Lossless score records. No ranking across epochs, test conditions or targets."""

import csv
import hashlib
import json
from copy import copy
from pathlib import Path

import numpy as np


METRICS = tuple(f"{metric}_{stat}_{kind}" for kind in ("raw", "att")
                for metric in ("reward", "normalized_score") for stat in ("mean", "std"))
CONDITIONS = ("clean", "random", "adversarial", "drift")


def epochs(config):
    """Use the training loop's schedule, not the newest ten files in the folder."""
    params = Path(config.checkpoint_dir).expanduser() / "params.json"
    saved = json.loads(params.read_text(encoding="utf-8")) if params.is_file() else {}
    end, window, step = (int(saved.get(k, getattr(config, k)))
                         for k in ("num_epochs", "eval_final", "eval_every"))
    return schedule(end, window, step)


def schedule(end, window, step):
    if min(end, window, step) <= 0:
        raise ValueError("Invalid checkpoint schedule")
    rounds = [i for i in range(step, end + 1, step) if i > end - window]
    if len(rounds) != 10:
        raise ValueError(f"Expected 10 scheduled checkpoints, got {rounds}")
    return rounds


def capture(config, target, raw, attacked, normalized_raw, normalized_att):
    """Store per-episode data before the ordinary evaluator reduces it to means."""
    sink = getattr(config, "_episode_scores", None)
    if sink is None:
        return
    columns = [np.asarray(x).reshape(-1) for x in (raw, attacked, normalized_raw, normalized_att)]
    count = config.eval_episodes if target is None else config.n_episodes
    if count < 1 or any(len(x) != count for x in columns) or target in sink:
        raise ValueError("Missing or duplicate episode results")
    sink[target] = [
        dict(episode=i, reward_raw=float(r), reward_att=float(a),
             normalized_score_raw=float(nr), normalized_score_att=float(na))
        for i, (r, a, nr, na) in enumerate(zip(*columns), 1)
    ]


def record(directory, name, config, epoch, condition, metrics, *, digest=None, seed=None):
    """Flush each completed condition separately, including both return targets."""
    path = Path(directory) / name
    rows = []
    for target in getattr(config, "target_returns", (None,)):
        prefix = "eval/" if target is None else f"eval/{target}_"
        episodes = config._episode_scores[target]
        row = dict(algorithm=config.alg_type, env=config.env, train_seed=config.seed,
                   corruption_mode=config.corruption_mode, corruption_tag=config.corruption_tag,
                   corruption_seed=config.corruption_seed, epoch=epoch, target_return=target,
                   condition=condition, eval_seed=seed, sha256=digest, episodes=len(episodes))
        row.update({k: float(metrics[prefix + k]) for k in METRICS})
        rows.append((row, json.dumps(dict(row, episode_scores=episodes), allow_nan=False)))
    with path.with_suffix(".jsonl").open("a", encoding="utf-8") as details, \
            path.with_suffix(".csv").open("a", newline="", encoding="utf-8") as summary:
        writer = csv.DictWriter(summary, fieldnames=list(rows[0][0]))
        if summary.tell() == 0:
            writer.writeheader()
        for row, payload in rows:
            details.write(payload + "\n")
            writer.writerow(row)
    return len(rows)


def checkpoint_digest(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _save(directory, epoch, checkpoint):
    import torch  # The standalone CSV merger does not need PyTorch.

    path = Path(directory) / f"policy_{epoch}.pth"
    torch.save(checkpoint(), path)
    with path.open("rb") as stream:
        return dict(epoch=epoch, file=path.name, sha256=checkpoint_digest(stream))


def save_numbered(directory, epoch, checkpoint):
    """Keep the original policy/trainer payload and bind each epoch to its file."""
    row = _save(directory, epoch, checkpoint)
    with (Path(directory) / "checkpoints.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(row), file=stream)


def checkpoint_index(root, rounds):
    """Read a complete checkpoint-only run. A digest is never a score."""
    if any(root.glob("training_scores.*")) or any(root.glob("*score*.txt")):
        raise ValueError("Unexpected training scores in checkpoint-only run")
    rows = (root / "checkpoints.jsonl").read_text(encoding="utf-8").splitlines()
    if len(rows) != len(rounds):
        raise ValueError(f"Expected {len(rounds)} checkpoint records")
    digests = {}
    for epoch, line in zip(rounds, rows):
        row = json.loads(line)
        if (not isinstance(row, dict) or row.get("epoch") != epoch
                or row.get("file") != f"policy_{epoch}.pth"
                or not isinstance(row.get("sha256"), str) or len(row["sha256"]) != 64):
            raise ValueError(f"Invalid checkpoint record at epoch {epoch}")
        digests[epoch] = row["sha256"]
    return digests


def training_eval(config, logger, epoch, evaluate, env, model, attacker=None, *, checkpoint=None):
    """Record the existing periodic evaluation without adding rollouts or reseeding."""
    cfg = copy(config)
    cfg._episode_scores = {}
    metrics = evaluate(cfg, env, model, attacker)
    condition = "clean"
    if cfg.eval_attack and cfg.test_attack_mode == "nsaop":
        condition = "drift"
    elif cfg.eval_attack and attacker is not None:
        condition = cfg.eval_attack_mode
    digest = None
    if cfg.save_model:
        digest = _save(logger.get_dir(), epoch, checkpoint)["sha256"]
    record(logger.get_dir(), "training_scores", cfg, epoch, condition, metrics, digest=digest)
    return metrics


def merge_training(batch, output, expected_runs):
    """Concatenate complete UDT run logs. Do not promote a partial batch to a summary."""
    paths = sorted(Path(batch).glob("UDT/*/*/training_scores.csv"))
    if len(paths) != expected_runs:
        raise ValueError(f"Found {len(paths)} of {expected_runs} training logs")
    combined = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        pairs = {(r["epoch"], r["target_return"]) for r in rows}
        if (len(rows) != 20 or len(pairs) != 20 or len({p[0] for p in pairs}) != 10
                or len({p[1] for p in pairs}) != 2):
            raise ValueError(f"Incomplete or duplicate checkpoint scores in {path}")
        combined.extend(dict(run=path.parent.name, **r) for r in rows)
    output = Path(output)
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    temporary.replace(output)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Merge all UDT training score rows")
    parser.add_argument("batch")
    parser.add_argument("output")
    parser.add_argument("expected_runs", type=int)
    args = parser.parse_args()
    merge_training(args.batch, args.output, args.expected_runs)
