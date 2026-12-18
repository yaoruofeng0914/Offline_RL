"""Opt-in paired evaluation of a single numbered checkpoint, without best-of selection."""

import hashlib
import json
import math
import tempfile
from contextlib import contextmanager, nullcontext
from copy import copy
from pathlib import Path

import torch

from utils import functions as func
from utils.logger import asdict, configure, dump_params
from utils.networks import Scalar


def requested(config):
    return (config.eval_epoch is not None or config.eval_seed is not None
            or getattr(config, "eval_target_return", None) is not None)


def _checkpoint(config):
    return Path(config.checkpoint_dir).expanduser() / f"policy_{config.eval_epoch}.pth"


def _validate(config):
    if not config.eval_only or config.eval_epoch is None or config.eval_epoch < 1:
        raise ValueError("Fixed evaluation requires --eval_only True and a positive --eval_epoch")
    if not config.checkpoint_dir:
        raise ValueError("Provide the training run's --checkpoint_dir")
    if config.eval_seed is not None and not 0 <= config.eval_seed < 2**32:
        raise ValueError("--eval_seed must be in [0, 2**32)")
    if hasattr(config, "target_returns"):
        if config.eval_target_return is None or not math.isfinite(config.eval_target_return):
            raise ValueError("Provide a single finite --eval_target_return before evaluation")
    if config.eval_attack:
        if config.test_attack_mode not in ("", "nsaop"):
            raise ValueError("Use nsaop for drift or leave --test_attack_mode empty for pointwise")
        if not config.test_attack_mode and config.eval_attack_mode not in ("random", "adversarial"):
            raise ValueError("Pointwise evaluation requires random or adversarial corruption")
        if config.corruption_tag not in ("obs", "act", "rew"):
            raise ValueError("Choose obs, act or rew for --corruption_tag")
    path = _checkpoint(config)
    if not path.is_file():
        raise FileNotFoundError(path)

    # Training logs store values as strings. Reject mismatched runs before
    # preparing the dataset, especially for shape-compatible UDT variants.
    params = path.parent / "params.json"
    if params.is_file():
        saved = json.loads(params.read_text(encoding="utf-8"))
        fields = ("alg_type", "env", "seed", "corruption_mode", "corruption_tag",
                  "corruption_seed", "corruption_rate", "sample_ratio", "normalize",
                  "normalize_reward", "reward_scale", "use_udt", "use_gating",
                  "use_uncertainty_weighting")
        mismatch = [k for k in fields if k in saved and str(saved[k]) != str(getattr(config, k, None))]
        if mismatch:
            raise ValueError("Training params.json mismatch: " + ", ".join(mismatch))


def run(config, test):
    """Use a fresh output directory. Never enter the legacy logger's cleanup path."""
    _validate(config)
    root = _checkpoint(config).parent / "fixed_eval"
    root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"epoch_{config.eval_epoch}_", dir=str(root)))
    logger = configure(str(out), format_strings=["stdout", "log"])
    try:
        dump_params(logger, asdict(config))
        result = test(config, logger)
        # Only a completed, finite pair should be picked up by a result collector.
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        tmp = out / "result.json.tmp"
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(out / "result.json")
        logger.info(f"Fixed evaluation saved to {out / 'result.json'}")
        return result
    finally:
        logger.close()


@contextmanager
def _cql_globals():
    # The CQL trainer serializes two Scalar modules alongside its actor.
    serialization = torch.serialization
    previous = list(serialization.get_safe_globals())
    extra = [cls for cls in (Scalar, set) if cls not in previous]
    scope = getattr(serialization, "safe_globals", None)
    if scope is not None:
        with scope(extra):
            yield
        return
    # PyTorch 2.4 provides the list API but not the scoped context manager.
    try:
        serialization.add_safe_globals(extra)
        yield
    finally:
        serialization.clear_safe_globals()
        serialization.add_safe_globals(previous)


def _load_weights(config, model, sequence):
    allowed = _cql_globals() if config.alg_type == "CQL" else nullcontext()
    digest = hashlib.sha256()
    with _checkpoint(config).open("rb") as stream, allowed:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    model.load_state_dict(state if sequence else state["actor"], strict=True)
    return digest.hexdigest()


class _ScaledRewardAttacker:
    """Pointwise attackers use original reward units. DT environments scale rewards."""

    def __init__(self, attacker, scale):
        self.attacker = attacker
        self.scale = scale

    def attack_rew(self, reward):
        return self.attacker.attack_rew(reward / self.scale) * self.scale


def evaluate(config, env, model, attacker, evaluate_policy, *, env_reward_scale=1.0):
    """Load once, then start each condition from the same evaluation seed."""
    sequence = hasattr(config, "target_returns")
    target = getattr(config, "eval_target_return", None)
    seed = config.seed if config.eval_seed is None else config.eval_seed
    digest = _load_weights(config, model, sequence)
    conditions = ["clean"]
    if config.eval_attack:
        if config.test_attack_mode == "nsaop":
            conditions.append("nsaop")
        else:
            if attacker is None:
                raise ValueError("Missing pointwise evaluation attacker")
            if config.corruption_tag == "rew" and env_reward_scale != 1.0:
                attacker = _ScaledRewardAttacker(attacker, env_reward_scale)
            conditions.append("pointwise")

    scores = {}
    for condition in conditions:
        cfg = copy(config)
        cfg.seed = seed
        cfg.eval_attack = condition != "clean"
        cfg.test_attack_mode = "nsaop" if condition == "nsaop" else ""
        if sequence:
            cfg.target_returns = (target,)
        model.eval()
        func.set_seed(seed, env)
        metrics = evaluate_policy(cfg, env, model, attacker if condition == "pointwise" else None)
        prefix = f"eval/{target}_" if sequence else "eval/"
        scores[condition] = {
            key: float(metrics[prefix + key])
            for key in ("reward_mean_raw", "reward_std_raw", "normalized_score_mean_raw",
                        "normalized_score_std_raw", "reward_mean_att", "reward_std_att",
                        "normalized_score_mean_att", "normalized_score_std_att")
        }

    return {
        "algorithm": config.alg_type, "env": config.env, "epoch": config.eval_epoch,
        "checkpoint": _checkpoint(config).name, "sha256": digest,
        "train_seed": config.seed, "eval_seed": seed, "target_return": target,
        "episodes": config.n_episodes if sequence else config.eval_episodes,
        "corruption_mode": config.corruption_mode, "corruption_tag": config.corruption_tag,
        "corruption_seed": config.corruption_seed, "scores": scores,
    }
