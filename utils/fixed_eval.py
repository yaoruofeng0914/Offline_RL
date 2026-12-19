"""Paired evaluation of one checkpoint or all ten, without best-of selection."""

import json
import math
import tempfile
from contextlib import contextmanager, nullcontext
from copy import copy
from pathlib import Path

import torch

from utils import functions as func, score_history
from utils.logger import asdict, configure, dump_params
from utils.networks import Scalar


def requested(config):
    return (config.eval_all_checkpoints or config.eval_epoch is not None or config.eval_seed is not None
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
        component = config.corruption_tag
        if config.eval_all_checkpoints and config.corruption_mode == component == "none":
            component = getattr(config, "eval_component", None)
        if component not in ("obs", "act", "rew"):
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


def _series_setup(config):
    if not config.eval_only or not config.eval_attack or not config.checkpoint_dir:
        raise ValueError("All four conditions require --eval_only True --eval_attack True --checkpoint_dir DIR")
    if config.eval_epoch is not None or getattr(config, "eval_target_return", None) is not None:
        raise ValueError("Omit --eval_epoch and --eval_target_return when recording all checkpoints")
    if config.test_attack_mode not in ("", "nsaop"):
        raise ValueError("Unknown --test_attack_mode for checkpoint evaluation")
    targets = tuple(getattr(config, "target_returns", (None,)))
    if hasattr(config, "target_returns") and (
        not targets or len(set(targets)) != len(targets) or not all(math.isfinite(t) for t in targets)
    ):
        raise ValueError("Expected distinct, finite target returns")
    epochs = score_history.epochs(config)
    # Prepare the dataset, model and random attacker once through the fixed
    # entry point. Keep the training corruption mode and training seed intact.
    setup = copy(config)
    setup.eval_epoch = epochs[0]
    if hasattr(config, "target_returns"):
        setup.eval_target_return = targets[0]
    setup.test_attack_mode = ""
    setup.eval_attack_mode = "random"
    missing = [f"policy_{i}.pth" for i in epochs
               if not (_checkpoint(setup).parent / f"policy_{i}.pth").is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoints: " + ", ".join(missing))
    _validate(setup)
    # Validate the training identity first. Only the evaluation copy gets a tag.
    if setup.corruption_mode == setup.corruption_tag == "none":
        setup.corruption_tag = setup.eval_component
    setup.eval_attack_eps = 30 if setup.corruption_tag == "rew" else 1
    setup._score_epochs = epochs
    return setup


def run(config, test):
    """Use a fresh output directory. Never enter the legacy logger's cleanup path."""
    if config.eval_all_checkpoints:
        setup = _series_setup(config)
        root = _checkpoint(setup).parent / "checkpoint_scores"
        prefix = "run_"
    else:
        _validate(config)
        setup = config
        root = _checkpoint(config).parent / "fixed_eval"
        prefix = f"epoch_{config.eval_epoch}_"
    root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=prefix, dir=str(root)))
    if config.eval_all_checkpoints:
        setup._score_dir = out
    logger = configure(str(out), format_strings=["stdout", "log"])
    try:
        dump_params(logger, asdict(config))
        result = test(setup, logger)
        # Only a completed, finite evaluation should be picked up by a result collector.
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        tmp = out / "result.json.tmp"
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(out / "result.json")
        logger.info(f"Evaluation saved to {out / 'result.json'}")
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


def load_weights(config, model, sequence, path):
    """Use the same strict policy loader for evaluation and training checks."""
    allowed = _cql_globals() if config.alg_type == "CQL" else nullcontext()
    with path.open("rb") as stream, allowed:
        digest = score_history.checkpoint_digest(stream)
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    model.load_state_dict(state if sequence else state["actor"], strict=True)
    return digest


class _ScaledRewardAttacker:
    """Pointwise attackers use original reward units. DT environments scale rewards."""

    def __init__(self, attacker, scale):
        self.attacker = attacker
        self.scale = scale

    def attack_rew(self, reward):
        return self.attacker.attack_rew(reward / self.scale) * self.scale


def _condition(config, env, model, evaluate_policy, condition, attacker, target, seed,
               env_reward_scale, capture=False):
    cfg = copy(config)
    cfg.seed = seed
    cfg.eval_attack = condition != "clean"
    cfg.test_attack_mode = "nsaop" if condition == "drift" else ""
    if target is not None:
        cfg.target_returns = (target,)
    if capture:
        cfg._episode_scores = {}
    if condition in ("random", "adversarial"):
        if attacker is None:
            raise ValueError("Missing pointwise evaluation attacker")
        cfg.eval_attack_mode = condition
        if cfg.corruption_tag == "rew" and env_reward_scale != 1.0:
            attacker = _ScaledRewardAttacker(attacker, env_reward_scale)
    model.eval()
    func.set_seed(seed, env)
    metrics = evaluate_policy(cfg, env, model, attacker)
    cfg.seed = config.seed
    return cfg, metrics


def _evaluate_series(config, env, model, random_attacker, evaluate_policy, env_reward_scale):
    seed = config.seed if config.eval_seed is None else config.eval_seed
    targets = tuple(getattr(config, "target_returns", (None,)))
    adv = copy(config)
    adv.eval_attack_mode = "adversarial"
    adv.eval_attack_eps = 1
    attackers = {
        "random": random_attacker,
        "adversarial": func.make_eval_attacker(adv, env, random_attacker.rew_min),
    }
    rows, checkpoints = 0, []
    for epoch in config._score_epochs:
        config.eval_epoch = epoch
        digest = load_weights(config, model, hasattr(config, "target_returns"), _checkpoint(config))
        checkpoints.append(dict(epoch=epoch, file=_checkpoint(config).name, sha256=digest))
        for target in targets:
            for name in score_history.CONDITIONS:
                cfg, metrics = _condition(config, env, model, evaluate_policy, name,
                                          attackers.get(name), target, seed, env_reward_scale,
                                          capture=True)
                rows += score_history.record(config._score_dir, "scores", cfg, epoch, name,
                                             metrics, digest=digest, seed=seed)
    expected = len(checkpoints) * len(targets) * len(score_history.CONDITIONS)
    if rows != expected:
        raise ValueError(f"Collected {rows} of {expected} scores")
    return dict(algorithm=config.alg_type, env=config.env, train_seed=config.seed,
                eval_seed=seed, corruption_mode=config.corruption_mode,
                corruption_tag=config.corruption_tag, corruption_seed=config.corruption_seed,
                checkpoints=checkpoints, targets=list(targets), conditions=list(score_history.CONDITIONS),
                rows=rows, random_eps=config.eval_attack_eps, adversarial_eps=adv.eval_attack_eps,
                pointwise_rate=config.eval_corruption_rate,
                drift_eps_coeff=getattr(config, "nsaop_eps_coeff", 1.0))


def evaluate(config, env, model, attacker, evaluate_policy, *, env_reward_scale=1.0):
    """Load once per epoch, then start each condition from the same evaluation seed."""
    if config.eval_all_checkpoints:
        return _evaluate_series(config, env, model, attacker, evaluate_policy, env_reward_scale)
    sequence = hasattr(config, "target_returns")
    target = getattr(config, "eval_target_return", None)
    seed = config.seed if config.eval_seed is None else config.eval_seed
    digest = load_weights(config, model, sequence, _checkpoint(config))
    conditions = {"clean": ("clean", None)}
    if config.eval_attack:
        if config.test_attack_mode == "nsaop":
            conditions["nsaop"] = ("drift", None)
        else:
            conditions["pointwise"] = (config.eval_attack_mode, attacker)

    scores = {}
    for key, (name, active) in conditions.items():
        _, metrics = _condition(config, env, model, evaluate_policy, name, active,
                                target, seed, env_reward_scale)
        prefix = f"eval/{target}_" if sequence else "eval/"
        scores[key] = {k: float(metrics[prefix + k]) for k in score_history.METRICS}

    return {
        "algorithm": config.alg_type, "env": config.env, "epoch": config.eval_epoch,
        "checkpoint": _checkpoint(config).name, "sha256": digest,
        "train_seed": config.seed, "eval_seed": seed, "target_return": target,
        "episodes": config.n_episodes if sequence else config.eval_episodes,
        "corruption_mode": config.corruption_mode, "corruption_tag": config.corruption_tag,
        "corruption_seed": config.corruption_seed, "scores": scores,
    }
