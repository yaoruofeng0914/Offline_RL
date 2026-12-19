"""One bounded Hopper diagnostic. Preview by default, never invoke the benchmark launcher."""

import argparse
import csv
import importlib
import json
import math
import multiprocessing
import os
import re
import tempfile
import time
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import train_benchmark as benchmark


ENV = "hopper-medium-replay-v2"
SUBSET = Path("datasets") / (ENV + "_ratio_0.1.pt")
OUTPUT = benchmark.ROOT / "results" / "train008"
ACTION_REWARD = (("random", "act"), ("adversarial", "act"),
                 ("random", "rew"), ("adversarial", "rew"))
FIELDS = {"obs": "observations", "act": "actions", "rew": "rewards"}


def uses_critic(mode, tag):
    return mode == "adversarial" and tag in ("obs", "act")


def limit_updates(job):
    episodes = "--n_episodes" if job["algorithm"] in benchmark.SEQUENCE else "--eval_episodes"
    job["argv"].extend(["--num_epochs", "10", "--num_updates_on_epoch", "1",
                        "--eval_every", "1", "--eval_final", "10", episodes, "1"])


def jobs(batch, adversarial=False, action_reward=False):
    if adversarial and action_reward:
        raise ValueError("Choose only one diagnostic")
    obs_mode = "adversarial" if adversarial else "random"
    cases = ACTION_REWARD if action_reward else [(obs_mode, "obs")]
    for mode, tag in cases:
        args = benchmark.parse_args(["--training-eval", "--envs", ENV, "--modes", mode, "--tags", tag,
                                     "--seed-pair", "2", "13", "--dataset-path", str(batch / "input")])
        for job in benchmark.plan(args, batch):
            limit_updates(job)
            if (action_reward or adversarial) and job["algorithm"] == "UDT":
                # Use the first learner's data settings in a separate worker.
                label = f"{mode}-{tag}-cache" if action_reward else "IQL-cache"
                yield dict(job, prepare_attack=label, log=str(batch / label / "console.log"))
            yield job


def prepare(root, output):
    source = (root / SUBSET).resolve(strict=True)
    if not source.is_file() or not source.stat().st_size:
        raise ValueError("Missing or empty Hopper subset")
    output.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="smoke-", dir=str(output)))
    link = batch / "input" / SUBSET
    link.parent.mkdir(parents=True)
    link.symlink_to(source)  # Only the data file is shared. All cache writes stay in this batch.
    return batch


def config_for(job, module, *, env=ENV, ratio=0.1):
    import pyrallis

    cfg = pyrallis.parse(config_class=module.TrainConfig, args=job["argv"][3:])
    episodes = cfg.n_episodes if job["algorithm"] in benchmark.SEQUENCE else cfg.eval_episodes
    mode, tag = job["corruption_mode"], job["corruption_tag"]
    magnitudes = {"obs": 0., "act": 0., "rew": 0.}
    magnitudes[tag] = 30. if (mode, tag) == ("random", "rew") else 1.
    if ((cfg.num_epochs, cfg.num_updates_on_epoch, cfg.eval_every, cfg.eval_final, episodes)
            != (10, 1, 1, 10, 1) or cfg.device != "cuda" or cfg.env != env or cfg.sample_ratio != ratio
            or cfg.eval_only or cfg.debug_eval or cfg.use_wandb or not cfg.save_model
            or cfg.use_original or cfg.froce_attack or getattr(cfg, "load_model", "")
            or cfg.corruption_agent != "IQL" or not cfg.eval_attack or cfg.test_attack_mode != "nsaop"
            or mode not in ("random", "adversarial") or tag not in FIELDS
            or any(getattr(cfg, "corruption_" + name) != scale for name, scale in magnitudes.items())
            or (cfg.seed, cfg.corruption_seed, cfg.corruption_mode, cfg.corruption_tag,
                cfg.corruption_rate) != (2, 13, mode, tag, 0.3)):
        raise ValueError("Unexpected smoke configuration")
    return cfg


def check_run(job):
    run = Path(benchmark.check_output(job))
    with (run / "progress.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 10:
        raise ValueError("Expected ten logged updates")
    losses = [k for k in rows[0] if k.startswith("update/") and "loss" in k]
    for i, row in enumerate(rows, 1):
        if float(row["epoch"]) != i or float(row["update/gradient_step"]) != i:
            raise ValueError("Unexpected epoch or gradient step")
        if not losses or not all(math.isfinite(float(row[k])) for k in losses):
            raise ValueError("Missing or non-finite loss")
    log = (run / "log.txt").read_text(encoding="utf-8")
    if f"Verified 10 checkpoints and {job['expected_scores']} training scores" not in log:
        raise ValueError("Missing strict checkpoint verification")
    status, key, count = cache_record(log)
    return dict(algorithm=job["algorithm"], cache=status, key=key, corrupted_rows=count,
                loss_fields=len(losses), updates=10, checkpoints=10, scores=job["expected_scores"])


def cache_record(log):
    matches = re.findall(r"Training corruption cache (created|hit) key=([a-f0-9]{64}) "
                         r"corruption_seed=13 rows=([1-9][0-9]*)\b", log)
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous corruption cache record")
    status, key, count = matches[0]
    return status, key, int(count)


def validate_corruption(clean, attacked, indices, mode, tag):
    """Recompute the mask and value rules independently in raw dataset units."""
    import numpy as np

    field = FIELDS[tag]
    original, result = clean[field], attacked[field]
    rng = np.random.RandomState(13)
    mask = rng.random(len(original)) < 0.3
    if not mask.any() or not np.array_equal(indices, np.flatnonzero(mask)):
        raise ValueError("Unexpected corruption mask")
    if (result.shape != original.shape or result.dtype != original.dtype or not np.isfinite(result).all()
            or not np.array_equal(result[~mask], original[~mask]) or clean.keys() != attacked.keys()
            or any(not np.array_equal(clean[k], attacked[k]) for k in clean if k != field)):
        raise ValueError(f"Unexpected change outside the selected {field}")

    source, actual = original[mask], result[mask]
    if tag == "rew":
        # Random replaces the reward. Negating a zero reward can legitimately leave it unchanged.
        expected = rng.uniform(-30., 30., source.shape) if mode == "random" else -source
        if not np.array_equal(actual, expected.astype(original.dtype)):
            raise ValueError("Unexpected reward corruption")
    else:
        scale = original.std(axis=0, keepdims=True)
        if mode == "random":
            expected = source + rng.uniform(-1., 1., source.shape) * scale
            if not np.array_equal(actual, expected.astype(original.dtype)):
                raise ValueError("Unexpected random perturbation")
        delta = np.abs(actual - source)
        tolerance = 4 * np.finfo(original.dtype).eps * np.maximum(1.0, np.abs(source))
        if not np.all(np.any(delta > 0, axis=1)) or not np.all(delta <= scale + tolerance):
            raise ValueError(f"Missing or out-of-bounds perturbation in {field}")
    changed = (actual != source).reshape(len(indices), -1).any(axis=1)
    return int(changed.sum())


def prepare_attack(cfg):
    """Generate once with the benchmark implementation, before counting learner steps."""
    import copy
    import torch
    from torch.optim.optimizer import register_optimizer_step_pre_hook
    from utils.attack import attack_dataset
    from utils.corruption_cache import array_digest, input_digest
    from utils.dataset_io import load_clean_dataset

    clean = load_clean_dataset(cfg)
    messages = []
    steps = 0

    def check_perturbation(optimizer, args, kwargs):
        nonlocal steps
        param, = [p for group in optimizer.param_groups for p in group["params"]]
        grad = param.grad
        if (grad is None or grad.device.type != cfg.device or not torch.isfinite(grad).all().item()
                or not torch.any(grad != 0).item()):
            raise ValueError("Invalid IQL perturbation gradient")
        steps += 1

    with register_optimizer_step_pre_hook(check_perturbation):
        attacked, indices = attack_dataset(cfg, copy.deepcopy(clean), SimpleNamespace(info=messages.append))
    mode, tag = cfg.corruption_mode, cfg.corruption_tag
    changed = validate_corruption(clean, attacked, indices, mode, tag)
    status, key, count = cache_record("\n".join(messages))
    needs_iql = uses_critic(mode, tag)
    loads = sum(line.startswith("Load model from ") for line in messages)
    if (status != "created" or count != len(indices) or steps != (1000 if needs_iql else 0)
            or loads != int(needs_iql) or f"{mode.capitalize()} attack {FIELDS[tag]}" not in messages):
        raise ValueError("Unexpected corruption generation or critic usage")
    return dict(cache=status, key=key, corrupted_rows=count, changed_rows=changed,
                attack_steps=steps, critic_loads=loads, source=input_digest(clean),
                mask=array_digest([("indices", indices)]))


def exercise(job, module, cfg):
    import torch
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    steps = 0

    def check_gradients(optimizer, args, kwargs):
        nonlocal steps
        grads = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        # CQL also optimizes a scalar entropy coefficient on the CPU.
        if not grads or any(g.ndim and g.device.type != cfg.device for g in grads):
            raise ValueError("Missing gradients or unexpected model device")
        if not all(torch.isfinite(g).all().item() for g in grads):
            raise ValueError("Non-finite gradient")
        if any(g.ndim and g.device.type == cfg.device for g in grads):
            steps += 1

    with closing(module.init_logger(cfg)) as logger, register_optimizer_step_pre_hook(check_gradients):
        module.train(cfg, logger)
    if steps < 10:
        raise ValueError("Insufficient model gradient checks")
    return dict(check_run(job), model_optimizer_steps=steps)


def worker(job, configure=config_for):
    import torch

    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or "RTX 3090" not in torch.cuda.get_device_name(0)
            or torch.tensor([1, 2], device="cuda").sum().item() != 3):
        raise RuntimeError("A single visible RTX 3090 with working CUDA is required")
    os.environ["LOG_FORMAT"] = "log,csv"
    if job["corruption_mode"] == "adversarial":
        os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    path = Path(job["log"])
    path.parent.mkdir()
    with path.open("x", encoding="utf-8") as console, redirect_stdout(console), redirect_stderr(console):
        module = importlib.import_module("algos." + job["algorithm"])
        cfg = configure(job, module)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        report = prepare_attack(cfg) if job.get("prepare_attack") else exercise(job, module, cfg)
        torch.cuda.synchronize()
        report.update(algorithm=job.get("prepare_attack", job["algorithm"]),
                      mode=job["corruption_mode"], tag=job["corruption_tag"],
                      wall_s=round(time.perf_counter() - start, 3),
                      peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                      peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2))
    path.with_name("smoke.json").write_text(json.dumps(report) + "\n", encoding="utf-8")


def check_cache(report, condition, caches, reference):
    """Require a new key per condition and identical ordered inputs and corruption positions."""
    identity = (report.pop("key"), report["corrupted_rows"])
    if condition not in caches:
        if report["cache"] != "created" or any(k == identity[0] for k, _ in caches.values()):
            raise ValueError("Expected a distinct fresh cache for each condition")
        # Only the original random-observation diagnostic generates inside the first learner.
        if condition != ("random", "obs"):
            if not report.get("source") or not report.get("mask"):
                raise ValueError("Missing input or mask digest")
            current = (report.pop("source"), report.pop("mask"))
            if reference is not None and reference != current:
                raise ValueError("Input order or corruption positions differ across conditions")
            reference = current
        caches[condition] = identity
    elif report["cache"] != "hit" or caches[condition] != identity:
        raise ValueError("Expected one shared corruption cache per condition")
    return reference


def run_worker(context, job, configure=config_for):
    label = job.get("prepare_attack", job["algorithm"])
    print("Checking", label, flush=True)
    process = context.Process(target=worker, args=(job, configure))
    process.start()
    try:
        process.join(timeout=300)
        if process.exitcode != 0:
            raise RuntimeError(f"{label} failed or timed out")
    finally:
        if process.is_alive():
            process.kill()
            process.join()
    return json.loads(Path(job["log"]).with_name("smoke.json").read_text(encoding="utf-8"))


def run(batch, adversarial=False, action_reward=False):
    context = multiprocessing.get_context("spawn")
    caches, reference = {}, None
    for job in jobs(batch, adversarial, action_reward):
        condition = (job["corruption_mode"], job["corruption_tag"])
        report = run_worker(context, job)
        reference = check_cache(report, condition, caches, reference)
        print(json.dumps(report), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-gpu", action="store_true")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--action-reward", action="store_true",
                       help="Check four action/reward conditions with nine learners each")
    suite.add_argument("--adversarial", action="store_true",
                       help="Prepare IQL observation corruption once, then check nine learners")
    parser.add_argument("--dataset-path", type=Path, default=Path.home() / "Offline_RL")
    args = parser.parse_args(argv)
    output = OUTPUT.with_name("train009") if args.adversarial else OUTPUT
    if args.action_reward:
        output = OUTPUT.with_name("train010")
    if not args.run_gpu:
        for job in jobs(output / "preview", args.adversarial, args.action_reward):
            if job.get("prepare_attack"):
                steps = 1000 if uses_critic(job["corruption_mode"], job["corruption_tag"]) else 0
                print(job["prepare_attack"], ENV, "perturbation steps:", steps, "no policy updates")
            else:
                print(job["algorithm"], *job["argv"][3:])
        return
    run(prepare(args.dataset_path.expanduser(), output), args.adversarial, args.action_reward)


if __name__ == "__main__":
    main()
