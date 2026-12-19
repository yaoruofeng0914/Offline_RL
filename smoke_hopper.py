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

import train_benchmark as benchmark


ENV = "hopper-medium-replay-v2"
SUBSET = Path("datasets") / (ENV + "_ratio_0.1.pt")
OUTPUT = benchmark.ROOT / "results" / "train008"


def jobs(batch):
    args = benchmark.parse_args(["--envs", ENV, "--modes", "random", "--tags", "obs",
                                 "--seed-pair", "2", "13", "--dataset-path", str(batch / "input")])
    for job in benchmark.plan(args, batch):
        episodes = "--n_episodes" if job["algorithm"] in benchmark.SEQUENCE else "--eval_episodes"
        job["argv"].extend(["--num_epochs", "10", "--num_updates_on_epoch", "1",
                            "--eval_every", "1", "--eval_final", "10", episodes, "1"])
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


def config_for(job, module):
    import pyrallis

    cfg = pyrallis.parse(config_class=module.TrainConfig, args=job["argv"][3:])
    episodes = cfg.n_episodes if job["algorithm"] in benchmark.SEQUENCE else cfg.eval_episodes
    if ((cfg.num_epochs, cfg.num_updates_on_epoch, cfg.eval_every, cfg.eval_final, episodes)
            != (10, 1, 1, 10, 1) or cfg.device != "cuda" or cfg.env != ENV or cfg.sample_ratio != 0.1
            or cfg.eval_only or cfg.debug_eval or cfg.use_wandb or not cfg.save_model
            or cfg.use_original or cfg.froce_attack or getattr(cfg, "load_model", "")
            or (cfg.seed, cfg.corruption_seed, cfg.corruption_mode, cfg.corruption_tag,
                cfg.corruption_rate) != (2, 13, "random", "obs", 0.3)):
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
    matches = re.findall(r"Training corruption cache (created|hit) key=([a-f0-9]{64}) "
                         r"corruption_seed=13 rows=([1-9][0-9]*)\b", log)
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous corruption cache record")
    status, key, count = matches[0]
    return dict(algorithm=job["algorithm"], cache=status, key=key, corrupted_rows=int(count),
                loss_fields=len(losses), updates=10, checkpoints=10, scores=job["expected_scores"])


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


def worker(job):
    import torch

    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or "RTX 3090" not in torch.cuda.get_device_name(0)
            or torch.tensor([1, 2], device="cuda").sum().item() != 3):
        raise RuntimeError("A single visible RTX 3090 with working CUDA is required")
    os.environ["LOG_FORMAT"] = "log,csv"
    path = Path(job["log"])
    path.parent.mkdir()
    with path.open("x", encoding="utf-8") as console, redirect_stdout(console), redirect_stderr(console):
        module = importlib.import_module("algos." + job["algorithm"])
        cfg = config_for(job, module)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        report = exercise(job, module, cfg)
        torch.cuda.synchronize()
        report.update(wall_s=round(time.perf_counter() - start, 3),
                      peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                      peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2))
    path.with_name("smoke.json").write_text(json.dumps(report) + "\n", encoding="utf-8")


def run(batch):
    context = multiprocessing.get_context("spawn")
    cache = None
    for job in jobs(batch):
        print("Checking", job["algorithm"], flush=True)
        process = context.Process(target=worker, args=(job,))
        process.start()
        try:
            process.join(timeout=300)
            if process.exitcode != 0:
                raise RuntimeError(f"{job['algorithm']} failed or timed out")
        finally:
            if process.is_alive():
                process.kill()
                process.join()
        report = json.loads(Path(job["log"]).with_name("smoke.json").read_text(encoding="utf-8"))
        identity = (report.pop("key"), report["corrupted_rows"])
        if (report["cache"] != ("created" if cache is None else "hit")
                or (cache is not None and identity != cache)):
            raise ValueError("Expected one shared corruption cache")
        cache = identity
        print(json.dumps(report), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--dataset-path", type=Path, default=Path.home() / "Offline_RL")
    args = parser.parse_args(argv)
    if not args.run_gpu:
        for job in jobs(OUTPUT / "preview"):
            print(job["algorithm"], *job["argv"][3:])
        return
    run(prepare(args.dataset_path.expanduser(), OUTPUT))


if __name__ == "__main__":
    main()
