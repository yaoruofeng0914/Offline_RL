"""BENCH-002. Compare a fixed DT workload at three process counts on one RTX 3090."""

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import subprocess
import time
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from statistics import mean, median

import smoke_hopper as hopper
import train_benchmark as benchmark


SEEDS = (41, 42, 43, 44)
ORDERS = ((1, 2, 4), (2, 4, 1), (4, 1, 2))
UPDATES = 500
OUTPUT = benchmark.ROOT / "results" / "BENCH-002"


def jobs(batch, label, warmup=False):
    args = ["--dry-run", "--algorithms", "DT", "--envs", hopper.ENV, "--modes", "random",
            "--tags", "obs", "--dataset-path", str(batch / "input")]
    for seed in (40,) if warmup else SEEDS:
        args.extend(["--seed-pair", str(seed), "13"])
    plan = list(benchmark.plan(benchmark.parse_args(args), batch / label))
    for job in plan:
        job["per_epoch"] = 5 if warmup else UPDATES
        job["argv"].extend(["--num_epochs", "10", "--num_updates_on_epoch", str(job["per_epoch"]),
                            "--eval_final", "10", "--eval_every", "1"])
    return plan


def config_for(job):
    import pyrallis
    from algos import DT
    from utils import training_integrity

    cfg = pyrallis.parse(DT.TrainConfig, args=job["argv"][3:])
    training_integrity.preflight(cfg)
    if (cfg.device != "cuda" or cfg.env != hopper.ENV or cfg.sample_ratio != .1
            or (cfg.seed, cfg.corruption_seed) != (job["train_seed"], 13)
            or cfg.seed not in (40,) + SEEDS or cfg.use_wandb or not cfg.checkpoint_only
            or cfg.test_attack_mode or job["expected_scores"] != 0
            or (cfg.corruption_mode, cfg.corruption_tag, cfg.corruption_rate,
                cfg.corruption_obs, cfg.corruption_act, cfg.corruption_rew) != ("random", "obs", .3, 1, 0, 0)
            or (cfg.num_epochs, cfg.eval_final, cfg.eval_every) != (10, 10, 1)
            or cfg.num_updates_on_epoch != (5 if cfg.seed == 40 else UPDATES)
            or cfg.update_steps != 10 * job["per_epoch"]):
        raise ValueError("Unexpected BENCH-002 configuration")
    return cfg


def measure(cfg, synchronize):
    """Mark completed checkpoint writes. Epoch 1 absorbs process-local warmup."""
    from algos import DT

    times = []
    with closing(DT.init_logger(cfg)) as logger:
        dump = logger.dump

        def timed_dump(epoch):
            dump(epoch)
            synchronize()
            times.append(time.monotonic())

        logger.dump = timed_dump
        DT.train(cfg, logger)
    if len(times) != 10 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Missing checkpoint timestamps")
    return times


def worker(job):
    log = Path(job["log"])
    log.parent.mkdir(parents=True, exist_ok=False)
    with log.open("x") as out, redirect_stdout(out), redirect_stderr(out):
        import torch

        if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
                or "RTX 3090" not in torch.cuda.get_device_name(0)):
            raise RuntimeError("Expected a single RTX 3090")
        cfg = config_for(job)
        times = measure(cfg, torch.cuda.synchronize)
        data = dict(times=times, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
        if not data["peak_allocated_mib"]:
            raise ValueError("No CUDA allocations")
        (log.parent / "timing.json").write_text(json.dumps(data, allow_nan=False))


def verify(job, reference):
    root = Path(benchmark.check_output(job))
    with (root / "progress.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 10:
        raise ValueError("Missing progress rows")
    for i, row in enumerate(rows, 1):
        if (float(row["epoch"]) != i or float(row["update/gradient_step"]) != i * job["per_epoch"]
                or not math.isfinite(float(row["update/loss_action"]))):
            raise ValueError("Incorrect training progress or non-finite loss")
    log = (root / "log.txt").read_text()
    status, key, size = hopper.cache_record(log)
    if (status != ("created" if reference is None else "hit")
            or (reference is not None and (key, size) != reference)
            or "Verified 10 checkpoints and 0 training scores" not in log):
        raise ValueError("Cache or checkpoint verification failed")
    return (key, size), json.loads(Path(job["log"]).with_name("timing.json").read_text())


def smi(query):
    return subprocess.check_output(["nvidia-smi", "--query-" + query, "--format=csv,noheader,nounits"],
                                   text=True, timeout=8).strip()


def sample():
    rows = smi("gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu").splitlines()
    if len(rows) != 1 or "RTX 3090" not in rows[0]:
        raise RuntimeError("Require one physical RTX 3090")
    _, gpu, mem, total, temp = rows[0].split(",")
    return dict(t=time.monotonic(), gpu_pct=int(gpu), used_mib=int(mem),
                total_mib=int(total), temp_c=int(temp))


def cpu_ticks():
    # Linux aggregate, including all processes. Exclude guest ticks already counted in user/nice.
    ticks = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    return sum(ticks), ticks[3] + ticks[4]


def check_exclusive(children):
    allowed = {child.pid for child in children}
    active = {int(pid) for pid in smi("compute-apps=pid").splitlines()}
    if active - allowed:
        raise RuntimeError("GPU is already in use by another compute process")
    return len(active)


def wave(group, samples):
    children = []
    context = mp.get_context("spawn")
    start = time.monotonic()
    try:
        for job in group:
            child = context.Process(target=worker, args=(job,))
            child.start()
            children.append(child)
        due = start
        while True:
            codes = [p.exitcode for p in children]
            if any(code not in (0, None) for code in codes):
                raise RuntimeError(f"Worker failure {codes}, inspect local console logs")
            if None not in codes:
                return
            now = time.monotonic()
            if now - start > 1200:
                raise TimeoutError("Worker wave exceeded 20 minutes")
            if now >= due:
                samples.append(dict(sample(), active_workers=check_exclusive(children)))
                due = now + 1.
            time.sleep(.05)
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
        for child in children:
            child.join(5)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()


def trial(batch, repeat, width, reference):
    label = f"round-{repeat}-width-{width}"
    plan = jobs(batch, label)
    check_exclusive([])
    folder = batch / label
    folder.mkdir()
    samples, timings, windows = [], [], []
    before, idle_before = cpu_ticks()
    start = time.monotonic()
    for i in range(0, len(plan), width):
        group = plan[i:i + width]
        first_sample = len(samples)
        wave(group, samples)
        spans = []
        for job in group:
            _, timing = verify(job, reference)
            timings.append(timing)
            spans.append(timing["times"])
        left, right = max(s[0] for s in spans), min(s[-1] for s in spans)
        if not any(left <= s["t"] <= right and s["active_workers"] == width
                   for s in samples[first_sample:]):
            raise ValueError("No common training interval at requested concurrency")
        windows.append((min(s[0] for s in spans), max(s[-1] for s in spans)))
    elapsed = time.monotonic() - start
    after, idle_after = cpu_ticks()
    active = [s for s in samples if any(a <= s["t"] <= b for a, b in windows)]
    if not active or after <= before:
        raise RuntimeError("Insufficient resource samples")
    (folder / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
    steady = sum(b - a for a, b in windows)
    return dict(repeat=repeat, width=width, wall_s=elapsed, updates_s=4 * 10 * UPDATES / elapsed,
                steady_s=steady, steady_updates_s=4 * 9 * UPDATES / steady,
                cpu_pct=100 * (1 - (idle_after - idle_before) / (after - before)),
                gpu_pct=mean(s["gpu_pct"] for s in samples),
                steady_gpu_pct=mean(s["gpu_pct"] for s in active),
                board_peak_mib=max(s["used_mib"] for s in samples),
                worker_peak_mib=max(t["peak_allocated_mib"] for t in timings),
                temp_max_c=max(s["temp_c"] for s in samples), samples=len(samples))


def summary(rows):
    if [(r["repeat"], r["width"]) for r in rows] != [
            (i, w) for i, order in enumerate(ORDERS, 1) for w in order]:
        raise ValueError("Incomplete or out-of-order benchmark")
    result = []
    for width in (1, 2, 4):
        group = [r for r in rows if r["width"] == width]
        wall = [r["wall_s"] for r in group]
        values = {k: median(r[k] for r in group) for k in (
            "wall_s", "updates_s", "steady_updates_s", "cpu_pct", "gpu_pct", "steady_gpu_pct")}
        values.update({k: max(r[k] for r in group) for k in ("board_peak_mib", "worker_peak_mib", "temp_max_c")})
        result.append(dict(width=width, wall_trials_s=wall, **values))
    for item in result:
        item["speedup"] = result[0]["wall_s"] / item["wall_s"]
        item["steady_speedup"] = item["steady_updates_s"] / result[0]["steady_updates_s"]
    return result


def run(source):
    from utils.corruption_cache import file_digest

    if not source.is_file() or source.name != hopper.SUBSET.name or not source.stat().st_size:
        raise ValueError("Pass the existing Hopper 10% subset file")
    if OUTPUT.parent.is_symlink() or OUTPUT.is_symlink():
        raise ValueError("Use a dedicated local results directory")
    check_exclusive([])
    print("Before warmup", sample(), flush=True)
    before = file_digest(source)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    link = OUTPUT / "input" / hopper.SUBSET
    link.parent.mkdir(parents=True)
    link.symlink_to(source.resolve(strict=True))
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", WANDB_MODE="disabled", LOG_FORMAT="log,csv")
    warm = jobs(OUTPUT, "warmup", True)
    wave(warm, [])
    reference, _ = verify(warm[0], None)
    rows = []
    with (OUTPUT / "trials.jsonl").open("x") as progress:
        for repeat, order in enumerate(ORDERS, 1):
            for width in order:
                print(f"Round {repeat}, width {width}", flush=True)
                row = trial(OUTPUT, repeat, width, reference)
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=progress, flush=True)
                print(row, flush=True)
    if file_digest(source) != before:
        raise ValueError("Input file changed")
    report = summary(rows)
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-gpu", type=Path, metavar="HOPPER_SUBSET")
    args = parser.parse_args(argv)
    if args.run_gpu is not None:
        run(args.run_gpu)
        return
    print("Preview only. One warmup of 50 updates, then 36 timed jobs of 5000 updates.")
    for i, order in enumerate(ORDERS, 1):
        for width in order:
            plan = jobs(OUTPUT, f"round-{i}-width-{width}")
            print(i, width, *(job["job_id"] for job in plan))


if __name__ == "__main__":
    main()
