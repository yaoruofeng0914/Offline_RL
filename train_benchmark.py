"""Preview by default. Run at most two independent learners on one GPU."""

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from copy import copy
from datetime import datetime, timezone
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SEQUENCE = ("UDT", "RDT", "DT", "DeFog")
ALGORITHMS = SEQUENCE + ("BC", "RBC", "CQL", "RIQL", "UWMSG")
BASELINES = tuple(a for a in ALGORITHMS if a != "UDT")
ENVS = ("halfcheetah-medium-replay-v2", "hopper-medium-replay-v2", "walker2d-medium-replay-v2",
        "kitchen-complete-v0", "kitchen-mixed-v0", "kitchen-partial-v0",
        "door-expert-v0", "hammer-expert-v0", "relocate-expert-v0")
MODES = ("random", "adversarial")
TAGS = ("obs", "act", "rew")
ACCEPTED = "DT_hopper-medium-replay-v2_random_obs_s0_c1000"
STAGES = {1: [(0, 1000)], 2: [(i, 1000 + i) for i in range(1, 5)]}


def seed(value):
    if not value.isascii() or not value.isdecimal() or not 0 <= int(value) < 2**32:
        raise argparse.ArgumentTypeError("Expected an integer seed in [0, 4294967295]")
    return int(value)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print JSONL to stdout only (default)")
    mode.add_argument("--execute", action="store_true", help="Run the explicit stage or seed pairs")
    parser.add_argument("--stage", type=int, choices=(1, 2),
                        help="Formal eight-baseline plan. Stage 1 covers seed 0, stage 2 covers seeds 1-4")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2,
                        help="Two workers total. Serial mode is available for custom diagnostics")
    parser.add_argument("--seed-pair", action="append", nargs=2, type=seed,
                        metavar=("TRAIN", "CORRUPTION"), help="Repeat for each pair. Preview default: 2 13")
    axes = dict(algorithms=ALGORITHMS, envs=ENVS, modes=MODES + ("clean",), tags=TAGS)
    for name, choices in axes.items():
        parser.add_argument("--" + name, action="extend", nargs="+", choices=choices,
                            metavar=name.upper(), help="Choose from " + ", ".join(choices))
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "benchmark")
    parser.add_argument("--training-eval", action="store_true",
                        help="Opt into legacy diagnostic rollouts and score files during training")
    parser.add_argument("--dataset-path", type=Path, help="Optional local dataset root for every algorithm")
    args = parser.parse_args(argv)
    if args.stage:
        if (args.seed_pair or args.training_eval or args.workers != 2
                or any(getattr(args, name) for name in axes)):
            parser.error("--stage fixes the seeds, grid, two workers and checkpoint-only mode")
        args.seed_pair = STAGES[args.stage]
        args.modes = ["clean", *MODES]
    if args.execute and not args.seed_pair:
        parser.error("--execute requires --stage or an explicit --seed-pair TRAIN CORRUPTION")
    args.seed_pair = [tuple(pair) for pair in args.seed_pair or [(2, 13)]]
    # Keep the original grid unless clean training was explicitly requested.
    args.modes = args.modes or MODES
    if "clean" in args.modes:
        args.algorithms = args.algorithms or BASELINES
        if "UDT" in args.algorithms:
            parser.error("Clean training is defined for the eight baselines only")
        if args.modes == ["clean"] and args.tags:
            parser.error("--tags only filters random/adversarial training")
        if len({s for s, _ in args.seed_pair}) != len(args.seed_pair):
            parser.error("Clean training requires one seed pair per training seed")
    for name, default in axes.items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    for name in (*axes, "seed_pair"):
        values = getattr(args, name)
        if len(values) != len(set(values)):
            parser.error(f"Duplicate values in --{name.replace('_', '-')}")
    args.output_root = args.output_root.expanduser().resolve()
    if args.dataset_path is not None:
        args.dataset_path = args.dataset_path.expanduser().resolve()
    return args


def plan(args, batch):
    """Build the same argument vectors for preview and execution, with no shell expansion."""
    conditions = [(mode, tag) for mode in args.modes
                  for tag in (("none",) if mode == "clean" else args.tags)]
    for (train, corruption), algo, env, (mode, tag) in product(
            args.seed_pair, args.algorithms, args.envs, conditions):
        label = "clean" if mode == "clean" else f"{mode}_{tag}"
        job_id = f"{algo}_{env}_{label}_s{train}_c{corruption}"
        if args.stage and job_id == ACCEPTED:
            continue
        directory = batch / job_id
        if mode == "clean":
            # Record the paired seed for provenance. No data perturbation is sampled.
            cmd = [sys.executable, "-B", str(ROOT / "clean_baseline.py"), "--train",
                   "--algorithm", algo, "--env", env, "--seed", str(train),
                   "--corruption_seed", str(corruption), "--logdir", str(directory)]
            if args.training_eval:
                cmd.append("--training-eval")
        else:
            cmd = [sys.executable, "-B", str(ROOT / "algos" / (algo + ".py")),
                   "--env", env, "--seed", str(train), "--corruption_seed", str(corruption),
                   "--corruption_mode", mode, "--corruption_tag", tag, "--corruption_rate", "0.3",
                   "--eval_only", "False", "--eval_attack", str(args.training_eval),
                   "--save_model", "True", "--use_wandb", "0", "--device", "cuda",
                   "--logdir", str(directory)]
            if args.training_eval:
                cmd.extend(["--test_attack_mode", "nsaop"])
            else:
                cmd.extend(["--checkpoint_only", "True"])
        if args.dataset_path is not None:
            cmd.extend(["--dataset_path", str(args.dataset_path)])
        if algo == "UDT":
            cmd.extend(["--use_udt", "True", "--use_gating", "True", "--use_uncertainty_weighting", "True"])
        scores = (20 if algo in SEQUENCE else 10) if args.training_eval else 0
        yield dict(job_id=job_id, algorithm=algo, env=env, corruption_mode=mode, corruption_tag=tag,
                   train_seed=train, corruption_seed=corruption, expected_scores=scores,
                   log=str(directory / "console.log"), argv=cmd)


def check_clean_params(params):
    """Require a complete, component-free training identity before reusing a policy."""
    expected = dict(corruption_mode="none", corruption_tag="none", corruption_rate=0.0,
                    corruption_obs=0.0, corruption_act=0.0, corruption_rew=0.0,
                    corruption_next_obs=0.0, eval_only=False, eval_attack=False, save_model=True)
    if not isinstance(params, dict):
        raise ValueError("Missing clean training configuration")
    for key in ("alg_type", "env", "seed", "corruption_seed", "sample_ratio"):
        if key not in params:
            raise ValueError(f"Missing clean training field: {key}")
    for key, value in expected.items():
        if str(params.get(key)) != str(value):
            raise ValueError(f"Unexpected clean configuration: {key}")


def check_output(job):
    """Locate one verified run. The worker already performs strict loading and score checks."""
    directory = Path(job["log"]).parent / job["algorithm"] / job["env"]
    runs = list(directory.glob("*/params.json"))
    if len(runs) != 1:
        raise ValueError(f"Expected one saved run, found {len(runs)}")
    params = json.loads(runs[0].read_text(encoding="utf-8"))
    if not isinstance(params, dict) or str(params.get("save_model")) != "True":
        raise ValueError("Missing saved training configuration")
    for key in ("alg_type", "env", "seed", "corruption_seed", "corruption_mode", "corruption_tag"):
        field = {"alg_type": "algorithm", "seed": "train_seed"}.get(key, key)
        expected = job[field]
        if key == "corruption_mode" and expected == "clean":
            expected = "none"  # Native loader sentinel for unmodified data.
        if str(params.get(key)) != str(expected):
            raise ValueError(f"Training output mismatch: {key}")
    run = runs[0].parent
    if job["corruption_mode"] == "clean":
        check_clean_params(params)
    if job["expected_scores"] == 0:
        from utils import score_history

        if (str(params.get("checkpoint_only")) != "True" or str(params.get("eval_attack")) != "False"
                or str(params.get("eval_only")) != "False" or str(params.get("debug_eval")) != "False"):
            raise ValueError("Expected checkpoint-only training")
        epochs = score_history.schedule(*(int(params.get(k, 0)) for k in
                                          ("num_epochs", "eval_final", "eval_every")))
        digests = score_history.checkpoint_index(run, epochs)
        for epoch, digest in digests.items():
            with (run / f"policy_{epoch}.pth").open("rb") as stream:
                if digest != score_history.checkpoint_digest(stream):
                    raise ValueError(f"Checkpoint hash mismatch at epoch {epoch}")
    else:
        with (run / "training_scores.csv").open(newline="", encoding="utf-8") as stream:
            epochs = [int(row.get("epoch") or "") for row in csv.DictReader(stream)]
        with (run / "training_scores.jsonl").open(encoding="utf-8") as stream:
            details = sum(1 for line in stream if line.strip())
        if len(epochs) != job["expected_scores"] or details != len(epochs):
            raise ValueError("Incomplete training score files")
    policies = {run / f"policy_{epoch}.pth" for epoch in epochs}
    if (len(policies) != 10 or policies != set(run.glob("policy_*.pth"))
            or not all(p.is_file() and p.stat().st_size for p in policies)):
        raise ValueError("Expected ten nonempty checkpoints matching the recorded epochs")
    return str(run)


def git_head():
    """Record the initial checkout when running from a Git worktree."""
    if not (ROOT / ".git").exists():
        return None
    try:
        return subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def event(stream, status, **fields):
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), status=status, **fields)),
          file=stream, flush=True)


def check_result(job, stage):
    """Retain the existing checkpoint checks and audit every formal training run."""
    run = check_output(job)
    if stage:
        end = 100 if job["algorithm"] in SEQUENCE else 1000
        epochs = range(end - 90, end + 1, 10)
        with (Path(run) / "progress.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len(epochs):
            raise ValueError("Missing training progress")
        for epoch, row in zip(epochs, rows):
            losses = [v for k, v in row.items() if k.startswith("update/") and "loss" in k]
            if (float(row["epoch"]) != epoch or float(row["update/gradient_step"]) != 1000 * epoch
                    or not losses or not all(math.isfinite(float(v)) for v in losses)):
                raise ValueError(f"Bad step count or loss at epoch {epoch}")
    return run


def pending(args, batch):
    """Recheck previous successes only within this stage and output root."""
    jobs = {job["job_id"]: job for job in plan(args, batch)}
    if not args.stage:
        return list(jobs.values())
    folder = args.output_root / f"stage-{args.stage}"
    for prior in sorted(folder.glob("batch.*")):
        expected = {job["job_id"]: job for job in plan(args, prior)}
        saved = {}
        with (prior / "plan.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                job = json.loads(line)
                name = job["job_id"]
                if name in saved or job != expected.get(name):
                    raise ValueError(f"Prior plan conflicts with current stage: {name}")
                saved[name] = job
        with (prior / "progress.jsonl").open(encoding="utf-8") as stream:
            meta = json.loads(stream.readline())
            if (meta["status"] != "batch_started" or meta["stage"] != args.stage
                    or meta["git_head"] != git_head() or meta["total"] != len(saved)):
                raise ValueError(f"Prior batch metadata mismatch: {prior}")
            for line in stream:
                record = json.loads(line)
                if record["status"] != "succeeded":
                    continue
                name = record["job_id"]
                if (name not in jobs or name not in saved or record["exit_code"] != 0
                        or record["run_dir"] != check_result(saved[name], args.stage)):
                    raise ValueError(f"Duplicate or invalid success: {name}")
                del jobs[name]
    return list(jobs.values())


@contextmanager
def exclusive(root):
    """Hold one Linux output-root lock, inherited by workers if the parent dies."""
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another benchmark is using this output root") from None
        yield fd
    finally:
        os.close(fd)


def stop_children(active):
    for child in active:
        if child.poll() is None:
            child.terminate()
    for child in active:
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def schedule(stream, jobs, workers, stage, lock_fd):
    """The parent alone writes progress. Drain active work after any failure."""
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", WANDB_MODE="disabled", LOG_FORMAT="log,csv")
    active = {}
    launched = 0
    failure = 0

    def failed(label, code, reason):
        nonlocal failure
        failure = failure or code
        event(stream, "failed", **label, exit_code=code, reason=reason)
        print(f"FAILED {label['job_id']} exit={code} log={label['log']} ({reason})", file=sys.stderr)

    try:
        while active or (not failure and launched < len(jobs)):
            for child, (job, label) in list(active.items()):
                rc = child.poll()
                if rc is None:
                    continue
                del active[child]
                if rc:
                    failed(label, rc if rc > 0 else 128 - rc, f"worker return code {rc}")
                    continue
                try:
                    run = check_result(job, stage)
                except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
                    failed(label, 1, str(exc))
                else:
                    event(stream, "succeeded", **label, exit_code=0, run_dir=run)
            if not failure and len(active) < workers and launched < len(jobs):
                # Recheck the other worker after a potentially long output audit.
                if any(child.poll() is not None for child in active):
                    continue
                job = jobs[launched]
                launched += 1
                label = dict(index=launched, total=len(jobs), job_id=job["job_id"], log=job["log"])
                print(f"[{launched}/{len(jobs)}] {job['job_id']} -> {job['log']}", flush=True)
                event(stream, "started", **label)
                try:
                    log = Path(job["log"])
                    log.parent.mkdir()
                    with log.open("xb") as output:
                        child = subprocess.Popen(job["argv"], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                                 stdout=output, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
                        active[child] = (job, label)
                except OSError as exc:
                    failed(label, 1, str(exc))
            elif active:
                time.sleep(0.1)
    finally:
        stop_children(active)
    return failure


def execute(batch, jobs, args, lock_fd):
    """Persist the exact pending plan before starting any training process."""
    with (batch / "plan.jsonl").open("x", encoding="utf-8") as stream:
        for job in jobs:
            print(json.dumps(job), file=stream)
    with (batch / "progress.jsonl").open("x", encoding="utf-8") as stream:
        event(stream, "batch_started", total=len(jobs), git_head=git_head(),
              workers=args.workers, stage=args.stage)
        try:
            failure = schedule(stream, jobs, args.workers, args.stage, lock_fd)
        except KeyboardInterrupt:
            event(stream, "interrupted", exit_code=130)
            return 130
        if failure:
            return failure
        event(stream, "batch_completed", total=len(jobs))
    print(f"Completed {len(jobs)}/{len(jobs)} jobs")
    return 0


def dispatch(args, lock_fd=None):
    if args.execute and args.stage == 2:
        first = copy(args)
        first.stage, first.seed_pair = 1, STAGES[1]
        if pending(first, args.output_root / "preview"):
            raise ValueError("Stage 1 is incomplete. Do not run seeds 1-4 before acceptance.")
    jobs = pending(args, args.output_root / "preview")
    scores = sum(job["expected_scores"] for job in jobs)
    print(f"{'EXECUTE' if args.execute else 'PREVIEW'}: {len(jobs)} jobs, "
          f"{10 * len(jobs)} checkpoints, {scores} score rows, {args.workers} workers", file=sys.stderr)
    if not args.execute:
        for job in jobs:
            print(json.dumps(job))
        return 0
    if not jobs:
        print("No pending jobs")
        return 0
    ids = {job["job_id"] for job in jobs}
    if ACCEPTED in ids:
        raise ValueError("BENCH-001 is already accepted. Use --stage 1 to exclude it.")
    root = args.output_root / f"stage-{args.stage}" if args.stage else args.output_root
    root.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="batch.", dir=str(root)))
    print(f"Batch directory: {batch}", flush=True)
    selected = [job for job in plan(args, batch) if job["job_id"] in ids]
    return execute(batch, selected, args, lock_fd)


def main(argv=None):
    args = parse_args(argv)
    try:
        if not args.execute:
            return dispatch(args)
        with exclusive(args.output_root) as lock_fd:
            return dispatch(args, lock_fd)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        print(f"Benchmark stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(main())
