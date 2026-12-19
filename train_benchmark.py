"""Plan Offline_RL training jobs. Only --execute with explicit seed pairs starts workers."""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SEQUENCE = ("UDT", "RDT", "DT", "DeFog")
ALGORITHMS = SEQUENCE + ("BC", "RBC", "CQL", "RIQL", "UWMSG")
ENVS = ("halfcheetah-medium-replay-v2", "hopper-medium-replay-v2", "walker2d-medium-replay-v2",
        "kitchen-complete-v0", "kitchen-mixed-v0", "kitchen-partial-v0",
        "door-expert-v0", "hammer-expert-v0", "relocate-expert-v0")
MODES = ("random", "adversarial")
TAGS = ("obs", "act", "rew")


def seed(value):
    if not value.isascii() or not value.isdecimal() or not 0 <= int(value) < 2**32:
        raise argparse.ArgumentTypeError("Expected an integer seed in [0, 4294967295]")
    return int(value)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print JSONL to stdout only (default)")
    mode.add_argument("--execute", action="store_true", help="Run jobs serially, stop on first failure")
    parser.add_argument("--seed-pair", action="append", nargs=2, type=seed,
                        metavar=("TRAIN", "CORRUPTION"), help="Repeat for each pair. Preview default: 2 13")
    axes = dict(algorithms=ALGORITHMS, envs=ENVS, modes=MODES, tags=TAGS)
    for name, choices in axes.items():
        parser.add_argument("--" + name, action="extend", nargs="+", choices=choices,
                            metavar=name.upper(), help="Choose from " + ", ".join(choices))
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "benchmark")
    parser.add_argument("--dataset-path", type=Path, help="Optional local dataset root for every algorithm")
    args = parser.parse_args(argv)
    if args.execute and not args.seed_pair:
        parser.error("--execute requires at least one explicit --seed-pair TRAIN CORRUPTION")
    args.seed_pair = [tuple(pair) for pair in args.seed_pair or [(2, 13)]]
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
    for (train, corruption), algo, env, mode, tag in product(
            args.seed_pair, args.algorithms, args.envs, args.modes, args.tags):
        job_id = f"{algo}_{env}_{mode}_{tag}_s{train}_c{corruption}"
        directory = batch / job_id
        cmd = [sys.executable, "-B", str(ROOT / "algos" / (algo + ".py")),
               "--env", env, "--seed", str(train), "--corruption_seed", str(corruption),
               "--corruption_mode", mode, "--corruption_tag", tag, "--corruption_rate", "0.3",
               "--eval_only", "False", "--eval_attack", "True", "--test_attack_mode", "nsaop",
               "--save_model", "True", "--use_wandb", "0", "--device", "cuda",
               "--logdir", str(directory)]
        if args.dataset_path is not None:
            cmd.extend(["--dataset_path", str(args.dataset_path)])
        if algo == "UDT":
            cmd.extend(["--use_udt", "True", "--use_gating", "True", "--use_uncertainty_weighting", "True"])
        yield dict(job_id=job_id, algorithm=algo, env=env, corruption_mode=mode, corruption_tag=tag,
                   train_seed=train, corruption_seed=corruption, expected_scores=20 if algo in SEQUENCE else 10,
                   log=str(directory / "console.log"), argv=cmd)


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
        if str(params.get(key)) != str(job[field]):
            raise ValueError(f"Training output mismatch: {key}")
    run = runs[0].parent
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


def execute(batch, jobs):
    """One GPU, one child at a time. Persist the full plan before starting the first job."""
    with (batch / "plan.jsonl").open("x", encoding="utf-8") as stream:
        for job in jobs:
            print(json.dumps(job), file=stream)
    with (batch / "progress.jsonl").open("x", encoding="utf-8") as stream:
        event(stream, "batch_started", total=len(jobs), git_head=git_head())
        for index, job in enumerate(jobs, 1):
            label = dict(index=index, total=len(jobs), job_id=job["job_id"], log=job["log"])
            print(f"[{index}/{len(jobs)}] {job['job_id']} -> {job['log']}", flush=True)
            event(stream, "started", **label)
            try:
                log = Path(job["log"])
                log.parent.mkdir()
                with log.open("xb") as output:
                    child = subprocess.run(job["argv"], cwd=ROOT, stdin=subprocess.DEVNULL,
                                           stdout=output, stderr=subprocess.STDOUT, check=True)
                run = check_output(job)
            except subprocess.CalledProcessError as exc:
                code = exc.returncode if exc.returncode > 0 else 128 - exc.returncode
                reason = f"worker return code {exc.returncode}"
            except KeyboardInterrupt:
                code, reason = 130, "interrupted"
            except (OSError, ValueError, csv.Error) as exc:
                code, reason = 1, str(exc)
            else:
                event(stream, "succeeded", **label, exit_code=child.returncode, run_dir=run)
                continue
            event(stream, "failed", **label, exit_code=code, reason=reason)
            print(f"FAILED {job['job_id']} exit={code} log={job['log']} ({reason})", file=sys.stderr)
            return code
        event(stream, "batch_completed", total=len(jobs))
    print(f"Completed {len(jobs)}/{len(jobs)} jobs")
    return 0


def main(argv=None):
    args = parse_args(argv)
    if args.execute:
        args.output_root.mkdir(parents=True, exist_ok=True)
        batch = Path(tempfile.mkdtemp(prefix="batch.", dir=str(args.output_root)))
    else:
        batch = args.output_root / "preview"
    jobs = list(plan(args, batch))
    scores = sum(job["expected_scores"] for job in jobs)
    print(f"{'EXECUTE' if args.execute else 'PREVIEW'}: {len(jobs)} jobs, "
          f"{10 * len(jobs)} checkpoints, {scores} score rows", file=sys.stderr)
    if not args.execute:
        for job in jobs:
            print(json.dumps(job))
        return 0
    print(f"Batch directory: {batch}", flush=True)
    return execute(batch, jobs)


if __name__ == "__main__":
    sys.exit(main())
