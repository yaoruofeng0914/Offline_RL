"""TRAIN-012. Preview eight pairs of short diagnostics. Only --run-gpu executes them."""

import argparse
import json
import multiprocessing
import tempfile
from pathlib import Path

import smoke_hopper as smoke
import train_benchmark as benchmark


# One sequence baseline and one transition baseline share the same corruption.
PAIRS = {
    "halfcheetah-medium-replay-v2": ("DT", "CQL"),
    "walker2d-medium-replay-v2": ("RDT", "RIQL"),
    "kitchen-complete-v0": ("RDT", "BC"),
    "kitchen-mixed-v0": ("DT", "UWMSG"),
    "kitchen-partial-v0": ("DeFog", "RBC"),
    "door-expert-v0": ("DT", "RBC"),
    "hammer-expert-v0": ("RDT", "RIQL"),
    "relocate-expert-v0": ("DeFog", "BC"),
}
OUTPUT = benchmark.ROOT / "results" / "train012"


def ratio(env):
    if env not in PAIRS:
        raise ValueError("Unplanned environment")
    if env.startswith("kitchen-"):
        return 1.0
    return 0.1 if "medium-replay" in env else 0.01


def relative_input(env):
    fraction = ratio(env)
    if fraction == 1.0:
        return Path("original") / f"{env}.hdf5"
    return Path("datasets") / f"{env}_ratio_{fraction}.pt"


def jobs(batch):
    for env, pair in PAIRS.items():
        args = benchmark.parse_args(["--training-eval", "--algorithms", *pair, "--envs", env, "--modes", "random",
                                     "--tags", "obs", "--seed-pair", "2", "13",
                                     "--dataset-path", str(batch / "input")])
        for job in benchmark.plan(args, batch):
            smoke.limit_updates(job)
            if job["algorithm"] == pair[0]:
                label = env + "-cache"
                yield dict(job, prepare_attack=label, log=str(batch / label / "console.log"))
            yield job


def config_for(job, module):
    from utils.dataset_io import resolve_dataset_path

    env = job["env"]
    cfg = smoke.config_for(job, module, env=env, ratio=ratio(env))
    batch = Path(job["log"]).parent.parent
    if (job["algorithm"] not in PAIRS[env] or cfg.alg_type != job["algorithm"]
            or cfg.corruption_mode != "random" or cfg.corruption_tag != "obs"
            or cfg.update_steps != 10 or cfg.same_index
            or Path(cfg.logdir) != batch / job["job_id"]
            or Path(resolve_dataset_path(cfg)) != batch / "input" / relative_input(env)):
        raise ValueError("Unexpected environment diagnostic configuration")
    return cfg


def inputs(root):
    from utils.corruption_cache import file_digest

    files = {}
    for env in PAIRS:
        rel = relative_input(env)
        source = (root / rel).resolve(strict=True)
        if not source.is_file() or not source.stat().st_size:
            raise ValueError(f"Missing or empty dataset for {env}")
        files[rel] = (source, file_digest(source))
    if len({path for path, _ in files.values()}) != len(PAIRS):
        raise ValueError("Two environments resolve to the same file")
    return files


def prepare(files, output):
    # Only link the selected files. All cache and model writes stay in this new batch.
    output.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="smoke-", dir=str(output)))
    for rel, (source, _) in files.items():
        link = batch / "input" / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(source)
    return batch


def check_report(job, report, caches):
    env = job["env"]
    label = job.get("prepare_attack", job["algorithm"])
    if (report["algorithm"], report["mode"], report["tag"]) != (label, "random", "obs"):
        raise ValueError("Unexpected worker identity")
    key, count = report.pop("key"), report["corrupted_rows"]
    if not key or count <= 0:
        raise ValueError("Missing corruption cache or empty mask")
    if job.get("prepare_attack"):
        if (env in caches or any(k == key for k, _ in caches.values())
                or report["cache"] != "created" or not report.pop("source") or not report.pop("mask")
                or report["changed_rows"] != count or report["attack_steps"] or report["critic_loads"]):
            raise ValueError("Expected one fresh, independently checked random mask per environment")
        caches[env] = (key, count)
    else:
        if report["cache"] != "hit" or caches.get(env) != (key, count):
            raise ValueError("Learner did not reuse its environment's cache")
        expected_steps = 30 if job["algorithm"] in ("CQL", "RIQL", "UWMSG") else 10
        if ((report["updates"], report["checkpoints"], report["scores"]) != (10, 10, job["expected_scores"])
                or report["model_optimizer_steps"] != expected_steps):
            raise ValueError("Unexpected short run totals")


def run(root, output):
    original = inputs(root)
    batch = prepare(original, output)
    context = multiprocessing.get_context("spawn")
    caches = {}
    completed = []
    for job in jobs(batch):
        print("Environment", job["env"], flush=True)
        report = smoke.run_worker(context, job, config_for)
        check_report(job, report, caches)
        print(json.dumps(dict(report, env=job["env"])), flush=True)
        if not job.get("prepare_attack"):
            completed.append((job["env"], job["algorithm"]))
    if len(caches) != 8 or completed != [(env, alg) for env, pair in PAIRS.items() for alg in pair]:
        raise ValueError("Incomplete set of environment diagnostics")
    if inputs(root) != original:
        raise ValueError("Input file changed during diagnostics")
    print("Verified 8 input files, 8 caches and 16 short runs")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--dataset-path", type=Path, default=Path.home() / "Offline_RL")
    args = parser.parse_args(argv)
    if args.run_gpu:
        run(args.dataset_path.expanduser(), OUTPUT)
        return
    for job in jobs(OUTPUT / "preview"):
        if job.get("prepare_attack"):
            print("CACHE", job["env"], relative_input(job["env"]), "random obs seed=13 no policy updates")
        else:
            print("SMOKE", job["algorithm"], *job["argv"][3:])


if __name__ == "__main__":
    main()
