"""Preview the actual grid and exercise the CLI with disposable stand-ins only."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from itertools import product
from pathlib import Path

import pyrallis

from utils import fixed_eval, training_integrity

if __package__:
    from .test_dataset_sources import RATIOS
    from .test_fixed_eval import ALL, SEQUENCE
else:
    from test_dataset_sources import RATIOS
    from test_fixed_eval import ALL, SEQUENCE


ROOT = Path(__file__).resolve().parents[1]
MODULES = {m.__name__.split(".")[-1]: m for m in ALL}
ENV = "hopper-medium-replay-v2"
SMALL = ["--algorithms", "BC", "--envs", ENV, "--modes", "random"]
PAIR = ["--seed-pair", "2", "13"]

# The simulated checkpoints are plain text. The launcher verifies their manifest.
WORKER = r"""
import hashlib, json, os, sys
from pathlib import Path

opts = dict(zip(sys.argv[1::2], sys.argv[2::2]))
algo = Path(__file__).stem
tag = opts["--corruption_tag"]
print("mock", algo, tag, flush=True)
print("mock stderr", file=sys.stderr)
fault = os.environ["MOCK_FAULT"] if tag == "act" else ""
if fault == "exit":
    sys.exit(23)
if fault == "empty":
    sys.exit(0)
if fault == "signal":
    os.kill(os.getpid(), 15)
run = Path(opts["--logdir"]) / algo / opts["--env"] / "mock-run"
run.mkdir(parents=True)
params = {k[2:]: v for k, v in opts.items()}
params.update(alg_type=algo, debug_eval=False)
if fault == "seed":
    params["corruption_seed"] = "99"
sequence = algo in ("UDT", "RDT", "DT", "DeFog")
epochs = range(10, 101, 10) if sequence else range(910, 1001, 10)
params.update(num_epochs=epochs[-1], eval_final=100, eval_every=10)
(run / "params.json").write_text(json.dumps(params))
rows, index = [], []
for i, epoch in enumerate(epochs):
    if i or fault != "missing":
        saved_epoch = 99 if not i and fault == "wrong_epoch" else epoch
        (run / f"policy_{saved_epoch}.pth").write_text("mock")
    rows.extend([epoch] * (2 if sequence else 1))
    index.append(dict(epoch=epoch, file=f"policy_{epoch}.pth", sha256=hashlib.sha256(b"mock").hexdigest()))
if opts.get("--checkpoint_only") == "True":
    if fault == "short":
        index.pop()
    if fault == "swapped":
        index.reverse()
    if fault == "hash":
        index[-1]["sha256"] = "0"*64
    (run / "checkpoints.jsonl").write_text("".join(json.dumps(row) + "\n" for row in index))
    if fault != "scores":
        sys.exit(0)
(run / "training_scores.csv").write_text("epoch\n" + "".join(f"{e}\n" for e in rows))
if fault == "short":
    rows.pop()
(run / "training_scores.jsonl").write_text("".join(json.dumps({"epoch": e}) + "\n" for e in rows))
"""


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class BenchmarkLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root / "temporary repo"
        scripts = self.repo / "algos"
        scripts.mkdir(parents=True)
        (self.repo / "utils").mkdir()
        for name in ("train.sh", "train_benchmark.py", "utils/score_history.py"):
            shutil.copyfile(ROOT / name, self.repo / name)
        for algo in MODULES:
            (scripts / (algo + ".py")).write_text(WORKER, encoding="utf-8")

    def cli(self, *args, status=0, fault=""):
        result = subprocess.run(["bash", str(self.repo / "train.sh"), *args], cwd=self.root,
                                env=dict(os.environ, MOCK_FAULT=fault, CUDA_VISIBLE_DEVICES=""),
                                text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, status, result.stderr)
        return result

    def preview(self, *args):
        result = self.cli(*args)
        return [json.loads(line) for line in result.stdout.splitlines()]

    def test_complete_grid_and_training_flags(self):
        before = set(self.root.rglob("*"))
        jobs = self.preview()
        self.assertEqual(jobs, self.preview("--dry-run", *PAIR))
        self.assertEqual(before, set(self.root.rglob("*")))
        self.assertEqual(len(jobs), 486)
        self.assertEqual(sum(j["expected_scores"] for j in jobs), 0)
        legacy = self.preview("--training-eval")
        self.assertEqual(sum(j["expected_scores"] for j in legacy), 7020)
        self.assertEqual([j["job_id"] for j in legacy], [j["job_id"] for j in jobs])
        for key in ("job_id", "log"):
            self.assertEqual(len({j[key] for j in jobs}), len(jobs))
        self.assertCountEqual([(j["algorithm"], j["env"], j["corruption_mode"], j["corruption_tag"])
                               for j in jobs], list(product(MODULES, RATIOS, ("random", "adversarial"),
                                                           ("obs", "act", "rew"))))
        for job in jobs:
            algo = job["algorithm"]
            argv = job["argv"]
            self.assertEqual(argv[1:3], ["-B", str(self.repo / "algos" / (algo + ".py"))])
            opts = dict(zip(argv[3::2], argv[4::2]))
            self.assertEqual(len(argv), 3 + 2 * len(opts))
            expected = dict(env=job["env"], seed=2, corruption_seed=13, corruption_rate=0.3,
                            corruption_mode=job["corruption_mode"], corruption_tag=job["corruption_tag"],
                            eval_only=False, eval_attack=False, checkpoint_only=True,
                            save_model=True, use_wandb=0, device="cuda", logdir=str(Path(job["log"]).parent))
            if algo == "UDT":
                expected.update(use_udt=True, use_gating=True, use_uncertainty_weighting=True)
            self.assertEqual(opts, {"--" + k: str(v) for k, v in expected.items()})
            cfg = MODULES[algo].TrainConfig(**expected)
            self.assertFalse(fixed_eval.requested(cfg))
            self.assertTrue(cfg.save_model)
            self.assertEqual(cfg.sample_ratio, RATIOS[job["env"]])
            self.assertEqual(job["expected_scores"], 0)
            training_integrity.preflight(cfg)

    def test_each_real_cli_parser(self):
        jobs = self.preview("--envs", ENV, "--modes", "adversarial", "--tags", "rew", *PAIR,
                            "--dataset-path", "unused data")
        self.assertEqual(len(jobs), 9)
        for job in jobs:
            with self.subTest(algorithm=job["algorithm"]):
                cfg = pyrallis.parse(MODULES[job["algorithm"]].TrainConfig, args=job["argv"][3:])
                self.assertEqual((cfg.alg_type, cfg.group), (job["algorithm"], job["algorithm"]))
                self.assertEqual((cfg.seed, cfg.corruption_seed, cfg.corruption_rate), (2, 13, 0.3))
                self.assertEqual((cfg.eval_attack, cfg.test_attack_mode, cfg.device), (False, "", "cuda"))
                self.assertTrue(cfg.checkpoint_only)
                self.assertEqual((cfg.use_wandb, cfg.save_model, cfg.eval_only), (0, True, False))
                self.assertFalse(fixed_eval.requested(cfg))
                self.assertEqual(Path(cfg.dataset_path), self.root / "unused data")
                self.assertEqual(Path(cfg.logdir), Path(job["log"]).parent)
                training_integrity.preflight(cfg)

    def test_seed_pairs_are_not_crossed(self):
        jobs = self.preview(*PAIR, "--seed-pair", "3", "14")
        self.assertEqual(len(jobs), 972)
        self.assertEqual(len({j["log"] for j in jobs}), 972)
        self.assertEqual({(j["train_seed"], j["corruption_seed"]) for j in jobs}, {(2, 13), (3, 14)})
        for j in jobs:
            opts = dict(zip(j["argv"][3::2], j["argv"][4::2]))
            self.assertEqual((int(opts["--seed"]), int(opts["--corruption_seed"])),
                             (j["train_seed"], j["corruption_seed"]))
        fixed = self.preview(*SMALL, "--tags", "act", *PAIR, "--seed-pair", "3", "13",
                             "--seed-pair", "2", "14")
        self.assertEqual([(j["train_seed"], j["corruption_seed"]) for j in fixed],
                         [(2, 13), (3, 13), (2, 14)])

    def test_invalid_input_fails_before_launch(self):
        before = set(self.root.rglob("*"))
        for args in (["--execute"], ["--exe", *PAIR], ["--dry-run", "--execute", *PAIR],
                     ["--seed-pair", "-1", "0"], ["--seed-pair", "0", "4294967296"],
                     ["--seed-pair", "2"], [*PAIR, *PAIR], ["--algorithms", "BC", "BC"],
                     ["--modes", "drift"], ["--tags", "obs", "--tags", "obs"],
                     ["--envs", "typo"], ["--save_model", "False"], ["--eval_seed", "7"]):
            with self.subTest(args=args):
                self.cli(*args, status=2)
        self.assertEqual(before, set(self.root.rglob("*")))

    def test_mock_success_and_batch_isolation(self):
        output = self.root / "temporary output"
        args = ["--execute", *PAIR, "--algorithms", "BC", "UDT", "--envs", ENV,
                "--modes", "random", "--tags", "obs", "--output-root", str(output)]
        self.cli(*args)
        self.cli(*args, "--training-eval")
        batches = list(output.iterdir())
        self.assertEqual(len(batches), 2)
        for batch in batches:
            jobs = records(batch / "plan.jsonl")
            events = records(batch / "progress.jsonl")
            self.assertEqual([e["status"] for e in events], ["batch_started", "started", "succeeded",
                                                           "started", "succeeded", "batch_completed"])
            self.assertEqual(len(jobs), 2)
            for job, end in zip(jobs, events[2::2]):
                self.assertEqual(end["job_id"], job["job_id"])
                self.assertEqual(end["exit_code"], 0)
                self.assertTrue((Path(end["run_dir"]) / "params.json").is_file())
                self.assertIn("mock stderr", Path(job["log"]).read_text())

    def test_mock_failure_stops_remaining_jobs(self):
        for fault, code in (("exit", 23), ("signal", 143), ("empty", 1), ("missing", 1),
                            ("wrong_epoch", 1), ("short", 1), ("seed", 1),
                            ("hash", 1), ("swapped", 1), ("scores", 1)):
            with self.subTest(fault=fault):
                output = self.root / fault
                result = self.cli("--execute", *PAIR, *SMALL, "--output-root", str(output),
                                  fault=fault, status=code)
                batch, = output.iterdir()
                jobs = records(batch / "plan.jsonl")
                events = records(batch / "progress.jsonl")
                self.assertEqual(len(jobs), 3)
                self.assertEqual([e["status"] for e in events],
                                 ["batch_started", "started", "succeeded", "started", "failed"])
                self.assertEqual(events[-1]["exit_code"], code)
                self.assertIn(jobs[1]["job_id"], result.stderr)
                self.assertIn(jobs[1]["log"], result.stderr)
                self.assertFalse(Path(jobs[2]["log"]).parent.exists())
                self.assertNotIn("Completed", result.stdout)


if __name__ == "__main__":
    unittest.main()
