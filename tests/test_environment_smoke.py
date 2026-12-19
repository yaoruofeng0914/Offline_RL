"""Synthetic PT/HDF5 inputs, short CPU loops and launch guards for TRAIN-012."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import gym
import h5py
import numpy as np
import torch

import smoke_environments as suite
import smoke_hopper as smoke
import train_benchmark as benchmark

if __package__:
    from .test_fixed_eval import TinyEnv
    from .test_hopper_smoke import transitions
else:
    from test_fixed_eval import TinyEnv
    from test_hopper_smoke import transitions


DIMS = {"halfcheetah": (17, 6), "walker2d": (17, 6), "kitchen": (60, 9),
        "door": (39, 28), "hammer": (46, 26), "relocate": (39, 30)}


class SyntheticTask(TinyEnv):
    def __init__(self, env):
        super().__init__()
        self.env = env
        obs, act = DIMS[env.split("-")[0]]
        self.observation_space = gym.spaces.Box(-1., 1., shape=(obs,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., shape=(act,), dtype=np.float32)

    def get_dataset(self, h5path):
        if not self.env.startswith("kitchen-") or Path(h5path).name != self.env + ".hdf5":
            raise AssertionError("Unexpected HDF5 input")
        with h5py.File(h5path, "r") as data:
            return {k: data[k][:] for k in data}

    def reset(self, **kwargs):
        return np.full(self.observation_space.shape, .25, np.float32)

    def step(self, action):
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise AssertionError("Invalid action")
        return np.zeros(self.observation_space.shape, np.float32), 1., True, {}


def fixtures(root):
    rng = np.random.RandomState(21)
    for name in suite.PAIRS:
        obs, act = DIMS[name.split("-")[0]]
        n = 128
        data = dict(observations=rng.randn(n, obs).astype(np.float32),
                    actions=rng.uniform(-1, 1, (n, act)).astype(np.float32),
                    rewards=rng.rand(n).astype(np.float32), terminals=np.arange(n) % 16 == 15,
                    timeouts=np.zeros(n, dtype=bool))
        if name.startswith("kitchen-"):
            folder = root / "original"
            folder.mkdir(exist_ok=True)
            with h5py.File(folder / (name + ".hdf5"), "w") as dest:
                for k, v in data.items():
                    dest[k] = v
        else:
            folder = root / "datasets"
            folder.mkdir(exist_ok=True)
            ratio = 0.1 if "medium-replay" in name else 0.01
            torch.save(data, folder / f"{name}_ratio_{ratio}.pt")


class EnvironmentSmokeTest(unittest.TestCase):
    def test_preview_is_bounded_and_read_only(self):
        stream = io.StringIO()
        with patch.object(suite, "inputs") as inputs, patch.object(suite, "run") as run, redirect_stdout(stream):
            suite.main([])
            inputs.assert_not_called()
            run.assert_not_called()
        lines = stream.getvalue().splitlines()
        self.assertEqual(len(lines), 24)
        self.assertEqual(sum(s.startswith("CACHE ") for s in lines), 8)
        self.assertEqual(set(suite.PAIRS), set(benchmark.ENVS) - {smoke.ENV})
        self.assertEqual({a for pair in suite.PAIRS.values() for a in pair}, set(benchmark.ALGORITHMS) - {"UDT"})
        plan = list(suite.jobs(Path.cwd() / "preview"))
        self.assertEqual(len({j["log"] for j in plan}), 24)
        for i, env in enumerate(suite.PAIRS):
            cache, first, second = plan[3*i:3*i+3]
            self.assertIn("prepare_attack", cache)
            self.assertIn(first["algorithm"], benchmark.SEQUENCE)
            self.assertNotIn(second["algorithm"], benchmark.SEQUENCE)
            for job in (cache, first, second):
                self.assertEqual((job["env"], job["train_seed"], job["corruption_seed"],
                                  job["corruption_mode"], job["corruption_tag"]), (env, 2, 13, "random", "obs"))
                self.assertEqual(job["argv"][job["argv"].index("--num_epochs") + 1], "10")
                self.assertEqual(job["argv"][job["argv"].index("--num_updates_on_epoch") + 1], "1")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            suite.main(["--execute"])

    def test_reject_schedule_seed_and_source_overrides(self):
        for key, value in (("--num_epochs", "100"), ("--num_updates_on_epoch", "1000"),
                           ("--corruption_seed", "2"), ("--dataset_path", "unrelated")):
            with self.subTest(key=key):
                job = next(suite.jobs(Path.cwd() / "preview"))
                job["argv"][job["argv"].index(key) + 1] = value
                with self.assertRaises(ValueError):
                    suite.config_for(job, import_module("algos." + job["algorithm"]))

    def test_missing_or_aliased_input_stops_before_launch(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(smoke, "run_worker") as launch:
            root = Path(temp)
            fixtures(root)
            last = root / suite.relative_input("relocate-expert-v0")
            last.unlink()
            with self.assertRaises(FileNotFoundError):
                suite.run(root, root / "results")
            last.symlink_to(root / suite.relative_input("door-expert-v0"))
            with self.assertRaisesRegex(ValueError, "same file"):
                suite.run(root, root / "results")
            self.assertFalse((root / "results").exists())
            launch.assert_not_called()

    def test_reject_cross_environment_cache_and_mismatched_hit(self):
        cache, first, second, other = list(suite.jobs(Path("preview")))[:4]
        fresh = dict(mode="random", tag="obs", cache="created", key="a" * 64, corrupted_rows=53,
                     source="source", mask="mask", changed_rows=53, attack_steps=0, critic_loads=0)
        seen = {}
        suite.check_report(cache, dict(fresh, algorithm=cache["prepare_attack"]), seen)
        with self.assertRaisesRegex(ValueError, "fresh"):
            suite.check_report(other, dict(fresh, algorithm=other["prepare_attack"]), seen)
        for job in (first, second):
            report = dict(algorithm=job["algorithm"], mode="random", tag="obs", cache="hit",
                          key="b" * 64, corrupted_rows=53)
            with self.assertRaisesRegex(ValueError, "reuse"):
                suite.check_report(job, report, seen)

    def test_reject_incomplete_short_run(self):
        job = list(suite.jobs(Path("preview")))[1]
        cache = {job["env"]: ("a" * 64, 53)}
        result = dict(algorithm=job["algorithm"], mode="random", tag="obs", key="a" * 64,
                      cache="hit", corrupted_rows=53, updates=10, checkpoints=10, scores=20,
                      model_optimizer_steps=10)
        for field in ("updates", "checkpoints", "scores", "model_optimizer_steps"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "totals"):
                suite.check_report(job, dict(result, **{field: 9}), cache)

    def test_failure_stops_before_next_worker(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            fixtures(root)
            with patch.object(smoke, "run_worker", side_effect=RuntimeError("stopped")) as launch:
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    suite.run(root, root / "results")
                launch.assert_called_once()

    @patch.dict(os.environ, LOG_FORMAT="log,csv")
    def test_sixteen_cpu_runs(self):
        reports = []

        def cpu_worker(context, job, configure):
            module = import_module("algos." + job["algorithm"])
            cfg = configure(job, module)
            self.assertEqual((cfg.device, cfg.update_steps, cfg.seed, cfg.corruption_seed),
                             ("cuda", 10, 2, 13))
            cfg.device, cfg.batch_size, cfg.buffer_size = "cpu", 2, 128
            cfg.seq_len, cfg.episode_len, cfg.embedding_dim = 2, 32, 16
            cfg.num_heads = cfg.num_layers = 1
            cfg.hidden_dim, cfg.n_hidden = 16, 2
            with patch.object(module.gym, "make", side_effect=SyntheticTask), \
                    patch.object(module.d4rl, "qlearning_dataset", transitions, create=True):
                if job.get("prepare_attack"):
                    report = smoke.prepare_attack(cfg)
                else:
                    report = smoke.exercise(job, module, cfg)
            reports.append(report)
            report.update(algorithm=job.get("prepare_attack", cfg.alg_type),
                          mode=cfg.corruption_mode, tag=cfg.corruption_tag)
            return report

        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(temp)
            fixtures(root)
            with patch.object(smoke, "run_worker", side_effect=cpu_worker):
                suite.run(root, root / "results")
            self.assertFalse((root / "log_attack_data").exists())
            self.assertEqual(len(list((root / "results").rglob("*.npz"))), 8)
            self.assertEqual([r["cache"] for r in reports], ["created", "hit", "hit"] * 8)
            self.assertTrue(all(r["corrupted_rows"] == 53 for r in reports))
            self.assertTrue(all(not {"source", "mask", "key"}.intersection(r) for r in reports))
            learners = [r for r in reports if r["cache"] == "hit"]
            self.assertEqual(sum(r["updates"] for r in learners), 160)
            self.assertEqual(sum(r["checkpoints"] for r in learners), 160)
            self.assertEqual(sum(r["scores"] for r in learners), 240)
            self.assertEqual(sum(r["model_optimizer_steps"] for r in learners), 240)


if __name__ == "__main__":
    unittest.main()
