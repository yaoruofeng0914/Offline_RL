"""Small CPU models, a four-row synthetic subset and a one-step Gym environment."""

import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path
from unittest.mock import patch

import gym
import numpy as np
import torch

import clean_baseline as clean
import train_benchmark as launcher
from algos import IQL
from utils import training_integrity

if __package__:
    from .test_dataset_sources import RATIOS, fixture
    from .test_fixed_eval import TinyEnv
else:
    from test_dataset_sources import RATIOS, fixture
    from test_fixed_eval import TinyEnv


ENV = "hopper-medium-replay-v2"
PAIRS = ["--seed-pair", "0", "1000", "--seed-pair", "1", "1001", "--seed-pair", "2", "1002"]


def jobs(*args):
    return list(launcher.plan(launcher.parse_args([*args, *PAIRS]), Path("preview")))


class CleanBaselineTest(unittest.TestCase):
    def test_grid_and_original_commands(self):
        before = jobs("--algorithms", *launcher.BASELINES)
        mixed = jobs("--modes", "random", "adversarial", "clean")
        fresh = [j for j in mixed if j["corruption_mode"] == "clean"]
        self.assertEqual([j for j in mixed if j["corruption_mode"] != "clean"], before)
        self.assertEqual(len(mixed), 1512)
        self.assertEqual(len({j["job_id"] for j in mixed}), len(mixed))
        self.assertEqual(sum(j["expected_scores"] for j in mixed), 0)
        diagnostic = jobs("--modes", "random", "adversarial", "clean", "--training-eval")
        self.assertEqual(sum(j["expected_scores"] for j in diagnostic), 20790)
        self.assertCountEqual([(j["algorithm"], j["env"], j["train_seed"]) for j in fresh],
                              product(launcher.BASELINES, RATIOS, range(3)))
        self.assertEqual(fresh, jobs("--modes", "clean"))
        self.assertEqual(fresh, [j for j in jobs("--modes", "clean", "random", "--tags", "act")
                                 if j["corruption_mode"] == "clean"])

    def test_no_ambiguous_training_pairs_or_components(self):
        for flags in (["--tags", "obs"], ["--algorithms", "UDT"], ["--seed-pair", "0", "123"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                jobs("--modes", "clean", *flags)

    def test_clean_worker_requires_explicit_action_and_matching_flags(self):
        base = ["--algorithm", "DT", "--env", ENV, "--seed", "0", "--corruption_seed", "1000"]
        for flags in ([], ["--train"], ["--train", "--logdir", "unused", "--eval_seed", "2000"],
                      ["--eval-component", "act", "--checkpoint_dir", "unused"],
                      ["--eval-component", "rew", "--train"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                clean.parse_args(base + flags)

    def test_neutral_training_config(self):
        for job in jobs("--modes", "clean"):
            module = clean.import_module("algos." + job["algorithm"])
            cfg = clean.clean_config(module, clean.parse_args(job["argv"][3:]))
            training_integrity.preflight(cfg)
            self.assertEqual((cfg.seed, cfg.corruption_seed), (job["train_seed"], cfg.seed + 1000))
            self.assertEqual((cfg.corruption_mode, cfg.corruption_tag), ("none", "none"))
            self.assertEqual((cfg.corruption_obs, cfg.corruption_act, cfg.corruption_rew,
                              cfg.corruption_next_obs, cfg.corruption_rate), (0.,) * 5)
            self.assertEqual(cfg.sample_ratio, RATIOS[cfg.env])
            self.assertTrue(cfg.save_model and cfg.checkpoint_only)
            self.assertFalse(cfg.eval_attack or cfg.eval_only or cfg.use_wandb or cfg.test_attack_mode)
            self.assertIsNone(cfg.eval_seed)
            if cfg.alg_type == "RBC":
                self.assertEqual(cfg.wmse_coef, 1.)
            if cfg.alg_type == "RIQL":
                self.assertEqual((cfg.sigma, cfg.quantile, cfg.num_critics), (1., .25, 5))
            if cfg.alg_type == "UWMSG":
                self.assertEqual(cfg.uncertainty_ratio, .7)

    def test_train_and_reuse_ten_policies(self):
        for name in launcher.BASELINES:
            with self.subTest(algorithm=name), tempfile.TemporaryDirectory() as folder:
                self.run_case(name, Path(folder))

    def run_case(self, name, root):
        module = clean.import_module("algos." + name)
        args = launcher.parse_args(["--modes", "clean", "--algorithms", name, "--envs", ENV,
                                    "--dataset-path", str(root), "--seed-pair", "0", "1000"])
        job, = launcher.plan(args, root / "batch")
        subset = root / "datasets" / (ENV + "_ratio_0.1.pt")
        subset.parent.mkdir()
        data = fixture()
        data["actions"] *= .1
        torch.save(data, subset)
        original = subset.read_bytes()
        build = clean.clean_config
        load = torch.load

        def tiny_config(mod, options):
            cfg = build(mod, options)
            cfg.device, cfg.batch_size, cfg.buffer_size = "cpu", 2, 4
            cfg.num_epochs = cfg.eval_final = 10
            cfg.num_updates_on_epoch = cfg.eval_every = cfg.eval_episodes = cfg.n_episodes = 1
            cfg.num_layers, cfg.num_heads, cfg.embedding_dim = 1, 1, 16
            cfg.seq_len, cfg.episode_len, cfg.n_hidden, cfg.hidden_dim = 2, 3, 2, 16
            return cfg

        def local_load(source, **kw):
            if isinstance(source, str) and source.endswith("3000.pt"):
                return {"actor": IQL.DeterministicPolicy(3, 2, 1.).state_dict()}
            return load(source, **kw)

        def transitions(env, dataset, **kw):
            np.testing.assert_array_equal(dataset["rewards"], data["rewards"])
            return dict(dataset, next_observations=dataset["observations"].copy())

        with ExitStack() as stack, redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            stack.enter_context(patch.object(clean, "clean_config", tiny_config))
            stack.enter_context(patch.object(gym, "make", side_effect=lambda *args: TinyEnv()))
            stack.enter_context(patch.object(module.d4rl, "qlearning_dataset", transitions, create=True))
            loader = getattr(module, "dt_func", module)
            stack.enter_context(patch.object(loader, "attack_dataset", side_effect=AssertionError("attack")))
            with patch.object(torch, "load", wraps=load) as reads, \
                    patch.object(TinyEnv, "step", side_effect=AssertionError("training rollout")):
                clean.main(job["argv"][3:])
                self.assertFalse(any(str(c.args[0]).endswith("3000.pt") for c in reads.call_args_list))
            run = Path(launcher.check_output(job))
            self.assertFalse(list(run.glob("training_scores.*")))
            index = [json.loads(s) for s in (run / "checkpoints.jsonl").read_text().splitlines()]
            self.assertEqual([r["epoch"] for r in index], list(range(1, 11)))
            hashes = {r["sha256"] for r in index}
            stack.enter_context(patch.object(torch, "load", side_effect=local_load))
            stack.enter_context(patch.object(module, "train", side_effect=AssertionError("retraining")))
            base = ["--algorithm", name, "--env", ENV, "--dataset_path", str(root),
                    "--checkpoint_dir", str(run), "--eval_seed", "2000", "--seed", "0",
                    "--corruption_seed", "1000"]
            for component in launcher.TAGS:
                result = clean.main([*base, "--eval-component", component])
                self.assertEqual(result["corruption_mode"], "none")
                self.assertEqual(result["corruption_tag"], component)
                self.assertEqual(result["rows"], 80 if name in launcher.SEQUENCE else 40)
                self.assertEqual(result["random_eps"], 30 if component == "rew" else 1)
                self.assertEqual({p["sha256"] for p in result["checkpoints"]}, hashes)
            base[-1] = "1001"
            with self.assertRaisesRegex(ValueError, "corruption_seed"):
                clean.main([*base, "--eval-component", "obs"])
            params = run / "params.json"
            saved = json.loads(params.read_text())
            saved["corruption_obs"] = "1.0"
            params.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "corruption_obs"):
                launcher.check_output(job)
            with self.assertRaisesRegex(ValueError, "corruption_obs"):
                clean.main([*base, "--eval-component", "obs"])
        self.assertEqual(subset.read_bytes(), original)
        self.assertFalse((root / "log_attack_data").exists())
