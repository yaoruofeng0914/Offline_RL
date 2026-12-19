"""End-to-end score retention tests using tiny untrained networks only."""

import csv
import hashlib
import io
import json
import random
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gym
import numpy as np
import torch

from algos import BC, DeFog, IQL, UDT
from utils import functions as func, score_history as history
if __package__:
    from .test_fixed_eval import ALL, SEQUENCE, TinyEnv, config_for, fixture_state
else:
    from test_fixed_eval import ALL, SEQUENCE, TinyEnv, config_for, fixture_state


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def series_config(module, root):
    cfg = config_for(module, root)
    cfg.eval_epoch = None
    if module in SEQUENCE:
        cfg.eval_target_return = None
    cfg.eval_all_checkpoints = True
    cfg.eval_corruption_rate = 1.
    return cfg


class HistoryTest(unittest.TestCase):
    def run_series(self, module, tag="rew", interrupted=False, training_mode="random"):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder)
            env = TinyEnv()
            cfg = series_config(module, root)
            cfg.corruption_seed = 13
            cfg.corruption_tag = tag
            cfg.corruption_mode = cfg.eval_attack_mode = training_mode
            cfg.eval_attack_eps = 30 if tag == "rew" and training_mode == "random" else 1
            epochs = list(range(10, 101, 10) if module in SEQUENCE else range(910, 1001, 10))
            targets = [str(x) for x in cfg.target_returns] if module in SEQUENCE else [""]
            data = {k: np.zeros((2, n), np.float32) for k, n in
                    (("observations", 3), ("next_observations", 3), ("actions", 2), ("rewards", 1))}
            dataset = SimpleNamespace(dataset=[{}], actions=data["actions"], state_mean=np.zeros(3),
                                      state_std=np.ones(3), act_std=np.ones(2), rew_std=1.)
            digests = {}
            for epoch in epochs:
                path = root / f"policy_{epoch}.pth"
                torch.save(fixture_state(module, cfg, dataset), path)
                digests[epoch] = hashlib.sha256(path.read_bytes()).hexdigest()
            (root / "policy_1.pth").touch()
            (root / "best_policy.pth").touch()
            (root / "best_score.txt").write_text("untouched")
            (root / "params.json").write_text(json.dumps({
                "seed": "2", "corruption_seed": "13", "corruption_mode": training_mode,
            }))
            loads, load = [], torch.load

            def local_load(source, **kw):
                if isinstance(source, str) and source.endswith("3000.pt"):
                    return {"actor": IQL.DeterministicPolicy(3, 2, 1.).state_dict()}
                if isinstance(source, str) and source.endswith(".pt"):
                    return data
                loads.append(Path(source.name).name)
                if interrupted and len(loads) == 2:
                    raise RuntimeError("simulated interruption")
                return load(source, **kw)

            def mock(obj, name, **kw):
                stack.enter_context(patch.object(obj, name, **kw))

            mock(torch, "load", side_effect=local_load)
            mock(gym, "make", return_value=env)
            mock(func, "get_state_std", return_value=(np.ones(3), np.ones(2), 1., -2.))
            mock(random, "normalvariate", return_value=1.5)
            mock(module, "train", side_effect=AssertionError("unexpected training"))
            if module is DeFog:
                mock(module, "SequenceBuffer", return_value=dataset)
            elif module in SEQUENCE:
                mock(module.dt_func, "SequenceDataset", return_value=dataset)
            else:
                mock(module, "attack_dataset", return_value=(data, []))
                mock(module.d4rl, "qlearning_dataset", return_value=data, create=True)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                if interrupted:
                    with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                        module.main.__wrapped__(cfg)
                else:
                    module.main.__wrapped__(cfg)
            self.assertEqual((root / "best_score.txt").read_text(), "untouched")
            out, = (root / "checkpoint_scores").iterdir()
            rows = read_rows(out / "scores.csv")
            detail = [json.loads(line) for line in (out / "scores.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), len(detail))
            if interrupted:
                self.assertFalse((out / "result.json").exists())
                self.assertEqual(len(rows), 4 * len(targets))
                return
            result = json.loads((out / "result.json").read_text())
            self.assertEqual(loads, [f"policy_{i}.pth" for i in epochs])
            self.assertEqual(result["rows"], len(rows))
            self.assertEqual(result["random_eps"], 30 if tag == "rew" else 1)
            self.assertEqual(result["adversarial_eps"], 1)
            self.assertEqual(len(rows), len(env.starts))
            self.assertEqual(len(set(env.starts)), 1)
            self.assertEqual(env.starts[0][0], 7)
            self.assertEqual([c["sha256"] for c in result["checkpoints"]], list(digests.values()))
            self.assertCountEqual([(int(r["epoch"]), r["target_return"], r["condition"]) for r in rows],
                                  list(product(epochs, targets, ("clean", "random", "adversarial", "drift"))))
            for row, record in zip(rows, detail):
                self.assertEqual(row["sha256"], digests[int(row["epoch"])])
                self.assertEqual((row["train_seed"], row["eval_seed"]), ("2", "7"))
                self.assertEqual(row["corruption_seed"], "13")
                self.assertEqual(record["corruption_seed"], 13)
                self.assertEqual(row["corruption_mode"], training_mode)
                self.assertEqual(record["condition"], row["condition"])
                episode, = record["episode_scores"]
                self.assertAlmostEqual(episode["normalized_score_raw"], 50.)
                self.assertAlmostEqual(float(row["normalized_score_mean_raw"]), 50.)
                if tag == "rew":
                    expected = {"clean": 1., "random": 1.5, "adversarial": -2., "drift": 0.85}
                    self.assertAlmostEqual(episode["reward_att"], expected[row["condition"]])
                    self.assertAlmostEqual(float(row["normalized_score_mean_att"]), 50 * expected[row["condition"]])

    def test_all_algorithms_and_targets(self):
        for module in ALL:
            with self.subTest(algorithm=module.__name__):
                self.run_series(module)

    def test_observation_and_action(self):
        self.run_series(BC, "obs")
        self.run_series(UDT, "act")

    def test_adversarial_training_keeps_independent_test_conditions(self):
        self.run_series(BC, training_mode="adversarial")

    def test_training_recording_leaves_scores_unchanged(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
            cfg = config_for(BC, folder)
            cfg.eval_episodes = 3
            cfg.attack_rew_std = 1.
            env = TinyEnv()
            actor = BC.DeterministicPolicy(3, 2, 1., 16, 2)
            logger = SimpleNamespace(get_dir=lambda: folder)
            func.set_seed(7, env)
            before = func.eval(cfg, env, actor)
            func.set_seed(7, env)
            after = history.training_eval(cfg, logger, 910, func.eval, env, actor)
            self.assertEqual(before, after)
            self.assertEqual(len(env.starts), 6)
            record = json.loads((Path(folder) / "training_scores.jsonl").read_text())
            self.assertEqual(len(record["episode_scores"]), 3)
            self.assertEqual(record["condition"], "drift")
            self.assertFalse(hasattr(cfg, "_episode_scores"))

    def test_partial_results_survive_interruption(self):
        self.run_series(UDT, interrupted=True)

    def test_preflight(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = series_config(BC, root)
            with self.assertRaisesRegex(FileNotFoundError, "policy_910.*policy_1000"):
                BC.main.__wrapped__(cfg)
            (root / "params.json").write_text(json.dumps(
                {"num_epochs": "200", "eval_final": "100", "eval_every": "10"}))
            self.assertEqual(history.epochs(cfg), list(range(110, 201, 10)))
            (root / "params.json").write_text(json.dumps({"eval_every": "20"}))
            with self.assertRaisesRegex(ValueError, "10 scheduled"):
                BC.main.__wrapped__(cfg)
            cfg.eval_attack = False
            with self.assertRaisesRegex(ValueError, "eval_attack"):
                BC.main.__wrapped__(cfg)
            cfg.eval_attack, cfg.eval_epoch = True, 20
            with self.assertRaisesRegex(ValueError, "eval_epoch"):
                BC.main.__wrapped__(cfg)
            self.assertFalse((root / "checkpoint_scores").exists())

    def test_training_and_batch_keep_both_targets_and_every_episode(self):
        def evaluate(cfg, env, model, attacker):
            metrics = {}
            for t in cfg.target_returns:
                raw = np.array([t, t + 2.])
                att = -raw
                history.capture(cfg, t, raw, att, raw * 10, att * 10)
                for kind, values in (("raw", raw), ("att", att)):
                    for stat, op in (("mean", np.mean), ("std", np.std)):
                        metrics[f"eval/{t}_reward_{stat}_{kind}"] = op(values)
                        metrics[f"eval/{t}_normalized_score_{stat}_{kind}"] = 10 * op(values)
            return metrics

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / "UDT" / "env" / "run"
            run.mkdir(parents=True)
            cfg = config_for(UDT, run)
            cfg.n_episodes = 2
            logger = SimpleNamespace(get_dir=lambda: str(run))
            output = root / "summary.csv"
            for epoch in range(10, 101, 10):
                history.training_eval(cfg, logger, epoch, evaluate, None, None)
                if epoch == 10:
                    with self.assertRaises(ValueError):
                        history.merge_training(root, output, 1)
                    self.assertFalse(output.exists())
            history.merge_training(root, output, 1)
            rows = read_rows(output)
            self.assertEqual(len(rows), 20)
            self.assertEqual({r["target_return"] for r in rows}, set(map(str, cfg.target_returns)))
            for row in rows:
                target = float(row["target_return"])
                self.assertEqual(float(row["reward_mean_raw"]), target + 1)
                self.assertEqual(float(row["reward_mean_att"]), -target - 1)
                self.assertEqual(float(row["reward_std_raw"]), 1.)
            detail = (run / "training_scores.jsonl").read_text().splitlines()
            self.assertEqual(len(detail), 20)
            self.assertTrue(all(len(json.loads(line)["episode_scores"]) == 2 for line in detail))
