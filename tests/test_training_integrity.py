"""Synthetic CPU runs only. No benchmark data, historical weights or online logging."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from algos import BC, DeFog, UDT
from utils import functions as func, score_history, training_integrity
from utils.logger import asdict, dump_params

if __package__:
    from .test_fixed_eval import ALL, SEQUENCE, TinyEnv, config_for
else:
    from test_fixed_eval import ALL, SEQUENCE, TinyEnv, config_for


def training_config(module, root):
    cfg = config_for(module, root)
    cfg.eval_only = cfg.use_wandb = cfg.debug_eval = False
    cfg.eval_epoch = cfg.eval_seed = cfg.eval_target_return = None
    cfg.save_model = True
    cfg.corruption_seed = 13
    cfg.num_epochs = cfg.eval_final = 10
    cfg.eval_every = cfg.num_updates_on_epoch = 1
    cfg.batch_size = 2
    cfg.buffer_size = 4
    cfg.normalize_reward = False
    cfg.correct_thershold = None
    return cfg


def synthetic_inputs(module, stack):
    def mock(obj, name, value):
        stack.enter_context(patch.object(obj, name, return_value=value, create=True))

    mock(module.gym, "make", TinyEnv())
    mock(func, "get_state_std", (np.ones(3), np.ones(2), 1., -2.))
    if module not in SEQUENCE:
        data = dict(observations=np.zeros((4, 3), np.float32), actions=np.zeros((4, 2), np.float32),
                    next_observations=np.ones((4, 3), np.float32), rewards=np.ones(4, np.float32),
                    terminals=np.zeros(4, np.float32))
        mock(func, "load_clean_dataset", data)
        mock(module, "attack_dataset", (data, []))
        mock(module.d4rl, "qlearning_dataset", data)
        return
    dataset = Mock(dataset=[{}], num_trajs=1, state_mean=np.zeros(3), state_std=np.ones(3),
                   actions=np.zeros((4, 2), np.float32), act_std=np.ones(2), rew_std=1.)
    states, actions, returns = torch.zeros(2, 2, 3), torch.zeros(2, 2, 2), torch.ones(2, 2, 1)
    steps = torch.arange(2).repeat(2, 1)
    if module is DeFog:
        dataset.sample.return_value = (states, actions, returns, steps, torch.zeros_like(steps),
                                       np.ones((2, 2), dtype=bool))
        mock(module, "SequenceBuffer", dataset)
    else:
        dataset.get_batch.return_value = (states, actions, returns, returns, steps, torch.ones(2, 2),
                                          torch.zeros(2, 2), torch.zeros(2, dtype=torch.long))
        mock(module.dt_func, "SequenceDataset", dataset)


class TrainingIntegrityTest(unittest.TestCase):
    def run_tiny(self, module, root, damage=False):
        cfg = training_config(module, root)
        logger = Mock()
        logger.get_dir.return_value = str(root)
        dump_params(logger, asdict(cfg))

        def after_dump(epoch):
            if damage and epoch == 10:
                (root / "policy_1.pth").unlink()

        logger.dump.side_effect = after_dump
        with ExitStack() as stack, redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            synthetic_inputs(module, stack)
            stack.enter_context(patch.object(module, "init_logger", return_value=logger))
            load = stack.enter_context(patch.object(torch, "load", wraps=torch.load))
            module.main.__wrapped__(cfg)
            self.assertEqual([Path(c.args[0].name).name for c in load.call_args_list],
                             [f"policy_{i}.pth" for i in range(1, 11)])
            self.assertTrue(all(c.kwargs["weights_only"] for c in load.call_args_list))
        with (root / "training_scores.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 20 if module in SEQUENCE else 10)
        for row in rows:
            self.assertEqual((row["train_seed"], row["corruption_seed"]), ("2", "13"))
            path = root / f"policy_{row['epoch']}.pth"
            self.assertEqual(row["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_nine_training_loops(self):
        for module in ALL:
            with self.subTest(algorithm=module.__name__), tempfile.TemporaryDirectory() as folder:
                self.run_tiny(module, Path(folder))

    def test_checkpoint_only_never_rolls_out_or_selects_a_model(self):
        for module in ALL:
            with self.subTest(algorithm=module.__name__), tempfile.TemporaryDirectory() as folder:
                self.check_no_rollouts(module, Path(folder))

    def check_no_rollouts(self, module, root):
        cfg = training_config(module, root)
        cfg.checkpoint_only = True
        cfg.eval_attack, cfg.test_attack_mode = False, ""
        logger = Mock()
        logger.get_dir.return_value = str(root)
        dump_params(logger, asdict(cfg))
        with ExitStack() as stack, redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            synthetic_inputs(module, stack)
            stack.enter_context(patch.object(module, "init_logger", return_value=logger))
            stack.enter_context(patch.object(TinyEnv, "step", side_effect=AssertionError("rollout")))
            stack.enter_context(patch.object(score_history, "training_eval", side_effect=AssertionError("eval")))
            load = stack.enter_context(patch.object(torch, "load", wraps=torch.load))
            module.main.__wrapped__(cfg)
            self.assertEqual(load.call_count, 10)
        self.assertFalse(list(root.glob("*score*")))
        self.assertFalse(list(root.glob("best*")))
        self.assertEqual(len(list(root.glob("policy_*.pth"))), 10)
        steps = [c.args[1] for c in logger.record.call_args_list if c.args[0] == "update/gradient_step"]
        self.assertEqual(steps, list(range(1, 11)))
        hashes = score_history.checkpoint_index(root, list(range(1, 11)))
        for epoch, digest in hashes.items():
            path = root / f"policy_{epoch}.pth"
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_rejects_nonfinite_checkpoint_even_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = training_config(UDT, root)
            cfg.checkpoint_only, cfg.eval_attack, cfg.test_attack_mode = True, False, ""
            logger = Mock()
            logger.get_dir.return_value = folder
            dump_params(logger, asdict(cfg))
            model = torch.nn.Linear(2, 1)
            with torch.no_grad():
                for epoch in range(1, 11):
                    model.bias.fill_(float("nan") if epoch == 3 else epoch)
                    score_history.save_numbered(root, epoch, model.state_dict)
            with self.assertRaisesRegex(ValueError, "Non-finite.*policy_3"):
                training_integrity.verify(cfg, logger, model)
            self.assertEqual(model.bias.item(), 10.)

    def test_invalid_checkpoint_only_flags(self):
        cfg = training_config(BC, "unused")
        cfg.checkpoint_only = True
        cfg.eval_attack = False
        for key, value in (("debug_eval", True), ("save_model", False), ("eval_attack", True)):
            with patch.object(cfg, key, value), self.assertRaisesRegex(ValueError, "Checkpoint-only"):
                training_integrity.preflight(cfg)

    def test_incomplete_run_fails_entry_point(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "policy_1.pth"):
            self.run_tiny(BC, Path(folder), damage=True)

    def test_invalid_plan_stops_before_data_access(self):
        for module in ALL:
            with self.subTest(algorithm=module.__name__), patch.object(module.gym, "make") as make:
                cfg = training_config(module, "unused")
                cfg.eval_every = 2
                with self.assertRaisesRegex(ValueError, "10 scheduled"):
                    module.train(cfg, Mock())
                make.assert_not_called()
                cfg.save_model = False
                training_integrity.preflight(cfg)
                training_integrity.verify(cfg, None, None)

    def test_default_schedules(self):
        for module in ALL:
            cfg = config_for(module, "unused")
            expected = range(10, 101, 10) if module in SEQUENCE else range(910, 1001, 10)
            self.assertEqual(score_history.schedule(cfg.num_epochs, cfg.eval_final, cfg.eval_every),
                             list(expected))


class CorruptOutputTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cfg = training_config(UDT, self.root)
        self.cfg.n_episodes = 2
        self.cfg.eval_attack = False
        self.logger = Mock()
        self.logger.get_dir.return_value = folder.name
        dump_params(self.logger, asdict(self.cfg))
        self.model = torch.nn.Linear(2, 1)
        for epoch in range(1, 11):
            with torch.no_grad():
                self.model.bias.fill_(epoch)
            score_history.training_eval(self.cfg, self.logger, epoch, self.evaluate, None, self.model,
                                        checkpoint=self.model.state_dict)
        self.first = self.root / "policy_1.pth"
        self.last = self.root / "policy_10.pth"
        self.details = self.root / "training_scores.jsonl"
        self.summary = self.root / "training_scores.csv"
        self.original_rows = self.details.read_text().splitlines()
        (self.root / "best_policy.pth").touch()
        (self.root / "final_policy.pth").touch()

    @staticmethod
    def evaluate(cfg, env, model, attacker):
        metrics = {}
        for target in cfg.target_returns:
            values = np.array([target, target + 2.])
            score_history.capture(cfg, target, values, values, values, values)
            for key in score_history.METRICS:
                metrics[f"eval/{target}_{key}"] = values.mean() if "_mean_" in key else values.std()
        return metrics

    def verify(self):
        original = {k: v.clone() for k, v in self.model.state_dict().items()}
        try:
            training_integrity.verify(self.cfg, self.logger, self.model)
        finally:
            for key, value in self.model.state_dict().items():
                self.assertTrue(torch.equal(original[key], value))

    def test_wrong_epoch_or_unreadable_checkpoint(self):
        self.verify()
        one, ten = self.first.read_bytes(), self.last.read_bytes()
        self.first.write_bytes(ten)
        self.last.write_bytes(one)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.verify()
        self.first.write_bytes(one)
        self.last.write_bytes(ten[:30])
        with self.assertRaisesRegex(ValueError, "Cannot load policy_10"):
            self.verify()
        torch.save(torch.nn.Linear(3, 1).state_dict(), self.last)
        with self.assertRaisesRegex(ValueError, "Cannot load policy_10"):
            self.verify()

    def test_unexpected_checkpoint(self):
        (self.root / "policy_11.pth").touch()
        with self.assertRaisesRegex(ValueError, "policy_11"):
            self.verify()

    def test_missing_duplicate_and_misaligned_rows(self):
        for path in (self.details, self.summary):
            rows = path.read_text().splitlines()
            for bad in (rows[:-1], rows[:-1] + rows[-2:-1], rows[:-2] + rows[-2:][::-1]):
                with self.subTest(path=path.name), self.assertRaises(ValueError):
                    path.write_text("\n".join(bad) + "\n")
                    self.verify()
            path.write_text("\n".join(rows) + "\n")
        self.verify()

    def test_params_and_recorded_seeds(self):
        params = self.root / "params.json"
        saved = json.loads(params.read_text())
        for key in ("seed", "corruption_seed"):
            params.write_text(json.dumps(dict(saved, **{key: "777"})))
            with self.assertRaisesRegex(ValueError, "params.json mismatch: " + key):
                self.verify()
        params.write_text(json.dumps(saved))
        for key in ("train_seed", "corruption_seed", "epoch", "target_return", "condition"):
            self.change_row(key, 777)
            with self.assertRaisesRegex(ValueError, "Unexpected " + key):
                self.verify()

    def change_row(self, key, value):
        # Tamper with both files identically so a CSV-to-JSONL comparison alone cannot pass.
        rows = self.original_rows.copy()
        row = json.loads(rows[0])
        row[key] = value
        rows[0] = json.dumps(row)
        self.details.write_text("\n".join(rows) + "\n")
        row.pop("episode_scores")
        with self.summary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
            for line in rows[1:]:
                rest = json.loads(line)
                rest.pop("episode_scores")
                writer.writerow(rest)

    def test_invalid_metrics_and_episodes(self):
        for key, value in (("reward_mean_raw", 0.), ("normalized_score_std_att", float("nan"))):
            self.change_row(key, value)
            with self.assertRaisesRegex(ValueError, "Inconsistent " + key):
                self.verify()
        one, two = json.loads(self.original_rows[0])["episode_scores"]
        for episodes in ([one], [one, one], [one, dict(two, reward_att=float("inf"))],
                         [one, dict(two, normalized_score_raw=0.)]):
            self.change_row("episode_scores", episodes)
            with self.assertRaises(ValueError):
                self.verify()


if __name__ == "__main__":
    unittest.main()
