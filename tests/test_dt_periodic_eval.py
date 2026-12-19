"""Exercise DT and RDT periodic evaluation on synthetic CPU batches."""

import io
import json
import random
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from algos import DT, RDT

if __package__:
    from .test_fixed_eval import TinyEnv
else:
    from test_fixed_eval import TinyEnv


class PeriodicEvalTest(unittest.TestCase):
    def check_run(self, module, condition, expected_reward):
        pointwise = condition in ("random", "adversarial")
        cfg = module.TrainConfig(
            env="door-expert-v0", device="cpu", use_wandb=0, save_model=False,
            seed=2, corruption_seed=13, corruption_tag="rew",
            corruption_mode=condition if pointwise else "random",
            eval_attack=condition != "clean", test_attack_mode="nsaop" if condition == "drift" else "",
            n_episodes=1, num_epochs=10, num_updates_on_epoch=1, eval_every=5,
            batch_size=1, seq_len=2, episode_len=3, num_layers=1, num_heads=1, embedding_dim=16,
        )
        if module is RDT:
            cfg.correct_thershold = None
        dataset = Mock(dataset=[{}], state_mean=np.zeros(3), state_std=np.ones(3),
                       act_std=np.ones(2), rew_std=1.)
        dataset.get_batch.return_value = (
            torch.zeros(1, 2, 3), torch.zeros(1, 2, 2), torch.ones(1, 2, 1),
            torch.ones(1, 2, 1), torch.arange(2).view(1, 2), torch.ones(1, 2),
            torch.zeros(1, 2), torch.zeros(1, dtype=torch.long),
        )

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            logger = Mock()
            logger.get_dir.return_value = folder
            stack.enter_context(patch.object(module.gym, "make", return_value=TinyEnv()))
            stack.enter_context(patch.object(module.dt_func, "SequenceDataset", return_value=dataset))
            stack.enter_context(patch.object(module.func, "get_state_std",
                                             return_value=(np.ones(3), np.ones(2), 1., -2.)))
            # Reward attacks do not use the IQL policy. Keep the real attack and rollout code.
            stack.enter_context(patch.object(module.Evaluation_Attacker, "load_model"))
            stack.enter_context(patch.object(np.random, "rand", return_value=0.))
            stack.enter_context(patch.object(random, "normalvariate", return_value=1.5))
            evaluate = stack.enter_context(patch.object(module.dt_func, "eval_fn",
                                                        wraps=module.dt_func.eval_fn))
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                module.train(cfg, logger)

            self.assertEqual(evaluate.call_count, 2)
            for call in evaluate.call_args_list:
                attacker = call.args[3]
                if pointwise:
                    self.assertIsNotNone(attacker)
                    self.assertEqual(attacker.attack_mode, condition)
                else:
                    self.assertIsNone(attacker)

            path = Path(folder) / "training_scores.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertCountEqual([(r["epoch"], r["target_return"]) for r in rows],
                                  [(e, t) for e in (5, 10) for t in cfg.target_returns])
            for row in rows:
                self.assertEqual(row["condition"], condition)
                self.assertEqual((row["train_seed"], row["corruption_seed"]), (2, 13))
                episode, = row["episode_scores"]
                self.assertAlmostEqual(episode["reward_raw"], 1.)
                self.assertAlmostEqual(episode["reward_att"], expected_reward)
                self.assertAlmostEqual(row["reward_mean_att"], expected_reward)

    def test_periodic_evaluation(self):
        for module in (DT, RDT):
            for condition, reward in (("clean", 1.), ("random", 1.5),
                                      ("adversarial", -2.), ("drift", 0.85)):
                with self.subTest(algorithm=module.__name__, condition=condition):
                    self.check_run(module, condition, reward)


if __name__ == "__main__":
    unittest.main()
