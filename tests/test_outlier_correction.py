"""Synthetic CPU checks of UDT and RDT correction and subsequent sampling."""

import io
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

import numpy as np
import torch

from algos import RDT, UDT
from utils.run_mean_std import RunningMeanStd

if __package__:
    from .test_fixed_eval import TinyEnv
else:
    from test_fixed_eval import TinyEnv


def config(module, tag="rew", env="hopper-medium-replay-v2"):
    cfg = module.TrainConfig(
        env=env, device="cpu", use_wandb=0, save_model=False, eval_attack=False,
        seed=2, corruption_seed=13, corruption_mode="random", corruption_tag=tag,
        num_epochs=51, num_updates_on_epoch=3, eval_every=1000, correct_freq=2,
        batch_size=1, seq_len=3, episode_len=4, num_layers=1, num_heads=1, embedding_dim=16,
    )
    cfg.state_dim, cfg.action_dim, cfg.action_range = 3, 2, [-1., 1.]
    return cfg


def dataset(module, cfg):
    trajectories = [
        dict(observations=np.zeros((3, 3), np.float32), actions=np.zeros((3, 2), np.float32),
             rewards=np.array([1, 2, 3], np.float32), returns=np.array([6, 5, 3], np.float32),
             attack_mask=np.array([-1, 1, -1], np.float32)) for _ in range(2)
    ]
    info = dict(obs_mean=np.zeros(3), obs_std=np.ones(3), act_std=np.ones(2),
                rew_std=1., traj_lens=np.array([3, 3]))
    with patch.object(module.dt_func, "load_d4rl_trajectories", return_value=(trajectories, info)):
        return module.dt_func.SequenceDataset(cfg)


def sample(ds, recalculate):
    with patch.object(np.random, "choice", return_value=[1]), patch.object(np.random, "randint", return_value=0):
        return ds.get_batch(1, recalculate)


def action_batch():
    predicted = torch.tensor([[[0., 0.], [3., 0.], [99., 0.]], [[0., 0.], [0., 0.], [0., 0.]]])
    return dict(actions=(predicted, torch.zeros_like(predicted)), rewards=None,
                mask=torch.tensor([[1, 1, 0], [1, 1, 1]]),
                attack_mask=torch.tensor([[[-1], [1], [1]], [[1], [-1], [-1]]]),
                time_steps=torch.tensor([[5, 6, 7], [1, 2, 3]]), traj_indexs=torch.tensor([4, 2]))


class CorrectionTest(unittest.TestCase):
    def test_rdt_original_reward_writeback(self):
        # Lock the benchmark baseline to the direct write used before TRAIN-011.
        for env, scale in (("hopper-medium-replay-v2", .001), ("door-expert-v0", 1.)):
            with self.subTest(env=env):
                ds = dataset(RDT, config(RDT, env=env))
                self.assertEqual(ds.reward_scale, scale)
                prediction = np.array([[7 * scale]], np.float32)
                ds.correct([1], [1], prediction, "rewards")
                stored = prediction[0, 0]
                np.testing.assert_array_equal(ds.dataset[1]["rewards"], [1, stored, 3])
                batch = sample(ds, recalculate=True)
                np.testing.assert_allclose(batch[3][0, :, 0], np.array([1, stored, 3]) * scale)
                expected = RDT.dt_func.discounted_cumsum(ds.dataset[1]["rewards"], 1.)
                np.testing.assert_allclose(batch[2][0, :, 0], expected * scale)
                np.testing.assert_array_equal(ds.dataset[0]["rewards"], [1, 2, 3])
                np.testing.assert_array_equal(ds.dataset[1]["attack_mask"], [-1, 1, -1])

    def test_udt_reward_units_and_both_return_paths(self):
        for env, scale in (("hopper-medium-replay-v2", .001), ("kitchen-mixed-v0", 1.),
                           ("door-expert-v0", 1.)):
            with self.subTest(env=env):
                ds = dataset(UDT, config(UDT, env=env))
                self.assertEqual(ds.reward_scale, scale)
                ds.correct([1], [1], np.array([[7 * scale]], np.float32), "rewards")
                np.testing.assert_allclose(ds.dataset[1]["rewards"], [1, 7, 3])
                np.testing.assert_allclose(ds.dataset[1]["returns"], [11, 10, 3])
                for recalculate in (False, True):
                    batch = sample(ds, recalculate)
                    np.testing.assert_allclose(batch[3][0, :, 0], np.array([1, 7, 3]) * scale)
                    np.testing.assert_allclose(batch[2][0, :, 0], np.array([11, 10, 3]) * scale)
                np.testing.assert_array_equal(ds.dataset[0]["returns"], [6, 5, 3])
                np.testing.assert_array_equal(ds.dataset[1]["attack_mask"], [-1, 1, -1])

    def test_udt_overlapping_windows_and_action_isolation(self):
        ds = dataset(UDT, config(UDT, env="door-expert-v0"))
        ds.correct([1], [1], np.array([[.25, -.5]]), "actions")
        np.testing.assert_array_equal(ds.dataset[1]["actions"], [[0, 0], [.25, -.5], [0, 0]])
        np.testing.assert_array_equal(ds.dataset[1]["returns"], [6, 5, 3])
        ds.correct([1, 0, 1, 1], [2, 0, 1, 2], np.array([[8], [-1], [4], [5]], np.float32), "rewards")
        np.testing.assert_array_equal(ds.dataset[1]["returns"], [10, 9, 5])
        np.testing.assert_array_equal(ds.dataset[0]["returns"], [4, 5, 3])
        np.testing.assert_array_equal(ds.dataset[1]["actions"][1], [.25, -.5])

    def test_udt_valid_indices_and_label_independence(self):
        for flip in (False, True):
            with self.subTest(flip=flip):
                batch = action_batch()
                if flip:
                    batch["attack_mask"].neg_()
                dist = RunningMeanStd(thershold=6.)
                info, metrics = UDT.correct_outliers(config(UDT, "act"), batch, (dist, None), True)
                self.assertEqual(set(info), {"actions"})
                self.assertEqual(info["actions"]["traj_indexs"], [4])
                self.assertEqual(info["actions"]["time_steps"], [6])
                np.testing.assert_array_equal(info["actions"]["correct_data"], [[3., 0.]])
                self.assertEqual(dist.count, 5)
                self.assertAlmostEqual(dist.mean, 9 / 5, places=5)
                self.assertEqual(metrics["actions/correct_num"], int(not flip))

    def test_warmup_only_updates_valid_statistics(self):
        for module in UDT, RDT:
            with self.subTest(module=module.__name__):
                dist = RunningMeanStd(thershold=6.)
                result = module.correct_outliers(config(module, "act"), action_batch(), (dist, None), False)
                self.assertEqual(result, ({}, {}))
                self.assertEqual(dist.count, 5)
                self.assertAlmostEqual(dist.mean, 1.8, places=5)

    def test_udt_precision_and_recall(self):
        batch = action_batch()
        batch["actions"][0][0, 2].zero_()
        batch["attack_mask"][0, 2] = 0
        _, metrics = UDT.correct_outliers(
            config(UDT, "act"), batch, (RunningMeanStd(thershold=6.), None), True
        )
        self.assertEqual(metrics["actions/outlier_num"], 1)
        self.assertEqual(metrics["actions/correct_precision"], 1.)
        self.assertEqual(metrics["actions/correct_recall"], .5)

    def test_udt_threshold_zero_variance_and_empty_mask(self):
        with np.errstate(divide="raise", invalid="raise"):
            dist = RunningMeanStd(thershold=9.)
            cfg = config(UDT, "act")
            info, _ = UDT.correct_outliers(cfg, action_batch(), (dist, None), True)
            self.assertEqual(info["actions"]["time_steps"], [])  # Strictly above threshold.
            dist = RunningMeanStd(std=0.)
            info, _ = UDT.correct_outliers(cfg, action_batch(), (dist, None), True)
            self.assertEqual(info["actions"]["time_steps"], [6])
            before = (dist.count, dist.mean, dist.var)
            empty = action_batch()
            empty["mask"].zero_()
            info, metrics = UDT.correct_outliers(cfg, empty, (dist, None), True)
            self.assertEqual(info["actions"]["time_steps"], [])
            self.assertEqual(metrics["actions/correct_precision"], 0.)
            self.assertEqual(metrics["actions/correct_recall"], 0.)
            self.assertEqual(before, (dist.count, dist.mean, dist.var))

    def test_epoch_boundary_in_real_loops(self):
        # Run only epochs 50 and 51. The second trajectory has one large error.
        for module in UDT, RDT:
            for tag in ("act", "rew", "obs"):
                with self.subTest(module=module.__name__, tag=tag), ExitStack() as stack:
                    cfg = config(module, tag)
                    self.assertEqual((cfg.correct_start, cfg.correct_freq), (50, 2))
                    ds = dataset(module, cfg)
                    traj = ds.dataset[1]
                    traj["actions"][1] = 20.
                    traj["rewards"][1] = 20000.
                    traj["returns"][:] = [20004., 20003., 3.]

                    def steps(*args, desc, **kwargs):
                        return range(50, 52) if desc == "Training" else range(*args)

                    stack.enter_context(patch.object(module, "trange", steps))
                    stack.enter_context(patch.object(module.gym, "make", return_value=TinyEnv()))
                    stack.enter_context(patch.object(module.func, "get_state_std",
                                                     return_value=(np.ones(3), np.ones(2), 1., -2.)))
                    stack.enter_context(patch.object(module.dt_func, "SequenceDataset", return_value=ds))
                    stack.enter_context(patch.object(np.random, "choice", side_effect=[[0]] * 3 + [[1]] * 3))
                    stack.enter_context(patch.object(np.random, "randint", return_value=0))
                    detect = stack.enter_context(patch.object(module, "correct_outliers", wraps=module.correct_outliers))
                    write = stack.enter_context(patch.object(ds, "correct", wraps=ds.correct))
                    batches = stack.enter_context(patch.object(ds, "get_batch", wraps=ds.get_batch))
                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        module.train(cfg, Mock())
                    if tag == "obs":
                        detect.assert_not_called()
                        write.assert_not_called()
                    else:
                        self.assertEqual([c.kwargs["correct"] for c in detect.call_args_list],
                                         [False, False, False, True, False, True])
                        self.assertEqual(write.call_count, 2)
                        ids, times, values, field = write.call_args_list[0].args
                        self.assertEqual(field, "actions" if tag == "act" else "rewards")
                        self.assertIn(1, times)
                        self.assertEqual(ids, [1] * len(times))
                        self.assertTrue(np.isfinite(values).all())
                    if tag == "rew":
                        self.assertNotEqual(traj["rewards"][1], 20000.)
                        if module is UDT:
                            np.testing.assert_allclose(traj["returns"], module.dt_func.discounted_cumsum(
                                traj["rewards"], gamma=1.))
                        else:
                            # RDT requests fresh RTGs on the batch after each reward correction.
                            self.assertEqual([c.args[1] for c in batches.call_args_list],
                                             [False, False, False, False, True, False])
                    else:
                        np.testing.assert_array_equal(traj["returns"], [20004., 20003., 3.])
                    if tag == "act":
                        self.assertFalse(np.all(traj["actions"][1] == 20.))
                    else:
                        np.testing.assert_array_equal(traj["actions"][1], [20., 20.])
                    self.assertEqual(cfg.recalculate_return, module is RDT and tag == "rew")


if __name__ == "__main__":
    unittest.main()
