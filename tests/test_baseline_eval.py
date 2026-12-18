"""CPU smoke tests through the six baseline test() entry points, with synthetic I/O."""

import io
import random
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from algos import BC, RBC, CQL, RIQL, UWMSG, DeFog
from utils import functions as func
from utils.attack import Evaluation_Attacker


POLICIES = {
    BC: "DeterministicPolicy",
    RBC: "DeterministicPolicy",
    CQL: "TanhGaussianPolicy",
    RIQL: "DeterministicPolicy",
    UWMSG: "Actor",
    DeFog: "DecisionTransformer",
}


class OneStepEnv:
    observation_space = SimpleNamespace(shape=(1,))
    action_space = SimpleNamespace(shape=(1,), low=np.array([-1.]), high=np.array([1.]))

    def seed(self, seed):
        pass

    def reset(self):
        return np.array([0.25], dtype=np.float32)

    def step(self, action):
        assert action.shape == (1,), action.shape
        self.action = action.item()
        return self.reset(), 1.0, True, {}

    def get_normalized_score(self, rewards):
        return rewards / 2.0


class Probe(torch.nn.Module):
    state_dim = action_dim = context_len = max_timestep = 1

    def act(self, state, device):
        self.observation = state.item()
        return np.array([0.25], dtype=np.float32)

    def forward(self, states, actions, *args):
        self.observation = states.item()
        return None, torch.full_like(actions, 0.25), None


class BaselineEvalTest(unittest.TestCase):
    def run_case(self, module, tag, enabled, mode):
        env, policy, logger = OneStepEnv(), Probe(), Mock()
        config = module.TrainConfig(
            env="hopper-medium-replay-v2", corruption_mode="random", corruption_tag=tag,
            device="cpu", eval_only=True, eval_attack=enabled, test_attack_mode=mode,
        )
        config.deterministic = True
        config.eval_episodes = config.n_episodes = 1
        config.normalize = config.normalize_reward = False
        config.eval_corruption_rate = 1.0
        data = {k: np.zeros((2, 1), np.float32)
                for k in ("observations", "next_observations", "actions", "rewards")}
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            out = Path(tmp) / "runs" / "policy" / "eval"
            out.mkdir(parents=True)
            logger.get_dir.return_value = str(out)
            config.checkpoint_dir = str(out.parent)
            (out.parent / "policy_1.pth").touch()

            def load(path, **kwargs):
                if str(path).endswith(".pth"):
                    return {} if module is DeFog else {"actor": {}}
                return data

            def mock(obj, name, **kwargs):
                return stack.enter_context(patch.object(obj, name, **kwargs))

            mock(module.gym, "make", return_value=env)
            mock(module, POLICIES[module], return_value=policy)
            mock(torch, "load", side_effect=load)
            mock(module, "attack_dataset", return_value=(data, []))
            mock(module.d4rl, "qlearning_dataset", return_value=data, create=True)
            mock(func, "get_state_std", return_value=(np.ones(1), np.ones(1), 1., 0.))
            mock(func, "wrap_env", return_value=env)
            mock(RIQL, "wrap_env", return_value=env)
            mock(DeFog, "SequenceBuffer", return_value=SimpleNamespace(
                actions=data["actions"], state_mean=np.zeros(1), state_std=np.ones(1)))
            mock(module, "trange", side_effect=lambda n, **kw: range(n))
            mock(func, "trange", side_effect=lambda n, **kw: range(n))
            # Force both the initial drift burst and the pointwise trigger.
            mock(np.random, "rand", return_value=0.0)
            mock(Evaluation_Attacker, "sample_random", return_value=torch.tensor([[0.5]]))
            mock(random, "normalvariate", return_value=1.5)
            with redirect_stdout(io.StringIO()):
                module.test(config, logger)
            scores = dict(call.args for call in logger.record.call_args_list)
            prefix = "eval/"
            if module is DeFog:
                prefix += str(config.target_returns[0]) + "_"
            expected = {"obs": 0.25, "act": 0.25, "rew": 1.0}
            if enabled:
                delta = (-0.15 if tag == "rew" else 0.15) if mode == "nsaop" else 0.5
                expected[tag] += delta
            self.assertAlmostEqual(policy.observation, expected["obs"])
            self.assertAlmostEqual(env.action, expected["act"])
            self.assertAlmostEqual(scores[prefix + "reward_mean_att"], expected["rew"])
            self.assertEqual(scores[prefix + "reward_mean_raw"], 1.0)
            self.assertAlmostEqual(scores[prefix + "normalized_score_mean_att"],
                                   50.0 * expected["rew"])
            self.assertEqual(scores[prefix + "normalized_score_mean_raw"], 50.0)
            self.assertTrue((out / "best_score.txt").is_file())

    def check_modes(self, enabled, mode):
        for module in POLICIES:
            for tag in ("obs", "act", "rew"):
                with self.subTest(algorithm=module.__name__, tag=tag):
                    self.run_case(module, tag, enabled, mode)

    def test_clean(self):
        self.check_modes(False, "")

    def test_disabled_with_drift_selected(self):
        self.check_modes(False, "nsaop")

    def test_enabled_drift(self):
        self.check_modes(True, "nsaop")

    def test_enabled_pointwise(self):
        self.check_modes(True, "")

    def test_raw_metrics_remain_compatible(self):
        config = SimpleNamespace(seed=0, device="cpu", eval_episodes=2, corruption_tag="rew",
                                 eval_corruption_rate=1.0, eval_attack=True, test_attack_mode="")
        env, actor, attacker = OneStepEnv(), Probe(), Mock()
        attacker.attack_rew.side_effect = [1.5, 2.5]
        with patch.object(func, "trange", range):
            scores = func.eval(config, env, actor, attacker)
            raw = func.eval_actor(env, actor, device="cpu", n_episodes=2, seed=0)
        np.testing.assert_array_equal(raw, [1.0, 1.0])
        for key, original, attacked in (
            ("reward_mean", 1., 2.), ("reward_std", 0., 0.5),
            ("normalized_score_mean", 50., 100.), ("normalized_score_std", 0., 25.),
        ):
            self.assertEqual(scores["eval/" + key], original)
            self.assertEqual(scores["eval/" + key + "_raw"], original)
            self.assertEqual(scores["eval/" + key + "_att"], attacked)

    def test_disabled_ignores_injected_attacker(self):
        config = DeFog.TrainConfig(env="hopper-medium-replay-v2", corruption_tag="rew",
                                   corruption_mode="adversarial", device="cpu",
                                   eval_attack=False, test_attack_mode="nsaop")
        config.eval_episodes = config.n_episodes = 1
        config.eval_corruption_rate = 1.0
        env, actor, attacker = OneStepEnv(), Probe(), Mock()
        with patch.object(func, "trange", range), patch.object(DeFog, "trange", lambda n, **kw: range(n)):
            self.assertIsNone(func.make_eval_attacker(config, env, 0.0))
            self.assertEqual(BC.eval_actor_nsaop(config, env, actor)["eval/reward_mean_att"], 1.)
            for mode in ("", "nsaop"):
                config.test_attack_mode = mode
                self.assertEqual(func.eval(config, env, actor, attacker)["eval/reward_mean_att"], 1.)
                scores = DeFog.eval_fn(config, env, actor, attacker)
                for target in config.target_returns:
                    self.assertEqual(scores[f"eval/{target}_reward_mean_att"], 1.)
        self.assertEqual(attacker.method_calls, [])

    def test_drift_resets_and_excludes_pointwise(self):
        config = DeFog.TrainConfig(env="hopper-medium-replay-v2", corruption_tag="rew",
                                   corruption_mode="adversarial", device="cpu",
                                   eval_attack=True, test_attack_mode="nsaop")
        config.eval_episodes = config.n_episodes = 2
        config.eval_corruption_rate = 0.0
        config.attack_rew_std = 1.0
        env, actor, attacker = OneStepEnv(), Probe(), Mock()
        with patch.object(func, "trange", range), patch.object(DeFog, "trange", lambda n, **kw: range(n)), \
                patch.object(np.random, "rand", return_value=0.0):
            self.assertIsNone(func.make_eval_attacker(config, env, 0.0))
            scores = func.eval(config, env, actor, attacker)
            self.assertAlmostEqual(scores["eval/reward_mean_att"], 0.85)
            self.assertEqual(scores["eval/reward_std_att"], 0.0)
            scores = DeFog.eval_fn(config, env, actor, attacker)
            for target in config.target_returns:
                self.assertAlmostEqual(scores[f"eval/{target}_reward_mean_att"], 0.85)
                self.assertEqual(scores[f"eval/{target}_reward_std_att"], 0.0)
        self.assertEqual(attacker.method_calls, [])
