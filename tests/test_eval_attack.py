"""CPU regression checks for the evaluation switch. No dataset or weights needed."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from utils import dt_functions, dt_functions_UDT


class OneStepEnv:
    action_space = SimpleNamespace(low=np.array([-1.0]), high=np.array([1.0]))

    def reset(self):
        return np.array([0.25], dtype=np.float32)

    def step(self, action):
        self.action = action.item()
        return self.reset(), 1.0, True, {}


class ProbePolicy:
    state_dim = action_dim = episode_len = seq_len = 1

    def __call__(self, states, actions, returns, time_steps, **kwargs):
        self.observation = states.item()
        return (torch.full_like(actions, 0.25),)


class EvalAttackTest(unittest.TestCase):
    def check_switch(self, enabled, mode, external=False):
        for module in (dt_functions, dt_functions_UDT):
            for tag in ("obs", "act", "rew"):
                with self.subTest(module=module.__name__, tag=tag):
                    env, model = OneStepEnv(), ProbePolicy()
                    config = SimpleNamespace(
                        eval_attack=enabled, test_attack_mode=mode,
                        attack_state_std=[1.0], norm_state_mean=[0.0],
                        norm_state_std=[1.0], attack_act_std=[1.0],
                        attack_rew_std=1.0, reward_scale=1.0,
                    )
                    attacker = Mock() if external else None
                    if external:
                        getattr(attacker, "attack_" + tag).side_effect = lambda x: x + 0.5

                    # Force a burst on the first step so randomness cannot hide a leak.
                    name = "NSAOP" + tag.capitalize() + "Attacker"
                    with patch.object(module, name, wraps=getattr(module, name)) as ctor, \
                            patch.object(np.random, "rand", return_value=0.0):
                        att, raw, steps = module.eval_rollout(
                            model, env, target_return=2.0, config=config,
                            eval_attacker=attacker, eval_attack_tag=tag,
                            eval_corruption_rate=1.0, device="cpu",
                        )

                    self.assertEqual(ctor.call_count, int(enabled and mode == "nsaop"))
                    if external:
                        self.assertEqual(bool(attacker.method_calls), enabled)
                    self.assertEqual((raw, steps), (1.0, 1))
                    actual = {"obs": model.observation, "act": env.action, "rew": att}
                    expected = {"obs": 0.25, "act": 0.25, "rew": 1.0}
                    if enabled:
                        if external:
                            expected[tag] += 0.5
                        else:
                            # First drift step at unit scale and momentum 0.85.
                            expected[tag] += -0.15 if tag == "rew" else 0.15
                    for key in expected:
                        self.assertAlmostEqual(actual[key], expected[key], msg=key)

    def test_clean(self):
        self.check_switch(False, "")

    def test_disabled_with_nsaop_selected(self):
        self.check_switch(False, "nsaop")

    def test_enabled_with_nsaop_selected(self):
        self.check_switch(True, "nsaop")

    def test_disabled_with_external_attacker(self):
        self.check_switch(False, "", external=True)

    def test_enabled_with_external_attacker(self):
        self.check_switch(True, "", external=True)


if __name__ == "__main__":
    unittest.main()
