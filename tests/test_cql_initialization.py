"""CPU-only CQL initialization checks with synthetic tensors and no training loop."""

import math
import unittest

import pyrallis
import torch
from torch import nn

from algos import CQL
from utils.networks import MLP


class CQLInitializationTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(2)

    def check_layers(self, policy, orthogonal, depth):
        # Replay the same draws to check every weight and bias, including untouched layers.
        dims = [3 if policy else 5, *([16] * depth), 4 if policy else 1]
        reference = MLP(dims)
        if orthogonal:
            for layer in reference.net:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
                    nn.init.zeros_(layer.bias)
        else:
            nn.init.xavier_uniform_(reference.net[-1].weight, gain=0.01)
        rng = torch.get_rng_state()

        torch.manual_seed(2)
        cls = CQL.TanhGaussianPolicy if policy else CQL.FullyConnectedQFunction
        network = cls(3, 2, 16, depth, orthogonal_init=orthogonal)
        actual = network.base_network if policy else network.network
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(list(actual.state_dict()), list(reference.state_dict()))
        for key, tensor in actual.state_dict().items():
            self.assertTrue(torch.equal(tensor, reference.state_dict()[key]), key)

    def test_nonorthogonal_policy(self):
        self.check_layers(policy=True, orthogonal=False, depth=2)

    def test_nonorthogonal_q_function(self):
        self.check_layers(policy=False, orthogonal=False, depth=3)

    def test_default_orthogonal_initialization(self):
        self.assertIs(CQL.TrainConfig().orthogonal_init, True)
        for policy in (True, False):
            with self.subTest(policy=policy):
                torch.manual_seed(2)
                self.check_layers(policy, orthogonal=True, depth=2)

    def test_cli_switch(self):
        for enabled in (True, False):
            cfg = pyrallis.parse(CQL.TrainConfig, args=[
                "--env", "hopper-medium-replay-v2", "--device", "cpu", "--use_wandb", "0",
                "--orthogonal_init", str(enabled),
            ])
            self.assertIs(cfg.orthogonal_init, enabled)
            for cls in (CQL.TanhGaussianPolicy, CQL.FullyConnectedQFunction):
                model = cls(3, 2, 16, 2, orthogonal_init=cfg.orthogonal_init)
                self.assertIs(model.orthogonal_init, enabled)

    def test_policy_and_twin_q_forward_backward(self):
        observations = torch.linspace(-0.5, 0.5, 12).reshape(4, 3)
        for enabled in (True, False):
            with self.subTest(orthogonal_init=enabled):
                actor = CQL.TanhGaussianPolicy(3, 2, 16, 2, orthogonal_init=enabled)
                critics = CQL.CriticFunctions(3, 2, 16, 2, orthogonal_init=enabled)
                actions, log_prob = actor(observations, deterministic=True)
                values = critics(observations, actions)
                self.assertEqual(actions.shape, (4, 2))
                self.assertEqual(log_prob.shape, (4,))
                self.assertEqual(values.shape, (4,))
                samples, log_probs = actor(observations, repeat=3)
                q1 = critics.critic_1(observations, samples)
                q2 = critics.critic_2(observations, samples)
                self.assertEqual(samples.shape, (4, 3, 2))
                self.assertEqual(log_probs.shape, (4, 3))
                self.assertEqual(q1.shape, (4, 3))
                self.assertTrue(torch.equal(critics(observations, samples), torch.min(q1, q2)))
                for output in (actions, log_prob, values, samples, log_probs, q1, q2):
                    self.assertTrue(torch.isfinite(output).all())
                (q1.mean() + q2.mean() + log_probs.mean()).backward()
                for model in (actor, critics):
                    for name, param in model.named_parameters():
                        self.assertIsNotNone(param.grad, name)
                        self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_constructor_defaults_and_state_dict_compatibility(self):
        for cls in (CQL.TanhGaussianPolicy, CQL.FullyConnectedQFunction, CQL.CriticFunctions):
            with self.subTest(network=cls.__name__):
                source = cls(3, 2, 16, 2, orthogonal_init=True)
                target = cls(3, 2, 16, 2)
                target.load_state_dict(source.state_dict(), strict=True)
                for key, tensor in source.state_dict().items():
                    self.assertTrue(torch.equal(tensor, target.state_dict()[key]), key)


if __name__ == "__main__":
    unittest.main()
