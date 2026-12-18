"""Real, tiny untrained policies in a synthetic one-step Gym environment."""

import hashlib
import io
import json
import random
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gym
import numpy as np
import pyrallis
import torch

from algos import BC, RBC, CQL, RIQL, UWMSG, DT, RDT, UDT, DeFog
from utils import fixed_eval, functions as func
from utils.networks import Scalar


SEQUENCE = (DT, RDT, UDT, DeFog)
ALL = (BC, RBC, CQL, RIQL, UWMSG) + SEQUENCE


class TinyEnv(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-1., 1., shape=(3,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., shape=(2,), dtype=np.float32)
        self.starts = []

    def seed(self, seed):
        self.current_seed = seed

    def reset(self, **kwargs):
        self.starts.append((self.current_seed, random.random(), torch.rand(1).item()))
        return np.full(3, 0.25, np.float32)

    def step(self, action):
        if action.shape != (2,) or not np.isfinite(action).all():
            raise AssertionError("Invalid action")
        return np.zeros(3, np.float32), 1.0, True, {}

    def get_normalized_score(self, rewards):
        return rewards / 2.0


def config_for(module, root):
    args = ["--eval_only", "True", "--checkpoint_dir", str(root), "--eval_epoch", "20",
            "--seed", "2", "--eval_seed", "7", "--device", "cpu",
            "--env", "hopper-medium-replay-v2", "--corruption_mode", "random",
            "--corruption_tag", "rew", "--eval_attack", "True", "--test_attack_mode", "nsaop"]
    if module in SEQUENCE:
        args.extend(["--eval_target_return", "1800", "--n_episodes", "1",
                     "--num_layers", "1", "--num_heads", "1", "--embedding_dim", "16",
                     "--episode_len", "3", "--seq_len", "2"])
    else:
        args.extend(["--eval_episodes", "1", "--hidden_dim", "16", "--n_hidden", "2"])
    return pyrallis.parse(config_class=module.TrainConfig, args=args)


def fixture_state(module, config, dataset):
    if module in SEQUENCE:
        config.state_dim, config.action_dim = 3, 2
        if module is DeFog:
            return module._make_eval_model(config, TinyEnv(), dataset).state_dict()
        return module.set_model(config).state_dict()
    if module is CQL:
        actor = CQL.TanhGaussianPolicy(3, 2, 16, 2, orthogonal_init=config.orthogonal_init)
        return {"actor": actor.state_dict(), "sac_log_alpha": Scalar(0.), "cql_log_alpha": Scalar(1.)}
    if module is UWMSG:
        actor = UWMSG.Actor(3, 2, 16, 2)
    elif module is RIQL:
        actor = RIQL.DeterministicPolicy(3, 2, 1., 16, 2, config.actor_dropout)
    else:
        actor = module.DeterministicPolicy(3, 2, 1., 16, 2)
    return {"actor": actor.state_dict()}


class FixedEvalTest(unittest.TestCase):
    def run_case(self, module, condition):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root, env = Path(folder), TinyEnv()
            cfg = config_for(module, root)
            cfg.eval_attack = condition != "clean"
            if condition == "pointwise":
                cfg.test_attack_mode = ""
            cfg.eval_corruption_rate = 1.0
            data = {k: np.zeros((2, size), np.float32) for k, size in
                    (("observations", 3), ("next_observations", 3), ("actions", 2), ("rewards", 1))}
            dataset = SimpleNamespace(dataset=[{}], actions=data["actions"], state_mean=np.zeros(3),
                                      state_std=np.ones(3), act_std=np.ones(2), rew_std=1.)
            path = root / "policy_20.pth"
            torch.save(fixture_state(module, cfg, dataset), path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            (root / "policy_10.pth").write_bytes(b"invalid distractor")
            (root / "best_policy.pth").touch()
            previous = root / "eval_attack" / "best_score.txt"
            previous.parent.mkdir()
            previous.write_text("keep")
            (root / "params.json").write_text(json.dumps({"seed": "2", "alg_type": cfg.alg_type}))

            loads, load = [], torch.load

            def load_fixture(source, **kw):
                if isinstance(source, str) and source.endswith(".pt"):
                    return data
                loads.append(Path(source.name))
                return load(source, **kw)

            def mock(obj, name, **kw):
                return stack.enter_context(patch.object(obj, name, **kw))

            mock(torch, "load", side_effect=load_fixture)
            mock(gym, "make", return_value=env)
            mock(func, "get_state_std", return_value=(np.ones(3), np.ones(2), 1., 0.))
            mock(random, "normalvariate", return_value=1.5)
            if module is DeFog:
                mock(module, "SequenceBuffer", return_value=dataset)
            elif module in SEQUENCE:
                mock(module.dt_func, "SequenceDataset", return_value=dataset)
            else:
                mock(module, "attack_dataset", return_value=(data, []))
                mock(module.d4rl, "qlearning_dataset", return_value=data, create=True)
            mock(module, "train", side_effect=AssertionError("unexpected training"))
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                result = module.main.__wrapped__(cfg)

            self.assertEqual(loads, [path])
            self.assertEqual(result["sha256"], digest)
            self.assertEqual((result["epoch"], result["train_seed"], result["eval_seed"]), (20, 2, 7))
            self.assertEqual(result["target_return"], 1800 if module in SEQUENCE else None)
            self.assertEqual(previous.read_text(), "keep")
            self.assertEqual(cfg.seed, 2)
            outputs = list((root / "fixed_eval").glob("*/result.json"))
            self.assertEqual(len(outputs), 1)
            self.assertEqual(json.loads(outputs[0].read_text()), result)
            self.assertFalse(list(outputs[0].parent.glob("best*")))
            self.assertEqual(set(result["scores"]), {"clean", condition})
            self.assertEqual(len(env.starts), len(result["scores"]))
            self.assertEqual(env.starts[0][0], 7)
            self.assertEqual(env.starts[0], env.starts[-1])
            for name, scores in result["scores"].items():
                self.assertAlmostEqual(scores["normalized_score_mean_raw"], 50.)
                # Seed 7 triggers a drift burst on the first step.
                reward = {"clean": 1., "nsaop": 0.85, "pointwise": 1.5}[name]
                self.assertAlmostEqual(scores["reward_mean_att"], reward)

    def test_drift_pair(self):
        for module in ALL:
            with self.subTest(algorithm=module.__name__):
                self.run_case(module, "nsaop")

    def test_pointwise_pair(self):
        for module in ALL:
            with self.subTest(algorithm=module.__name__):
                self.run_case(module, "pointwise")

    def test_clean_only(self):
        for module in ALL:
            with self.subTest(algorithm=module.__name__):
                self.run_case(module, "clean")

    def test_cql_legacy_torch_load_scope(self):
        original = list(torch.serialization.get_safe_globals())
        with patch.object(torch.serialization, "safe_globals", None, create=True):
            self.run_case(CQL, "nsaop")
            self.assertCountEqual(torch.serialization.get_safe_globals(), original)
            with self.assertRaises(RuntimeError), fixed_eval._cql_globals():
                raise RuntimeError("simulated load failure")
            self.assertCountEqual(torch.serialization.get_safe_globals(), original)

    def test_fixed_target_and_default_eval_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = config_for(UDT, folder)
            cfg.eval_seed = None
            original_targets = list(cfg.target_returns)
            model = torch.nn.Linear(1, 1)
            torch.save(model.state_dict(), Path(folder) / "policy_20.pth")
            seen = []

            def evaluate(config, env, policy, attacker):
                seen.append((config.seed, env.current_seed, config.target_returns, policy.training))
                return {f"eval/1800.0_{metric}_{stat}_{kind}": 1.
                        for metric in ("reward", "normalized_score")
                        for stat in ("mean", "std") for kind in ("att", "raw")}

            result = fixed_eval.evaluate(cfg, TinyEnv(), model, None, evaluate)
            self.assertEqual(seen, [(2, 2, (1800.,), False)] * 2)
            self.assertEqual(list(cfg.target_returns), original_targets)
            self.assertEqual(result["eval_seed"], 2)

    def test_reject_invalid_requests_before_io(self):
        with tempfile.TemporaryDirectory() as root:
            for changes in (dict(eval_only=False), dict(eval_epoch=0), dict(eval_epoch=None),
                            dict(eval_target_return=None), dict(eval_target_return=float("nan")),
                            dict(eval_seed=-1), dict(test_attack_mode="typo")):
                with self.subTest(changes=changes):
                    cfg = config_for(UDT, root)
                    vars(cfg).update(changes)
                    with self.assertRaises(ValueError):
                        UDT.main.__wrapped__(cfg)
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_missing_checkpoint_and_mismatched_training_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = config_for(UDT, root)
            (root / "policy_10.pth").touch()
            with self.assertRaises(FileNotFoundError):
                UDT.main.__wrapped__(cfg)
            (root / "policy_20.pth").touch()
            for k, v in (("seed", "9"), ("use_gating", "False"), ("env", "wrong")):
                (root / "params.json").write_text(json.dumps({k: v}))
                with self.assertRaisesRegex(ValueError, k):
                    UDT.main.__wrapped__(cfg)
            self.assertFalse((root / "fixed_eval").exists())

    def test_strict_load_and_output_isolation(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            cfg = config_for(DT, root)
            torch.save({"wrong_key": torch.zeros(1)}, root / "policy_20.pth")
            with self.assertRaises(RuntimeError):
                fixed_eval.evaluate(cfg, TinyEnv(), torch.nn.Linear(1, 1), None, None)
            for i in range(2):
                fixed_eval.run(cfg, lambda config, logger: {"run": i})
            with self.assertRaises(ValueError):
                fixed_eval.run(cfg, lambda config, logger: {"run": float("nan")})
            files = list((root / "fixed_eval").glob("*/result.json"))
            self.assertEqual(sorted(json.loads(p.read_text())["run"] for p in files), [0, 1])
