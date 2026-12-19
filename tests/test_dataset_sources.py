"""CPU checks for dataset selection and row order, without real D4RL data."""

import tempfile
import unittest
from collections import Counter
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gym
import numpy as np
import torch

from utils import functions as func

if __package__:
    from .test_fixed_eval import ALL, SEQUENCE, TinyEnv
else:
    from test_fixed_eval import ALL, SEQUENCE, TinyEnv


RATIOS = {
    "halfcheetah-medium-replay-v2": 0.1,
    "hopper-medium-replay-v2": 0.1,
    "walker2d-medium-replay-v2": 0.1,
    "door-expert-v0": 0.01,
    "hammer-expert-v0": 0.01,
    "relocate-expert-v0": 0.01,
    "kitchen-complete-v0": 1.0,
    "kitchen-mixed-v0": 1.0,
    "kitchen-partial-v0": 1.0,
}
ROOT = Path("synthetic-data")


def fixture(reverse=False):
    # The alternative Kitchen PT contains the same two episodes in reverse order.
    x = np.array([1, 2, 3, 4] if not reverse else [3, 4, 1, 2], dtype=np.float32)
    return dict(observations=np.repeat(x[:, None], 3, axis=1),
                actions=np.repeat(x[:, None], 2, axis=1), rewards=x,
                terminals=x == 2, timeouts=x == 4)


class BeforeCorruption(Exception):
    """Stop at the first attack call, before cache I/O or training."""


class DatasetSourceTest(unittest.TestCase):
    def test_training_evaluation_and_reference_grid(self):
        reads, errors = [], Counter()
        env = TinyEnv()

        def read(path, **kwargs):
            reads.append(Path(path))
            return fixture()

        def stop(config, data, logger):
            self.assertEqual(data["rewards"].tolist(), [1, 2, 3, 4])
            raise BeforeCorruption

        env.get_dataset = lambda h5path: read(h5path)
        cases = 0
        with patch.object(gym, "make", return_value=env), patch.object(torch, "load", read), \
                patch.object(func, "set_seed"):
            for module, name, mode, tag in product(
                ALL, RATIOS, ("random", "adversarial"), ("obs", "act", "rew")
            ):
                cases += 1
                ratio = RATIOS[name]
                expected = (ROOT / "original" / (name + ".hdf5") if ratio == 1.0 else
                            ROOT / "datasets" / f"{name}_ratio_{ratio}.pt")
                loader = getattr(module, "dt_func", module)
                with patch.object(loader, "attack_dataset", stop):
                    for entry in (module.train, module.test):
                        cfg = module.TrainConfig(
                            env=name, corruption_mode=mode, corruption_tag=tag,
                            dataset_path=str(ROOT), device="cpu", use_wandb=0,
                            eval_only=entry is module.test,
                        )
                        self.assertEqual(cfg.sample_ratio, ratio)
                        reads.clear()
                        with self.assertRaises(BeforeCorruption):
                            entry(cfg, None)
                        if reads != [expected]:
                            errors[module.__name__, entry.__name__] += 1
                        reads.clear()
                        func.get_state_std(cfg)
                        if reads != [expected]:
                            errors[module.__name__, "reference"] += 1
        self.assertEqual(cases, 486)
        self.assertFalse(errors)

    def test_kitchen_trajectory_order_and_attack_mask(self):
        def mark(config, data, logger):
            data["rewards"][1] = -10
            return data, np.array([1])

        for module in SEQUENCE:
            cfg = module.TrainConfig(env="kitchen-mixed-v0", dataset_path=str(ROOT),
                                     corruption_mode="random", corruption_tag="rew", device="cpu")
            loader = getattr(module, "dt_func", module)
            env = TinyEnv()
            env.get_dataset = lambda h5path: fixture()
            with self.subTest(algorithm=module.__name__), patch.object(gym, "make", return_value=env), \
                    patch.object(torch, "load", side_effect=lambda path, **kw: fixture(reverse=True)), \
                    patch.object(loader, "attack_dataset", mark), \
                    patch.object(loader, "trange", lambda n, **kw: range(n)):
                episodes, _ = loader.load_d4rl_trajectories(cfg, cfg.env)
                self.assertEqual([e["observations"][0, 0] for e in episodes], [1, 3])
                self.assertEqual([e["rewards"].tolist() for e in episodes], [[1, -10], [3, 4]])
                self.assertEqual([e["attack_mask"].tolist() for e in episodes], [[-1, 1], [-1, -1]])
                self.assertEqual(func.load_clean_dataset(cfg)["rewards"].tolist(), [1, 2, 3, 4])

    def test_real_pt_round_trip_and_reference_isolation(self):
        original = list(torch.serialization.get_safe_globals())
        with tempfile.TemporaryDirectory() as root:
            cfg = SimpleNamespace(env="hopper-medium-replay-v2", dataset_path=root, sample_ratio=0.1)
            target = Path(root) / "datasets" / (cfg.env + "_ratio_0.1.pt")
            target.parent.mkdir()
            torch.save(fixture(), target)
            first = func.load_clean_dataset(cfg)
            first["rewards"][0] = -100
            # Exercise the PyTorch 2.4 list API even on newer versions.
            with patch.object(torch.serialization, "safe_globals", None, create=True):
                other = func.load_clean_dataset(cfg)
                for key, expected in fixture().items():
                    np.testing.assert_array_equal(other[key], expected)
                target.unlink()
                with self.assertRaises(FileNotFoundError):
                    func.load_clean_dataset(cfg)
            self.assertCountEqual(torch.serialization.get_safe_globals(), original)

    def test_protocol_2_numpy_bytes_with_legacy_defaults(self):
        # PyTorch 2.4 does not include the protocol-2 bytes encoder by default.
        # Simulate that difference even when the tests run on a newer PyTorch.
        from torch import _weights_only_unpickler as reader

        defaults = dict(reader._get_allowed_globals())
        defaults.pop("_codecs.encode", None)
        original = list(torch.serialization.get_safe_globals())
        with tempfile.TemporaryDirectory() as root:
            cfg = SimpleNamespace(env="door-expert-v0", dataset_path=root, sample_ratio=0.01)
            target = Path(root) / "datasets" / (cfg.env + "_ratio_0.01.pt")
            target.parent.mkdir()
            torch.save(fixture(), target, pickle_protocol=2)
            with patch.object(reader, "_get_allowed_globals", return_value=defaults), \
                    patch.object(torch.serialization, "safe_globals", None, create=True), \
                    patch.object(torch, "load", wraps=torch.load) as read:
                data = func.load_clean_dataset(cfg)
                read.assert_called_once_with(str(target), weights_only=True)
            for key, expected in fixture().items():
                np.testing.assert_array_equal(data[key], expected)
            self.assertCountEqual(torch.serialization.get_safe_globals(), original)

    def test_hdf5_ownership_and_missing_file(self):
        cfg = SimpleNamespace(env="kitchen-partial-v0", dataset_path=str(ROOT), sample_ratio=1.0)
        env = Mock()
        env.get_dataset.return_value = fixture()
        with patch.object(gym, "make", return_value=env) as make, patch.object(torch, "load") as pt:
            func.load_clean_dataset(cfg, env=env)
            make.assert_not_called()
            env.close.assert_not_called()
            env.get_dataset.assert_called_once_with(h5path=str(ROOT / "original" / (cfg.env + ".hdf5")))
            env.get_dataset.side_effect = FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                func.load_clean_dataset(cfg)
            env.close.assert_called_once_with()
            pt.assert_not_called()


if __name__ == "__main__":
    unittest.main()
