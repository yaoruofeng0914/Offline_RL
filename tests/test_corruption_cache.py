"""CPU-only corruption checks. Inputs, IQL critics and caches are temporary."""

import json
import random
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from algos import BC, IQL
from utils import attack, fixed_eval
from utils.corruption_cache import CorruptionCache

if __package__:
    from .test_dataset_sources import ALL, RATIOS
else:
    from test_dataset_sources import ALL, RATIOS


ENV = "hopper-medium-replay-v2"
TAGS = {"obs": "observations", "act": "actions", "rew": "rewards"}
MODES = ("random", "adversarial")


def clean():
    x = np.arange(1, 101, dtype=np.float32)
    return dict(observations=np.stack([x, x + 1, x + 2], axis=1),
                actions=np.stack([x, x + 1], axis=1), rewards=x,
                terminals=x % 10 == 0, timeouts=x < 0)


class CorruptionCacheTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.folder = self.root / "log_attack_data" / "v2"
        self.models = self.root / "models"
        self.log = []
        self.logger = SimpleNamespace(info=self.log.append)
        # Sequence and non-sequence entry points import attack under two names.
        owners = {sys.modules[getattr(m, "dt_func", m).attack_dataset.__module__] for m in ALL}
        for owner in owners:
            stack.enter_context(patch.dict(owner.MODEL_PATH, {"IQL": str(self.models)}))
            # Exercise real critic gradients with just one update per chunk.
            stack.enter_context(patch.object(owner, "Attack", partial(owner.Attack, update_times=1)))

    def model(self, env=ENV, seed=41):
        path = self.models / env / "3000.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            torch.save({"qf": IQL.TwinQ(3, 2).state_dict()}, path)

    def config(self, module=BC, env=ENV, mode="random", tag="obs", **kw):
        return module.TrainConfig(env=env, device="cpu", use_wandb=0, dataset_path=str(self.root),
                                  corruption_mode=mode, corruption_tag=tag, **kw)

    def apply(self, cfg, module=BC, data=None):
        self.log.clear()
        loader = getattr(module, "dt_func", module)
        result, idx = loader.attack_dataset(cfg, clean() if data is None else data, self.logger)
        row, = [s for s in self.log if s.startswith("Training corruption cache ")]
        self.assertIn(f"corruption_seed={cfg.corruption_seed} ", row)
        return result[TAGS[cfg.corruption_tag]], idx, row.split()[3]

    def test_two_seed_grid_shared_across_nine_algorithms(self):
        for env in RATIOS:
            self.model(env)
        for env, mode, tag in product(RATIOS, MODES, TAGS):
            masks = []
            for cs in (0, 1):
                expected = np.flatnonzero(np.random.RandomState(cs).random(100) < 0.3)
                for i, module in enumerate(ALL):
                    cfg = self.config(module, env, mode, tag, corruption_seed=cs, seed=i + 3,
                                      eval_only=bool(i % 2), eval_seed=20 + i)
                    values, indices, status = self.apply(cfg, module)
                    self.assertEqual(status, "hit" if i else "created")
                    np.testing.assert_array_equal(indices, expected)
                    if not i:
                        reference = values
                    else:
                        np.testing.assert_array_equal(values, reference)
                masks.append(indices)
            self.assertFalse(np.array_equal(*masks))
        self.assertEqual(len(list(self.folder.rglob("*.npz"))), 108)

    def test_generation_hit_and_rebuild_preserve_training_rng(self):
        self.model()
        for mode, tag in product(MODES, TAGS):
            cfg = self.config(mode=mode, tag=tag)
            self.assertEqual(cfg.corruption_seed, 0)
            for status in ("created", "hit", "forced"):
                cfg.froce_attack = int(status == "forced")
                py, np_state, th = random.getstate(), np.random.get_state(), torch.get_rng_state()
                values, indices, actual = self.apply(cfg)
                self.assertEqual(actual, status)
                self.assertEqual(py, random.getstate())
                np.testing.assert_equal(np_state, np.random.get_state())
                self.assertTrue(torch.equal(th, torch.get_rng_state()))
                if status == "created":
                    original = values, indices
                else:
                    np.testing.assert_array_equal(values, original[0])
                    np.testing.assert_array_equal(indices, original[1])

    def test_legacy_files_untouched_and_original_draws_preserved(self):
        legacy = self.root / "log_attack_data" / ENV
        legacy.mkdir(parents=True)
        for mode, tag in product(MODES, TAGS):
            if mode == "adversarial" and tag != "rew":
                continue
            cfg = self.config(mode=mode, tag=tag)
            magnitude = getattr(cfg, "corruption_" + tag)
            prefix = "random_0" if mode == "random" else "IQL_adversarial"
            path = legacy / f"{prefix}_ratio_0.1_{tag}_{magnitude}_0.3.pth"
            path.write_bytes(b"untouched")
            values, indices, status = self.apply(cfg)
            self.assertEqual(status, "created")
            self.assertEqual(path.read_bytes(), b"untouched")
            rng = np.random.RandomState(0)
            expected = np.flatnonzero(rng.random(100) < 0.3)
            np.testing.assert_array_equal(indices, expected)
            field = clean()[TAGS[tag]]
            if mode == "adversarial":
                field[expected] *= -magnitude
            else:
                noise = rng.uniform(-magnitude, magnitude, size=field[expected].shape)
                field[expected] = noise if tag == "rew" else field[expected] + noise * field.std(0)
            np.testing.assert_array_equal(values, field)

    def test_input_order_content_settings_and_critic_invalidate_cache(self):
        self.model()
        cfg = self.config(mode="adversarial", tag="rew")
        self.assertEqual(self.apply(cfg)[2], "created")
        reverse = {k: v[::-1].copy() for k, v in clean().items()}
        expected = reverse["rewards"].copy()
        values, idx, status = self.apply(cfg, data=reverse)
        self.assertEqual(status, "created")
        np.testing.assert_array_equal(values[idx], -expected[idx])
        changed = clean()
        changed["timeouts"][0] = True
        self.assertEqual(self.apply(cfg, data=changed)[2], "created")
        with patch.object(attack, "resolve_dataset_path", return_value=self.root / "other.pt"):
            self.assertEqual(self.apply(cfg)[2], "created")
        for field, value in (("sample_ratio", 1.0), ("corruption_rate", 0.25),
                             ("corruption_rew", 2.0), ("same_index", 1)):
            cfg = self.config(mode="adversarial", tag="rew")
            setattr(cfg, field, value)
            self.assertEqual(self.apply(cfg)[2], "created")
        cfg = self.config(mode="adversarial", tag="act")
        self.assertEqual(self.apply(cfg)[2], "created")
        self.model(seed=42)
        self.assertEqual(self.apply(cfg)[2], "created")

    def test_partial_hit_does_not_change_later_components(self):
        # Exercise the existing multi-component API separately from the single-tag grid.
        for same_index in (0, 1):
            cfg = self.config(same_index=same_index, corruption_seed=17)
            cfg.corruption_act = 1.0
            expected, masks = attack.attack_dataset(cfg, clean(), self.logger)
            for path in self.folder.rglob("random_act_*.npz"):
                path.unlink()
            self.log.clear()
            actual, indices = attack.attack_dataset(cfg, clean(), self.logger)
            states = [s.split()[3] for s in self.log if s.startswith("Training corruption cache ")]
            self.assertEqual(states, ["hit", "created"])
            np.testing.assert_array_equal(indices, masks)
            for key in ("observations", "actions"):
                np.testing.assert_array_equal(actual[key], expected[key])

    def test_invalid_entry_is_rejected_before_writeback(self):
        cfg = self.config()
        values, _, _ = self.apply(cfg)
        cache, = self.folder.rglob("*.npz")
        with np.load(cache, allow_pickle=False) as stored:
            valid = dict(stored)
        for key, bad in (("metadata", "{}"), ("indices", valid["indices"][::-1]),
                         ("values", valid["values"] + 1), ("values", valid["values"][:-1]),
                         ("values", valid["values"].astype(np.float64))):
            np.savez(cache, **dict(valid, **{key: bad}))
            data = clean()
            with self.assertRaisesRegex(ValueError, "Invalid corruption cache"):
                self.apply(cfg, data=data)
            np.testing.assert_array_equal(data["observations"], clean()["observations"])
        cache.write_bytes(b"incomplete")
        with self.assertRaisesRegex(ValueError, "Invalid corruption cache"):
            self.apply(cfg)
        cfg.froce_attack = 1
        np.testing.assert_array_equal(self.apply(cfg)[0], values)
        cfg.froce_attack = 0
        self.assertEqual(self.apply(cfg)[2], "hit")

    def test_concurrent_publish_and_interrupted_rebuild(self):
        cache = CorruptionCache(self.root, dict(env=ENV, mode="random", component="rew", corruption_seed=1))
        idx = np.array([1, 2])
        field = clean()["rewards"]

        def job(_):
            return cache.get(idx, field, lambda: field[idx] + 1)[1]

        with ThreadPoolExecutor(max_workers=4) as workers:
            self.assertCountEqual(workers.map(job, range(4)), ["created", "hit", "hit", "hit"])
        before = cache.path.read_bytes()
        with patch.object(np, "savez", side_effect=OSError("simulated interruption")):
            with self.assertRaises(OSError):
                cache.get(idx, field, lambda: field[idx], force=True)
        self.assertEqual(cache.path.read_bytes(), before)
        self.assertEqual(job(0), "hit")
        self.assertEqual(len(list(cache.directory.iterdir())), 2)

    def test_invalid_seeds_and_fixed_eval_mismatch(self):
        for seed in (-1, 2**32, 0.5, True):
            with self.assertRaisesRegex(ValueError, "corruption_seed"):
                self.apply(self.config(corruption_seed=seed))
        self.assertFalse(self.folder.exists())
        cfg = self.config(corruption_seed=2**32 - 1, eval_only=True,
                          checkpoint_dir=str(self.root), eval_epoch=10)
        self.assertEqual(self.apply(cfg)[2], "created")
        (self.root / "policy_10.pth").touch()
        (self.root / "params.json").write_text(json.dumps({"corruption_seed": "0"}))
        with self.assertRaisesRegex(ValueError, "corruption_seed"):
            fixed_eval._validate(cfg)


if __name__ == "__main__":
    unittest.main()
