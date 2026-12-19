"""Test the diagnostic with a synthetic subset and one-step Gym, without launching GPU work."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import smoke_hopper as smoke

if __package__:
    from .test_fixed_eval import TinyEnv
else:
    from test_fixed_eval import TinyEnv


def subset(root):
    source = root / smoke.SUBSET
    source.parent.mkdir()
    rng = np.random.RandomState(21)
    n = 128
    torch.save(dict(observations=rng.randn(n, 3).astype(np.float32),
                    actions=rng.uniform(-1, 1, (n, 2)).astype(np.float32),
                    rewards=rng.rand(n).astype(np.float32),
                    terminals=np.arange(n) % 16 == 15, timeouts=np.zeros(n, dtype=bool)), source)
    return source


def transitions(env, dataset, terminate_on_end):
    return dict(dataset, next_observations=np.roll(dataset["observations"], -1, axis=0))


class HopperSmokeTest(unittest.TestCase):
    def test_preview_no_execution_or_data_access(self):
        out = io.StringIO()
        with patch.object(smoke, "prepare") as prepare, patch.object(smoke, "run") as run, redirect_stdout(out):
            smoke.main([])
        run.assert_not_called()
        prepare.assert_not_called()
        self.assertEqual(tuple(line.split()[0] for line in out.getvalue().splitlines()),
                         ("UDT", "RDT", "DT", "DeFog", "BC", "RBC", "CQL", "RIQL", "UWMSG"))

    def test_no_gpu_no_fallback(self):
        with patch.object(torch.cuda, "is_available", return_value=False), self.assertRaises(RuntimeError):
            smoke.worker({})

    def test_defog_boolean_mask(self):
        from utils.drop_fn import ConstFn

        draw = np.random.default_rng(2)
        mask = ConstFn(16, 0.3, 1, [0, 8], draw)
        self.assertEqual(mask.dropmask.dtype, np.dtype(bool))
        self.assertTrue(mask.dropmask.all())
        mask.step()
        expected = np.random.default_rng(2).random(16) > 0.3
        expected[[0, 8]] = True
        expected[-1] = False
        np.testing.assert_array_equal(mask.dropmask, expected)

    def test_missing_input_fails_before_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(FileNotFoundError):
                smoke.prepare(root, root / "results")
            self.assertFalse((root / "results").exists())

    def test_timeout_stops_before_second_worker(self):
        with patch.object(smoke.multiprocessing, "get_context") as context, redirect_stdout(io.StringIO()):
            spawn = context.return_value.Process
            process = spawn.return_value
            process.exitcode = None
            process.is_alive.return_value = True
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                smoke.run(Path("unused"))
            spawn.assert_called_once()
            process.join.assert_any_call(timeout=300)
            process.kill.assert_called_once()

    def test_reject_different_cache_with_equal_count(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(smoke.multiprocessing, "get_context") as ctx:
            root = Path(temp)
            spawn = ctx.return_value.Process
            spawn.return_value.exitcode = 0
            spawn.return_value.is_alive.return_value = False
            for job, status, key in zip(smoke.jobs(root), ("created", "hit"), ("a", "b")):
                report = dict(cache=status, key=key * 64, corrupted_rows=33)
                path = Path(job["log"]).with_name("smoke.json")
                path.parent.mkdir()
                path.write_text(json.dumps(report))
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "shared corruption cache"):
                smoke.run(root)
            self.assertEqual(spawn.call_count, 2)

    @patch.dict(os.environ, LOG_FORMAT="log,csv")
    def test_nine_small_cpu_runs(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(temp)
            source = subset(root)
            before = source.read_bytes()
            batch = smoke.prepare(root, root / "results")
            self.assertTrue((batch / "input" / smoke.SUBSET).samefile(source))
            reports = []
            for job in smoke.jobs(batch):
                module = smoke.importlib.import_module("algos." + job["algorithm"])
                cfg = smoke.config_for(job, module)
                self.assertEqual((cfg.update_steps, cfg.device, cfg.eval_attack, cfg.test_attack_mode),
                                 (10, "cuda", True, "nsaop"))
                # Shrink only the synthetic fixture, after checking the production arguments.
                cfg.device, cfg.batch_size, cfg.buffer_size = "cpu", 2, 128
                cfg.seq_len, cfg.episode_len, cfg.embedding_dim = 2, 32, 16
                cfg.num_heads = cfg.num_layers = 1
                cfg.hidden_dim, cfg.n_hidden = 16, 2
                with patch.object(module.gym, "make", side_effect=lambda name: TinyEnv()), \
                        patch.object(module.d4rl, "qlearning_dataset", transitions, create=True):
                    reports.append(smoke.exercise(job, module, cfg))
            self.assertEqual([r["cache"] for r in reports], ["created"] + ["hit"] * 8)
            self.assertEqual(len({(r["key"], r["corrupted_rows"]) for r in reports}), 1)
            self.assertEqual(sum(r["scores"] for r in reports), 130)
            self.assertEqual(source.read_bytes(), before)
            self.assertFalse((root / "log_attack_data").exists())
            progress = Path(smoke.benchmark.check_output(job)) / "progress.csv"
            header, first, *rest = progress.read_text().splitlines()
            values = first.split(",")
            index = next(i for i, name in enumerate(header.split(",")) if "loss" in name)
            for bad in ("nan", "inf"):
                values[index] = bad
                progress.write_text("\n".join([header, ",".join(values)] + rest))
                with self.assertRaisesRegex(ValueError, "non-finite loss"):
                    smoke.check_run(job)


if __name__ == "__main__":
    unittest.main()
