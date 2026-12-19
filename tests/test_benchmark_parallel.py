"""CPU and fixture checks only. No private datasets, GPUs or production output."""

import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import benchmark_parallel as bench


def mark_worker(job):
    job["gate"].wait(20)
    Path(job["out"]).write_text(str(os.getpid()))


def fail_worker(job):
    raise SystemExit(23)


class ParallelTest(unittest.TestCase):
    def test_plan(self):
        with patch.object(bench, "run") as run, redirect_stdout(io.StringIO()):
            bench.main([])
            run.assert_not_called()
        warm, = bench.jobs(Path("preview"), "warmup", True)
        self.assertEqual(bench.config_for(warm).update_steps, 50)
        plan = bench.jobs(Path("preview"), "trial")
        self.assertEqual([x["train_seed"] for x in plan], [41, 42, 43, 44])
        self.assertEqual(len({x["log"] for x in plan}), 4)
        for job in plan:
            cfg = bench.config_for(job)
            self.assertEqual((cfg.update_steps, cfg.corruption_seed, cfg.checkpoint_only), (5000, 13, True))
        plan[0]["per_epoch"] = 501
        with self.assertRaisesRegex(ValueError, "configuration"):
            bench.config_for(plan[0])

    def test_process_overlap(self):
        with tempfile.TemporaryDirectory() as d, patch.object(bench, "worker", mark_worker), \
                patch.object(bench, "smi", return_value=""), \
                patch.object(bench, "sample", return_value={}):
            for width in (1, 2, 4):
                gate = bench.mp.get_context("spawn").Barrier(width)
                paths = [Path(d) / f"{width}-{i}" for i in range(width)]
                bench.wave([dict(out=p, gate=gate) for p in paths], [])
                self.assertEqual(len(set(p.read_text() for p in paths)), width)

    def test_worker_exit(self):
        with patch.object(bench, "worker", fail_worker), patch.object(bench, "smi", return_value=""), \
                patch.object(bench, "sample", return_value={}):
            with self.assertRaisesRegex(RuntimeError, "Worker failure.*23"):
                bench.wave([{}], [])

    def test_aggregate(self):
        rows = []
        for rep, order in enumerate(bench.ORDERS, 1):
            for w in order:
                rows.append(dict(width=w, repeat=rep, wall_s=(100 + rep) / w,
                                 steady_updates_s=w * 150, updates_s=w * 100,
                                 cpu_pct=25, gpu_pct=50, steady_gpu_pct=60,
                                 board_peak_mib=w * 1000 + rep, worker_peak_mib=500, temp_max_c=68))
        values = bench.summary(rows)
        self.assertEqual([v["speedup"] for v in values], [1, 2, 4])
        self.assertEqual([v["steady_speedup"] for v in values], [1, 2, 4])
        self.assertEqual(values[-1]["board_peak_mib"], 4003)
        with self.assertRaises(ValueError):
            bench.summary(rows[:-1])

    def test_no_overwrite_or_busy_device(self):
        with tempfile.TemporaryDirectory() as d, patch.object(bench, "OUTPUT", Path(d)), \
                patch.object(bench, "wave") as wave, patch.object(bench, "sample", return_value={}), \
                redirect_stdout(io.StringIO()):
            source = Path(d) / bench.hopper.SUBSET.name
            source.write_text("fixture")
            with patch.object(bench, "smi", return_value="9999"), self.assertRaisesRegex(RuntimeError, "in use"):
                bench.run(source)
            with patch.object(bench, "smi", return_value=""), self.assertRaises(FileExistsError):
                bench.run(source)
            wave.assert_not_called()

    def test_telemetry(self):
        with patch.object(bench, "smi", return_value="NVIDIA GeForce RTX 3090, 92, 4000, 24576, 60"):
            self.assertEqual(bench.sample()["gpu_pct"], 92)
        with patch.object(bench, "smi", return_value=""), self.assertRaises(RuntimeError):
            bench.sample()

    def test_exclusive(self):
        children = [SimpleNamespace(pid=i) for i in (5, 8)]
        with patch.object(bench, "smi", side_effect=["8\n5", "8", "5\n8\n20"]):
            self.assertEqual(bench.check_exclusive(children), 2)
            self.assertEqual(bench.check_exclusive(children), 1)
            with self.assertRaisesRegex(RuntimeError, "another compute process"):
                bench.check_exclusive(children)

    def test_missing_overlap(self):
        def fake_wave(group, samples):
            samples.append(dict(t=time.monotonic(), active_workers=1))

        with tempfile.TemporaryDirectory() as d, patch.object(bench, "smi", return_value=""), \
                patch.object(bench, "wave", fake_wave), patch.object(bench, "verify",
                    return_value=(None, dict(times=[0, float("inf")]))):
            with self.assertRaisesRegex(ValueError, "common training interval"):
                bench.trial(Path(d), 1, 2, ("abc", 53))

    def test_schedule_and_output(self):
        def fake_wave(group, samples):
            widths.append(len(group))
            for job in group:
                samples.append(dict(t=time.monotonic(), active_workers=len(group),
                                    gpu_pct=50, temp_c=64, used_mib=512))

        def fake_verify(job, reference):
            self.assertEqual(job["expected_scores"], 0)
            now = time.monotonic()
            return ("abc", 53), dict(times=[now - 1, now + 1], peak_allocated_mib=260)

        widths = []
        counters = [(100, 10), (200, 60)] * 9
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ), \
                patch.object(bench, "OUTPUT", Path(d) / "trial"), patch.object(bench, "smi", return_value=""), \
                patch.object(bench, "cpu_ticks", side_effect=counters), patch.object(bench, "sample", return_value={}), \
                patch.object(bench, "wave", fake_wave), patch.object(bench, "verify", fake_verify), \
                redirect_stdout(io.StringIO()):
            source = Path(d) / bench.hopper.SUBSET.name
            source.write_text("fixture")
            bench.run(source)
            rows = [json.loads(s) for s in (bench.OUTPUT / "trials.jsonl").read_text().splitlines()]
            self.assertEqual([r["width"] for r in rows], [1, 2, 4, 2, 4, 1, 4, 1, 2])
            self.assertEqual(widths[0], 1)
            self.assertEqual(sum(widths[1:]), 36)
            self.assertTrue(all(row["cpu_pct"] == 50 for row in rows))
            self.assertEqual(len(json.loads((bench.OUTPUT / "summary.json").read_text())), 3)

    def test_tiny_dt_warmup_and_cache_hit(self):
        import gym
        if __package__:
            from .test_hopper_smoke import TinyEnv, subset
        else:
            from test_hopper_smoke import TinyEnv, subset

        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                patch.object(gym, "make", side_effect=lambda name: TinyEnv()), \
                patch.object(TinyEnv, "step", side_effect=AssertionError("unexpected rollout")), \
                patch.dict(os.environ, LOG_FORMAT="log,csv"):
            batch = Path(d)
            (batch / "input").mkdir()
            subset(batch / "input")
            reference = None
            for warm in (True, False):
                job = bench.jobs(batch, "warmup" if warm else "trial", warm)[0]
                cfg = bench.config_for(job)
                cfg.device, cfg.batch_size = "cpu", 2
                cfg.seq_len, cfg.episode_len, cfg.embedding_dim = 2, 32, 16
                cfg.num_heads = cfg.num_layers = 1
                cfg.num_updates_on_epoch = job["per_epoch"] = 1
                times = bench.measure(cfg, lambda: None)
                Path(job["log"]).with_name("timing.json").write_text(json.dumps(dict(times=times)))
                reference, result = bench.verify(job, reference)
                self.assertEqual(len(result["times"]), 10)
                self.assertEqual(reference[1], 53)
                with self.assertRaisesRegex(ValueError, "Cache"):
                    bench.verify(job, ("wrong", 53))


if __name__ == "__main__":
    unittest.main()
