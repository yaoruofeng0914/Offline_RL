"""Exercise the actual detached entry point in disposable, CPU-only worktrees."""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

if __package__:
    from .test_benchmark_launcher import WORKER
else:
    from test_benchmark_launcher import WORKER

SOURCE = Path(__file__).resolve().parents[1]


class QueueTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        self.repo = folder / "temporary checkout"
        self.data = folder / "local data"
        self.root = self.repo / "results" / "benchmark"
        self.state = self.root / "queue.json"
        self.env = dict(os.environ, MOCK_FAULT="", CUDA_VISIBLE_DEVICES="", PYTHONPATH="",
                        TMUX_TMPDIR=str(folder), HOME=str(folder))
        self.cmd = [sys.executable, "-B", "train_queue.py"]
        for name in ("train_queue.py", "train_benchmark.py", "utils/score_history.py"):
            (self.repo / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / name, self.repo / name)
        (self.repo / "torch.py").write_text(
            'class cuda:\n    is_available=lambda: True\n    device_count=lambda: 1\n'
            '    get_device_name=lambda x: "mock GPU"\n')
        script = self.repo / "train_benchmark.py"
        self.original = script.read_text()
        script.write_text(self.original + '\nBASELINES=("DT",)\nENVS=("hopper-medium-replay-v2",)\n'
                          'MODES=("random",)\n')
        (self.repo / "algos").mkdir()
        for path in (self.repo / "algos/DT.py", self.repo / "clean_baseline.py"):
            path.write_text(WORKER.replace("tag = opts", """
print("Training:  15%|##     | 15/100 [00:02<00:10]", flush=True)
limit = time.monotonic() + 12
while Path("hold").exists() and time.monotonic() < limit:
    time.sleep(.05)
tag = opts"""))
        for path in (self.data / "datasets/hopper-medium-replay-v2_ratio_0.1.pt",
                     self.repo / "IQL_model/hopper-medium-replay-v2/3000.pt"):
            path.parent.mkdir(parents=True)
            path.write_text("fixture")
        self.args = ["start", "--detach", "--dataset-path", str(self.data)]

    def call(self, *args, code=0):
        p = subprocess.run(self.cmd + list(args), cwd=self.repo, env=self.env,
                           capture_output=True, text=True, timeout=20)
        self.assertIn(p.returncode, (code,) if isinstance(code, int) else code, p.stdout + p.stderr)
        return p.stdout + p.stderr

    def wait(self, test):
        end = time.monotonic() + 20
        while time.monotonic() < end:
            state = json.loads(self.state.read_text())
            if test(state):
                return state
            time.sleep(.1)
        self.fail(str(state) + Path(state["log"]).read_text()[-400:])

    def test_initial_totals_and_read_only_check(self):
        self.assertIn("mock GPU", self.call("check", *self.args[2:]))
        (self.repo / "train_benchmark.py").write_text(self.original)
        view = self.call("status")
        for value in ("1/504", "1/2520", "0/503"):
            self.assertIn(value, view)
        self.assertIn("halfcheetah", self.call("check", *self.args[2:], code=1))
        self.assertFalse(self.root.exists())

    def test_detach_repeat_and_close_monitor(self):
        # Use real tmux if present, otherwise exercise a new POSIX session.
        hold = self.repo / "hold"
        hold.touch()
        self.addCleanup(hold.unlink, missing_ok=True)
        self.call(*self.args)
        state = self.wait(lambda _: self.call("status").count("15/100") == 2)
        self.assertIn("在跑 2/2", self.call("status"))
        self.assertIn("已在运行", self.call("start", "--detach"))
        self.assertEqual(state["pid"], json.loads(self.state.read_text())["pid"])
        with subprocess.Popen(self.cmd + ["watch"], env=self.env, cwd=self.repo,
                              stdout=subprocess.PIPE, text=True) as watcher:
            self.assertIn("训练中", watcher.stdout.readline())
            watcher.send_signal(signal.SIGINT)
            self.assertEqual(watcher.wait(5), 0)
        self.assertIn("在跑 2/2", self.call("status"))
        hold.unlink()
        result = self.wait(lambda s: s["state"] == "done")
        self.assertEqual(result["code"], 0)
        view = self.call("status")
        for value in ("4/4", "4/20", "3/3", "累计检查点 40", "在跑 0/2"):
            self.assertIn(value, view)
        self.assertEqual(len(list(self.root.glob("stage-1/batch.*"))), 1)
        self.assertFalse((self.root / "stage-2").exists())

    def test_failure_resume_and_stage_gate(self):
        # Force the native detached branch even if tmux is installed.
        self.env["PATH"] = str(self.repo)
        self.call(*self.args, "--stage", "2", code=(0, 1))
        self.wait(lambda s: s["state"] == "failed")
        self.assertFalse((self.root / "stage-2").exists())
        self.assertIn("Stage 1 is incomplete", self.call("status", code=1))
        self.env["MOCK_FAULT"] = "nan"
        self.call(*self.args, code=(0, 1))
        self.wait(lambda s: s["state"] == "failed")
        self.assertIn("本次作业失败 1", self.call("status", code=1))
        self.env["MOCK_FAULT"] = ""
        self.call("start", "--detach")
        self.wait(lambda s: s["state"] == "done")
        batches = list(self.root.glob("stage-1/batch.*/progress.jsonl"))
        self.assertEqual(len(batches), 2)
        success = [json.loads(line)["job_id"] for path in batches for line in path.read_text().splitlines()
                   if json.loads(line)["status"] == "succeeded"]
        self.assertEqual(len(success), 3)
        self.assertEqual(len(set(success)), 3)
        self.assertIn("4/4", self.call("watch"))
        self.assertFalse((self.root / "stage-2").exists())
        self.call("start", "--stage", "2", "--detach")
        self.wait(lambda s: s["state"] == "done")
        view = self.call("status")
        for value in ("20/20", "16/16", "累计检查点 200"):
            self.assertIn(value, view)

    def test_interruption_and_incomplete_line(self):
        stage = self.root / "stage-1" / "batch.old"
        stage.mkdir(parents=True)
        self.state.write_text(json.dumps(dict(stage=1, state="running", start=0,
                                              pid=os.getpid(), token="other-pid-token", log="old")))
        records = [dict(status="batch_started", time="2026-01-01T00:00:00+00:00", stage=1),
                   dict(status="started", job_id="A"), dict(status="succeeded", job_id="A", exit_code=0),
                   dict(status="started", job_id="B")]
        (stage / "progress.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records) + '{"status"')
        view = self.call("status", code=1)
        for value in ("已中断", "在跑 0/2", "2/4"):
            self.assertIn(value, view)


if __name__ == "__main__":
    unittest.main()
