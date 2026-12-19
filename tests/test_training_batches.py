"""Run both Bash launchers in temporary directories with a stand-in for Python."""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WIDTH = {"UDT": 6, "RDT": 3}

# A permissive summary makes a missed child failure visible even for UDT.
FAKE_PYTHON = r"""#!/bin/bash
if [[ $1 == -B ]]; then shift; fi
if [[ $1 == utils/score_history.py ]]; then
    echo "$4" > "$3"
    exit 0
fi
[[ $1 == "algos/$ALGO.py" ]] || exit 90
shift
while (( $# >= 2 )); do
    if [[ $1 == --seed ]]; then seed=$2; fi
    shift 2
done
echo "seed=$seed"
if [[ " $FAIL_SEEDS " == *" $seed "* ]]; then
    echo "simulated failure" >&2
    exit "$((20 + seed))"
fi
# A later sibling must finish even when seed 1 fails immediately.
if [[ $FAIL_SEEDS == 1 && $seed == 2 ]]; then /bin/sleep 0.1; fi
echo "finished"
"""


class TrainingBatchTest(unittest.TestCase):
    def run_batch(self, algo, failures=(), default_grid=False):
        width = WIDTH[algo]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = "train_" + algo + ".sh"
            source = (ROOT / script).read_text(encoding="utf-8")
            if not default_grid:
                # One full batch and a two-job tail. Only edit the copied grid.
                grid = dict(ENVS="hopper-medium-replay-v2", MODES="random", TAGS="obs",
                            SEEDS=" ".join(map(str, range(width + 2))))
                for key, values in grid.items():
                    source, count = re.subn(r"(?ms)^" + key + r"=\(.*?^\)",
                                            key + "=(" + values + ")", source)
                    self.assertEqual(count, 1)
            (root / script).write_text(source, encoding="utf-8")
            (root / "utils").mkdir()
            helper = ROOT / "utils" / "training_batch.sh"
            if helper.exists():
                shutil.copyfile(helper, root / "utils" / helper.name)
            for name, body in (("python", FAKE_PYTHON), ("sleep", "#!/bin/bash\nexit 0\n")):
                path = root / name
                path.write_text(body, encoding="utf-8")
                path.chmod(0o755)
            env = dict(os.environ, ALGO=algo, FAIL_SEEDS=" ".join(map(str, failures)),
                       PATH=tmp + os.pathsep + os.environ["PATH"])
            result = subprocess.run(["bash", script], cwd=tmp, env=env, timeout=30,
                                    capture_output=True, encoding="utf-8")
            logs = list(root.rglob("*.txt"))
            summaries = list(root.rglob("*_Summary_Scores.csv"))
            if not failures:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("100%", result.stdout)
                expected = (54 if algo == "UDT" else 1) if default_grid else width + 2
                self.assertEqual(len(logs), expected)
                self.assertTrue(all("finished" in log.read_text() for log in logs))
                summary, = summaries
                lines = summary.read_text().splitlines()
                self.assertEqual(int(lines[0]) if algo == "UDT" else len(lines) - 1, expected)
                return

            # Finish all siblings, stop before the next batch and skip aggregation.
            self.assertEqual(result.returncode, 20 + failures[0], result.stderr)
            self.assertNotIn("100%", result.stdout)
            self.assertEqual(summaries, [])
            count = width if failures[0] < width else width + 2
            self.assertEqual(len(logs), count)
            for seed in range(count):
                name = "hopper-medium-replay-v2_random_obs_{}.txt".format(seed)
                path, = [log for log in logs if log.name == name]
                if seed in failures:
                    self.assertIn("simulated failure", path.read_text())
                    line, = [s for s in result.stderr.splitlines() if name in s]
                    self.assertIn("algo=" + algo, line)
                    self.assertIn("env=hopper-medium-replay-v2 mode=random tag=obs", line)
                    self.assertIn("seed={}".format(seed), line)
                    if algo == "UDT":
                        self.assertIn("corruption_seed=0 variant=full", line)
                    self.assertIn("exit={}".format(20 + seed), line)
                    self.assertIn(str(path.relative_to(root)), line)
                else:
                    self.assertIn("finished", path.read_text())
                    self.assertNotIn(name, result.stderr)

    def test_default_grid(self):
        for algo in WIDTH:
            with self.subTest(algo=algo):
                self.run_batch(algo, default_grid=True)

    def test_all_success(self):
        for algo in WIDTH:
            with self.subTest(algo=algo):
                self.run_batch(algo)

    def test_middle_failure(self):
        for algo in WIDTH:
            with self.subTest(algo=algo):
                self.run_batch(algo, (1,))

    def test_partial_batch_failure(self):
        for algo, width in WIDTH.items():
            with self.subTest(algo=algo):
                self.run_batch(algo, (width,))

    def test_last_job_failure(self):
        for algo, width in WIDTH.items():
            with self.subTest(algo=algo):
                self.run_batch(algo, (width + 1,))

    def test_multiple_failures(self):
        for algo in WIDTH:
            with self.subTest(algo=algo):
                self.run_batch(algo, (0, 2))


if __name__ == "__main__":
    unittest.main()
