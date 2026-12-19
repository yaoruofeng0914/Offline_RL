"""Check the UDT launch plan and logger without invoking the training loop."""

import json
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

import pyrallis

from algos.UDT import TrainConfig, init_logger


SCRIPT = Path(__file__).resolve().parents[1] / "train_UDT.sh"
VARIANTS = {
    "full": (True, True),
    "wo_gating": (False, True),
    "wo_weighting": (True, False),
    "wo_both": (False, False),
}


class UDTConfigTest(unittest.TestCase):
    def preview(self, *args, expected_status=0):
        with tempfile.TemporaryDirectory() as root:
            result = subprocess.run(
                ["bash", str(SCRIPT), "--dry-run", *args], cwd=root,
                text=True, capture_output=True, timeout=10,
            )
            self.assertEqual(result.returncode, expected_status, result.stderr)
            self.assertEqual(list(Path(root).iterdir()), [])
        return [shlex.split(line) for line in result.stdout.splitlines()
                if line.startswith("python ")]

    def test_default_is_full(self):
        self.assertEqual(self.preview(), self.preview("--variant", "full"))

    def test_invalid_arguments(self):
        for args in (("--variant", "unknown"), ("--variant",), ("--typo",)):
            with self.subTest(args=args):
                self.assertEqual(self.preview(*args, expected_status=2), [])

    def test_corruption_seed_is_explicit_and_independent(self):
        commands = self.preview("--corruption-seed", "13")
        self.assertEqual(len(commands), 54)
        for cmd in commands:
            options = dict(zip(cmd[3:-3:2], cmd[4:-3:2]))
            self.assertEqual(options["--corruption_seed"], "13")
            self.assertEqual(options["--seed"], "2026")
        for value in ("-1", "1.5", "4294967296", ""):
            self.preview("--corruption-seed", value, expected_status=2)
        self.preview("--corruption-seed", expected_status=2)

    def test_launch_grid(self):
        reference = None
        logs = set()
        for variant, (gating, weighting) in VARIANTS.items():
            with self.subTest(variant=variant):
                plans = self.preview("--variant", variant)
                self.assertEqual(len(plans), 54)
                cases = set()
                for cmd in plans:
                    self.assertEqual(cmd[:3], ["python", "-B", "algos/UDT.py"])
                    self.assertEqual(cmd[-3], ">")
                    self.assertEqual(cmd[-1], "2>&1")
                    args = cmd[3:-3]
                    opts = dict(zip(args[::2], args[1::2]))
                    self.assertEqual(2 * len(opts), len(args))
                    self.assertEqual(opts.pop("--use_gating"), str(gating))
                    self.assertEqual(opts.pop("--use_uncertainty_weighting"), str(weighting))
                    self.assertEqual(opts["--use_udt"], "True")
                    self.assertEqual(opts["--eval_attack"], "True")
                    self.assertEqual(opts["--test_attack_mode"], "nsaop")
                    self.assertEqual(opts["--save_model"], "True")
                    self.assertEqual(opts["--corruption_seed"], "0")
                    root = Path("results/udt_runs") / variant / "preview"
                    self.assertEqual(Path(opts.pop("--logdir")), root)
                    self.assertEqual(Path(cmd[-2]).parent, root / "logs")
                    self.assertNotIn(cmd[-2], logs)
                    logs.add(cmd[-2])
                    cases.add(tuple(sorted(opts.items())))
                self.assertEqual(len(cases), len(plans))
                if reference is None:
                    reference = cases
                self.assertEqual(cases, reference)

    def test_parsed_flags_and_checkpoint_directory(self):
        for variant, (gating, weighting) in VARIANTS.items():
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as root:
                cmd = self.preview("--variant", variant, "--corruption-seed", "13")[0]
                config = pyrallis.parse(TrainConfig, args=cmd[3:-3])
                self.assertIs(config.use_udt, True)
                self.assertIs(config.use_gating, gating)
                self.assertIs(config.use_uncertainty_weighting, weighting)
                # Keep the real logger's params and logs in a disposable directory.
                expected = Path(root) / "results/udt_runs" / variant / "preview"
                self.assertEqual(config.logdir, str(expected.relative_to(root)))
                config.logdir = str(expected)
                logger = init_logger(config)
                try:
                    folder = Path(logger.get_dir())
                    self.assertEqual(folder.parent, expected / "UDT" / config.env)
                    params = json.loads((folder / "params.json").read_text())
                    self.assertEqual(params["corruption_seed"], "13")
                    self.assertEqual(params["seed"], "2026")
                    self.assertEqual(params["use_gating"], str(gating))
                    self.assertEqual(params["use_uncertainty_weighting"], str(weighting))
                finally:
                    logger.close()
