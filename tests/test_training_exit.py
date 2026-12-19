"""Check the shared training and legacy evaluation error path without running either."""

import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from algos import BC, CQL, DT, DeFog, RBC, RDT, RIQL, UDT, UWMSG
from utils.logger import configure


ALGORITHMS = (BC, CQL, DT, DeFog, RBC, RDT, RIQL, UDT, UWMSG)


class TrainingExitTest(unittest.TestCase):
    def check_entry(self, module, eval_only, fail):
        config = module.TrainConfig(env="hopper-medium-replay-v2", device="cpu",
                                    corruption_mode="random", corruption_tag="obs",
                                    use_wandb=0, eval_only=eval_only)
        error = RuntimeError("injected entry point failure")

        def run_job(cfg, logger):
            logger.info("started job")
            if fail:
                raise error
            logger.info("completed job")

        with tempfile.TemporaryDirectory() as folder:
            with closing(configure(folder, format_strings=["log"])) as logger, \
                    patch.object(module, "init_logger", return_value=logger), \
                    patch.object(module, "train") as train, patch.object(module, "test") as test:
                job, unused = (test, train) if eval_only else (train, test)
                job.side_effect = run_job
                if fail:
                    with self.assertRaises(RuntimeError) as caught:
                        module.main.__wrapped__(config)
                    self.assertIs(caught.exception, error)
                else:
                    module.main.__wrapped__(config)
                job.assert_called_once_with(config, logger)
                unused.assert_not_called()

            log = (Path(folder) / "log.txt").read_text(encoding="utf-8")
            self.assertIn("started job", log)
            if fail:
                self.assertNotIn("completed job", log)
                self.assertIn("Traceback (most recent call last):", log)
                self.assertIn("in run_job", log)
                self.assertEqual(log.count("RuntimeError: injected entry point failure"), 1)
            else:
                self.assertIn("completed job", log)
                self.assertNotIn("Traceback", log)

    def test_training_success(self):
        for module in ALGORITHMS:
            with self.subTest(algorithm=module.__name__):
                self.check_entry(module, eval_only=False, fail=False)

    def test_training_error_logged_and_reraised(self):
        for module in ALGORITHMS:
            with self.subTest(algorithm=module.__name__):
                self.check_entry(module, eval_only=False, fail=True)

    def test_legacy_evaluation(self):
        for module in ALGORITHMS:
            for fail in (False, True):
                with self.subTest(algorithm=module.__name__, fail=fail):
                    self.check_entry(module, eval_only=True, fail=fail)


if __name__ == "__main__":
    unittest.main()
