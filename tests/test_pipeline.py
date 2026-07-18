from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from hydra import compose, initialize

from novabanner.main import _run_single


class PipelineSmokeTest(unittest.TestCase):
    def _run(self) -> dict:
        with initialize(version_base=None, config_path="../conf", job_name="test"):
            cfg = compose(
                config_name="config",
                overrides=[
                    "experiment.num_rounds=12",
                    "experiment.bootstrap_samples=20",
                ],
            )
        with tempfile.TemporaryDirectory() as tmp:
            return _run_single(cfg, Path(tmp))

    def test_default_pipeline_completes(self) -> None:
        summary = self._run()

        self.assertEqual(summary["counts"]["rounds"], 12)
        self.assertEqual(summary["counts"]["impressions"], 12)
        self.assertGreater(summary["counts"]["generated_creatives"], 0)
        self.assertGreaterEqual(summary["overall"]["ctr"], 0.0)
        self.assertLessEqual(summary["overall"]["ctr"], 1.0)

    def test_default_pipeline_is_reproducible(self) -> None:
        first = self._run()
        second = self._run()

        self.assertEqual(first["counts"], second["counts"])
        self.assertEqual(first["overall"], second["overall"])


if __name__ == "__main__":
    unittest.main()
