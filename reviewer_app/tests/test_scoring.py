"""Regression checks for the frozen reviewer scoring and capacity contract."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from reviewer_app.scoring import FrozenReviewerModel, pin, ranked_windows, threshold_metrics


class ScoringContractTest(unittest.TestCase):
    def test_rank_breaks_ties_by_time_then_id_and_capacity_by_hour(self):
        scores = np.array([.9, .9, .9, .99, .998])
        elapsed = np.array([2., 1., 1., 3600., 3601.])
        row_ids = np.array([0, 2, 1, 3, 4])
        predicted_hours, ranks, windows = ranked_windows(scores, elapsed, row_ids, basis_points=5000)
        np.testing.assert_array_equal(predicted_hours, [0, 0, 0, 1, 1])
        np.testing.assert_array_equal(ranks, [3, 2, 1, 2, 1])
        self.assertEqual(windows, {0: {"eligible": 3, "capacity": 1, "cutoff": .9},
                                   1: {"eligible": 2, "capacity": 1, "cutoff": .998}})

    def test_threshold_includes_exact_boundary(self):
        result = threshold_metrics(np.array([.3, .4, .5]), np.array([0, 1, 0]), .4)
        self.assertEqual(result, {"threshold": .4, "reviews": 2, "frauds_found": 1,
                                  "false_alerts": 1, "misses": 0, "precision": .5, "recall": 1.})

    def test_manifest_reader_rejects_tampering_and_oversize(self):
        with TemporaryDirectory() as directory:
            trusted = Path(directory) / "fixture.json"
            trusted.write_bytes(b"{}")
            digest = hashlib.sha256(b"{}").hexdigest()
            self.assertEqual(b"{}", pin(trusted, digest))
            with self.assertRaisesRegex(ValueError, "oversized"):
                pin(trusted, digest, max_size=1)
            trusted.write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "digest differs"):
                pin(trusted, digest)


@unittest.skipUnless(os.environ.get("REVIEWER_TEST_MODEL_RUN") and os.environ.get("REVIEWER_TEST_RELEASE"),
                     "Supply the authorized ULB release and frozen artifacts for the integration test")
class VerifiedReleaseTest(unittest.TestCase):
    def test_import_matches_preserved_scores_and_capacity_without_refitting(self):
        run = Path(os.environ["REVIEWER_TEST_MODEL_RUN"])
        model = FrozenReviewerModel(run)
        report = model.score_release(Path(os.environ["REVIEWER_TEST_RELEASE"]))
        rows = list(report.rows)
        scores_file = run / "scores.npz"
        pin(scores_file, "5de148f36e0cce20904325fc2932df81c1cc6942222b793dca1d749ffe46c034", max_size=3_000_000)
        with np.load(scores_file, allow_pickle=False) as sealed:
            np.testing.assert_array_equal(sealed["row_ids"], [row[1] for row in rows])
            np.testing.assert_array_equal(sealed["catboost"], [row[4] for row in rows])
        selected = [row for row in rows if row[10]]
        self.assertEqual((42_439, 209, 42), (len(rows), len(selected), sum(row[5] for row in selected)))
        self.assertIsNotNone(report.metadata["threshold_analysis"]["validation"]["threshold"])
        self.assertTrue(all(row[13] is None for row in rows if not row[10]))


if __name__ == "__main__":
    unittest.main()
