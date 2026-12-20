"""Synthetic ranking scalar checks against known tied and untied scores."""
from copy import deepcopy
import unittest

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import test_handbook_workload_replay as workload


class RankingReplayTests(unittest.TestCase):
    def setUp(self):
        self.fixture = workload.WorkloadReplayTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        for arm in self.fixture.arms.values():
            arm["ranking"] = {"average_precision": 5 / 6, "roc_auc": .75}

    def test_valid_and_legacy_coverage(self):
        self.assertEqual(self.fixture.replay()["verified_ranking_scalar_comparisons"], 8)
        for arm in self.fixture.arms.values():
            del arm["ranking"]
        self.assertEqual(self.fixture.replay()["verified_ranking_scalar_comparisons"], 0)

    def test_inconsistent_or_incomplete_rankings(self):
        for key in ("average_precision", "roc_auc"):
            for value in (True, None, .1, 2):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    arms = deepcopy(self.fixture.arms)
                    arms["model-a"]["ranking"][key] = value
                    self.fixture.replay(arms)
            with self.subTest(missing=key), self.assertRaises(ValueError):
                arms = deepcopy(self.fixture.arms)
                del arms["model-a"]["ranking"][key]
                self.fixture.replay(arms)
        with self.assertRaises(ValueError):
            arms = deepcopy(self.fixture.arms)
            del arms["model-a"]["ranking"]
            self.fixture.replay(arms)

    def test_ties_against_library_oracle(self):
        from scripts.verify_handbook_predictions import _ranking_scalars
        rng = np.random.default_rng(1705)
        for size in (2, 5, 31, 1000):
            for _ in range(25):
                labels = rng.integers(0, 2, size=size)
                labels[:2] = [0, 1]
                scores = rng.integers(0, 7, size=size).astype(np.uint64)
                ap, auc = _ranking_scalars(labels, scores)
                self.assertAlmostEqual(ap, average_precision_score(labels, scores), places=12)
                self.assertAlmostEqual(auc, roc_auc_score(labels, scores), places=12)
        self.assertEqual(_ranking_scalars(np.array([0, 1]), np.array([1, 1])), (.5, .5))
        with self.assertRaises(ValueError):
            _ranking_scalars(np.ones(2), np.ones(2))
