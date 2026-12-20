"""Replay the published downsampled precision-recall curve from frozen scores."""
from copy import deepcopy
import unittest

import numpy as np
from sklearn.metrics import precision_recall_curve

import test_handbook_workload_replay as workload


class CurveReplayTests(unittest.TestCase):
    def setUp(self):
        self.fixture = workload.WorkloadReplayTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        precision, recall, _ = precision_recall_curve([0, 1, 0, 1], [.1, .9, .7, .2])
        for arm in self.fixture.arms.values():
            arm['ranking'] = dict(average_precision=5/6, roc_auc=.75,
                                  precision_recall_curve=dict(precision=precision.tolist(), recall=recall.tolist()))

    def test_valid_and_legacy_coverage(self):
        self.assertEqual(self.fixture.replay()['verified_precision_recall_curves'], 4)
        for arm in self.fixture.arms.values():
            del arm['ranking']['precision_recall_curve']
        self.assertEqual(self.fixture.replay()['verified_precision_recall_curves'], 0)

    def test_reject_malformed_and_inconsistent_curves(self):
        for mutation in ('wrong_point', 'bool', 'missing_endpoint', 'extra_key', 'missing_arm', 'null', 'reversed'):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                arms = deepcopy(self.fixture.arms)
                ranking = arms['model-a']['ranking']
                curve = ranking['precision_recall_curve']
                if mutation == 'wrong_point':
                    curve['precision'][0] = .4
                elif mutation == 'bool':
                    curve['recall'][0] = True
                elif mutation == 'missing_endpoint':
                    curve['precision'].pop()
                elif mutation == 'extra_key':
                    curve['thresholds'] = []
                elif mutation == 'missing_arm':
                    del ranking['precision_recall_curve']
                elif mutation == 'null':
                    ranking['precision_recall_curve'] = None
                else:
                    curve['recall'].reverse()
                self.fixture.replay(arms)

    def test_tied_and_downsampled_curves_against_library(self):
        from scripts.verify_handbook_predictions import _precision_recall_curve
        rng = np.random.default_rng(1705)
        for n, distinct in ((2, 1), (41, 5), (1000, 1000), (2000, 257), (2000, 2000)):
            for _ in range(10):
                y = rng.integers(0, 2, n)
                y[:2] = [0, 1]
                scores = rng.integers(0, distinct, n)
                p, r, _ = precision_recall_curve(y, scores)
                indices = np.unique(np.linspace(0, len(p)-1, min(256, len(p)), dtype=int))
                actual = _precision_recall_curve(y, scores)
                np.testing.assert_allclose(actual['precision'], p[indices], rtol=0, atol=1e-12)
                np.testing.assert_allclose(actual['recall'], r[indices], rtol=0, atol=1e-12)
