"""Synthetic calibration replay against the frozen probability contract."""
from copy import deepcopy
import json
import unittest

import numpy as np
from sklearn.metrics import brier_score_loss

import test_handbook_workload_replay as workload


class CalibrationReplayTests(unittest.TestCase):
    def setUp(self):
        self.fixture = workload.WorkloadReplayTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        frozen = json.loads(self.fixture.freeze.read_text())
        frozen['benchmarks']['model-a']['calibrated'] = True
        frozen['benchmarks']['model-b']['calibrated'] = False
        self.fixture.freeze.write_text(json.dumps(frozen), encoding='utf-8')
        for arm in self.fixture.arms.values():
            arm['ranking'] = {'average_precision': 5 / 6, 'roc_auc': .75}
        bins = [dict(count=0, mean_probability=None, observed_fraud_rate=None) for _ in range(10)]
        for i, p, y in ((1, .1, 0), (9, .9, 1), (7, .7, 0), (2, .2, 1)):
            bins[i] = dict(count=1, mean_probability=p, observed_fraud_rate=y)
        self.fixture.arms['model-a']['ranking'].update(brier_score=.2875,
            ece_10_equal_width_bins=.425, calibration_bins=bins)

    def test_exact_claims_and_coverage(self):
        result = self.fixture.replay()
        self.assertEqual(result['verified_calibration_arms'], 1)
        self.assertEqual(result['verified_calibration_bins'], 10)

    def test_corrupt_and_missing_claims(self):
        for key, value in (('brier_score', True), ('brier_score', .1),
                ('ece_10_equal_width_bins', .1), ('ece_10_equal_width_bins', None),
                ('calibration_bins', [])):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                arms = deepcopy(self.fixture.arms)
                arms['model-a']['ranking'][key] = value
                self.fixture.replay(arms)
        for key in ('brier_score', 'ece_10_equal_width_bins', 'calibration_bins'):
            with self.subTest(missing=key), self.assertRaises(ValueError):
                arms = deepcopy(self.fixture.arms)
                del arms['model-a']['ranking'][key]
                self.fixture.replay(arms)
        for i, key, value in ((0, 'mean_probability', 0), (1, 'count', True),
                (1, 'observed_fraud_rate', False), (7, 'mean_probability', .6),
                (9, 'count', 1.0), (9, 'observed_fraud_rate', .9)):
            with self.subTest(bin=i, key=key), self.assertRaises(ValueError):
                arms = deepcopy(self.fixture.arms)
                arms['model-a']['ranking']['calibration_bins'][i][key] = value
                self.fixture.replay(arms)

    def test_claims_require_frozen_calibrated_arm(self):
        for name in ('model-b', 'amount_first'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                arms = deepcopy(self.fixture.arms)
                arms[name]['ranking'] = deepcopy(arms['model-a']['ranking'])
                self.fixture.replay(arms)
        with self.assertRaises(ValueError):
            arms = deepcopy(self.fixture.arms)
            for arm in arms.values():
                del arm['ranking']
            self.fixture.replay(arms)

    def test_boundaries_and_reference(self):
        from scripts.verify_handbook_predictions import _calibration_metrics
        rng = np.random.default_rng(1705)
        edge = np.arange(11, dtype=np.float64) / 10
        edge = np.concatenate([edge, np.nextafter(edge[1:-1], 0), np.nextafter(edge[1:-1], 1)])
        for _ in range(50):
            p = np.concatenate([edge, rng.random(100)])
            y = rng.integers(0, 2, len(p))
            result = _calibration_metrics(y, p)
            self.assertAlmostEqual(result['brier_score'], brier_score_loss(y, p), places=12)
            grouped = [[] for _ in range(10)]
            for yi, pi in zip(y, p):
                grouped[min(int(10 * pi), 9)].append((int(yi), float(pi)))
            self.assertEqual(sum(b['count'] for b in result['calibration_bins']), len(p))
            ece = 0.0
            for actual, group in zip(result['calibration_bins'], grouped):
                self.assertEqual(actual['count'], len(group))
                if group:
                    pred = sum(pi for yi, pi in group)
                    seen = sum(yi for yi, pi in group)
                    self.assertAlmostEqual(actual['mean_probability'], pred / len(group), places=12)
                    self.assertAlmostEqual(actual['observed_fraud_rate'], seen / len(group), places=12)
                    ece += abs(pred - seen)
            self.assertAlmostEqual(result['ece_10_equal_width_bins'], ece / len(p), places=12)
