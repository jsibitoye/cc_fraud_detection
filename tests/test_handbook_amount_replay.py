"""Synthetic amount replay using the existing amount-first archive vector."""
from copy import deepcopy
import json
import unittest

import numpy as np

from scripts.verify_handbook_predictions import verify

# Import the fixture via a module alias so unittest does not collect it twice.
import test_handbook_workload_replay as workload


class AmountReplayTests(unittest.TestCase):
    def setUp(self):
        self.fixture = workload.WorkloadReplayTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        with np.load(self.fixture.predictions, allow_pickle=False) as archive:
            vectors = {name: archive[name] for name in archive.files}
        vectors['amount_first'] = np.array([100., 2.5, 300., 7.25])
        np.savez(self.fixture.predictions, **vectors)
        self.fixture.replay()
        self.report = json.loads(self.fixture.report.read_text())
        for arm in self.report['arms'].values():
            for family in ('daily_capacity', 'retrospective_whole_period', 'thresholds'):
                for policy, matrix in arm.get(family, {}).items():
                    matrix['selected_fraud_amount_simulation_units'] = {'0_5_percent': 0., 'validation_f1': 2.5}.get(policy, 9.75)
            if 'stream_first_50_at_validation_threshold' in arm:
                arm['stream_first_50_at_validation_threshold']['selected_fraud_amount_simulation_units'] = 2.5
        full = dict(eligible=4, positive_labels=2, alerts=4, expected_tp=2., expected_fp=2., expected_fn=0.,
                    expected_tn=0., expected_precision=.5, expected_recall=1., expected_fraud_amount_simulation_units=9.75)
        self.report['random_daily_capacity'] = {str(k): dict(full) for k in (25, 50, 100, 200)}
        self.report['random_daily_0_5_percent'] = dict(full, alerts=0, expected_tp=0., expected_fp=0., expected_fn=2.,
                    expected_tn=2., expected_precision=None, expected_recall=0., expected_fraud_amount_simulation_units=0.)

    def replay(self, report):
        self.fixture.report.write_text(json.dumps(report))
        return verify(self.fixture.predictions, self.fixture.report, self.fixture.freeze)

    def test_amount_claims_and_coverage(self):
        result = self.replay(self.report)
        self.assertEqual(result['verified_selected_amount_comparisons'], 40)
        self.assertEqual(result['verified_random_amount_comparisons'], 5)

    def test_mutated_amount_claims(self):
        for family, policy in (('daily_capacity', '50'), ('retrospective_whole_period', '25'),
                               ('thresholds', 'validation_f1'), ('stream_first_50_at_validation_threshold', None)):
            for value in (True, -1, 1000):
                with self.subTest(family=family, value=value), self.assertRaises(ValueError):
                    report = deepcopy(self.report)
                    matrix = report['arms']['model-a'][family]
                    if policy is not None:
                        matrix = matrix[policy]
                    matrix['selected_fraud_amount_simulation_units'] = value
                    self.replay(report)
        for value in (True, -1, 1000):
            with self.subTest(random=value), self.assertRaises(ValueError):
                report = deepcopy(self.report)
                report['random_daily_capacity']['50']['expected_fraud_amount_simulation_units'] = value
                self.replay(report)

    def test_legacy_amount_omission_and_null_are_disclosed(self):
        report = deepcopy(self.report)
        for arm in report['arms'].values():
            for family in ('daily_capacity', 'retrospective_whole_period', 'thresholds'):
                for matrix in arm.get(family, {}).values():
                    matrix['selected_fraud_amount_simulation_units'] = None
            if 'stream_first_50_at_validation_threshold' in arm:
                del arm['stream_first_50_at_validation_threshold']['selected_fraud_amount_simulation_units']
        for claim in report['random_daily_capacity'].values():
            del claim['expected_fraud_amount_simulation_units']
        del report['random_daily_0_5_percent']['expected_fraud_amount_simulation_units']
        result = self.replay(report)
        self.assertEqual(result['verified_selected_amount_comparisons'], 0)
        self.assertEqual(result['verified_random_amount_comparisons'], 0)
