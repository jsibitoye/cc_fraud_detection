"""Frozen policy replay must not accept invalid cuts or unverified baseline thresholds."""
from copy import deepcopy
import json
import unittest

import test_handbook_workload_replay as workload


class FrozenPolicyContractTests(unittest.TestCase):
    def setUp(self):
        self.fixture = workload.WorkloadReplayTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def change_cut(self, cut, name='validation_f1'):
        frozen = json.loads(self.fixture.freeze.read_text())
        for model in frozen['benchmarks']:
            frozen['benchmarks'][model]['thresholds'][name] = cut
        self.fixture.freeze.write_text(json.dumps(frozen))

    def test_invalid_cuts_even_when_counts_match(self):
        for cut, policy in ((False, 'all'), (True, 'none'), (-.01, 'all'), (1.01, 'none')):
            with self.subTest(cut=cut), self.assertRaises(ValueError):
                self.change_cut(cut)
                arms = deepcopy(self.fixture.arms)
                for model in ('model-a', 'model-b'):
                    arm = arms[model]
                    matrix = dict(arm['daily_capacity']['50' if policy == 'all' else '0_5_percent'])
                    arm['thresholds']['validation_f1'] = matrix
                    arm['stream_first_50_at_validation_threshold'] = dict(matrix)
                    arm.pop('hypothetical_cost_at_validation_f1')
                self.fixture.replay(arms)

    def test_fixed_half_threshold_cannot_change(self):
        self.change_cut(.6, 'fixed_0_50')  # Same alerts as .5 on this fixture.
        arms = deepcopy(self.fixture.arms)
        for model in ('model-a', 'model-b'):
            arms[model]['thresholds']['fixed_0_50'] = dict(arms[model]['thresholds']['validation_f1'])
        with self.assertRaises(ValueError):
            self.fixture.replay(arms)

    def test_ranking_baseline_cannot_claim_unverified_thresholds(self):
        arms = deepcopy(self.fixture.arms)
        arms['amount_first']['thresholds'] = {'validation_f1': {'alerts': 999}}
        with self.assertRaises(ValueError):
            self.fixture.replay(arms)

    def test_valid_explicit_no_alert_and_fixed_half(self):
        self.change_cut(None)
        self.change_cut(.5, 'fixed_0_50')
        arms = deepcopy(self.fixture.arms)
        for model in ('model-a', 'model-b'):
            arm = arms[model]
            arm['thresholds']['fixed_0_50'] = dict(arm['thresholds']['validation_f1'])
            arm['thresholds']['validation_f1'] = dict(arm['daily_capacity']['0_5_percent'])
            arm['stream_first_50_at_validation_threshold'] = dict(arm['daily_capacity']['0_5_percent'])
            arm.pop('hypothetical_cost_at_validation_f1')
        self.assertEqual(self.fixture.replay(arms)['verified_comparisons'], 24)
