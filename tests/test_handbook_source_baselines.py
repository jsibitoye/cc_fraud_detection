"""Source-backed replay must bind the historical relative-amount baseline."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from research_pipeline import handbook_data
from scripts.verify_handbook_predictions import verify
import test_handbook_customer_replay as customer


class SourceBaselineTests(unittest.TestCase):
    def setUp(self):
        self.fixture = customer.CustomerReplayTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def replace_relative(self, values):
        path = self.fixture.fixture.predictions
        with np.load(path) as records:
            vectors = {name: records[name] for name in records.files}
        vectors['relative_amount_first'] = np.asarray(values)
        np.savez(path, **vectors)

    def test_rehashed_wrong_baseline_rejected_only_with_source(self):
        # Every frozen review queue selects all four rows (or none at 0.5%).
        # Thus self-consistent metrics cannot distinguish arbitrary relative scores.
        for values in ([.2, .9, .7, .1], [.1, .9, .7, .20000000000000004]):
            with self.subTest(values=values):
                self.replace_relative(values)
                self.assertEqual(self.fixture.replay(source=False)['final_rows'], 4)
                with self.assertRaisesRegex(ValueError, 'relative-amount baseline'):
                    self.fixture.replay()

    def test_valid_source_and_disclosed_baseline_coverage(self):
        self.assertEqual(self.fixture.replay()['verified_source_baseline_rows'], 4)
        self.assertEqual(self.fixture.replay(source=False)['verified_source_baseline_rows'], 0)

    def test_prior_days_include_excluded_duplicates_and_exclude_same_day(self):
        from scripts.verify_handbook_predictions import _relative_amount_scores
        # Day 133 lies outside the final scoring partition, and the two
        # day-133 rows model duplicated observations retained for history.
        # Day 132 falls outside the seven-day window for day 140.
        customers = np.array([1, 1, 1, 1, 1, 2, 1])
        days = np.array([132, 133, 133, 140, 140, 140, 141])
        amounts = np.array([100., 4., 4., 10., 20., 3., 8.])
        selected = np.array([3, 4, 5, 6])
        actual = _relative_amount_scores(customers, days, amounts, selected)
        np.testing.assert_array_equal(actual, np.array([2., 4., 3., 8./16.]))

    def test_exact_producer_arithmetic_and_row_level_oracle(self):
        from scripts.verify_handbook_predictions import _relative_amount_scores
        from research_pipeline.handbook_data import build_features
        rng = np.random.default_rng(1708)
        for _ in range(30):
            n = 500
            days = np.sort(rng.integers(0, 25, n))
            customers = rng.integers(0, 10, n)
            amounts = rng.integers(0, 10000, n) / 100.
            selected = np.arange(n)[days >= 14]
            frame = pd.DataFrame(dict(CUSTOMER_ID=customers, TERMINAL_ID=customers,
                TX_TIME_DAYS=days, TX_TIME_SECONDS=days*86400, TX_AMOUNT=amounts))
            expected = build_features(frame)['relative_amount_7d'].to_numpy()[selected]
            actual = _relative_amount_scores(customers, days, amounts, selected)
            np.testing.assert_array_equal(actual, expected)
            oracle = []
            for i in selected:
                previous = amounts[(customers == customers[i]) & (days < days[i]) & (days >= days[i]-7)]
                oracle.append(amounts[i] / (1 + (previous.mean() if len(previous) else 0)))
            np.testing.assert_allclose(actual, oracle, rtol=1e-12, atol=1e-12)
