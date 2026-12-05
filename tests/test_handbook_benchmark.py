import unittest

import numpy as np
import pandas as pd

from research_pipeline.handbook_data import DAY_SECONDS, build_features, sample_fit, split_roles
from research_pipeline.handbook_metrics import (
    chronological_cap, customer_metrics, daily_mask, random_expectation, rank_order, threshold_policies,
)
from scripts.handbook_benchmark import jobs


class HandbookBenchmarkTests(unittest.TestCase):
    def test_current_and_future_day_changes_do_not_change_prior_history(self):
        source = pd.DataFrame({"CUSTOMER_ID": [0, 1, 0, 0], "TERMINAL_ID": [0, 0, 0, 1],
                               "TX_TIME_DAYS": [0, 0, 1, 10], "TX_TIME_SECONDS": [1, 2, DAY_SECONDS + 1, 10 * DAY_SECONDS],
                               "TX_AMOUNT": [4.0, 2.0, 7.0, 1.0]})
        features = build_features(source)
        original = features.filter(regex="^(customer|terminal)")
        changed = source.copy()
        changed.loc[2:, "TX_AMOUNT"] *= 500
        recomputed = build_features(changed).filter(regex="^(customer|terminal)")
        pd.testing.assert_frame_equal(original.iloc[:3], recomputed.iloc[:3])
        self.assertEqual(features.loc[2, "customer_average_1d"], 4.0)
        self.assertEqual(features.loc[2, "terminal_count_1d"], 2)
        self.assertEqual(features.loc[3, "customer_count_7d"], 0)

    def test_duplicate_signature_keeps_labels_out_and_preserves_eligibility_days(self):
        days = np.array([0, 0, 1, 63, 91, 112, 140, 141])
        frame = pd.DataFrame({"CUSTOMER_ID": [0] * len(days), "TERMINAL_ID": [0] * len(days),
                              "TX_TIME_DAYS": days, "TX_TIME_SECONDS": days * DAY_SECONDS,
                              "amount_cents": [99] * len(days), "TX_FRAUD": [0, 1, 0, 0, 0, 0, 1, 0]})
        roles, duplicated = split_roles(frame)
        self.assertEqual(roles["fit"].tolist(), [2])
        self.assertEqual(roles["final"].tolist(), [6, 7])
        self.assertEqual(np.flatnonzero(duplicated).tolist(), [0, 1])
        frame.loc[0, "TX_FRAUD"] = 1
        self.assertTrue(np.array_equal(split_roles(frame)[1], duplicated))

    def test_model_fit_count_and_sampling_budget(self):
        design = jobs()
        self.assertEqual(len(design), 16)
        self.assertEqual(sum(len(candidates) or 1 for *_, candidates, _ in design), 22)
        self.assertEqual(len(sample_fit(np.arange(100_000), 1701)), 20_000)
        np.testing.assert_array_equal(sample_fit(np.arange(100_000), 1701), sample_fit(np.arange(100_000), 1701))

    def test_batch_and_stream_policies_differ_without_lookahead(self):
        labels = np.array([0, 1, 1, 0, 1])
        scores = np.array([0.6, 0.9, 0.8, 0.8, 0.8])
        seconds = np.array([1, 3, DAY_SECONDS + 1, DAY_SECONDS + 1, DAY_SECONDS + 2])
        days, ids = seconds // DAY_SECONDS, np.arange(len(labels))
        ranked = rank_order(scores, seconds, ids, days)
        np.testing.assert_array_equal(np.flatnonzero(daily_mask(ranked, np.array([2, 3]), 1)), [1, 2])
        np.testing.assert_array_equal(np.flatnonzero(chronological_cap(scores >= 0.5, seconds, ids, days, 1)), [0, 2])
        metrics = customer_metrics(labels, days, np.array([0, 0, 1, 1, 2]), seconds, ids, scores, k=1)
        self.assertEqual((metrics["eligible"], metrics["alerts"], metrics["tp"]), (3, 2, 2))
        self.assertAlmostEqual(random_expectation(labels, days, np.ones(len(labels)), 1)["expected_tp"], 0.5 + 2 / 3)

    def test_thresholds_use_validation_scores_and_allow_zero_alerts(self):
        labels = np.array([0, 1, 0, 1])
        thresholds = threshold_policies(labels, np.array([0.9, 0.8, 0.7, 0.7]))
        self.assertIsNone(thresholds["validation_fpr_0_001"])
        self.assertEqual(thresholds["validation_f1"], 0.7)


if __name__ == "__main__":
    unittest.main()
