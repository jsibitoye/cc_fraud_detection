import unittest

import numpy as np

from research_pipeline.benchmark_metrics import assess_capacity


class BenchmarkMetricsTests(unittest.TestCase):
    def setUp(self):
        self.labels = [1, 1, 0, 0, 1, 0, 0, 0]
        self.elapsed = [13, 3, 3, 14, 3600, 3600, 3900, 4800]
        self.ids = [2, 9, 1, 3, 8, 7, 5, 4]
        self.scores = {
            "logistic": [0.5] * 8,
            "catboost": [0.2, 0.9, 0.8, 0.1, 0.9, 0.8, 0.0, 0.0],
            "amount": [1, 20, 2, 3, 1, 9, 4, 2],
        }

    def test_same_capacity_deterministic_ties_and_paired_overlap(self):
        result = assess_capacity(
            self.labels, self.elapsed, self.ids, self.scores,
            reference="logistic", additional_references=("amount",), budgets_bps=(2500,),
            calibrated=("logistic", "catboost"),
        )
        capacity = result["capacities"][0]
        self.assertEqual(capacity["available_slots"], 2)
        self.assertEqual({name: policy["alerts"] for name, policy in capacity["policies"].items()},
                         {"logistic": 2, "catboost": 2, "amount": 2})
        self.assertEqual(capacity["policies"]["logistic"]["true_positives"], 0)
        self.assertEqual(capacity["policies"]["catboost"]["true_positives"], 2)
        self.assertEqual(capacity["policies"]["catboost"]["recall"], 2 / 3)
        self.assertEqual(capacity["policies"]["catboost"]["false_positives"], 0)
        self.assertEqual(capacity["policies"]["catboost"]["false_negatives"], 1)
        self.assertEqual(capacity["policies"]["catboost"]["true_negatives"], 5)
        self.assertEqual(capacity["paired_deltas"]["logistic"]["catboost"]["true_positives"], 2)
        self.assertEqual(capacity["paired_deltas"]["logistic"]["catboost"]["false_positives"], -2)
        self.assertEqual(capacity["paired_deltas"]["logistic"]["catboost"]["shared_alerts"], 0)
        self.assertEqual(capacity["paired_deltas"]["amount"]["catboost"]["shared_alerts"], 1)
        self.assertEqual(capacity["uncertainty"]["status"], "withheld_short_window")
        self.assertIsNone(capacity["paired_deltas"]["logistic"]["catboost"]["delta_interval_95"])
        self.assertEqual(result["policies"]["logistic"]["brier_score"], 0.25)
        self.assertIsNone(result["policies"]["amount"]["brier_score"])

    def test_no_capacity_is_carried_and_zero_alert_precision_is_undefined(self):
        result = assess_capacity(
            [1, 1], [3599.999, 3600], [0, 1], {"control": [1, 1]},
            reference="control", budgets_bps=(5000, 10000),
        )
        half, all_rows = result["capacities"]
        self.assertEqual([block["block_index"] for block in half["blocks"]], [0, 1])
        self.assertEqual(half["available_slots"], 0)
        self.assertIsNone(half["policies"]["control"]["precision"])
        self.assertEqual(half["policies"]["control"]["recall"], 0)
        self.assertEqual(all_rows["available_slots"], 2)
        self.assertIsNone(result["policies"]["control"]["roc_auc"])

    def test_contrast_resamples_paired_time_blocks_when_supported(self):
        elapsed = np.repeat(np.arange(24) * 3600, 2)
        result = assess_capacity(
            np.tile([1, 0], 24), elapsed, np.arange(len(elapsed)),
            {"control": np.tile([0.1, 0.9], 24), "candidate": np.tile([0.9, 0.1], 24)},
            reference="control", budgets_bps=(5000,),
        )
        capacity = result["capacities"][0]
        self.assertEqual(capacity["uncertainty"]["status"], "exploratory_interval_bootstrap")
        self.assertEqual(capacity["paired_deltas"]["control"]["candidate"]["delta_interval_95"],
                         {"precision": [1.0, 1.0], "recall": [1.0, 1.0]})

    def test_rejects_unaligned_or_invalid_control_inputs(self):
        cases = (
            ([0, 2], [1, 2], [3, 4], {"control": [0, 1]}, "binary"),
            ([0, 1], [-1, 2], [3, 4], {"control": [0, 1]}, "nonnegative"),
            ([0, 1], [1, 2], [3, 3], {"control": [0, 1]}, "unique"),
            ([0, 1], [1, 2], [3, 4], {"control": [1]}, "aligned"),
            ([0, 1], [1, 2], [3, 4], {"control": [0, np.inf]}, "finite"),
        )
        for labels, elapsed, ids, scores, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                assess_capacity(labels, elapsed, ids, scores, reference="control")

        with self.assertRaisesRegex(ValueError, "between zero and one"):
            assess_capacity(self.labels, self.elapsed, self.ids, self.scores,
                            reference="logistic", calibrated=("amount",))


if __name__ == "__main__":
    unittest.main()
