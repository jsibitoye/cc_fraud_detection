"""Regressions for the exact historical feature-value evidence contract."""
import unittest

import pandas as pd

from scripts.verify_m1a import exact_feature_comparison


class ExactFeatureComparisonTests(unittest.TestCase):
    def test_tolerance_sized_difference_is_rejected_and_reported(self):
        historical = pd.DataFrame({"risk": [.2]})
        candidate = pd.DataFrame({"risk": [.200001]})
        with self.assertRaisesRegex(AssertionError, '"mismatch_count": 1') as context:
            exact_feature_comparison(historical, candidate)
        self.assertIn('"maximum_absolute_difference":', str(context.exception))
        self.assertIn('"check_exact": true', str(context.exception))

    def test_equal_values_allow_disclosed_storage_differences(self):
        historical = pd.DataFrame({"Amount": [10, 20], "risk": [.2, .3], "Category": ["A", "B"]})
        candidate = historical.astype({"Amount": float, "Category": object})
        report = exact_feature_comparison(historical, candidate)
        self.assertTrue(report["check_exact"])
        self.assertFalse(report["check_dtype"])
        self.assertEqual(report["numeric_mismatch_count"], 0)
        self.assertEqual(report["numeric_columns"]["Amount"]["maximum_absolute_difference"], 0.)

    def test_category_values_and_order_remain_part_of_exact_check(self):
        historical = pd.DataFrame({"risk": [.2], "Category": ["A"]})
        for candidate in (historical.assign(Category="B"), historical[["Category", "risk"]]):
            with self.subTest(columns=list(candidate.columns)), self.assertRaises(AssertionError):
                exact_feature_comparison(historical, candidate)


if __name__ == "__main__":
    unittest.main()
