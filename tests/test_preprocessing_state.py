"""Check exact inference parity and fail-closed fitted state loading."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.exceptions import NotFittedError

from research_pipeline.catboost_v2 import FittedCatBoostPreprocessorV2
from research_pipeline.preprocessing_state import (
    PREPROCESSOR_STATE_VERSION,
    preprocessor_from_state,
    preprocessor_to_state,
)
from scripts.ml_pipeline_core import LeakageSafeFeatureEngineer


def training_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "Category": ["A", "A", "B", "B", "C", None],
        "Amount": [10.0, 30.0, 100.0, 100.0, None, 60.0],
        "IsNightTransaction": [0, 1, 1, 0, 0, 1],
        "Hour": [10, 0, 23, 6, 10, 5],
        "CardRisk": [0.0, 0.1, 0.9, 0.5, None, 0.4],
        "MerchantRisk": [0.1, 0.8, 0.2, 0.0, 0.5, None],
        "HighAmountFlag": [0, 0, 1, 1, 0, 0],
        "AmountLog": [0.0] * 6,
        "AmountToCategoryMedian": [0.0] * 6,
        "AmountZScoreByCategory": [0.0] * 6,
        "AmountPercentile": [0.0] * 6,
        "NightHighAmountFlag": [0, 0, 1, 1, 0, 0],
        "RiskScoreComposite": [0.0] * 6,
    })


class PreprocessingStateTests(unittest.TestCase):
    def setUp(self):
        self.training = training_frame()
        self.fitted = FittedCatBoostPreprocessorV2(0.75).fit(self.training)
        self.state = preprocessor_to_state(self.fitted)

    def test_exact_round_trip_with_missing_unseen_and_derived_features(self):
        self.assertEqual(self.state["format_version"], PREPROCESSOR_STATE_VERSION)
        reference = self.state["amount_reference"]
        self.assertEqual(reference["sorted_amounts"], [10.0, 30.0, 60.0, 100.0, 100.0])
        self.assertIsNone(reference["category_std"]["B"])
        self.assertIsNone(reference["category_median"]["C"])

        encoded = json.dumps(self.state, allow_nan=False, sort_keys=True)
        with patch.object(FittedCatBoostPreprocessorV2, "fit", side_effect=AssertionError("unexpected refit")), \
             patch.object(LeakageSafeFeatureEngineer, "fit", side_effect=AssertionError("unexpected refit")):
            restored = preprocessor_from_state(json.loads(encoded))

        probe = self.training.copy()
        probe.loc[0, "Category"] = "unseen"
        probe.loc[0, "Amount"] = 100.0
        probe.loc[1, "CardRisk"] = None
        probe.loc[1, "Amount"] = None
        probe.loc[1, "AmountPercentile"] = 12.0
        probe = probe[probe.columns[::-1]]
        expected = self.fitted.transform(probe)
        assert_frame_equal(expected, restored.transform(probe), check_exact=True)
        assert_frame_equal(expected.iloc[[1]], restored.transform(probe.iloc[[1]]), check_exact=True)
        self.assertEqual(restored.get_feature_names_out().tolist(), self.training.columns.tolist())
        self.assertEqual(preprocessor_to_state(restored), self.state)

    def test_accepts_research_schemas_without_amount_or_category(self):
        for columns in (["MerchantRisk"], ["Amount"], ["Category"], ["Category", "Amount"]):
            with self.subTest(columns=columns):
                frame = self.training[columns]
                fitted = FittedCatBoostPreprocessorV2().fit(frame)
                state = json.loads(json.dumps(preprocessor_to_state(fitted), allow_nan=False))
                restored = preprocessor_from_state(state)
                assert_frame_equal(fitted.transform(frame), restored.transform(frame), check_exact=True)

    def test_decoded_state_is_independent_of_input_document(self):
        state = deepcopy(self.state)
        restored = preprocessor_from_state(state)
        expected = restored.transform(self.training)
        state["feature_names"].clear()
        state["source_medians"]["Amount"] = 1.0
        state["amount_reference"]["sorted_amounts"].reverse()
        state["amount_reference"]["category_mean"].clear()
        assert_frame_equal(expected, restored.transform(self.training), check_exact=True)

    def test_rejects_unknown_versions_malformed_schema_and_statistics(self):
        bad_values = [
            (("format_version",), "future", "format_version"),
            (("feature_names",), [], "feature_names"),
            (("feature_names",), ["Amount", "Amount"], "duplicate"),
            (("feature_names",), ["FraudFlag"], "unsupported"),
            (("feature_names",), ["AmountPercentile"], "missing source"),
            (("high_amount_quantile",), True, "finite JSON"),
            (("high_amount_quantile",), 1.01, "between zero and one"),
            (("source_medians",), {}, "source_medians"),
            (("source_medians", "Amount"), 0, "positive"),
            (("source_medians", "CardRisk"), 1.2, "between zero and one"),
            (("amount_reference", "sorted_amounts"), [10, 0], "sorted"),
            (("amount_reference", "sorted_amounts"), [[10, 20]], "finite JSON"),
            (("amount_reference", "high_amount_threshold"), float("inf"), "finite JSON"),
            (("amount_reference", "global_amount_std"), 0, "positive"),
            (("amount_reference", "category_median"), {"A": 10.0}, "keys must match"),
            (("amount_reference", "category_mean", "C"), 50.0, "inconsistent"),
            (("amount_reference", "category_std", "B"), float("nan"), "finite JSON"),
        ]
        for path, value, pattern in bad_values:
            with self.subTest(path=path, value=value):
                state = deepcopy(self.state)
                item = state
                for name in path[:-1]:
                    item = item[name]
                item[path[-1]] = value
                with self.assertRaisesRegex(ValueError, pattern):
                    preprocessor_from_state(state)

    def test_rejects_extra_state_fields_and_unfitted_estimator(self):
        with self.assertRaisesRegex(ValueError, "Invalid fields"):
            preprocessor_from_state({**self.state, "extra": "configuration"})
        with self.assertRaises(NotFittedError):
            preprocessor_to_state(FittedCatBoostPreprocessorV2())


if __name__ == "__main__":
    unittest.main()
