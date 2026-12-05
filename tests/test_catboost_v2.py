"""Software regressions only; the tiny fixture is not a fraud experiment."""
from copy import deepcopy
from datetime import date, datetime, timedelta
from decimal import Decimal
import json
import os
import pickle
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from pandas.testing import assert_frame_equal
from sklearn.exceptions import NotFittedError
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from research_pipeline.catboost_v2 import (
    FittedCatBoostModelV2, FittedCatBoostPreprocessorV2, MISSING_CATEGORY, probability_for_class,
)
from scripts import ml_pipeline_core as core

SERIALIZATION_CHILD_PEAK_BYTES = None


class NumericProbe:
    classes_ = np.array([0, 1])

    def predict_proba(self, X, **kwargs):
        values = X["CardRisk"].to_numpy(dtype=float)
        return np.column_stack([1 - values, values])

    def predict(self, X, **kwargs):
        return (X["CardRisk"].to_numpy(dtype=float) >= .5).astype(int)


def fixture():
    return pd.DataFrame({
        "Amount": [10., 20., 30., 40.], "Category": ["A", "A", "B", "B"],
        "CardRisk": [.1, .2, .3, .4], "MerchantRisk": [.2, .4, .6, .8],
        "IsNightTransaction": [0., 1., 0., 1.], "HighAmountFlag": [0., 0., 0., 1.],
        "AmountPercentile": [.25, .5, .75, 1.], "RiskScoreComposite": [0., 0., 0., 0.],
    })


class CatBoostV2Tests(unittest.TestCase):
    def setUp(self):
        self.training = fixture()
        self.preprocessor = FittedCatBoostPreprocessorV2().fit(self.training)
        self.wrapper = FittedCatBoostModelV2(self.preprocessor, NumericProbe())

    def test_missing_cells_are_batch_invariant(self):
        for col in ("CardRisk", "MerchantRisk", "Amount"):
            with self.subTest(column=col):
                row = self.training.iloc[[0]].copy()
                row[col] = np.nan
                batch = pd.concat([row, self.training.iloc[[3]]], ignore_index=True)
                assert_frame_equal(self.preprocessor.transform(row), self.preprocessor.transform(batch).iloc[[0]])
                np.testing.assert_array_equal(self.wrapper.predict_proba(row)[0], self.wrapper.predict_proba(batch)[0])
                np.testing.assert_array_equal(self.wrapper.predict(row), self.wrapper.predict(batch)[:1])

    def test_missing_risk_uses_training_median_in_dependent_feature(self):
        row = self.training.iloc[[0]].copy()
        row["CardRisk"] = np.nan
        result = self.preprocessor.transform(row)
        self.assertAlmostEqual(result["CardRisk"].iloc[0], .25)
        self.assertAlmostEqual(result["RiskScoreComposite"].iloc[0], .30 * .25 + .30 * .2)

    def test_validation_cannot_change_fitted_statistics(self):
        source = deepcopy(self.preprocessor.source_medians_)
        amounts = self.preprocessor.feature_engineer_.sorted_amounts_.copy()
        shifted = self.training.copy()
        shifted["Amount"] = 1000000.
        shifted["CardRisk"] = 1.
        self.preprocessor.transform(shifted)
        self.assertEqual(self.preprocessor.source_medians_, source)
        np.testing.assert_array_equal(self.preprocessor.feature_engineer_.sorted_amounts_, amounts)

    def test_missing_column_rejected_but_missing_cells_supported(self):
        with self.assertRaisesRegex(ValueError, "Missing source columns|schema mismatch"):
            self.preprocessor.transform(self.training.drop(columns=["CardRisk"]))
        missing_cells = self.training.copy()
        missing_cells["CardRisk"] = np.nan
        self.assertTrue((self.preprocessor.transform(missing_cells)["CardRisk"] == .25).all())

    def test_extra_and_duplicate_columns_rejected(self):
        for frame in (self.training.assign(FraudFlag=0), self.training.assign(Hour=12),
                      pd.concat([self.training, self.training[["Amount"]]], axis=1)):
            with self.subTest(columns=list(frame.columns)), self.assertRaises(ValueError):
                self.preprocessor.transform(frame)

    def test_reordered_columns_have_identical_output(self):
        assert_frame_equal(self.preprocessor.transform(self.training),
                           self.preprocessor.transform(self.training.loc[:, self.training.columns[::-1]]))

    def test_categorical_missing_and_unseen_values_are_stable(self):
        row = self.training.iloc[[0]].copy()
        row["Category"] = pd.Categorical([None])
        self.assertEqual(self.preprocessor.transform(row)["Category"].iloc[0], MISSING_CATEGORY)
        row["Category"] = "Unknown"
        self.assertEqual(self.preprocessor.transform(row)["Category"].iloc[0], "Unknown")
        row["Category"] = MISSING_CATEGORY
        with self.assertRaisesRegex(ValueError, "Reserved"):
            self.preprocessor.transform(row)
        with self.assertRaisesRegex(ValueError, "Reserved"):
            FittedCatBoostPreprocessorV2().fit(row)
        row["Category"] = 1
        with self.assertRaisesRegex(ValueError, "requires strings"):
            self.preprocessor.transform(row)
        row["Category"] = "NEVER_SEEN"
        batch = pd.concat([row, self.training], ignore_index=True)
        assert_frame_equal(self.preprocessor.transform(row), self.preprocessor.transform(batch).iloc[[0]])
        self.assertEqual(self.preprocessor.transform(row)["Category"].iloc[0], "NEVER_SEEN")

    def test_entire_missing_training_numeric_column_rejected(self):
        for column in self.preprocessor.numeric_columns_:
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "Entire numeric training|requires a nonmissing"):
                FittedCatBoostPreprocessorV2().fit(self.training.assign(**{column: np.nan}))

    def test_invalid_numeric_values_rejected(self):
        for value in (np.inf, -np.inf, "not-a-number"):
            frame = self.training.copy()
            frame["CardRisk"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.preprocessor.transform(frame)

    def test_dependencies_cannot_be_fabricated(self):
        with self.assertRaisesRegex(ValueError, "Missing source columns"):
            FittedCatBoostPreprocessorV2().fit(self.training.drop(columns=["MerchantRisk"]))

    def test_requires_fitting_and_named_nonempty_rows(self):
        with self.assertRaises(NotFittedError):
            FittedCatBoostPreprocessorV2().transform(self.training)
        with self.assertRaises(TypeError):
            self.preprocessor.transform(self.training.to_numpy())
        with self.assertRaises(ValueError):
            self.preprocessor.transform(self.training.iloc[:0])

    def test_training_path_fits_on_fold_not_validation(self):
        # Execute control flow using a deterministic test double, no classifier
        # training or hyperparameter sampling. The last two rows are validation.
        fits, validations = [], []

        class Fold:
            def split(self, X, y):
                yield np.arange(4), np.arange(4, 6)

        class Probe:
            classes_ = np.array([0, 1])
            def __init__(self, **kwargs):
                pass

            def fit(self, X, y, **kwargs):
                fits.append(X.copy())

            def predict_proba(self, X, **kwargs):
                validations.append(X.copy())
                return np.tile([.5, .5], (len(X), 1))

        X = pd.concat([self.training, self.training.iloc[:2]], ignore_index=True)
        X.loc[4:, "CardRisk"] = np.nan
        X.loc[4:, "Amount"] = 1000000.
        with patch.object(core, "CatBoostClassifier", Probe), patch.object(core, "ParameterSampler", return_value=[{}]):
            model, _, _ = core.run_search_for_catboost(X, pd.Series([0, 1, 0, 1, 0, 1]), Fold(), False)
        self.assertIsInstance(model, FittedCatBoostModelV2)
        self.assertEqual(len(fits), 2)
        self.assertTrue((validations[0]["CardRisk"] == .25).all())
        self.assertTrue((validations[0]["AmountPercentile"] == 1.).all())

    def test_observed_amount_statistics_match_hand_calculation(self):
        train = pd.DataFrame({
            "Amount": [10., np.nan, 30., 100., 100., np.nan],
            "Category": ["A", "A", "A", "B", "B", "C"],
            "HighAmountFlag": [0.] * 6, "AmountPercentile": [0.] * 6,
            "AmountToCategoryMedian": [0.] * 6, "AmountZScoreByCategory": [0.] * 6,
        })
        p = FittedCatBoostPreprocessorV2().fit(train)
        engineer = p.feature_engineer_
        self.assertEqual(p.source_medians_["Amount"], 65.)
        self.assertEqual(engineer.global_amount_median_, 65.)
        self.assertEqual(engineer.global_amount_mean_, 60.)
        self.assertAlmostEqual(engineer.global_amount_std_, np.sqrt(2200.))
        self.assertEqual(engineer.category_median_["A"], 20.)
        self.assertEqual(engineer.category_mean_["A"], 20.)
        self.assertAlmostEqual(engineer.category_std_["A"], np.sqrt(200.))
        self.assertTrue(np.isnan(engineer.category_std_["B"]))
        self.assertTrue(np.isnan(engineer.category_median_["C"]))
        self.assertEqual(engineer.high_amount_threshold_, 100.)
        np.testing.assert_array_equal(engineer.sorted_amounts_, [10., 30., 100., 100.])
        result = p.transform(train)
        np.testing.assert_array_equal(result["AmountPercentile"], [.25, .5, .5, 1., 1., .5])
        np.testing.assert_array_equal(result["HighAmountFlag"], [0, 0, 0, 1, 1, 0])
        self.assertEqual(result["AmountToCategoryMedian"].iloc[1], 3.25)
        self.assertEqual(result["AmountZScoreByCategory"].iloc[1], round(45 / np.sqrt(200), 6))
        self.assertEqual(result["AmountToCategoryMedian"].iloc[5], 1.)
        self.assertEqual(result["AmountZScoreByCategory"].iloc[5], round(5 / np.sqrt(2200), 6))
        probe = train.iloc[[3, 5]].copy()
        probe["Amount"] = [150., 65.]
        probe.iloc[1, probe.columns.get_loc("Category")] = "unseen"
        out = p.transform(probe)
        self.assertEqual(out["AmountZScoreByCategory"].iloc[0], round(50 / np.sqrt(2200), 6))
        self.assertEqual(out["AmountToCategoryMedian"].iloc[1], 1.)
        self.assertEqual(out["AmountZScoreByCategory"].iloc[1], round(5 / np.sqrt(2200), 6))

    def test_discrete_sources_and_detectable_contradictions_are_rejected(self):
        for field, values in (("IsNightTransaction", [np.nan, .5, 2, -1]), ("Hour", [np.nan, 12.5, 24, -1])):
            for value in values:
                frame = self.training.assign(Hour=[12, 0, 18, 23])
                frame[field] = value
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "permitted integer"):
                    FittedCatBoostPreprocessorV2().fit(frame)
        p = FittedCatBoostPreprocessorV2().fit(self.training.assign(Hour=[12, 0, 18, 23]))
        for frame in (self.training.assign(Hour=12), self.training.assign(Hour=[12, 0, 18, 23], IsNightTransaction=np.nan)):
            with self.assertRaises(ValueError):
                p.transform(frame)
        self.assertNotIn("Hour", p.source_medians_)
        self.assertNotIn("IsNightTransaction", p.source_medians_)

    def test_supported_version_schemas_recompute_owned_features(self):
        from scripts.generate_all_versions import VERSION_COLUMNS
        base = self.training.assign(Merchant="shop", CardType="Visa", Location="Lagos", SubCategory="sub",
                                    Hour=[12, 0, 18, 23], AmountLog=0., AmountToCategoryMedian=0.,
                                    AmountZScoreByCategory=0., NightHighAmountFlag=0.)
        owned = ["HighAmountFlag", "AmountLog", "AmountToCategoryMedian", "AmountZScoreByCategory",
                 "AmountPercentile", "NightHighAmountFlag", "RiskScoreComposite"]
        for version, columns in VERSION_COLUMNS.items():
            features = [c for c in columns if c not in core.EXCLUDED_MODEL_COLUMNS]
            train = base[features]
            p = FittedCatBoostPreprocessorV2().fit(train)
            row = train.iloc[[0]].copy()
            row["Amount"] = np.nan
            expected = p.transform(row)
            contradictory = row.copy()
            for col in owned:
                if col in contradictory:
                    contradictory[col] = 1 - expected[col] if "Flag" in col else -999.
            with self.subTest(version=version):
                assert_frame_equal(p.transform(contradictory), expected)
                self.assertEqual(list(expected.columns), features)

    def test_no_mutation_and_failed_refit_invalidates_state(self):
        caller = self.training.copy(deep=True)
        state = pickle.dumps(vars(self.preprocessor), protocol=5)
        self.preprocessor.transform(self.training)
        assert_frame_equal(caller, self.training)
        self.assertEqual(state, pickle.dumps(vars(self.preprocessor), protocol=5))
        with self.assertRaises(ValueError):
            self.preprocessor.fit(self.training.assign(Amount=np.nan))
        self.assertFalse(any(name.endswith("_") for name in vars(self.preprocessor)))
        with self.assertRaises(NotFittedError):
            self.preprocessor.transform(self.training)
        self.preprocessor.fit(self.training)
        # Failure after validating a changed schema must also leave no old state.
        with patch.object(core.LeakageSafeFeatureEngineer, "fit", side_effect=RuntimeError("fixture failure")):
            with self.assertRaises(RuntimeError):
                self.preprocessor.fit(self.training.drop(columns=["AmountPercentile"]))
        with self.assertRaises(NotFittedError):
            self.preprocessor.get_feature_names_out()

    def test_overflowing_training_statistics_leave_no_fitted_state(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with self.assertRaisesRegex(ValueError, "nonfinite|overflowed"):
                self.preprocessor.fit(self.training.assign(Amount=1e308))
        with self.assertRaises(NotFittedError):
            self.preprocessor.transform(self.training)

    def test_semantically_invalid_numeric_inputs_fail_without_mutation(self):
        invalid = [
            .2 + 7j, complex(.2, float("inf")), complex(float("nan"), 0),
            datetime(2025, 1, 1), date(2025, 1, 1), timedelta(days=1),
            np.datetime64("2025-01-01"), np.timedelta64(1, "D"), pd.NaT,
            "", "   ", "\t", b"0.2",
        ]
        for value in invalid:
            with self.subTest(value=repr(value)):
                frame = self.training.copy()
                # Object storage also verifies scalar validation, independent
                # of pandas' whole-column dtype shortcuts.
                frame["CardRisk"] = pd.Series([value, .2, .3, .4], dtype=object)
                caller = frame.copy(deep=True)
                frozen = pickle.dumps(vars(self.preprocessor), protocol=5)
                with self.assertRaisesRegex(ValueError, "semantic numeric|Empty numeric"):
                    self.preprocessor.transform(frame)
                self.assertEqual(frozen, pickle.dumps(vars(self.preprocessor), protocol=5))
                assert_frame_equal(frame, caller, check_exact=True)
                p = FittedCatBoostPreprocessorV2().fit(self.training)
                with self.assertRaisesRegex(ValueError, "semantic numeric|Empty numeric"):
                    p.fit(frame)
                with self.assertRaises(NotFittedError):
                    p.transform(self.training)
        for values in (pd.date_range("2025-01-01", periods=4),
                       pd.to_timedelta([1, 2, 3, 4], unit="D"),
                       np.array([.2 + 7j] * 4)):
            with self.subTest(dtype=str(values.dtype)):
                frame = self.training.assign(Amount=values)
                with self.assertRaisesRegex(ValueError, "semantic numeric"):
                    self.preprocessor.transform(frame)
                with self.assertRaisesRegex(ValueError, "semantic numeric"):
                    FittedCatBoostPreprocessorV2().fit(frame)

    def test_real_numeric_strings_and_explicit_nulls_remain_supported(self):
        for values in (["0.1", "2e-1", None, ".4"],
                       [Decimal("0.1"), np.float64(.2), pd.NA, .4],
                       pd.array([.1, .2, pd.NA, .4], dtype="Float64")):
            with self.subTest(values=str(values)):
                frame = self.training.assign(CardRisk=values)
                p = FittedCatBoostPreprocessorV2().fit(frame)
                np.testing.assert_array_equal(p.transform(frame)["CardRisk"], [.1, .2, .2, .4])
                np.testing.assert_array_equal(self.preprocessor.transform(frame)["CardRisk"], [.1, .2, .25, .4])

    def test_finite_amount_overflow_rejected_before_historical_fallback(self):
        for column in ("AmountToCategoryMedian", "AmountZScoreByCategory"):
            with self.subTest(feature=column):
                train = pd.DataFrame({"Amount": [.1, .2], "Category": ["A", "A"], column: [1., 1.]})
                p = FittedCatBoostPreprocessorV2().fit(train)
                row = train.iloc[[0]].assign(Amount=1e308)
                caller = row.copy(deep=True)
                frozen = pickle.dumps(vars(p), protocol=5)
                with self.assertRaisesRegex(ValueError, "Nonfinite derived arithmetic in " + column):
                    p.transform(row)
                self.assertEqual(frozen, pickle.dumps(vars(p), protocol=5))
                assert_frame_equal(row, caller, check_exact=True)
                # Preserve legitimate zero-variance and unseen-category
                # fallbacks, and permit large representable arithmetic.
                p.transform(row.assign(Amount=1e100))
                constant = train.assign(Amount=10.)
                q = FittedCatBoostPreprocessorV2().fit(constant)
                known = q.transform(constant.iloc[[0]].assign(Amount=20.))[column].iloc[0]
                unseen = q.transform(constant.iloc[[0]].assign(Amount=20., Category="NEW"))[column].iloc[0]
                self.assertEqual(known, 2. if column == "AmountToCategoryMedian" else 10.)
                self.assertEqual(known, unseen)

    def test_relevant_sklearn_interfaces(self):
        copied = clone(self.preprocessor)
        self.assertEqual(copied.get_params(), {"high_amount_quantile": .9})
        with self.assertRaises(NotFittedError):
            copied.transform(self.training)
        copied.set_params(high_amount_quantile=.75)
        out = copied.fit_transform(self.training)
        self.assertEqual(copied.n_features_in_, len(self.training.columns))
        np.testing.assert_array_equal(copied.get_feature_names_out(), self.training.columns)
        self.assertEqual(out.shape, self.training.shape)
        with self.assertRaises(ValueError):
            copied.get_feature_names_out(["wrong"])

    def test_probability_selection_uses_classes_metadata(self):
        np.testing.assert_array_equal(probability_for_class([[.8, .2]], [1, 0]), [.8])
        np.testing.assert_array_equal(probability_for_class([[.2, .8]], [0, 1]), [.8])
        for classes in ([0, 2], [1, 1], [1]):
            with self.subTest(classes=classes), self.assertRaises(ValueError):
                probability_for_class([[.8, .2]], classes)

    def test_real_fixed_configuration_training_path(self):
        # Authorized software integration: 32 synthetic rows, two folds, one
        # fixed configuration, three iterations, depth two, one thread.
        X = pd.concat([self.training] * 8, ignore_index=True)
        X["Amount"] = np.arange(1., 33.)
        y = pd.Series([0, 1] * 16)
        cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
        records = []
        actual_fit = core._fit_native_catboost_v2

        def observe_fit(X_part, y_part, params):
            result = actual_fit(X_part, y_part, params)
            records.append((result, X_part.copy()))
            return result

        config = {"iterations": 3, "depth": 2, "learning_rate": .1, "l2_leaf_reg": 3, "border_count": 32}
        with patch.object(core, "_fit_native_catboost_v2", side_effect=observe_fit), \
             patch.object(core, "ParameterSampler", side_effect=AssertionError("No search is authorized")):
            model, selected, _ = core.run_search_for_catboost(X, y, cv, False, fixed_params=config)
        self.assertEqual(selected, config)
        self.assertEqual(len(records), 3)
        self.assertEqual(len({id(m.preprocessor) for m, _ in records}), 3)
        self.assertEqual(len({id(m.preprocessor.feature_engineer_) for m, _ in records}), 3)
        for fitted, part in records:
            self.assertEqual(fitted.preprocessor.source_medians_["Amount"], part["Amount"].median())
            np.testing.assert_array_equal(fitted.preprocessor.feature_engineer_.sorted_amounts_, np.sort(part["Amount"]))
            self.assertEqual(fitted.model.feature_names_, list(X.columns))
            self.assertEqual(fitted.model.get_cat_feature_indices(), [X.columns.get_loc("Category")])
            self.assertEqual(fitted.model.get_params()["thread_count"], 1)
            self.assertEqual(fitted.model.tree_count_, 3)
            self.assertEqual(fitted.predict(X).shape, (32,))
            probabilities = fitted.predict_proba(X)
            self.assertEqual(probabilities.shape, (32, 2))
            column = np.flatnonzero(np.asarray(fitted.classes_) == 1)[0]
            np.testing.assert_array_equal(fitted.predict_fraud_proba(X), probabilities[:, column])
        before = dict(records[1][0].preprocessor.source_medians_)
        records[0][0].preprocessor.source_medians_["Amount"] = -100.
        self.assertEqual(records[1][0].preprocessor.source_medians_, before)

    def test_fresh_process_serialization_and_unseen_category(self):
        global SERIALIZATION_CHILD_PEAK_BYTES
        # Four rows, three iterations, one thread: software fixture only.
        model = CatBoostClassifier(iterations=3, depth=2, thread_count=1, verbose=False,
                                   random_seed=42, allow_writing_files=False)
        model.fit(self.preprocessor.transform(self.training), [0, 1, 0, 1], cat_features=["Category"])
        wrapped = FittedCatBoostModelV2(self.preprocessor, model)
        row = self.training.iloc[[0]].copy()
        row["Category"] = "NEVER_SEEN"
        row["CardRisk"] = np.nan
        expected = wrapped.predict_proba(row)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "engineering_fixture_v2.joblib"
            data = Path(directory) / "input.json"
            joblib.dump(wrapped, path)
            row.to_json(data, orient="split")
            command = ("import json,joblib,pandas as pd,sys; "
                       "m=joblib.load(sys.argv[1]); X=pd.read_json(sys.argv[2],orient='split'); "
                       "p=m.predict_proba(X).tolist(); "
                       "from scripts.verify_m1a import peak_working_set_bytes; "
                       "print(json.dumps({'probabilities':p,'peak_bytes':peak_working_set_bytes()}))")
            result = subprocess.run([sys.executable, "-B", "-c", command, str(path), str(data)],
                                    cwd=Path(__file__).resolve().parents[1],
                                    env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                                         "MKL_NUM_THREADS": "1"},
                                    check=True, capture_output=True, text=True, timeout=60)
            measured = json.loads(result.stdout)
            SERIALIZATION_CHILD_PEAK_BYTES = measured["peak_bytes"]
            np.testing.assert_allclose(np.asarray(measured["probabilities"]), expected, atol=1e-15, rtol=0)


if __name__ == "__main__":
    unittest.main()
