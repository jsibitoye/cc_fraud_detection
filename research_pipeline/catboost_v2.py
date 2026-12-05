"""Fitted, schema-checked CatBoost preprocessing for new research artifacts.

Historical ml_pipeline_core.CatBoostFeatureSafeModel is intentionally separate.
Compatibility on complete rows does not validate this pipeline's fraud quality.
"""
from __future__ import annotations

from datetime import date, time, timedelta
from decimal import Decimal
from numbers import Real

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


CATEGORICAL_COLUMNS = ("Merchant", "Category", "SubCategory", "CardType", "Location")
NUMERIC_COLUMNS = (
    "Amount", "HighAmountFlag", "IsNightTransaction", "MerchantRisk", "CardRisk",
    "Hour", "AmountLog", "AmountToCategoryMedian", "AmountZScoreByCategory",
    "AmountPercentile", "NightHighAmountFlag", "RiskScoreComposite",
)
# Missing source cells are filled before calculating dependent features. In
# particular, a missing risk cell must not become a fabricated zero-risk term.
CONTINUOUS_SOURCES = ("Amount", "MerchantRisk", "CardRisk")
DISCRETE_SOURCES = {"IsNightTransaction": (0, 1), "Hour": tuple(range(24))}
MISSING_CATEGORY = "__CCFD_MISSING_V2__"
DEPENDENCIES = {
    "HighAmountFlag": ("Amount",),
    "AmountLog": ("Amount",),
    "AmountToCategoryMedian": ("Amount", "Category"),
    "AmountZScoreByCategory": ("Amount", "Category"),
    "AmountPercentile": ("Amount",),
    "NightHighAmountFlag": ("Amount", "IsNightTransaction"),
    "RiskScoreComposite": ("Amount", "IsNightTransaction", "MerchantRisk", "CardRisk"),
}


class FittedCatBoostPreprocessorV2(TransformerMixin, BaseEstimator):
    """Learn medians and amount references from one training partition only.

    Missing cells are supported; missing/extra/duplicate columns are errors.
    This contract describes research features, not a production event schema.
    """

    def __init__(self, high_amount_quantile: float = 0.90):
        self.high_amount_quantile = high_amount_quantile

    @staticmethod
    def _frame(X) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Named features must be supplied as a pandas DataFrame")
        if X.empty:
            raise ValueError("At least one feature row is required")
        if X.columns.has_duplicates or not all(isinstance(c, str) for c in X.columns):
            raise ValueError("Feature names must be unique strings")
        unknown = sorted(set(X.columns) - set(CATEGORICAL_COLUMNS + NUMERIC_COLUMNS))
        if unknown:
            raise ValueError(f"Unsupported feature columns: {unknown}")
        for feature, parents in DEPENDENCIES.items():
            if feature in X.columns and (missing := sorted(set(parents) - set(X.columns))):
                raise ValueError(f"Missing source columns for {feature}: {missing}")
        result = X.copy()
        for col in X.columns:
            if col in NUMERIC_COLUMNS:
                source = result[col]
                kind = getattr(source.dtype, "kind", None)
                if kind in ("c", "M", "m"):
                    raise ValueError(f"Invalid semantic numeric type in {col}")
                if kind not in ("b", "i", "u", "f"):
                    for value in source:
                        if value is None or value is pd.NA:
                            continue
                        if isinstance(value, (complex, np.complexfloating, date, time, timedelta,
                                              np.datetime64, np.timedelta64)):
                            raise ValueError(f"Invalid semantic numeric type in {col}")
                        if not isinstance(value, (Real, Decimal, str)):
                            raise ValueError(f"Invalid semantic numeric type in {col}")
                        if isinstance(value, str) and not value.strip():
                            raise ValueError(f"Empty numeric text in {col} is not a missing cell")
                try:
                    values = pd.to_numeric(source, errors="raise").astype(float)
                except (ValueError, TypeError, OverflowError) as error:
                    raise ValueError(f"Invalid numeric values in {col}") from error
                if (source.notna() & values.isna()).any():
                    raise ValueError(f"Numeric conversion would discard a nonmissing value in {col}")
                if np.isinf(values.to_numpy()).any():
                    raise ValueError(f"Infinite numeric values in {col}")
                if col in DISCRETE_SOURCES:
                    if values.isna().any() or not values.isin(DISCRETE_SOURCES[col]).all():
                        raise ValueError(f"{col} requires a nonmissing permitted integer value")
                if col == "Amount" and (values.dropna() <= 0).any():
                    raise ValueError("Amount requires positive values in this research contract")
                if col in ("MerchantRisk", "CardRisk") and not values.dropna().between(0, 1).all():
                    raise ValueError(f"{col} requires values between zero and one")
                if col in ("HighAmountFlag", "NightHighAmountFlag") and not values.dropna().isin([0, 1]).all():
                    raise ValueError(f"{col} requires Boolean values or missing cells")
                result[col] = values
            else:
                observed = result[col].dropna()
                if not all(isinstance(value, str) for value in observed):
                    raise ValueError(f"{col} requires strings or missing cells; no implicit string conversion")
                if observed.eq(MISSING_CATEGORY).any():
                    raise ValueError(f"Reserved missing-category token supplied in {col}")
                result[col] = result[col].astype(object).where(result[col].notna(), MISSING_CATEGORY)
        if "Hour" in result and "IsNightTransaction" in result:
            expected = result["Hour"].isin([23, 0, 1, 2, 3, 4, 5]).astype(int)
            if not expected.eq(result["IsNightTransaction"]).all():
                raise ValueError("Hour contradicts the supplied IsNightTransaction")
        return result

    @staticmethod
    def _engineering_frame(X: pd.DataFrame, medians: dict) -> pd.DataFrame:
        result = X.copy()
        for col, median in medians.items():
            result[col] = result[col].fillna(median)
        return result

    @staticmethod
    def _transform_engineered(frame: pd.DataFrame, engineer) -> pd.DataFrame:
        # Check raw arithmetic before the preserved historical helper replaces
        # infinities with neutral values. Keep its legitimate category/global
        # fallback policy and rounding unchanged for representable values.
        if "Category" in frame and "Amount" in frame:
            category = frame["Category"].astype("string")
            amount = frame["Amount"].to_numpy(dtype=float)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                if "AmountToCategoryMedian" in frame:
                    median = category.map(engineer.category_median_).fillna(engineer.global_amount_median_)
                    ratio = amount / median.to_numpy(dtype=float)
                    if not np.isfinite(ratio).all():
                        raise ValueError("Nonfinite derived arithmetic in AmountToCategoryMedian")
                if "AmountZScoreByCategory" in frame:
                    mean = category.map(engineer.category_mean_).fillna(engineer.global_amount_mean_)
                    std = category.map(engineer.category_std_).fillna(engineer.global_amount_std_)
                    score = (amount - mean.to_numpy(dtype=float)) / std.to_numpy(dtype=float)
                    if not np.isfinite(score).all():
                        raise ValueError("Nonfinite derived arithmetic in AmountZScoreByCategory")
        return engineer.transform(frame)

    def fit(self, X, y=None):
        # Import by package path so a fresh process can deserialize the state.
        from scripts.ml_pipeline_core import LeakageSafeFeatureEngineer

        # A failed refit invalidates the old fitted state. Publish new state
        # only after every calculation succeeds; never mix old/new statistics.
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        if not isinstance(self.high_amount_quantile, (float, int)) or not 0 <= self.high_amount_quantile <= 1:
            raise ValueError("high_amount_quantile must be between zero and one")
        frame = self._frame(X)
        numeric = [col for col in frame.columns if col in NUMERIC_COLUMNS]
        missing = [col for col in numeric if frame[col].isna().all()]
        if missing:
            raise ValueError(f"Entire numeric training columns are missing: {missing}")
        medians = {
            col: float(frame[col].median()) for col in numeric if col in CONTINUOUS_SOURCES
        }
        if not all(np.isfinite(value) for value in medians.values()):
            raise ValueError("Training medians are nonfinite")
        engineer = LeakageSafeFeatureEngineer(self.high_amount_quantile).fit(frame, y)
        references = [engineer.global_amount_median_, engineer.global_amount_mean_,
                      engineer.global_amount_std_, engineer.high_amount_threshold_]
        if not np.isfinite(references).all():
            raise ValueError("Training amount references are nonfinite")
        for mapping in (engineer.category_median_, engineer.category_mean_, engineer.category_std_):
            if any(np.isinf(value) for value in mapping.values()):
                raise ValueError("Training category references overflowed")
        engineered = self._transform_engineered(self._engineering_frame(frame, medians), engineer)
        if not np.isfinite(engineered[numeric].to_numpy(dtype=float)).all():
            raise ValueError("Engineering produced unsupported numeric training values")
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        self.categorical_columns_ = [col for col in frame.columns if col in CATEGORICAL_COLUMNS]
        self.numeric_columns_ = numeric
        self.source_medians_ = medians
        self.feature_engineer_ = engineer
        return self

    def transform(self, X):
        check_is_fitted(self, ["feature_names_in_", "feature_engineer_", "source_medians_"])
        frame = self._frame(X)
        missing = sorted(set(self.feature_names_in_) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(self.feature_names_in_))
        if missing or extra:
            raise ValueError(f"Feature schema mismatch; missing={missing}, extra={extra}")
        frame = frame.loc[:, self.feature_names_in_]
        result = self._transform_engineered(self._engineering_frame(frame, self.source_medians_), self.feature_engineer_)
        for col in self.numeric_columns_:
            if not np.isfinite(result[col].to_numpy(dtype=float)).all():
                raise ValueError(f"Engineering produced nonfinite values in {col}")
        return result.loc[:, self.feature_names_in_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        if input_features is not None and not np.array_equal(input_features, self.feature_names_in_):
            raise ValueError("input_features must match the fitted feature names")
        return self.feature_names_in_.copy()


def probability_for_class(probabilities, classes, label=1):
    """Resolve the probability column from model metadata, never its position."""
    values, labels = np.asarray(probabilities), np.asarray(classes)
    if labels.ndim != 1 or values.ndim != 2 or values.shape[1] != len(labels):
        raise ValueError("Probability shape does not match class metadata")
    if len(np.unique(labels)) != len(labels):
        raise ValueError("Duplicate class metadata")
    columns = np.flatnonzero(labels == label)
    if len(columns) != 1:
        raise ValueError(f"Requested class {label!r} is absent from class metadata")
    return values[:, columns[0]]


class FittedCatBoostModelV2:
    """Apply an explicitly fitted v2 preprocessor to a compatible classifier."""

    format_version = "catboost-fitted-v2"

    def __init__(self, preprocessor: FittedCatBoostPreprocessorV2, model):
        check_is_fitted(preprocessor, ["feature_names_in_", "source_medians_"])
        self.preprocessor = preprocessor
        self.model = model

    @property
    def classes_(self):
        return self.model.classes_

    def predict(self, X):
        return self.model.predict(self.preprocessor.transform(X), thread_count=1)

    def predict_proba(self, X):
        return self.model.predict_proba(self.preprocessor.transform(X), thread_count=1)

    def predict_fraud_proba(self, X):
        return probability_for_class(self.predict_proba(X), self.classes_, label=1)
