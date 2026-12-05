"""JSON-compatible persistence for the fitted CatBoost research preprocessor.

The percentile reference contains individual observed training amounts in
sorted order. Apply the training source's access rules to the state artifact.
"""

from __future__ import annotations

from math import isfinite, isnan

import numpy as np
from sklearn.utils.validation import check_is_fitted

from research_pipeline.catboost_v2 import (
    CATEGORICAL_COLUMNS,
    CONTINUOUS_SOURCES,
    DEPENDENCIES,
    NUMERIC_COLUMNS,
    FittedCatBoostPreprocessorV2,
)


PREPROCESSOR_STATE_VERSION = "catboost-preprocessor-v2-state-1"
STATE_FIELDS = {"format_version", "feature_names", "high_amount_quantile", "source_medians", "amount_reference"}
GLOBAL_REFERENCES = ("high_amount_threshold", "global_amount_median", "global_amount_mean", "global_amount_std")
CATEGORY_REFERENCES = ("category_median", "category_mean", "category_std")
AMOUNT_REFERENCE_FIELDS = {*GLOBAL_REFERENCES, *CATEGORY_REFERENCES, "sorted_amounts"}
EMPTY_AMOUNT_REFERENCES = (0.0, 1.0, 0.0, 1.0)


def _require_fields(value: object, fields: set[str], name: str) -> None:
    if not isinstance(value, dict) or value.keys() != fields:
        raise ValueError(f"Invalid fields in {name}")


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite JSON number")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite JSON number") from error
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite JSON number")
    return number


def _feature_names(value: object) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(name, str) for name in value):
        raise ValueError("feature_names must be a nonempty list of strings")
    names = set(value)
    if len(names) != len(value) or not names <= set(CATEGORICAL_COLUMNS + NUMERIC_COLUMNS):
        raise ValueError("feature_names contains duplicate or unsupported features")
    for feature, sources in DEPENDENCIES.items():
        if feature in names and not names.issuperset(sources):
            raise ValueError(f"feature_names is missing source columns for {feature}")
    return value


def _category_reference(value: object, name: str) -> dict[str, float]:
    if not isinstance(value, dict) or not all(isinstance(category, str) for category in value):
        raise ValueError(f"{name} must map category strings to numbers or null")
    result = {}
    for category, raw_number in value.items():
        number = float("nan") if raw_number is None else _number(raw_number, name)
        if number <= 0:
            raise ValueError(f"{name} requires positive observed values")
        result[category] = number
    return result


def _amount_reference(state: dict, columns: list[str]) -> dict:
    _require_fields(state, AMOUNT_REFERENCE_FIELDS, "amount_reference")
    references = {name: _number(state[name], name) for name in GLOBAL_REFERENCES}
    amounts = state["sorted_amounts"]
    if not isinstance(amounts, list) or not amounts:
        raise ValueError("sorted_amounts must be a nonempty array")
    observed = np.fromiter((_number(amount, "sorted_amounts") for amount in amounts), dtype=float, count=len(amounts))
    categories = {name: _category_reference(state[name], name) for name in CATEGORY_REFERENCES}

    if "Amount" in columns:
        if min(references.values()) <= 0 or observed[0] <= 0 or (observed[1:] < observed[:-1]).any():
            raise ValueError("Amount references require positive values and sorted observed amounts")
    elif tuple(references.values()) != EMPTY_AMOUNT_REFERENCES or observed.tolist() != [0.0]:
        raise ValueError("Invalid default amount references for schema without Amount")

    median, mean, std = (categories[name] for name in CATEGORY_REFERENCES)
    if not (median.keys() == mean.keys() == std.keys()):
        raise ValueError("Category amount reference keys must match")
    if bool(median) != ("Category" in columns and "Amount" in columns):
        raise ValueError("Category amount references do not match the fitted schema")
    for category, value in median.items():
        if isnan(value) != isnan(mean[category]) or (isnan(value) and not isnan(std[category])):
            raise ValueError("Category amount references have inconsistent missing statistics")
    return {**references, **categories, "sorted_amounts": observed}


def _decode(state: object) -> tuple[list[str], float, dict, dict]:
    _require_fields(state, STATE_FIELDS, "preprocessor state")
    if state["format_version"] != PREPROCESSOR_STATE_VERSION:
        raise ValueError("Unsupported preprocessor state format_version")
    columns = _feature_names(state["feature_names"])
    quantile = _number(state["high_amount_quantile"], "high_amount_quantile")
    if not 0 <= quantile <= 1:
        raise ValueError("high_amount_quantile must be between zero and one")
    medians = state["source_medians"]
    _require_fields(medians, set(columns).intersection(CONTINUOUS_SOURCES), "source_medians")
    medians = {feature: _number(value, feature) for feature, value in medians.items()}
    for feature, value in medians.items():
        if feature == "Amount":
            if value <= 0:
                raise ValueError("Amount median must be positive")
        elif not 0 <= value <= 1:
            raise ValueError(f"{feature} median must be between zero and one")
    return columns, quantile, medians, _amount_reference(state["amount_reference"], columns)


def preprocessor_to_state(preprocessor: FittedCatBoostPreprocessorV2) -> dict:
    """Encode a fitted preprocessor as a versioned dictionary of JSON values."""
    from scripts.ml_pipeline_core import LeakageSafeFeatureEngineer

    if type(preprocessor) is not FittedCatBoostPreprocessorV2:
        raise TypeError("Expected the fitted CatBoost v2 preprocessor")
    check_is_fitted(preprocessor, ["feature_names_in_", "source_medians_", "feature_engineer_"])
    engineer = preprocessor.feature_engineer_
    if type(engineer) is not LeakageSafeFeatureEngineer:
        raise TypeError("Expected the fitted research feature engineer")
    references = {name: float(getattr(engineer, name + "_")) for name in GLOBAL_REFERENCES}
    for name in CATEGORY_REFERENCES:
        mapping = getattr(engineer, name + "_")
        references[name] = {category: None if isnan(value) else float(value) for category, value in mapping.items()}
    references["sorted_amounts"] = engineer.sorted_amounts_.tolist()
    state = {
        "format_version": PREPROCESSOR_STATE_VERSION,
        "feature_names": preprocessor.feature_names_in_.tolist(),
        "high_amount_quantile": float(preprocessor.high_amount_quantile),
        "source_medians": dict(preprocessor.source_medians_),
        "amount_reference": references,
    }
    _decode(state)
    return state


def preprocessor_from_state(state: dict) -> FittedCatBoostPreprocessorV2:
    """Restore validated numerical and categorical state without a refit."""
    from scripts.ml_pipeline_core import LeakageSafeFeatureEngineer

    columns, quantile, medians, references = _decode(state)
    engineer = LeakageSafeFeatureEngineer(quantile)
    for name, value in references.items():
        setattr(engineer, name + "_", value)
    preprocessor = FittedCatBoostPreprocessorV2(quantile)
    preprocessor.feature_names_in_ = np.asarray(columns, dtype=object)
    preprocessor.n_features_in_ = len(columns)
    preprocessor.categorical_columns_ = [feature for feature in columns if feature in CATEGORICAL_COLUMNS]
    preprocessor.numeric_columns_ = [feature for feature in columns if feature in NUMERIC_COLUMNS]
    preprocessor.source_medians_ = medians
    preprocessor.feature_engineer_ = engineer
    return preprocessor
