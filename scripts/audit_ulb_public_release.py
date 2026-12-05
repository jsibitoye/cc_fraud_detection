"""Audit the hash-pinned public ULB/Worldline release against its published schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research_pipeline.ulb_benchmark import PREDICTORS, SOURCE_COLUMNS, ULB_FEATURES, _verified_source, load_ulb


SOURCE_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
QUANTILES = (0, 0.01, 0.25, 0.5, 0.75, 0.99, 1)


def profile(frame):
    return {
        "quantiles": {str(q): {name: float(value) for name, value in values.items()}
                      for q, values in frame.quantile(QUANTILES).to_dict(orient="index").items()},
        "mean": {name: float(value) for name, value in frame.mean().items()},
        "standard_deviation": {name: float(value) for name, value in frame.std().items()},
        "outliers_abs_global_z_above_5": ((frame - frame.mean()).abs() > frame.std() * 5).sum().to_dict(),
    }


def duplicate_profile(keys, labels):
    repeats = keys.duplicated(keep=False)
    repeated = keys.loc[repeats].assign(Class=labels.loc[repeats])
    grouped = repeated.groupby(list(keys.columns), sort=False, dropna=False)["Class"].agg(["size", "nunique"])
    return {"groups": len(grouped), "rows_in_groups": int(repeats.sum()),
            "extra_copies": int(repeats.sum()) - len(grouped),
            "contradictory_groups": int(grouped["nunique"].gt(1).sum()),
            "rows_in_contradictory_groups": int(grouped.loc[grouped["nunique"].gt(1), "size"].sum())}


def audit(source):
    cohort = load_ulb(source, SOURCE_SHA256)
    with _verified_source(source, SOURCE_SHA256) as stream:
        frame = pd.read_csv(stream, float_precision="round_trip", skip_blank_lines=False)
    if tuple(frame.columns) != SOURCE_COLUMNS or not frame.Class.isin((0, 1)).all():
        raise ValueError("The release schema or binary outcomes are invalid")
    counts = frame.Class.value_counts().to_dict()
    if counts != {0: 284315, 1: 492}:
        raise ValueError("Original labels disagree with documented publisher totals")
    feature_names = list(ULB_FEATURES)
    predictors = frame.loc[:, list(PREDICTORS)]
    hours = frame.Time.floordiv(3600).astype(int)
    periods = frame.groupby(hours).Class.agg(rows="size", fraud="sum")
    equal_time_groups = frame.Time.value_counts()
    development = cohort.development()
    overlap = cohort.final_features().merge(
        pd.concat([item.features for item in development.values()]).drop_duplicates(),
        on=feature_names, how="left", indicator=True, validate="many_to_one",
    )["_merge"].eq("both")
    subset = frame.loc[:, feature_names]
    return frame, periods, {
        "source_sha256": SOURCE_SHA256, "source_bytes": source.stat().st_size,
        "rows": len(frame), "columns": list(frame.columns), "column_count": len(frame.columns),
        "dtypes": frame.dtypes.astype(str).to_dict(), "class_counts": counts,
        "fraud_prevalence": counts[1] / len(frame), "missing_by_column": frame.isna().sum().to_dict(),
        "nonfinite_by_column": (~np.isfinite(frame)).sum().to_dict(),
        "invalid_labels": int((~frame.Class.isin((0, 1))).sum()),
        "negative_time_or_amount_rows": int(frame[["Time", "Amount"]].lt(0).any(axis=1).sum()),
        "zero_amount_rows_by_class": frame.loc[frame.Amount.eq(0), "Class"].value_counts().to_dict(),
        "exact_complete_records": duplicate_profile(frame, frame.Class),
        "exact_predictors_including_time": duplicate_profile(predictors, frame.Class),
        "exact_model_features_excluding_time": duplicate_profile(subset, frame.Class),
        "quantized_model_feature_sensitivity": {
            "rule": "All 29 released predictors round to the same 0.001 grid cells, ignoring Time; heuristic only",
            **duplicate_profile(subset.round(3), frame.Class),
        },
        "time": {"minimum_elapsed_seconds": int(frame.Time.min()), "maximum_elapsed_seconds": int(frame.Time.max()),
                 "source_nondecreasing": bool(frame.Time.is_monotonic_increasing),
                 "unique_elapsed_seconds": int(frame.Time.nunique()), "largest_elapsed_time_tie": int(equal_time_groups.max()),
                 "elapsed_seconds_with_ties": int(equal_time_groups.gt(1).sum()),
                 "hourly_counts": periods.reset_index(names="elapsed_hour").to_dict(orient="records")},
        "features": {"overall": profile(subset),
                     "by_class": {str(label): profile(part[feature_names]) for label, part in frame.groupby("Class")}},
        "pearson_predictor_and_label_correlation": frame.corr().to_dict(),
        "role_assignments": cohort.metadata(),
        "exact_evaluation_model_inputs_seen_in_mature_development": int(overlap.sum()),
        "known_dataset_caveats": ["Upstream PCA fitting sample and timing undisclosed",
                                  "No card, merchant, account or terminal identifiers",
                                  "Time is relative elapsed seconds; outcome availability times unavailable",
                                  "Single public source and two elapsed days do not support source-level or national transfer claims"],
    }


def plot(frame, periods, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    rate = periods.fraud / periods.rows * 100_000
    axes[0].plot(periods.index, rate, color="#145886", linewidth=1.8)
    axes[0].set(xlabel="Elapsed hour", ylabel="Fraud labels per 100,000 payments", title="Hourly prevalence")
    for label, name, color in ((0, "Legitimate label", "#145886"), (1, "Fraud label", "#a34324")):
        amounts = np.log1p(frame.loc[frame.Class.eq(label), "Amount"].to_numpy())
        axes[1].hist(amounts, bins=np.linspace(0, np.log1p(frame.Amount.max()), 31), density=True,
                     histtype="step", linewidth=1.8, label=name, color=color)
    axes[1].set(xlabel="log(1 + reported amount)", ylabel="Density", title="Amount by recorded class")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("ULB / Worldline · September 2013 public release")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new output directory")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    frame, periods, result = audit(args.data)
    (args.output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(frame, periods, args.output / "ulb-exploratory.png")


if __name__ == "__main__":
    main()
