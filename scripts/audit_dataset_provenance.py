"""Reproduce aggregate observations about the preserved fraud dataset."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from generate_all_versions import VERSION_COLUMNS, clean_master_from_merged, normalize_risk


SOURCE_PREFIX = "nigeria_credit_card_fraud_dataset_"
MERGED = "nigeria_credit_card_merged_v3_v4_v5.csv"
MASTER = "research_master_dataset.csv"
LABEL = "FraudFlag"
IDENTIFIER = "TransactionID"
RISKS = ("MerchantRisk", "CardRisk")
CONTEXT = ["Merchant", "Category", "CardType", "Location", "Time"]
EXACT_KEY = [*CONTEXT, "Amount"]
SPLITS = ("train", "validation", "test")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_frames(actual: pd.DataFrame, expected: pd.DataFrame, scope: str, atol: float = 0) -> None:
    try:
        pd.testing.assert_frame_equal(
            actual, expected, check_dtype=False, check_exact=atol == 0, rtol=0, atol=atol
        )
    except AssertionError:
        raise ValueError(f"Preserved rows, ordering or fields differ for {scope}.") from None


def profile(frame: pd.DataFrame) -> dict:
    label = pd.to_numeric(frame[LABEL], errors="coerce")
    amount_column = next(column for column in frame if column.startswith("Amount"))
    amount = pd.to_numeric(frame[amount_column], errors="coerce")
    timestamps = frame["Time"].astype("string")
    return {
        "rows": len(frame),
        "fraud": int(label.eq(1).sum()),
        "legitimate": int(label.eq(0).sum()),
        "invalid_or_missing_labels": int((~label.isin([0, 1])).sum()),
        "invalid_or_missing_amount": int((~np.isfinite(amount)).sum()),
        "amount_below_cent": int(amount.lt(0.01).sum()),
        "extra_exact_parsed_copies": int(frame.duplicated().sum()),
        "raw_time_only": int(timestamps.str.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", na=False).sum()),
        "missing_timestamp": int(timestamps.isna().sum()),
        "risk": {
            column: {
                "nonfinite": int((~np.isfinite(frame[column])).sum()),
                "min": float(frame[column].min()),
                "max": float(frame[column].max()),
                "distinct": int(frame[column].nunique()),
            }
            for column in RISKS
            if column in frame
        },
    }


def reconstruct_splits(root: Path, master: pd.DataFrame) -> tuple[pd.Series, dict]:
    development, test = train_test_split(
        master.index, test_size=0.2, random_state=42, stratify=master[LABEL]
    )
    train, validation = train_test_split(
        development, test_size=0.25, random_state=42, stratify=master.loc[development, LABEL]
    )
    indices = dict(zip(SPLITS, (train, validation, test)))
    split = pd.Series(index=master.index, dtype="string")
    for name, index in indices.items():
        split.loc[index] = name
    if split.isna().any():
        raise ValueError("Some canonical rows were left without a reconstructed split.")

    matched = []
    for result_root, version, name in itertools.product(
        ("results_standard_research_clean", "results_standard_research_clean_smote"),
        VERSION_COLUMNS,
        ("validation", "test"),
    ):
        path = root / result_root / version / f"RandomForest_{name}_predictions.csv"
        saved = pd.read_csv(path, usecols=["split", "transaction_id", "y_true"], dtype={"transaction_id": str})
        expected = master.loc[indices[name], [IDENTIFIER, LABEL]].reset_index(drop=True)
        if (
            list(saved["transaction_id"]) != list(expected[IDENTIFIER])
            or list(saved["y_true"]) != list(expected[LABEL])
            or not saved["split"].eq(name).all()
        ):
            raise ValueError(f"Historical split assignment differs from saved predictions in {path.name}.")
        matched.append(path.relative_to(root).as_posix())
    return split, {
        "sizes": {name: len(index) for name, index in indices.items()},
        "fraud_by_split": {name: int(master.loc[index, LABEL].sum()) for name, index in indices.items()},
        "saved_assignments_verified": matched,
    }


def provenance_groups(frame: pd.DataFrame, key: list[str]) -> dict:
    groups = frame.groupby(key, dropna=False, sort=False)
    sizes = groups.size()
    repeated = sizes.gt(1)
    mixed_labels = groups[LABEL].nunique().gt(1)
    crossed_split = groups["split"].nunique().gt(1)
    return {
        "groups": len(sizes),
        "repeated_groups": int(repeated.sum()),
        "records_in_repeated_groups": int(sizes[repeated].sum()),
        "groups_with_both_labels": int(mixed_labels.sum()),
        "groups_across_splits": int(crossed_split.sum()),
        "records_in_groups_across_splits": int(sizes[crossed_split].sum()),
        "group_split_counts": {
            name: int(value) for name, value in groups["split"].nunique().value_counts().sort_index().items()
        },
    }


def near_duplicate_groups(frame: pd.DataFrame) -> dict:
    # Connected components of adjacent amounts within an equal transaction context.
    # This is a sensitivity check, since a similar amount cannot identify a cardholder.
    ordered = frame.sort_values([*CONTEXT, "Amount"]).copy()
    previous_amount = ordered["Amount"].shift()
    same_context = ordered[CONTEXT].eq(ordered[CONTEXT].shift()).fillna(False).all(axis=1)
    tolerance = (previous_amount * 0.001).clip(lower=1)
    linked = same_context & (ordered["Amount"] - previous_amount).le(tolerance)
    ordered["near_group"] = (~linked).cumsum()
    return provenance_groups(ordered, ["near_group"])


def source_checks(data: Path, raw: pd.DataFrame) -> tuple[pd.Series, list[dict]]:
    records = []
    source_series = []
    offset = 0
    for version in ("v5", "v4", "v3"):
        path = data / f"{SOURCE_PREFIX}{version}.csv"
        frame = pd.read_csv(path)
        merged_slice = frame.iloc[:-1] if version == "v3" else frame
        end = offset + len(merged_slice)
        contained = raw.iloc[offset:end].reset_index(drop=True)
        verify_frames(merged_slice, contained, f"the {version} source slice")
        source_series.append(pd.Series(version, index=range(offset, end)))
        records.append({
            "source": path.name,
            "sha256": sha256(path),
            "rows_in_merge": len(merged_slice),
            "omitted_fraud_rows": int(frame.iloc[len(merged_slice):][LABEL].eq(1).sum()),
            "descriptive_univariate_roc_auc": {
                feature: float(roc_auc_score(frame[LABEL], frame[feature]))
                for feature in ("Amount", *RISKS)
            },
            **profile(frame),
        })
        offset = end
        if version == "v5":
            unique_v5 = frame.drop_duplicates()
        if version == "v4":
            overlap = unique_v5.merge(frame.drop_duplicates(), how="left", indicator=True)
            if not overlap["_merge"].eq("both").all():
                raise ValueError("The preserved v5 distinct rows are not a subset of v4.")
    if offset != len(raw):
        raise ValueError("The merged file contains additional rows beyond the source sequence.")
    return pd.concat(source_series), records


def source_fallbacks(raw: pd.DataFrame) -> dict:
    timestamps = raw["Time"].astype("string")
    time_only = timestamps.str.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", na=False)
    parsed_dates = pd.to_datetime(timestamps[~time_only], errors="coerce", format="mixed")
    parsed_times = pd.to_datetime(
        "2024-01-01 " + timestamps[time_only], errors="coerce", format="mixed"
    )
    return {
        "time_fallback_to_noon_rows": int(parsed_dates.isna().sum() + parsed_times.isna().sum()),
        "risk_normalization_values_changed": {
            name: int(raw[name].ne(normalize_risk(raw[name])).sum()) for name in RISKS
        },
    }


def historical_operating_point_by_origin(root: Path, origin_by_id: pd.Series) -> dict:
    artifact = root / "results_threshold_research_clean_no_smote/v5/RandomForest/best_threshold.json"
    threshold = json.loads(artifact.read_text(encoding="utf-8"))["best_threshold"]
    saved_path = root / "results_standard_research_clean/v5/RandomForest_test_predictions.csv"
    scored = pd.read_csv(saved_path, usecols=["transaction_id", "y_true", "y_proba"])
    scored["origin"] = scored["transaction_id"].map(origin_by_id)
    if scored["origin"].isna().any():
        raise ValueError("Some scored transactions have no reconstructed origin.")
    return {
        "operating_threshold": threshold,
        "pooled_roc_auc": float(roc_auc_score(scored["y_true"], scored["y_proba"])),
        "origins": {
            name: {
                "true_positive": int((subset["y_proba"].ge(threshold) & subset["y_true"].eq(1)).sum()),
                "false_positive": int((subset["y_proba"].ge(threshold) & subset["y_true"].eq(0)).sum()),
                "false_negative": int((subset["y_proba"].lt(threshold) & subset["y_true"].eq(1)).sum()),
                "true_negative": int((subset["y_proba"].lt(threshold) & subset["y_true"].eq(0)).sum()),
                "roc_auc": float(roc_auc_score(subset["y_true"], subset["y_proba"])),
            }
            for name, subset in scored.groupby("origin")
        },
    }


def run_audit(root: Path) -> dict:
    data = root / "data"
    raw = pd.read_csv(data / MERGED)
    merged_profile = profile(raw)
    source_by_raw_row, sources = source_checks(data, raw)
    first_copy = ~raw.duplicated()
    source_by_canonical_row = source_by_raw_row[first_copy].reset_index(drop=True)
    origin_by_canonical_row = source_by_canonical_row.replace({"v5": "v4"})
    raw_unique = raw[first_copy]
    raw_grouped = raw_unique.groupby(EXACT_KEY, dropna=False, sort=False)[LABEL]
    raw_contradictions = int(raw_grouped.nunique().gt(1).sum())
    fallbacks = source_fallbacks(raw_unique)
    del raw_unique, raw, raw_grouped

    master = pd.read_csv(data / MASTER, dtype={IDENTIFIER: str})
    regenerated, deduplication = clean_master_from_merged(data / MERGED)
    verify_frames(master, regenerated[VERSION_COLUMNS["v5"]], "the canonical rebuild", atol=1e-12)
    del regenerated
    if len(source_by_canonical_row) != len(master) or master[IDENTIFIER].duplicated().any():
        raise ValueError("The canonical source positions or transaction IDs are not unique.")

    versions = []
    for version, columns in VERSION_COLUMNS.items():
        path = data / f"dataset_{version}.csv"
        frame = pd.read_csv(path, dtype={IDENTIFIER: str})
        verify_frames(frame, master[columns], f"the {version} feature projection")
        versions.append({"version": version, "columns": len(columns), "file_sha256": sha256(path)})
    del frame

    split, split_report = reconstruct_splits(root, master)
    observed = master[[*EXACT_KEY, LABEL]].assign(
        split=split, first_copy_source=source_by_canonical_row, origin=origin_by_canonical_row
    )
    merchant_groups = provenance_groups(observed, ["Merchant"])

    return {
        "audit_schema_version": 1,
        "merged": {"sha256": sha256(data / MERGED), **merged_profile},
        "ordered_merge_source_slices_verified": sources,
        "all_distinct_original_v5_rows_present_in_original_v4": True,
        "preserved_input_fallbacks_after_exact_deduplication": fallbacks,
        "raw_exact_label_conflict_groups_after_deduplication": raw_contradictions,
        "rebuild_verified_in_memory": True,
        "historical_rebuild_summary": deduplication,
        "canonical": {
            "master_sha256": sha256(data / MASTER),
            "rows": len(master),
            "fraud": int(master[LABEL].sum()),
            "legitimate": int(master[LABEL].eq(0).sum()),
            "fraud_prevalence": float(master[LABEL].mean()),
            "versions": versions,
            "unique_ids": int(master[IDENTIFIER].nunique()),
            "rows_on_fixed_date": int(master["Time"].str.startswith("2024-01-01 ").sum()),
            "distinct_dates": int(master["Time"].str[:10].nunique()),
        },
        "historical_splits": split_report,
        "first_copy_source_rows_by_split": group_split_counts(observed, "first_copy_source"),
        "upstream_origin_rows_by_split": group_split_counts(observed, "origin"),
        "historical_v5_no_smote_random_forest_test_by_origin": historical_operating_point_by_origin(
            root, origin_by_canonical_row.set_axis(master[IDENTIFIER])
        ),
        "exact_label_free_key_groups": provenance_groups(observed, EXACT_KEY),
        "amount_proximity_sensitivity_groups": near_duplicate_groups(observed),
        "merchant_groups": merchant_groups,
    }


def group_split_counts(frame: pd.DataFrame, key: str) -> dict:
    counts = pd.crosstab(frame[key], frame["split"])
    fraud = frame.groupby(key)[LABEL].sum()
    return {
        name: {split: int(row[split]) for split in SPLITS} | {"fraud": int(fraud[name])}
        for name, row in counts.iterrows()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(run_audit(args.root), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
