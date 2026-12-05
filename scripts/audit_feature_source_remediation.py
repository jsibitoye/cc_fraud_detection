"""Aggregate supplemental diagnostics for the preserved synthetic fraud lineage."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


PRIOR_DIGEST = "20d2a66c0a4b96154d21fc6fc41fd54a1e66078d3203954e9426764765d8c484"
GENERATOR = "bdfecbf:datagen.py"
GENERATOR_BLOB = "b9038cc63d49dfb55411e6c111a54509957de4ba"
NUMERIC = [
    "Amount", "Hour", "HighAmountFlag", "IsNightTransaction", "MerchantRisk", "CardRisk",
    "RiskScoreComposite", "AmountPercentile", "AmountToCategoryMedian", "AmountZScoreByCategory",
]
CATEGORICAL = ["Merchant", "Category", "CardType", "Location", "SubCategory"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_bound_inputs(root, prior_file):
    if sha256(prior_file) != PRIOR_DIGEST:
        raise ValueError("The reviewed provenance audit does not match the documented digest")
    prior = json.loads(prior_file.read_text(encoding="utf-8"))
    sources = prior["ordered_merge_source_slices_verified"]
    binds = {source["source"]: source["sha256"] for source in sources}
    binds["nigeria_credit_card_merged_v3_v4_v5.csv"] = prior["merged"]["sha256"]
    binds["research_master_dataset.csv"] = prior["canonical"]["master_sha256"]
    for name, expected in binds.items():
        if sha256(root / "data" / name) != expected:
            raise ValueError(f"Retained input has changed: {name}")

    raw = pd.read_csv(root / "data/nigeria_credit_card_merged_v3_v4_v5.csv")
    master = pd.read_csv(root / "data/research_master_dataset.csv", dtype={"TransactionID": str})
    labels = np.concatenate([
        np.repeat(source["source"].removesuffix(".csv").rsplit("_", 1)[-1], source["rows_in_merge"])
        for source in sources
    ])
    first = ~raw.duplicated()
    origin = pd.Series(labels[first], index=master.index).replace({"v5": "v4"})
    raw = raw.loc[first, ["Amount", "FraudFlag", "HighAmountFlag", "IsNightTransaction", "MerchantRisk", "CardRisk"]]
    raw = raw.reset_index(drop=True)
    if (len(raw) != len(master) or not raw["FraudFlag"].eq(master["FraudFlag"]).all()
            or not raw["Amount"].round(2).eq(master["Amount"]).all()):
        raise ValueError("Canonical ordering does not match reviewed rebuild at required fields")
    return master, raw, origin, binds


def generator_merchants(root):
    blob = subprocess.check_output(["git", "rev-parse", GENERATOR], cwd=root, text=True).strip()
    if blob != GENERATOR_BLOB:
        raise ValueError("Unexpected original generator blob")
    source_code = subprocess.check_output(["git", "show", GENERATOR], cwd=root, text=True, encoding="utf-8")
    for node in ast.parse(source_code).body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "merchants"
                                               for target in node.targets):
            return set(ast.literal_eval(node.value))
    raise ValueError("The verified generator has no merchant vocabulary declaration")


def profile_numeric(frame, origin):
    by_origin = {}
    for name in NUMERIC:
        series = frame[name]
        if series.isna().any() or not np.isfinite(series).all():
            raise ValueError(f"Unexpected missing or nonfinite value in {name}")
        groups = {}
        for source, data in frame.groupby(origin):
            amount = data[name]
            groups[source] = {
                "distinct_values": int(amount.nunique()),
                "p01_p25_p50_p75_p99": amount.quantile([0.01, 0.25, 0.50, 0.75, 0.99]).tolist(),
                "min": float(amount.min()),
                "max": float(amount.max()),
                "fraud_roc_auc_with_feature_as_score": float(roc_auc_score(data["FraudFlag"], amount)),
            }
        by_origin[name] = {
            "origin_v4_roc_auc_with_feature_as_score": float(roc_auc_score(origin.eq("v4"), series)),
            "origins": groups,
        }
    return by_origin


def profile_vocabularies(frame, origin):
    result = {}
    for name in CATEGORICAL:
        v3 = set(frame.loc[origin.eq("v3"), name])
        v4 = set(frame.loc[origin.eq("v4"), name])
        result[name] = {
            "v3_distinct": len(v3), "v4_distinct": len(v4), "overlap_distinct": len(v3 & v4),
            "v3_rows_exclusive_to_origin": int(frame.loc[origin.eq("v3"), name].isin(v3 - v4).sum()),
            "v4_rows_exclusive_to_origin": int(frame.loc[origin.eq("v4"), name].isin(v4 - v3).sum()),
        }
    return result


def confusion_counts(labels, selected):
    return {
        "tp": int((labels & selected).sum()), "fp": int((~labels & selected).sum()),
        "tn": int((~labels & ~selected).sum()), "fn": int((labels & ~selected).sum()),
    }


def source_signatures(root, master, origin, split):
    merchants = generator_merchants(root)
    historical_train = split.eq("train")
    frequencies = master.loc[historical_train, "Merchant"].astype(str).value_counts(normalize=True)
    merchant_code = master["Merchant"].map(frequencies).fillna(0.0)
    code_bounds = {
        name: {"min": float(values.min()), "max": float(values.max())}
        for name, values in merchant_code[historical_train].groupby(origin)
    }
    cutoff = (code_bounds["v3"]["max"] + code_bounds["v4"]["min"]) / 2
    rules = {
        "recovered_generator_merchant_vocabulary": master["Merchant"].isin(merchants),
        "train_only_merchant_frequency_code": merchant_code.gt(cutoff),
        "both_risks_at_most_one_third": master["MerchantRisk"].le(1/3 + 1e-12) & master["CardRisk"].le(1/3 + 1e-12),
        "raw_clock_on_half_hour_grid_not_a_model_input": master["Time"].str[-5:].isin(["00:00", "30:00"]),
        "date_january_1_2024_not_a_model_input": master["Time"].str[:10].eq("2024-01-01"),
    }
    manifest_path = root / "evidence/baseline-c8de58f.json"
    summary_rel = "results_standard_research_clean/v5/summary.json"
    summaries = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    summary_expected = next(item["sha256"] for item in summaries if item["path"] == summary_rel)
    summary_path = root / summary_rel
    if sha256(summary_path) != summary_expected:
        raise ValueError("v5 RF feature declaration does not match the evidence manifest")
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "v4_generator_merchants": sorted(merchants),
        "v5_historical_feature_summary_sha256": summary_expected,
        "models_used_merchant": "Merchant" in summary_data["feature_columns"],
        "merchant_codes": {
            "training_only_bounds": code_bounds,
            "training_origin_labels_used_to_place_cutoff": True,
            "cutoff_for_v4": cutoff,
            "codes_colliding_between_origins": len(set(merchant_code[historical_train & origin.eq("v3")])
                                                    & set(merchant_code[historical_train & origin.eq("v4")])),
            "unseen_test_rows": int(master.loc[split.eq("test"), "Merchant"].map(frequencies).isna().sum()),
        },
        "confusion_matrices_v4_is_positive_by_split": {
            name: {role: confusion_counts(origin[split.eq(role)].eq("v4"), expected[split.eq(role)])
                   for role in ("train", "validation", "test")}
            for name, expected in rules.items()
        },
    }


def derived_changes(master, split, origin):
    train = master.loc[split.eq("train")]
    amount = master["Amount"]
    category = master["Category"]
    amount_by_train_category = train.groupby("Category")["Amount"]
    train_cut = float(train["Amount"].quantile(0.9))
    high = amount.ge(train_cut).astype(int)
    train_median = amount_by_train_category.median()
    train_mean = amount_by_train_category.mean()
    train_std = amount_by_train_category.std().replace(0, np.nan)
    amount_cdf = np.searchsorted(np.sort(train["Amount"].to_numpy()), amount, side="right") / len(train)
    train_reference = {
        "HighAmountFlag": high,
        "AmountPercentile": np.round(amount_cdf, 6),
        "AmountToCategoryMedian": (amount / category.map(train_median).fillna(train["Amount"].median())).round(6),
        "AmountZScoreByCategory": ((amount - category.map(train_mean).fillna(train["Amount"].mean()))
                                  / category.map(train_std).fillna(train["Amount"].std())).round(6),
        "RiskScoreComposite": (0.3 * master["MerchantRisk"] + 0.3 * master["CardRisk"]
                               + 0.25 * high + 0.15 * master["IsNightTransaction"]).round(6),
    }
    errors = pd.DataFrame({name: np.abs(master[name] - values) for name, values in train_reference.items()})
    return {
        "archive_pooled_p90": float(amount.quantile(0.9)),
        "reconstructed_training_p90": train_cut,
        "training_reference_definition": "Statistics of the preserved final training split under the existing formulas",
        "absolute_tolerance_for_counting_changes": 1e-9,
        "by_origin_on_exposed_test": {
            name: {feature: {"different": int(values.gt(1e-9).sum()), "max_abs_difference": float(values.max())}
                   for feature, values in differences.items()}
            for name, differences in errors.loc[split.eq("test")].groupby(origin)
        },
    }


def lineage_checks(master, raw, origin):
    night = master["Hour"].isin([23, 0, 1, 2, 3, 4, 5]).astype(int)
    # Original v4 branch rules from the recovered source. Evaluate originals before pooled scaling.
    v4 = origin.eq("v4")
    fraud = master["FraudFlag"].eq(1)
    merchant = master["Merchant"]
    card = master["CardType"]
    mr = merchant.isin(["LuxuryStore", "OnlineMall"]) | (fraud & merchant.eq("ElectroMart"))
    cr = card.eq("VirtualCard") | (fraud & card.eq("MasterCard"))
    return {
        "archived_night_recompute_mismatches": int(master["IsNightTransaction"].ne(night).sum()),
        "original_night_to_canonical_changed_by_origin": {
            name: int(raw.loc[index.index, "IsNightTransaction"].ne(index).sum())
            for name, index in master["IsNightTransaction"].groupby(origin)
        },
        "raw_v4_rows_matching_class_conditioned_merchantrisk_formula": int(raw.loc[v4, "MerchantRisk"].eq(mr[v4]).sum()),
        "raw_v4_rows_matching_class_conditioned_cardrisk_formula": int(raw.loc[v4, "CardRisk"].eq(cr[v4]).sum()),
        "canonical_merchant_risk_not_equal_to_pooled_one_third_scaling": int(
            (~np.isclose(master["MerchantRisk"], raw["MerchantRisk"] / 3, rtol=0, atol=1e-12)).sum()
        ),
        "canonical_card_risk_not_equal_to_pooled_one_third_scaling": int(
            (~np.isclose(master["CardRisk"], raw["CardRisk"] / 3, rtol=0, atol=1e-12)).sum()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prior-audit", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / "scripts"))
    from audit_dataset_provenance import reconstruct_splits

    master, raw, origin, hashes = load_bound_inputs(args.root, args.prior_audit)
    split, split_report = reconstruct_splits(args.root, master)
    combined = master[["FraudFlag"]].assign(origin=origin)
    base_rates = {
        name: {"rows": len(part), "fraud": int(part["FraudFlag"].sum()),
               "legitimate": int(part["FraudFlag"].eq(0).sum()), "prevalence": float(part["FraudFlag"].mean())}
        for name, part in combined.groupby("origin")
    }
    test = split.eq("test")
    frac_v4 = base_rates["v4"]["prevalence"]
    frac_v3 = base_rates["v3"]["prevalence"]
    result = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.root, text=True).strip(),
        "prior_provenance_sha256": PRIOR_DIGEST,
        "input_artifacts_sha256": hashes,
        "historical_split_match": split_report,
        "fraud_prevalence_by_origin": base_rates,
        "fraud_prevalence_v4_to_v3_ratio": frac_v4 / frac_v3,
        "fraud_roc_auc_using_v4_origin_only_as_score": float(roc_auc_score(master.loc[test, "FraudFlag"], origin[test].eq("v4"))),
        "source_signatures": source_signatures(args.root, master, origin, split),
        "numeric_distributions_on_exposed_test": profile_numeric(master.loc[test], origin[test]),
        "categorical_vocabularies_on_all_preserved_rows": profile_vocabularies(master, origin),
        "derived_feature_training_reference_changes": derived_changes(master, split, origin),
        "lineage_checks": lineage_checks(master, raw, origin),
        "fitted_models": 0,
    }
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
