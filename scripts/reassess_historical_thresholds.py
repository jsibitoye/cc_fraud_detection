"""Compare historical imbalance recipes with thresholds selected on archived validation scores."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.reproduce_historical_predictions import (
    MODELS,
    SETUPS,
    VERSIONS,
    default_metrics,
    operating_points,
    read_predictions,
    verified_file,
)


def select_validation_f1(labels, scores):
    """Maximize F1 over distinct levels, preferring fewer alerts at equal F1."""
    order = np.argsort(-scores, kind="stable")
    ranked_scores = scores[order]
    level_ends = np.r_[np.flatnonzero(ranked_scores[1:] != ranked_scores[:-1]), len(scores) - 1]
    true_positives = np.cumsum(labels[order])[level_ends]
    f1 = 2 * true_positives / (labels.sum() + level_ends + 1)
    best = int(np.argmax(f1))
    # The archives require both classes, so a positive maximum always exists.
    return {"threshold": float(ranked_scores[level_ends[best]]), "alerts": int(level_ends[best] + 1),
            "f1": float(f1[best])}


def compare(root: Path):
    manifest = json.loads((root / "evidence/baseline-c8de58f.json").read_text(encoding="utf-8"))
    hashes = {entry["path"]: entry for entry in manifest["files"]}
    cohort_ids = {}
    pairs = []
    for version in VERSIONS:
        for family in MODELS:
            arms = {}
            for setup, prediction_root, _ in SETUPS:
                frames = {}
                input_digests = {}
                for split in ("validation", "test"):
                    source = f"{prediction_root}/{version}/{family}_{split}_predictions.csv"
                    frames[split] = read_predictions(verified_file(root, source, hashes), split)
                    identity = frames[split][["transaction_id", "y_true"]]
                    if not identity.equals(cohort_ids.setdefault(split, identity)):
                        raise ValueError(f"{source} differs from the common historical {split} population")
                    input_digests[split] = hashes[source]["sha256"]
                validation = frames["validation"]
                test = frames["test"]
                selected = select_validation_f1(validation["y_true"].to_numpy(), validation["y_proba"].to_numpy())
                fixed, tuned = operating_points(test, np.array([0.5, selected["threshold"]]))
                arms[setup] = {"prediction_sha256": input_digests, "validation_selected": selected,
                               "archived_default": default_metrics(test), "common_fixed_0_50": fixed,
                               "validation_selected_f1": tuned}
            pairs.append({"version": version, "family": family, "arms": arms})

    if set(cohort_ids["validation"]["transaction_id"]) & set(cohort_ids["test"]["transaction_id"]):
        raise ValueError("Archived validation and test predictions share row IDs")
    summaries = {}
    for policy in ("archived_default", "common_fixed_0_50", "validation_selected_f1"):
        deltas = [pair["arms"]["SMOTE"][policy]["f1"] - pair["arms"]["No-SMOTE"][policy]["f1"]
                  for pair in pairs]
        summaries[policy] = {"smote_higher": sum(value > 0 for value in deltas),
                             "ties": sum(value == 0 for value in deltas),
                             "mean_paired_f1_difference": mean(deltas),
                             "paired_f1_difference_range": [min(deltas), max(deltas)]}
    return {"purpose": "retrospective threshold sensitivity on exposed synthetic data",
            "baseline_revision": manifest["baseline_revision"], "paired_configurations": len(pairs),
            "selection": "maximize validation F1 at distinct archived scores; ties prefer fewer alerts",
            "summaries": summaries, "pairs": pairs}


if __name__ == "__main__":
    print(json.dumps(compare(Path(__file__).resolve().parents[1]), indent=2, allow_nan=False))
