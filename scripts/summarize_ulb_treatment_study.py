"""Publish aggregate tables and figures from a pinned ULB treatment evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


VISUAL_ARMS = (
    ("logistic-unweighted-full-1702", "Logistic · unweighted", "#245b91"),
    ("logistic-smote-full-1702", "Logistic · SMOTE", "#aa4b24"),
    ("forest-unweighted-full-1702", "Random Forest · unweighted", "#28665b"),
    ("catboost-unweighted-full-1702", "CatBoost · unweighted", "#774f85"),
)


def compact_curve(curve):
    """Preserve vertical jumps and remove redundant points without releasing thresholds."""
    recall, precision = curve["recall"], curve["precision"]
    if (not isinstance(recall, list) or not isinstance(precision, list)
            or not recall or len(recall) != len(precision)):
        raise ValueError("Invalid public precision-recall curve shape")
    # Validate every point, including points discarded by compaction. Do not
    # propagate nonnumeric values or private extension records to the report.
    for values in (recall, precision):
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values):
            raise ValueError("Invalid public precision-recall probability")
    if any(left < right for left, right in zip(recall, recall[1:])):
        raise ValueError("Public recall must be nonincreasing")
    keep = [row for row in range(len(recall)) if row == 0 or row == len(recall) - 1
            or recall[row] != recall[row - 1] or recall[row] != recall[row + 1]]
    return {key: [curve[key][row] for row in keep] for key in ("recall", "precision")}


def public_calibration_bins(rows):
    """Project only the public bin schema; suppress singleton score/outcome values."""
    def probability(value):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("Invalid public calibration probability")
        return value

    result = []
    for row in rows:
        if type(row["n"]) is not int or row["n"] < 1:
            raise ValueError("Invalid populated calibration bin count")
        lower, upper = probability(row["lower"]), probability(row["upper"])
        if lower >= upper:
            raise ValueError("Invalid public calibration bin boundaries")
        singleton = row["n"] == 1
        # Never forward extension fields from the private result document.
        result.append({"lower": lower, "upper": upper, "n": row["n"],
                       "average_prediction": None if singleton else probability(row["average_prediction"]),
                       "event_rate": None if singleton else probability(row["event_rate"])})
    return result


def public_probability(value, *, nullable=False):
    if nullable and value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Invalid public probability")
    return value


def public_threshold_policy(row):
    """Project aggregate threshold results; never forward private extensions."""
    def count(value):
        if type(value) is not int or value < 0:
            raise ValueError("Invalid public policy count")
        return value

    result = {key: count(row[key]) for key in
              ("rows", "positives", "tp", "fp", "fn", "tn", "reviews")}
    for key in ("precision", "recall", "f1", "fpr", "fnr", "threshold"):
        result[key] = public_probability(row[key], nullable=True)
    rate = row["alerts_per_1000"]
    if type(rate) not in (int, float) or not 0 <= rate <= 1000:
        raise ValueError("Invalid public alert rate")
    result["alerts_per_1000"] = rate
    result["hypothetical_cost"] = {key: count(row["hypothetical_cost"][key])
                                   for key in ("1_0_20", "1_2_100", "1_5_500")}
    tp, fp, fn, tn = (result[key] for key in ("tp", "fp", "fn", "tn"))
    if (result["rows"] != tp + fp + fn + tn or result["positives"] != tp + fn
            or result["reviews"] != tp + fp
            or (result["threshold"] is None and result["reviews"] != 0)):
        raise ValueError("Inconsistent public policy counts")
    return result


def summarize(document):
    selected = document["populations"]["all"]
    sensitivity = document["populations"]["exclude_exact_model_input_overlap"]
    primary = selected["paired_threshold_contrast"]["primary_arm"]
    models = []
    for name, metrics in selected["arms"].items():
        family, treatment, feature_set, seed = name.rsplit("-", maxsplit=3)
        models.append({"name": name, "family": family, "treatment": treatment, "feature_set": feature_set, "seed": int(seed),
                       "average_precision": public_probability(metrics["average_precision"]), "roc_auc": public_probability(metrics["roc_auc"]),
                       "brier_score": public_probability(metrics["brier_score"]), "calibration_bins": public_calibration_bins(metrics["calibration_bins"]),
                       "precision_recall": compact_curve(metrics["precision_recall"]),
                       "fixed_threshold": public_threshold_policy(metrics["policies"]["common_calibrated_0_50"]),
                       "validation_threshold": public_threshold_policy(metrics["policies"]["validation_f1"]),
                       "raw_fixed_threshold": public_threshold_policy(metrics["policies"]["common_raw_0_50"]),
                       "validation_fpr_0_001": public_threshold_policy(metrics["policies"]["validation_fpr_0_001"]),
                       "validation_fpr_0_01": public_threshold_policy(metrics["policies"]["validation_fpr_0_01"]),
                       "capacities": metrics["capacity"]})
    return {"dataset": "ULB / Worldline real anonymized card transactions", "result_scope": "Exploratory, reused public chronological evaluation",
            "rows": selected["rows"], "fraud": selected["fraud"], "models": models,
            "amount_first": selected["amount_first"], "uniform_random": selected["uniform_random"],
            "primary_contrast": selected["paired_threshold_contrast"]["paired_contrasts"][primary],
            "paired_threshold_contrasts": selected["paired_threshold_contrast"]["paired_contrasts"],
            "uncertainty": {key: value for key, value in selected["paired_threshold_contrast"].items() if key != "paired_contrasts"},
            "exact_overlap_sensitivity": {"rows": sensitivity["rows"], "fraud": sensitivity["fraud"],
                                           "primary_contrast": sensitivity["paired_threshold_contrast"]["paired_contrasts"][primary],
                                           "hourly_captured_fraud": {name: arm["capacity"]["hourly_5_per_1000"]["tp"]
                                                                     for name, arm in sensitivity["arms"].items()}},
            "development_label_support": document["development_label_support"], "cohort": document["cohort"],
            "freeze_sha256": document["freeze_sha256"], "source_and_runtime": document["provenance"]}


def plots(summary, path):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    styles = ("-", "--", "-.", ":")
    models = {model["name"]: model for model in summary["models"]}
    for (name, label, color), style in zip(VISUAL_ARMS, styles, strict=True):
        metrics = models[name]
        curve = metrics["precision_recall"]
        axes[0].plot(curve["recall"], curve["precision"], color=color, linestyle=style, linewidth=1.8, label=label)
        populated = public_calibration_bins(metrics["calibration_bins"])
        axes[1].plot([row["average_prediction"] for row in populated], [row["event_rate"] for row in populated],
                     color=color, linestyle=style, marker="o", markersize=4, linewidth=1.4)
    axes[0].axhline(summary["fraud"] / summary["rows"], color="#555555", linewidth=0.8, linestyle="dotted")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Ranking quality", xlim=(0, 1.01), ylim=(0, 1.01))
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    axes[1].plot([0, 1], [0, 1], color="#555555", linewidth=0.8, linestyle="dotted")
    axes[1].set(xlabel="Mean calibrated probability in bin", ylabel="Observed fraud fraction",
                title="Reliability (singleton bins suppressed)", xlim=(0, 1.01), ylim=(0, 1.01))
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.2)
    figure.suptitle(f"ULB / Worldline · {summary['rows']:,} chronological evaluations · {summary['fraud']} fraud labels")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--results-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = args.results.read_bytes()
    if hashlib.sha256(data).hexdigest() != args.results_sha256.lower():
        parser.error("Evaluation result digest does not match")
    result = json.loads(data)
    summary = {**summarize(result), "private_evaluation_sha256": args.results_sha256.lower()}
    args.output.mkdir(exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plots(summary, args.output / "ulb-ranking-calibration.png")


if __name__ == "__main__":
    main()
