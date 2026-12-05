"""Render an aggregate scientific figure from completed Handbook results."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(audit_path: Path, result_path: Path, output: Path):
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    days = np.asarray([row["day"] for row in audit["daily_counts"]])
    prevalence = np.asarray([100 * row["frauds"] / row["transactions"] for row in audit["daily_counts"]])
    day_low, day_high = result["final_days"]
    arms = result["arms"]
    rows = {
        "logistic-b": ("Logistic, amount + time", "#18689d", "-"),
        "logistic-e": ("Logistic, prior-day history", "#b24b28", "-"),
        "forest-e": ("Random Forest, prior-day history", "#704c87", "-"),
        "catboost-e": ("CatBoost, prior-day history", "#087759", "-"),
        "amount_first": ("Amount-first rule", "#66646d", ":"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8), layout="constrained")
    fig.suptitle("Fraud Detection Handbook synthetic benchmark", fontsize=16, fontweight="bold")
    temporal, precision_recall, capacity, reliability = axes.ravel()
    temporal.plot(days, prevalence, color="#27476c", lw=1.4)
    temporal.axvspan(day_low, day_high, color="#dce7ef", label="Locked evaluation window")
    temporal.legend(frameon=False, fontsize=9)
    temporal.set(xlabel="Elapsed simulation day", ylabel="Fraud-labeled transactions (%)")
    precision_recall.axhline(result["final_fraud_labels"] / result["final_rows"], color="#66646d", ls="--", lw=1)
    for key, (label, color, style) in rows.items():
        arm = arms[key]
        curve = arm["ranking"]["precision_recall_curve"]
        precision_recall.plot(curve["recall"], curve["precision"], label=label, color=color, ls=style, lw=1.8)
        ks = [25, 50, 100, 200]
        capacity.plot(ks, [arm["daily_capacity"][str(k)]["tp"] for k in ks], label=label, color=color, ls=style,
                      marker="o", markersize=4, lw=1.8)
        if "calibration_bins" not in arm["ranking"]:
            continue
        bins = [point for point in arm["ranking"]["calibration_bins"] if point["count"]]
        reliability.plot([point["mean_probability"] for point in bins], [point["observed_fraud_rate"] for point in bins],
                         color=color, ls=style, marker="o", markersize=4, lw=1.8)
    precision_recall.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    precision_recall.legend(frameon=False, fontsize=8)
    capacity.set(xlabel="Transaction reviews per day", ylabel="Fraud-labeled transactions selected",
                 xticks=[25, 50, 100, 200])
    reliability.plot([0, 1], [0, 1], color="#66646d", ls="--", lw=1)
    reliability.set(xlabel="Mean predicted probability in bin",
                    ylabel="Observed fraud proportion", xlim=(0, 1), ylim=(0, 1))
    titles = ("Daily simulated fraud prevalence", "Precision–recall on locked days",
              "Fraud cases in daily review queues", "Calibration on locked days")
    for axis, title in zip(axes.ravel(), titles, strict=True):
        axis.set_title(title, loc="left", fontweight="bold", fontsize=11)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.18)
        axis.set_axisbelow(True)
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=185, facecolor="white", metadata={"Title": "Handbook synthetic benchmark"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    render(arguments.audit, arguments.results, arguments.output)
