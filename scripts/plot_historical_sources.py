"""Plot source-specific ranking on the preserved historical test split."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


FAMILIES = {
    "LogisticRegression": "Logistic regression", "DecisionTree": "Decision tree", "RandomForest": "Random forest",
    "XGBoost": "XGBoost", "CatBoost": "CatBoost",
}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    result = json.loads(args.summary.read_text(encoding="utf-8-sig"))
    pairs = result["paired_configurations"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#253149", "xtick.color": "#253149",
                         "ytick.color": "#253149", "svg.fonttype": "none"}):
        figure, axes = plt.subplots(figsize=(7.2, 3.6))
        axes.set_axisbelow(True)
        axes.grid(axis="y", color="#e1e7ed", linewidth=0.7)
        axes.axhline(0.50, color="#697589", linestyle="--", linewidth=1, label="Chance discrimination")
        for origin, color, marker, offset in (("v3", "#9e4732", "o", -0.13), ("v4", "#176d71", "s", 0.13)):
            for position, family in enumerate(FAMILIES):
                auc = [arm["source_results"][origin]["roc_auc"] for pair in pairs if pair["model_family"] == family
                       for arm in pair["arms"].values()]
                axes.scatter(position + offset + np.linspace(-0.065, 0.065, len(auc)), auc, c=color, marker=marker,
                             s=21, alpha=0.82, label=f"Original {origin}" if position == 0 else None)
        axes.set_xticks(range(len(FAMILIES)), list(FAMILIES.values()))
        axes.set_ylim(0.43, 1.02)
        axes.set_yticks([0.50, 0.60, 0.70, 0.80, 0.90, 1.0])
        axes.set_ylabel("ROC-AUC within source")
        axes.set_title("Ranking by source on the historical synthetic test split", loc="left", pad=12,
                       fontweight="bold", color="#253149")
        axes.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=3, fontsize=8)
        figure.subplots_adjust(left=0.11, right=0.98, top=0.86, bottom=0.26)
        with args.figure.open("xb") as output:
            figure.savefig(output, format="png", dpi=190, metadata={"Software": "Matplotlib"})
        plt.close(figure)


if __name__ == "__main__":
    main()
