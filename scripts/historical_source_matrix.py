"""Compare preserved research configurations by verified synthetic source."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.audit_feature_source_remediation import load_bound_inputs
from scripts.reassess_historical_thresholds import select_validation_f1
from scripts.reproduce_historical_predictions import MODELS, SETUPS, VERSIONS, operating_points, read_predictions, verified_file


def source_matrix(root: Path, base_provenance: Path) -> dict:
    master, _, origin, source_hashes = load_bound_inputs(root, base_provenance)
    source_by_id = origin.set_axis(master["TransactionID"])
    labels_by_id = master.set_index("TransactionID")["FraudFlag"]
    baseline_bytes = (root / "evidence/baseline-c8de58f.json").read_bytes()
    baseline = json.loads(baseline_bytes)
    manifest = {entry["path"]: entry for entry in baseline["files"]}
    common = {}
    comparisons = []
    for version in VERSIONS:
        for family in MODELS:
            arms = {}
            for treatment, prediction_root, _ in SETUPS:
                frames = {}
                digests = {}
                for split in ("validation", "test"):
                    name = f"{prediction_root}/{version}/{family}_{split}_predictions.csv"
                    frame = read_predictions(verified_file(root, name, manifest), split)
                    ids = frame["transaction_id"]
                    if not ids.equals(common.setdefault(split, ids)) or not ids.map(labels_by_id).eq(frame["y_true"]).all():
                        raise ValueError(f"Archived IDs or labels disagree with common cohort: {name}")
                    frames[split] = frame
                    digests[split] = manifest[name]["sha256"]

                validation = frames["validation"]
                test = frames["test"]
                source = test["transaction_id"].map(source_by_id)
                if set(source) != {"v3", "v4"}:
                    raise ValueError("Archived test rows do not match both verified source populations")
                selection = select_validation_f1(validation["y_true"].to_numpy(), validation["y_proba"].to_numpy())
                by_source = {}
                for origin_name in ("v3", "v4"):
                    population = test[source.eq(origin_name)]
                    labels = population["y_true"]
                    scores = population["y_proba"]
                    fixed, selected = operating_points(population, np.array([0.5, selection["threshold"]]))
                    by_source[origin_name] = {
                        "rows": len(population), "positive_labels": int(labels.sum()),
                        "prevalence": float(labels.mean()), "roc_auc": float(roc_auc_score(labels, scores)),
                        "average_precision": float(average_precision_score(labels, scores)),
                        "fixed_0_50": fixed, "validation_selected": selected,
                    }
                arms[treatment] = {"selection": selection, "prediction_sha256": digests, "source_results": by_source}
            comparisons.append({"version": version, "model_family": family, "arms": arms})
    if set(common["validation"]) & set(common["test"]):
        raise ValueError("Historical validation and test share a row ID")

    conclusions = {}
    for origin_name in ("v3", "v4"):
        metrics = [arm["source_results"][origin_name]
                   for comparison in comparisons for arm in comparison["arms"].values()]
        deltas = {}
        for key in ("fixed_0_50", "validation_selected"):
            paired = [pair["arms"]["SMOTE"]["source_results"][origin_name][key]["f1"]
                      - pair["arms"]["No-SMOTE"]["source_results"][origin_name][key]["f1"] for pair in comparisons]
            deltas[key] = {"mean_smote_recipe_f1_difference": mean(paired), "smote_recipe_higher": sum(d > 0 for d in paired)}
        conclusions[origin_name] = {
            "rows": metrics[0]["rows"], "positive_labels": metrics[0]["positive_labels"],
            "roc_auc_range": [min(row["roc_auc"] for row in metrics), max(row["roc_auc"] for row in metrics)],
            "validation_selected_zero_detected_configurations": sum(row["validation_selected"]["tp"] == 0 for row in metrics),
            "paired_differences": deltas,
        }
    return {"scope": "retrospective comparisons on the exposed historical synthetic test split",
            "baseline_revision": baseline["baseline_revision"], "baseline_manifest_sha256": sha256(baseline_bytes).hexdigest(),
            "input_sha256": source_hashes, "estimator_fits": 0,
            "historical_configurations": 2 * len(comparisons), "source_summary": conclusions, "paired_configurations": comparisons}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prior-audit", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(source_matrix(Path(__file__).resolve().parents[1], arguments.prior_audit), indent=2, allow_nan=False))
