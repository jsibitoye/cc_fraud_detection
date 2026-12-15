"""Recalculate selected Handbook results from authorized frozen predictions without model loading."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from research_pipeline.handbook_data import verified_bytes
from research_pipeline.handbook_metrics import confusion, daily_mask, rank_order, threshold_mask


def verify(predictions: Path, report: Path, freeze: Path) -> dict:
    results = json.loads(report.read_text(encoding="utf-8"))
    mismatch = "Predictions or policy manifest differ from the committed evidence digest"
    frozen = json.loads(verified_bytes(freeze, results["freeze_sha256"], mismatch).decode("utf-8"))
    with (BytesIO(verified_bytes(predictions, results["private_prediction_sha256"], mismatch)) as stream,
          np.load(stream, allow_pickle=False) as records):
        row_ids, days, labels = (records[name] for name in ("row_ids", "days", "labels"))
        n = len(labels)
        if n != results["final_rows"] or len(days) != n or len(row_ids) != n or int(labels.sum()) != results["final_fraud_labels"]:
            raise ValueError("Frozen prediction and label row counts differ from the benchmark aggregate")
        if not np.isin(labels, (0, 1)).all() or np.any(np.diff(days) < 0) or np.any(np.diff(row_ids) <= 0):
            raise ValueError("Prediction arrays must retain the chronological order and binary labels")
        _, counts = np.unique(days, return_counts=True)
        comparisons = 0
        outcomes = {}
        keys = ("eligible", "positive_labels", "alerts", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "fpr", "fnr")
        for name, arm in results["arms"].items():
            scores = records[name]
            if scores.shape != (n,) or not np.isfinite(scores).all():
                raise ValueError(f"Unusable score vector {name}")
            order = rank_order(scores, row_ids, row_ids, days)
            for capacity in ("25", "50", "100", "200", "0_5_percent"):
                k = int(capacity) if capacity.isdigit() else counts * 50 // 10_000
                observed = confusion(labels, daily_mask(order, counts, k))
                expected = arm["daily_capacity"][capacity]
                if any(observed[key] != expected[key] for key in keys):
                    raise ValueError(f"Daily queue comparison differs for {name} at {capacity}")
                comparisons += 1
            if name in frozen["benchmarks"]:
                for policy, threshold in frozen["benchmarks"][name]["thresholds"].items():
                    observed = confusion(labels, threshold_mask(scores, threshold))
                    if any(observed[key] != arm["thresholds"][policy][key] for key in keys):
                        raise ValueError(f"Threshold comparison differs for {name} under {policy}")
                    comparisons += 1
            outcomes[name] = arm["daily_capacity"]["50"]["tp"]
    return {"verified_comparisons": comparisons, "final_rows": n, "final_fraud_labels": int(labels.sum()),
            "fraud_found_at_daily_50": outcomes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.predictions, args.report, args.freeze), indent=2))
