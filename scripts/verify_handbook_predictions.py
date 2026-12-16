"""Recalculate selected Handbook results from authorized frozen predictions without model loading."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from research_pipeline.handbook_data import ROLE_RANGES, SNAPSHOT_LIMIT, SOURCE_ROWS, verified_bytes
from research_pipeline.handbook_metrics import chronological_cap, confusion, daily_mask, rank_order, threshold_mask
from research_pipeline.handbook_prediction_archive import preflight_predictions
from research_pipeline.handbook_random_replay import verify_random_review


def verify(predictions: Path, report: Path, freeze: Path, *, report_sha256: str | None = None) -> dict:
    # A supplied digest must come from a separately trusted evidence record.
    # Read, hash and parse the same bounded bytes, not the mutable path twice.
    with report.open("rb") as stream:
        snapshot = stream.read(SNAPSHOT_LIMIT + 1)
    if len(snapshot) > SNAPSHOT_LIMIT:
        raise ValueError("Handbook report exceeds the snapshot limit")
    actual_report_sha256 = hashlib.sha256(snapshot).hexdigest()
    if report_sha256 is not None and report_sha256 != actual_report_sha256:
        raise ValueError("Report differs from the separately supplied evidence digest")
    results = json.loads(snapshot.decode("utf-8"))
    mismatch = "Predictions or policy manifest differ from the committed evidence digest"
    frozen = json.loads(verified_bytes(freeze, results["freeze_sha256"], mismatch).decode("utf-8"))
    expected_arms = set(frozen["benchmarks"]) | {"amount_first", "relative_amount_first"}
    if set(results["arms"]) != expected_arms:
        raise ValueError("Report arms differ from the frozen benchmark and ranking baselines")
    prediction_snapshot = verified_bytes(predictions, results["private_prediction_sha256"], mismatch)
    preflight_predictions(prediction_snapshot, expected_arms, results["final_rows"])
    with (BytesIO(prediction_snapshot) as stream,
          np.load(stream, allow_pickle=False) as records):
        row_ids, days, labels = (records[name] for name in ("row_ids", "days", "labels"))
        if any(vector.ndim != 1 or vector.dtype.kind not in "iu" for vector in (row_ids, days, labels)):
            raise ValueError("Prediction identities, days and labels must be one-dimensional integer vectors")
        n = len(labels)
        if not n or days.shape != (n,) or row_ids.shape != (n,) or n != results["final_rows"]:
            raise ValueError("Frozen prediction and label row counts differ from the benchmark aggregate")
        low, high = ROLE_RANGES["final"]
        # Compare adjacent values directly: np.diff can wrap unsigned decreases.
        if (not np.isin(labels, (0, 1)).all() or (row_ids < 0).any() or (row_ids >= SOURCE_ROWS).any()
                or (days < low).any() or (days >= high).any()
                or (days[1:] < days[:-1]).any() or (row_ids[1:] <= row_ids[:-1]).any()):
            raise ValueError("Prediction arrays must retain the declared final partition, chronological order and binary labels")
        if int(labels.sum()) != results["final_fraud_labels"]:
            raise ValueError("Frozen prediction and label row counts differ from the benchmark aggregate")
        if "final_days" in results and results["final_days"] != [int(days[0]), int(days[-1])]:
            raise ValueError("Prediction day bounds differ from the benchmark aggregate")
        # Final scenario codes are outcomes, never ranking or threshold inputs.
        scenario = records["scenario"] if "scenario" in records.files else None
        if scenario is not None and (not np.isin(scenario, (0, 1, 2, 3)).all()
                                     or not np.array_equal(scenario != 0, labels != 0)):
            raise ValueError("Prediction scenario codes disagree with declared simulator outcomes")
        scenario_claims = ["daily_50_scenarios" in arm for arm in results["arms"].values()]
        if any(scenario_claims) and not all(scenario_claims):
            raise ValueError("Scenario claims must cover every arm")
        if any(scenario_claims) and scenario is None:
            raise ValueError("Scenario claims require the prediction scenario vector")
        retrospective = "retrospective_whole_period"
        streaming = "stream_first_50_at_validation_threshold"
        retrospective_arms = {name for name, arm in results["arms"].items() if retrospective in arm}
        streaming_arms = {name for name, arm in results["arms"].items() if streaming in arm}
        if retrospective_arms and retrospective_arms != expected_arms:
            raise ValueError("Retrospective claims must cover every arm")
        expected_streaming = {name for name, entry in frozen["benchmarks"].items()
                              if "validation_f1" in entry["thresholds"]}
        if streaming_arms and streaming_arms != expected_streaming:
            raise ValueError("Streaming claims must cover exactly the frozen validation-F1 arms")
        _, counts = np.unique(days, return_counts=True)
        random_policies = verify_random_review(results, labels, days)
        comparisons = 0
        scenario_arms = 0
        retrospective_comparisons = 0
        streaming_comparisons = 0
        outcomes = {}
        keys = ("eligible", "positive_labels", "alerts", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "fpr", "fnr")
        for name, arm in results["arms"].items():
            scores = records[name]
            if (scores.shape != (n,) or scores.dtype.kind not in "fiu" or not np.isfinite(scores).all()
                    or (scores < 0).any() or (name in frozen["benchmarks"] and (scores > 1).any())):
                raise ValueError(f"Unusable score vector {name}")
            # rank_order negates scores. Preserve integer ordering without unsigned wraparound.
            if scores.dtype.kind == "u":
                if (scores > np.iinfo(np.int64).max).any():
                    raise ValueError(f"Unusable score vector {name}")
                scores = scores.astype(np.int64)
            order = rank_order(scores, row_ids, row_ids, days)
            for capacity in ("25", "50", "100", "200", "0_5_percent"):
                k = int(capacity) if capacity.isdigit() else counts * 50 // 10_000
                selected = daily_mask(order, counts, k)
                observed = confusion(labels, selected)
                expected = arm["daily_capacity"][capacity]
                if any(observed[key] != expected[key] for key in keys):
                    raise ValueError(f"Daily queue comparison differs for {name} at {capacity}")
                comparisons += 1
                if capacity == "50" and any(scenario_claims):
                    actual = {str(code): {"eligible_fraud": int((scenario == code).sum()),
                                          "fraud_found": int((selected & (scenario == code)).sum())}
                              for code in (1, 2, 3)}
                    claimed = arm["daily_50_scenarios"]
                    if (claimed != actual or any(type(value) is not int
                            for counts_by_code in claimed.values() for value in counts_by_code.values())):
                        raise ValueError(f"Scenario comparison differs for {name} at daily capacity 50")
                    scenario_arms += 1
            if name in frozen["benchmarks"]:
                for policy, threshold in frozen["benchmarks"][name]["thresholds"].items():
                    observed = confusion(labels, threshold_mask(scores, threshold))
                    if any(observed[key] != arm["thresholds"][policy][key] for key in keys):
                        raise ValueError(f"Threshold comparison differs for {name} under {policy}")
                    comparisons += 1
            # Source validation establishes chronological row IDs; the archive
            # omits elapsed seconds, so IDs preserve that ordering and its ties.
            if name in retrospective_arms:
                claimed = arm[retrospective]
                if not isinstance(claimed, dict) or claimed.keys() != {"25", "50", "100", "200"}:
                    raise ValueError("Retrospective claims differ from the frozen capacity set")
                ranked = rank_order(scores, row_ids, row_ids)
                for capacity, expected in claimed.items():
                    selected = np.zeros(n, dtype=bool)
                    selected[ranked[:int(capacity)]] = True
                    observed = confusion(labels, selected)
                    if any(observed[key] != expected[key] for key in keys):
                        raise ValueError(f"Retrospective comparison differs for {name} at {capacity}")
                    retrospective_comparisons += 1
            if name in streaming_arms:
                cut = frozen["benchmarks"][name]["thresholds"]["validation_f1"]
                selected = chronological_cap(threshold_mask(scores, cut), row_ids, row_ids, days, 50)
                observed = confusion(labels, selected)
                if any(observed[key] != arm[streaming][key] for key in keys):
                    raise ValueError(f"Streaming comparison differs for {name}")
                streaming_comparisons += 1
            outcomes[name] = arm["daily_capacity"]["50"]["tp"]
    return {"verified_comparisons": comparisons, "final_rows": n, "final_fraud_labels": int(labels.sum()),
            "fraud_found_at_daily_50": outcomes, "report_sha256": actual_report_sha256,
            "report_digest_matched": report_sha256 is not None,
            "scenario_vector_checked": scenario is not None, "verified_scenario_arms": scenario_arms,
            "verified_retrospective_comparisons": retrospective_comparisons,
            "verified_streaming_arms": streaming_comparisons,
            "verified_random_review_policies": random_policies}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--report-sha256", help="SHA-256 from a separately trusted report record; omit for unanchored replay")
    args = parser.parse_args()
    print(json.dumps(verify(args.predictions, args.report, args.freeze, report_sha256=args.report_sha256), indent=2))
