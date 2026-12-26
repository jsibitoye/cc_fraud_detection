"""Recalculate selected Handbook results from authorized frozen predictions without model loading."""

import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from research_pipeline.handbook_data import ROLE_RANGES, SNAPSHOT_LIMIT, SOURCE_ROWS, verified_bytes
from research_pipeline.handbook_metrics import chronological_cap, confusion, daily_mask, rank_order, threshold_mask
from research_pipeline.handbook_prediction_archive import preflight_predictions
from research_pipeline.handbook_random_replay import verify_random_review



def _strict_json(snapshot: bytes) -> dict:
    """Reject ambiguous JSON before using any report or frozen-policy claim."""
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON member")
        return result

    def invalid_constant(_):
        raise ValueError("Nonfinite JSON number")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Nonfinite JSON number")
        return number

    result = json.loads(snapshot.decode("utf-8"), object_pairs_hook=unique,
                        parse_constant=invalid_constant, parse_float=finite_float)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def _matches_metrics(observed, expected, keys):
    """JSON booleans are not counts or rates, even when Python equates them."""
    if not isinstance(expected, dict):
        return False
    for key in keys:
        if key not in expected:
            return False
        actual, claimed = observed[key], expected[key]
        if type(actual) is int and type(claimed) is not int:
            return False
        if type(actual) is float and type(claimed) not in (int, float):
            return False
        if claimed != actual:
            return False
    return True


def _verify_derived_workload(arms, modeled_arms, cost_arms):
    """Recalculate present workload rates and cost claims from replayed matrices."""
    cost_key = "hypothetical_cost_at_validation_f1"
    claimed_cost_arms = {name for name, arm in arms.items() if cost_key in arm}
    if claimed_cost_arms and claimed_cost_arms != cost_arms:
        raise ValueError("Hypothetical costs must cover exactly the frozen validation-F1 arms")
    scenarios = ([1, 0, 20], [1, 2, 100], [1, 5, 500])
    rates = costs = 0
    for name, arm in arms.items():
        matrices = list(arm["daily_capacity"].values())
        if name in modeled_arms:
            matrices.extend(arm["thresholds"].values())
        matrices.extend(arm.get("retrospective_whole_period", {}).values())
        if "stream_first_50_at_validation_threshold" in arm:
            matrices.append(arm["stream_first_50_at_validation_threshold"])
        for matrix in matrices:
            if "alerts_per_1000" in matrix:
                claimed = matrix["alerts_per_1000"]
                expected = 1000 * matrix["alerts"] / matrix["eligible"]
                if type(claimed) not in (int, float) or claimed != expected:
                    raise ValueError("Alert workload rate differs from replayed counts")
                rates += 1
        if name in claimed_cost_arms:
            claims = arm[cost_key]
            if not isinstance(claims, list) or len(claims) != len(scenarios):
                raise ValueError("Hypothetical costs differ from the fixed scenarios")
            matrix = arm["thresholds"]["validation_f1"]
            for claim, scenario in zip(claims, scenarios, strict=True):
                total = scenario[0] * matrix["alerts"] + scenario[1] * matrix["fp"] + scenario[2] * matrix["fn"]
                if (not isinstance(claim, dict) or claim.keys() != {"costs_investigate_false_alert_missed", "total_units"}
                        or claim["costs_investigate_false_alert_missed"] != scenario
                        or any(type(value) is not int for value in claim["costs_investigate_false_alert_missed"])
                        or type(claim["total_units"]) is not int or claim["total_units"] != total):
                    raise ValueError("Hypothetical cost differs from replayed counts or fixed scenario")
                costs += 1
    return rates, costs


def _verify_amount_claim(claim, key, expected):
    """Legacy absent/null amount fields are unverified, not zero-valued claims."""
    value = claim.get(key)
    if value is None:
        return 0
    if (type(value) not in (int, float) or not 0 <= value < math.inf
            or not math.isfinite(expected)
            or not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)):
        raise ValueError("Fraud-labeled simulation amount differs from replayed selection")
    return 1


def _verify_random_amounts(results, labels, days, amounts):
    if "random_daily_capacity" not in results:
        return 0
    _, inverse, counts = np.unique(days, return_inverse=True, return_counts=True)
    comparisons = 0
    for claim, capacity in [(results["random_daily_capacity"][str(k)], k) for k in (25, 50, 100, 200)] + [
            (results["random_daily_0_5_percent"], counts * 50 // 10_000)]:
        slots = np.minimum(counts, capacity)
        expected = float((amounts * labels * (slots[inverse] / counts[inverse])).sum())
        comparisons += _verify_amount_claim(claim, "expected_fraud_amount_simulation_units", expected)
    return comparisons


def _ranking_scalars(labels, scores):
    """Threshold-group AP and pairwise tie-adjusted ROC AUC, without fitting."""
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("Ranking comparisons require both outcome classes")
    order = np.argsort(scores, kind="stable")[::-1]
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(ranked) - 1]
    tp = np.cumsum(labels[order], dtype=np.int64)[ends]
    fp = ends + 1 - tp
    new_tp = np.diff(tp, prepend=0)
    new_fp = np.diff(fp, prepend=0)
    ap = np.sum((new_tp / positives) * (tp / (ends + 1)))
    auc = np.sum((new_tp / positives) * ((negatives - fp + .5 * new_fp) / negatives))
    return float(ap), float(auc)


def _verify_ranking_scalars(labels, scores, claim):
    if not isinstance(claim, dict):
        raise ValueError("Ranking claims must be an object")
    for key, expected in zip(("average_precision", "roc_auc"), _ranking_scalars(labels, scores), strict=True):
        value = claim.get(key)
        if (type(value) not in (int, float) or not 0 <= value <= 1
                or not math.isclose(value, expected, rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f"Ranking comparison differs for {key}")


def _precision_recall_curve(labels, scores):
    """Replay the producer's increasing-threshold, at-most-256-point curve."""
    order = np.argsort(scores, kind="stable")[::-1]
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(ranked) - 1]
    tp = np.cumsum(labels[order], dtype=np.int64)[ends]
    precision = np.r_[(tp / (ends + 1))[::-1], 1.0]
    recall = np.r_[(tp / int(labels.sum()))[::-1], 0.0]
    positions = np.unique(np.linspace(0, len(precision) - 1, min(256, len(precision)), dtype=int))
    return {"precision": precision[positions].tolist(), "recall": recall[positions].tolist()}


def _verify_precision_recall_curve(labels, scores, claim):
    expected = _precision_recall_curve(labels, scores)
    if not isinstance(claim, dict) or claim.keys() != expected.keys():
        raise ValueError("Precision-recall curve must contain the two frozen series")
    for key, wanted in expected.items():
        values = claim[key]
        if (not isinstance(values, list) or len(values) != len(wanted)
                or any(type(value) not in (int, float) or not 0 <= value <= 1
                       or not math.isclose(value, point, rel_tol=0, abs_tol=1e-12)
                       for value, point in zip(values, wanted, strict=True))):
            raise ValueError(f"Precision-recall curve differs for {key}")


def _calibration_metrics(labels, scores):
    """Recompute the producer's binary Brier score and ten fixed-width bins."""
    probabilities = scores.astype(np.float64)
    bins = np.minimum((10 * probabilities).astype(np.int64), 9)
    counts = np.bincount(bins, minlength=10)
    predicted = np.bincount(bins, weights=probabilities, minlength=10)
    observed = np.bincount(bins, weights=labels, minlength=10)
    return {"brier_score": float(np.mean((probabilities - labels) ** 2)),
            "ece_10_equal_width_bins": float(np.abs(predicted - observed).sum() / len(labels)),
            "calibration_bins": [{"count": int(count),
                                  "mean_probability": float(pred / count) if count else None,
                                  "observed_fraud_rate": float(seen / count) if count else None}
                                 for count, pred, seen in zip(counts, predicted, observed, strict=True)]}


def _verify_calibration(labels, scores, claim):
    def matches(value, expected):
        if expected is None:
            return value is None
        return (type(value) in (int, float) and 0 <= value <= 1
                and math.isclose(value, expected, rel_tol=0, abs_tol=1e-12))

    expected = _calibration_metrics(labels, scores)
    for key in ("brier_score", "ece_10_equal_width_bins"):
        if not matches(claim.get(key), expected[key]):
            raise ValueError(f"Calibration comparison differs for {key}")
    bins = claim.get("calibration_bins")
    if not isinstance(bins, list) or len(bins) != 10:
        raise ValueError("Calibration must retain ten bins")
    for actual, wanted in zip(bins, expected["calibration_bins"], strict=True):
        if (not isinstance(actual, dict) or actual.keys() != wanted.keys()
                or type(actual["count"]) is not int or actual["count"] != wanted["count"]
                or any(not matches(actual[key], wanted[key])
                       for key in ("mean_probability", "observed_fraud_rate"))):
            raise ValueError("Calibration bin differs from frozen probabilities")


def _block_uncertainty(labels, days, row_ids, scores, benchmarks):
    """Replay the fixed paired seven-day block sensitivity experiment."""
    pairs = {
        "B_random_oversampling": ("logistic-b", "logistic-b-ros"),
        "B_numeric_smote": ("logistic-b", "logistic-b-smote"),
        "E_random_oversampling_1701": ("logistic-e", "logistic-e-ros"),
        **{f"E_random_oversampling_{seed}": (f"logistic-e-none-{seed}", f"logistic-e-ros-{seed}")
           for seed in (1703, 1704)},
    }
    required = {name for pair in pairs.values() for name in pair}
    if not required <= scores.keys() or not required <= benchmarks.keys():
        raise ValueError("Block uncertainty requires the frozen treatment arms")
    weeks = (days.astype(np.int64) - int(days[0])) // 7
    n = int(weeks.max()) + 1
    draws = np.random.default_rng(1705).integers(n, size=(2000, n))
    positives = labels.astype(bool)
    groups = [weeks == i for i in range(n)]

    def interval(values):
        valid = sorted(float(v) for v in values if np.isfinite(v))
        if len(valid) < 1900:
            return None
        result = []
        for q in (.025, .975):
            position = q * (len(valid) - 1)
            lo = int(position)
            hi = min(lo + 1, len(valid) - 1)
            result.append(valid[lo] + (position - lo) * (valid[hi] - valid[lo]))
        return result

    def f1(name, policy):
        thresholds = benchmarks[name]["thresholds"]
        if policy not in thresholds:
            raise ValueError("Block uncertainty requires both frozen threshold policies")
        selected = threshold_mask(scores[name], thresholds[policy])
        tp = np.array([np.count_nonzero(group & selected & positives) for group in groups])
        denom = np.array([np.count_nonzero(group & selected) + np.count_nonzero(group & positives)
                          for group in groups])
        d = denom[draws].sum(axis=1)
        sampled = np.divide(2 * tp[draws].sum(axis=1), d,
                            out=np.full(len(draws), np.nan), where=d != 0)
        point = float(2 * tp.sum() / denom.sum()) if denom.sum() else float("nan")
        return point, sampled

    contrasts = {}
    for key, (base, treated) in pairs.items():
        a, sa = f1(treated, "fixed_0_50")
        b, sb = f1(base, "fixed_0_50")
        c, sc = f1(treated, "validation_f1")
        d, sd = f1(base, "validation_f1")
        contrasts[key] = {"fixed_advantage": a-b, "tuned_advantage": c-d,
                          "attenuation": a-b-c+d, "attenuation_interval_95": interval(sa-sb-sc+sd)}
    _, counts = np.unique(days, return_counts=True)
    def weekly_found(name):
        selected = daily_mask(rank_order(scores[name], row_ids, row_ids, days), counts, 50)
        return np.array([np.count_nonzero(group & selected & positives) for group in groups])
    diff = weekly_found("logistic-e") - weekly_found("logistic-b")
    return {"resampling_unit": "consecutive seven-day blocks; final partial block retained",
            "resamples": 2000, "blocks": n, "seed": 1705,
            "interpretation": "sensitivity only; repeated customers and 28-day synthetic episodes can span blocks",
            "imbalance_contrasts": contrasts,
            "daily_top_50_e_vs_b": {"extra_fraud_detections": float(diff.sum()),
                                    "interval_95": interval(diff[draws].sum(axis=1))}}


def _verify_block_claim(actual, expected):
    if isinstance(expected, dict):
        valid = isinstance(actual, dict) and actual.keys() == expected.keys()
        if valid:
            for key, value in expected.items():
                _verify_block_claim(actual[key], value)
    elif isinstance(expected, list):
        valid = isinstance(actual, list) and len(actual) == len(expected)
        if valid:
            for item, value in zip(actual, expected, strict=True):
                _verify_block_claim(item, value)
    elif type(expected) is float:
        valid = type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12)
    else:
        valid = type(actual) is type(expected) and actual == expected
    if not valid:
        raise ValueError("Block uncertainty differs from frozen paired replay")


def _customer_day_metrics(labels, days, customers, row_ids, scores):
    """Independent customer-day grouping; source row IDs break chronological ties."""
    groups = {}
    for label, day, customer, row, score in zip(labels, days, customers, row_ids, scores, strict=True):
        key = (int(day), int(customer))
        ranking = (-score.item(), int(row))
        prior = groups.get(key)
        if prior is None:
            groups[key] = (ranking, bool(label))
        else:
            groups[key] = (min(prior[0], ranking), prior[1] or bool(label))
    by_day = {}
    for (day, _), value in groups.items():
        by_day.setdefault(day, []).append(value)
    outcomes, selected = [], []
    for values in by_day.values():
        values.sort(key=lambda value: value[0])
        outcomes.extend(label for _, label in values)
        selected.extend(index < 50 for index in range(len(values)))
    return confusion(np.asarray(outcomes, dtype=bool), np.asarray(selected, dtype=bool))


def _relative_amount_scores(customers, days, amounts, selected):
    """Rebuild the frozen prior-seven-day comparator without labels or models.

    The source reader bounds entity IDs and days. Keep all source rows in
    the history, including duplicate fingerprints excluded from scoring.
    Preserve the producer's binary64 daily accumulation and prefix order.
    """
    shape = (int(customers.max()) + 1, int(days.max()) + 2)
    counts = np.zeros(shape, dtype=np.int64)
    totals = np.zeros(shape, dtype=np.float64)
    np.add.at(counts, (customers, days + 1), 1)
    np.add.at(totals, (customers, days + 1), amounts)
    np.cumsum(counts, axis=1, out=counts)
    np.cumsum(totals, axis=1, out=totals)
    entity, day = customers[selected], days[selected]
    start = np.maximum(day - 7, 0)
    count = counts[entity, day] - counts[entity, start]
    total = totals[entity, day] - totals[entity, start]
    average = np.divide(total, count, out=np.zeros(len(selected), dtype=np.float64), where=count > 0)
    return amounts[selected] / (1 + average)


def _source_customers(source, frozen, row_ids, days, amounts, relative_scores, *, retain_snapshot=False):
    # The source was pinned before final evaluation. No outcome column is
    # parsed here, and no model is loaded or selected during independent replay.
    from research_pipeline.handbook_data import read_predictors, split_roles

    expected = frozen.get("source_sha256")
    if not isinstance(expected, str):
        raise ValueError("Customer-day replay requires the frozen source digest")
    snapshot = verified_bytes(source, expected, "Customer-day source differs from the frozen digest")
    if "source_bytes" in frozen and (type(frozen["source_bytes"]) is not int
                                    or frozen["source_bytes"] != len(snapshot)):
        raise ValueError("Customer-day source size differs from the freeze")
    frame = read_predictors(snapshot)
    roles, _ = split_roles(frame)
    final = frame.iloc[roles["final"]]
    if (not np.array_equal(final["TRANSACTION_ID"].to_numpy(), row_ids)
            or not np.array_equal(final["TX_TIME_DAYS"].to_numpy(), days)
            or not np.array_equal(final["TX_AMOUNT"].to_numpy(), amounts)):
        raise ValueError("Customer-day source does not match the frozen final prediction cohort")
    expected_relative = _relative_amount_scores(frame["CUSTOMER_ID"].to_numpy(),
        frame["TX_TIME_DAYS"].to_numpy(), frame["TX_AMOUNT"].to_numpy(dtype=np.float64), roles["final"])
    if not np.array_equal(relative_scores, expected_relative):
        raise ValueError("Frozen relative-amount baseline differs from the original source history")
    return final["CUSTOMER_ID"].to_numpy(copy=True), snapshot if retain_snapshot else None


def _verify_score_commitments(snapshot, benchmarks, *, required=False):
    """Bind archived model NPY members to the earlier producer freeze."""
    # Legacy synthetic manifests omit both fields on every arm; partial
    # commitments are never evidence of complete verification.
    declared = any("scores" in arm or "scores_sha256" in arm for arm in benchmarks.values())
    if not declared and not required:
        return 0
    with ZipFile(BytesIO(snapshot)) as archive:
        for name, arm in benchmarks.items():
            expected = arm.get("scores_sha256")
            if (arm.get("scores") != name + ".npy" or not isinstance(expected, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", expected)):
                raise ValueError(f"Frozen score commitment missing or invalid for {name}")
            # Structural preflight already bounds and disambiguates the members.
            actual = hashlib.sha256()
            with archive.open(name + ".npy") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    actual.update(chunk)
            if actual.hexdigest() != expected:
                raise ValueError(f"Frozen score bytes differ for {name}")
    return len(benchmarks)


def verify(predictions: Path, report: Path, freeze: Path, *, report_sha256: str | None = None,
           source: Path | None = None, verify_source_outcomes: bool = False,
           require_score_commitments: bool = False) -> dict:
    if verify_source_outcomes and source is None:
        raise ValueError("Source outcome verification requires an authorized original source")
    # A supplied digest must come from a separately trusted evidence record.
    # Read, hash and parse the same bounded bytes, not the mutable path twice.
    with report.open("rb") as stream:
        snapshot = stream.read(SNAPSHOT_LIMIT + 1)
    if len(snapshot) > SNAPSHOT_LIMIT:
        raise ValueError("Handbook report exceeds the snapshot limit")
    actual_report_sha256 = hashlib.sha256(snapshot).hexdigest()
    if report_sha256 is not None and report_sha256 != actual_report_sha256:
        raise ValueError("Report differs from the separately supplied evidence digest")
    results = _strict_json(snapshot)
    mismatch = "Predictions or policy manifest differ from the committed evidence digest"
    frozen = _strict_json(verified_bytes(freeze, results["freeze_sha256"], mismatch))
    # The frozen producer emits probabilities or a null no-alert cut. A
    # matching count cannot legitimize a boolean, out-of-range or changed
    # fixed policy. This checks the manifest contract, not its training origin.
    benchmarks = frozen.get("benchmarks")
    if not isinstance(benchmarks, dict) or not benchmarks or {"amount_first", "relative_amount_first"} & benchmarks.keys():
        raise ValueError("Invalid frozen benchmark arms")
    for entry in benchmarks.values():
        policies = entry.get("thresholds") if isinstance(entry, dict) else None
        if not isinstance(policies, dict) or not policies:
            raise ValueError("Invalid frozen threshold policies")
        for name, cut in policies.items():
            if (cut is not None and (type(cut) not in (int, float) or not 0 <= cut <= 1)
                    or (name == "fixed_0_50" and cut != 0.5)):
                raise ValueError("Invalid frozen probability threshold")
    expected_arms = set(benchmarks) | {"amount_first", "relative_amount_first"}
    if set(results["arms"]) != expected_arms:
        raise ValueError("Report arms differ from the frozen benchmark and ranking baselines")
    if any("thresholds" in results["arms"][name] for name in expected_arms - benchmarks.keys()):
        raise ValueError("Ranking baselines cannot claim threshold policies")
    prediction_snapshot = verified_bytes(predictions, results["private_prediction_sha256"], mismatch)
    preflight_predictions(prediction_snapshot, expected_arms, results["final_rows"])
    verified_score_arms = _verify_score_commitments(
        prediction_snapshot, benchmarks, required=require_score_commitments)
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
        if (type(results["final_fraud_labels"]) is not int
                or int(labels.sum()) != results["final_fraud_labels"]):
            raise ValueError("Frozen prediction and label row counts differ from the benchmark aggregate")
        if "final_days" in results and (type(results["final_days"]) is not list
                or results["final_days"] != [int(days[0]), int(days[-1])]
                or any(type(day) is not int for day in results["final_days"])):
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
        # The producer stores the original TX_AMOUNT vector as amount_first.
        amounts = records["amount_first"].astype(np.float64)
        if not np.isfinite(amounts).all() or (amounts < 0).any():
            raise ValueError("Unusable simulation amount vector")
        customer_key = "daily_50_customer_reviews"
        customer_arms = {name for name, arm in results["arms"].items() if customer_key in arm}
        if customer_arms and customer_arms != expected_arms:
            raise ValueError("Customer-day claims must cover every arm")
        if source is not None and customer_arms != expected_arms:
            raise ValueError("Source-backed customer-day replay requires every customer-day claim")
        customers, source_snapshot = (_source_customers(source, frozen, row_ids, days, amounts,
                                                        records["relative_amount_first"],
                                                        retain_snapshot=verify_source_outcomes)
                                      if source is not None else (None, None))
        random_amounts = _verify_random_amounts(results, labels, days, amounts)
        selected_amounts = 0

        def check_amount(claim, mask):
            return _verify_amount_claim(claim, "selected_fraud_amount_simulation_units",
                                        float(amounts[mask & (labels != 0)].sum()))
        comparisons = 0
        scenario_arms = 0
        retrospective_comparisons = 0
        streaming_comparisons = 0
        ranking_arms = {name for name, arm in results["arms"].items() if "ranking" in arm}
        if ranking_arms and ranking_arms != expected_arms:
            raise ValueError("Ranking claims must cover every arm")
        curve_arms = {name for name, arm in results["arms"].items()
                      if isinstance(arm.get("ranking"), dict) and "precision_recall_curve" in arm["ranking"]}
        if curve_arms and curve_arms != expected_arms:
            raise ValueError("Precision-recall curves must cover every arm")
        # Only the frozen producer's calibrated arms may assert probability metrics.
        calibrated_arms = set()
        for name, entry in frozen["benchmarks"].items():
            flag = entry.get("calibrated", False)
            if type(flag) is not bool:
                raise ValueError("Invalid frozen calibration flag")
            if flag:
                calibrated_arms.add(name)
        calibration_fields = {"brier_score", "ece_10_equal_width_bins", "calibration_bins"}
        claimed_calibration = {name for name, arm in results["arms"].items()
                               if isinstance(arm.get("ranking"), dict)
                               and calibration_fields.intersection(arm["ranking"])}
        if claimed_calibration != calibrated_arms:
            raise ValueError("Calibration claims differ from frozen calibrated arms")
        outcomes = {}
        block_scores = {}
        block_claimed = "treatment_and_ablation_uncertainty" in results
        keys = ("eligible", "positive_labels", "alerts", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "fpr", "fnr")
        for name, arm in results["arms"].items():
            daily = arm.get("daily_capacity")
            if not isinstance(daily, dict) or daily.keys() != {"25", "50", "100", "200", "0_5_percent"}:
                raise ValueError("Daily claims differ from the fixed capacity set")
            if name in frozen["benchmarks"]:
                thresholds = arm.get("thresholds")
                if not isinstance(thresholds, dict) or thresholds.keys() != frozen["benchmarks"][name]["thresholds"].keys():
                    raise ValueError("Threshold claims differ from the frozen policy set")
            scores = records[name]
            if (scores.shape != (n,) or scores.dtype.kind not in "fiu" or not np.isfinite(scores).all()
                    or (scores < 0).any() or (name in frozen["benchmarks"] and (scores > 1).any())):
                raise ValueError(f"Unusable score vector {name}")
            # rank_order negates scores. Preserve integer ordering without unsigned wraparound.
            if scores.dtype.kind == "u":
                if (scores > np.iinfo(np.int64).max).any():
                    raise ValueError(f"Unusable score vector {name}")
                scores = scores.astype(np.int64)
            if block_claimed and name in frozen["benchmarks"]:
                block_scores[name] = scores
            if name in ranking_arms:
                _verify_ranking_scalars(labels, scores, arm["ranking"])
            if name in curve_arms:
                _verify_precision_recall_curve(labels, scores, arm["ranking"]["precision_recall_curve"])
            if name in calibrated_arms:
                _verify_calibration(labels, scores, arm["ranking"])
            if customers is not None:
                observed = _customer_day_metrics(labels, days, customers, row_ids, scores)
                if not _matches_metrics(observed, arm[customer_key], (*keys, "alerts_per_1000",
                                        "selected_fraud_amount_simulation_units")):
                    raise ValueError(f"Customer-day comparison differs for {name}")
            order = rank_order(scores, row_ids, row_ids, days)
            for capacity in ("25", "50", "100", "200", "0_5_percent"):
                k = int(capacity) if capacity.isdigit() else counts * 50 // 10_000
                selected = daily_mask(order, counts, k)
                observed = confusion(labels, selected)
                expected = arm["daily_capacity"][capacity]
                if not _matches_metrics(observed, expected, keys):
                    raise ValueError(f"Daily queue comparison differs for {name} at {capacity}")
                selected_amounts += check_amount(expected, selected)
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
                    selected = threshold_mask(scores, threshold)
                    observed = confusion(labels, selected)
                    if not _matches_metrics(observed, arm["thresholds"][policy], keys):
                        raise ValueError(f"Threshold comparison differs for {name} under {policy}")
                    selected_amounts += check_amount(arm["thresholds"][policy], selected)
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
                    if not _matches_metrics(observed, expected, keys):
                        raise ValueError(f"Retrospective comparison differs for {name} at {capacity}")
                    selected_amounts += check_amount(expected, selected)
                    retrospective_comparisons += 1
            if name in streaming_arms:
                cut = frozen["benchmarks"][name]["thresholds"]["validation_f1"]
                selected = chronological_cap(threshold_mask(scores, cut), row_ids, row_ids, days, 50)
                observed = confusion(labels, selected)
                if not _matches_metrics(observed, arm[streaming], keys):
                    raise ValueError(f"Streaming comparison differs for {name}")
                selected_amounts += check_amount(arm[streaming], selected)
                streaming_comparisons += 1
            outcomes[name] = arm["daily_capacity"]["50"]["tp"]
        if block_claimed:
            _verify_block_claim(results["treatment_and_ablation_uncertainty"],
                                _block_uncertainty(labels, days, row_ids, block_scores, frozen["benchmarks"]))
    rates, costs = _verify_derived_workload(results["arms"], frozen["benchmarks"], expected_streaming)
    # Outcome access is explicit, after all existing frozen-policy and score
    # comparisons, and uses the same verified source bytes as the predictors.
    if verify_source_outcomes:
        from research_pipeline.handbook_data import read_outcomes

        source_outcomes = read_outcomes(source_snapshot)
        if len(source_outcomes) <= int(row_ids[-1]):
            raise ValueError("Source outcomes do not cover the frozen cohort")
        final_outcomes = source_outcomes.iloc[row_ids.astype(np.int64)]
        if not np.array_equal(final_outcomes["TX_FRAUD"].to_numpy(), labels):
            raise ValueError("Frozen prediction labels differ from original source outcomes")
        if scenario is not None and not np.array_equal(final_outcomes["TX_FRAUD_SCENARIO"].to_numpy(), scenario):
            raise ValueError("Frozen prediction scenario codes differ from original source outcomes")
    return {"verified_frozen_score_arms": verified_score_arms,
            "unverified_frozen_score_arms": len(benchmarks) - verified_score_arms,
            "verified_source_baseline_rows": n if customers is not None else 0,
            "verified_source_outcome_rows": n if verify_source_outcomes else 0,
            "source_scenarios_verified": verify_source_outcomes and scenario is not None,
            "verified_customer_review_arms": len(customer_arms) if customers is not None else 0,
            "unverified_customer_review_arms": len(customer_arms) if customers is None else 0,
            "verified_selected_amount_comparisons": selected_amounts,
            "verified_random_amount_comparisons": random_amounts,
            "verified_block_uncertainty": block_claimed,
            "verified_calibration_arms": len(calibrated_arms),
            "verified_calibration_bins": 10 * len(calibrated_arms),
            "verified_ranking_scalar_comparisons": 2 * len(ranking_arms),
            "verified_precision_recall_curves": len(curve_arms),
            "verified_alert_rate_comparisons": rates, "verified_hypothetical_cost_scenarios": costs,
            "verified_comparisons": comparisons, "final_rows": n, "final_fraud_labels": int(labels.sum()),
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
    parser.add_argument("--source", type=Path, help="Authorized original Handbook CSV for customer-day replay; optional")
    parser.add_argument("--verify-source-outcomes", action="store_true",
                        help="Also compare frozen final labels and available scenario codes to the authorized source after replay")
    parser.add_argument("--require-score-commitments", action="store_true",
                        help="Reject legacy manifests without exact frozen model score commitments")
    args = parser.parse_args()
    print(json.dumps(verify(args.predictions, args.report, args.freeze, report_sha256=args.report_sha256,
                            source=args.source, verify_source_outcomes=args.verify_source_outcomes,
                            require_score_commitments=args.require_score_commitments), indent=2))
