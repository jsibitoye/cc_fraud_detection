"""Thresholds and capacity metrics for a day-indexed transaction evaluation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score

CAPACITIES = (25, 50, 100, 200)
BOOTSTRAP_SEED = 1705
BOOTSTRAP_DRAWS = 2_000


def _ratio(value, denominator):
    return float(value / denominator) if denominator else None


def threshold_policies(labels, scores) -> dict:
    if len(np.unique(labels)) != 2 or not np.isfinite(scores).all():
        raise ValueError("Threshold selection requires both classes and finite scores")
    order = np.argsort(-scores, kind="stable")
    levels = np.r_[np.flatnonzero(scores[order][:-1] != scores[order][1:]), len(labels) - 1]
    total_positive = int(labels.sum())
    alerts = np.r_[0, levels + 1]
    tp = np.r_[0, labels[order].cumsum()[levels]]
    fp = alerts - tp
    cuts = np.r_[np.inf, scores[order][levels]]
    f1 = 2 * tp / (alerts + total_positive)
    best = {"fixed_0_50": 0.5, "validation_f1": cuts[np.argmax(f1)]}
    for name, limit in (("validation_fpr_0_001", 0.001), ("validation_fpr_0_01", 0.01)):
        feasible = np.flatnonzero(fp <= (len(labels) - total_positive) * limit)
        best[name] = cuts[feasible[np.lexsort((alerts[feasible], fp[feasible], -tp[feasible]))[0]]]
    return {name: float(value) if np.isfinite(value) else None for name, value in best.items()}


def threshold_mask(scores, cut):
    return scores >= cut if cut is not None else np.zeros(len(scores), dtype=bool)


def confusion(labels, selected, amounts=None) -> dict:
    positives = labels.astype(bool)
    alerts, total, n = int(selected.sum()), int(positives.sum()), len(labels)
    tp = int((selected & positives).sum())
    fp = alerts - tp
    return {"eligible": n, "positive_labels": total, "alerts": alerts,
            "tp": tp, "fp": fp, "fn": total - tp, "tn": n - total - fp,
            "precision": _ratio(tp, alerts), "recall": _ratio(tp, total),
            "f1": _ratio(2 * tp, alerts + total), "fpr": _ratio(fp, n - total),
            "fnr": _ratio(total - tp, total), "alerts_per_1000": _ratio(1000 * alerts, n),
            "selected_fraud_amount_simulation_units": float(amounts[selected & positives].sum())
            if amounts is not None else None}


def rank_order(scores, seconds, row_ids, days=None):
    order_keys = (row_ids, seconds, -scores)
    return np.lexsort(order_keys if days is None else (*order_keys, days))


def daily_mask(order, block_counts, capacity):
    starts = block_counts.cumsum() - block_counts
    ranks = np.arange(len(order)) - np.repeat(starts, block_counts)
    kept = ranks < np.repeat(np.broadcast_to(capacity, block_counts.shape), block_counts)
    selected = np.zeros(len(order), dtype=bool)
    selected[order[kept]] = True
    return selected


def chronological_cap(eligible, seconds, row_ids, days, max_reviews):
    rows = np.flatnonzero(eligible)
    if not len(rows):
        return np.zeros(len(eligible), dtype=bool)
    _, counts = np.unique(days[rows], return_counts=True)
    order = np.lexsort((row_ids[rows], seconds[rows], days[rows]))
    selected = np.zeros(len(eligible), dtype=bool)
    selected[rows] = daily_mask(order, counts, max_reviews)
    return selected


def customer_metrics(label, days, customer, seconds, row_ids, scores, k=50):
    key = days.astype(np.int64) * (int(customer.max()) + 1) + customer
    distinct, group = np.unique(key, return_inverse=True)
    ordered = rank_order(scores, seconds, row_ids, group)
    top_per_customer = ordered[np.r_[True, np.diff(group[ordered]) != 0]]
    if len(top_per_customer) != len(distinct):
        raise ValueError("Duplicate or missing customer-days in review queue")
    customer_labels = np.bincount(group, weights=label) > 0
    customer_day = days[top_per_customer]
    _, counts = np.unique(customer_day, return_counts=True)
    order = rank_order(scores[top_per_customer], seconds[top_per_customer], row_ids[top_per_customer], customer_day)
    return confusion(customer_labels, daily_mask(order, counts, k))


def random_expectation(labels, days, amounts, daily_cap):
    _, day_index, counts = np.unique(days, return_inverse=True, return_counts=True)
    fraud = np.bincount(day_index, weights=labels, minlength=len(counts))
    selected = np.minimum(counts, daily_cap)
    expected_tp = float((selected * fraud / counts).sum())
    alerts = int(selected.sum())
    return {"eligible": int(counts.sum()), "positive_labels": int(fraud.sum()), "alerts": alerts,
            "expected_tp": expected_tp, "expected_fp": alerts - expected_tp,
            "expected_fn": float(fraud.sum() - expected_tp), "expected_tn": float(counts.sum() - fraud.sum() - alerts + expected_tp),
            "expected_precision": _ratio(expected_tp, alerts), "expected_recall": _ratio(expected_tp, fraud.sum()),
            "expected_fraud_amount_simulation_units": float((amounts * labels * selected[day_index] / counts[day_index]).sum())}


def predictive_metrics(labels, scores, calibrated):
    precision, recall, _ = precision_recall_curve(labels, scores)
    positions = np.unique(np.linspace(0, len(precision) - 1, min(256, len(precision)), dtype=int))
    result = {"average_precision": float(average_precision_score(labels, scores)),
              "roc_auc": float(roc_auc_score(labels, scores)),
              "precision_recall_curve": {"precision": precision[positions].tolist(), "recall": recall[positions].tolist()}}
    if not calibrated:
        return result
    bins = np.minimum((10 * scores).astype(int), 9)
    sample = np.bincount(bins, minlength=10)
    predicted = np.bincount(bins, weights=scores, minlength=10)
    observed = np.bincount(bins, weights=labels, minlength=10)
    result["brier_score"] = float(brier_score_loss(labels, scores))
    result["ece_10_equal_width_bins"] = float(np.abs(predicted - observed).sum() / len(scores))
    result["calibration_bins"] = [{"count": int(count), "mean_probability": _ratio(pred, count),
                                   "observed_fraud_rate": _ratio(seen, count)}
                                  for count, pred, seen in zip(sample, predicted, observed, strict=True)]
    return result


def evaluate_arm(labels, scores, amounts, days, seconds, row_ids, customers, *, thresholds=None, calibrated=False):
    block_sizes = np.unique(days, return_counts=True)[1]
    order = rank_order(scores, seconds, row_ids, days)
    daily_selections = {str(k): daily_mask(order, block_sizes, k) for k in CAPACITIES}
    daily_selections["0_5_percent"] = daily_mask(order, block_sizes, block_sizes * 50 // 10_000)
    retrospective_order = rank_order(scores, seconds, row_ids)
    retrospective = {}
    for k in CAPACITIES:
        selected = np.zeros(len(labels), dtype=bool)
        selected[retrospective_order[:k]] = True
        retrospective[str(k)] = confusion(labels, selected, amounts)
    result = {"ranking": predictive_metrics(labels, scores, calibrated),
              "daily_capacity": {key: confusion(labels, selected, amounts) for key, selected in daily_selections.items()},
              "retrospective_whole_period": retrospective,
              "daily_50_customer_reviews": customer_metrics(labels, days, customers, seconds, row_ids, scores),
              "daily_50_scenarios": None}
    masks = {}
    if thresholds:
        masks = {name: threshold_mask(scores, value) for name, value in thresholds.items()}
        result["thresholds"] = {name: confusion(labels, chosen, amounts) for name, chosen in masks.items()}
        chosen = chronological_cap(masks["validation_f1"], seconds, row_ids, days, 50)
        result["stream_first_50_at_validation_threshold"] = confusion(labels, chosen, amounts)
        costs = ((1, 0, 20), (1, 2, 100), (1, 5, 500))
        matrix = result["thresholds"]["validation_f1"]
        result["hypothetical_cost_at_validation_f1"] = [
            {"costs_investigate_false_alert_missed": list(cost),
             "total_units": cost[0] * matrix["alerts"] + cost[1] * matrix["fp"] + cost[2] * matrix["fn"]}
            for cost in costs]
    return result, daily_selections["50"], masks


def _weekly_counts(labels, selected, weeks, n_weeks):
    return np.stack([np.bincount(weeks, weights=value, minlength=n_weeks)
                     for value in (labels & selected, selected, labels)], axis=1)


def _f1_from_counts(counts):
    true_positive, alerts, labels = np.moveaxis(counts, -1, 0)
    return np.divide(2 * true_positive, alerts + labels,
                     out=np.full_like(true_positive, np.nan), where=(alerts + labels) != 0)


def paired_intervals(labels, days, comparisons, rank_e, rank_b):
    labels = labels.astype(bool)
    weeks = (days - days.min()) // 7
    n_weeks = int(weeks.max()) + 1
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(n_weeks, size=(BOOTSTRAP_DRAWS, n_weeks))

    def interval(values):
        finite = values[np.isfinite(values)]
        return np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) >= 1_900 else None

    def compare(unweighted, oversampling):
        masks = [oversampling["fixed_0_50"], unweighted["fixed_0_50"],
                 oversampling["validation_f1"], unweighted["validation_f1"]]
        counts = [_weekly_counts(labels, mask, weeks, n_weeks) for mask in masks]
        a, b, c, d = [_f1_from_counts(count[draws].sum(axis=1)) for count in counts]
        point = [float(_f1_from_counts(count.sum(axis=0))) for count in counts]
        return {"fixed_advantage": point[0] - point[1], "tuned_advantage": point[2] - point[3],
                "attenuation": point[0] - point[1] - point[2] + point[3],
                "attenuation_interval_95": interval(a - b - c + d)}

    blocks = _weekly_counts(labels, rank_e, weeks, n_weeks)[:, 0] - _weekly_counts(labels, rank_b, weeks, n_weeks)[:, 0]
    return {"resampling_unit": "consecutive seven-day blocks; final partial block retained",
            "resamples": BOOTSTRAP_DRAWS, "blocks": n_weeks, "seed": BOOTSTRAP_SEED,
            "interpretation": "sensitivity only; repeated customers and 28-day synthetic episodes can span blocks",
            "imbalance_contrasts": {name: compare(unweighted, oversampling)
                                     for name, (unweighted, oversampling) in comparisons.items()},
            "daily_top_50_e_vs_b": {"extra_fraud_detections": float(blocks.sum()),
                                     "interval_95": interval(blocks[draws].sum(axis=1))}}
