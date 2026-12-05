"""Compare chronological review queues under one shared transaction budget."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


BASIS_POINTS = 10_000
MIN_REVIEW_BLOCKS_FOR_INTERVAL = 24
BOOTSTRAP_RESAMPLES = 2_000
BOOTSTRAP_SEED = 1704


def _vector(values, name, *, length=None, kinds="iuf"):
    vector = np.asarray(values)
    if vector.ndim != 1 or (length is not None and len(vector) != length):
        raise ValueError(f"{name} must be a vector aligned with the eligible rows")
    if vector.dtype.kind not in kinds or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain finite numerical values")
    return vector


def _whole_number(value, name, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}")
    return int(value)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _confusion(true_positives, alerts, fraud, eligible):
    false_positives = alerts - true_positives
    false_negatives = fraud - true_positives
    true_negatives = eligible - fraud - false_positives
    return {
        "alerts": alerts,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "true_negatives": true_negatives,
        "precision": _ratio(true_positives, alerts),
        "recall": _ratio(true_positives, fraud),
        "f1": _ratio(2 * true_positives, alerts + fraud),
        "false_positive_rate": _ratio(false_positives, eligible - fraud),
        "alerts_per_1000": _ratio(1_000 * alerts, eligible),
    }


def _percentile_interval(values):
    finite = values[np.isfinite(values)]
    if len(finite) < int(0.95 * BOOTSTRAP_RESAMPLES):
        return None
    return np.quantile(finite, [0.025, 0.975]).tolist()


def _paired_intervals(detected_difference, capacity, fraud):
    """Resample the same observed intervals for the two queues."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    precision = np.full(BOOTSTRAP_RESAMPLES, np.nan)
    recall = np.full(BOOTSTRAP_RESAMPLES, np.nan)
    for draw in range(BOOTSTRAP_RESAMPLES):
        indices = rng.integers(len(capacity), size=len(capacity))
        difference = detected_difference[indices].sum()
        alerts = capacity[indices].sum()
        positives = fraud[indices].sum()
        if alerts:
            precision[draw] = difference / alerts
        if positives:
            recall[draw] = difference / positives
    return {
        "precision": _percentile_interval(precision),
        "recall": _percentile_interval(recall),
    }


def _paired_delta(selected, detected, capacity, fraud, interval_supported):
    new_queue, baseline_queue = selected
    new_hits, baseline_hits = detected
    difference = new_hits - baseline_hits
    extra_detections = int(difference.sum())
    overlap = int(np.count_nonzero(new_queue & baseline_queue))
    alerts = int(capacity.sum())
    return {
        "true_positives": extra_detections,
        "false_positives": -extra_detections,
        "alerts": 0,
        "precision": _ratio(extra_detections, alerts),
        "recall": _ratio(extra_detections, int(fraud.sum())),
        "shared_alerts": overlap,
        "alerts_unique_to_policy": alerts - overlap,
        "alerts_unique_to_reference": alerts - overlap,
        "delta_interval_95": _paired_intervals(difference, capacity, fraud) if interval_supported else None,
    }


def _capacity_result(budget, blocks, counts, fraud, labels, orderings, references):
    capacity = counts * budget // BASIS_POINTS
    intervals_with_review = int(np.count_nonzero(capacity))
    interval_supported = intervals_with_review >= MIN_REVIEW_BLOCKS_FOR_INTERVAL
    starts = counts.cumsum() - counts
    ranks = np.arange(len(labels)) - np.repeat(starts, counts)
    in_budget = ranks < np.repeat(capacity, counts)
    alerts = int(capacity.sum())
    selected = {}
    detected = {}
    policies = {}
    for name, order in orderings.items():
        queue = np.zeros(len(labels), dtype=bool)
        queue[order[in_budget]] = True
        selected[name] = queue
        hits = (labels & queue)[order]
        detected[name] = np.add.reduceat(hits.astype(np.int64), starts)
        policies[name] = _confusion(int(detected[name].sum()), alerts, int(fraud.sum()), len(labels))

    paired = {}
    for reference in references:
        paired[reference] = {
            name: _paired_delta((queue, selected[reference]),
                                (detected[name], detected[reference]), capacity, fraud, interval_supported)
            for name, queue in selected.items() if name != reference
        }
    return {
        "budget_bps": budget,
        "available_slots": alerts,
        "policies": policies,
        "paired_deltas": paired,
        "blocks": [
            {
                "block_index": int(block),
                "eligible_rows": int(count),
                "fraud_cases": int(positive),
                "available_slots": int(limit),
                "true_positives": {name: int(hits[index]) for name, hits in detected.items()},
            }
            for index, (block, count, positive, limit) in enumerate(zip(blocks, counts, fraud, capacity, strict=True))
        ],
        "uncertainty": {
            "intervals_with_review_capacity": intervals_with_review,
            "minimum_intervals_for_resampling": MIN_REVIEW_BLOCKS_FOR_INTERVAL,
            "status": "exploratory_interval_bootstrap" if interval_supported else "withheld_short_window",
            "resamples": BOOTSTRAP_RESAMPLES if interval_supported else 0,
            "interpretation": (
                "Paired resampling of observed time blocks assumes exchangeable blocks. "
                "It does not establish performance in another institution or time period."
                if interval_supported else
                "The window contains too few review-capable time blocks for the prespecified resampling check."
            ),
        },
    }


def assess_capacity(
    y_true, elapsed_seconds, row_ids, scores, *, reference, budgets_bps=(100,), calibrated=(),
    additional_references=(), block_seconds=3600,
) -> dict:
    """Evaluate scores on the same eligible rows with no cross-block capacity carry.

    Each score vector must correspond positionally to the supplied row IDs.
    Time blocks are indexed from the release's elapsed-time origin. Increasing
    scores denote higher investigation priority. No row-level data is returned.
    """
    labels = _vector(y_true, "Outcome labels", kinds="biuf")
    if not len(labels) or not np.isin(labels, [0, 1]).all():
        raise ValueError("At least one eligible row and binary outcome labels are required")
    labels = labels.astype(bool)
    seconds = _vector(elapsed_seconds, "Elapsed seconds", length=len(labels))
    if (seconds < 0).any() or (seconds >= 2**63).any():
        raise ValueError("Elapsed seconds must be nonnegative and less than 2**63")
    ids = _vector(row_ids, "Source row IDs", length=len(labels), kinds="iu")
    if (ids < 0).any() or len(np.unique(ids)) != len(ids):
        raise ValueError("Source row IDs must be unique nonnegative integers")
    block_seconds = _whole_number(block_seconds, "Block length in seconds", 1, 2**31 - 1)
    budgets = tuple(_whole_number(value, "Capacity in basis points", 0, BASIS_POINTS) for value in budgets_bps)
    if not budgets or len(budgets) != len(set(budgets)):
        raise ValueError("Capacity budgets must be nonempty and distinct")
    if not isinstance(scores, Mapping) or not scores or any(not isinstance(name, str) or not name.strip() for name in scores):
        raise ValueError("Scores must map policy names to aligned score vectors")
    references = (reference, *additional_references)
    calibrated = tuple(calibrated)
    if len(references) != len(set(references)) or any(name not in scores for name in (*references, *calibrated)):
        raise ValueError("References and calibrated policy names must name existing scores, with distinct references")

    block_index = seconds.astype(np.int64) // block_seconds
    blocks, block_position, counts = np.unique(block_index, return_inverse=True, return_counts=True)
    fraud = np.bincount(block_position, weights=labels, minlength=len(blocks)).astype(np.int64)
    fraud_count = int(fraud.sum())
    both_classes = 0 < fraud_count < len(labels)
    policies = {}
    orderings = {}
    for name, policy_scores in scores.items():
        values = _vector(policy_scores, f"Scores for {name}", length=len(labels)).astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Scores for {name} cannot be represented as finite floats")
        brier = None
        if name in calibrated:
            if (values < 0).any() or (values > 1).any():
                raise ValueError(f"Calibrated scores for {name} must be between zero and one")
            brier = float(brier_score_loss(labels, values))
        # lexsort uses the final key as the major key, so each block is contiguous.
        orderings[name] = np.lexsort((ids, seconds, -values, block_index))
        policies[name] = {
            "average_precision": float(average_precision_score(labels, values)) if both_classes else None,
            "roc_auc": float(roc_auc_score(labels, values)) if both_classes else None,
            "brier_score": brier,
        }

    return {
        "cohort": {
            "eligible_rows": len(labels),
            "fraud_cases": fraud_count,
            "legitimate_cases": len(labels) - fraud_count,
            "prevalence": fraud_count / len(labels),
            "first_elapsed_second": float(seconds.min()),
            "last_elapsed_second": float(seconds.max()),
            "observed_blocks": len(blocks),
        },
        "capacity_rule": {
            "block_seconds": block_seconds,
            "block_origin_elapsed_seconds": 0,
            "formula": "floor(eligible transactions per block × basis points / 10000)",
            "rank_order": ["score descending", "elapsed seconds ascending", "source row ID ascending"],
            "carry_unused_capacity": False,
        },
        "policies": policies,
        "capacities": [
            _capacity_result(budget, blocks, counts, fraud, labels, orderings, references) for budget in budgets
        ],
    }
