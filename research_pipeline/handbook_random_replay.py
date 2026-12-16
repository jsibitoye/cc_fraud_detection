"""Replay the frozen random-review baseline without amounts or model fitting."""

import math

import numpy as np


def verify_random_review(results, labels, days):
    """Check the two reported workload families, or disclose their absence.

    The prediction archive has no amounts; amount-weighted expectations are
    deliberately excluded. Inputs have already passed the prediction schema.
    """
    fixed = "random_daily_capacity"
    proportional = "random_daily_0_5_percent"
    if fixed not in results and proportional not in results:
        return 0
    if fixed not in results or proportional not in results:
        raise ValueError("Incomplete random review baseline")
    claims = results[fixed]
    if not isinstance(claims, dict) or claims.keys() != {"25", "50", "100", "200"}:
        raise ValueError("Random review claims differ from the frozen capacity set")
    _, inverse, counts = np.unique(days, return_inverse=True, return_counts=True)
    fraud = np.bincount(inverse, weights=labels, minlength=len(counts))
    n, positives = int(counts.sum()), int(fraud.sum())

    def check(claim, capacity):
        slots = np.minimum(counts, capacity)
        alerts = int(slots.sum())
        tp = float((slots * fraud / counts).sum())
        expected = {"eligible": n, "positive_labels": positives, "alerts": alerts,
                    "expected_tp": tp, "expected_fp": alerts - tp,
                    "expected_fn": positives - tp, "expected_tn": n - positives - alerts + tp,
                    "expected_precision": tp / alerts if alerts else None,
                    "expected_recall": tp / positives if positives else None}
        if not isinstance(claim, dict):
            raise ValueError("Invalid random review baseline")
        for key, value in expected.items():
            if key not in claim:
                raise ValueError("Incomplete random review metric")
            actual = claim[key]
            if type(value) is int:
                ok = type(actual) is int and actual == value
            elif value is None:
                ok = actual is None
            else:
                ok = (type(actual) in (int, float) and math.isfinite(actual)
                      and math.isclose(actual, value, rel_tol=1e-12, abs_tol=1e-12))
            if not ok:
                raise ValueError(f"Random review metric differs: {key}")

    for capacity, claim in claims.items():
        check(claim, int(capacity))
    check(results[proportional], counts * 50 // 10_000)
    return 5
