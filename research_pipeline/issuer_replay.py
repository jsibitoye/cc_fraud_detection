"""Paired replay of the frozen ULB queue against recorded issuer admissions."""

import numpy as np

from research_pipeline.benchmark_metrics import BASIS_POINTS, _ratio, _vector


BLOCK_SECONDS = 3_600
CAPACITY_BPS = 50
UNRESOLVED = -1
NOT_ADMITTED = -1


def _arm_counts(outcomes, queue, positives, complete_cohort):
    selected = outcomes[queue]
    alerts = len(selected)
    found = int(np.count_nonzero(selected == 1))
    unresolved = int(np.count_nonzero(selected == UNRESOLVED))
    return {
        "reviews": alerts,
        "confirmed_fraud": found,
        "confirmed_legitimate": alerts - found - unresolved,
        "unresolved_reviews": unresolved,
        "precision": _ratio(found, alerts) if not unresolved else None,
        "precision_bounds": [_ratio(found, alerts), _ratio(found + unresolved, alerts)] if alerts else None,
        "recall": _ratio(found, positives) if complete_cohort else None,
    }


def _result(status, blocks, block_position, labels, frozen_queue, issuer_queue):
    included = np.isin(block_position, blocks)
    outcomes = labels[included]
    frozen_queue = frozen_queue[included]
    issuer_queue = issuer_queue[included]
    positives = int(np.count_nonzero(outcomes == 1))
    unresolved = int(np.count_nonzero(outcomes == UNRESOLVED))
    complete_cohort = not unresolved
    contender = _arm_counts(outcomes, frozen_queue, positives, complete_cohort)
    control = _arm_counts(outcomes, issuer_queue, positives, complete_cohort)
    if contender["reviews"] != control["reviews"]:
        raise RuntimeError("Replay produced different review counts for the two queues")
    frozen_only = frozen_queue & ~issuer_queue
    issuer_only = issuer_queue & ~frozen_queue
    unresolved_frozen_only = int(np.count_nonzero(frozen_only & (outcomes == UNRESOLVED)))
    unresolved_issuer_only = int(np.count_nonzero(issuer_only & (outcomes == UNRESOLVED)))
    observed_delta = contender["confirmed_fraud"] - control["confirmed_fraud"]
    return {
        "status": status,
        "windows": len(blocks),
        "eligible_transactions": len(outcomes),
        "confirmed_fraud": positives,
        "unresolved_outcomes": unresolved,
        "frozen_policy": contender,
        "issuer": control,
        "paired": {
            "shared_reviews": int(np.count_nonzero(frozen_queue & issuer_queue)),
            "observed_fraud_capture_difference": observed_delta,
            "fraud_capture_difference_bounds": [observed_delta - unresolved_issuer_only,
                                                 observed_delta + unresolved_frozen_only],
            "unresolved_frozen_only": unresolved_frozen_only,
            "unresolved_issuer_only": unresolved_issuer_only,
        } if contender["reviews"] else None,
    }


def assess_issuer_replay(outcomes, elapsed_seconds, row_ids, frozen_scores, issuer_admitted, *, issuer_order=None):
    """Return aggregate comparisons. The caller attests to an authorized, fully joined cohort.

    Supply aligned transaction rows with complete issuer admission coverage and the exact
    frozen score. Outcomes use 0 for confirmed legitimate, 1 for confirmed fraud, and
    -1 when unresolved. Issuer admissions are booleans. Optional issuer order is an
    integer giving the recorded admission rank within the eligible window, with -1 for
    nonadmissions. An over-capacity window requires that order for a capped replay.
    """
    labels = _vector(outcomes, "Outcomes", kinds="iu")
    if not len(labels) or not np.isin(labels, [UNRESOLVED, 0, 1]).all():
        raise ValueError("Supply a nonempty cohort with outcomes -1, 0 or 1")
    seconds = _vector(elapsed_seconds, "Elapsed seconds", length=len(labels))
    if (seconds < 0).any() or (seconds >= 2**63).any():
        raise ValueError("Elapsed seconds must be nonnegative and less than 2**63")
    ids = _vector(row_ids, "Source row IDs", length=len(labels), kinds="iu")
    if (ids < 0).any() or len(np.unique(ids)) != len(ids):
        raise ValueError("Source row IDs must be unique nonnegative integers")
    scores = _vector(frozen_scores, "Frozen scores", length=len(labels)).astype(np.float64)
    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Frozen calibrated scores must be between zero and one")
    admitted = _vector(issuer_admitted, "Issuer admissions", length=len(labels), kinds="b")

    windows = seconds.astype(np.int64) // BLOCK_SECONDS
    _, block_position, counts = np.unique(windows, return_inverse=True, return_counts=True)
    cap = counts * CAPACITY_BPS // BASIS_POINTS
    starts = counts.cumsum() - counts
    ranks = np.arange(len(labels)) - np.repeat(starts, counts)
    frozen_order = np.lexsort((ids, seconds, -scores, block_position))
    frozen_queue = np.zeros(len(labels), dtype=bool)
    frozen_queue[frozen_order[ranks < np.repeat(cap, counts)]] = True

    issuer_counts = np.bincount(block_position[admitted], minlength=len(counts))
    exact = np.flatnonzero((cap > 0) & (issuer_counts == cap))
    above = np.flatnonzero((cap > 0) & (issuer_counts > cap))
    below = np.flatnonzero((cap > 0) & (issuer_counts < cap))
    zero = np.flatnonzero(cap == 0)

    capped_queue = np.zeros(len(labels), dtype=bool)
    capped = np.array([], dtype=int)
    if issuer_order is not None:
        order = _vector(issuer_order, "Issuer admission order", length=len(labels), kinds="iu")
        if (order[admitted] < 0).any() or (order[~admitted] != NOT_ADMITTED).any():
            raise ValueError("Only admitted rows may have an issuer order, and their order must be nonnegative")
        admitted_rows = np.flatnonzero(admitted)
        ordered_rows = admitted_rows[np.lexsort((order[admitted], block_position[admitted]))]
        ordered_blocks = block_position[ordered_rows]
        ordered_ranks = order[ordered_rows]
        if ((ordered_blocks[1:] == ordered_blocks[:-1]) & (ordered_ranks[1:] == ordered_ranks[:-1])).any():
            raise ValueError("Issuer order must be unique among admissions within each window")
        issuer_starts = issuer_counts.cumsum() - issuer_counts
        ranks_among_admissions = np.arange(len(ordered_rows)) - issuer_starts[ordered_blocks]
        capped_queue[ordered_rows[ranks_among_admissions < cap[ordered_blocks]]] = True
        capped = above

    def coverage(blocks):
        return {"windows": len(blocks), "eligible_transactions": int(counts[blocks].sum()),
                "frozen_slots": int(cap[blocks].sum()), "recorded_admissions": int(issuer_counts[blocks].sum())}

    return {
        "policy": {"capacity_bps": CAPACITY_BPS, "block_seconds": BLOCK_SECONDS},
        "observed_equal_capacity": _result("observed", exact, block_position, labels, frozen_queue, admitted),
        "capacity_capped_issuer_replay": _result("capped_replay", capped, block_position, labels,
                                                  frozen_queue, capped_queue),
        "coverage": {
            "all": coverage(np.arange(len(counts))),
            "matched_observed": coverage(exact),
            "matched_capped": coverage(capped),
            "issuer_underfilled": coverage(below),
            "issuer_order_missing": coverage(above if issuer_order is None else np.array([], dtype=int)),
            "zero_frozen_slots": coverage(zero),
        },
    }
