"""Freeze a label-blind overlap filter, then evaluate the frozen scores on that subset."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research_pipeline.benchmark_metrics import assess_capacity
from scripts.run_ulb_benchmark import (
    BUDGETS_BPS, MODELS, _final_inputs, _free_path, _read_pinned, _sha256, _timestamp, _write_json,
)


def prepare(data, run, freeze_sha):
    frozen = json.loads(_read_pinned(run / "freeze.json", freeze_sha))
    path = _free_path(run / "overlap-mask.npz")
    receipt = _free_path(run / "overlap-mask-receipt.json")
    cohort, final, _ = _final_inputs(data, frozen)
    development = cohort.development()
    final_index = pd.MultiIndex.from_frame(final)
    fit_match = final_index.isin(pd.MultiIndex.from_frame(development["fit"].features.drop_duplicates()))
    combined = pd.concat([part.features for part in development.values()]).drop_duplicates()
    keep = ~final_index.isin(pd.MultiIndex.from_frame(combined))
    with path.open("xb") as stream:
        np.savez(stream, row_ids=final.index.to_numpy(), keep=keep)
    detail = {
        "freeze_sha256": freeze_sha, "mask_sha256": _sha256(path.read_bytes()), "final_rows": len(final),
        "fit_matches": int(fit_match.sum()), "development_matches": int((~keep).sum()),
        "evaluation_labels_read": False, "created_utc": _timestamp(),
    }
    _write_json(receipt, detail)
    print(json.dumps(detail))


def evaluate(data, run, freeze_sha, score_sha, mask_sha):
    frozen = json.loads(_read_pinned(run / "freeze.json", freeze_sha))
    destination = _free_path(run / "overlap-sensitivity-result.json")
    primary = json.loads((run / "benchmark-result.json").read_bytes())
    receipt = json.loads((run / "overlap-mask-receipt.json").read_bytes())
    if (primary["freeze_sha256"] != freeze_sha or primary["scores_sha256"] != score_sha
            or receipt["freeze_sha256"] != freeze_sha or receipt["mask_sha256"] != mask_sha
            or receipt["evaluation_labels_read"] is not False):
        raise ValueError("Sensitivity requires the completed primary result and its frozen overlap filter")
    cohort, features, elapsed = _final_inputs(data, frozen)
    row_ids = features.index.to_numpy()
    with np.load(io.BytesIO(_read_pinned(run / "overlap-mask.npz", mask_sha)), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["row_ids"], row_ids)
        keep = archive["keep"]
        if keep.dtype != np.bool_ or keep.shape != row_ids.shape or int((~keep).sum()) != receipt["development_matches"]:
            raise ValueError("Stored overlap filter does not match the pre-label receipt")
    with np.load(io.BytesIO(_read_pinned(run / "scores.npz", score_sha)), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["row_ids"], row_ids)
        np.testing.assert_array_equal(archive["time"], elapsed.to_numpy())
        scores = {name: archive[name][keep] for name in MODELS}
    labels = cohort.final_labels()
    if not labels.index.equals(features.index):
        raise ValueError("Sensitivity labels do not match the final cohort rows")
    result = {
        "scope": "Pre-label predictor overlap sensitivity on frozen ULB scores",
        "freeze_sha256": freeze_sha, "scores_sha256": score_sha, "mask_sha256": mask_sha,
        "excluded_rows": int((~keep).sum()), "excluded_fraud_labels": int(labels.to_numpy()[~keep].sum()),
        "metrics": assess_capacity(labels.to_numpy()[keep], elapsed.to_numpy()[keep], row_ids[keep], scores,
                                   reference="logistic", additional_references=("amount",), budgets_bps=BUDGETS_BPS,
                                   calibrated=("catboost", "logistic")),
    }
    print(json.dumps({"stage": "overlap-sensitivity", "sha256": _write_json(destination, result)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for name in ("prepare", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--data", required=True, type=Path)
        command.add_argument("--run", required=True, type=Path)
        command.add_argument("--freeze-sha256", required=True)
        if name == "evaluate":
            command.add_argument("--scores-sha256", required=True)
            command.add_argument("--mask-sha256", required=True)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.data, args.run, args.freeze_sha256)
    else:
        evaluate(args.data, args.run, args.freeze_sha256, args.scores_sha256, args.mask_sha256)


if __name__ == "__main__":
    main()
