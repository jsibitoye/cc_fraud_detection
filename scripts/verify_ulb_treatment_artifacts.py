"""Verify scores from project-authored ULB models in an isolated research environment."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import sys

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from research_pipeline.ulb_benchmark import load_ulb
from research_pipeline.ulb_treatment_study import (
    ARMS, SOURCE_SHA256, calibrated, matrix, name_for, positive, receipt_for, verify, write_json,
)
from scripts.run_ulb_treatments import binding, read_record


def replay(source, run, freeze_digest):
    verify(run / "freeze.json", freeze_digest)
    final = read_record(run / "freeze.json")
    recorded = final["binding"]
    if binding(recorded["project_revision_at_start"]) != recorded:
        raise ValueError("Runtime packages or exact scoring sources differ from the trusted freeze")
    cohort = load_ulb(source, SOURCE_SHA256)
    if cohort.metadata() != final["cohort"]:
        raise ValueError("Independent replay has a different cohort")
    features = cohort.final_features()
    positions = np.linspace(0, len(features) - 1, 256, dtype=np.int64)
    sample = features.iloc[positions]
    results = {}
    with threadpool_limits(limits=1):
        for arm in ARMS:
            name = name_for(arm)
            checkpoint = run / name
            verify(checkpoint / "checkpoint.json", final["arms"][name])
            receipt = receipt_for(checkpoint, arm, recorded)
            # Verify the same bytes that are subsequently passed to Joblib. Only project-produced artifacts are allowed.
            with (checkpoint / "model.joblib").open("rb") as source_model:
                payload = source_model.read(64 * 1024**2 + 1)
            if len(payload) > 64 * 1024**2 or hashlib.sha256(payload).hexdigest() != receipt["artifacts"]["model.joblib"]:
                raise ValueError(f"Unverified or oversized model bytes in {name}")
            state = joblib.load(io.BytesIO(payload))
            if tuple(state["configuration"]) != arm or state["thresholds"] != receipt["thresholds"]:
                raise ValueError(f"Checkpoint policy metadata differs for {name}")
            values = state["scaler"].transform(matrix(sample, arm[2], state["amount_reference"]))
            raw = positive(state["estimator"], values)
            probability = calibrated(raw, state["calibration"])
            with np.load(checkpoint / "scores.npz", allow_pickle=False) as saved:
                old_raw, old_probabilities = saved["raw"][positions], saved["probability"][positions]
            np.testing.assert_allclose(raw, old_raw, rtol=0, atol=1e-12)
            np.testing.assert_allclose(probability, old_probabilities, rtol=0, atol=1e-12)
            threshold_mismatches = {}
            for policy, threshold in state["thresholds"].items():
                if threshold is None:
                    threshold_mismatches[policy] = 0
                    continue
                scores, original = (raw, old_raw) if policy == "common_raw_0_50" else (probability, old_probabilities)
                threshold_mismatches[policy] = int(np.count_nonzero((scores >= threshold) != (original >= threshold)))
            results[name] = {"maximum_absolute_raw_score_difference": float(np.max(np.abs(raw - old_raw))),
                             "maximum_absolute_calibrated_score_difference": float(np.max(np.abs(probability - old_probabilities))),
                             "threshold_decision_mismatches": threshold_mismatches}
    return {"freeze_sha256": freeze_digest, "purpose": "trusted fresh-runtime artifact verification",
            "rows_per_model": len(sample), "artifacts_verified": len(results), "row_labels_accessed": False,
            "outcomes": results, "source_runtime": recorded, "site_packages_origin": str(joblib.__file__),
            "isolated_venv": sys.prefix != sys.base_prefix}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--trusted-project-freeze-sha256", required=True)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    result = replay(args.data, args.run, args.trusted_project_freeze_sha256)
    print(write_json(args.receipt, result))


if __name__ == "__main__":
    main()
