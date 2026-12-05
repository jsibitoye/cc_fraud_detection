"""Freeze, score and evaluate the independently sourced ULB research benchmark."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from research_pipeline.benchmark_metrics import assess_capacity
from research_pipeline.ulb_benchmark import load_ulb
from scripts.output_guard import validate_new_output


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT.with_name("cc_fraud_detection_evidence")
PROTOCOL = ROOT / "docs/research/independent-ulb-benchmark-v1.md"
SOURCE_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
MODELS = ("catboost", "logistic", "amount")
BUDGETS_BPS = (50, 10, 100)
PRIMARY_BPS = 50
SEED = 1702


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _environment():
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "threadpoolctl")
    return {"python": platform.python_version(), "packages": {name: version(name) for name in packages}}


def _revision():
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    if status.strip():
        raise ValueError("Commit the benchmark code and protocol before executing any stage")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _write_json(path, data):
    encoded = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        stream.write(encoded)
    return _sha256(encoded)


def _read_pinned(path, expected):
    data = path.read_bytes()
    if _sha256(data) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    return data


def _free_path(path):
    return validate_new_output(path, allowed_root=EVIDENCE)


def _binary_labels(partition, role):
    labels = partition.labels.to_numpy()
    if set(labels.tolist()) != {0, 1}:
        raise ValueError(f"The matured {role} cohort requires both observed classes")
    return labels


def _fit_logistic(features, labels):
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(C=1, solver="lbfgs", max_iter=1000).fit(scaler.transform(features), labels)
    if model.n_iter_[0] >= model.max_iter:
        raise ValueError("The logistic control did not converge")
    return {
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
    }


def _margins(name, bundle, features):
    if name == "catboost":
        values = bundle[name].predict(features, prediction_type="RawFormulaVal", thread_count=1)
    else:
        state = bundle[name]
        standardized = (features.to_numpy() - state["mean"]) / state["scale"]
        values = standardized @ state["coefficients"] + state["intercept"]
    if values.shape != (len(features),) or not np.isfinite(values).all():
        raise ValueError(f"Invalid margins from {name}")
    return values


def _calibrate(margins, labels, name):
    calibrator = LogisticRegression(C=1000, solver="lbfgs", max_iter=1000).fit(margins[:, None], labels)
    slope = float(calibrator.coef_[0, 0])
    intercept = float(calibrator.intercept_[0])
    if calibrator.n_iter_[0] >= calibrator.max_iter or not np.isfinite([slope, intercept]).all() or slope <= 0:
        raise ValueError(f"{name} requires a converged positive-slope sigmoid before evaluation")
    return {"slope": slope, "intercept": intercept}


def _score_rows(bundle, calibrators, features):
    scores = {"amount": features["Amount"].to_numpy()}
    for name, sigmoid in calibrators.items():
        margin = _margins(name, bundle, features)
        score = expit(margin * sigmoid["slope"] + sigmoid["intercept"])
        if not np.isfinite(score).all():
            raise ValueError(f"Nonfinite calibrated score from {name}")
        scores[name] = score
    return scores


def freeze(data, output, revision):
    started = time.perf_counter()
    output = _free_path(output)
    cohort = load_ulb(data, SOURCE_SHA256)
    partitions = cohort.development()
    fit, calibration, validation = (partitions[name] for name in ("fit", "calibration", "validation"))
    labels = {name: _binary_labels(partition, name) for name, partition in partitions.items()}
    catboost = CatBoostClassifier(
        iterations=200, depth=5, learning_rate=0.05, l2_leaf_reg=3, loss_function="Logloss",
        random_seed=SEED, thread_count=1, task_type="CPU", allow_writing_files=False, verbose=False,
    ).fit(fit.features, labels["fit"])
    bundle = {"catboost": catboost, "logistic": _fit_logistic(fit.features, labels["fit"])}
    calibrators = {name: _calibrate(_margins(name, bundle, calibration.features), labels["calibration"], name)
                   for name in bundle}

    output.mkdir(exist_ok=False)
    native_path = output / "catboost.cbm"
    catboost.save_model(str(native_path), format="cbm")
    state_path = output / "linear-and-calibration.json"
    state_digest = _write_json(state_path, {"logistic": bundle["logistic"], "calibration": calibrators})
    native_bytes = native_path.read_bytes()
    fitted = {
        "catboost": CatBoostClassifier().load_model(blob=native_bytes),
        "logistic": json.loads(state_path.read_bytes())["logistic"],
    }
    original_scores = _score_rows(bundle, calibrators, validation.features)
    restored_scores = _score_rows(fitted, calibrators, validation.features)
    for name in original_scores:
        np.testing.assert_array_equal(original_scores[name], restored_scores[name])
    validation_receipt = _write_json(output / "validation.json", {
        "scope": "Development-only validation smoke, with no post-validation selection",
        "aggregate": assess_capacity(
            labels["validation"], validation.time, validation.features.index, restored_scores,
            reference="logistic", additional_references=("amount",), budgets_bps=(PRIMARY_BPS,),
            calibrated=("catboost", "logistic"),
        ),
    })

    freeze_digest = _write_json(output / "freeze.json", {
        "schema_version": 1, "source_sha256": SOURCE_SHA256, "protocol_sha256": _sha256(PROTOCOL.read_bytes()),
        "revision": revision, "runtime": _environment(), "features": list(fit.features.columns),
        "primary_budget_bps": PRIMARY_BPS, "budgets_bps": list(BUDGETS_BPS), "block_seconds": 3600,
        "cohort": cohort.metadata(), "catboost_effective_parameters": catboost.get_all_params(),
        "development_support": {name: int(values.sum()) for name, values in labels.items()},
        "support_minima": {"fit": 100, "calibration": 50, "validation": 50},
        "artifacts": {"catboost.cbm": _sha256(native_bytes), "linear-and-calibration.json": state_digest,
                      "validation.json": validation_receipt},
        "evaluation_labels_read": False, "frozen_utc": _timestamp(), "elapsed_seconds": time.perf_counter() - started,
    })
    print(json.dumps({"stage": "freeze", "sha256": freeze_digest}))


def _verify_freeze(run, digest, revision):
    frozen = json.loads(_read_pinned(run / "freeze.json", digest))
    if (frozen["schema_version"] != 1 or frozen["revision"] != revision
            or frozen["source_sha256"] != SOURCE_SHA256 or frozen["runtime"] != _environment()
            or frozen["protocol_sha256"] != _sha256(PROTOCOL.read_bytes())
            or frozen["budgets_bps"] != list(BUDGETS_BPS) or frozen["block_seconds"] != 3600
            or frozen["evaluation_labels_read"] is not False):
        raise ValueError("The frozen benchmark does not match this source, policy, runtime and revision")
    return frozen


def _final_inputs(data, frozen):
    cohort = load_ulb(data, SOURCE_SHA256)
    features, elapsed = cohort.final_features(), cohort.final_time()
    if (cohort.metadata() != frozen["cohort"] or list(features.columns) != frozen["features"]
            or not features.index.equals(elapsed.index)):
        raise ValueError("Final feature schema or cohort differs from the frozen benchmark")
    return cohort, features, elapsed


def score(data, run, freeze_sha256, revision):
    receipt_path = _free_path(run / "scores-receipt.json")
    score_path = _free_path(run / "scores.npz")
    frozen = _verify_freeze(run, freeze_sha256, revision)
    state = json.loads(_read_pinned(run / "linear-and-calibration.json", frozen["artifacts"]["linear-and-calibration.json"]))
    native = _read_pinned(run / "catboost.cbm", frozen["artifacts"]["catboost.cbm"])
    bundle = {"catboost": CatBoostClassifier().load_model(blob=native), "logistic": state["logistic"]}
    _, features, elapsed = _final_inputs(data, frozen)
    scores = _score_rows(bundle, state["calibration"], features)
    with score_path.open("xb") as stream:
        np.savez(stream, row_ids=features.index.to_numpy(), time=elapsed.to_numpy(), **scores)
    digest = _sha256(score_path.read_bytes())
    _write_json(receipt_path, {"freeze_sha256": freeze_sha256, "scores_sha256": digest,
                               "evaluation_labels_read": False, "rows": len(features), "scored_utc": _timestamp()})
    print(json.dumps({"stage": "score", "sha256": digest, "rows": len(features)}))


def evaluate(data, run, freeze_sha256, scores_sha256, revision):
    destination = _free_path(run / "benchmark-result.json")
    frozen = _verify_freeze(run, freeze_sha256, revision)
    receipt = json.loads((run / "scores-receipt.json").read_bytes())
    if (receipt["freeze_sha256"] != freeze_sha256 or receipt["scores_sha256"] != scores_sha256
            or receipt["evaluation_labels_read"] is not False):
        raise ValueError("Score receipt does not match the pinned policy and scores")
    score_bytes = _read_pinned(run / "scores.npz", scores_sha256)
    cohort, features, elapsed = _final_inputs(data, frozen)
    with np.load(io.BytesIO(score_bytes), allow_pickle=False) as archive:
        if set(archive.files) != {"row_ids", "time", *MODELS} or receipt["rows"] != len(features):
            raise ValueError("Invalid frozen score schema")
        np.testing.assert_array_equal(archive["row_ids"], features.index.to_numpy())
        np.testing.assert_array_equal(archive["time"], elapsed.to_numpy())
        scores = {name: archive[name] for name in MODELS}
        if any(values.shape != (len(features),) or not np.isfinite(values).all() for values in scores.values()):
            raise ValueError("Frozen scores must be finite and match the final cohort size")

    labels = cohort.final_labels()
    if not labels.index.equals(features.index):
        raise ValueError("Evaluation labels do not match the frozen score identity and order")
    result = {
        "evaluation_scope": "Independent-source retrospective ULB benchmark; synthetic review quotas",
        "source": "ULB Machine Learning Group / Worldline Credit Card Fraud Detection, Kaggle version 3",
        "revision": revision, "source_sha256": SOURCE_SHA256, "protocol_sha256": frozen["protocol_sha256"],
        "freeze_sha256": freeze_sha256, "scores_sha256": scores_sha256, "cohort": frozen["cohort"],
        "primary_budget_bps": PRIMARY_BPS, "development_support": frozen["development_support"],
        "support_minima_met": all(frozen["development_support"][role] >= minimum
                                   for role, minimum in frozen["support_minima"].items()),
        "metrics": assess_capacity(labels, elapsed, features.index, scores, reference="logistic",
                                   additional_references=("amount",), budgets_bps=BUDGETS_BPS,
                                   calibrated=("catboost", "logistic")),
    }
    digest = _write_json(destination, result)
    print(json.dumps({"stage": "evaluate", "sha256": digest, "rows": len(labels), "frauds": int(labels.sum())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "score", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--data", required=True, type=Path)
        command.add_argument("--run", required=True, type=Path, help="Private evidence run directory")
        if name != "freeze":
            command.add_argument("--freeze-sha256", required=True)
        if name == "evaluate":
            command.add_argument("--scores-sha256", required=True)
    args = parser.parse_args()
    revision = _revision()
    with threadpool_limits(limits=1):
        if args.command == "freeze":
            freeze(args.data, args.run, revision)
        elif args.command == "score":
            score(args.data, args.run, args.freeze_sha256, revision)
        else:
            evaluate(args.data, args.run, args.freeze_sha256, args.scores_sha256, revision)


if __name__ == "__main__":
    main()
