"""Fit, freeze and independently replay the bounded Handbook experiment."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import uuid

from scripts.output_guard import validate_new_output
from scripts.run_synthetic_timing_pilot import (
    DISK_LIMIT, MEMORY_LIMIT, NATIVE_THREAD_VARS, WALL_LIMIT, _disk, _job, _join_job, _memory, _winapi,
)


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_ROOT = ROOT.with_name("cc_fraud_detection_evidence")
PROTOCOL = ROOT / "docs/research/handbook-benchmark-protocol.md"
IMPLEMENTATION = ("scripts/handbook_benchmark.py", "research_pipeline/handbook_data.py", "research_pipeline/handbook_metrics.py")
FIT_DEPENDENCIES = ("numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "catboost", "xgboost", "threadpoolctl", "joblib")


def write_json(path, report):
    payload = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    if _disk(path.parent) + len(payload) > DISK_LIMIT:
        raise OSError("Experiment evidence exceeds the declared disk budget")
    if path.exists():
        raise FileExistsError(f"Evidence is immutable: {path.name}")
    temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as stream:
        stream.write(payload)
    try:
        os.rename(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def jobs():
    calibration = []
    for name, family, feature, candidates in (
        ("logistic-a", "logistic", "A", (1.0,)),
        ("logistic-b", "logistic", "B/D", (1.0, 0.2)),
        ("logistic-e", "logistic", "E", (1.0, 0.2)),
        ("tree-e", "tree", "E", (4, 8)), ("forest-e", "forest", "E", (8, 12)),
        ("xgboost-e", "xgboost", "E", (3, 5)), ("catboost-e", "catboost", "E", (4, 6)),
    ):
        calibration.append((name, family, feature, "none", 1701, candidates, None))
    for feature, key, strategies in (("B/D", "b", ("ros", "smote")), ("E", "e", ("ros", "weights", "rus"))):
        for method in strategies:
            calibration.append((f"logistic-{key}-{method}", "logistic", feature, method, 1701, (), f"logistic-{key}"))
    for seed in (1703, 1704):
        for method in ("none", "ros"):
            calibration.append((f"logistic-e-{method}-{seed}", "logistic", "E", method, seed, (), "logistic-e"))
    return calibration


def estimator(family, parameter, scheme):
    from catboost import CatBoostClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    if family == "logistic":
        return LogisticRegression(C=parameter, solver="lbfgs", max_iter=600,
                                  class_weight="balanced" if scheme == "weights" else None)
    if family == "tree":
        return DecisionTreeClassifier(max_depth=parameter, min_samples_leaf=12, random_state=1702)
    if family == "forest":
        return RandomForestClassifier(n_estimators=25, max_depth=parameter, min_samples_leaf=12,
                                      n_jobs=1, random_state=1702)
    if family == "xgboost":
        return XGBClassifier(n_estimators=50, max_depth=parameter, learning_rate=0.1,
                             tree_method="hist", device="cpu", n_jobs=1, random_state=1702)
    if family == "catboost":
        return CatBoostClassifier(iterations=60, depth=parameter, learning_rate=0.1, thread_count=1,
                                  random_seed=1702, verbose=False, allow_writing_files=False)
    raise ValueError(f"Unknown estimator family {family}")


def score(model, inputs):
    import numpy as np

    classes = list(model.classes_)
    if sorted(classes) != [0, 1]:
        raise ValueError("A fitted classifier must have class 0 and class 1")
    scores = model.predict_proba(inputs)[:, classes.index(1)].astype(np.float64)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Nonfinite or out-of-domain probability")
    return scores


def _logit(raw):
    import numpy as np
    from scipy.special import logit

    return logit(np.clip(raw, 1e-7, 1 - 1e-7)).reshape(-1, 1)


def _sampling(scheme, scaler, rows, labels, seed):
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    import numpy as np

    constructors = {"ros": RandomOverSampler, "rus": RandomUnderSampler, "smote": SMOTE}
    result = {"fit_rows_before_treatment": len(labels), "fraud_before_treatment": int(labels.sum())}
    if scheme in constructors:
        sampler = constructors[scheme](sampling_strategy=0.25, random_state=seed)
        rows, labels = sampler.fit_resample(rows, labels)
        if scheme == "smote":
            generated = scaler.inverse_transform(rows[result["fit_rows_before_treatment"]:])
            invalid = int(np.count_nonzero((generated[:, 0] < -1e-9) | (generated[:, 1] < -1e-9) |
                                           (generated[:, 1] > 1 + 1e-9)))
            result["invalid_generated_rows"] = invalid
            if invalid:
                raise ValueError("SMOTE generated values outside the two-dimensional continuous domain")
    result.update(fit_rows_after_treatment=len(labels), fraud_after_treatment=int(labels.sum()))
    return rows, labels, result


def _latency(model, rows):
    import numpy as np

    timings = {}
    for size in (1, 256):
        batch = rows[:size]
        score(model, batch)
        elapsed = []
        for _ in range(12):
            start = time.perf_counter_ns()
            score(model, batch)
            elapsed.append((time.perf_counter_ns() - start) / 1_000_000)
        p50, p95, p99 = np.quantile(elapsed, [0.5, 0.95, 0.99])
        timings[str(size)] = {"p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99),
                             "rows_per_second": float(12_000 * size / sum(elapsed)), "repeats": len(elapsed)}
    return timings


def fit_cell(cell, selected_parameter, output, features, labels, roles, fit_indices):
    import joblib
    import numpy as np
    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.preprocessing import StandardScaler

    from research_pipeline.handbook_data import FEATURES, sha256
    from research_pipeline.handbook_metrics import threshold_policies

    name, family, feature, scheme, seed, candidates, _ = cell
    values = features.loc[:, list(FEATURES[feature])].to_numpy()
    training = fit_indices[seed]
    scaler = StandardScaler().fit(values[training])
    raw_fit, y_fit, sampling = _sampling(scheme, scaler, scaler.transform(values[training]), labels[training], seed)
    tuning = scaler.transform(values[roles["tune"]])
    start = time.perf_counter()
    fitted, tune_scores, best = None, [], -1.0
    for parameter in candidates or (selected_parameter,):
        model = estimator(family, parameter, scheme).fit(raw_fit, y_fit)
        ap = float(average_precision_score(labels[roles["tune"]], score(model, tuning)))
        tune_scores.append({"candidate": parameter, "tuning_average_precision": ap})
        if ap > best:
            best, fitted, chosen = ap, model, parameter
    fit_seconds = time.perf_counter() - start
    calibration = score(fitted, scaler.transform(values[roles["calibration"]]))
    calibration_y = labels[roles["calibration"]]
    status, slope, intercept = "fitted", None, None
    if np.ptp(calibration) == 0:
        status = "constant"
        intercept = float(_logit(np.array([calibration_y.mean()]))[0, 0])
        slope = 0.0
    else:
        calibrator = LogisticRegression(C=1000, solver="lbfgs", max_iter=600).fit(_logit(calibration), calibration_y)
        slope, intercept = float(calibrator.coef_[0, 0]), float(calibrator.intercept_[0])
        if slope <= 0:
            status = "nonpositive_slope_uncalibrated"
    final_x = scaler.transform(values[roles["final"]])
    validation = score(fitted, scaler.transform(values[roles["selection"]]))
    final_raw = score(fitted, final_x)
    calibrated = status != "nonpositive_slope_uncalibrated"
    if calibrated:
        validation = expit(slope * _logit(validation).ravel() + intercept)
        final = expit(slope * _logit(final_raw).ravel() + intercept)
    else:
        final = final_raw
    thresholds = threshold_policies(labels[roles["selection"]], validation)
    artifact_path, score_path = output / f"{name}.joblib", output / f"{name}.npy"
    with artifact_path.open("xb") as stream:
        joblib.dump({"fitted_estimator": fitted, "scaler": scaler, "features": FEATURES[feature],
                     "sigmoid": {"slope": slope, "intercept": intercept, "status": status},
                     "thresholds": thresholds}, stream, compress=3, protocol=5)
    with score_path.open("xb") as stream:
        np.save(stream, final, allow_pickle=False)
    metadata = {"cell": name, "family": family, "feature_set": feature, "features": list(FEATURES[feature]),
                "treatment": scheme, "fit_sampling_seed": seed, "fit_candidates": tune_scores,
                "selected_candidate": chosen, "sampling": sampling, "thresholds": thresholds,
                "fitted_configuration": json.loads(json.dumps(fitted.get_params(), default=str), parse_constant=lambda _: None),
                "sigmoid": {"slope": slope, "intercept": intercept, "status": status}, "calibrated": calibrated,
                "artifact": artifact_path.name, "artifact_sha256": sha256(artifact_path),
                "artifact_bytes": artifact_path.stat().st_size, "scores": score_path.name,
                "scores_sha256": sha256(score_path), "fit_wall_seconds": fit_seconds,
                "model_only_prediction": _latency(fitted, final_x)}
    if family == "catboost":
        native_path = output / f"{name}.cbm"
        fitted.save_model(native_path)
        metadata["native_catboost"] = {"artifact": native_path.name, "sha256": sha256(native_path)}
    write_json(output / f"{name}.json", metadata)
    print(name, metadata["fit_wall_seconds"], status, flush=True)
    return metadata


def _experiment_context(source, expected_sha):
    from research_pipeline.handbook_data import sha256, verified_bytes

    snapshot = verified_bytes(source, expected_sha, "Source does not match the explicitly approved byte digest")
    context = {"source_sha256": expected_sha, "source_bytes": len(snapshot),
               "protocol_sha256": sha256(PROTOCOL), "code_sha256": {path: sha256(ROOT / path) for path in IMPLEMENTATION},
               "code_base_revision": os.environ["HANDBOOK_RUN_SOURCE_REVISION"],
               "python": platform.python_version(), "dependencies": {name: version(name) for name in FIT_DEPENDENCIES}}
    return context, snapshot


def freeze(source, expected_sha, output, kernel):
    import numpy as np
    from threadpoolctl import threadpool_info, threadpool_limits
    from research_pipeline.handbook_data import (FIT_SEEDS, ROLE_RANGES, build_features, read_outcomes,
                                                 read_predictors, sample_fit, sha256, split_roles)

    context, snapshot = _experiment_context(source, expected_sha)
    write_json(output / "protocol-receipt.json", {**context, "started_utc": timestamp(), "role_days": ROLE_RANGES})
    frame = read_predictors(snapshot)
    roles, duplicates = split_roles(frame)
    fit_rows = {seed: sample_fit(roles["fit"], seed) for seed in FIT_SEEDS}
    labels = read_outcomes(snapshot, nrows=int(np.searchsorted(frame["TX_TIME_DAYS"], 140)))["TX_FRAUD"].to_numpy()
    del snapshot
    if len(labels) > roles["final"][0]:
        raise RuntimeError("Development labels must end before all final rows")
    features = build_features(frame)
    metadata = {}
    for name, index in {**{n: p for n, p in roles.items() if n != "final"},
                        **{f"fit_sample_{seed}": indices for seed, indices in fit_rows.items()}}.items():
        frauds = int(labels[index].sum())
        if min(frauds, len(index) - frauds) == 0:
            raise ValueError(f"{name} needs two observed classes")
        metadata[name] = {"rows": len(index), "frauds": frauds,
                          "passes_fraud_support": frauds >= (100 if name.startswith("fit") else 50)}
    metadata["final"] = {"rows": len(roles["final"]), "labels_loaded": False}
    write_json(output / "prefit-integrity.json", {"source_rows": len(frame), "source_predictor_columns": list(frame),
               "repeated_observable_rows_excluded": int(duplicates.sum()), "supervised_role_counts": metadata,
               "features_checked_before_fit": list(features), "final_labels_loaded": False})
    with (output / "split-assignment.npz").open("xb") as stream:
        np.savez_compressed(stream, **roles, **{f"fit_{seed}": rows for seed, rows in fit_rows.items()}, duplicates=duplicates)
    for family, parameter in {name: (candidates[0] if candidates else 1)
                              for _, name, _, _, _, candidates, _ in jobs() if candidates}.items():
        estimator(family, parameter, "none")
    finished = {}
    with threadpool_limits(limits=1):
        if any(pool["num_threads"] != 1 for pool in threadpool_info()):
            raise RuntimeError("Native thread pool could not be capped at one thread")
        for cell in jobs():
            if _disk(output) >= DISK_LIMIT - 64 * 1024**2:
                raise OSError("Preserving the completed checkpoint at the storage bound")
            prior = cell[-1]
            selected = finished[prior]["selected_candidate"] if prior else None
            finished[cell[0]] = fit_cell(cell, selected, output, features, labels, roles, fit_rows)
    fit_count = sum(len(value["fit_candidates"]) for value in finished.values())
    if fit_count != 22 or len(finished) != 16:
        raise RuntimeError("The fixed fit matrix did not execute the declared number of models")
    manifest = {**context, "split_sha256": sha256(output / "split-assignment.npz"),
                "developed_roles": metadata, "benchmarks": finished, "fit_count": fit_count,
                "sigmoid_count": sum(entry["sigmoid"]["status"] != "constant" for entry in finished.values()),
                "maximum_fit_sample_rows": 20_000, "simulated_label_delay_days": 7,
                "final_labels_loaded": False, "frozen_utc": timestamp(), **_memory(kernel)}
    write_json(output / "freeze.json", manifest)
    print("freeze_sha256", sha256(output / "freeze.json"), flush=True)


def evaluate(source, expected_sha, output, expected_freeze, kernel):
    import numpy as np
    from research_pipeline.handbook_data import (
        audit, build_features, read_outcomes, read_predictors, sha256, split_roles, verified_bytes,
    )
    from research_pipeline.handbook_metrics import CAPACITIES, evaluate_arm, paired_intervals, random_expectation

    manifest = json.loads(verified_bytes(output / "freeze.json", expected_freeze,
                                         "The evaluation needs the verified, exact freeze digest").decode("utf-8"))
    context, snapshot = _experiment_context(source, expected_sha)
    for key in ("source_sha256", "source_bytes", "protocol_sha256", "code_sha256", "python", "dependencies"):
        if manifest[key] != context[key]:
            raise ValueError(f"{key} changed after the freeze")
    frame = read_predictors(snapshot)
    roles, duplicates = split_roles(frame)
    split = output / "split-assignment.npz"
    with (BytesIO(verified_bytes(split, manifest["split_sha256"], "Frozen split artifact changed")) as stream,
          np.load(stream, allow_pickle=False) as frozen):
        if not np.array_equal(duplicates, frozen["duplicates"]) or any(
            not np.array_equal(indices, frozen[part]) for part, indices in roles.items()
        ):
            raise ValueError("Reconstructed eligible rows differ from the frozen split")
    features = build_features(frame)
    final = roles["final"]
    outputs = {}
    for name, entry in manifest["benchmarks"].items():
        artifact = output / entry["artifact"]
        if artifact.parent != output or sha256(artifact) != entry["artifact_sha256"]:
            raise ValueError(f"Frozen artifact does not match {name}")
        if "native_catboost" in entry:
            native = output / entry["native_catboost"]["artifact"]
            if native.parent != output or sha256(native) != entry["native_catboost"]["sha256"]:
                raise ValueError("Frozen native CatBoost bytes changed")
        scores = output / entry["scores"]
        mismatch = f"Frozen scores do not match {name}"
        if scores.parent != output:
            raise ValueError(mismatch)
        with BytesIO(verified_bytes(scores, entry["scores_sha256"], mismatch)) as stream:
            vector = np.load(stream, allow_pickle=False)
        if vector.shape != (len(final),) or not np.isfinite(vector).all() or not np.all((vector >= 0) & (vector <= 1)):
            raise ValueError(f"Unusable frozen scores for {name}")
        outputs[name] = vector
    write_json(output / "final-label-access.json", {"opened_utc": timestamp(), "freeze_sha256": expected_freeze,
                                                    "all_splits_and_scores_verified": True})
    outcomes = read_outcomes(snapshot)
    del snapshot
    expected_record_count = len(frame)
    if len(outcomes) != expected_record_count:
        raise ValueError("Final labels do not align exactly with the source")
    labels, scenario = (outcomes[column].to_numpy()[final] for column in ("TX_FRAUD", "TX_FRAUD_SCENARIO"))
    days, seconds, row_ids, customers, amounts = (frame[column].to_numpy()[final] for column in (
        "TX_TIME_DAYS", "TX_TIME_SECONDS", "TRANSACTION_ID", "CUSTOMER_ID", "TX_AMOUNT"))
    results, queues, thresholds = {}, {}, {}
    outputs["amount_first"] = amounts
    outputs["relative_amount_first"] = features["relative_amount_7d"].to_numpy()[final]
    for name, values in outputs.items():
        entry = manifest["benchmarks"].get(name, {})
        result, selected, masks = evaluate_arm(labels, values, amounts, days, seconds, row_ids, customers,
                                              thresholds=entry.get("thresholds"), calibrated=entry.get("calibrated", False))
        result["daily_50_scenarios"] = {str(code): {"eligible_fraud": int((scenario == code).sum()),
                                                  "fraud_found": int((selected & (scenario == code)).sum())}
                                          for code in (1, 2, 3)}
        results[name], queues[name], thresholds[name] = result, selected, masks
    comparisons = {"B_random_oversampling": (thresholds["logistic-b"], thresholds["logistic-b-ros"]),
                   "B_numeric_smote": (thresholds["logistic-b"], thresholds["logistic-b-smote"]),
                   "E_random_oversampling_1701": (thresholds["logistic-e"], thresholds["logistic-e-ros"]),
                   **{f"E_random_oversampling_{seed}": (thresholds[f"logistic-e-none-{seed}"],
                                                           thresholds[f"logistic-e-ros-{seed}"]) for seed in (1703, 1704)}}
    with (output / "evaluation-predictions.npz").open("xb") as stream:
        np.savez_compressed(stream, row_ids=row_ids, days=days, labels=labels, scenario=scenario, **outputs)
    summary = {"context": context, "freeze_sha256": expected_freeze, "final_days": [int(days.min()), int(days.max())],
               "final_rows": len(final), "final_fraud_labels": int(labels.sum()),
               "data_scope": "synthetic Handbook transaction simulation",
               "random_daily_capacity": {str(k): random_expectation(labels, days, amounts, k) for k in CAPACITIES},
               "random_daily_0_5_percent": random_expectation(labels, days, amounts, np.unique(days, return_counts=True)[1] * 50 // 10_000),
               "treatment_and_ablation_uncertainty": paired_intervals(labels, days, comparisons,
                                                                       queues["logistic-e"], queues["logistic-b"]),
               "arms": results, "private_prediction_sha256": sha256(output / "evaluation-predictions.npz"),
               "completed_utc": timestamp(), **_memory(kernel)}
    write_json(output / "evaluation.json", summary)
    write_json(output / "source-audit.json", audit(frame, outcomes, features, source_sha256=context["source_sha256"],
                                                   source_bytes=context["source_bytes"]))
    print("evaluation_sha256", sha256(output / "evaluation.json"), flush=True)


def run_stage(command, args):
    if command == "freeze":
        output = validate_new_output(args.output, allowed_root=EVIDENCE_ROOT)
        output.mkdir(parents=True, exist_ok=False)
    else:
        output = args.output.resolve(strict=True)
        validate_new_output(output / "evaluation.json", allowed_root=EVIDENCE_ROOT)
    log_path = validate_new_output(output / f"{command}-console.txt", allowed_root=EVIDENCE_ROOT)
    kernel = _winapi()
    name = f"Local\\HandbookFraudBenchmark-{uuid.uuid4().hex}"
    job, affinity = _job(kernel, name)
    start = time.monotonic()
    stage_status = "failed"
    extra = ["--freeze-sha256", args.freeze_sha256] if command == "evaluate" else []
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    environment = {**os.environ, **dict.fromkeys(NATIVE_THREAD_VARS, "1"), "PYTHONUNBUFFERED": "1",
                   "HANDBOOK_RUN_SOURCE_REVISION": revision}
    command_line = [sys.executable, "-B", "-m", "scripts.handbook_benchmark", command, "--source", str(args.source.resolve()),
                    "--source-sha256", args.source_sha256, "--output", str(output), "--worker-job", name, *extra]
    try:
        with log_path.open("xb") as log:
            process = subprocess.Popen(command_line, env=environment, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                if _disk(output) >= DISK_LIMIT or time.monotonic() - start >= WALL_LIMIT:
                    kernel.TerminateJobObject(job, 9)
                    process.wait(timeout=15)
                    raise RuntimeError("Declared runtime or disk budget reached; partial evidence preserved")
                time.sleep(0.5)
            if process.returncode:
                raise RuntimeError(f"{command} exited {process.returncode}. See {log_path}")
        stage_status = "complete"
    finally:
        kernel.CloseHandle(job)
        write_json(output / f"{command}-run.json", {"status": stage_status, "completed_utc": timestamp(),
                   "wall_seconds": time.monotonic() - start, "affinity": affinity, "worker_count": 1,
                   "memory_limit_bytes": MEMORY_LIMIT, "disk_limit_bytes": DISK_LIMIT, "wall_limit_seconds": WALL_LIMIT,
                   "output_bytes": _disk(output)})
    print(log_path.read_text(encoding="utf-8", errors="replace"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    for name in ("freeze", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--source", type=Path, required=True)
        command.add_argument("--source-sha256", required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--worker-job", help=argparse.SUPPRESS)
        if name == "evaluate":
            command.add_argument("--freeze-sha256", required=True)
    args = parser.parse_args()
    if args.worker_job:
        kernel = _winapi()
        _join_job(kernel, args.worker_job)
        if args.command == "freeze":
            freeze(args.source, args.source_sha256, args.output, kernel)
        else:
            evaluate(args.source, args.source_sha256, args.output, args.freeze_sha256, kernel)
    else:
        run_stage(args.command, args)


if __name__ == "__main__":
    main()
