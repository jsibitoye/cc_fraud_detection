"""Run the bounded M2a timing matrix on generated development records only."""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from scripts.output_guard import validate_new_output


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_ROOT = ROOT.with_name("cc_fraud_detection_evidence")
MEMORY_LIMIT = 8 * 1024**3
DISK_LIMIT = 5 * 1024**3
MAX_REPORT = 128 * 1024
WALL_LIMIT = 30 * 60
CHECKPOINT_AT = 25 * 60
MONITOR_INTERVAL = 0.25
WORKER_CUTOFF = CHECKPOINT_AT - 1
SPLIT_SEED = 1701
FIT_SEED = 1702
DATA_SEED = 1703
FAMILIES = ("logistic", "tree", "forest", "xgboost", "catboost")
ARM_NAMES = ("unweighted", "smote")
FEATURES = ("D", "C")
CELL_COUNT = len(FEATURES) * len(FAMILIES) * len(ARM_NAMES)
NATIVE_THREAD_VARS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
)
DISTRIBUTIONS = ("numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "catboost", "threadpoolctl")


class BasicLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
        ("flags", wintypes.DWORD), ("minimum_ws", ctypes.c_size_t), ("maximum_ws", ctypes.c_size_t),
        ("process_count", wintypes.DWORD), ("affinity", ctypes.c_size_t),
        ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD),
    ]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("basic", BasicLimits), ("io_counters", ctypes.c_uint64 * 6),
        ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t),
    ]


class ProcessMemory(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("page_faults", wintypes.DWORD),
        ("peak_ws", ctypes.c_size_t), ("current_ws", ctypes.c_size_t),
        ("pools", ctypes.c_size_t * 4), ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t),
    ]


def _winapi():
    if os.name != "nt":
        raise OSError("The timing pilot requires Windows Job Object resource enforcement")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    signature = {
        "GetCurrentProcess": ([], wintypes.HANDLE),
        "GetProcessAffinityMask": ([wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)], wintypes.BOOL),
        "CreateJobObjectW": ([wintypes.LPVOID, wintypes.LPCWSTR], wintypes.HANDLE),
        "OpenJobObjectW": ([wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
        "AssignProcessToJobObject": ([wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
        "SetInformationJobObject": ([wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD], wintypes.BOOL),
        "QueryInformationJobObject": ([wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID], wintypes.BOOL),
        "SetProcessWorkingSetSizeEx": ([wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD], wintypes.BOOL),
        "GetProcessWorkingSetSizeEx": ([wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
        "K32GetProcessMemoryInfo": ([wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD], wintypes.BOOL),
        "TerminateJobObject": ([wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
        "CloseHandle": ([wintypes.HANDLE], wintypes.BOOL),
    }
    for name, (args, result) in signature.items():
        method = getattr(kernel, name)
        method.argtypes = args
        method.restype = result
    return kernel


def _check(result):
    if not result:
        raise ctypes.WinError(ctypes.get_last_error())
    return result


def _job(kernel, name):
    current, system = ctypes.c_size_t(), ctypes.c_size_t()
    _check(kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(current), ctypes.byref(system)))
    affinity = current.value & -current.value
    limits = ExtendedLimits()
    limits.basic.flags = 0x0008 | 0x0010 | 0x0200 | 0x2000  # count, affinity, commit and kill on close
    limits.basic.process_count = 1
    limits.basic.affinity = affinity
    limits.job_memory = MEMORY_LIMIT
    handle = _check(kernel.CreateJobObjectW(None, name))
    try:
        _check(kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
    except OSError:
        kernel.CloseHandle(handle)
        raise
    return handle, affinity


def _join_job(kernel, name):
    handle = _check(kernel.OpenJobObjectW(1 | 4, False, name))  # assign-process and query access
    try:
        process = kernel.GetCurrentProcess()
        _check(kernel.AssignProcessToJobObject(handle, process))
        _check(kernel.SetProcessWorkingSetSizeEx(process, 64 * 1024, MEMORY_LIMIT, 4))
        minimum, maximum, flags = ctypes.c_size_t(), ctypes.c_size_t(), wintypes.DWORD()
        _check(kernel.GetProcessWorkingSetSizeEx(process, ctypes.byref(minimum), ctypes.byref(maximum), ctypes.byref(flags)))
        if not flags.value & 4 or not 0 < maximum.value <= MEMORY_LIMIT:
            raise OSError("The worker's hard working-set cap could not be verified")
        limits = ExtendedLimits()
        _check(kernel.QueryInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits), None))
        if (limits.basic.process_count != 1 or limits.basic.affinity.bit_count() != 1
                or limits.job_memory != MEMORY_LIMIT or limits.basic.flags & 0x0218 != 0x0218):
            raise OSError("The job's one-worker, CPU affinity and commit limits could not be verified")
    finally:
        kernel.CloseHandle(handle)


def _memory(kernel):
    counters = ProcessMemory(size=ctypes.sizeof(ProcessMemory))
    _check(kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.size))
    return {"working_set_bytes": counters.current_ws, "peak_working_set_through_cell_bytes": counters.peak_ws}


def _disk(path):
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _write_report(path, value):
    data = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if len(data) > MAX_REPORT or _disk(path.parent) + len(data) > DISK_LIMIT:
        raise OSError("Pilot evidence exceeds the disk budget")
    destination = path.with_suffix(".partial")
    with destination.open("xb") as stream:
        stream.write(data)
    try:
        if os.name == "nt":
            os.rename(destination, path)
        else:
            os.link(destination, path)
    finally:
        destination.unlink(missing_ok=True)


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _cohort(rows):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(DATA_SEED)
    groups = np.repeat(np.arange(rows // 10), 10)
    group_tendency = rng.normal(0, 0.55, rows // 10)[groups]
    log_amount = rng.normal(4.25, 0.85, rows) + group_tendency
    merchant_risk = rng.beta(2, 4, rows).round(4)
    card_risk = rng.beta(2, 5, rows).round(4)
    hour = rng.integers(0, 24, rows)
    labels = (rng.random(rows) < 1 / (1 + np.exp(-(
        -2.9 + 0.55 * (log_amount - 4.25) + 1.2 * merchant_risk + 0.8 * card_risk
        + 0.4 * (hour < 6) + group_tendency
    )))).astype(int)
    frame = pd.DataFrame({
        "Amount": np.exp(log_amount).round(2), "Hour": hour,
        "Category": np.char.add("category-", rng.integers(0, 12, rows).astype(str)),
        "CardType": np.char.add("product-", rng.integers(0, 5, rows).astype(str)),
        "MerchantRisk": merchant_risk, "CardRisk": card_risk,
    })
    return frame, labels, groups


def _partition(groups, labels):
    import numpy as np
    from sklearn.model_selection import GroupKFold

    shuffled = np.random.default_rng(SPLIT_SEED).permutation(np.unique(groups))
    n_fit, n_calibration = len(shuffled) * 70 // 100, len(shuffled) * 15 // 100
    result = {
        "fit": np.flatnonzero(np.isin(groups, shuffled[:n_fit])),
        "calibration": np.flatnonzero(np.isin(groups, shuffled[n_fit:n_fit + n_calibration])),
        "validation": np.flatnonzero(np.isin(groups, shuffled[n_fit + n_calibration:])),
    }
    fit = result["fit"]
    folds = [(fit[train], fit[check]) for train, check in
             GroupKFold(n_splits=2, shuffle=True, random_state=SPLIT_SEED).split(fit, groups=groups[fit])]
    partition_group_sets = [set(groups[index]) for index in result.values()]
    if sum(map(len, partition_group_sets)) != len(set.union(*partition_group_sets)):
        raise ValueError("Group overlap between fit, calibration and validation")
    for train, check in folds:
        if set(groups[train]) & set(groups[check]) or set(train) | set(check) != set(fit):
            raise ValueError("Group or fit containment check failed for a training fold")
    for index in (*result.values(), *(item for fold in folds for item in fold)):
        positives = int(labels[index].sum())
        negatives = len(index) - positives
        if min(positives, negatives) < 6 or 2 * positives >= negatives:
            raise ValueError("Synthetic partition lacks the class support required for the SMOTE target")
    return result, folds


def _estimator(family):
    from catboost import CatBoostClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    options = {
        "logistic": (LogisticRegression, dict(C=1, solver="lbfgs", max_iter=1000, random_state=FIT_SEED)),
        "tree": (DecisionTreeClassifier, dict(max_depth=6, min_samples_leaf=8, random_state=FIT_SEED)),
        "forest": (RandomForestClassifier, dict(n_estimators=40, max_depth=8, min_samples_leaf=4,
                                                max_features="sqrt", random_state=FIT_SEED, n_jobs=1)),
        "xgboost": (XGBClassifier, dict(n_estimators=50, max_depth=3, learning_rate=0.1, tree_method="hist",
                                       random_state=FIT_SEED, n_jobs=1, device="cpu")),
        "catboost": (CatBoostClassifier, dict(iterations=50, depth=4, learning_rate=0.1, l2_leaf_reg=3,
                                            border_count=64, random_seed=FIT_SEED, task_type="CPU",
                                            thread_count=1, allow_writing_files=False, verbose=False)),
    }
    constructor, parameters = options[family]
    return constructor(**parameters)


def _fit(frame, labels, index, family, arm):
    from imblearn.over_sampling import SMOTE
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    categoricals = ["Category", "CardType"]
    numbers = [name for name in frame.columns if name not in categoricals]
    transformer = ColumnTransformer([
        ("numeric", StandardScaler(), numbers),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categoricals),
    ])
    encoded = transformer.fit_transform(frame.iloc[index])
    training_labels = labels[index]
    original_rows = len(training_labels)
    if arm == "smote":
        encoded, training_labels = SMOTE(sampling_strategy=0.5, random_state=FIT_SEED).fit_resample(encoded, training_labels)
    added = encoded[original_rows:, len(numbers):]
    sampling = {
        "original_rows": original_rows,
        "fitted_rows": len(training_labels),
        "fitted_positive_rows": int(training_labels.sum()),
        "synthetic_rows_with_fractional_category": int(np.any((added > 0) & (added < 1), axis=1).sum()),
    }
    model = _estimator(family).fit(encoded, training_labels)
    return transformer, model, sampling


def _positive_scores(model, values):
    import numpy as np

    classes = list(model.classes_)
    if sorted(classes) != [0, 1]:
        raise ValueError("Pilot estimator did not expose classes 0 and 1")
    scores = model.predict_proba(values)[:, classes.index(1)]
    if scores.shape != (len(values),) or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Pilot estimator returned invalid probabilities")
    return scores


def _parameter(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _parameter(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_parameter(item) for item in value]
    return value


def _run_cell(frame, labels, partitions, folds, family, arm, progress):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, confusion_matrix

    for train, check in folds:
        transformer, model, sample = _fit(frame, labels, train, family, arm)
        progress["estimator_fits"] += 1
        _positive_scores(model, transformer.transform(frame.iloc[check]))
        progress["folds"].append({**sample, "check_rows": len(check)})
    transformer, model, sample = _fit(frame, labels, partitions["fit"], family, arm)
    progress["estimator_fits"] += 1
    progress["refit"] = sample
    calibration, validation = (partitions[name] for name in ("calibration", "validation"))
    raw_calibration = _positive_scores(model, transformer.transform(frame.iloc[calibration]))
    raw_validation = _positive_scores(model, transformer.transform(frame.iloc[validation]))
    calibrator = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000, random_state=FIT_SEED)
    calibrator.fit(raw_calibration.reshape(-1, 1), labels[calibration])
    progress["calibrator_fits"] += 1
    scores = _positive_scores(calibrator, raw_validation.reshape(-1, 1))
    validation_labels = labels[validation]
    progress["validation_mechanics"] = {
        "rows": len(scores), "fixed_threshold": 0.5,
        "confusion_matrix": confusion_matrix(validation_labels, scores >= 0.5, labels=[0, 1]).tolist(),
        "brier_raw": float(brier_score_loss(validation_labels, raw_validation)),
        "brier_calibrated": float(brier_score_loss(validation_labels, scores)),
        "ordered_score_digest": hashlib.sha256(np.asarray(scores, dtype="<f8").tobytes()).hexdigest(),
    }
    params = model.get_params()
    if family == "catboost":
        params = {**model.get_all_params(), **params}
    progress["estimator_parameters"] = _parameter(params)
    progress["calibrator_parameters"] = _parameter(calibrator.get_params())


def _worker(output, rows, job, checkpoint, probe_only):
    validate_new_output(output / ("enforcement.json" if probe_only else "cohort.json"), allowed_root=EVIDENCE_ROOT)
    kernel = _winapi()
    _join_job(kernel, job)
    if probe_only:
        _write_report(output / "enforcement.json", {"status": "verified", "worker_pid": os.getpid(), **_memory(kernel)})
        return 0

    from threadpoolctl import threadpool_info, threadpool_limits

    frame, labels, groups = _cohort(rows)
    partitions, folds = _partition(groups, labels)
    dataset = frame.assign(group=groups, label=labels).to_csv(index=False, float_format="%.17g", lineterminator="\n")
    assignment = {name: index.tolist() for name, index in partitions.items()}
    assignment["folds"] = [[train.tolist(), check.tolist()] for train, check in folds]
    metadata = {
        "fixture": "FIRST-PARTY SYNTHETIC | timing and mechanics only",
        "risk_features": "Generated nonlinear inputs preceding labels; operational provenance is synthetic only",
        "dataset_sha256": hashlib.sha256(dataset.encode()).hexdigest(),
        "split_sha256": hashlib.sha256(json.dumps(assignment, separators=(",", ":")).encode()).hexdigest(),
        "seeds": {"data": DATA_SEED, "split": SPLIT_SEED, "fit": FIT_SEED},
        "partitions": {name: {"rows": len(index), "positives": int(labels[index].sum()),
                              "groups": len(set(groups[index]))} for name, index in partitions.items()},
        "python": sys.version.split()[0], "packages": {name: version(name) for name in DISTRIBUTIONS},
        "features": {"D": list(frame.columns[:-2]), "C": list(frame.columns)},
        "holdout_accessed": False,
    }
    _write_report(output / "cohort.json", metadata)
    outcomes = []
    # Load all participating libraries before applying limits to their native pools.
    for family in FAMILIES:
        _estimator(family)
    with threadpool_limits(limits=1):
        if any(pool["num_threads"] != 1 for pool in threadpool_info()):
            raise OSError("Could not constrain a native thread pool to one thread")
        for features, family, arm in product(FEATURES, FAMILIES, ARM_NAMES):
            if time.monotonic() >= checkpoint:
                break
            wall_start, cpu_start = time.monotonic(), time.process_time()
            cell = {"features": features, "family": family, "arm": arm, "status": "failed", "folds": [],
                    "estimator_fits": 0, "calibrator_fits": 0}
            name = f"{features}-{family}-{arm}"
            try:
                _run_cell(frame[metadata["features"][features]], labels, partitions, folds, family, arm, cell)
                cell["status"] = "passed"
            except Exception as error:
                cell["failure"] = {"type": type(error).__name__, "message": str(error)[:1200]}
            cell.update(**_memory(kernel), wall_seconds=time.monotonic() - wall_start,
                        cpu_seconds=time.process_time() - cpu_start, disk_bytes_before_checkpoint=_disk(output))
            _write_report(output / f"{name}.json", cell)
            outcomes.append({"cell": name, **{key: cell[key] for key in
                              ("status", "estimator_fits", "calibrator_fits", "wall_seconds", "cpu_seconds")}})
        pools = [{key: value for key, value in pool.items() if key != "filepath"} for pool in threadpool_info()]
    passed = sum(item["status"] == "passed" for item in outcomes)
    _write_report(output / "summary.json", {
        "expected_cells": CELL_COUNT, "started_cells": len(outcomes), "passed_cells": passed,
        "outcomes": outcomes, "native_threadpools": pools, **_memory(kernel), "finished_utc": _timestamp(),
    })
    return 0 if passed == CELL_COUNT else 2


def _launch(output, rows, probe_only):
    output = validate_new_output(output, allowed_root=EVIDENCE_ROOT)
    output.mkdir(exist_ok=False)
    start = time.monotonic()
    result = {"status": "failed", "started_utc": _timestamp(), "rows": rows,
              "wall_limit_seconds": WALL_LIMIT, "checkpoint_after_seconds": CHECKPOINT_AT,
              "worker_cutoff_after_seconds": WORKER_CUTOFF,
              "memory_limit_bytes": MEMORY_LIMIT, "disk_limit_bytes": DISK_LIMIT}
    job = None
    try:
        kernel = _winapi()
        name = f"Local\\CCFraudTiming-{uuid.uuid4().hex}"
        job, affinity = _job(kernel, name)
        result.update(
            revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
            runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            cpu_affinity_mask=affinity,
        )
        _write_report(output / "launch.json", result)
        env = {**os.environ, **dict.fromkeys(NATIVE_THREAD_VARS, "1"), "PYTHONDONTWRITEBYTECODE": "1",
               "TEMP": str(output), "TMP": str(output), "MPLCONFIGDIR": str(output)}
        command = [sys.executable, "-B", "-m", "scripts.run_synthetic_timing_pilot", "--output", str(output),
                   "--rows", str(rows), "--worker-job", name, "--checkpoint", str(start + WORKER_CUTOFF)]
        if probe_only:
            command.append("--check-enforcement")
        proc = subprocess.Popen(command, cwd=ROOT, env=env)
        while proc.poll() is None:
            elapsed = time.monotonic() - start
            if elapsed >= WORKER_CUTOFF or _disk(output) >= DISK_LIMIT:
                _check(kernel.TerminateJobObject(job, 1))
                proc.kill()
                result["status"] = "final_checkpoint_cutoff" if elapsed >= WORKER_CUTOFF else "disk_limit_stop"
                break
            try:
                proc.wait(timeout=MONITOR_INTERVAL)
            except subprocess.TimeoutExpired:
                continue
        result["worker_exit"] = proc.wait()
        if result["worker_exit"] == 0:
            result["status"] = "passed"
        limits = ExtendedLimits()
        _check(kernel.QueryInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits), None))
        result["peak_job_commit_bytes"] = limits.peak_job_memory
    except (OSError, subprocess.CalledProcessError) as error:
        result["failure"] = str(error)
    finally:
        if job is not None:
            kernel.CloseHandle(job)
        result.update(wall_seconds=time.monotonic() - start, disk_bytes_before_receipt=_disk(output), finished_utc=_timestamp())
        _write_report(output / "receipt.json", result)
    print(json.dumps({"status": result["status"], "output": str(output), "wall_seconds": result["wall_seconds"]}))
    return 0 if result["status"] == "passed" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory under the private evidence root")
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--check-enforcement", action="store_true", help="Verify limits without generating data or fitting")
    parser.add_argument("--worker-job", help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint", type=float, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if not 400 <= arguments.rows <= 10_000 or arguments.rows % 200:
        parser.error("Rows must be a multiple of 200 between 400 and 10,000")
    try:
        if arguments.worker_job is not None:
            return _worker(arguments.output, arguments.rows, arguments.worker_job,
                           arguments.checkpoint, arguments.check_enforcement)
        return _launch(arguments.output, arguments.rows, arguments.check_enforcement)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Synthetic timing pilot stopped: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
