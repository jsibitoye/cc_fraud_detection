"""Bounded M1a software verification and historical compatibility probe.

Only allowlisted local evidence is deserialized after hash verification. No
trained artifact is created or promoted. Reconstructed medians do not establish
the original training state or validate incomplete-record fraud performance.
"""
from __future__ import annotations

import argparse
import ast
import ctypes
from functools import partial
from hashlib import sha256 as hash_bytes
from io import BytesIO
import json
from pathlib import Path
import sys
import subprocess
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from research_pipeline.catboost_v2 import FittedCatBoostModelV2, FittedCatBoostPreprocessorV2
from scripts.preserve_baseline import sha256, verify

AUTHORIZED_BASELINE_DIFFERENCES = [
    "CHANGED predict.py", "CHANGED scripts/compare_experiment_results.py", "CHANGED scripts/ml_pipeline_core.py",
    "CHANGED scripts/run_experiments_standard.py", "CHANGED scripts/run_full_post_training_pipeline.py",
    "CHANGED scripts/tune_thresholds.py",
]
RECOVERY_ROOT = ROOT.parent / "cc_fraud_detection_evidence" / "baseline-c8de58f-20261112"


class EvidenceResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.outcomes = {}

    def addSuccess(self, test):
        super().addSuccess(test)
        self.outcomes[test.id()] = "PASSED"

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.outcomes[test.id()] = "FAILED"

    def addError(self, test, err):
        super().addError(test, err)
        self.outcomes[test.id()] = "ERROR"

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.outcomes[test.id()] = "SKIPPED"

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self.outcomes[test.id()] = "EXPECTED_FAILURE"

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self.outcomes[test.id()] = "UNEXPECTED_SUCCESS"

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            outcome = "FAILED" if issubclass(err[0], test.failureException) else "ERROR"
            self.outcomes[subtest.id()] = outcome
            if self.outcomes.get(test.id()) != "ERROR":
                self.outcomes[test.id()] = outcome

    def is_acceptable(self):
        return self.testsRun > 0 and self.wasSuccessful() and not self.skipped and not self.expectedFailures

    def issues(self):
        return {
            "failures": [(test.id(), message) for test, message in self.failures + self.errors],
            "skips": [(test.id(), reason) for test, reason in self.skipped],
            "expected_failures": [(test.id(), message) for test, message in self.expectedFailures],
            "unexpected_successes": [test.id() for test in self.unexpectedSuccesses],
        }


def repository_state():
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT)
    return revision, bool(status.strip())


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def peak_working_set_bytes():
    if sys.platform != "win32":
        return None

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage"
            )
        ]
    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = ctypes.c_void_p
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryCounters), ctypes.c_ulong]
    if not get_memory(handle(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.PeakWorkingSetSize


def exact_feature_comparison(historical, candidate):
    """Assert exact values/order, separately disclosing storage differences."""
    if historical.shape != candidate.shape or not historical.columns.equals(candidate.columns) or not historical.index.equals(candidate.index):
        pd.testing.assert_frame_equal(historical, candidate, check_dtype=False, check_exact=True)
    differences = {}
    for column in historical:
        if pd.api.types.is_numeric_dtype(historical[column]) and pd.api.types.is_numeric_dtype(candidate[column]):
            left, right = historical[column].to_numpy(), candidate[column].to_numpy()
            equal = (left == right) | (pd.isna(left) & pd.isna(right))
            with np.errstate(over="ignore", invalid="ignore"):
                absolute = np.abs(left.astype(float) - right.astype(float))
            absolute = absolute[~pd.isna(absolute)]
            differences[column] = {
                "mismatch_count": int(np.count_nonzero(~equal)),
                "maximum_absolute_difference": float(absolute.max()) if len(absolute) else 0.,
            }
    result = {"check_exact": True, "check_dtype": False, "numeric_columns": differences,
              "numeric_mismatch_count": sum(item["mismatch_count"] for item in differences.values())}
    try:
        pd.testing.assert_frame_equal(historical, candidate, check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise AssertionError("Exact feature comparison failed: " + json.dumps(result) + "\n" + str(error)) from error
    return result


def integration(manifest):
    entries = {entry["path"]: entry for entry in manifest["files"]}
    paths = (
        "data/dataset_v3.csv",
        "results_standard_research_clean/v3/catboost_model.joblib",
        "results_standard_research_clean/v3/CatBoost_test_predictions.csv",
    )
    for path in (paths[0], paths[2]):
        if sha256(ROOT / path) != entries[path]["sha256"]:
            raise RuntimeError(f"Historical compatibility input changed: {path}")
    model_entry = entries[paths[1]]
    with (ROOT / paths[1]).open("rb") as stream:
        verified_model = stream.read(model_entry["size"] + 1)
    if len(verified_model) != model_entry["size"] or hash_bytes(verified_model).hexdigest() != model_entry["sha256"]:
        raise RuntimeError(f"Historical compatibility input changed: {paths[1]}")
    # Explicit compatibility import for the known legacy pickle only. The new
    # v2 fixture serialization test does not use this path injection.
    sys.path.insert(0, str(ROOT / "scripts"))
    from ml_pipeline_core import prepare_features, _prepare_catboost_data
    historical = joblib.load(BytesIO(verified_model))
    del verified_model
    data = pd.read_csv(ROOT / paths[0])
    X, y = prepare_features(data)
    trainval, test = train_test_split(np.arange(len(data)), test_size=.2, random_state=42, stratify=y)
    train, validation = train_test_split(trainval, test_size=.25, random_state=42, stratify=y.iloc[trainval])
    processor = FittedCatBoostPreprocessorV2().fit(X.iloc[train])
    candidate = FittedCatBoostModelV2(processor, historical.model)
    frozen = dict(processor.source_medians_)
    frozen_amounts = processor.feature_engineer_.sorted_amounts_.copy()
    saved = pd.read_csv(ROOT / paths[2], float_precision="round_trip")
    assert data.iloc[test]["TransactionID"].astype(str).tolist() == saved["transaction_id"].astype(str).tolist()
    X_test = X.iloc[test]
    old_frame = _prepare_catboost_data(historical.feature_engineer.transform(X_test))
    new_frame = processor.transform(X_test)
    feature_comparison = exact_feature_comparison(old_frame, new_frame)
    dtype_differences = {col: {"historical": str(old_frame[col].dtype), "candidate": str(new_frame[col].dtype)}
                         for col in old_frame if old_frame[col].dtype != new_frame[col].dtype}
    categorical_positions = [i for i, col in enumerate(new_frame.columns) if col in processor.categorical_columns_]
    assert categorical_positions == historical.model.get_cat_feature_indices()
    assert list(new_frame.columns) == historical.model.feature_names_
    # Control native thread count without changing the preserved classifier or
    # the legacy preprocessing method; these patches are in-memory and scoped.
    proba = partial(historical.model.predict_proba, thread_count=1)
    labels = partial(historical.model.predict, thread_count=1)
    with patch.object(historical.model, "predict_proba", proba), patch.object(historical.model, "predict", labels):
        historical_proba = historical.predict_proba(X_test)[:, 1]
        historical_labels = np.asarray(historical.predict(X_test)).reshape(-1)
        candidate_proba = candidate.predict_proba(X_test)[:, 1]
        candidate_labels = np.asarray(candidate.predict(X_test)).reshape(-1)
        np.testing.assert_array_equal(candidate_labels, historical_labels)
        np.testing.assert_array_equal(historical_labels, saved["y_pred"])
        np.testing.assert_allclose(candidate_proba, historical_proba, atol=1e-12, rtol=0)
        np.testing.assert_allclose(historical_proba, saved["y_proba"], atol=1e-12, rtol=0)
        missing_errors = {}
        for col in ("CardRisk", "MerchantRisk", "Amount"):
            missing = X_test.iloc[:200].copy()
            missing[col] = np.nan
            companions = X_test.iloc[200:400].copy()
            together = pd.concat([missing, companions], ignore_index=True)
            a = candidate.predict_proba(missing)[:, 1]
            b = candidate.predict_proba(together)[:len(missing), 1]
            singles = np.array([candidate.predict_proba(missing.iloc[[i]])[0, 1] for i in range(16)])
            np.testing.assert_allclose(a, b, atol=1e-15, rtol=0)
            np.testing.assert_allclose(a[:16], singles, atol=1e-15, rtol=0)
            missing_errors[col] = float(max(np.max(np.abs(a - b)), np.max(np.abs(a[:16] - singles))))
    assert processor.source_medians_ == frozen
    np.testing.assert_array_equal(processor.feature_engineer_.sorted_amounts_, frozen_amounts)
    return {
        "scope": "Complete-row compatibility of a temporary in-memory wrapper; NOT model validation or retraining",
        "train_rows_for_reconstructed_state": len(train),
        "validation_rows_not_used_for_fit": len(validation),
        "test_rows": len(test),
        "complete_feature_values_and_column_order_equal": True,
        "feature_comparison": feature_comparison,
        "categorical_positions_equal": categorical_positions,
        "dtype_differences": dtype_differences,
        "candidate_historical_label_mismatches": int(np.sum(candidate_labels != historical_labels)),
        "historical_saved_label_mismatches": int(np.sum(historical_labels != saved["y_pred"].to_numpy())),
        "candidate_historical_max_probability_difference": float(np.max(np.abs(candidate_proba - historical_proba))),
        "historical_saved_max_probability_difference": float(np.max(np.abs(historical_proba - saved["y_proba"].to_numpy()))),
        "missing_cell_batch_max_differences": missing_errors,
        "input_sha256": {path: entries[path]["sha256"] for path in paths},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true", help="Record a development run instead of exact-commit evidence")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing verification report")
    started = time.monotonic()
    revision, dirty = repository_state()
    report_context = {
        "milestone": "M1a-closeout",
        "tested_revision": revision,
        "tracked_changes_at_test_start": dirty,
        "verification_mode": "development" if args.allow_dirty else "exact-commit",
    }
    if dirty and not args.allow_dirty:
        write_report(args.output, {
            **report_context, "status": "BLOCKED", "exact_commit_verified": False,
            "reason": "Exact-commit verification requires a clean tracked tree",
            "integration_and_preservation": "NOT RUN because tracked changes were present",
        })
        print("Exact-commit verification requires a clean tracked tree", file=sys.stderr)
        return 1
    with threadpool_limits(limits=1):
        suite = unittest.TestSuite()
        for pattern in ("test_catboost_v2.py", "test_output_guards.py", "test_evidence_preservation.py", "test_m1a_comparison.py"):
            suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=pattern))
        results = unittest.TextTestRunner(verbosity=2, resultclass=EvidenceResult).run(suite)
        historical = unittest.TextTestRunner(verbosity=2, resultclass=EvidenceResult).run(
            unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_historical_inference.py")
        )
        if not results.is_acceptable() or not historical.is_acceptable():
            write_report(args.output, {
                **report_context, "status": "FAILED", "exact_commit_verified": False,
                "tests_run": results.testsRun, "test_outcomes": results.outcomes, **results.issues(),
                "historical_characterizations": {"tests_run": historical.testsRun,
                                                   "outcomes": historical.outcomes, **historical.issues()},
                "integration_and_preservation": "NOT RUN because unit verification did not meet acceptance criteria",
            })
            return 1
        manifest = json.loads((ROOT / "evidence/baseline-c8de58f.json").read_text(encoding="utf-8"))
        compatibility = integration(manifest)
        changes = verify(ROOT, manifest)
        if changes != AUTHORIZED_BASELINE_DIFFERENCES:
            raise RuntimeError(f"Unexpected original evidence changes: {changes}")
        recovery_errors = verify(RECOVERY_ROOT, manifest)
        if recovery_errors:
            raise RuntimeError(f"Preserved baseline no longer matches: {recovery_errors}")
        original = RECOVERY_ROOT / "scripts/ml_pipeline_core.py"
        if sha256(original) != next(f["sha256"] for f in manifest["files"] if f["path"] == "scripts/ml_pipeline_core.py"):
            raise RuntimeError("Recovery copy of historical source changed")
        def definitions(path):
            return {n.name: ast.dump(n) for n in ast.parse(path.read_text(encoding="utf-8")).body
                    if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
        before, after = definitions(original), definitions(ROOT / "scripts/ml_pipeline_core.py")
        for name in ("CatBoostFeatureSafeModel", "_prepare_catboost_data", "LeakageSafeFeatureEngineer"):
            if before[name] != after[name]:
                raise RuntimeError(f"Legacy inference definition changed: {name}")
    elapsed = time.monotonic() - started
    memory = peak_working_set_bytes()
    child_memory = getattr(sys.modules.get("test_catboost_v2"), "SERIALIZATION_CHILD_PEAK_BYTES", None)
    conservative_memory = (memory or 0) + (child_memory or 0)
    if elapsed > 1800 or conservative_memory > 8 * 1024**3:
        raise RuntimeError(f"Verification exceeded its resource cap: {elapsed}s, {memory} bytes")
    end_revision, end_dirty = repository_state()
    if end_revision != revision or (end_dirty and not args.allow_dirty):
        write_report(args.output, {
            **report_context, "status": "FAILED", "exact_commit_verified": False,
            "revision_at_test_end": end_revision, "tracked_changes_at_test_end": end_dirty,
            "reason": "Repository revision or exact-commit cleanliness changed during verification",
            "test_outcomes": results.outcomes, "compatibility": compatibility,
        })
        return 1
    report = {
        **report_context, "status": "PASSED", "exact_commit_verified": not args.allow_dirty,
        "checkpoint_revision": "1862bb74433466201e76bb8f13ab96a56e9f4044",
        "revision_at_test_end": end_revision, "tracked_changes_at_test_end": end_dirty,
        "tests_run": results.testsRun,
        "passed": results.testsRun,
        "expected_failures": len(results.expectedFailures),
        "test_outcomes": results.outcomes,
        "historical_characterizations": {"tests_run": historical.testsRun, "outcomes": historical.outcomes,
                                         "open_defects": ["batch-dependent legacy CatBoost imputation", "legacy models_root ignored"],
                                         "meaning": "Positive assertions confirming known defects; not corrected-path acceptance"},
        "unexpected_failures": len(results.failures), "errors": len(results.errors),
        "skipped": len(results.skipped), "compatibility": compatibility,
        "baseline_files_checked": len(manifest["files"]),
        "intentional_original_code_changes": changes,
        "other_original_evidence_mismatches": 0,
        "recovery_files_checked": len(manifest["files"]), "recovery_mismatches": recovery_errors,
        "legacy_inference_definitions_unchanged": True,
        "wall_seconds": round(elapsed, 3), "worker_peak_working_set_bytes": memory,
        "serialization_child_peak_working_set_bytes": child_memory,
        "conservative_sum_of_worker_and_child_peaks_bytes": conservative_memory,
        "memory_measurement": "Observed Windows process peaks; their sum is conservative for these observed processes, not an OS-enforced memory ceiling",
        "research_training": "NOT RUN", "model_promotion": "NOT APPROVED",
        "fresh_dependency_environment": "NOT RUN; fresh process uses existing audited environment",
    }
    write_report(args.output, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
