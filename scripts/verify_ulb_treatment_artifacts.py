"""Verify scores from project-authored ULB models in an isolated research environment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import stat
from pathlib import Path
import sys
import zipfile

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.special import expit, logit
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from research_pipeline import ulb_benchmark
from research_pipeline.ulb_benchmark import _read_predictors, load_ulb
from research_pipeline.ulb_treatment_study import SOURCE_SHA256, name_for, write_json
from scripts.run_ulb_treatments import binding

# Independently encode the frozen treatment protocol, not the producer's
# mutable configuration. A shared omission or reordered feature list must
# not certify itself during replay. Keep the original producer bytes pinned.
ULB_FEATURES = tuple(f"V{i}" for i in range(1, 29)) + ("Amount",)
QUOTAS = (25, 50, 100, 200)
ARMS = tuple((family, treatment, "full", 1702)
             for family in ("logistic", "tree", "forest", "xgboost", "catboost")
             for treatment in ("unweighted", "weighted", "random_over", "random_under", "smote")) + tuple(
             (family, "unweighted", kind, 1702)
             for family in ("logistic", "catboost") for kind in ("amount", "engineered_amount")) + (
             ("logistic", "smote", "full", 1703), ("logistic", "smote", "full", 1704))


def _reparse_point(info):
    return bool(getattr(info, "st_file_attributes", 0)
                & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _open_artifact(path):
    """Reject linked and nonregular artifact leaves before reading their bytes."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or _reparse_point(info):
        raise ValueError(f"Not a regular artifact: {path.name}")

    def opener(name, flags):
        fd = os.open(name, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode) or _reparse_point(opened):
                raise ValueError(f"Not a regular artifact: {path.name}")
            if os.name == "posix" and not os.path.samestat(info, opened):
                raise ValueError(f"Artifact identity changed: {path.name}")
            return fd
        except BaseException:
            os.close(fd)
            raise

    return open(path, "rb", opener=opener)


def _verified_artifact(path, expected, limit):
    """Return the exact bounded bytes authenticated by the preceding digest."""
    with _open_artifact(path) as stream:
        payload = stream.read(limit + 1)
    if (len(payload) > limit or not isinstance(expected, str)
            or hashlib.sha256(payload).hexdigest() != expected.lower()):
        raise ValueError(f"Integrity check failed for {path.name}")
    return payload


def _verified_json(path, expected):
    """Decode only the verified producer record, rejecting ambiguous JSON."""
    payload = _verified_artifact(path, expected, 4 * 1024**2)

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate object member")
            result[key] = value
        return result

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("nonfinite number")
        return number

    try:
        result = json.loads(payload.decode("utf-8"), object_pairs_hook=unique_object,
                            parse_float=finite_float, parse_constant=finite_float)
        if not isinstance(result, dict):
            raise ValueError("expected object")
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid frozen JSON: {path.name}") from exc
    return result


def _validate_thresholds(policies):
    common = {"common_raw_0_50", "common_calibrated_0_50"}
    selected = {"validation_f1", "validation_fpr_0_001", "validation_fpr_0_01"}
    if (not isinstance(policies, dict) or set(policies) != common | selected
            or any(type(policies[key]) not in (int, float) or policies[key] != .5
                   for key in common)
            or any(value is not None and (type(value) not in (int, float)
                   or not 0 <= value <= 1) for key, value in policies.items() if key in selected)):
        raise ValueError("Invalid frozen threshold policy")


def _validate_calibration(value):
    """Match the two calibration records emitted by the frozen producer."""
    if not isinstance(value, dict):
        raise ValueError("Invalid frozen calibration")
    kind = value.get("kind")
    fields = {"kind", "slope", "intercept"}
    if kind == "intercept_only_nonpositive_slope":
        fields.add("fitted_slope")
    if (kind not in ("sigmoid", "intercept_only_nonpositive_slope") or set(value) != fields
            or any(type(value[key]) not in (int, float)
                   or not -sys.float_info.max <= value[key] <= sys.float_info.max
                   for key in fields - {"kind"})
            or (kind == "sigmoid" and value["slope"] <= 0)
            or (kind == "intercept_only_nonpositive_slope"
                and (value["slope"] != 0 or value["fitted_slope"] > 0))):
        raise ValueError("Invalid frozen calibration")


def _validate_replay_scores(values, expected):
    values = np.asarray(values)
    if (values.shape != expected.shape or values.dtype.kind != "f"
            or not np.isfinite(values).all() or np.any((values < 0) | (values > 1))):
        raise ValueError("Invalid replay score array")
    return values


def _directory_identity(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or _reparse_point(info):
        raise ValueError(f"Not a regular artifact directory: {path.name}")
    return info


def _check_directory_identity(path, expected):
    current = _directory_identity(path)
    if os.name == "posix" and not os.path.samestat(expected, current):
        raise ValueError(f"Artifact directory identity changed: {path.name}")


def _frozen_manifest(run, freeze_digest):
    identity = _directory_identity(run)
    final = _verified_json(run / "freeze.json", freeze_digest)
    _check_directory_identity(run, identity)
    expected_arms = {name_for(arm) for arm in ARMS}
    if not isinstance(final.get("arms"), dict) or set(final["arms"]) != expected_arms:
        raise ValueError("Frozen arm membership differs from the replay protocol")
    return final, identity


def _arm_receipt(run, final, arm):
    name = name_for(arm)
    checkpoint = run / name
    identity = _directory_identity(checkpoint)
    receipt = _verified_json(checkpoint / "checkpoint.json", final["arms"][name])
    if receipt["arm"] != list(arm) or receipt["binding"] != final["binding"]:
        raise ValueError("An existing checkpoint belongs to a different arm or study")
    expected_columns = (list(ULB_FEATURES) if arm[2] == "full" else ["Amount"]
                        if arm[2] == "amount" else ["Amount", "log1p_Amount", "fit_Amount_ecdf"])
    if receipt.get("preprocessing_columns") != expected_columns:
        raise ValueError("Invalid frozen preprocessing columns")
    _validate_thresholds(receipt.get("thresholds"))
    _validate_calibration(receipt.get("calibration"))
    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != {"model.joblib", "scores.npz"}:
        raise ValueError("Invalid frozen artifact membership")
    return checkpoint, identity, receipt, artifacts


def _check_model_size(receipt, size):
    if type(receipt.get("artifact_size_bytes")) is not int or receipt["artifact_size_bytes"] != size:
        raise ValueError("Invalid frozen model size")


def _arm_snapshots(run, final, arm):
    checkpoint, identity, receipt, artifacts = _arm_receipt(run, final, arm)
    payload = _verified_artifact(checkpoint / "model.joblib", artifacts["model.joblib"], 64 * 1024**2)
    _check_model_size(receipt, len(payload))
    score_payload = _verified_artifact(checkpoint / "scores.npz", artifacts["scores.npz"], 64 * 1024**2)
    _check_directory_identity(checkpoint, identity)
    return receipt, payload, score_payload, checkpoint, identity


def _verified_artifact_size(path, expected, limit):
    """Hash an artifact without retaining its payload; stop at the same byte limit."""
    digest = hashlib.sha256()
    size = 0
    with _open_artifact(path) as stream:
        while True:
            chunk = stream.read(min(1024**2, limit - size + 1))
            if not chunk:
                break
            size += len(chunk)
            if size > limit:
                raise ValueError(f"Integrity check failed for {path.name}")
            digest.update(chunk)
    if not isinstance(expected, str) or digest.hexdigest() != expected.lower():
        raise ValueError(f"Integrity check failed for {path.name}")
    return size


def _custody_file_state(path):
    """Observe regular-file metadata without retaining or rereading its contents."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or _reparse_point(info):
        raise ValueError(f"Not a regular artifact: {path.name}")
    identity = (info.st_dev, info.st_ino) if os.name == "posix" else ()
    return (*identity, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def verify_custody(run, freeze_digest):
    """Check recovered bytes against a trusted freeze, without data or model execution."""
    _directory_identity(run)
    files = {run / "freeze.json": _custody_file_state(run / "freeze.json")}
    final, root_identity = _frozen_manifest(run, freeze_digest)
    rows_path = run / "evaluation-rows.npz"
    files[rows_path] = _custody_file_state(rows_path)
    rows_size = _verified_artifact_size(rows_path, final.get("evaluation_rows_sha256"), 64 * 1024**2)
    _check_directory_identity(run, root_identity)
    verified = []
    directories = {}
    for arm in ARMS:
        arm_path = run / name_for(arm)
        _directory_identity(arm_path)
        checkpoint_path = arm_path / "checkpoint.json"
        files[checkpoint_path] = _custody_file_state(checkpoint_path)
        checkpoint, identity, receipt, artifacts = _arm_receipt(run, final, arm)
        for filename in ("model.joblib", "scores.npz"):
            path = checkpoint / filename
            files[path] = _custody_file_state(path)
        model_size = _verified_artifact_size(checkpoint / "model.joblib", artifacts["model.joblib"], 64 * 1024**2)
        _check_model_size(receipt, model_size)
        score_size = _verified_artifact_size(checkpoint / "scores.npz", artifacts["scores.npz"], 64 * 1024**2)
        _check_directory_identity(checkpoint, identity)
        _check_directory_identity(run, root_identity)
        directories[checkpoint] = identity
        verified.append({"arm": name_for(arm), "model_bytes": model_size, "score_bytes": score_size})
    for checkpoint, identity in directories.items():
        _check_directory_identity(checkpoint, identity)
    _check_directory_identity(run, root_identity)
    # A custody preflight checks the retained artifact set, not only the
    # snapshots already consumed. Reject ordinary persistent file changes.
    for path, state in files.items():
        if _custody_file_state(path) != state:
            raise ValueError(f"Custody artifact changed: {path.name}")
    return {"freeze_sha256": freeze_digest, "purpose": "artifact custody preflight only",
            "verification_scope": "custody_only", "arms_hash_verified": len(verified),
            "evaluation_rows_bytes": rows_size,
            "model_deserialization_performed": False, "score_arrays_interpreted": False,
            "runtime_binding_verified": False, "source_cohort_verified": False,
            "row_labels_accessed": False, "arms": verified}


def _review_budget_mismatches(original, recomputed, seconds, keys):
    """Compare selected row sets under the frozen producer's label-free capacity rules."""
    periods = (seconds // 3600).astype(np.int64)

    def selections(scores):
        ranking = np.lexsort((keys, seconds, -scores))
        choices = {f"retrospective_{k}": set(ranking[:k]) for k in QUOTAS}
        hourly = set()
        for period in np.unique(periods):
            block = ranking[periods[ranking] == period]
            hourly.update(block[:len(block) * 5 // 1000])
        choices["hourly_5_per_1000"] = hourly
        return choices

    before, after = selections(original), selections(recomputed)
    return {policy: len(before[policy] ^ after[policy]) for policy in before}


def _same_metric_order(original, recomputed):
    """Require the same ordered row groups, including exact score ties."""
    # AP, ROC-AUC and PR membership depend on the weak ordering of all
    # scores, not only review-budget cuts. Stable sorting canonicalizes ties
    # by original row position; adjacent equalities bind the tie groups.
    before = np.argsort(original, kind="stable")
    after = np.argsort(recomputed, kind="stable")
    return (np.array_equal(before, after)
            and np.array_equal(original[before][1:] == original[before][:-1],
                               recomputed[after][1:] == recomputed[after][:-1]))


def _calibration_bins(scores):
    """The registered ten equal-width bins, with probability 1 in bin 9."""
    return np.minimum((10 * scores).astype(int), 9)


def _feature_overlap(cohort, features):
    """Recompute exact mature-development membership without reading any labels."""
    # The frozen runtime binding pins UlbCohort's maturity/split implementation.
    # Do not alter the pinned producer or call development()/final_labels().
    # The producer uses a dataframe merge; compare complete numeric vectors
    # independently here, including the numeric equivalence of signed zero.
    def rows(frame):
        values = np.array(frame.loc[:, features.columns], dtype=np.float64, order="C", copy=True)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite overlap predictors")
        values[values == 0] = 0.0
        return values.view(np.dtype((np.void, values.shape[1] * values.dtype.itemsize))).ravel()

    final_rows = rows(features)
    overlap = np.zeros(len(features), dtype=bool)
    for role in ("fit", "calibration", "validation"):
        mature = cohort._mature(role)
        if mature.empty:
            raise ValueError("No mature development rows for overlap verification")
        overlap |= np.isin(final_rows, rows(mature))
    return overlap


def _verify_evaluation_rows(run, final, features, times, overlap):
    """Bind the replay cohort to the authenticated evaluation row archive."""
    if not times.index.equals(features.index) or not features.index.is_unique:
        raise ValueError("Frozen evaluation row identities differ")
    payload = _verified_artifact(run / "evaluation-rows.npz",
                                 final.get("evaluation_rows_sha256"), 64 * 1024**2)
    expected = {"row_id": features.index.to_numpy(), "time": times.to_numpy(),
                "amount": features.Amount.to_numpy(), "exact_feature_overlap": overlap}
    kinds = {"row_id": "iu", "time": "iuf", "amount": "iuf", "exact_feature_overlap": "b"}
    n = len(features)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if sorted(archive.namelist()) != sorted(f"{key}.npy" for key in kinds):
            raise ValueError("Frozen evaluation row archive membership differs")
        for key, kind in kinds.items():
            invalid = f"Frozen evaluation row array differs: {key}"
            info = archive.getinfo(f"{key}.npy")
            if info.file_size > n * 16 + 10016:
                raise ValueError(invalid)
            with archive.open(info) as member:
                data = member.read(info.file_size + 1)
            if len(data) != info.file_size:
                raise ValueError(invalid)
            stream = io.BytesIO(data)
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(invalid)
            if (shape != (n,) or dtype.kind not in kind or dtype.itemsize > 16
                    or len(data) - stream.tell() != n * dtype.itemsize):
                raise ValueError(invalid)
            values = np.frombuffer(data, dtype=dtype, offset=stream.tell())
            if key in expected and (not np.isfinite(values).all()
                                    or not np.array_equal(values, expected[key])):
                raise ValueError(invalid)


def matrix(frame, features, amount_reference):
    """Reconstruct the registered feature ordering and right-inclusive ECDF."""
    if features == "full":
        return frame.loc[:, list(ULB_FEATURES)].to_numpy()
    amount = frame.Amount.to_numpy()
    if features == "amount":
        return amount[:, None]
    if features != "engineered_amount":
        raise ValueError("Unknown registered feature kind")
    # Use a separate binary-search implementation; ties count at or below.
    from bisect import bisect_right
    ranks = np.fromiter((bisect_right(amount_reference, value) for value in amount),
                        dtype=np.int64, count=len(amount))
    return np.column_stack((amount, np.log1p(amount), ranks / len(amount_reference)))


def _verify_fit_preprocessing(cohort, state, feature_kind, cache):
    """Recompute the producer's fit-only scaler and amount reference, without labels."""
    if feature_kind not in cache:
        fit = cohort._mature("fit")
        reference = np.sort(fit.Amount.to_numpy()) if feature_kind == "engineered_amount" else None
        values = np.asarray(matrix(fit, feature_kind, reference), dtype=np.float64)
        if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
            raise ValueError("Frozen fit preprocessing differs")
        count, width = values.shape
        # Independent two-pass population variance. Correct the residual
        # centering error and apply the registered near-constant rule.
        mean = np.mean(values, axis=0)
        residual = values - mean
        correction = residual.sum(axis=0)
        variance = (np.square(residual).sum(axis=0) - correction**2 / count) / count
        variance = np.maximum(variance, 0.0)
        eps = np.finfo(np.float64).eps
        constant = variance <= count * eps * variance + (count * mean * eps)**2
        scale = np.where(constant, 1.0, np.sqrt(variance))
        expected = {"mean_": mean, "var_": variance, "scale_": scale}
        if not all(np.isfinite(value).all() for value in expected.values()):
            raise ValueError("Frozen fit preprocessing differs")
        cache[feature_kind] = (reference, expected, count, width)
    reference, expected, count, width = cache[feature_kind]
    actual = state.get("scaler")
    retained_reference = state.get("amount_reference")
    invalid = "Frozen fit preprocessing differs"
    if (type(actual) is not StandardScaler or actual.get_params() != StandardScaler().get_params()
            or getattr(actual, "n_features_in_", None) != width
            or not np.array_equal(getattr(actual, "n_samples_seen_", None), count)
            or hasattr(actual, "feature_names_in_")):
        raise ValueError(invalid)
    if reference is None:
        if retained_reference is not None:
            raise ValueError(invalid)
    elif (not isinstance(retained_reference, np.ndarray)
          or retained_reference.dtype != reference.dtype
          or not np.array_equal(retained_reference, reference)):
        raise ValueError(invalid)
    for field in ("mean_", "var_", "scale_"):
        value = getattr(actual, field, None)
        target = expected[field]
        if (not isinstance(value, np.ndarray) or value.shape != target.shape
                or value.dtype.kind != "f" or not np.isfinite(value).all()
                or not np.allclose(value, target, rtol=1e-12, atol=1e-12)):
            raise ValueError(invalid)


def _scaled_predictors(state, frame, feature_kind):
    """Apply the registered fit-only standardization without producer transform."""
    scaler = state["scaler"]
    values = np.array(matrix(frame, feature_kind, state["amount_reference"]),
                      dtype=np.float64, copy=True)
    if (values.ndim != 2 or values.shape[1] != scaler.n_features_in_
            or not np.isfinite(values).all() or np.any(scaler.scale_ <= 0)):
        raise ValueError("Invalid replay standardization inputs")
    values -= scaler.mean_
    values /= scaler.scale_
    if not np.isfinite(values).all():
        raise ValueError("Invalid replay standardized predictors")
    return values


def _verify_estimator_configuration(state, arm):
    """Check retained constructor metadata, not the provenance of training."""
    actual = state.get("estimator")
    invalid = "Frozen estimator configuration differs"
    # Encode the registered constructor settings separately from the producer.
    # Defaults still come from the exact bound estimator runtime, not a
    # second training implementation or proof of fitted-weight provenance.
    family, _, _, seed = arm
    if family == "catboost":
        expected = CatBoostClassifier(iterations=80, depth=4, learning_rate=0.1, l2_leaf_reg=3,
                                      loss_function="Logloss", thread_count=1, random_seed=seed,
                                      allow_writing_files=False, verbose=False)
    elif family == "xgboost":
        expected = XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, tree_method="hist",
                                 n_jobs=1, random_state=seed, eval_metric="logloss")
    elif family == "forest":
        expected = RandomForestClassifier(n_estimators=30, max_depth=8, min_samples_leaf=10,
                                          n_jobs=1, random_state=seed)
    elif family == "tree":
        expected = DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=seed)
    elif family == "logistic":
        expected = LogisticRegression(C=1, solver="lbfgs", max_iter=1000, random_state=seed)
    else:
        raise ValueError(invalid)
    if type(actual) is not type(expected) or not np.array_equal(actual.classes_, [0, 1]):
        raise ValueError(invalid)
    # XGBoost represents its default missing-value marker with NaN.
    def same(left, right):
        return left == right or (isinstance(left, float) and isinstance(right, float)
                                 and math.isnan(left) and math.isnan(right))
    actual_params, expected_params = actual.get_params(), expected.get_params()
    if (actual_params.keys() != expected_params.keys()
            or any(not same(actual_params[key], value) for key, value in expected_params.items())):
        raise ValueError(invalid)


def _independent_validation_thresholds(labels, scores):
    """Recheck registered score-level policies with integer count arithmetic."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    if (labels.ndim != 1 or scores.shape != labels.shape or not len(labels)
            or not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))):
        raise ValueError("Invalid development threshold inputs")
    total_positive = int(np.count_nonzero(labels == 1))
    total_negative = len(labels) - total_positive
    if not total_positive or not total_negative:
        raise ValueError("Development threshold inputs need both classes")
    # Aggregate whole score levels, then visit highest first. Compare ratios
    # by cross multiplication; a tie retains the highest threshold.
    groups = {}
    for score, label in zip(scores, labels):
        counts = groups.setdefault(float(score), [0, 0])
        counts[int(label)] += 1
    result = {"common_raw_0_50": 0.5, "common_calibrated_0_50": 0.5,
              "validation_f1": None, "validation_fpr_0_001": None,
              "validation_fpr_0_01": None}
    tp = fp = best_tp = 0
    best_den = 1
    best_budget = {1000: 0, 100: 0}
    for score, (negative, positive_count) in sorted(groups.items(), reverse=True):
        tp += positive_count
        fp += negative
        denominator = total_positive + tp + fp
        if tp * best_den > best_tp * denominator:
            best_tp, best_den = tp, denominator
            result["validation_f1"] = score
        for limit, key in ((1000, "validation_fpr_0_001"), (100, "validation_fpr_0_01")):
            if fp * limit <= total_negative and tp > best_budget[limit]:
                best_budget[limit] = tp
                result[key] = score
    return result


def _verify_development_summary(final, development):
    """Check declared scientific support against mature development rows only."""
    minima = {"fit": 100, "calibration": 50, "validation": 50}
    expected = {}
    for role in minima:
        labels = development[role].labels.to_numpy()
        if labels.ndim != 1 or not len(labels) or not np.isin(labels, [0, 1]).all():
            raise ValueError("Frozen development summary differs")
        expected[role] = {"rows": len(labels), "fraud": int(np.count_nonzero(labels == 1))}
    retained = final.get("development_label_support")
    if (not isinstance(retained, dict) or set(retained) != set(expected)
            or any(not isinstance(retained[role], dict)
                   or set(retained[role]) != {"rows", "fraud"}
                   or any(type(retained[role][key]) is not int
                          or retained[role][key] != value
                          for key, value in expected[role].items())
                   for role in expected)
            or final.get("support_minima_met") is not all(
                expected[role]["fraud"] >= minimum for role, minimum in minima.items())
            or final.get("evaluation_labels_accessed_by_freeze") is not False
            # The registered study reused a previously exposed public holdout.
            or final.get("previous_public_holdout_exposure") is not True
            or type(final.get("fitted_arms")) is not int
            or final["fitted_arms"] != len(ARMS)):
        raise ValueError("Frozen development summary differs")


def positive(model, predictors):
    """Extract the registered fraud class independently of producer scoring."""
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("Invalid replay class ordering")
    values = np.asarray(model.predict_proba(predictors))
    if (values.shape != (len(predictors), 2) or values.dtype.kind != "f"
            or not np.isfinite(values).all() or np.any((values < 0) | (values > 1))
            or not np.allclose(values.sum(axis=1, dtype=np.float64), 1.0,
                               rtol=0, atol=2 * np.finfo(np.float32).eps)):
        raise ValueError("Invalid replay probability matrix")
    return values[:, 1]


def calibrated(probabilities, state):
    """Apply the registered sigmoid independently of the producer helper."""
    return expit(state["intercept"] + state["slope"] * logit(np.clip(probabilities, 1e-7, 1 - 1e-7)))


def _registered_calibration(scores, labels):
    """Reconstruct the protocol's calibrator without the producer policy helper.

    This deliberately uses the same pinned numerical solver, not an independent
    solver: compare the registered input clipping, fit and fallback semantics.
    """
    log_odds = logit(np.clip(scores, 1e-7, 1 - 1e-7)).reshape(-1, 1)
    fitted = LogisticRegression(C=1000, solver="lbfgs", max_iter=1000).fit(log_odds, labels)
    slope = float(fitted.coef_[0, 0])
    if slope <= 0:
        return {"kind": "intercept_only_nonpositive_slope", "slope": 0.0,
                "intercept": float(logit(labels.mean())), "fitted_slope": slope}
    return {"kind": "sigmoid", "slope": slope, "intercept": float(fitted.intercept_[0])}


def _verify_development_policies(state, receipt, arm, development):
    """Replay the registered policy on mature development labels, never final labels."""
    invalid = "Frozen development policy differs"
    fit = development["fit"]
    labels = fit.labels.to_numpy()
    positives = int(np.count_nonzero(labels == 1))
    negatives = len(labels) - positives
    if not 0 < positives < negatives or not np.isin(labels, [0, 1]).all():
        raise ValueError(invalid)
    after_positive, after_negative = positives, negatives
    if arm[1] in ("random_over", "smote"):
        after_positive = positives + int(negatives * 0.10 - positives)
        if after_positive <= positives:
            raise ValueError(invalid)
    elif arm[1] == "random_under":
        after_negative = int(positives / 0.10)
        if after_negative > negatives:
            raise ValueError(invalid)
    counts = {"fit_rows_before_sampling": len(labels), "fit_fraud_before_sampling": positives,
              "fit_rows_after_sampling": after_positive + after_negative,
              "fit_fraud_after_sampling": after_positive}
    if any(type(receipt.get(key)) is not int or receipt[key] != value for key, value in counts.items()):
        raise ValueError(invalid)
    def scores(role):
        part = development[role]
        values = _scaled_predictors(state, part.features, arm[2])
        return _validate_replay_scores(positive(state["estimator"], values), part.labels.to_numpy())
    actual = state["calibration"]
    expected = _registered_calibration(scores("calibration"), development["calibration"].labels.to_numpy())
    if (actual.keys() != expected.keys() or actual["kind"] != expected["kind"]
            or any(not math.isclose(actual[key], expected[key], rel_tol=0, abs_tol=1e-12)
                   for key in expected if key != "kind")):
        raise ValueError(invalid)
    raw = scores("validation")
    recomputed = calibrated(raw, expected)
    retained = calibrated(raw, actual)
    selected = _independent_validation_thresholds(development["validation"].labels.to_numpy(), recomputed)
    for key, value in selected.items():
        old = state["thresholds"][key]
        if value is None or old is None:
            if value is not old:
                raise ValueError(invalid)
        elif (not math.isclose(value, old, rel_tol=0, abs_tol=1e-12)
              or not np.array_equal((raw if key == "common_raw_0_50" else recomputed) >= value,
                                    (raw if key == "common_raw_0_50" else retained) >= old)):
            raise ValueError(invalid)


def _verify_predictor_values(raw, source):
    """Independently check the registered numeric CSV, without decoding Class."""
    columns = ["Time", *ULB_FEATURES]
    invalid = "Frozen source predictor values differ"
    values = raw.to_numpy()
    if (list(raw.columns) != columns or values.dtype != np.dtype(np.float64)
            or raw.index.to_numpy().dtype.kind not in "iu"
            or not np.array_equal(raw.index.to_numpy(), np.arange(len(raw)))):
        raise ValueError(invalid)
    offset = 0
    batch = []
    source_digest = hashlib.sha256()

    def compare_batch():
        nonlocal offset
        end = offset + len(batch)
        if end > len(values) or not np.array_equal(values[offset:end], np.asarray(batch, dtype=np.float64)):
            raise ValueError(invalid)
        offset = end
        batch.clear()

    # The registered numeric source uses one transaction per physical line.
    # Read authenticated bytes but remove the final field before decoding or
    # parsing the numeric prefix. No final outcome is interpreted by this pass.
    with ulb_benchmark._verified_source(source, SOURCE_SHA256) as stream:
        try:
            header_bytes = stream.readline()
            source_digest.update(header_bytes)
            header = next(csv.reader([header_bytes.decode("utf-8-sig")], strict=True))
            if header != [*columns, "Class"]:
                raise ValueError(invalid)
            for line in stream:
                source_digest.update(line)
                prefix, separator, _ = line.rpartition(b",")
                if not separator:
                    raise ValueError(invalid)
                record = next(csv.reader([prefix.decode("utf-8")], strict=True))
                if len(record) != len(columns):
                    raise ValueError(invalid)
                batch.append([float(value) for value in record])
                if len(batch) == 2048:
                    compare_batch()
            if batch:
                compare_batch()
        except (csv.Error, UnicodeError, StopIteration, ValueError, OverflowError) as exc:
            raise ValueError(invalid) from exc
    if source_digest.hexdigest() != SOURCE_SHA256.lower():
        raise ValueError("Replay source bytes differ from trusted SHA-256")
    if offset != len(values) or not np.isfinite(values).all():
        raise ValueError(invalid)


def _verify_source_retention(cohort, source, frozen_metadata=None):
    """Check exact label-blind duplicate exclusion against authenticated predictors."""
    raw = _read_predictors(source, SOURCE_SHA256)
    _verify_predictor_values(raw, source)
    values = raw.loc[:, ["Time", *ULB_FEATURES]].to_numpy()
    _, first, counts = np.unique(values, axis=0, return_index=True, return_counts=True)
    singletons = first[counts == 1]
    ordered = singletons[np.lexsort((singletons, values[singletons, 0]))]
    if not raw.iloc[ordered].equals(cohort._predictors):
        raise ValueError("Frozen source retention differs")
    expected = {
        "source_sha256": SOURCE_SHA256.lower(),
        "row_id_convention": "Zero-based CSV data row before chronological sorting",
        "source_rows": len(raw),
        "duplicate_rows_excluded": len(raw) - len(ordered),
        "duplicate_groups_excluded": int(np.count_nonzero(counts > 1)),
        "source_already_sorted": bool(np.all(values[1:, 0] >= values[:-1, 0])),
    }
    # A shared producer metadata defect must not certify its own provenance.
    # Exact types distinguish JSON booleans and integers from equal floats.
    records = [cohort.metadata()]
    if frozen_metadata is not None:
        records.append(frozen_metadata)
    for metadata in records:
        if (not isinstance(metadata, dict)
                or any(type(metadata.get(key)) is not type(value) or metadata[key] != value
                       for key, value in expected.items())):
            raise ValueError("Frozen source metadata differs")


def _verify_chronology(cohort, frozen_metadata=None):
    """Independently check registered boundaries and maturity before labels are read."""
    retained = cohort._predictors
    times = retained.Time.to_numpy()
    ids = retained.index.to_numpy()
    invalid = "Frozen chronological partition differs"
    if (len(times) < 4 or not retained.index.is_unique or not np.isfinite(times).all()
            or np.any(times[1:] < times[:-1])
            or np.any((times[1:] == times[:-1]) & (ids[1:] <= ids[:-1]))):
        raise ValueError(invalid)
    ends = [0]
    for percentage in (60, 75, 85):
        target = (len(times) * percentage + 99) // 100
        ends.append(int(np.count_nonzero(times <= times[target - 1])))
    ends.append(len(times))
    mature_rows = {}
    partition_metadata = {}
    for role, start, end in zip(("fit", "calibration", "validation", "final"), ends, ends[1:]):
        if start >= end:
            raise ValueError(invalid)
        assigned = retained.iloc[start:end]
        if not cohort._rows(role).equals(assigned):
            raise ValueError(invalid)
        eligible = assigned
        if role != "final":
            mature = assigned.iloc[np.flatnonzero(times[start:end] <= times[end - 1] - 3600)]
            if mature.empty or not cohort._mature(role).equals(mature):
                raise ValueError(invalid)
            mature_rows[role] = mature.copy()
            eligible = mature
        # Derive the receipt independently from the registered row membership.
        # The original metadata method and its saved output may share a defect.
        record = {
            "assigned_rows": len(assigned),
            "eligible_rows": len(eligible),
            "first_elapsed_second": float(times[start]),
            "last_elapsed_second": float(times[end - 1]),
            "eligible_row_id_sha256": hashlib.sha256(
                np.asarray(eligible.index, dtype="<i8").tobytes()).hexdigest(),
        }
        if role != "final":
            record["maturity_cutoff_elapsed_second"] = record["last_elapsed_second"]
            record["delay_excluded_rows"] = len(assigned) - len(eligible)
        partition_metadata[role] = record
    metadata_records = [cohort.metadata()]
    if frozen_metadata is not None:
        metadata_records.append(frozen_metadata)
    expected_partitions = json.dumps(partition_metadata, sort_keys=True, allow_nan=False)
    for metadata in metadata_records:
        if (not isinstance(metadata, dict)
                or type(metadata.get("label_delay_seconds")) is not int
                or metadata["label_delay_seconds"] != 3600
                or json.dumps(metadata.get("partitions"), sort_keys=True, allow_nan=False)
                != expected_partitions):
            raise ValueError("Frozen chronological metadata differs")
    final = retained.iloc[ends[-2]:]
    if (not cohort.final_features().equals(final.loc[:, list(ULB_FEATURES)])
            or not cohort.final_time().equals(final.Time)):
        raise ValueError(invalid)
    return mature_rows


def _development_for_replay(source, mature_rows):
    """Read only independently selected mature development identities."""
    roles = ("fit", "calibration", "validation")
    row_ids = mature_rows[roles[0]].index.append([mature_rows[role].index for role in roles[1:]])
    if not row_ids.is_unique or len(row_ids) == 0:
        raise ValueError("Invalid replay development row identities")
    labels = ulb_benchmark._read_labels(source, SOURCE_SHA256, row_ids)
    if not labels.index.equals(row_ids) or not np.isin(labels.to_numpy(), [0, 1]).all():
        raise ValueError("Replay development labels differ from requested identities")
    # Independently bind the binary values to their physical source identities.
    # The registered ULB numeric CSV has one transaction per physical line.
    # Read the authenticated snapshot, but decode/parse only selected records;
    # no withheld label is materialized even when the source is shuffled.
    wanted = set(row_ids.tolist())
    observed = {}
    invalid = "Replay development labels differ from requested identities"
    source_digest = hashlib.sha256()
    with ulb_benchmark._verified_source(source, SOURCE_SHA256) as stream:
        try:
            header_bytes = stream.readline()
            source_digest.update(header_bytes)
            header = next(csv.reader([header_bytes.decode("utf-8-sig")], strict=True))
            if header != ["Time", *ULB_FEATURES, "Class"]:
                raise ValueError(invalid)
            for index, line in enumerate(stream):
                # Hash every byte, including the unselected suffix, without
                # decoding or interpreting any withheld outcome.
                source_digest.update(line)
                if index not in wanted:
                    continue
                record = next(csv.reader([line.decode("utf-8")], strict=True))
                if len(record) != len(header) or record[-1] not in ("0", "1"):
                    raise ValueError(invalid)
                observed[index] = int(record[-1])
        except (csv.Error, UnicodeError, StopIteration) as exc:
            raise ValueError(invalid) from exc
    if source_digest.hexdigest() != SOURCE_SHA256.lower():
        raise ValueError("Replay source bytes differ from trusted SHA-256")
    if (set(observed) != wanted
            or not np.array_equal(labels.to_numpy(), [observed[index] for index in row_ids])):
        raise ValueError(invalid)
    return {role: ulb_benchmark.Partition(
        rows.loc[:, list(ULB_FEATURES)].copy(), labels.loc[rows.index].copy(), rows.Time.copy())
        for role, rows in mature_rows.items()}


def replay(source, run, freeze_digest, *, full_cohort=False, verify_development_policies=False):
    final, root_identity = _frozen_manifest(run, freeze_digest)
    recorded = final["binding"]
    if binding(recorded["project_revision_at_start"]) != recorded:
        raise ValueError("Runtime packages or exact scoring sources differ from the trusted freeze")
    cohort = load_ulb(source, SOURCE_SHA256)
    _verify_source_retention(cohort, source, final["cohort"])
    mature_rows = _verify_chronology(cohort, final["cohort"])
    if cohort.metadata() != final["cohort"]:
        raise ValueError("Independent replay has a different cohort")
    features = cohort.final_features()
    if not len(features):
        raise ValueError("Cannot verify an empty final cohort")
    positions = (np.arange(len(features), dtype=np.int64) if full_cohort
                 else np.linspace(0, len(features) - 1, min(256, len(features)), dtype=np.int64))
    sample = features.iloc[positions]
    times = cohort.final_time()
    overlap = _feature_overlap(cohort, features)
    _verify_evaluation_rows(run, final, features, times, overlap)
    if full_cohort:
        seconds, keys = times.to_numpy(), features.index.to_numpy()
    development = _development_for_replay(source, mature_rows) if verify_development_policies else None
    if development is not None:
        _verify_development_summary(final, development)
    results = {}
    directories = {}
    fit_preprocessing = {}
    with threadpool_limits(limits=1):
        for arm in ARMS:
            name = name_for(arm)
            # Authenticate both snapshots before deserializing the project-owned model.
            receipt, payload, score_payload, checkpoint, identity = _arm_snapshots(run, final, arm)
            directories[checkpoint] = identity
            _check_directory_identity(run, root_identity)
            # The score archive must describe the entire frozen cohort, even
            # when numerical model replay below uses the default fixed sample.
            # The producer writes exactly two uniquely named NPY members.
            # Reject ambiguous ZIP names before NumPy resolves dictionary keys.
            with zipfile.ZipFile(io.BytesIO(score_payload)) as archive:
                if sorted(archive.namelist()) != ["probability.npy", "raw.npy"]:
                    raise ValueError(f"Invalid frozen score archive: {name}")
                frozen_scores = []
                for key in ("raw", "probability"):
                    info = archive.getinfo(f"{key}.npy")
                    # Bound expanded data before decompression, and inspect the
                    # NPY header before allocating or interpreting any array.
                    invalid = f"Invalid frozen score array: {name}/{key}"
                    if info.file_size > len(features) * 16 + 10016:
                        raise ValueError(invalid)
                    with archive.open(info) as member:
                        data = member.read(info.file_size + 1)
                    if len(data) != info.file_size:
                        raise ValueError(invalid)
                    stream = io.BytesIO(data)
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise ValueError(invalid)
                    if (shape != (len(features),) or dtype.kind != "f"
                            or dtype.itemsize > 16
                            or len(data) - stream.tell() != len(features) * dtype.itemsize):
                        raise ValueError(invalid)
                    scores = np.frombuffer(data, dtype=dtype, offset=stream.tell())
                    if (not np.isfinite(scores).all()
                            or np.any((scores < 0) | (scores > 1))):
                        raise ValueError(invalid)
                    frozen_scores.append(scores)
                frozen_raw, frozen_probabilities = frozen_scores
            # Even sampled estimator replay can check the cheap calibration
            # relationship and calibrated decision parity on every frozen row.
            derived = _validate_replay_scores(calibrated(frozen_raw, receipt["calibration"]),
                                              frozen_probabilities)
            if not np.allclose(derived, frozen_probabilities, rtol=0, atol=1e-12):
                raise ValueError(f"Frozen calibration scores differ for {name}")
            for policy, threshold in receipt["thresholds"].items():
                if policy != "common_raw_0_50" and threshold is not None and np.any(
                        (derived >= threshold) != (frozen_probabilities >= threshold)):
                    raise ValueError(f"Frozen calibration decision mismatch for {name}: {policy}")
            if not np.array_equal(_calibration_bins(derived), _calibration_bins(frozen_probabilities)):
                raise ValueError(f"Frozen calibration bin membership mismatch for {name}")
            old_raw, old_probabilities = frozen_raw[positions], frozen_probabilities[positions]
            state = joblib.load(io.BytesIO(payload))
            _validate_thresholds(state.get("thresholds"))
            if tuple(state["configuration"]) != arm or state["thresholds"] != receipt["thresholds"]:
                raise ValueError(f"Checkpoint policy metadata differs for {name}")
            _validate_calibration(state.get("calibration"))
            if state["calibration"] != receipt["calibration"]:
                raise ValueError(f"Checkpoint calibration metadata differs for {name}")
            _verify_estimator_configuration(state, arm)
            _verify_fit_preprocessing(cohort, state, arm[2], fit_preprocessing)
            if development is not None:
                _verify_development_policies(state, receipt, arm, development)
            values = _scaled_predictors(state, sample, arm[2])
            raw = _validate_replay_scores(positive(state["estimator"], values), old_raw)
            probability = _validate_replay_scores(calibrated(raw, state["calibration"]), old_probabilities)
            np.testing.assert_allclose(raw, old_raw, rtol=0, atol=1e-12)
            np.testing.assert_allclose(probability, old_probabilities, rtol=0, atol=1e-12)
            threshold_mismatches = {}
            for policy, threshold in state["thresholds"].items():
                if threshold is None:
                    threshold_mismatches[policy] = 0
                    continue
                scores, original = (raw, old_raw) if policy == "common_raw_0_50" else (probability, old_probabilities)
                threshold_mismatches[policy] = int(np.count_nonzero((scores >= threshold) != (original >= threshold)))
            if any(threshold_mismatches.values()):
                raise ValueError(f"Threshold decision mismatch for {name}: {threshold_mismatches}")
            if not np.array_equal(_calibration_bins(probability), _calibration_bins(old_probabilities)):
                raise ValueError(f"Calibration bin membership mismatch for {name}")
            results[name] = {"maximum_absolute_raw_score_difference": float(np.max(np.abs(raw - old_raw))),
                             "maximum_absolute_calibrated_score_difference": float(np.max(np.abs(probability - old_probabilities))),
                             "threshold_decision_mismatches": threshold_mismatches}
            if full_cohort:
                mismatches = _review_budget_mismatches(old_raw, raw, seconds, keys)
                if any(mismatches.values()):
                    raise ValueError(f"Review budget membership mismatch for {name}: {mismatches}")
                results[name]["review_budget_membership_mismatches"] = mismatches
                # The registered sensitivity re-ranks the overlap-excluded
                # population, with quotas recalculated from that population.
                # Global selection parity alone cannot certify these cuts.
                keep = ~overlap
                sensitivity = _review_budget_mismatches(
                    old_raw[keep], raw[keep], seconds[keep], keys[keep])
                if any(sensitivity.values()):
                    raise ValueError(f"Overlap-excluded review budget membership mismatch for {name}: {sensitivity}")
                results[name]["overlap_excluded_review_budget_membership_mismatches"] = sensitivity
                if not _same_metric_order(old_raw, raw):
                    raise ValueError(f"Raw metric ordering mismatch for {name}")
                results[name]["raw_metric_order_and_ties_match"] = True
    for checkpoint, identity in directories.items():
        _check_directory_identity(checkpoint, identity)
    _check_directory_identity(run, root_identity)
    return {"freeze_sha256": freeze_digest, "purpose": "trusted fresh-runtime artifact verification",
            "rows_per_model": len(sample), "cohort_rows": len(features),
            "calibration_rows_checked_per_model": len(features),
            "frozen_calibration_bin_membership_checked_per_model": len(features),
            "replayed_calibration_bin_membership_checked_per_model": len(sample),
            "full_raw_metric_order_and_ties_checked": full_cohort,
            "evaluation_row_metadata_verified": len(features),
            "feature_overlap_membership_recomputed": True,
            "overlap_excluded_rows": int(np.count_nonzero(~overlap)),
            "overlap_excluded_review_budgets_checked": full_cohort,
            "fit_preprocessing_recomputed": True,
            "estimator_configuration_checked": True,
            "verification_scope": "full_cohort" if full_cohort else "fixed_sample",
            "artifacts_verified": len(results), "row_labels_accessed": verify_development_policies,
            "development_policies_recomputed": verify_development_policies, "final_labels_accessed": False,
            "outcomes": results, "source_runtime": recorded, "site_packages_origin": str(joblib.__file__),
            "isolated_venv": sys.prefix != sys.base_prefix}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--trusted-project-freeze-sha256", required=True)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--full-cohort", action="store_true",
                        help="Recompute every final predictor row; default is the historical fixed sample.")
    parser.add_argument("--custody-only", action="store_true",
                        help="Verify recovered artifact digests without reading source data or loading models.")
    parser.add_argument("--verify-development-policies", action="store_true",
                        help="Recompute policies using mature development labels only; no final labels.")
    args = parser.parse_args()
    if args.custody_only:
        if args.data is not None or args.full_cohort or args.verify_development_policies:
            parser.error("Custody-only preflight does not accept source replay options")
        result = verify_custody(args.run, args.trusted_project_freeze_sha256)
    else:
        if args.data is None:
            parser.error("Model replay requires --data")
        result = replay(args.data, args.run, args.trusted_project_freeze_sha256, full_cohort=args.full_cohort,
                        verify_development_policies=args.verify_development_policies)
    print(write_json(args.receipt, result))


if __name__ == "__main__":
    main()
