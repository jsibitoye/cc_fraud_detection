"""Freeze and evaluate matched ULB score, threshold and review-capacity policies."""

from __future__ import annotations

import hashlib
import json
from time import perf_counter
from uuid import uuid4

from catboost import CatBoostClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import hypergeom
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from research_pipeline.ulb_benchmark import ULB_FEATURES, load_ulb


SOURCE_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
FAMILIES = ("logistic", "tree", "forest", "xgboost", "catboost")
TREATMENTS = ("unweighted", "weighted", "random_over", "random_under", "smote")
QUOTAS = (25, 50, 100, 200)
ARMS = tuple((family, arm, "full", 1702) for family in FAMILIES for arm in TREATMENTS) + tuple(
    (family, "unweighted", features, 1702) for family in ("logistic", "catboost") for features in ("amount", "engineered_amount")
) + (("logistic", "smote", "full", 1703), ("logistic", "smote", "full", 1704))


def write_json(path, value):
    payload = (json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
    with path.open("xb") as output:
        output.write(payload)
    return hashlib.sha256(payload).hexdigest()


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify(path, expected):
    if not isinstance(expected, str) or sha256(path) != expected.lower():
        raise ValueError(f"Integrity check failed for {path.name}")


def name_for(arm):
    return "-".join(str(value) for value in arm)


def matrix(frame, features, amount_reference):
    if features == "full":
        return frame.loc[:, ULB_FEATURES].to_numpy()
    amount = frame.Amount.to_numpy()
    if features == "amount":
        return amount.reshape(-1, 1)
    counts = np.searchsorted(amount_reference, amount, side="right")
    return np.column_stack((amount, np.log1p(amount), counts / len(amount_reference)))


def model_for(family, seed):
    if family == "catboost":
        return CatBoostClassifier(iterations=80, depth=4, learning_rate=0.1, l2_leaf_reg=3,
                                  loss_function="Logloss", thread_count=1, random_seed=seed,
                                  allow_writing_files=False, verbose=False)
    if family == "xgboost":
        return XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, tree_method="hist", n_jobs=1,
                             random_state=seed, eval_metric="logloss")
    if family == "forest":
        return RandomForestClassifier(n_estimators=30, max_depth=8, min_samples_leaf=10, n_jobs=1,
                                      random_state=seed)
    if family == "tree":
        return DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=seed)
    return LogisticRegression(C=1, solver="lbfgs", max_iter=1000, random_state=seed)


def fit_treatment(features, labels, treatment, seed):
    samplers = {"random_over": RandomOverSampler, "random_under": RandomUnderSampler, "smote": SMOTE}
    if treatment in samplers:
        sampler = samplers[treatment](sampling_strategy=0.10, random_state=seed)
        features, labels = sampler.fit_resample(features, labels)
    weights = compute_sample_weight("balanced", labels) if treatment == "weighted" else None
    return features, labels, weights


def positive(model, predictors):
    class_index = model.classes_.tolist().index(1)
    return model.predict_proba(predictors)[:, class_index]


def calibrate(scores, outcomes):
    log_odds = logit(np.clip(scores, 1e-7, 1 - 1e-7)).reshape(-1, 1)
    model = LogisticRegression(solver="lbfgs", C=1000, max_iter=1000).fit(log_odds, outcomes)
    slope = float(model.coef_[0, 0])
    if slope <= 0:
        return {"kind": "intercept_only_nonpositive_slope", "slope": 0.0,
                "intercept": float(logit(outcomes.mean())), "fitted_slope": slope}
    return {"kind": "sigmoid", "slope": slope, "intercept": float(model.intercept_[0])}


def calibrated(probabilities, state):
    return expit(state["intercept"] + state["slope"] * logit(np.clip(probabilities, 1e-7, 1 - 1e-7)))


def divide(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def thresholds(labels, scores):
    """Choose exact score-level thresholds without breaking ties inside a score level."""
    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    levels = np.r_[np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]), len(order) - 1]
    positives = np.cumsum(labels[order], dtype=np.int64)[levels]
    negatives = levels + 1 - positives
    f1 = 2 * positives / (labels.sum() + levels + 1)
    best = int(np.argmax(f1))
    result = {"common_calibrated_0_50": 0.5, "common_raw_0_50": 0.5,
              "validation_f1": float(ordered_scores[levels[best]]) if f1[best] > 0 else None}
    for label, bound in (("validation_fpr_0_001", 0.001), ("validation_fpr_0_01", 0.01)):
        allowed = np.flatnonzero(negatives / int((labels == 0).sum()) <= bound)
        if len(allowed) and positives[allowed[-1]] > 0:
            best = allowed[np.flatnonzero(positives[allowed] == positives[allowed[-1]])[0]]
            result[label] = float(ordered_scores[levels[best]])
        else:
            result[label] = None
    return result


def latency(model, values):
    timings = {}
    for n in (1, 256):
        batch = values[:n]
        positive(model, batch)
        durations = []
        for _ in range(24):
            start = perf_counter()
            positive(model, batch)
            durations.append(perf_counter() - start)
        timings[str(n)] = {
            "records_per_prior_transformed_batch": n, "repetitions": len(durations),
            "p50_ms": float(np.quantile(durations, 0.50) * 1000),
            "p95_ms": float(np.quantile(durations, 0.95) * 1000),
            "p99_ms": float(np.quantile(durations, 0.99) * 1000),
            "rows_per_second": float(n * len(durations) / sum(durations)),
        }
    return timings


def receipt_for(path, arm, binding):
    receipt = json.loads((path / "checkpoint.json").read_text(encoding="utf-8"))
    if receipt["arm"] != list(arm) or receipt["binding"] != binding:
        raise ValueError("An existing checkpoint belongs to a different arm or study")
    for entry in ("model.joblib", "scores.npz"):
        verify(path / entry, receipt["artifacts"][entry])
    return receipt


def fit_arm(arm, binding, path, fit, calibration, validation, final):
    family, treatment, features, seed = arm
    start = perf_counter()
    amount_reference = np.sort(fit.features.Amount.to_numpy()) if features == "engineered_amount" else None
    scal = StandardScaler().fit(matrix(fit.features, features, amount_reference))
    train_X = scal.transform(matrix(fit.features, features, amount_reference))
    labels = fit.labels.to_numpy()
    train_X, train_y, train_weights = fit_treatment(train_X, labels, treatment, seed)
    model = model_for(family, seed).fit(train_X, train_y, sample_weight=train_weights)
    calibration_X, validation_X, final_X = (scal.transform(matrix(part, features, amount_reference))
                                            for part in (calibration.features, validation.features, final))
    calibrator = calibrate(positive(model, calibration_X), calibration.labels.to_numpy())
    validation_scores = positive(model, validation_X)
    raw_scores = positive(model, final_X)
    probabilities = calibrated(raw_scores, calibrator)
    if not np.isfinite(probabilities).all() or not np.isfinite(raw_scores).all():
        raise ValueError(f"Nonfinite evaluation scores in {name_for(arm)}")
    state = thresholds(validation.labels.to_numpy(), calibrated(validation_scores, calibrator))
    primary = (treatment == "unweighted" and features == "full")
    staging = path.with_name(f".pending-{path.name}-{uuid4().hex[:10]}")
    staging.mkdir()
    joblib.dump({"estimator": model, "scaler": scal, "amount_reference": amount_reference, "configuration": list(arm),
                 "calibration": calibrator, "thresholds": state}, staging / "model.joblib", compress=3)
    np.savez_compressed(staging / "scores.npz", raw=raw_scores, probability=probabilities)
    write_json(staging / "checkpoint.json", {
        "arm": list(arm), "binding": binding, "preprocessing_columns": (list(ULB_FEATURES) if features == "full"
                                    else ["Amount"] if features == "amount" else ["Amount", "log1p_Amount", "fit_Amount_ecdf"]),
        "fit_rows_before_sampling": len(labels), "fit_fraud_before_sampling": int(labels.sum()),
        "fit_rows_after_sampling": len(train_y), "fit_fraud_after_sampling": int(train_y.sum()),
        "calibration": calibrator, "thresholds": state, "artifact_size_bytes": (staging / "model.joblib").stat().st_size,
        "seconds": perf_counter() - start, "warmed_model_only": latency(model, final_X) if primary else None,
        "artifacts": {entry: sha256(staging / entry) for entry in ("model.joblib", "scores.npz")},
    })
    staging.rename(path)
    return receipt_for(path, arm, binding)


def freeze(data, output, binding, deadline, memory):
    cohort = load_ulb(data, SOURCE_SHA256)
    development = cohort.development()
    final = cohort.final_features()
    if any(set(part.labels.unique()) != {0, 1} for part in development.values()):
        raise ValueError("All development roles need both labels for the preregistered arms")
    for arm in ARMS:
        if perf_counter() >= deadline:
            raise TimeoutError("Stop and preserve verified per-arm checkpoints at the fit cutoff")
        path = output / name_for(arm)
        if path.exists():
            checkpoint = receipt_for(path, arm, binding)
        else:
            checkpoint = fit_arm(arm, binding, path, development["fit"], development["calibration"], development["validation"], final)
        print(f"{path.name} · {checkpoint['seconds']:.2f} s", flush=True)

    mature = pd.concat([part.features for part in development.values()]).drop_duplicates()
    overlap = final.merge(mature, how="left", on=list(ULB_FEATURES), indicator=True, validate="many_to_one")["_merge"].eq("both")
    arrays = {"row_id": final.index.to_numpy(), "time": cohort.final_time().to_numpy(),
              "amount": final.Amount.to_numpy(), "exact_feature_overlap": overlap.to_numpy()}
    row_file = output / "evaluation-rows.npz"
    if row_file.exists():
        with np.load(row_file, allow_pickle=False) as existing:
            if set(existing.files) != set(arrays) or any(not np.array_equal(existing[key], value) for key, value in arrays.items()):
                raise ValueError("Existing evaluation-row checkpoint differs from this cohort")
    else:
        with row_file.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
    support = {role: {"rows": len(part.labels), "fraud": int(part.labels.sum())} for role, part in development.items()}
    return write_json(output / "freeze.json", {
        "binding": binding, "cohort": cohort.metadata(), "development_label_support": support,
        "support_minima_met": all(support[role]["fraud"] >= minimum for role, minimum in (("fit", 100), ("calibration", 50), ("validation", 50))),
        "evaluation_labels_accessed_by_freeze": False, "previous_public_holdout_exposure": True,
        "evaluation_rows_sha256": sha256(output / "evaluation-rows.npz"), "fitted_arms": len(ARMS),
        "arms": {name_for(arm): sha256(output / name_for(arm) / "checkpoint.json") for arm in ARMS},
        "peak_process_memory": memory(),
    })


def counts(labels, selected):
    tp = int(labels[selected].sum())
    alerts = int(selected.sum())
    positives = int(labels.sum())
    fp = alerts - tp
    fn = positives - tp
    tn = len(labels) - positives - fp
    return {"rows": len(labels), "positives": positives, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "reviews": alerts, "precision": divide(tp, alerts), "recall": divide(tp, positives),
            "f1": divide(2 * tp, alerts + positives), "fpr": divide(fp, tn + fp), "fnr": divide(fn, positives),
            "alerts_per_1000": 1000 * alerts / len(labels),
            "hypothetical_cost": {"1_0_20": alerts + 20 * fn, "1_2_100": alerts + 2 * fp + 100 * fn,
                                  "1_5_500": alerts + 5 * fp + 500 * fn}}


def scored_metrics(labels, raw, probs, policies, amounts, seconds, keys):
    precision, recall, pr_thresholds = precision_recall_curve(labels, raw)
    bins = np.minimum((10 * probs).astype(int), 9)
    measures = {}
    for name, threshold in policies.items():
        scores = raw if name == "common_raw_0_50" else probs
        chosen = (scores >= threshold) if threshold is not None else np.zeros(len(scores), bool)
        measures[name] = {"threshold": threshold, **counts(labels, chosen)}
    return {
        "average_precision": float(average_precision_score(labels, raw)), "roc_auc": float(roc_auc_score(labels, raw)),
        "brier_score": float(brier_score_loss(labels, probs)),
        "calibration_bins": [{"lower": level / 10, "upper": (level + 1) / 10, "n": int(mask.sum()),
                              "average_prediction": float(probs[mask].mean()), "event_rate": float(labels[mask].mean())}
                             for level in range(10) if (mask := (bins == level)).any()],
        "precision_recall": {"precision": precision.tolist(), "recall": recall.tolist(), "threshold": pr_thresholds.tolist()},
        "policies": measures, "capacity": capacity(raw, labels, amounts, seconds, keys),
    }


def capacity(scores, labels, amounts, seconds, keys):
    ranking = np.lexsort((keys, seconds, -scores))
    periods = (seconds // 3600).astype(np.int64)
    choices = {f"retrospective_{k}": ranking[:k] for k in QUOTAS}
    blocks = []
    for period in np.unique(periods):
        block = ranking[periods[ranking] == period]
        k = len(block) * 5 // 1000
        blocks.append(block[:k])
    choices["hourly_5_per_1000"] = np.concatenate(blocks)
    results = {}
    for name, chosen in choices.items():
        selected = np.zeros(len(labels), bool)
        selected[chosen] = True
        results[name] = {**counts(labels, selected), "fraud_label_amount": float(amounts[chosen] @ labels[chosen]),
                         "fraud_by_elapsed_hour": {str(period): int(labels[chosen[periods[chosen] == period]].sum())
                                                  for period in np.unique(periods)}}
    return results


def random_capacity(labels, seconds):
    size = len(labels)
    positives = int(labels.sum())
    result = {}
    for k in QUOTAS:
        k = min(k, size)
        variable = hypergeom(size, positives, k)
        result[f"retrospective_{k}"] = {"reviews": k, "expected_fraud": float(variable.mean()),
                                        "variance_fraud": float(variable.var()),
                                        "central_95_random_draw_interval": variable.ppf((0.025, 0.975)).astype(int).tolist()}
    expectations = []
    variances = []
    used = 0
    codes = seconds // 3600
    for period in np.unique(codes):
        observations = labels[codes == period]
        k = len(observations) * 5 // 1000
        if k:
            variable = hypergeom(len(observations), int(observations.sum()), k)
            expectations.append(float(variable.mean()))
            variances.append(float(variable.var()))
        used += k
    result["hourly_5_per_1000"] = {"reviews": used, "expected_fraud": sum(expectations), "variance_fraud": sum(variances)}
    return result


def compare(arms, labels, seconds, all_scores):
    contrasts = {}
    selected = [arm for arm in ARMS if arm[2] == "full" and arm[1] in ("weighted", "random_over", "random_under", "smote")]
    for arm in selected:
        family, treatment, _, seed = arm
        candidate = name_for(arm)
        control = name_for((family, "unweighted", "full", 1702))
        def difference(policy):
            return arms[candidate]["policies"][policy]["f1"] - arms[control]["policies"][policy]["f1"]
        fixed = difference("common_calibrated_0_50")
        tuned = difference("validation_f1")
        contrasts[candidate] = {"family": family, "treatment": treatment, "seed": seed,
                                "common_calibrated_threshold_f1_delta": fixed, "validation_tuned_f1_delta": tuned,
                                "common_raw_threshold_f1_delta": difference("common_raw_0_50"),
                                "attenuation": fixed - tuned}
    primary = "logistic-smote-full-1702"
    baseline = "logistic-unweighted-full-1702"
    periods = seconds // 3600
    estimates = []
    for period in np.unique(periods):
        keep = periods != period
        if not labels[keep].sum():
            continue
        gains = {}
        for policy in ("common_calibrated_0_50", "validation_f1"):
            f1 = {}
            for name in (primary, baseline):
                threshold = arms[name]["policies"][policy]["threshold"]
                chosen = all_scores[name][keep] >= threshold if threshold is not None else np.zeros(int(keep.sum()), bool)
                f1[name] = counts(labels[keep], chosen)["f1"]
            gains[policy] = f1[primary] - f1[baseline]
        estimates.append({"excluded_elapsed_hour": int(period), "attenuation": gains["common_calibrated_0_50"] - gains["validation_f1"]})
    return {"paired_contrasts": contrasts, "primary_arm": primary,
            "interval_status": "Withheld because the public evaluation contains fewer than 24 review-capable hours",
            "leave_one_hour_out_sensitivity": estimates}


def evaluate(data, output, pinned_freeze):
    verify(output / "freeze.json", pinned_freeze)
    commitment = json.loads((output / "freeze.json").read_text(encoding="utf-8"))
    cohort = load_ulb(data, SOURCE_SHA256)
    if cohort.metadata() != commitment["cohort"] or commitment["fitted_arms"] != len(ARMS):
        raise ValueError("Current cohort or arm plan disagrees with the freeze")
    verify(output / "evaluation-rows.npz", commitment["evaluation_rows_sha256"])
    for arm in ARMS:
        name = name_for(arm)
        verify(output / name / "checkpoint.json", commitment["arms"][name])
        receipt_for(output / name, arm, commitment["binding"])
    with np.load(output / "evaluation-rows.npz", allow_pickle=False) as rows:
        keys, seconds, amounts, overlap = (rows[key] for key in ("row_id", "time", "amount", "exact_feature_overlap"))
    outcomes = cohort.final_labels()
    if not np.array_equal(keys, outcomes.index.to_numpy()):
        raise ValueError("Frozen row IDs and evaluation labels have different ordering")
    labels = outcomes.to_numpy()
    output_dir = output / "evaluation"
    output_dir.mkdir(exist_ok=False)
    pd.DataFrame({"source_row_id": keys, "elapsed_seconds": seconds, "amount": amounts, "class": labels,
                  "exact_model_input_overlap": overlap}).to_csv(output_dir / "outcomes.csv", index=False)
    groups = {}
    for population, mask in (("all", np.ones(len(labels), bool)), ("exclude_exact_model_input_overlap", ~overlap)):
        y, t, money, ids = (array[mask] for array in (labels, seconds, amounts, keys))
        arms = {}
        probabilities_by_arm = {}
        for arm in ARMS:
            name = name_for(arm)
            receipt = receipt_for(output / name, arm, commitment["binding"])
            with np.load(output / name / "scores.npz", allow_pickle=False) as scores:
                raw = scores["raw"][mask]
                probabilities_by_arm[name] = scores["probability"][mask]
            arms[name] = scored_metrics(y, raw, probabilities_by_arm[name], receipt["thresholds"], money, t, ids)
            if population == "all":
                pd.DataFrame({"source_row_id": ids, "class": y, "raw_score": raw,
                              "calibrated_probability": probabilities_by_arm[name]}).to_csv(output_dir / f"predictions-{name}.csv", index=False)
        groups[population] = {"rows": len(y), "fraud": int(y.sum()), "arms": arms,
                              "amount_first": capacity(money, y, money, t, ids),
                              "uniform_random": random_capacity(y, t),
                              "paired_threshold_contrast": compare(arms, y, t, probabilities_by_arm)}
    result = {"freeze_sha256": pinned_freeze, "cohort": commitment["cohort"], "provenance": commitment["binding"],
              "development_label_support": commitment["development_label_support"], "populations": groups}
    digest = write_json(output_dir / "results.json", result)
    artifacts = {item.name: sha256(item) for item in sorted(output_dir.iterdir())}
    write_json(output_dir / "receipt.json", {"results_sha256": digest, "freeze_sha256": pinned_freeze,
                                            "artifacts": artifacts})
    return digest
