"""Repeat the verified ULB CatBoost research policy without refitting."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from threading import Lock

from catboost import CatBoostClassifier, Pool
import numpy as np
import pandas as pd

from research_pipeline.benchmark_metrics import assess_capacity
from research_pipeline.ulb_benchmark import ULB_FEATURES, load_ulb
from scripts.reassess_historical_thresholds import select_validation_f1
from scripts.run_ulb_benchmark import _environment, _score_rows

from .dataset import DATASET_ID


ROOT = Path(__file__).resolve().parents[1]
RELEASE_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
FREEZE_SHA256 = "08e73250b6e05a50ce0d91e8950f1fc0a66795be88134e09be6a618f04c75e61"
SOURCE_BYTES = 150_828_752
MODEL_ID = "ulb-catboost-cd9905c"
POLICY_ID = "hourly-review-50-bps-v1"
THRESHOLD_ID = "ulb-validation-f1-ge-v1"
SOURCE = "ULB Machine Learning Group / Worldline, Credit Card Fraud Detection v3"
LICENSE = "Open Database License 1.0 and Database Contents License 1.0"
SOURCE_LINK = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
LICENSE_LINK = "https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud"


def pin(path, expected, max_size=1_000_000):
    if not path.is_file() or path.stat().st_size > max_size:
        raise ValueError(f"Required trusted artifact is absent or oversized: {path.name}")
    with path.open("rb") as source:
        contents = source.read(max_size + 1)
    if len(contents) > max_size or hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"Trusted artifact digest differs: {path.name}")
    return contents


def input_digest(values, elapsed, row_id):
    canonical = json.dumps([int(row_id), float(elapsed), values], separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def ranked_windows(scores, elapsed, row_ids, basis_points=50, block_seconds=3600):
    """Assign the exact benchmark order, capacity and tied boundary for each hour."""
    blocks = np.floor_divide(elapsed.astype(np.int64), block_seconds)
    order = np.lexsort((row_ids, elapsed, -scores, blocks))
    starts = np.flatnonzero(np.r_[True, np.diff(blocks[order]) != 0])
    ranks = np.empty(len(scores), dtype=np.int64)
    windows = {}
    for first, end in zip(starts, np.r_[starts[1:], len(scores)]):
        group = order[first:end]
        ranked = len(group)
        capacity = ranked * basis_points // 10_000
        ranks[group] = np.arange(1, ranked + 1)
        windows[int(blocks[group[0]])] = {
            "eligible": ranked, "capacity": capacity,
            "cutoff": float(scores[group[capacity - 1]]) if capacity else None,
        }
    return blocks, ranks, windows


def threshold_metrics(scores, labels, threshold):
    selected = scores >= threshold
    flags = labels == 1
    found = int(np.count_nonzero(selected & flags))
    reviews = int(selected.sum())
    fraud = int(flags.sum())
    return {"threshold": float(threshold), "reviews": reviews, "frauds_found": found,
            "false_alerts": reviews - found, "misses": fraud - found,
            "precision": found / reviews if reviews else None, "recall": found / fraud if fraud else None}


@dataclass(frozen=True)
class ScoredCohort:
    metadata: dict
    rows: object


class FrozenReviewerModel:
    def __init__(self, run: Path):
        manifest = json.loads(pin(run / "freeze.json", FREEZE_SHA256))
        protocol = ROOT / "docs/research/independent-ulb-benchmark-v1.md"
        pin(protocol, manifest["protocol_sha256"])
        if (manifest["source_sha256"] != RELEASE_SHA256 or manifest["features"] != list(ULB_FEATURES)
                or manifest["runtime"] != _environment() or manifest["primary_budget_bps"] != 50
                or manifest["block_seconds"] != 3600):
            raise ValueError("The runtime or feature contract differs from the frozen ULB policy")
        for item in ("validation.json",):
            pin(run / item, manifest["artifacts"][item])
        state = json.loads(pin(run / "linear-and-calibration.json", manifest["artifacts"]["linear-and-calibration.json"]))
        native = CatBoostClassifier().load_model(blob=pin(run / "catboost.cbm", manifest["artifacts"]["catboost.cbm"]))
        if native.classes_.tolist() != [0, 1] or native.feature_names_ != list(ULB_FEATURES):
            raise ValueError("The verified artifact does not expose the expected fraud class and features")
        self.bundle = {"catboost": native, "logistic": state["logistic"]}
        self.calibration = state["calibration"]
        self.manifest = manifest
        self._access = Lock()

    def registry(self):
        return {
            "model_id": MODEL_ID, "policy_id": POLICY_ID, "threshold_analysis_id": THRESHOLD_ID,
            "release_id": DATASET_ID, "source": SOURCE, "source_url": SOURCE_LINK,
            "license": LICENSE, "license_url": LICENSE_LINK, "source_sha256": RELEASE_SHA256,
            "model_sha256": self.manifest["artifacts"]["catboost.cbm"],
            "preprocessing_sha256": self.manifest["artifacts"]["linear-and-calibration.json"],
            "freeze_sha256": FREEZE_SHA256, "protocol_sha256": self.manifest["protocol_sha256"],
            "source_revision": self.manifest["revision"], "runtime": self.manifest["runtime"],
            "feature_contract": list(ULB_FEATURES), "positive_class": 1,
            "review_budget_bps": self.manifest["primary_budget_bps"],
            "window_seconds": self.manifest["block_seconds"],
            "tie_break": ["score descending", "elapsed time ascending", "source row ascending"],
            "limitations": [
                "Two days of historic anonymized ULB/Worldline transactions with six final review windows.",
                "PCA component meanings and customer identities are unavailable.",
                "Calibration and validation positives are below protocol support minima.",
                "Review capacity is simulated and reports no issuer decisions or realized savings.",
            ],
        }

    def _score(self, features):
        with self._access:
            return _score_rows(self.bundle, self.calibration, features)

    def explain(self, values):
        features = pd.DataFrame([values], columns=ULB_FEATURES)
        with self._access:
            contributions = self.bundle["catboost"].get_feature_importance(
                Pool(features), type="ShapValues", thread_count=1,
            )[0]
        indices = np.argsort(-np.abs(contributions[:-1]), kind="stable")[:5]
        return {
            "base_margin": float(contributions[-1]),
            "raw_margin": float(contributions.sum()),
            "largest_contributions": [
                {"feature": ULB_FEATURES[i], "input": float(values[i]), "margin_shift": float(contributions[i])}
                for i in indices
            ],
        }

    def score_release(self, source: Path) -> ScoredCohort:
        if not source.is_file() or source.stat().st_size != SOURCE_BYTES:
            raise ValueError("File size differs from the authorized ULB research release")
        cohort = load_ulb(source, RELEASE_SHA256)
        quality = cohort.metadata()
        if quality != self.manifest["cohort"]:
            raise ValueError("Dataset structure differs from the verified cohort manifest")
        features = cohort.final_features()
        elapsed = cohort.final_time()
        values = features.to_numpy()
        ids, times = features.index.to_numpy(), elapsed.to_numpy()
        scores = self._score(features)
        blocks, ranks, windows = ranked_windows(scores["catboost"], times, ids)

        validation = cohort.development()["validation"]
        selected = select_validation_f1(validation.labels.to_numpy(), self._score(validation.features)["catboost"])
        shared = {"id": THRESHOLD_ID, "validation": selected, "validation_frauds": int(validation.labels.sum())}
        labels = cohort.final_labels().to_numpy()
        aggregate = assess_capacity(labels, times, ids, scores, reference="logistic",
                                    additional_references=("amount",), budgets_bps=(50, 10, 100),
                                    calibrated=("catboost", "logistic"))
        thresholds = sorted({selected["threshold"], .001, .005, .01, .025, .05, .1, .25, .5})
        metadata = {
            "provenance": self.registry(), "quality": quality, "performance": aggregate,
            "threshold_analysis": {**shared, "final": threshold_metrics(scores["catboost"], labels, selected["threshold"]),
                                   "sensitivity": [threshold_metrics(scores["catboost"], labels, v) for v in thresholds]},
        }

        def rows():
            for i in range(len(ids)):
                hour = int(blocks[i])
                rank = int(ranks[i])
                window = windows[hour]
                in_queue = rank <= window["capacity"]
                predictors = values[i].tolist()
                yield (DATASET_ID, int(ids[i]), float(times[i]), float(values[i, -1]), float(scores["catboost"][i]),
                       int(labels[i]), hour, rank, window["capacity"], window["cutoff"], in_queue,
                       bool(scores["catboost"][i] >= selected["threshold"]),
                       input_digest(predictors, times[i], ids[i]), predictors if in_queue else None)

        return ScoredCohort(metadata, rows())
