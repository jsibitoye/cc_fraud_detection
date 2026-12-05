"""Build a tiny, local, synthetic registry fixture for scoring checks."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re

from catboost import CatBoostClassifier
import pandas as pd

from research_pipeline.catboost_v2 import FittedCatBoostPreprocessorV2
from research_pipeline.preprocessing_state import preprocessor_to_state
from scripts.output_guard import validate_new_output


REQUIRED_RUNTIME = (
    "catboost", "imbalanced-learn", "joblib", "matplotlib", "numpy", "pandas",
    "scikit-learn", "scipy",
)


def _records():
    training = [
        {
            "Amount": amount, "Category": category, "MerchantRisk": risk, "CardRisk": 0.5,
            "Hour": hour, "IsNightTransaction": int(hour in (23, 0, 1, 2, 3, 4, 5)),
            "HighAmountFlag": 0, "AmountPercentile": 0, "AmountToCategoryMedian": 1,
            "AmountZScoreByCategory": 0, "NightHighAmountFlag": 0, "RiskScoreComposite": 0,
        }
        for amount, category, risk, hour in (
            (10, "A", 0.1, 11), (20, "A", 0.2, 6), (25, "B", 0.3, 5), (35, "B", 0.4, 18),
            (45, "B", 0.5, 0), (60, "A", 0.6, 11), (70, "C", 0.7, 23), (90, "C", 0.8, 17),
        )
    ]
    labels = [0, 1, 0, 1, 0, 1, 0, 1]
    scoring = [
        {**training[0], "Amount": None, "MerchantRisk": None, "Category": None},
        {**training[-1], "Category": "NeverSeen", "CardRisk": None},
    ]
    return training, labels, scoring


def _write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _reference(path: Path) -> dict[str, str]:
    return {"path": path.name, "sha256": _digest(path)}


def build_registry_fixture(output: Path, source_revision: str) -> str:
    """Create two thresholds on one synthetic test artifact and return the registry digest."""
    if re.fullmatch(r"[0-9a-f]{40}", source_revision) is None:
        raise ValueError("Source revision must be a full lowercase Git commit hash")
    output = validate_new_output(output, allowed_root=output.parent)
    training, labels, scoring = _records()
    frame = pd.DataFrame(training, dtype=object)
    preprocessing = FittedCatBoostPreprocessorV2().fit(frame)
    transformed = preprocessing.transform(frame)
    model = CatBoostClassifier(
        iterations=3, depth=2, random_seed=1702, thread_count=1,
        allow_writing_files=False, verbose=False,
    )
    model.fit(transformed, labels, cat_features=preprocessing.categorical_columns_)
    state = preprocessor_to_state(preprocessing)
    runtime = {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in REQUIRED_RUNTIME},
    }

    output.mkdir()
    model_path = output / "fixture.cbm"
    preprocessing_path = output / "preprocessor.json"
    runtime_path = output / "runtime.json"
    dataset_path = output / "dataset.json"
    split_path = output / "split.json"
    model.save_model(str(model_path), format="cbm")
    _write_json(preprocessing_path, state)
    _write_json(runtime_path, runtime)
    _write_json(dataset_path, {"rows": training + scoring, "labels": labels + [None] * len(scoring)})
    _write_json(split_path, {
        "fit": list(range(len(training))),
        "score": list(range(len(training), len(training) + len(scoring))),
    })
    _write_json(output / "records.json", scoring)

    common = {
        "status": "enabled",
        "allowed_uses": ["research-fixture"],
        "model_format": "catboost-cbm-v1",
        "model": _reference(model_path),
        "preprocessor": _reference(preprocessing_path),
        "runtime_lock": _reference(runtime_path),
        "provenance": {
            "source_revision": source_revision,
            "dataset_sha256": _digest(dataset_path),
            "split_sha256": _digest(split_path),
        },
        "input_schema": {"version": "research-frame-v2", "features": list(frame.columns)},
        "model_features": list(transformed.columns),
        "classes": model.classes_.tolist(),
        "positive_class": 1,
        "calibration": None,
        "evaluation": {"reference": "synthetic registry software fixture", "scope": "interface mechanics"},
        "limitations": ["Deterministic synthetic fixture for software verification."],
    }
    entries = [
        {
            **common, "id": f"fixture-{name}",
            "policy": {
                "id": f"fixture-{name}-v1", "threshold": threshold,
                "score_semantics": "uncalibrated_fraud_score",
            },
        }
        for name, threshold in (("all", 0.0), ("none", 1.0))
    ]
    registry = output / "registry.json"
    _write_json(registry, {"schema_version": 1, "models": entries})
    return _digest(registry)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic scoring fixture in a fresh directory.",
    )
    parser.add_argument("--output", required=True, type=Path, help="New directory under an existing parent")
    parser.add_argument("--source-revision", required=True, help="Full Git source revision")
    args = parser.parse_args(argv)
    try:
        digest = build_registry_fixture(args.output, args.source_revision)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"registry_sha256": digest, "model_ids": ["fixture-all", "fixture-none"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
