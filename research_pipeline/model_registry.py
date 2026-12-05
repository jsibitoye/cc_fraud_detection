"""Pinned local CatBoost models and explicit research decision policies."""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, InvalidOperation
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path, PureWindowsPath
import platform
import re
import stat


REGISTRY_FILE = "registry.json"
REGISTRY_LIMIT = 1024**2
MODEL_LIMIT = 64 * 1024**2
STATE_LIMIT = 32 * 1024**2
RUNTIME_LIMIT = 64 * 1024
MAX_SCORE_ROWS = 10_000
RESEARCH_USES = {"research-fixture", "research-replay"}
SCORE_SEMANTICS = "uncalibrated_fraud_score"
BOOLEAN_FIELDS = {"IsNightTransaction", "HighAmountFlag", "NightHighAmountFlag"}
REQUIRED_DISTRIBUTIONS = {
    "catboost", "imbalanced-learn", "joblib", "matplotlib", "numpy", "pandas", "scikit-learn", "scipy",
}
IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}")
ENTRY_FIELDS = {
    "id", "status", "allowed_uses", "model_format", "model", "preprocessor", "runtime_lock",
    "provenance", "input_schema", "model_features", "classes", "positive_class", "policy",
    "calibration", "evaluation", "limitations",
}


class RegistryError(ValueError):
    """Registry integrity, compatibility or usage policy violation."""


def _object(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise RegistryError(f"Invalid fields for {label}")
    return value


def _identifier(value, label):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise RegistryError(f"Invalid {label}")


def _digest(value, label, length=64):
    if not isinstance(value, str) or not re.fullmatch(rf"[a-fA-F0-9]{{{length}}}", value):
        raise RegistryError(f"{label} must be a {length}-digit hexadecimal digest")
    return value.lower()


def _strings(value, label):
    if not isinstance(value, list) or not value or not all(isinstance(item, str) and item.strip() for item in value):
        raise RegistryError(f"{label} must contain nonempty strings")
    if len(value) != len(set(value)):
        raise RegistryError(f"Duplicate values in {label}")


def _relative_file(value, suffix):
    if not isinstance(value, str) or not value or len(value) > 240:
        raise RegistryError("Invalid registry artifact path")
    parts = value.split("/")
    if any(not IDENTIFIER.fullmatch(part) or part.endswith(".") or PureWindowsPath(part).is_reserved()
           for part in parts):
        raise RegistryError("Registry artifact paths must use ordinary relative file names")
    path = Path(*parts)
    if path.suffix != suffix:
        raise RegistryError(f"Artifact role requires a {suffix} file")
    return path


def _path_metadata(path: Path):
    if ".." in path.parts:
        raise RegistryError("Parent traversal is forbidden in registry paths")
    try:
        for component in (*reversed(path.parents), path):
            info = component.lstat()
            redirected = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            if stat.S_ISLNK(info.st_mode) or redirected:
                raise RegistryError("Redirected registry paths are forbidden")
    except OSError as error:
        raise RegistryError(f"Registry path is unavailable: {path.name}") from error
    return info


def _verified_bytes(path, expected, limit):
    if not stat.S_ISREG(_path_metadata(path).st_mode):
        raise RegistryError(f"Registry artifact must be a regular file: {path.name}")
    try:
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                raise RegistryError(f"Artifact is not a bounded regular file: {path.name}")
            data = stream.read(limit + 1)
    except OSError as error:
        raise RegistryError(f"Unable to read registry artifact: {path.name}") from error
    if len(data) > limit:
        raise RegistryError(f"Artifact exceeds its size limit: {path.name}")
    if hashlib.sha256(data).hexdigest() != expected:
        raise RegistryError(f"SHA-256 mismatch for {path.name}")
    return data


def _json(data, label, *, preserve_decimals=False):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON field")
        return result

    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant {value}")

    def finite_float(value):
        number = float(value)
        significand = value.lower().partition("e")[0]
        underflows = number == 0 and any(digit in "123456789" for digit in significand)
        if not math.isfinite(number) or underflows:
            raise ValueError("JSON number is outside the supported float range")
        return Decimal(value) if preserve_decimals and number else number

    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=unique,
                          parse_constant=invalid_constant, parse_float=finite_float)
    except (ValueError, RecursionError) as error:
        raise RegistryError(f"Invalid UTF-8 JSON for {label}: {error}") from error


def _validate_entry(entry):
    _object(entry, ENTRY_FIELDS, "model entry")
    _identifier(entry["id"], "model ID")
    if entry["status"] not in ("enabled", "disabled") or entry["model_format"] != "catboost-cbm-v1":
        raise RegistryError("Unsupported model status or format")
    _strings(entry["allowed_uses"], "allowed uses")
    if not RESEARCH_USES.issuperset(entry["allowed_uses"]):
        raise RegistryError("Only registered research purposes are supported")
    files = []
    for role, suffix in (("model", ".cbm"), ("preprocessor", ".json"), ("runtime_lock", ".json")):
        spec = _object(entry[role], {"path", "sha256"}, role)
        files.append(_relative_file(spec["path"], suffix).as_posix().casefold())
        _digest(spec["sha256"], role)
    if len(files) != len(set(files)) or REGISTRY_FILE in files:
        raise RegistryError("Registry and artifact roles must refer to distinct files")

    provenance = _object(entry["provenance"], {"source_revision", "dataset_sha256", "split_sha256"}, "provenance")
    _digest(provenance["source_revision"], "source revision", 40)
    for role in ("dataset_sha256", "split_sha256"):
        _digest(provenance[role], role)
    schema = _object(entry["input_schema"], {"version", "features"}, "input schema")
    _identifier(schema["version"], "input schema version")
    _strings(schema["features"], "input features")
    if schema["features"] != entry["model_features"]:
        raise RegistryError("CatBoost v2 requires matching ordered input and model features")
    classes = entry["classes"]
    if not isinstance(classes, list) or any(type(label) is not int for label in classes) or sorted(classes) != [0, 1]:
        raise RegistryError("Class order must enumerate binary integer classes")
    if type(entry["positive_class"]) is not int or entry["positive_class"] != 1:
        raise RegistryError("Fraud must be represented by positive class 1")

    policy = _object(entry["policy"], {"id", "threshold", "score_semantics"}, "decision policy")
    _identifier(policy["id"], "policy ID")
    threshold = policy["threshold"]
    if type(threshold) not in (int, float, Decimal) or not 0 <= threshold <= 1:
        raise RegistryError("Threshold must be a finite number between zero and one")
    if isinstance(threshold, Decimal):
        policy["threshold"] = float(threshold)
    if policy["score_semantics"] != SCORE_SEMANTICS or entry["calibration"] is not None:
        raise RegistryError("This registry version supports uncalibrated fraud scores only")
    evaluation = _object(entry["evaluation"], {"reference", "scope"}, "evaluation")
    for field, value in evaluation.items():
        if not isinstance(value, str) or not value.strip():
            raise RegistryError(f"Evaluation {field} is required")
    _strings(entry["limitations"], "limitations")


def _verify_runtime(lock):
    _object(lock, {"python", "packages"}, "runtime lock")
    if lock["python"] != platform.python_version():
        raise RegistryError("Python version differs from the locked runtime")
    packages = lock["packages"]
    if not isinstance(packages, dict) or not REQUIRED_DISTRIBUTIONS.issubset(packages):
        raise RegistryError("Runtime lock does not enumerate the required packages")
    for name, expected in packages.items():
        _identifier(name, "distribution name")
        if not isinstance(expected, str) or not expected:
            raise RegistryError(f"Invalid locked version for {name}")
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError as error:
            raise RegistryError(f"Locked package is missing: {name}") from error
        if installed != expected:
            raise RegistryError(f"Installed version differs from the runtime lock: {name}")


def checked_feature_float(field, value) -> float:
    """Check exact-valued input before narrowing it to a model float."""
    from .catboost_v2 import DISCRETE_SOURCES

    number = float(value)
    if not math.isfinite(number):
        return number  # The fitted preprocessor rejects nonfinite feature values.
    if value != 0 and number == 0:
        raise RegistryError(f"A nonzero value in {field} would round to zero")
    permitted = (0, 1) if field in BOOLEAN_FIELDS else DISCRETE_SOURCES.get(field)
    if permitted is not None and value not in permitted:
        raise RegistryError(f"{field} requires a permitted integer value")
    if field in ("MerchantRisk", "CardRisk") and not 0 <= value <= 1:
        raise RegistryError(f"{field} requires values between zero and one")
    return number


class ModelRegistry:
    """Inspect or load a manifest identified by its independently supplied SHA-256."""

    def __init__(self, root, registry_sha256, entries):
        self._root = root
        self._registry_sha256 = registry_sha256
        self._entries = entries

    @classmethod
    def open(cls, root: Path, *, expected_sha256: str):
        root = Path(root).absolute()
        digest = _digest(expected_sha256, "Registry SHA-256")
        if not stat.S_ISDIR(_path_metadata(root).st_mode):
            raise RegistryError("Registry root must be a directory")
        manifest = _json(
            _verified_bytes(root / REGISTRY_FILE, digest, REGISTRY_LIMIT), "registry", preserve_decimals=True,
        )
        _object(manifest, {"schema_version", "models"}, "registry")
        if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
            raise RegistryError("Unsupported registry schema version")
        if not isinstance(manifest["models"], list) or not manifest["models"]:
            raise RegistryError("Registry must enumerate at least one model")
        entries = {}
        for entry in manifest["models"]:
            _validate_entry(entry)
            if entry["id"] in entries:
                raise RegistryError("Duplicate model ID")
            entries[entry["id"]] = entry
        return cls(root, digest, entries)

    def inspect(self, model_id: str) -> dict:
        _identifier(model_id, "model ID")
        try:
            return deepcopy(self._entries[model_id])
        except KeyError as error:
            raise RegistryError(f"Unknown model ID: {model_id}") from error

    def _artifact(self, spec, suffix, size):
        return _verified_bytes(self._root / _relative_file(spec["path"], suffix), spec["sha256"].lower(), size)

    def load(self, model_id: str, *, purpose: str):
        entry = self.inspect(model_id)
        if entry["status"] != "enabled" or purpose not in entry["allowed_uses"]:
            raise RegistryError(f"Model {model_id} is unavailable for the requested purpose")
        lock = _json(self._artifact(entry["runtime_lock"], ".json", RUNTIME_LIMIT), "runtime lock")
        _verify_runtime(lock)
        state = _json(self._artifact(entry["preprocessor"], ".json", STATE_LIMIT), "preprocessor")
        model_bytes = self._artifact(entry["model"], ".cbm", MODEL_LIMIT)
        if not model_bytes.startswith(b"CBM1"):
            raise RegistryError("Model does not have a native CatBoost CBM signature")

        from catboost import CatBoostClassifier, CatBoostError
        from .catboost_v2 import FittedCatBoostModelV2
        from .preprocessing_state import preprocessor_from_state

        try:
            preprocessor = preprocessor_from_state(state)
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            raise RegistryError(f"Invalid fitted preprocessing state: {error}") from error
        features = entry["model_features"]
        if list(preprocessor.get_feature_names_out()) != features:
            raise RegistryError("Fitted preprocessing schema differs from the registry")
        try:
            model = CatBoostClassifier().load_model(blob=model_bytes)
        except CatBoostError as error:
            raise RegistryError("Unable to load the verified native CatBoost model") from error
        actual_classes = model.classes_.tolist()
        if (model.feature_names_ != features or actual_classes != entry["classes"]
                or any(type(label) is not int for label in actual_classes)):
            raise RegistryError("Stored model schema or class order differs from the registry")
        categorical = [index for index, name in enumerate(features) if name in preprocessor.categorical_columns_]
        if model.get_cat_feature_indices() != categorical or model.get_text_feature_indices() or model.get_embedding_feature_indices():
            raise RegistryError("Stored model feature types differ from the fitted preprocessing schema")
        return RegisteredModel(entry, self._registry_sha256, FittedCatBoostModelV2(preprocessor, model))


class RegisteredModel:
    def __init__(self, entry, registry_sha256, model):
        self._entry = entry
        self._registry_sha256 = registry_sha256
        self._model = model

    def score(self, frame) -> list[dict]:
        from catboost import CatBoostError
        import numpy as np
        import pandas as pd
        from .catboost_v2 import NUMERIC_COLUMNS, probability_for_class

        if not isinstance(frame, pd.DataFrame) or not 0 < len(frame) <= MAX_SCORE_ROWS:
            raise RegistryError(f"Provide between 1 and {MAX_SCORE_ROWS} named feature rows")
        if frame.columns.has_duplicates:
            raise RegistryError("Feature names must be unique")
        for field in frame.columns.intersection(NUMERIC_COLUMNS):
            for value in frame[field]:
                if field not in BOOLEAN_FIELDS and isinstance(value, (bool, np.bool_)):
                    raise RegistryError(f"{field} requires numeric values without Boolean coercion")
                if isinstance(value, str):
                    try:
                        value = Decimal(value)
                    except InvalidOperation:
                        continue  # The fitted preprocessor reports malformed numeric text.
                if isinstance(value, (Decimal, np.longdouble)):
                    checked_feature_float(field, value)
        try:
            probabilities = self._model.predict_proba(frame)
        except CatBoostError as error:
            raise RegistryError("The verified model could not score these features") from error
        scores = probability_for_class(probabilities, self._model.classes_, self._entry["positive_class"])
        if (len(scores) != len(frame) or not np.isfinite(scores).all()
                or (scores < 0).any() or (scores > 1).any()):
            raise RegistryError("Stored model returned invalid scores")
        schema = self._entry["input_schema"]
        policy = self._entry["policy"]

        def encode_scalar(value):
            if isinstance(value, (Decimal, np.longdouble)):
                return {"numeric_text": str(value)}
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(f"Unsupported fingerprint value: {type(value).__name__}")

        results = []
        for row, score in zip(frame[schema["features"]].itertuples(index=False, name=None), scores, strict=True):
            values = [None if pd.isna(value) else value for value in row]
            encoded = json.dumps([schema["version"], schema["features"], values], separators=(",", ":"),
                                 allow_nan=False, default=encode_scalar)
            results.append({
                "input_fingerprint": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
                "model_id": self._entry["id"],
                "registry_sha256": self._registry_sha256,
                "policy_id": policy["id"],
                "input_schema_version": schema["version"],
                "score": float(score),
                "score_semantics": policy["score_semantics"],
                "threshold": policy["threshold"],
                "review": bool(score >= policy["threshold"]),
            })
        return results
