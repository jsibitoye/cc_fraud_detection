from copy import deepcopy
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from research_pipeline.model_registry import (
    ModelRegistry, RegistryError, RegisteredModel, REQUIRED_DISTRIBUTIONS,
)


class ModelRegistryTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory)
        self.entry = {
            "id": "fixture", "status": "enabled", "allowed_uses": ["research-fixture"],
            "model_format": "catboost-cbm-v1", "classes": [0, 1], "positive_class": 1,
            "model": self.write_artifact("fixture.cbm", b"CBM1 invalid test bytes"),
            "preprocessor": self.write_artifact("state.json", b"{}"),
            "runtime_lock": self.write_artifact("runtime.json", json.dumps({
                "python": platform.python_version(),
                "packages": {name: metadata.version(name) for name in REQUIRED_DISTRIBUTIONS},
            }).encode()),
            "provenance": {"source_revision": "0" * 40, "dataset_sha256": "1" * 64, "split_sha256": "2" * 64},
            "input_schema": {"version": "fixture-v1", "features": ["Amount"]},
            "model_features": ["Amount"],
            "policy": {"id": "fixture-policy", "threshold": 0.3, "score_semantics": "uncalibrated_fraud_score"},
            "calibration": None,
            "evaluation": {"reference": "fixture only", "scope": "software test"},
            "limitations": ["Synthetic fixture"],
        }

    def write_artifact(self, name, data):
        (self.root / name).write_bytes(data)
        return {"path": name, "sha256": hashlib.sha256(data).hexdigest()}

    def open_registry(self, entries):
        data = json.dumps({"schema_version": 1, "models": entries}).encode()
        spec = self.write_artifact("registry.json", data)
        return ModelRegistry.open(self.root, expected_sha256=spec["sha256"])

    def test_inspect_pins_manifest_and_never_loads_artifacts(self):
        registry = self.open_registry([self.entry])
        for filename in ("fixture.cbm", "state.json", "runtime.json"):
            (self.root / filename).unlink()
        result = registry.inspect("fixture")
        result["policy"]["threshold"] = 0.9
        self.assertEqual(registry.inspect("fixture")["policy"]["threshold"], 0.3)
        with self.assertRaisesRegex(RegistryError, "Unknown model ID"):
            registry.inspect("absent")
        with self.assertRaisesRegex(RegistryError, "SHA-256 mismatch"):
            ModelRegistry.open(self.root, expected_sha256="f" * 64)

    def test_duplicate_entries_and_duplicate_json_fields_fail_closed(self):
        with self.assertRaisesRegex(RegistryError, "Duplicate model ID"):
            self.open_registry([self.entry, self.entry])
        spec = self.write_artifact("registry.json", b'{"schema_version":1,"schema_version":1,"models":[]}')
        with self.assertRaisesRegex(RegistryError, "Duplicate JSON field"):
            ModelRegistry.open(self.root, expected_sha256=spec["sha256"])

    def test_artifact_paths_and_roles_are_checked_before_use(self):
        for name in ("../fixture.cbm", "/fixture.cbm", "C:/fixture.cbm", "file.cbm:alternate", "CON.cbm",
                     "./fixture.cbm", "fixture.joblib", "nested\\fixture.cbm"):
            with self.subTest(name=name), self.assertRaises(RegistryError):
                entry = deepcopy(self.entry)
                entry["model"]["path"] = name
                self.open_registry([entry])
        self.entry["runtime_lock"] = deepcopy(self.entry["preprocessor"])
        with self.assertRaisesRegex(RegistryError, "distinct files"):
            self.open_registry([self.entry])

    def test_invalid_threshold_or_calibration_claim_rejected(self):
        for threshold in (True, -0.1, 1.01, "0.5", float("nan")):
            with self.subTest(threshold=threshold), self.assertRaises(RegistryError):
                entry = deepcopy(self.entry)
                entry["policy"]["threshold"] = threshold
                self.open_registry([entry])
        self.entry["policy"]["score_semantics"] = "calibrated_fraud_probability"
        with self.assertRaisesRegex(RegistryError, "uncalibrated"):
            self.open_registry([self.entry])

    def test_manifest_threshold_bounds_are_checked_before_conversion(self):
        self.entry["policy"]["threshold"] = "RAW_THRESHOLD"
        template = json.dumps({"schema_version": 1, "models": [self.entry]}).encode()
        for token, message in (
            (b"1.00000000000000001", "between zero and one"),
            (b"1e400", "outside the supported float range"),
            (b"-1e-400", "outside the supported float range"),
        ):
            with self.subTest(token=token):
                spec = self.write_artifact("registry.json", template.replace(b'"RAW_THRESHOLD"', token))
                with self.assertRaisesRegex(RegistryError, message):
                    ModelRegistry.open(self.root, expected_sha256=spec["sha256"])

        token = b"0.30000000000000001"
        spec = self.write_artifact("registry.json", template.replace(b'"RAW_THRESHOLD"', token))
        registry = ModelRegistry.open(self.root, expected_sha256=spec["sha256"])
        threshold = registry.inspect("fixture")["policy"]["threshold"]
        self.assertIs(type(threshold), float)
        self.assertEqual(threshold, float(token))

    def test_disallowed_use_and_wrong_hash_prevent_deserialization(self):
        registry = self.open_registry([self.entry])
        (self.root / "fixture.cbm").write_bytes(b"CBM1 changed after approval")
        with patch("catboost.CatBoostClassifier.load_model") as loader:
            with self.assertRaisesRegex(RegistryError, "unavailable for the requested purpose"):
                registry.load("fixture", purpose="research-replay")
            with self.assertRaisesRegex(RegistryError, "SHA-256 mismatch for fixture.cbm"):
                registry.load("fixture", purpose="research-fixture")
            loader.assert_not_called()

    def test_score_uses_positive_label_and_includes_threshold_ties(self):
        class ConstantModel:
            classes_ = np.array([1, 0])

            def predict_proba(self, frame):
                return np.tile([0.3, 0.7], (len(frame), 1))

        self.entry["classes"] = [1, 0]
        model = RegisteredModel(self.entry, "f" * 64, ConstantModel())
        output = model.score(pd.DataFrame({"Amount": [32.5]}))[0]
        self.assertEqual(output["score"], 0.3)
        self.assertTrue(output["review"])
        self.assertEqual(output["registry_sha256"], "f" * 64)
        self.assertEqual(output["score_semantics"], "uncalibrated_fraud_score")
        extended = model.score(pd.DataFrame({"Amount": [np.longdouble("32.5")]}, dtype=object))[0]
        self.assertEqual(extended["score"], output["score"])

        different_schema = deepcopy(self.entry)
        different_schema["input_schema"]["features"] = ["MerchantRisk"]
        different = RegisteredModel(different_schema, "f" * 64, ConstantModel())
        other = different.score(pd.DataFrame({"MerchantRisk": [32.5]}))[0]
        self.assertNotEqual(other["input_fingerprint"], output["input_fingerprint"])


if __name__ == "__main__":
    unittest.main()
