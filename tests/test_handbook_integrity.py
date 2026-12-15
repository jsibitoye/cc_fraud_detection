"""Deterministic input changes in the real Handbook parsers. No model fitting."""

from contextlib import contextmanager
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from research_pipeline import handbook_data as data
from scripts import handbook_benchmark as runner
from scripts.verify_handbook_predictions import verify


def csv_bytes(frame):
    return gzip.compress(frame.to_csv(index=False, lineterminator="\n").encode(), mtime=0)


@contextmanager
def replace_after_read(path, replacement):
    """Replace the actual file when the first binary read finishes, before parsing."""
    original = path.read_bytes()
    real_open = Path.open
    replaced = False

    @contextmanager
    def first_read():
        nonlocal replaced
        with real_open(path, "rb") as stream:
            yield stream
        replaced = True
        path.write_bytes(replacement)
        assert path.read_bytes() == replacement != original

    def intercept(target, mode="r", *args, **kwargs):
        if target == path and mode == "rb" and not replaced:
            return first_read()
        return real_open(target, mode, *args, **kwargs)

    try:
        with patch.object(Path, "open", intercept):
            yield
        assert replaced, "The intended read was never exercised"
    finally:
        path.write_bytes(original)


class HandbookIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, HANDBOOK_RUN_SOURCE_REVISION="fixture"))
        self.enterContext(patch.object(runner, "version", return_value="fixture"))
        self.enterContext(patch.object(runner, "_memory", return_value={}))
        self.enterContext(patch.object(data, "SOURCE_ROWS", data.DAYS))
        day = np.arange(data.DAYS)
        seconds = day * data.DAY_SECONDS + day + 1
        dates = pd.to_datetime(seconds, unit="s", origin="2018-04-01").strftime("%Y-%m-%d %H:%M:%S")
        self.frame = pd.DataFrame(dict(zip(data.SOURCE_COLUMNS, (
            day, dates, day * 0, day * 0, day + 1.0, seconds, day, day % 2, day % 2), strict=True)))
        self.source = self.root / "transactions.csv.gz"
        self.source.write_bytes(csv_bytes(self.frame))
        self.source_sha = data.sha256(self.source)
        roles, duplicates = data.split_roles(self.frame.assign(amount_cents=(day + 1) * 100))
        self.split = self.root / "split-assignment.npz"
        np.savez_compressed(self.split, **roles, duplicates=duplicates)
        artifact = self.root / "inert.joblib"
        artifact.write_bytes(b"never deserialized")
        self.scores = np.linspace(0.1, 0.9, len(roles["final"]))
        benchmarks = {}
        for name, *_ in runner.jobs():
            score = self.root / f"{name}.npy"
            np.save(score, self.scores, allow_pickle=False)
            benchmarks[name] = {"artifact": artifact.name, "artifact_sha256": data.sha256(artifact),
                                "scores": score.name, "scores_sha256": data.sha256(score),
                                "thresholds": {"fixed_0_50": 0.5, "validation_f1": 0.5}}
        self.manifest = self.root / "freeze.json"
        self.manifest.write_text(json.dumps({
            "source_sha256": self.source_sha, "source_bytes": self.source.stat().st_size,
            "protocol_sha256": data.sha256(runner.PROTOCOL), "python": platform.python_version(),
            "code_sha256": {p: data.sha256(runner.ROOT / p) for p in runner.IMPLEMENTATION},
            "dependencies": dict.fromkeys(runner.FIT_DEPENDENCIES, "fixture"),
            "split_sha256": data.sha256(self.split), "benchmarks": benchmarks}), encoding="utf-8")
        self.freeze_sha = data.sha256(self.manifest)
        self.predictions = self.root / "evaluation-predictions.npz"
        self.report = self.root / "evaluation.json"
        self.access = self.root / "final-label-access.json"

    def evaluate(self):
        runner.evaluate(self.source, self.source_sha, self.root, self.freeze_sha, None)
        return json.loads(self.report.read_bytes())

    def test_development_label_change_before_freeze(self):
        edited = self.frame.copy()
        edited.loc[2, list(data.LABEL_COLUMNS)] = 1
        reader = data.read_outcomes

        def read(snapshot, *, nrows):
            self.assertEqual(nrows, 140)
            self.source.write_bytes(csv_bytes(edited))
            labels = reader(snapshot, nrows=nrows)
            self.assertEqual(len(labels), 140)
            self.assertEqual(labels.loc[2, "TX_FRAUD"], 0, "development label changed")
            return labels

        with patch.object(data, "read_outcomes", read), patch.object(data, "build_features", side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                runner.freeze(self.source, self.source_sha, self.root, None)
        self.assertFalse(self.access.exists())

    def test_transient_final_label_change_preserves_original_audit(self):
        original = self.source.read_bytes()
        edited = self.frame.copy()
        edited.loc[140, list(data.LABEL_COLUMNS)] = 1
        reader = data.read_outcomes

        def read(snapshot):
            self.assertTrue(json.loads(self.access.read_bytes())["all_splits_and_scores_verified"])
            self.source.write_bytes(csv_bytes(edited))
            self.assertNotEqual(data.sha256(self.source), self.source_sha)
            try:
                return reader(snapshot)
            finally:
                self.source.write_bytes(original)

        with patch.object(data, "read_outcomes", read):
            report = self.evaluate()
        audit = json.loads((self.root / "source-audit.json").read_bytes())
        self.assertEqual(data.sha256(self.source), self.source_sha)
        for record in (audit, report["context"]):
            self.assertEqual((record["source_sha256"], record["source_bytes"]), (self.source_sha, len(original)))
        self.assertEqual(report["final_fraud_labels"], 21, "final label count changed under original digest")
        with np.load(self.predictions, allow_pickle=False) as records:
            np.testing.assert_array_equal(records["labels"], self.frame.TX_FRAUD.iloc[140:])

    def test_predictors_and_audit_use_original_source_after_replacement(self):
        edited = self.frame.copy()
        edited.loc[140, "TX_AMOUNT"] = 999.0
        with replace_after_read(self.source, csv_bytes(edited)):
            self.evaluate()
        with np.load(self.predictions, allow_pickle=False) as records:
            self.assertEqual(records["amount_first"][0], 141.0, "predictor changed")
        audit = json.loads((self.root / "source-audit.json").read_bytes())
        self.assertEqual(audit["source_sha256"], self.source_sha)
        self.assertEqual(audit["source_bytes"], self.source.stat().st_size)

    def test_score_replacement(self):
        changed = BytesIO()
        np.save(changed, self.scores[::-1], allow_pickle=False)
        with replace_after_read(self.root / "logistic-a.npy", changed.getvalue()):
            self.evaluate()
        with np.load(self.predictions, allow_pickle=False) as records:
            self.assertEqual(records["logistic-a"][0], 0.1, "score changed")
            np.testing.assert_array_equal(records["logistic-a"], self.scores)

    def test_policy_replacement(self):
        changed = json.loads(self.manifest.read_bytes())
        changed["benchmarks"]["logistic-a"]["thresholds"]["validation_f1"] = 0.99
        with replace_after_read(self.manifest, json.dumps(changed).encode()):
            report = self.evaluate()
        alerts = report["arms"]["logistic-a"]["thresholds"]["validation_f1"]["alerts"]
        self.assertEqual(alerts, int((self.scores >= 0.5).sum()), "policy changed")

    def test_already_changed_inputs_fail_before_final_label_access(self):
        for path in (self.source, self.manifest, self.split, self.root / "logistic-a.npy", self.root / "inert.joblib"):
            with self.subTest(path=path.name), patch.object(data, "read_outcomes") as read:
                original = path.read_bytes()
                path.write_bytes(original + b"changed")
                with self.assertRaises(ValueError):
                    self.evaluate()
                read.assert_not_called()
                self.assertFalse(self.access.exists())
                path.write_bytes(original)

    def test_split_replacement(self):
        changed = BytesIO()
        with np.load(self.split, allow_pickle=False) as frozen:
            arrays = dict(frozen)
        arrays["duplicates"][0] = True
        np.savez_compressed(changed, **arrays)
        with replace_after_read(self.split, changed.getvalue()):
            self.evaluate()
        self.assertTrue(self.access.exists())

    def test_inconsistent_split_or_context_rejected_before_labels(self):
        original = json.loads(self.manifest.read_bytes())
        with np.load(self.split, allow_pickle=False) as frozen:
            arrays = dict(frozen)
        arrays["final"] = arrays["final"][1:]
        np.savez_compressed(self.split, **arrays)
        for key, value, message in (("source_bytes", 0, "source_bytes changed"),
                                    ("code_sha256", {}, "code_sha256 changed"),
                                    ("split_sha256", data.sha256(self.split), "Reconstructed eligible rows")):
            with self.subTest(key=key), patch.object(data, "read_outcomes") as read:
                self.manifest.write_text(json.dumps({**original, key: value}), encoding="utf-8")
                self.freeze_sha = data.sha256(self.manifest)
                with self.assertRaisesRegex(ValueError, message):
                    self.evaluate()
                self.assertFalse(self.access.exists())
                read.assert_not_called()

    def test_replay_uses_verified_policy_and_prediction_bytes(self):
        self.evaluate()
        altered = json.loads(self.manifest.read_bytes())
        altered["benchmarks"]["logistic-a"]["thresholds"] = {}
        for path, replacement in ((self.manifest, json.dumps(altered).encode()), (self.predictions, b"invalid NPZ")):
            with self.subTest(path=path.name), replace_after_read(path, replacement):
                replay = verify(self.predictions, self.report, self.manifest)
                self.assertEqual(replay["verified_comparisons"], 18 * 5 + 16 * 2)
                self.assertEqual(replay["final_fraud_labels"], 21)
            original = path.read_bytes()
            path.write_bytes(replacement)
            with self.assertRaisesRegex(ValueError, "committed evidence digest"):
                verify(self.predictions, self.report, self.manifest)
            path.write_bytes(original)

    def test_plain_csv_and_gzip_skip_unavailable_final_labels_in_development(self):
        self.frame.loc[140:, list(data.LABEL_COLUMNS)] = -1
        compressed = csv_bytes(self.frame)
        for snapshot in (compressed, gzip.decompress(compressed)):
            self.assertTrue(set(data.LABEL_COLUMNS).isdisjoint(data.read_predictors(snapshot)))
            self.assertEqual(len(data.read_outcomes(snapshot, nrows=140)), 140)
            with self.assertRaisesRegex(ValueError, "outside the declared simulator definitions"):
                data.read_outcomes(snapshot)

    def test_snapshot_size_limit(self):
        with patch.object(data, "SNAPSHOT_LIMIT", self.source.stat().st_size - 1):
            with self.assertRaisesRegex(ValueError, "snapshot limit"):
                runner.freeze(self.source, self.source_sha, self.root, None)
        self.assertFalse((self.root / "protocol-receipt.json").exists())

    def test_multichunk_copy_verifies_the_last_byte(self):
        payload = b"a" * (1024**2) + b"b"
        self.source.write_bytes(payload)
        digest = data.sha256(self.source)
        with patch.object(data, "SNAPSHOT_LIMIT", len(payload)):
            self.assertEqual(data.verified_bytes(self.source, digest, "mismatch"), payload)
            self.source.write_bytes(payload[:-1] + b"x")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                data.verified_bytes(self.source, digest, "mismatch")
