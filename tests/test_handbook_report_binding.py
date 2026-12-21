"""Synthetic custody checks: no model loading, no restricted predictions."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import verify_handbook_predictions as replay


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReportBindingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.report, self.freeze, self.predictions = (root / name for name in ("report.json", "freeze.json", "predictions.npz"))
        self.freeze.write_text(json.dumps({"benchmarks": {"model": {"thresholds": {"fixed": 0.5}}}}), encoding="utf-8")
        names = ("model", "amount_first", "relative_amount_first")
        np.savez(self.predictions, row_ids=np.array([1, 2]), days=np.array([140, 140]),
                 labels=np.array([0, 1]), **{name: np.array([0.1, 0.9]) for name in names})
        all_rows = dict(eligible=2, positive_labels=1, alerts=2, tp=1, fp=1, fn=0, tn=0,
                        precision=0.5, recall=1.0, f1=2/3, fpr=1.0, fnr=0.0)
        no_rows = dict(eligible=2, positive_labels=1, alerts=0, tp=0, fp=0, fn=1, tn=1,
                       precision=None, recall=0.0, f1=0.0, fpr=0.0, fnr=1.0)
        threshold = dict(eligible=2, positive_labels=1, alerts=1, tp=1, fp=0, fn=0, tn=1,
                         precision=1.0, recall=1.0, f1=1.0, fpr=0.0, fnr=0.0)
        self.record = dict(freeze_sha256=sha(self.freeze), private_prediction_sha256=sha(self.predictions),
                           final_rows=2, final_fraud_labels=1, arms={name: {
                               "daily_capacity": {**{str(k): all_rows for k in (25, 50, 100, 200)}, "0_5_percent": no_rows},
                               **({"thresholds": {"fixed": threshold}} if name == "model" else {})} for name in names})
        self.write_report()
        self.expected = sha(self.report)

    def write_report(self):
        self.report.write_text(json.dumps(self.record), encoding="utf-8")

    def run_replay(self, **kwargs):
        return replay.verify(self.predictions, self.report, self.freeze, **kwargs)

    def test_anchor_and_legacy_disclosure(self):
        anchored = self.run_replay(report_sha256=self.expected)
        self.assertEqual(anchored["verified_comparisons"], 16)
        self.assertEqual(anchored["report_sha256"], self.expected)
        self.assertIs(anchored["report_digest_matched"], True)
        self.assertIs(self.run_replay()["report_digest_matched"], False)

    def test_changed_unchecked_claim_rejected_by_anchor(self):
        self.record["unchecked_claim"] = "changed"
        self.write_report()
        self.assertEqual(self.run_replay()["verified_comparisons"], 16)
        with self.assertRaisesRegex(ValueError, "Report differs"):
            self.run_replay(report_sha256=self.expected)

    def test_missing_arms_cannot_produce_successful_partial_replay(self):
        for name in ("model", "amount_first", "relative_amount_first"):
            with self.subTest(name=name):
                original = self.record["arms"].pop(name)
                self.write_report()
                with self.assertRaisesRegex(ValueError, "Report arms differ"):
                    self.run_replay()
                self.record["arms"][name] = original
        self.record["arms"] = {}
        self.write_report()
        with self.assertRaisesRegex(ValueError, "Report arms differ"):
            self.run_replay()

    def test_snapshot_limit_and_wrong_digest(self):
        with self.assertRaisesRegex(ValueError, "Report differs"):
            self.run_replay(report_sha256="0" * 64)
        with patch.object(replay, "SNAPSHOT_LIMIT", 32):
            with self.assertRaisesRegex(ValueError, "snapshot limit"):
                self.run_replay()

    def test_report_path_replacement_after_hash_does_not_change_parsed_bytes(self):
        original = replay.hashlib.sha256
        def replace_after_hash(data):
            self.report.write_text("{}", encoding="utf-8")
            return original(data)
        with patch.object(replay.hashlib, "sha256", side_effect=replace_after_hash):
            result = self.run_replay(report_sha256=self.expected)
        self.assertEqual(result["verified_comparisons"], 16)
        self.assertEqual(self.report.read_text(encoding="utf-8"), "{}")
