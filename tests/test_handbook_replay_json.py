"""Synthetic replay integrity checks for ambiguous report and policy JSON."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.verify_handbook_predictions import verify


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReplayJsonTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.report, self.freeze, self.predictions = (root / name for name in ("report.json", "freeze.json", "predictions.npz"))
        self.freeze.write_text('{"benchmarks":{"model":{"thresholds":{"fixed":0.5}}}}', encoding="utf-8")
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
                           final_rows=2, final_fraud_labels=1, final_days=[140, 140], arms={name: {
                               "daily_capacity": {**{str(k): dict(all_rows) for k in (25, 50, 100, 200)},
                                                  "0_5_percent": dict(no_rows)},
                               **({"thresholds": {"fixed": dict(threshold)}} if name == "model" else {})} for name in names})
        self.write_report()

    def write_report(self):
        self.report.write_text(json.dumps(self.record), encoding="utf-8")

    def replay(self, anchored=False):
        return verify(self.predictions, self.report, self.freeze,
                      report_sha256=sha(self.report) if anchored else None)

    def test_valid_report_retains_legacy_and_anchored_replay(self):
        for anchored in (False, True):
            result = self.replay(anchored)
            self.assertEqual(result["verified_comparisons"], 16)
            self.assertIs(result["report_digest_matched"], anchored)

    def test_duplicate_top_level_and_nested_report_fields(self):
        raw = self.report.read_text(encoding="utf-8")
        for changed in ('{"final_rows":999,' + raw[1:], raw.replace('"tp": 1', '"tp": 999, "tp": 1', 1),
                        raw.replace('"tp": 1', r'"\u0074p": 999, "tp": 1', 1)):
            with self.subTest(changed=changed[:60]):
                self.report.write_text(changed, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Duplicate JSON member"):
                    self.replay()

    def test_duplicate_freeze_threshold_even_when_digest_matches(self):
        self.freeze.write_text('{"benchmarks":{"model":{"thresholds":{"fixed":0.99,"fixed":0.5}}}}', encoding="utf-8")
        self.record["freeze_sha256"] = sha(self.freeze)
        self.write_report()
        with self.assertRaisesRegex(ValueError, "Duplicate JSON member"):
            self.replay(True)

    def test_nonfinite_values_even_in_unchecked_fields(self):
        raw = self.report.read_text(encoding="utf-8")
        for value in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999"):
            with self.subTest(value=value):
                self.report.write_text('{"unverified_extra":' + value + ',' + raw[1:], encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Nonfinite JSON number"):
                    self.replay()

    def test_nonfinite_freeze_value(self):
        self.freeze.write_text('{"benchmarks":{"model":{"thresholds":{"fixed":0.5}}},"extra":1e999}', encoding="utf-8")
        self.record["freeze_sha256"] = sha(self.freeze)
        self.write_report()
        with self.assertRaisesRegex(ValueError, "Nonfinite JSON number"):
            self.replay()

    def test_boolean_and_fractional_representation_of_counts(self):
        original = deepcopy(self.record)
        for key, value in (("tp", True), ("tp", 1.0), ("recall", True), ("fnr", False)):
            with self.subTest(key=key, value=value):
                self.record = deepcopy(original)
                self.record["arms"]["model"]["daily_capacity"]["50"][key] = value
                self.write_report()
                with self.assertRaisesRegex(ValueError, "Daily queue comparison differs"):
                    self.replay()
        for key, value in (("final_fraud_labels", True), ("final_fraud_labels", 1.0), ("final_days", [140.0, 140])):
            with self.subTest(key=key, value=value):
                self.record = deepcopy(original)
                self.record[key] = value
                self.write_report()
                with self.assertRaises(ValueError):
                    self.replay()
