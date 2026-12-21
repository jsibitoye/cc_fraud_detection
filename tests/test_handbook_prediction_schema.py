"""Adversarial synthetic replay inputs; no historical artifacts or fitting."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.verify_handbook_predictions import verify


class PredictionSchemaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.report, self.freeze, self.predictions = (root / name for name in ("report.json", "freeze.json", "predictions.npz"))
        self.freeze.write_text(json.dumps({"benchmarks": {"model": {"thresholds": {"fixed": 0.5}}}}), encoding="utf-8")
        names = ("model", "amount_first", "relative_amount_first")
        self.arrays = dict(row_ids=np.array([1, 2]), days=np.array([140, 140]), labels=np.array([0, 1]),
                           **{name: np.array([0.1, 0.9]) for name in names})
        all_rows = dict(eligible=2, positive_labels=1, alerts=2, tp=1, fp=1, fn=0, tn=0,
                        precision=0.5, recall=1.0, f1=2/3, fpr=1.0, fnr=0.0)
        no_rows = dict(eligible=2, positive_labels=1, alerts=0, tp=0, fp=0, fn=1, tn=1,
                       precision=None, recall=0.0, f1=0.0, fpr=0.0, fnr=1.0)
        threshold = dict(eligible=2, positive_labels=1, alerts=1, tp=1, fp=0, fn=0, tn=1,
                         precision=1.0, recall=1.0, f1=1.0, fpr=0.0, fnr=0.0)
        self.record = dict(freeze_sha256=self.sha(self.freeze), final_rows=2, final_fraud_labels=1,
                           arms={name: {"daily_capacity": {**{str(k): all_rows for k in (25, 50, 100, 200)},
                                                          "0_5_percent": no_rows},
                                        **({"thresholds": {"fixed": threshold}} if name == "model" else {})} for name in names})

    @staticmethod
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def replay(self, **changes):
        np.savez_compressed(self.predictions, **{**self.arrays, **changes})
        self.record["private_prediction_sha256"] = self.sha(self.predictions)
        self.report.write_text(json.dumps(self.record), encoding="utf-8")
        return verify(self.predictions, self.report, self.freeze, report_sha256=self.sha(self.report))

    def test_valid_signed_and_unsigned_ordered_integer_vectors(self):
        for dtype in (np.int64, np.uint64):
            with self.subTest(dtype=dtype):
                result = self.replay(**{key: self.arrays[key].astype(dtype) for key in ("row_ids", "days", "labels")})
                self.assertEqual(result["verified_comparisons"], 16)
                self.assertTrue(result["report_digest_matched"])

    def test_rejects_unsigned_wraparound(self):
        for changes in (dict(row_ids=np.array([2, 1], dtype=np.uint64)),
                        dict(days=np.array([141, 140], dtype=np.uint64))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.replay(**changes)

    def test_rejects_noninteger_dimensions_and_out_of_partition_values(self):
        for changes in (dict(row_ids=np.array([1., 2.])), dict(days=np.array([140.25, 140.75])),
                        dict(days=np.array([140., np.nan])), dict(labels=np.array([0., 1.])),
                        dict(labels=np.array([False, True])), dict(row_ids=np.array([-1, 2])),
                        dict(row_ids=np.array([1, 1_754_155])), dict(days=np.array([139, 140])),
                        dict(days=np.array([182, 183])), dict(labels=np.array([[0], [1]]))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.replay(**changes)

    def test_rejects_model_score_outside_probability_domain(self):
        for scores in (np.array([-0.1, 1.1]), np.array([0.1, 1.1])):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                self.replay(model=scores)

    def test_final_day_claim_when_present_must_match(self):
        self.record["final_days"] = [140, 140]
        self.assertEqual(self.replay()["verified_comparisons"], 16)
        self.record["final_days"] = [140, 182]
        with self.assertRaises(ValueError):
            self.replay()

    def test_unsigned_scores_rank_without_wrapping(self):
        # 25 slots for 26 rows; the only positive has the highest score.
        # With unsigned negation, the 25 zero scores would sort ahead of it.
        self.arrays = dict(row_ids=np.arange(26), days=np.full(26, 140), labels=np.r_[np.zeros(25, dtype=int), 1],
                           **{name: np.r_[np.zeros(25, dtype=np.uint64), np.uint64(1)] for name in self.record["arms"]})
        self.record["final_rows"] = 26
        def metrics(alerts, tp):
            fp = alerts - tp
            return dict(eligible=26, positive_labels=1, alerts=alerts, tp=tp, fp=fp, fn=1-tp, tn=25-fp,
                        precision=tp/alerts if alerts else None, recall=float(tp), f1=2*tp/(alerts+1),
                        fpr=fp/25, fnr=float(1-tp))
        for arm in self.record["arms"].values():
            arm["daily_capacity"] = {"25": metrics(25, 1), **{str(k): metrics(26, 1) for k in (50, 100, 200)},
                                     "0_5_percent": metrics(0, 0)}
            if "thresholds" in arm:
                arm["thresholds"] = {"fixed": metrics(1, 1)}
        self.assertEqual(self.replay()["verified_comparisons"], 16)

    def test_score_type_and_integer_bounds(self):
        for name, scores in (("model", np.array([0.1+0j, 0.9+0j])),
                             ("amount_first", np.array([-1, 2])),
                             ("relative_amount_first", np.array([0, 2**63], dtype=np.uint64))):
            with self.subTest(name=name, scores=scores), self.assertRaises(ValueError):
                self.replay(**{name: scores})
        self.assertEqual(self.replay(amount_first=np.array([100, 200], dtype=np.int64))["verified_comparisons"], 16)
