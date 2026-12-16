"""Synthetic retrospective and streaming queue claims; no restricted data."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.verify_handbook_predictions import verify


class QueueReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.report, self.freeze, self.predictions = (
            Path(self.temp.name) / name for name in ("report.json", "freeze.json", "predictions.npz"))
        self.labels = np.zeros(120, dtype=np.uint8)
        self.labels[[0, 49, 59, 60, 119]] = 1
        self.days = np.repeat([140, 141], 60)
        self.arrays = {"row_ids": np.arange(120) * 2, "days": self.days, "labels": self.labels,
                       "model": np.r_[np.full(60, .75), np.full(60, .5)],
                       "amount_first": np.arange(120), "relative_amount_first": np.ones(120)}
        self.policies = {"validation_f1": .5, "no_alert": None}
        self.arms = {}
        for name in ("model", "amount_first", "relative_amount_first"):
            scores = self.arrays[name]
            order = sorted(range(120), key=lambda i: (-float(scores[i]), i))
            queues = {str(k): self.matrix([i for d in (140, 141) for i in
                       [j for j in order if self.days[j] == d][:k]]) for k in (25, 50, 100, 200)}
            queues["0_5_percent"] = self.matrix([])
            self.arms[name] = {"daily_capacity": queues,
                               "retrospective_whole_period": {str(k): self.matrix(order[:k]) for k in (25, 50, 100, 200)}}
        self.arms["model"]["thresholds"] = {"validation_f1": self.matrix(range(120)), "no_alert": self.matrix([])}
        self.arms["model"]["stream_first_50_at_validation_threshold"] = self.matrix([*range(50), *range(60, 110)])

    def matrix(self, indices):
        chosen = set(indices)
        alerts, tp = len(chosen), sum(int(self.labels[i]) for i in chosen)
        fp, total, negatives = alerts - tp, 5, 115
        return dict(eligible=120, positive_labels=total, alerts=alerts, tp=tp, fp=fp, fn=total-tp, tn=negatives-fp,
                    precision=tp/alerts if alerts else None, recall=tp/total, f1=2*tp/(alerts+total),
                    fpr=fp/negatives, fnr=(total-tp)/total)

    @staticmethod
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def replay(self, arms=None):
        self.freeze.write_text(json.dumps({"benchmarks": {"model": {"thresholds": self.policies}}}), encoding="utf-8")
        np.savez_compressed(self.predictions, **self.arrays)
        self.report.write_text(json.dumps(dict(freeze_sha256=self.sha(self.freeze),
            private_prediction_sha256=self.sha(self.predictions), final_rows=120, final_fraud_labels=5,
            arms=self.arms if arms is None else arms)), encoding="utf-8")
        return verify(self.predictions, self.report, self.freeze, report_sha256=self.sha(self.report))

    def test_valid_tied_scores_and_two_days(self):
        result = self.replay()
        self.assertEqual(result["verified_comparisons"], 17)
        self.assertEqual(result["verified_retrospective_comparisons"], 12)
        self.assertEqual(result["verified_streaming_arms"], 1)

    def test_retrospective_wrong_claim_or_partial_coverage(self):
        for change in ("wrong", "missing_arm", "missing_capacity", "extra_capacity"):
            with self.subTest(change=change):
                arms = deepcopy(self.arms)
                if change == "wrong":
                    # Different positive count, with a valid internally consistent confusion matrix.
                    arms["model"]["retrospective_whole_period"]["25"] = self.matrix(range(1, 26))
                elif change == "missing_arm":
                    del arms["model"]["retrospective_whole_period"]
                elif change == "missing_capacity":
                    del arms["model"]["retrospective_whole_period"]["25"]
                else:
                    arms["model"]["retrospective_whole_period"]["300"] = self.matrix(range(120))
                with self.assertRaises(ValueError):
                    self.replay(arms)

    def test_streaming_claim_not_ranked_or_unbounded(self):
        arms = deepcopy(self.arms)
        for selected in (range(120), [*range(1, 51), *range(61, 111)]):
            with self.subTest(selected=selected):
                arms["model"]["stream_first_50_at_validation_threshold"] = self.matrix(selected)
                with self.assertRaises(ValueError):
                    self.replay(arms)

    def test_streaming_no_alert_threshold(self):
        self.policies["validation_f1"] = None
        self.arms["model"]["thresholds"]["validation_f1"] = self.matrix([])
        self.arms["model"]["stream_first_50_at_validation_threshold"] = self.matrix([])
        self.assertEqual(self.replay()["verified_streaming_arms"], 1)

    def test_streaming_claim_on_baseline_is_invalid(self):
        arms = deepcopy(self.arms)
        arms["amount_first"]["stream_first_50_at_validation_threshold"] = self.matrix([])
        with self.assertRaises(ValueError):
            self.replay(arms)

    def test_legacy_no_additional_claims(self):
        arms = {name: {key: val for key, val in arm.items() if key not in (
            "retrospective_whole_period", "stream_first_50_at_validation_threshold")}
            for name, arm in self.arms.items()}
        result = self.replay(arms)
        self.assertEqual(result["verified_comparisons"], 17)
        self.assertEqual(result["verified_retrospective_comparisons"], 0)
        self.assertEqual(result["verified_streaming_arms"], 0)
