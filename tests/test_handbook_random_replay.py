"""Synthetic random-baseline replay with an independent rational oracle."""
from copy import deepcopy
from fractions import Fraction
import unittest

import numpy as np

from research_pipeline.handbook_random_replay import verify_random_review


class RandomReviewTests(unittest.TestCase):
    def setUp(self):
        self.groups = [(3, 1), (201, 9), (400, 40)]
        self.days = np.repeat([140, 142, 143], [n for n, _ in self.groups])
        self.labels = np.concatenate([np.array([1] * p + [0] * (n - p)) for n, p in self.groups])
        self.report = {"random_daily_capacity": {str(k): self.oracle(k) for k in (25, 50, 100, 200)},
                       "random_daily_0_5_percent": self.oracle(None)}

    def oracle(self, capacity):
        sizes = [min(n, capacity) if capacity is not None else n // 200 for n, _ in self.groups]
        n, p = (sum(row[i] for row in self.groups) for i in (0, 1))
        alerts = sum(sizes)
        tp = sum(Fraction(k * f, m) for k, (m, f) in zip(sizes, self.groups))
        return dict(eligible=n, positive_labels=p, alerts=alerts, expected_tp=float(tp),
                    expected_fp=float(alerts - tp), expected_fn=float(p - tp),
                    expected_tn=float(n - p - alerts + tp),
                    expected_precision=float(tp / alerts) if alerts else None,
                    expected_recall=float(tp / p) if p else None)

    def verify(self, report):
        return verify_random_review(report, self.labels, self.days)

    def test_all_five_policies_and_legacy(self):
        self.assertEqual(self.verify(self.report), 5)
        self.assertEqual(self.verify({}), 0)

    def test_every_replayed_metric_rejects_mutation(self):
        for key, value in self.report["random_daily_capacity"]["50"].items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                report = deepcopy(self.report)
                report["random_daily_capacity"]["50"][key] = value + 1
                self.verify(report)

    def test_missing_or_extra_capacities_and_partial_family(self):
        for kind in ("missing", "extra", "family", "metric"):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                report = deepcopy(self.report)
                if kind == "missing":
                    del report["random_daily_capacity"]["25"]
                elif kind == "extra":
                    report["random_daily_capacity"]["10"] = self.oracle(10)
                elif kind == "family":
                    del report["random_daily_0_5_percent"]
                else:
                    del report["random_daily_0_5_percent"]["expected_tp"]
                self.verify(report)

    def test_proportional_rounding_and_numeric_types(self):
        for key, value in (("alerts", 4), ("alerts", 3.0), ("expected_tp", True),
                           ("expected_tp", float("inf")), ("expected_tp", float("nan"))):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                report = deepcopy(self.report)
                report["random_daily_0_5_percent"][key] = value
                self.verify(report)

    def test_empty_review_and_no_fraud(self):
        self.groups = [(3, 0), (4, 0)]
        self.days = np.repeat([140, 141], [3, 4])
        self.labels = np.zeros(7, dtype=int)
        report = {"random_daily_capacity": {str(k): self.oracle(k) for k in (25, 50, 100, 200)},
                  "random_daily_0_5_percent": self.oracle(None)}
        self.assertEqual(self.verify(report), 5)

    def test_amount_claim_outside_scope(self):
        report = deepcopy(self.report)
        report["random_daily_0_5_percent"]["expected_fraud_amount_simulation_units"] = 999
        self.assertEqual(self.verify(report), 5)


class RandomReviewIntegrationTests(unittest.TestCase):
    def test_replay_rejects_tampered_random_claims(self):
        import hashlib
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from scripts.verify_handbook_predictions import verify
        from research_pipeline.handbook_metrics import confusion

        with TemporaryDirectory() as directory:
            root = Path(directory)
            prediction, freeze, report = (root / name for name in ("pred.npz", "freeze.json", "report.json"))
            labels, days = np.array([0, 1]), np.array([140, 140])
            scores = np.array([0.1, 0.9])
            arms = ("model", "amount_first", "relative_amount_first")
            np.savez(prediction, row_ids=np.array([1, 2]), days=days, labels=labels,
                     **{name: scores for name in arms})
            freeze.write_text(json.dumps({"benchmarks": {"model": {"thresholds": {"fixed": 0.5}}}}))
            sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            all_rows = confusion(labels, np.ones(2, dtype=bool))
            no_rows = confusion(labels, np.zeros(2, dtype=bool))
            fixed = dict(eligible=2, positive_labels=1, alerts=2, expected_tp=1.0,
                         expected_fp=1.0, expected_fn=0.0, expected_tn=0.0,
                         expected_precision=0.5, expected_recall=1.0)
            none = dict(fixed, alerts=0, expected_tp=0.0, expected_fp=0.0,
                        expected_fn=1.0, expected_tn=1.0, expected_precision=None, expected_recall=0.0)
            record = dict(final_rows=2, final_fraud_labels=1, freeze_sha256=sha(freeze),
                          private_prediction_sha256=sha(prediction), arms={name: {
                              "daily_capacity": {**{str(k): all_rows for k in (25, 50, 100, 200)}, "0_5_percent": no_rows},
                              **({"thresholds": {"fixed": confusion(labels, scores >= 0.5)}} if name == "model" else {})} for name in arms},
                          random_daily_capacity={str(k): dict(fixed) for k in (25, 50, 100, 200)},
                          random_daily_0_5_percent=none)
            report.write_text(json.dumps(record))
            result = verify(prediction, report, freeze)
            self.assertEqual(result["verified_comparisons"], 16)
            for key in ("expected_tp", "alerts", "expected_recall"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    changed = deepcopy(record)
                    changed["random_daily_capacity"]["50"][key] += 1
                    report.write_text(json.dumps(changed))
                    verify(prediction, report, freeze)

            with self.subTest(scope="complete"):
                self.assertEqual(result.get("verified_random_review_policies"), 5)
            del record["random_daily_capacity"]
            del record["random_daily_0_5_percent"]
            report.write_text(json.dumps(record))
            with self.subTest(scope="legacy"):
                self.assertEqual(verify(prediction, report, freeze).get("verified_random_review_policies"), 0)
