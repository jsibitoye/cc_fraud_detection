"""Synthetic scenario replay controls; no original source, predictions or fitted model."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.verify_handbook_predictions import verify


class ScenarioReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.report, self.freeze, self.predictions = (
            Path(self.temp.name) / name for name in ("report.json", "freeze.json", "predictions.npz"))
        self.freeze.write_text(json.dumps({"benchmarks": {"model": {"thresholds": {"fixed": 0.5}}}}), encoding="utf-8")
        self.labels = np.zeros(60, dtype=np.uint8)
        self.labels[[0, 10, 59]] = 1
        self.scenario = np.zeros(60, dtype=np.uint8)
        self.scenario[[0, 10, 59]] = [1, 2, 3]
        self.arrays = {"row_ids": np.arange(60), "days": np.full(60, 140), "labels": self.labels,
                       "scenario": self.scenario, "model": np.linspace(1, 0, 60),
                       "relative_amount_first": np.linspace(1, 0, 60), "amount_first": np.linspace(0, 1, 60)}
        self.arms = {}
        for name in ("model", "relative_amount_first", "amount_first"):
            order = list(range(59, -1, -1)) if name == "amount_first" else list(range(60))
            self.arms[name] = {"daily_capacity": {str(k): self.matrix(order[:k]) for k in (25, 50, 100, 200)},
                               "daily_50_scenarios": {str(code): {"eligible_fraud": 1,
                                   "fraud_found": int(index in order[:50])}
                                   for code, index in enumerate((0, 10, 59), 1)}}
            self.arms[name]["daily_capacity"]["0_5_percent"] = self.matrix([])
        self.arms["model"]["thresholds"] = {"fixed": self.matrix(range(30))}

    @staticmethod
    def matrix(indices):
        chosen = set(indices)
        alerts, tp = len(chosen), len(chosen & {0, 10, 59})
        fp = alerts - tp
        return dict(eligible=60, positive_labels=3, alerts=alerts, tp=tp, fp=fp, fn=3-tp, tn=57-fp,
                    precision=tp/alerts if alerts else None, recall=tp/3, f1=2*tp/(alerts+3),
                    fpr=fp/57, fnr=(3-tp)/3)

    @staticmethod
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def replay(self, arrays=None, arms=None):
        np.savez_compressed(self.predictions, **(self.arrays if arrays is None else arrays))
        self.report.write_text(json.dumps(dict(freeze_sha256=self.sha(self.freeze),
            private_prediction_sha256=self.sha(self.predictions), final_rows=60, final_fraud_labels=3,
            arms=self.arms if arms is None else arms)), encoding="utf-8")
        # Fixture digest, not independently authenticated source provenance.
        return verify(self.predictions, self.report, self.freeze, report_sha256=self.sha(self.report))

    def test_valid_scenarios_are_replayed_for_each_arm(self):
        result = self.replay()
        self.assertEqual(result["verified_comparisons"], 16)
        self.assertEqual(result["verified_scenario_arms"], 3)
        self.assertIs(result["scenario_vector_checked"], True)

    def test_scenario_claims_cannot_swap_counts_while_preserving_total(self):
        arms = deepcopy(self.arms)
        claims = arms["model"]["daily_50_scenarios"]
        claims["1"]["fraud_found"], claims["3"]["fraud_found"] = 0, 1
        with self.assertRaisesRegex(ValueError, "Scenario comparison differs"):
            self.replay(arms=arms)

    def test_invalid_scenario_codes_and_label_disagreement(self):
        for index, code in ((0, 0), (1, 1), (59, 4)):
            with self.subTest(index=index, code=code):
                scenario = self.scenario.copy()
                scenario[index] = code
                with self.assertRaisesRegex(ValueError, "scenario codes"):
                    self.replay(arrays={**self.arrays, "scenario": scenario})

    def test_scenario_claims_require_vector_and_complete_arm_coverage(self):
        without_scenario = {key: value for key, value in self.arrays.items() if key != "scenario"}
        with self.assertRaisesRegex(ValueError, "require the prediction scenario vector"):
            self.replay(arrays=without_scenario)
        arms = deepcopy(self.arms)
        del arms["model"]["daily_50_scenarios"]
        with self.assertRaisesRegex(ValueError, "every arm"):
            self.replay(arms=arms)

    def test_invalid_claim_types_and_keys(self):
        for replacement in (None, {"1": {"eligible_fraud": 1, "fraud_found": 1}},
                            {**self.arms["model"]["daily_50_scenarios"],
                             "1": {"eligible_fraud": True, "fraud_found": 1}},
                            {**self.arms["model"]["daily_50_scenarios"],
                             "1": {"eligible_fraud": 1, "fraud_found": 1, "extra": 0}}):
            with self.subTest(replacement=replacement):
                arms = deepcopy(self.arms)
                arms["model"]["daily_50_scenarios"] = replacement
                with self.assertRaisesRegex(ValueError, "Scenario comparison differs"):
                    self.replay(arms=arms)

    def test_legacy_report_is_explicit_about_unchecked_scenarios(self):
        arms = {name: {k: v for k, v in arm.items() if k != "daily_50_scenarios"}
                for name, arm in self.arms.items()}
        without_scenario = {key: value for key, value in self.arrays.items() if key != "scenario"}
        result = self.replay(arrays=without_scenario, arms=arms)
        self.assertEqual(result["verified_comparisons"], 16)
        self.assertEqual(result["verified_scenario_arms"], 0)
        self.assertIs(result["scenario_vector_checked"], False)
        result = self.replay(arms=arms)
        self.assertEqual(result["verified_scenario_arms"], 0)
        self.assertIs(result["scenario_vector_checked"], True)
