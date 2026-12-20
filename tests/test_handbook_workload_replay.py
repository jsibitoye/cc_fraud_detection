"""Independent synthetic workload claims, without original amounts or models."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.verify_handbook_predictions import verify


class WorkloadReplayTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.predictions, self.report, self.freeze = (root / name for name in
                                                       ("predictions.npz", "report.json", "freeze.json"))
        scores = np.array([.1, .9, .7, .2])
        models = ("model-a", "model-b")
        names = (*models, "amount_first", "relative_amount_first")
        np.savez(self.predictions, row_ids=np.arange(4), days=np.array([140, 140, 141, 141]),
                 labels=np.array([0, 1, 0, 1]), **{name: scores for name in names})
        self.freeze.write_text(json.dumps({"benchmarks": {name: {"thresholds": {"validation_f1": .5}}
                                                           for name in models}}), encoding="utf-8")
        all_rows = dict(eligible=4, positive_labels=2, alerts=4, tp=2, fp=2, fn=0, tn=0,
                        precision=.5, recall=1., f1=2/3, fpr=1., fnr=0., alerts_per_1000=1000.)
        no_rows = dict(eligible=4, positive_labels=2, alerts=0, tp=0, fp=0, fn=2, tn=2,
                       precision=None, recall=0., f1=0., fpr=0., fnr=1., alerts_per_1000=0.)
        threshold = dict(eligible=4, positive_labels=2, alerts=2, tp=1, fp=1, fn=1, tn=1,
                         precision=.5, recall=.5, f1=.5, fpr=.5, fnr=.5, alerts_per_1000=500.)
        self.arms = {name: {"daily_capacity": {**{str(k): dict(all_rows) for k in (25, 50, 100, 200)},
                                               "0_5_percent": dict(no_rows)},
                            "retrospective_whole_period": {str(k): dict(all_rows) for k in (25, 50, 100, 200)}}
                     for name in names}
        for name in models:
            self.arms[name].update(thresholds={"validation_f1": dict(threshold)},
                                   stream_first_50_at_validation_threshold=dict(threshold),
                                   hypothetical_cost_at_validation_f1=[
                                       {"costs_investigate_false_alert_missed": [1, 0, 20], "total_units": 22},
                                       {"costs_investigate_false_alert_missed": [1, 2, 100], "total_units": 104},
                                       {"costs_investigate_false_alert_missed": [1, 5, 500], "total_units": 507}])

    @staticmethod
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def replay(self, arms=None):
        self.report.write_text(json.dumps(dict(freeze_sha256=self.sha(self.freeze),
            private_prediction_sha256=self.sha(self.predictions), final_rows=4, final_fraud_labels=2,
            arms=self.arms if arms is None else arms)), encoding="utf-8")
        return verify(self.predictions, self.report, self.freeze)

    def test_valid_workloads_and_disclosed_coverage(self):
        result = self.replay()
        self.assertEqual(result["verified_comparisons"], 22)
        self.assertEqual(result["verified_alert_rate_comparisons"], 40)
        self.assertEqual(result["verified_hypothetical_cost_scenarios"], 6)

    def test_workload_rates_are_checked_across_all_replayed_families(self):
        for field, policy in (("daily_capacity", "50"), ("thresholds", "validation_f1"),
                              ("retrospective_whole_period", "25"),
                              ("stream_first_50_at_validation_threshold", None)):
            for value in (True, -1, 9999):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    arms = deepcopy(self.arms)
                    matrix = arms["model-a"][field]
                    if policy is not None:
                        matrix = matrix[policy]
                    matrix["alerts_per_1000"] = value
                    self.replay(arms)

    def test_hypothetical_costs_must_match_fixed_scenarios(self):
        for change in ("wrong_total", "float_total", "boolean_coefficient", "wrong_coefficient", "missing", "extra", "duplicate"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                arms = deepcopy(self.arms)
                costs = arms["model-a"]["hypothetical_cost_at_validation_f1"]
                if change == "wrong_total":
                    costs[0]["total_units"] += 1
                elif change == "float_total":
                    costs[0]["total_units"] = 22.0
                elif change == "boolean_coefficient":
                    costs[0]["costs_investigate_false_alert_missed"][0] = True
                elif change == "wrong_coefficient":
                    costs[0]["costs_investigate_false_alert_missed"][2] = 21
                elif change == "missing":
                    costs.pop()
                elif change == "extra":
                    costs.append(deepcopy(costs[0]))
                else:
                    costs[1] = deepcopy(costs[0])
                self.replay(arms)

    def test_cost_claims_must_cover_only_all_validation_f1_arms(self):
        for change in ("missing_arm", "ranking_arm"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                arms = deepcopy(self.arms)
                if change == "missing_arm":
                    del arms["model-b"]["hypothetical_cost_at_validation_f1"]
                else:
                    arms["amount_first"]["hypothetical_cost_at_validation_f1"] = deepcopy(
                        arms["model-a"]["hypothetical_cost_at_validation_f1"])
                self.replay(arms)

    def test_unfrozen_extra_daily_or_threshold_policies_are_rejected(self):
        for field, policy in (("daily_capacity", "50"), ("thresholds", "validation_f1")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                arms = deepcopy(self.arms)
                arms["model-a"][field]["unfrozen"] = deepcopy(arms["model-a"][field][policy])
                self.replay(arms)

    def test_legacy_omissions_remain_compatible_and_disclosed(self):
        arms = deepcopy(self.arms)
        for arm in arms.values():
            arm.pop("hypothetical_cost_at_validation_f1", None)
            for field in ("daily_capacity", "thresholds", "retrospective_whole_period"):
                for matrix in arm.get(field, {}).values():
                    del matrix["alerts_per_1000"]
            if "stream_first_50_at_validation_threshold" in arm:
                del arm["stream_first_50_at_validation_threshold"]["alerts_per_1000"]
        result = self.replay(arms)
        self.assertEqual(result["verified_comparisons"], 22)
        self.assertEqual(result["verified_alert_rate_comparisons"], 0)
        self.assertEqual(result["verified_hypothetical_cost_scenarios"], 0)
