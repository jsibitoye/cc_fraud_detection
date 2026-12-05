import unittest

import numpy as np

from research_pipeline.ulb_treatment_study import ARMS, capacity, fit_treatment, random_capacity, thresholds


class UlbTreatmentStudyTests(unittest.TestCase):
    def test_matrix_is_prespecified(self):
        self.assertEqual(len(ARMS), 31)
        self.assertEqual(len(set(ARMS)), 31)

    def test_thresholds_keep_ties_together_and_enforce_fpr(self):
        y = np.r_[[0, 1, 1, 1], np.zeros(1000, dtype=int)]
        scores = np.r_[[0.9, 0.9, 0.5, 0.1], np.full(1000, 0.1)]
        expected = {"validation_f1": 0.5, "validation_fpr_0_001": 0.5, "validation_fpr_0_01": 0.5}
        self.assertEqual({k: thresholds(y, scores)[k] for k in expected}, expected)
        tied = thresholds(np.array([0, 1]), np.full(2, 0.2))
        self.assertIsNone(tied["validation_fpr_0_01"])

    def test_amount_rank_and_random_have_the_same_quota(self):
        labels = np.r_[1, np.zeros(199, dtype=int), 1, np.zeros(199, dtype=int)]
        seconds = np.repeat([0, 3600], 200)
        identifiers = np.arange(400)
        scores = np.ones(400)
        ranking = capacity(scores, labels, scores, seconds, identifiers)
        random = random_capacity(labels, seconds)
        self.assertEqual(ranking["hourly_5_per_1000"]["tp"], 2)
        self.assertEqual(ranking["hourly_5_per_1000"]["reviews"], random["hourly_5_per_1000"]["reviews"])
        self.assertAlmostEqual(random["hourly_5_per_1000"]["expected_fraud"], 0.01)

    def test_weight_or_sampling_preserves_fit_only_outcome_types(self):
        fit_X = np.arange(4 * 306, dtype=float).reshape(-1, 4)
        fit_y = np.r_[np.zeros(300, dtype=int), np.ones(6, dtype=int)]
        policies = {"unweighted": 306, "weighted": 306, "random_under": 66, "random_over": 330, "smote": 330}
        for treatment, rows in policies.items():
            features, labels, weights = fit_treatment(fit_X, fit_y, treatment, 1702)
            self.assertEqual(features.shape, (rows, 4))
            self.assertEqual(len(labels), rows)
            self.assertEqual(weights is not None, treatment == "weighted")
        self.assertEqual(int(fit_y.sum()), 6)


if __name__ == "__main__":
    unittest.main()
