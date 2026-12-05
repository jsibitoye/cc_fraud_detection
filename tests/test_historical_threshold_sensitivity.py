import unittest

import numpy as np

from scripts.reassess_historical_thresholds import select_validation_f1


class HistoricalThresholdSensitivityTests(unittest.TestCase):
    def test_exact_f1_tie_prefers_fewer_alerts(self):
        # The one top prediction and all four predictions each have F1 of 2/3.
        selected = select_validation_f1(np.array([1, 0, 0, 1]), np.array([0.96, 0.7, 0.6, 0.59]))
        self.assertEqual(selected, {"threshold": 0.96, "alerts": 1, "f1": 2 / 3})

    def test_equal_scores_are_selected_together(self):
        selected = select_validation_f1(np.array([1, 0, 1, 0]), np.array([0.05, 0.07, 0.05, 0.01]))
        self.assertEqual(selected, {"threshold": 0.05, "alerts": 3, "f1": 0.8})


if __name__ == "__main__":
    unittest.main()
