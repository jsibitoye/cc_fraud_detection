"""Characterize the unchanged historical implementation before M1.

Positive characterization of open defects, never service acceptance evidence.
No model training, untrusted deserialization, or research output writes occur.
"""
from pathlib import Path
from hashlib import sha256
import subprocess
import sys
from types import ModuleType
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd

# Deliberately reproduce the historical script import convention in this test.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ml_pipeline_core import CatBoostFeatureSafeModel, LeakageSafeFeatureEngineer


class NumericProbe:
    """Deterministic test double; this is not a trained fraud classifier."""
    def predict_proba(self, X):
        risk = X["CardRisk"].fillna(-1).to_numpy(dtype=float)
        return np.column_stack([1 - risk, risk])


class HistoricalInferenceTests(unittest.TestCase):
    def setUp(self):
        self.training = pd.DataFrame({
            "Amount": [10., 20., 30.], "Category": ["A", "A", "B"],
            "CardRisk": [.1, .2, .3], "AmountPercentile": [0., 0., 0.],
        })
        self.engineer = LeakageSafeFeatureEngineer().fit(self.training)
        self.wrapper = CatBoostFeatureSafeModel(self.engineer, NumericProbe())

    def test_complete_row_does_not_depend_on_companion(self):
        row = self.training.iloc[[0]]
        batch = pd.concat([row, self.training.iloc[[2]]], ignore_index=True)
        np.testing.assert_array_equal(self.wrapper.predict_proba(row)[0], self.wrapper.predict_proba(batch)[0])

    def test_amount_reference_stays_training_only(self):
        before = self.engineer.sorted_amounts_.copy()
        result = self.engineer.transform(pd.DataFrame({"Amount": [1000000.], "AmountPercentile": [0.]}))
        self.assertEqual(result["AmountPercentile"].iloc[0], 1.)
        np.testing.assert_array_equal(self.engineer.sorted_amounts_, before)

    def test_missing_risk_has_the_known_batch_dependence(self):
        """M1-CB: current helper learns a new median from the inference batch."""
        row = self.training.iloc[[0]].copy()
        row["CardRisk"] = np.nan
        batch = pd.concat([row, self.training.iloc[[2]]], ignore_index=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            alone = self.wrapper.predict_proba(row)[0]
            together = self.wrapper.predict_proba(batch)[0]
        # The deliberate probe exposes NaN as -1; the batch median is 0.3.
        # Any unrelated import/error now fails this test instead of being xfail.
        np.testing.assert_array_equal(alone, [2., -1.])
        np.testing.assert_allclose(together, [.7, .3], atol=1e-15, rtol=0)
        self.assertFalse(np.array_equal(alone, together))

    def test_requested_model_root_is_demonstrably_ignored(self):
        """M1-LOAD: the pinned baseline ignored models_root during discovery."""
        source = subprocess.check_output([
            "git", "show", "c8de58f03753418936eaef76bb43bf24f27dd02c:predict.py",
        ], cwd=ROOT)
        self.assertEqual(sha256(source).hexdigest(), "40216ed77a065c3306020af0cf6d7793b35d8cb945631e8375d9c6a68d68f8bb")
        baseline_predict = ModuleType("baseline_predict")
        exec(compile(source, "c8de58f:predict.py", "exec"), vars(baseline_predict))
        requested = "results_standard_research_clean"
        with patch.object(baseline_predict.glob, "glob", return_value=[]) as glob:
            with self.assertRaisesRegex(FileNotFoundError, "No models_\\* directories found"):
                baseline_predict.load_latest_model(models_root=requested)
        self.assertEqual([call.args[0] for call in glob.call_args_list], ["models_*"])


if __name__ == "__main__":
    unittest.main()
