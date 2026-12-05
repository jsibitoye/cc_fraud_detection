"""Timing-pilot guards and the matched development-fold boundary."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from scripts.run_synthetic_timing_pilot import _cohort, _fit, _partition, _write_report


class SyntheticTimingPilotTests(unittest.TestCase):
    def test_cohort_and_disjoint_split_are_deterministic(self):
        rows = 2000
        frame, labels, groups = _cohort(rows)
        repeated_frame, repeated_labels, repeated_groups = _cohort(rows)
        pd.testing.assert_frame_equal(frame, repeated_frame, check_exact=True)
        np.testing.assert_array_equal(labels, repeated_labels)
        np.testing.assert_array_equal(groups, repeated_groups)
        roles, folds = _partition(groups, labels)
        repeat, repeat_folds = _partition(groups, labels)
        self.assertEqual([len(index) for index in roles.values()], [1400, 300, 300])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(roles.values()))), np.arange(rows))
        self.assertEqual(sum(len(set(groups[index])) for index in roles.values()), len(set(groups)))
        for name in roles:
            np.testing.assert_array_equal(roles[name], repeat[name])
        for (train, check), (repeat_train, repeat_check) in zip(folds, repeat_folds, strict=True):
            self.assertFalse(set(groups[train]) & set(groups[check]))
            np.testing.assert_array_equal(np.sort(np.concatenate([train, check])), roles["fit"])
            np.testing.assert_array_equal(train, repeat_train)
            np.testing.assert_array_equal(check, repeat_check)

    def test_smote_changes_only_the_fold_training_population(self):
        frame, labels, groups = _cohort(2000)
        roles, _ = _partition(groups, labels)
        current = frame[frame.columns[:-2]].copy()
        current.loc[roles["validation"], "Amount"] += 10_000
        plain_processor, _, plain = _fit(current, labels, roles["fit"], "logistic", "unweighted")
        smote_processor, _, sampled = _fit(current, labels, roles["fit"], "logistic", "smote")
        self.assertEqual(plain["original_rows"], plain["fitted_rows"])
        self.assertGreater(sampled["fitted_rows"], plain["fitted_rows"])
        self.assertEqual(sampled["fitted_positive_rows"], (len(roles["fit"]) - int(labels[roles["fit"]].sum())) // 2)
        np.testing.assert_array_equal(plain_processor.transform(current), smote_processor.transform(current))
        self.assertAlmostEqual(float(plain_processor.named_transformers_["numeric"].mean_[0]),
                               float(frame.iloc[roles["fit"]]["Amount"].mean()))

    def test_checkpoint_never_replaces_an_existing_record(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            _write_report(path, {"status": "first"})
            with self.assertRaises(FileExistsError):
                _write_report(path, {"status": "second"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"status": "first"})
            self.assertFalse(path.with_suffix(".partial").exists())


if __name__ == "__main__":
    unittest.main()
