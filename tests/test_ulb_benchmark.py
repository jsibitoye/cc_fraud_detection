import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from research_pipeline.ulb_benchmark import LABEL_DELAY_SECONDS, SOURCE_COLUMNS, ULB_FEATURES, load_ulb


class UlbBenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.source = Path(directory) / "transactions.csv"

    def fixture(self, count=120):
        rows = np.arange(count)
        frame = pd.DataFrame({feature: rows + number for number, feature in enumerate(ULB_FEATURES)})
        frame["Time"] = rows * 1_000
        frame["Class"] = np.where(rows % 7 == 0, "1", "0")
        return frame.loc[:, SOURCE_COLUMNS]

    def write(self, frame):
        frame.to_csv(self.source, index=False)
        return hashlib.sha256(self.source.read_bytes()).hexdigest()

    def test_development_does_not_materialize_final_or_unmatured_labels(self):
        frame = self.fixture()
        # These rows include every evaluation record and one late record in each
        # development role. Their labels are deliberately invalid and cannot be parsed.
        frame.loc[[71, 89, 101], "Class"] = "withheld"
        frame.loc[102:, "Class"] = "withheld"
        cohort = load_ulb(self.source, self.write(frame))
        metadata = cohort.metadata()["partitions"]
        partitions = cohort.development()
        self.assertEqual(set(partitions), {"fit", "calibration", "validation"})
        for role, partition in partitions.items():
            self.assertEqual(tuple(partition.features.columns), ULB_FEATURES)
            self.assertTrue(partition.features.index.equals(partition.labels.index))
            self.assertTrue(partition.features.index.equals(partition.time.index))
            self.assertLessEqual(
                partition.time.max() + LABEL_DELAY_SECONDS,
                metadata[role]["maturity_cutoff_elapsed_second"],
            )
            self.assertEqual(metadata[role]["delay_excluded_rows"], 4)
            self.assertEqual(len(partition.features), metadata[role]["eligible_rows"])
        self.assertEqual(len(cohort.final_features()), 18)
        self.assertTrue(cohort.final_features().index.equals(cohort.final_time().index))
        with self.assertRaisesRegex(ValueError, "explicit binary values"):
            cohort.final_labels()

    def test_ties_and_exact_repetitions_are_handled_without_label_information(self):
        frame = self.fixture()
        frame.loc[72, "Time"] = frame.loc[71, "Time"]
        repeated = frame.iloc[[119]].copy()
        repeated["Class"] = "invalid label within an otherwise exact match"
        frame = pd.concat([frame, repeated], ignore_index=True)
        cohort = load_ulb(self.source, self.write(frame))
        metadata = cohort.metadata()
        self.assertEqual(metadata["duplicate_groups_excluded"], 1)
        self.assertEqual(metadata["duplicate_rows_excluded"], 2)
        self.assertEqual(metadata["partitions"]["fit"]["assigned_rows"], 73)
        self.assertEqual(metadata["partitions"]["fit"]["last_elapsed_second"], 71_000)
        self.assertEqual(metadata["partitions"]["calibration"]["first_elapsed_second"], 73_000)
        self.assertEqual(cohort.final_labels().index.tolist()[-1], 118)

    def test_unsorted_csv_keeps_stable_physical_row_identity_and_aligned_labels(self):
        frame = self.fixture().sample(frac=1, random_state=73).reset_index(drop=True)
        cohort = load_ulb(self.source, self.write(frame))
        self.assertFalse(cohort.metadata()["source_already_sorted"])
        self.assertTrue(cohort.final_time().is_monotonic_increasing)
        final_labels = cohort.final_labels()
        self.assertTrue(final_labels.index.equals(cohort.final_features().index))
        for labels in [final_labels, *(part.labels for part in cohort.development().values())]:
            self.assertEqual(labels.tolist(), frame.loc[labels.index, "Class"].astype(int).tolist())

    def test_wrong_release_hash_and_invalid_schemas_are_rejected(self):
        valid = self.fixture()
        sha256 = self.write(valid)
        cohort = load_ulb(self.source, sha256)
        invalid = valid.copy()
        invalid.loc[0, "Amount"] = -1
        invalid_sha256 = self.write(invalid)
        with self.assertRaisesRegex(ValueError, "differs from the declared release"):
            cohort.development()
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            load_ulb(self.source, invalid_sha256)
        wrong_schema_sha256 = self.write(valid.drop(columns="V28"))
        with self.assertRaisesRegex(ValueError, "original ULB column order"):
            load_ulb(self.source, wrong_schema_sha256)


if __name__ == "__main__":
    unittest.main()
