from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from scripts.ml_pipeline_core import load_dataset, prepare_features


class ResearchLabelTests(unittest.TestCase):
    def write_dataset(self, directory, header, labels):
        path = Path(directory) / "transactions.csv"
        rows = ["Amount,Merchant,Category,CardType,Location,Time," + header]
        rows.extend("12.50,Shop,Retail,Visa,Lagos,09:00," + label for label in labels)
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return path

    def test_valid_csv_labels_preserve_training_types_and_feature_exclusion(self):
        with TemporaryDirectory() as directory:
            path = self.write_dataset(directory, " FraudFlag ", ["0", "1.000", " 1 "])
            data = load_dataset(path)
        pd.testing.assert_series_equal(data["FraudFlag"], pd.Series([0, 1, 1], name="FraudFlag"))
        self.assertEqual(data["Amount"].tolist(), [12.50, 12.50, 12.50])
        features, target = prepare_features(data)
        self.assertNotIn("FraudFlag", features)
        pd.testing.assert_series_equal(target, data["FraudFlag"])

    def test_csv_labels_are_checked_before_rounding_or_sampling(self):
        labels = ("", "NA", "unknown", "0.5", "2", "inf", "True", "1_", "1.00000000000000001", "1e-400")
        for label in labels:
            with self.subTest(label=label), TemporaryDirectory() as directory:
                path = self.write_dataset(directory, "FraudFlag", ["0", label])
                with self.assertRaisesRegex(ValueError, "1 missing or invalid label"):
                    load_dataset(path)

    def test_duplicate_and_ambiguous_csv_label_headers_are_rejected(self):
        for header in ("FraudFlag,FraudFlag", "FraudFlag, FraudFlag ", "FraudFlag,FraudFlag.1"):
            with self.subTest(header=header), TemporaryDirectory() as directory:
                path = self.write_dataset(directory, header, ["0,1"])
                with self.assertRaisesRegex(ValueError, "unambiguous FraudFlag"):
                    load_dataset(path)

    def test_in_memory_fractional_or_missing_labels_cannot_be_cast_to_zero(self):
        for label in (0.5, 1.5, None, float("inf"), True, 1 + 0j):
            with self.subTest(label=label):
                data = pd.DataFrame({"Amount": [12], "FraudFlag": [label]})
                with self.assertRaisesRegex(ValueError, "missing or invalid label"):
                    prepare_features(data)


if __name__ == "__main__":
    unittest.main()
