"""Synthetic archive controls: no historical predictions or model loading."""
from io import BytesIO
import unittest
from unittest.mock import patch
import warnings
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from research_pipeline.handbook_prediction_archive import preflight_predictions


class PredictionArchiveTests(unittest.TestCase):
    def setUp(self):
        self.arms = {"model", "amount_first", "relative_amount_first"}
        self.arrays = {"row_ids": np.array([1, 2]), "days": np.array([140, 140]),
                       "labels": np.array([0, 1]), **{a: np.array([0.1, 0.9]) for a in self.arms}}

    def archive(self, *, compression=ZIP_DEFLATED, replacement=None, extra=()):
        output = BytesIO()
        with warnings.catch_warnings(), ZipFile(output, "w", compression=compression) as archive:
            warnings.simplefilter("ignore", UserWarning)
            for name, vector in self.arrays.items():
                member = BytesIO()
                np.save(member, vector, allow_pickle=False)
                raw = member.getvalue()
                if replacement and name == replacement[0]:
                    raw = replacement[1](raw)
                archive.writestr(name + ".npy", raw)
            for name, raw in extra:
                archive.writestr(name, raw)
        return output.getvalue()

    def check(self, snapshot, rows=2):
        preflight_predictions(snapshot, self.arms, rows)

    def test_valid_stored_and_deflated_with_optional_scenario(self):
        for compression in (ZIP_STORED, ZIP_DEFLATED):
            with self.subTest(compression=compression):
                self.check(self.archive(compression=compression))
                self.arrays["scenario"] = np.array([0, 3], dtype=np.uint8)
                self.check(self.archive(compression=compression))

    def test_duplicate_and_unexpected_members(self):
        raw = BytesIO()
        np.save(raw, self.arrays["model"], allow_pickle=False)
        for name in ("model.npy", "unlisted.npy", "nested/model.npy", "model", "notes.txt"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.check(self.archive(extra=[(name, raw.getvalue())]))

    def test_missing_member(self):
        del self.arrays["model"]
        with self.assertRaises(ValueError):
            self.check(self.archive())

    def test_bad_shape_and_dtype(self):
        for vector in (np.array([1, 2, 3]), np.array([[1, 2]]), np.array([True, False]),
                       np.array([1+0j, 2+0j]), np.array(["a", "b"])):
            with self.subTest(dtype=vector.dtype, shape=vector.shape), self.assertRaises(ValueError):
                self.arrays["model"] = vector
                self.check(self.archive())

    def test_surplus_and_truncated_member_data(self):
        for edit in (lambda raw: raw + b"x", lambda raw: raw[:-1]):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.check(self.archive(replacement=("model", edit)))

    def test_expansion_and_row_limits(self):
        with patch("research_pipeline.handbook_prediction_archive.SNAPSHOT_LIMIT", 64):
            with self.assertRaisesRegex(ValueError, "expanded size limit"):
                self.check(self.archive())
        for rows in (0, 2.0, True, 1_754_156):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.check(self.archive(), rows)

    def test_huge_declared_shape_rejected_without_numpy_load(self):
        header = BytesIO()
        np.lib.format.write_array_header_1_0(header, {"descr": "<f8", "fortran_order": False,
                                                      "shape": (10**12,)})
        with patch.object(np, "load", side_effect=AssertionError("array loader invoked")):
            with self.assertRaisesRegex(ValueError, "header or length"):
                self.check(self.archive(replacement=("model", lambda _: header.getvalue())))

    def test_malformed_zip(self):
        with self.assertRaises(ValueError):
            self.check(b"not an archive")

    def test_real_replay_rejects_duplicate_and_extra_members(self):
        import hashlib
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts.verify_handbook_predictions import verify

        with TemporaryDirectory() as directory:
            report, freeze, predictions = (Path(directory) / name for name in ("report.json", "freeze.json", "predictions.npz"))
            freeze.write_text(json.dumps({"benchmarks": {"model": {"thresholds": {"fixed": 0.5}}}}), encoding="utf-8")
            all_rows = dict(eligible=2, positive_labels=1, alerts=2, tp=1, fp=1, fn=0, tn=0,
                            precision=0.5, recall=1.0, f1=2/3, fpr=1.0, fnr=0.0)
            none = dict(eligible=2, positive_labels=1, alerts=0, tp=0, fp=0, fn=1, tn=1,
                        precision=None, recall=0.0, f1=0.0, fpr=0.0, fnr=1.0)
            threshold = dict(eligible=2, positive_labels=1, alerts=1, tp=1, fp=0, fn=0, tn=1,
                             precision=1.0, recall=1.0, f1=1.0, fpr=0.0, fnr=0.0)
            def sha(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()
            def replay(snapshot):
                predictions.write_bytes(snapshot)
                report.write_text(json.dumps(dict(freeze_sha256=sha(freeze), private_prediction_sha256=sha(predictions),
                    final_rows=2, final_fraud_labels=1, arms={name: {"daily_capacity": {
                        **{str(k): all_rows for k in (25, 50, 100, 200)}, "0_5_percent": none},
                        **({"thresholds": {"fixed": threshold}} if name == "model" else {})} for name in self.arms})), encoding="utf-8")
                return verify(predictions, report, freeze, report_sha256=sha(report))
            self.assertEqual(replay(self.archive())["verified_comparisons"], 16)
            vector = BytesIO()
            np.save(vector, self.arrays["model"], allow_pickle=False)
            for name in ("model.npy", "unlisted.npy"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "members differ"):
                    replay(self.archive(extra=[(name, vector.getvalue())]))
