import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event, Thread
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from research_pipeline import ulb_benchmark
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

    def read_during_source_edit(self, changed, fields, operation):
        """Edit the real file after verification, then restore it after parsing."""
        original = self.source.read_bytes()
        replacement = changed.loc[:, SOURCE_COLUMNS].to_csv(index=False).encode()
        self.assertEqual(len(original), len(replacement), "The fixture uses a same-size in-place edit")
        start, written, parsed, restored = (Event() for _ in range(4))
        errors = []

        def overwrite(contents):
            with self.source.open("r+b") as target:
                target.write(contents)
                target.flush()

        def writer():
            try:
                if not start.wait(5):
                    raise TimeoutError("The parser did not reach the controlled boundary")
                overwrite(replacement)
                written.set()
                if not parsed.wait(5):
                    raise TimeoutError("The controlled parser did not finish")
                overwrite(original)
            except BaseException as error:
                errors.append(error)
            finally:
                written.set()
                restored.set()

        read_csv = pd.read_csv

        def controlled_read(*args, **kwargs):
            if tuple(kwargs.get("usecols") or ()) != fields:
                return read_csv(*args, **kwargs)
            start.set()
            self.assertTrue(written.wait(5), "The concurrent writer did not finish its edit")
            self.assertFalse(errors, errors)
            self.assertEqual(self.source.read_bytes(), replacement)
            try:
                return read_csv(*args, **kwargs)
            finally:
                parsed.set()
                self.assertTrue(restored.wait(5), "The concurrent writer did not restore the fixture")

        thread = Thread(target=writer)
        thread.start()
        try:
            with patch("research_pipeline.ulb_benchmark.pd.read_csv", side_effect=controlled_read):
                result = operation()
        finally:
            start.set()
            parsed.set()
            thread.join(5)
        self.assertFalse(thread.is_alive(), "The synthetic writer must terminate")
        self.assertFalse(errors, errors)
        self.assertEqual(self.source.read_bytes(), original)
        return result

    def test_predictors_are_parsed_from_the_verified_bytes(self):
        frame = self.fixture()
        digest = self.write(frame)
        expected_metadata = load_ulb(self.source, digest).metadata()
        changed = frame.copy()
        changed.loc[102, "V1"] = 902
        cohort = self.read_during_source_edit(
            changed, ("Time", *ULB_FEATURES), lambda: load_ulb(self.source, digest),
        )
        self.assertEqual(cohort.metadata(), expected_metadata)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), digest)
        self.assertEqual(cohort.final_features().loc[102, "V1"], 102,
                         "A predictor read must use the verified snapshot")
        # Subsequent label reads retain their original delayed/lazy semantics.
        self.assertEqual(cohort.final_labels().loc[102], 0)
        self.assertEqual(set(cohort.development()), {"fit", "calibration", "validation"})

    def test_labels_are_parsed_from_the_verified_bytes(self):
        frame = self.fixture()
        digest = self.write(frame)
        cohort = load_ulb(self.source, digest)
        changed = frame.copy()
        changed.loc[102, "Class"] = "1"
        labels = self.read_during_source_edit(changed, ("Class",), cohort.final_labels)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), digest)
        self.assertEqual(cohort.metadata()["source_sha256"], digest)
        self.assertEqual(labels.loc[102], 0, "A label read must use the verified snapshot")

    def track_snapshots(self):
        snapshots = []

        def create(*args, **kwargs):
            stream = TemporaryFile(*args, **kwargs)
            snapshots.append(stream)
            return stream

        return snapshots, patch.object(ulb_benchmark, "TemporaryFile", side_effect=create)

    def test_snapshot_is_private_and_released_when_caller_finishes(self):
        digest = self.write(self.fixture())
        contents = self.source.read_bytes()
        open_path = Path.open
        sources = []

        def track_source(path, *args, **kwargs):
            stream = open_path(path, *args, **kwargs)
            if path == self.source:
                sources.append(stream)
            return stream

        for ending in ("early exit", "caller close", "caller error"):
            with self.subTest(ending=ending):
                snapshots, tracking = self.track_snapshots()

                def consume():
                    with ulb_benchmark._verified_source(self.source, digest) as stream:
                        self.assertTrue(sources)
                        self.assertTrue(all(source.closed for source in sources))
                        self.assertEqual(stream.tell(), 0)
                        self.assertEqual(stream.read(17), contents[:17])
                        self.assertFalse(os.get_inheritable(stream.fileno()))
                        if os.name == "posix":
                            self.assertEqual(os.fstat(stream.fileno()).st_mode & 0o077, 0)
                        if ending == "caller close":
                            stream.close()
                        elif ending == "caller error":
                            raise RuntimeError("synthetic caller failure")

                with tracking, patch.object(Path, "open", track_source):
                    if ending == "caller error":
                        with self.assertRaisesRegex(RuntimeError, "synthetic caller failure"):
                            consume()
                    else:
                        consume()
                self.assertEqual(len(snapshots), 1)
                self.assertTrue(snapshots[0].closed)

    def test_failed_verification_and_parsing_release_snapshot(self):
        for failure in ("checksum mismatch", "invalid header", "CSV parser", "hash read", "copy write"):
            with self.subTest(failure=failure):
                frame = self.fixture()
                if failure == "invalid header":
                    frame = frame.drop(columns="V28")
                digest = self.write(frame)
                if failure == "CSV parser":
                    self.source.write_bytes((",".join(SOURCE_COLUMNS) + '\n"unterminated').encode())
                    digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
                snapshots, tracking = self.track_snapshots()
                with tracking:
                    if failure == "CSV parser":
                        with self.assertRaises(pd.errors.ParserError):
                            load_ulb(self.source, digest)
                    elif failure == "hash read":
                        with patch.object(ulb_benchmark.hashlib, "file_digest", side_effect=OSError("hash read failed")):
                            with self.assertRaisesRegex(OSError, "hash read failed"):
                                load_ulb(self.source, digest)
                    elif failure == "copy write":
                        with patch.object(ulb_benchmark.shutil, "copyfileobj", side_effect=OSError("copy write failed")):
                            with self.assertRaisesRegex(OSError, "copy write failed"):
                                load_ulb(self.source, digest)
                    else:
                        expected = "original ULB column order" if failure == "invalid header" else "declared release"
                        supplied = digest if failure == "invalid header" else "0" * 64
                        with self.assertRaisesRegex(ValueError, expected):
                            load_ulb(self.source, supplied)
                self.assertEqual(len(snapshots), 1)
                self.assertTrue(snapshots[0].closed)

    def test_edit_during_copy_is_rejected_after_source_is_restored(self):
        original = b"a" * (2 * 1024 * 1024)
        self.source.write_bytes(original)
        digest = hashlib.sha256(original).hexdigest()
        copyfileobj = ulb_benchmark.shutil.copyfileobj
        source_path = self.source
        edited = False

        def copy_with_edit(source, destination, length):
            self.assertGreater(length, 0)
            self.assertLess(length, len(original))

            class ChangingSource:
                def read(self, size):
                    nonlocal edited
                    data = source.read(size)
                    if not edited:
                        with source_path.open("r+b") as writer:
                            writer.seek(-1, os.SEEK_END)
                            writer.write(b"b")
                        edited = True
                    return data

            copyfileobj(ChangingSource(), destination, length)
            with source_path.open("r+b") as writer:
                writer.seek(-1, os.SEEK_END)
                writer.write(b"a")

        snapshots, tracking = self.track_snapshots()
        with tracking, patch.object(ulb_benchmark.shutil, "copyfileobj", side_effect=copy_with_edit):
            with self.assertRaisesRegex(ValueError, "differs from the declared release"):
                with ulb_benchmark._verified_source(self.source, digest):
                    self.fail("A mixed snapshot must never reach a parser")
        self.assertTrue(edited)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(len(snapshots), 1)
        self.assertTrue(snapshots[0].closed)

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
