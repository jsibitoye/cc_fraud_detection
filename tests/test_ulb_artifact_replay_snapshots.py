"""The trusted freeze must authenticate the very bytes consumed by replay."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import verify_ulb_treatment_artifacts as replay


class ArtifactReplaySnapshotTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run = Path(directory.name)
        self.arm = ('logistic', 'unweighted', 'amount', 1702)
        self.name = replay.name_for(self.arm)
        self.checkpoint = self.run / self.name
        self.checkpoint.mkdir()
        self.model = self.checkpoint / 'model.joblib'
        self.model.write_bytes(b'original synthetic model marker')
        self.scores = self.checkpoint / 'scores.npz'
        self.values = np.linspace(0, 1, 300)
        np.savez_compressed(self.scores, raw=self.values, probability=self.values)
        self.recorded = {'project_revision_at_start': 'synthetic'}
        self.thresholds = {'common_raw_0_50': .5, 'common_calibrated_0_50': .5,
                           'validation_f1': .5, 'validation_fpr_0_001': None,
                           'validation_fpr_0_01': .5}
        self.calibration = {'kind': 'sigmoid', 'slope': 1.0, 'intercept': 0.0}
        self.receipt = self.checkpoint / 'checkpoint.json'
        self.document = {'arm': list(self.arm), 'binding': self.recorded,
                         'thresholds': self.thresholds, 'calibration': self.calibration,
                         'preprocessing_columns': ['Amount'], 'artifact_size_bytes': self.model.stat().st_size,
                         'artifacts': {
                             p.name: self.digest(p) for p in (self.model, self.scores)}}
        self.receipt.write_text(json.dumps(self.document))
        self.evaluation_rows = self.run / 'evaluation-rows.npz'
        np.savez_compressed(self.evaluation_rows, row_id=np.arange(len(self.values)),
                            time=np.arange(len(self.values)), amount=self.values,
                            exact_feature_overlap=np.zeros(len(self.values), dtype=bool))
        self.freeze = self.run / 'freeze.json'
        self.freeze.write_text(json.dumps({'binding': self.recorded, 'cohort': {},
                                          'evaluation_rows_sha256': self.digest(self.evaluation_rows),
                                          'arms': {self.name: self.digest(self.receipt)}}))
        self.anchor = self.digest(self.freeze)
        cohort = SimpleNamespace(metadata=lambda: {}, final_features=lambda: pd.DataFrame({'Amount': self.values}),
                                 final_time=lambda: pd.Series(np.arange(len(self.values))),
                                 _mature=lambda role: pd.DataFrame({'Amount': [-1.0]}))
        state = {'configuration': list(self.arm), 'thresholds': self.thresholds,
                 'scaler': SimpleNamespace(transform=lambda x: x), 'amount_reference': None,
                 'estimator': None, 'calibration': dict(self.calibration)}
        self.loader = self.start_patch(replay.joblib, 'load', side_effect=lambda stream: state)
        self.start_patch(replay, 'ARMS', (self.arm,))
        self.start_patch(replay, 'binding', return_value=self.recorded)
        self.start_patch(replay, 'load_ulb', return_value=cohort)
        self.start_patch(replay, '_verify_chronology', create=True)
        self.start_patch(replay, '_verify_source_retention', create=True)
        self.start_patch(replay, 'matrix', side_effect=lambda sample, *_: sample.Amount.to_numpy())
        self.start_patch(replay, '_scaled_predictors', side_effect=lambda _, sample, __: sample.Amount.to_numpy())
        self.start_patch(replay, 'positive', side_effect=lambda _, values: values)
        self.start_patch(replay, 'calibrated', side_effect=lambda values, _: values)
        # These byte-path tests use a stub model/scaler; actual fitted-state
        # checks are exercised in the real producer roundtrip below.
        patcher = patch.object(replay, '_verify_fit_preprocessing', create=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.start_patch(replay, '_verify_estimator_configuration', create=True)

    def start_patch(self, target, name, *args, **kwargs):
        p = patch.object(target, name, *args, **kwargs)
        result = p.start()
        self.addCleanup(p.stop)
        return result

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def replay(self):
        return replay.replay(None, self.run, self.anchor)

    def replace_after_read(self, target, replacement):
        original = replay._open_artifact
        fired = []

        class SwapOnClose:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self.stream.__enter__()

            def __exit__(self, *args):
                result = self.stream.__exit__(*args)
                with target.open('wb') as output:
                    output.write(replacement)
                fired.append(True)
                return result

        def opened(path):
            stream = original(path)
            if path == target and not fired:
                return SwapOnClose(stream)
            return stream

        return patch.object(replay, '_open_artifact', opened), fired

    def test_nonregular_artifact_rejected_before_read(self):
        self.model.unlink()
        self.model.mkdir()
        with self.assertRaisesRegex(ValueError, 'Not a regular artifact'):
            replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'POSIX FIFO required')
    def test_fifo_artifact_rejected_before_open(self):
        self.model.unlink()
        os.mkfifo(self.model)
        with patch.object(Path, 'open', side_effect=AssertionError('unexpected Path.open')), \
                patch.object(os, 'open', side_effect=AssertionError('unexpected os.open')):
            with self.assertRaisesRegex(ValueError, 'Not a regular artifact'):
                replay._verified_artifact(self.model, self.anchor, 64)

    def test_custody_rejects_linked_model(self):
        target = self.run / 'separate-model.bin'
        self.model.rename(target)
        try:
            self.model.symlink_to(target)
        except OSError as exc:
            self.skipTest(f'Cannot create symbolic link: {exc}')
        with self.assertRaisesRegex(ValueError, 'Not a regular artifact'):
            replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    def test_custody_rejects_linked_arm_directory(self):
        target = self.run / 'separate-arm'
        self.checkpoint.rename(target)
        try:
            self.checkpoint.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f'Cannot create directory symbolic link: {exc}')
        with self.assertRaisesRegex(ValueError, 'Not a regular artifact directory'):
            replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    @unittest.skipUnless(hasattr(os, 'O_NOFOLLOW'), 'Native no-follow open required')
    def test_artifact_replaced_by_link_before_open_is_rejected(self):
        target = self.run / 'separate-model.bin'
        target.write_bytes(self.model.read_bytes())
        original = os.open

        def replace(name, flags, *args, **kwargs):
            self.model.unlink()
            self.model.symlink_to(target)
            return original(name, flags, *args, **kwargs)

        with patch.object(os, 'open', side_effect=replace):
            with self.assertRaises(OSError):
                replay._verified_artifact(self.model, self.digest(target), 1024)

    def test_custody_rejects_linked_run_root(self):
        link = self.run / 'linked-root'
        try:
            link.symlink_to(self.run, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f'Cannot create directory symbolic link: {exc}')
        with self.assertRaisesRegex(ValueError, 'Not a regular artifact directory'):
            replay.verify_custody(link, self.anchor)
        self.loader.assert_not_called()

    @unittest.skipUnless(os.name == 'posix', 'POSIX descriptor identity required')
    def test_regular_artifact_replaced_before_open_is_rejected(self):
        target = self.run / 'replacement-model.bin'
        target.write_bytes(self.model.read_bytes())
        original = os.open
        fired = []

        def replace(name, flags, *args, **kwargs):
            if not fired:
                os.replace(target, self.model)
                fired.append(True)
            return original(name, flags, *args, **kwargs)

        with patch.object(os, 'open', side_effect=replace):
            with self.assertRaisesRegex(ValueError, 'Artifact identity changed'):
                replay._verified_artifact(self.model, self.digest(self.model), 1024)
        self.assertTrue(fired)

    @unittest.skipUnless(os.name == 'posix', 'POSIX directory identity required')
    def test_custody_rejects_arm_directory_replaced_after_checkpoint(self):
        import shutil
        original = replay._verified_json
        def swapped(path, expected):
            value = original(path, expected)
            if path == self.receipt:
                old = self.run / 'original-arm'
                self.checkpoint.rename(old)
                shutil.copytree(old, self.checkpoint)
            return value
        with patch.object(replay, '_verified_json', side_effect=swapped):
            with self.assertRaisesRegex(ValueError, 'Artifact directory identity changed'):
                replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    @unittest.skipUnless(os.name == 'posix', 'POSIX directory identity required')
    def test_replay_rejects_root_directory_replaced_after_freeze(self):
        import shutil
        original = replay._verified_json
        old = self.run.with_name(self.run.name + '-original')
        self.addCleanup(shutil.rmtree, old, True)
        def swapped(path, expected):
            value = original(path, expected)
            if path == self.freeze:
                self.run.rename(old)
                shutil.copytree(old, self.run)
            return value
        with patch.object(replay, '_verified_json', side_effect=swapped):
            with self.assertRaisesRegex(ValueError, 'Artifact directory identity changed'):
                self.replay()
        self.loader.assert_not_called()

    @unittest.skipUnless(os.name == 'posix', 'POSIX directory identity required')
    def test_custody_rejects_previous_arm_replaced_during_later_arm(self):
        import shutil
        arm = ('logistic', 'unweighted', 'amount', 1703)
        second = self.run / replay.name_for(arm)
        shutil.copytree(self.checkpoint, second)
        document = dict(self.document, arm=list(arm))
        receipt = second / 'checkpoint.json'
        receipt.write_text(json.dumps(document))
        frozen = json.loads(self.freeze.read_text())
        frozen['arms'][second.name] = self.digest(receipt)
        self.freeze.write_text(json.dumps(frozen))
        anchor = self.digest(self.freeze)
        original = replay._verified_json
        def swapped(path, expected):
            result = original(path, expected)
            if path == receipt:
                old = self.run / 'original-arm'
                self.checkpoint.rename(old)
                shutil.copytree(old, self.checkpoint)
            return result
        with patch.object(replay, 'ARMS', (self.arm, arm)), patch.object(replay, '_verified_json', side_effect=swapped):
            with self.assertRaisesRegex(ValueError, 'Artifact directory identity changed'):
                replay.verify_custody(self.run, anchor)
        self.loader.assert_not_called()

    @unittest.skipUnless(os.name == 'posix', 'POSIX directory identity required')
    def test_replay_rejects_arm_replaced_during_model_scoring(self):
        import shutil
        def swapped(_, values):
            old = self.run / 'original-arm'
            self.checkpoint.rename(old)
            shutil.copytree(old, self.checkpoint)
            return values
        with patch.object(replay, 'positive', side_effect=swapped):
            with self.assertRaisesRegex(ValueError, 'Artifact directory identity changed'):
                self.replay()
        self.loader.assert_called_once()

    def test_custody_rejects_model_mutated_after_verified_read(self):
        original = replay._verified_artifact_size

        def changed(path, expected, limit):
            size = original(path, expected, limit)
            if path == self.scores:
                self.model.write_bytes(b'changed after model verification')
            return size

        with patch.object(replay, '_verified_artifact_size', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'Custody artifact changed'):
                replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    def test_custody_rejects_freeze_mutated_after_verified_read(self):
        original = replay._verified_artifact_size

        def changed(path, expected, limit):
            size = original(path, expected, limit)
            if path == self.scores:
                self.freeze.write_bytes(b'changed freeze after authentication')
            return size

        with patch.object(replay, '_verified_artifact_size', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'Custody artifact changed'):
                replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    @unittest.skipUnless(os.name == 'posix', 'POSIX file identity required')
    def test_custody_rejects_same_byte_file_replacement_after_read(self):
        original = replay._verified_artifact_size

        def changed(path, expected, limit):
            size = original(path, expected, limit)
            if path == self.scores:
                replacement = self.checkpoint / 'replacement'
                replacement.write_bytes(self.model.read_bytes())
                os.replace(replacement, self.model)
            return size

        with patch.object(replay, '_verified_artifact_size', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'Custody artifact changed'):
                replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    def test_custody_streams_large_artifacts(self):
        original = replay._open_artifact
        self.model.write_bytes(b'm' * (3 * 1024**2 + 17))
        self.scores.write_bytes(b's' * (3 * 1024**2 + 29))
        self.document['artifact_size_bytes'] = self.model.stat().st_size
        self.document['artifacts'] = {p.name: self.digest(p) for p in (self.model, self.scores)}
        self.receipt.write_text(json.dumps(self.document))
        self.freeze.write_text(json.dumps({'binding': self.recorded, 'cohort': {},
                                          'evaluation_rows_sha256': self.digest(self.evaluation_rows),
                                          'arms': {self.name: self.digest(self.receipt)}}))
        self.anchor = self.digest(self.freeze)
        reads = []

        class BoundedReader:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                self.stream.__enter__()
                return self

            def __exit__(self, *args):
                return self.stream.__exit__(*args)

            def read(self, size=-1):
                reads.append(size)
                if not 0 < size <= 1024**2:
                    raise AssertionError('unbounded custody artifact read')
                return self.stream.read(size)

        def guarded(path):
            stream = original(path)
            return BoundedReader(stream) if path.suffix in ('.joblib', '.npz') else stream

        with patch.object(replay, '_open_artifact', side_effect=guarded):
            result = replay.verify_custody(self.run, self.anchor)
        self.assertGreater(len(reads), 6)
        self.assertEqual(result['arms'][0]['model_bytes'], self.model.stat().st_size)
        self.assertEqual(result['arms'][0]['score_bytes'], self.scores.stat().st_size)
        self.loader.assert_not_called()

    def test_custody_rejects_missing_frozen_evaluation_rows(self):
        self.evaluation_rows.unlink()
        with self.assertRaises(FileNotFoundError):
            replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    def test_custody_rejects_changed_frozen_evaluation_rows(self):
        self.evaluation_rows.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Integrity check failed for evaluation-rows.npz'):
            replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    def test_custody_rejects_missing_evaluation_rows_commitment(self):
        freeze = json.loads(self.freeze.read_text())
        del freeze['evaluation_rows_sha256']
        self.freeze.write_text(json.dumps(freeze))
        with self.assertRaisesRegex(ValueError, 'Integrity check failed for evaluation-rows.npz'):
            replay.verify_custody(self.run, self.digest(self.freeze))
        self.loader.assert_not_called()

    def test_custody_checks_evaluation_rows_continuity(self):
        original = replay._verified_artifact_size
        def changed(path, expected, limit):
            size = original(path, expected, limit)
            if path == self.evaluation_rows:
                path.write_bytes(b'changed after verification')
            return size
        with patch.object(replay, '_verified_artifact_size', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'Custody artifact changed'):
                replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    def test_custody_preflight_never_loads_data_or_models(self):
        with patch.object(replay, 'load_ulb', side_effect=AssertionError('data read')), \
                patch.object(replay, 'binding', side_effect=AssertionError('runtime binding')):
            result = replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()
        self.assertEqual(result['arms_hash_verified'], 1)
        self.assertEqual(result['evaluation_rows_bytes'], self.evaluation_rows.stat().st_size)
        self.assertEqual(result['verification_scope'], 'custody_only')
        for key in ('model_deserialization_performed', 'score_arrays_interpreted',
                    'runtime_binding_verified', 'source_cohort_verified', 'row_labels_accessed'):
            self.assertIs(result[key], False)

    def test_custody_preflight_rejects_missing_or_changed_model(self):
        self.model.unlink()
        with self.assertRaises(FileNotFoundError):
            replay.verify_custody(self.run, self.anchor)
        self.model.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Integrity check failed for model.joblib'):
            replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    def test_custody_preflight_rejects_changed_score_archive(self):
        self.scores.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Integrity check failed for scores.npz'):
            replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    def test_custody_preflight_rejects_wrong_anchor(self):
        with self.assertRaisesRegex(ValueError, 'Integrity check failed for freeze.json'):
            replay.verify_custody(self.run, '0' * 64)
        self.loader.assert_not_called()

    def test_replay_rejects_undeclared_artifact_membership(self):
        self.document['artifacts']['other.bin'] = '0' * 64
        self.receipt.write_text(json.dumps(self.document))
        freeze = json.loads(self.freeze.read_text())
        freeze['arms'][self.name] = self.digest(self.receipt)
        self.freeze.write_text(json.dumps(freeze))
        self.anchor = self.digest(self.freeze)
        with self.assertRaisesRegex(ValueError, 'Invalid frozen artifact membership'):
            self.replay()
        self.loader.assert_not_called()

    def test_custody_rejects_false_preprocessing_columns(self):
        self.document['preprocessing_columns'] = ['V1']
        self.reseal_scores(self.values, self.values)
        with self.assertRaisesRegex(ValueError, 'Invalid frozen preprocessing columns'):
            replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    def test_custody_rejects_false_model_size(self):
        for value in (0, True, self.model.stat().st_size + 1):
            with self.subTest(value=value):
                self.document['artifact_size_bytes'] = value
                self.reseal_scores(self.values, self.values)
                with self.assertRaisesRegex(ValueError, 'Invalid frozen model size'):
                    replay.verify_custody(self.run, self.anchor)
        self.loader.assert_not_called()

    def reseal_rows(self, **changes):
        arrays = dict(row_id=np.arange(len(self.values)), time=np.arange(len(self.values)),
                      amount=self.values, exact_feature_overlap=np.zeros(len(self.values), dtype=bool))
        arrays.update(changes)
        np.savez_compressed(self.evaluation_rows, **arrays)
        freeze = json.loads(self.freeze.read_text())
        freeze['evaluation_rows_sha256'] = self.digest(self.evaluation_rows)
        self.freeze.write_text(json.dumps(freeze))
        self.anchor = self.digest(self.freeze)

    def test_replay_rejects_authenticated_wrong_row_metadata(self):
        for field, values in (
                ('row_id', np.arange(len(self.values))[::-1]),
                ('time', np.arange(len(self.values)) + 1),
                ('amount', self.values + 1),
                ('exact_feature_overlap', np.zeros(len(self.values), dtype=int)),
                ('extra', self.values)):
            with self.subTest(field=field):
                self.reseal_rows(**{field: values})
                with self.assertRaisesRegex(ValueError, 'Frozen evaluation row'):
                    self.replay()
                self.loader.assert_not_called()

    def test_replay_rejects_authenticated_false_overlap_membership(self):
        self.reseal_rows(exact_feature_overlap=np.ones(len(self.values), dtype=bool))
        with self.assertRaisesRegex(ValueError, 'Frozen evaluation row array differs: exact_feature_overlap'):
            self.replay()
        self.loader.assert_not_called()

    def test_replay_rejects_changed_evaluation_rows(self):
        self.evaluation_rows.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Integrity check failed for evaluation-rows.npz'):
            self.replay()
        self.loader.assert_not_called()

    def test_overlap_vector_equality_signed_zero_and_maturity(self):
        from research_pipeline.ulb_benchmark import ULB_FEATURES
        frame = pd.DataFrame(np.zeros((5, len(ULB_FEATURES))), columns=ULB_FEATURES)
        frame['Amount'] = [1., 2., 3., 4., 1.]
        frame.loc[0, 'V1'] = -0.0
        frame.loc[4, 'V1'] = np.nextafter(0., 1.)
        parts = {'fit': frame.iloc[[0]].copy(), 'calibration': frame.iloc[[1]].copy(),
                 'validation': frame.iloc[[2]].copy()}
        parts['fit'].loc[0, 'V1'] = 0.0
        cohort = SimpleNamespace(_mature=lambda role: parts[role],
                                 final_labels=lambda: self.fail('Final labels must not be read'),
                                 development=lambda: self.fail('Development labels must not be read'))
        np.testing.assert_array_equal(replay._feature_overlap(cohort, frame),
                                      [True, True, True, False, False])
        self.assertTrue(np.signbit(frame.loc[0, 'V1']))

    def test_overlap_uses_real_chronological_maturity_without_labels(self):
        from research_pipeline.ulb_benchmark import ULB_FEATURES, load_ulb
        predictors = pd.DataFrame(np.tile(np.arange(100, dtype=float)[:, None],
                                          (1, len(ULB_FEATURES))), columns=ULB_FEATURES)
        for target, source in enumerate((10, 60, 75, 59, 74, 84), start=85):
            predictors.iloc[target] = predictors.iloc[source]
        predictors.insert(0, 'Time', np.arange(100) * 1000.)
        # A label read would fail; the verified predictor snapshot is sufficient.
        predictors['Class'] = 'never-read'
        source = self.run / 'synthetic-overlap.csv'
        predictors.to_csv(source, index=False)
        cohort = load_ulb(source, self.digest(source))
        expected = np.zeros(15, dtype=bool)
        expected[:3] = True
        actual = replay._feature_overlap(cohort, cohort.final_features())
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(cohort.final_features().index.tolist(), list(range(85, 100)))

    def test_valid_replay(self):
        receipt = self.replay()
        self.assertEqual(receipt['artifacts_verified'], 1)
        self.assertTrue(receipt['feature_overlap_membership_recomputed'])
        self.loader.assert_called_once()

    def test_freeze_path_replacement_does_not_change_verified_bytes(self):
        swap, fired = self.replace_after_read(self.freeze, b'{}')
        with swap:
            self.assertEqual(self.replay()['artifacts_verified'], 1)
        self.assertTrue(fired)

    def test_checkpoint_replacement_cannot_authorize_other_model(self):
        replacement = b'alternate synthetic model marker'
        self.model.write_bytes(replacement)
        self.document['artifacts']['model.joblib'] = hashlib.sha256(replacement).hexdigest()
        swap, fired = self.replace_after_read(self.receipt, json.dumps(self.document).encode())
        with swap, self.assertRaisesRegex(ValueError, 'Integrity check failed for model.joblib'):
            self.replay()
        self.assertTrue(fired)
        self.loader.assert_not_called()

    def test_score_path_replacement_does_not_change_verified_bytes(self):
        from io import BytesIO
        stream = BytesIO()
        np.savez_compressed(stream, raw=1-self.values, probability=1-self.values)
        swap, fired = self.replace_after_read(self.scores, stream.getvalue())
        with swap:
            self.assertEqual(self.replay()['artifacts_verified'], 1)
        self.assertTrue(fired)

    def test_changed_score_rejected_before_deserialization(self):
        self.scores.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Integrity check failed for scores.npz'):
            self.replay()
        self.loader.assert_not_called()

    def reseal_scores(self, raw, probability):
        # Synthetic producer defect, not a new trust anchor for historical evidence.
        np.savez_compressed(self.scores, raw=raw, probability=probability)
        self.document['artifacts']['scores.npz'] = self.digest(self.scores)
        self.receipt.write_text(json.dumps(self.document))
        freeze = json.loads(self.freeze.read_text())
        freeze['arms'][self.name] = self.digest(self.receipt)
        self.freeze.write_text(json.dumps(freeze))
        self.anchor = self.digest(self.freeze)

    def test_authenticated_score_arrays_must_cover_exact_cohort(self):
        self.reseal_scores(np.append(self.values, .5), self.values)
        with self.assertRaisesRegex(ValueError, 'Invalid frozen score array'):
            self.replay()
        self.loader.assert_not_called()

    def test_authenticated_unsampled_scores_must_be_finite_probabilities(self):
        sampled = set(np.linspace(0, len(self.values) - 1, 256, dtype=np.int64))
        omitted = next(i for i in range(len(self.values)) if i not in sampled)
        for name, invalid in [('raw', np.nan), ('probability', np.inf),
                              ('raw', -0.1), ('probability', 1.1)]:
            with self.subTest(name=name, invalid=invalid):
                arrays = {key: self.values.copy() for key in ('raw', 'probability')}
                arrays[name][omitted] = invalid
                self.reseal_scores(**arrays)
                with self.assertRaisesRegex(ValueError, 'Invalid frozen score array'):
                    self.replay()
        self.loader.assert_not_called()

    def test_authenticated_archive_requires_exact_unique_members(self):
        import warnings
        import zipfile
        for member in ("raw.npy", "unrelated.npy", "raw"):
            with self.subTest(member=member):
                self.reseal_scores(self.values, self.values)
                with zipfile.ZipFile(self.scores, "a") as archive:
                    raw = archive.read("raw.npy")
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        archive.writestr(member, raw)
                self.document['artifacts']['scores.npz'] = self.digest(self.scores)
                self.receipt.write_text(json.dumps(self.document))
                freeze = json.loads(self.freeze.read_text())
                freeze['arms'][self.name] = self.digest(self.receipt)
                self.freeze.write_text(json.dumps(freeze))
                self.anchor = self.digest(self.freeze)
                with self.assertRaisesRegex(ValueError, 'Invalid frozen score archive'):
                    self.replay()
        self.loader.assert_not_called()

    def test_score_tolerance_must_not_allow_changed_threshold_decisions(self):
        values = self.values.copy()
        values[0] = .5
        self.reseal_scores(values, values)
        shifted = values.copy()
        shifted[0] -= 5e-13
        positions = np.linspace(0, len(values) - 1, 256, dtype=np.int64)
        with patch.object(replay, 'positive', return_value=shifted[positions]):
            with self.assertRaisesRegex(ValueError, 'Threshold decision mismatch'):
                self.replay()

    def test_calibrated_threshold_decisions_must_match(self):
        self.thresholds['validation_f1'] = .5
        self.document['thresholds'] = self.thresholds
        values = self.values.copy()
        values[0] = .5
        self.reseal_scores(values, values)
        shifted = values.copy()
        shifted[0] -= 5e-13
        positions = np.linspace(0, len(values) - 1, 256, dtype=np.int64)
        with patch.object(replay, 'positive', return_value=values[positions]), \
                patch.object(replay, 'calibrated', side_effect=lambda v, _: v if len(v) == len(values) else shifted[positions]):
            with self.assertRaisesRegex(ValueError, 'Threshold decision mismatch'):
                self.replay()

    def test_score_tolerance_without_decision_change_remains_valid(self):
        with patch.object(replay, 'positive', side_effect=lambda _, values: np.clip(values + 1e-14, 0, 1)):
            self.assertEqual(self.replay()['artifacts_verified'], 1)

    def test_authenticated_score_members_reject_trailing_bytes(self):
        import zipfile
        from io import BytesIO
        # Preserve both real arrays but add data outside the declared NPY body.
        for extra in (b"trailing", b"\x00" * 16384):
            with self.subTest(extra=len(extra)):
                raw = BytesIO()
                probability = BytesIO()
                np.save(raw, self.values, allow_pickle=False)
                np.save(probability, self.values, allow_pickle=False)
                with zipfile.ZipFile(self.scores, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr("raw.npy", raw.getvalue() + extra)
                    archive.writestr("probability.npy", probability.getvalue())
                self.document['artifacts']['scores.npz'] = self.digest(self.scores)
                self.receipt.write_text(json.dumps(self.document))
                freeze = json.loads(self.freeze.read_text())
                freeze['arms'][self.name] = self.digest(self.receipt)
                self.freeze.write_text(json.dumps(freeze))
                self.anchor = self.digest(self.freeze)
                with self.assertRaisesRegex(ValueError, 'Invalid frozen score array'):
                    self.replay()
        self.loader.assert_not_called()

    def test_freeze_rejects_ambiguous_membership(self):
        freeze = json.loads(self.freeze.read_text())
        for arms in ({**freeze['arms'], 'unexpected-arm': '0' * 64}, {}):
            with self.subTest(arms=arms):
                self.freeze.write_text(json.dumps({**freeze, 'arms': arms}))
                self.anchor = self.digest(self.freeze)
                with self.assertRaisesRegex(ValueError, 'Frozen arm membership differs'):
                    self.replay()
        self.loader.assert_not_called()

    def test_freeze_rejects_duplicate_members(self):
        original = self.freeze.read_text()
        self.freeze.write_text('{"arms": {}, ' + original[1:])
        self.anchor = self.digest(self.freeze)
        with self.assertRaisesRegex(ValueError, 'Invalid frozen JSON'):
            self.replay()
        self.loader.assert_not_called()

    def test_checkpoint_rejects_duplicate_and_nonfinite_members(self):
        original = self.receipt.read_text()
        freeze = json.loads(self.freeze.read_text())
        for prefix in ('"thresholds": {}, ', '"seconds": NaN, ', '"seconds": 1e400, '):
            with self.subTest(prefix=prefix):
                self.receipt.write_text('{' + prefix + original[1:])
                freeze['arms'][self.name] = self.digest(self.receipt)
                self.freeze.write_text(json.dumps(freeze))
                self.anchor = self.digest(self.freeze)
                with self.assertRaisesRegex(ValueError, 'Invalid frozen JSON'):
                    self.replay()
        self.loader.assert_not_called()

    def test_checkpoint_rejects_invalid_policy_contract(self):
        original = self.thresholds.copy()
        for invalid in ({}, {**original, 'extra': .5},
                        {**original, 'common_raw_0_50': .4},
                        {**original, 'common_calibrated_0_50': None},
                        {**original, 'validation_f1': True},
                        {**original, 'validation_fpr_0_01': 1.01},
                        {**original, 'validation_fpr_0_001': -0.01}):
            with self.subTest(invalid=invalid):
                self.thresholds.clear()
                self.thresholds.update(invalid)
                self.reseal_scores(self.values, self.values)
                with self.assertRaisesRegex(ValueError, 'Invalid frozen threshold policy'):
                    self.replay()
        self.loader.assert_not_called()

    def test_recomputed_scores_reject_scalar(self):
        values = np.full_like(self.values, .25)
        self.reseal_scores(values, values)
        with patch.object(replay, 'positive', return_value=np.float64(.25)):
            with self.assertRaisesRegex(ValueError, 'Invalid replay score array'):
                self.replay()

    def test_recomputed_scores_reject_out_of_range(self):
        values = np.zeros_like(self.values)
        self.reseal_scores(values, values)
        with patch.object(replay, 'positive', return_value=np.full(256, -1e-14)):
            with self.assertRaisesRegex(ValueError, 'Invalid replay score array'):
                self.replay()

    def test_full_cohort_detects_unsampled_score_difference(self):
        sampled = set(np.linspace(0, len(self.values) - 1, 256, dtype=np.int64))
        omitted = next(i for i in range(len(self.values)) if i not in sampled)
        changed = self.values.copy()
        changed[omitted] = .9 if changed[omitted] != .9 else .1
        self.reseal_scores(changed, changed)
        # An independently authenticated but incorrect producer output can
        # evade sampled numerical replay, not an explicit full-cohort replay.
        self.assertEqual(self.replay()['artifacts_verified'], 1)
        with self.assertRaises(AssertionError):
            replay.replay(None, self.run, self.anchor, full_cohort=True)

    def test_unsampled_calibration_inconsistency_rejected(self):
        sampled = set(np.linspace(0, len(self.values) - 1, 256, dtype=np.int64))
        omitted = next(i for i in range(len(self.values)) if i not in sampled)
        changed = self.values.copy()
        changed[omitted] = .9
        self.reseal_scores(self.values, changed)
        with self.assertRaisesRegex(ValueError, 'Frozen calibration scores differ'):
            self.replay()
        self.loader.assert_not_called()

    def test_unsampled_calibration_decision_mismatch_rejected(self):
        sampled = set(np.linspace(0, len(self.values) - 1, 256, dtype=np.int64))
        omitted = next(i for i in range(len(self.values)) if i not in sampled)
        raw = self.values.copy()
        raw[omitted] = .5
        changed = raw.copy()
        changed[omitted] -= 5e-13
        self.reseal_scores(raw, changed)
        with self.assertRaisesRegex(ValueError, 'Frozen calibration decision mismatch'):
            self.replay()
        self.loader.assert_not_called()

    def test_full_cohort_rejects_changed_budget_membership_within_tolerance(self):
        values = np.full_like(self.values, .25)
        self.reseal_scores(values, values)
        changed = values.copy()
        changed[-1] += 5e-13
        with patch.object(replay, 'positive', return_value=changed):
            with self.assertRaisesRegex(ValueError, 'Review budget membership mismatch'):
                replay.replay(None, self.run, self.anchor, full_cohort=True)

    def test_full_cohort_checks_overlap_excluded_review_budget(self):
        # All global quotas select the higher-scoring overlapping rows. The
        # registered overlap-excluded population must get its own ranking.
        values = np.r_[np.full(225, .75), np.full(75, .25)]
        overlap = np.arange(len(values)) < 225
        self.reseal_scores(values, values)
        self.reseal_rows(row_id=np.arange(len(values)), time=np.arange(len(values)),
                         amount=self.values, exact_feature_overlap=overlap)
        changed = values.copy()
        changed[-1] += 5e-13
        with patch.object(replay, '_feature_overlap', return_value=overlap), \
                patch.object(replay, 'positive', return_value=changed):
            self.assertFalse(any(replay._review_budget_mismatches(
                values, changed, np.arange(len(values)), np.arange(len(values))).values()))
            with self.assertRaisesRegex(ValueError, 'Overlap-excluded review budget membership mismatch'):
                replay.replay(None, self.run, self.anchor, full_cohort=True)
        with patch.object(replay, '_feature_overlap', return_value=overlap), \
                patch.object(replay, 'positive', return_value=values):
            result = replay.replay(None, self.run, self.anchor, full_cohort=True)
        self.assertEqual(result['overlap_excluded_rows'], 75)
        self.assertFalse(any(result['outcomes'][self.name][
            'overlap_excluded_review_budget_membership_mismatches'].values()))

    def test_full_cohort_rejects_changed_metric_order_and_ties_outside_budgets(self):
        # A low-ranked pair is outside every retrospective and hourly quota.
        # Even a within-tolerance swap or split can change AP/ROC-AUC and PR
        # tie groups for some labels, without changing any policy decision.
        for original_pair, changed_pair in (((.03, .03 + 4e-13), (.03 + 4e-13, .03)),
                                            ((.03, .03), (.03, .03 + 4e-13)),
                                            ((.03, .03 + 4e-13), (.03, .03))):
            with self.subTest(original_pair=original_pair, changed_pair=changed_pair):
                values = self.values.copy()
                values[:2] = original_pair
                changed = values.copy()
                changed[:2] = changed_pair
                self.reseal_scores(values, values)
                self.assertFalse(any(replay._review_budget_mismatches(
                    values, changed, np.arange(len(values)), np.arange(len(values))).values()))
                with patch.object(replay, 'positive', return_value=changed):
                    with self.assertRaisesRegex(ValueError, 'Raw metric ordering mismatch'):
                        replay.replay(None, self.run, self.anchor, full_cohort=True)

    def test_full_cohort_rejects_changed_calibration_bin_outside_thresholds(self):
        values = self.values.copy()
        values[30] = .1
        changed = values.copy()
        changed[30] -= 5e-13
        self.reseal_scores(values, values)
        # All raw scores, review quotas and operating decisions are unchanged.
        with patch.object(replay, 'positive', return_value=values), \
                patch.object(replay, 'calibrated', side_effect=[values, changed]):
            with self.assertRaisesRegex(ValueError, 'Calibration bin membership mismatch'):
                replay.replay(None, self.run, self.anchor, full_cohort=True)

    def test_full_cohort_accepts_score_change_without_membership_change(self):
        with patch.object(replay, 'positive', side_effect=lambda _, values: np.clip(values + 1e-14, 0, 1)):
            result = replay.replay(None, self.run, self.anchor, full_cohort=True)
        self.assertEqual(result['outcomes'][self.name]['review_budget_membership_mismatches'],
                         {'retrospective_25': 0, 'retrospective_50': 0, 'retrospective_100': 0,
                          'retrospective_200': 0, 'hourly_5_per_1000': 0})

    def test_hourly_budget_detects_change_outside_global_budgets(self):
        values = np.r_[np.full(200, .75), np.full(200, .25)]
        changed = values.copy()
        changed[-1] += 5e-13
        seconds = np.repeat([0, 3600], 200)
        self.assertEqual(replay._review_budget_mismatches(values, changed, seconds, np.arange(400)),
                         {'retrospective_25': 0, 'retrospective_50': 0, 'retrospective_100': 0,
                          'retrospective_200': 0, 'hourly_5_per_1000': 2})

    def test_full_cohort_receipt_reports_coverage(self):
        report = replay.replay(None, self.run, self.anchor, full_cohort=True)
        self.assertEqual(report['rows_per_model'], len(self.values))
        self.assertEqual(report['cohort_rows'], len(self.values))
        self.assertEqual(report['verification_scope'], 'full_cohort')
        self.assertFalse(report['row_labels_accessed'])
        sampled = self.replay()
        self.assertEqual(sampled['rows_per_model'], 256)
        self.assertEqual(sampled['verification_scope'], 'fixed_sample')

    def test_short_cohort_counts_distinct_predictor_rows(self):
        values = self.values[:12]
        self.reseal_scores(values, values)
        self.reseal_rows(row_id=np.arange(len(values)), time=np.arange(len(values)),
                         amount=values, exact_feature_overlap=np.zeros(len(values), bool))
        cohort = SimpleNamespace(metadata=lambda: {}, final_features=lambda: pd.DataFrame({'Amount': values}),
                                 final_time=lambda: pd.Series(np.arange(len(values))),
                                 _mature=lambda role: pd.DataFrame({'Amount': [-1.0]}))
        with patch.object(replay, 'load_ulb', return_value=cohort):
            report = self.replay()
        self.assertEqual(report['rows_per_model'], 12)
        self.assertEqual(report['cohort_rows'], 12)

    def test_empty_cohort_rejected_before_loading(self):
        cohort = SimpleNamespace(metadata=lambda: {}, final_features=lambda: pd.DataFrame({'Amount': []}))
        with patch.object(replay, 'load_ulb', return_value=cohort):
            with self.assertRaisesRegex(ValueError, 'Cannot verify an empty final cohort'):
                self.replay()
        self.loader.assert_not_called()

    def test_frozen_calibration_must_match_model(self):
        self.document['calibration'] = dict(self.calibration, intercept=1.0)
        self.reseal_scores(self.values, self.values)
        with self.assertRaisesRegex(ValueError, 'Checkpoint calibration metadata differs'):
            self.replay()
        self.loader.assert_called_once()

    def test_invalid_frozen_calibration_rejected_before_loading(self):
        for value in (None, dict(self.calibration, slope=True),
                      dict(self.calibration, slope=0.0),
                      dict(self.calibration, kind='unknown'),
                      {'kind': 'intercept_only_nonpositive_slope', 'slope': 0.0,
                       'intercept': 0.0, 'fitted_slope': 1.0}):
            with self.subTest(value=value):
                self.document['calibration'] = value
                self.reseal_scores(self.values, self.values)
                with self.assertRaisesRegex(ValueError, 'Invalid frozen calibration'):
                    self.replay()
        self.loader.assert_not_called()

    def test_bad_anchor_rejected_before_deserialization(self):
        self.anchor = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Integrity check failed for freeze.json'):
            self.replay()
        self.loader.assert_not_called()


class SyntheticProducerRoundTripTests(unittest.TestCase):
    def test_independent_chronology_rejects_shared_boundary_and_maturity_defects(self):
        from research_pipeline import ulb_benchmark as producer
        n = 4000
        frame = pd.DataFrame({name: np.arange(n, dtype=float) for name in producer.ULB_FEATURES})
        frame.insert(0, "Time", (np.arange(n) // 7) * 180.0)
        frame.index.name = producer.ROW_ID
        good = producer.UlbCohort(Path("unused"), "0" * 64, frame)
        with patch.object(producer, "_read_labels", side_effect=AssertionError("Unexpected label read")):
            # A consistent upstream fault must not redefine the registered split.
            for name, context in (
                ("boundary", patch.object(producer, "PARTITION_PERCENTAGES", (59, 75, 85))),
                ("maturity", patch.object(producer, "LABEL_DELAY_SECONDS", 0)),
            ):
                with self.subTest(name=name), context:
                    bad = producer.UlbCohort(Path("unused"), "0" * 64, frame)
                    if hasattr(replay, "_verify_chronology"):
                        with self.assertRaisesRegex(ValueError, "Frozen chronological partition differs"):
                            replay._verify_chronology(bad)
                    else:
                        self.fail("Shared chronological defect is not independently checked")
            if hasattr(replay, "_verify_chronology"):
                replay._verify_chronology(good)

    def test_registered_replay_matrix_does_not_inherit_producer_constants(self):
        import importlib.util
        from research_pipeline import ulb_treatment_study as producer
        columns = tuple(f"V{i}" for i in range(1, 29)) + ("Amount",)
        expected_arms = tuple((family, treatment, "full", 1702)
                              for family in ("logistic", "tree", "forest", "xgboost", "catboost")
                              for treatment in ("unweighted", "weighted", "random_over", "random_under", "smote")) + tuple(
                              (family, "unweighted", kind, 1702)
                              for family in ("logistic", "catboost") for kind in ("amount", "engineered_amount")) + (
                              ("logistic", "smote", "full", 1703), ("logistic", "smote", "full", 1704))
        with patch.object(producer, "ULB_FEATURES", columns[::-1]), \
                patch.object(producer, "ARMS", expected_arms[:-1]), \
                patch.object(producer, "QUOTAS", (1, 2)):
            spec = importlib.util.spec_from_file_location("independent_replay_probe", replay.__file__)
            probe = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(probe)
            frame = pd.DataFrame([np.arange(29)], columns=columns)
            with self.subTest("feature order"):
                np.testing.assert_array_equal(probe.matrix(frame, "full", None), [np.arange(29)])
            with self.subTest("arm membership"):
                self.assertEqual(probe.ARMS, expected_arms)
            with self.subTest("review quotas"):
                self.assertEqual(probe.QUOTAS, (25, 50, 100, 200))

    def test_probability_rows_form_binary_distribution(self):
        predictors = np.zeros((3, 1))
        good = np.array([[0.2, 0.8], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        model = SimpleNamespace(classes_=np.array([0, 1]), predict_proba=lambda _: good)
        np.testing.assert_array_equal(replay.positive(model, predictors), good[:, 1])
        # The fraud column alone is unchanged; malformed legitimate-class
        # probabilities must not be silently accepted by scientific replay.
        for legitimate in (0.7, 0.0):
            bad = good.copy()
            bad[0, 0] = legitimate
            model.predict_proba = lambda _, bad=bad: bad
            with self.subTest(legitimate=legitimate):
                with self.assertRaisesRegex(ValueError, "Invalid replay probability matrix"):
                    replay.positive(model, predictors)

    def test_estimator_configuration_rejects_shared_factory_defect(self):
        from research_pipeline.ulb_treatment_study import model_for
        from threadpoolctl import threadpool_limits

        rng = np.random.default_rng(20261230)
        predictors = rng.normal(size=(64, 3))
        labels = np.tile([0, 1], 32)
        with threadpool_limits(limits=1):
            for family, changes in (("logistic", {"C": 10}),
                                    ("tree", {"max_depth": 3}),
                                    ("forest", {"n_estimators": 5}),
                                    ("xgboost", {"n_estimators": 5}),
                                    ("catboost", {"iterations": 5})):
                with self.subTest(family=family):
                    arm = (family, "unweighted", "full", 1702)
                    bad = model_for(family, 1702).set_params(**changes).fit(predictors, labels)
                    # The old verifier used the same factory as the producer.
                    # A shared wrong constructor must not certify itself.
                    with patch.object(replay, "model_for", return_value=bad, create=True):
                        with self.assertRaisesRegex(ValueError, "Frozen estimator configuration differs"):
                            replay._verify_estimator_configuration({"estimator": bad}, arm)

    def test_fit_preprocessing_rejects_shared_mean_defect(self):
        from sklearn.preprocessing import StandardScaler
        fit = pd.DataFrame({'Amount': [0., 2., 2., 5., 10.]})
        cohort = SimpleNamespace(_mature=lambda role: fit)
        original_fit = StandardScaler.fit
        def shifted(scaler, *args, **kwargs):
            result = original_fit(scaler, *args, **kwargs)
            result.mean_ += 0.25
            return result
        with patch.object(StandardScaler, 'fit', shifted):
            state = {'amount_reference': None,
                     'scaler': StandardScaler().fit(fit.Amount.to_numpy()[:, None])}
            with self.assertRaisesRegex(ValueError, 'Frozen fit preprocessing differs'):
                replay._verify_fit_preprocessing(cohort, state, 'amount', {})
        # Ordinary, constant, and numerically near-constant feature columns.
        for values in ([0., 2., 2., 5., 10.], [7.] * 5,
                       [1e12, 1e12 + 0.0001, 1e12, 1e12, 1e12]):
            fit = pd.DataFrame({'Amount': values})
            state = {'amount_reference': None,
                     'scaler': StandardScaler().fit(fit.Amount.to_numpy()[:, None])}
            replay._verify_fit_preprocessing(cohort, state, 'amount', {})

    def test_fit_only_ecdf_rejects_shared_left_boundary_defect(self):
        from research_pipeline import ulb_treatment_study as producer
        from sklearn.preprocessing import StandardScaler
        from contextlib import nullcontext
        fit = pd.DataFrame({'Amount': [0., 2., 2., 5., 10.]})
        reference = np.sort(fit.Amount.to_numpy())
        cohort = SimpleNamespace(_mature=lambda role: fit)
        def wrong(frame, kind, ref):
            amount = frame.Amount.to_numpy()
            return np.column_stack((amount, np.log1p(amount),
                                    np.searchsorted(ref, amount, side='left') / len(ref)))
        state = {'amount_reference': reference,
                 'scaler': StandardScaler().fit(wrong(fit, 'engineered_amount', reference))}
        shared = replay.matrix.__module__ == producer.__name__
        injection = patch.object(replay, 'matrix', side_effect=wrong) if shared else nullcontext()
        with injection, self.assertRaisesRegex(ValueError, 'Frozen fit preprocessing differs'):
            replay._verify_fit_preprocessing(cohort, state, 'engineered_amount', {})
        state['scaler'] = StandardScaler().fit(producer.matrix(fit, 'engineered_amount', reference))
        replay._verify_fit_preprocessing(cohort, state, 'engineered_amount', {})
        # Explicit tie and out-of-range boundary contract, including zero.
        query = pd.DataFrame({'Amount': [-0., 1., 2., 3., 10., 11.]})
        np.testing.assert_array_equal(replay.matrix(query, 'engineered_amount', reference)[:, 2],
                                      [.2, .2, .6, .6, 1., 1.])

    def test_independent_validation_thresholds(self):
        from research_pipeline.ulb_treatment_study import thresholds
        from fractions import Fraction
        rng = np.random.default_rng(20261229)
        for n in (10, 101, 1001, 2001):
            for _ in range(25):
                labels = (rng.random(n) < .08).astype(np.int64)
                labels[0], labels[1] = 0, 1
                scores = rng.integers(0, 11, size=n) / 10
                positive_count = int(labels.sum())
                negative_count = n - positive_count
                levels = sorted(set(scores.tolist()), reverse=True)
                candidates = []
                for level in levels:
                    selected = scores >= level
                    tp = int(np.count_nonzero(selected & (labels == 1)))
                    fp = int(np.count_nonzero(selected & (labels == 0)))
                    candidates.append((level, tp, fp))
                expected = {'common_raw_0_50': .5, 'common_calibrated_0_50': .5}
                best = max(candidates, key=lambda item: Fraction(2 * item[1], positive_count + item[1] + item[2]))
                expected['validation_f1'] = best[0] if best[1] else None
                for limit, key in ((1000, 'validation_fpr_0_001'), (100, 'validation_fpr_0_01')):
                    allowed = [item for item in candidates if Fraction(item[2], negative_count) <= Fraction(1, limit)]
                    best = max(allowed, key=lambda item: item[1], default=None)
                    expected[key] = best[0] if best is not None and best[1] else None
                self.assertEqual(replay._independent_validation_thresholds(labels, scores), expected)
                self.assertEqual(thresholds(labels, scores), expected)

    def test_real_producer_artifacts_roundtrip(self):
        # Exercise all registered configurations with invented data only. Final
        # features have no labels; the three development roles are disjoint.
        from research_pipeline.ulb_benchmark import ULB_FEATURES
        from research_pipeline.ulb_treatment_study import ARMS, fit_arm, name_for, sha256, write_json
        from threadpoolctl import threadpool_limits

        rng = np.random.default_rng(20261226)

        def frame(n):
            result = pd.DataFrame(rng.normal(size=(n, len(ULB_FEATURES))), columns=ULB_FEATURES)
            result['Amount'] = rng.uniform(0, 100, size=n)
            return result

        def development(n):
            features = frame(n)
            labels = pd.Series((np.arange(n) % 20 == 0).astype(np.int64))
            features['V1'] += 2 * labels
            return SimpleNamespace(features=features, labels=labels)

        fit, calibration, validation = (development(n) for n in (1000, 300, 300))
        final = frame(300)
        for index, part in enumerate((fit, calibration, validation)):
            final.iloc[index] = part.features.iloc[0]
        final.iloc[3] = final.iloc[0]
        final.iloc[4] = final.iloc[0]
        final.loc[4, 'Amount'] = np.nextafter(final.loc[4, 'Amount'], np.inf)
        expected_overlap = np.zeros(len(final), bool)
        expected_overlap[:4] = True
        binding = {'project_revision_at_start': 'synthetic-producer-roundtrip'}
        cohort = SimpleNamespace(metadata=lambda: {'synthetic': True}, final_features=lambda: final,
                                 final_time=lambda: pd.Series(np.arange(len(final))),
                                 _mature=lambda role: {'fit': fit, 'calibration': calibration,
                                                       'validation': validation}[role].features)
        cohort.development = lambda: {'fit': fit, 'calibration': calibration, 'validation': validation}
        cohort.final_labels = lambda: self.fail('Final labels must not be read')
        with TemporaryDirectory() as directory, threadpool_limits(limits=1):
            run = Path(directory)
            checkpoints = {}
            for arm in ARMS:
                name = name_for(arm)
                fit_arm(arm, binding, run / name, fit, calibration, validation, final)
                checkpoints[name] = sha256(run / name / 'checkpoint.json')
            rows = run / 'evaluation-rows.npz'
            np.savez_compressed(rows, row_id=final.index.to_numpy(), time=np.arange(len(final)),
                                amount=final.Amount.to_numpy(), exact_feature_overlap=expected_overlap)
            anchor = write_json(run / 'freeze.json', {'binding': binding, 'cohort': cohort.metadata(),
                                                      'evaluation_rows_sha256': sha256(rows),
                                                      'arms': checkpoints,
                                                      'development_label_support': {
                                                          role: {'rows': len(part.labels), 'fraud': int(part.labels.sum())}
                                                          for role, part in cohort.development().items()},
                                                      'support_minima_met': False,
                                                      'evaluation_labels_accessed_by_freeze': False,
                                                      'previous_public_holdout_exposure': True,
                                                      'fitted_arms': len(ARMS)})
            # Only source acquisition and runtime binding are substituted. No
            # model loader, scorer, calibrator or artifact parser is mocked.
            with patch.object(replay, 'binding', return_value=binding), patch.object(replay, 'load_ulb', return_value=cohort), patch.object(replay, '_verify_chronology', create=True), patch.object(replay, '_verify_source_retention', create=True), patch.object(replay, '_development_for_replay', return_value=cohort.development()):
                custody = replay.verify_custody(run, anchor)
                self.assertEqual(custody['arms_hash_verified'], 31)
                self.assertFalse(custody['model_deserialization_performed'])
                report = replay.replay(None, run, anchor)
                self.assertEqual(report['artifacts_verified'], len(ARMS))
                self.assertEqual(report['rows_per_model'], 256)
                self.assertFalse(report['row_labels_accessed'])
                self.assertEqual(set(report['outcomes']), set(checkpoints))
                for outcome in report['outcomes'].values():
                    self.assertLessEqual(outcome['maximum_absolute_raw_score_difference'], 1e-12)
                    self.assertLessEqual(outcome['maximum_absolute_calibrated_score_difference'], 1e-12)
                    self.assertFalse(any(outcome['threshold_decision_mismatches'].values()))
                full = replay.replay(None, run, anchor, full_cohort=True)
                self.assertEqual(full['artifacts_verified'], len(ARMS))
                self.assertEqual(full['rows_per_model'], len(final))
                self.assertEqual(full['verification_scope'], 'full_cohort')
                self.assertFalse(full['row_labels_accessed'])
                for outcome in full['outcomes'].values():
                    self.assertFalse(any(outcome['threshold_decision_mismatches'].values()))
                verified = replay.replay(None, run, anchor, full_cohort=True,
                                         verify_development_policies=True)
                self.assertTrue(verified['development_policies_recomputed'])
                self.assertTrue(verified['row_labels_accessed'])
                self.assertFalse(verified['final_labels_accessed'])
                # Reauthenticate a changed validation threshold in both retained
                # records. Scores still agree; only development replay rejects it.
                target = run / name_for(ARMS[0])
                model_path, checkpoint_path, freeze_path = (target / 'model.joblib',
                    target / 'checkpoint.json', run / 'freeze.json')
                originals = {p: p.read_bytes() for p in (model_path, checkpoint_path, freeze_path)}
                try:
                    model = replay.joblib.load(model_path)
                    model['thresholds']['validation_f1'] = 0.0
                    replay.joblib.dump(model, model_path, compress=3)
                    receipt = json.loads(checkpoint_path.read_text())
                    receipt['thresholds'] = model['thresholds']
                    receipt['artifact_size_bytes'] = model_path.stat().st_size
                    receipt['artifacts']['model.joblib'] = sha256(model_path)
                    checkpoint_path.write_text(json.dumps(receipt))
                    freeze = json.loads(freeze_path.read_text())
                    freeze['arms'][name_for(ARMS[0])] = sha256(checkpoint_path)
                    freeze_path.write_text(json.dumps(freeze))
                    changed = sha256(freeze_path)
                    replay.replay(None, run, changed, full_cohort=True)
                    with self.assertRaisesRegex(ValueError, 'Frozen development policy differs'):
                        replay.replay(None, run, changed, full_cohort=True, verify_development_policies=True)
                    # A shared threshold-selector defect must not certify itself.
                    from research_pipeline.ulb_treatment_study import thresholds as producer_thresholds
                    def compromised_selector(labels, scores):
                        selected = producer_thresholds(labels, scores)
                        selected['validation_f1'] = 0.0
                        return selected
                    calls = iter([True] + [False] * (len(ARMS) - 1))
                    def selector_fault(labels, scores):
                        return (compromised_selector(labels, scores) if next(calls)
                                else producer_thresholds(labels, scores))
                    with patch.object(replay, 'thresholds', side_effect=selector_fault, create=True):
                        with self.assertRaisesRegex(ValueError, 'Frozen development policy differs'):
                            replay.replay(None, run, changed, full_cohort=True, verify_development_policies=True)
                finally:
                    for path, data in originals.items():
                        path.write_bytes(data)
                # A valid score replay is not evidence of fit-only preprocessing:
                # neither retained sample count nor variance is used by transform.
                # Reauthenticate each synthetic inconsistency and demand rejection.
                engineered = next(arm for arm in ARMS if arm[2] == 'engineered_amount')
                for arm, field in ((ARMS[0], 'n_samples_seen_'), (ARMS[0], 'var_'),
                                   (engineered, 'amount_reference')):
                    target_arm = run / name_for(arm)
                    model_path = target_arm / 'model.joblib'
                    checkpoint_path = target_arm / 'checkpoint.json'
                    freeze_path = run / 'freeze.json'
                    originals = {path: path.read_bytes() for path in (model_path, checkpoint_path, freeze_path)}
                    with self.subTest(fitted_state=field):
                        try:
                            model = replay.joblib.load(model_path)
                            if field == 'amount_reference':
                                reference = model[field].copy()
                                reference[0] = np.nextafter(reference[0], -np.inf)
                                # A one-ULP shift below the minimum cannot change
                                # counts for this final cohort; verify explicitly.
                                np.testing.assert_array_equal(
                                    np.searchsorted(reference, final.Amount, side='right'),
                                    np.searchsorted(model[field], final.Amount, side='right'))
                                model[field] = reference
                            else:
                                setattr(model['scaler'], field, getattr(model['scaler'], field) + 1)
                            replay.joblib.dump(model, model_path, compress=3)
                            checkpoint = json.loads(checkpoint_path.read_text())
                            checkpoint['artifact_size_bytes'] = model_path.stat().st_size
                            checkpoint['artifacts']['model.joblib'] = sha256(model_path)
                            checkpoint_path.write_text(json.dumps(checkpoint))
                            freeze = json.loads(freeze_path.read_text())
                            freeze['arms'][name_for(arm)] = sha256(checkpoint_path)
                            freeze_path.write_text(json.dumps(freeze))
                            with self.assertRaisesRegex(ValueError, 'Frozen fit preprocessing differs'):
                                replay.replay(None, run, sha256(freeze_path), full_cohort=True)
                        finally:
                            for path, data in originals.items():
                                path.write_bytes(data)
                # Constructor metadata can contradict the frozen arm while the
                # already-fitted coefficients still produce identical scores.
                for field, replacement in (('random_state', 1703), ('C', 2)):
                    target_arm = run / name_for(ARMS[0])
                    model_path = target_arm / 'model.joblib'
                    checkpoint_path = target_arm / 'checkpoint.json'
                    freeze_path = run / 'freeze.json'
                    originals = {path: path.read_bytes() for path in (model_path, checkpoint_path, freeze_path)}
                    with self.subTest(estimator_parameter=field):
                        try:
                            state = replay.joblib.load(model_path)
                            state['estimator'].set_params(**{field: replacement})
                            replay.joblib.dump(state, model_path, compress=3)
                            checkpoint = json.loads(checkpoint_path.read_text())
                            checkpoint['artifact_size_bytes'] = model_path.stat().st_size
                            checkpoint['artifacts']['model.joblib'] = sha256(model_path)
                            checkpoint_path.write_text(json.dumps(checkpoint))
                            freeze = json.loads(freeze_path.read_text())
                            freeze['arms'][name_for(ARMS[0])] = sha256(checkpoint_path)
                            freeze_path.write_text(json.dumps(freeze))
                            with self.assertRaisesRegex(ValueError, 'Frozen estimator configuration differs'):
                                replay.replay(None, run, sha256(freeze_path), full_cohort=True)
                        finally:
                            for path, data in originals.items():
                                path.write_bytes(data)
                # A real file generated by the producer must fail if changed
                # without a new trusted commitment; no alternate model is loaded.
                target = run / name_for(ARMS[0]) / 'scores.npz'
                with target.open('ab') as stream:
                    stream.write(b'changed')
                with self.assertRaisesRegex(ValueError, 'Integrity check failed for scores.npz'):
                    replay.replay(None, run, anchor)


if __name__ == '__main__':
    unittest.main()
