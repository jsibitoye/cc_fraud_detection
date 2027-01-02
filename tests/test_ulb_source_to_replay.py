"""Synthetic CSV-to-freeze-to-replay qualification; no historical inputs."""
import hashlib
import io
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research_pipeline import ulb_benchmark as source
from research_pipeline.ulb_treatment_study import ARMS, fit_arm, name_for, sha256, write_json
from scripts import verify_ulb_treatment_artifacts as replay


class SourceToReplayTests(unittest.TestCase):
    def test_replay_development_label_identity_and_domain(self):
        roles = ("fit", "calibration", "validation")
        rows = {role: pd.DataFrame({"Time": [float(i)], **{name: [0.0] for name in source.ULB_FEATURES}},
                                   index=pd.Index([i], name=source.ROW_ID))
                for i, role in enumerate(roles)}
        ids = pd.Index([0, 1, 2], name=source.ROW_ID)
        valid = pd.Series([0, 1, 0], index=ids, dtype=np.int8)
        with TemporaryDirectory() as d:
            csv = Path(d) / "labels.csv"
            frame = pd.DataFrame({name: [0.0] * 4 for name in source.PREDICTORS})
            frame["Class"] = ["0", "1", "0", "DO_NOT_READ_FINAL"]
            frame.to_csv(csv, index=False)
            with patch.object(replay, "SOURCE_SHA256", sha256(csv)), \
                    patch.object(source, "_read_labels", return_value=valid) as reader:
                parts = replay._development_for_replay(csv, rows)
                reader.assert_called_once()
                self.assertTrue(reader.call_args.args[2].equals(ids))
                self.assertEqual([int(parts[role].labels.iloc[0]) for role in roles], [0, 1, 0])
            # Preserve valid IDs, binary values and class support while swapping labels.
            wrong = pd.Series([1, 0, 0], index=ids, dtype=np.int8)
            with patch.object(replay, "SOURCE_SHA256", sha256(csv)), \
                    patch.object(source, "_read_labels", return_value=wrong):
                with self.assertRaisesRegex(ValueError, "Replay development labels differ"):
                    replay._development_for_replay(csv, rows)
        for bad in (valid.iloc[::-1], valid.iloc[:-1], valid.replace(1, 2)):
            with self.subTest(labels=bad.tolist()), patch.object(source, "_read_labels", return_value=bad):
                with self.assertRaisesRegex(ValueError, "Replay development labels differ"):
                    replay._development_for_replay(Path("unused.csv"), rows)
        duplicated = dict(rows, validation=rows["fit"])
        with patch.object(source, "_read_labels", side_effect=AssertionError("Labels must not be read")):
            with self.assertRaisesRegex(ValueError, "Invalid replay development row identities"):
                replay._development_for_replay(Path("unused.csv"), duplicated)

    def test_replay_rejects_shared_snapshot_digest_defect(self):
        n = 4000
        frame = pd.DataFrame({name: np.arange(n, dtype=float) for name in source.ULB_FEATURES})
        frame.insert(0, "Time", np.arange(n) * 90.0)
        frame["Class"] = np.where(np.arange(n) % 20 == 0, "1", "0")
        frame.loc[3400:, "Class"] = "DO_NOT_READ_FINAL"
        with TemporaryDirectory() as d:
            path = Path(d) / "source.csv"
            frame.to_csv(path, index=False)
            digest = sha256(path)
            original = path.read_bytes()
            cohort = source.load_ulb(path, digest)
            with patch.object(replay, "SOURCE_SHA256", digest):
                mature = replay._verify_chronology(cohort, cohort.metadata())
                replay._verify_source_retention(cohort, path, cohort.metadata())
                replay._development_for_replay(path, mature)
                # Model a shared snapshot helper returning altered bytes while
                # still asserting the original digest. Change only an unread
                # final label so predictor and mature-label values agree.
                substituted = original.replace(b"DO_NOT_READ_FINAL", b"OTHER_WITHHELD_VALUE", 1)
                self.assertNotEqual(hashlib.sha256(substituted).hexdigest(), digest)

                @contextmanager
                def faulty_snapshot(*args):
                    with io.BytesIO(substituted) as stream:
                        yield stream

                with patch.object(source, "_verified_source", faulty_snapshot):
                    with self.subTest(phase="predictors"), \
                            patch.object(source, "_read_labels", side_effect=AssertionError("Unexpected label read")):
                        with self.assertRaisesRegex(ValueError, "source bytes differ from trusted SHA-256"):
                            replay._verify_source_retention(cohort, path, cohort.metadata())
                    with self.subTest(phase="development"):
                        with self.assertRaisesRegex(ValueError, "source bytes differ from trusted SHA-256"):
                            replay._development_for_replay(path, mature)

    def test_replay_rejects_shared_predictor_value_defect(self):
        n = 4100
        frame = pd.DataFrame({name: np.arange(n, dtype=float) / 17 for name in source.ULB_FEATURES})
        frame.insert(0, "Time", np.arange(n) * 90.0)
        frame["Class"] = "DO_NOT_READ_FINAL"
        with TemporaryDirectory() as d:
            csv = Path(d) / "predictors.csv"
            frame.to_csv(csv, index=False)
            digest = sha256(csv)
            raw = source._read_predictors(csv, digest)
            with patch.object(replay, "SOURCE_SHA256", digest), \
                    patch.object(source, "_read_labels", side_effect=AssertionError("Unexpected label read")):
                cohort = source.UlbCohort(csv, digest, raw)
                replay._verify_source_retention(cohort, csv, cohort.metadata())
                changed = raw.copy()
                changed.loc[4099, "V7"] += 1
                truncated = raw.iloc[:-1].copy()
                for altered in (changed, truncated):
                    with self.subTest(rows=len(altered)):
                        # Simulate a reader defect shared by producer and verifier.
                        faulty = source.UlbCohort(csv, digest, altered)
                        with patch.object(source, "_read_predictors", return_value=altered), \
                                patch.object(replay, "_read_predictors", return_value=altered):
                            with self.assertRaisesRegex(ValueError, "Frozen source predictor values differ"):
                                replay._verify_source_retention(faulty, csv, faulty.metadata())

    def test_rehashed_freeze_with_shared_maturity_defect_is_rejected(self):
        n = 4000
        frame = pd.DataFrame({name: np.arange(n, dtype=float) for name in source.ULB_FEATURES})
        frame.insert(0, "Time", np.arange(n) * 90.0)
        frame["Class"] = np.where(np.arange(n) % 20 == 0, "1", "0")
        frame.loc[3400:, "Class"] = "DO_NOT_READ_FINAL"
        binding = {"project_revision_at_start": "synthetic-maturity-defect"}
        arm = ("logistic", "unweighted", "amount", 1702)
        with TemporaryDirectory() as d, threadpool_limits(limits=1):
            root = Path(d); csv = root / "synthetic.csv"; run = root / "run"; run.mkdir()
            frame.to_csv(csv, index=False)
            digest = sha256(csv)
            with patch.object(source, "LABEL_DELAY_SECONDS", 0):
                cohort = source.load_ulb(csv, digest)
                parts = cohort.development()
                final = cohort.final_features()
                name = name_for(arm)
                fit_arm(arm, binding, run / name, parts["fit"], parts["calibration"], parts["validation"], final)
                rows = run / "evaluation-rows.npz"
                np.savez_compressed(rows, row_id=final.index.to_numpy(), time=cohort.final_time().to_numpy(),
                                    amount=final.Amount.to_numpy(), exact_feature_overlap=np.zeros(len(final), bool))
                anchor = write_json(run / "freeze.json", {"binding": binding, "cohort": cohort.metadata(),
                    "evaluation_rows_sha256": sha256(rows), "arms": {name: sha256(run / name / "checkpoint.json")}})
                with patch.object(replay, "SOURCE_SHA256", digest), patch.object(replay, "ARMS", (arm,)), \
                        patch.object(replay, "binding", return_value=binding), \
                        patch.object(source, "_read_labels", side_effect=AssertionError("Unexpected label read")):
                    with self.assertRaisesRegex(ValueError, "Frozen chronological partition differs"):
                        replay.replay(csv, run, anchor, full_cohort=True)

    def test_rehashed_freeze_retaining_duplicate_predictors_is_rejected(self):
        n = 4000
        frame = pd.DataFrame({name: np.arange(n, dtype=float) for name in source.ULB_FEATURES})
        frame.insert(0, "Time", np.arange(n) * 90.0)
        frame.loc[11, list(source.PREDICTORS)] = frame.loc[10, list(source.PREDICTORS)].to_numpy()
        frame["Class"] = np.where(np.arange(n) % 20 == 0, "1", "0")
        frame.loc[11, "Class"] = "1"
        frame.loc[3400:, "Class"] = "DO_NOT_READ_FINAL"
        binding = {"project_revision_at_start": "synthetic-duplicate-defect"}
        arm = ("logistic", "unweighted", "amount", 1702)
        with TemporaryDirectory() as d, threadpool_limits(limits=1):
            root = Path(d); csv = root / "synthetic.csv"; run = root / "run"; run.mkdir()
            frame.to_csv(csv, index=False)
            digest = sha256(csv)
            # Both producer and replay retain every duplicate under this shared defect.
            with patch.object(pd.DataFrame, "duplicated", lambda self, *a, **k: pd.Series(False, index=self.index)):
                cohort = source.load_ulb(csv, digest)
                self.assertEqual(cohort.metadata()["duplicate_rows_excluded"], 0)
                parts = cohort.development()
                final = cohort.final_features()
                name = name_for(arm)
                fit_arm(arm, binding, run / name, parts["fit"], parts["calibration"], parts["validation"], final)
                rows = run / "evaluation-rows.npz"
                np.savez_compressed(rows, row_id=final.index.to_numpy(), time=cohort.final_time().to_numpy(),
                                    amount=final.Amount.to_numpy(), exact_feature_overlap=np.zeros(len(final), bool))
                anchor = write_json(run / "freeze.json", {"binding": binding, "cohort": cohort.metadata(),
                    "evaluation_rows_sha256": sha256(rows), "arms": {name: sha256(run / name / "checkpoint.json")}})
                with patch.object(replay, "SOURCE_SHA256", digest), patch.object(replay, "ARMS", (arm,)), patch.object(replay, "binding", return_value=binding), patch.object(source, "_read_labels", side_effect=AssertionError("Unexpected label read")):
                    with self.assertRaisesRegex(ValueError, "Frozen source retention differs"):
                        replay.replay(csv, run, anchor, full_cohort=True)

    def test_chronological_csv_to_strict_replay(self):
        # Integer-valued invented predictors make the independent oracle exact.
        rng = np.random.default_rng(20261229)
        n = 4000
        frame = pd.DataFrame(rng.integers(-100, 100, size=(n, 29)), columns=source.ULB_FEATURES)
        frame['Amount'] = rng.integers(0, 1000, size=n)
        frame['Time'] = (np.arange(n) // 7) * 180
        frame['Class'] = np.where(np.arange(n) % 20 == 0, '1', '0')
        # Distinct-time vector repeat, plus same-time duplicate pair with conflicting labels.
        frame.loc[3900, list(source.ULB_FEATURES)] = frame.loc[20, list(source.ULB_FEATURES)].to_numpy()
        frame.loc[11, list(source.PREDICTORS)] = frame.loc[10, list(source.PREDICTORS)].to_numpy()
        frame.loc[11, 'Class'] = '1'
        frame = frame.sample(frac=1, random_state=91).reset_index(drop=True)[list(source.SOURCE_COLUMNS)]
        # Independently derive physical-row assignments without pandas partition helpers.
        rows = list(frame.itertuples(index=False, name=None))
        counts = {}
        for row in rows:
            counts[row[:-1]] = counts.get(row[:-1], 0) + 1
        ordered = sorted((i for i, row in enumerate(rows) if counts[row[:-1]] == 1), key=lambda i: (rows[i][0], i))
        ends = [0]
        for numerator in (60, 75, 85):
            target = (len(ordered) * numerator + 99) // 100
            cutoff = rows[ordered[target - 1]][0]
            ends.append(sum(rows[i][0] <= cutoff for i in ordered))
        ends.append(len(ordered))
        assigned = {role: ordered[a:b] for role, a, b in zip(('fit', 'calibration', 'validation', 'final'), ends, ends[1:])}
        mature = {role: [i for i in assigned[role] if rows[i][0] <= rows[assigned[role][-1]][0] - 3600]
                  for role in ('fit', 'calibration', 'validation')}
        dev_ids = [i for role in mature for i in mature[role]]
        vectors = {rows[i][1:-1] for i in dev_ids}
        overlap = np.array([rows[i][1:-1] in vectors for i in assigned['final']], dtype=bool)
        self.assertEqual(len(rows) - len(ordered), 2)
        self.assertGreater(np.count_nonzero(overlap), 0)
        # Invalid final labels would fail the real reader if the verifier selected them.
        frame.loc[assigned['final'], 'Class'] = 'DO_NOT_READ_FINAL'
        binding = {'project_revision_at_start': 'synthetic-csv-qualification'}
        with TemporaryDirectory() as d, threadpool_limits(limits=1):
            root = Path(d); csv = root / 'synthetic.csv'; run = root / 'run'; run.mkdir()
            frame.to_csv(csv, index=False)
            digest = sha256(csv)
            cohort = source.load_ulb(csv, digest)
            self.assertEqual(cohort.metadata()['duplicate_rows_excluded'], 2)
            parts = cohort.development()
            for role, part in parts.items():
                self.assertEqual(part.features.index.tolist(), mature[role])
                self.assertEqual(part.labels.tolist(), [int(rows[i][-1]) for i in mature[role]])
            final = cohort.final_features()
            self.assertEqual(final.index.tolist(), assigned['final'])
            arms = {}
            for arm in ARMS:
                name = name_for(arm)
                fit_arm(arm, binding, run / name, parts['fit'], parts['calibration'], parts['validation'], final)
                arms[name] = sha256(run / name / 'checkpoint.json')
            row_archive = run / 'evaluation-rows.npz'
            np.savez_compressed(row_archive, row_id=np.asarray(assigned['final']),
                time=np.array([rows[i][0] for i in assigned['final']]),
                amount=np.array([rows[i][-2] for i in assigned['final']]), exact_feature_overlap=overlap)
            anchor = write_json(run / 'freeze.json', {'binding': binding, 'cohort': cohort.metadata(),
                'evaluation_rows_sha256': sha256(row_archive), 'arms': arms,
                'development_label_support': {role: {'rows': len(part.labels), 'fraud': int(part.labels.sum())}
                                              for role, part in parts.items()},
                'support_minima_met': all(int(parts[role].labels.sum()) >= minimum
                                         for role, minimum in (('fit', 100), ('calibration', 50), ('validation', 50))),
                'evaluation_labels_accessed_by_freeze': False, 'previous_public_holdout_exposure': True,
                'fitted_arms': len(ARMS)})
            label_calls = []
            real_read = source._read_labels
            def traced(path, expected, row_ids):
                label_calls.append(row_ids.tolist())
                self.assertEqual(row_ids.tolist(), dev_ids)
                return real_read(path, expected, row_ids)
            with patch.object(replay, 'SOURCE_SHA256', digest), patch.object(replay, 'binding', return_value=binding), patch.object(source, '_read_labels', side_effect=traced):
                self.assertEqual(replay.verify_custody(run, anchor)['arms_hash_verified'], len(ARMS))
                sampled = replay.replay(csv, run, anchor)
                self.assertEqual(sampled['rows_per_model'], 256)
                self.assertEqual(label_calls, [])
                # Strict replay must select its own mature development rows;
                # the producer convenience method is outside this trust boundary.
                with patch.object(source.UlbCohort, "development", side_effect=AssertionError("Producer development method called")):
                    result = replay.replay(csv, run, anchor, full_cohort=True, verify_development_policies=True)
                self.assertEqual(result['artifacts_verified'], len(ARMS))
                self.assertEqual(result['rows_per_model'], len(assigned['final']))
                self.assertEqual(label_calls, [dev_ids])
                self.assertFalse(result['final_labels_accessed'])
                self.assertTrue(all(not any(o['review_budget_membership_mismatches'].values()) for o in result['outcomes'].values()))
                # The producer and verifier must not certify the same faulty
                # calibration helper. Fit a real synthetic arm with an invented
                # wrong policy, then test it against the registered calibration.
                from research_pipeline import ulb_treatment_study as producer
                arm = ARMS[0]
                fault = {"kind": "sigmoid", "slope": 1.0, "intercept": 0.0}
                bad_path = root / 'faulty-calibration'
                with patch.object(producer, 'calibrate', return_value=fault):
                    fit_arm(arm, binding, bad_path, parts['fit'], parts['calibration'], parts['validation'], final)
                state = replay.joblib.load(bad_path / 'model.joblib')
                checkpoint = json.loads((bad_path / 'checkpoint.json').read_text())
                self.assertEqual(state['calibration'], fault)
                with patch.object(replay, 'calibrate', return_value=fault, create=True):
                    with self.assertRaisesRegex(ValueError, 'Frozen development policy differs'):
                        replay._verify_development_policies(state, checkpoint, arm, parts)
                # A shared score-application defect must not validate its own
                # frozen probabilities, even if the model and calibration fit
                # are genuine. Limit this isolated replay to one synthetic arm.
                from contextlib import nullcontext
                import shutil
                fault = lambda raw, _: np.full_like(raw, 0.99)
                faulty_run = root / 'faulty-application'
                faulty_run.mkdir()
                with patch.object(producer, 'calibrated', side_effect=fault):
                    fit_arm(arm, binding, faulty_run / name_for(arm), parts['fit'],
                            parts['calibration'], parts['validation'], final)
                shutil.copyfile(row_archive, faulty_run / row_archive.name)
                faulty_freeze = json.loads((run / 'freeze.json').read_text())
                faulty_freeze['arms'] = {name_for(arm): sha256(faulty_run / name_for(arm) / 'checkpoint.json')}
                faulty_anchor = write_json(faulty_run / 'freeze.json', faulty_freeze)
                # Simulate the shared imported producer helper only if replay
                # still uses it. A separately implemented verifier is untouched.
                shared = (replay.calibrated.__module__ == producer.__name__)
                injection = patch.object(replay, 'calibrated', side_effect=fault) if shared else nullcontext()
                with injection, patch.object(replay, 'ARMS', (arm,)):
                    with self.assertRaisesRegex(ValueError, 'Frozen calibration scores differ'):
                        replay.replay(csv, faulty_run, faulty_anchor, full_cohort=True)
                # A producer that selects the negative class must not certify
                # its own frozen raw scores through a shared verifier helper.
                wrong_positive = lambda model, values: model.predict_proba(values)[:, 0]
                wrong_run = root / 'faulty-positive-class'
                wrong_run.mkdir()
                with patch.object(producer, 'positive', side_effect=wrong_positive):
                    fit_arm(arm, binding, wrong_run / name_for(arm), parts['fit'],
                            parts['calibration'], parts['validation'], final)
                shutil.copyfile(row_archive, wrong_run / row_archive.name)
                wrong_freeze = json.loads((run / 'freeze.json').read_text())
                wrong_freeze['arms'] = {name_for(arm): sha256(wrong_run / name_for(arm) / 'checkpoint.json')}
                wrong_anchor = write_json(wrong_run / 'freeze.json', wrong_freeze)
                shared = replay.positive.__module__ == producer.__name__
                injection = patch.object(replay, 'positive', side_effect=wrong_positive) if shared else nullcontext()
                with injection, patch.object(replay, 'ARMS', (arm,)):
                    with self.assertRaisesRegex(AssertionError, 'Not equal to tolerance'):
                        replay.replay(csv, wrong_run, wrong_anchor, full_cohort=True)
                # A shared scaler application error can keep fitted metadata
                # intact while shifting every predictor passed to the estimator.
                from sklearn.preprocessing import StandardScaler
                original_transform = StandardScaler.transform
                def shifted(scaler, values, *args, **kwargs):
                    return original_transform(scaler, values, *args, **kwargs) + 0.25
                shifted_run = root / 'faulty-scaling'
                shifted_run.mkdir()
                with patch.object(StandardScaler, 'transform', shifted):
                    fit_arm(arm, binding, shifted_run / name_for(arm), parts['fit'],
                            parts['calibration'], parts['validation'], final)
                    shutil.copyfile(row_archive, shifted_run / row_archive.name)
                    shifted_freeze = json.loads((run / 'freeze.json').read_text())
                    shifted_freeze['arms'] = {name_for(arm): sha256(shifted_run / name_for(arm) / 'checkpoint.json')}
                    shifted_anchor = write_json(shifted_run / 'freeze.json', shifted_freeze)
                    with patch.object(replay, 'ARMS', (arm,)):
                        with self.assertRaisesRegex(AssertionError, 'Not equal to tolerance'):
                            replay.replay(csv, shifted_run, shifted_anchor, full_cohort=True)
                # A new trusted digest authenticates bytes, not the truth of
                # the freeze's scientific support claims. No final labels needed.
                freeze = run / 'freeze.json'
                original = freeze.read_bytes()
                for field in ('development_label_support', 'support_minima_met',
                              'evaluation_labels_accessed_by_freeze', 'fitted_arms',
                              'previous_public_holdout_exposure', 'missing_exposure', 'numeric_exposure'):
                    with self.subTest(freeze_summary=field):
                        altered = json.loads(original)
                        if field == 'development_label_support':
                            altered[field]['validation']['fraud'] += 1
                        elif field == 'fitted_arms':
                            altered[field] -= 1
                        elif field == 'missing_exposure':
                            del altered['previous_public_holdout_exposure']
                        elif field == 'numeric_exposure':
                            altered['previous_public_holdout_exposure'] = 1
                        else:
                            altered[field] = not altered[field]
                        freeze.write_text(json.dumps(altered))
                        try:
                            with self.assertRaisesRegex(ValueError, 'Frozen development summary differs'):
                                replay.replay(csv, run, sha256(freeze), full_cohort=True,
                                              verify_development_policies=True)
                        finally:
                            freeze.write_bytes(original)
                # A shared metadata defect can authenticate a false partition
                # receipt without changing a single trained score.
                original_metadata = source.UlbCohort.metadata
                for field in ("eligible_row_id_sha256", "eligible_rows", "label_delay_seconds"):
                    with self.subTest(partition_metadata=field):
                        def corrupted_metadata(instance):
                            document = original_metadata(instance)
                            if field == "label_delay_seconds":
                                document[field] = 0
                            elif field == "eligible_rows":
                                document["partitions"]["fit"][field] += 1
                            else:
                                document["partitions"]["fit"][field] = "0" * 64
                            return document
                        altered = json.loads(original)
                        with patch.object(source.UlbCohort, "metadata", corrupted_metadata):
                            altered["cohort"] = cohort.metadata()
                            freeze.write_text(json.dumps(altered))
                            try:
                                with self.assertRaisesRegex(ValueError, "Frozen chronological metadata differs"):
                                    replay.replay(csv, run, sha256(freeze), full_cohort=True)
                                with self.assertRaisesRegex(ValueError, "Frozen chronological metadata differs"), \
                                        patch.object(source, "_read_labels", side_effect=AssertionError("Unexpected labels")), \
                                        patch.object(replay.joblib, "load", side_effect=AssertionError("Unexpected model load")):
                                    replay.replay(csv, run, sha256(freeze), full_cohort=True,
                                                  verify_development_policies=True)
                            finally:
                                freeze.write_bytes(original)
                # Numeric equality must not make a noncanonical frozen receipt
                # indistinguishable from the registered integer label delay.
                altered = json.loads(original)
                altered["cohort"]["label_delay_seconds"] = 3600.0
                freeze.write_text(json.dumps(altered))
                try:
                    with self.assertRaisesRegex(ValueError, "Frozen chronological metadata differs"):
                        replay.replay(csv, run, sha256(freeze), full_cohort=True)
                finally:
                    freeze.write_bytes(original)
                # Source digest and row identity convention are scientific
                # provenance, not arbitrary metadata supplied by the producer.
                for field, value in (("source_sha256", "0" * 64),
                                     ("row_id_convention", "One-based source row"),
                                     ("source_rows", float(n)),
                                     ("duplicate_rows_excluded", 2.0),
                                     ("source_already_sorted", 0)):
                    with self.subTest(source_metadata=field):
                        def corrupted_source_metadata(instance):
                            document = original_metadata(instance)
                            document[field] = value
                            return document
                        altered = json.loads(original)
                        with patch.object(source.UlbCohort, "metadata", corrupted_source_metadata):
                            altered["cohort"] = cohort.metadata()
                            freeze.write_text(json.dumps(altered))
                            try:
                                with self.assertRaisesRegex(ValueError, "Frozen source metadata differs"):
                                    replay.replay(csv, run, sha256(freeze), full_cohort=True)
                                with self.assertRaisesRegex(ValueError, "Frozen source metadata differs"), \
                                        patch.object(source, "_read_labels", side_effect=AssertionError("Unexpected labels")), \
                                        patch.object(replay.joblib, "load", side_effect=AssertionError("Unexpected model load")):
                                    replay.replay(csv, run, sha256(freeze), full_cohort=True,
                                                  verify_development_policies=True)
                            finally:
                                freeze.write_bytes(original)
                self.assertEqual(label_calls, [dev_ids] * 8)
                with csv.open('ab') as out:
                    out.write(b'\n')
                with self.assertRaisesRegex(ValueError, 'Source CSV SHA-256 differs'):
                    replay.replay(csv, run, anchor)
                self.assertEqual(label_calls, [dev_ids] * 8)
            print('Synthetic CSV qualification:', {'source': n, 'excluded_duplicates': 2,
                   'development': {k: len(v) for k,v in mature.items()}, 'final': len(assigned['final']),
                   'overlap': int(overlap.sum()), 'arms': len(ARMS), 'development_label_reads': len(label_calls)})


if __name__ == '__main__':
    unittest.main(verbosity=2)
