"""Check exact frozen model score members independently of aggregate counts."""
import hashlib
from io import BytesIO
import json
import unittest
from zipfile import ZipFile

import numpy as np
from scripts.verify_handbook_predictions import verify
import test_handbook_workload_replay as workload


class ScoreCommitmentTests(unittest.TestCase):
    def setUp(self):
        self.fixture = workload.WorkloadReplayTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        self.frozen = json.loads(f.freeze.read_text())
        # Follow the producer: hash standalone NPY before building the NPZ.
        with np.load(f.predictions, allow_pickle=False) as vectors:
            for name, arm in self.frozen['benchmarks'].items():
                stream = BytesIO()
                np.save(stream, vectors[name], allow_pickle=False)
                arm.update(scores=name + '.npy', scores_sha256=hashlib.sha256(stream.getvalue()).hexdigest())

    def replay(self, **kwargs):
        f = self.fixture
        f.freeze.write_text(json.dumps(self.frozen))
        f.report.write_text(json.dumps(dict(freeze_sha256=f.sha(f.freeze),
            private_prediction_sha256=f.sha(f.predictions), final_rows=4,
            final_fraud_labels=2, arms=f.arms)))
        return verify(f.predictions, f.report, f.freeze, **kwargs)

    def test_exact_members_and_strict_coverage(self):
        self.assertEqual(self.replay(require_score_commitments=True)['verified_frozen_score_arms'], 2)

    def test_changed_vector_with_same_counts(self):
        f = self.fixture
        with np.load(f.predictions, allow_pickle=False) as archive:
            vectors = {name: archive[name] for name in archive.files}
        vectors['model-a'] = np.array([.11,.91,.71,.21])
        np.savez_compressed(f.predictions, **vectors)
        with self.assertRaisesRegex(ValueError, 'Frozen score'):
            self.replay()

    def test_missing_digest_wrong_filename_and_malformed_digest(self):
        entry = self.frozen['benchmarks']['model-a']
        original = dict(entry)
        for field, value in [('scores_sha256', None), ('scores', 'model-b.npy'), ('scores_sha256', 'g'*64)]:
            with self.subTest(field=field,value=value), self.assertRaisesRegex(ValueError, 'Frozen score'):
                entry.clear(); entry.update(original)
                if value is None:
                    del entry[field]
                else:
                    entry[field] = value
                self.replay()

    def test_partial_arm_coverage_rejected(self):
        entry = self.frozen['benchmarks']['model-a']
        del entry['scores']; del entry['scores_sha256']
        with self.assertRaisesRegex(ValueError, 'Frozen score'):
            self.replay()

    def test_legacy_is_explicit_and_strict_rejects(self):
        for entry in self.frozen['benchmarks'].values():
            del entry['scores']; del entry['scores_sha256']
        result = self.replay()
        self.assertEqual(result['unverified_frozen_score_arms'], 2)
        with self.assertRaisesRegex(ValueError, 'Frozen score'):
            self.replay(require_score_commitments=True)
