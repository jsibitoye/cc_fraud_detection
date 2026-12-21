"""Optional source outcome replay binds archive labels after frozen score checks."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from research_pipeline import handbook_data
from scripts.verify_handbook_predictions import verify
import test_handbook_customer_replay as customer


class SourceOutcomeTests(unittest.TestCase):
    def setUp(self):
        self.fixture = customer.CustomerReplayTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture.fixture
        self.source = self.fixture.source
        self.f = f
        with np.load(f.predictions) as archive:
            vectors = {name: archive[name] for name in archive.files}
        vectors['scenario'] = vectors['labels'].copy()
        np.savez(f.predictions, **vectors)

    def replay(self, *, source=True, outcomes=True):
        f = self.f
        f.report.write_text(json.dumps(dict(freeze_sha256=f.sha(f.freeze),
            private_prediction_sha256=f.sha(f.predictions), final_rows=4, final_fraud_labels=2,
            arms=f.arms)), encoding='utf-8')
        with patch.object(handbook_data, 'SOURCE_ROWS', 8):
            return verify(f.predictions, f.report, f.freeze, source=self.source if source else None,
                          verify_source_outcomes=outcomes)

    def test_opt_in_matches_both_vectors(self):
        self.assertEqual(self.replay()['verified_source_outcome_rows'], 4)
        self.assertTrue(self.replay()['source_scenarios_verified'])
        self.assertEqual(self.replay(outcomes=False)['verified_source_outcome_rows'], 0)
        with self.assertRaises(ValueError):
            self.replay(source=False)

    def test_wrong_frozen_archive_labels_and_scenarios(self):
        for column, values in [('TX_FRAUD', [1,0,1,0]), ('TX_FRAUD_SCENARIO', [0,2,0,2])]:
            with self.subTest(column=column):
                frame = pd.read_csv(self.source)
                original = frame.copy()
                frame.loc[4:7, column] = values
                if column == 'TX_FRAUD':
                    frame.loc[4:7, 'TX_FRAUD_SCENARIO'] = values
                frame.to_csv(self.source, index=False)
                frozen = json.loads(self.f.freeze.read_text())
                frozen['source_sha256'] = self.f.sha(self.source)
                self.f.freeze.write_text(json.dumps(frozen))
                self.assertEqual(self.replay(outcomes=False)['verified_customer_review_arms'], 4)
                with self.assertRaises(ValueError):
                    self.replay()
                original.to_csv(self.source, index=False)

    def test_same_verified_bytes_after_path_mutation(self):
        original = handbook_data.read_predictors
        def mutate(snapshot):
            frame = original(snapshot)
            self.source.write_bytes(b'changed after verified read')
            return frame
        with patch.object(handbook_data, 'read_predictors', side_effect=mutate):
            self.assertEqual(self.replay()['verified_source_outcome_rows'], 4)

    def test_no_outcomes_parsed_before_successful_replay(self):
        self.f.arms['model-a']['daily_capacity']['50']['tp'] = 0
        with patch.object(handbook_data, 'read_outcomes', side_effect=AssertionError('premature outcome access')):
            with self.assertRaises(ValueError):
                self.replay()
