"""Customer-day replay uses verified source identities, not transaction counts."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from research_pipeline import handbook_data
from scripts.verify_handbook_predictions import verify
import test_handbook_workload_replay as workload


class CustomerReplayTests(unittest.TestCase):
    def setUp(self):
        self.fixture = workload.WorkloadReplayTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.source = self.fixture.report.with_name('source.csv')
        rows = []
        for i, day in enumerate((0, 63, 91, 112, 140, 140, 141, 141)):
            second = day * 86400 + i
            rows.append(dict(TRANSACTION_ID=i, TX_DATETIME=str(pd.Timestamp('2018-04-01') + pd.Timedelta(seconds=second)),
                             CUSTOMER_ID=1 if i < 6 else 2, TERMINAL_ID=1, TX_AMOUNT=[.1,.9,.7,.2][i%4],
                             TX_TIME_SECONDS=second, TX_TIME_DAYS=day, TX_FRAUD=i%2, TX_FRAUD_SCENARIO=i%2))
        pd.DataFrame(rows).to_csv(self.source, index=False)
        with np.load(self.fixture.predictions) as archive:
            vectors = {name: archive[name] for name in archive.files}
        vectors['row_ids'] = np.arange(4, 8)
        np.savez(self.fixture.predictions, **vectors)
        frozen = json.loads(self.fixture.freeze.read_text())
        frozen['source_sha256'] = self.fixture.sha(self.source)
        self.fixture.freeze.write_text(json.dumps(frozen))
        self.customer = dict(eligible=2, positive_labels=2, alerts=2, tp=2, fp=0, fn=0, tn=0,
                             precision=1., recall=1., f1=1., fpr=None, fnr=0., alerts_per_1000=1000.,
                             selected_fraud_amount_simulation_units=None)
        for arm in self.fixture.arms.values():
            arm['daily_50_customer_reviews'] = dict(self.customer)

    def replay(self, *, source=True, arms=None):
        f = self.fixture
        f.report.write_text(json.dumps(dict(freeze_sha256=f.sha(f.freeze),
            private_prediction_sha256=f.sha(f.predictions), final_rows=4, final_fraud_labels=2,
            arms=f.arms if arms is None else arms)), encoding='utf-8')
        with patch.object(handbook_data, 'SOURCE_ROWS', 8):
            return verify(f.predictions, f.report, f.freeze, **({'source': self.source} if source else {}))

    def test_source_backed_and_unverified_coverage(self):
        self.assertEqual(self.replay()['verified_customer_review_arms'], 4)
        result = self.replay(source=False)
        self.assertEqual(result['verified_customer_review_arms'], 0)
        self.assertEqual(result['unverified_customer_review_arms'], 4)

    def test_corrupted_customer_metrics_rejected(self):
        for field, value in [('tp',1), ('eligible',2.0), ('alerts_per_1000',0), ('selected_fraud_amount_simulation_units',1)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                arms = deepcopy(self.fixture.arms)
                arms['model-a']['daily_50_customer_reviews'][field] = value
                self.replay(arms=arms)

    def test_incomplete_claims_and_changed_source_rejected(self):
        arms = deepcopy(self.fixture.arms)
        del arms['model-a']['daily_50_customer_reviews']
        with self.assertRaises(ValueError):
            self.replay(arms=arms)
        self.source.write_bytes(self.source.read_bytes() + b'\n')
        with self.assertRaises(ValueError):
            self.replay()

    def test_rehashed_prediction_identity_mismatch_rejected(self):
        with np.load(self.fixture.predictions) as archive:
            vectors = {name: archive[name] for name in archive.files}
        vectors['row_ids'] = np.arange(3, 7)
        np.savez(self.fixture.predictions, **vectors)
        with self.assertRaises(ValueError):
            self.replay()

    def test_frozen_customer_day_budget_and_ties(self):
        from scripts.verify_handbook_predictions import _customer_day_metrics
        from research_pipeline.handbook_metrics import customer_metrics
        rng = np.random.default_rng(1705)
        for _ in range(50):
            n = 600
            days = np.repeat([140,141,142], n//3)
            ids = np.arange(n)
            customers = rng.integers(0,100,n)
            scores = rng.integers(0,5,n)/4
            labels = rng.integers(0,2,n)
            self.assertEqual(_customer_day_metrics(labels, days, customers, ids, scores),
                             customer_metrics(labels,days,customers,ids,ids,scores))
