import unittest

import numpy as np

from research_pipeline.issuer_replay import assess_issuer_replay


class IssuerReplayTests(unittest.TestCase):
    def test_reports_matched_coverage_and_preserves_frozen_tie_breaks(self):
        events = np.repeat([5, 3605, 7205, 10805], [400, 400, 400, 199]).astype(float)
        row_ids = np.arange(len(events))
        scores = np.full(len(events), 0.1)
        scores[[0, 1, 2, 400, 401, 402]] = 0.9
        events[2] = events[402] = 4.5
        events[402] += 3600
        outcomes = np.zeros(len(events), dtype=int)
        outcomes[[0, 400, 405, 800]] = 1
        outcomes[[2, 3, 402]] = -1
        admissions = np.zeros(len(events), dtype=bool)
        admissions[[2, 3, 400, 405, 406, 800, 1200]] = True
        order = np.full(len(events), -1)
        order[admissions] = [2, 1, 4, 1, 3, 1, 1]

        result = assess_issuer_replay(outcomes, events, row_ids, scores, admissions, issuer_order=order)
        observed = result["observed_equal_capacity"]
        capped = result["capacity_capped_issuer_replay"]
        self.assertEqual(observed["eligible_transactions"], 400)
        self.assertEqual(observed["frozen_policy"]["reviews"], 2)
        self.assertEqual(observed["issuer"]["reviews"], 2)
        self.assertEqual(observed["paired"]["shared_reviews"], 1)
        self.assertEqual(observed["paired"]["fraud_capture_difference_bounds"], [0, 1])
        self.assertEqual(observed["frozen_policy"]["precision_bounds"], [0.5, 1.0])
        self.assertIsNone(observed["frozen_policy"]["recall"])
        self.assertEqual(capped["frozen_policy"]["confirmed_fraud"], 1)
        self.assertEqual(capped["issuer"]["confirmed_fraud"], 1)
        self.assertEqual(capped["paired"]["shared_reviews"], 0)
        self.assertEqual(capped["paired"]["fraud_capture_difference_bounds"], [0, 1])
        self.assertEqual(result["coverage"]["issuer_underfilled"]["recorded_admissions"], 1)
        self.assertEqual(result["coverage"]["zero_frozen_slots"]["eligible_transactions"], 199)

        no_order = assess_issuer_replay(outcomes, events, row_ids, scores, admissions)
        self.assertEqual(no_order["coverage"]["issuer_order_missing"]["eligible_transactions"], 400)
        self.assertIsNone(no_order["capacity_capped_issuer_replay"]["paired"])

    def test_complete_cohort_recall_and_validates_missing_order_data(self):
        outcomes = [1, 1, 0, 0] + [0] * 396
        events = [0] * 400
        ids = np.arange(400)
        scores = [0.9, 0.3, 0.5, 0.2] + [0.1] * 396
        admitted = [False, True, False, True] + [False] * 396
        result = assess_issuer_replay(outcomes, events, ids, scores, admitted)["observed_equal_capacity"]
        self.assertEqual(result["frozen_policy"]["recall"], 0.5)
        self.assertEqual(result["issuer"]["recall"], 0.5)
        self.assertEqual(result["paired"]["fraud_capture_difference_bounds"], [0, 0])

        for rank, message in (([0, 1, -1, 2], "Only admitted"), ([-1, 1, -1, 1], "unique among")):
            with self.subTest(rank=rank), self.assertRaisesRegex(ValueError, message):
                assess_issuer_replay(outcomes, events, ids, scores, admitted, issuer_order=rank + [-1] * 396)
        with self.assertRaisesRegex(ValueError, "Issuer admissions"):
            assess_issuer_replay(outcomes, events, ids, scores, [int(x) for x in admitted])


if __name__ == "__main__":
    unittest.main()
