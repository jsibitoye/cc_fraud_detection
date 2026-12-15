"""Real PostgreSQL regressions using synthetic records in an owned test schema.

Set REVIEWER_TEST_DATABASE_URL to a disposable PostgreSQL database to execute.
No source dataset, trained model, or application database is required.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import psycopg
from psycopg import sql

from reviewer_app.dataset import DATASET_ID
from reviewer_app.storage import DataUnavailable, ReviewStore


class SchemaStore(ReviewStore):
    def __init__(self, database_url, schema):
        super().__init__(database_url)
        self.schema = schema

    def _connect(self):
        connection = super()._connect()
        connection.isolation_level = psycopg.IsolationLevel.READ_COMMITTED
        connection.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(self.schema)))
        return connection


class AfterReviewRead:
    """Commit a competing review after the first real query has its result.

    Both queries and writes use PostgreSQL. This hook only fixes their order so
    a two-statement export cannot accidentally pass due to favorable timing.
    """

    def __init__(self, connection, after_read):
        self.connection = connection
        self.after_read = after_read
        self.called = False

    def __enter__(self):
        self.connection.__enter__()
        return self

    def __exit__(self, *args):
        return self.connection.__exit__(*args)

    def execute(self, query, parameters=None):
        cursor = self.connection.execute(query, parameters)
        query_text = query if isinstance(query, str) else query.as_string(self.connection)
        if not self.called and re.search(r"\bFROM\s+reviews\b", query_text, flags=re.IGNORECASE):
            self.called = True
            self.after_read()
        return cursor


class ExportStorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.database_url = os.environ.get("REVIEWER_TEST_DATABASE_URL")
        if not cls.database_url:
            raise unittest.SkipTest("Set REVIEWER_TEST_DATABASE_URL to execute the PostgreSQL regressions")

    def setUp(self):
        self.schema = "reviewer_export_test_" + uuid4().hex
        with psycopg.connect(self.database_url) as connection:
            connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        self.addCleanup(self.drop_schema)
        self.store = SchemaStore(self.database_url, self.schema)
        self.writer = SchemaStore(self.database_url, self.schema)
        self.store.initialize()
        self.evidence = {
            "test_fixture": "synthetic storage records, not benchmark measurements",
            "performance": {"cohort": {"eligible_rows": 3}},
            "provenance": {"source_sha256": "0" * 64},
        }
        rows = [
            (DATASET_ID, row_id, float(rank), 1.0, 0.9, 0, 0, rank,
             3, 0.9, True, True, f"{row_id:064x}", [0.0] * 29)
            for rank, row_id in enumerate((11, 22, 33), start=1)
        ]
        self.store.install(SimpleNamespace(metadata=self.evidence, rows=rows), "operator")

    def drop_schema(self):
        with psycopg.connect(self.database_url) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))

    def assert_export_integrity(self, exported):
        self.assertEqual(set(exported), {"assessment", "content_sha256"})
        assessment = exported["assessment"]
        self.assertEqual(set(assessment), {"schema", "research_evidence", "human_review_summary"})
        self.assertEqual(assessment["schema"], "reviewer-aggregate-export-v1")
        self.assertEqual(assessment["research_evidence"], self.evidence)
        canonical = json.dumps(assessment, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.assertEqual(exported["content_sha256"], hashlib.sha256(canonical.encode()).hexdigest())
        with self.store._connect() as connection:
            audit = connection.execute("""SELECT metadata FROM audit_events
                WHERE dataset_id=%s AND action='export' ORDER BY id DESC LIMIT 1""", (DATASET_ID,)).fetchone()
        self.assertEqual(audit["metadata"], {"content_sha256": exported["content_sha256"]})

    def test_empty_review_export_has_stable_shape_and_digest(self):
        exported = self.store.export("operator")
        self.assertEqual(exported["assessment"]["human_review_summary"],
                         {"current_dispositions": [], "decision_events": 0})
        self.assert_export_integrity(exported)

    def test_current_dispositions_and_all_revisions_are_counted(self):
        self.store.review("reviewer", 11, 0, "dismiss", "low_signal")
        self.store.review("reviewer", 11, 1, "escalate", "recheck_required")
        self.store.review("reviewer", 22, 0, "dismiss", "low_signal")
        self.store.review("reviewer", 33, 0, "inconclusive", "insufficient_context")
        exported = self.store.export("operator")
        self.assertEqual(exported["assessment"]["human_review_summary"], {
            "current_dispositions": [
                {"verdict": "dismiss", "cases": 1},
                {"verdict": "escalate", "cases": 1},
                {"verdict": "inconclusive", "cases": 1},
            ],
            "decision_events": 4,
        })
        self.assert_export_integrity(exported)

    def test_concurrent_review_cannot_mix_export_snapshots(self):
        self.store.review("reviewer", 11, 0, "dismiss", "low_signal")
        connect = self.store._connect
        reads = []
        with ThreadPoolExecutor(max_workers=1) as executor:
            def commit_review():
                pending = executor.submit(self.writer.review, "reviewer", 11, 1,
                                          "escalate", "recheck_required")
                self.assertEqual(pending.result(timeout=10), 2)

            def export_connection():
                hooked = AfterReviewRead(connect(), commit_review)
                reads.append(hooked)
                return hooked

            with patch.object(self.store, "_connect", side_effect=export_connection):
                exported = self.store.export("operator")

        self.assertEqual(len(reads), 1)
        self.assertTrue(reads[0].called, "The concurrent commit must run after the review query")
        self.assertEqual(exported["assessment"]["human_review_summary"], {
            "current_dispositions": [{"verdict": "dismiss", "cases": 1}],
            "decision_events": 1,
        }, "An export must describe one committed review snapshot")
        self.assert_export_integrity(exported)
        # A new export sees the committed revision, while the first remains coherent.
        self.assertEqual(self.store.export("operator")["assessment"]["human_review_summary"], {
            "current_dispositions": [{"verdict": "escalate", "cases": 1}],
            "decision_events": 2,
        })

    def test_unrelated_dataset_reviews_do_not_enter_export(self):
        other = "unrelated-synthetic-release"
        with self.store._connect() as connection:
            connection.execute("INSERT INTO authorized_datasets(id, imported_at) VALUES (%s, now())", (other,))
            connection.execute("""INSERT INTO transactions
                SELECT %s, row_id, elapsed, amount, score, observed_label, review_window, window_rank,
                       capacity, cutoff, selected, meets_threshold, input_sha256, features
                FROM transactions WHERE dataset_id=%s AND row_id=11""", (other, DATASET_ID))
            connection.execute("""INSERT INTO reviews(dataset_id,row_id,revision,reviewer,verdict,reason)
                VALUES (%s,11,1,'reviewer','escalate','model_signal')""", (other,))
        self.assertEqual(self.store.export("operator")["assessment"]["human_review_summary"],
                         {"current_dispositions": [], "decision_events": 0})

    def test_revocation_prevents_export_and_export_audit(self):
        self.store.revoke("operator")
        with self.assertRaises(DataUnavailable):
            self.store.export("operator")
        with self.store._connect() as connection:
            count = connection.execute("SELECT count(*) AS n FROM audit_events WHERE action='export'").fetchone()["n"]
        self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()
