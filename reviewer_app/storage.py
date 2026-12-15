"""Durable, scoped review state for the local PostgreSQL workbench."""

import hashlib
import json

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .dataset import DATASET_ID


SCHEMA = """
CREATE TABLE IF NOT EXISTS authorized_datasets (
    id text PRIMARY KEY,
    revoked_at timestamptz,
    imported_at timestamptz,
    evidence jsonb
);
CREATE TABLE IF NOT EXISTS transactions (
    dataset_id text NOT NULL REFERENCES authorized_datasets(id),
    row_id bigint NOT NULL CHECK (row_id >= 0),
    elapsed double precision NOT NULL CHECK (elapsed >= 0),
    amount double precision NOT NULL CHECK (amount >= 0),
    score double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
    observed_label smallint NOT NULL CHECK (observed_label IN (0, 1)),
    review_window integer NOT NULL,
    window_rank integer NOT NULL CHECK (window_rank > 0),
    capacity integer NOT NULL CHECK (capacity >= 0),
    cutoff double precision,
    selected boolean NOT NULL CHECK (selected = (window_rank <= capacity)),
    meets_threshold boolean NOT NULL,
    input_sha256 text NOT NULL CHECK (input_sha256 ~ '^[0-9a-f]{64}$'),
    features double precision[],
    CHECK ((selected AND cardinality(features) = 29) OR (NOT selected AND features IS NULL)),
    PRIMARY KEY (dataset_id, row_id),
    UNIQUE (dataset_id, review_window, window_rank)
);
CREATE INDEX IF NOT EXISTS selected_queue ON transactions (dataset_id, review_window, window_rank) WHERE selected;
CREATE TABLE IF NOT EXISTS reviews (
    dataset_id text NOT NULL,
    row_id bigint NOT NULL,
    revision integer NOT NULL CHECK (revision > 0),
    reviewer text NOT NULL,
    verdict text NOT NULL CHECK (verdict IN ('escalate', 'dismiss', 'inconclusive')),
    reason text NOT NULL CHECK (reason IN ('model_signal', 'insufficient_context', 'low_signal', 'recheck_required')),
    recorded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (dataset_id, row_id, revision),
    FOREIGN KEY (dataset_id, row_id) REFERENCES transactions (dataset_id, row_id)
);
CREATE TABLE IF NOT EXISTS audit_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dataset_id text NOT NULL REFERENCES authorized_datasets(id),
    actor text NOT NULL,
    action text NOT NULL CHECK (action IN ('import', 'review', 'export', 'revoke')),
    metadata jsonb NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now()
);
"""

CASE_COLUMNS = """t.row_id, t.elapsed, t.amount, t.score, t.review_window, t.window_rank,
                   t.capacity, t.cutoff, t.meets_threshold, t.input_sha256"""
LATEST_REVIEW = """LEFT JOIN LATERAL (
    SELECT revision, verdict FROM reviews r
    WHERE r.dataset_id = t.dataset_id AND r.row_id = t.row_id ORDER BY revision DESC LIMIT 1
) latest ON true"""


class DataUnavailable(ValueError):
    """Dataset or case is unavailable under the current authorization."""


class Conflict(ValueError):
    """Attempted to overwrite a newer decision or reimport a release."""


class ReviewStore:
    def __init__(self, database_url):
        self._database_url = database_url

    def _connect(self):
        return psycopg.connect(self._database_url, row_factory=dict_row, connect_timeout=4,
                               options="-c statement_timeout=20000 -c lock_timeout=6000")

    def initialize(self):
        with self._connect() as connection:
            connection.execute(SCHEMA)
            connection.execute("INSERT INTO authorized_datasets(id) VALUES (%s) ON CONFLICT DO NOTHING", (DATASET_ID,))

    def _audit(self, connection, actor, action, metadata):
        connection.execute("INSERT INTO audit_events(dataset_id, actor, action, metadata) VALUES (%s, %s, %s, %s)",
                           (DATASET_ID, actor, action, Jsonb(metadata)))

    def _scope(self, connection, *, write=False, require_import=True):
        lock = "FOR UPDATE" if write else "FOR SHARE"
        current = connection.execute(f"SELECT * FROM authorized_datasets WHERE id = %s {lock}", (DATASET_ID,)).fetchone()
        if current is None or current["revoked_at"] is not None:
            raise DataUnavailable("The research dataset authorization is unavailable")
        if require_import and current["imported_at"] is None:
            raise DataUnavailable("Import the authorized release to use this view")
        return current

    def status(self):
        with self._connect() as connection:
            row = connection.execute("SELECT revoked_at, imported_at FROM authorized_datasets WHERE id = %s", (DATASET_ID,)).fetchone()
            return {"status": "revoked" if row["revoked_at"] else "ready" if row["imported_at"] else "authorized",
                    "imported_at": row["imported_at"], "revoked_at": row["revoked_at"]}

    def install(self, scored, actor):
        with self._connect() as connection:
            scope = self._scope(connection, write=True, require_import=False)
            if scope["imported_at"] is not None:
                raise Conflict("The authorized release has already been imported")
            with connection.cursor().copy("""COPY transactions(
                dataset_id,row_id,elapsed,amount,score,observed_label,review_window,window_rank,
                capacity,cutoff,selected,meets_threshold,input_sha256,features) FROM STDIN""") as sender:
                for row in scored.rows:
                    sender.write_row(row)
            connection.execute("UPDATE authorized_datasets SET imported_at=now(), evidence=%s WHERE id=%s",
                               (Jsonb(scored.metadata), DATASET_ID))
            self._audit(connection, actor, "import", {
                "rows": scored.metadata["performance"]["cohort"]["eligible_rows"],
                "source_sha256": scored.metadata["provenance"]["source_sha256"],
            })

    def revoke(self, actor):
        with self._connect() as connection:
            self._scope(connection, write=True, require_import=False)
            connection.execute("UPDATE authorized_datasets SET revoked_at=now() WHERE id=%s", (DATASET_ID,))
            self._audit(connection, actor, "revoke", {})

    def evidence(self):
        with self._connect() as connection:
            return self._scope(connection)["evidence"]

    def queue(self, state, window, limit, offset):
        with self._connect() as connection:
            self._scope(connection)
            filters = {"all": "", "pending": "AND latest.revision IS NULL", "completed": "AND latest.revision IS NOT NULL"}
            where = f"WHERE t.dataset_id = %s AND t.selected {filters[state]} AND (%s::int IS NULL OR t.review_window = %s)"
            rows = connection.execute(f"""SELECT {CASE_COLUMNS}, coalesce(latest.revision, 0) AS revision, latest.verdict,
                    count(*) OVER() AS matched_rows FROM transactions t {LATEST_REVIEW} {where}
                    ORDER BY t.review_window, t.window_rank LIMIT %s OFFSET %s""",
                                      (DATASET_ID, window, window, limit, offset)).fetchall()
            windows = connection.execute("""SELECT review_window, max(capacity) AS capacity, count(*) AS selected
                FROM transactions WHERE dataset_id = %s AND selected GROUP BY review_window ORDER BY review_window""",
                                         (DATASET_ID,)).fetchall()
            count = rows[0]["matched_rows"] if rows else 0
            return {"cases": rows, "windows": windows, "matched": count}

    def case(self, row_id):
        with self._connect() as connection:
            self._scope(connection)
            case = connection.execute(f"""SELECT {CASE_COLUMNS}, t.features, t.observed_label FROM transactions t
                                  WHERE t.dataset_id = %s AND t.row_id = %s AND t.selected""",
                                      (DATASET_ID, row_id)).fetchone()
            if case is None:
                raise DataUnavailable("This transaction is outside the authorized review queue")
            history = connection.execute("""SELECT revision, reviewer, verdict, reason, recorded_at FROM reviews
                                   WHERE dataset_id = %s AND row_id = %s ORDER BY revision""",
                                         (DATASET_ID, row_id)).fetchall()
            if not history:
                case["observed_label"] = None
            return case, history

    def review(self, actor, row_id, revision, verdict, reason):
        with self._connect() as connection:
            self._scope(connection)
            record = connection.execute("""SELECT row_id FROM transactions WHERE dataset_id=%s AND row_id=%s
                                            AND selected FOR UPDATE""", (DATASET_ID, row_id)).fetchone()
            if record is None:
                raise DataUnavailable("This transaction is outside the authorized review queue")
            current = connection.execute("SELECT coalesce(max(revision), 0) AS v FROM reviews WHERE dataset_id=%s AND row_id=%s",
                                         (DATASET_ID, row_id)).fetchone()["v"]
            if revision != current:
                raise Conflict("Another reviewer saved a decision. Reload the case before adding a new decision.")
            connection.execute("""INSERT INTO reviews(dataset_id,row_id,revision,reviewer,verdict,reason)
                                   VALUES (%s,%s,%s,%s,%s,%s)""", (DATASET_ID, row_id, current + 1, actor, verdict, reason))
            self._audit(connection, actor, "review", {"row_id": row_id, "revision": current + 1, "verdict": verdict})
            return current + 1

    def history(self):
        with self._connect() as connection:
            self._scope(connection)
            return connection.execute("""SELECT row_id, revision, reviewer, verdict, reason, recorded_at
                FROM reviews WHERE dataset_id=%s ORDER BY recorded_at DESC, row_id, revision DESC LIMIT 100""",
                                      (DATASET_ID,)).fetchall()

    def export(self, actor):
        with self._connect() as connection:
            evidence = self._scope(connection)["evidence"]
            # READ COMMITTED can observe a new review between two SELECTs.
            # Compute both aggregates in one statement so the exported counts
            # describe one snapshot, while the scope lock still protects access.
            summary = connection.execute("""WITH visible_reviews AS (
                    SELECT row_id, revision, verdict FROM reviews WHERE dataset_id=%s
                ), latest AS (
                    SELECT DISTINCT ON (row_id) row_id, verdict FROM visible_reviews
                    ORDER BY row_id, revision DESC
                ), counts AS (
                    SELECT verdict, count(*) AS cases FROM latest GROUP BY verdict
                )
                SELECT coalesce((SELECT jsonb_agg(to_jsonb(counts) ORDER BY verdict) FROM counts),
                                '[]'::jsonb) AS current_dispositions,
                       (SELECT count(*) FROM visible_reviews) AS decision_events""", (DATASET_ID,)).fetchone()
            out = {"schema": "reviewer-aggregate-export-v1", "research_evidence": evidence,
                   "human_review_summary": summary}
            digest = hashlib.sha256(json.dumps(out, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            self._audit(connection, actor, "export", {"content_sha256": digest})
            return {"content_sha256": digest, "assessment": out}

    def audit(self):
        with self._connect() as connection:
            return connection.execute("""SELECT action, actor, recorded_at FROM audit_events WHERE dataset_id=%s
                                          ORDER BY id DESC LIMIT 100""", (DATASET_ID,)).fetchall()
