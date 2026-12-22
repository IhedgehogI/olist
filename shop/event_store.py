"""Atomic, append-only event writes with identical replay rules on both backends."""

import json
import os
import sqlite3
from collections.abc import Sequence
from contextlib import closing

from .common import ROOT
from .contracts import Event


class EventConflict(ValueError):
    """An immutable event_id was reused for different facts."""


def append(events: Sequence[Event]) -> int:
    """Return new rows only. A conflicting ID aborts the entire transaction."""
    rows = {}
    for event in events:
        row = event.payload()
        key = row["event_id"]
        if rows.setdefault(key, row) != row:
            raise EventConflict(key)

    if not rows:
        return 0
    dsn = os.getenv("PG_DSN")
    return _postgres(dsn, rows) if dsn else _sqlite(rows)


def _postgres(dsn: str, rows: dict[str, dict]) -> int:
    import psycopg
    from psycopg.types.json import Jsonb

    # Sorting avoids lock-order inversions between overlapping bulk inserts.
    with psycopg.connect(dsn) as connection:
        count = connection.execute(
            """
            INSERT INTO events(event_id, payload)
            SELECT (value->>'event_id')::uuid, value
            FROM jsonb_array_elements(%s) ORDER BY 1
            ON CONFLICT DO NOTHING
            """,
            (Jsonb(list(rows.values())),),
        ).rowcount
        if count != len(rows):
            # Separate statement observes concurrent inserts after waiting for their commit.
            existing = connection.execute(
                "SELECT event_id, payload FROM events WHERE event_id = ANY(%s::uuid[])",
                (list(rows),),
            )
            for event_id, payload in existing:
                _check_replay(rows[str(event_id)], payload)
    return count


def _sqlite(rows: dict[str, dict]) -> int:
    with closing(sqlite3.connect(ROOT / "events.sqlite")) as connection, connection:
        connection.execute("CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY, payload TEXT)")
        for key, row in rows.items():
            cursor = connection.execute(
                "INSERT INTO events VALUES (?, ?) ON CONFLICT(id) DO NOTHING",
                (key, json.dumps(row)),
            )
            if not cursor.rowcount:
                (previous,) = connection.execute(
                    "SELECT payload FROM events WHERE id=?", (key,)
                ).fetchone()
                _check_replay(row, json.loads(previous))
        return connection.total_changes


def _check_replay(row: dict, stored: dict) -> None:
    # Earlier bulk writes did not persist the derived arm. It is not a client fact.
    if stored | {"arm": row["arm"]} != row:
        raise EventConflict(row["event_id"])
