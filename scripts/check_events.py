"""Replay existing real Olist events against PostgreSQL without introducing new IDs."""

import os

import psycopg

from shop.contracts import Event
from shop.event_store import EventConflict, append


def main():
    with psycopg.connect(os.environ["PG_DSN"]) as db:
        events = [
            Event.model_validate({k: v for k, v in row.items() if k != "arm"})
            for (row,) in db.execute(
                "select payload from events where payload->>'version'='olist' order by event_id limit 20"
            )
        ]
    assert len(events) == 20
    assert append(events) == 0
    try:
        append([events[0].model_copy(update={"amount": events[0].amount + 1})])
    except EventConflict:
        assert append(events) == 0
    else:
        raise AssertionError("Conflicting replay was accepted")
    print("PostgreSQL replay and conflict checks passed")


if __name__ == "__main__":
    main()
