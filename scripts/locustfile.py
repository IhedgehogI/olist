"""Loopback load test against real, idempotent Olist purchase events."""

import json
import os
import random
from pathlib import Path

from locust import HttpUser, between, events, task

directory = Path(os.environ["DATA_DIR"])
rows = json.loads((directory / "events.json").read_text())
features = json.loads((directory / "features.json").read_text())


class Retail(HttpUser):
    wait_time = between(0.05, 0.3)

    @task(4)
    def offer(self):
        row = random.choice(rows)
        self.client.get("/offers/" + row["uid"], name="/offers/{uid}")

    @task
    def event(self):
        self.client.post("/events", json=random.choice(rows))

    @task(2)
    def score(self):
        self.client.post("/score", json=random.choice(features))


@events.quitting.add_listener
def save_totals(environment, **kwargs):
    """The periodic CSV writer can miss the last requests before shutdown."""
    stats = environment.stats.total
    summary = {
        "requests": stats.num_requests,
        "failures": stats.num_failures,
        "p50_ms": stats.get_response_time_percentile(0.50),
        "p95_ms": stats.get_response_time_percentile(0.95),
        "p99_ms": stats.get_response_time_percentile(0.99),
    }
    (directory / "summary.json").write_text(json.dumps(summary))
