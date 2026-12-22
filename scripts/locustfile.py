"""Loopback load test against real, idempotent Olist purchase events."""

import json
import random
from pathlib import Path

from locust import HttpUser, between, task

rows = json.loads(Path("data/load_sample.json").read_text())


features = json.loads(Path("data/load_features.json").read_text())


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
