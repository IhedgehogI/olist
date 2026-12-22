import os
import time
from urllib.parse import urlsplit

import httpx

from .stream import client


def init():
    creds = urlsplit(os.environ["PG_DSN"])
    config = {
        "connector.class": "io.debezium.connector.postgresql.PostgresConnector",
        "database.hostname": "postgres",
        "database.port": "5432",
        "database.user": creds.username,
        "database.password": creds.password,
        "database.dbname": creds.path[1:],
        "plugin.name": "pgoutput",
        "slot.name": "olist_events",
        "topic.prefix": "retail",
        "table.include.list": "public.events",
        "publication.autocreate.mode": "filtered",
    }
    for attempt in range(60):
        try:
            if os.getenv("S3_ENDPOINT"):
                bucket = client()
                if "olist" not in [b["Name"] for b in bucket.list_buckets()["Buckets"]]:
                    bucket.create_bucket(Bucket="olist")
            httpx.put(
                os.getenv("CONNECT_URL", "http://connect:8083") + "/connectors/events/config",
                json=config,
                timeout=15,
            ).raise_for_status()
            return
        except Exception:
            if attempt == 59:
                raise
            time.sleep(4)


if __name__ == "__main__":
    init()
