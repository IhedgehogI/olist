"""Run a disposable loopback API and Locust on real Olist examples."""

import json
import os
import socket
import subprocess
import sys
import time
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pandas as pd

from shop.common import GOLD, OUT, ROOT, write
from shop.contracts import FEATURES
from shop.stream import order_events


def prepare(directory: Path) -> dict:
    (directory / "registry").symlink_to((ROOT / "registry").resolve(), target_is_directory=True)
    features = pd.read_parquet(GOLD / "risk.parquet", columns=FEATURES).head(500)
    samples = features.to_dict(orient="records")
    write(directory / "features.json", samples)
    write(directory / "events.json", list(islice(order_events(), 500)))
    return samples[0]


def warm_up(server: subprocess.Popen, url: str, sample: dict) -> None:
    with httpx.Client(base_url=url, trust_env=False, timeout=60) as client:
        for _ in range(30):
            if server.poll() is not None:
                raise RuntimeError("Load-test API exited during startup")
            try:
                if client.get("/ready").is_success:
                    client.post("/score", json=sample).raise_for_status()
                    return
            except httpx.ConnectError:
                pass
            time.sleep(0.5)
    raise TimeoutError("Load-test API is not ready")


def run():
    with TemporaryDirectory() as directory, socket.socket() as listener:
        sample = prepare(Path(directory))
        environment = dict(os.environ, DATA_DIR=directory)
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        fd = listener.fileno()
        command = [
            sys.executable,
            "-m",
            "uvicorn",
            "shop.api:app",
            "--fd",
            str(fd),
            "--no-access-log",
        ]
        with subprocess.Popen(command, pass_fds=(fd,), env=environment) as server:
            try:
                warm_up(server, url, sample)
                subprocess.run(
                    [
                        ".venv-load/bin/locust",
                        "--host",
                        url,
                        "-f",
                        "scripts/locustfile.py",
                        "--headless",
                        "-u",
                        "12",
                        "-r",
                        "4",
                        "-t",
                        "20s",
                        "--csv",
                        str(OUT / "load"),
                        "--only-summary",
                    ],
                    env=environment,
                    check=True,
                )
            finally:
                server.terminate()
        totals = json.loads((Path(directory) / "summary.json").read_text())
        write(OUT / "load.json", totals)


if __name__ == "__main__":
    run()
