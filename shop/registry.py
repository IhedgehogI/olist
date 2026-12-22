"""Versioned snapshots and release gates. The only mutable pointer is state.json."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .common import GOLD, OUT, ROOT, write
from .policy import allocate

STORE = ROOT / "registry"
MODEL_FILES = ("bundle.json", "scorer.pt", "catboost.cbm")


def promotion_blockers(metrics: dict, previous: dict | None, cutoff: str) -> list[str]:
    reasons = []
    if previous:
        if metrics["brier"] > previous["brier"] + 0.001:
            reasons.append("Brier regression")
        if metrics["roc_auc"] < previous["roc_auc"] - 0.01:
            reasons.append("ROC-AUC regression")
    path = OUT / "drift.json"
    if not path.exists():
        reasons.append("Missing drift report")
    else:
        drift = json.loads(path.read_text())
        if drift.get("asof") != cutoff:
            reasons.append("Stale drift report")
        elif drift.get("flag") is not False:
            reasons.append("Drift detected")
    return reasons


def save_snapshot(version: str, bundle: dict) -> None:
    """Publish a complete directory before any reader can observe the new pointer."""
    dest = STORE / version
    STORE.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        validate_snapshot(version)
        return
    with TemporaryDirectory(dir=STORE) as work:
        stage = Path(work)
        write(stage / "bundle.json", bundle)
        for name in ("scorer.pt", "catboost.cbm"):
            shutil.copyfile(ROOT / name, stage / name)
        if digest(stage) != bundle["model_digest"]:
            raise ValueError("Scorer changed during release")
        stage.rename(dest)


def digest(directory: Path) -> str:
    return hashlib.sha256(
        (directory / "scorer.pt").read_bytes() + (directory / "catboost.cbm").read_bytes()
    ).hexdigest()


def validate_snapshot(version: str) -> None:
    """Validate the decision payload and both binaries before restoring a version."""
    path = STORE / version
    if not all((path / name).is_file() for name in MODEL_FILES):
        raise ValueError("Incomplete snapshot")
    snapshot = json.loads((path / "bundle.json").read_text())
    if digest(path) != snapshot["model_digest"]:
        raise ValueError("Invalid model digest")
    if snapshot_id(snapshot) != version:
        raise ValueError("Invalid decision payload")


def snapshot_id(bundle: dict) -> str:
    return hashlib.sha256(json.dumps(bundle, sort_keys=True, allow_nan=False).encode()).hexdigest()[
        :16
    ]


def register() -> None:
    report = json.loads((OUT / "churn.json").read_text())
    metrics = report["metrics"][report["winner"]]
    if not (metrics["roc_auc"] >= 0.5 and metrics["brier"] < 0.04):
        raise ValueError("quality gate failed")
    audience = pd.read_parquet(GOLD / "offers.parquet")
    inventory = pd.read_parquet(GOLD / "inventory.parquet")
    if audience.uid.duplicated().any() or not audience.risk.between(0, 1).all():
        raise ValueError("invalid scores")
    offers = allocate(audience, inventory, float(os.getenv("BUDGET_BRL", "0")))
    popular = json.loads((GOLD / "popular.json").read_text())
    bundle = dict(offers=offers, popular=popular, metrics=metrics, asof=report["cutoff"])
    bundle["model_digest"] = digest(ROOT)
    version = snapshot_id(bundle)
    state = read_state()
    current = state.get("champion")
    if current == version:
        return
    save_snapshot(version, bundle)
    previous = (
        json.loads((STORE / current / "bundle.json").read_text())["metrics"] if current else None
    )
    blockers = promotion_blockers(metrics, previous, report["cutoff"])
    state.update(challenger=version)
    if not blockers:
        state.update(previous=current, champion=version)
    if os.getenv("MLFLOW_TRACKING_URI"):
        from . import tracking

        versions = state.setdefault("mlflow", {})
        if version not in versions:
            versions[version] = tracking.register_candidate(STORE / version, report, OUT)
        if not blockers:
            tracking.set_champion(versions[version])
    write(STORE / "state.json", state)
    write(
        OUT / "business.json",
        {
            "source": "Olist",
            "stock_verified": bool(inventory.stock.notna().any()),
            "local_experiment": bool(audience.cate.notna().any()),
            "version": version,
            "sent": sum(r["communicate"] for r in offers.values()),
            "expected_net_brl": sum(r["net_brl"] or 0 for r in offers.values())
            if audience.cate.notna().any()
            else None,
            "promoted": not blockers,
            "blockers": blockers,
            "active_version": state.get("champion"),
        },
    )


def read_state() -> dict:
    path = STORE / "state.json"
    return json.loads(path.read_text()) if path.exists() else {}


def rollback() -> None:
    state = read_state()
    if not state.get("previous"):
        raise ValueError("no previous champion")
    target = state["previous"]
    validate_snapshot(target)
    if state.get("mlflow"):
        if not os.getenv("MLFLOW_TRACKING_URI"):
            raise ValueError("Set MLFLOW_TRACKING_URI to switch the registered champion")
        from . import tracking

        tracking.set_champion(state["mlflow"][target])
    state["champion"], state["previous"] = target, state["champion"]
    write(STORE / "state.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["register", "rollback"], nargs="?", default="register")
    if parser.parse_args().command == "rollback":
        rollback()
    else:
        register()
