import json

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from shop.api import app
from shop.churn import snapshot
from shop.common import ASOF, GOLD, OUT, gpu
from shop.contracts import FEATURES
from shop.demand import design, metrics
from shop.experiment import curve
from shop.policy import allocate
from shop.registry import STORE, read_state


def test_point_in_time():
    a = pd.DataFrame(
        dict(
            uid=["a", "a", "b"],
            ts=[ASOF - pd.Timedelta(days=5), ASOF, ASOF - pd.Timedelta(days=1)],
            units=[1, 2, 3],
            amount=[10, 200, 30],
            state=["SP"] * 3,
        )
    )
    f = snapshot(a, ASOF)
    assert f.loc["a", "monetary"] == 10 and f.loc["a", "y"] == 0 and f.loc["b", "y"] == 1
    assert snapshot(a, ASOF, False)[FEATURES].equals(snapshot(a.drop(1), ASOF)[FEATURES])
    with pytest.raises(ValueError):
        snapshot(a, ASOF + pd.Timedelta(days=20))


def test_no_future_demand():
    q = np.ones((100, 2))
    p = q.copy()
    dates = pd.date_range("2018-01-01", periods=100)
    x = design(q, p, dates, 60)
    q[60:] = 400
    p[60:] = 700
    assert np.array_equal(x, design(q, p, dates, 60))
    assert sum(metrics(q, q).values()) == 0


def test_uplift():
    c = curve(np.array([1, 0, 1, 0]), np.array([1, 0, 1, 0]), np.array([4, 3, 2, 1]))
    assert c.iloc[-1].uplift == 1 and c.iloc[-1].qini == 2


def test_allocation(monkeypatch):
    monkeypatch.setattr("shop.policy.group", lambda uid: int(uid != "c"))
    d = pd.DataFrame(
        dict(
            uid=["a", "b", "c"],
            products=[["x"]] * 3,
            risk=[0.9] * 3,
            cate=[0.15] * 3,
            cost_brl=[0.50] * 3,
            net=[3.0, 4.0, 6.0],
            selected=[True] * 3,
        )
    )
    result = allocate(d, pd.DataFrame(dict(product_id=["x"], stock=[2], available=[1])), budget=1)
    assert (
        result["b"]["communicate"]
        and not result["a"]["communicate"]
        and not result["c"]["communicate"]
    )


@pytest.mark.gpu
def test_device():
    import faiss

    assert gpu().type == "cuda" and faiss.get_num_gpus() > 0
    assert (torch.ones(1, device=gpu()) + 1).item() == 2


@pytest.mark.e2e
def test_end_to_end():
    state = read_state()
    version = state["champion"]
    offers = json.loads((STORE / version / "bundle.json").read_text())["offers"]
    assert len(offers) == 18508 and not any(row["communicate"] for row in offers.values())
    uid = next(iter(offers))
    result = TestClient(app).get("/offers/" + uid).json()
    assert result["version"] == version and result["products"]
    assert result["cate"] is None and result["stock_verified"] is False
    assert result["arm"] is None
    daily = pd.read_parquet(GOLD / "events_daily.parquet")
    assert round(daily[daily.version == "olist"].amount.sum(), 2) == 13221498.11
    assert json.loads((OUT / "churn.json").read_text())["device"]


@pytest.mark.e2e
def test_hillstrom():
    data = pd.read_parquet(GOLD / "campaign.parquet")
    assert len(data) == 64000
    means = data.groupby("segment").conversion.mean()
    stats = json.loads((OUT / "uplift.json").read_text())["stats"]
    assert stats["ate"] == pytest.approx(means["Mens E-Mail"] - means["No E-Mail"])
    assert 0 < stats["mde"] < 0.01
    assert stats["ate_ci"][0] < stats["ate"] < stats["ate_ci"][1]
    assert "uid" not in data and "row_id" in data
    assert data.row_id.is_unique


@pytest.mark.e2e
@pytest.mark.gpu
def test_online_batch_parity():
    from shop.contracts import FEATURES
    from shop.online import score

    state = read_state()
    risk = pd.read_parquet(GOLD / "risk.parquet")
    chosen = risk.sample(100, random_state=21)
    v = state["champion"]
    saved = json.loads((STORE / v / "bundle.json").read_text())["offers"]
    if set(chosen.uid).issubset(saved):
        expected = [saved[uid]["risk"] for uid in chosen.uid]
        assert np.allclose(score(v, chosen), expected, atol=1e-5)
        response = TestClient(app).post("/score", json=chosen[FEATURES].iloc[0].to_dict())
        assert response.status_code == 200
        assert abs(response.json()["risk"] - expected[0]) < 1e-5
    else:
        pytest.fail("No overlap with the active model cohort")


def test_rollback(tmp_path, monkeypatch):
    from shop import registry
    from shop.common import write

    monkeypatch.setattr(registry, "STORE", tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(ValueError, match="no previous"):
        registry.rollback()
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr(registry, "ROOT", source)
    for filename in ("scorer.pt", "catboost.cbm"):
        (source / filename).write_bytes(b"contents")
    versions = []
    for name in ("A", "B"):
        bundle = {"name": name, "model_digest": registry.digest(registry.ROOT)}
        version = registry.snapshot_id(bundle)
        registry.save_snapshot(version, bundle)
        versions.append(version)
    first, second = versions
    initial = {"previous": first, "champion": second}
    write(tmp_path / "state.json", initial)
    registry.rollback()
    assert registry.read_state() == dict(previous=second, champion=first)
    registry.rollback()
    assert registry.read_state() == initial
    (tmp_path / first / "scorer.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Invalid model digest"):
        registry.rollback()
    assert registry.read_state() == initial


@pytest.mark.e2e
def test_block_drifted_challenger(tmp_path, monkeypatch):
    from shop import registry
    from shop.common import write

    monkeypatch.setattr(registry, "STORE", tmp_path / "versions")
    monkeypatch.setattr(registry, "OUT", tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    report = json.loads((OUT / "churn.json").read_text())
    write(tmp_path / "churn.json", report)
    write(tmp_path / "drift.json", dict(asof=report["cutoff"], flag=True))
    registry.register()
    state = registry.read_state()
    assert "champion" not in state and state["challenger"]


def test_missing_and_stale_drift_reports_block_release(monkeypatch, tmp_path):
    from shop import registry
    from shop.common import write

    monkeypatch.setattr(registry, "OUT", tmp_path)
    assert registry.promotion_blockers({}, None, "today") == ["Missing drift report"]
    write(tmp_path / "drift.json", dict(asof="yesterday", flag=False))
    assert registry.promotion_blockers({}, None, "today") == ["Stale drift report"]
    write(tmp_path / "drift.json", dict(asof="today", flag=False))
    current = dict(brier=0.02, roc_auc=0.8)
    assert not registry.promotion_blockers(current, current, "today")
    worse = dict(brier=0.03, roc_auc=0.7)
    assert len(registry.promotion_blockers(worse, current, "today")) == 2


def test_exact_budget_and_invalid_costs(monkeypatch):
    from shop.policy import money

    monkeypatch.setattr("shop.policy.group", lambda _: 1)
    customers = pd.DataFrame(
        dict(
            uid=["a", "b", "c"],
            products=[["x"]] * 3,
            risk=[0.5] * 3,
            cate=[0.02] * 3,
            cost_brl=[0.1, 0.2, 0.01],
            net=[0.3, 0.2, 0.1],
        )
    )
    stock = pd.DataFrame(dict(product_id=["x"], available=[5], stock=[6]))
    offers = allocate(customers, stock, 0.30)
    assert [key for key, row in offers.items() if row["communicate"]] == ["a", "b"]
    for value in [-1, 0.009, float("inf"), float("nan")]:
        with pytest.raises(ValueError, match="nonnegative"):
            money(value)


def test_cumulative_wape_distinguishes_volume_from_timing():
    from shop.demand import HISTORY, VALIDATION_WINDOWS, WINDOW, backtest

    units = np.zeros((HISTORY, 1))
    guesses = {}
    for day in VALIDATION_WINDOWS:
        units[day] = 1
        shifted = np.zeros((WINDOW, 1))
        shifted[1] = 1
        guesses[day] = {"example": shifted}
    daily = backtest(units, guesses, cumulative=False)
    totals = backtest(units, guesses, cumulative=True)
    assert daily[7]["example"][0]["wape"] == 2
    assert totals[7]["example"][0]["wape"] == 0
