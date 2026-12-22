import csv
import uuid
from decimal import Decimal

import pandas as pd
import pytest

from shop import stream
from shop.common import GOLD, ROOT, group
from shop.lake import check, partition


def test_contract():
    df = pd.DataFrame(dict(x=[1, 1], v=[0, None]))
    with pytest.raises(ValueError):
        check(df, ["x"], ["x"])
    with pytest.raises(ValueError):
        check(df, ["v"], ["v"])


def test_partitions(tmp_path):
    d = pd.DataFrame(dict(ts=pd.to_datetime(["2020-01-05", "2020-02-03"]), x=[1, 2]))
    partition(d, tmp_path, "ts")
    p = tmp_path / "month=2020-02" / "data.parquet"
    m = p.stat().st_mtime_ns
    partition(d, tmp_path, "ts")
    assert p.stat().st_mtime_ns == m
    d.loc[0, "x"] = 100
    partition(d, tmp_path, "ts")
    assert pd.read_parquet(tmp_path).x.sum() == 102


def test_late_duplicate(tmp_path, monkeypatch):
    monkeypatch.setattr(stream, "ROOT", tmp_path)
    monkeypatch.delenv("S3_ENDPOINT", raising=False)
    event = dict(
        uid="u", kind="view", event_id=str(uuid.uuid4()), event_time="2018-02-01T01:00:00+02:00"
    )
    stream.bronze([event, event], "a")
    df = pd.read_parquet(tmp_path / "bronze/events")
    assert len(df) == 1 and str(df.day.iloc[0]) == "2018-01-31"
    assert df.arm.iloc[0] == group("u")


@pytest.mark.e2e
def test_source_reconciliation():
    # Independent of SQL aggregation, using decimal money.
    with (ROOT / "raw/olist_orders_dataset.csv").open() as f:
        orders = {r["order_id"] for r in csv.DictReader(f) if r["order_status"] == "delivered"}
    with (ROOT / "raw/olist_order_items_dataset.csv").open() as f:
        gmv = sum(Decimal(r["price"]) for r in csv.DictReader(f) if r["order_id"] in orders)
    daily = pd.read_parquet(GOLD / "daily.parquet")
    assert gmv == Decimal("13221498.11") == Decimal(str(round(daily.gmv.sum(), 2)))
    assert len(orders) == 96478 == daily.orders.sum()
    assert ((daily.dau <= daily.wau) & (daily.wau <= daily.mau)).all()
    assert pd.read_parquet(GOLD / "rfm.parquet").uid.nunique() == 93358


def test_cdc_replay(tmp_path, monkeypatch):
    import json
    from dataclasses import dataclass

    @dataclass
    class Record:
        data: dict

        def error(self):
            return None

        def value(self):
            return json.dumps(self.data)

        def offset(self):
            return 42

        def partition(self):
            return 2

    monkeypatch.setattr(stream, "ROOT", tmp_path)
    monkeypatch.delenv("S3_ENDPOINT", raising=False)
    event = dict(
        uid="u", event_id=str(uuid.uuid4()), event_time="2022-02-01T01:00:00Z", kind="view"
    )
    batch = [Record({"payload": {"after": {"payload": json.dumps(event)}}})]
    for _ in range(2):
        stream.sink(batch)
    files = list(tmp_path.rglob("*.parquet"))
    assert len(files) == 1 and files[0].name == "2-42-42.parquet"
    assert pd.read_parquet(files[0]).uid.to_list() == ["u"]


@pytest.mark.e2e
def test_price_scd():
    history = pd.read_parquet(GOLD / "price_history.parquet")
    assert not history.duplicated(["product_id", "valid_from"]).any()
    groups = history.groupby("product_id")
    assert history.valid_to.equals(groups.valid_from.shift(-1))
    assert (history.price_brl != groups.price_brl.shift()).all()
    assert (history.valid_from < history.valid_to).where(history.valid_to.notna(), True).all()


@pytest.mark.e2e
def test_spark_outcomes_match_delivered_csv():
    from shop.common import ASOF
    from shop.lake import sales

    labels = pd.read_parquet(GOLD / "repeat_labels.parquet")
    assert not labels.duplicated(["uid", "cutoff"]).any()
    assert len(labels) == sum(
        len(pd.read_parquet(GOLD / f"{name}.parquet")) for name in ["reference", "risk"]
    )
    rows = labels[labels.cutoff == ASOF]
    transactions = sales()
    future = transactions[
        transactions.ts.between(ASOF, ASOF + pd.Timedelta(days=30), inclusive="left")
    ]
    assert (rows.uid.isin(future.uid) == rows.repeat).all()


@pytest.mark.e2e
def test_purchase_features_do_not_depend_on_delivery():
    from shop.lake import ordered_lines

    lines = ordered_lines()
    assert len(lines) == 112650
    assert not {"order_status", "delivered", "order_delivered_customer_date"} & set(lines)
    assert not lines.duplicated(["order_id", "order_item_id"]).any()
    demand = pd.read_parquet(GOLD / "demand.parquet")
    assert demand.units.sum() == (lines.ts < pd.Timestamp("2018-09-01")).sum()


@pytest.mark.e2e
def test_funnel_nested():
    f = pd.read_parquet(GOLD / "funnel.parquet")
    assert (f.placed >= f.approved).all()
    assert (f.approved >= f.shipped).all()
    assert (f.shipped >= f.delivered).all()
    assert f.delivered.sum() == 96462


def test_invalid_reference_cannot_replace_previous_snapshot(tmp_path, monkeypatch):
    import json

    from shop import lake

    monkeypatch.setattr(lake, "ROOT", tmp_path)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "orders.csv").write_text("order_id\n1\n")
    (raw / "items.csv").write_text("order_id\n2\n")
    contracts = tmp_path / "contracts.json"
    contracts.write_text(
        json.dumps(
            {
                "orders": {
                    "columns": ["order_id"],
                    "file": "orders.csv",
                    "primary_key": ["order_id"],
                },
                "items": {
                    "columns": ["order_id"],
                    "file": "items.csv",
                    "references": {"order_id": "orders"},
                },
            }
        )
    )
    monkeypatch.setattr(lake, "CONTRACTS", contracts)
    previous = tmp_path / "local.duckdb"
    previous.write_bytes(b"previous")
    with pytest.raises(ValueError, match=r"items\.order_id -> orders\.order_id"):
        lake.build()
    assert previous.read_bytes() == b"previous"
    assert not (tmp_path / "bronze").exists()
    assert not list(tmp_path.glob(".snapshot-*"))


def test_failed_file_write_preserves_previous_contents(tmp_path):
    from shop.storage import staged_file

    destination = tmp_path / "snapshot"
    destination.write_bytes(b"previous")
    with pytest.raises(OSError, match="interrupted"), staged_file(destination) as staged:
        staged.write_bytes(b"partial")
        raise OSError("interrupted")
    assert destination.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [destination]
