"""Exercise time boundaries and serving behavior independently of model training."""

import numpy as np
import pandas as pd
import pytest

from shop import recommend
from shop.storage import parquet


def test_only_training_pairs_are_mirrored_and_future_orders_excluded():
    asof = pd.Timestamp("2018-08-01")
    orders = pd.DataFrame(
        [
            (age, item, asof - pd.Timedelta(days=age))
            for age in [121, 120, 60, 0]
            for item in ["first", "first", "second"]
        ],
        columns=["order_id", "product_id", "ts"],
    )
    items = pd.Index(["first", "second"])
    train, rank, test = recommend.basket_pairs(orders, items, asof)
    assert train.tolist() == [[0, 1], [1, 0]]
    assert rank.tolist() == test.tolist() == [[0, 1]]


def test_short_and_empty_pools_preserve_source_order(monkeypatch):
    catalog = recommend.Catalog(
        pd.Index(["a", "b", "c"]), pd.Series(["x"] * 3), np.zeros(3), np.array([1, 2, 3])
    )
    pools = [np.array([1, 2]), np.array([], dtype=int), np.array([0])]
    retrieval = recommend.Retrieval(catalog, np.zeros((3, 3, 5)), pools)
    monkeypatch.setattr(recommend, "predict", lambda model, features: features[:, -2])
    ranked = recommend.rank_candidates(None, retrieval, pools)
    assert [row.tolist() for row in ranked] == [[2, 1], [], [0]]
    assert not recommend.rank_candidates(None, retrieval, [pools[1]])[0].size


@pytest.mark.parametrize("amount", [np.nan, np.inf, -0.01])
def test_rejects_invalid_campaign_margin(tmp_path, monkeypatch, amount):
    monkeypatch.setattr(recommend, "ROOT", tmp_path)
    monkeypatch.setattr(recommend, "GOLD", tmp_path)
    parquet(pd.DataFrame({"uid": ["a"], "risk": [0.4]}), tmp_path / "risk.parquet")
    estimates = pd.DataFrame(
        {"uid": ["a"], "cate": [0.1], "cost_brl": [0.1], "margin_brl": [amount]}
    )
    parquet(estimates, tmp_path / "campaign_estimates.parquet")
    with pytest.raises(ValueError, match="campaign estimates"):
        recommend.campaign_audience()
