"""SKU demand. Select, calibrate, evaluate and forecast on disjoint time windows."""

import holidays
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

from .common import ASOF, GOLD, OUT, ROOT, SEED, gpu, write
from .gpu import light_predict, tensor
from .lake import ordered_lines
from .storage import parquet

HORIZONS = (7, 14, 30)
WINDOW = max(HORIZONS)
HISTORY = 395
SELECTION, CALIBRATION, TEST, FUTURE = range(HISTORY - 3 * WINDOW, HISTORY + 1, WINDOW)
VALIDATION_WINDOWS = (SELECTION, CALIBRATION, TEST)
CATALOG_SIZE = 128
SEASONAL_FEATURE = 7


def metrics(y, p):
    e = p - y
    return dict(
        mae=np.abs(e).mean(),
        rmse=np.sqrt((e**2).mean()),
        wape=np.abs(e).sum() / max(y.sum(), 1),
        smape=(2 * np.abs(e) / np.maximum(np.abs(y) + np.abs(p), 1e-7)).mean(),
        bias=e.sum() / max(y.sum(), 1),
    )


def design(q, price, dates, i):
    """Build a day-major matrix using only observations strictly before i."""
    if i < 56 or i + WINDOW > len(dates):
        raise ValueError("Insufficient lag history or forecast dates")
    n = q.shape[1]
    hist = q[i - 56 : i]
    ref = price[i - 1]
    bdays = holidays.Brazil(years=dates.year.unique().tolist())
    x = []
    for h in range(WINDOW):
        day = dates[i + h]
        cols = [
            hist[-1],
            hist[-7],
            hist[-14],
            hist[-28],
            hist[-7:].mean(0),
            hist[-28:].mean(0),
            hist.std(0),
            hist[-7 + h % 7],
            hist[h % 7 :: 7].mean(0),
            np.log1p(ref),
            ref / np.maximum(price[i - 28 : i].mean(0), 1),
        ]
        cols.extend(
            np.full(n, s) for s in [day.weekday(), day.month, h + 1, int(day.date() in bdays)]
        )
        x.append(np.array(cols).T)
    return np.vstack(x).astype("float32")


def neural(x, y, z):
    a, b, c = map(tensor, (x, y, z))
    mu, sd = a.mean(0), a.std(0).clamp_min(0.01)
    net = torch.nn.Sequential(
        torch.nn.Linear(a.size(1), 48), torch.nn.ReLU(), torch.nn.Linear(48, 1), torch.nn.Softplus()
    ).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=0.025)
    a = (a - mu) / sd
    for _ in range(120):
        loss = torch.nn.functional.mse_loss(net(a).ravel(), b)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net((c - mu) / sd).detach().ravel().cpu().numpy()


def forecast(q, p, dates, i):
    ix = range(i - 180, i - WINDOW + 1, 10)
    x = np.vstack([design(q, p, dates, j) for j in ix])
    y = np.concatenate([q[j : j + WINDOW].ravel() for j in ix])
    z = design(q, p, dates, i)
    cat = CatBoostRegressor(
        iterations=70,
        depth=5,
        task_type="GPU",
        devices="0",
        gpu_ram_part=0.16,
        verbose=False,
        random_seed=SEED,
        allow_writing_files=False,
    ).fit(x, y)
    light = LGBMRegressor(
        n_estimators=55,
        max_depth=5,
        device_type="gpu",
        max_bin=63,
        verbosity=-1,
        n_jobs=3,
        random_state=SEED,
    ).fit(x, y)
    models = {
        "SeasonalNaive": tensor(z)[:, SEASONAL_FEATURE].cpu().numpy(),
        "MLP": neural(x, y, z),
        "LightGBM": light_predict(light, z, False),
        "CatBoost": cat.predict(z, task_type="GPU"),
    }
    return {k: v.reshape(WINDOW, -1).clip(0) for k, v in models.items()}


def prepare_history():
    s = ordered_lines()
    start = ASOF - pd.Timedelta(days=HISTORY)
    dates = pd.date_range(start, periods=HISTORY + WINDOW)
    s = s[(s.ts >= start) & (s.ts < ASOF)].copy()
    s["day"] = s.ts.dt.normalize()
    ids = s[s.day < dates[SELECTION]].product_id.value_counts().head(CATALOG_SIZE).index
    s = s[s.product_id.isin(ids)]
    q = (
        s.groupby(["day", "product_id"])
        .size()
        .unstack()
        .reindex(index=dates, columns=ids)
        .fillna(0)
        .values
    )
    p = (
        s.groupby(["day", "product_id"])
        .price.mean()
        .unstack()
        .reindex(index=dates, columns=ids)
        .ffill()
        .fillna(0)
        .values
    )
    return ids, q, p, dates


def backtest(actual, forecasts, *, cumulative: bool):
    """Keep per-day errors separate from total units needed over each horizon."""
    results = {}
    for horizon in HORIZONS:
        results[horizon] = {}
        for model in forecasts[SELECTION]:
            scores = []
            for origin in VALIDATION_WINDOWS:
                observed = actual[origin : origin + horizon]
                predicted = forecasts[origin][model][:horizon]
                if cumulative:
                    observed, predicted = observed.sum(axis=0), predicted.sum(axis=0)
                scores.append(metrics(observed, predicted))
            results[horizon][model] = scores
    return results


def plan_inventory(ids, actual, forecasts, winner):
    """Calibrate on the second window. Test outcomes never enter the stock rule."""
    inventory = pd.DataFrame({"product_id": ids})
    stock_file = ROOT / "stock.parquet"
    if stock_file.exists():
        stock = pd.read_parquet(stock_file)
        if (
            stock.product_id.duplicated().any()
            or stock.stock.isna().any()
            or (stock.stock < 0).any()
            or (stock.stock % 1 != 0).any()
        ):
            raise ValueError("Invalid stock snapshot")
        inventory = inventory.merge(stock[["product_id", "stock"]], how="left", on="product_id")
    else:
        inventory["stock"] = np.nan
    coverage = {}
    for h in HORIZONS:
        calibration = actual[CALIBRATION : CALIBRATION + h].sum(0)
        residual = calibration - forecasts[CALIBRATION][winner][:h].sum(0)
        width = np.quantile(np.abs(residual), 0.9, method="higher")
        observed = actual[TEST : TEST + h].sum(0)
        estimated = forecasts[TEST][winner][:h].sum(0)
        coverage[h] = float(np.mean(np.abs(observed - estimated) <= width))
        y = forecasts[FUTURE][winner][:h].sum(0)
        inventory[f"p{h}"] = y
        inventory[f"low{h}"] = (y - width).clip(0)
        inventory[f"high{h}"] = y + width
    inventory["reserve"] = np.ceil(inventory.high7).astype(int)
    inventory["available"] = (inventory.stock - inventory.reserve).clip(lower=0)
    inventory["target_stock"] = np.ceil(inventory.high14).astype(int)
    inventory["reorder"] = (inventory.target_stock - inventory.stock).clip(lower=0)
    return inventory, coverage


def run():
    gpu()
    ids, quantities, prices, dates = prepare_history()
    forecasts = {
        origin: forecast(quantities, prices, dates, origin)
        for origin in (*VALIDATION_WINDOWS, FUTURE)
    }
    result = backtest(quantities, forecasts, cumulative=False)
    winner = min(result[WINDOW], key=lambda name: result[WINDOW][name][0]["wape"])
    inventory, coverage = plan_inventory(ids, quantities, forecasts, winner)
    parquet(inventory, GOLD / "inventory.parquet")
    inventory.to_csv(OUT / "inventory.csv", index=False)
    write(
        OUT / "forecast.json",
        dict(
            winner=winner,
            coverage=coverage,
            folds=result,
            cumulative=backtest(quantities, forecasts, cumulative=True),
            weekday_mean=pd.Series(quantities[:HISTORY].sum(1))
            .groupby(dates[:HISTORY].weekday)
            .mean()
            .tolist(),
            trend_30d=float(quantities[TEST:FUTURE].sum() - quantities[CALIBRATION:TEST].sum()),
            stock="observed" if inventory.stock.notna().any() else "not provided",
        ),
    )


if __name__ == "__main__":
    run()
