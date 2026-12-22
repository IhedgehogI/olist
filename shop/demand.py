import holidays
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

from .churn import light_predict, tensor
from .common import ASOF, GOLD, OUT, ROOT, SEED, gpu, write
from .lake import ordered_lines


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
    n = q.shape[1]
    hist = q[i - 56 : i]
    ref = price[i - 1]
    bdays = holidays.Brazil(years=dates.year.unique().tolist())
    x = []
    for h in range(30):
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
    ix = list(range(i - 180, i, 10))[:-2]
    x = np.vstack([design(q, p, dates, j) for j in ix])
    y = np.concatenate([q[j : j + 30].ravel() for j in ix])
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
        "SeasonalNaive": tensor(z)[:, 7].cpu().numpy(),
        "MLP": neural(x, y, z),
        "LightGBM": light_predict(light, z, False),
        "CatBoost": cat.predict(z, task_type="GPU"),
    }
    return {k: v.reshape(30, -1).clip(0) for k, v in models.items()}


def run():
    gpu()
    s = ordered_lines()
    start = ASOF - pd.Timedelta(days=395)
    dates = pd.date_range(start, periods=425)
    s = s[(s.ts >= start) & (s.ts < ASOF)].copy()
    s["day"] = s.ts.dt.normalize()
    ids = s[s.day < ASOF - pd.Timedelta(days=90)].product_id.value_counts().head(128).index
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
    folds = []
    for i in [305, 335, 365, 395]:
        pred = forecast(q, p, dates, i)
        folds.append(pred)
    result = {}
    for h in [7, 14, 30]:
        result[h] = {}
        for name in pred:
            result[h][name] = [
                metrics(q[j : j + h], f[name][:h]) for f, j in zip(folds[:3], [305, 335, 365])
            ]
    winner = min(pred, key=lambda k: result[30][k][0]["wape"])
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
    for h in [7, 14, 30]:
        width = np.quantile(
            np.abs(q[335 : 335 + h].sum(0) - folds[1][winner][:h].sum(0)), 0.9, method="higher"
        )
        coverage[h] = float(
            np.mean(np.abs(q[365 : 365 + h].sum(0) - folds[2][winner][:h].sum(0)) <= width)
        )
        y = pred[winner][:h].sum(0)
        inventory[f"p{h}"] = y
        inventory[f"low{h}"] = (y - width).clip(0)
        inventory[f"high{h}"] = y + width
    inventory["reserve"] = np.ceil(inventory.high7).astype(int)
    inventory["available"] = (inventory.stock - inventory.reserve).clip(lower=0)
    inventory["target_stock"] = np.ceil(inventory.high14).astype(int)
    inventory["reorder"] = (inventory.target_stock - inventory.stock).clip(lower=0)
    inventory.to_parquet(GOLD / "inventory.parquet", index=False)
    inventory.to_csv(OUT / "inventory.csv", index=False)
    write(
        OUT / "forecast.json",
        dict(
            winner=winner,
            coverage=coverage,
            folds=result,
            weekday_mean=pd.Series(q[:395].sum(1)).groupby(dates[:395].weekday).mean().tolist(),
            trend_30d=float(q[365:395].sum() - q[335:365].sum()),
            stock="observed" if stock_file.exists() else "not provided",
        ),
    )


if __name__ == "__main__":
    run()
