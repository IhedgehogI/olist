import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from .common import GOLD, OUT, ROOT, SEED, gpu, group, write
from .gpu import tensor
from .storage import parquet
from .uplift import learners

CONTACT_LIMIT = 10000


def report(t, y, pre):
    theta = np.cov(y, pre)[0, 1] / max(np.var(pre, ddof=1), 1e-9)
    adj = y - theta * (pre - pre.mean())
    a, b = adj[t == 1], adj[t == 0]
    power = NormalIndPower()
    baseline = y[t == 0].mean()
    h = proportion_effectsize(baseline + 0.01, baseline)
    detectable = power.solve_power(nobs1=min(len(a), len(b)), alpha=0.05, power=0.8)
    return dict(
        treatment=len(a),
        control=len(b),
        srm_p=stats.chisquare([len(a), len(b)]).pvalue,
        ate=float(y[t == 1].mean() - y[t == 0].mean()),
        cuped=float(a.mean() - b.mean()),
        welch_p=stats.ttest_ind(a, b, equal_var=False).pvalue,
        mw_p=stats.mannwhitneyu(y[t == 1], y[t == 0]).pvalue,
        n_per_arm_1pp=int(np.ceil(power.solve_power(h, power=0.8, alpha=0.05))),
        power_1pp=power.power(h, min(len(a), len(b)), 0.05),
        mde=float(np.sin(np.arcsin(np.sqrt(baseline)) + detectable / 2) ** 2 - baseline),
    )


def curve(y, t, s, spend=None):
    idx = np.argsort(-s, kind="stable")
    n = np.arange(1, len(t) + 1)
    u = np.cumsum(t[idx])
    v = n - u
    a = np.cumsum((t * y)[idx])
    b = np.cumsum(((1 - t) * y)[idx])
    uplift = a / u.clip(1) - b / v.clip(1)
    qini = a - b * u / v.clip(1)
    revenue = np.zeros(len(t)) if spend is None else spend
    difference = np.cumsum((t * revenue)[idx]) / u.clip(1) - np.cumsum(
        ((1 - t) * revenue)[idx]
    ) / v.clip(1)
    return pd.DataFrame(
        {
            "fraction": n / len(n),
            "uplift": uplift,
            "gain": uplift * n,
            "qini": qini,
            "incremental_sales": difference * n,
        }
    )


def select_reach(validation: pd.DataFrame, population: int) -> tuple[float, float]:
    """Choose the best affordable percentage, including the option of no contact."""
    candidates = {0.0: 0.0}
    for percent in range(1, min(100, CONTACT_LIMIT * 100 // population) + 1):
        size = percent * len(validation) // 100
        if size:
            candidates[percent / 100] = float(validation.incremental_sales.iloc[size - 1])
    return max(candidates.items(), key=lambda item: item[1])


def hillstrom():
    data = pd.read_csv(ROOT / "hillstrom.csv.gz")
    if (
        len(data) != 64000
        or data.isna().any().any()
        or set(data.segment) != {"Mens E-Mail", "Womens E-Mail", "No E-Mail"}
    ):
        raise ValueError("Hillstrom contract")
    for field in ["visit", "conversion", "mens", "womens", "newbie"]:
        if not data[field].isin([0, 1]).all():
            raise ValueError(field)
    if (data.spend < 0).any():
        raise ValueError("spend")
    data["row_id"] = data.index
    return data


def run():
    gpu()
    data = hillstrom()
    summary = data.groupby("segment").agg(
        n=("segment", "size"),
        visits=("visit", "sum"),
        buyers=("conversion", "sum"),
        sales=("spend", "sum"),
        mean_spend=("spend", "mean"),
    )
    summary.to_csv(OUT / "arms.csv")
    parquet(data, GOLD / "campaign.parquet")
    # Predefined comparison. The third arm is descriptive only.
    d = (
        data[data.segment != "Womens E-Mail"]
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
    )
    t = (d.segment == "Mens E-Mail").to_numpy(dtype=int)
    y = d.conversion.to_numpy()
    revenue = d.spend.to_numpy()
    pre = d.history.to_numpy()
    stats_ab = report(t, y, pre)
    stats_ab["srm_three_arms"] = stats.chisquare(summary.n).pvalue
    stats_ab["sales_per_person"] = float(revenue[t == 1].mean() - revenue[t == 0].mean())
    stats_ab["visit_ate"] = float(d.visit[t == 1].mean() - d.visit[t == 0].mean())
    aa = np.array([group(i, "aa") for i in d.row_id[t == 0]])
    stats_ab["aa"] = report(aa, y[t == 0], pre[t == 0])
    rng = np.random.default_rng(SEED)

    def bootstrap(values, mask):
        a = values[mask & (t == 1)]
        b = values[mask & (t == 0)]
        return np.quantile(
            [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(500)],
            [0.025, 0.975],
        ).tolist()

    stats_ab["ate_ci"] = bootstrap(y, np.ones(len(t), bool))
    stats_ab["sales_ci"] = bootstrap(revenue, np.ones(len(t), bool))
    fields = pd.get_dummies(
        d[["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]], dtype=float
    )
    features = fields.to_numpy(float)
    a, b = features[t == 1], features[t == 0]
    stats_ab["smd"] = dict(
        zip(
            fields.columns,
            (a.mean(0) - b.mean(0)) / np.sqrt(0.5 * (a.var(0) + b.var(0))).clip(1e-6),
            strict=True,
        )
    )
    n = int(len(t) * 0.6)
    v = int(len(t) * 0.8)
    x = tensor(np.log1p(features))
    x = (x - x[:n].mean(0)) / x[:n].std(0).clamp_min(0.001)
    estimates = learners(x[:n], tensor(t[:n]), tensor(y[:n]), x)
    results = {}
    for name, values in estimates.items():
        pred = values.clamp(-1, 1).cpu().numpy()
        valid = curve(y[n:v], t[n:v], pred[n:v], revenue[n:v])
        k, validation_sales = select_reach(valid, len(t))
        test = curve(y[v:], t[v:], pred[v:], revenue[v:])
        test.loc[(test.index % 10 == 0) | (test.index == len(test) - 1)].to_csv(
            OUT / f"curve_{name}.csv", index=False
        )
        size = round(k * 100) * len(test) // 100
        results[name] = dict(
            k=k,
            validation_sales=validation_sales,
            auuc=np.trapz(test.gain, test.fraction),
            qini_auc=np.trapz(test.qini - test.fraction * test.qini.iloc[-1], test.fraction),
            uplift_at_k=test.uplift.iloc[size - 1] if k else 0.0,
            incremental_sales=test.incremental_sales.iloc[size - 1] if k else 0.0,
            contacts=size,
        )
    best = max(results, key=lambda m: results[m]["validation_sales"])
    hold = d.iloc[v:].copy()
    hold["cate"] = estimates[best][v:].clamp(-1, 1).cpu().numpy()
    hold["selected"] = hold.cate.rank(method="first", ascending=False) <= results[best]["contacts"]
    mask = d.row_id.isin(hold.row_id[hold.selected]).to_numpy()
    if mask.any():
        results[best]["sales_ci_per_person"] = bootstrap(revenue, mask)
    parquet(hold, GOLD / "targeting.parquet")
    write(
        OUT / "uplift.json",
        dict(
            source="Hillstrom 2008 randomized email experiment",
            stats=stats_ab,
            learners=results,
            winner=best,
            contact_limit=CONTACT_LIMIT,
            training=n,
            validation=v - n,
            test=len(hold),
        ),
    )


if __name__ == "__main__":
    run()
