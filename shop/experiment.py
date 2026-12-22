import numpy as np
import pandas as pd
import torch
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from .common import GOLD, OUT, ROOT, SEED, gpu, group, write
from .gpu import tensor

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


def fit(x, y, z, classification=True, state=None):
    nn = torch.nn
    net = nn.Sequential(nn.Linear(x.size(1), 24), nn.ReLU(), nn.Linear(24, 1)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.035)
    for _ in range(90):
        v = net(x).ravel()
        loss = (
            nn.functional.binary_cross_entropy_with_logits(v, y)
            if classification
            else (v - y).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    if state is not None:
        state.update(net.state_dict())
    v = net(z).ravel().detach()
    return v.sigmoid() if classification else v


def causal_forest(x, t, y, z):
    # Honest randomized trees. Split and leaf estimation use disjoint subsamples.
    pred = torch.zeros(len(z), device="cuda")

    def effect(i):
        a, b = t[i], y[i]
        return (a * b).sum() / a.sum().clamp_min(1) - ((1 - a) * b).sum() / (1 - a).sum().clamp_min(
            1
        )

    def grow(i, j, k, d):
        if d == 0 or len(i) < 120 or len(j) < 80:
            pred[k] += effect(j) / 32
            return
        col = torch.randint(x.shape[1], (16,), device="cuda")
        cuts = x[i[torch.randint(len(i), (16,), device="cuda")], col]
        left = (x[i][:, col] <= cuts).float()
        count = left.sum(0)
        a = left.T @ t[i]
        b = left.T @ (1 - t[i])
        u = left.T @ (y[i] * t[i])
        v = left.T @ (y[i] * (1 - t[i]))
        r = t[i].sum() - a
        s = (1 - t[i]).sum() - b
        delta = (
            u / a
            - b.new_tensor(1.0) * v / b
            - ((y[i] * t[i]).sum() - u) / r
            + ((y[i] * (1 - t[i])).sum() - v) / s
        )
        gain = delta.square() * count * (len(i) - count)
        gain[(torch.stack([a, b, r, s]).amin(0) < 15)] = -1
        best = gain.argmax()
        if gain[best] < 0:
            return grow(i, j, k, 0)
        f, c = col[best], cuts[best]
        for side in (True, False):
            ii = i[(x[i, f] <= c) == side]
            jj = j[(x[j, f] <= c) == side]
            kk = k[(z[k, f] <= c) == side]
            if len(kk):
                grow(ii, jj, kk, d - 1) if len(jj) > 20 else grow(i, j, kk, 0)

    for _ in range(32):
        i, j = torch.randperm(len(x), device="cuda").chunk(2)
        grow(i, j, torch.arange(len(z), device="cuda"), 4)
    return pred


def learners(x, t, y, z):
    a, b = t == 1, t == 0
    one = torch.ones((len(z), 1), device="cuda")
    stacked = torch.cat([torch.cat([z, one], 1), torch.cat([z, 0 * one], 1)])
    hi, lo = fit(torch.cat([x, t[:, None]], 1), y, stacked).chunk(2)
    both = torch.cat([x, z])
    mu1, mu0 = [fit(x[i], y[i], both) for i in (a, b)]
    cate = mu1[len(x) :] - mu0[len(x) :]
    m1, m0 = mu1[: len(x)], mu0[: len(x)]
    xl = 0.5 * (fit(x[a], (y - m0)[a], z, False) + fit(x[b], (m1 - y)[b], z, False))
    # Two-fold out-of-fold nuisance predictions, known randomization probability 0.5.
    dr = torch.empty_like(y)
    for h in [0, 1]:
        o = torch.arange(len(x), device="cuda") % 2 == h
        m1, m0 = [fit(x[i & ~o], y[i & ~o], x[o]) for i in (a, b)]
        dr[o] = m1 - m0 + 2 * t[o] * (y[o] - m1) - 2 * (1 - t[o]) * (y[o] - m0)
    return {
        "S": hi - lo,
        "T": cate,
        "X": xl,
        "DR": fit(x, dr, z, False),
        "CausalForest": causal_forest(x, t, y, z),
    }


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
    data.to_parquet(GOLD / "campaign.parquet", index=False)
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
    hold.to_parquet(GOLD / "targeting.parquet", index=False)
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
