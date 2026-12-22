"""30-day inactivity after a rolling 90-day purchase window."""

import duckdb
import numpy as np
import optuna
import pandas as pd
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn import metrics as m

from .common import ASOF, END, GOLD, OUT, ROOT, SEED, gpu, write

FEATURES = ["recency", "frequency", "monetary", "units", "span", "sp", "weekend"]


def snapshot(a, t, label=True):
    hist = a[(a.ts < t) & (a.ts >= t - pd.Timedelta(days=90))]
    f = hist.groupby("uid").agg(
        last=("ts", "max"),
        first=("ts", "min"),
        frequency=("ts", "size"),
        monetary=("amount", "sum"),
        units=("units", "sum"),
        state=("state", "last"),
    )
    f["recency"] = (t - f["last"]).dt.days
    f["span"] = (f["last"] - f["first"]).dt.days
    f["sp"] = (f.state == "SP").astype(int)
    f["weekend"] = (f["last"].dt.dayofweek >= 5).astype(int)
    if label:
        if t + pd.Timedelta(days=30) > END:
            raise ValueError("Censored labels")
        future = a[(a.ts >= t) & (a.ts < t + pd.Timedelta(days=30))]
        f["y"] = (~f.index.isin(future.uid)).astype(int)
    return f.assign(cutoff=t)


def score(y, p, threshold):
    pred = p >= threshold
    return {
        "roc_auc": m.roc_auc_score(y, p),
        "pr_auc": m.average_precision_score(y, p),
        "return_ap": m.average_precision_score(1 - y, 1 - p),
        "precision": m.precision_score(y, pred, zero_division=0),
        "recall": m.recall_score(y, pred),
        "f1": m.f1_score(y, pred),
        "brier": m.brier_score_loss(y, p),
        "confusion": m.confusion_matrix(y, pred).tolist(),
    }


def tensor(x):
    return torch.as_tensor(np.array(x, copy=True), dtype=torch.float32, device="cuda")


def logistic(x, y, test, state=None):
    a, b = tensor(x), tensor(test)
    mu, sd = a.mean(0), a.std(0).clamp_min(0.00001)
    a, b = (a - mu) / sd, (b - mu) / sd
    net = torch.nn.Linear(a.shape[1], 1, device="cuda")
    opt = torch.optim.LBFGS(net.parameters(), max_iter=60)
    target = tensor(y)

    def closure():
        opt.zero_grad()
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(net(a).flatten(), target)
            + 0.00001 * net.weight.square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    if state is not None:
        state.update(mean=mu, std=sd, weights=net.weight.detach().T, bias=net.bias.detach())
    return net(b).flatten().sigmoid().detach().cpu().numpy()


def forest(x, y, test, state, trees=48, depth=5):
    # Bootstrap, random feature subspaces and Gini splits, level-wise CUDA kernels.
    a, b = tensor(x), tensor(test)
    rows = torch.arange(trees, device="cuda")[:, None]
    ix = torch.randint(len(a), (trees, 8192), device="cuda")
    samples = a[ix]
    target = tensor(y)[ix]
    node = torch.zeros_like(ix)
    route = torch.zeros((trees, len(b)), dtype=torch.long, device="cuda")

    def totals(weights):
        return torch.zeros((trees, n), device="cuda").scatter_add_(1, node, weights)

    state["levels"] = []
    for level in range(depth):
        n = 2**level
        count, pos = totals(torch.ones_like(target)), totals(target)
        best = torch.full_like(count, -1)
        columns = torch.zeros_like(count, dtype=torch.long)
        borders = torch.full_like(count, -torch.inf)
        left = torch.zeros_like(node, dtype=torch.bool)
        test_left = torch.zeros_like(route, dtype=torch.bool)
        for _ in range(12):
            col = torch.randint(a.shape[1], (trees, n), device="cuda")
            cut = a[torch.randint(len(a), (trees, n), device="cuda"), col]
            mask = samples.gather(2, col[rows, node].unsqueeze(2)).squeeze(2) <= cut[rows, node]
            left_count, k = totals(mask.float()), totals(mask * target)
            gain = k.square() / left_count.clamp_min(1) + (pos - k).square() / (
                count - left_count
            ).clamp_min(1)
            replace = (gain > best) & (left_count >= 20) & (count - left_count >= 20)
            best = torch.where(replace, gain, best)
            columns = torch.where(replace, col, columns)
            borders = torch.where(replace, cut, borders)
            left = torch.where(replace[rows, node], mask, left)
            go = b.T[col[rows, route], torch.arange(len(b), device="cuda")]
            test_left = torch.where(replace[rows, route], go <= cut[rows, route], test_left)
        state["levels"].append((columns, borders))
        node = node * 2 + left.long()
        route = route * 2 + test_left.long()
    n = 2**depth
    state["prob"] = (totals(target) + 0.5) / (totals(torch.ones_like(target)) + 1)
    return state["prob"][rows, route].mean(0).cpu().numpy()


def cat(params):
    return CatBoostClassifier(
        **params,
        task_type="GPU",
        devices="0",
        gpu_ram_part=0.16,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
    )


def interventional_shap(model, samples, background):
    """Exact Shapley sum over subsets for an empirical background, log-odds scale."""
    from math import comb

    from .trees import predict

    x, ref = tensor(samples), tensor(background)
    d = x.size(1)
    masks = torch.arange(2**d, device="cuda")[:, None]
    flags = (masks & (1 << torch.arange(d, device="cuda"))) > 0
    hybrids = torch.where(flags[:, None, None, :], x[None, :, None, :], ref[None, None, :, :])
    values = (
        predict(model, hybrids.reshape(-1, d), as_tensor=True)
        .reshape(2**d, len(x), len(ref))
        .mean(2)
    )
    result = []
    for j in range(d):
        sub = torch.arange(2**d, device="cuda")[~flags[:, j]]
        weight = tensor([1 / (d * comb(d - 1, k)) for k in range(d)])
        delta = values[sub + 2**j] - values[sub]
        result.append(weight[flags[sub].sum(1)] @ delta)
    out = torch.stack(result, 1)
    native = model.predict(samples, prediction_type="RawFormulaVal", task_type="GPU")
    if not np.allclose(native, values[-1].cpu().numpy(), atol=1e-4):
        raise ValueError("Tree export and CatBoost raw margins differ")
    if not torch.allclose(out.sum(1), values[-1] - values[0], atol=1e-4):
        raise ValueError("SHAP additivity failed")
    return out.cpu().numpy()


def run():
    gpu()
    con = duckdb.connect(str(ROOT / "local.duckdb"), read_only=True)
    a = con.sql("select * from attempts order by ts").df()
    con.close()
    windows = [snapshot(a, ASOF - pd.Timedelta(days=30 * i)) for i in range(8, -1, -1)]
    train = pd.concat(windows[:-4])
    tune, cal, policy, test = windows[-4:]
    x, y = train[FEATURES], train.y
    combined = pd.concat([cal, policy, test])[FEATURES]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))

    def objective(trial):
        model = cat(
            dict(
                depth=trial.suggest_int("depth", 3, 6),
                iterations=trial.suggest_int("iterations", 40, 100),
                learning_rate=trial.suggest_float("learning_rate", 0.04, 0.18),
            )
        )
        model.fit(x, y)
        return m.roc_auc_score(tune.y, model.predict_proba(tune[FEATURES], task_type="GPU")[:, 1])

    study.optimize(objective, n_trials=4)
    model = cat(study.best_params).fit(x, y)
    states = {k: {} for k in ("RandomForest", "Logistic", "LightGBM", "CatBoost")}
    raw = {
        "CatBoost": model.predict_proba(combined, task_type="GPU")[:, 1],
        "Logistic": logistic(x, y, combined, states["Logistic"]),
        "RandomForest": forest(x, y, combined, states["RandomForest"]),
    }
    light = LGBMClassifier(
        n_estimators=55,
        max_depth=4,
        device_type="gpu",
        gpu_platform_id=0,
        gpu_device_id=0,
        random_state=SEED,
        verbosity=-1,
        max_bin=63,
        n_jobs=3,
    ).fit(x, y)
    # LightGBM's Python predictor is CPU only. Export its trees to CUDA.
    states["LightGBM"]["trees"] = light.booster_.dump_model()["tree_info"]
    raw["LightGBM"] = light_predict(light, combined)
    results = {}
    for name, p in raw.items():
        logits = np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1))[:, None]
        prob = logistic(
            logits[: len(cal)],
            cal.y,
            logits[len(cal) :],
            states[name].setdefault("calibration", {}),
        )
        val, pt = prob[: len(policy)], prob[len(policy) :]

        # Missed churn costs 1, contacting a would-be returner costs 100.
        def cost(z):
            return float(np.mean(np.where(val >= z, 100 * (1 - policy.y), policy.y)))

        threshold = min(np.linspace(0.90, 1, 201), key=cost)
        results[name] = dict(
            score(test.y, pt, threshold), threshold=threshold, policy_cost=cost(threshold)
        )
        test[name] = pt
        policy[name] = val
    winner = min(results, key=lambda k: results[k]["policy_cost"])
    test["risk"] = test[winner]
    torch.save(dict(name=winner, state=states[winner]), ROOT / "scorer.pt")
    previous = policy.reset_index()[["uid", "cutoff", "y"]]
    previous["risk"] = policy[winner].values
    previous.to_parquet(GOLD / "policy_scores.parquet", index=False)
    test["error"] = (test.risk >= results[winner]["threshold"]) != test.y
    test.groupby("state").agg(
        n=("y", "size"), actual=("y", "mean"), predicted=("risk", "mean"), errors=("error", "mean")
    ).to_csv(OUT / "errors.csv")
    shap = interventional_shap(model, test[FEATURES].iloc[:512], x.sample(16, random_state=SEED))
    test.reset_index().to_parquet(GOLD / "risk.parquet", index=False)
    train.reset_index().to_parquet(GOLD / "reference.parquet", index=False)
    model.save_model(str(ROOT / "catboost.cbm"))
    write(
        OUT / "churn.json",
        dict(
            winner=winner,
            metrics=results,
            params=study.best_params,
            shap_mean_abs=dict(zip(FEATURES, np.abs(shap).mean(0))),
            baseline=test.y.mean(),
            n=len(test),
            train=len(train),
            cutoff=str(ASOF),
            device=torch.cuda.get_device_name(),
        ),
    )


def light_predict(model, x, classification=True):
    x = tensor(x)

    def tree(t):
        if "leaf_value" in t:
            return torch.tensor(t["leaf_value"], device="cuda")
        return torch.where(
            x[:, t["split_feature"]] <= t["threshold"],
            tree(t["left_child"]),
            tree(t["right_child"]),
        )

    trees = model if isinstance(model, list) else model.booster_.dump_model()["tree_info"]
    raw = sum(tree(t["tree_structure"]) for t in trees)
    return (raw.sigmoid() if classification else raw).cpu().numpy()


if __name__ == "__main__":
    run()
