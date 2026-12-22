"""Basket completion evaluation and stock-aware batch retrieval."""

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRanker, Pool
from torch import nn
from torch.nn.functional import cross_entropy, normalize

from .common import ASOF, GOLD, OUT, ROOT, SEED, gpu, write
from .gpu import tensor
from .lake import ordered_lines


def factorize(interactions, d=16):
    # Alternating ridge solves for squared error on a binary implicit matrix.
    v = torch.randn((interactions.size(1), d), device="cuda")
    eye = torch.eye(d, device="cuda")

    def solve(a, b):
        return torch.linalg.solve(b.T @ b + 0.15 * eye, (a @ b).T).T

    for _ in range(7):
        u = solve(interactions, v)
        v = solve(interactions.T, u)
    return normalize(v)


def embeddings(pairs, n, content):
    source, target = (torch.as_tensor(a, dtype=torch.long, device="cuda") for a in pairs.T)
    result = []

    def encoder(use_features: bool):
        if use_features:
            return nn.Sequential(
                nn.Linear(content.size(1), 48), nn.ReLU(), nn.Linear(48, 24)
            ).cuda()
        return nn.Embedding(n, 24).cuda()

    for tower in (False, True):
        left, right = encoder(tower), encoder(tower)
        opt = torch.optim.Adam([*left.parameters(), *right.parameters()], lr=0.03)
        ids = content if tower else torch.arange(n, device="cuda")
        for _ in range(65):
            a, b = normalize(left(ids)), normalize(right(ids))
            loss = cross_entropy(a[source] @ b.T * 10, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        result.append((a.detach(), b.detach()))
    return result


def retrieve(a, b, k):
    import faiss

    if faiss.get_num_gpus() < 1:
        raise RuntimeError("FAISS GPU required")
    resources = faiss.StandardGpuResources()
    index = faiss.GpuIndexFlatIP(resources, b.size(1))
    index.add(b.contiguous().cpu().numpy())
    return index.search(a.contiguous().cpu().numpy(), k)[1]


def evaluate(y, ranked, categories, n):
    k = ranked.shape[1]
    hit = ranked == y[:, None]
    rank = 1 + hit.argmax(1)
    diversity = [
        (categories[r, None] != categories[r][None, :]).sum() / (k * (k - 1)) for r in ranked
    ]
    return dict(
        precision=hit.mean(),
        recall=hit.any(1).mean(),
        ndcg=np.mean(hit.any(1) / np.log2(rank + 1)),
        map=np.mean(hit.any(1) / rank),
        coverage=len(np.unique(ranked)) / n,
        diversity=np.mean(diversity),
        n=len(y),
        k=k,
    )


def run():
    gpu()
    s = ordered_lines()
    s = s[s.ts < ASOF].copy()
    split = ASOF - pd.Timedelta(days=120)
    base = s[s.ts < split]
    inv = pd.read_parquet(GOLD / "inventory.parquet")
    items = pd.Index(base.product_id.value_counts().index[:4096]).union(
        pd.Index(inv.product_id), sort=False
    )
    n = len(items)
    b = base[base.product_id.isin(items)]
    cat = b.groupby("product_id").category.first().reindex(items).fillna("unknown")
    price = np.log1p(b.groupby("product_id").price.median().reindex(items).fillna(0).values)
    pop = b.groupby("product_id").size().reindex(items).fillna(0).to_numpy()
    content = tensor(np.c_[pd.get_dummies(cat).values.astype(float), price / 8])
    matrix = torch.zeros((b.uid.nunique(), n), device="cuda")
    matrix[pd.factorize(b.uid)[0], items.get_indexer(b.product_id)] = 1
    als = factorize(matrix)
    cf = normalize(matrix.T) @ normalize(matrix.T).T
    baskets = s[s.product_id.isin(items)].drop_duplicates(["order_id", "product_id"]).copy()
    baskets["src"] = items.get_indexer(baskets.product_id)
    baskets["dst"] = baskets.groupby("order_id").src.shift(-1)
    pairs = baskets.dropna(subset=["dst"]).astype({"dst": int})

    def get(rows):
        return rows[["src", "dst"]].to_numpy()

    train = get(pairs[pairs.ts < split])
    train = np.vstack([train, train[:, ::-1]])
    skip, two = embeddings(train, n, content)
    sims = [
        cf,
        als @ als.T,
        normalize(content) @ normalize(content).T,
        skip[0] @ skip[1].T,
        two[0] @ two[1].T,
    ]
    sim = torch.stack(sims, -1).cpu().numpy()
    candidates = [
        retrieve(a, z, 24)
        for a, z in [(als, als), skip, two, (normalize(content), normalize(content))]
    ]

    def pool(i):
        return sorted(
            set(np.concatenate([c[i] for c in candidates]).tolist() + list(np.argsort(-pop)[:15]))
            - {i}
        )

    def feats(i, j):
        return np.c_[sim[i, j], np.log1p(pop[j]), np.abs(price[i] - price[j])]

    rank = get(pairs[(pairs.ts >= split) & (pairs.ts < ASOF - pd.Timedelta(days=60))])
    xs, ys, groups = [], [], []
    for idx, (i, target) in enumerate(rank):
        j = np.array(sorted(set(pool(i) + [target])))
        xs.append(feats(i, j))
        ys.extend(j == target)
        groups.extend([idx] * len(j))
    model = CatBoostRanker(
        task_type="GPU",
        devices="0",
        gpu_ram_part=0.2,
        iterations=55,
        depth=4,
        loss_function="PairLogitPairwise",
        eval_metric="RMSE",
        verbose=False,
        allow_writing_files=False,
        random_seed=SEED,
    )
    model.fit(Pool(np.vstack(xs), label=np.array(ys, dtype=int), group_id=groups))

    def predict(lists):
        rows = np.vstack([feats(i, j) for i, j in enumerate(lists)])
        # GPU evaluation via symmetric tree leaf indices (ranker Python API is CPU only).
        from .trees import predict

        scores = predict(model, rows)
        parts = np.split(scores, np.cumsum(list(map(len, lists)))[:-1])
        return np.array(
            [np.array(ids)[np.argsort(-sc)[:10]] for ids, sc in zip(lists, parts, strict=True)]
        )

    ranked = predict([pool(i) for i in range(n)])
    test = get(pairs[pairs.ts >= ASOF - pd.Timedelta(days=60)])
    metrics = evaluate(test[:, 1], ranked[test[:, 0]], cat.values, n)
    verified = inv.stock.notna().any()
    allowed = (
        items.get_indexer(inv[inv.available > 0].product_id)
        if verified
        else items.get_indexer(inv.product_id)
    )
    if len(allowed) >= 11:
        serving = predict([allowed[allowed != i] for i in range(n)])
    else:
        serving = [allowed[allowed != i] for i in range(n)]
    popular = allowed[np.argsort(-pop[allowed])[:10]]
    mapping = {pid: list(items[r]) for pid, r in zip(items, serving, strict=True)}
    by_cat = {
        c: mapping[pid]
        for c, pid in cat.reset_index().groupby("category").product_id.first().items()
    }
    latest = s.drop_duplicates("uid", keep="last").set_index("uid")
    audience = pd.read_parquet(GOLD / "risk.parquet", columns=["uid", "risk"]).set_index("uid")
    if (ROOT / "campaign_estimates.parquet").exists():
        estimates = pd.read_parquet(ROOT / "campaign_estimates.parquet")
        if (
            estimates.uid.duplicated().any()
            or not estimates.cate.between(-1, 1).all()
            or (estimates[["margin_brl", "cost_brl"]] < 0).any().any()
        ):
            raise ValueError("Invalid Olist campaign estimates")
        audience = audience.join(estimates.set_index("uid")[["cate", "margin_brl", "cost_brl"]])
        audience["net"] = audience.cate * audience.margin_brl - audience.cost_brl
    else:
        audience["cate"] = audience["net"] = audience["cost_brl"] = np.nan
    audience.reset_index().to_parquet(GOLD / "audience.parquet", index=False)
    audience = audience.join(latest[["product_id", "category"]])
    audience["products"] = [
        mapping.get(i, by_cat.get(c, list(items[popular])))
        for i, c in zip(audience.product_id, audience.category, strict=True)
    ]
    audience.drop(columns=["product_id", "category"]).reset_index().to_parquet(
        GOLD / "offers.parquet", index=False
    )
    write(GOLD / "popular.json", list(items[popular]))
    write(
        OUT / "recommendations.json",
        dict(
            metrics=metrics,
            catalog=n,
            train_pairs=len(train),
            ranking_pairs=len(rank),
            verified_stock=bool(verified),
            candidates=len(allowed),
            task="next distinct item in basket, pre-stock",
        ),
    )


if __name__ == "__main__":
    run()
