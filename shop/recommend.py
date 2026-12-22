"""Basket completion evaluation and stock-aware batch retrieval."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRanker, Pool
from torch import nn
from torch.nn.functional import cross_entropy, normalize

from .common import ASOF, GOLD, OUT, ROOT, SEED, gpu, write
from .gpu import tensor
from .lake import ordered_lines
from .storage import parquet
from .trees import predict

TOP_K = 10
CATALOG_LIMIT = 4096
HOLDOUT = pd.Timedelta(days=60)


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
        with torch.no_grad():
            result.append((normalize(left(ids)), normalize(right(ids))))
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


@dataclass(frozen=True)
class Catalog:
    items: pd.Index
    categories: pd.Series
    log_price: np.ndarray
    popularity: np.ndarray

    @classmethod
    def from_history(cls, history: pd.DataFrame, inventory: pd.DataFrame):
        popular = history.product_id.value_counts().index[:CATALOG_LIMIT]
        items = popular.union(pd.Index(inventory.product_id), sort=False)
        products = history.groupby("product_id")
        return cls(
            items=items,
            categories=products.category.first().reindex(items).fillna("unknown"),
            log_price=np.log1p(products.price.median().reindex(items, fill_value=0).to_numpy()),
            popularity=products.size().reindex(items, fill_value=0).to_numpy(),
        )


def basket_pairs(orders: pd.DataFrame, items: pd.Index, asof: pd.Timestamp):
    """Use adjacent distinct items in order of purchase. Augment training pairs only."""
    lines = orders.loc[(orders.ts < asof) & orders.product_id.isin(items)]
    baskets = lines.drop_duplicates(["order_id", "product_id"]).copy()
    baskets["src"] = items.get_indexer(baskets.product_id)
    baskets["dst"] = baskets.groupby("order_id").src.shift(-1)
    pairs = baskets.dropna(subset=["dst"])
    ids = pairs[["src", "dst"]].to_numpy(dtype=int)
    train = ids[pairs.ts < asof - 2 * HOLDOUT]
    ranking = ids[(pairs.ts >= asof - 2 * HOLDOUT) & (pairs.ts < asof - HOLDOUT)]
    test = ids[pairs.ts >= asof - HOLDOUT]
    return np.vstack([train, train[:, ::-1]]), ranking, test


@dataclass(frozen=True)
class Retrieval:
    catalog: Catalog
    similarities: np.ndarray
    candidates: list[np.ndarray]

    def features(self, source: int, targets: np.ndarray) -> np.ndarray:
        price = self.catalog.log_price
        return np.column_stack(
            (
                self.similarities[source, targets],
                np.log1p(self.catalog.popularity[targets]),
                np.abs(price[source] - price[targets]),
            )
        )


def build_retrieval(history: pd.DataFrame, catalog: Catalog, pairs: np.ndarray) -> Retrieval:
    items = catalog.items
    lines = history.loc[history.product_id.isin(items)]
    matrix = torch.zeros((lines.uid.nunique(), len(items)), device="cuda")
    matrix[pd.factorize(lines.uid)[0], items.get_indexer(lines.product_id)] = 1
    als = factorize(matrix)
    users = normalize(matrix.T)
    collaborative = users @ users.T
    del matrix, users
    categories = pd.get_dummies(catalog.categories, dtype=float)
    content = tensor(np.column_stack((categories, catalog.log_price / 8)))
    skip, two_tower = embeddings(pairs, len(items), content)
    content = normalize(content)
    encoders = [(als, als), (content, content), skip, two_tower]
    similarities = torch.stack([collaborative, *(a @ b.T for a, b in encoders)], -1)
    nearest = [retrieve(a, b, min(24, len(items))) for a, b in encoders]
    popular = np.argsort(-catalog.popularity)[:15]
    pools = []
    for source in range(len(items)):
        ids = np.unique(np.concatenate([popular, *(neighbors[source] for neighbors in nearest)]))
        pools.append(ids[ids != source])
    return Retrieval(catalog, similarities.cpu().numpy(), pools)


def fit_ranker(retrieval: Retrieval, pairs: np.ndarray) -> CatBoostRanker:
    rows, labels, groups = [], [], []
    for group, (source, target) in enumerate(pairs):
        # Include the positive only in training. Test retrieval remains unassisted.
        candidates = np.union1d(retrieval.candidates[source], [target])
        rows.append(retrieval.features(source, candidates))
        labels.extend(candidates == target)
        groups.extend([group] * len(candidates))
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
    model.fit(Pool(np.vstack(rows), label=np.array(labels, dtype=int), group_id=groups))
    return model


def rank_candidates(model, retrieval: Retrieval, pools: list[np.ndarray]) -> list[np.ndarray]:
    """Score one CUDA batch, then restore each pool, including empty or short lists."""
    sizes = [len(pool) for pool in pools]
    if not any(sizes):
        return pools
    rows = np.vstack([retrieval.features(i, pool) for i, pool in enumerate(pools) if len(pool)])
    scores = predict(model, rows)
    parts = np.split(scores, np.cumsum(sizes)[:-1])
    return [pool[np.argsort(-values)[:TOP_K]] for pool, values in zip(pools, parts, strict=True)]


def campaign_audience() -> pd.DataFrame:
    audience = pd.read_parquet(GOLD / "risk.parquet", columns=["uid", "risk"]).set_index("uid")
    path = ROOT / "campaign_estimates.parquet"
    if not path.exists():
        return audience.assign(cate=np.nan, net=np.nan, cost_brl=np.nan)
    estimates = pd.read_parquet(path, columns=["uid", "cate", "margin_brl", "cost_brl"])
    amounts = estimates[["margin_brl", "cost_brl"]]
    if (
        estimates.isna().any().any()
        or estimates.uid.duplicated().any()
        or not estimates.cate.between(-1, 1).all()
        or not np.isfinite(amounts).all().all()
        or (amounts < 0).any().any()
    ):
        raise ValueError("Invalid Olist campaign estimates")
    audience = audience.join(estimates.set_index("uid"), validate="one_to_one")
    return audience.assign(net=audience.cate * audience.margin_brl - audience.cost_brl)


def export_offers(orders, catalog, serving, allowed):
    items = catalog.items
    popular = list(items[allowed[np.argsort(-catalog.popularity[allowed])[:TOP_K]]])
    mapping = {pid: list(items[row]) for pid, row in zip(items, serving, strict=True)}
    representatives = catalog.categories.reset_index().groupby("category").product_id.first()
    by_category = {category: mapping[pid] for category, pid in representatives.items()}
    latest = orders.drop_duplicates("uid", keep="last").set_index("uid")
    audience = campaign_audience()
    buyers = latest.reindex(audience.index)
    products = [
        mapping.get(pid, by_category.get(category, popular))
        for pid, category in zip(buyers.product_id, buyers.category, strict=True)
    ]
    parquet(audience.reset_index(), GOLD / "audience.parquet")
    parquet(audience.assign(products=products).reset_index(), GOLD / "offers.parquet")
    write(GOLD / "popular.json", popular)


def run():
    gpu()
    orders = ordered_lines()
    orders = orders[orders.ts < ASOF]
    history = orders[orders.ts < ASOF - 2 * HOLDOUT]
    inventory = pd.read_parquet(GOLD / "inventory.parquet")
    catalog = Catalog.from_history(history, inventory)
    train, rank, test = basket_pairs(orders, catalog.items, ASOF)
    retrieval = build_retrieval(history, catalog, train)
    model = fit_ranker(retrieval, rank)
    ranked = np.stack(rank_candidates(model, retrieval, retrieval.candidates))
    metrics = evaluate(
        test[:, 1], ranked[test[:, 0]], catalog.categories.values, len(catalog.items)
    )

    verified = inventory.stock.notna().any()
    eligible = inventory[inventory.available > 0] if verified else inventory
    allowed = catalog.items.get_indexer(eligible.product_id)
    pools = [allowed[allowed != i] for i in range(len(catalog.items))]
    serving = rank_candidates(model, retrieval, pools)
    export_offers(orders, catalog, serving, allowed)
    write(
        OUT / "recommendations.json",
        dict(
            metrics=metrics,
            catalog=len(catalog.items),
            train_pairs=len(train),
            ranking_pairs=len(rank),
            verified_stock=bool(verified),
            candidates=len(allowed),
            task="next distinct item in basket, pre-stock",
        ),
    )


if __name__ == "__main__":
    run()
