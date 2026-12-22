"""CUDA estimators for a randomized campaign with equal assignment probability."""

import torch

TREES = 32
SPLITS = 16


def fit(x, y, z, classification=True):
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
    v = net(z).ravel().detach()
    return v.sigmoid() if classification else v


def split_gain(left, treatment, outcome):
    """Compare the treatment effect in the two children for every candidate cut."""
    control = 1 - treatment
    left_t = left.T @ treatment
    left_c = left.T @ control
    right_t = treatment.sum() - left_t
    right_c = control.sum() - left_c
    treated_sales = outcome * treatment
    control_sales = outcome * control
    sales_t = left.T @ treated_sales
    sales_c = left.T @ control_sales
    delta = (
        sales_t / left_t.clamp_min(1)
        - sales_c / left_c.clamp_min(1)
        - (treated_sales.sum() - sales_t) / right_t.clamp_min(1)
        + (control_sales.sum() - sales_c) / right_c.clamp_min(1)
    )
    count = left.sum(0)
    gain = delta.square() * count * (len(left) - count)
    smallest_arm = torch.stack([left_t, left_c, right_t, right_c]).amin(0)
    return gain.masked_fill(smallest_arm < 15, -1)


def causal_forest(x, treatment, outcome, queries):
    """Each tree uses disjoint observations for split selection and effect estimation."""
    prediction = torch.zeros(len(queries), device="cuda")

    def leaf(rows, targets):
        treated = treatment[rows]
        control = 1 - treated
        sales = outcome[rows]
        effect = (treated * sales).sum() / treated.sum().clamp_min(1)
        effect -= (control * sales).sum() / control.sum().clamp_min(1)
        prediction[targets] += effect / TREES

    def grow(split, estimate, targets, depth):
        if depth == 0 or len(split) < 120 or len(estimate) < 80:
            return leaf(estimate, targets)

        columns = torch.randint(x.shape[1], (SPLITS,), device="cuda")
        samples = torch.randint(len(split), (SPLITS,), device="cuda")
        cuts = x[split[samples], columns]
        left = (x[split][:, columns] <= cuts).float()
        gain = split_gain(left, treatment[split], outcome[split])
        best = gain.argmax()
        if gain[best] < 0:
            return leaf(estimate, targets)

        feature, cut = columns[best], cuts[best]
        for side in (True, False):
            branch = targets[(queries[targets, feature] <= cut) == side]
            if not len(branch):
                continue
            rows = estimate[(x[estimate, feature] <= cut) == side]
            if len(rows) <= 20:
                leaf(estimate, branch)
                continue
            child = split[(x[split, feature] <= cut) == side]
            grow(child, rows, branch, depth - 1)

    targets = torch.arange(len(queries), device="cuda")
    for _ in range(TREES):
        split, estimate = torch.randperm(len(x), device="cuda").chunk(2)
        grow(split, estimate, targets, 4)
    return prediction


def doubly_robust_targets(x, t, y):
    """Cross-fit nuisance models on the opposite fold. Assignment probability is 0.5."""
    result = torch.empty_like(y)
    folds = torch.arange(len(x), device="cuda") % 2
    for fold in (0, 1):
        held = folds == fold
        train = ~held
        mu1, mu0 = [fit(x[rows], y[rows], x[held]) for rows in (train & (t == 1), train & (t == 0))]
        result[held] = (
            mu1 - mu0 + 2 * t[held] * (y[held] - mu1) - 2 * (1 - t[held]) * (y[held] - mu0)
        )
    return result


def learners(x, t, y, queries):
    treated, control = t == 1, t == 0
    one = torch.ones((len(queries), 1), device="cuda")
    stacked = torch.cat([torch.cat([queries, one], 1), torch.cat([queries, 0 * one], 1)])
    hi, lo = fit(torch.cat([x, t[:, None]], 1), y, stacked).chunk(2)
    both = torch.cat([x, queries])
    mu1, mu0 = [fit(x[rows], y[rows], both) for rows in (treated, control)]
    cate = mu1[len(x) :] - mu0[len(x) :]
    imputed_t = (y - mu0[: len(x)])[treated]
    imputed_c = (mu1[: len(x)] - y)[control]
    x_effect = 0.5 * (
        fit(x[treated], imputed_t, queries, classification=False)
        + fit(x[control], imputed_c, queries, classification=False)
    )
    return {
        "S": hi - lo,
        "T": cate,
        "X": x_effect,
        "DR": fit(x, doubly_robust_targets(x, t, y), queries, classification=False),
        "CausalForest": causal_forest(x, t, y, queries),
    }
