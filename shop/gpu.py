"""Shared CUDA primitives. This module has no training-pipeline dependencies."""

from pathlib import Path

import numpy as np
import torch

from .storage import staged_file


def save_checkpoint(state: dict, destination: Path) -> None:
    with staged_file(destination) as path, path.open("wb") as handle:
        torch.save(state, handle)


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
