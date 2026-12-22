from functools import lru_cache

import torch
from catboost import CatBoostClassifier

from .contracts import FEATURES
from .gpu import light_predict, tensor
from .registry import STORE


@lru_cache(maxsize=2)
def load(version):
    path = STORE / version
    model = torch.load(path / "scorer.pt", weights_only=True, map_location="cuda:0")
    if model["name"] == "CatBoost":
        model["cat"] = CatBoostClassifier().load_model(str(path / "catboost.cbm"))
    return model


def linear(x, params):
    return (
        (((x - params["mean"]) / params["std"]) @ params["weights"] + params["bias"])
        .flatten()
        .sigmoid()
    )


@torch.inference_mode()
def score(version, features):
    model = load(version)
    state = model["state"]
    data = features[FEATURES].to_numpy()
    x = tensor(data)
    if model["name"] == "RandomForest":
        trees = len(state["prob"])
        rows = torch.arange(trees, device="cuda")[:, None]
        node = torch.zeros((trees, len(x)), device="cuda", dtype=torch.long)
        samples = torch.arange(len(x), device="cuda")
        for columns, borders in state["levels"]:
            left = x[samples, columns[rows, node]] <= borders[rows, node]
            node = 2 * node + left.long()
        prob = state["prob"][rows, node].mean(0)
    elif model["name"] == "Logistic":
        prob = linear(x, state)
    elif model["name"] == "LightGBM":
        prob = tensor(light_predict(state["trees"], data))
    else:
        prob = tensor(model["cat"].predict_proba(data, task_type="GPU")[:, 1])
    logits = torch.logit(prob.clamp(1e-7, 1 - 1e-7))
    return linear(logits[:, None], state["calibration"]).cpu().numpy()
