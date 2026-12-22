import json
import tempfile

import torch


def predict(model, x, as_tensor=False):
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        model.save_model(f.name, format="json")
        data = json.load(f)
    z = torch.as_tensor(x, device="cuda", dtype=torch.float32)
    out = torch.zeros(len(z), device="cuda")
    for tree in data["oblivious_trees"]:
        idx = torch.zeros_like(out, dtype=torch.long)
        for bit, s in enumerate(tree["splits"] or []):
            idx += (z[:, s["float_feature_index"]] > s["border"]).long() << bit
        out += torch.tensor(tree["leaf_values"], device="cuda")[idx]
    scale, bias = data["scale_and_bias"]
    scores = out * scale + bias[0]
    return scores if as_tensor else scores.cpu().numpy()
