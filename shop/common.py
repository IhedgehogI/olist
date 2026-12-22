import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.getenv("DATA_DIR", "data"))
OUT = Path(os.getenv("REPORT_DIR", "reports"))
GOLD = ROOT / "gold"
for folder in (ROOT, OUT, GOLD):
    folder.mkdir(exist_ok=True, parents=True)
SEED = 73
ASOF = pd.Timestamp(os.getenv("ASOF", "2018-08-01"))
END = pd.Timestamp("2018-09-01")


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
            allow_nan=False,
        )
    )
    tmp.replace(path)


def group(uid, experiment="offer-1"):
    return hashlib.sha256(f"{experiment}:{uid}".encode()).digest()[0] % 2


def gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA CUDA required. No CPU fallback.")
    torch.manual_seed(SEED)
    torch.cuda.set_device(0)
    return torch.device("cuda:0")
