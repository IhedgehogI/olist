import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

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


def write(path: str | Path, obj: object) -> None:
    """Commit JSON atomically. Concurrent writers never share a staging file."""
    path = Path(path)
    payload = json.dumps(
        obj,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
        default=lambda value: value.item() if isinstance(value, np.generic) else str(value),
    )
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as staged:
        tmp = Path(staged.name)
    try:
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def group(uid: str | int, experiment: str = "offer-1") -> int:
    return hashlib.sha256(f"{experiment}:{uid}".encode()).digest()[0] % 2


def gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA CUDA required. No CPU fallback.")
    torch.manual_seed(SEED)
    torch.cuda.set_device(0)
    return torch.device("cuda:0")
