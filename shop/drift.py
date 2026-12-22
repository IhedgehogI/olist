import json
import os

os.environ["DO_NOT_TRACK"] = "1"
os.environ["EVIDENTLY_DO_NOT_TRACK"] = "1"
import pandas as pd
from scipy.stats import ks_2samp

from .common import GOLD, OUT, write
from .storage import parquet


def run():
    d = pd.read_parquet(GOLD / "risk.parquet")
    ref = pd.read_parquet(GOLD / "reference.parquet")
    fields = ["recency", "frequency", "monetary", "units"]
    ks = {k: ks_2samp(ref[k], d[k]).statistic for k in fields}
    pred_file = GOLD / "prior_scores.parquet"
    cutoff = str(d.cutoff.iloc[0])
    stats = {"ks": ks, "asof": cutoff, "prediction_ks": None, "delta_brier": None, "flag": False}
    if (
        not pred_file.exists()
        or pd.read_parquet(pred_file, columns=["cutoff"]).cutoff.iloc[0] >= d.cutoff.iloc[0]
    ):
        pred_file = GOLD / "policy_scores.parquet"
    if pred_file.exists():
        prior = pd.read_parquet(pred_file)
        if prior.cutoff.iloc[0] < d.cutoff.iloc[0]:
            stats["prediction_ks"] = float(ks_2samp(prior.risk, d.risk).statistic)
            stats["delta_brier"] = float(
                ((d.y - d.risk) ** 2).mean() - ((prior.y - prior.risk) ** 2).mean()
            )
        elif (OUT / "drift.json").exists():
            prev = json.loads((OUT / "drift.json").read_text())
            if prev.get("asof") == cutoff:
                stats.update({k: prev.get(k) for k in ["prediction_ks", "delta_brier"]})
    stats["flag"] = bool(
        max(ks.values()) > 0.15
        or (stats["prediction_ks"] or 0) > 0.12
        or (stats["delta_brier"] or 0) > 0.01
    )
    if os.getenv("EVIDENTLY") == "1":
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref[fields], current_data=d[fields])
        report.save_html(str(OUT / "drift.html"))
    parquet(d[["uid", "cutoff", "risk", "y"]], GOLD / "prior_scores.parquet")
    write(OUT / "drift.json", stats)
    if stats["flag"] and os.getenv("ALERT_URL"):
        import httpx

        httpx.post(os.environ["ALERT_URL"], json=stats, timeout=10).raise_for_status()


if __name__ == "__main__":
    run()
