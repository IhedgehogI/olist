import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

from .common import GOLD, OUT, ROOT, group, write

STORE = ROOT / "registry"


def allocate(a, inventory, budget=0.0):
    """Unverified items are previews only. Never use another merchant's CATE."""
    balance = inventory.set_index("product_id").available.to_dict()
    verified = inventory.stock.notna().any()
    offers = {}
    a = a.assign(priority=a.net * a.risk)
    for row in a.sort_values(["priority", "uid"], ascending=[False, True]).itertuples():
        products = [p for p in row.products if not verified or balance.get(p, 0) > 0]
        eligible = bool(
            verified and products and row.net > 0 and row.cost_brl <= budget and budget > 0
        )
        arm = group(row.uid) if eligible else None
        send = eligible and arm == 1
        if send:
            balance[products[0]] -= 1
            budget -= row.cost_brl
        offers[row.uid] = dict(
            risk=row.risk,
            cate=None if pd.isna(row.cate) else row.cate,
            arm=arm,
            eligible=eligible,
            communicate=send,
            products=products,
            stock_verified=bool(verified),
            net_brl=float(row.net) if send else None,
        )
    return offers


def register():
    report = json.loads((OUT / "churn.json").read_text())
    metrics = report["metrics"][report["winner"]]
    if not (metrics["roc_auc"] >= 0.5 and metrics["brier"] < 0.04):
        raise ValueError("quality gate failed")
    audience = pd.read_parquet(GOLD / "offers.parquet")
    inventory = pd.read_parquet(GOLD / "inventory.parquet")
    if audience.uid.duplicated().any() or not audience.risk.between(0, 1).all():
        raise ValueError("invalid scores")
    offers = allocate(audience, inventory, float(os.getenv("BUDGET_BRL", "0")))
    popular = json.loads((GOLD / "popular.json").read_text())
    bundle = dict(offers=offers, popular=popular, metrics=metrics, asof=report["cutoff"])
    bundle["model_digest"] = hashlib.sha256(
        (ROOT / "scorer.pt").read_bytes() + (ROOT / "catboost.cbm").read_bytes()
    ).hexdigest()
    version = hashlib.sha256(json.dumps(bundle, sort_keys=True).encode()).hexdigest()[:16]
    state = read_state()
    current = state.get("champion")
    if current == version:
        return
    dest = STORE / version
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "bundle.json", bundle)
    for name in ("catboost.cbm", "scorer.pt"):
        tmp = dest / (name + ".tmp")
        shutil.copyfile(ROOT / name, tmp)
        tmp.replace(dest / name)
    old = json.loads((STORE / current / "bundle.json").read_text())["metrics"] if current else None
    improve = not old or (
        metrics["brier"] <= old["brier"] + 0.001 and metrics["roc_auc"] >= old["roc_auc"] - 0.01
    )
    if (OUT / "drift.json").exists():
        drift = json.loads((OUT / "drift.json").read_text())
        if drift.get("asof") == report["cutoff"] and drift.get("flag"):
            improve = False
    state.update(challenger=version)
    if improve:
        state.update(previous=current, champion=version)
    if os.getenv("MLFLOW_TRACKING_URI"):
        import mlflow

        mlflow.set_experiment("olist")
        with mlflow.start_run() as run:
            mlflow.log_params(
                {"version": version, "cutoff": report["cutoff"], "algorithm": report["winner"]}
            )
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
            # Log only metrics produced before this release. The business report is built later.
            for name in (
                "churn",
                "drift",
                "forecast",
                "recommendations",
                "uplift",
                "feedback_model",
                "quality",
                "expectations",
            ):
                path = OUT / f"{name}.json"
                if path.exists():
                    mlflow.log_artifact(str(path), "reports")
            for name in ("olist.zip.dvc", "hillstrom.dvc"):
                if Path(name).exists():
                    mlflow.log_artifact(name, "inputs")
            mlflow.log_params(
                {
                    "device": report["device"],
                    "train_rows": report["train"],
                    "optuna": report["params"],
                }
            )
            mlflow.log_artifacts(str(dest), "snapshot")
            mlflow.pyfunc.log_model(
                "offers",
                python_model=OfferModel(),
                input_example=pd.DataFrame({"uid": ["cold-start"]}),
                artifacts={"bundle": str(dest / "bundle.json")},
                pip_requirements=["pandas==2.2.3", "mlflow==2.22.0"],
                code_paths=["shop"],
            )
            record = mlflow.register_model(f"runs:/{run.info.run_id}/offers", "OlistOffers")
            client = mlflow.MlflowClient()
            client.set_registered_model_alias("OlistOffers", "challenger", record.version)
            state.setdefault("mlflow", {})[version] = record.version
            if improve:
                client.set_registered_model_alias("OlistOffers", "champion", record.version)
    write(STORE / "state.json", state)
    write(
        OUT / "business.json",
        {
            "source": "Olist",
            "stock_verified": bool(inventory.stock.notna().any()),
            "local_experiment": bool(audience.cate.notna().any()),
            "version": version,
            "sent": sum(r["communicate"] for r in offers.values()),
            "expected_net_brl": sum(r["net_brl"] or 0 for r in offers.values())
            if audience.cate.notna().any()
            else None,
            "promoted": improve,
        },
    )


def read_state():
    path = STORE / "state.json"
    return json.loads(path.read_text()) if path.exists() else {}


def rollback():
    state = read_state()
    if not state.get("previous"):
        raise ValueError("no previous champion")
    state["champion"], state["previous"] = state["previous"], state["champion"]
    if os.getenv("MLFLOW_TRACKING_URI"):
        import mlflow

        mlflow.MlflowClient().set_registered_model_alias(
            "OlistOffers", "champion", state["mlflow"][state["champion"]]
        )
    write(STORE / "state.json", state)


def lookup(bundle, uid):
    return bundle["offers"].get(
        uid,
        dict(
            risk=None,
            cate=None,
            arm=None,
            stock_verified=False,
            eligible=False,
            communicate=False,
            products=bundle["popular"],
            net_brl=None,
        ),
    )


if os.getenv("MLFLOW_TRACKING_URI"):
    from mlflow.pyfunc import PythonModel

    class OfferModel(PythonModel):
        def load_context(self, context):
            self.bundle = json.loads(Path(context.artifacts["bundle"]).read_text())

        def predict(self, context, model_input, params=None):
            return pd.DataFrame([lookup(self.bundle, x) for x in model_input.uid])


if __name__ == "__main__":
    rollback() if "rollback" in sys.argv else register()
