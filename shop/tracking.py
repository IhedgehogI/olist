"""MLflow integration imported only by the release and rollback commands."""

import json
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.pyfunc import PythonModel

from .policy import lookup


class OfferModel(PythonModel):
    def load_context(self, context):
        self.bundle = json.loads(Path(context.artifacts["bundle"]).read_text())

    def predict(self, context, model_input, params=None):
        return pd.DataFrame([lookup(self.bundle, x) for x in model_input.uid])


def set_champion(version: int) -> None:
    mlflow.MlflowClient().set_registered_model_alias("OlistOffers", "champion", version)


def register_candidate(dest: Path, report: dict, reports: Path) -> int:
    version = dest.name
    metrics = report["metrics"][report["winner"]]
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
            path = reports / f"{name}.json"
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
        return int(record.version)
