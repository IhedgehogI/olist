"""Offline Swagger UI with a live example on real pre-cutoff features."""

import json
from pathlib import Path

import pandas as pd
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .common import GOLD, OUT


def configure(app):
    app.mount("/swagger", StaticFiles(directory=Path(__file__).parent / "swagger"), name="swagger")

    @app.get("/", include_in_schema=False)
    async def home():
        return RedirectResponse("/docs")

    @app.get("/docs", include_in_schema=False)
    async def docs():
        return get_swagger_ui_html(
            openapi_url="/openapi.json",
            title="Olist · API",
            swagger_js_url="/swagger/swagger-ui-bundle.js",
            swagger_css_url="/swagger/swagger-ui.css",
            swagger_favicon_url="/swagger/favicon-32x32.png",
            swagger_ui_parameters={
                "validatorUrl": None,
                "defaultModelsExpandDepth": -1,
                "displayRequestDuration": True,
            },
        )

    @app.get("/results", tags=["Аналитика"], summary="Показатели заказов и моделей")
    async def results():
        return {
            name: json.loads(path.read_text())
            for name in [
                "quality",
                "churn",
                "uplift",
                "forecast",
                "recommendations",
                "business",
                "drift",
                "feedback_model",
            ]
            if (path := OUT / f"{name}.json").exists()
        }

    @app.get("/overview.png", include_in_schema=False)
    async def overview():
        return FileResponse(OUT / "overview.png")

    base = app.openapi

    def spec():
        data = base()
        if not (GOLD / "risk.parquet").exists():
            return data
        example = pd.read_parquet(GOLD / "risk.parquet").iloc[0]
        props = data["components"]["schemas"]["Features"]
        props["example"] = example[list(props["properties"])].to_dict()
        routes = data["paths"]
        routes["/offers/{uid}"]["get"]["parameters"][0]["example"] = example.uid
        routes["/batch"]["post"]["requestBody"]["content"]["application/json"]["example"] = [
            example.uid
        ]
        data["info"]["description"] = (
            "Откройте **POST /score**, нажмите **Try it out** и **Execute**, чтобы получить прогноз на GPU. "
            "Пример заполнен признаками покупателя Olist. В **GET /offers/{uid}** доступна выдача для этого же клиента.\n\n"
            "[Метрики и результаты](/results) · [Продажи Olist и Qini Hillstrom](/overview.png)\n\n"
            "Без подтверждённых остатков и эффекта кампании у Olist предложения доступны только для просмотра."
        )
        return data

    app.openapi = spec
