"""Run in the Superset image after ClickHouse marts are built."""

import json
import os

from superset import db
from superset.app import create_app


def render(title, slug, specs, warehouse):
    dash = db.session.query(Dashboard).filter_by(slug=slug).first()
    if dash:
        return
    dash = Dashboard(dashboard_title=title, slug=slug, published=True)
    db.session.add(dash)
    layout = {
        "DASHBOARD_VERSION_KEY": "v2",
        "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
        "GRID_ID": {"type": "GRID", "id": "GRID_ID", "parents": ["ROOT_ID"], "children": []},
    }
    for idx, (table, name, dimension, metric) in enumerate(specs):
        ds = (
            db.session.query(SqlaTable)
            .filter_by(table_name=table, database_id=warehouse.id, schema="retail")
            .first()
        )
        if not ds:
            ds = SqlaTable(table_name=table, database=warehouse, schema="retail")
            db.session.add(ds)
            db.session.flush()
            ds.fetch_metadata()
        params = dict(
            viz_type="table",
            datasource=f"{ds.id}__table",
            groupby=[dimension],
            metrics=[
                dict(expressionType="SQL", sqlExpression=metric, label=name, hasCustomLabel=True)
            ],
            row_limit=1000,
            order_desc=True,
            page_length=15,
            include_search=True,
            show_cell_bars=True,
        )
        if slug == "trends":
            params = dict(
                datasource=f"{ds.id}__table",
                viz_type="echarts_timeseries_line",
                x_axis=dimension,
                granularity_sqla=dimension,
                time_grain_sqla="P1D",
                time_range="No filter",
                metrics=params["metrics"],
                groupby=[],
                row_limit=1000,
                show_legend=False,
                x_axis_time_format="smart_date",
                y_axis_format=",.2f" if "BRL" in name else ",.0f",
                color_scheme="supersetColors",
                rich_tooltip=True,
                zoomable=True,
            )
        chart = Slice(
            slice_name=name,
            datasource_id=ds.id,
            datasource_type="table",
            viz_type=params["viz_type"],
            params=json.dumps(params),
        )
        db.session.add(chart)
        db.session.flush()
        dash.slices.append(chart)
        row = "ROW-" + str(idx // 2)
        key = "CHART-" + str(chart.id)
        if row not in layout:
            layout[row] = dict(
                type="ROW",
                id=row,
                children=[],
                parents=["ROOT_ID", "GRID_ID"],
                meta={"background": "BACKGROUND_TRANSPARENT"},
            )
            layout["GRID_ID"]["children"].append(row)
        layout[row]["children"].append(key)
        layout[key] = dict(
            type="CHART",
            id=key,
            children=[],
            parents=["ROOT_ID", "GRID_ID", row],
            meta=dict(chartId=chart.id, width=6, height=52, sliceName=name),
        )
    dash.position_json = json.dumps(layout)
    db.session.commit()


with create_app().app_context():
    from superset.connectors.sqla.models import SqlaTable
    from superset.models.core import Database
    from superset.models.dashboard import Dashboard
    from superset.models.slice import Slice

    warehouse = db.session.query(Database).filter_by(database_name="Retail").first()
    if not warehouse:
        warehouse = Database(database_name="Retail")
        warehouse.set_sqlalchemy_uri(
            "clickhousedb://retail:"
            + os.environ["CH_PASSWORD"]
            + "@"
            + os.getenv("CH_HOST", "clickhouse")
            + ":"
            + os.getenv("CH_PORT", "8123")
            + "/retail"
        )
        db.session.add(warehouse)
        db.session.commit()
    render(
        "Olist · Продажи",
        "commerce",
        [
            ("monthly", "GMV · BRL", "month", "sum(gmv)"),
            ("monthly", "Заказы", "month", "sum(orders)"),
            ("daily", "Покупатели в день", "day", "max(dau)"),
            ("rfm", "RFM · клиенты", "segment", "count()"),
        ],
        warehouse,
    )
    render(
        "Hillstrom · Реальный эксперимент",
        "campaign",
        [
            ("campaign", "Конверсия", "segment", "avg(conversion)"),
            ("campaign", "Средние покупки · USD", "segment", "avg(spend)"),
            ("campaign", "Посетили сайт", "segment", "sum(visit)"),
            ("campaign", "Покупатели", "segment", "sum(conversion)"),
        ],
        warehouse,
    )
    render(
        "Olist · Спрос",
        "demand",
        [
            ("inventory", "Прогноз за 7 дней", "product_id", "max(p7)"),
            ("inventory", "Целевой запас", "product_id", "max(target_stock)"),
            ("inventory", "Прогноз за 14 дней", "product_id", "max(p14)"),
            ("inventory", "Прогноз за 30 дней", "product_id", "max(p30)"),
        ],
        warehouse,
    )

    render(
        "Olist · Динамика",
        "trends",
        [
            ("monthly", "Динамика GMV · BRL", "month", "sum(gmv)"),
            ("monthly", "Средний чек · BRL", "month", "avg(aov)"),
            ("daily", "Заказы по дням", "day", "sum(orders)"),
            ("daily", "Покупатели за 30 дней", "day", "max(mau)"),
        ],
        warehouse,
    )
