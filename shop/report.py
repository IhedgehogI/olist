"""Rebuild the local technical and business report from measured results."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .common import GOLD, OUT, write


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def table(rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def model_rows(results: dict, columns: tuple[str, ...], precision: int) -> str:
    return table(
        [
            [name, *(f"{metrics[column]:.{precision}f}" for column in columns)]
            for name, metrics in results.items()
        ]
    )


def chart(monthly, curves):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as tick

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.1), dpi=150)
    fig.subplots_adjust(left=0.07, right=0.978, top=0.8, bottom=0.16, wspace=0.26)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#E3E9EF")
        ax.tick_params(length=0, pad=7, colors="#475768", labelsize=9)
        ax.set_axisbelow(True)
    sales = monthly[monthly.month.between("2017-01-01", "2018-07-01")]
    x = np.arange(len(sales))
    a, b = axes
    a.set_title(
        "Оборот доставленных заказов",
        loc="left",
        fontsize=14,
        color="#132E44",
        pad=25,
        weight="bold",
    )
    a.text(
        0,
        1.045,
        "Olist   /   млн BRL без доставки",
        transform=a.transAxes,
        color="#475768",
        fontsize=10,
    )
    a.bar(x, sales.gmv / 1e6, color="#11766B")
    a.set_xticks(x[::3], [m.strftime("%m.%y") for m in sales.month[::3]])
    b.set_title("Кривая Qini", loc="left", fontsize=14, color="#132E44", pad=25, weight="bold")
    b.text(
        0,
        1.045,
        "Hillstrom   /   прирост сверх случайного отбора",
        transform=b.transAxes,
        color="#475768",
        fontsize=10,
    )
    for (name, d), color in zip(
        curves.items(), ["#00695C", "#8E4D9A", "#B4551C", "#205BB4", "#637081"], strict=True
    ):
        b.plot(
            d.fraction,
            (d.qini - d.fraction * d.qini.iloc[-1]).rolling(12, min_periods=1).mean(),
            label=name,
            color=color,
            lw=1.7,
        )
    b.axhline(0, c="#6C7C88", lw=0.8)
    b.xaxis.set_major_formatter(tick.PercentFormatter(1))
    b.set_xlim(0, 1)
    b.legend(
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.27),
        fontsize=8,
        frameon=False,
        handlelength=1.3,
        columnspacing=1.2,
    )
    fig.savefig(OUT / "overview.png", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def run():
    feedback = read("feedback_model")
    sales = read("quality")["sales"]
    risk, ab, fc, rec, biz, drift = map(
        read, ["churn", "uplift", "forecast", "recommendations", "business", "drift"]
    )
    monthly = pd.read_parquet(GOLD / "monthly.parquet")
    daily = pd.read_parquet(GOLD / "daily.parquet")
    full = daily[daily.day.between("2017-01-01", "2018-07-31")]
    weekdays = full.groupby(full.day.dt.dayofweek).orders.mean()
    names = ["понедельник", "вторник", "среду", "четверг", "пятницу", "субботу", "воскресенье"]
    peak = full.loc[full.orders.idxmax()]
    trend = monthly.set_index("month").gmv
    growth = trend.loc["2018-07-01"] / trend.loc["2017-07-01"] - 1
    funnel = pd.read_parquet(GOLD / "funnel.parquet").sum(numeric_only=True)
    write(
        OUT / "seasonality.json",
        dict(
            period=["2017-01-01", "2018-07-31"],
            july_gmv_yoy=growth,
            mean_delivered_orders_by_weekday=weekdays.to_dict(),
            peak_day=str(peak.day.date()),
            peak_orders=peak.orders,
            daily_median=full.orders.median(),
            funnel=funnel.to_dict(),
        ),
    )
    rfm = pd.read_parquet(GOLD / "rfm.parquet")
    users = len(rfm)
    repeated = int((rfm.frequency > 1).sum())
    gmv = sales["gmv"]
    write(
        OUT / "economics.json",
        dict(
            gmv_brl=gmv,
            observed_gmv_per_buyer_brl=gmv / users,
            hillstrom_incremental_sales_per_contact_usd=ab["stats"]["sales_per_person"],
            profit=None,
            romi=None,
            cac=None,
            reason="Cost, commission and margin were not observed",
        ),
    )
    curves = {k: pd.read_csv(OUT / f"curve_{k}.csv") for k in ab["learners"]}
    chart(monthly, curves)
    churn_rows = model_rows(
        risk["metrics"],
        ("roc_auc", "pr_auc", "return_ap", "precision", "recall", "f1", "brier", "threshold"),
        5,
    )
    model = risk["winner"]
    conf = risk["metrics"][model]["confusion"]
    u = ab["stats"]
    uplift_rows = model_rows(
        ab["learners"], ("auuc", "qini_auc", "k", "uplift_at_k", "incremental_sales"), 4
    )
    forecast_rows = table(
        [
            [h, n, *[f"{v[-1][k]:.4f}" for k in ("mae", "rmse", "wape", "smape", "bias")]]
            for h, models in fc["folds"].items()
            for n, v in models.items()
        ]
    )
    chosen = ab["learners"][ab["winner"]]
    selected_ci = chosen.get("sales_ci_per_person")
    selected_note = ""
    if selected_ci:
        lo, hi = selected_ci
        selected_note = f"На выбранном сегменте 95% интервал изменения оборота на человека составил [{lo:.2f}, {hi:.2f}] USD."
        if lo <= 0 <= hi:
            selected_note += " Интервал включает ноль. Рост оборота при выбранной политике отбора не подтверждён."
    r = rec["metrics"]
    events = pd.read_parquet(GOLD / "events_daily.parquet")
    observed = events[events.version == "olist"]
    if round(observed.amount.sum(), 2) != gmv:
        raise ValueError("Event GMV mismatch")
    observed.sort_values("day").to_csv(OUT / "events.csv", index=False)
    context = dict(
        users=users,
        repeated=repeated,
        sales=sales,
        gmv=gmv,
        best_day=names[weekdays.idxmax()],
        slow_day=names[weekdays.idxmin()],
        best_mean=weekdays.max(),
        slow_mean=weekdays.min(),
        peak_day=peak.day.date(),
        peak_orders=int(peak.orders),
        median_orders=full.orders.median(),
        growth=growth,
        funnel=funnel.astype(int).to_dict(),
        buyer_days=int(observed.purchase.sum()),
        risk=risk,
        model=model,
        conf=conf,
        total_returns=sum(conf[0]),
        churn_rows=churn_rows,
        top_feature=max(risk["shap_mean_abs"], key=risk["shap_mean_abs"].get),
        feedback=feedback,
        experiment=ab,
        stats=u,
        largest_imbalance=max(map(abs, u["smd"].values())),
        uplift_rows=uplift_rows,
        chosen=chosen,
        selected_note=selected_note,
        business=biz,
        forecast=fc,
        forecast_rows=forecast_rows,
        last_month=fc["folds"]["30"][fc["winner"]][-1],
        recommendations=rec,
        ranking=r,
        drift=drift,
    )
    (OUT / "EXPERIMENTS.md").write_text(render(context), encoding="utf-8")


def render(context: dict) -> str:
    """Fail loudly on missing metrics instead of producing empty cells."""
    env = Environment(
        loader=FileSystemLoader(Path(__file__).parent / "templates"),
        undefined=StrictUndefined,
        keep_trailing_newline=True,
        autoescape=False,
    )
    env.filters["fmt"] = lambda value, spec: format(value, spec).replace(",", " ")
    return env.get_template("experiments.md.j2").render(context)


if __name__ == "__main__":
    run()
