"""Rebuild the local technical and business report from measured results."""

import json

import numpy as np
import pandas as pd

from .common import GOLD, OUT, write


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def table(rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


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
        curves.items(), ["#00695C", "#8E4D9A", "#B4551C", "#205BB4", "#637081"]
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
    churn_rows = table(
        [
            [
                n,
                *[
                    f"{v[k]:.5f}"
                    for k in (
                        "roc_auc",
                        "pr_auc",
                        "return_ap",
                        "precision",
                        "recall",
                        "f1",
                        "brier",
                        "threshold",
                    )
                ],
            ]
            for n, v in risk["metrics"].items()
        ]
    )
    model = risk["winner"]
    conf = risk["metrics"][model]["confusion"]
    u = ab["stats"]
    uplift_rows = table(
        [
            [
                n,
                *[
                    f"{float(v[k]):.4f}"
                    for k in ("auuc", "qini_auc", "k", "uplift_at_k", "incremental_sales")
                ],
            ]
            for n, v in ab["learners"].items()
        ]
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
    text = f"""# Olist · Результаты локального прогона

**Повторные продажи редки.** Из {users:,} покупателей с доставкой только {repeated:,} ({repeated / users:.2%}) оформили больше одного доставленного заказа. Высокий F1 по неактивности ожидаем даже при слабом ранжировании. Для Olist нужен собственный рандомизированный пилот.

![Динамика продаж и сравнение uplift-моделей](overview.png)

На графике слева показаны полные месяцы с января 2017 по июль 2018. Справа показано сглаживание по 12 точкам. Таблицы ниже рассчитаны без сглаживания.

## Реальные заказы Olist

Доставка подтверждена у {sales["orders"]:,} заказов, {sales["rows"]:,} позиций. Даты покупки с {sales["min"][:10]} по {sales["max"][:10]}. Август 2018 обрывается досрочно. GMV составил {gmv:,.2f} BRL, AOV — {gmv / sales["orders"]:.2f} BRL. Заказов на покупателя — {sales["orders"] / users:.3f}. Для каждого заказа учитывается стоимость товаров без фрахта.

Подробности доступны в [помесячной витрине](monthly.csv), [когортах](cohorts.csv), [воронке](funnel.csv) и [профиле источников](quality.json).

### Динамика и воронка

За полные месяцы с января 2017 по июль 2018 в среднем за день больше всего заказов пришлось на {names[weekdays.idxmax()]} ({weekdays.max():.0f}), меньше всего на {names[weekdays.idxmin()]} ({weekdays.min():.0f}). Пик {peak.day.date()} составил {int(peak.orders)} заказов при медиане {full.orders.median():.0f}. Это повод отдельно проверить календарный эффект. Сведений о конкретной акции нет. В июле 2018 оборот изменился на {growth:+.1%} год к году.

За весь период до 1 сентября 2018 оформлено {int(funnel.placed)} заказов. Из них прошли подтверждение {int(funnel.approved)}, передачу перевозчику {int(funnel.shipped)} и всю цепочку до вручения {int(funnel.delivered)}. Требование заполненных промежуточных дат может исключать доставленные заказы из последней ступени. [Агрегаты для проверки](seasonality.json).

## Отток · {risk["cutoff"][:10]}

Устройство — {risk["device"]}. Обучение на {risk["train"]:,} строках, тест на {risk["n"]:,} клиентах. Цель — отсутствие нового заказа с товарной строкой в следующие 30 дней. В тесте доля неактивных {risk["baseline"]:.3%}. Постоянный прогноз с частотой тестовой выборки дал бы Brier {risk["baseline"] * (1 - risk["baseline"]):.6f}. Это ретроспективный ориентир. Случайный порядок для возвратов даёт AP около {1 - risk["baseline"]:.4f}.

| Модель | ROC-AUC | AP оттока | AP возврата | Precision | Recall | F1 | Brier | Порог |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{churn_rows}

На отдельном периоде выбора порога минимальные затраты показала **{model}**. Стоимость ложного сигнала принята за 100 единиц, пропуска оттока за 1. Из {sum(conf[0])} фактически вернувшихся модель отнесла к неактивным {conf[0][1]}. Способность распознать возврат при этом пороге ограничена. SHAP вычислен для CatBoost, 512 примеров и 16 фоновых наблюдений. Самый заметный признак на этой выборке — {max(risk["shap_mean_abs"], key=lambda k: float(risk["shap_mean_abs"][k]))}. [Разбор ошибок по штатам](errors.csv) и [параметры](churn.json).

### Проверка обратной связи

Из событий Spark восстановлены метки повторного заказа, который впоследствии доставили. В контрольном периоде таких покупателей {feedback["observed"]} из {feedback["test"]:,}. Отдельная логистическая регрессия на GPU обучена на {feedback["train"]:,} исторических строках. ROC-AUC равен {feedback["roc_auc"]:.3f}, AP возврата {feedback["pr_auc"]:.4f}. Основная модель оттока учитывает также попытки заказа, которые впоследствии были отменены. Из-за обрыва истории в августе оба результата требуют повторной проверки на полном окне. [Расчёт](feedback_model.json).

## Реальный эксперимент Hillstrom · две недели

[Автор исследования](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) описывает три случайно назначенные группы. [Сводка по всем 64 000 участникам](arms.csv). Основное сравнение в этом проекте — Mens E-Mail против No E-Mail. Womens E-Mail приводится отдельно. У этих данных нет общего ключа клиента с Olist.

Проверяем, повышает ли письмо вероятность покупки. Посещения и сумма покупок — дополнительные показатели. В основную проверку вошли {u["treatment"]} человек в тесте и {u["control"]} в контроле. SRM p = {u["srm_p"]:.3f}, для трёх групп p = {u["srm_three_arms"]:.3f}. Максимум |SMD| до воздействия равен {max(map(abs, u["smd"].values())):.3f}. A/A — повторное разбиение фактической контрольной группы по хешу строки, Welch p = {u["aa"]["welch_p"]:.3f}. При базовой конверсии контроля, двустороннем α = 5% и мощности 80% для +1 п.п. нужно {u["n_per_arm_1pp"]} на группу. MDE при фактическом размере ≈ {100 * u["mde"]:.3f} п.п., мощность для +1 п.п. {u["power_1pp"]:.1%}. Это ретроспективная оценка.

ATE {100 * u["ate"]:.3f} п.п., 95% bootstrap-интервал [{100 * u["ate_ci"][0]:.3f}, {100 * u["ate_ci"][1]:.3f}] п.п. на 500 перевыборках. CUPED с историческими расходами даёт {100 * u["cuped"]:.3f} п.п., Welch p = {u["welch_p"]:.3g}. Для исходной бинарной конверсии Манна — Уитни p = {u["mw_p"]:.3g}.

| Метод | AUUC | Qini AUC | Доля K | Uplift@K | Прирост продаж USD на тесте |
|---|---:|---:|---:|---:|---:|
{uplift_rows}

При ограничении в 10 тысяч контактов на полную выборку метод и долю выбрали по дополнительным продажам валидационного среза. Победитель — {ab["winner"]}, доля {chosen["k"]:.0%}. На тесте это {chosen["contacts"]} участников из {ab["test"]}. AUUC и Qini рассчитаны в единицах дополнительных конверсий, интегрирование по доле аудитории. [Результаты и интервалы](uplift.json). Метрика на небольшом отобранном сегменте чувствительна к нескольким дорогим заказам. Перед применением проверьте политику отбора в новом эксперименте.

{selected_note}

## Экономический эффект

По всем участникам сравнения в Hillstrom дополнительный оборот на назначенное письмо составил **{u["sales_per_person"]:.3f} USD** с 95% интервалом [{u["sales_ci"][0]:.3f}, {u["sales_ci"][1]:.3f}]. Для маржинальности m и цены контакта c оценка прибыли на N адресатов равна N × ({u["sales_per_person"]:.3f} × m − c). Для положительного вклада стоимость контакта должна быть ниже произведения маржинальности и прироста оборота. Маржинальность, CAC, фактическая прибыль и ROMI в выгрузках отсутствуют.

В Olist исторический GMV на покупателя составил {gmv / users:.2f} BRL. Это приближение накопленной ценности через покупки без прогноза будущих транзакций. Комиссию площадки и чистую выручку определить нельзя. [Экономические показатели](economics.json). Передано в Spark {int(observed.purchase.sum())} покупательских активностей на уровне покупатель–день. [Дневные события](events.csv). Выдача Olist доступна для просмотра. Разрешённых отправок — {biz["sent"]}. Складские остатки и локальный CATE отсутствуют.

## Спрос и запасы

Прогноз по 128 ходовым SKU. Целевая величина — число заказанных единиц по дате покупки, включая последующие отмены. Признаки спроса и рекомендаций не используют итоговый статус доставки. Первый блок определяет модель по 30-дневному WAPE, второй калибрует интервалы, третий проверяет. Модель для запасов — {fc["winner"]}. Покрытие интервалов суммарного спроса за 7, 14 и 30 дней составило {fc["coverage"]["7"]:.1%}, {fc["coverage"]["14"]:.1%} и {fc["coverage"]["30"]:.1%}. Ошибки ниже рассчитаны по паре товар–день на последнем блоке. WAPE, SMAPE и смещение даны в долях. На разреженном спросе WAPE может превышать единицу.

| Дни | Модель | MAE | RMSE | WAPE | SMAPE | Смещение |
|---:|---|---:|---:|---:|---:|---:|
{forecast_rows}

В последнем блоке WAPE выбранной модели за 30 дней равен {fc["folds"]["30"][fc["winner"]][-1]["wape"]:.1%}, суммарное смещение {fc["folds"]["30"][fc["winner"]][-1]["bias"]:+.1%}. При такой ошибке автоматический заказ товара слишком рискован. Для следующей проверки стоит агрегировать спрос до товарных категорий и оценить стоимость дефицита и избытка.

Фактических остатков, плана скидок и промо в исходных данных нет. Верхняя граница на 14 дней служит целевым запасом. Дозаказ и доступное количество остаются пустыми до получения складского среза. [Прогноз SKU](inventory.csv) и [все окна](forecast.json).

## Рекомендации

На {r["n"]} отложенных парах из корзин внутри каталога из {rec["catalog"]} товаров, K = {r["k"]}. Precision {r["precision"]:.3f}, Recall {r["recall"]:.3f}, NDCG {r["ndcg"]:.3f}, MAP {r["map"]:.3f}, Coverage {r["coverage"]:.3f}, доля пар разных категорий {r["diversity"]:.3f}. Измеряется дополнение корзины до проверки запасов. Порядок строк заказа служит приближением порядка выбора товара. Эти данные не позволяют судить о влиянии на CTR или повторные продажи.

## Проверка и решение

Сигнал дрейфа — {"есть" if drift["flag"] else "отсутствует"}. [Сравнение распределений](drift.json). [Итоговая версия и режим выдачи](business.json). Рекомендую сохранить ручной контроль запасов и проверить маржинальный эффект и отписки на настоящем рандомизированном пилоте до любых бизнес-решений.
"""
    (OUT / "EXPERIMENTS.md").write_text(text)


if __name__ == "__main__":
    run()
