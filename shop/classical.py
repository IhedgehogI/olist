"""Optional CPU-only reference methods, excluded from the CUDA workflow."""

import pandas as pd


def references(series, h=30):
    from prophet import Prophet
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    sarima = SARIMAX(series, order=(1, 0, 1), seasonal_order=(1, 0, 0, 7)).fit(disp=False)
    model = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)
    model.add_country_holidays(country_name="BR")
    model.fit(pd.DataFrame({"ds": series.index, "y": series.values}))
    future = model.make_future_dataframe(periods=h, include_history=False)
    return {
        "SARIMA": sarima.forecast(h).to_numpy().clip(0),
        "Prophet": model.predict(future).yhat.to_numpy().clip(0),
    }
