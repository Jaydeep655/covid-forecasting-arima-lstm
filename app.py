"""COVID-19 case forecasting: ARIMA(5,1,0) vs LSTM.

Run: streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from forecasting import WINDOW, fit_arima, fit_lstm, scores, smooth

torch.set_num_threads(2)
st.set_page_config(page_title="COVID-19 Forecaster", page_icon="📈", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(Path(__file__).parent / "cases.csv.gz", parse_dates=["date"])


@st.cache_data(show_spinner=False, max_entries=200)
def run_models(train, horizon):
    return fit_arima(train, horizon), fit_lstm(train, horizon)


st.title("📈 COVID-19 Case Forecasting: ARIMA vs LSTM")
st.caption("Both models see only the days before the forecast start, then are scored against what actually happened.")

df = load_data()
with st.sidebar:
    source = st.radio("Data source", sorted(df["source"].unique(), reverse=True))
    data = df[df["source"] == source]
    countries = sorted(data["country"].unique())
    country = st.selectbox("Country", countries, index=countries.index("India"))
    horizon = st.slider("Forecast horizon (days)", 7, 30, 14)

series = smooth(data[data["country"] == country].set_index("date")["new_cases"])
first = (series.index[0] + pd.Timedelta(days=120)).date()
last = (series.index[-1] - pd.Timedelta(days=horizon)).date()
with st.sidebar:
    start = st.slider("Forecast start", first, last, min(max(pd.Timestamp("2022-02-01").date(), first), last))

st.subheader(f"{country}: daily new cases (7-day average)")
st.line_chart(series.rename("New cases"), height=240)

if st.button("Run forecasts", type="primary"):
    train = series[series.index < pd.Timestamp(start)]
    actual = series[series.index >= pd.Timestamp(start)].iloc[:horizon]
    with st.spinner("Fitting ARIMA and training the LSTM..."):
        arima, lstm = run_models(train, horizon)
    result = pd.DataFrame({"Actual": actual.to_numpy(), "ARIMA": arima, "LSTM": lstm}, index=actual.index)

    st.subheader(f"{horizon}-day forecast from {start:%d %b %Y}")
    st.line_chart(result, height=320)
    table = pd.DataFrame({m: scores(result["Actual"], result[m]) for m in ("ARIMA", "LSTM")}).T
    left, right = st.columns(2)
    left.markdown("**Error on the held-out days (lower is better)**")
    left.dataframe(table.style.format("{:,.0f}"), use_container_width=True)
    left.markdown(f"Lower MAE for this window: **{table['MAE'].idxmin()}**")
    right.markdown("**Daily values**")
    right.dataframe(result.rename(index=lambda d: d.strftime("%d %b %Y")).style.format("{:,.0f}"),
                    use_container_width=True)

with st.expander("How it works"):
    st.markdown(f"""
- **Data:** daily cases to 9 March 2023, when Johns Hopkins stopped collecting. Smoothed with a 7-day average.
- **ARIMA(5,1,0):** fitted on the smoothed series with statsmodels.
- **LSTM:** one 32-unit PyTorch layer on min-max scaled data, reading the previous {WINDOW} days and forecasting one day at a time.
- Results vary by country and date; neither model wins everywhere. This is a learning project, not public-health advice.
""")
