"""COVID-19 case forecasting: ARIMA(5,1,0) vs LSTM.

Run: streamlit run app.py
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import torch

import ui
from forecasting import WINDOW, fit_arima, fit_lstm, scores, smooth

torch.set_num_threads(2)
st.set_page_config(page_title="COVID-19 Forecaster", page_icon=":material/monitoring:", layout="wide")
ui.setup(accent="#0F766E", soft="#CCFBF1")

# Colour-blind-safe series colours; the models are also dashed so they never rely on colour alone
SERIES = {"Actual": "#0F172A", "ARIMA": "#2563EB", "LSTM": "#EA580C"}
DASH = {"Actual": [1, 0], "ARIMA": [6, 4], "LSTM": [2, 3]}
AXIS = dict(labelFont="IBM Plex Sans", titleFont="IBM Plex Sans", labelFontSize=12, labelColor="#334155",
            titleColor="#475569", gridColor="#E2E8F0", domain=False)


@st.cache_data
def load_data():
    return pd.read_csv(Path(__file__).parent / "cases.csv.gz", parse_dates=["date"])


@st.cache_data(show_spinner=False, max_entries=200)
def run_models(train, horizon):
    return fit_arima(train, horizon), fit_lstm(train, horizon)


def style(chart):
    return (chart.configure_axis(**AXIS).configure_view(stroke=None)
            .configure_legend(labelFont="IBM Plex Sans", titleFont="IBM Plex Sans", labelFontSize=13, orient="top"))


ui.hero(
    "Time-series forecasting",
    "Can ARIMA or an LSTM predict COVID-19 cases?",
    "Pick a country and a start date. Both models see only the days before it, then are scored "
    "against what really happened.",
    ["statsmodels ARIMA", "PyTorch LSTM", "pandas", "Altair", "Streamlit"],
)

df = load_data()
with st.sidebar:
    st.header("1. Choose the data")
    source = st.radio("Data source", sorted(df["source"].unique(), reverse=True))
    data = df[df["source"] == source]
    countries = sorted(data["country"].unique())
    country = st.selectbox("Country", countries, index=countries.index("India"))
    st.header("2. Set up the forecast")
    horizon = st.slider("Days to forecast", 7, 30, 14)

series = smooth(data[data["country"] == country].set_index("date")["new_cases"])
first = (series.index[0] + pd.Timedelta(days=120)).date()
last = (series.index[-1] - pd.Timedelta(days=horizon)).date()
with st.sidebar:
    start = st.slider("Forecast starts on", first, last, min(max(pd.Timestamp("2022-02-01").date(), first), last),
                      format="DD MMM YYYY")
    ui.hint("The models train on every day before this date.")
    run = st.button("Run forecasts", type="primary", use_container_width=True)

end = pd.Timestamp(start) + pd.Timedelta(days=horizon)
history = series.rename("New cases").reset_index()
window = pd.DataFrame({"start": [pd.Timestamp(start)], "end": [end]})
st.subheader(f"{country}: daily new cases, 7-day average")
band = alt.Chart(window).mark_rect(color="#CCFBF1", opacity=0.8).encode(x="start:T", x2="end:T")
line = alt.Chart(history).mark_line(color="#0F766E", strokeWidth=1.8).encode(
    x=alt.X("date:T", title=None),
    y=alt.Y("New cases:Q", title="New cases", axis=alt.Axis(format="~s")),
    tooltip=[alt.Tooltip("date:T", format="%d %b %Y"), alt.Tooltip("New cases:Q", format=",.0f")],
)
st.altair_chart(style((band + line).properties(height=260)), use_container_width=True)
ui.hint(f"Shaded: the {horizon} days the models must predict.")

settings = (source, country, horizon, start)
if run:
    train = series[series.index < pd.Timestamp(start)]
    actual = series[series.index >= pd.Timestamp(start)].iloc[:horizon]
    with st.spinner("Fitting ARIMA and training the LSTM, usually 5 to 20 seconds..."):
        arima, lstm = run_models(train, horizon)
    st.session_state["result"] = (settings, pd.DataFrame(
        {"Actual": actual.to_numpy(), "ARIMA": arima, "LSTM": lstm}, index=actual.index))

saved = st.session_state.get("result")
if not saved or saved[0] != settings:
    ui.html('<div class="app-card"><h3>Ready when you are</h3><p class="app-hint">Press <b>Run forecasts</b> '
            'in the sidebar to train both models on the days before the shaded window and compare them '
            'with what actually happened.</p></div>')
else:
    result = saved[1]
    table = pd.DataFrame({m: scores(result["Actual"], result[m]) for m in ("ARIMA", "LSTM")}).T
    best = table["MAE"].idxmin()
    st.subheader(f"{horizon}-day forecast from {start:%d %b %Y}")
    cols = st.columns(3)
    for col, m in zip(cols, ("ARIMA", "LSTM")):
        col.metric(f"{m} average error (MAE)", f"{table.loc[m, 'MAE']:,.0f}",
                   help=f"Mean absolute error in daily cases. RMSE: {table.loc[m, 'RMSE']:,.0f}")
    other = "LSTM" if best == "ARIMA" else "ARIMA"
    gap = 1 - table.loc[best, "MAE"] / table.loc[other, "MAE"]
    cols[2].metric("More accurate here", best, help=f"{gap:.0%} lower average error than {other}")

    long = result.rename_axis("date").reset_index().melt("date", var_name="Series", value_name="Cases")
    chart = alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=28), strokeWidth=2.2).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%d %b")),
        y=alt.Y("Cases:Q", title="New cases", axis=alt.Axis(format="~s")),
        color=alt.Color("Series:N", title=None, legend=alt.Legend(orient="top", symbolStrokeWidth=3), scale=alt.Scale(domain=list(SERIES), range=list(SERIES.values()))),
        strokeDash=alt.StrokeDash("Series:N", title=None,
                                  scale=alt.Scale(domain=list(DASH), range=list(DASH.values()))),
        tooltip=[alt.Tooltip("date:T", format="%d %b %Y"), "Series", alt.Tooltip("Cases:Q", format=",.0f")],
    )
    st.altair_chart(style(chart.properties(height=340)), use_container_width=True)

    with st.expander("See the numbers day by day"):
        left, right = st.columns([1, 2])
        left.markdown("**Error on the held-out days (lower is better)**")
        left.dataframe(table.style.format("{:,.0f}"), use_container_width=True)
        right.dataframe(result.rename(index=lambda d: d.strftime("%d %b %Y")).style.format("{:,.0f}"),
                        use_container_width=True)

with st.expander("How it works"):
    st.markdown(f"""
- **Data:** daily cases to 9 March 2023, when Johns Hopkins stopped collecting. Smoothed with a 7-day average.
- **ARIMA(5,1,0):** fitted on the smoothed series with statsmodels.
- **LSTM:** one 32-unit PyTorch layer on min-max scaled data, reading the previous {WINDOW} days and forecasting one day at a time.
- Results vary by country and date; neither model wins everywhere. This is a learning project, not public-health advice.
""")

ui.footer("covid-forecasting-arima-lstm")
