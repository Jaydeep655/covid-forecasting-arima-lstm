# COVID-19 forecasting: ARIMA vs LSTM

[![tests](https://github.com/Jaydeep655/covid-forecasting-arima-lstm/actions/workflows/tests.yml/badge.svg)](https://github.com/Jaydeep655/covid-forecasting-arima-lstm/actions/workflows/tests.yml)

**Live demo:** https://jaydeep-covid-forecast.streamlit.app

Pick a country, a start date and a horizon of 7 to 30 days. Both models train only on earlier days and are scored
against what happened next.

![Forecasts from both models against the actual cases](docs/demo.png)

## Backtest results

One forecast proves little, so `backtest.py` runs 96: the 12 countries with the most reported cases, eight start dates
three months apart, 14 days ahead. Each model is compared with simply assuming that cases stay at their last value.

| Model | Lowest error in | Beats "no change" in | Median error compared with "no change" |
|---|---|---|---|
| **ARIMA(5,1,0)** | **57 of 96** | **73%** | **21% lower** |
| LSTM | 18 of 96 | 41% | 38% higher |
| No change | 21 of 96 | | |

![Backtest wins and error ratios](docs/backtest.png)

**What this shows**

- The classic model wins: ARIMA had a lower error than the LSTM in 69 of 96 backtests. Each LSTM sees a single series of
  at most about a thousand days, which is little data for a neural network, and its errors build up as it feeds on its own forecasts.
- Neither model is reliable around turning points. In the backtests starting in March and June 2022, after the Omicron
  wave, the median ARIMA forecast was about twice as wrong as assuming no change.

![Median error ratio by start date](docs/by_date.png)

All 288 scores are in `docs/backtest.csv`.

## How it works

- **Data:** Our World in Data and Johns Hopkins daily cases to 9 March 2023, smoothed with a 7-day trailing average.
  `prepare_data.py` builds `cases.csv.gz`.
- **ARIMA(5,1,0):** statsmodels, refitted for each forecast.
- **LSTM:** one 32-unit PyTorch layer, 14-day input window, min-max scaling fitted on training days only, forecasting one
  day at a time.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
pip install matplotlib pytest && python backtest.py && pytest
```

This is a learning project, not public-health advice.

Built by [Jaydeep Dandiwala](https://github.com/Jaydeep655).
