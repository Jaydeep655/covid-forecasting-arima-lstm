# COVID-19 Forecasting: ARIMA vs LSTM

Pick a country, a start date and a horizon of 7 to 30 days. Both models train only on earlier days and are scored (MAE, RMSE) against what happened next.

- **Data:** Our World in Data and Johns Hopkins daily cases to 9 March 2023, smoothed over 7 days. `prepare_data.py` builds `cases.csv.gz`.
- **ARIMA(5,1,0):** statsmodels.
- **LSTM:** PyTorch, 14-day input window, min-max scaling.

Neither model wins for every country and date, and the LSTM often struggles just after a peak.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
