"""ARIMA and LSTM forecasters for a daily case series."""
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

WINDOW = 14


def smooth(daily: pd.Series) -> pd.Series:
    """Daily index without gaps, then a 7-day trailing average."""
    return daily.asfreq("D").fillna(0).clip(lower=0).rolling(7).mean().dropna()


def fit_arima(series, horizon, order=(5, 1, 0)):
    return np.clip(ARIMA(series, order=order).fit().forecast(steps=horizon).to_numpy(), 0, None)


class LSTMForecaster(torch.nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = torch.nn.LSTM(1, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        # Predict the change from the last observed day
        return x[:, -1, :] + self.head(self.lstm(x)[0][:, -1, :])


def fit_lstm(series, horizon, window=WINDOW, epochs=60, seed=42):
    torch.manual_seed(seed)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.to_numpy().reshape(-1, 1)).astype("float32")
    X = torch.from_numpy(np.stack([scaled[i:i + window] for i in range(len(scaled) - window)]))
    y = torch.from_numpy(scaled[window:])
    model = LSTMForecaster()
    optimiser = torch.optim.Adam(model.parameters(), lr=0.005)
    for _ in range(epochs):
        for idx in torch.randperm(len(X)).split(64):
            optimiser.zero_grad()
            torch.nn.functional.mse_loss(model(X[idx]), y[idx]).backward()
            optimiser.step()
    history = torch.from_numpy(scaled[-window:]).unsqueeze(0)
    preds = []
    with torch.no_grad():
        for _ in range(horizon):
            nxt = model(history)
            preds.append(nxt.item())
            history = torch.cat([history[:, 1:], nxt.unsqueeze(1)], dim=1)
    return np.clip(scaler.inverse_transform(np.array(preds).reshape(-1, 1)).ravel(), 0, None)


def scores(actual, predicted):
    err = np.asarray(actual) - np.asarray(predicted)
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean()))}
