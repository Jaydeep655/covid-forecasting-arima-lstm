import numpy as np
import pandas as pd
import pytest

from forecasting import fit_arima, fit_lstm, scores, smooth


@pytest.fixture
def rising():
    days = pd.date_range("2021-01-01", periods=120)
    return pd.Series(np.linspace(100, 1000, 120), index=days)


def test_smooth_fills_gaps_and_removes_negative_corrections():
    days = pd.date_range("2021-01-01", periods=20).delete(5)
    s = smooth(pd.Series([10.0] * 18 + [-500.0], index=days))
    assert (s >= 0).all() and s.index.freqstr == "D"


@pytest.mark.parametrize("model", [fit_arima, lambda s, h: fit_lstm(s, h, epochs=3)])
def test_forecasts_have_the_right_length_and_are_never_negative(rising, model):
    out = model(rising[::-1].set_axis(rising.index), 14)
    assert len(out) == 14 and np.isfinite(out).all() and (out >= 0).all()


def test_arima_follows_a_steady_trend(rising):
    assert fit_arima(rising, 7)[-1] > rising.iloc[-1]


def test_lstm_is_repeatable(rising):
    assert np.allclose(fit_lstm(rising, 5, epochs=3), fit_lstm(rising, 5, epochs=3))


def test_scores():
    assert scores([1, 2, 3], [1, 2, 6]) == {"MAE": 1.0, "RMSE": pytest.approx(3 ** 0.5)}
