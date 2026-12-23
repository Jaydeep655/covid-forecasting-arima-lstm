"""Backtest both models over many countries and dates, and draw the README charts: python backtest.py

Fixed design, chosen before looking at results: the 12 countries with the most reported cases in the Our World in Data
series, eight start dates three months apart, 14-day horizon. "No change" repeats the last known value.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
STARTS = ["2021-03-01", "2021-06-01", "2021-09-01", "2021-12-01", "2022-03-01", "2022-06-01", "2022-09-01", "2022-12-01"]
HORIZON = 14


def one(job):
    import torch
    from forecasting import fit_arima, fit_lstm, scores
    torch.set_num_threads(1)
    country, start, train, actual = job
    guesses = {"No change": np.repeat(train.iloc[-1], HORIZON), "ARIMA": fit_arima(train, HORIZON), "LSTM": fit_lstm(train, HORIZON)}
    return [{"country": country, "start": start, "model": m, **scores(actual, g)} for m, g in guesses.items()]


def jobs():
    from forecasting import smooth
    df = pd.read_csv(HERE / "cases.csv.gz", parse_dates=["date"])
    source = next(s for s in df["source"].unique() if "World" in s)
    df = df[df["source"] == source]
    for country in df.groupby("country")["new_cases"].sum().nlargest(12).index:
        s = smooth(df[df["country"] == country].set_index("date")["new_cases"])
        for start in STARTS:
            train, actual = s[s.index < start], s[s.index >= start].iloc[:HORIZON]
            if len(train) > 100 and len(actual) == HORIZON and actual.mean() > 0:
                yield country, start, train, actual.to_numpy()


def charts(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
    colours = {"No change": "#94A3B8", "ARIMA": "#2563EB", "LSTM": "#EA580C"}
    wide = res.pivot(index=["country", "start"], columns="model", values="MAE")[list(colours)]
    ratio = wide.div(wide["No change"], axis=0)
    wins = wide.idxmin(axis=1).value_counts().reindex(list(colours)).fillna(0).astype(int)
    summary = pd.DataFrame({"times_best": wins, "median_error_vs_no_change": ratio.median().round(3),
                            "share_beating_no_change": (ratio < 1).mean().round(3)})
    summary.to_csv(HERE / "docs" / "backtest_summary.csv")
    print(len(wide), "backtests\n", summary)
    print("ARIMA beats LSTM in", int((wide["ARIMA"] < wide["LSTM"]).sum()), "of", len(wide))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    bars = a.bar(wins.index, wins, color=[colours[m] for m in wins.index])
    a.bar_label(bars)
    a.set(title=f"Lowest error in {len(wide)} backtests", ylabel="Number of backtests won")
    box = b.boxplot([ratio["ARIMA"], ratio["LSTM"]], showfliers=False, patch_artist=True, widths=.5, medianprops={"color": "white", "lw": 2})
    for patch, m in zip(box["boxes"], ("ARIMA", "LSTM")):
        patch.set_facecolor(colours[m])
    b.set_xticks([1, 2], ["ARIMA", "LSTM"])
    b.axhline(1, ls="--", color="#475569", lw=1)
    b.set(title="Error compared with assuming no change", ylabel="MAE ratio (below 1 is better)")
    fig.tight_layout()
    fig.savefig(HERE / "docs" / "backtest.png")
    by = ratio[["ARIMA", "LSTM"]].groupby("start").median()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for m in by:
        ax.plot(pd.to_datetime(by.index), by[m], "o-", color=colours[m], lw=2, label=m)
    ax.axhline(1, ls="--", color="#475569", lw=1)
    ax.set(title="Median error ratio by forecast start date", ylabel="MAE ratio (below 1 is better)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "docs" / "by_date.png")


if __name__ == "__main__":
    (HERE / "docs").mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        rows = [r for rs in ex.map(one, list(jobs())) for r in rs]
    res = pd.DataFrame(rows).round(1)
    res.to_csv(HERE / "docs" / "backtest.csv", index=False)
    charts(res)
