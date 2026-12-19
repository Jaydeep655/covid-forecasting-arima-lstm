"""Build cases.csv.gz from the two public sources (run once; output is committed).

Our World in Data: https://catalog.ourworldindata.org/garden/covid/latest/compact/compact.csv
Johns Hopkins CSSE: https://github.com/CSSEGISandData/COVID-19 (ended 9 March 2023)
Usage: python prepare_data.py owid.csv jhu.csv
"""
import sys

import pandas as pd

END = "2023-03-09"  # last JHU day; after this most countries report weekly or not at all

owid = pd.read_csv(sys.argv[1], usecols=["country", "date", "new_cases"], parse_dates=["date"]).dropna()
owid["source"] = "Our World in Data"

jhu = pd.read_csv(sys.argv[2]).drop(columns=["Province/State", "Lat", "Long"]).groupby("Country/Region").sum().T
jhu.index = pd.to_datetime(jhu.index, format="%m/%d/%y")
jhu = jhu.diff().iloc[1:].clip(lower=0)
jhu = jhu.rename_axis("date").reset_index().melt("date", var_name="country", value_name="new_cases")
jhu["source"] = "Johns Hopkins"

df = pd.concat([owid, jhu])
df = df[df["date"] <= END]
keep = df.groupby(["source", "country"])["new_cases"].transform("sum") >= 10_000
df = df[keep].astype({"new_cases": int}).sort_values(["source", "country", "date"])
df[["source", "country", "date", "new_cases"]].to_csv("cases.csv.gz", index=False)
print(len(df), df.groupby("source")["country"].nunique().to_dict())
