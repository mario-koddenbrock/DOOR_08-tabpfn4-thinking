"""Which kinds of data benefit from Thinking? RamanBench v1, TabPFN-3.5 (existing results only).

Joins the per-target Thinking comparison with dataset-level stats and summarises the gain
(off - high) / off by size, dimensionality, task and domain. Reads files from the RamanBench
checkout; writes nothing into it.
"""

import json
from pathlib import Path

import pandas as pd

from _paths import external_dir

RB = external_dir("RAMANBENCH_DIR")
OUT = Path(__file__).parent / "ramanbench_thinking_by_data.csv"

cmp = pd.read_csv(RB / "scratch/thinking_compare.csv")
cmp["base"] = cmp["dataset"].str.split("__").str[0]
cmp["target"] = cmp["dataset"].str.split("__").str[1]
stats = pd.DataFrame(json.loads((RB / "data/precomputed/dataset_stats.json").read_text())).T
meta = pd.read_csv(RB / "data/precomputed/datasets.csv").set_index("dataset_id")

df = cmp.merge(stats, left_on="base", right_index=True, how="left", validate="many_to_one")
missing = sorted(df.loc[df["n_samples"].isna(), "base"].unique())
print(f"no dataset stats for {len(missing)} datasets, excluded: {missing}", flush=True)
df = df[df["n_samples"].notna()].copy()
df["n_samples"] = df["n_samples"].astype(float)
df["n_features"] = df["n_features"].astype(float)
df["features_per_sample"] = df["n_features"] / df["n_samples"]
df["domain"] = df["domain"].astype(str)
df["task_type"] = df["task_type"].astype(str)
# gain > 0 means Thinking (high) has lower error than off
df["gain"] = (df["e_off"] - df["e_high"]) / df["e_off"]
df["helped"] = df["gain"] > 0.02
df["hurt"] = df["gain"] < -0.02
df.to_csv(OUT, index=False)

print(f"targets {len(df)}, datasets {df['base'].nunique()}", flush=True)
print(f"helped (>2% better) {df['helped'].sum()}, hurt (>2% worse) {df['hurt'].sum()}, "
      f"median gain {df['gain'].median():+.1%}", flush=True)


def summarise(by):
    g = df.groupby(by, observed=True)
    return g.agg(targets=("gain", "size"), median_gain=("gain", "median"),
                 helped=("helped", "mean"), hurt=("hurt", "mean"))


for label, col in [("task", "task_type"), ("domain", "domain")]:
    print(f"\nby {label}:\n{summarise(col).round(3).to_string()}", flush=True)

df["size_bin"] = pd.cut(df["n_samples"], [0, 100, 300, 1000, 1e9], labels=["<100", "100-300", "300-1000", ">1000"])
df["dim_bin"] = pd.cut(df["features_per_sample"], [0, 1, 4, 1e9], labels=["p<n", "p/n 1-4", "p/n>4"])
for label, col in [("sample size", "size_bin"), ("features per sample", "dim_bin")]:
    print(f"\nby {label}:\n{summarise(col).round(3).to_string()}", flush=True)

print("\nSUMMARY: wrote", OUT, flush=True)
