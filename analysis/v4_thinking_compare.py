"""TabPFN-4 Thinking (high) vs plain TabPFN-4, per target, and the meta-feature tree on V4 labels.

Input: the combined RamanBench aggregate (same columns as model_results.csv: dataset, fold,
method, metric_error), written by the RamanBench session. Per target: mean over its folds.
Reference arm: plain TabPFN-4 (the default model now). Label: Thinking more than 2% better.
Writes analysis/v4_thinking_compare.csv and prints the summary plus grouped-CV tree results.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from thinking_tree_meta import META, PP

HERE = Path(__file__).parent
MARGIN = 0.02
PLAIN, THINK = "TabPFN-V4", "TabPFN-V4-Thinking-high"


def per_target(path: Path) -> pd.DataFrame:
    res = pd.read_csv(path, usecols=["dataset", "fold", "method", "metric_error"])
    counts = res.groupby("method").size()
    for m in (PLAIN, THINK):
        assert counts.get(m, 0) == 405, f"{m}: expected 405 fold rows, got {counts.get(m, 0)}"
    mean = res[res.method.isin([PLAIN, THINK])].groupby(["dataset", "method"])["metric_error"].mean()
    wide = mean.unstack("method").dropna()
    wide.columns.name = None
    return wide.rename(columns={PLAIN: "e_plain", THINK: "e_think"}).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("aggregate", type=Path)
    args = ap.parse_args()

    t = per_target(args.aggregate)
    t["gain"] = (t.e_plain - t.e_think) / t.e_plain
    t["helped"] = (t.gain > MARGIN).astype(int)
    t.to_csv(HERE / "v4_thinking_compare.csv", index=False)
    print(f"targets {len(t)}: Thinking better by >2% on {t.helped.sum()}, "
          f"worse by >2% on {(t.gain < -MARGIN).sum()}, median gain {t.gain.median():+.1%}", flush=True)

    # Meta features (unsupervised) for the same targets, grouped CV as before.
    v4 = pd.read_csv(PP / "meta_features_v4_merged.csv")
    s1 = pd.read_csv(PP / "meta_features_study1_merged.csv")
    meta = v4[["key"] + [c for c in META if c in v4.columns]].merge(
        s1[["key"] + [c for c in META if c in s1.columns]], on="key", how="outer", suffixes=("", "_s1"))
    meta = meta.loc[:, ~meta.columns.str.endswith("_s1")]
    df = t.rename(columns={"dataset": "key"}).merge(meta, on="key", how="inner")
    df["dataset_id"] = df.key.str.split("__").str[0]
    features = [c for c in META if c in df.columns and df[c].notna().all()]
    X, y, g = df[features], df.helped, df.dataset_id
    print(f"meta rows {len(df)}, datasets {g.nunique()}, helped {y.mean():.1%} "
          f"(majority {max(y.mean(), 1 - y.mean()):.1%}), features {len(features)}", flush=True)
    for depth in (2, 3):
        correct = 0
        for tr, te in GroupKFold(n_splits=5).split(X, y, g):
            clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5, random_state=0)
            clf.fit(X.iloc[tr], y.iloc[tr])
            correct += (clf.predict(X.iloc[te]) == y.iloc[te]).sum()
        print(f"depth {depth}: grouped 5-fold accuracy {correct / len(df):.1%}", flush=True)
    clf = DecisionTreeClassifier(max_depth=2, min_samples_leaf=5, random_state=0).fit(X, y)
    print(export_text(clf, feature_names=features), flush=True)
    print(f"SUMMARY wrote {HERE / 'v4_thinking_compare.csv'}", flush=True)


if __name__ == "__main__":
    main()
