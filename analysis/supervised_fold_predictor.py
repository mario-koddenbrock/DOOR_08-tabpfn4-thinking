"""Supervised meta-predictor: label-using descriptors computed from each outer fold's training rows.

Rows: one per (target, outer fold), 118 targets x 3 folds. Label: Thinking (TabPFN-3.5, high) is
more than 2% better than the no-Thinking arm (TA-TabPFN-3.5 bagged) on that fold.
Features compared on identical rows:
  - unsupervised: the 12 meta features from thinking_tree_meta.py (fold-independent)
  - supervised: the same plus sup_* (cross-validated probe scores computed on the fold's
    training rows only, from RamanPreprocessing fold_descriptors_merged.csv)
Model: plain TabPFN-3.5 and a depth-2 tree; grouped 5-fold CV by dataset.
Plain fits only: no Thinking quota. Needs TABPFN_TOKEN in the environment (never printed).
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier
from tabpfn_client import TabPFNClassifier

from thinking_tree_meta import META, PP, load
from _paths import external_dir

RB = external_dir("RAMANBENCH_DIR")

assert os.environ.get("TABPFN_TOKEN"), "set TABPFN_TOKEN from ~/.autofit/login_token"
OUT = Path(__file__).parent / "supervised_fold_predictor.csv"

# Per (dataset, fold) error for the two arms.
res = pd.read_csv(RB / "results/v1/aggregated_20261125_full/model_results.csv",
                  usecols=["dataset", "fold", "method", "metric_error"])
off = res[res.method == "TA-TabPFN-3.5_c1_BAG_L1"].rename(columns={"metric_error": "e_off"})
high = res[res.method == "TabPFN-V3.5-Thinking-high"].rename(columns={"metric_error": "e_high"})
rows = off.merge(high, on=["dataset", "fold"], how="inner", validate="one_to_one")
rows["gain"] = (rows.e_off - rows.e_high) / rows.e_off
rows["helped"] = (rows.gain > 0.02).astype(int)
rows["fold"] = rows["fold"].astype(int)

# Unsupervised meta features (fold-independent) from the same tables as thinking_tree_meta.py.
base_full = load("e_off", "e_high")
meta_cols = [c for c in META if c in base_full.columns and base_full[c].notna().all()]
base = base_full[["key", "dataset_id"] + meta_cols]
folds = pd.read_csv(PP / "fold_descriptors_merged.csv")
sup_cols = [c for c in folds.columns if c.startswith("sup_")]
folds = folds[["key", "fold"] + sup_cols].copy()
folds["fold"] = folds["fold"].astype(int)
rows["key"] = rows["dataset"]
d = rows.merge(base, on="key", how="inner").merge(folds, on=["key", "fold"], how="inner", validate="one_to_one")
print(f"joined rows {len(d)} before dropping missing sup_ values", flush=True)
# The probe columns are structural by task: classification-only probes are missing on regression
# rows and vice versa. Keep the regression rows (318 of 354 fold rows) and the probes complete
# on them, so no row is dropped for a probe that does not apply to its task.
task = pd.read_csv(PP / "meta_features_study1_merged.csv", usecols=["key", "task_type"]).drop_duplicates("key")
d = d.merge(task, on="key", how="left")
d = d[d["task_type"] == "regression"].copy()
sup_cols = [c for c in sup_cols if d[c].notna().all()]
d = d.dropna(subset=sup_cols)
print(f"regression rows {len(d)}, supervised columns complete on them: {len(sup_cols)}", flush=True)

print(f"rows {len(d)} (target x fold), targets {d.key.nunique()}, datasets {d.dataset_id.nunique()}", flush=True)
print(f"helped {d.helped.mean():.1%} (majority {max(d.helped.mean(), 1 - d.helped.mean()):.1%}), "
      f"unsupervised features {len(meta_cols)}, supervised features {len(sup_cols)}", flush=True)


def evaluate(cols: list[str], name: str) -> dict:
    X, y, g = d[cols].to_numpy(float), d.helped.to_numpy(), d.dataset_id.to_numpy()
    out = {}
    for model_name in ("tabpfn35", "tree2"):
        pred, score = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(X, y, g):
            if model_name == "tabpfn35":
                clf = TabPFNClassifier(model_path="v3.5_default").fit(X[tr], y[tr])
                score[te] = clf.predict_proba(X[te])[:, 1]
            else:
                clf = DecisionTreeClassifier(max_depth=2, min_samples_leaf=5, random_state=0).fit(X[tr], y[tr])
                score[te] = clf.predict_proba(X[te])[:, 1]
            pred[te] = (score[te] > 0.5).astype(int)
        out[model_name] = (float((pred == y).mean()), float(roc_auc_score(y, score)))
        print(f"{name} / {model_name}: accuracy {out[model_name][0]:.1%}, ROC AUC {out[model_name][1]:.3f}", flush=True)
    return out


res_u = evaluate(meta_cols, "unsupervised")
res_s = evaluate(meta_cols + sup_cols, "supervised")
pd.DataFrame(
    [{"features": "unsupervised", "model": m, "accuracy": a, "roc_auc": u} for m, (a, u) in res_u.items()]
    + [{"features": "supervised", "model": m, "accuracy": a, "roc_auc": u} for m, (a, u) in res_s.items()]
).to_csv(OUT, index=False)
print(f"SUMMARY wrote {OUT}", flush=True)
