"""TabPFN-3.5 (plain, not Thinking) as the predictor of "Thinking helps" from meta features.

Same rows, features, label and grouped 5-fold split as thinking_tree_meta.py, so the numbers are
comparable with the tree and with the majority guess. Plain fits only: no Thinking quota is used.
Needs TABPFN_TOKEN in the environment (never printed).
"""

import os
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from tabpfn_client import TabPFNClassifier

from thinking_tree_meta import META, load

assert os.environ.get("TABPFN_TOKEN"), "set TABPFN_TOKEN from ~/.autofit/login_token"
OUT = Path(__file__).parent / "tabpfn35_meta_predictor.csv"

df = load("e_off", "e_high")
features = [c for c in META if c in df.columns and df[c].notna().all()]
X, y, groups = df[features].to_numpy(float), df["helped"].to_numpy(), df["dataset_id"].to_numpy()
print(f"targets {len(df)}, datasets {len(set(groups))}, features {len(features)}, "
      f"helped {y.mean():.1%} (majority {max(y.mean(), 1 - y.mean()):.1%})", flush=True)

pred = np.zeros(len(y))
proba = np.zeros(len(y))
for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups), 1):
    clf = TabPFNClassifier(model_path="v3.5_default")
    clf.fit(X[tr], y[tr])
    p = clf.predict_proba(X[te])[:, 1]
    proba[te] = p
    pred[te] = (p > 0.5).astype(int)
    print(f"fold {k}/5 done: {len(te)} targets", flush=True)

acc = (pred == y).mean()
auc = roc_auc_score(y, proba)
print(f"TabPFN-3.5 grouped 5-fold accuracy {acc:.1%}, ROC AUC {auc:.3f}", flush=True)
print(f"reference: majority {max(y.mean(), 1 - y.mean()):.1%}, depth-2 tree 61.9%", flush=True)
np.savetxt(OUT, np.c_[proba, y], delimiter=",", header="proba_helped,helped", comments="")
print(f"SUMMARY wrote {OUT}", flush=True)
