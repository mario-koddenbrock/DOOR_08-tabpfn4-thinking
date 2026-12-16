"""Can plain TabPFN-4 predict the Thinking gain from the unsupervised meta features?

Same data as v4_thinking_feature_importance.py: 118 targets, 90 unsupervised meta features, target = gain
clipped to +/-1, grouped 5-fold CV by dataset. Model: plain TabPFN-4 regression (model_path "v4_default"),
one fit per fold. This is NOT a Thinking fit. Baseline: predict the mean gain of the training folds.

Five API calls in total. Needs TABPFN_TOKEN in the environment:
    TABPFN_TOKEN="$(cat ~/.autofit/login_token)" /opt/anaconda3/envs/door08/bin/python analysis/v4_thinking_tabpfn_gain.py

Writes scratch/v4_thinking_tabpfn_gain.json and prints the summary.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from tabpfn_client import TabPFNRegressor, set_access_token

from _paths import external_dir

HERE = Path(__file__).parent
PP = external_dir("RAMANPREP_DIR")
OUT = HERE.parent / "scratch" / "v4_thinking_tabpfn_gain.json"
CLIP = 1.0
N_SPLITS = 5
IDENTIFIERS = ["dataset_id", "target_idx", "task_type"]


def main() -> None:
    key = os.environ.get("TABPFN_TOKEN")
    if not key:
        raise RuntimeError("set TABPFN_TOKEN in the environment")
    set_access_token(key)

    t = pd.read_csv(HERE / "v4_thinking_compare.csv")
    meta = pd.read_csv(PP / "meta_features_v4_merged.csv")
    meta["dataset"] = meta["key"]
    df = t.merge(meta, on="dataset", how="inner", validate="one_to_one")
    df["dataset_id"] = df.dataset.str.rsplit("__", n=1).str[0]
    features = [c for c in meta.columns
                if c not in ("key", "dataset") + tuple(IDENTIFIERS)
                and not c.startswith(("sup_", "mfe2_"))
                and pd.api.types.is_numeric_dtype(meta[c])]
    X = df[features].to_numpy(dtype=np.float32)
    y = df.gain.clip(-CLIP, CLIP).to_numpy(dtype=np.float32)
    groups = df.dataset_id.to_numpy()
    print(f"targets {len(df)}, datasets {len(set(groups))}, features {len(features)}", flush=True)

    pred = np.full(len(y), np.nan)
    baseline = np.full(len(y), np.nan)
    for i, (tr, te) in enumerate(GroupKFold(n_splits=N_SPLITS).split(X, y, groups), 1):
        baseline[te] = y[tr].mean()
        t0 = time.perf_counter()
        model = TabPFNRegressor(model_path="v4_default", random_state=0)
        model.fit(X[tr], y[tr])
        pred[te] = np.asarray(model.predict(X[te]), dtype=float)
        print(f"fold {i}/{N_SPLITS}: fit+predict {time.perf_counter() - t0:.1f}s", flush=True)

    result = {
        "targets": int(len(y)),
        "datasets": int(len(set(groups))),
        "features": len(features),
        "r2_tabpfn": float(r2_score(y, pred)),
        "r2_mean_baseline": float(r2_score(y, baseline)),
        "spearman_tabpfn": float(spearmanr(pred, y).statistic),
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(f"grouped CV R^2: TabPFN-4 {result['r2_tabpfn']:+.3f}, mean-guess baseline "
          f"{result['r2_mean_baseline']:+.3f}; Spearman of TabPFN prediction with gain "
          f"{result['spearman_tabpfn']:+.3f}", flush=True)
    print(f"SUMMARY wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
