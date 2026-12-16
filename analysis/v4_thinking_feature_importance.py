"""Which unsupervised meta features matter for the V4 Thinking gain? Top two, plotted as in v4_thinking_samples_features.py.

Target: the per-target gain (plain - Thinking) / plain, clipped to +/-1, from v4_thinking_compare.csv.
Features: the unsupervised meta features of RamanPreprocessing (meta_features_v4_merged.csv, 118 targets
with features). sup_* (cross-validated probes on the labels) and mfe2_* (landmarking uses the labels) are
excluded, as in thinking_tree_meta.py. Identifiers (dataset_id, target_idx, task_type) are excluded.

Importance: random forest regressor, grouped 5-fold CV by dataset (so a dataset never sits in both
training and test), permutation importance on each held-out fold, averaged over folds. The grouped CV R^2
is printed as well: if it is near zero, the importances describe noise and should not be reported as a
finding.

Writes analysis/v4_thinking_feature_importance.png. Reads only; no API calls.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from _paths import external_dir  # noqa: E402

HERE = Path(__file__).parent
PP = external_dir("RAMANPREP_DIR")
OUT = HERE / "v4_thinking_feature_importance.png"
CLIP = 1.0
N_SPLITS = 5
SEED = 0
IDENTIFIERS = ["dataset_id", "target_idx", "task_type"]


def main() -> None:
    t = pd.read_csv(HERE / "v4_thinking_compare.csv")
    meta = pd.read_csv(PP / "meta_features_v4_merged.csv")
    meta["dataset"] = meta["key"]
    df = t.merge(meta, on="dataset", how="inner", validate="one_to_one")
    df["dataset_id"] = df.dataset.str.rsplit("__", n=1).str[0]
    print(f"targets with meta features: {len(df)}, datasets: {df.dataset_id.nunique()}", flush=True)

    features = [c for c in meta.columns
                if c not in ("key", "dataset") + tuple(IDENTIFIERS)
                and not c.startswith(("sup_", "mfe2_"))
                and pd.api.types.is_numeric_dtype(meta[c])]
    X = df[features].to_numpy(dtype=float)
    y = df.gain.clip(-CLIP, CLIP).to_numpy()
    groups = df.dataset_id.to_numpy()
    print(f"features: {len(features)} (after excluding identifiers, sup_*, mfe2_*)", flush=True)

    importance = np.zeros(len(features))
    r2s = []
    folds = list(GroupKFold(n_splits=N_SPLITS).split(X, y, groups))
    for i, (tr, te) in enumerate(folds, 1):
        model = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=SEED, n_jobs=-1)
        model.fit(X[tr], y[tr])
        r2s.append(r2_score(y[te], model.predict(X[te])))
        perm = permutation_importance(model, X[te], y[te], n_repeats=10, random_state=SEED, n_jobs=-1)
        importance += perm.importances_mean / len(folds)
        print(f"fold {i}/{len(folds)}: held-out R^2 {r2s[-1]:+.3f}", flush=True)

    print(f"grouped CV R^2 mean {np.mean(r2s):+.3f} (near zero means the importances are weak)", flush=True)
    order = np.argsort(importance)[::-1]
    print("top features (mean permutation importance, drop in R^2 when shuffled):", flush=True)
    for j in order[:10]:
        print(f"  {features[j]:<40s} {importance[j]:+.4f}", flush=True)
    top1, top2 = features[order[0]], features[order[1]]
    print(f"top two: {top1}, {top2}", flush=True)

    x_vals, y_vals = df[top1], df[top2]
    gain = df.gain.clip(-CLIP, CLIP)
    size = 8 + 220 * gain.abs()
    colours = np.where(df.gain >= 0, "#2b6cb0", "#c53030")
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.scatter(x_vals, y_vals, s=size, c=colours, alpha=0.6, edgecolors="none")
    ax.set_xlabel(top1)
    ax.set_ylabel(top2)
    ax.set_title(f"TabPFN-4 Thinking vs plain by two meta features, {len(df)} RamanBench targets", fontsize=11)
    handles = [
        Line2D([], [], marker="o", linestyle="", color="#2b6cb0", alpha=0.6, label="Thinking better"),
        Line2D([], [], marker="o", linestyle="", color="#c53030", alpha=0.6, label="Thinking worse"),
    ]
    for pct in (0.05, 0.25, 1.0):
        handles.append(Line2D([], [], marker="o", linestyle="", color="grey", alpha=0.6,
                              markersize=np.sqrt(8 + 220 * pct), label=f"|gain| {pct:.0%}"))
    ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=True,
              title=f"Colour: sign of gain\nSize: |gain|, clipped at ±{CLIP:.0%}", title_fontsize=8)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT, dpi=160)
    print(f"SUMMARY wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
