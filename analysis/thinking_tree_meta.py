"""Decision tree on Preprocessing's meta features: does Thinking help on this target?

Joins the per-target 3.5 Thinking comparison (thinking_compare.csv) to Preprocessing's
unsupervised meta features (keys `<dataset_id>__<target_idx>`). Excludes sup_* (cross-validated
probe scores on the labels) and mfe2_* (landmarking uses the labels), as Preprocessing advised.
Grouped CV by dataset; depths 2 and 3. Writes analysis/thinking_tree_meta_<label>.txt.
No API calls. Pass --thinking/--reference to switch to the V4 Thinking columns later.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = Path(__file__).parent
from _paths import external_dir

PP = external_dir("RAMANPREP_DIR")
MARGIN = 0.02
# Measured or unsupervised descriptors only.
META = ["ax_spacing_cm", "ax_range_cm", "ax_frac_fingerprint", "sp_snr_db_median", "sp_hf_power_share",
        "sp_noise_over_sd", "sp_n_peaks", "sp_fwhm_cm", "sp_baseline_curvature", "sp_pc1_share_raw",
        "n_samples_used", "raman_snr_proxy"]


def load(reference: str, thinking: str) -> pd.DataFrame:
    cmp = pd.read_csv(external_dir("RAMANBENCH_DIR") / "scratch/thinking_compare.csv").rename(columns={"dataset": "key"})
    v4 = pd.read_csv(PP / "meta_features_v4_merged.csv")
    s1 = pd.read_csv(PP / "meta_features_study1_merged.csv")
    meta = v4[["key"] + [c for c in META if c in v4.columns]].merge(
        s1[["key"] + [c for c in META if c in s1.columns]], on="key", how="outer", suffixes=("", "_s1"))
    meta = meta.loc[:, ~meta.columns.str.endswith("_s1")]
    df = cmp.merge(meta, on="key", how="inner", validate="one_to_one")
    df["gain"] = (df[reference] - df[thinking]) / df[reference]
    df["helped"] = (df["gain"] > MARGIN).astype(int)
    df["dataset_id"] = df["key"].str.split("__").str[0]
    return df


def cross_validate(df: pd.DataFrame, features: list[str], depth: int) -> float:
    X, y = df[features], df["helped"]
    correct = 0
    for tr, te in GroupKFold(n_splits=5).split(X, y, df["dataset_id"]):
        clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5, random_state=0)
        clf.fit(X.iloc[tr], y.iloc[tr])
        correct += (clf.predict(X.iloc[te]) == y.iloc[te]).sum()
    return correct / len(df)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="e_off")
    ap.add_argument("--thinking", default="e_high")
    ap.add_argument("--label", default="tabpfn35")
    args = ap.parse_args()

    df = load(args.reference, args.thinking)
    features = [c for c in META if c in df.columns and df[c].notna().all()]
    dropped = [c for c in META if c in df.columns and c not in features]
    base_rate = df["helped"].mean()
    print(f"targets {len(df)} (of 118 meta rows), datasets {df['dataset_id'].nunique()}, "
          f"helped {base_rate:.1%} (majority guess {max(base_rate, 1 - base_rate):.1%})", flush=True)
    print(f"features {len(features)}: {features}", flush=True)
    if dropped:
        print(f"dropped (missing values): {dropped}", flush=True)
    for depth in (2, 3):
        print(f"depth {depth}: grouped 5-fold accuracy {cross_validate(df, features, depth):.1%}", flush=True)

    clf = DecisionTreeClassifier(max_depth=2, min_samples_leaf=5, random_state=0).fit(df[features], df["helped"])
    text = export_text(clf, feature_names=features)
    out = HERE / f"thinking_tree_meta_{args.label}.txt"
    out.write_text(text)
    print(text, flush=True)
    print(f"SUMMARY wrote {out}", flush=True)


if __name__ == "__main__":
    main()
