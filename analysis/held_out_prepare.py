"""Prepare the four held-out datasets with the RamanBench fold code. No API calls.

Run in the conda env `ramanbench_tabarena_main` (it has RamanBench's loader and split code):

    /opt/anaconda3/envs/ramanbench_tabarena_main/bin/python analysis/held_out_prepare.py

For each dataset this writes scratch/held_out/<name>.csv: the feature columns, then `y` (the label),
then `fold` (the outer fold, 0 to 2). Folds come from RamanBench's own `_repeated_kfold_splits`
with n_repeats=1 and n_splits=3, the same call `fold_assignment` makes for the 135 V4 targets.

Three datasets come from RamanBench (`raman_bench.experiment_utils.load_dataframe`, the loader
every v1 run uses). ionosphere is OpenML data 59, loaded with sklearn and put through the same split.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

from raman_bench.experiment_utils import load_dataframe
from raman_bench.splitting import GROUP_COL, _repeated_kfold_splits

OUT = Path(__file__).resolve().parent.parent / "scratch" / "held_out"
RAMAN = {"amino_acids_leucine": 0, "microgel_size_raw_fingerprint": 0, "hair_dyes_sers": 0}
N_SPLITS, N_REPEATS = 3, 1


def raman_frame(name: str, target_idx: int) -> tuple[pd.DataFrame, str]:
    _, df, _, problem_type = load_dataframe(name, target_idx, max_train_samples=None)
    return df, problem_type


def openml_frame(did: int) -> tuple[pd.DataFrame, str]:
    bunch = fetch_openml(data_id=did, as_frame=True, parser="auto")
    X = pd.get_dummies(bunch.data, drop_first=False).astype(float)
    labels = bunch.target.astype(str)
    classes = sorted(labels.unique())
    if len(classes) != 2:
        raise ValueError(f"data {did}: expected binary target, got {classes}")
    df = X.copy()
    df["y"] = (labels == classes[1]).astype(int).to_numpy()
    return df, "classification"


def add_folds(df: pd.DataFrame, problem_type: str, label_col: str) -> pd.DataFrame:
    group_col = GROUP_COL if GROUP_COL in df.columns else None
    splits = _repeated_kfold_splits(
        df, label_col=label_col, problem_type=problem_type,
        n_repeats=N_REPEATS, n_splits=N_SPLITS, group_col=group_col,
    )
    fold = np.full(len(df), -1, dtype=int)
    for i, (_, test_pos) in enumerate(splits):
        fold[test_pos] = i % N_SPLITS
    assert (fold >= 0).all(), "every row must land in a test fold"
    df = df.drop(columns=[GROUP_COL], errors="ignore")
    df["fold"] = fold
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {name: raman_frame(name, idx) for name, idx in RAMAN.items()}
    sources["ionosphere"] = openml_frame(59)
    for name, (df, problem_type) in sources.items():
        label_col = df.columns[-1]
        if label_col != "y":
            df = df.rename(columns={label_col: "y"})
        df = df.dropna(subset=["y"]).reset_index(drop=True)
        if problem_type == "classification":
            # Class labels become codes 0..k-1 in sorted order. The runner takes k from the data.
            df["y"] = pd.Categorical(df["y"].astype(str)).codes
        df = add_folds(df, problem_type, "y")
        path = OUT / f"{name}.csv"
        df.to_csv(path, index=False)
        detail = f", classes {df.y.nunique()}" if problem_type == "classification" else ""
        print(f"{name}: {len(df)} rows, {df.shape[1] - 2} features, {problem_type}{detail}, "
              f"fold sizes {df.fold.value_counts().sort_index().tolist()} -> {path}", flush=True)
    print(f"SUMMARY wrote {len(sources)} datasets to {OUT}", flush=True)


if __name__ == "__main__":
    main()
