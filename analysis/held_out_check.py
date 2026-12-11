"""Held-out check of TabPFN-4 Thinking (high) against plain TabPFN-4, on four datasets, one per size bin.

Same protocol as the 135-target comparison (analysis/v4_thinking_compare.py, RamanBench v1):
3 outer folds from RamanBench's fold code (prepared by analysis/held_out_prepare.py), each fold
tested once, trained on the other two. Metric per problem type, as in RamanBench:
  regression            RMSE
  binary classification 1 - ROC AUC (an error, lower is better)
  multiclass            log loss, probabilities clipped at float32 epsilon

Arms: plain (model_path "v4_default") and Thinking (same model, thinking_effort "high"). The
Thinking fit uses the metric name and timeout cap the RamanBench V4 Thinking system sends.

Usage (the token is read from the environment, never on the command line):
    /opt/anaconda3/envs/door08/bin/python analysis/held_out_check.py --dry-run
    TABPFN_TOKEN="$(cat ~/.autofit/login_token)" /opt/anaconda3/envs/door08/bin/python analysis/held_out_check.py

--dry-run makes no API call. Each fit appends one row to scratch/held_out_results.jsonl.
Thinking fits are spaced at least FIT_INTERVAL_S seconds apart (the account limit is 30 an hour).
That spacing holds only inside this process. RamanBench paces its fits with a lock file shared by its
processes; this runner does not use that lock, so a RamanBench run at the same time on the same account
could overlap with it and push the account over the limit.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from tabpfn_client import TabPFNClassifier, TabPFNRegressor, set_access_token

DATA = Path(__file__).resolve().parent.parent / "scratch" / "held_out"
RESULTS = Path(__file__).resolve().parent.parent / "scratch" / "held_out_results.jsonl"
DATASETS = ["amino_acids_leucine", "microgel_size_raw_fingerprint", "ionosphere", "hair_dyes_sers"]
ARMS = ["plain", "thinking"]
MODEL_PATH = "v4_default"
EFFORT = "high"
FIT_INTERVAL_S = 125.0
KEY_ENV = "TABPFN_TOKEN"


def load(name: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    df = pd.read_csv(DATA / f"{name}.csv")
    features = df.drop(columns=["y", "fold"])
    return features, df["y"], df["fold"]


def problem(y: pd.Series) -> str:
    """Regression targets are float; classification labels were coded to integers in held_out_prepare.py."""
    if y.dtype.kind == "f":
        return "regression"
    return "binary" if y.nunique() == 2 else "multiclass"


def error(kind: str, y: np.ndarray, pred: np.ndarray) -> tuple[str, float]:
    """(metric name, error) for one test fold, as the RamanBench metrics define them."""
    if kind == "regression":
        return "rmse", float(np.sqrt(np.mean((y - pred) ** 2)))
    if kind == "binary":
        return "roc_auc", 1.0 - float(roc_auc_score(y, pred[:, 1]))
    eps = np.finfo(np.float32).eps
    p = np.clip(pred[np.arange(len(y)), y], eps, 1 - eps)
    return "log_loss", float(-np.mean(np.log(p)))


def thinking_metric(kind: str) -> str:
    """The metric name the Thinking fit receives (AutoGluon's names, as the RamanBench system sends)."""
    return {"regression": "root_mean_squared_error", "binary": "roc_auc", "multiclass": "log_loss"}[kind]


def timeout_cap() -> float | None:
    """The API's longest thinking fit at EFFORT for TabPFN-4 (the RamanBench system's cap)."""
    from tabpfn_client.client import ServiceClient

    settings = ServiceClient.get_settings()
    if settings is None:
        return None
    limits = (settings.thinking_model_limits or {}).get("v4")
    cap = None if limits is None or limits.max_timeout_secs is None else limits.max_timeout_secs.get(EFFORT)
    return settings.thinking_max_timeout_secs if cap is None else cap


def build(kind: str, arm: str, cap: float | None):
    cls = TabPFNRegressor if kind == "regression" else TabPFNClassifier
    if arm == "plain":
        return cls(model_path=MODEL_PATH, random_state=0)
    return cls(
        model_path=MODEL_PATH,
        random_state=0,
        thinking_effort=EFFORT,
        thinking_timeout_s=cap,
        thinking_metric=thinking_metric(kind),
    )


def run_fold(name, X, y, folds, kind, arm, fold, cap, last_fit: list[float]) -> dict:
    tr, te = folds != fold, folds == fold
    if arm == "thinking":
        wait = FIT_INTERVAL_S - (time.monotonic() - last_fit[0]) if last_fit[0] else 0.0
        if wait > 0:
            time.sleep(wait)
        last_fit[0] = time.monotonic()
    model = build(kind, arm, cap)
    t0 = time.perf_counter()
    model.fit(X[tr].to_numpy(dtype=np.float32), y[tr].to_numpy())
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    if kind == "regression":
        pred = np.asarray(model.predict(X[te].to_numpy(dtype=np.float32)), dtype=float)
    else:
        pred = np.asarray(model.predict_proba(X[te].to_numpy(dtype=np.float32)), dtype=float)
    predict_s = time.perf_counter() - t0
    metric, err = error(kind, y[te].to_numpy(), pred)
    return {
        "dataset": name, "arm": arm, "fold": int(fold), "problem": kind, "metric": metric,
        "error": err, "n_train": int(tr.sum()), "n_test": int(te.sum()),
        "fit_s": round(fit_s, 2), "predict_s": round(predict_s, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print the plan and fold sizes; no API call")
    args = ap.parse_args()

    loaded = {name: load(name) for name in DATASETS}
    plan = [(name, arm, fold) for name in DATASETS for arm in ARMS for fold in range(3)]
    for name, (X, y, folds) in loaded.items():
        kind = problem(y)
        classes = "" if kind == "regression" else f" ({y.nunique()} classes)"
        print(f"{name}: {len(y)} rows, {X.shape[1]} features, {kind}{classes}, "
              f"fold sizes {folds.value_counts().sort_index().tolist()}", flush=True)
    print(f"plan: {len(plan)} fits ({len(DATASETS) * 3} plain, {len(DATASETS) * 3} Thinking)", flush=True)
    if args.dry_run:
        print("DRY RUN: no API call made", flush=True)
        return

    key = os.environ.get(KEY_ENV)
    if not key:
        raise RuntimeError(f"set {KEY_ENV} in the environment")
    set_access_token(key)
    cap = timeout_cap()
    print(f"Thinking timeout cap {cap}s, effort {EFFORT}, model_path {MODEL_PATH}", flush=True)

    RESULTS.parent.mkdir(exist_ok=True)
    last_fit = [0.0]
    t_start = time.monotonic()
    for i, (name, arm, fold) in enumerate(plan, 1):
        X, y, folds = loaded[name]
        kind = problem(y)
        print(f"[{i}/{len(plan)}] {name} {arm} fold {fold} ...", flush=True)
        row = run_fold(name, X, y, folds, kind, arm, fold, cap, last_fit)
        with RESULTS.open("a") as f:
            f.write(json.dumps(row) + "\n")
        elapsed = time.monotonic() - t_start
        eta = elapsed / i * (len(plan) - i)
        print(f"[{i}/{len(plan)}] {row['metric']} {row['error']:.4f}, fit {row['fit_s']}s, "
              f"ETA {eta / 60:.0f} min", flush=True)

    rows = pd.read_json(RESULTS, lines=True)
    summary = rows.groupby(["dataset", "arm"]).error.mean().unstack("arm")
    print(summary.to_string(), flush=True)
    print(f"SUMMARY wrote {len(plan)} rows to {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
