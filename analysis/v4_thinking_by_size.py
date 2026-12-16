"""Sample-size pattern of TabPFN-4 Thinking (high) vs plain TabPFN-4, per target.

Reads analysis/v4_thinking_compare.csv (from v4_thinking_compare.py) and the RamanBench
dataset table (rows per dataset) and the fit times from the RamanBench aggregate. Prints
the per-bin summary, a one-line rule and its accuracy against the majority guess, and the
fit-time cost of the Thinking arm. Writes nothing.
"""

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
DATASETS = HERE / "data" / "datasets_meta.csv"
PLAIN, THINK = "TabPFN-V4", "TabPFN-V4-Thinking-high"
BINS = [0, 100, 300, 1000, float("inf")]
LABELS = ["<100", "100-300", "300-1000", ">=1000"]
MARGIN = 0.02


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("bin", observed=True).agg(
        targets=("gain", "size"),
        datasets=("dataset_id", "nunique"),
        median_gain=("gain", "median"),
        helped=("helped", "sum"),
        hurt=("gain", lambda g: int((g < -MARGIN).sum())),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("aggregate", type=Path, nargs="?",
                    help="RamanBench aggregate model_results.csv, for the fit-time line (optional)")
    args = ap.parse_args()
    t = pd.read_csv(HERE / "v4_thinking_compare.csv")
    t["dataset_id"] = t.dataset.str.rsplit("__", n=1).str[0]

    rows = pd.read_csv(DATASETS)
    t = t.merge(rows[["dataset_id", "rows"]], on="dataset_id", how="inner")
    print(f"targets with rows known: {len(t)} of 135 (excluded: no RamanBench metadata)", flush=True)
    t["bin"] = pd.cut(t.rows, BINS, right=False, labels=LABELS)

    table = summarise(t)
    table["median_gain"] = table.median_gain.map("{:+.1%}".format)
    print(table.to_string(), flush=True)

    # Dataset-level view for the 300-1000 bin: how many datasets carry it, and does it survive
    # without the two log-loss cancer targets that give the largest gains?
    mid = t[t.bin == "300-1000"]
    by_ds = mid.groupby("dataset_id").gain.median()
    print(f"300-1000 bin, dataset medians: {len(by_ds)} datasets, median {by_ds.median():+.1%}, "
          f"{(by_ds > MARGIN).sum()} above +2%", flush=True)
    no_cancer = mid[~mid.dataset_id.str.startswith("cancer_cell")].groupby("dataset_id").gain.median()
    print(f"300-1000 bin without cancer_cell: {len(no_cancer)} datasets, median {no_cancer.median():+.1%}",
          flush=True)

    # Candidate rule: predict "Thinking better by >2%" for 300 to 1,000 rows, otherwise not.
    pred = t.rows.between(300, 999.5)
    correct = (pred.astype(int) == t.helped).sum()
    print(f"rule (300-1000 rows) accuracy {correct / len(t):.1%} vs majority "
          f"{max(t.helped.mean(), 1 - t.helped.mean()):.1%} (in-sample; bins picked from TabPFN-3.5 data)",
          flush=True)

    if args.aggregate is None:
        print("fit-time line skipped: pass the RamanBench aggregate to print it", flush=True)
        print("SUMMARY done", flush=True)
        return
    agg = pd.read_csv(args.aggregate, usecols=["dataset", "fold", "method", "time_train_s"])
    agg = agg[agg.method.isin([PLAIN, THINK])]
    secs = agg.groupby("method").time_train_s.median()
    print(f"median fit seconds per fold: plain {secs[PLAIN]:.1f}, Thinking high {secs[THINK]:.1f}, "
          f"ratio {secs[THINK] / secs[PLAIN]:.1f}x", flush=True)
    print("SUMMARY done", flush=True)


if __name__ == "__main__":
    main()
