"""Write analysis/data/datasets_meta.csv: rows and features per RamanBench dataset.

Reads RamanBench's dataset table once. The analysis scripts then read the small committed copy, so they
do not need RamanBench for the figures.

    RAMANBENCH_DIR=/path/to/RamanBench python analysis/make_datasets_meta.py
"""

from pathlib import Path

import pandas as pd

from _paths import external_dir

OUT = Path(__file__).parent / "data" / "datasets_meta.csv"


def main() -> None:
    src = external_dir("RAMANBENCH_DIR") / "src/raman_bench/data/precomputed/datasets.csv"
    ds = pd.read_csv(src)[["dataset_id", "Samples", "Features"]].rename(columns={"Samples": "rows", "Features": "features"})
    ds.to_csv(OUT, index=False)
    print(f"wrote {len(ds)} datasets to {OUT}", flush=True)


if __name__ == "__main__":
    main()
