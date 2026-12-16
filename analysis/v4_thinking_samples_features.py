"""Where Thinking helps on V4: rows against features, with the gain as dot size and sign as colour.

Input: analysis/v4_thinking_compare.csv (135 targets, from v4_thinking_compare.py) and the RamanBench
dataset table (rows and features per dataset).
Gain = (plain - Thinking) / plain, as in the comparison. Blue dots: Thinking better. Red: worse.
Dot area grows with the gain's size, clipped at +/-100% so the log-loss outliers (up to -140%) do not
swamp the plot. The clipping is stated on the figure.

Writes analysis/v4_thinking_samples_features.png. Reads only; no API calls.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).parent
DATASETS = Path(__file__).parent / "data" / "datasets_meta.csv"
OUT = HERE / "v4_thinking_samples_features.png"
CLIP = 1.0
MARGIN = 0.02


def main() -> None:
    t = pd.read_csv(HERE / "v4_thinking_compare.csv")
    t["dataset_id"] = t.dataset.str.rsplit("__", n=1).str[0]
    ds = pd.read_csv(DATASETS)[["dataset_id", "rows", "features"]].rename(columns={"rows": "Samples", "features": "Features"})
    t = t.merge(ds, on="dataset_id", how="inner")
    print(f"targets plotted: {len(t)} of 135 (no RamanBench metadata for the rest)", flush=True)

    clipped = t.gain.clip(-CLIP, CLIP)
    size = 8 + 220 * clipped.abs()
    colours = np.where(t.gain >= 0, "#2b6cb0", "#c53030")
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.scatter(t.Samples, t.Features, s=size, c=colours, alpha=0.6, edgecolors="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("rows (training samples)")
    ax.set_ylabel("features (spectral columns)")

    ax.set_title("TabPFN-4 Thinking vs plain, 129 RamanBench targets", fontsize=11)
    handles = [
        Line2D([], [], marker="o", linestyle="", color="#2b6cb0", alpha=0.6, label="Thinking better"),
        Line2D([], [], marker="o", linestyle="", color="#c53030", alpha=0.6, label="Thinking worse"),
    ]
    for pct in (0.05, 0.25, 1.0):
        handles.append(Line2D([], [], marker="o", linestyle="", color="grey", alpha=0.6,
                              markersize=np.sqrt(8 + 220 * pct), label=f"|gain| {pct:.0%}"))
    ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=True,
              title=f"Colour: sign of gain\nSize: |gain|, clipped at ±{CLIP:.0%}", title_fontsize=8)
    ax.grid(True, which="both", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT, dpi=160)
    print(f"SUMMARY wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
