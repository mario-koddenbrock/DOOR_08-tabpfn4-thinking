"""Locations of the external inputs. Each one is set in the environment; no default path is assumed.

RAMANBENCH_DIR: a checkout of the RamanBench repository (its results and dataset tables).
RAMANPREP_DIR:  the RamanPreprocessing output folder with the meta-feature tables (study10_merged).
"""

import os
from pathlib import Path


def external_dir(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"set {name} to the folder of the external input (see the README, Reproduce section)")
    return Path(value).expanduser()
