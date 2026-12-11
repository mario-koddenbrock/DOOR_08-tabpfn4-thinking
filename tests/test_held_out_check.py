"""Checks of the held-out runner's metric and data handling. No API calls."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))

import held_out_check as h  # noqa: E402


def test_rmse_matches_definition():
    y = np.array([1.0, 2.0, 4.0])
    p = np.array([1.0, 3.0, 2.0])
    name, err = h.error("regression", y, p)
    assert name == "rmse"
    assert err == pytest.approx(np.sqrt((0 + 1 + 4) / 3))


def test_binary_error_is_one_minus_auc():
    y = np.array([0, 0, 1, 1])
    proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.3, 0.7], [0.2, 0.8]])
    name, err = h.error("binary", y, proba)
    assert name == "roc_auc"
    assert err == pytest.approx(0.0)  # perfect ranking: AUC 1, error 0


def test_multiclass_log_loss_clips_at_float32_eps():
    y = np.array([0, 1])
    proba = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    eps = np.finfo(np.float32).eps
    name, err = h.error("multiclass", y, proba)
    assert name == "log_loss"
    assert err == pytest.approx(-np.log(eps) / 2, rel=1e-6)


def test_problem_from_dtype():
    assert h.problem(pd.Series([0.5, 1.5])) == "regression"
    assert h.problem(pd.Series([0, 1, 1], dtype="int8")) == "binary"
    assert h.problem(pd.Series([0, 1, 2, 3])) == "multiclass"


def test_prepared_data_has_three_folds_covering_every_row():
    data = Path(__file__).resolve().parent.parent / "scratch" / "held_out"
    if not data.exists():
        pytest.skip("run analysis/held_out_prepare.py first")
    for name in h.DATASETS:
        X, y, folds = h.load(name)
        assert set(folds.unique()) == {0, 1, 2}, name
        assert len(y) == len(folds) == len(X), name
