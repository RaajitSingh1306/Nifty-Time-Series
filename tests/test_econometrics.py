from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_econometrics as econ


def test_dual_stationarity_adf_and_kpss_on_synthetic_series():
    rng = np.random.default_rng(123)
    wn = pd.Series(rng.normal(0.0, 0.01, size=800))
    rw = pd.Series(100.0 + np.cumsum(rng.normal(0.05, 1.0, size=800)))

    st_wn = econ.dual_stationarity(wn)
    st_rw = econ.dual_stationarity(rw)
    assert st_wn["conclusion"] == "Stationary I(0)"
    assert st_rw["conclusion"] == "Non-Stationary I(1)"


def test_arima_bic_selects_white_noise_on_iid_returns():
    rng = np.random.default_rng(7)
    wn = pd.Series(rng.normal(0.0004, 0.01, size=600))
    grid = econ.arima_grid_search(wn, max_p=1, max_q=1)
    assert grid["best_bic_order"] == "(0,0,0)"


def test_cpi_reconciled_to_2024_and_results_in_sync():
    cpi = econ.load_cpi_1960_2024()
    assert int(cpi.index.min()) == 1960
    assert int(cpi.index.max()) == 2024
    res = json.loads(econ.RESULTS_JSON.read_text(encoding="utf-8"))
    assert res["n_prices"] == 2988
    assert res["n_returns"] == 2987
    assert res["arch_lm_lag10"]["lm_pvalue"] < 1e-10
    assert econ.check_only() == 0
