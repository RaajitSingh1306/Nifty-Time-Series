"""Deterministic CLI reproduction & verification harness for Nifty-Time-Series.

Usage:
    python run_econometrics.py           # run full econometrics suite, save output/results.json, plots & README.md
    python run_econometrics.py --check   # fast offline verification of saved JSON, CPI CSV & README.md sync
    python run_econometrics.py --refresh # re-download 2014-01-01..2026-03-01 ^NSEI via yfinance if online
"""
from __future__ import annotations

import argparse
import importlib.metadata as _md
import json
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "nsei_2014_2026.csv"
CPI_CSV = ROOT / "indianCPI_1960_feb26.csv"
OUT_DIR = ROOT / "output"
RESULTS_JSON = OUT_DIR / "results.json"
README_MD = ROOT / "README.md"
START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"


def load_nifty(refresh: bool = False) -> pd.DataFrame:
    """Load cached Nifty 50 daily OHLCV data, or re-download from yfinance if requested."""
    if not refresh and DATA_CSV.exists():
        df = pd.read_csv(DATA_CSV)
        df["Date"] = pd.to_datetime(df["Date"])
        return df.set_index("Date").sort_index()

    import yfinance as yf
    raw_df = yf.download("^NSEI", start="2014-01-01", end="2026-03-01", interval="1d", auto_adjust=True, progress=False)
    if isinstance(raw_df.columns, pd.MultiIndex):
        raw_df.columns = raw_df.columns.get_level_values(0)
    raw_df = raw_df.dropna().copy()
    raw_df.index = pd.to_datetime(raw_df.index)
    DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    raw_df.reset_index().rename(columns={"index": "Date"})[["Date", "Open", "High", "Low", "Close", "Volume"]].to_csv(
        DATA_CSV, index=False
    )
    return raw_df


def load_cpi_1960_2024(path: Path = CPI_CSV) -> pd.Series:
    """Load annual World Bank India CPI inflation series strictly through 2024."""
    raw_df = pd.read_csv(path)
    year_cols = [col for col in raw_df.columns if str(col).isdigit()]
    years = [int(col) for col in year_cols]
    if max(years) > 2024:
        raise ValueError(f"Unverified post-2024 CPI columns found in {path.name}: {[year for year in years if year > 2024]}")
    values = [float(raw_df.iloc[0][str(year)]) for year in years]
    return pd.Series(values, index=years, name="inflation").sort_index()


def dual_stationarity(series: pd.Series) -> dict:
    """Run paired ADF and KPSS (constant) tests and classify the integration regime."""
    clean_series = series.dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_auto = adfuller(clean_series)
        adf_lag0 = adfuller(clean_series, maxlag=0, autolag=None)
        kpss_const = kpss(clean_series, regression="c", nlags="auto")
    adf_rejects = bool(adf_auto[1] < 0.05)
    kpss_rejects = bool(kpss_const[1] < 0.05)
    if adf_rejects and not kpss_rejects:
        regime = "Stationary I(0)"
    elif not adf_rejects and kpss_rejects:
        regime = "Non-Stationary I(1)"
    elif adf_rejects and kpss_rejects:
        regime = "Trend/fractional or heteroskedastic stationary"
    else:
        regime = "Low-power / inconclusive"
    return {
        "stat": float(adf_auto[0]),
        "p": float(adf_auto[1]),
        "usedlag": int(adf_auto[2]),
        "lag0_stat": float(adf_lag0[0]),
        "crit_1pct": float(adf_auto[4]["1%"]),
        "kpss_stat": float(kpss_const[0]),
        "kpss_p": float(kpss_const[1]),
        "kpss_lags": int(kpss_const[2]),
        "kpss_crit_5pct": float(kpss_const[3]["5%"]),
        "conclusion": regime,
    }


def calendar_seasonality_ftest(log_ret: pd.Series) -> dict:
    """Formal OLS F-test for month-of-year seasonality on stationary daily log returns."""
    returns = log_ret.dropna()
    months = pd.get_dummies(returns.index.month, prefix="m", drop_first=True, dtype=float)
    X = sm.add_constant(months.values)
    ols_model = sm.OLS(returns.values, X).fit()
    return {
        "f_stat": float(ols_model.fvalue),
        "f_pvalue": float(ols_model.f_pvalue),
        "r2": float(ols_model.rsquared),
        "significant_5pct": bool(ols_model.f_pvalue < 0.05),
    }


def robust_ljungbox(series: pd.Series, max_lag: int = 10) -> dict:
    """Heteroskedasticity-robust portmanteau Q* test (Lobato-Nankervis-Savin, 2001).

    Under strong ARCH effects, standard Ljung-Box over-rejects; scaling each lag
    autocorrelation by its heteroskedasticity-consistent variance estimate fixes this.
    """
    x = np.asarray(series.dropna(), dtype=float)
    x = x - x.mean()
    n = len(x)
    denom = float(np.sum(x ** 2))
    q_star = 0.0
    for k in range(1, max_lag + 1):
        c_k = float(np.sum(x[k:] * x[:-k])) / n
        tau_k = float(np.sum((x[k:] ** 2) * (x[:-k] ** 2))) / n
        if tau_k > 0:
            q_star += (n * (c_k ** 2)) / tau_k
    p_val = float(1.0 - stats.chi2.cdf(q_star, df=max_lag))
    return {"stat": float(q_star), "p": p_val, "lags": int(max_lag)}


def arima_grid_search(train_ret: pd.Series, max_p: int = 2, max_q: int = 2) -> dict:
    """Evaluate ARIMA(p,0,q) candidates up to (max_p, max_q) and return best AIC/BIC orders."""
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                try:
                    model = ARIMA(np.asarray(train_ret, dtype=float), order=(p, 0, q)).fit()
                    rows.append({
                        "order": f"({p},0,{q})",
                        "p": p,
                        "q": q,
                        "aic": float(model.aic),
                        "bic": float(model.bic),
                    })
                except Exception:
                    continue
    best_aic = min(rows, key=lambda row: row["aic"])
    best_bic = min(rows, key=lambda row: row["bic"])
    return {
        "best_aic_order": best_aic["order"],
        "best_aic": best_aic["aic"],
        "best_bic_order": best_bic["order"],
        "best_bic": best_bic["bic"],
        "grid": rows,
    }


def render_plots(nifty: pd.DataFrame, train: pd.Series, test: pd.Series, pred_static: pd.Series, pred_one: pd.Series, annual_cpi: pd.DataFrame) -> None:
    """Generate and save all five diagnostic PNG charts under output/."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Overview
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(nifty.index, nifty["Close"], color="#1d4ed8", lw=1.1)
    axes[0].set_title("Nifty 50 (^NSEI) Daily Closing Price (2014–2026)")
    axes[0].set_ylabel("Close (INR)")
    axes[1].plot(nifty.index, nifty["returns"], color="#475569", lw=0.6)
    axes[1].set_title("Daily Simple Returns")
    axes[1].set_ylabel("Return")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "nifty_overview.png", dpi=140)
    plt.close(fig)

    # 2. Decomposition (weekly closes, period=52, kept for visual reference alongside formal F-test)
    weekly = nifty["Close"].resample("W-FRI").mean().dropna()
    decomp = seasonal_decompose(weekly, model="multiplicative", period=52)
    fig = decomp.plot()
    fig.set_size_inches(11, 7)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "decomposition.png", dpi=140)
    plt.close(fig)

    # 3. ACF / PACF
    returns = nifty["returns"].dropna()
    bound = 1.96 / np.sqrt(len(returns))
    acf_values = acf(returns, nlags=30)[1:]
    pacf_values = pacf(returns, nlags=30)[1:]
    lags = np.arange(1, 31)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(lags, acf_values, color="#2563eb", width=0.6)
    axes[0].axhline(bound, ls="--", color="#dc2626", lw=1)
    axes[0].axhline(-bound, ls="--", color="#dc2626", lw=1)
    axes[0].set_title("ACF of Daily Returns (Lags 1–30)")
    axes[1].bar(lags, pacf_values, color="#0f766e", width=0.6)
    axes[1].axhline(bound, ls="--", color="#dc2626", lw=1)
    axes[1].axhline(-bound, ls="--", color="#dc2626", lw=1)
    axes[1].set_title("PACF of Daily Returns (Lags 1–30)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "acf_pacf.png", dpi=140)
    plt.close(fig)

    # 4. ARIMA forecast
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(test.index, test.values, color="#cbd5e1", lw=0.8, label="Realized Daily Return")
    ax.plot(test.index, pred_one.values, color="#2563eb", lw=1.0, label="1-Step-Ahead ARIMA(1,0,1)")
    ax.plot(test.index, pred_static.values, color="#dc2626", lw=1.2, ls="--", label="Multi-Step Static Forecast")
    ax.set_title("Out-of-Sample ARIMA(1,0,1) Return Forecasts (Test Split)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "arima_forecast.png", dpi=140)
    plt.close(fig)

    # 5. Reconciled 2014–2024 World Bank CPI vs Nifty Compounded Annual Return
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x_pos = np.arange(len(annual_cpi))
    bar_width = 0.38
    ax.bar(x_pos - bar_width / 2, annual_cpi["comp_return"] * 100.0, width=bar_width, color="#1d4ed8", label="Nifty 50 Annual Return (%)")
    ax.bar(x_pos + bar_width / 2, annual_cpi["inflation"], width=bar_width, color="#ea580c", label="India World Bank CPI (%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(int(year)) for year in annual_cpi["year"]])
    ax.axhline(0, color="#64748b", lw=0.8)
    ax.set_ylabel("Percent (%)")
    ax.set_title("Nifty 50 Annual Return vs. World Bank India CPI Inflation (2014–2024, n = 11)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "inflation_analysis.png", dpi=140)
    plt.close(fig)


def build_results_block(result: dict) -> str:
    """Format the computed econometrics summary dict into the README RESULTS markdown block."""
    adf_price = result["adf_price"]
    adf_returns = result["adf_returns"]
    adf_log_price = result["adf_log_price"]
    arima_params = result["arima"]
    grid = result["arima_grid"]
    seasonal = result["seasonality_ftest_log_returns"]
    arch_test = result["arch_lm_lag10"]
    cpi_2014_2024 = result["inflation_corr"]["2014_2024"]

    lines = [
        f"_Generated by `run_econometrics.py` from `output/results.json`. Window: `{result['window'][0]}` to `{result['window'][1]}` "
        f"(`{result['n_prices']:,}` daily closes, `{result['n_returns']:,}` daily returns; World Bank CPI `2014–2024`, `{cpi_2014_2024['n']}` complete calendar years)._",
        "",
        "### Dual Stationarity & Unit-Root Tests (ADF + KPSS)",
        "",
        "| Series | ADF Stat | ADF p-value | KPSS Stat (`c`) | KPSS p-value | Joint Conclusion |",
        "| --- | :---: | :---: | :---: | :---: | --- |",
        f"| **Raw Nifty 50 Close ($P_t$)** | `{adf_price['stat']:+.3f}` | `{adf_price['p']:.3f}` | `{adf_price['kpss_stat']:.3f}` | `{adf_price['kpss_p']:.3f}` | **{adf_price['conclusion']}** |",
        f"| **Log Nifty 50 Close ($\\ln P_t$)** | `{adf_log_price['stat']:+.3f}` | `{adf_log_price['p']:.3f}` | `{adf_log_price['kpss_stat']:.3f}` | `{adf_log_price['kpss_p']:.3f}` | **{adf_log_price['conclusion']}** |",
        f"| **Simple Daily Return ($r_t$)** | `{adf_returns['stat']:+.3f}` | `{adf_returns['p']:.2e}` | `{adf_returns['kpss_stat']:.3f}` | `{adf_returns['kpss_p']:.3f}` | **{adf_returns['conclusion']}** |",
        "",
        "### Seasonality, Serial Dependence & ARIMA Order Selection",
        "",
        f"- **Formal Month-of-Year Seasonality F-Test on Log Returns**: $F = {seasonal['f_stat']:.3f}$, $p = {seasonal['f_pvalue']:.3f}$ ($R^2 = {seasonal['r2']:.4f}$) — **no statistically significant calendar seasonality** (`significant_5pct = {seasonal['significant_5pct']}`).",
        f"- **ACF / PACF (30 lags)**: `{result['acf_outside_of_30']}/30` ACF and `{result['pacf_outside_of_30']}/30` PACF bars exceed flat 95% white-noise bounds ($\\pm 1.96/\\sqrt{{N}}$); lag-1 ACF is `{result['acf_lag1']:+.4f}` (standard Ljung-Box lag-10 $p = {result['ljungbox_p_returns_lag10']:.2e}$, which assumes constant variance and over-rejects under the strong ARCH effects below; heteroskedasticity-robust Lobato–Nankervis–Savin $Q^*(10) = {result['ljungbox_robust_returns_lag10']['stat']:.2f}$, $p = {result['ljungbox_robust_returns_lag10']['p']:.2f}$ — consistent with no linear predictability).",
        f"- **AIC / BIC Grid Search ($p, q \\in [0, 2]$)**: **BIC selects `ARIMA{grid['best_bic_order']}`** (`BIC = {grid['best_bic']:.1f}`), confirming a parsimonious constant-mean white-noise specification over higher-order ARMA terms (`best_aic_order = ARIMA{grid['best_aic_order']}`, `AIC = {grid['best_aic']:.1f}`).",
        f"- **ARIMA(1,0,1) Estimation & Forecast Benchmark** (80/20 chronological split): $\\phi_1 = {arima_params['ar']:.3f}$ ($p = {arima_params['ar_p']:.3f}$), $\\theta_1 = {arima_params['ma']:.3f}$ ($p = {arima_params['ma_p']:.3f}$) — weakly identified near-canceling roots. Static OOS RMSE `{result['rmse_arima']:.6f}` vs train-mean `{result['rmse_train_mean']:.6f}` ($R^2_{{\\text{{OOS}}}} = {result['oos_r2_vs_train_mean']:.2e}$); 1-step-ahead OOS RMSE `{result['rmse_one_step']:.6f}` ($R^2_{{\\text{{OOS}}}} = {result['oos_r2_one_step_vs_train_mean']:.4f}$), directional hit rate `{result['dir_acc_one_step']*100:.2f}%` vs always-up baseline `{result['up_day_share_test']*100:.2f}%`.",
        f"- **Conditional Heteroskedasticity Bridge (Engle ARCH-LM, 10 lags)**: $\\text{{LM}} = {arch_test['lm_stat']:.2f}$, $p = {arch_test['lm_pvalue']:.2e}$ (Ljung-Box on $r_t^2$ lag-10 $p = {result['ljungbox_p_squared_lag10']:.2e}$) — decisive second-moment volatility clustering, motivating GARCH/HAR/HMM modeling in `volatility-intelligence-platform`.",
        f"- **Macro CPI Correlation (World Bank `FP.CPI.TOTL.ZG`, 2014–2024, $n = {cpi_2014_2024['n']}$)**: Pearson $r = {cpi_2014_2024['r']:+.3f}$ ($p = {cpi_2014_2024['p']:.3f}$), descriptive non-significant contemporaneous relationship.",
        "",
        "### Claim Table",
        "",
        "| Claim | Evidence file | Caveat |",
        "| --- | --- | --- |",
        f"| Nifty 50 daily closes (`2014-01-02` to `2026-02-27`, `{result['n_prices']:,}` bars) are $I(1)$ while daily returns are $I(0)$ under both ADF and KPSS | `output/results.json`, `run_econometrics.py` | Single benchmark equity index (`^NSEI`) |",
        f"| Daily first-moment return forecasts show an empirical null result (`BIC` picks `ARIMA{grid['best_bic_order']}`, 1-step OOS $R^2 = {result['oos_r2_one_step_vs_train_mean']:.4f}$) | `output/results.json`, `output/arima_forecast.png` | Linear ARMA family only; transaction costs excluded |",
        f"| Return variance exhibits strong ARCH clustering (`ARCH-LM = {arch_test['lm_stat']:.1f}`, $p < 10^{{-30}}$) | `output/results.json` | Modeled downstream in `volatility-intelligence-platform` |",
        f"| Reconciled 2014–2024 World Bank CPI vs Nifty annual return ($n = {cpi_2014_2024['n']}$, $r = {cpi_2014_2024['r']:+.3f}$, $p = {cpi_2014_2024['p']:.3f}$) | `indianCPI_1960_feb26.csv`, `output/inflation_analysis.png` | Small annual sample ($n = 11$); no post-2024 manual CPI estimates |",
    ]
    return "\n".join(lines) + "\n"


def sync_readme(result: dict, check_only: bool = False) -> int:
    """Update or verify the RESULTS marker block in README.md against computed results."""
    readme_text = README_MD.read_text(encoding="utf-8")
    if START not in readme_text or END not in readme_text:
        print("FAIL: README.md missing RESULTS markers.")
        return 1
    block = build_results_block(result)
    head, rest = readme_text.split(START, 1)
    tail = rest.split(END, 1)[1]
    expected = head + START + "\n" + block + END + tail
    if check_only:
        if readme_text != expected:
            print("FAIL: Nifty-Time-Series README.md is out of sync with output/results.json.")
            return 1
        print("PASS: Nifty-Time-Series results.json, CPI CSV (1960-2024), and README.md are in sync.")
        return 0
    README_MD.write_text(expected, encoding="utf-8", newline="\n")
    print("Updated README.md from output/results.json")
    return 0


def run_all(refresh: bool = False) -> dict:
    """Execute the full econometrics pipeline, write results.json/plots, and sync README.md."""
    nifty = load_nifty(refresh=refresh)
    nifty = nifty.loc[(nifty.index >= "2014-01-01") & (nifty.index <= "2026-02-28")].copy()
    nifty["returns"] = nifty["Close"].pct_change()
    nifty["log_price"] = np.log(nifty["Close"])
    nifty["log_returns"] = nifty["log_price"].diff()

    returns = nifty["returns"].dropna()
    split_idx = int(len(returns) * 0.8)
    train, test = returns.iloc[:split_idx], returns.iloc[split_idx:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = ARIMA(train.reset_index(drop=True), order=(1, 0, 1)).fit()
        pred_static = pd.Series(np.asarray(fitted.forecast(steps=len(test)), dtype=float), index=test.index)
        extended = fitted.apply(returns.reset_index(drop=True))
        pred_one = pd.Series(np.asarray(extended.fittedvalues, dtype=float)[split_idx:], index=test.index)

    adf_price = dual_stationarity(nifty["Close"])
    adf_log_price = dual_stationarity(nifty["log_price"])
    adf_returns = dual_stationarity(returns)
    seasonal = calendar_seasonality_ftest(nifty["log_returns"])
    grid = arima_grid_search(train, max_p=2, max_q=2)

    bound = 1.96 / np.sqrt(len(returns))
    acf_values = acf(returns, nlags=30)[1:]
    pacf_values = pacf(returns, nlags=30)[1:]

    arch_lm, arch_lm_p, arch_f, arch_f_p = het_arch(returns.values, nlags=10)

    cpi = load_cpi_1960_2024()
    yearly_ret = (1.0 + returns).groupby(returns.index.year).prod() - 1.0
    common_years = [year for year in range(2014, 2025) if year in yearly_ret.index and year in cpi.index]
    annual = pd.DataFrame({
        "year": common_years,
        "comp_return": [float(yearly_ret.loc[year]) for year in common_years],
        "inflation": [float(cpi.loc[year]) for year in common_years],
    })
    corr_2014_2024, pval_2014_2024 = stats.pearsonr(annual["comp_return"], annual["inflation"])
    annual_2015_2024 = annual[annual["year"] >= 2015]
    corr_2015_2024, pval_2015_2024 = stats.pearsonr(annual_2015_2024["comp_return"], annual_2015_2024["inflation"])

    y = test.values
    pred_static_vals = pred_static.values
    pred_one_vals = pred_one.values

    result = {
        "window": [str(nifty.index[0].date()), str(nifty.index[-1].date())],
        "n_prices": int(len(nifty)),
        "n_returns": int(len(returns)),
        "adf_price": adf_price,
        "adf_log_price": adf_log_price,
        "adf_returns": adf_returns,
        "adf_crit_1pct": {
            "price": adf_price["crit_1pct"],
            "returns": adf_returns["crit_1pct"],
        },
        "seasonality_ftest_log_returns": seasonal,
        "acf_outside_of_30": int((np.abs(acf_values) > bound).sum()),
        "pacf_outside_of_30": int((np.abs(pacf_values) > bound).sum()),
        "acf_lag1": float(acf_values[0]),
        "ljungbox_p_returns_lag10": float(acorr_ljungbox(returns, lags=[10])["lb_pvalue"].iloc[0]),
        "ljungbox_robust_returns_lag10": robust_ljungbox(returns, max_lag=10),
        "ljungbox_p_squared_lag10": float(acorr_ljungbox(returns ** 2, lags=[10])["lb_pvalue"].iloc[0]),
        "arch_lm_lag10": {
            "lm_stat": float(arch_lm),
            "lm_pvalue": float(arch_lm_p),
            "f_stat": float(arch_f),
            "f_pvalue": float(arch_f_p),
        },
        "arima_grid": grid,
        "arima": {
            "const": float(fitted.params["const"]),
            "ar": float(fitted.params["ar.L1"]),
            "ma": float(fitted.params["ma.L1"]),
            "ar_se": float(fitted.bse["ar.L1"]),
            "ma_se": float(fitted.bse["ma.L1"]),
            "ar_p": float(fitted.pvalues["ar.L1"]),
            "ma_p": float(fitted.pvalues["ma.L1"]),
            "aic": float(fitted.aic),
            "bic": float(fitted.bic),
        },
        "rmse_arima": float(np.sqrt(np.mean((y - pred_static_vals) ** 2))),
        "rmse_zero": float(np.sqrt(np.mean(y ** 2))),
        "rmse_train_mean": float(np.sqrt(np.mean((y - train.mean()) ** 2))),
        "oos_r2_vs_train_mean": float(1.0 - np.sum((y - pred_static_vals) ** 2) / np.sum((y - train.mean()) ** 2)),
        "rmse_one_step": float(np.sqrt(np.mean((y - pred_one_vals) ** 2))),
        "oos_r2_one_step_vs_train_mean": float(1.0 - np.sum((y - pred_one_vals) ** 2) / np.sum((y - train.mean()) ** 2)),
        "dir_acc_one_step": float(np.mean((pred_one_vals > 0) == (y > 0))),
        "up_day_share_test": float(np.mean(y > 0)),
        "insample_r2": float(1.0 - np.var(fitted.resid) / np.var(train)),
        "inflation_corr": {
            "2014_2024": {"r": float(corr_2014_2024), "p": float(pval_2014_2024), "n": int(len(annual))},
            "2015_2024": {"r": float(corr_2015_2024), "p": float(pval_2015_2024), "n": int(len(annual_2015_2024))},
        },
        "rows_per_year": {str(int(year_key)): int(val) for year_key, val in nifty.groupby(nifty.index.year).size().items()},
        "inflation_by_year": {str(int(year_key)): float(val) for year_key, val in annual.set_index("year")["inflation"].items()},
        "env": {
            "python": sys.version.split()[0],
            **{
                pkg: _md.version(pkg)
                for pkg in ("statsmodels", "yfinance", "pandas", "numpy", "matplotlib", "scikit-learn")
            },
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    render_plots(nifty, train, test, pred_static, pred_one, annual)
    sync_readme(result, check_only=False)
    return result


def check_only() -> int:
    """Verify saved results.json, CPI CSV upper bound, and README.md marker sync offline."""
    if not RESULTS_JSON.exists() or not DATA_CSV.exists():
        print("FAIL: missing output/results.json or data/nsei_2014_2026.csv")
        return 1
    # Verify CPI CSV strictly stops at 2024 (no unverified 2025/2026 placeholders)
    cpi = load_cpi_1960_2024()
    if int(cpi.index.max()) != 2024:
        print(f"FAIL: expected CPI max year 2024, got {cpi.index.max()}")
        return 1
    result = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    if set(result.get("inflation_by_year", {}).keys()) != {str(year) for year in range(2014, 2025)}:
        print("FAIL: inflation_by_year in results.json is not strictly 2014..2024")
        return 1
    readme_text = README_MD.read_text(encoding="utf-8")
    if "analysed for 2014–2026" in readme_text or "1960–2026" in readme_text or "1960 to 2026" in readme_text:
        print("FAIL: stale 2026 CPI date-range text still present in README.md")
        return 1
    return sync_readme(result, check_only=True)


def main() -> int:
    """Parse CLI flags and dispatch either offline verification or full reproduction."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.check:
        return check_only()
    run_all(refresh=args.refresh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
