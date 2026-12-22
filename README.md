# Nifty 50 Time Series Analysis & Return Predictability Research

[![Empirical Econometrics](https://img.shields.io/badge/Econometrics-ADF%20%7C%20ARIMA-blue)](#8-results--evaluation)
[![Stationarity](https://img.shields.io/badge/Returns%20Stationarity-p%20%3C%200.001-10b981)](#8-results--evaluation)
[![EMH Verification](https://img.shields.io/badge/EMH%20Baseline-Consistent%20%28Null%20Result%29-purple)](#2-why-it-was-built)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#15-license--disclaimer)

An empirical quantitative econometrics research study and reproducible CLI (`run_econometrics.py`) investigating the predictability of daily **Nifty 50 (`^NSEI`)** prices and returns (`2014–2026`), alongside annual World Bank Indian CPI inflation (`1960–2024`, analysed for `2014–2024`). The project tests stationarity under **ADF + KPSS**, formal log-return calendar seasonality, and **ARIMA** order selection (`AIC`/`BIC` grid + out-of-sample forecasts). The core first-moment finding is an empirical **null result** ($R^2_{\text{OOS}} \approx 0$), paired with decisive **ARCH-LM** conditional heteroskedasticity ($p < 10^{-30}$) motivating volatility regime modeling downstream.

---

## Quick Start & Repo Layout

```bash
pip install -r requirements.txt
python run_econometrics.py --check   # fast offline verification of results.json, CPI CSV & README sync
python -m pytest -q                  # run offline unit tests
python run_econometrics.py           # full reproduction -> output/results.json, plots & README.md
```

- `run_econometrics.py` — deterministic CLI econometrics suite, plot generator, `--check` gate, and README sync.
- `main.ipynb` — interactive notebook mirror of the research workflow.
- `data/nsei_2014_2026.csv` — cached Nifty 50 (`^NSEI`) daily OHLCV (`2014-01-02` to `2026-02-27`).
- `indianCPI_1960_feb26.csv` — annual World Bank India CPI inflation (`1960–2024`).
- `output/` — generated `results.json` and 5 diagnostic PNG plots.
- `tests/test_econometrics.py` — offline unit & sync tests.

---

## Table of Contents

- [1. What This Project Does](#1-what-this-project-does)
- [2. Why It Was Built](#2-why-it-was-built)
- [3. System Architecture](#3-system-architecture)
- [4. Tech Stack & Libraries](#4-tech-stack--libraries)
- [5. Data](#5-data)
- [6. Step-by-Step Pipeline](#6-step-by-step-pipeline)
- [7. Problems Faced & How We Solved Them](#7-problems-faced--how-we-solved-them)
- [8. Results & Evaluation](#8-results--evaluation)
- [9. Project Structure](#9-project-structure)
- [10. Getting Started](#10-getting-started)
- [11. Generated Diagnostic Artifacts](#11-generated-diagnostic-artifacts)
- [12. Connected Portfolio Projects](#12-connected-portfolio-projects)
- [13. Limitations & Known Issues](#13-limitations--known-issues)
- [14. Roadmap / Future Expansion](#14-roadmap--future-expansion)
- [15. License & Disclaimer](#15-license--disclaimer)

---

## 1. What This Project Does

Given 12 years of daily Nifty 50 closes (2014 to 2026) and annual Indian CPI inflation (World Bank `FP.CPI.TOTL.ZG`, 1960 to 2024; the 11 complete calendar years 2014 to 2024 are analysed), this research study:

- **Tests Dual Stationarity & Unit Roots**: Evaluates raw price levels, log prices, and simple daily returns side-by-side under Augmented Dickey-Fuller (ADF) and Kwiatkowski-Phillips-Schmidt-Shin (KPSS) tests.
- **Tests Calendar Seasonality Formally**: Pairs visual weekly multiplicative decomposition (`period = 52`) with an OLS month-of-year F-test on stationary daily log returns.
- **Analyzes Serial Correlation & ARCH Clustering**: Computes ACF/PACF up to 30 lags plus Ljung-Box and Engle's ARCH-LM tests.
- **Selects & Evaluates ARIMA Models**: Runs an AIC/BIC grid over $ARIMA(p,0,q)$ ($p,q \in [0,2]$) and benchmarks $ARIMA(1,0,1)$ static and 1-step-ahead out-of-sample forecasts.
- **Contextualizes Macro Inflation**: Compares annual Indian CPI inflation (2014 to 2024 World Bank actuals, from `indianCPI_1960_feb26.csv`) with compounded yearly Nifty returns (see `output/results.json`).

---

## 2. Why It Was Built

A common trap in quantitative finance is forcing machine learning algorithms onto raw price levels or daily returns expecting directional alpha. This research demonstrates systematically why that approach fails:

- **Prices are Non-Stationary**: Index levels exhibit stochastic drift and unit roots; training models directly on non-stationary price levels produces spurious regressions.
- **No Usable Linear Signal in Daily Returns**: At daily intervals, information is rapidly priced in. Past return signs provide virtually zero statistical leverage for predicting tomorrow's return direction.
- **Signal Lives in Variance, Not Mean Drift**: While daily directional mean return is unpredictable (out-of-sample R-squared about 0), return **variance** exhibits significant volatility clustering (Mandelbrot, 1963).
- **The Empirical Null Result as a Foundational Stepping Stone**: Proving the null result on first-moment return drift (R-squared about 0) provides the mathematical and economic justification for shifting focus to second-moment modeling (GARCH and Hidden Markov Models) in the Volatility Intelligence Platform.

---

## 3. System Architecture

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        DATA INGESTION & CACHING                        │
│                                                                        │
│   ├── Cached CSV        ──► data/nsei_2014_2026.csv (--refresh via yf) │
│   └── Local CSV         ──► Indian World Bank CPI Series (1960–2024)   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     ECONOMETRIC ANALYSIS PIPELINE                      │
│                  (run_econometrics.py / main.ipynb)                    │
│                                                                        │
│   1. Dual Stationarity Testing (ADF + KPSS)                            │
│      ├── Raw Prices:  ADF = +0.059 (p = 0.963), KPSS = 8.466 ──► I(1)  │
│      └── Returns:     ADF = -15.362 (p < 0.001), KPSS = 0.033 ──► I(0) │
│                                                                        │
│   2. Decomposition (period=52) & OLS Month-of-Year F-Test              │
│                                                                        │
│   3. Serial Dependence & Volatility Clustering (30 lags)               │
│      └── ACF/PACF, Ljung-Box, Engle ARCH-LM (p < 1e-30)                │
│                                                                        │
│   4. ARIMA(p,0,q) AIC/BIC Grid Search & Forecast Evaluation            │
│      └── BIC selects ARIMA(0,0,0); ARIMA(1,0,1) OOS R² ≈ 0             │
│                                                                        │
│   5. Macro CPI Inflation Contextualization (2014–2024, n = 11)         │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     GENERATED RESEARCH ARTIFACTS                       │
│                                                                        │
│   output/results.json            output/nifty_overview.png             │
│   output/decomposition.png       output/acf_pacf.png                   │
│   output/arima_forecast.png      output/inflation_analysis.png         │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Tech Stack & Libraries

| Library / Tool | Tested version | Purpose | Rationale |
| --- | --- | --- | --- |
| **Python** | `3.15.2` (every version in this table is recorded in `output/results.json` under env) | Core programming runtime | High-performance ecosystem for scientific computing and econometrics |
| **statsmodels** | `0.15.0` | Econometric modeling | Industry-standard suite for ADF unit-root tests, ACF/PACF, and ARIMA estimation |
| **yfinance** | `1.8.0` | Market data ingestion | Direct, programmatic retrieval of 12 years of Nifty 50 (`^NSEI`) daily closes |
| **pandas** | `3.1.1` | Time series manipulation | Datetime indexing, daily return calculation, and CPI tabular parsing |
| **numpy** | `2.5.5` | Numerical computing | Array manipulations, logarithmic transforms, and statistical aggregations |
| **scipy** | transitive (`statsmodels`) | Statistical tests | `scipy.stats.pearsonr` for annual CPI vs Nifty return correlation |
| **matplotlib** | `3.11.2` | Diagnostic plotting | Multi-panel diagnostic figures exported to publication PNG files |
| **scikit-learn** | `1.9.1` | Evaluation metrics | Baseline mean squared error and scoring routines |

---

## 5. Data

- **Financial Market Data**:
  - **Asset**: Nifty 50 Index (`^NSEI`).
  - **Source**: Yahoo Finance API.
  - **Horizon**: 2014-01-02 to 2026-02-27 (2,988 daily closes, 2,987 returns; fixed window).
  - **Attributes**: Open, High, Low, Close, Volume (yfinance auto_adjust=True; only Close is used).
- **Macroeconomic Inflation Data**:
  - **Asset**: Indian Consumer Price Index (CPI).
  - **Source**: `indianCPI_1960_feb26.csv`.
  - **Horizon**: 1960 to 2024 annual World Bank observations (`FP.CPI.TOTL.ZG`); only 2014 to 2024 (11 complete calendar years) is used for the correlation analysis.
- **Preprocessing Applied**:
  - Simple daily return: $r_t = P_t / P_{t-1} - 1$ (pandas pct_change).
  - Conversion of non-stationary raw price levels to simple daily returns.
  - DateTime alignment and missing value validation.

---

## 6. Step-by-Step Pipeline

1. **Market Data Retrieval & Cache (`run_econometrics.py`)**: Load cached daily `^NSEI` closes (`2014-01-02` to `2026-02-27`) from `data/nsei_2014_2026.csv`, or pass `--refresh` to re-download `2014-01-01`..`2026-03-01` via Yahoo Finance.
2. **Dual Stationarity & Unit-Root Testing**: Run both ADF and KPSS (`regression="c"`) on raw prices, log prices, and simple daily returns to verify integration order $I(1)$ vs $I(0)$.
3. **Time Series Decomposition & Calendar Seasonality**: Apply multiplicative decomposition (`seasonal_decompose`, `period = 52`) to weekly-average closes and run a formal OLS month-of-year F-test on daily log returns.
4. **Autocorrelation & Volatility Clustering**: Compute ACF/PACF across 30 daily lags with 95% white-noise bounds ($\pm 1.96/\sqrt{N}$), Ljung-Box (returns & squared returns), and Engle's ARCH-LM test (10 lags).
5. **ARIMA Grid Search & Forecast Evaluation**: Run an AIC/BIC grid over $ARIMA(p,0,q)$ ($p, q \in [0, 2]$) and benchmark $ARIMA(1,0,1)$ static and 1-step-ahead out-of-sample forecasts against zero and train-mean baselines.
6. **Macroeconomic CPI Analysis**: Parse `indianCPI_1960_feb26.csv` and compare 2014 to 2024 annual World Bank inflation with compounded yearly Nifty returns (11 complete calendar years).
7. **Artifact & README Sync**: Write `output/results.json`, export all diagnostic PNGs to `output/`, and sync the Section 8 results block in `README.md`.

---

## 7. Problems Faced & How We Solved Them

| Problem | Impact | How We Got Around It |
| --- | --- | --- |
| **Raw price series is non-stationary** (unit root present) | Cannot apply ARIMA or linear time-series econometric models directly on raw price levels — producing spurious regressions and invalid statistical inferences | Converted prices to **simple daily returns** ($r_t = P_t/P_{t-1} - 1$), which the Augmented Dickey-Fuller test confirmed is stationary at the 1% significance level ($p < 0.001$, ADF statistic $-15.36$, 11 lags) |
| **ARIMA coefficients were statistically insignificant** | Both AR(1) and MA(1) parameters had $p > 0.05$, meaning the model could not detect linear predictive structure in daily returns | Accepted the **null result as the core empirical finding** — this is consistent with the weak-form Efficient Market Hypothesis (EMH). No identifiable linear AR/MA signal in daily returns (the fitted ar and ma nearly cancel with large standard errors, so the p-values mean weakly identified; Ljung-Box at lag 10 still rejects white noise), motivating the architectural pivot toward second-moment volatility modeling |
| **Overfitting temptation** with higher-order ARIMA(p,d,q) | Fitting ARIMA(5,1,5) or higher orders would capture transient noise and create false illusion of in-sample explanatory power | Deliberately restricted to **parsimonious ARIMA(1,0,1)** — the minimal non-trivial specification. ACF/PACF show small but detectable serial correlation (8 of 30 ACF and 7 of 30 PACF bars outside the 95% bounds; lag-1 ACF -0.014), far too small to give a usable forecast, so higher orders were not pursued |
| **Multi-step ARIMA forecast collapsed to the sample mean** | Out-of-sample directional predictions flatlined at near-zero drift while realized market prices fluctuated wildly | Recognised this as a property of the multi-step test (any stationary ARMA decays to its mean), added a one-step-ahead forecast (`arima_forecast.png` shows both), found no measurable skill there either (R-squared vs train mean 0.0006), and directed quantitative attention to variance-process modeling (GARCH, HMM) |

---

## 8. Results & Evaluation

<!-- RESULTS:START -->
_Generated by `run_econometrics.py` from `output/results.json`. Window: `2014-01-02` to `2026-02-27` (`2,988` daily closes, `2,987` daily returns; World Bank CPI `2014–2024`, `11` complete calendar years)._

### Dual Stationarity & Unit-Root Tests (ADF + KPSS)

| Series | ADF Stat | ADF p-value | KPSS Stat (`c`) | KPSS p-value | Joint Conclusion |
| --- | :---: | :---: | :---: | :---: | --- |
| **Raw Nifty 50 Close ($P_t$)** | `+0.059` | `0.963` | `8.466` | `0.010` | **Non-Stationary I(1)** |
| **Log Nifty 50 Close ($\ln P_t$)** | `-0.880` | `0.794` | `8.798` | `0.010` | **Non-Stationary I(1)** |
| **Simple Daily Return ($r_t$)** | `-15.362` | `3.60e-28` | `0.033` | `0.100` | **Stationary I(0)** |

### Seasonality, Serial Dependence & ARIMA Order Selection

- **Formal Month-of-Year Seasonality F-Test on Log Returns**: $F = 0.807$, $p = 0.634$ ($R^2 = 0.0030$) — **no statistically significant calendar seasonality** (`significant_5pct = False`).
- **ACF / PACF (30 lags)**: `8/30` ACF and `7/30` PACF bars exceed flat 95% white-noise bounds ($\pm 1.96/\sqrt{N}$); lag-1 ACF is `-0.0143` (Ljung-Box lag-10 $p = 1.51e-08$).
- **AIC / BIC Grid Search ($p, q \in [0, 2]$)**: **BIC selects `ARIMA(0,0,0)`** (`BIC = -14975.8`), confirming a parsimonious constant-mean white-noise specification over higher-order ARMA terms (`best_aic_order = ARIMA(0,0,0)`, `AIC = -14987.3`).
- **ARIMA(1,0,1) Estimation & Forecast Benchmark** (80/20 chronological split): $\phi_1 = 0.391$ ($p = 0.710$), $\theta_1 = -0.397$ ($p = 0.704$) — weakly identified near-canceling roots. Static OOS RMSE `0.007992` vs train-mean `0.007992` ($R^2_{\text{OOS}} = 3.76e-06$); 1-step-ahead OOS RMSE `0.007990` ($R^2_{\text{OOS}} = 0.0006$), directional hit rate `53.18%` vs always-up baseline `53.18%`.
- **Conditional Heteroskedasticity Bridge (Engle ARCH-LM, 10 lags)**: $\text{LM} = 834.66$, $p = 7.26e-173$ (Ljung-Box on $r_t^2$ lag-10 $p = 0.00e+00$) — decisive second-moment volatility clustering, motivating GARCH/HAR/HMM modeling in `volatility-intelligence-platform`.
- **Macro CPI Correlation (World Bank `FP.CPI.TOTL.ZG`, 2014–2024, $n = 11$)**: Pearson $r = +0.107$ ($p = 0.754$), descriptive non-significant contemporaneous relationship.

### Claim Table

| Claim | Evidence file | Caveat |
| --- | --- | --- |
| Nifty 50 daily closes (`2014-01-02` to `2026-02-27`, `2,988` bars) are $I(1)$ while daily returns are $I(0)$ under both ADF and KPSS | `output/results.json`, `run_econometrics.py` | Single benchmark equity index (`^NSEI`) |
| Daily first-moment return forecasts show an empirical null result (`BIC` picks `ARIMA(0,0,0)`, 1-step OOS $R^2 = 0.0006$) | `output/results.json`, `output/arima_forecast.png` | Linear ARMA family only; transaction costs excluded |
| Return variance exhibits strong ARCH clustering (`ARCH-LM = 834.7`, $p < 10^{-30}$) | `output/results.json` | Modeled downstream in `volatility-intelligence-platform` |
| Reconciled 2014–2024 World Bank CPI vs Nifty annual return ($n = 11$, $r = +0.107$, $p = 0.754$) | `indianCPI_1960_feb26.csv`, `output/inflation_analysis.png` | Small annual sample ($n = 11$); no post-2024 manual CPI estimates |
<!-- RESULTS:END -->

---

## 9. Project Structure

```text
Nifty-Time-Series/
├── .github/workflows/
│   └── ci.yml                  # GitHub Actions CI (run_econometrics.py --check & pytest)
├── data/
│   └── nsei_2014_2026.csv      # Cached Nifty 50 daily OHLCV (2014-01-02 to 2026-02-27)
├── output/                     # Generated diagnostic visualizations & results.json
│   ├── results.json            # Saved econometric test statistics & forecast metrics
│   ├── nifty_overview.png      # 12-year price trajectory & daily returns
│   ├── decomposition.png       # Seasonal and trend decomposition
│   ├── acf_pacf.png            # Autocorrelation and Partial Autocorrelation plots
│   ├── arima_forecast.png      # Out-of-sample ARIMA forecast vs actual realization
│   └── inflation_analysis.png  # Yearly compounded Nifty return vs World Bank CPI, 2014 to 2024
├── tests/
│   └── test_econometrics.py    # Offline unit & README sync tests
├── fresh_clone_test.sh         # Clean-clone verification script
├── indianCPI_1960_feb26.csv    # World Bank Indian Consumer Price Index dataset (1960–2024)
├── main.ipynb                  # Primary research notebook (EDA, ADF, ARIMA, CPI)
├── requirements.txt            # Python dependencies (>= bounds)
├── run_econometrics.py         # Deterministic CLI reproduction, --check gate & README sync
├── LICENSE                     # MIT License
└── README.md                   # Project documentation
```

---

## 10. Getting Started

### Prerequisites

- Python (tested on `3.15.2`; `requirements.txt` uses `>=` bounds and exact tested versions are recorded in `output/results.json`)
- Jupyter Notebook or JupyterLab (optional — only needed to run `main.ipynb` interactively)

### 1. Environment Setup

```bash
git clone https://github.com/RaajitSingh1306/Nifty-Time-Series.git
cd "Nifty-Time-Series"

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Reproducible CLI & Verification

```bash
python run_econometrics.py            # run full econometrics suite -> output/results.json, plots & README.md
python run_econometrics.py --refresh  # re-download 2014-01-01..2026-03-01 ^NSEI via yfinance if online
python run_econometrics.py --check    # fast offline verification (seconds)
python -m pytest -q
```

### 3. Launch Interactive Notebook

```bash
jupyter notebook main.ipynb
# or
jupyter lab
```

Select **Run All Cells**. The notebook will:

1. Fetch Nifty 50 (`^NSEI`) daily data for the fixed window 2014-01-01 to 2026-03-01 via Yahoo Finance.
2. Load local CPI inflation records from `indianCPI_1960_feb26.csv`.
3. Compute ADF statistics, decomposition, ACF/PACF graphs, and ARIMA models.
4. Export diagnostic figures and `output/results.json` (source of the numbers quoted here) to `output/`. Use Restart and Run All so cells execute in order (rerun = reopen main.ipynb and Restart and Run All; results.json is rewritten and its env block records the Python and package versions used). The data window is fixed at 2014-01-01 to 2026-03-01.

---

## 11. Generated Diagnostic Artifacts

| Artifact | Description |
| --- | --- |
| `output/nifty_overview.png` | Dual-panel visualization showing 12-year Nifty 50 closing price curve and daily simple return oscillations. |
| `output/decomposition.png` | Multiplicative decomposition of weekly-average closes (period 52) into trend, seasonal and residual components; seasonality is weak and likely an artefact. |
| `output/acf_pacf.png` | Bounds over 30 lags: 8 of 30 ACF and 7 of 30 PACF bars fall outside; lag-1 ACF is -0.014 (economically negligible). |
| `output/arima_forecast.png` | Multi-step and one-step ARIMA forecasts vs realized returns; the multi-step line is flat at the train mean by construction. |
| `output/inflation_analysis.png` | Compounded yearly Nifty return vs Indian CPI inflation, 2014 to 2024 (11 points; r = +0.107, descriptive). |

---

## 12. Connected Portfolio Projects

- [Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform)
- [Nifty Sector Rotation](https://github.com/RaajitSingh1306/Nifty-Sector-Rotation)
- [Finance KPI](https://github.com/RaajitSingh1306/Finance_Kpi)

---

## 13. Limitations & Known Issues

- **Linear Model Restriction**: Evaluates linear autoregression (ARIMA) only; does not test non-linear recurrent networks (LSTM/GRU) or Transformer architectures in this notebook.
- **Descriptive Inflation Analysis**: The Indian CPI exploration (`2014–2024`, $n = 11$) is descriptive; it does not perform Johansen cointegration tests between monthly inflation indices and equity multiples.
- **Single Index Focus**: Analysis is restricted to the Nifty 50 benchmark (`^NSEI`); does not contrast findings against small-cap indices or commodities.

---

## 14. Roadmap / Future Expansion

- [ ] **Johansen Cointegration & VECM**: Implement Vector Error Correction Models (VECM) between Indian CPI, G-Sec yields, and Nifty 50.
- [ ] **GARCH Residual Bridge**: Add GARCH(1,1) diagnostic code directly to demonstrate the shift from return-level randomness to second-moment volatility clustering.
- [ ] **Deep Learning Baseline**: Implement an LSTM baseline to empirically prove that deep neural networks also fail to beat the random-walk benchmark on daily raw returns.

---

## 15. License & Disclaimer

### License

This project is licensed under the [MIT License](LICENSE).

### Disclaimer

This research is conducted solely for quantitative econometrics education and portfolio analysis. It does not constitute investment advice or trading recommendations.
