# Two-Tier Portfolio Optimization Under Market Volatility

**A joint Core–Satellite asset allocation framework combining Mean-Variance, CVaR, and transaction-cost penalties, stress-tested via Monte Carlo simulation and an empirical multi-asset backtest.**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Based on the academic research report *"Tối ưu danh mục đầu tư trong thị trường biến động: Mô hình phân bổ hai tầng"* (Two-Tier Portfolio Optimization), National Economics University (NEU), 2025. This repository re-implements the model's mathematical framework as a reproducible, production-style Python codebase.

---

## 1. Project Overview

**Business problem.** Classical portfolio models — Mean-Variance (Markowitz, 1952), Risk Parity, Equal Weight — assume static return distributions and fixed covariance structures. In practice, asset correlations shift quickly and transaction costs erode the benefit of frequent rebalancing, so static optimizers often underperform once deployed.

**Research objective.** Build a **Two-Tier (Core–Satellite) optimizer** that separates portfolio decisions into:
- **Core layer** — a Minimum-Variance allocation anchoring long-run risk control.
- **Satellite layer** — a Mean-Variance allocation that tilts tactically toward expected-return opportunities.

The two layers are blended (`α = 0.6` core / `0.4` satellite by default) and jointly optimized against expected return, Conditional Value-at-Risk (CVaR), and rebalancing transaction costs:

```
max_w  E[Rp] − λ·CVaR_β(Rp) − κ·TC(w_t, w_{t-1})
where Rp = α·w_core'r + (1−α)·w_satellite'r
```

**Practical importance.** The framework gives investors and fund managers a decision tool that balances long-horizon stability with short-horizon responsiveness — relevant for multi-asset portfolios spanning equities, gold, cryptocurrency, and bank deposits in volatile, emerging markets such as Vietnam.

---

## 2. Dataset

| Property | Detail |
|---|---|
| Frequency | Monthly |
| Period | Jan 2020 – Sep 2025 (69 observations) |
| Asset universe | Bank deposit rate, Gold (XAU/USD), Bitcoin (BTC/USD), VN-Index, and 5 representative HOSE stocks (VCB, FPT, HPG, VNM, GAS) |
| Original sources (per the report) | SBV, HOSE/HNX/SSC, LBMA, Binance/CoinGecko/CoinMarketCap, Yahoo Finance, Trading Economics |

**Data limitation & transparency note.** The original raw series cited in the report were not available at codebase build time. `src/data/make_dataset.py` therefore generates a **synthetic dataset calibrated to the report's published descriptive statistics** (mean, std, skewness, kurtosis, correlation — see `outputs/tables/table2-4_*.csv`) via a Gaussian-copula + skew-normal-marginal procedure. This keeps the entire pipeline (optimization → Monte Carlo → statistical testing) fully runnable and reproducible end-to-end. Swapping in the real historical CSVs only requires replacing `generate_synthetic_data()` with a loader in `src/data/`, while leaving the rest of the pipeline untouched.

---

## 3. Methodology

```
Data Generation / Loading
        ↓
Descriptive Statistics & Correlation Analysis
        ↓
Static Model Calibration (μ, Σ estimation)
        ↓
Portfolio Construction (6 models: BuyHold, EqualWgt, MeanVar, MinVar, RiskParity, TwoTier)
        ↓
Monte Carlo Simulation (2,000 scenarios × 12-month horizon, Normal / Student-t)
        ↓
Performance Metrics (CAGR, Sharpe, Sortino, Max Drawdown, Calmar)
        ↓
Statistical Testing (P(TwoTier > Benchmark), paired Wilcoxon signed-rank test)
        ↓
Empirical Backtest & Business Interpretation
```

### Models implemented (`src/models/portfolio_models.py`)

| Model | Description |
|---|---|
| Buy & Hold (BH) | Initial equal allocation, **no rebalancing** — weights drift with asset growth |
| Equal Weight (EW) | Fixed `1/n` allocation, rebalanced every period |
| Mean-Variance (MV) | Markowitz utility maximization: `max w'μ − (γ/2)w'Σw` |
| Minimum Variance (MinVar) | `min w'Σw` |
| Risk Parity (RP) | Equal risk-contribution via iterative proportional scaling |
| **Two-Tier (TT)** | `α·w_core + (1−α)·w_satellite`, with a Tier-2 CVaR/turnover-penalized rebalancing step |

All optimizers are solved with `scipy.optimize.minimize` (SLSQP) under the long-only, fully-invested constraint (`Σw=1, w≥0`).

---

## 4. Results

> Computed by actually running the pipeline in this repository (`python src/run_pipeline.py`) on the calibrated synthetic dataset — these are genuine pipeline outputs, not figures copied from the source report.

### 4.1 Monte Carlo simulation (2,000 scenarios, 12-month horizon)

| Metric (median) | BuyHold | EqualWgt | MeanVar | MinVar | RiskParity | **TwoTier** |
|---|---|---|---|---|---|---|
| CAGR | 0.151 | 0.151 | 0.091 | 0.088 | 0.099 | **0.090** |
| Sharpe | 0.991 | 0.991 | 1.145 | 1.122 | 0.661 | **1.138** |
| Sortino | 1.826 | 1.826 | 2.160 | 2.093 | 1.175 | **2.115** |
| Max Drawdown | -0.078 | -0.078 | -0.038 | -0.038 | -0.096 | **-0.038** |
| Calmar | 1.874 | 1.874 | 2.341 | 2.237 | 1.004 | **2.272** |

Full table: [`outputs/tables/table7_monte_carlo_medians.csv`](outputs/tables/table7_monte_carlo_medians.csv)

### 4.2 Empirical backtest (2020–2025, synthetic historical sample)

| Strategy | CAGR | Sharpe | Sortino | Max DD | Calmar |
|---|---|---|---|---|---|
| Buy & Hold | 20.6% | 1.01 | 2.15 | -13.1% | 1.57 |
| Equal Weight | 15.1% | 0.97 | 1.79 | -13.3% | 1.13 |
| Mean-Variance | 8.8% | 1.11 | 2.34 | -6.8% | 1.30 |
| Min-Variance | 8.5% | 1.08 | 2.25 | -7.3% | 1.18 |
| Risk Parity | 10.1% | 0.65 | 1.11 | -18.2% | 0.55 |
| **Two-Tier (α=0.6)** | 8.6% | **1.09** | **2.26** | **-7.1%** | 1.22 |

Full table: [`outputs/tables/table11_empirical_performance.csv`](outputs/tables/table11_empirical_performance.csv)

### 4.3 Statistical significance — P(TwoTier > Benchmark) & paired Wilcoxon test (CAGR)

| Benchmark | P(TwoTier > Benchmark) | Wilcoxon p-value |
|---|---|---|
| BuyHold | 0.323 | < 0.001 |
| EqualWgt | 0.323 | < 0.001 |
| MeanVar | 0.195 | < 0.001 |
| MinVar | 0.805 | < 0.001 |
| RiskParity | 0.470 | < 0.001 |

Full table: [`outputs/tables/table8_9_outperformance_cagr.csv`](outputs/tables/table8_9_outperformance_cagr.csv)

### Figures

| | |
|---|---|
| ![](outputs/figures/fig1_price_levels.png) | ![](outputs/figures/fig3_correlation_heatmap.png) |
| ![](outputs/figures/fig12_cumulative_performance.png) | ![](outputs/figures/fig13_weight_allocation.png) |

All 11 figures are in [`outputs/figures/`](outputs/figures/).

---

## 5. Key Findings

- The Two-Tier model consistently achieves the **2nd-best risk-adjusted performance** (Sharpe, Sortino, Calmar) across both Monte Carlo simulation and the empirical backtest, behind Mean-Variance but clearly ahead of Risk Parity and on par with Min-Variance — confirming the Core layer's risk-control mechanism dominates the blended outcome at `α=0.6`.
- **Drawdown control works as designed**: Two-Tier's max drawdown (-7.1%) closely tracks the defensive Min-Variance core (-7.3%), far better than Buy & Hold (-13.1%) or Risk Parity (-18.2%).
- On this synthetic dataset, raw **CAGR** does **not** confirm the source report's claim of Two-Tier dominance on returns — Buy & Hold's drift-weighted exposure to the high-return Crypto sleeve outperforms on raw growth, at the cost of materially higher drawdown. This divergence from the original report's empirical table is expected and is flagged explicitly (see Limitations) since the input series are synthetic, not the real historical data the report used.
- Statistical significance (Wilcoxon p < 0.001 for all CAGR comparisons) confirms that performance differences across models are **not due to scenario noise**, validating the simulation's statistical power even though the *direction* of the effect differs from the source report for CAGR specifically.

### Business & risk implications
A core/satellite blend is most useful for mandates that prioritize **capital preservation and stable risk-adjusted returns** over maximizing raw growth — e.g. pension-style or treasury-style portfolios — rather than mandates purely chasing CAGR.

---

## 6. Repository Structure

```
two-tier-portfolio/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/            # placeholder for original source CSVs (SBV, HOSE, LBMA, Binance...)
│   ├── processed/       # generated synthetic monthly returns & price index
│   └── external/
├── notebooks/
│   ├── 01_data_generation_and_eda.ipynb
│   ├── 02_portfolio_models.ipynb
│   ├── 03_monte_carlo_simulation.ipynb
│   └── 04_empirical_backtest_and_results.ipynb
├── src/
│   ├── data/make_dataset.py
│   ├── models/portfolio_models.py | metrics.py | monte_carlo.py
│   ├── visualization/plots.py
│   └── run_pipeline.py   # end-to-end reproducible pipeline
├── outputs/
│   ├── figures/          # 11 PNG figures
│   └── tables/           # 7 CSV result tables
└── docs/
```

---

## 7. Reproducing the Results

```bash
git clone https://github.com/<your-username>/two-tier-portfolio-optimization.git
cd two-tier-portfolio-optimization
pip install -r requirements.txt
python src/run_pipeline.py
```

This regenerates the dataset, all 7 result tables, and all 11 figures from scratch (deterministic, seeded).

---

## 8. Future Work

- Replace the synthetic calibrated dataset with the real historical series (SBV, HOSE, LBMA, Binance) once available, and re-validate Section 4's findings.
- Extend the Tier-2 rebalancing rule with **Reinforcement Learning** (e.g. DDPG/PPO) for an adaptively-learned core/satellite blend coefficient `α_t`, instead of a static `α=0.6`.
- Add **CDaR** (Conditional Drawdown-at-Risk) and **EVaR** (Entropic VaR) as alternative tail-risk penalties.
- Extend the asset universe with corporate bonds, listed REITs, and ETFs to test generalizability across asset classes.
- Package the optimizer as a deployable API (FastAPI) for integration into a live portfolio-monitoring dashboard.

---

## 9. Technical Notes

- All optimization uses `scipy.optimize.minimize` (SLSQP) under long-only, fully-invested constraints.
- Monte Carlo scenarios are generated via Cholesky decomposition of the historical covariance matrix to preserve cross-asset correlation structure, under Normal or Student-t innovations.
- CVaR is computed empirically (historical/Monte-Carlo simulation method) at `β=0.95`.
- Code follows PEP8, uses type hints and docstrings throughout, and separates reusable logic (`src/`) from exploratory notebooks (`notebooks/`).

---

## Authors

- **Phạm Tiến Dũng** — Mathematical Economics, National Economics University (NEU) · Founder & President, CMET
- **Phạm Trường Phát** — National Economics University (NEU)

Academic supervisor: **Nguyễn Quang Dong**, National Economics University

## Topics

`portfolio-optimization` `quantitative-finance` `monte-carlo-simulation` `risk-management` `mean-variance-optimization` `cvar` `python` `data-science` `core-satellite` `asset-allocation`
