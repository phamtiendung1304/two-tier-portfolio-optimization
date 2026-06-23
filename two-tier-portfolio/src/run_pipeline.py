"""
run_pipeline.py
================
End-to-end pipeline for the Two-Tier Portfolio Optimization study:

  1. Generate / load the monthly multi-asset return dataset.
  2. Descriptive statistics + correlation + distribution figures.
  3. Monte Carlo simulation (2,000 scenarios) across 6 models
     (BuyHold, EqualWgt, MeanVar, MinVar, RiskParity, TwoTier).
  4. Median performance, probability of outperformance, paired Wilcoxon test.
  5. Empirical backtest on the (synthetic) historical sample.
  6. Save all tables (CSV) to outputs/tables/ and figures (PNG) to
     outputs/figures/.

Run with:  python src/run_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.make_dataset import generate_synthetic_data, returns_to_price_index, ASSETS  # noqa: E402
from models.portfolio_models import all_model_weights, two_tier_rebalance  # noqa: E402
from models.monte_carlo import generate_scenarios, scenario_portfolio_returns  # noqa: E402
from models.metrics import (  # noqa: E402
    all_metrics, summarize_simulation, outperformance_table,
)
from visualization.plots import (  # noqa: E402
    plot_price_levels, plot_correlation_heatmap, plot_return_distributions,
    plot_boxplot_metric, plot_density_metric, plot_cumulative_performance,
    plot_weight_allocation,
)

TABLES_DIR = ROOT / "outputs" / "tables"
FIGS_DIR = ROOT / "outputs" / "figures"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)

N_SCENARIOS = 2000
HORIZON_MONTHS = 12
ALPHA_TWO_TIER = 0.6


def _buy_and_hold_returns(monthly_returns: np.ndarray, w0: np.ndarray) -> np.ndarray:
    """True Buy & Hold: initial weights drift with cumulative asset growth
    (no rebalancing), so portfolio return each month uses the DRIFTED weight
    from the previous period, not the fixed initial weight."""
    n_periods, n_assets = monthly_returns.shape
    values = w0.copy()  # holdings value per asset, starting at w0 (sums to 1)
    port_returns = np.zeros(n_periods)
    for t in range(n_periods):
        port_value_before = values.sum()
        port_returns[t] = (values * (monthly_returns[t] / 100.0)).sum() / port_value_before * 100.0
        values = values * (1 + monthly_returns[t] / 100.0)
    return port_returns


def main():
    print("[1/6] Generating dataset...")
    returns = generate_synthetic_data()
    prices = returns_to_price_index(returns)
    returns.to_csv(ROOT / "data" / "processed" / "monthly_returns.csv")
    prices.to_csv(ROOT / "data" / "processed" / "price_index.csv")

    desc_levels = prices.describe().T[["mean", "std", "min", "max"]]
    desc_levels["skew"] = prices.skew()
    desc_levels["kurtosis"] = prices.kurtosis()
    desc_levels.round(2).to_csv(TABLES_DIR / "table2_descriptive_levels.csv")

    desc_returns = returns.describe().T[["mean", "std", "min", "max"]]
    desc_returns["skew"] = returns.skew()
    desc_returns["kurtosis"] = returns.kurtosis()
    desc_returns.round(2).to_csv(TABLES_DIR / "table3_descriptive_returns.csv")

    corr = returns.corr()
    corr.round(3).to_csv(TABLES_DIR / "table4_correlation_matrix.csv")

    print("[2/6] Plotting descriptive figures...")
    plot_price_levels(prices, FIGS_DIR / "fig1_price_levels.png")
    plot_correlation_heatmap(corr, FIGS_DIR / "fig3_correlation_heatmap.png")
    plot_return_distributions(returns, FIGS_DIR / "fig4_return_distributions.png")

    print("[3/6] Estimating mu/cov & computing static model weights...")
    mu = returns.mean().values
    cov = returns.cov().values
    weights = all_model_weights(mu, cov, alpha=ALPHA_TWO_TIER)
    weights_table = pd.DataFrame(
        {k: v for k, v in weights.items() if not k.startswith("_")}, index=ASSETS
    )
    weights_table.round(3).to_csv(TABLES_DIR / "table12_weight_allocation.csv")
    plot_weight_allocation(weights_table, FIGS_DIR / "fig13_weight_allocation.png")

    print(f"[4/6] Running Monte Carlo simulation ({N_SCENARIOS} scenarios x {HORIZON_MONTHS}m)...")
    scenarios = generate_scenarios(
        mu, cov, n_scenarios=N_SCENARIOS, horizon_months=HORIZON_MONTHS, distribution="normal"
    )

    model_names = ["BuyHold", "EqualWgt", "MeanVar", "MinVar", "RiskParity", "TwoTier"]
    metric_results = {m: {"CAGR": [], "Sharpe": [], "Sortino": [], "MaxDrawdown": [], "Calmar": []}
                       for m in model_names}

    for name in model_names:
        w = weights[name]
        port_paths = scenario_portfolio_returns(scenarios, w)  # (n_scenarios, horizon)
        for s in range(N_SCENARIOS):
            m = all_metrics(port_paths[s])
            for k, v in m.items():
                metric_results[name][k].append(v)
        for k in metric_results[name]:
            metric_results[name][k] = np.array(metric_results[name][k])

    print("[5/6] Building simulation summary tables...")
    median_table_rows = []
    for metric_name in ["CAGR", "Sharpe", "Sortino", "MaxDrawdown", "Calmar"]:
        per_model = {m: metric_results[m][metric_name] for m in model_names}
        med = {m: np.nanmedian(v) for m, v in per_model.items()}
        med["Metric"] = metric_name
        median_table_rows.append(med)
    table7 = pd.DataFrame(median_table_rows).set_index("Metric")[model_names]
    table7.round(4).to_csv(TABLES_DIR / "table7_monte_carlo_medians.csv")

    cagr_dict = {m: metric_results[m]["CAGR"] for m in model_names}
    sharpe_dict = {m: metric_results[m]["Sharpe"] for m in model_names}
    mdd_dict = {m: metric_results[m]["MaxDrawdown"] for m in model_names}

    table8_9_cagr = outperformance_table(cagr_dict, reference="TwoTier")
    table8_9_cagr.round(4).to_csv(TABLES_DIR / "table8_9_outperformance_cagr.csv")

    plot_boxplot_metric(cagr_dict, "CAGR Distribution — Monte Carlo (2,000 scenarios)",
                         FIGS_DIR / "fig6_cagr_boxplot.png", "CAGR")
    plot_density_metric(cagr_dict, "CAGR Density — Monte Carlo", FIGS_DIR / "fig7_cagr_density.png", "CAGR")
    plot_density_metric(sharpe_dict, "Sharpe Ratio Density — Monte Carlo",
                         FIGS_DIR / "fig8_sharpe_density.png", "Sharpe")
    plot_density_metric(mdd_dict, "Max Drawdown Density — Monte Carlo",
                         FIGS_DIR / "fig9_maxdd_density.png", "Max Drawdown")
    plot_boxplot_metric(sharpe_dict, "Sharpe Ratio — Monte Carlo", FIGS_DIR / "fig10_sharpe_boxplot.png", "Sharpe")
    plot_boxplot_metric(mdd_dict, "Max Drawdown — Monte Carlo", FIGS_DIR / "fig11_maxdd_boxplot.png", "Max Drawdown")

    print("[6/6] Empirical backtest on historical (synthetic) sample...")
    empirical_rows = {}
    cum_growth = pd.DataFrame(index=returns.index)
    for name in model_names:
        w = weights[name]
        if name == "BuyHold":
            # True buy & hold: weights drift with asset growth, no rebalancing
            port_returns = _buy_and_hold_returns(returns.values, w)
        else:
            port_returns = (returns.values @ w)
        empirical_rows[name] = all_metrics(port_returns)
        cum_growth[name] = np.cumprod(1 + port_returns / 100.0)

    table11 = pd.DataFrame(empirical_rows).T[["CAGR", "Sharpe", "Sortino", "MaxDrawdown", "Calmar"]]
    table11.round(4).to_csv(TABLES_DIR / "table11_empirical_performance.csv")
    plot_cumulative_performance(cum_growth, FIGS_DIR / "fig12_cumulative_performance.png")

    print("\n=== Monte Carlo median performance (Table 7) ===")
    print(table7.round(3))
    print("\n=== Empirical backtest performance (Table 11) ===")
    print(table11.round(3))
    print("\n=== P(TwoTier > Benchmark) & Wilcoxon p-value, CAGR (Table 8-9) ===")
    print(table8_9_cagr.round(4))
    print("\nAll tables saved to:", TABLES_DIR)
    print("All figures saved to:", FIGS_DIR)


if __name__ == "__main__":
    main()
