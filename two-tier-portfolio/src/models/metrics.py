"""
metrics.py
==========
Performance & risk metrics, plus the statistical-comparison toolkit (paired
Wilcoxon signed-rank test, probability of outperformance) used to benchmark
the Two-Tier model against standard allocators, following the report's
"Chỉ tiêu đánh giá hiệu quả" (Section 2.5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def cagr(monthly_returns: np.ndarray, periods_per_year: int = 12) -> float:
    """Compound Annual Growth Rate from a series of periodic returns (in %)."""
    r = np.asarray(monthly_returns) / 100.0
    growth = np.prod(1 + r)
    years = len(r) / periods_per_year
    if years <= 0 or growth <= 0:
        return np.nan
    return growth ** (1 / years) - 1


def sharpe_ratio(monthly_returns: np.ndarray, rf_monthly: float = 0.0, periods_per_year: int = 12) -> float:
    r = np.asarray(monthly_returns) / 100.0
    excess = r - rf_monthly
    if excess.std(ddof=1) == 0:
        return np.nan
    return (excess.mean() / excess.std(ddof=1)) * np.sqrt(periods_per_year)


def sortino_ratio(monthly_returns: np.ndarray, rf_monthly: float = 0.0, periods_per_year: int = 12) -> float:
    r = np.asarray(monthly_returns) / 100.0
    excess = r - rf_monthly
    downside = excess[excess < 0]
    downside_std = downside.std(ddof=1) if len(downside) > 1 else np.nan
    if not downside_std or downside_std == 0:
        return np.nan
    return (excess.mean() / downside_std) * np.sqrt(periods_per_year)


def max_drawdown(monthly_returns: np.ndarray) -> float:
    r = np.asarray(monthly_returns) / 100.0
    cum = np.cumprod(1 + r)
    peak = np.maximum.accumulate(cum)
    drawdown = (cum - peak) / peak
    return float(drawdown.min())  # negative number


def calmar_ratio(monthly_returns: np.ndarray, periods_per_year: int = 12) -> float:
    mdd = abs(max_drawdown(monthly_returns))
    if mdd == 0:
        return np.nan
    return cagr(monthly_returns, periods_per_year) / mdd


def all_metrics(monthly_returns: np.ndarray) -> dict:
    return {
        "CAGR": cagr(monthly_returns),
        "Sharpe": sharpe_ratio(monthly_returns),
        "Sortino": sortino_ratio(monthly_returns),
        "MaxDrawdown": max_drawdown(monthly_returns),
        "Calmar": calmar_ratio(monthly_returns),
    }


# ----------------------------------------------------------------------
# Cross-model statistical comparison
# ----------------------------------------------------------------------

def probability_of_outperformance(metric_tt: np.ndarray, metric_bm: np.ndarray) -> float:
    """P(TwoTier > Benchmark) across paired Monte Carlo scenarios (NaN-safe)."""
    metric_tt = np.asarray(metric_tt)
    metric_bm = np.asarray(metric_bm)
    mask = ~(np.isnan(metric_tt) | np.isnan(metric_bm))
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(metric_tt[mask] > metric_bm[mask]))


def paired_wilcoxon(metric_tt: np.ndarray, metric_bm: np.ndarray) -> tuple[float, float]:
    """Paired Wilcoxon signed-rank test between Two-Tier and a benchmark
    across Monte Carlo scenarios (NaN-safe). Returns (statistic, p_value)."""
    metric_tt = np.asarray(metric_tt)
    metric_bm = np.asarray(metric_bm)
    mask = ~(np.isnan(metric_tt) | np.isnan(metric_bm))
    metric_tt, metric_bm = metric_tt[mask], metric_bm[mask]
    diff = metric_tt - metric_bm
    if len(diff) == 0 or np.allclose(diff, 0):
        return np.nan, 1.0
    stat, p = stats.wilcoxon(metric_tt, metric_bm)
    return float(stat), float(p)


def summarize_simulation(metric_dict: dict[str, np.ndarray], reference: str = "TwoTier") -> pd.DataFrame:
    """
    Build the median performance table (report's Table 7) across all models.
    `metric_dict` maps model_name -> array of scenario values for ONE metric.
    NaN-safe: a small share of scenarios can produce undefined Sortino/Calmar
    (e.g. no downside months in that scenario) and are excluded from the
    median/percentile calculation.
    """
    rows = {name: {"median": np.nanmedian(vals), "p05": np.nanpercentile(vals, 5),
                   "p95": np.nanpercentile(vals, 95)} for name, vals in metric_dict.items()}
    return pd.DataFrame(rows).T


def outperformance_table(metric_dict: dict[str, np.ndarray], reference: str = "TwoTier") -> pd.DataFrame:
    """Report's Table 8 + Table 9: P(TwoTier > Benchmark) and Wilcoxon p-values."""
    ref = metric_dict[reference]
    records = []
    for name, vals in metric_dict.items():
        if name == reference:
            continue
        prob = probability_of_outperformance(ref, vals)
        _, p = paired_wilcoxon(ref, vals)
        records.append({"Benchmark": name, "P(TwoTier>Benchmark)": prob, "Wilcoxon_p": p})
    return pd.DataFrame(records).set_index("Benchmark")
