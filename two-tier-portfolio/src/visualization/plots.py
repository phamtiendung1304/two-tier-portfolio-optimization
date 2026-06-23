"""
plots.py
========
Plotting utilities for the Two-Tier Portfolio Optimization study.
Consistent styling across all figures saved to outputs/figures/.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PALETTE = {
    "BuyHold": "#9CA3AF",
    "EqualWgt": "#60A5FA",
    "MeanVar": "#34D399",
    "MinVar": "#FBBF24",
    "RiskParity": "#F472B6",
    "TwoTier": "#1E3A8A",
}

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def plot_price_levels(prices: pd.DataFrame, path: str):
    fig, ax = plt.subplots(figsize=(9, 5))
    for col in prices.columns:
        ax.plot(prices.index, prices[col], label=col, linewidth=1.4)
    ax.set_title("Asset Price Index Levels (Synthetic, base=100)")
    ax.set_ylabel("Index level")
    ax.legend(ncol=3, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_correlation_heatmap(corr: pd.DataFrame, path: str):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Return Correlation Matrix")
    fig.savefig(path)
    plt.close(fig)


def plot_return_distributions(returns: pd.DataFrame, path: str):
    cols = ["Gold", "Crypto", "VNINDEX", "Bank_Interest"]
    fig, axes = plt.subplots(1, len(cols), figsize=(14, 3.2), sharey=False)
    for ax, col in zip(axes, cols):
        sns.histplot(returns[col], kde=True, ax=ax, color="#1E3A8A")
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
    fig.suptitle("Monthly Return Distributions")
    fig.savefig(path)
    plt.close(fig)


def plot_boxplot_metric(metric_dict: dict[str, np.ndarray], title: str, path: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    order = list(metric_dict.keys())
    data = [metric_dict[k] for k in order]
    bp = ax.boxplot(data, labels=order, patch_artist=True, showfliers=False)
    for patch, name in zip(bp["boxes"], order):
        patch.set_facecolor(PALETTE.get(name, "#CBD5E1"))
        patch.set_alpha(0.85)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    plt.setp(ax.get_xticklabels(), rotation=20)
    fig.savefig(path)
    plt.close(fig)


def plot_density_metric(metric_dict: dict[str, np.ndarray], title: str, path: str, xlabel: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, vals in metric_dict.items():
        sns.kdeplot(vals, ax=ax, label=name, color=PALETTE.get(name, None), linewidth=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_cumulative_performance(cum_returns: pd.DataFrame, path: str):
    fig, ax = plt.subplots(figsize=(9, 5))
    for col in cum_returns.columns:
        ax.plot(cum_returns.index, cum_returns[col], label=col,
                color=PALETTE.get(col, None), linewidth=2 if col == "TwoTier" else 1.3)
    ax.set_title("Cumulative Portfolio Performance — Empirical Backtest")
    ax.set_ylabel("Cumulative growth (base=1.0)")
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_weight_allocation(weights_df: pd.DataFrame, path: str):
    fig, ax = plt.subplots(figsize=(9, 5))
    weights_df.plot(kind="bar", ax=ax, color=[PALETTE.get(c, None) for c in weights_df.columns])
    ax.set_title("Final Portfolio Weight Allocation by Model")
    ax.set_ylabel("Weight")
    ax.legend(fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.savefig(path)
    plt.close(fig)
