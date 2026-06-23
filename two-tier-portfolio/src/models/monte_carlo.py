"""
monte_carlo.py
==============
Monte Carlo scenario engine for the Two-Tier Portfolio Optimization study.

Generates N independent 12-month return paths per scenario, drawn from a
multivariate Normal or Student-t distribution parameterized by the historical
mean vector `mu` and covariance matrix `cov`, using Cholesky decomposition
to preserve the cross-asset correlation structure (Section 2.3 of the report).
"""

from __future__ import annotations

import numpy as np


def generate_scenarios(
    mu: np.ndarray,
    cov: np.ndarray,
    n_scenarios: int = 2000,
    horizon_months: int = 12,
    distribution: str = "normal",
    t_dof: int = 5,
    seed: int = 123,
) -> np.ndarray:
    """
    Returns an array of shape (n_scenarios, horizon_months, n_assets) of
    simulated monthly returns (in %).
    """
    rng = np.random.default_rng(seed)
    n_assets = len(mu)
    L = np.linalg.cholesky(cov + 1e-8 * np.eye(n_assets))

    if distribution == "normal":
        z = rng.standard_normal((n_scenarios, horizon_months, n_assets))
        paths = mu + z @ L.T
    elif distribution == "student_t":
        # Standardized Student-t scaled to match the target covariance
        scale = np.sqrt((t_dof - 2) / t_dof)
        t = rng.standard_t(df=t_dof, size=(n_scenarios, horizon_months, n_assets)) * scale
        paths = mu + t @ L.T
    else:
        raise ValueError("distribution must be 'normal' or 'student_t'")

    return paths


def scenario_portfolio_returns(scenario_paths: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Convert asset-level scenario paths (n_scenarios, horizon, n_assets) into
    portfolio-level monthly return paths (n_scenarios, horizon) for a FIXED
    (static, buy-and-hold style) weight vector.
    """
    return scenario_paths @ weights


def scenario_portfolio_returns_rebalanced(
    scenario_paths: np.ndarray,
    rebalance_fn,
    mu: np.ndarray,
    cov: np.ndarray,
    **rebalance_kwargs,
) -> np.ndarray:
    """
    Convert asset-level scenario paths into portfolio-level monthly returns
    for a model that REBALANCES every month according to `rebalance_fn`
    (e.g. two_tier_rebalance), starting from an initial Two-Tier weight.
    """
    n_scenarios, horizon, n_assets = scenario_paths.shape
    port_returns = np.zeros((n_scenarios, horizon))
    w0 = np.ones(n_assets) / n_assets
    for s in range(n_scenarios):
        w_prev = w0.copy()
        for t in range(horizon):
            w_t = rebalance_fn(mu, cov, w_prev, realized_scenarios=scenario_paths[s], **rebalance_kwargs)
            port_returns[s, t] = scenario_paths[s, t] @ w_t
            w_prev = w_t
    return port_returns
