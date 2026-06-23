"""
portfolio_models.py
====================
Implements the Two-Tier Portfolio Optimization model and five benchmark
allocators, following the formulation in the research report:

    max_w  E[Rp] - lambda * CVaR_beta(Rp) - kappa * TC(w_t, w_{t-1})
    Rp = alpha * w_core' r + (1 - alpha) * w_satellite' r

Core layer  -> Minimum-Variance (long-run risk control)
Satellite   -> Mean-Variance (short-run tactical tilt)
alpha       -> static blend coefficient between the two layers (default 0.6,
               matching the report's empirical specification)

Benchmarks: Buy & Hold (BH), Equal Weight (EW), Mean-Variance (MV),
Minimum-Variance (MinVar), Risk Parity (RP).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _validate(mu: np.ndarray, cov: np.ndarray) -> int:
    n = len(mu)
    assert cov.shape == (n, n), "Covariance matrix shape mismatch"
    return n


# ----------------------------------------------------------------------
# Core building blocks
# ----------------------------------------------------------------------

def min_variance_weights(cov: np.ndarray) -> np.ndarray:
    """Global Minimum Variance portfolio: min w'Σw s.t. sum(w)=1, w>=0."""
    n = cov.shape[0]
    w0 = np.ones(n) / n
    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = [(0.0, 1.0)] * n
    res = minimize(
        lambda w: w @ cov @ w,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
    )
    return res.x if res.success else w0


def mean_variance_weights(mu: np.ndarray, cov: np.ndarray, risk_aversion: float = 3.0) -> np.ndarray:
    """Markowitz Mean-Variance: max w'mu - (risk_aversion/2) w'Σw, w in simplex."""
    n = len(mu)
    w0 = np.ones(n) / n
    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = [(0.0, 1.0)] * n

    def neg_utility(w):
        return -(w @ mu - 0.5 * risk_aversion * (w @ cov @ w))

    res = minimize(neg_utility, w0, method="SLSQP", bounds=bounds, constraints=cons)
    return res.x if res.success else w0


def equal_weights(n: int) -> np.ndarray:
    return np.ones(n) / n


def risk_parity_weights(cov: np.ndarray, tol: float = 1e-10, max_iter: int = 500) -> np.ndarray:
    """Equal Risk Contribution portfolio via iterative proportional scaling."""
    n = cov.shape[0]
    w = np.ones(n) / n
    for _ in range(max_iter):
        port_var = w @ cov @ w
        marginal_contrib = cov @ w
        risk_contrib = w * marginal_contrib
        target = port_var / n
        # Multiplicative update pushing each contribution toward the target
        adj = np.sqrt(target / np.clip(risk_contrib, 1e-12, None))
        w_new = w * adj
        w_new = np.clip(w_new, 1e-8, None)
        w_new /= w_new.sum()
        if np.max(np.abs(w_new - w)) < tol:
            w = w_new
            break
        w = w_new
    return w


def buy_and_hold_weights(n: int) -> np.ndarray:
    """Initial allocation identical to Equal Weight; the defining feature of
    Buy & Hold is the ABSENCE of rebalancing, handled at the simulation level."""
    return equal_weights(n)


def cvar(returns: np.ndarray, beta: float = 0.95) -> float:
    """Historical/empirical Conditional Value at Risk at confidence `beta`."""
    losses = -returns
    var_threshold = np.quantile(losses, beta)
    tail = losses[losses >= var_threshold]
    return float(tail.mean()) if len(tail) else float(var_threshold)


def transaction_cost(w_new: np.ndarray, w_old: np.ndarray, cost_rate: float = 0.001) -> float:
    """Linear transaction cost proportional to one-way turnover."""
    return cost_rate * np.sum(np.abs(w_new - w_old))


# ----------------------------------------------------------------------
# Two-Tier joint optimization
# ----------------------------------------------------------------------

def two_tier_weights(
    mu: np.ndarray,
    cov: np.ndarray,
    alpha: float = 0.6,
    risk_aversion: float = 3.0,
) -> dict:
    """
    Compute Core (Min-Variance), Satellite (Mean-Variance) and the blended
    Two-Tier weight vector w_TT = alpha * w_core + (1 - alpha) * w_satellite.

    `alpha` is the static core/satellite blend coefficient (alpha=0.6 matches
    the report's empirical specification, i.e. 60% core / 40% satellite).
    """
    n = _validate(mu, cov)
    w_core = min_variance_weights(cov)
    w_sat = mean_variance_weights(mu, cov, risk_aversion=risk_aversion)
    w_tt = alpha * w_core + (1 - alpha) * w_sat
    w_tt = np.clip(w_tt, 0, None)
    w_tt /= w_tt.sum()
    return {"core": w_core, "satellite": w_sat, "two_tier": w_tt}


def two_tier_rebalance(
    mu: np.ndarray,
    cov: np.ndarray,
    w_prev: np.ndarray,
    alpha: float = 0.6,
    risk_aversion: float = 3.0,
    lam: float = 0.5,
    kappa: float = 0.001,
    beta: float = 0.95,
    realized_scenarios: np.ndarray | None = None,
) -> np.ndarray:
    """
    Tier-2 adaptive rebalancing step: given a candidate Two-Tier target weight
    and the previous-period weight, solve a penalized objective that trades
    off expected return, CVaR of simulated scenario returns, and turnover
    (transaction) cost — implementing:

        max_w  E[Rp] - lambda*CVaR_beta(Rp) - kappa*TC(w, w_prev)
    """
    n = _validate(mu, cov)
    target = two_tier_weights(mu, cov, alpha=alpha, risk_aversion=risk_aversion)["two_tier"]

    if realized_scenarios is None:
        rng = np.random.default_rng(0)
        L = np.linalg.cholesky(cov + 1e-8 * np.eye(n))
        realized_scenarios = mu + rng.standard_normal((500, n)) @ L.T

    def objective(w):
        port_ret = realized_scenarios @ w
        exp_ret = port_ret.mean()
        risk = cvar(port_ret, beta=beta)
        tc = transaction_cost(w, w_prev, cost_rate=kappa)
        return -(exp_ret - lam * risk - tc)

    w0 = target
    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = [(0.0, 1.0)] * n
    res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 200})
    return res.x if res.success else target


# ----------------------------------------------------------------------
# Convenience: compute all model weights at once
# ----------------------------------------------------------------------

def all_model_weights(mu: np.ndarray, cov: np.ndarray, alpha: float = 0.6) -> dict[str, np.ndarray]:
    n = _validate(mu, cov)
    tt = two_tier_weights(mu, cov, alpha=alpha)
    return {
        "BuyHold": buy_and_hold_weights(n),
        "EqualWgt": equal_weights(n),
        "MeanVar": mean_variance_weights(mu, cov),
        "MinVar": min_variance_weights(cov),
        "RiskParity": risk_parity_weights(cov),
        "TwoTier": tt["two_tier"],
        "_core": tt["core"],
        "_satellite": tt["satellite"],
    }
