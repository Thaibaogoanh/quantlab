"""Convex portfolio construction with CVXPY (roadmap Phase 5, decision D9).

maximise   alpha'w - lambda * w' Sigma w - kappa * ||w - w0||_1 - cost(w - w0)
subject to sum(w) = 0                      dollar neutral
           E' w = 0                        market beta, FF factors, industries
           |w_i| <= max_weight, ||w||_1 <= gross
cost(dw)   = sum hs_i |dw_i| + c_i |dw_i|^1.5   with c_i = eta * sigma_i * sqrt(AUM / ADV_i)
Sigma enters as ||L' w||^2 with L from an eigen-decomposition (robust to tiny negative eigenvalues).
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np


@dataclass
class OptResult:
    w: np.ndarray
    status: str
    objective: float
    max_constraint_violation: float


def _sqrt_psd(sigma: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh((sigma + sigma.T) / 2)
    vals = np.clip(vals, 0.0, None)
    return vecs * np.sqrt(vals)


def optimize(
    alpha: np.ndarray,
    sigma: np.ndarray,
    w0: np.ndarray,
    exposures: np.ndarray | None,
    *,
    risk_aversion: float = 10.0,
    turnover_penalty: float = 0.0,
    half_spread: np.ndarray | None = None,
    impact_coef: np.ndarray | None = None,
    max_weight: float = 0.02,
    gross: float = 2.0,
) -> OptResult:
    n = len(alpha)
    w = cp.Variable(n)
    dw = w - w0
    l_mat = _sqrt_psd(sigma)
    obj = alpha @ w - risk_aversion * cp.sum_squares(l_mat.T @ w)
    if turnover_penalty:
        obj -= turnover_penalty * cp.norm1(dw)
    if half_spread is not None:
        obj -= half_spread @ cp.abs(dw)
    if impact_coef is not None:
        obj -= impact_coef @ cp.power(cp.abs(dw), 1.5)
    cons = [cp.sum(w) == 0, cp.abs(w) <= max_weight, cp.norm1(w) <= gross]
    e = None
    if exposures is not None and exposures.size:
        e = np.where(np.isfinite(exposures), exposures, 0.0)
        cons.append(e.T @ w == 0)
    prob = cp.Problem(cp.Maximize(obj), cons)
    for solver in ("CLARABEL", "ECOS", "SCS"):
        try:
            prob.solve(solver=solver)
        except (cp.SolverError, ValueError):
            continue
        if prob.status in ("optimal", "optimal_inaccurate"):
            break
    if w.value is None:
        return OptResult(
            np.array(w0, dtype=float), prob.status or "failed", float("nan"), float("inf")
        )
    x = np.asarray(w.value).ravel()
    viol = [abs(x.sum()), max(0.0, np.abs(x).max() - max_weight), max(0.0, np.abs(x).sum() - gross)]
    if e is not None:
        viol.append(float(np.abs(e.T @ x).max()))
    return OptResult(x, prob.status, float(prob.value), float(max(viol)))


def score_to_alpha(score: np.ndarray, ic: float, sigma_resid: np.ndarray) -> np.ndarray:
    """Grinold: alpha = IC * sigma * z, with z the cross-sectional z-score of the forecast."""
    s = np.asarray(score, dtype=float)
    sd = s.std()
    z = (s - s.mean()) / sd if sd > 0 else np.zeros_like(s)
    return ic * sigma_resid * z
