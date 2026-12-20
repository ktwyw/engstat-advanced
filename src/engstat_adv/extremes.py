"""Extreme value statistics: GEV block maxima, GPD peaks-over-threshold, MRL diagnostics, and pit upscaling.

Sign Convention
---------------
Throughout :mod:`engstat_adv.extremes`, the shape parameter ``shape_xi`` (:math:`\\xi`) follows the
standard Extreme Value Theory convention (Coles, 2001; Hosking, 1990):

* ``shape_xi > 0``: Fréchet / heavy-tailed Pareto tail (polynomial decay).
* ``shape_xi == 0``: Gumbel / light exponential tail.
* ``shape_xi < 0``: reverse-Weibull / bounded upper tail with finite upper endpoint
  ``loc - scale / shape_xi`` (GEV) or ``threshold - scale / shape_xi`` (GPD).

.. note::
   :data:`scipy.stats.genextreme` uses the opposite sign ``c = -shape_xi``, whereas
   :data:`scipy.stats.genpareto` uses the same sign ``c = +shape_xi``. All density, distribution,
   quantile, and return-level routines here use smooth :math:`\\xi \\to 0` Taylor transitions via
   :func:`numpy.log1p` and :func:`numpy.expm1` to prevent catastrophic cancellation near the Gumbel limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, special, stats

from ._common import (
    _reject_bool_complex,
    as_1d,
    as_int_param,
    as_positive_float,
    as_real_float,
    check_conf,
    table,
)

__all__ = [
    "AreaUpscaleResult",
    "GEVFit",
    "GPDFit",
    "MRLResult",
    "ReturnLevelResult",
    "fit_gev",
    "fit_gpd",
    "mean_residual_life",
]


# ---------------------------------------------------------------------------
# Numerically continuous xi -> 0 kernels
# ---------------------------------------------------------------------------


def _boxcox_exp(w: np.ndarray | float, xi: float) -> np.ndarray | float:
    """Evaluate ``(exp(xi * w) - 1) / xi`` continuously across ``xi = 0``."""
    if abs(xi) < 1e-8:
        u = xi * w
        return w * (1.0 + u * (0.5 + u * (1.0 / 6.0 + u / 24.0)))
    return np.expm1(xi * w) / xi


def _d_boxcox_exp_dxi(w: float, xi: float) -> float:
    """Evaluate ``d/d(xi) [(exp(xi * w) - 1) / xi]`` continuously across ``xi = 0``."""
    u = xi * w
    if abs(xi) < 1e-5 or abs(u) < 1e-5:
        return (w * w) * (0.5 + u * (1.0 / 3.0 + u * (0.125 + u / 30.0)))
    ew = math.exp(u)
    return (w * xi * ew - math.expm1(u)) / (xi * xi)


def _log1p_over_xi(z: np.ndarray, xi: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(valid_mask, log(1 + xi * z) / xi)`` continuously across ``xi = 0``."""
    if xi == 0.0:
        return np.ones_like(z, dtype=bool), z.copy()
    arg = xi * z
    valid = arg > -1.0
    out = np.empty_like(z, dtype=float)
    out[~valid] = np.nan
    zv = z[valid]
    av = arg[valid]
    small = np.abs(av) < 1e-5
    if np.any(small):
        zs = zv[small]
        us = av[small]
        vals_small = zs * (1.0 - us * (0.5 - us * (1.0 / 3.0 - 0.25 * us)))
    else:
        vals_small = np.empty(0, dtype=float)
    res_v = np.empty_like(zv)
    if np.any(small):
        res_v[small] = vals_small
    if np.any(~small):
        res_v[~small] = np.log1p(av[~small]) / xi
    out[valid] = res_v
    return valid, out


def _as_numeric_array(x, name: str = "x") -> np.ndarray:
    raw = np.asarray(x)
    _reject_bool_complex(raw, name)
    arr = np.asarray(raw, dtype=float)
    if np.isnan(arr).any():
        raise ValueError(f"{name} must not contain NaN values.")
    return arr


# ---------------------------------------------------------------------------
# Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ReturnLevelResult:
    """Return level estimate and confidence interval for GEV or GPD models."""

    period: float
    level: float
    se: float
    ci_low: float
    ci_high: float
    ci_method: str

    def summary(self) -> str:
        rows = [[self.period, self.level, self.se, self.ci_low, self.ci_high, self.ci_method]]
        return table(["Period", "Level", "SE", "CI Low", "CI High", "Method"], rows, floatfmt=".5g")

    def __str__(self) -> str:
        return self.summary()


@dataclass
class AreaUpscaleResult:
    """Poisson-GPD spatial pit-depth upscaling summary."""

    area_ratio: float
    expected_pits: float
    median_max_depth: float
    q95_max_depth: float
    exceed_prob_wall: float | None

    def summary(self) -> str:
        wall_val = "None" if self.exceed_prob_wall is None else self.exceed_prob_wall
        rows = [[self.area_ratio, self.expected_pits, self.median_max_depth, self.q95_max_depth, wall_val]]
        return table(
            ["Area Ratio", "Expected Pits", "Median Max", "Q95 Max", "P(M > Wall)"],
            rows,
            floatfmt=".5g",
        )

    def __str__(self) -> str:
        return self.summary()


@dataclass
class MRLResult:
    """Empirical Mean Residual Life (mean excess) diagnostic across thresholds."""

    thresholds: np.ndarray
    mean_excess: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    n_exceed: np.ndarray

    def summary(self) -> str:
        step = max(1, self.thresholds.size // 8)
        rows = [
            [
                float(self.thresholds[i]),
                int(self.n_exceed[i]),
                float(self.mean_excess[i]),
                float(self.ci_low[i]),
                float(self.ci_high[i]),
            ]
            for i in range(0, self.thresholds.size, step)
        ]
        return "Mean Residual Life Summary\n" + table(
            ["Threshold", "n_exceed", "Mean Excess", "CI Low", "CI High"],
            rows,
            floatfmt=".4g",
        )

    def __str__(self) -> str:
        return self.summary()


@dataclass
class GEVFit:
    """Fitted Generalized Extreme Value (GEV) distribution with standard EVT sign ``shape_xi``."""

    loc: float
    scale: float
    shape_xi: float
    se: np.ndarray
    cov: np.ndarray
    loglik: float
    aic: float
    method: str
    _data: np.ndarray | None = field(default=None, repr=False, compare=False)

    def cdf(self, x) -> np.ndarray:
        """Evaluate the GEV cumulative distribution function at ``x``."""
        arr = _as_numeric_array(x, "x")
        flat = arr.ravel()
        out = np.empty_like(flat, dtype=float)
        finite = np.isfinite(flat)
        if np.any(~finite):
            out[flat == -np.inf] = 0.0
            out[flat == np.inf] = 1.0
        if np.any(finite):
            z = (flat[finite] - self.loc) / self.scale
            valid, log_term = _log1p_over_xi(z, self.shape_xi)
            vals = np.empty_like(z)
            if np.any(~valid):
                # xi > 0 -> below lower endpoint (CDF = 0); xi < 0 -> above upper endpoint (CDF = 1)
                vals[~valid] = 0.0 if self.shape_xi > 0.0 else 1.0
            if np.any(valid):
                # t(z) = exp(-log_term), CDF = exp(-t(z))
                lv = -log_term[valid]
                t = np.exp(np.clip(lv, -700.0, 700.0))
                vals[valid] = np.where(lv > 36.0, 0.0, np.exp(-t))
            out[finite] = vals
        return out.reshape(arr.shape)

    def pdf(self, x) -> np.ndarray:
        """Evaluate the GEV probability density function at ``x``."""
        arr = _as_numeric_array(x, "x")
        flat = arr.ravel()
        out = np.zeros_like(flat, dtype=float)
        finite = np.isfinite(flat)
        if np.any(finite):
            z = (flat[finite] - self.loc) / self.scale
            valid, log_term = _log1p_over_xi(z, self.shape_xi)
            if np.any(valid):
                zv = z[valid]
                ltv = log_term[valid]
                # log f(x) = -log(scale) - (1 + xi) * log_term - exp(-log_term)
                t = np.exp(np.clip(-ltv, -700.0, 700.0))
                log_f = -math.log(self.scale) - (1.0 + self.shape_xi) * ltv - t
                vals = np.zeros_like(z)
                # Guard extreme overflow when t -> inf
                vals[valid] = np.where(-ltv > 700.0, 0.0, np.exp(np.clip(log_f, -745.0, 700.0)))
                # Ensure exact zero at boundary if 1 + xi * z <= 0
                if self.shape_xi != 0.0:
                    vals[valid] = np.where(1.0 + self.shape_xi * zv <= 0.0, 0.0, vals[valid])
                out[finite] = vals
        return out.reshape(arr.shape)

    def ppf(self, q) -> np.ndarray:
        """Evaluate the GEV quantile (percent-point) function at probability ``q`` in ``[0, 1]``."""
        arr = _as_numeric_array(q, "q")
        if np.any((arr < 0.0) | (arr > 1.0)):
            raise ValueError("Probabilities q must lie in [0, 1].")
        flat = arr.ravel()
        out = np.empty_like(flat, dtype=float)
        at_zero = flat == 0.0
        at_one = flat == 1.0
        mid = ~(at_zero | at_one)
        if np.any(at_zero):
            out[at_zero] = (self.loc - self.scale / self.shape_xi) if self.shape_xi > 0.0 else -np.inf
        if np.any(at_one):
            out[at_one] = (self.loc - self.scale / self.shape_xi) if self.shape_xi < 0.0 else np.inf
        if np.any(mid):
            w = -np.log(-np.log(flat[mid]))
            out[mid] = self.loc + self.scale * _boxcox_exp(w, self.shape_xi)
        return out.reshape(arr.shape)

    def return_level(
        self,
        period: float,
        conf: float = 0.95,
        ci_method: str = "delta",
    ) -> ReturnLevelResult:
        """Compute the ``period``-block return level (:math:`T > 1`) with delta or profile-likelihood CIs."""
        per = as_real_float(period, "period")
        if per <= 1.0:
            raise ValueError(f"Return period must be > 1, got {per}.")
        c = check_conf(conf)
        if not isinstance(ci_method, str) or ci_method.strip().lower() not in {"delta", "profile"}:
            raise ValueError(f"ci_method must be 'delta' or 'profile', got {ci_method!r}.")
        m_ci = ci_method.strip().lower()

        yp = -math.log1p(-1.0 / per)
        wp = -math.log(yp)
        b_val = float(_boxcox_exp(wp, self.shape_xi))
        zp = float(self.loc + self.scale * b_val)

        grad = np.array([1.0, b_val, self.scale * _d_boxcox_exp_dxi(wp, self.shape_xi)], dtype=float)
        var_zp = float(grad @ self.cov @ grad)
        se_zp = math.sqrt(max(0.0, var_zp)) if np.isfinite(var_zp) else float("nan")

        if m_ci == "delta":
            z_crit = float(stats.norm.ppf(0.5 + 0.5 * c))
            return ReturnLevelResult(
                period=per,
                level=zp,
                se=se_zp,
                ci_low=zp - z_crit * se_zp,
                ci_high=zp + z_crit * se_zp,
                ci_method="delta",
            )

        if self._data is None:
            raise ValueError("Profile likelihood CI requires sample data attached by fit_gev().")

        ci_low, ci_high = _gev_profile_return_level_ci(self, wp, zp, se_zp, c)
        return ReturnLevelResult(
            period=per,
            level=zp,
            se=se_zp,
            ci_low=ci_low,
            ci_high=ci_high,
            ci_method="profile",
        )

    def summary(self) -> str:
        rows = [
            ["loc (mu)", self.loc, float(self.se[0])],
            ["scale (sigma)", self.scale, float(self.se[1])],
            ["shape (xi)", self.shape_xi, float(self.se[2])],
        ]
        head = f"GEV Fit (method={self.method}, loglik={self.loglik:.4f}, AIC={self.aic:.4f})\n"
        return head + table(["Parameter", "Estimate", "SE"], rows, floatfmt=".5g")

    def __str__(self) -> str:
        return self.summary()


@dataclass
class GPDFit:
    """Fitted Generalized Pareto Distribution (GPD) above ``threshold`` with standard EVT sign ``shape_xi``."""

    threshold: float
    scale: float
    shape_xi: float
    n_total: int
    n_exceed: int
    rate_zeta: float
    se: np.ndarray
    cov: np.ndarray
    loglik: float

    def cdf(self, x) -> np.ndarray:
        """Evaluate the conditional GPD CDF :math:`P(X \\le x \\mid X > u)` at ``x``."""
        arr = _as_numeric_array(x, "x")
        flat = arr.ravel()
        out = np.zeros_like(flat, dtype=float)
        above = flat > self.threshold
        if np.any(above):
            xa = flat[above]
            vals = np.ones_like(xa)
            fin = np.isfinite(xa)
            if np.any(fin):
                z = (xa[fin] - self.threshold) / self.scale
                valid, log_term = _log1p_over_xi(z, self.shape_xi)
                vf = np.ones_like(z)
                if np.any(valid):
                    vf[valid] = -np.expm1(-log_term[valid])
                vals[fin] = vf
            out[above] = vals
        return out.reshape(arr.shape)

    def pdf(self, x) -> np.ndarray:
        """Evaluate the conditional GPD density :math:`f(x \\mid X > u)` at ``x``."""
        arr = _as_numeric_array(x, "x")
        flat = arr.ravel()
        out = np.zeros_like(flat, dtype=float)
        above = (flat >= self.threshold) & np.isfinite(flat)
        if np.any(above):
            z = (flat[above] - self.threshold) / self.scale
            valid, log_term = _log1p_over_xi(z, self.shape_xi)
            vals = np.zeros_like(z)
            if np.any(valid):
                log_f = -math.log(self.scale) - (1.0 + self.shape_xi) * log_term[valid]
                vals[valid] = np.exp(np.clip(log_f, -745.0, 700.0))
            out[above] = vals
        return out.reshape(arr.shape)

    def ppf(self, q) -> np.ndarray:
        """Evaluate the conditional GPD quantile :math:`x_q \\ge u` at ``q`` in ``[0, 1]``."""
        arr = _as_numeric_array(q, "q")
        if np.any((arr < 0.0) | (arr > 1.0)):
            raise ValueError("Probabilities q must lie in [0, 1].")
        flat = arr.ravel()
        out = np.empty_like(flat, dtype=float)
        at_zero = flat == 0.0
        at_one = flat == 1.0
        mid = ~(at_zero | at_one)
        out[at_zero] = self.threshold
        if np.any(at_one):
            out[at_one] = (self.threshold - self.scale / self.shape_xi) if self.shape_xi < 0.0 else np.inf
        if np.any(mid):
            w = -np.log1p(-flat[mid])
            out[mid] = self.threshold + self.scale * _boxcox_exp(w, self.shape_xi)
        return out.reshape(arr.shape)

    def return_level(self, n_obs_horizon: float, conf: float = 0.95) -> ReturnLevelResult:
        """Compute the ``n_obs_horizon``-observation POT return level with Coles (2001) delta-method CI."""
        horizon = as_positive_float(n_obs_horizon, "n_obs_horizon")
        c = check_conf(conf)
        m_eff = horizon * self.rate_zeta
        if m_eff <= 1.0:
            raise ValueError(
                f"n_obs_horizon * rate_zeta must exceed 1 (got {m_eff:.4g}) to lie above threshold {self.threshold}."
            )
        w = math.log(m_eff)
        b_val = float(_boxcox_exp(w, self.shape_xi))
        xm = float(self.threshold + self.scale * b_val)

        # Full Coles (2001, eq. 4.15) delta-method variance including binomial exceedance rate uncertainty
        var_zeta = self.rate_zeta * (1.0 - self.rate_zeta) / self.n_total
        dx_dzeta = (self.scale / self.rate_zeta) * math.exp(self.shape_xi * w)
        grad_tail = np.array([b_val, self.scale * _d_boxcox_exp_dxi(w, self.shape_xi)], dtype=float)
        var_xm = float((dx_dzeta**2) * var_zeta + float(grad_tail @ self.cov @ grad_tail))
        se_xm = math.sqrt(max(0.0, var_xm))
        z_crit = float(stats.norm.ppf(0.5 + 0.5 * c))
        return ReturnLevelResult(
            period=horizon,
            level=xm,
            se=se_xm,
            ci_low=xm - z_crit * se_xm,
            ci_high=xm + z_crit * se_xm,
            ci_method="delta",
        )

    def upscale_area(
        self,
        area_ratio: float,
        lambda_per_unit: float | None = None,
        wall_thickness: float | None = None,
    ) -> AreaUpscaleResult:
        """Upscale maximum pit depth across ``area_ratio`` under a Poisson-GPD extreme-pit model."""
        ar = as_positive_float(area_ratio, "area_ratio")
        lam_unit = (
            float(self.n_exceed)
            if lambda_per_unit is None
            else as_positive_float(lambda_per_unit, "lambda_per_unit")
        )
        lam_tot = lam_unit * ar

        def _max_quantile(p: float) -> float:
            # P(M <= z) = exp(-Lambda * (1 + xi * (z - u)/scale)_+^{-1/xi}) = p
            w_p = math.log(lam_tot / (-math.log(p)))
            return float(self.threshold + self.scale * float(_boxcox_exp(w_p, self.shape_xi)))

        med = _max_quantile(0.5)
        q95 = _max_quantile(0.95)

        exceed_wall: float | None = None
        if wall_thickness is not None:
            wt = as_positive_float(wall_thickness, "wall_thickness")
            if wt <= self.threshold:
                exceed_wall = float(-math.expm1(-lam_tot))
            else:
                z_w = np.array([(wt - self.threshold) / self.scale], dtype=float)
                valid, log_term = _log1p_over_xi(z_w, self.shape_xi)
                if not bool(valid[0]):
                    # Above bounded upper endpoint when shape_xi < 0
                    exceed_wall = 0.0
                else:
                    lt = float(log_term[0])
                    rate_above_wall = 0.0 if lt > 700.0 else lam_tot * math.exp(-lt)
                    exceed_wall = float(-math.expm1(-rate_above_wall))

        return AreaUpscaleResult(
            area_ratio=ar,
            expected_pits=lam_tot,
            median_max_depth=med,
            q95_max_depth=q95,
            exceed_prob_wall=exceed_wall,
        )

    def summary(self) -> str:
        rows = [
            ["threshold (u)", self.threshold, 0.0],
            ["scale (sigma)", self.scale, float(self.se[0])],
            ["shape (xi)", self.shape_xi, float(self.se[1])],
        ]
        head = (
            f"GPD Fit (n_exceed={self.n_exceed}/{self.n_total}, "
            f"rate={self.rate_zeta:.4f}, loglik={self.loglik:.4f})\n"
        )
        return head + table(["Parameter", "Estimate", "SE"], rows, floatfmt=".5g")

    def __str__(self) -> str:
        return self.summary()


# ---------------------------------------------------------------------------
# GEV Estimation: Hosking (1990) L-moments & Profile/Observed-Fisher MLE
# ---------------------------------------------------------------------------


def _gev_tau3_exact(xi: float) -> float:
    """Exact theoretical L-skewness tau_3(xi) for GEV with xi < 1."""
    num = float(_boxcox_exp(math.log(3.0), xi))
    den = float(_boxcox_exp(math.log(2.0), xi))
    return 2.0 * (num / den) - 3.0


def _gev_params_from_lmoments(l1: float, l2: float, tau3: float) -> tuple[float, float, float]:
    """Invert sample L-moments ``(l1, l2, tau3)`` to GEV ``(loc, scale, shape_xi)``."""
    t3 = float(np.clip(tau3, -0.92, 0.92))
    # Hosking, Wallis & Wood (1985) initial seed for k_H = -xi
    c = 2.0 / (3.0 + t3) - math.log(2.0) / math.log(3.0)
    xi_init = float(np.clip(-(7.8590 * c + 2.9554 * c * c), -0.94, 0.94))

    # Refine to exact root of _gev_tau3_exact(xi) = t3
    try:
        xi = float(optimize.brentq(lambda x: _gev_tau3_exact(x) - t3, -0.9499, 0.9499, xtol=1e-13))
    except ValueError:
        xi = xi_init

    g1 = math.exp(special.gammaln(1.0 - xi))
    denom_l2 = g1 * float(_boxcox_exp(math.log(2.0), xi))
    scale = max(1e-14, l2 / denom_l2)
    if abs(xi) < 1e-8:
        # (Gamma(1 - xi) - 1) / xi -> Euler-Mascheroni + 0.5 * (gamma^2 + pi^2/6) * xi
        eg = float(np.euler_gamma)
        c2 = 0.5 * (eg * eg + (math.pi * math.pi) / 6.0)
        mean_shift = eg + c2 * xi
    else:
        mean_shift = (g1 - 1.0) / xi
    loc = l1 - scale * mean_shift
    return float(loc), float(scale), float(xi)


def _sample_lmoments_sorted(u_sorted: np.ndarray) -> tuple[float, float, float]:
    """Compute unbiased sample ``(l1, l2, tau3)`` from ascending-sorted ``u_sorted`` (n >= 3)."""
    n = u_sorted.size
    idx = np.arange(n, dtype=float)
    b0 = float(np.mean(u_sorted))
    b1 = float(np.dot(idx, u_sorted) / (n * (n - 1.0)))
    b2 = float(np.dot(idx * (idx - 1.0), u_sorted) / (n * (n - 1.0) * (n - 2.0)))
    l1 = b0
    l2 = max(1e-15, 2.0 * b1 - b0)
    l3 = 6.0 * b2 - 6.0 * b1 + b0
    return l1, l2, l3 / l2


def _gev_lmoments_jackknife_cov(u_sorted: np.ndarray) -> np.ndarray:
    """Exact O(n) leave-one-out jackknife covariance of the GEV L-moment estimator."""
    n = u_sorted.size
    idx = np.arange(n, dtype=float)
    s0 = float(np.sum(u_sorted))
    s1 = float(np.dot(idx, u_sorted))
    s2 = float(np.dot(idx * (idx - 1.0), u_sorted))

    # Suffix sums strictly after index j
    rev_sum = np.cumsum(u_sorted[::-1])[::-1]
    t_after = np.empty(n, dtype=float)
    t_after[:-1] = rev_sum[1:]
    t_after[-1] = 0.0

    ku = (idx - 1.0) * u_sorted
    rev_ku = np.cumsum(ku[::-1])[::-1]
    k_after = np.empty(n, dtype=float)
    k_after[:-1] = rev_ku[1:]
    k_after[-1] = 0.0

    m = float(n - 1)
    b0_loo = (s0 - u_sorted) / m
    b1_loo = (s1 - idx * u_sorted - t_after) / (m * (m - 1.0))
    b2_loo = (s2 - idx * (idx - 1.0) * u_sorted - 2.0 * k_after) / (m * (m - 1.0) * (m - 2.0))

    l1_loo = b0_loo
    l2_loo = np.maximum(1e-15, 2.0 * b1_loo - b0_loo)
    l3_loo = 6.0 * b2_loo - 6.0 * b1_loo + b0_loo
    t3_loo = l3_loo / l2_loo

    thetas = np.empty((n, 3), dtype=float)
    for j in range(n):
        thetas[j] = _gev_params_from_lmoments(float(l1_loo[j]), float(l2_loo[j]), float(t3_loo[j]))
    centered = thetas - np.mean(thetas, axis=0, keepdims=True)
    return ((n - 1.0) / n) * (centered.T @ centered)


def _gev_loglik(u: np.ndarray, loc: float, scale: float, xi: float) -> float:
    """Evaluate GEV log-likelihood on sample ``u``; returns ``-inf`` outside parameter/support bounds."""
    if scale <= 0.0 or not (-0.95 < xi < 1.5):
        return -float("inf")
    z = (u - loc) / scale
    if xi != 0.0 and np.any(1.0 + xi * z <= 1e-11):
        return -float("inf")
    valid, log_term = _log1p_over_xi(z, xi)
    if not np.all(valid):
        return -float("inf")
    if np.any(-log_term > 700.0):
        return -float("inf")
    t = np.exp(-log_term)
    ll = -u.size * math.log(scale) - (1.0 + xi) * float(np.sum(log_term)) - float(np.sum(t))
    return float(ll) if np.isfinite(ll) else -float("inf")


def _numerical_hessian_neg_ll(neg_ll_fn, theta: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Compute symmetric 2nd-order central-difference Hessian of ``neg_ll_fn`` around ``theta``."""
    d = theta.size
    H = np.zeros((d, d), dtype=float)
    f0 = float(neg_ll_fn(theta))
    steps = 1e-4 * scales
    for i in range(d):
        ei = np.zeros(d, dtype=float)
        ei[i] = steps[i]
        fp = float(neg_ll_fn(theta + ei))
        fm = float(neg_ll_fn(theta - ei))
        H[i, i] = (fp - 2.0 * f0 + fm) / (steps[i] ** 2)
        for j in range(i + 1, d):
            ej = np.zeros(d, dtype=float)
            ej[j] = steps[j]
            fpp = float(neg_ll_fn(theta + ei + ej))
            fpm = float(neg_ll_fn(theta + ei - ej))
            fmp = float(neg_ll_fn(theta - ei + ej))
            fmm = float(neg_ll_fn(theta - ei - ej))
            val = (fpp - fpm - fmp + fmm) / (4.0 * steps[i] * steps[j])
            H[i, j] = H[j, i] = val
    return 0.5 * (H + H.T)


def _safe_inv_hessian(H: np.ndarray, fallback_cov: np.ndarray | None = None) -> np.ndarray:
    """Invert symmetric observed Fisher information via eigendecomposition without naive inv()."""
    if not np.isfinite(H).all():
        return fallback_cov if fallback_cov is not None else np.full_like(H, np.nan)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (H + H.T))
    if float(np.min(eigvals)) <= 1e-12:
        if fallback_cov is not None:
            return fallback_cov
        eigvals = np.maximum(eigvals, 1e-8)
    inv_eigs = 1.0 / eigvals
    cov = (eigvecs * inv_eigs) @ eigvecs.T
    return 0.5 * (cov + cov.T)


def _ensure_gev_feasible_seed(u: np.ndarray, loc: float, scale: float, xi: float) -> tuple[float, float, float]:
    """Adjust ``scale`` if needed so ``1 + xi * (u - loc) / scale >= 0.2`` everywhere."""
    xi_c = float(np.clip(xi, -0.90, 1.40))
    sc = max(scale, 1e-3)
    if xi_c != 0.0:
        min_val = float(np.min(1.0 + xi_c * (u - loc) / sc))
        if min_val < 0.2:
            if xi_c > 0.0:
                needed = xi_c * max(0.0, float(loc - np.min(u))) / 0.8
            else:
                needed = (-xi_c) * max(0.0, float(np.max(u) - loc)) / 0.8
            sc = max(sc, needed * 1.1 + 1e-3)
    return float(loc), float(sc), xi_c


def fit_gev(maxima, method: str = "mle", conf: float = 0.95) -> GEVFit:
    """Fit a Generalized Extreme Value (GEV) distribution to block ``maxima``.

    Parameters
    ----------
    maxima : array_like
        1D sequence of at least 4 finite numeric block maxima.
    method : {"mle", "lmoments"}, default "mle"
        ``"lmoments"`` uses Hosking (1990) unbiased Probability-Weighted Moments / L-moments with
        exact :math:`O(n)` jackknife covariance; ``"mle"`` uses L-moment-seeded maximum likelihood
        in scale-normalized coordinates enforcing ``1 + xi * (x - loc) / scale > 0`` and
        ``-0.95 < xi < 1.5`` with observed Fisher covariance.
    conf : float, default 0.95
        Validated confidence level in ``(0, 1)``.
    """
    x = as_1d(maxima, "maxima", min_n=4)
    check_conf(conf)
    if not isinstance(method, str) or method.strip().lower() not in {"mle", "lmoments"}:
        raise ValueError(f"method must be 'mle' or 'lmoments', got {method!r}.")
    m_str = method.strip().lower()

    m0 = float(np.median(x))
    s0 = float(np.std(x, ddof=1))
    if s0 <= 0.0:
        raise ValueError("maxima must not be constant.")

    u = (x - m0) / s0
    u_sorted = np.sort(u)
    l1, l2, tau3 = _sample_lmoments_sorted(u_sorted)
    loc_lm, scale_lm, xi_lm = _gev_params_from_lmoments(l1, l2, tau3)
    cov_jack_u = _gev_lmoments_jackknife_cov(u_sorted)

    D = np.diag([s0, s0, 1.0])

    if m_str == "lmoments":
        loc_hat = m0 + s0 * loc_lm
        scale_hat = s0 * scale_lm
        xi_hat = xi_lm
        ll_u = _gev_loglik(u, loc_lm, scale_lm, xi_lm)
        ll = float(ll_u - x.size * math.log(s0)) if np.isfinite(ll_u) else -float("inf")
        aic = float(6.0 - 2.0 * ll) if np.isfinite(ll) else float("inf")
        cov_hat = (D @ cov_jack_u @ D).copy()
        se_hat = np.sqrt(np.maximum(0.0, np.diag(cov_hat)))
        at_lm_box = abs(tau3) >= (0.92 - 1e-3) or xi_hat <= (-0.94 + 1e-3) or xi_hat >= (0.94 - 1e-3)
        if at_lm_box and se_hat[2] < 1e-6:
            se_hat[2] = np.nan
            cov_hat[2, :] = np.nan
            cov_hat[:, 2] = np.nan
        return GEVFit(
            loc=float(loc_hat),
            scale=float(scale_hat),
            shape_xi=float(xi_hat),
            se=se_hat,
            cov=cov_hat,
            loglik=ll,
            aic=aic,
            method="lmoments",
            _data=x.copy(),
        )

    # L-moment-seeded MLE + Gumbel backup seed
    seeds = [
        _ensure_gev_feasible_seed(u, loc_lm, scale_lm, xi_lm),
        (float(np.mean(u) - np.euler_gamma * (math.sqrt(6.0) / math.pi)), float(math.sqrt(6.0) / math.pi), 0.0),
    ]

    def _obj_unconstrained(p: np.ndarray) -> float:
        loc_c = float(p[0])
        scale_c = math.exp(float(np.clip(p[1], -30.0, 30.0)))
        # Smoothly map p[2] in R -> (-0.949, 1.499)
        sig = float(special.expit(p[2]))
        xi_c = -0.949 + (1.499 - (-0.949)) * sig
        ll_val = _gev_loglik(u, loc_c, scale_c, xi_c)
        return 1e30 if not np.isfinite(ll_val) else -ll_val

    best_nll = float("inf")
    best_theta_u = np.array([seeds[0][0], seeds[0][1], seeds[0][2]], dtype=float)

    for loc_s, scale_s, xi_s in seeds:
        frac = np.clip((xi_s - (-0.949)) / (1.499 - (-0.949)), 1e-6, 1.0 - 1e-6)
        p0 = np.array([loc_s, math.log(scale_s), float(special.logit(frac))], dtype=float)
        res1 = optimize.minimize(
            _obj_unconstrained,
            p0,
            method="Nelder-Mead",
            options={"maxiter": 1500, "xatol": 1e-9, "fatol": 1e-11},
        )
        res2 = optimize.minimize(_obj_unconstrained, res1.x, method="BFGS", options={"gtol": 1e-8, "maxiter": 500})
        cand_p = res2.x if res2.fun <= res1.fun else res1.x
        cand_nll = min(float(res1.fun), float(res2.fun))
        if cand_nll < best_nll:
            best_nll = cand_nll
            best_theta_u = np.array(
                [
                    float(cand_p[0]),
                    math.exp(float(cand_p[1])),
                    -0.949 + (1.499 - (-0.949)) * float(special.expit(cand_p[2])),
                ],
                dtype=float,
            )

    # Polish directly in (loc_u, scale_u, xi_u) coordinates
    def _direct_gev_nll(th: np.ndarray) -> float:
        ll_v = _gev_loglik(u, float(th[0]), float(th[1]), float(th[2]))
        return 1e30 if not np.isfinite(ll_v) else -ll_v

    res_direct = optimize.minimize(
        _direct_gev_nll,
        best_theta_u,
        method="Nelder-Mead",
        options={"maxiter": 1200, "xatol": 1e-11, "fatol": 1e-13},
    )
    if float(res_direct.fun) < best_nll:
        best_nll = float(res_direct.fun)
        best_theta_u = np.asarray(res_direct.x, dtype=float)

    loc_u, scale_u, xi_u = float(best_theta_u[0]), float(best_theta_u[1]), float(best_theta_u[2])
    H_u = _numerical_hessian_neg_ll(
        lambda th: -_gev_loglik(u, float(th[0]), float(th[1]), float(th[2])),
        best_theta_u,
        np.array([max(scale_u, 0.1), max(scale_u, 0.1), 0.1], dtype=float),
    )
    cov_u = _safe_inv_hessian(H_u, fallback_cov=cov_jack_u)

    loc_hat = m0 + s0 * loc_u
    scale_hat = s0 * scale_u
    cov_hat = (D @ cov_u @ D).copy()
    se_hat = np.sqrt(np.maximum(0.0, np.diag(cov_hat)))
    jack_se_xi = math.sqrt(max(0.0, float(cov_jack_u[2, 2])))
    z_mle = (u - loc_u) / scale_u
    at_box_bound = (xi_u <= -0.949 + 1e-3) or (xi_u >= 1.499 - 1e-3)
    at_support_bound = (xi_u != 0.0) and (float(np.min(1.0 + xi_u * z_mle)) < 1e-3)
    if xi_u <= -0.5 or at_box_bound or at_support_bound or se_hat[2] < 1e-6 or jack_se_xi < 1e-6:
        se_hat[2] = np.nan
        cov_hat[2, :] = np.nan
        cov_hat[:, 2] = np.nan
    ll_final = float(-best_nll - x.size * math.log(s0))
    aic = float(6.0 - 2.0 * ll_final)

    return GEVFit(
        loc=float(loc_hat),
        scale=float(scale_hat),
        shape_xi=float(xi_u),
        se=se_hat,
        cov=cov_hat,
        loglik=ll_final,
        aic=aic,
        method="mle",
        _data=x.copy(),
    )


def _gev_profile_return_level_ci(
    fit: GEVFit,
    wp: float,
    zp_hat: float,
    se_zp: float,
    conf: float,
) -> tuple[float, float]:
    """Compute asymmetric profile-likelihood CI for GEV return level ``z_p``."""
    assert fit._data is not None
    x = fit._data
    m0 = float(np.median(x))
    s0 = float(np.std(x, ddof=1))
    u = (x - m0) / s0

    # Ensure we reference the true MLE peak even if fit was initialized via L-moments
    mle_fit = fit if fit.method == "mle" else fit_gev(x, method="mle", conf=conf)
    zp_mle_u = ((mle_fit.loc + mle_fit.scale * float(_boxcox_exp(wp, mle_fit.shape_xi))) - m0) / s0
    ll_max_u = _gev_loglik(u, (mle_fit.loc - m0) / s0, mle_fit.scale / s0, mle_fit.shape_xi)
    cutoff = ll_max_u - 0.5 * float(stats.chi2.ppf(conf, df=1))

    scale_mle_u = mle_fit.scale / s0
    xi_mle = mle_fit.shape_xi
    frac_mle = float(np.clip((xi_mle - (-0.949)) / (1.499 - (-0.949)), 1e-6, 1.0 - 1e-6))
    psi_mle = np.array([math.log(scale_mle_u), float(special.logit(frac_mle))], dtype=float)

    def _profile_ll_u(zu: float, psi_seed: np.ndarray) -> tuple[float, np.ndarray]:
        def _nll(psi: np.ndarray) -> float:
            sc = math.exp(float(np.clip(psi[0], -25.0, 25.0)))
            xi_c = -0.949 + (1.499 - (-0.949)) * float(special.expit(psi[1]))
            loc_c = zu - sc * float(_boxcox_exp(wp, xi_c))
            val = _gev_loglik(u, loc_c, sc, xi_c)
            return 1e30 if not np.isfinite(val) else -val

        best_val = _nll(psi_seed)
        best_psi = psi_seed.copy()
        if best_val >= 1e29:
            # Construct guaranteed feasible nuisance point for fixed return level zu
            xi_try = 0.0
            sc_try = max(scale_mle_u, 0.5)
            p_try = np.array([math.log(sc_try), float(special.logit((0.949) / (1.499 + 0.949)))], dtype=float)
            best_psi = p_try
            best_val = _nll(p_try)
            _ = xi_try

        r1 = optimize.minimize(
            _nll,
            best_psi,
            method="Nelder-Mead",
            options={"maxiter": 600, "xatol": 1e-7, "fatol": 1e-8},
        )
        if float(r1.fun) < best_val:
            best_val = float(r1.fun)
            best_psi = np.asarray(r1.x, dtype=float)
        return -best_val, best_psi

    step_u = max((se_zp / s0) if np.isfinite(se_zp) and se_zp > 0 else 0.25 * scale_mle_u, 0.05 * scale_mle_u)

    def _find_side(direction: float) -> float:
        psi_curr = psi_mle.copy()
        z_prev = zp_mle_u
        step = 0.5 * step_u
        for k in range(45):
            z_cand = z_prev + direction * step
            # Respect hard sample bounds if needed; profile_ll handles infeasibility by adjusting xi
            ll_cand, psi_next = _profile_ll_u(z_cand, psi_curr)
            if ll_cand < cutoff:
                psi_bracket = psi_curr.copy()

                def _g(zv: float) -> float:
                    ll_v, _ = _profile_ll_u(zv, psi_bracket)
                    return ll_v - cutoff

                lo, hi = (z_cand, z_prev) if direction < 0 else (z_prev, z_cand)
                root_u = float(optimize.brentq(_g, lo, hi, xtol=1e-7))
                return m0 + s0 * root_u
            z_prev = z_cand
            psi_curr = psi_next
            if k >= 3:
                step *= 1.35
        return m0 + s0 * z_prev

    ci_low = _find_side(-1.0)
    ci_high = _find_side(1.0)
    # Ensure point estimate lies inside interval even if fit used L-moments
    ci_low = min(ci_low, zp_hat)
    ci_high = max(ci_high, zp_hat)
    return float(ci_low), float(ci_high)


# ---------------------------------------------------------------------------
# GPD Estimation & Mean Residual Life Diagnostics
# ---------------------------------------------------------------------------


def _gpd_loglik(y: np.ndarray, scale: float, xi: float) -> float:
    """Evaluate GPD log-likelihood on strictly positive excesses ``y = x - u > 0``."""
    if scale <= 0.0 or not (-0.95 < xi < 1.5):
        return -float("inf")
    z = y / scale
    if xi != 0.0 and np.any(1.0 + xi * z <= 1e-11):
        return -float("inf")
    valid, log_term = _log1p_over_xi(z, xi)
    if not np.all(valid):
        return -float("inf")
    ll = -y.size * math.log(scale) - (1.0 + xi) * float(np.sum(log_term))
    return float(ll) if np.isfinite(ll) else -float("inf")


def _gpd_lmoments(y_sorted: np.ndarray) -> tuple[float, float]:
    """Hosking (1990) unbiased L-moment estimate ``(scale, shape_xi)`` for GPD excesses ``y > 0``."""
    n = y_sorted.size
    idx = np.arange(n, dtype=float)
    b0 = float(np.mean(y_sorted))
    b1 = float(np.dot(idx, y_sorted) / (n * (n - 1.0)))
    l1 = b0
    l2 = max(1e-15, 2.0 * b1 - b0)
    xi = float(np.clip(2.0 - l1 / l2, -0.90, 0.90))
    scale = max(1e-14, l1 * (1.0 - xi))
    return scale, xi


def _gpd_lmoments_jackknife_cov(y_sorted: np.ndarray) -> np.ndarray:
    """Exact O(n) jackknife covariance of the GPD L-moment estimator."""
    n = y_sorted.size
    idx = np.arange(n, dtype=float)
    s0 = float(np.sum(y_sorted))
    s1 = float(np.dot(idx, y_sorted))
    rev_sum = np.cumsum(y_sorted[::-1])[::-1]
    t_after = np.empty(n, dtype=float)
    t_after[:-1] = rev_sum[1:]
    t_after[-1] = 0.0

    m = float(n - 1)
    b0_loo = (s0 - y_sorted) / m
    b1_loo = (s1 - idx * y_sorted - t_after) / (m * (m - 1.0))
    l1_loo = b0_loo
    l2_loo = np.maximum(1e-15, 2.0 * b1_loo - b0_loo)
    xi_loo = np.clip(2.0 - l1_loo / l2_loo, -0.94, 0.94)
    scale_loo = np.maximum(1e-14, l1_loo * (1.0 - xi_loo))
    thetas = np.column_stack([scale_loo, xi_loo])
    centered = thetas - np.mean(thetas, axis=0, keepdims=True)
    return ((n - 1.0) / n) * (centered.T @ centered)


def fit_gpd(
    data,
    threshold: float,
    method: str = "mle",
    conf: float = 0.95,
    *,
    n_total: int | None = None,
) -> GPDFit:
    """Fit a Generalized Pareto Distribution (GPD) to peaks over ``threshold``.

    Parameters
    ----------
    data : array_like
        1D array of observations. Values strictly exceeding ``threshold`` are extracted as
        excesses ``y = data[data > threshold] - threshold``.
    threshold : float
        Threshold :math:`u`. At least 5 observations must strictly exceed ``threshold``.
    method : {"mle", "lmoments"}, default "mle"
        Estimation method (L-moment-seeded MLE with observed Fisher covariance, or Hosking L-moments).
    conf : float, default 0.95
        Validated confidence level in ``(0, 1)``.
    n_total : int, optional
        Total sample count before thresholding if ``data`` was already pre-filtered to exceedances.
    """
    x = as_1d(data, "data", min_n=5)
    u_thresh = as_real_float(threshold, "threshold")
    check_conf(conf)
    if not isinstance(method, str) or method.strip().lower() not in {"mle", "lmoments"}:
        raise ValueError(f"method must be 'mle' or 'lmoments', got {method!r}.")
    m_str = method.strip().lower()

    y = x[x > u_thresh] - u_thresh
    n_exc = int(y.size)
    if n_exc < 5:
        raise ValueError(f"Need at least 5 exceedances above threshold {u_thresh}, got {n_exc}.")
    n_tot = int(x.size) if n_total is None else as_int_param(n_total, "n_total", min_val=n_exc)
    rate_zeta = float(n_exc / n_tot)

    s0 = float(np.mean(y))
    if s0 <= 0.0:
        raise ValueError("Exceedances above threshold must be strictly positive.")
    y_norm = y / s0
    y_sorted = np.sort(y_norm)

    scale_lm, xi_lm = _gpd_lmoments(y_sorted)
    cov_jack_norm = _gpd_lmoments_jackknife_cov(y_sorted)
    D = np.diag([s0, 1.0])

    if m_str == "lmoments":
        ll_norm = _gpd_loglik(y_norm, scale_lm, xi_lm)
        ll = float(ll_norm - n_exc * math.log(s0)) if np.isfinite(ll_norm) else -float("inf")
        cov_hat = D @ cov_jack_norm @ D
        se_hat = np.sqrt(np.maximum(0.0, np.diag(cov_hat)))
        return GPDFit(
            threshold=u_thresh,
            scale=float(s0 * scale_lm),
            shape_xi=float(xi_lm),
            n_total=n_tot,
            n_exceed=n_exc,
            rate_zeta=rate_zeta,
            se=se_hat,
            cov=cov_hat,
            loglik=ll,
        )

    # Ensure feasible seed when xi_lm < 0
    sc_seed = scale_lm
    if xi_lm < 0.0:
        sc_seed = max(sc_seed, (-xi_lm) * float(np.max(y_norm)) * 1.15)
    seeds = [(sc_seed, xi_lm), (1.0, 0.0)]

    def _obj(p: np.ndarray) -> float:
        sc = math.exp(float(np.clip(p[0], -30.0, 30.0)))
        xi_c = -0.949 + (1.499 - (-0.949)) * float(special.expit(p[1]))
        ll_v = _gpd_loglik(y_norm, sc, xi_c)
        return 1e30 if not np.isfinite(ll_v) else -ll_v

    best_nll = float("inf")
    best_th = np.array([1.0, 0.0], dtype=float)
    for sc_s, xi_s in seeds:
        frac = float(np.clip((xi_s - (-0.949)) / (1.499 - (-0.949)), 1e-6, 1.0 - 1e-6))
        p0 = np.array([math.log(sc_s), float(special.logit(frac))], dtype=float)
        r1 = optimize.minimize(_obj, p0, method="Nelder-Mead", options={"maxiter": 1200, "xatol": 1e-9, "fatol": 1e-11})
        r2 = optimize.minimize(_obj, r1.x, method="BFGS", options={"gtol": 1e-8, "maxiter": 400})
        cp = r2.x if r2.fun <= r1.fun else r1.x
        cnll = min(float(r1.fun), float(r2.fun))
        if cnll < best_nll:
            best_nll = cnll
            xi_cand = -0.949 + (1.499 - (-0.949)) * float(special.expit(cp[1]))
            best_th = np.array([math.exp(float(cp[0])), xi_cand], dtype=float)

    r_dir = optimize.minimize(
        lambda th: (1e30 if not np.isfinite(v := _gpd_loglik(y_norm, float(th[0]), float(th[1]))) else -v),
        best_th,
        method="Nelder-Mead",
        options={"maxiter": 1000, "xatol": 1e-11, "fatol": 1e-13},
    )
    if float(r_dir.fun) < best_nll:
        best_nll = float(r_dir.fun)
        best_th = np.asarray(r_dir.x, dtype=float)

    sc_u, xi_u = float(best_th[0]), float(best_th[1])
    # Observed Hessian refines finite-sample Fisher information curvature
    H_u = _numerical_hessian_neg_ll(
        lambda th: -_gpd_loglik(y_norm, float(th[0]), float(th[1])),
        best_th,
        np.array([max(sc_u, 0.1), 0.1], dtype=float),
    )
    cov_u = _safe_inv_hessian(H_u, fallback_cov=cov_jack_norm)
    cov_hat = D @ cov_u @ D
    se_hat = np.sqrt(np.maximum(0.0, np.diag(cov_hat)))
    ll_final = float(-best_nll - n_exc * math.log(s0))

    return GPDFit(
        threshold=u_thresh,
        scale=float(s0 * sc_u),
        shape_xi=xi_u,
        n_total=n_tot,
        n_exceed=n_exc,
        rate_zeta=rate_zeta,
        se=se_hat,
        cov=cov_hat,
        loglik=ll_final,
    )


def mean_residual_life(data, thresholds=None, conf: float = 0.95) -> MRLResult:
    """Compute empirical mean excess :math:`E[X - u \\mid X > u]` and Student-t pointwise CIs."""
    x = as_1d(data, "data", min_n=5)
    c = check_conf(conf)

    if thresholds is None:
        x_sorted = np.sort(x)
        # Ensure at least 5 exceedances at highest default threshold
        hi = float(x_sorted[-6]) if x_sorted.size >= 7 else float(x_sorted[0])
        lo = float(x_sorted[0])
        if hi <= lo:
            u_grid = np.array([lo], dtype=float)
        else:
            u_grid = np.linspace(lo, hi, min(25, max(5, x.size // 3)))
    else:
        u_grid = as_1d(thresholds, "thresholds", min_n=1)

    m = u_grid.size
    me = np.full(m, np.nan, dtype=float)
    ci_lo = np.full(m, np.nan, dtype=float)
    ci_hi = np.full(m, np.nan, dtype=float)
    n_exc = np.zeros(m, dtype=int)

    for i, u_val in enumerate(u_grid):
        exc = x[x > u_val] - u_val
        k = int(exc.size)
        n_exc[i] = k
        if k >= 2:
            mean_e = float(np.mean(exc))
            sd_e = float(np.std(exc, ddof=1))
            se_e = sd_e / math.sqrt(k)
            t_crit = float(stats.t.ppf(0.5 + 0.5 * c, df=k - 1))
            me[i] = mean_e
            ci_lo[i] = mean_e - t_crit * se_e
            ci_hi[i] = mean_e + t_crit * se_e
        elif k == 1:
            me[i] = float(exc[0])

    return MRLResult(
        thresholds=u_grid.copy(),
        mean_excess=me,
        ci_low=ci_lo,
        ci_high=ci_hi,
        n_exceed=n_exc,
    )
