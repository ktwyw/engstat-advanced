"""Autocorrelation diagnostics, effective sample size, and AR innovation control charts.

Implements positive-definite sample ACF, Levinson-Durbin PACF, Bartlett large-lag standard
errors, effective sample size under serial correlation, stationary Burg/Levinson-Durbin
AR(p) estimation with exact startup forecasts, and one-step innovation residual control charts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._common import (
    as_1d,
    as_int_param,
    as_positive_float,
    check_conf,
    table,
)

_D2_MR2 = 2.0 / math.sqrt(math.pi)  # exact E[|Z_2 - Z_1|] = 1.1283791670955126 for i.i.d. N(0, 1)

__all__ = [
    "ACFResult",
    "ARFit",
    "ResidualChartResult",
    "acf",
    "effective_sample_size",
    "fit_ar",
    "residual_chart",
]


def _center_and_normalize(arr: np.ndarray, name: str = "x") -> tuple[float, float, np.ndarray]:
    """Two-pass mean centering and max-abs scaling for extreme offset/scale resilience."""
    mu = float(np.mean(arr))
    xc = arr - mu
    corr = float(np.mean(xc))
    mu += corr
    xc = xc - corr
    scale = float(np.max(np.abs(xc)))
    if scale == 0.0 or not np.isfinite(scale):
        raise ValueError(f"{name} has zero variance (constant series); autocorrelation is undefined.")
    return mu, scale, xc / scale


def _sample_acf_normalized(u: np.ndarray, max_lag: int) -> np.ndarray:
    """Positive-definite sample autocorrelation r[0..max_lag] on centered, scaled 1D array u."""
    n = u.size
    c0 = float(np.dot(u, u))
    if c0 <= 0.0:
        raise ValueError("Series has zero variance.")
    r = np.empty(max_lag + 1, dtype=float)
    r[0] = 1.0
    for k in range(1, max_lag + 1):
        r[k] = float(np.dot(u[: n - k], u[k:]) / c0)
    return np.clip(r, -1.0, 1.0)


def _levinson_durbin_pacf(r: np.ndarray) -> np.ndarray:
    """Levinson-Durbin recursion for partial autocorrelations pacf[0..K] from ACF r[0..K]."""
    k_max = r.size - 1
    pacf = np.zeros(k_max + 1, dtype=float)
    pacf[0] = 1.0
    if k_max == 0:
        return pacf

    k1 = float(np.clip(r[1], -1.0, 1.0))
    pacf[1] = k1
    phi = np.array([k1], dtype=float)
    v = 1.0 - k1 * k1

    for k in range(2, k_max + 1):
        if v <= 1e-14:
            pacf[k:] = 0.0
            break
        num = float(r[k] - np.dot(phi, r[k - 1 : 0 : -1]))
        kk = float(np.clip(num / v, -1.0, 1.0))
        pacf[k] = kk
        phi_new = np.empty(k, dtype=float)
        phi_new[:-1] = phi - kk * phi[::-1]
        phi_new[-1] = kk
        phi = phi_new
        v *= 1.0 - kk * kk
    return pacf


@dataclass
class ACFResult:
    """Sample autocorrelation and partial autocorrelation summary with Bartlett confidence bands."""

    lags: np.ndarray
    acf: np.ndarray
    pacf: np.ndarray
    bartlett_se: np.ndarray
    ci_halfwidth: np.ndarray

    def summary(self, max_rows: int = 16) -> str:
        n_show = min(int(max_rows), self.lags.size)
        rows = [
            [
                int(self.lags[i]),
                float(self.acf[i]),
                float(self.pacf[i]),
                float(self.bartlett_se[i]),
                float(self.ci_halfwidth[i]),
            ]
            for i in range(n_show)
        ]
        out = table(["Lag", "ACF", "PACF", "Bartlett SE", "CI +/-"], rows)
        if self.lags.size > n_show:
            out += f"\n... ({self.lags.size - n_show} additional lags omitted)"
        return out

    def __str__(self) -> str:
        return self.summary()


def acf(x, max_lag: int = 20, conf: float = 0.95) -> ACFResult:
    """Compute mean-centered sample ACF, Levinson-Durbin PACF, and Bartlett SE bands.

    Parameters
    ----------
    x : array-like
        1D real-valued time series of length at least 3.
    max_lag : int, default 20
        Maximum lag ``K >= 1`` (automatically capped at ``len(x) - 1``).
    conf : float, default 0.95
        Two-sided normal confidence level in ``(0, 1)``.
    """
    arr = as_1d(x, "x", min_n=3)
    lag_req = as_int_param(max_lag, "max_lag", min_val=1)
    conf_val = check_conf(conf)

    n = arr.size
    k_max = min(lag_req, n - 1)
    _, _, u = _center_and_normalize(arr, "x")

    r = _sample_acf_normalized(u, k_max)
    pacf_vals = _levinson_durbin_pacf(r)

    bartlett_se = np.zeros(k_max + 1, dtype=float)
    if k_max >= 1:
        cum_r2 = np.concatenate(([0.0], np.cumsum(r[1:k_max] ** 2)))
        bartlett_se[1:] = np.sqrt((1.0 + 2.0 * cum_r2) / float(n))

    z_crit = float(stats.norm.ppf(0.5 * (1.0 + conf_val)))
    ci_half = z_crit * bartlett_se
    lags = np.arange(k_max + 1, dtype=int)
    return ACFResult(
        lags=lags,
        acf=r,
        pacf=pacf_vals,
        bartlett_se=bartlett_se,
        ci_halfwidth=ci_half,
    )


def effective_sample_size(x, method: str = "ar1", max_lag: int | None = None) -> float:
    """Estimate effective independent sample size ``n_eff`` for a serially correlated stream.

    Parameters
    ----------
    x : array-like
        1D real-valued time series of length at least 3.
    method : {"ar1", "bartlett"}, default "ar1"
        ``"ar1"`` applies ``n * (1 - r_1) / (1 + r_1)`` clamped to ``[1, n]``;
        ``"bartlett"`` sums positive initial paired autocorrelations (Geyer 1992 /
        Bayley-Hammersley positive truncation).
    max_lag : int or None, optional
        Maximum lag evaluated when ``method="bartlett"``.
    """
    arr = as_1d(x, "x", min_n=3)
    if not isinstance(method, str):
        raise TypeError("method must be a string ('ar1' or 'bartlett').")
    m_key = method.strip().lower()
    if m_key not in {"ar1", "bartlett"}:
        raise ValueError(f"Unknown method {method!r}; expected 'ar1' or 'bartlett'.")

    max_lag_i: int | None = None
    if max_lag is not None:
        max_lag_i = as_int_param(max_lag, "max_lag", min_val=1)

    n = arr.size
    _, _, u = _center_and_normalize(arr, "x")

    if m_key == "ar1":
        r1 = float(np.dot(u[:-1], u[1:]) / np.dot(u, u))
        r1 = float(np.clip(r1, -0.999, 0.999))
        n_eff = float(n) * (1.0 - r1) / (1.0 + r1)
        return float(np.clip(n_eff, 1.0, float(n)))

    # Geyer (1992) initial positive paired autocorrelation sequence:
    # Gamma_m = r_{2m} + r_{2m+1} for m = 0, 1, ..., stopping at first Gamma_m <= 0.
    k_lim = min(max_lag_i if max_lag_i is not None else max(2, n // 2), n - 1)
    r = _sample_acf_normalized(u, k_lim)
    tau = -1.0
    m = 0
    while 2 * m <= k_lim:
        r_even = float(r[2 * m])
        r_odd = float(r[2 * m + 1]) if (2 * m + 1) <= k_lim else 0.0
        gamma_m = r_even + r_odd
        if gamma_m <= 0.0:
            break
        tau += 2.0 * gamma_m
        m += 1
    tau = max(tau, 1.0)
    return float(np.clip(float(n) / tau, 1.0, float(n)))


def _burg_ar_hierarchy(u: np.ndarray, order: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Stationary Burg recursion returning intermediate predictors phi^(1..p) and reflection k[1..p]."""
    f = u.copy()
    b = u.copy()
    phi_steps: list[np.ndarray] = []
    kappas = np.zeros(order, dtype=float)
    phi_prev = np.empty(0, dtype=float)

    for m in range(1, order + 1):
        f_m = f[m:]
        b_m = b[m - 1 : -1]
        denom = float(np.dot(f_m, f_m) + np.dot(b_m, b_m))
        if denom <= 1e-30:
            kk = 0.0
        else:
            kk = float(2.0 * np.dot(f_m, b_m) / denom)
            kk = float(np.clip(kk, -0.999999, 0.999999))
        kappas[m - 1] = kk
        if m == 1:
            phi_curr = np.array([kk], dtype=float)
        else:
            phi_curr = np.empty(m, dtype=float)
            phi_curr[:-1] = phi_prev - kk * phi_prev[::-1]
            phi_curr[-1] = kk
        phi_steps.append(phi_curr)
        phi_prev = phi_curr

        f_next = np.empty_like(f)
        b_next = np.empty_like(b)
        f_next[m:] = f_m - kk * b_m
        b_next[m:] = b_m - kk * f_m
        f = f_next
        b = b_next

    return phi_steps, kappas


def _ar_one_step_forecasts(
    arr: np.ndarray,
    mean: float,
    phi_steps: list[np.ndarray],
) -> np.ndarray:
    """Compute causal one-step-ahead conditional forecasts across arr with stationary startup."""
    n = arr.size
    order = len(phi_steps)
    fitted = np.full(n, mean, dtype=float)
    if order == 0:
        return fitted

    xc = arr - mean
    for t in range(1, min(order, n)):
        phi_t = phi_steps[t - 1]
        fitted[t] = mean + float(np.dot(phi_t, xc[t - 1 :: -1]))

    phi_p = phi_steps[-1]
    # Vectorized sliding forecast for t = order .. n - 1
    if n > order:
        pred = np.zeros(n - order, dtype=float)
        for j in range(1, order + 1):
            pred += phi_p[j - 1] * xc[order - j : n - j]
        fitted[order:] = mean + pred
    return fitted


@dataclass
class ARFit:
    """Fitted stationary AR(p) model with one-step conditional forecasts and innovations."""

    order: int
    mean: float
    ar_coefs: np.ndarray
    sigma_innov: float
    fitted: np.ndarray
    residuals: np.ndarray
    aic: float

    def summary(self) -> str:
        rows: list[list[object]] = [
            ["Order p", self.order],
            ["Mean", self.mean],
            ["Innovation SD", self.sigma_innov],
            ["AIC", self.aic],
        ]
        for j, coef in enumerate(self.ar_coefs, start=1):
            rows.append([f"phi_{j}", float(coef)])
        return table(["Parameter", "Estimate"], rows)

    def __str__(self) -> str:
        return self.summary()


def fit_ar(x, order: int = 1) -> ARFit:
    """Fit a stationary AR(p) model via Burg/Levinson-Durbin recursion with exact startup forecasts.

    Parameters
    ----------
    x : array-like
        1D real-valued time series.
    order : int, default 1
        Autoregressive order ``p >= 0`` (``order=0`` fits white noise around the sample mean).
    """
    arr = as_1d(x, "x", min_n=3)
    p = as_int_param(order, "order", min_val=0)
    n = arr.size
    if n <= p + 1:
        raise ValueError(f"Series length ({n}) must exceed order + 1 ({p + 1}).")

    mu = float(np.mean(arr))
    xc = arr - mu
    corr = float(np.mean(xc))
    mu += corr
    xc = xc - corr

    if p == 0:
        ar_coefs = np.empty(0, dtype=float)
        fitted = np.full(n, mu, dtype=float)
        residuals = arr - fitted
        sse = float(np.dot(residuals, residuals))
        sigma_innov = math.sqrt(sse / float(n - 1))
        sigma2_mle = max(sse / float(n), 1e-300)
        loglik = -0.5 * n * (math.log(2.0 * math.pi * sigma2_mle) + 1.0)
        aic = -2.0 * loglik + 2.0 * 2.0  # mean + innovation variance
        return ARFit(
            order=0,
            mean=mu,
            ar_coefs=ar_coefs,
            sigma_innov=sigma_innov,
            fitted=fitted,
            residuals=residuals,
            aic=aic,
        )

    scale = float(np.max(np.abs(xc)))
    if scale == 0.0:
        ar_coefs = np.zeros(p, dtype=float)
        fitted = np.full(n, mu, dtype=float)
        residuals = np.zeros(n, dtype=float)
        return ARFit(
            order=p,
            mean=mu,
            ar_coefs=ar_coefs,
            sigma_innov=0.0,
            fitted=fitted,
            residuals=residuals,
            aic=-math.inf,
        )

    u = xc / scale
    phi_steps, kappas = _burg_ar_hierarchy(u, p)
    ar_coefs = phi_steps[-1].copy()
    fitted = _ar_one_step_forecasts(arr, mu, phi_steps)
    residuals = arr - fitted

    # Exact stationary variance ratios r_t = Var(e_t) / sigma_innov^2 for t = 0 .. p - 1:
    # r_t = 1 / prod_{m=t+1}^p (1 - k_m^2), with log(r_t) = -sum_{m=t+1}^p log1p(-k_m^2).
    e_norm = residuals / scale
    one_minus_k2 = np.clip(1.0 - kappas**2, 1e-12, 1.0)
    log_omk2 = np.log(one_minus_k2)
    # suffix_prod[t] = prod_{m=t}^{p-1} (1 - k_{m+1}^2) = 1 / r_t
    inv_r_startup = np.exp(np.cumsum(log_omk2[::-1])[::-1])
    log_r_sum = -float(np.sum(np.cumsum(log_omk2[::-1])))

    quad_norm = float(np.dot(e_norm[:p] ** 2, inv_r_startup) + np.dot(e_norm[p:], e_norm[p:]))
    ddof = min(p + 1, n - 1)
    sigma_innov = scale * math.sqrt(max(quad_norm, 0.0) / float(n - ddof))

    sigma2_mle_norm = max(quad_norm / float(n), 1e-300)
    loglik = (
        -0.5 * n * (math.log(2.0 * math.pi * sigma2_mle_norm) + 2.0 * math.log(scale) + 1.0)
        - 0.5 * log_r_sum
    )
    aic = -2.0 * loglik + 2.0 * float(p + 2)

    return ARFit(
        order=p,
        mean=mu,
        ar_coefs=ar_coefs,
        sigma_innov=sigma_innov,
        fitted=fitted,
        residuals=residuals,
        aic=aic,
    )


@dataclass
class ResidualChartResult:
    """AR(p) one-step innovation control chart contrasted against naive raw moving-range limits."""

    order: int
    ar_fit: ARFit
    residuals: np.ndarray
    center: float
    lcl: float
    ucl: float
    out_of_control: np.ndarray
    naive_mr_sigma: float
    naive_ucl: float
    naive_lcl: float
    naive_out_of_control: np.ndarray

    def summary(self) -> str:
        rows = [
            ["AR(p) innovation chart", self.center, self.lcl, self.ucl, int(np.sum(self.out_of_control))],
            [
                "Naive raw I-MR chart",
                0.5 * (self.naive_lcl + self.naive_ucl),
                self.naive_lcl,
                self.naive_ucl,
                int(np.sum(self.naive_out_of_control)),
            ],
        ]
        return table(["Chart", "Center", "LCL", "UCL", "Alarms"], rows)

    def __str__(self) -> str:
        return self.summary()


def residual_chart(
    x,
    order: int = 1,
    n_baseline: int | None = None,
    L: float = 3.0,
) -> ResidualChartResult:
    """Build an AR(order) innovation individuals chart and compare with a naive raw I-MR chart.

    Parameters
    ----------
    x : array-like
        1D process stream.
    order : int, default 1
        AR order ``p >= 0`` fitted on the baseline window.
    n_baseline : int or None, optional
        Number of initial samples ``x[:n_baseline]`` used as Phase I baseline.
        If ``None``, uses the full stream ``x``.
    L : float, default 3.0
        Control-limit half-width multiplier (in estimated standard deviations).
    """
    arr = as_1d(x, "x", min_n=4)
    p = as_int_param(order, "order", min_val=0)
    L_val = as_positive_float(L, "L")
    n = arr.size

    if n_baseline is None:
        nb = n
    else:
        nb = as_int_param(n_baseline, "n_baseline", min_val=max(4, p + 3))
        if nb > n:
            raise ValueError(f"n_baseline ({nb}) cannot exceed series length ({n}).")
    if nb <= p + 2:
        raise ValueError(f"Baseline length ({nb}) must exceed order + 2 ({p + 2}).")

    x_base = arr[:nb]
    ar_fit = fit_ar(x_base, order=p)

    if p == 0:
        phi_steps: list[np.ndarray] = []
        inv_r_startup = np.empty(0, dtype=float)
    else:
        _, _, u_base = _center_and_normalize(x_base, "x")
        phi_steps, kappas = _burg_ar_hierarchy(u_base, p)
        one_minus_k2 = np.clip(1.0 - kappas**2, 1e-12, 1.0)
        inv_r_startup = np.exp(np.cumsum(np.log(one_minus_k2)[::-1])[::-1])

    fitted_all = _ar_one_step_forecasts(arr, ar_fit.mean, phi_steps)
    residuals = arr - fitted_all
    if p > 0:
        # Standardize startup innovations residuals[0:p] by 1 / sqrt(r_t) so Var(e_t) == sigma_e^2 for all t >= 0
        residuals[:p] = residuals[:p] * np.sqrt(inv_r_startup)

    # Estimate innovation SD from baseline full-order innovations via mean moving range / d2
    e_base = residuals[p:nb]
    mr_innov = float(np.mean(np.abs(np.diff(e_base))))
    sigma_e_mr = mr_innov / _D2_MR2
    if sigma_e_mr <= 0.0:
        sigma_e_mr = float(np.std(e_base, ddof=1))

    center = 0.0
    ucl = center + L_val * sigma_e_mr
    lcl = center - L_val * sigma_e_mr
    out_of_control = (residuals < lcl) | (residuals > ucl)

    # Naive individuals moving-range chart on raw x[:nb]
    naive_center = ar_fit.mean
    naive_mr_bar = float(np.mean(np.abs(np.diff(x_base))))
    naive_mr_sigma = naive_mr_bar / _D2_MR2
    naive_ucl = naive_center + L_val * naive_mr_sigma
    naive_lcl = naive_center - L_val * naive_mr_sigma
    naive_out_of_control = (arr < naive_lcl) | (arr > naive_ucl)

    return ResidualChartResult(
        order=p,
        ar_fit=ar_fit,
        residuals=residuals,
        center=center,
        lcl=lcl,
        ucl=ucl,
        out_of_control=out_of_control,
        naive_mr_sigma=naive_mr_sigma,
        naive_ucl=naive_ucl,
        naive_lcl=naive_lcl,
        naive_out_of_control=naive_out_of_control,
    )
