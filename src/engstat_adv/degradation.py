"""Stochastic degradation processes (Wiener & Gamma) and dynamic Remaining Useful Life (RUL).

Implements closed-form Wiener drift-diffusion MLE with overflow-proof Inverse-Gaussian
first-passage distributions, monotone Gamma-process increment MLE with regularized incomplete
Gamma first-passage distributions, and online conditional RUL updating.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate, optimize, special

from ._common import (
    _reject_bool_complex,
    as_1d,
    as_positive_float,
    as_real_float,
    check_conf,
    table,
)

__all__ = [
    "GammaDegradationFit",
    "RULPrediction",
    "WienerDegradationFit",
    "fit_gamma_process",
    "fit_wiener",
]


def _validate_eval_times(t, name: str = "t") -> np.ndarray:
    raw = np.asarray(t)
    _reject_bool_complex(raw, name)
    arr = np.asarray(raw, dtype=float)
    if arr.ndim > 1:
        raise ValueError(f"{name} must be a scalar or 1D array, got {arr.ndim}D.")
    if np.isnan(arr).any() or np.any(arr < 0.0):
        raise ValueError(f"{name} must contain non-negative non-NaN values.")
    return arr


def _check_percentile(p: float) -> float:
    pv = as_real_float(p, "p")
    if not 0.0 < pv < 100.0:
        raise ValueError(f"Percentile p must be strictly between 0 and 100, got {pv}.")
    return pv


def _extract_increments(times, values, unit_ids) -> tuple[np.ndarray, np.ndarray]:
    """Validate longitudinal degradation data and extract sorted within-unit (dt, dy) increments."""
    t = as_1d(times, "times", min_n=2)
    if np.any(t < 0.0):
        raise ValueError("times must be >= 0.")
    y = as_1d(values, "values", min_n=2)
    if y.size != t.size:
        raise ValueError(f"values length ({y.size}) must match times length ({t.size}).")

    raw_u = np.asarray(unit_ids)
    _reject_bool_complex(raw_u, "unit_ids")
    if raw_u.ndim != 1:
        raise ValueError(f"unit_ids must be 1D, got {raw_u.ndim}D.")
    if raw_u.size != t.size:
        raise ValueError(f"unit_ids length ({raw_u.size}) must match times length ({t.size}).")
    if np.issubdtype(raw_u.dtype, np.number):
        uf = np.asarray(raw_u, dtype=float)
        if not np.isfinite(uf).all():
            raise ValueError("unit_ids must not contain NaN or infinite values.")
    else:
        for item in raw_u:
            if item is None or (isinstance(item, float) and np.isnan(item)):
                raise ValueError("unit_ids must not contain None or NaN values.")

    # Preserve deterministic unique unit order
    seen: list = []
    seen_set: set = set()
    u_list = raw_u.tolist()
    for uid in u_list:
        if uid not in seen_set:
            seen_set.add(uid)
            seen.append(uid)

    dt_parts: list[np.ndarray] = []
    dy_parts: list[np.ndarray] = []
    for uid in seen:
        mask = np.array([u == uid for u in u_list], dtype=bool)
        if int(np.sum(mask)) < 2:
            continue
        tu = t[mask]
        yu = y[mask]
        order = np.argsort(tu, kind="mergesort")
        tu_s = tu[order]
        yu_s = yu[order]
        dt_u = np.diff(tu_s)
        if np.any(dt_u <= 0.0):
            raise ValueError(f"Duplicate inspection timestamps found within unit {uid!r}; require dt > 0.")
        dy_u = np.diff(yu_s)
        dt_parts.append(dt_u)
        dy_parts.append(dy_u)

    if not dt_parts:
        raise ValueError("At least one unit must have >= 2 distinct inspection times.")
    dt = np.concatenate(dt_parts)
    dy = np.concatenate(dy_parts)
    if dt.size < 2:
        raise ValueError(f"At least 2 degradation increments are required, got {dt.size}.")
    return dt, dy


def _ig_cdf_array(t: np.ndarray, dist_rem: float, drift: float, sigma_b: float) -> np.ndarray:
    """Overflow-proof Inverse-Gaussian first-passage CDF for Wiener process crossing dist_rem > 0."""
    out = np.empty_like(t, dtype=float)
    zero_m = t == 0.0
    inf_m = np.isposinf(t)
    pos_m = ~(zero_m | inf_m)
    out[zero_m] = 0.0
    out[inf_m] = 1.0
    if np.any(pos_m):
        tp = t[pos_m]
        denom = sigma_b * np.sqrt(tp)
        z1 = (drift * tp - dist_rem) / denom
        z2 = -(drift * tp + dist_rem) / denom
        # Notice 2*drift*dist_rem/sigma_b^2 + log_ndtr(z2) <= -0.5 * z1^2 <= 0 ALWAYS!
        log_term2 = (2.0 * drift * dist_rem) / (sigma_b * sigma_b) + special.log_ndtr(z2)
        cdf_p = special.ndtr(z1) + np.exp(np.minimum(log_term2, 0.0))
        out[pos_m] = np.clip(cdf_p, 0.0, 1.0)
    return np.asarray(out, dtype=float)


def _ig_pdf_array(t: np.ndarray, dist_rem: float, drift: float, sigma_b: float) -> np.ndarray:
    """Overflow-proof Inverse-Gaussian first-passage PDF for Wiener process crossing dist_rem > 0."""
    out = np.empty_like(t, dtype=float)
    valid = (t > 0.0) & np.isfinite(t)
    out[~valid] = 0.0
    if np.any(valid):
        tp = t[valid]
        log_pdf = (
            np.log(dist_rem)
            - np.log(sigma_b)
            - 0.5 * np.log(2.0 * np.pi)
            - 1.5 * np.log(tp)
            - ((dist_rem - drift * tp) ** 2) / (2.0 * sigma_b * sigma_b * tp)
        )
        out[valid] = np.exp(np.maximum(log_pdf, -745.0))
    return np.asarray(out, dtype=float)


def _ig_ppf_scalar(q: float, dist_rem: float, drift: float, sigma_b: float) -> float:
    """Exact quantile of Wiener Inverse-Gaussian FPT via bracketed Brent root finding."""
    mean_t = dist_rem / drift
    lo = mean_t * 0.5
    hi = mean_t * 2.0
    while float(_ig_cdf_array(np.asarray(lo), dist_rem, drift, sigma_b)) > q:
        hi = lo
        lo *= 0.25
        if lo == 0.0:
            return 0.0
    while float(_ig_cdf_array(np.asarray(hi), dist_rem, drift, sigma_b)) < q:
        lo = hi
        hi *= 4.0
    return float(
        optimize.brentq(
            lambda x: float(_ig_cdf_array(np.asarray(x), dist_rem, drift, sigma_b)) - q,
            lo,
            hi,
            xtol=1e-13 * max(1.0, mean_t),
            rtol=1e-13,
        )
    )


def _gamma_fpt_cdf_array(t: np.ndarray, dist_rem: float, shape_rate: float, scale_beta: float) -> np.ndarray:
    """Exact monotone Gamma-process first-passage CDF P(T <= t) = P(Y(t) >= dist_rem)."""
    out = np.empty_like(t, dtype=float)
    zero_m = t == 0.0
    inf_m = np.isposinf(t)
    pos_m = ~(zero_m | inf_m)
    out[zero_m] = 0.0
    out[inf_m] = 1.0
    if np.any(pos_m):
        tp = t[pos_m]
        out[pos_m] = special.gammaincc(shape_rate * tp, dist_rem / scale_beta)
    return np.asarray(out, dtype=float)


def _gamma_fpt_ppf_scalar(q: float, dist_rem: float, shape_rate: float, scale_beta: float) -> float:
    """Exact quantile of Gamma-process first-passage distribution via bracketed Brent root finding."""
    approx_t = dist_rem / (shape_rate * scale_beta)
    lo = max(approx_t * 0.5, 1e-30)
    hi = max(approx_t * 2.0, 1e-12)
    x_thr = dist_rem / scale_beta
    while float(special.gammaincc(shape_rate * lo, x_thr)) > q:
        hi = lo
        lo *= 0.25
        if lo == 0.0:
            return 0.0
    while float(special.gammaincc(shape_rate * hi, x_thr)) < q:
        lo = hi
        hi *= 4.0
    return float(
        optimize.brentq(
            lambda x: float(special.gammaincc(shape_rate * x, x_thr)) - q,
            lo,
            hi,
            xtol=1e-13 * max(1.0, approx_t),
            rtol=1e-13,
        )
    )


@dataclass
class RULPrediction:
    """Conditional Remaining Useful Life (RUL) distribution from current degradation state."""

    remaining_distance: float
    mean_rul: float
    median_rul: float
    ci: tuple[float, float]
    rul_grid: np.ndarray
    rul_pdf: np.ndarray
    rul_cdf: np.ndarray

    def summary(self) -> str:
        rows = [
            ["Remaining margin to threshold", self.remaining_distance],
            ["Mean RUL", self.mean_rul],
            ["Median RUL", self.median_rul],
            ["RUL CI low", self.ci[0]],
            ["RUL CI high", self.ci[1]],
        ]
        return "Conditional Remaining Useful Life (RUL)\n" + table(["Metric", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


@dataclass
class WienerDegradationFit:
    """Wiener drift-diffusion degradation model Y(t) = drift * t + sigma_b * B(t).

    First-passage time to ``threshold`` follows an Inverse-Gaussian distribution with exact mean
    ``threshold / drift`` and variance ``threshold * sigma_b**2 / drift**3``.
    """

    drift: float
    sigma_b: float
    drift_se: float
    sigma_b_se: float
    threshold: float
    mttf: float
    n_increments: int
    loglik: float

    def fpt_cdf(self, t) -> np.ndarray:
        """Evaluate exact Inverse-Gaussian first-passage CDF F_T(t) for t >= 0."""
        arr = _validate_eval_times(t, "t")
        return _ig_cdf_array(arr, self.threshold, self.drift, self.sigma_b)

    def fpt_pdf(self, t) -> np.ndarray:
        """Evaluate exact Inverse-Gaussian first-passage PDF f_T(t) for t >= 0."""
        arr = _validate_eval_times(t, "t")
        return _ig_pdf_array(arr, self.threshold, self.drift, self.sigma_b)

    def b_life(self, p: float = 10.0) -> float:
        """Return the p-th percentile first-passage life B_p."""
        pv = _check_percentile(p)
        return _ig_ppf_scalar(pv / 100.0, self.threshold, self.drift, self.sigma_b)

    def update_rul(
        self,
        current_time: float,
        current_deg: float,
        conf: float = 0.95,
    ) -> RULPrediction:
        """Compute exact conditional Inverse-Gaussian RUL given Y(current_time) = current_deg < threshold."""
        ct = as_real_float(current_time, "current_time")
        if ct < 0.0:
            raise ValueError(f"current_time must be >= 0, got {ct}.")
        cd = as_real_float(current_deg, "current_deg")
        c = check_conf(conf)
        rem = float(self.threshold - cd)
        if rem <= 0.0:
            raise ValueError(
                f"current_deg ({cd}) must be strictly below threshold ({self.threshold}) for positive RUL."
            )

        mean_rul = float(rem / self.drift)
        alpha = 1.0 - c
        med_rul = _ig_ppf_scalar(0.5, rem, self.drift, self.sigma_b)
        ci_lo = _ig_ppf_scalar(0.5 * alpha, rem, self.drift, self.sigma_b)
        ci_hi = _ig_ppf_scalar(1.0 - 0.5 * alpha, rem, self.drift, self.sigma_b)

        q_min = _ig_ppf_scalar(5e-4, rem, self.drift, self.sigma_b)
        q_max = _ig_ppf_scalar(1.0 - 5e-4, rem, self.drift, self.sigma_b)
        grid = np.linspace(max(1e-9 * mean_rul, 0.5 * q_min), 1.15 * q_max, 200)
        pdf = _ig_pdf_array(grid, rem, self.drift, self.sigma_b)
        cdf = _ig_cdf_array(grid, rem, self.drift, self.sigma_b)

        return RULPrediction(
            remaining_distance=rem,
            mean_rul=mean_rul,
            median_rul=med_rul,
            ci=(ci_lo, ci_hi),
            rul_grid=grid,
            rul_pdf=pdf,
            rul_cdf=cdf,
        )

    def summary(self) -> str:
        rows = [
            ["drift (mu)", self.drift, self.drift_se],
            ["sigma_b (diffusion)", self.sigma_b, self.sigma_b_se],
            ["MTTF (D / drift)", self.mttf, float("nan")],
            ["B10 life", self.b_life(10.0), float("nan")],
        ]
        hdr = (
            f"Wiener Degradation Fit (threshold={self.threshold:g}, "
            f"increments={self.n_increments}, logLik={self.loglik:.4f})\n"
        )
        return hdr + table(["Parameter", "Estimate", "Std.Err."], rows)

    def __str__(self) -> str:
        return self.summary()


def fit_wiener(times, values, unit_ids, threshold: float) -> WienerDegradationFit:
    """Fit a Wiener drift-diffusion degradation process by closed-form increment MLE."""
    dt, dy = _extract_increments(times, values, unit_ids)
    thr = as_positive_float(threshold, "threshold")

    sum_dt = float(np.sum(dt))
    drift = float(np.sum(dy) / sum_dt)
    if drift <= 0.0:
        raise ValueError(f"Estimated Wiener drift must be > 0 for positive threshold crossing, got {drift:.4g}.")

    sigma_b2 = float(np.mean(((dy - drift * dt) ** 2) / dt))
    if sigma_b2 <= 0.0:
        raise ValueError("Degradation increments have zero diffusion variance; sigma_b must be > 0.")

    sigma_b = float(np.sqrt(sigma_b2))
    n_inc = int(dt.size)
    drift_se = float(sigma_b / np.sqrt(sum_dt))
    sigma_b_se = float(sigma_b / np.sqrt(2.0 * float(n_inc)))
    mttf = float(thr / drift)
    loglik = float(-0.5 * float(n_inc) * (np.log(2.0 * np.pi) + np.log(sigma_b2) + 1.0) - 0.5 * np.sum(np.log(dt)))

    return WienerDegradationFit(
        drift=drift,
        sigma_b=sigma_b,
        drift_se=drift_se,
        sigma_b_se=sigma_b_se,
        threshold=thr,
        mttf=mttf,
        n_increments=n_inc,
        loglik=loglik,
    )


@dataclass
class GammaDegradationFit:
    """Monotone Gamma degradation process with stationary increments dY ~ Gamma(shape_rate * dt, scale_beta)."""

    shape_rate: float
    scale_beta: float
    mean_rate: float
    threshold: float
    n_increments: int
    loglik: float

    def fpt_cdf(self, t) -> np.ndarray:
        """Evaluate exact Gamma-process first-passage CDF P(T <= t) = gammaincc(shape_rate * t, D / scale_beta)."""
        arr = _validate_eval_times(t, "t")
        return _gamma_fpt_cdf_array(arr, self.threshold, self.shape_rate, self.scale_beta)

    def b_life(self, p: float = 10.0) -> float:
        """Return the p-th percentile first-passage life B_p via exact Brent root finding."""
        pv = _check_percentile(p)
        return _gamma_fpt_ppf_scalar(pv / 100.0, self.threshold, self.shape_rate, self.scale_beta)

    def update_rul(
        self,
        current_time: float,
        current_deg: float,
        conf: float = 0.95,
    ) -> RULPrediction:
        """Compute exact conditional RUL given Y(current_time) = current_deg < threshold."""
        ct = as_real_float(current_time, "current_time")
        if ct < 0.0:
            raise ValueError(f"current_time must be >= 0, got {ct}.")
        cd = as_real_float(current_deg, "current_deg")
        c = check_conf(conf)
        rem = float(self.threshold - cd)
        if rem <= 0.0:
            raise ValueError(
                f"current_deg ({cd}) must be strictly below threshold ({self.threshold}) for positive RUL."
            )

        alpha_ci = 1.0 - c
        med_rul = _gamma_fpt_ppf_scalar(0.5, rem, self.shape_rate, self.scale_beta)
        ci_lo = _gamma_fpt_ppf_scalar(0.5 * alpha_ci, rem, self.shape_rate, self.scale_beta)
        ci_hi = _gamma_fpt_ppf_scalar(1.0 - 0.5 * alpha_ci, rem, self.shape_rate, self.scale_beta)

        x_thr = rem / self.scale_beta
        q_far = _gamma_fpt_ppf_scalar(1.0 - 1e-11, rem, self.shape_rate, self.scale_beta)
        i1, _ = integrate.quad(
            lambda tau: float(special.gammainc(self.shape_rate * tau, x_thr)) if tau > 0.0 else 1.0,
            0.0,
            med_rul,
            epsabs=1e-10,
            epsrel=1e-10,
        )
        i2, _ = integrate.quad(
            lambda tau: float(special.gammainc(self.shape_rate * tau, x_thr)),
            med_rul,
            1.5 * q_far,
            epsabs=1e-10,
            epsrel=1e-10,
        )
        mean_rul = float(i1 + i2)

        q_min = _gamma_fpt_ppf_scalar(5e-4, rem, self.shape_rate, self.scale_beta)
        q_max = _gamma_fpt_ppf_scalar(1.0 - 5e-4, rem, self.shape_rate, self.scale_beta)
        grid = np.linspace(max(1e-9 * med_rul, 0.5 * q_min), 1.15 * q_max, 200)
        cdf = _gamma_fpt_cdf_array(grid, rem, self.shape_rate, self.scale_beta)

        # Log-time central difference of smooth analytic gammaincc gives scale-invariant PDF
        delta = 1e-5
        cdf_hi = special.gammaincc(self.shape_rate * grid * np.exp(delta), x_thr)
        cdf_lo = special.gammaincc(self.shape_rate * grid * np.exp(-delta), x_thr)
        pdf = np.maximum((cdf_hi - cdf_lo) / (grid * (np.exp(delta) - np.exp(-delta))), 0.0)

        return RULPrediction(
            remaining_distance=rem,
            mean_rul=mean_rul,
            median_rul=med_rul,
            ci=(ci_lo, ci_hi),
            rul_grid=grid,
            rul_pdf=pdf,
            rul_cdf=cdf,
        )

    def summary(self) -> str:
        rows = [
            ["shape_rate (alpha)", self.shape_rate],
            ["scale_beta (beta)", self.scale_beta],
            ["mean_rate (alpha * beta)", self.mean_rate],
            ["B10 life", self.b_life(10.0)],
            ["B50 (median) life", self.b_life(50.0)],
        ]
        hdr = (
            f"Gamma Degradation Fit (threshold={self.threshold:g}, "
            f"increments={self.n_increments}, logLik={self.loglik:.4f})\n"
        )
        return hdr + table(["Parameter", "Estimate"], rows)

    def __str__(self) -> str:
        return self.summary()


def fit_gamma_process(times, values, unit_ids, threshold: float) -> GammaDegradationFit:
    """Fit a stationary monotone Gamma degradation process by exact increment MLE."""
    dt, dy = _extract_increments(times, values, unit_ids)
    thr = as_positive_float(threshold, "threshold")
    if np.any(dy <= 0.0):
        raise ValueError("Gamma degradation process requires strictly positive increments (dy > 0).")

    c_t = float(np.median(dt))
    c_y = float(np.median(dy))
    dt_s = dt / c_t
    dy_s = dy / c_y
    ln_dy_s = np.log(dy_s)

    r_mean_s = float(np.sum(dy_s) / np.sum(dt_s))

    def profile_nll(log_alpha_s: float) -> float:
        alpha_s = float(np.exp(np.clip(log_alpha_s, -25.0, 25.0)))
        beta_s = r_mean_s / alpha_s
        a = alpha_s * dt_s
        ll = np.sum((a - 1.0) * ln_dy_s - a * np.log(beta_s) - dy_s / beta_s - special.gammaln(a))
        return -float(ll)

    prof = optimize.minimize_scalar(profile_nll, bounds=(-20.0, 20.0), method="bounded", options={"xatol": 1e-12})
    la0 = float(prof.x)
    lb0 = float(np.log(r_mean_s) - la0)

    def joint_nll_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        la = float(np.clip(theta[0], -25.0, 25.0))
        lb = float(np.clip(theta[1], -25.0, 25.0))
        alpha_s = float(np.exp(la))
        beta_s = float(np.exp(lb))
        a = alpha_s * dt_s
        ll = float(np.sum((a - 1.0) * ln_dy_s - a * lb - dy_s / beta_s - special.gammaln(a)))
        g_la = float(np.sum(a * (ln_dy_s - lb - special.digamma(a))))
        g_lb = float(np.sum(dy_s / beta_s - a))
        return -ll, np.array([-g_la, -g_lb], dtype=float)

    opt = optimize.minimize(
        joint_nll_grad,
        np.array([la0, lb0], dtype=float),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-12},
    )
    th_hat = opt.x if np.all(np.isfinite(opt.x)) else np.array([la0, lb0], dtype=float)

    shape_rate = float(np.exp(th_hat[0]) / c_t)
    scale_beta = float(np.exp(th_hat[1]) * c_y)
    mean_rate = float(shape_rate * scale_beta)

    a_orig = shape_rate * dt
    loglik = float(
        np.sum((a_orig - 1.0) * np.log(dy) - a_orig * np.log(scale_beta) - dy / scale_beta - special.gammaln(a_orig))
    )

    return GammaDegradationFit(
        shape_rate=shape_rate,
        scale_beta=scale_beta,
        mean_rate=mean_rate,
        threshold=thr,
        n_increments=int(dt.size),
        loglik=loglik,
    )
