"""Multivariate Statistical Process Control (MSPC) and PCA sensor fault isolation.

Implements Phase I (exact Beta limit) and Phase II (Tracy-Young-Mason F limit) Hotelling T^2,
Lowry et al. (1992) MEWMA, Crosier (1988) MCUSUM, symmetric whitening T^2 variable
contributions, SVD-based PCA T^2 + Q (Jackson-Mudholkar SPE limit) monitoring, and
Dunia & Qin (1998) single-sensor reconstruction fault isolation.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from ._common import (
    as_1d,
    as_2d,
    as_int_param,
    as_positive_float,
    as_real_float,
    check_alpha,
    table,
)

__all__ = [
    "HotellingResult",
    "MCUSUMResult",
    "MEWMAResult",
    "PCAMonitorModel",
    "PCAMonitorResult",
    "SensorIsolationResult",
    "hotelling_t2",
    "mcusum",
    "mewma",
    "pca_monitor",
    "t2_contributions",
]


def _two_pass_mean_2d(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute high-accuracy column means and centered matrix Xc via two-pass summation."""
    mean = np.mean(X, axis=0)
    Xc = X - mean
    corr = np.mean(Xc, axis=0)
    mean = mean + corr
    Xc = Xc - corr
    return mean, Xc


def _fit_whitener_from_samples(
    X_base: np.ndarray,
    name: str = "X",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate sample mean, covariance (ddof=1), and column-equilibrated correlation eigensolver."""
    m, p = X_base.shape
    if m <= p:
        raise ValueError(f"{name} must have more rows than columns (got m={m}, p={p}).")

    mean, Xc = _two_pass_mean_2d(X_base)
    col_max = np.max(np.abs(Xc), axis=0)
    if np.any(col_max <= 0.0) or not np.all(np.isfinite(col_max)):
        raise ValueError(f"{name} contains a zero-variance (constant) column; covariance is singular.")

    Xn = Xc / col_max
    G = (Xn.T @ Xn) / float(m - 1)
    G = 0.5 * (G + G.T)
    diag_g = np.diag(G)
    if np.any(diag_g <= 0.0):
        raise ValueError(f"{name} covariance matrix has non-positive diagonal entries.")

    d_g = np.sqrt(diag_g)
    R = G / np.outer(d_g, d_g)
    R = 0.5 * (R + R.T)
    eigvals_R, V_R = np.linalg.eigh(R)
    if float(eigvals_R[0]) <= 1e-12 * float(eigvals_R[-1]):
        raise ValueError(f"{name} sample covariance matrix is singular or nearly collinear.")

    d_total = col_max * d_g
    cov = (Xc.T @ Xc) / float(m - 1)
    cov = 0.5 * (cov + cov.T)
    return mean, cov, d_total, eigvals_R, V_R


def _whiten_centered(
    Yc: np.ndarray,
    d_total: np.ndarray,
    eigvals_R: np.ndarray,
    V_R: np.ndarray,
) -> np.ndarray:
    """Map centered observations Yc (n, p) to whitened coordinates W with ||W_i||^2 = T^2_i."""
    return ((Yc / d_total) @ V_R) / np.sqrt(eigvals_R)


def _fit_whitener_phase1_diff(
    X_base: np.ndarray,
    name: str = "X",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate Phase I mean and Holmes-Mergen / Sullivan-Woodall successive-difference covariance.

    Falls back to standard sample covariance only if ``m < p + 2`` or if the successive-difference
    matrix is rank-deficient.
    """
    m, p = X_base.shape
    if m < p + 2:
        return _fit_whitener_from_samples(X_base, name)

    mean, Xc = _two_pass_mean_2d(X_base)
    V = np.diff(Xc, axis=0)
    v_max = np.max(np.abs(V), axis=0)
    if np.any(v_max <= 0.0) or not np.all(np.isfinite(v_max)):
        return _fit_whitener_from_samples(X_base, name)

    Vn = V / v_max
    denom = 2.0 * float(m - 1)
    G = (Vn.T @ Vn) / denom
    G = 0.5 * (G + G.T)
    diag_g = np.diag(G)
    if np.any(diag_g <= 0.0):
        return _fit_whitener_from_samples(X_base, name)

    d_g = np.sqrt(diag_g)
    R = G / np.outer(d_g, d_g)
    R = 0.5 * (R + R.T)
    eigvals_R, V_R = np.linalg.eigh(R)
    if float(eigvals_R[0]) <= 1e-12 * float(eigvals_R[-1]):
        return _fit_whitener_from_samples(X_base, name)

    d_total = v_max * d_g
    cov = (V.T @ V) / denom
    cov = 0.5 * (cov + cov.T)
    return mean, cov, d_total, eigvals_R, V_R


_GL28_U, _GL28_W = np.polynomial.legendre.leggauss(28)
_GL28_U01 = 0.5 * (_GL28_U + 1.0)
_GL28_W01 = 0.5 * _GL28_W


def _mcusum_arl0_radial(h: float, p: int, k: float) -> float:
    """Exact in-control ARL0 of Crosier (1988) MCUSUM via 28-node Gauss-Legendre radial Nystrom chain."""
    u = h * _GL28_U01
    w = h * _GL28_W01
    states = np.r_[0.0, u]
    nc = states[:, None] ** 2
    p0 = stats.ncx2.cdf(k * k, df=p, nc=states**2)
    c_nodes = u + k
    pdf_c = 2.0 * c_nodes[None, :] * stats.ncx2.pdf((c_nodes**2)[None, :], df=p, nc=nc)
    K = np.empty((29, 29), dtype=float)
    K[:, 0] = p0
    K[:, 1:] = pdf_c * w[None, :]
    row_exit = 1.0 - np.sum(K, axis=1)
    if float(np.max(row_exit)) <= 1e-12:
        return 1e15
    try:
        arl = float(np.linalg.solve(np.eye(29) - K, np.ones(29))[0])
    except np.linalg.LinAlgError:
        return 1e15
    return arl if arl > 0.0 and math.isfinite(arl) else 1e15


@functools.lru_cache(maxsize=128)
def _calibrate_mcusum_h(p: int, k: float, arl0: float) -> float:
    """Solve exact Crosier (1988) radial Markov-chain decision interval ``h`` achieving ``ARL0 == arl0``."""
    lo = 1e-4
    while _mcusum_arl0_radial(lo, p, k) >= arl0 and lo > 1e-12:
        lo *= 0.25
    chi_seed = float(stats.chi2.ppf(1.0 - 1.0 / max(arl0, 2.0), df=p))
    hi = max(0.5, math.sqrt(max(chi_seed, 0.25)))
    while _mcusum_arl0_radial(hi, p, k) < arl0:
        lo = hi
        hi *= 1.35
    return float(optimize.brentq(lambda hv: _mcusum_arl0_radial(hv, p, k) - arl0, lo, hi, xtol=1e-5, rtol=1e-6))


def _mewma_arl0_radial(ucl: float, p: int, lam: float) -> float:
    """In-control ARL0 of time-varying-covariance MEWMA via Runger-Prabhu (1996) radial Nystrom chain."""
    if lam >= 1.0:
        sf = float(stats.chi2.sf(ucl, df=p))
        return 1e15 if sf <= 1e-15 else 1.0 / sf

    q_inf = math.sqrt(ucl / (lam * (2.0 - lam)))
    q_nodes = q_inf * _GL28_U01
    w_inf = q_inf * _GL28_W01
    nc_inf = ((1.0 - lam) * q_nodes[:, None]) ** 2
    K_inf = 2.0 * q_nodes[None, :] * stats.ncx2.pdf((q_nodes**2)[None, :], df=p, nc=nc_inf) * w_inf[None, :]
    if float(np.max(1.0 - np.sum(K_inf, axis=1))) <= 1e-12:
        return 1e15
    try:
        L_vec = np.linalg.solve(np.eye(28) - K_inf, np.ones(28))
    except np.linalg.LinAlgError:
        return 1e15
    if np.any(L_vec <= 0.0) or not np.all(np.isfinite(L_vec)):
        return 1e15

    t_trans = min(120, max(1, int(math.ceil(math.log(1e-6) / (2.0 * math.log1p(-lam))))))
    q_curr_nodes = q_nodes
    for i in range(t_trans, 1, -1):
        c_i = (lam / (2.0 - lam)) * (-math.expm1(2.0 * i * math.log1p(-lam)))
        c_prev = (lam / (2.0 - lam)) * (-math.expm1(2.0 * (i - 1) * math.log1p(-lam)))
        q_max_i = math.sqrt(ucl * c_i) / lam
        q_max_prev = math.sqrt(ucl * c_prev) / lam
        qi_nodes = q_max_i * _GL28_U01
        wi = q_max_i * _GL28_W01
        L_interp = np.interp(qi_nodes, q_curr_nodes, L_vec)
        qprev_nodes = q_max_prev * _GL28_U01
        nc_prev = ((1.0 - lam) * qprev_nodes[:, None]) ** 2
        K_step = 2.0 * qi_nodes[None, :] * stats.ncx2.pdf((qi_nodes**2)[None, :], df=p, nc=nc_prev) * wi[None, :]
        L_vec = 1.0 + K_step @ L_interp
        q_curr_nodes = qprev_nodes

    q1_max = math.sqrt(ucl)
    q1_nodes = q1_max * _GL28_U01
    w1 = q1_max * _GL28_W01
    L_interp1 = np.interp(q1_nodes, q_curr_nodes, L_vec)
    pdf1 = 2.0 * q1_nodes * stats.chi2.pdf(q1_nodes**2, df=p)
    return float(1.0 + np.dot(w1 * pdf1, L_interp1))


@functools.lru_cache(maxsize=128)
def _calibrate_mewma_ucl(p: int, lam: float, arl0: float) -> float:
    """Solve Runger-Prabhu (1996) radial Markov-chain ``ucl`` achieving ``ARL0 == arl0``."""
    if lam >= 1.0:
        return float(stats.chi2.ppf(1.0 - 1.0 / arl0, df=p))
    lo = 1e-3
    while _mewma_arl0_radial(lo, p, lam) >= arl0 and lo > 1e-12:
        lo *= 0.25
    hi = max(1.0, float(stats.chi2.ppf(1.0 - 1.0 / max(arl0, 2.0), df=p)))
    while _mewma_arl0_radial(hi, p, lam) < arl0:
        lo = hi
        hi *= 1.3
    return float(optimize.brentq(lambda uv: _mewma_arl0_radial(uv, p, lam) - arl0, lo, hi, xtol=1e-5, rtol=1e-6))


@dataclass
class HotellingResult:
    """Phase I or Phase II Hotelling T^2 multivariate control chart result."""

    t2: np.ndarray
    ucl: float
    alpha: float
    phase: int
    n_vars: int
    mean: np.ndarray
    cov: np.ndarray
    out_of_control: np.ndarray

    def summary(self) -> str:
        rows = [
            ["Phase", f"Phase {'I' if self.phase == 1 else 'II'}"],
            ["Variables p", self.n_vars],
            ["Observations n", int(self.t2.size)],
            ["Alpha", self.alpha],
            ["UCL", self.ucl],
            ["Max T^2", float(np.max(self.t2))],
            ["Out-of-control count", int(np.sum(self.out_of_control))],
        ]
        return table(["Metric", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


def hotelling_t2(X, X_ref=None, alpha: float = 0.0027) -> HotellingResult:
    """Compute Hotelling's T^2 chart with exact Phase I Beta or Phase II F control limits.

    Parameters
    ----------
    X : array-like of shape (n, p)
        Multivariate observations to monitor.
    X_ref : array-like of shape (m, p) or None, optional
        In-control reference baseline for Phase II monitoring (requires ``m > p``).
        If ``None``, performs Phase I retrospective analysis on ``X`` (requires ``n > p + 1``).
    alpha : float, default 0.0027
        False-alarm probability in ``(0, 1)``.
    """
    X_arr = as_2d(X, "X", min_rows=1, min_cols=1)
    alpha_f = check_alpha(alpha, "alpha")
    n, p = X_arr.shape

    if X_ref is None:
        phase = 1
        m = n
        if m <= p + 1:
            raise ValueError(f"Phase I Hotelling T2 requires n > p + 1 (got n={m}, p={p}).")
        mean, cov, d_total, eigvals_R, V_R = _fit_whitener_from_samples(X_arr, "X")
        ucl = float(
            ((m - 1) ** 2 / float(m))
            * stats.beta.ppf(1.0 - alpha_f, 0.5 * p, 0.5 * (m - p - 1))
        )
    else:
        phase = 2
        X_ref_arr = as_2d(X_ref, "X_ref", min_rows=2, min_cols=1)
        if X_ref_arr.shape[1] != p:
            raise ValueError(
                f"X and X_ref must have the same number of columns (got {p} vs {X_ref_arr.shape[1]})."
            )
        m = X_ref_arr.shape[0]
        if m <= p:
            raise ValueError(f"Phase II Hotelling T2 requires X_ref rows m > p (got m={m}, p={p}).")
        mean, cov, d_total, eigvals_R, V_R = _fit_whitener_from_samples(X_ref_arr, "X_ref")
        ucl = float(
            (p * (m + 1) * (m - 1))
            / float(m * (m - p))
            * stats.f.ppf(1.0 - alpha_f, p, m - p)
        )

    W = _whiten_centered(X_arr - mean, d_total, eigvals_R, V_R)
    t2 = np.sum(W**2, axis=1)
    out_of_control = t2 > ucl
    return HotellingResult(
        t2=t2,
        ucl=ucl,
        alpha=alpha_f,
        phase=phase,
        n_vars=p,
        mean=mean,
        cov=cov,
        out_of_control=out_of_control,
    )


@dataclass
class MEWMAResult:
    """Lowry et al. (1992) Multivariate Exponentially Weighted Moving Average result."""

    t2: np.ndarray
    ucl: float
    Z: np.ndarray
    lam: float
    alpha: float
    out_of_control: np.ndarray

    def summary(self) -> str:
        rows = [
            ["Smoothing lambda", self.lam],
            ["Alpha", self.alpha],
            ["UCL", self.ucl],
            ["Observations n", int(self.t2.size)],
            ["Max MEWMA T^2", float(np.max(self.t2))],
            ["Out-of-control count", int(np.sum(self.out_of_control))],
        ]
        return table(["Metric", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


def mewma(
    X,
    X_ref=None,
    lam: float = 0.2,
    h: float | None = None,
    alpha: float = 0.0027,
    arl0: float | None = None,
) -> MEWMAResult:
    """Compute Lowry et al. (1992) MEWMA chart with exact time-varying covariance scaling.

    Parameters
    ----------
    X : array-like of shape (n, p)
        Multivariate stream to monitor.
    X_ref : array-like of shape (m, p) or None, optional
        Reference baseline used to estimate ``mean`` and ``cov``. When ``None`` (Phase I
        self-calibration with ``n >= p + 2``), estimates covariance via Holmes-Mergen /
        Sullivan-Woodall successive differences so sustained shifts do not mask themselves.
    lam : float, default 0.2
        Smoothing constant in ``(0, 1]`` (``lam=1.0`` reduces to instantaneous Hotelling ``T^2``).
    h : float or None, optional
        Explicit upper control limit override ``h > 0``.
    alpha : float, default 0.0027
        Nominal false-alarm rate used when ``h is None`` and ``arl0 is None``.
    arl0 : float or None, optional
        Target in-control Average Run Length ``arl0 > 1``. When provided and ``h is None``,
        calibrates ``ucl`` via Runger & Prabhu (1996) radial Markov-chain quadrature.
    """
    X_arr = as_2d(X, "X", min_rows=1, min_cols=1)
    lam_f = as_real_float(lam, "lam")
    if not 0.0 < lam_f <= 1.0:
        raise ValueError(f"lam must satisfy 0 < lam <= 1, got {lam_f}.")
    alpha_f = check_alpha(alpha, "alpha")
    arl0_f: float | None = None
    if arl0 is not None:
        arl0_f = as_real_float(arl0, "arl0")
        if arl0_f <= 1.0:
            raise ValueError(f"arl0 must be > 1.0, got {arl0_f}.")

    n, p = X_arr.shape
    if X_ref is None:
        mean, _, d_total, eigvals_R, V_R = _fit_whitener_phase1_diff(X_arr, "X")
    else:
        X_ref_arr = as_2d(X_ref, "X_ref", min_rows=2, min_cols=1)
        if X_ref_arr.shape[1] != p:
            raise ValueError(
                f"X and X_ref must have the same number of columns (got {p} vs {X_ref_arr.shape[1]})."
            )
        mean, _, d_total, eigvals_R, V_R = _fit_whitener_from_samples(X_ref_arr, "X_ref")

    if h is not None:
        ucl = as_positive_float(h, "h")
    elif arl0_f is not None:
        ucl = _calibrate_mewma_ucl(p, lam_f, arl0_f)
        alpha_f = 1.0 / arl0_f
    else:
        ucl = float(stats.chi2.ppf(1.0 - alpha_f, p))

    Xc = X_arr - mean
    Z = np.empty((n, p), dtype=float)
    z_prev = np.zeros(p, dtype=float)
    one_m_lam = 1.0 - lam_f
    for idx in range(n):
        z_curr = lam_f * Xc[idx] + one_m_lam * z_prev
        Z[idx] = z_curr
        z_prev = z_curr

    if lam_f == 1.0:
        c_vec = np.ones(n, dtype=float)
    else:
        i_vec = np.arange(1, n + 1, dtype=float)
        log_oml = math.log1p(-lam_f)
        c_vec = (lam_f / (2.0 - lam_f)) * (-np.expm1(2.0 * i_vec * log_oml))

    W_z = _whiten_centered(Z, d_total, eigvals_R, V_R)
    t2 = np.sum(W_z**2, axis=1) / c_vec
    out_of_control = t2 > ucl
    return MEWMAResult(
        t2=t2,
        ucl=ucl,
        Z=Z,
        lam=lam_f,
        alpha=alpha_f,
        out_of_control=out_of_control,
    )


@dataclass
class MCUSUMResult:
    """Crosier (1988) Multivariate Cumulative Sum control chart result."""

    stat: np.ndarray
    h: float
    k: float
    out_of_control: np.ndarray

    def summary(self) -> str:
        rows = [
            ["Reference allowance k", self.k],
            ["Decision threshold h", self.h],
            ["Observations n", int(self.stat.size)],
            ["Max MCUSUM statistic", float(np.max(self.stat))],
            ["Out-of-control count", int(np.sum(self.out_of_control))],
        ]
        return table(["Metric", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


def mcusum(
    X,
    X_ref=None,
    k: float = 0.5,
    h: float | None = None,
    arl0: float = 200.0,
) -> MCUSUMResult:
    """Compute Crosier (1988) multivariate vector-shrinkage CUSUM in whitened coordinates.

    Parameters
    ----------
    X : array-like of shape (n, p)
        Multivariate stream to monitor.
    X_ref : array-like of shape (m, p) or None, optional
        In-control reference baseline. When ``None`` (Phase I self-calibration with ``n >= p + 2``),
        estimates covariance via Holmes-Mergen / Sullivan-Woodall successive differences.
    k : float, default 0.5
        Reference allowance parameter ``k > 0`` (typically half the target Mahalanobis shift).
    h : float or None, optional
        Upper decision interval threshold ``h > 0``. When ``None``, calibrated deterministically
        to ``(p, k, arl0)`` via Crosier's (1988) exact radial Markov-chain integral equation.
    arl0 : float, default 200.0
        Target in-control Average Run Length ``arl0 > 1`` used when ``h is None``.
    """
    X_arr = as_2d(X, "X", min_rows=1, min_cols=1)
    k_f = as_positive_float(k, "k")
    arl0_f = as_real_float(arl0, "arl0")
    if arl0_f <= 1.0:
        raise ValueError(f"arl0 must be > 1.0, got {arl0_f}.")

    n, p = X_arr.shape
    h_f = _calibrate_mcusum_h(p, k_f, arl0_f) if h is None else as_positive_float(h, "h")
    if X_ref is None:
        mean, _, d_total, eigvals_R, V_R = _fit_whitener_phase1_diff(X_arr, "X")
    else:
        X_ref_arr = as_2d(X_ref, "X_ref", min_rows=2, min_cols=1)
        if X_ref_arr.shape[1] != p:
            raise ValueError(
                f"X and X_ref must have the same number of columns (got {p} vs {X_ref_arr.shape[1]})."
            )
        mean, _, d_total, eigvals_R, V_R = _fit_whitener_from_samples(X_ref_arr, "X_ref")

    U = _whiten_centered(X_arr - mean, d_total, eigvals_R, V_R)
    s_vec = np.zeros(p, dtype=float)
    stat = np.empty(n, dtype=float)

    for i in range(n):
        v = s_vec + U[i]
        c_i = float(np.linalg.norm(v))
        if c_i <= k_f:
            s_vec = np.zeros(p, dtype=float)
            stat[i] = 0.0
        else:
            s_vec = v * (1.0 - k_f / c_i)
            stat[i] = c_i - k_f

    out_of_control = stat > h_f
    return MCUSUMResult(
        stat=stat,
        h=h_f,
        k=k_f,
        out_of_control=out_of_control,
    )


def t2_contributions(x_obs, mean, cov) -> np.ndarray:
    """Decompose Hotelling's T^2 via symmetric whitening ``u = Sigma^{-1/2}(x_obs - mean)``.

    Returns non-negative contributions ``u**2`` satisfying ``sum(contrib) == T^2`` identically.
    """
    x_vec = as_1d(x_obs, "x_obs", min_n=1)
    p = x_vec.size
    mu_vec = as_1d(mean, "mean", min_n=1)
    if mu_vec.size != p:
        raise ValueError(f"mean length ({mu_vec.size}) must match x_obs length ({p}).")

    S = as_2d(cov, "cov", min_rows=p, min_cols=p)
    if S.shape != (p, p):
        raise ValueError(f"cov must have shape ({p}, {p}), got {S.shape}.")
    scale_max = float(np.max(np.abs(S)))
    if scale_max <= 0.0:
        raise ValueError("cov must be strictly positive-definite (got zero matrix).")
    if not np.allclose(S, S.T, rtol=1e-8, atol=1e-10 * scale_max):
        raise ValueError("cov must be symmetric.")

    S_sym = 0.5 * (S + S.T)
    s0 = float(np.max(np.diag(S_sym)))
    if s0 <= 0.0:
        raise ValueError("cov must have strictly positive diagonal entries.")

    eigvals, V = np.linalg.eigh(S_sym / s0)
    if float(eigvals[0]) <= 1e-12 * float(eigvals[-1]):
        raise ValueError("cov must be strictly positive-definite.")

    dx = (x_vec - mu_vec) / math.sqrt(s0)
    u = V @ ((V.T @ dx) / np.sqrt(eigvals))
    return u**2


@dataclass
class SensorIsolationResult:
    """Dunia & Qin (1998) single-sensor fault reconstruction and isolation summary."""

    best_sensor: int
    q_original: float
    q_reconstructed: np.ndarray
    reconstructed_value: float
    fault_magnitude: float

    def summary(self) -> str:
        rows = [
            ["Isolated sensor index", self.best_sensor],
            ["Original SPE (Q)", self.q_original],
            ["Reconstructed SPE (Q_min)", float(self.q_reconstructed[self.best_sensor])],
            ["Reconstructed sensor reading", self.reconstructed_value],
            ["Estimated fault magnitude", self.fault_magnitude],
        ]
        return table(["Diagnostic", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


@dataclass
class PCAMonitorResult:
    """Evaluation of a PCA MSPC model across ``n`` multivariate observations."""

    t2: np.ndarray
    t2_ucl: float
    q_spe: np.ndarray
    q_ucl: float
    scores: np.ndarray
    residuals: np.ndarray
    out_of_control_t2: np.ndarray
    out_of_control_q: np.ndarray

    def summary(self) -> str:
        rows = [
            ["In-model T^2", self.t2_ucl, float(np.max(self.t2)), int(np.sum(self.out_of_control_t2))],
            ["Residual Q (SPE)", self.q_ucl, float(np.max(self.q_spe)), int(np.sum(self.out_of_control_q))],
        ]
        return table(["Statistic", "UCL", "Max", "Alarms"], rows)

    def __str__(self) -> str:
        return self.summary()


@dataclass
class PCAMonitorModel:
    """Fitted SVD-PCA multivariate monitoring and fault-isolation model."""

    n_components: int
    mean: np.ndarray
    scale: np.ndarray
    loadings: np.ndarray
    eigenvalues: np.ndarray
    explained_variance_ratio: np.ndarray
    t2_ucl: float
    q_ucl: float
    alpha: float

    def evaluate(self, X) -> PCAMonitorResult:
        """Evaluate in-model ``T^2`` and residual ``Q`` (SPE) across ``X`` of shape ``(n, p)``."""
        p = self.mean.size
        X_arr = as_2d(X, "X", min_rows=1, min_cols=1)
        if X_arr.shape[1] != p:
            raise ValueError(f"X must have {p} columns matching PCA model, got {X_arr.shape[1]}.")

        Z = (X_arr - self.mean) / self.scale
        scores = Z @ self.loadings
        t2 = np.sum((scores**2) / self.eigenvalues, axis=1)
        if self.n_components >= p:
            residuals = np.zeros_like(Z)
            q_spe = np.zeros(Z.shape[0], dtype=float)
        else:
            residuals = Z - scores @ self.loadings.T
            q_spe = np.sum(residuals**2, axis=1)
        return PCAMonitorResult(
            t2=t2,
            t2_ucl=self.t2_ucl,
            q_spe=q_spe,
            q_ucl=self.q_ucl,
            scores=scores,
            residuals=residuals,
            out_of_control_t2=t2 > self.t2_ucl,
            out_of_control_q=q_spe > self.q_ucl,
        )

    def contributions(self, x_obs) -> dict[str, np.ndarray]:
        """Compute non-negative additive ``T^2`` and ``Q`` contributions for a single observation.

        Guarantees ``sum(contrib["t2"]) == t2`` and ``sum(contrib["q"]) == q_spe`` identically.
        """
        p = self.mean.size
        x_vec = as_1d(x_obs, "x_obs", min_n=1)
        if x_vec.size != p:
            raise ValueError(f"x_obs length ({x_vec.size}) must match model dimension ({p}).")

        z = (x_vec - self.mean) / self.scale
        scores = self.loadings.T @ z
        e = np.zeros(p, dtype=float) if self.n_components >= p else (z - self.loadings @ scores)

        # Symmetric whitened subspace decomposition v = P * Lambda^{-1/2} * P^T * z:
        # since P^T P = I_a, ||v||_2^2 == ||Lambda^{-1/2} scores||_2^2 == T^2 identically.
        v_t2 = self.loadings @ (scores / np.sqrt(self.eigenvalues))
        return {
            "t2": v_t2**2,
            "q": e**2,
        }

    def isolate_sensor_fault(self, x_obs) -> SensorIsolationResult:
        """Isolate a single faulty sensor via Dunia & Qin (1998) subspace reconstruction."""
        p = self.mean.size
        x_vec = as_1d(x_obs, "x_obs", min_n=1)
        if x_vec.size != p:
            raise ValueError(f"x_obs length ({x_vec.size}) must match model dimension ({p}).")
        if self.n_components >= p:
            raise ValueError(
                f"Sensor fault isolation requires a non-empty residual subspace (n_components < p), "
                f"got n_components={self.n_components}, p={p}."
            )

        z = (x_vec - self.mean) / self.scale
        c_tilde = np.eye(p, dtype=float) - self.loadings @ self.loadings.T
        e = c_tilde @ z
        q_orig = float(np.dot(e, e))

        diag_c = np.diag(c_tilde)
        f_std = np.zeros(p, dtype=float)
        q_rec = np.full(p, q_orig, dtype=float)

        valid = diag_c > 1e-12
        if not np.any(valid):
            raise ValueError("Residual projection matrix has zero diagonal; single-sensor fault is unidentifiable.")
        f_std[valid] = e[valid] / diag_c[valid]
        q_rec[valid] = np.maximum(0.0, q_orig - (e[valid] ** 2) / diag_c[valid])

        best_j = int(np.argmin(q_rec))
        fault_mag = float(f_std[best_j] * self.scale[best_j])
        rec_val = float(x_vec[best_j] - fault_mag)
        return SensorIsolationResult(
            best_sensor=best_j,
            q_original=q_orig,
            q_reconstructed=q_rec,
            reconstructed_value=rec_val,
            fault_magnitude=fault_mag,
        )

    def summary(self) -> str:
        cum_var = 100.0 * float(np.sum(self.explained_variance_ratio))
        rows = [
            ["Sensors p", int(self.mean.size)],
            ["Retained PCs a", self.n_components],
            ["Explained variance (%)", cum_var],
            ["Alpha", self.alpha],
            ["T^2 UCL", self.t2_ucl],
            ["Q (SPE) UCL", self.q_ucl],
        ]
        return table(["Model attribute", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


def _jackson_mudholkar_q_ucl(res_eigs: np.ndarray, alpha: float) -> float:
    """Jackson & Mudholkar (1979) three-moment Q limit with Satterthwaite fallback."""
    pos = res_eigs[res_eigs > 0.0]
    if pos.size == 0:
        return 0.0

    theta1 = float(np.sum(pos))
    theta2 = float(np.sum(pos**2))
    theta3 = float(np.sum(pos**3))
    if theta1 <= 0.0 or theta2 <= 0.0:
        return 0.0

    h0 = 1.0 - (2.0 * theta1 * theta3) / (3.0 * (theta2**2))
    if h0 > 1e-3:
        c_alpha = float(stats.norm.ppf(1.0 - alpha))
        inner = (
            1.0
            + (c_alpha * math.sqrt(2.0 * theta2 * (h0**2))) / theta1
            + (theta2 * h0 * (h0 - 1.0)) / (theta1**2)
        )
        if inner > 0.0:
            return float(theta1 * (inner ** (1.0 / h0)))

    # Box (1954) / Satterthwaite two-moment scaled chi-squared fallback
    g = theta2 / theta1
    h_df = (theta1**2) / theta2
    return float(g * stats.chi2.ppf(1.0 - alpha, df=h_df))


def _auto_select_pca_components(
    all_eigs: np.ndarray,
    m: int,
    p: int,
    standardized: bool,
) -> int:
    """Select 1 <= a < p via Horn parallel analysis and >=90% cumulative variance coverage."""
    total_var = float(np.sum(all_eigs))
    evr = all_eigs / total_var
    cum_evr = np.cumsum(evr)
    a_90 = int(np.searchsorted(cum_evr, 0.90) + 1)

    a_pa = 1
    if standardized:
        rng = np.random.default_rng(12345)
        n_rep = 80
        pa_eigs = np.empty((n_rep, p), dtype=float)
        for b in range(n_rep):
            G = rng.standard_normal((m, p))
            G -= np.mean(G, axis=0)
            G /= np.std(G, axis=0, ddof=1)
            s_b = np.linalg.svd(G, full_matrices=False, compute_uv=False)
            e_b = np.zeros(p, dtype=float)
            e_b[: s_b.size] = (s_b**2) / float(m - 1)
            pa_eigs[b] = e_b
        pa_thresh = np.percentile(pa_eigs, 95.0, axis=0)
        above = all_eigs > pa_thresh
        # Count leading components exceeding parallel-analysis noise threshold
        a_pa = 0
        for flag in above:
            if flag:
                a_pa += 1
            else:
                break

    a = max(1, a_pa, a_90)
    return min(a, p - 1)


def pca_monitor(
    X_ref,
    n_components: int | None = None,
    alpha: float = 0.01,
    standardize: bool = True,
) -> PCAMonitorModel:
    """Fit an SVD-PCA multivariate monitoring model on in-control reference matrix ``X_ref``.

    Parameters
    ----------
    X_ref : array-like of shape (m, p)
        In-control reference dataset (``m >= 3``, ``p >= 2``).
    n_components : int or None, optional
        Number of principal components ``a`` to retain (``1 <= a <= p``).
        If ``None``, automatically chooses ``1 <= a < p`` via Horn parallel analysis /
        90 % cumulative explained variance.
    alpha : float, default 0.01
        Per-chart false-alarm significance level in ``(0, 1)``.
    standardize : bool, default True
        Whether to scale each variable by its reference sample standard deviation (``ddof=1``).
    """
    X_arr = as_2d(X_ref, "X_ref", min_rows=3, min_cols=2)
    alpha_f = check_alpha(alpha, "alpha")
    if not isinstance(standardize, (bool, np.bool_)):
        raise TypeError("standardize must be a boolean.")

    m, p = X_arr.shape
    mean, Xc = _two_pass_mean_2d(X_arr)

    if standardize:
        col_max = np.max(np.abs(Xc), axis=0)
        if np.any(col_max <= 0.0):
            raise ValueError("X_ref contains a zero-variance (constant) column.")
        scale = col_max * np.std(Xc / col_max, axis=0, ddof=1)
        if np.any(scale <= 0.0) or not np.all(np.isfinite(scale)):
            raise ValueError("X_ref contains a zero-variance (constant) column.")
    else:
        scale = np.ones(p, dtype=float)

    Z = Xc / scale
    z_max = float(np.max(np.abs(Z)))
    if z_max <= 0.0 or not np.isfinite(z_max):
        raise ValueError("X_ref has zero total variance.")

    _, s_norm, Vt = np.linalg.svd(Z / z_max, full_matrices=True)
    all_eigs = np.zeros(p, dtype=float)
    k_svd = min(p, s_norm.size)
    all_eigs[:k_svd] = ((s_norm[:k_svd] * z_max) ** 2) / float(m - 1)
    total_var = float(np.sum(all_eigs))
    if total_var <= 0.0:
        raise ValueError("X_ref has zero total variance.")

    max_rank = int(np.sum(all_eigs > 1e-13 * all_eigs[0]))
    if max_rank < 1:
        raise ValueError("X_ref has numerical rank 0.")

    if n_components is None:
        a = min(_auto_select_pca_components(all_eigs, m, p, bool(standardize)), max_rank)
        a = max(1, min(a, p - 1))
    else:
        a = as_int_param(n_components, "n_components", min_val=1)
        if a > p:
            raise ValueError(f"n_components ({a}) cannot exceed number of columns ({p}).")
        if a > max_rank:
            raise ValueError(
                f"n_components ({a}) exceeds numerical rank ({max_rank}) of X_ref."
            )

    V_full = Vt.T  # (p, p) right singular vectors
    # Canonical deterministic sign convention: largest-magnitude loading in each PC is positive
    loadings = V_full[:, :a].copy()
    for j in range(a):
        piv = int(np.argmax(np.abs(loadings[:, j])))
        if loadings[piv, j] < 0.0:
            loadings[:, j] = -loadings[:, j]

    eig_retained = all_eigs[:a].copy()
    evr_retained = eig_retained / total_var

    if m > a:
        t2_ucl = float(
            (a * (m + 1) * (m - 1))
            / float(m * (m - a))
            * stats.f.ppf(1.0 - alpha_f, a, m - a)
        )
    else:
        t2_ucl = float(stats.chi2.ppf(1.0 - alpha_f, a))

    res_eigs = all_eigs[a:]
    res_eigs = res_eigs[res_eigs > 1e-14 * all_eigs[0]]
    q_ucl = _jackson_mudholkar_q_ucl(res_eigs, alpha_f)

    return PCAMonitorModel(
        n_components=a,
        mean=mean,
        scale=scale,
        loadings=loadings,
        eigenvalues=eig_retained,
        explained_variance_ratio=evr_retained,
        t2_ucl=t2_ucl,
        q_ucl=q_ucl,
        alpha=alpha_f,
    )
