"""Profile monitoring, exact linear-time offline PELT, and Bayesian online change-point detection.

Implements orthonormal polynomial batch profile monitoring (with successive-difference Phase I
covariance estimation), Killick et al. (2012) Pruned Exact Linear Time (PELT) segmentation,
and Adams & MacKay (2007) conjugate Normal-Inverse-Gamma Bayesian Online Change-Point Detection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import special, stats

from ._common import (
    as_1d,
    as_2d,
    as_int_param,
    as_positive_float,
    as_real_float,
    check_alpha,
    table,
)

_NORM_MAD_SCALE = 0.6744897501960817  # Phi^{-1}(0.75)

__all__ = [
    "BOCPDResult",
    "PELTResult",
    "ProfileMonitorResult",
    "bocpd",
    "pelt",
    "profile_monitor",
]


def _robust_diff_sigma(yc: np.ndarray) -> float:
    """Estimate innovation noise SD robustly via MAD of first differences / sqrt(2)."""
    diffs = np.diff(yc) / math.sqrt(2.0)
    med = float(np.median(diffs))
    mad = float(np.median(np.abs(diffs - med)))
    sig = mad / _NORM_MAD_SCALE
    scale_ref = float(np.max(np.abs(yc)))
    if sig > 1e-14 * max(1.0, scale_ref):
        return sig
    sd_diff = float(np.std(diffs, ddof=1)) if diffs.size > 1 else 0.0
    if sd_diff > 1e-14 * max(1.0, scale_ref):
        return sd_diff
    sd_all = float(np.std(yc, ddof=1)) if yc.size > 1 else 0.0
    if sd_all > 0.0:
        return 1e-6 * sd_all
    return 1.0


def _parse_baseline_indices(baseline_idx, m_batches: int) -> np.ndarray:
    """Validate integer indices, slice, or boolean mask selecting Phase I baseline profiles."""
    if isinstance(baseline_idx, slice):
        return np.arange(m_batches, dtype=int)[baseline_idx]
    if isinstance(baseline_idx, (bool, np.bool_)):
        raise TypeError("baseline_idx must be an index sequence, boolean mask, slice, or None.")

    raw = np.asarray(baseline_idx)
    if np.iscomplexobj(raw):
        raise TypeError("baseline_idx must not be complex.")
    if np.issubdtype(raw.dtype, np.bool_):
        if raw.ndim != 1 or raw.size != m_batches:
            raise ValueError(
                f"Boolean baseline_idx must be 1D of length {m_batches}, got shape {raw.shape}."
            )
        return np.flatnonzero(raw)

    if raw.ndim != 1:
        raise ValueError(f"baseline_idx must be 1D, got {raw.ndim}D.")
    if raw.size == 0:
        raise ValueError("baseline_idx cannot be empty.")
    if np.issubdtype(raw.dtype, np.floating):
        if not np.all(np.isfinite(raw)) or not np.all(raw == np.floor(raw)):
            raise TypeError("baseline_idx must contain exact integer indices.")
    idx = np.asarray(raw, dtype=int)
    if np.any(idx < 0) or np.any(idx >= m_batches):
        raise ValueError(f"baseline_idx entries must lie in [0, {m_batches - 1}].")
    return idx


def _equilibrated_mahalanobis(
    Dc: np.ndarray,
    Factors: np.ndarray,
    denom: float,
) -> np.ndarray:
    """Compute Mahalanobis squared distances Dc_i^T S^{-1} Dc_i where S = (Factors^T Factors) / denom."""
    col_max = np.max(np.abs(Factors), axis=0)
    if np.any(col_max <= 0.0) or not np.all(np.isfinite(col_max)):
        raise ValueError("Profile coefficient covariance matrix is singular (zero-variance term).")

    Fn = Factors / col_max
    G = (Fn.T @ Fn) / denom
    G = 0.5 * (G + G.T)
    diag_g = np.diag(G)
    if np.any(diag_g <= 0.0):
        raise ValueError("Profile coefficient covariance matrix is singular.")

    d_g = np.sqrt(diag_g)
    R = G / np.outer(d_g, d_g)
    R = 0.5 * (R + R.T)
    eigvals_R, V_R = np.linalg.eigh(R)
    if float(eigvals_R[0]) <= 1e-12 * float(eigvals_R[-1]):
        raise ValueError("Profile coefficient covariance matrix is singular or collinear.")

    d_total = col_max * d_g
    W = ((Dc / d_total) @ V_R) / np.sqrt(eigvals_R)
    return np.sum(W**2, axis=1)


@dataclass
class ProfileMonitorResult:
    """Orthonormal polynomial functional/rheological profile monitoring result."""

    coefs: np.ndarray
    mean_coefs: np.ndarray
    coef_t2: np.ndarray
    coef_ucl: float
    mse: np.ndarray
    mse_ucl: float
    out_of_control_t2: np.ndarray
    out_of_control_mse: np.ndarray
    out_of_control: np.ndarray

    def summary(self) -> str:
        rows = [
            ["Total batches", int(self.coef_t2.size)],
            ["Polynomial terms p", int(self.coefs.shape[1])],
            ["Coefficient T^2 UCL", self.coef_ucl],
            ["Max coefficient T^2", float(np.max(self.coef_t2))],
            ["T^2 alarms", int(np.sum(self.out_of_control_t2))],
            ["Residual MSE UCL", self.mse_ucl],
            ["Residual MSE alarms", int(np.sum(self.out_of_control_mse))],
            ["Combined alarms", int(np.sum(self.out_of_control))],
        ]
        return table(["Profile metric", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


def profile_monitor(
    x_grid,
    Y_profiles,
    baseline_idx=None,
    degree: int = 2,
    alpha: float = 0.005,
) -> ProfileMonitorResult:
    """Monitor batch response curves via orthonormal Legendre-QR basis T^2 and residual MSE.

    Parameters
    ----------
    x_grid : array-like of shape (k,)
        Grid coordinates (e.g. ``log10(shear_rate)``) mapped internally onto ``[-1, 1]``.
    Y_profiles : array-like of shape (m_batches, k)
        Batch profile responses (one row per batch/run).
    baseline_idx : array-like, slice, or None, optional
        Indices or boolean mask of designated in-control reference batches (Phase II).
        If ``None`` (Phase I), estimates coefficient covariance via the Kang & Albin (2000) /
        Sullivan & Woodall successive-difference estimator ``S_diff = (V^T V) / (2 * (m_b - 1))``
        so sustained shifts do not mask covariance.
    degree : int, default 2
        Polynomial degree ``>= 0`` (number of basis coefficients ``p = degree + 1 < k``).
    alpha : float, default 0.005
        Per-chart false-alarm rate in ``(0, 1)``.
    """
    xg = as_1d(x_grid, "x_grid", min_n=2)
    Y = as_2d(Y_profiles, "Y_profiles", min_rows=3, min_cols=2)
    m_batches, k = Y.shape
    if xg.size != k:
        raise ValueError(
            f"x_grid length ({xg.size}) must match Y_profiles column count ({k})."
        )

    deg = as_int_param(degree, "degree", min_val=0)
    p = deg + 1
    if k <= p:
        raise ValueError(
            f"Grid length k ({k}) must exceed basis dimension degree + 1 ({p}) to estimate residual MSE."
        )
    if np.unique(xg).size < p:
        raise ValueError(
            f"x_grid must have at least {p} distinct points for degree-{deg} polynomial basis."
        )
    alpha_f = check_alpha(alpha, "alpha")

    # Map x_grid onto [-1, 1] without cancellation
    x_min = float(np.min(xg))
    x_max = float(np.max(xg))
    x_mid = 0.5 * (x_min + x_max)
    half_span = 0.5 * (x_max - x_min)
    if half_span <= 0.0:
        raise ValueError("x_grid must span a non-zero interval.")
    xi = (xg - x_mid) / half_span

    # Discrete orthonormal Legendre-QR basis B of shape (k, p) with B^T B = I_p
    V_leg = np.polynomial.legendre.legvander(xi, deg)
    Q, R_qr = np.linalg.qr(V_leg, mode="reduced")
    signs = np.where(np.diag(R_qr) >= 0.0, 1.0, -1.0)
    B = Q * signs

    # Offset-hardened projection across rows of Y
    y0 = float(np.mean(Y))
    Yc = Y - y0
    y0_corr = float(np.mean(Yc))
    y0 += y0_corr
    Yc = Yc - y0_corr

    coefs_c = Yc @ B
    coefs = coefs_c.copy()
    coefs[:, 0] += y0 * float(np.sum(B[:, 0]))
    residuals = Yc - coefs_c @ B.T
    df_res = k - p
    mse = np.sum(residuals**2, axis=1) / float(df_res)

    if baseline_idx is None:
        idx = np.arange(m_batches, dtype=int)
        m_b = m_batches
        if m_b <= p + 1:
            raise ValueError(
                f"Phase I profile_monitor requires m_batches > degree + 2 (got {m_b} <= {p + 1})."
            )
        C_base = coefs
        mean_coefs = np.mean(C_base, axis=0)
        mean_coefs = mean_coefs + np.mean(C_base - mean_coefs, axis=0)
        V_diff = np.diff(C_base, axis=0)
        coef_t2 = _equilibrated_mahalanobis(coefs - mean_coefs, V_diff, 2.0 * float(m_b - 1))
        coef_ucl = float(stats.chi2.ppf(1.0 - alpha_f, p))
    else:
        idx = _parse_baseline_indices(baseline_idx, m_batches)
        m_b = int(idx.size)
        if m_b <= p:
            raise ValueError(
                f"Baseline batch count ({m_b}) must exceed polynomial terms ({p})."
            )
        C_base = coefs[idx]
        mean_coefs = np.mean(C_base, axis=0)
        Cb_c = C_base - mean_coefs
        corr_c = np.mean(Cb_c, axis=0)
        mean_coefs = mean_coefs + corr_c
        Cb_c = Cb_c - corr_c
        coef_t2 = _equilibrated_mahalanobis(coefs - mean_coefs, Cb_c, float(m_b - 1))
        coef_ucl = float(
            (p * (m_b + 1) * (m_b - 1))
            / float(m_b * (m_b - p))
            * stats.f.ppf(1.0 - alpha_f, p, m_b - p)
        )

    mse_bar = float(np.mean(mse[idx]))
    mse_ucl = float(mse_bar * stats.f.ppf(1.0 - alpha_f, df_res, m_b * df_res))

    ooc_t2 = coef_t2 > coef_ucl
    ooc_mse = mse > mse_ucl
    ooc = ooc_t2 | ooc_mse
    return ProfileMonitorResult(
        coefs=coefs,
        mean_coefs=mean_coefs,
        coef_t2=coef_t2,
        coef_ucl=coef_ucl,
        mse=mse,
        mse_ucl=mse_ucl,
        out_of_control_t2=ooc_t2,
        out_of_control_mse=ooc_mse,
        out_of_control=ooc,
    )


@dataclass
class PELTResult:
    """Killick, Fearnhead & Eckley (2012) exact offline PELT segmentation result."""

    changepoints: list[int]
    segment_bounds: list[tuple[int, int]]
    segment_means: np.ndarray
    segment_stds: np.ndarray
    penalty_value: float
    total_cost: float

    def summary(self) -> str:
        rows = [
            [i + 1, s, e, e - s, float(self.segment_means[i]), float(self.segment_stds[i])]
            for i, (s, e) in enumerate(self.segment_bounds)
        ]
        hdr = f"PELT changepoints={self.changepoints} (penalty={self.penalty_value:.4g}, cost={self.total_cost:.4g})\n"
        return hdr + table(["Seg", "Start", "End", "Length", "Mean", "SD"], rows)

    def __str__(self) -> str:
        return self.summary()


def _resolve_pelt_penalty(penalty: str | float, n: int, df_per_cp: float) -> float:
    if isinstance(penalty, (bool, np.bool_)):
        raise TypeError("penalty must be a penalty name ('bic', 'mbic', 'aic') or non-negative float.")
    if isinstance(penalty, str):
        key = penalty.strip().lower()
        if key in {"bic", "sic"}:
            return df_per_cp * math.log(float(n))
        if key == "mbic":
            return (df_per_cp + 1.0) * math.log(float(n))
        if key == "aic":
            return 2.0 * df_per_cp
        if key in {"hq", "hannan-quinn"}:
            return 2.0 * df_per_cp * math.log(max(math.log(float(n)), 1.0001))
        raise ValueError(
            f"Unknown penalty {penalty!r}; expected 'bic', 'mbic', 'aic', 'hq', or a float >= 0."
        )
    pen = as_real_float(penalty, "penalty")
    if pen < 0.0:
        raise ValueError(f"penalty must be >= 0, got {pen}.")
    return pen


def pelt(
    y,
    penalty: str | float = "bic",
    min_size: int = 3,
    model: str = "normal_mean",
    sigma: float | None = None,
) -> PELTResult:
    """Detect multiple offline change-points via exact Pruned Exact Linear Time (PELT) DP.

    Parameters
    ----------
    y : array-like
        1D sequence of length ``n >= max(4, min_size)``.
    penalty : str or float, default "bic"
        Complexity penalty per change-point (``"bic"``, ``"mbic"``, ``"aic"``, ``"hq"``, or
        explicit float ``>= 0``).
    min_size : int, default 3
        Minimum allowed segment length ``>= 2``.
    model : {"normal_mean", "normal_meanvar"}, default "normal_mean"
        Segment likelihood cost model.
    sigma : float or None, optional
        Known noise SD for ``model="normal_mean"``. When ``None``, robustly estimated via
        ``MAD(diff(y) / sqrt(2)) / 0.6745`` so step jumps never inflate noise scale.
    """
    arr = as_1d(y, "y", min_n=4)
    n = arr.size
    ms = as_int_param(min_size, "min_size", min_val=2)
    if n < ms:
        raise ValueError(f"Series length ({n}) must be >= min_size ({ms}).")

    if not isinstance(model, str):
        raise TypeError("model must be a string ('normal_mean' or 'normal_meanvar').")
    mod = model.strip().lower()
    if mod not in {"normal_mean", "normal_meanvar"}:
        raise ValueError(f"Unknown model {model!r}; expected 'normal_mean' or 'normal_meanvar'.")

    df_cp = 2.0 if mod == "normal_mean" else 3.0
    pen = _resolve_pelt_penalty(penalty, n, df_cp)

    # Two-pass centering to eliminate large location offsets
    y_loc = float(np.mean(arr))
    yc = arr - y_loc
    y_corr = float(np.mean(yc))
    y_loc += y_corr
    yc = yc - y_corr

    if mod == "normal_mean":
        sig = _robust_diff_sigma(yc) if sigma is None else as_positive_float(sigma, "sigma")
        z = yc / sig
        s1 = np.concatenate(([0.0], np.cumsum(z)))
        s2 = np.concatenate(([0.0], np.cumsum(z**2)))

        def seg_cost(taus: np.ndarray, t_end: int) -> np.ndarray:
            lengths = (t_end - taus).astype(float)
            sum_z = s1[t_end] - s1[taus]
            sse = (s2[t_end] - s2[taus]) - (sum_z**2) / lengths
            return np.maximum(0.0, sse)

    else:
        if sigma is not None:
            as_positive_float(sigma, "sigma")
        scale_norm = _robust_diff_sigma(yc)
        if scale_norm <= 0.0 or not np.isfinite(scale_norm):
            scale_norm = 1.0
        z = yc / scale_norm
        s1 = np.concatenate(([0.0], np.cumsum(z)))
        s2 = np.concatenate(([0.0], np.cumsum(z**2)))
        log_scale2 = 2.0 * math.log(scale_norm)

        def seg_cost(taus: np.ndarray, t_end: int) -> np.ndarray:
            lengths = (t_end - taus).astype(float)
            sum_z = s1[t_end] - s1[taus]
            sse_z = np.maximum(0.0, (s2[t_end] - s2[taus]) - (sum_z**2) / lengths)
            var_z = np.maximum(sse_z / lengths, 1e-12)
            return lengths * (np.log(var_z) + log_scale2)

    # Exact PELT recursion with min_size-safe delayed pruning:
    # candidate tau dominated at time s (F[tau] + C(tau, s) > F[s]) is pruned once t >= s + ms,
    # guaranteeing 100% exactness identical to unpruned O(N^2) DP for any min_size >= 2.
    F = np.full(n + 1, np.inf, dtype=float)
    F[0] = -pen
    cp_prev = np.zeros(n + 1, dtype=int)
    prune_at = np.full(n + 1, n + ms + 1, dtype=int)
    candidates: list[int] = []

    for t in range(ms, n + 1):
        cand_new = t - ms
        if cand_new == 0 or cand_new >= ms:
            candidates.append(cand_new)
        if candidates:
            candidates = [tau for tau in candidates if t < prune_at[tau]]

        taus = np.asarray(candidates, dtype=int)
        c_vals = seg_cost(taus, t)
        unpen = F[taus] + c_vals
        totals = unpen + pen
        best_idx = int(np.argmin(totals))
        f_t = float(totals[best_idx])
        F[t] = f_t
        cp_prev[t] = int(taus[best_idx])

        dom = taus[unpen > f_t]
        if dom.size:
            prune_at[dom] = np.minimum(prune_at[dom], t + ms)

    # Backtrack optimal segments
    bounds_rev: list[tuple[int, int]] = []
    cur = n
    while cur > 0:
        prev = int(cp_prev[cur])
        bounds_rev.append((prev, cur))
        cur = prev
    bounds = bounds_rev[::-1]

    changepoints = [s for s, _ in bounds if s > 0]
    seg_means = np.empty(len(bounds), dtype=float)
    seg_stds = np.empty(len(bounds), dtype=float)
    for i, (s, e) in enumerate(bounds):
        seg = arr[s:e]
        m_i = float(np.mean(seg))
        m_i += float(np.mean(seg - m_i))
        seg_means[i] = m_i
        seg_stds[i] = float(np.std(seg - m_i, ddof=1)) if (e - s) > 1 else 0.0

    return PELTResult(
        changepoints=changepoints,
        segment_bounds=bounds,
        segment_means=seg_means,
        segment_stds=seg_stds,
        penalty_value=pen,
        total_cost=float(F[n]),
    )


@dataclass
class BOCPDResult:
    """Adams & MacKay (2007) Bayesian Online Change-Point Detection result."""

    run_length_probs: np.ndarray
    map_run_length: np.ndarray
    changepoint_prob: np.ndarray
    predictive_mean: np.ndarray
    alert_indices: np.ndarray

    def summary(self) -> str:
        alerts = [int(i) for i in self.alert_indices]
        rows = [
            ["Observations n", int(self.map_run_length.size)],
            ["Max changepoint probability", float(np.max(self.changepoint_prob))],
            ["Final MAP run length", int(self.map_run_length[-1])],
            ["Alert count", len(alerts)],
            ["Alert indices", str(alerts)],
        ]
        return table(["BOCPD summary", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


def _student_t_logpdf(
    u_obs: float,
    mu: np.ndarray,
    kappa: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> np.ndarray:
    """Vectorized log Student-t predictive density under conjugate Normal-Inverse-Gamma stats."""
    nu = 2.0 * alpha
    scale2 = (beta * (kappa + 1.0)) / (alpha * kappa)
    z2 = ((u_obs - mu) ** 2) / (nu * scale2)
    return (
        special.gammaln(0.5 * (nu + 1.0))
        - special.gammaln(0.5 * nu)
        - 0.5 * np.log(math.pi * nu * scale2)
        - 0.5 * (nu + 1.0) * np.log1p(z2)
    )


def bocpd(
    y,
    hazard: float = 1.0 / 80.0,
    mu0: float | None = None,
    kappa0: float = 0.1,
    alpha0: float = 1.5,
    beta0: float | None = None,
    alert_drop: int = 5,
    max_run_length: int | None = None,
) -> BOCPDResult:
    """Run conjugate Normal-Inverse-Gamma Bayesian Online Change-Point Detection (BOCPD).

    Parameters
    ----------
    y : array-like
        1D sequential observation stream.
    hazard : float, default 1/80
        Constant geometric hazard rate ``H in (0, 1)``.
    mu0 : float or None, optional
        Prior regime mean. Defaults to median of the initial window ``y[:min(20, n)]``.
    kappa0 : float, default 0.1
        Prior mean precision weight ``kappa0 > 0``.
    alpha0 : float, default 1.5
        Prior Inverse-Gamma shape ``alpha0 > 0``.
    beta0 : float or None, optional
        Prior Inverse-Gamma rate ``beta0 > 0``. Defaults to ``alpha0 * sigma_diff^2``.
    alert_drop : int, default 5
        Minimum downward drop in MAP run length ``r_{t-1} - r_t >= alert_drop`` triggering an alert.
    max_run_length : int or None, optional
        Optional cap ``M >= 1`` on tracked run lengths for ``O(n * M)`` time and memory,
        pooling tail run-length mass ``r_t >= M`` into boundary bin ``M``.
    """
    arr = as_1d(y, "y", min_n=3)
    n = arr.size
    hz = check_alpha(hazard, "hazard")
    kap0 = as_positive_float(kappa0, "kappa0")
    alp0 = as_positive_float(alpha0, "alpha0")
    drop_min = as_int_param(alert_drop, "alert_drop", min_val=1)
    max_rl = None if max_run_length is None else as_int_param(max_run_length, "max_run_length", min_val=1)

    if mu0 is None:
        loc = float(np.median(arr[: min(20, n)]))
    else:
        loc = as_real_float(mu0, "mu0")

    yc = arr - loc
    if beta0 is None:
        sc = _robust_diff_sigma(yc)
        if sc <= 0.0 or not np.isfinite(sc):
            sc = 1.0
        beta0_u = alp0
    else:
        b0_val = as_positive_float(beta0, "beta0")
        sc = math.sqrt(b0_val / alp0)
        beta0_u = alp0

    u = yc / sc
    log_h = math.log(hz)
    log_1mh = math.log1p(-hz)

    n_cols = n if max_rl is None else min(n, max_rl + 1)
    run_length_probs = np.zeros((n, n_cols), dtype=float)
    map_run_length = np.zeros(n, dtype=int)
    changepoint_prob = np.zeros(n, dtype=float)
    pred_mean_u = np.zeros(n, dtype=float)

    # t = 0 initialization: regime starts at index 0 with run length r_0 = 0
    run_length_probs[0, 0] = 1.0
    map_run_length[0] = 0
    changepoint_prob[0] = 0.0
    pred_mean_u[0] = 0.0

    # Update NIG hyperparameters after observing u[0]
    kap_act = np.array([kap0 + 1.0], dtype=float)
    mu_act = np.array([(kap0 * 0.0 + u[0]) / (kap0 + 1.0)], dtype=float)
    alp_act = np.array([alp0 + 0.5], dtype=float)
    bet_act = np.array([beta0_u + 0.5 * (kap0 / (kap0 + 1.0)) * (u[0] ** 2)], dtype=float)
    log_p_act = np.array([0.0], dtype=float)

    mu0_arr = np.array([0.0], dtype=float)
    kap0_arr = np.array([kap0], dtype=float)
    alp0_arr = np.array([alp0], dtype=float)
    bet0_arr = np.array([beta0_u], dtype=float)

    for t in range(1, n):
        p_prev = np.exp(log_p_act)
        # Predictive mean mixes continuing regimes (weight 1 - H) with hazard-reset prior mu0 (0.0 in u-space)
        pred_mean_u[t] = (1.0 - hz) * float(np.dot(p_prev, mu_act))

        u_t = float(u[t])
        log_pi_grow = _student_t_logpdf(u_t, mu_act, kap_act, alp_act, bet_act)
        log_pi_new = float(_student_t_logpdf(u_t, mu0_arr, kap0_arr, alp0_arr, bet0_arr)[0])

        # r_t = 0: new regime starts at index t (prior weight H, fresh prior predictive density)
        # r_t = 1..m_prev: existing regime grows by +1 (weight 1 - H)
        m_prev = log_p_act.size
        log_w = np.empty(m_prev + 1, dtype=float)
        log_w[0] = log_h + log_pi_new
        log_w[1:] = log_1mh + log_p_act + log_pi_grow

        log_z = float(special.logsumexp(log_w))
        log_p_curr = log_w - log_z

        # Conjugate NIG update for all m_prev + 1 hypotheses
        mu_pre = np.concatenate((mu0_arr, mu_act))
        kap_pre = np.concatenate((kap0_arr, kap_act))
        alp_pre = np.concatenate((alp0_arr, alp_act))
        bet_pre = np.concatenate((bet0_arr, bet_act))

        kap_upd = kap_pre + 1.0
        diff = u_t - mu_pre
        mu_upd = (kap_pre * mu_pre + u_t) / kap_upd
        alp_upd = alp_pre + 0.5
        bet_upd = bet_pre + 0.5 * (kap_pre / kap_upd) * (diff**2)

        if max_rl is not None and log_p_curr.size > max_rl + 1:
            lp_tail = log_p_curr[max_rl:]
            lp_pool = float(special.logsumexp(lp_tail))
            w_a = math.exp(float(lp_tail[0]) - lp_pool)
            w_b = math.exp(float(lp_tail[1]) - lp_pool)
            w_sum = w_a + w_b
            w_a /= w_sum
            w_b /= w_sum

            log_p_capped = np.empty(max_rl + 1, dtype=float)
            log_p_capped[:max_rl] = log_p_curr[:max_rl]
            log_p_capped[max_rl] = lp_pool
            log_p_curr = log_p_capped

            mu_a, mu_b = float(mu_upd[max_rl]), float(mu_upd[max_rl + 1])
            kap_a, kap_b = float(kap_upd[max_rl]), float(kap_upd[max_rl + 1])
            alp_a, alp_b = float(alp_upd[max_rl]), float(alp_upd[max_rl + 1])
            bet_a, bet_b = float(bet_upd[max_rl]), float(bet_upd[max_rl + 1])
            mu_pool = w_a * mu_a + w_b * mu_b
            kap_pool = w_a * kap_a + w_b * kap_b
            alp_pool = w_a * alp_a + w_b * alp_b
            bet_pool = (
                w_a * bet_a
                + w_b * bet_b
                + 0.5 * w_a * w_b * (kap_a * kap_b / max(kap_pool, 1e-12)) * ((mu_a - mu_b) ** 2)
            )
            mu_upd = np.concatenate((mu_upd[:max_rl], np.array([mu_pool], dtype=float)))
            kap_upd = np.concatenate((kap_upd[:max_rl], np.array([kap_pool], dtype=float)))
            alp_upd = np.concatenate((alp_upd[:max_rl], np.array([alp_pool], dtype=float)))
            bet_upd = np.concatenate((bet_upd[:max_rl], np.array([bet_pool], dtype=float)))

        p_curr = np.exp(log_p_curr)
        run_length_probs[t, : p_curr.size] = p_curr
        map_run_length[t] = int(np.argmax(log_p_curr))
        changepoint_prob[t] = float(p_curr[0])

        kap_act = kap_upd
        mu_act = mu_upd
        alp_act = alp_upd
        bet_act = bet_upd
        log_p_act = log_p_curr

    predictive_mean = loc + sc * pred_mean_u

    # Online alerts: MAP run-length downward drop >= alert_drop, debounced per regime origin
    eff_drop = drop_min if max_rl is None else min(drop_min, max_rl)
    alerts: list[int] = []
    last_origin = -10_000
    for t in range(1, n):
        if (map_run_length[t - 1] - map_run_length[t]) >= eff_drop:
            est_origin = t - int(map_run_length[t])
            if abs(est_origin - last_origin) > 2:
                alerts.append(t)
                last_origin = est_origin

    return BOCPDResult(
        run_length_probs=run_length_probs,
        map_run_length=map_run_length,
        changepoint_prob=changepoint_prob,
        predictive_mean=predictive_mean,
        alert_indices=np.asarray(alerts, dtype=int),
    )
