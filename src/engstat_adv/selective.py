"""Selective and distribution-free inference: FDR multiple-testing control and conformal intervals.

Implements Benjamini-Hochberg (1995), Benjamini-Yekutieli (2001), and Storey (2002) adaptive
false-discovery-rate procedures with monotone :math:`q`-values, exact finite-sample split conformal
prediction intervals (including locally studentized heteroscedastic scaling), and Barber, Candès,
Ramdas & Tibshirani (2021) exact Jackknife+ intervals for linear and ridge regression via thin-SVD
Sherman-Morrison leave-one-out updates without :math:`n` refits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._common import _reject_bool_complex, as_1d, as_2d, as_real_float, check_alpha, table

__all__ = [
    "ConformalIntervalResult",
    "FDRResult",
    "conformal_split",
    "fdr_control",
    "jackknife_plus_linear",
]


@dataclass
class FDRResult:
    """Multiple-testing False Discovery Rate (FDR) result."""

    rejected: np.ndarray
    q_values: np.ndarray
    threshold_p: float
    n_discoveries: int
    alpha: float
    pi0_est: float
    method: str

    def summary(self) -> str:
        rows = [
            [
                self.method,
                self.alpha,
                self.pi0_est,
                self.n_discoveries,
                int(self.q_values.size),
                self.threshold_p,
            ]
        ]
        return table(
            ["Method", "Alpha", "pi0_est", "Discoveries", "Total Tests", "Threshold p"],
            rows,
            floatfmt=".5g",
        )

    def __str__(self) -> str:
        return self.summary()


@dataclass
class ConformalIntervalResult:
    """Distribution-free conformal or Jackknife+ prediction intervals."""

    lower: np.ndarray
    upper: np.ndarray
    width: np.ndarray
    quantile_q: float
    alpha: float
    method: str

    def summary(self) -> str:
        n_show = min(8, self.lower.size)
        rows = [
            [i, float(self.lower[i]), float(self.upper[i]), float(self.width[i])]
            for i in range(n_show)
        ]
        head = (
            f"Conformal Prediction Intervals (method={self.method}, "
            f"alpha={self.alpha:.4g}, quantile_q={self.quantile_q:.5g}, n_new={self.lower.size})\n"
        )
        return head + table(["Index", "Lower", "Upper", "Width"], rows, floatfmt=".5g")

    def __str__(self) -> str:
        return self.summary()


# ---------------------------------------------------------------------------
# 1. False Discovery Rate (BH, BY, Storey adaptive q-values)
# ---------------------------------------------------------------------------


def fdr_control(
    p_values,
    alpha: float = 0.05,
    method: str = "bh",
    storey_lambda: float = 0.5,
) -> FDRResult:
    """Control False Discovery Rate across ``p_values`` via BH, BY, or Storey adaptive step-up rules.

    Parameters
    ----------
    p_values : array_like
        1D array of :math:`p`-values in ``[0, 1]``.
    alpha : float, default 0.05
        Target FDR level in ``(0, 1)``.
    method : {"bh", "by", "storey"}, default "bh"
        ``"bh"`` for Benjamini-Hochberg (1995), ``"by"`` for Benjamini-Yekutieli (2001) under
        arbitrary dependence, or ``"storey"`` for Storey (2002) null-proportion adaptive BH.
    storey_lambda : float, default 0.5
        Tuning threshold :math:`\\lambda \\in (0, 1)` used when ``method="storey"``.
    """
    p = as_1d(p_values, "p_values", min_n=1)
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("All p_values must lie in [0, 1].")
    a = check_alpha(alpha, "alpha")
    lam = check_alpha(storey_lambda, "storey_lambda")

    if not isinstance(method, str) or method.strip().lower() not in {"bh", "by", "storey"}:
        raise ValueError(f"method must be 'bh', 'by', or 'storey', got {method!r}.")
    m_str = method.strip().lower()

    m = p.size
    if m_str == "bh":
        pi0 = 1.0
        dep_factor = 1.0
    elif m_str == "by":
        pi0 = 1.0
        dep_factor = float(np.sum(1.0 / np.arange(1, m + 1, dtype=float)))
    else:  # storey
        pi0 = float(min(1.0, (1.0 + float(np.sum(p > lam))) / (m * (1.0 - lam))))
        dep_factor = 1.0

    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    ranks = np.arange(1, m + 1, dtype=float)

    raw_q = (pi0 * dep_factor * m / ranks) * p_sorted
    q_sorted = np.minimum(1.0, np.minimum.accumulate(raw_q[::-1])[::-1])

    q_values = np.empty(m, dtype=float)
    q_values[order] = q_sorted

    rejected = q_values <= a
    n_disc = int(np.sum(rejected))
    thresh_p = float(np.max(p[rejected])) if n_disc > 0 else 0.0

    return FDRResult(
        rejected=rejected,
        q_values=q_values,
        threshold_p=thresh_p,
        n_discoveries=n_disc,
        alpha=a,
        pi0_est=pi0,
        method=m_str,
    )


# ---------------------------------------------------------------------------
# 2. Split Conformal Prediction (Homoscedastic & Locally Scaled)
# ---------------------------------------------------------------------------


def conformal_split(
    y_cal,
    y_hat_cal,
    y_hat_new,
    alpha: float = 0.05,
    scale_cal=None,
    scale_new=None,
) -> ConformalIntervalResult:
    """Construct exact finite-sample split conformal prediction intervals.

    Uses order statistic :math:`k = \\lceil (n_{\\text{cal}} + 1)(1 - \\alpha) \\rceil` of the
    nonconformity scores :math:`|y_{\\text{cal}} - \\hat{y}_{\\text{cal}}| / s_{\\text{cal}}`,
    returning infinite intervals when :math:`k > n_{\\text{cal}}`.
    """
    yc = as_1d(y_cal, "y_cal", min_n=1)
    yhc = as_1d(y_hat_cal, "y_hat_cal", min_n=1)
    if yc.size != yhc.size:
        raise ValueError(f"y_cal length ({yc.size}) must match y_hat_cal length ({yhc.size}).")
    yhn = as_1d(y_hat_new, "y_hat_new", min_n=1)
    a = check_alpha(alpha, "alpha")

    n_cal = yc.size
    n_new = yhn.size

    if (scale_cal is None) != (scale_new is None):
        raise ValueError("scale_cal and scale_new must either both be provided or both be None.")
    if scale_cal is None:
        sc = np.ones(n_cal, dtype=float)
        sn = np.ones(n_new, dtype=float)
    else:
        sc = as_1d(scale_cal, "scale_cal", min_n=1)
        sn = as_1d(scale_new, "scale_new", min_n=1)
        if sc.size != n_cal:
            raise ValueError(f"scale_cal length ({sc.size}) must match y_cal length ({n_cal}).")
        if sn.size != n_new:
            raise ValueError(f"scale_new length ({sn.size}) must match y_hat_new length ({n_new}).")
        if np.any(sc <= 0.0) or np.any(sn <= 0.0):
            raise ValueError("scale_cal and scale_new must contain strictly positive values.")

    scores = np.abs(yc - yhc) / sc
    k = max(1, math.ceil((n_cal + 1) * (1.0 - a) - 1e-12))

    if k > n_cal:
        q_val = float("inf")
        lower = np.full(n_new, -np.inf, dtype=float)
        upper = np.full(n_new, np.inf, dtype=float)
        width = np.full(n_new, np.inf, dtype=float)
    else:
        q_val = float(np.partition(scores, k - 1)[k - 1])
        half = q_val * sn
        lower = yhn - half
        upper = yhn + half
        width = upper - lower

    return ConformalIntervalResult(
        lower=lower,
        upper=upper,
        width=width,
        quantile_q=q_val,
        alpha=a,
        method="split",
    )


# ---------------------------------------------------------------------------
# 3. Barber et al. (2021) Fast Exact Jackknife+ for Linear / Ridge Regression
# ---------------------------------------------------------------------------


def jackknife_plus_linear(
    X_train,
    y_train,
    X_new,
    alpha: float = 0.05,
    ridge: float = 0.0,
    add_intercept: bool = True,
) -> ConformalIntervalResult:
    """Compute exact Jackknife+ prediction intervals for linear / ridge regression without :math:`n` refits.

    Uses thin-SVD Sherman-Morrison leave-one-out updates (Barber, Candès, Ramdas & Tibshirani, 2021)
    with unpenalized intercept when ``add_intercept=True`` so intervals remain location-invariant.
    Accepts 2D ``X_new`` of shape ``(m, p)``, or 1D ``X_new`` of shape ``(m,)`` when ``p == 1``
    (or shape ``(p,)`` representing a single ``(1, p)`` test point when ``p > 1``).
    """
    X_tr = as_2d(X_train, "X_train", min_rows=2, min_cols=1)
    n, p = X_tr.shape
    y_tr = as_1d(y_train, "y_train", min_n=n)
    if y_tr.size != n:
        raise ValueError(f"y_train length ({y_tr.size}) must match X_train rows ({n}).")

    raw_new = np.asarray(X_new)
    _reject_bool_complex(raw_new, "X_new")
    arr_new = np.asarray(raw_new, dtype=float)
    if arr_new.ndim == 1:
        if not np.isfinite(arr_new).all():
            raise ValueError("X_new must contain only finite numeric values.")
        if arr_new.size == 0:
            raise ValueError("X_new must not be empty.")
        if p == 1:
            arr_new = arr_new[:, None]
        elif arr_new.size == p:
            arr_new = arr_new[None, :]
        else:
            raise ValueError(
                f"1D X_new of length {arr_new.size} does not match X_train column count ({p}); "
                f"pass shape (m, {p}) or ({p},)."
            )
    X_te = as_2d(arr_new, "X_new", min_rows=1, min_cols=p)
    if X_te.shape[1] != p:
        raise ValueError(f"X_new must have {p} columns to match X_train, got {X_te.shape[1]}.")

    a = check_alpha(alpha, "alpha")
    lam = as_real_float(ridge, "ridge")
    if lam < 0.0:
        raise ValueError(f"ridge must be >= 0, got {lam}.")
    if not isinstance(add_intercept, (bool, np.bool_)):
        raise TypeError("add_intercept must be a boolean.")
    use_ic = bool(add_intercept)

    if use_ic:
        x_bar = np.mean(X_tr, axis=0)
        y_bar = float(np.mean(y_tr))
        Xc = X_tr - x_bar
        yc = y_tr - y_bar
        X_new_c = X_te - x_bar
        base_h = 1.0 / n
    else:
        y_bar = 0.0
        Xc = X_tr
        yc = y_tr
        X_new_c = X_te
        base_h = 0.0

    if lam == 0.0:
        d_eff = p + (1 if use_ic else 0)
        if n <= d_eff:
            raise ValueError(
                f"OLS Jackknife+ requires n > p (+ intercept) (got n={n}, params={d_eff}); specify ridge > 0."
            )
        # Equilibrate columns so extreme unit disparities (1e-12 vs 1e12) never degrade SVD conditioning
        col_norms = np.linalg.norm(Xc, axis=0)
        if np.any(col_norms == 0.0):
            raise ValueError("Design matrix has a constant/zero column with ridge=0; drop column or set ridge > 0.")
        Xc_eq = Xc / col_norms
        X_new_eq = X_new_c / col_norms

        U, s, Vt = np.linalg.svd(Xc_eq, full_matrices=False)
        tol_sv = max(n, p) * np.finfo(float).eps * float(s[0])
        if float(np.min(s)) <= tol_sv:
            raise ValueError("Design matrix is rank-deficient with ridge=0; specify ridge > 0.")

        uty = U.T @ yc
        y_hat_tr = y_bar + U @ uty
        Z_new = (X_new_eq @ Vt.T) / s[None, :]
        y_hat_new = y_bar + Z_new @ uty
        h_vec = base_h + np.sum(U * U, axis=1)
        cross_h = base_h + (Z_new @ U.T)  # (m, n): x_new^T (X^T X)^{-1} x_i
    else:
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        # Stable s / (s^2 + lam) and s^2 / (s^2 + lam) without s^2 overflow or eager 1/0 warnings
        s_safe = np.where(s > 1e150, s, 1.0)
        s_lo = np.where(s > 1e150, 0.0, s)
        f_sv = np.where(s > 1e150, 1.0 / s_safe, s_lo / (s_lo * s_lo + lam))
        w_sv = s * f_sv
        uty = U.T @ yc
        beta_c = Vt.T @ (f_sv * uty)
        y_hat_tr = y_bar + U @ (w_sv * uty)
        y_hat_new = y_bar + X_new_c @ beta_c
        h_vec = base_h + np.sum((U * U) * w_sv[None, :], axis=1)
        Z_new = (X_new_c @ Vt.T) * f_sv[None, :]
        cross_h = base_h + (Z_new @ U.T)  # (m, n): x_new^T (X^T X + lam I)^{-1} x_i

    e_vec = y_tr - y_hat_tr
    denom = 1.0 - h_vec
    if np.any(denom <= 1e-12):
        raise ValueError("One or more training points have unit leverage (h_i >= 1); increase ridge.")

    loo_shift = e_vec / denom  # (n,)
    r_loo = np.abs(loo_shift)  # R_i^{LOO} = |e_i| / (1 - h_i)

    # Sherman-Morrison LOO predictions: y_hat_{-i}(x_new) = y_hat(x_new) - cross_h * e_i / (1 - h_i)
    y_hat_loo_new = y_hat_new[:, None] - cross_h * loo_shift[None, :]  # (m, n)

    m_new = X_te.shape[0]
    k_up = max(1, math.ceil((n + 1) * (1.0 - a) - 1e-12))
    if k_up > n:
        return ConformalIntervalResult(
            lower=np.full(m_new, -np.inf, dtype=float),
            upper=np.full(m_new, np.inf, dtype=float),
            width=np.full(m_new, np.inf, dtype=float),
            quantile_q=float("inf"),
            alpha=a,
            method="jackknife_plus",
        )

    k_lo = n + 1 - k_up  # 1-indexed floor(alpha * (n + 1)), >= 1 since k_up <= n
    upper_cands = y_hat_loo_new + r_loo[None, :]
    lower_cands = y_hat_loo_new - r_loo[None, :]

    upper = np.partition(upper_cands, k_up - 1, axis=1)[:, k_up - 1]
    lower = np.partition(lower_cands, k_lo - 1, axis=1)[:, k_lo - 1]
    width = upper - lower
    q_loo = float(np.partition(r_loo, k_up - 1)[k_up - 1])

    return ConformalIntervalResult(
        lower=lower,
        upper=upper,
        width=width,
        quantile_q=q_loo,
        alpha=a,
        method="jackknife_plus",
    )
