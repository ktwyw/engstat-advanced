"""Parametric and nonparametric reliability analysis for left-, right-, and interval-censored data.

Provides scale-invariant Weibull and lognormal maximum-likelihood estimation across arbitrary
censoring schemes, Turnbull's (1976) self-consistent EM nonparametric survival estimator, and
Aalen-Johansen competing-risk cumulative incidence functions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special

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
    "CompetingRisksResult",
    "IntervalFitResult",
    "TurnbullResult",
    "competing_risks",
    "fit_interval",
    "turnbull",
]


def _validate_intervals(lower, upper) -> tuple[np.ndarray, np.ndarray]:
    """Validate paired (lower, upper) censoring interval bounds."""
    lo = as_1d(lower, "lower", min_n=2)
    if np.any(lo < 0.0):
        raise ValueError("lower bounds must be >= 0.")

    raw_hi = np.asarray(upper)
    _reject_bool_complex(raw_hi, "upper")
    hi = np.asarray(raw_hi, dtype=float).ravel()
    if np.isnan(hi).any() or np.any(hi == -np.inf):
        raise ValueError("upper bounds must not contain NaN or -inf.")
    if hi.size != lo.size:
        raise ValueError(f"upper length ({hi.size}) must match lower length ({lo.size}).")
    if np.any(hi < lo):
        raise ValueError("Every upper bound must satisfy upper >= lower.")
    if np.any(hi <= 0.0):
        raise ValueError("Every upper bound must be strictly > 0.")
    if np.any((lo == 0.0) & np.isposinf(hi)):
        raise ValueError("Uninformative [0, inf) intervals are not permitted.")
    return lo, hi


def _validate_eval_times(t, name: str = "t") -> np.ndarray:
    """Validate scalar or array evaluation times t >= 0 (allowing +inf)."""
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


def _log_norm_cdf_diff(a: np.ndarray, b: np.ndarray, dw: np.ndarray | None = None) -> np.ndarray:
    """Compute log(Phi(b) - Phi(a)) for a < b without catastrophic cancellation in either tail."""
    out = np.empty_like(a, dtype=float)
    dw_arr = (b - a) if dw is None else dw
    w_mid = (0.5 * (a + b)) if dw is None else (a + 0.5 * dw_arr)
    small = (dw_arr > 0.0) & (dw_arr * np.maximum(1.0, np.abs(w_mid)) < 1e-5)
    if np.any(small):
        m = w_mid[small]
        d = dw_arr[small]
        c2 = ((d * d) / 24.0) * (m * m - 1.0)
        out[small] = np.log(d) - 0.5 * np.log(2.0 * np.pi) - 0.5 * m * m + np.log1p(np.maximum(c2, -0.99))

    rem = ~small
    if not np.any(rem):
        return out

    ar = a[rem]
    br = b[rem]
    out_r = np.empty_like(ar, dtype=float)
    m_pos = ar >= 0.0
    if np.any(m_pos):
        l1 = special.log_ndtr(-ar[m_pos])
        l2 = special.log_ndtr(-br[m_pos])
        diff = np.minimum(l2 - l1, -1e-16)
        out_r[m_pos] = l1 + np.log(-np.expm1(diff))

    m_neg = br <= 0.0
    if np.any(m_neg):
        l1 = special.log_ndtr(br[m_neg])
        l2 = special.log_ndtr(ar[m_neg])
        diff = np.minimum(l2 - l1, -1e-16)
        out_r[m_neg] = l1 + np.log(-np.expm1(diff))

    m_mid = ~(m_pos | m_neg)
    if np.any(m_mid):
        am = ar[m_mid]
        bm = br[m_mid]
        wide = (bm - am) > 1.0
        res_mid = np.empty_like(am)
        if np.any(wide):
            tail_sum = np.minimum(special.ndtr(-bm[wide]) + special.ndtr(am[wide]), 1.0 - 1e-16)
            res_mid[wide] = np.log1p(-tail_sum)
        if np.any(~wide):
            l1 = special.log_ndtr(bm[~wide])
            l2 = special.log_ndtr(am[~wide])
            diff = np.minimum(l2 - l1, -1e-16)
            res_mid[~wide] = l1 + np.log(-np.expm1(diff))
        out_r[m_mid] = res_mid
    out[rem] = out_r
    return out


def _log_sev_cdf(w: np.ndarray) -> np.ndarray:
    """Compute log(1 - exp(-exp(w))) stably across all (-inf, +inf)."""
    mid = (w > -20.0) & (w < 4.0)
    ew_mid = np.exp(np.where(mid, w, 0.0))
    return np.where(
        w >= 4.0,
        0.0,
        np.where(w <= -20.0, w - 0.5 * np.exp(np.clip(w, -745.0, -20.0)), np.log(-np.expm1(-ew_mid))),
    )


def _log_sev_cdf_diff(w_lo: np.ndarray, w_hi: np.ndarray, dw: np.ndarray | None = None) -> np.ndarray:
    """Compute log(exp(-exp(w_lo)) - exp(-exp(w_hi))) for w_lo < w_hi without overflow or cancellation."""
    out = np.empty_like(w_lo, dtype=float)
    dw_arr = (w_hi - w_lo) if dw is None else dw
    w_mid = (0.5 * (w_lo + w_hi)) if dw is None else (w_lo + 0.5 * dw_arr)
    ew_scale = np.exp(np.clip(w_mid, -50.0, 50.0))
    small = (dw_arr > 0.0) & (dw_arr * np.maximum(1.0, np.maximum(np.abs(w_mid), ew_scale)) < 1e-5)
    if np.any(small):
        m = w_mid[small]
        d = dw_arr[small]
        em = np.exp(np.clip(m, -745.0, 700.0))
        c2 = ((d * d) / 24.0) * ((1.0 - em) ** 2 - em)
        out[small] = np.log(d) + m - em + np.log1p(np.maximum(c2, -0.99))

    rem = ~small
    if not np.any(rem):
        return out

    wl = w_lo[rem]
    wh = w_hi[rem]
    neg_dw = np.minimum(-dw_arr[rem], -1e-300) if dw is not None else np.minimum(wl - wh, -1e-16)
    log_delta = wh + np.log(-np.expm1(neg_dw))
    mid = (log_delta > -20.0) & (log_delta < 4.0)
    delta_mid = np.exp(np.where(mid, log_delta, 0.0))
    log_one_minus_exp = np.where(
        log_delta >= 4.0,
        0.0,
        np.where(
            log_delta <= -20.0,
            log_delta - 0.5 * np.exp(np.clip(log_delta, -745.0, -20.0)),
            np.log(-np.expm1(-delta_mid)),
        ),
    )
    ew_lo = np.where(wl <= -745.0, 0.0, np.exp(np.clip(wl, -745.0, 700.0)))
    out[rem] = -ew_lo + log_one_minus_exp
    return out


def _central_hessian(fn, x: np.ndarray, step: float = 1e-4) -> np.ndarray:
    """Symmetric second-order central finite-difference Hessian of scalar function fn at x."""
    k = x.size
    H = np.zeros((k, k), dtype=float)
    f0 = float(fn(x))
    for i in range(k):
        ei = np.zeros(k, dtype=float)
        ei[i] = step
        fp = float(fn(x + ei))
        fm = float(fn(x - ei))
        H[i, i] = (fp - 2.0 * f0 + fm) / (step * step)
        for j in range(i + 1, k):
            ej = np.zeros(k, dtype=float)
            ej[j] = step
            fpp = float(fn(x + ei + ej))
            fpm = float(fn(x + ei - ej))
            fmp = float(fn(x - ei + ej))
            fmm = float(fn(x - ei - ej))
            hij = (fpp - fpm - fmp + fmm) / (4.0 * step * step)
            H[i, j] = hij
            H[j, i] = hij
    return 0.5 * (H + H.T)


def _invert_psd(info_mat: np.ndarray) -> np.ndarray:
    """Invert a symmetric observed Fisher information matrix robustly via SVD."""
    sym = 0.5 * (info_mat + info_mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    max_eig = max(float(np.max(eigvals)), 1e-15)
    inv_eigs = np.where(eigvals > 1e-12 * max_eig, 1.0 / np.maximum(eigvals, 1e-30), 0.0)
    cov = (eigvecs * inv_eigs) @ eigvecs.T
    return 0.5 * (cov + cov.T)


@dataclass
class IntervalFitResult:
    """Maximum-likelihood fit for exact, right-, left-, and interval-censored life data."""

    dist: str
    params: dict[str, float]
    se: dict[str, float]
    cov: np.ndarray
    loglik: float
    aic: float
    n_exact: int
    n_right: int
    n_left: int
    n_interval: int

    def b_life(self, p: float = 10.0) -> float:
        """Return the p-th percentile life B_p (e.g. B10 for p=10.0)."""
        pv = _check_percentile(p)
        q = pv / 100.0
        if self.dist == "weibull":
            beta = self.params["beta"]
            eta = self.params["eta"]
            w_q = np.log(-np.log1p(-q))
            return float(np.exp(np.log(eta) + w_q / beta))
        mu_log = self.params["mu_log"]
        sigma_log = self.params["sigma_log"]
        z_q = float(special.ndtri(q))
        return float(np.exp(mu_log + z_q * sigma_log))

    def b_life_ci(self, p: float = 10.0, conf: float = 0.95) -> tuple[float, float]:
        """Delta-method confidence interval on log(B_p), guaranteeing strictly positive bounds."""
        pv = _check_percentile(p)
        c = check_conf(conf)
        q = pv / 100.0
        bp = self.b_life(pv)
        ln_bp = float(np.log(bp))
        if self.dist == "weibull":
            beta = self.params["beta"]
            eta = self.params["eta"]
            w_q = float(np.log(-np.log1p(-q)))
            grad = np.array([-w_q / (beta * beta), 1.0 / eta], dtype=float)
        else:
            z_q = float(special.ndtri(q))
            grad = np.array([1.0, z_q], dtype=float)
        var_ln_bp = max(float(grad @ self.cov @ grad), 0.0)
        z_crit = float(special.ndtri(0.5 + 0.5 * c))
        half = z_crit * float(np.sqrt(var_ln_bp))
        return (float(np.exp(ln_bp - half)), float(np.exp(ln_bp + half)))

    def survival(self, t) -> np.ndarray:
        """Evaluate parametric survival function S(t) = P(T > t) for t >= 0."""
        arr = _validate_eval_times(t, "t")
        out = np.empty_like(arr, dtype=float)
        zero_mask = arr == 0.0
        inf_mask = np.isposinf(arr)
        pos_mask = ~(zero_mask | inf_mask)
        out[zero_mask] = 1.0
        out[inf_mask] = 0.0
        if np.any(pos_mask):
            tp = arr[pos_mask]
            if self.dist == "weibull":
                beta = self.params["beta"]
                eta = self.params["eta"]
                w = np.clip(beta * (np.log(tp) - np.log(eta)), -700.0, 700.0)
                out[pos_mask] = np.exp(-np.exp(w))
            else:
                mu_log = self.params["mu_log"]
                sigma_log = self.params["sigma_log"]
                z = (np.log(tp) - mu_log) / sigma_log
                out[pos_mask] = special.ndtr(-z)
        return np.asarray(out, dtype=float)

    def summary(self) -> str:
        rows = [[k, self.params[k], self.se.get(k, float("nan"))] for k in self.params]
        hdr = (
            f"Interval-Censored Parametric MLE ({self.dist})\n"
            f"Counts: exact={self.n_exact}, right={self.n_right}, left={self.n_left}, interval={self.n_interval}\n"
            f"logLik={self.loglik:.4f}, AIC={self.aic:.4f}, B10={self.b_life(10.0):.4g}\n"
        )
        return hdr + table(["Parameter", "Estimate", "Std.Err."], rows)

    def __str__(self) -> str:
        return self.summary()


def fit_interval(lower, upper, dist: str = "weibull", conf: float = 0.95) -> IntervalFitResult:
    """Fit a Weibull or lognormal distribution under arbitrary exact/left/right/interval censoring.

    Times are internally rescaled by the median positive finite endpoint so optimization is
    completely scale-invariant across arbitrary physical time units (1e-9 to 1e12).
    """
    lo, hi = _validate_intervals(lower, upper)
    check_conf(conf)
    if not isinstance(dist, str):
        raise TypeError("dist must be a string ('weibull' or 'lognorm').")
    dist_key = dist.strip().lower()
    if dist_key not in ("weibull", "lognorm"):
        raise ValueError(f"Unsupported dist {dist!r}; choose 'weibull' or 'lognorm'.")

    m_exact = np.isfinite(hi) & (lo == hi) & (lo > 0.0)
    m_right = np.isposinf(hi) & (lo > 0.0)
    m_left = (lo == 0.0) & np.isfinite(hi) & (hi > 0.0)
    m_int = (lo > 0.0) & np.isfinite(hi) & (hi > lo)

    n_exact = int(np.sum(m_exact))
    n_right = int(np.sum(m_right))
    n_left = int(np.sum(m_left))
    n_interval = int(np.sum(m_int))
    if n_exact + n_left + n_interval < 1:
        raise ValueError("At least one uncensored, left-censored, or interval-censored failure is required.")

    pos_pts = np.concatenate([lo[lo > 0.0], hi[np.isfinite(hi) & (hi > 0.0)]])
    t_scale = float(np.median(pos_pts))
    lo_s = lo / t_scale
    hi_s = hi / t_scale

    y_exact = np.log(lo_s[m_exact]) if n_exact else np.empty(0)
    y_right = np.log(lo_s[m_right]) if n_right else np.empty(0)
    y_left = np.log(hi_s[m_left]) if n_left else np.empty(0)
    y_int_lo = np.log(lo_s[m_int]) if n_interval else np.empty(0)
    dy_int = np.log1p((hi[m_int] - lo[m_int]) / lo[m_int]) if n_interval else np.empty(0)
    y_int_hi = (y_int_lo + dy_int) if n_interval else np.empty(0)

    # θ = (log_scale_s, log_shape), where:
    # - Weibull: log_scale_s = log(eta / t_scale), log_shape = log(beta)  -> u = theta[0], s = exp(-theta[1])
    # - Lognorm: log_scale_s = mu_log - log(t_scale), log_shape = -log(sigma_log) -> u = theta[0], s = exp(-theta[1])
    def scaled_loglik(theta: np.ndarray) -> float:
        u = float(theta[0])
        log_shape = float(np.clip(theta[1], -14.0, 14.0))
        s = float(np.exp(-log_shape))
        ll = 0.0
        if dist_key == "weibull":
            if n_exact:
                w = np.clip((y_exact - u) / s, -700.0, 700.0)
                ll += float(np.sum(-y_exact + log_shape + w - np.exp(w)))
            if n_right:
                w = np.clip((y_right - u) / s, -700.0, 700.0)
                ll += float(np.sum(-np.exp(w)))
            if n_left:
                w = (y_left - u) / s
                ll += float(np.sum(_log_sev_cdf(w)))
            if n_interval:
                w_lo = (y_int_lo - u) / s
                dw = dy_int / s
                w_hi = w_lo + dw
                ll += float(np.sum(_log_sev_cdf_diff(w_lo, w_hi, dw=dw)))
        else:
            if n_exact:
                w = (y_exact - u) / s
                ll += float(np.sum(-y_exact + log_shape - 0.5 * np.log(2.0 * np.pi) - 0.5 * w * w))
            if n_right:
                w = (y_right - u) / s
                ll += float(np.sum(special.log_ndtr(-w)))
            if n_left:
                w = (y_left - u) / s
                ll += float(np.sum(special.log_ndtr(w)))
            if n_interval:
                w_lo = (y_int_lo - u) / s
                dw = dy_int / s
                w_hi = w_lo + dw
                ll += float(np.sum(_log_norm_cdf_diff(w_lo, w_hi, dw=dw)))
        return ll

    pseudo = np.concatenate(
        [
            y_exact,
            y_right + 0.25,
            y_left - 0.5,
            0.5 * (y_int_lo + y_int_hi),
        ]
    )
    u0 = float(np.mean(pseudo))
    s0 = max(float(np.std(pseudo)), 0.25)
    x0 = np.array([u0, -np.log(s0)], dtype=float)

    res1 = optimize.minimize(
        lambda th: -scaled_loglik(th),
        x0,
        method="L-BFGS-B",
        bounds=[(-35.0, 35.0), (-12.0, 12.0)],
        options={"ftol": 1e-14, "gtol": 1e-10},
    )
    res2 = optimize.minimize(
        lambda th: -scaled_loglik(th),
        res1.x,
        method="BFGS",
        options={"gtol": 1e-10},
    )
    th_hat = res2.x if res2.fun <= res1.fun and np.all(np.isfinite(res2.x)) else res1.x
    res3 = optimize.minimize(
        lambda th: -scaled_loglik(th),
        th_hat,
        method="Nelder-Mead",
        options={"xatol": 1e-11, "fatol": 1e-13, "maxiter": 1000},
    )
    best_fun = -scaled_loglik(th_hat)
    if res3.fun < best_fun and np.all(np.isfinite(res3.x)):
        th_hat = res3.x
    ll_scaled = float(scaled_loglik(th_hat))
    loglik = float(ll_scaled - n_exact * np.log(t_scale))
    aic = float(4.0 - 2.0 * loglik)

    # Observed Fisher Hessian in (log_scale, log_shape) coordinates
    obs_info = -_central_hessian(scaled_loglik, th_hat, step=1e-4)
    cov_theta = _invert_psd(obs_info)

    if dist_key == "weibull":
        eta = float(t_scale * np.exp(th_hat[0]))
        beta = float(np.exp(th_hat[1]))
        # Map (log_eta, log_beta) -> (beta, eta)
        jac = np.array([[0.0, beta], [eta, 0.0]], dtype=float)
        cov = jac @ cov_theta @ jac.T
        cov = 0.5 * (cov + cov.T)
        params = {"beta": beta, "eta": eta}
        se = {
            "beta": float(np.sqrt(max(cov[0, 0], 0.0))),
            "eta": float(np.sqrt(max(cov[1, 1], 0.0))),
        }
    else:
        mu_log = float(th_hat[0] + np.log(t_scale))
        sigma_log = float(np.exp(-th_hat[1]))
        median = float(np.exp(mu_log))
        # Map (mu_log, -log(sigma_log)) -> (mu_log, sigma_log)
        jac = np.array([[1.0, 0.0], [0.0, -sigma_log]], dtype=float)
        cov = jac @ cov_theta @ jac.T
        cov = 0.5 * (cov + cov.T)
        params = {"mu_log": mu_log, "sigma_log": sigma_log, "median": median}
        se_mu = float(np.sqrt(max(cov[0, 0], 0.0)))
        se = {
            "mu_log": se_mu,
            "sigma_log": float(np.sqrt(max(cov[1, 1], 0.0))),
            "median": float(median * se_mu),
        }

    return IntervalFitResult(
        dist=dist_key,
        params=params,
        se=se,
        cov=cov,
        loglik=loglik,
        aic=aic,
        n_exact=n_exact,
        n_right=n_right,
        n_left=n_left,
        n_interval=n_interval,
    )


@dataclass
class TurnbullResult:
    """Nonparametric survival estimate via Turnbull's (1976) self-consistent EM algorithm."""

    intervals: np.ndarray
    mass: np.ndarray
    time: np.ndarray
    survival: np.ndarray
    n_iter: int
    converged: bool

    def summary(self) -> str:
        rows = [
            [float(self.intervals[j, 0]), float(self.intervals[j, 1]), float(self.mass[j])]
            for j in range(min(self.intervals.shape[0], 15))
        ]
        hdr = (
            f"Turnbull Nonparametric Interval-Censored Survival\n"
            f"Equivalence classes={self.intervals.shape[0]}, iterations={self.n_iter}, converged={self.converged}\n"
        )
        return hdr + table(["q_lower", "p_upper", "Mass"], rows)

    def __str__(self) -> str:
        return self.summary()


def turnbull(lower, upper, tol: float = 1e-9, max_iter: int = 2000) -> TurnbullResult:
    """Compute Turnbull (1976) self-consistent nonparametric survival estimator over equivalence classes.

    Follows the standard survival half-open censoring convention: exact failures have ``lower == upper``
    (closed ``[t, t]``), whereas right-censored ``[c, inf)``, left-censored ``[0, u]``, and interval-censored
    ``(l, u]`` observations denote survival past ``lower`` and failure at or before ``upper``, reducing
    identically to the Kaplan-Meier estimator on right-censored datasets.
    """
    lo, hi = _validate_intervals(lower, upper)
    tol_v = as_positive_float(tol, "tol")
    max_it = as_int_param(max_iter, "max_iter", min_val=1)
    n = lo.size

    # Token encoding: (coord, kind) with kind=0 for '[x', kind=1 for 'x]', kind=2 for '(x'
    is_exact = np.isfinite(hi) & (lo == hi)
    left_kinds = np.where(is_exact, 0, 2)
    right_kinds = np.ones(n, dtype=int)

    token_set: set[tuple[float, int]] = set()
    for i in range(n):
        token_set.add((float(lo[i]), int(left_kinds[i])))
        token_set.add((float(hi[i]), int(right_kinds[i])))

    tokens = sorted(token_set, key=lambda tk: (tk[0], tk[1]))
    eq_pairs: list[tuple[tuple[float, int], tuple[float, int]]] = []
    for idx in range(len(tokens) - 1):
        t_cur, t_nxt = tokens[idx], tokens[idx + 1]
        cur_is_left = t_cur[1] in (0, 2)
        nxt_is_right = t_nxt[1] == 1
        if cur_is_left and nxt_is_right:
            eq_pairs.append((t_cur, t_nxt))

    m = len(eq_pairs)
    intervals = np.array([[lp[0], rp[0]] for lp, rp in eq_pairs], dtype=float)

    # Indicator matrix A[i, j] = 1 iff equivalence interval j lies inside observation i
    A = np.zeros((n, m), dtype=float)
    for j, (lp, rp) in enumerate(eq_pairs):
        for i in range(n):
            obs_l = (float(lo[i]), int(left_kinds[i]))
            obs_r = (float(hi[i]), int(right_kinds[i]))
            if obs_l <= lp and rp <= obs_r:
                A[i, j] = 1.0

    def em_step(p: np.ndarray) -> np.ndarray:
        denom = np.maximum(A @ p, 1e-300)
        p_next = p * ((1.0 / denom) @ A) / float(n)
        s_tot = float(np.sum(p_next))
        return p_next / s_tot if s_tot > 0.0 else p_next

    def loglik_fn(p: np.ndarray) -> float:
        return float(np.sum(np.log(np.maximum(A @ p, 1e-300))))

    mass = np.full(m, 1.0 / float(m), dtype=float)
    converged = False
    n_iter = 0

    for it in range(1, max_it + 1):
        n_iter = it
        p1 = em_step(mass)
        diff1 = float(np.max(np.abs(p1 - mass)))
        if diff1 <= tol_v:
            mass = p1
            converged = True
            break

        # Monotone SQUAREM acceleration step with pure-EM safeguard
        p2 = em_step(p1)
        r = p1 - mass
        v = (p2 - p1) - r
        v_norm2 = float(np.dot(v, v))
        if v_norm2 > 1e-30:
            alpha = -np.sqrt(float(np.dot(r, r)) / v_norm2)
            alpha = float(np.clip(alpha, -32.0, -1.0))
            cand = mass - 2.0 * alpha * r + (alpha * alpha) * v
            cand = np.maximum(cand, 0.0)
            csum = float(np.sum(cand))
            if csum > 0.0:
                cand /= csum
                cand_em = em_step(cand)
                if loglik_fn(cand_em) >= loglik_fn(p2):
                    p2 = cand_em

        diff2 = float(np.max(np.abs(p2 - p1)))
        mass = p2
        if diff2 <= tol_v:
            converged = True
            break

    # Clean negligible boundary dust and renormalize
    mass = np.where(mass < 1e-15, 0.0, mass)
    mass /= float(np.sum(mass))

    times_list = [0.0]
    surv_list = [1.0]
    cum_mass = 0.0
    for j in range(m):
        qj, pj = float(intervals[j, 0]), float(intervals[j, 1])
        mj = float(mass[j])
        if np.isposinf(pj):
            if qj > times_list[-1]:
                times_list.append(qj)
                surv_list.append(max(0.0, 1.0 - cum_mass))
        elif qj == pj:
            cum_mass = min(1.0, cum_mass + mj)
            if pj > times_list[-1]:
                times_list.append(pj)
                surv_list.append(max(0.0, 1.0 - cum_mass))
            else:
                surv_list[-1] = max(0.0, 1.0 - cum_mass)
        else:
            if qj > times_list[-1]:
                times_list.append(qj)
                surv_list.append(max(0.0, 1.0 - cum_mass))
            cum_mass = min(1.0, cum_mass + mj)
            if pj > times_list[-1]:
                times_list.append(pj)
                surv_list.append(max(0.0, 1.0 - cum_mass))
            else:
                surv_list[-1] = max(0.0, 1.0 - cum_mass)

    return TurnbullResult(
        intervals=intervals,
        mass=mass,
        time=np.asarray(times_list, dtype=float),
        survival=np.asarray(surv_list, dtype=float),
        n_iter=n_iter,
        converged=converged,
    )


@dataclass
class CompetingRisksResult:
    """Aalen-Johansen Cumulative Incidence Functions vs. biased cause-specific Kaplan-Meier."""

    times: np.ndarray
    causes: list[int]
    overall_survival: np.ndarray
    cif: dict[int, np.ndarray]
    naive_km_incidence: dict[int, np.ndarray]

    def summary(self) -> str:
        rows = []
        for k in self.causes:
            rows.append([k, float(self.cif[k][-1]), float(self.naive_km_incidence[k][-1])])
        hdr = (
            f"Competing Risks Aalen-Johansen CIF (causes={self.causes})\n"
            f"Final overall survival S(t_max)={self.overall_survival[-1]:.4f}\n"
        )
        return hdr + table(["Cause", "Final CIF", "Final Naive 1-KM"], rows)

    def __str__(self) -> str:
        return self.summary()


def competing_risks(times, cause) -> CompetingRisksResult:
    """Compute overall Kaplan-Meier survival, Aalen-Johansen CIFs, and naive 1 - KM curves.

    ``cause == 0`` denotes a right-censored survivor; integer ``cause >= 1`` denotes distinct
    competing failure modes. At every evaluated time ``t``, ``overall_survival + sum_k cif[k] == 1``.
    """
    t = as_1d(times, "times", min_n=2)
    if np.any(t <= 0.0):
        raise ValueError("times must be strictly > 0.")

    raw_c = np.asarray(cause)
    _reject_bool_complex(raw_c, "cause")
    c_float = np.asarray(raw_c, dtype=float).ravel()
    if not np.isfinite(c_float).all():
        raise ValueError("cause must contain finite non-negative integers.")
    if c_float.size != t.size:
        raise ValueError(f"cause length ({c_float.size}) must match times length ({t.size}).")
    if np.any(c_float < 0.0) or np.any(c_float != np.floor(c_float)):
        raise ValueError("cause must contain exact non-negative integers (0 for censored, >=1 for failure modes).")
    c_int = c_float.astype(int)

    causes = sorted(int(k) for k in np.unique(c_int) if k >= 1)
    if not causes:
        raise ValueError("At least one failure event (cause >= 1) is required.")

    uniq_t = np.unique(t)
    grid = np.concatenate([[0.0], uniq_t])
    m = grid.size

    overall_surv = np.ones(m, dtype=float)
    cif: dict[int, np.ndarray] = {k: np.zeros(m, dtype=float) for k in causes}
    naive_km: dict[int, np.ndarray] = {k: np.zeros(m, dtype=float) for k in causes}

    s_curr = 1.0
    s_km_cause: dict[int, float] = {k: 1.0 for k in causes}
    cif_curr: dict[int, float] = {k: 0.0 for k in causes}

    for j in range(1, m):
        tj = grid[j]
        n_risk = int(np.sum(t >= tj))
        at_t = t == tj
        d_total = 0
        s_prev = s_curr
        for k in causes:
            d_jk = int(np.sum(at_t & (c_int == k)))
            d_total += d_jk
            if d_jk > 0:
                cif_curr[k] += s_prev * (float(d_jk) / float(n_risk))
                s_km_cause[k] *= 1.0 - (float(d_jk) / float(n_risk))
            cif[k][j] = cif_curr[k]
            naive_km[k][j] = 1.0 - s_km_cause[k]
        if d_total > 0:
            s_curr = s_prev * (1.0 - float(d_total) / float(n_risk))
        overall_surv[j] = s_curr

    return CompetingRisksResult(
        times=grid,
        causes=causes,
        overall_survival=overall_surv,
        cif=cif,
        naive_km_incidence=naive_km,
    )
