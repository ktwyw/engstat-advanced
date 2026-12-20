"""Accelerated Life Testing (ALT): Arrhenius thermal and Inverse Power Law (IPL) AFT models.

Implements right-censored Weibull and lognormal Accelerated Failure Time (AFT) regression,
observed Fisher covariance estimation, delta-method positive B_p life extrapolation intervals
at nominal use conditions, and likelihood-ratio testing of shape/scale invariance across stress levels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats

from ._common import (
    BOLTZMANN_EV_PER_K,
    GAS_CONST_J_MOL_K,
    as_1d,
    as_bool_mask,
    as_positive_float,
    as_real_float,
    check_conf,
    table,
)

__all__ = [
    "ALTUsePrediction",
    "ArrheniusALTFit",
    "IPLALTFit",
    "ShapeInvarianceTest",
    "fit_arrhenius",
    "fit_ipl",
    "test_common_shape",
]


def _check_dist(dist: str) -> str:
    if not isinstance(dist, str):
        raise TypeError("dist must be a string ('lognorm' or 'weibull').")
    d = dist.strip().lower()
    if d not in ("lognorm", "weibull"):
        raise ValueError(f"Unsupported dist {dist!r}; choose 'lognorm' or 'weibull'.")
    return d


def _check_percentile(p: float) -> float:
    pv = as_real_float(p, "p")
    if not 0.0 < pv < 100.0:
        raise ValueError(f"Percentile p must be strictly between 0 and 100, got {pv}.")
    return pv


def _std_quantile(dist: str, q: float) -> float:
    if dist == "lognorm":
        return float(special.ndtri(q))
    return float(np.log(-np.log1p(-q)))


def _invert_psd(info_mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (info_mat + info_mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    max_eig = max(float(np.max(eigvals)), 1e-15)
    inv_eigs = np.where(eigvals > 1e-12 * max_eig, 1.0 / np.maximum(eigvals, 1e-30), 0.0)
    cov = (eigvecs * inv_eigs) @ eigvecs.T
    return 0.5 * (cov + cov.T)


def _aft_negloglik_grad_hess(
    theta: np.ndarray,
    X: np.ndarray,
    y_cent: np.ndarray,
    failed: np.ndarray,
    dist: str,
    *,
    want_hess: bool = False,
):
    """Exact negative log-likelihood (up to -sum_{d_i=1} ln t_i), gradient, and Hessian for AFT."""
    p = X.shape[1]
    beta_reg = theta[:p]
    kappa = float(np.clip(theta[p], -14.0, 14.0))
    sigma = float(np.exp(kappa))
    inv_sigma = 1.0 / sigma

    w = (y_cent - X @ beta_reg) * inv_sigma
    psi = np.empty_like(w)
    dpsi = np.empty_like(w)
    ll_terms = np.empty_like(w)

    if dist == "weibull":
        wc = np.clip(w, -700.0, 700.0)
        ew = np.exp(wc)
        ll_terms = np.where(failed, -kappa + wc - ew, -ew)
        psi = np.where(failed, 1.0 - ew, -ew)
        dpsi = -ew
    else:
        log_2pi = float(np.log(2.0 * np.pi))
        ll_fail = -kappa - 0.5 * log_2pi - 0.5 * w * w
        ll_cens = special.log_ndtr(-w)
        ll_terms = np.where(failed, ll_fail, ll_cens)

        # Standard normal hazard h(w) = phi(w) / Phi(-w) evaluated stably in log space
        w_cens = w[~failed]
        log_phi = -0.5 * log_2pi - 0.5 * w_cens * w_cens
        log_sf = special.log_ndtr(-w_cens)
        haz = np.exp(np.clip(log_phi - log_sf, -700.0, 700.0))

        psi[failed] = -w[failed]
        psi[~failed] = -haz
        dpsi[failed] = -1.0
        # For large w >> 0, haz(w) ~ w + 1/w - 2/w^3 so haz*(haz - w) -> 1 stably
        dpsi[~failed] = -np.maximum(haz * (haz - w_cens), 1e-15)

    nll = -float(np.sum(ll_terms))
    d_float = failed.astype(float)
    grad_beta = (psi * inv_sigma) @ X
    grad_kappa = float(np.sum(d_float + w * psi))
    grad = np.concatenate([grad_beta, [grad_kappa]])

    if not want_hess:
        return nll, grad

    # Exact observed Fisher information matrix (-d^2 ell / d theta d theta^T)
    w_beta = (-dpsi) * (inv_sigma * inv_sigma)
    H_bb = (X.T * w_beta) @ X
    H_bk = -((psi + w * dpsi) * inv_sigma) @ X
    H_kk = -float(np.sum(w * psi + (w * w) * dpsi))

    info = np.zeros((p + 1, p + 1), dtype=float)
    info[:p, :p] = H_bb
    info[:p, p] = H_bk
    info[p, :p] = H_bk
    info[p, p] = H_kk
    return nll, grad, 0.5 * (info + info.T)


def _fit_aft_design(
    X: np.ndarray,
    y: np.ndarray,
    failed: np.ndarray,
    dist: str,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit right-censored AFT model on centered log-times y - y_bar and design matrix X."""
    p = X.shape[1]
    y_bar = float(np.mean(y))
    y_cent = y - y_bar

    if x0 is None:
        if int(np.sum(failed)) >= p + 1:
            Xf = X[failed]
            yf = y_cent[failed]
            b_ols, *_ = np.linalg.lstsq(Xf, yf, rcond=None)
            resid = yf - Xf @ b_ols
            s_init = max(float(np.std(resid)), 0.15)
        else:
            b_ols, *_ = np.linalg.lstsq(X, y_cent, rcond=None)
            s_init = max(float(np.std(y_cent - X @ b_ols)), 0.25)
        init = np.concatenate([b_ols, [np.log(s_init)]])
    else:
        init = x0.copy()
        init[0] -= y_bar if X.shape[1] == 2 and np.allclose(X[:, 0], 1.0) else 0.0

    bounds = [(-50.0, 50.0)] * p + [(-12.0, 12.0)]
    res1 = optimize.minimize(
        lambda th: _aft_negloglik_grad_hess(th, X, y_cent, failed, dist, want_hess=False),
        init,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-15, "gtol": 1e-11},
    )
    res2 = optimize.minimize(
        lambda th: _aft_negloglik_grad_hess(th, X, y_cent, failed, dist, want_hess=False),
        res1.x,
        jac=True,
        method="BFGS",
        options={"gtol": 1e-11},
    )
    th = res2.x if res2.fun <= res1.fun and np.all(np.isfinite(res2.x)) else res1.x
    nll_c, _, info_c = _aft_negloglik_grad_hess(th, X, y_cent, failed, dist, want_hess=True)

    # Restore y_bar offset and exact Jacobian -sum_{d_i=1} ln(t_i)
    loglik = -nll_c - float(np.sum(y[failed]))
    return th, y_bar, loglik, info_c


@dataclass
class ALTUsePrediction:
    """Extrapolated use-condition life metrics and positive delta-method confidence limits."""

    stress_use: float
    median_life: float
    b_life: float
    b_life_ci: tuple[float, float]
    percentile_p: float
    acceleration_factor: float

    def summary(self) -> str:
        rows = [
            ["Use stress", self.stress_use],
            ["Median life (B50)", self.median_life],
            [f"B{self.percentile_p:g} life", self.b_life],
            [f"B{self.percentile_p:g} CI low", self.b_life_ci[0]],
            [f"B{self.percentile_p:g} CI high", self.b_life_ci[1]],
            ["Acceleration factor", self.acceleration_factor],
        ]
        return "ALT Use-Stress Prediction\n" + table(["Metric", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


@dataclass
class ArrheniusALTFit:
    """Arrhenius thermal Accelerated Failure Time model ln(T) = gamma0 + gamma1 * (1000 / T_K) + sigma * W.

    ``cov`` and ``se`` correspond to parameter vector ``(gamma0, gamma1, log_sigma)``.
    """

    dist: str
    gamma0: float
    gamma1: float
    activation_energy_ev: float
    activation_energy_kj_mol: float
    scale_sigma: float
    beta: float | None
    se: np.ndarray
    cov: np.ndarray
    loglik: float
    aic: float
    max_temp_c: float

    def predict_use(self, temp_c: float, p: float = 10.0, conf: float = 0.95) -> ALTUsePrediction:
        """Extrapolate median life, B_p life, positive B_p CI, and acceleration factor at ``temp_c``."""
        tc = as_real_float(temp_c, "temp_c")
        tk_use = tc + 273.15
        if tk_use <= 0.0:
            raise ValueError(f"temp_c must be above absolute zero (-273.15 degC), got {tc}.")
        pv = _check_percentile(p)
        c = check_conf(conf)

        x_use = 1000.0 / tk_use
        x_max = 1000.0 / (self.max_temp_c + 273.15)
        mu_use = self.gamma0 + self.gamma1 * x_use
        mu_max = self.gamma0 + self.gamma1 * x_max

        w_50 = _std_quantile(self.dist, 0.5)
        w_q = _std_quantile(self.dist, pv / 100.0)

        median_life = float(np.exp(mu_use + self.scale_sigma * w_50))
        ln_bp = mu_use + self.scale_sigma * w_q
        b_life = float(np.exp(ln_bp))
        af = float(np.exp(mu_use - mu_max))

        grad = np.array([1.0, x_use, self.scale_sigma * w_q], dtype=float)
        var_ln_bp = max(float(grad @ self.cov @ grad), 0.0)
        z_crit = float(special.ndtri(0.5 + 0.5 * c))
        half = z_crit * float(np.sqrt(var_ln_bp))
        ci = (float(np.exp(ln_bp - half)), float(np.exp(ln_bp + half)))

        return ALTUsePrediction(
            stress_use=tc,
            median_life=median_life,
            b_life=b_life,
            b_life_ci=ci,
            percentile_p=pv,
            acceleration_factor=af,
        )

    def summary(self) -> str:
        rows = [
            ["gamma0 (intercept)", self.gamma0, float(self.se[0])],
            ["gamma1 (1000/T_K slope)", self.gamma1, float(self.se[1])],
            ["scale_sigma", self.scale_sigma, float(self.scale_sigma * self.se[2])],
            ["E_a (eV)", self.activation_energy_ev, float(self.se[1] * 1000.0 * BOLTZMANN_EV_PER_K)],
            ["E_a (kJ/mol)", self.activation_energy_kj_mol, float(self.se[1] * GAS_CONST_J_MOL_K)],
        ]
        if self.beta is not None:
            rows.append(["beta (Weibull shape)", self.beta, float(self.beta * self.se[2])])
        hdr = f"Arrhenius ALT Fit ({self.dist}) — logLik={self.loglik:.4f}, AIC={self.aic:.4f}\n"
        return hdr + table(["Parameter", "Estimate", "Std.Err."], rows)

    def __str__(self) -> str:
        return self.summary()


def fit_arrhenius(
    hours,
    temp_c,
    failed,
    dist: str = "lognorm",
    conf: float = 0.95,
) -> ArrheniusALTFit:
    """Fit an Arrhenius thermal AFT model to right-censored accelerated life test data."""
    h = as_1d(hours, "hours", min_n=3)
    if np.any(h <= 0.0):
        raise ValueError("hours must be strictly > 0.")
    tc = as_1d(temp_c, "temp_c", min_n=3)
    if tc.size != h.size:
        raise ValueError(f"temp_c length ({tc.size}) must match hours length ({h.size}).")
    tk = tc + 273.15
    if np.any(tk <= 0.0):
        raise ValueError("All temperatures must exceed absolute zero (-273.15 degC).")
    d = as_bool_mask(failed, h.size, "failed")
    if int(np.sum(d)) < 2:
        raise ValueError("At least 2 uncensored failures are required to fit an Arrhenius ALT model.")
    dist_key = _check_dist(dist)
    check_conf(conf)

    x_inv = 1000.0 / tk
    x_bar = float(np.mean(x_inv))
    s_x = float(np.std(x_inv))
    if s_x <= 0.0:
        raise ValueError("At least 2 distinct temperature levels are required.")

    z = (x_inv - x_bar) / s_x
    X = np.column_stack([np.ones_like(z), z])
    y = np.log(h)

    th, y_bar, loglik, info_a = _fit_aft_design(X, y, d, dist_key)
    cov_a = _invert_psd(info_a)

    a0, a1, kappa = float(th[0]), float(th[1]), float(th[2])
    gamma1 = a1 / s_x
    gamma0 = y_bar + a0 - gamma1 * x_bar
    scale_sigma = float(np.exp(kappa))
    beta = float(1.0 / scale_sigma) if dist_key == "weibull" else None

    # Map (a0, a1, log_sigma) -> (gamma0, gamma1, log_sigma)
    M = np.array(
        [
            [1.0, -x_bar / s_x, 0.0],
            [0.0, 1.0 / s_x, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    cov = 0.5 * (M @ cov_a @ M.T + (M @ cov_a @ M.T).T)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))

    ea_ev = float(gamma1 * 1000.0 * BOLTZMANN_EV_PER_K)
    ea_kj = float(gamma1 * GAS_CONST_J_MOL_K)
    aic = float(6.0 - 2.0 * loglik)

    return ArrheniusALTFit(
        dist=dist_key,
        gamma0=float(gamma0),
        gamma1=float(gamma1),
        activation_energy_ev=ea_ev,
        activation_energy_kj_mol=ea_kj,
        scale_sigma=scale_sigma,
        beta=beta,
        se=se,
        cov=cov,
        loglik=float(loglik),
        aic=aic,
        max_temp_c=float(np.max(tc)),
    )


@dataclass
class IPLALTFit:
    """Inverse Power Law Accelerated Failure Time model ln(T) = gamma0 - power_n * ln(S) + sigma * W.

    ``cov`` and ``se`` correspond to parameter vector ``(gamma0, power_n, log_sigma)``.
    """

    dist: str
    gamma0: float
    power_n: float
    scale_sigma: float
    beta: float | None
    se: np.ndarray
    cov: np.ndarray
    loglik: float
    aic: float
    max_stress: float

    def predict_use(self, stress_use: float, p: float = 10.0, conf: float = 0.95) -> ALTUsePrediction:
        """Extrapolate median life, B_p life, positive B_p CI, and acceleration factor at ``stress_use``."""
        su = as_positive_float(stress_use, "stress_use")
        pv = _check_percentile(p)
        c = check_conf(conf)

        ln_s = float(np.log(su))
        ln_s_max = float(np.log(self.max_stress))
        mu_use = self.gamma0 - self.power_n * ln_s
        mu_max = self.gamma0 - self.power_n * ln_s_max

        w_50 = _std_quantile(self.dist, 0.5)
        w_q = _std_quantile(self.dist, pv / 100.0)

        median_life = float(np.exp(mu_use + self.scale_sigma * w_50))
        ln_bp = mu_use + self.scale_sigma * w_q
        b_life = float(np.exp(ln_bp))
        af = float(np.exp(mu_use - mu_max))

        grad = np.array([1.0, -ln_s, self.scale_sigma * w_q], dtype=float)
        var_ln_bp = max(float(grad @ self.cov @ grad), 0.0)
        z_crit = float(special.ndtri(0.5 + 0.5 * c))
        half = z_crit * float(np.sqrt(var_ln_bp))
        ci = (float(np.exp(ln_bp - half)), float(np.exp(ln_bp + half)))

        return ALTUsePrediction(
            stress_use=su,
            median_life=median_life,
            b_life=b_life,
            b_life_ci=ci,
            percentile_p=pv,
            acceleration_factor=af,
        )

    def summary(self) -> str:
        rows = [
            ["gamma0 (intercept)", self.gamma0, float(self.se[0])],
            ["power_n (IPL exponent)", self.power_n, float(self.se[1])],
            ["scale_sigma", self.scale_sigma, float(self.scale_sigma * self.se[2])],
        ]
        if self.beta is not None:
            rows.append(["beta (Weibull shape)", self.beta, float(self.beta * self.se[2])])
        hdr = f"Inverse Power Law ALT Fit ({self.dist}) — logLik={self.loglik:.4f}, AIC={self.aic:.4f}\n"
        return hdr + table(["Parameter", "Estimate", "Std.Err."], rows)

    def __str__(self) -> str:
        return self.summary()


def fit_ipl(
    hours,
    stress,
    failed,
    dist: str = "weibull",
    conf: float = 0.95,
) -> IPLALTFit:
    """Fit an Inverse Power Law (IPL) AFT model ln(T) = gamma0 - power_n * ln(S) + sigma * W."""
    h = as_1d(hours, "hours", min_n=3)
    if np.any(h <= 0.0):
        raise ValueError("hours must be strictly > 0.")
    s = as_1d(stress, "stress", min_n=3)
    if s.size != h.size:
        raise ValueError(f"stress length ({s.size}) must match hours length ({h.size}).")
    if np.any(s <= 0.0):
        raise ValueError("stress must be strictly > 0 for the Inverse Power Law model.")
    d = as_bool_mask(failed, h.size, "failed")
    if int(np.sum(d)) < 2:
        raise ValueError("At least 2 uncensored failures are required to fit an IPL ALT model.")
    dist_key = _check_dist(dist)
    check_conf(conf)

    x_ln = np.log(s)
    x_bar = float(np.mean(x_ln))
    s_x = float(np.std(x_ln))
    if s_x <= 0.0:
        raise ValueError("At least 2 distinct stress levels are required.")

    z = (x_ln - x_bar) / s_x
    X = np.column_stack([np.ones_like(z), z])
    y = np.log(h)

    th, y_bar, loglik, info_a = _fit_aft_design(X, y, d, dist_key)
    cov_a = _invert_psd(info_a)

    a0, a1, kappa = float(th[0]), float(th[1]), float(th[2])
    power_n = -a1 / s_x
    gamma0 = y_bar + a0 + power_n * x_bar
    scale_sigma = float(np.exp(kappa))
    beta = float(1.0 / scale_sigma) if dist_key == "weibull" else None

    # Map (a0, a1, log_sigma) -> (gamma0, power_n, log_sigma)
    M = np.array(
        [
            [1.0, x_bar / s_x, 0.0],
            [0.0, -1.0 / s_x, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    cov = 0.5 * (M @ cov_a @ M.T + (M @ cov_a @ M.T).T)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    aic = float(6.0 - 2.0 * loglik)

    return IPLALTFit(
        dist=dist_key,
        gamma0=float(gamma0),
        power_n=float(power_n),
        scale_sigma=scale_sigma,
        beta=beta,
        se=se,
        cov=cov,
        loglik=float(loglik),
        aic=aic,
        max_stress=float(np.max(s)),
    )


@dataclass
class ShapeInvarianceTest:
    """Likelihood-ratio test of constant shape/scale across stress levels with >= 2 failures."""

    lrt_stat: float
    df: int
    p_value: float
    stress_levels: np.ndarray
    group_shapes: np.ndarray
    pooled_shape: float

    def summary(self) -> str:
        rows = [[float(sv), float(sh)] for sv, sh in zip(self.stress_levels, self.group_shapes)]
        rows.append(["Pooled", self.pooled_shape])
        hdr = (
            f"ALT Shape-Invariance LRT: G2={self.lrt_stat:.4f}, df={self.df}, p={self.p_value:.4g}\n"
        )
        return hdr + table(["Stress", "Shape"], rows)

    def __str__(self) -> str:
        return self.summary()


def test_common_shape(
    hours,
    stress,
    failed,
    dist: str = "weibull",
) -> ShapeInvarianceTest:
    """Likelihood-ratio test of common Weibull shape beta (or lognormal sigma) across stress levels.

    Fits separate location and scale parameters at each stress level having ``>= 2`` observed
    failures versus a one-way common-scale AFT model across those stress levels.
    """
    h = as_1d(hours, "hours", min_n=4)
    if np.any(h <= 0.0):
        raise ValueError("hours must be strictly > 0.")
    s = as_1d(stress, "stress", min_n=4)
    if s.size != h.size:
        raise ValueError(f"stress length ({s.size}) must match hours length ({h.size}).")
    d = as_bool_mask(failed, h.size, "failed")
    dist_key = _check_dist(dist)

    uniq_s = np.unique(s)
    eligible = np.array([sv for sv in uniq_s if int(np.sum(d & (s == sv))) >= 2], dtype=float)
    k_groups = eligible.size
    if k_groups < 2:
        raise ValueError("At least 2 stress levels with >= 2 failures each are required.")

    ll_separate = 0.0
    group_mus = np.empty(k_groups, dtype=float)
    group_log_sigmas = np.empty(k_groups, dtype=float)
    group_shapes = np.empty(k_groups, dtype=float)

    sub_mask = np.isin(s, eligible)
    h_sub = h[sub_mask]
    s_sub = s[sub_mask]
    d_sub = d[sub_mask]
    y_sub = np.log(h_sub)

    for k, sv in enumerate(eligible):
        gk = s_sub == sv
        yk = y_sub[gk]
        dk = d_sub[gk]
        Xk = np.ones((yk.size, 1), dtype=float)
        th_k, y_bar_k, ll_k, _ = _fit_aft_design(Xk, yk, dk, dist_key)
        ll_separate += float(ll_k)
        group_mus[k] = float(y_bar_k + th_k[0])
        group_log_sigmas[k] = float(th_k[1])
        sig_k = float(np.exp(th_k[1]))
        group_shapes[k] = float(1.0 / sig_k) if dist_key == "weibull" else sig_k

    # One-hot design matrix across the K eligible stress levels with common scale sigma
    X_pool = np.zeros((y_sub.size, k_groups), dtype=float)
    for k, sv in enumerate(eligible):
        X_pool[s_sub == sv, k] = 1.0

    y_bar_sub = float(np.mean(y_sub))
    x0_pool = np.concatenate([group_mus - y_bar_sub, [float(np.mean(group_log_sigmas))]])
    th_pool, _, ll_common, _ = _fit_aft_design(X_pool, y_sub, d_sub, dist_key, x0=x0_pool)

    sig_pool = float(np.exp(th_pool[-1]))
    pooled_shape = float(1.0 / sig_pool) if dist_key == "weibull" else sig_pool
    lrt_stat = float(max(0.0, 2.0 * (ll_separate - ll_common)))
    df = int(k_groups - 1)
    p_val = float(stats.chi2.sf(lrt_stat, df=df))

    return ShapeInvarianceTest(
        lrt_stat=lrt_stat,
        df=df,
        p_value=p_val,
        stress_levels=eligible,
        group_shapes=group_shapes,
        pooled_shape=pooled_shape,
    )


test_common_shape.__test__ = False  # type: ignore[attr-defined]
