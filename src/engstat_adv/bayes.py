"""Analytical conjugate Bayesian models, Weibayes zero-failure demonstration plans, and 2D Weibull grid posteriors."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats

from ._common import (
    _reject_bool_complex,
    as_1d,
    as_bool_mask,
    as_int_param,
    as_positive_float,
    as_real_float,
    check_conf,
    table,
)

__all__ = [
    "BayesianWeibullPosterior",
    "ConjugatePosterior",
    "WeibayesPlanResult",
    "bayesian_weibull_grid",
    "beta_binomial",
    "gamma_poisson",
    "weibayes_zero_failure",
]


def _validate_eval_input(x) -> tuple[np.ndarray, bool]:
    """Validate scalar or array input for posterior pdf/cdf evaluation."""
    if isinstance(x, (bool, np.bool_)):
        raise TypeError("x must be numeric, not boolean.")
    if isinstance(x, (complex, np.complexfloating)):
        raise TypeError("x must be real-valued, not complex.")
    raw = np.asarray(x)
    _reject_bool_complex(raw, "x")
    is_scalar = raw.ndim == 0
    arr = np.asarray(raw, dtype=float)
    if np.isnan(arr).any():
        raise ValueError("x must not contain NaN values.")
    return arr, is_scalar


def _beta_hpd(a: float, b: float, conf: float) -> tuple[float, float]:
    """Exact minimum-width credible (HPD) interval for Beta(a, b)."""
    alpha = 1.0 - conf
    if a == 1.0 and b == 1.0:
        return (0.5 * alpha, 1.0 - 0.5 * alpha)
    if a <= 1.0 and b >= 1.0:
        return (0.0, float(stats.beta.ppf(conf, a, b)))
    if a >= 1.0 and b <= 1.0:
        return (float(stats.beta.ppf(1.0 - conf, a, b)), 1.0)
    if a < 1.0 and b < 1.0:
        hi_left = float(stats.beta.ppf(conf, a, b))
        lo_right = float(stats.beta.ppf(1.0 - conf, a, b))
        if hi_left <= 1.0 - lo_right:
            return (0.0, hi_left)
        return (lo_right, 1.0)

    # Strictly unimodal interior mode: a > 1 and b > 1
    if abs(a - b) <= 1e-14 * max(a, b):
        return (
            float(stats.beta.ppf(0.5 * alpha, a, b)),
            float(stats.beta.ppf(1.0 - 0.5 * alpha, a, b)),
        )

    def width(u: float) -> float:
        return float(stats.beta.ppf(u + conf, a, b) - stats.beta.ppf(u, a, b))

    res = optimize.minimize_scalar(
        width,
        bounds=(0.0, alpha),
        method="bounded",
        options={"xatol": 1e-14},
    )
    u_best = float(res.x)
    w_best = width(u_best)

    # Polish via equal-density root equation logpdf(ppf(u + conf)) == logpdf(ppf(u))
    eps = max(1e-15, 1e-12 * alpha)
    if 2.0 * eps < alpha:
        def logpdf_diff(u: float) -> float:
            lo = stats.beta.ppf(u, a, b)
            hi = stats.beta.ppf(u + conf, a, b)
            return float(stats.beta.logpdf(hi, a, b) - stats.beta.logpdf(lo, a, b))

        fa = logpdf_diff(eps)
        fb = logpdf_diff(alpha - eps)
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb <= 0.0:
            u_root = float(optimize.brentq(logpdf_diff, eps, alpha - eps, xtol=1e-15, rtol=1e-14))
            if width(u_root) <= w_best:
                u_best = u_root

    return (float(stats.beta.ppf(u_best, a, b)), float(stats.beta.ppf(u_best + conf, a, b)))


def _gamma_hpd(shape: float, rate: float, conf: float) -> tuple[float, float]:
    """Exact minimum-width HPD interval for Gamma(shape, rate) via unit-scale optimization."""
    scale = 1.0 / rate
    if shape <= 1.0:
        return (0.0, float(stats.gamma.ppf(conf, a=shape, scale=scale)))

    alpha = 1.0 - conf

    def unit_width(u: float) -> float:
        return float(stats.gamma.ppf(u + conf, a=shape, scale=1.0) - stats.gamma.ppf(u, a=shape, scale=1.0))

    res = optimize.minimize_scalar(
        unit_width,
        bounds=(0.0, alpha),
        method="bounded",
        options={"xatol": 1e-14},
    )
    u_best = float(res.x)
    w_best = unit_width(u_best)

    eps = max(1e-15, 1e-12 * alpha)
    if 2.0 * eps < alpha:
        def logpdf_diff(u: float) -> float:
            lo = stats.gamma.ppf(u, a=shape, scale=1.0)
            hi = stats.gamma.ppf(u + conf, a=shape, scale=1.0)
            return float(stats.gamma.logpdf(hi, a=shape, scale=1.0) - stats.gamma.logpdf(lo, a=shape, scale=1.0))

        fa = logpdf_diff(eps)
        fb = logpdf_diff(alpha - eps)
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb <= 0.0:
            u_root = float(optimize.brentq(logpdf_diff, eps, alpha - eps, xtol=1e-15, rtol=1e-14))
            if unit_width(u_root) <= w_best:
                u_best = u_root

    lo_unit = float(stats.gamma.ppf(u_best, a=shape, scale=1.0))
    hi_unit = float(stats.gamma.ppf(u_best + conf, a=shape, scale=1.0))
    return (lo_unit * scale, hi_unit * scale)


@dataclass
class ConjugatePosterior:
    """Analytical conjugate posterior summary with exact equal-tail and HPD credible intervals."""

    family: str
    post_params: tuple[float, ...]
    mean: float
    std: float
    median: float
    mode: float | None
    ci_equal_tail: tuple[float, float]
    ci_hpd: tuple[float, float]

    def pdf(self, x):
        """Evaluate the exact posterior probability density function at ``x``."""
        arr, is_scalar = _validate_eval_input(x)
        if self.family == "beta":
            a, b = self.post_params
            out = stats.beta.pdf(arr, a, b)
        elif self.family == "gamma":
            shape, rate = self.post_params
            out = stats.gamma.pdf(arr, a=shape, scale=1.0 / rate)
        else:
            raise ValueError(f"Unsupported conjugate family {self.family!r}.")
        return float(out) if is_scalar else np.asarray(out, dtype=float)

    def cdf(self, x):
        """Evaluate the exact posterior cumulative distribution function at ``x``."""
        arr, is_scalar = _validate_eval_input(x)
        if self.family == "beta":
            a, b = self.post_params
            out = stats.beta.cdf(arr, a, b)
        elif self.family == "gamma":
            shape, rate = self.post_params
            out = stats.gamma.cdf(arr, a=shape, scale=1.0 / rate)
        else:
            raise ValueError(f"Unsupported conjugate family {self.family!r}.")
        return float(out) if is_scalar else np.asarray(out, dtype=float)

    def summary(self) -> str:
        """Return a formatted plain-text summary table."""
        mode_val = "None" if self.mode is None else self.mode
        rows = [
            ["family", self.family],
            ["post_params", f"({', '.join(f'{p:.4g}' for p in self.post_params)})"],
            ["mean", self.mean],
            ["std", self.std],
            ["median", self.median],
            ["mode", mode_val],
            ["ci_equal_tail", f"[{self.ci_equal_tail[0]:.4g}, {self.ci_equal_tail[1]:.4g}]"],
            ["ci_hpd", f"[{self.ci_hpd[0]:.4g}, {self.ci_hpd[1]:.4g}]"],
        ]
        return table(["Statistic", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


def beta_binomial(
    successes: int,
    n: int,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
    conf: float = 0.95,
) -> ConjugatePosterior:
    """Compute exact Beta-Binomial conjugate posterior ``Beta(prior_a + k, prior_b + n - k)``."""
    k = as_int_param(successes, "successes", min_val=0)
    n_val = as_int_param(n, "n", min_val=0)
    if k > n_val:
        raise ValueError(f"successes ({k}) cannot exceed n ({n_val}).")
    a0 = as_real_float(prior_a, "prior_a")
    b0 = as_real_float(prior_b, "prior_b")
    if a0 < 0.0 or b0 < 0.0:
        raise ValueError("prior_a and prior_b must be >= 0.")
    c = check_conf(conf)

    a_post = float(a0 + k)
    b_post = float(b0 + (n_val - k))
    if a_post <= 0.0 or b_post <= 0.0:
        raise ValueError("Posterior Beta parameters (prior_a + successes, prior_b + n - successes) must be > 0.")

    ab = a_post + b_post
    mean = a_post / ab
    std = math.sqrt((a_post * b_post) / (ab * ab * (ab + 1.0)))
    median = float(stats.beta.ppf(0.5, a_post, b_post))

    if a_post > 1.0 and b_post > 1.0:
        mode: float | None = (a_post - 1.0) / (ab - 2.0)
    elif a_post == 1.0 and b_post == 1.0:
        mode = None
    elif a_post <= 1.0 and b_post >= 1.0:
        mode = 0.0
    elif a_post >= 1.0 and b_post <= 1.0:
        mode = 1.0
    else:
        mode = None

    alpha = 1.0 - c
    ci_eq = (
        float(stats.beta.ppf(0.5 * alpha, a_post, b_post)),
        float(stats.beta.ppf(1.0 - 0.5 * alpha, a_post, b_post)),
    )
    ci_hpd = _beta_hpd(a_post, b_post, c)
    return ConjugatePosterior(
        family="beta",
        post_params=(a_post, b_post),
        mean=mean,
        std=std,
        median=median,
        mode=mode,
        ci_equal_tail=ci_eq,
        ci_hpd=ci_hpd,
    )


def gamma_poisson(
    events: int,
    exposure: float,
    prior_shape: float = 0.5,
    prior_rate: float = 0.0,
    conf: float = 0.95,
) -> ConjugatePosterior:
    """Compute exact Gamma-Poisson conjugate posterior ``Gamma(prior_shape + events, prior_rate + exposure)``."""
    k = as_int_param(events, "events", min_val=0)
    exp_val = as_real_float(exposure, "exposure")
    if exp_val < 0.0:
        raise ValueError(f"exposure must be >= 0, got {exp_val}.")
    s0 = as_real_float(prior_shape, "prior_shape")
    r0 = as_real_float(prior_rate, "prior_rate")
    if s0 < 0.0 or r0 < 0.0:
        raise ValueError("prior_shape and prior_rate must be >= 0.")
    c = check_conf(conf)

    shape_post = float(s0 + k)
    rate_post = float(r0 + exp_val)
    if shape_post <= 0.0:
        raise ValueError("Posterior shape (prior_shape + events) must be > 0.")
    if rate_post <= 0.0:
        raise ValueError("Posterior rate (prior_rate + exposure) must be > 0.")

    scale = 1.0 / rate_post
    mean = shape_post / rate_post
    std = math.sqrt(shape_post) / rate_post
    median = float(stats.gamma.ppf(0.5, a=shape_post, scale=scale))
    mode = (shape_post - 1.0) / rate_post if shape_post > 1.0 else 0.0

    alpha = 1.0 - c
    ci_eq = (
        float(stats.gamma.ppf(0.5 * alpha, a=shape_post, scale=scale)),
        float(stats.gamma.ppf(1.0 - 0.5 * alpha, a=shape_post, scale=scale)),
    )
    ci_hpd = _gamma_hpd(shape_post, rate_post, c)
    return ConjugatePosterior(
        family="gamma",
        post_params=(shape_post, rate_post),
        mean=mean,
        std=std,
        median=median,
        mode=mode,
        ci_equal_tail=ci_eq,
        ci_hpd=ci_hpd,
    )


@dataclass
class WeibayesPlanResult:
    """Zero-failure Weibayes reliability demonstration plan summary."""

    n_units: int
    target_life: float
    reliability_target: float
    conf: float
    beta: float
    eta_lower_bound: float
    required_test_time: float

    def summary(self) -> str:
        rows = [
            ["n_units", self.n_units],
            ["target_life", self.target_life],
            ["reliability_target", self.reliability_target],
            ["conf", self.conf],
            ["beta", self.beta],
            ["eta_lower_bound", self.eta_lower_bound],
            ["required_test_time", self.required_test_time],
        ]
        return table(["Parameter", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


def weibayes_zero_failure(
    n_units: int,
    target_life: float,
    beta: float,
    reliability_target: float = 0.90,
    conf: float = 0.95,
) -> WeibayesPlanResult:
    """Design a zero-failure Weibayes life test demonstrating ``R(target_life) >= reliability_target`` at ``conf``."""
    n = as_int_param(n_units, "n_units", min_val=1)
    t_target = as_positive_float(target_life, "target_life")
    b = as_positive_float(beta, "beta")
    r_target = as_real_float(reliability_target, "reliability_target")
    if not 0.0 < r_target < 1.0:
        raise ValueError("reliability_target must be strictly between 0 and 1.")
    c = check_conf(conf)

    neg_ln_r = -math.log(r_target)
    neg_ln_alpha = -math.log1p(-c)
    eta_lower_bound = t_target / (neg_ln_r ** (1.0 / b))
    required_test_time = t_target * ((neg_ln_alpha / (n * neg_ln_r)) ** (1.0 / b))
    return WeibayesPlanResult(
        n_units=n,
        target_life=t_target,
        reliability_target=r_target,
        conf=c,
        beta=b,
        eta_lower_bound=eta_lower_bound,
        required_test_time=required_test_time,
    )


@dataclass
class BayesianWeibullPosterior:
    """Deterministic 2D quadrature Weibull posterior over ``(beta, eta)``."""

    beta_grid: np.ndarray
    eta_grid: np.ndarray
    posterior_2d: np.ndarray
    beta_mean: float
    beta_ci: tuple[float, float]
    eta_median: float
    eta_ci: tuple[float, float]
    b10_median: float
    b10_ci: tuple[float, float]

    def summary(self) -> str:
        rows = [
            ["beta (mean)", self.beta_mean, self.beta_ci[0], self.beta_ci[1]],
            ["eta (median)", self.eta_median, self.eta_ci[0], self.eta_ci[1]],
            ["B10 (median)", self.b10_median, self.b10_ci[0], self.b10_ci[1]],
        ]
        return table(["Quantity", "Estimate", "CI Low", "CI High"], rows)

    def __str__(self) -> str:
        return self.summary()


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: list[float]) -> np.ndarray:
    """Compute smooth midpoint-interpolated quantiles from weighted samples."""
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    mask = w_sorted > 0.0
    v_sorted = v_sorted[mask]
    w_sorted = w_sorted[mask]
    w_sorted = w_sorted / np.sum(w_sorted)
    cdf_mid = np.cumsum(w_sorted) - 0.5 * w_sorted
    return np.interp(probs, cdf_mid, v_sorted)


def bayesian_weibull_grid(
    times,
    failed,
    beta_prior_mean: float = 2.5,
    beta_prior_sd: float = 0.5,
    log_eta_prior_mean: float | None = None,
    log_eta_prior_sd: float = 2.5,
    conf: float = 0.95,
    grid_size: int = 120,
) -> BayesianWeibullPosterior:
    """Deterministic 2D trapezoidal quadrature Weibull posterior over ``(beta, ln_eta)``."""
    t = as_1d(times, "times", min_n=1)
    if np.any(t <= 0.0):
        raise ValueError("times must contain strictly positive values.")
    d = as_bool_mask(failed, t.size, "failed")
    b_mean = as_positive_float(beta_prior_mean, "beta_prior_mean")
    b_sd = as_positive_float(beta_prior_sd, "beta_prior_sd")
    le_sd = as_positive_float(log_eta_prior_sd, "log_eta_prior_sd")
    c = check_conf(conf)
    g_size = as_int_param(grid_size, "grid_size", min_val=20)

    # Lognormal prior on beta: ln(beta) ~ N(mu_b, sigma_b^2) matching (b_mean, b_sd)
    sigma_b2 = math.log1p((b_sd / b_mean) ** 2)
    sigma_b = math.sqrt(sigma_b2)
    mu_b = math.log(b_mean) - 0.5 * sigma_b2

    # Scale-normalized log times to avoid overflow across extreme time units (1e-12 .. 1e12)
    t_scale = float(np.max(t))
    log_t_scale = math.log(t_scale)
    z_norm = np.log(t / t_scale)
    r = int(np.sum(d))
    sum_z_fail = float(np.sum(z_norm[d])) if r > 0 else 0.0

    if log_eta_prior_mean is None:
        mu_le_norm = (1.0 / b_mean) * (
            math.log(float(np.sum(np.exp(b_mean * z_norm)))) - math.log(max(r, 1))
        )
    else:
        mu_le_norm = as_real_float(log_eta_prior_mean, "log_eta_prior_mean") - log_t_scale

    # Log-posterior in shifted coordinates (u = ln(beta), w = ln(eta / t_scale))
    # Since du = d(beta)/beta, lognormal prior density p(beta) d(beta) equals Gaussian density N(u; mu_b, sigma_b^2) du.
    exp_cap = 650.0
    exp_cap_val = math.exp(exp_cap)

    def neg_log_post_scalar(uv: np.ndarray) -> float:
        u = float(uv[0])
        w = float(uv[1])
        if u < mu_b - 12.0 * sigma_b - 5.0 or u > mu_b + 12.0 * sigma_b + 5.0:
            return 1e100
        beta = math.exp(u)
        raw_expo = beta * (z_norm - w)
        safe_expo = np.clip(raw_expo, -700.0, exp_cap)
        # C^1 linear extrapolation above exp_cap prevents float64 overflow while preserving non-vanishing slope
        exp_terms = np.where(
            raw_expo > exp_cap,
            exp_cap_val * (1.0 + np.maximum(raw_expo - exp_cap, 0.0)),
            np.exp(safe_expo),
        )
        ll = r * u - r * beta * w + (beta - 1.0) * sum_z_fail - float(np.sum(exp_terms))
        lp = -0.5 * ((u - mu_b) / sigma_b) ** 2 - 0.5 * ((w - mu_le_norm) / le_sd) ** 2
        val = -(ll + lp)
        return val if np.isfinite(val) else 1e100

    # Data-driven Weibull moment seed + prior mean seed so MAP search converges even when prior is far from data
    if r >= 2:
        sd_zf = float(np.std(z_norm[d], ddof=1))
        beta_mom = float(np.clip((math.pi / math.sqrt(6.0)) / sd_zf, 0.2, 25.0)) if sd_zf > 1e-6 else b_mean
    else:
        beta_mom = b_mean
    u_mom = math.log(beta_mom)
    w_mom = (1.0 / beta_mom) * (float(special.logsumexp(beta_mom * z_norm)) - math.log(max(r, 1)))

    seeds = [
        np.array([u_mom, w_mom], dtype=float),
        np.array([mu_b, mu_le_norm], dtype=float),
    ]
    best_opt = None
    for x_seed in seeds:
        cand_opt = optimize.minimize(
            neg_log_post_scalar,
            x0=x_seed,
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 1500},
        )
        if best_opt is None or float(cand_opt.fun) < float(best_opt.fun):
            best_opt = cand_opt
    assert best_opt is not None
    u_map, w_map = float(best_opt.x[0]), float(best_opt.x[1])
    lp_max = -float(best_opt.fun)

    # Estimate local curvature around MAP to adaptively bracket tight AND wide tails
    hu = max(1e-4, 0.05 * sigma_b)
    hw = max(1e-4, 0.05 * le_sd)
    f0 = -lp_max
    d2u = (
        neg_log_post_scalar(np.array([u_map + hu, w_map]))
        - 2.0 * f0
        + neg_log_post_scalar(np.array([u_map - hu, w_map]))
    ) / (hu * hu)
    d2w = (
        neg_log_post_scalar(np.array([u_map, w_map + hw]))
        - 2.0 * f0
        + neg_log_post_scalar(np.array([u_map, w_map - hw]))
    ) / (hw * hw)
    sd_u = 1.0 / math.sqrt(max(d2u, 1.0 / sigma_b2))
    sd_w = 1.0 / math.sqrt(max(d2w, 1.0 / (le_sd * le_sd)))

    # Expand asymmetric grid bounds until profile log-posterior drops by >= 16 below peak
    u_lo = u_map - 5.5 * sd_u
    u_hi = u_map + 5.5 * sd_u
    w_lo = w_map - 5.5 * sd_w
    w_hi = w_map + 5.5 * sd_w

    u_hard_lo = mu_b - 6.0 * sigma_b
    u_hard_hi = mu_b + 6.0 * sigma_b
    w_hard_lo = min(w_map, mu_le_norm) - 6.0 * le_sd
    w_hard_hi = max(w_map, mu_le_norm) + 6.0 * le_sd

    while u_lo > u_hard_lo and -neg_log_post_scalar(np.array([u_lo, w_map])) > lp_max - 15.0:
        u_lo -= 1.5 * sd_u
    while u_hi < u_hard_hi and -neg_log_post_scalar(np.array([u_hi, w_map])) > lp_max - 15.0:
        u_hi += 1.5 * sd_u
    while w_lo > w_hard_lo and -neg_log_post_scalar(np.array([u_map, w_lo])) > lp_max - 15.0:
        w_lo -= 1.5 * max(sd_w, 0.25)
    while w_hi < w_hard_hi and -neg_log_post_scalar(np.array([u_map, w_hi])) > lp_max - 15.0:
        w_hi += 1.5 * max(sd_w, 0.25 * le_sd)

    u_grid = np.linspace(u_lo, u_hi, g_size)
    w_grid = np.linspace(w_lo, w_hi, g_size)
    beta_grid = np.exp(u_grid)
    log_eta_grid = w_grid + log_t_scale
    eta_grid = np.exp(log_eta_grid)

    # Vectorized 2D log-posterior evaluation on (g_size, g_size)
    # Shapes: beta_col (G, 1, 1), w_row (1, G, 1), z_vec (1, 1, N)
    b_col = beta_grid[:, None]
    u_col = u_grid[:, None]
    w_row = w_grid[None, :]

    expo_3d = b_col[:, :, None] * (z_norm[None, None, :] - w_row[:, :, None])
    # Clamp exponent above at 700 so exp(700) ~ 1e304 yields log_lik ~ -1e304 -> exact 0 weight without overflow
    sum_exp = np.sum(np.exp(np.clip(expo_3d, -700.0, 700.0)), axis=2)
    log_lik_2d = r * u_col - r * b_col * w_row + (b_col - 1.0) * sum_z_fail - sum_exp
    log_prior_2d = -0.5 * ((u_col - mu_b) / sigma_b) ** 2 - 0.5 * ((w_row - mu_le_norm) / le_sd) ** 2
    log_post_2d = log_lik_2d + log_prior_2d

    # 2D trapezoidal rule weights in (u, w)
    trap_1d = np.ones(g_size, dtype=float)
    trap_1d[0] = 0.5
    trap_1d[-1] = 0.5
    log_quad_w = np.log(trap_1d[:, None] * trap_1d[None, :])

    log_mass = log_post_2d + log_quad_w
    log_Z = float(special.logsumexp(log_mass))
    posterior_2d = np.exp(log_mass - log_Z)
    posterior_2d /= np.sum(posterior_2d)

    alpha = 1.0 - c
    q_probs = [0.5 * alpha, 0.5, 1.0 - 0.5 * alpha]

    p_beta = np.sum(posterior_2d, axis=1)
    beta_mean = float(np.sum(beta_grid * p_beta))
    beta_qs = _weighted_quantiles(beta_grid, p_beta, q_probs)
    beta_ci = (float(beta_qs[0]), float(beta_qs[2]))

    p_eta = np.sum(posterior_2d, axis=0)
    eta_qs = _weighted_quantiles(eta_grid, p_eta, q_probs)
    eta_median = float(eta_qs[1])
    eta_ci = (float(eta_qs[0]), float(eta_qs[2]))

    neg_ln_09 = -math.log(0.9)
    b10_factor = neg_ln_09 ** (1.0 / beta_grid[:, None])
    b10_2d = eta_grid[None, :] * b10_factor
    b10_qs = _weighted_quantiles(b10_2d.ravel(), posterior_2d.ravel(), q_probs)
    b10_median = float(b10_qs[1])
    b10_ci = (float(b10_qs[0]), float(b10_qs[2]))

    return BayesianWeibullPosterior(
        beta_grid=beta_grid,
        eta_grid=eta_grid,
        posterior_2d=posterior_2d,
        beta_mean=beta_mean,
        beta_ci=beta_ci,
        eta_median=eta_median,
        eta_ci=eta_ci,
        b10_median=b10_median,
        b10_ci=b10_ci,
    )
