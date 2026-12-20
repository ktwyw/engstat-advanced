"""Wald Sequential Probability Ratio Tests (SPRT), analytical OC/ASN curves, and group-sequential boundaries."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from ._common import (
    as_1d,
    as_int_param,
    as_positive_float,
    as_real_float,
    check_alpha,
    table,
)

__all__ = [
    "GroupSequentialBounds",
    "SPRTOCASNResult",
    "SPRTResult",
    "group_sequential_bounds",
    "sprt_binomial",
    "sprt_exponential_rate",
    "sprt_normal",
    "sprt_oc_asn",
]


@dataclass
class SPRTResult:
    """Wald Sequential Probability Ratio Test path and stopping summary."""

    llr_path: np.ndarray
    lower_bound: float
    upper_bound: float
    decision: str
    stop_index: int | None
    n_used: int
    alpha: float
    beta: float

    def summary(self) -> str:
        stop_str = "None" if self.stop_index is None else str(self.stop_index)
        final_llr = float(self.llr_path[self.stop_index]) if self.stop_index is not None else float(self.llr_path[-1])
        rows = [
            ["decision", self.decision],
            ["stop_index", stop_str],
            ["n_used", self.n_used],
            ["stopping_llr", final_llr],
            ["lower_bound", self.lower_bound],
            ["upper_bound", self.upper_bound],
            ["alpha", self.alpha],
            ["beta", self.beta],
        ]
        return table(["Statistic", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


def _evaluate_sprt_path(llr_path: np.ndarray, alpha: float, beta: float) -> SPRTResult:
    a = check_alpha(alpha, "alpha")
    b = check_alpha(beta, "beta")
    if a + b >= 1.0:
        raise ValueError(f"alpha + beta must be strictly < 1.0, got {a + b}.")

    lower_bound = math.log(b) - math.log1p(-a)
    upper_bound = math.log1p(-b) - math.log(a)

    crossed = np.flatnonzero((llr_path <= lower_bound) | (llr_path >= upper_bound))
    if crossed.size > 0:
        idx = int(crossed[0])
        decision = "accept_h0" if llr_path[idx] <= lower_bound else "accept_h1"
        return SPRTResult(
            llr_path=llr_path,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            decision=decision,
            stop_index=idx,
            n_used=idx + 1,
            alpha=a,
            beta=b,
        )
    return SPRTResult(
        llr_path=llr_path,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        decision="continue",
        stop_index=None,
        n_used=int(llr_path.size),
        alpha=a,
        beta=b,
    )


def sprt_binomial(
    observations,
    p0: float,
    p1: float,
    alpha: float = 0.05,
    beta: float = 0.10,
) -> SPRTResult:
    """Wald SPRT for Bernoulli defect/success stream testing ``H0: p = p0`` vs. ``H1: p = p1``."""
    obs = as_1d(observations, "observations", min_n=1)
    if not np.all((obs == 0.0) | (obs == 1.0)):
        raise ValueError("observations must contain only 0 or 1 values.")
    prob0 = as_real_float(p0, "p0")
    prob1 = as_real_float(p1, "p1")
    if not (0.0 < prob0 < 1.0 and 0.0 < prob1 < 1.0):
        raise ValueError("p0 and p1 must lie strictly between 0 and 1.")
    if prob0 == prob1:
        raise ValueError("p0 and p1 must be distinct.")

    z1 = math.log(prob1 / prob0)
    z0 = math.log1p(-prob1) - math.log1p(-prob0)
    step_llr = np.where(obs == 1.0, z1, z0)
    llr_path = np.cumsum(step_llr)
    return _evaluate_sprt_path(llr_path, alpha, beta)


def sprt_normal(
    observations,
    mu0: float,
    mu1: float,
    sigma: float,
    alpha: float = 0.05,
    beta: float = 0.10,
) -> SPRTResult:
    """Wald SPRT for Gaussian stream with known ``sigma`` testing ``H0: mu = mu0`` vs. ``H1: mu = mu1``."""
    obs = as_1d(observations, "observations", min_n=1)
    m0 = as_real_float(mu0, "mu0")
    m1 = as_real_float(mu1, "mu1")
    if m0 == m1:
        raise ValueError("mu0 and mu1 must be distinct.")
    sig = as_positive_float(sigma, "sigma")

    delta = (m1 - m0) / sig
    midpoint = m0 + 0.5 * (m1 - m0)
    step_llr = delta * ((obs - midpoint) / sig)
    llr_path = np.cumsum(step_llr)
    return _evaluate_sprt_path(llr_path, alpha, beta)


def sprt_exponential_rate(
    events,
    exposures,
    rate0: float,
    rate1: float,
    alpha: float = 0.05,
    beta: float = 0.10,
) -> SPRTResult:
    """Cumulative Poisson / exponential failure-rate SPRT ``LLR_k = E_k ln(rate1/rate0) - (rate1 - rate0) T_k``.

    Parameters ``events`` and ``exposures`` specify per-step event counts and positive exposure increments,
    whose cumulative sums form ``E_k = cumsum(events)`` and ``T_k = cumsum(exposures)``.
    """
    ev = as_1d(events, "events", min_n=1)
    ex = as_1d(exposures, "exposures", min_n=1)
    if ev.size != ex.size:
        raise ValueError(f"events length ({ev.size}) must match exposures length ({ex.size}).")
    if np.any(ev < 0.0) or not np.all(ev == np.floor(ev)):
        raise ValueError("events must contain non-negative integer counts.")
    if np.any(ex <= 0.0):
        raise ValueError("exposures must contain strictly positive exposure increments.")
    r0 = as_positive_float(rate0, "rate0")
    r1 = as_positive_float(rate1, "rate1")
    if r0 == r1:
        raise ValueError("rate0 and rate1 must be distinct.")

    cum_events = np.cumsum(ev)
    cum_exposure = np.cumsum(ex)
    llr_path = cum_events * math.log(r1 / r0) - (r1 - r0) * cum_exposure
    return _evaluate_sprt_path(llr_path, alpha, beta)


@dataclass
class SPRTOCASNResult:
    """Analytical Wald Operating Characteristic (OC), Average Sample Number (ASN), and matched fixed sample size."""

    param_grid: np.ndarray
    oc_accept_h0: np.ndarray
    asn: np.ndarray
    fixed_n: int | float

    def summary(self) -> str:
        fn_str = f"{self.fixed_n:.4g}" if isinstance(self.fixed_n, float) else str(self.fixed_n)
        hdr = f"SPRT Analytical OC & ASN (fixed_n={fn_str}, grid_points={self.param_grid.size})"
        idx_sample = np.unique(np.linspace(0, self.param_grid.size - 1, min(7, self.param_grid.size), dtype=int))
        rows = [
            [float(self.param_grid[i]), float(self.oc_accept_h0[i]), float(self.asn[i])]
            for i in idx_sample
        ]
        return f"{hdr}\n{table(['Parameter', 'OC P(Accept H0)', 'ASN E[N]'], rows)}"

    def __str__(self) -> str:
        return self.summary()


def _phi1(x: float) -> float:
    """Evaluate ``expm1(x) / x`` smoothly across ``x = 0``."""
    if abs(x) < 1e-4:
        return 1.0 + x * (0.5 + x * ((1.0 / 6.0) + x * ((1.0 / 24.0) + x / 120.0)))
    return math.expm1(x) / x


def _phi2(x: float) -> float:
    """Evaluate ``(expm1(x) - x) / x^2`` smoothly across ``x = 0``."""
    if abs(x) < 1e-3:
        return 0.5 + x * ((1.0 / 6.0) + x * ((1.0 / 24.0) + x * ((1.0 / 120.0) + x / 720.0)))
    return (math.expm1(x) - x) / (x * x)


def _wald_oc_from_h(h: float, a: float, b: float) -> float:
    """Overflow-safe Wald OC ``(exp(h*b) - 1) / (exp(h*b) - exp(h*a))`` with exact ``h -> 0`` limit."""
    scale_ab = max(abs(a), b)
    if abs(h) * scale_ab < 1e-4:
        pb = b * _phi1(h * b)
        pa = -a * _phi1(h * a)
        return float(np.clip(pb / (pb + pa), 0.0, 1.0))
    if h > 0.0:
        if h * b > 40.0:
            val = -math.expm1(-h * b) / (-math.expm1(h * (a - b)))
        else:
            eb = math.expm1(h * b)
            ea = math.expm1(h * a)
            val = eb / (eb - ea)
    else:
        if h * a > 40.0:
            val = math.exp(-h * a) * (-math.expm1(h * b)) / (-math.expm1(h * (b - a)))
        else:
            eb = math.expm1(h * b)
            ea = math.expm1(h * a)
            val = eb / (eb - ea)
    return float(np.clip(val, 0.0, 1.0))


def _wald_asn_from_h(
    h: float,
    oc: float,
    mu_z: float,
    var_z: float,
    skew3_z: float,
    a: float,
    b: float,
) -> float:
    """Cancellation-free Wald ASN ``(L*a + (1-L)*b) / E[Z]`` with exact smooth L'Hopital series near ``h = 0``."""
    scale_ab = max(abs(a), b)
    if abs(h) * scale_ab < 1e-3:
        # Exact ratio [L(h)*a + (1 - L(h))*b] / h = a*b*(b*phi2(hb) - a*phi2(ha)) / (b*phi1(hb) - a*phi1(ha))
        num_over_h = a * b * (b * _phi2(h * b) - a * _phi2(h * a)) / (b * _phi1(h * b) - a * _phi1(h * a))
        mu_over_h = -0.5 * var_z - (1.0 / 6.0) * h * skew3_z
        return float(num_over_h / mu_over_h)
    return float((oc * a + (1.0 - oc) * b) / mu_z)


def sprt_oc_asn(
    param_grid,
    theta0: float,
    theta1: float,
    alpha: float = 0.05,
    beta: float = 0.10,
    kind: str = "normal",
    sigma: float = 1.0,
) -> SPRTOCASNResult:
    """Compute Wald's analytical OC and ASN curves across ``param_grid`` plus matched ``fixed_n``."""
    grid = as_1d(param_grid, "param_grid", min_n=1)
    th0 = as_real_float(theta0, "theta0")
    th1 = as_real_float(theta1, "theta1")
    if th0 == th1:
        raise ValueError("theta0 and theta1 must be distinct.")
    a_err = check_alpha(alpha, "alpha")
    b_err = check_alpha(beta, "beta")
    if a_err + b_err >= 1.0:
        raise ValueError(f"alpha + beta must be strictly < 1.0, got {a_err + b_err}.")
    if not isinstance(kind, str):
        raise TypeError("kind must be a string ('normal', 'binomial', or 'exponential').")
    k_name = kind.strip().lower()

    a_low = math.log(b_err) - math.log1p(-a_err)
    b_high = math.log1p(-b_err) - math.log(a_err)
    z_alpha = float(stats.norm.ppf(1.0 - a_err))
    z_beta = float(stats.norm.ppf(1.0 - b_err))

    oc_arr = np.empty(grid.size, dtype=float)
    asn_arr = np.empty(grid.size, dtype=float)

    if k_name == "normal":
        sig = as_positive_float(sigma, "sigma")
        delta = (th1 - th0) / sig
        var_z = delta * delta
        fixed_n = int(math.ceil(((z_alpha + z_beta) / abs(delta)) ** 2))

        for i, th in enumerate(grid):
            t_val = float(th)
            # Exact closed-form tilt h(theta) for Gaussian LLR
            h = ((th0 - t_val) + (th1 - t_val)) / (th1 - th0)
            mu_z = -0.5 * var_z * h
            oc_i = _wald_oc_from_h(h, a_low, b_high)
            oc_arr[i] = oc_i
            asn_arr[i] = _wald_asn_from_h(h, oc_i, mu_z, var_z, 0.0, a_low, b_high)

    elif k_name == "binomial":
        if not (0.0 < th0 < 1.0 and 0.0 < th1 < 1.0):
            raise ValueError("For kind='binomial', theta0 and theta1 must lie strictly in (0, 1).")
        if np.any((grid < 0.0) | (grid > 1.0)):
            raise ValueError("For kind='binomial', param_grid values must lie in [0, 1].")

        z1 = math.log(th1 / th0)
        z0 = math.log1p(-th1) - math.log1p(-th0)
        dz = z1 - z0
        p_star = -z0 / dz
        fixed_n = int(
            math.ceil(
                (
                    (z_alpha * math.sqrt(th0 * (1.0 - th0)) + z_beta * math.sqrt(th1 * (1.0 - th1)))
                    / abs(th1 - th0)
                )
                ** 2
            )
        )

        for i, p_raw in enumerate(grid):
            p = float(p_raw)
            if p == 0.0:
                oc_arr[i] = 1.0 if z0 < 0.0 else 0.0
                asn_arr[i] = (a_low / z0) if z0 < 0.0 else (b_high / z0)
                continue
            if p == 1.0:
                oc_arr[i] = 1.0 if z1 < 0.0 else 0.0
                asn_arr[i] = (a_low / z1) if z1 < 0.0 else (b_high / z1)
                continue

            mu_z = (p - p_star) * dz
            var_z = p * (1.0 - p) * (dz * dz)
            skew3_z = p * (1.0 - p) * (1.0 - 2.0 * p) * (dz ** 3)

            if abs(p - p_star) < 1e-15:
                h = 0.0
            else:
                def mgf_slope(h_val: float) -> float:
                    # Exact (E[exp(h*Z)] - 1) / h with trivial root h=0 analytically removed;
                    # strictly increasing on (-inf, +inf) with mgf_slope(0) == mu_z.
                    hz1 = h_val * z1
                    hz0 = h_val * z0
                    if max(hz1, hz0) > 500.0:
                        return 1e200 if h_val > 0.0 else -1e200
                    return p * z1 * _phi1(hz1) + (1.0 - p) * z0 * _phi1(hz0)

                if mu_z > 0.0:
                    h_lo = -1.0
                    while mgf_slope(h_lo) >= 0.0:
                        h_lo *= 2.0
                    h = float(optimize.brentq(mgf_slope, h_lo, 0.0, xtol=1e-14, rtol=1e-14))
                else:
                    h_hi = 1.0
                    while mgf_slope(h_hi) <= 0.0:
                        h_hi *= 2.0
                    h = float(optimize.brentq(mgf_slope, 0.0, h_hi, xtol=1e-14, rtol=1e-14))

            oc_i = _wald_oc_from_h(h, a_low, b_high)
            oc_arr[i] = oc_i
            asn_arr[i] = _wald_asn_from_h(h, oc_i, mu_z, var_z, skew3_z, a_low, b_high)

    elif k_name in {"exponential", "poisson"}:
        if th0 <= 0.0 or th1 <= 0.0:
            raise ValueError(f"For kind={k_name!r}, theta0 and theta1 must be > 0.")
        if np.any(grid <= 0.0):
            raise ValueError(f"For kind={k_name!r}, param_grid must be > 0.")

        lr = math.log(th1 / th0)
        dr = th1 - th0
        r_star = dr / lr
        fixed_n: int | float = float(((z_alpha * math.sqrt(th0) + z_beta * math.sqrt(th1)) / abs(dr)) ** 2)

        for i, r_raw in enumerate(grid):
            lam = float(r_raw)
            mu_z = (lam - r_star) * lr
            var_z = lam * (lr * lr)
            skew3_z = lam * (lr ** 3)

            if abs(lam - r_star) < 1e-15 * r_star:
                h = 0.0
            else:
                def cgf_slope(h_val: float) -> float:
                    hlr = h_val * lr
                    if hlr > 500.0:
                        return 1e200 if lr > 0.0 else -1e200
                    return lam * lr * _phi1(hlr) - dr

                if mu_z > 0.0:
                    h_lo = -1.0
                    while cgf_slope(h_lo) >= 0.0:
                        h_lo *= 2.0
                    h = float(optimize.brentq(cgf_slope, h_lo, 0.0, xtol=1e-14, rtol=1e-14))
                else:
                    h_hi = 1.0
                    while cgf_slope(h_hi) <= 0.0:
                        h_hi *= 2.0
                    h = float(optimize.brentq(cgf_slope, 0.0, h_hi, xtol=1e-14, rtol=1e-14))

            oc_i = _wald_oc_from_h(h, a_low, b_high)
            oc_arr[i] = oc_i
            asn_arr[i] = _wald_asn_from_h(h, oc_i, mu_z, var_z, skew3_z, a_low, b_high)
    else:
        raise ValueError(f"Unknown kind {kind!r}. Expected 'normal', 'binomial', or 'exponential'.")

    return SPRTOCASNResult(
        param_grid=grid,
        oc_accept_h0=oc_arr,
        asn=asn_arr,
        fixed_n=fixed_n,
    )


@dataclass
class GroupSequentialBounds:
    """Two-sided group-sequential critical Z boundaries and exact sequential Type-I error spending."""

    looks: np.ndarray
    info_fractions: np.ndarray
    z_bounds: np.ndarray
    nominal_p_bounds: np.ndarray
    incremental_alpha: np.ndarray
    cumulative_alpha: float
    design: str

    def summary(self) -> str:
        hdr = f"Group Sequential Boundaries (design={self.design}, cumulative_alpha={self.cumulative_alpha:.6g})"
        cum_spend = np.cumsum(self.incremental_alpha)
        rows = [
            [
                int(self.looks[k]),
                float(self.info_fractions[k]),
                float(self.z_bounds[k]),
                float(self.nominal_p_bounds[k]),
                float(self.incremental_alpha[k]),
                float(cum_spend[k]),
            ]
            for k in range(self.looks.size)
        ]
        tbl = table(["Look", "Info Frac", "Z Bound", "Nominal p", "Incr Alpha", "Cum Alpha"], rows)
        return f"{hdr}\n{tbl}"

    def __str__(self) -> str:
        return self.summary()


def group_sequential_bounds(
    n_looks: int,
    alpha: float = 0.05,
    design: str = "obrien_fleming",
) -> GroupSequentialBounds:
    """Solve exact two-sided group-sequential boundaries ``|Z_k| >= c_k`` via 1D Gaussian quadrature convolution."""
    K = as_int_param(n_looks, "n_looks", min_val=1)
    a = check_alpha(alpha, "alpha")
    if not isinstance(design, str):
        raise TypeError("design must be a string ('obrien_fleming' or 'pocock').")
    d_name = design.strip().lower()
    if d_name not in {"obrien_fleming", "pocock"}:
        raise ValueError(f"Unknown design {design!r}. Expected 'obrien_fleming' or 'pocock'.")

    looks = np.arange(1, K + 1, dtype=int)
    info_fractions = looks.astype(float) / float(K)

    if K == 1:
        z1 = float(stats.norm.ppf(1.0 - 0.5 * a))
        return GroupSequentialBounds(
            looks=looks,
            info_fractions=info_fractions,
            z_bounds=np.array([z1], dtype=float),
            nominal_p_bounds=np.array([a], dtype=float),
            incremental_alpha=np.array([a], dtype=float),
            cumulative_alpha=a,
            design=d_name,
        )

    sqrt_t = np.sqrt(info_fractions)
    s_step = 1.0 / math.sqrt(float(K))
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

    # 128-point Gauss-Legendre quadrature over folded continuation domain [0, b_k] (256-point effective symmetry)
    u_leg, w_leg = np.polynomial.legendre.leggauss(128)
    u01 = 0.5 * (u_leg + 1.0)
    w01 = 0.5 * w_leg

    def evaluate_spending(c_const: float) -> tuple[np.ndarray, np.ndarray]:
        if d_name == "obrien_fleming":
            z_b = c_const / sqrt_t
            b_brown = np.full(K, c_const, dtype=float)
        else:
            z_b = np.full(K, c_const, dtype=float)
            b_brown = c_const * sqrt_t

        inc = np.empty(K, dtype=float)
        inc[0] = 2.0 * float(stats.norm.sf(z_b[0]))

        x_prev = b_brown[0] * u01
        w_prev = b_brown[0] * w01
        f_prev = (2.0 * inv_sqrt_2pi / s_step) * np.exp(-0.5 * ((x_prev / s_step) ** 2))

        for k in range(1, K):
            wf = w_prev * f_prev
            exit_prob = stats.norm.sf((b_brown[k] + x_prev) / s_step) + stats.norm.sf((b_brown[k] - x_prev) / s_step)
            inc[k] = float(np.dot(wf, exit_prob))

            if k < K - 1:
                x_curr = b_brown[k] * u01
                w_curr = b_brown[k] * w01
                d_minus = (x_curr[:, None] - x_prev[None, :]) / s_step
                d_plus = (x_curr[:, None] + x_prev[None, :]) / s_step
                kern = (inv_sqrt_2pi / s_step) * (
                    np.exp(-0.5 * (d_minus * d_minus)) + np.exp(-0.5 * (d_plus * d_plus))
                )
                f_prev = kern @ wf
                x_prev = x_curr
                w_prev = w_curr

        return inc, z_b

    z_single = float(stats.norm.ppf(1.0 - 0.5 * a))
    c_lo = max(1e-5, 0.5 * z_single)
    while float(np.sum(evaluate_spending(c_lo)[0])) <= a:
        c_lo *= 0.5

    c_hi = float(stats.norm.ppf(1.0 - a / (2.0 * float(K)))) * 1.25
    while float(np.sum(evaluate_spending(c_hi)[0])) >= a:
        c_hi *= 1.5

    c_star = float(
        optimize.brentq(
            lambda c_val: float(np.sum(evaluate_spending(c_val)[0])) - a,
            c_lo,
            c_hi,
            xtol=1e-14,
            rtol=1e-14,
        )
    )
    inc_alpha, z_bounds = evaluate_spending(c_star)
    nominal_p = 2.0 * stats.norm.sf(z_bounds)
    cum_alpha = float(np.sum(inc_alpha))

    return GroupSequentialBounds(
        looks=looks,
        info_fractions=info_fractions,
        z_bounds=z_bounds,
        nominal_p_bounds=np.asarray(nominal_p, dtype=float),
        incremental_alpha=inc_alpha,
        cumulative_alpha=cum_alpha,
        design=d_name,
    )
