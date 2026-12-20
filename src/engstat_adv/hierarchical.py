"""Hierarchical partial pooling, inter-laboratory consensus metrology, and GP discrepancy calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import linalg, optimize, stats

from ._common import (
    _reject_bool_complex,
    as_1d,
    as_positive_float,
    as_real_float,
    check_conf,
    table,
)

__all__ = [
    "ConsensusResult",
    "DiscrepancyFitResult",
    "HierarchicalPoolingResult",
    "calibrate_with_discrepancy",
    "consensus_metrology",
    "partial_pooling",
]


def _validate_group_ids(group_ids, n: int) -> np.ndarray:
    """Validate 1D group identifiers (integer, float, or string labels), rejecting bool, complex, and NaN."""
    raw = np.asarray(group_ids)
    _reject_bool_complex(raw, "group_ids")
    arr = raw.ravel()
    if arr.size != n:
        raise ValueError(f"group_ids length ({arr.size}) must match values length ({n}).")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all():
            raise ValueError("group_ids must not contain NaN or infinite values.")
    elif arr.dtype == object:
        for v in arr:
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                raise ValueError("group_ids must not contain None, NaN, or infinite values.")
    return arr


@dataclass
class HierarchicalPoolingResult:
    """One-way random-effects REML partial pooling and empirical-Bayes shrinkage summary."""

    grand_mean: float
    grand_mean_se: float
    grand_mean_ci: tuple[float, float]
    tau_between: float
    sigma_within: float
    group_ids: np.ndarray
    group_n: np.ndarray
    raw_means: np.ndarray
    raw_ses: np.ndarray
    shrunk_means: np.ndarray
    shrunk_ses: np.ndarray
    shrinkage_factors: np.ndarray
    shrunk_cis: np.ndarray

    def summary(self) -> str:
        hdr = (
            f"Hierarchical Partial Pooling (grand_mean={self.grand_mean:.4g} +- {self.grand_mean_se:.4g}, "
            f"tau_between={self.tau_between:.4g}, sigma_within={self.sigma_within:.4g})"
        )
        rows = [
            [
                self.group_ids[j],
                int(self.group_n[j]),
                float(self.raw_means[j]),
                float(self.shrunk_means[j]),
                float(self.shrunk_ses[j]),
                float(self.shrinkage_factors[j]),
                float(self.shrunk_cis[j, 0]),
                float(self.shrunk_cis[j, 1]),
            ]
            for j in range(self.group_ids.size)
        ]
        tbl = table(
            ["Group", "n_j", "Raw Mean", "Shrunk Mean", "Shrunk SE", "Shrinkage B_j", "CI Low", "CI High"],
            rows,
        )
        return f"{hdr}\n{tbl}"

    def __str__(self) -> str:
        return self.summary()


def partial_pooling(values, group_ids, conf: float = 0.95) -> HierarchicalPoolingResult:
    """Fit one-way random-effects partial pooling via exact joint profiled REML over ``u = tau^2 / sigma^2 >= 0``."""
    y = as_1d(values, "values", min_n=3)
    g = _validate_group_ids(group_ids, y.size)
    c = check_conf(conf)

    uniq_groups, inv_idx, counts = np.unique(g, return_inverse=True, return_counts=True)
    J = int(uniq_groups.size)
    if J < 2:
        raise ValueError(f"partial_pooling requires at least 2 distinct groups, got {J}.")
    df_within = int(y.size - J)
    if df_within < 1:
        raise ValueError("partial_pooling requires N > J (at least one group with >= 2 replicates).")

    group_n = counts.astype(int)
    n_float = counts.astype(float)
    df_tot = float(y.size - 1)

    # Shift-invariant two-pass centering and scale normalization
    y_shift = float(np.mean(y))
    y_c = y - y_shift
    y_corr = float(np.mean(y_c))
    y_shift += y_corr
    y_c = y_c - y_corr

    raw_means_c = np.bincount(inv_idx, weights=y_c) / n_float
    raw_means = raw_means_c + y_shift
    y_scale = float(np.max(np.abs(y_c)))

    if y_scale == 0.0:
        sigma2 = 0.0
        sigma_within = 0.0
        tau2 = 0.0
    else:
        z = y_c / y_scale
        z_means = raw_means_c / y_scale
        z_res = z - z_means[inv_idx]
        sw_z = float(np.dot(z_res, z_res))

        if sw_z == 0.0:
            sigma2 = 0.0
            sigma_within = 0.0
            tau2 = float(np.var(raw_means_c, ddof=1))
        else:
            # Exact joint profiled REML over u = tau^2 / sigma^2 >= 0:
            # sigma^2(u) = [S_W + Q(u)] / (N - 1)
            # -2 ell_REML(u) = (N - 1) ln[S_W + Q(u)] + sum_j ln(u + 1/n_j) + ln sum_j w_j(u)
            inv_n = 1.0 / n_float

            def reml_nll2(u: float) -> float:
                v = u + inv_n
                w_u = 1.0 / v
                sw = float(np.sum(w_u))
                mu_u = float(np.sum(w_u * z_means)) / sw
                q_z = float(np.sum(w_u * (z_means - mu_u) ** 2))
                return df_tot * math.log(sw_z + q_z) + float(np.sum(np.log(v))) + math.log(sw)

            def reml_score(u: float) -> float:
                v = u + inv_n
                w_u = 1.0 / v
                sw = float(np.sum(w_u))
                mu_u = float(np.sum(w_u * z_means)) / sw
                diff_z = z_means - mu_u
                q_z = float(np.sum(w_u * (diff_z**2)))
                sig2_u = (sw_z + q_z) / df_tot
                return sw - float(np.sum(w_u * w_u)) / sw - float(np.sum((w_u * diff_z) ** 2)) / sig2_u

            u_grid = np.concatenate([np.array([0.0]), np.logspace(-12, 8, 101)])
            f_grid = np.array([reml_nll2(float(ug)) for ug in u_grid], dtype=float)
            idx_min = int(np.argmin(f_grid))
            u_best = float(u_grid[idx_min])
            f_best = float(f_grid[idx_min])

            lo_idx = max(0, idx_min - 2)
            hi_idx = min(u_grid.size - 1, idx_min + 2)
            u_lo = float(u_grid[lo_idx])
            u_hi = float(u_grid[hi_idx])
            if u_hi > u_lo:
                opt = optimize.minimize_scalar(
                    reml_nll2,
                    bounds=(u_lo, u_hi),
                    method="bounded",
                    options={"xatol": 1e-14},
                )
                if float(opt.fun) < f_best:
                    u_best = float(opt.x)
                    f_best = float(opt.fun)

                s_lo = reml_score(u_lo)
                s_hi = reml_score(u_hi)
                if s_lo < 0.0 < s_hi:
                    u_root = float(optimize.brentq(reml_score, u_lo, u_hi, xtol=1e-15, rtol=1e-15))
                    f_root = reml_nll2(u_root)
                    if f_root <= f_best + 1e-10 * (1.0 + abs(f_best)):
                        u_best = u_root
                        f_best = f_root

            if f_grid[0] <= f_best:
                u_best = 0.0

            v_best = u_best + inv_n
            w_best = 1.0 / v_best
            sw_best = float(np.sum(w_best))
            mu_best = float(np.sum(w_best * z_means)) / sw_best
            q_best = float(np.sum(w_best * (z_means - mu_best) ** 2))
            sigma2_z = (sw_z + q_best) / df_tot
            sigma2 = (y_scale * y_scale) * sigma2_z
            sigma_within = y_scale * math.sqrt(sigma2_z)
            tau2 = max(0.0, u_best * sigma2)

    tau_between = math.sqrt(tau2)
    s2_group = sigma2 / n_float
    raw_ses = np.sqrt(s2_group)

    if tau2 + np.max(s2_group) == 0.0:
        w = n_float / float(np.sum(n_float))
        sum_w_prec = np.inf
        grand_mean_c = float(np.sum(w * raw_means_c))
        grand_mean_se = 0.0
        shrinkage_factors = np.ones(J, dtype=float)
        shrunk_means = np.full(J, grand_mean_c + y_shift, dtype=float)
        shrunk_ses = np.zeros(J, dtype=float)
    else:
        total_var = tau2 + s2_group
        w_prec = 1.0 / total_var
        sum_w_prec = float(np.sum(w_prec))
        grand_mean_c = float(np.sum(w_prec * raw_means_c)) / sum_w_prec
        grand_mean_se = 1.0 / math.sqrt(sum_w_prec)
        shrinkage_factors = s2_group / total_var
        shrunk_means_c = (1.0 - shrinkage_factors) * raw_means_c + shrinkage_factors * grand_mean_c
        shrunk_means = shrunk_means_c + y_shift
        post_var = (1.0 - shrinkage_factors) * s2_group + (shrinkage_factors ** 2) / sum_w_prec
        shrunk_ses = np.sqrt(np.maximum(post_var, 0.0))

    grand_mean = grand_mean_c + y_shift
    z_crit = float(stats.norm.ppf(0.5 + 0.5 * c))
    grand_mean_ci = (grand_mean - z_crit * grand_mean_se, grand_mean + z_crit * grand_mean_se)
    shrunk_cis = np.column_stack([shrunk_means - z_crit * shrunk_ses, shrunk_means + z_crit * shrunk_ses])

    return HierarchicalPoolingResult(
        grand_mean=grand_mean,
        grand_mean_se=grand_mean_se,
        grand_mean_ci=grand_mean_ci,
        tau_between=tau_between,
        sigma_within=sigma_within,
        group_ids=uniq_groups,
        group_n=group_n,
        raw_means=raw_means,
        raw_ses=raw_ses,
        shrunk_means=shrunk_means,
        shrunk_ses=shrunk_ses,
        shrinkage_factors=shrinkage_factors,
        shrunk_cis=shrunk_cis,
    )


@dataclass
class ConsensusResult:
    """Inter-laboratory consensus metrology summary with dark-uncertainty estimation."""

    consensus_mean: float
    consensus_se: float
    ci: tuple[float, float]
    tau_dark: float
    weights: np.ndarray
    chi2_q: float
    p_homogeneity: float
    method: str

    def summary(self) -> str:
        rows = [
            ["method", self.method],
            ["consensus_mean", self.consensus_mean],
            ["consensus_se", self.consensus_se],
            ["ci", f"[{self.ci[0]:.4g}, {self.ci[1]:.4g}]"],
            ["tau_dark", self.tau_dark],
            ["chi2_q", self.chi2_q],
            ["p_homogeneity", self.p_homogeneity],
        ]
        return table(["Statistic", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


def consensus_metrology(
    lab_means,
    lab_ses,
    method: str = "mandel_paule",
    conf: float = 0.95,
) -> ConsensusResult:
    """Compute inter-laboratory consensus value via Mandel-Paule or DerSimonian-Laird dark uncertainty."""
    y = as_1d(lab_means, "lab_means", min_n=2)
    s = as_1d(lab_ses, "lab_ses", min_n=2)
    if y.size != s.size:
        raise ValueError(f"lab_means length ({y.size}) must match lab_ses length ({s.size}).")
    if np.any(s <= 0.0):
        raise ValueError("lab_ses must all be strictly positive.")
    c = check_conf(conf)

    if not isinstance(method, str):
        raise TypeError("method must be a string ('mandel_paule' or 'dersimonian_laird').")
    m_name = method.strip().lower()
    if m_name not in {"mandel_paule", "dersimonian_laird"}:
        raise ValueError(f"Unknown method {method!r}. Expected 'mandel_paule' or 'dersimonian_laird'.")

    k = int(y.size)
    df = float(k - 1)

    # Shift- and scale-normalized coordinates for exact invariance on extreme units
    y_shift = float(np.median(y))
    s_scale = float(np.median(s))
    y_c = (y - y_shift) / s_scale
    s2_c = (s / s_scale) ** 2

    w0 = 1.0 / s2_c
    sum_w0 = float(np.sum(w0))
    mu0_c = float(np.sum(w0 * y_c)) / sum_w0
    chi2_q = float(np.sum(w0 * (y_c - mu0_c) ** 2))
    p_homogeneity = float(stats.chi2.sf(chi2_q, df=k - 1))

    if chi2_q <= df:
        u_tau2 = 0.0
    elif m_name == "dersimonian_laird":
        c_denom = sum_w0 - float(np.sum(w0 * w0)) / sum_w0
        u_tau2 = max(0.0, (chi2_q - df) / c_denom)
    else:
        def mp_eq(u: float) -> float:
            w_u = 1.0 / (s2_c + u)
            mu_u = float(np.sum(w_u * y_c)) / float(np.sum(w_u))
            return float(np.sum(w_u * (y_c - mu_u) ** 2)) - df

        u_hi = max(1.0, 2.0 * float(np.sum((y_c - np.mean(y_c)) ** 2)) / df)
        while mp_eq(u_hi) > 0.0:
            u_hi *= 2.0
        u_tau2 = float(optimize.brentq(mp_eq, 0.0, u_hi, xtol=1e-14 * max(1.0, u_hi), rtol=1e-14))

    w_raw = 1.0 / (s2_c + u_tau2)
    sum_w = float(np.sum(w_raw))
    weights = w_raw / sum_w
    mu_c = float(np.sum(weights * y_c))
    consensus_mean = y_shift + s_scale * mu_c
    tau_dark = s_scale * math.sqrt(u_tau2)

    # Truncated Hartung-Knapp-Sidik-Jonkman variance factor (equals 1.0 identically for Mandel-Paule when Q > k - 1)
    q_post = float(np.sum(w_raw * (y_c - mu_c) ** 2))
    hk_scale = max(1.0, q_post / df)
    consensus_se = s_scale * math.sqrt(hk_scale / sum_w)
    t_crit = float(stats.t.ppf(0.5 + 0.5 * c, df=k - 1))
    ci = (consensus_mean - t_crit * consensus_se, consensus_mean + t_crit * consensus_se)

    return ConsensusResult(
        consensus_mean=consensus_mean,
        consensus_se=consensus_se,
        ci=ci,
        tau_dark=tau_dark,
        weights=weights,
        chi2_q=chi2_q,
        p_homogeneity=p_homogeneity,
        method=m_name,
    )


@dataclass
class DiscrepancyFitResult:
    """Kennedy-O'Hagan Gaussian-process discrepancy calibration vs. white-noise nonlinear regression."""

    params_naive: np.ndarray
    se_naive: np.ndarray
    params_discrepancy: np.ndarray
    se_discrepancy: np.ndarray
    pred_mean_discrepancy: np.ndarray
    pred_sd_discrepancy: np.ndarray
    discrepancy_mean: np.ndarray

    def summary(self) -> str:
        rows = [
            [
                f"theta_{j}",
                float(self.params_naive[j]),
                float(self.se_naive[j]),
                float(self.params_discrepancy[j]),
                float(self.se_discrepancy[j]),
            ]
            for j in range(self.params_naive.size)
        ]
        return table(["Param", "Naive Est", "Naive SE", "Discrepancy Est", "Discrepancy SE"], rows)

    def __str__(self) -> str:
        return self.summary()


def _wrap_phys_model(phys_model_fn, x_arr: np.ndarray, th0: np.ndarray):
    """Support both ``phys_model_fn(x, params)`` and ``phys_model_fn(x, *params)`` calling conventions."""
    try:
        out = phys_model_fn(x_arr, th0)
        arr = np.asarray(out, dtype=float).ravel()
        if arr.size == x_arr.size:
            if not np.isfinite(arr).all():
                raise ValueError("phys_model_fn(x, p0) must return finite values.")
            return lambda th: np.asarray(phys_model_fn(x_arr, th), dtype=float).ravel()
    except TypeError:
        pass

    out = phys_model_fn(x_arr, *th0)
    arr = np.asarray(out, dtype=float).ravel()
    if arr.size != x_arr.size:
        raise ValueError(f"phys_model_fn output length ({arr.size}) must match x length ({x_arr.size}).")
    if not np.isfinite(arr).all():
        raise ValueError("phys_model_fn(x, *p0) must return finite values.")
    return lambda th: np.asarray(phys_model_fn(x_arr, *th), dtype=float).ravel()


def _jacobian_central(fn, th: np.ndarray) -> np.ndarray:
    """Compute central finite-difference Jacobian ``df / dtheta`` of shape ``(n, p)``."""
    f0 = fn(th)
    n = f0.size
    p = th.size
    J = np.empty((n, p), dtype=float)
    h = 1e-6 * np.maximum(1.0, np.abs(th))
    for j in range(p):
        hj = float(h[j])
        tp = th.copy()
        tm = th.copy()
        tp[j] += hj
        tm[j] -= hj
        J[:, j] = (fn(tp) - fn(tm)) / (2.0 * hj)
    return J


def _hessian_central(scalar_fn, th: np.ndarray) -> np.ndarray:
    """Compute symmetrized 2nd-order central finite-difference Hessian of a scalar objective."""
    p = th.size
    H = np.empty((p, p), dtype=float)
    f0 = float(scalar_fn(th))
    h = 1e-4 * np.maximum(1.0, np.abs(th))

    for j in range(p):
        hj = float(h[j])
        tp = th.copy()
        tm = th.copy()
        tp[j] += hj
        tm[j] -= hj
        H[j, j] = (float(scalar_fn(tp)) - 2.0 * f0 + float(scalar_fn(tm))) / (hj * hj)
        for k in range(j + 1, p):
            hk = float(h[k])
            tpp = th.copy()
            tpm = th.copy()
            tmp = th.copy()
            tmm = th.copy()
            tpp[j] += hj
            tpp[k] += hk
            tpm[j] += hj
            tpm[k] -= hk
            tmp[j] -= hj
            tmp[k] += hk
            tmm[j] -= hj
            tmm[k] -= hk
            val = (
                float(scalar_fn(tpp))
                - float(scalar_fn(tpm))
                - float(scalar_fn(tmp))
                + float(scalar_fn(tmm))
            ) / (4.0 * hj * hk)
            H[j, k] = val
            H[k, j] = val
    return 0.5 * (H + H.T)


def _invert_psd_equilibrated(H: np.ndarray, J_whitened: np.ndarray) -> np.ndarray:
    """Invert observed Fisher matrix via diagonal equilibration + SVD (falling back to whitened Gauss-Newton SVD)."""
    eigvals = np.linalg.eigvalsh(H)
    max_eig = float(np.max(eigvals))
    if max_eig > 0.0 and float(np.min(eigvals)) > 1e-8 * max_eig and np.all(np.diag(H) > 0.0):
        d_scale = np.sqrt(np.diag(H))
        H_eq = H / np.outer(d_scale, d_scale)
        _, s_vals, vt = np.linalg.svd(0.5 * (H_eq + H_eq.T))
        s_safe = np.maximum(s_vals, 1e-14 * float(s_vals[0]))
        cov_eq = (vt.T / s_safe) @ vt
        return cov_eq / np.outer(d_scale, d_scale)

    # Column-equilibrated SVD of whitened Jacobian J_w (never forming naive (J^T J)^-1)
    col_norms = np.linalg.norm(J_whitened, axis=0)
    col_norms = np.where(col_norms > 0.0, col_norms, 1.0)
    J_eq = J_whitened / col_norms[None, :]
    _, s_j, vt_j = np.linalg.svd(J_eq, full_matrices=False)
    s_j_safe = np.maximum(s_j, 1e-14 * max(1.0, float(s_j[0])))
    cov_eq = (vt_j.T / (s_j_safe ** 2)) @ vt_j
    return cov_eq / np.outer(col_norms, col_norms)


def calibrate_with_discrepancy(
    x,
    y_obs,
    phys_model_fn,
    p0,
    sigma_noise: float,
    disc_sd: float,
    disc_length_scale: float,
) -> DiscrepancyFitResult:
    """Compare white-noise MLE against Kennedy-O'Hagan marginal GP-discrepancy calibration."""
    x_arr = as_1d(x, "x", min_n=2)
    y_arr = as_1d(y_obs, "y_obs", min_n=2)
    if x_arr.size != y_arr.size:
        raise ValueError(f"x length ({x_arr.size}) must match y_obs length ({y_arr.size}).")
    if not callable(phys_model_fn):
        raise TypeError("phys_model_fn must be callable.")
    th0 = as_1d(p0, "p0", min_n=1)
    n = x_arr.size
    p = th0.size
    if n <= p:
        raise ValueError(f"Number of observations ({n}) must exceed number of parameters ({p}).")

    sig = as_positive_float(sigma_noise, "sigma_noise")
    d_sd = as_real_float(disc_sd, "disc_sd")
    if d_sd < 0.0:
        raise ValueError(f"disc_sd must be >= 0, got {d_sd}.")
    l_scale = as_positive_float(disc_length_scale, "disc_length_scale")

    model_eval = _wrap_phys_model(phys_model_fn, x_arr, th0)

    # 1. Naive white-noise MLE (Sigma_0 = sig^2 * I)
    def whitened_res_naive(th: np.ndarray) -> np.ndarray:
        return (y_arr - model_eval(th)) / sig

    ls_naive = optimize.least_squares(
        whitened_res_naive,
        th0,
        method="trf",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    params_naive = np.asarray(ls_naive.x, dtype=float)

    def nll_naive(th: np.ndarray) -> float:
        v = whitened_res_naive(th)
        return 0.5 * float(np.dot(v, v))

    J_naive = _jacobian_central(model_eval, params_naive)
    Jw_naive = J_naive / sig
    H_obs_naive = _hessian_central(nll_naive, params_naive)
    cov_naive = _invert_psd_equilibrated(H_obs_naive, Jw_naive)
    se_naive = np.sqrt(np.maximum(np.diag(cov_naive), 0.0))

    # 2. Kennedy-O'Hagan marginal GP-discrepancy MLE: Sigma = sig^2 * I + disc_sd^2 * K_SE
    diff_norm = (x_arr[:, None] - x_arr[None, :]) / l_scale
    K_disc = (d_sd * d_sd) * np.exp(-0.5 * (diff_norm * diff_norm))
    Sigma_gp = K_disc + (sig * sig) * np.eye(n, dtype=float)
    L_gp = linalg.cholesky(Sigma_gp, lower=True)

    def whitened_res_gp(th: np.ndarray) -> np.ndarray:
        return linalg.solve_triangular(L_gp, y_arr - model_eval(th), lower=True)

    ls_gp = optimize.least_squares(
        whitened_res_gp,
        th0,
        method="trf",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    # Also check starting from params_naive in case th0 had multiple basins
    ls_gp_alt = optimize.least_squares(
        whitened_res_gp,
        params_naive,
        method="trf",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    if ls_gp_alt.cost < ls_gp.cost:
        ls_gp = ls_gp_alt
    params_disc = np.asarray(ls_gp.x, dtype=float)

    log_det_half = float(np.sum(np.log(np.diag(L_gp))))
    const_nll = 0.5 * n * math.log(2.0 * math.pi) + log_det_half

    def nll_gp(th: np.ndarray) -> float:
        v = whitened_res_gp(th)
        return const_nll + 0.5 * float(np.dot(v, v))

    J_disc = _jacobian_central(model_eval, params_disc)
    Jw_disc = linalg.solve_triangular(L_gp, J_disc, lower=True)
    H_obs_disc = _hessian_central(nll_gp, params_disc)
    cov_disc = _invert_psd_equilibrated(H_obs_disc, Jw_disc)
    se_disc = np.sqrt(np.maximum(np.diag(cov_disc), 0.0))

    # 3. Conditional GP posterior for systematic discrepancy delta(x) and calibrated response f(x) + delta(x)
    f_hat = model_eval(params_disc)
    res_hat = y_arr - f_hat
    alpha_gp = linalg.cho_solve((L_gp, True), res_hat)
    discrepancy_mean = K_disc @ alpha_gp
    pred_mean_disc = f_hat + discrepancy_mean

    # Conditional GP variance K_disc - K_disc Sigma^-1 K_disc + parameter uncertainty propagation
    V_k = linalg.solve_triangular(L_gp, K_disc, lower=True)
    cov_delta_cond = K_disc - (V_k.T @ V_k)
    M_jac = (sig * sig) * linalg.cho_solve((L_gp, True), J_disc)
    cov_pred = cov_delta_cond + M_jac @ cov_disc @ M_jac.T
    pred_sd_disc = np.sqrt(np.maximum(np.diag(cov_pred), 0.0))

    return DiscrepancyFitResult(
        params_naive=params_naive,
        se_naive=se_naive,
        params_discrepancy=params_disc,
        se_discrepancy=se_disc,
        pred_mean_discrepancy=pred_mean_disc,
        pred_sd_discrepancy=pred_sd_disc,
        discrepancy_mean=discrepancy_mean,
    )
