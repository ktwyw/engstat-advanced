"""Markov chain Monte Carlo samplers (adaptive Metropolis, affine-invariant ensemble, HMC) and diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._common import (
    _reject_bool_complex,
    as_1d,
    as_int_param,
    as_positive_float,
    check_conf,
    table,
)

__all__ = [
    "MCMCResult",
    "ensemble_sampler",
    "ess_mcmc",
    "hmc",
    "metropolis",
    "split_rhat",
]


def _validate_chains(chains: np.ndarray) -> np.ndarray:
    """Validate a 3D MCMC chain array of shape ``(n_chains, n_draws, n_dim)``."""
    raw = np.asarray(chains)
    _reject_bool_complex(raw, "chains")
    arr = np.asarray(raw, dtype=float)
    if arr.ndim != 3:
        raise ValueError(f"chains must be a 3D array (n_chains, n_draws, n_dim), got {arr.ndim}D.")
    if not np.isfinite(arr).all():
        raise ValueError("chains must contain only finite numeric values.")
    n_chains, n_draws, n_dim = arr.shape
    if n_chains < 1 or n_draws < 4 or n_dim < 1:
        raise ValueError(f"chains must have shape >= (1, 4, 1), got {arr.shape}.")
    return arr


def split_rhat(chains: np.ndarray) -> np.ndarray:
    """Compute Vehtari et al. (2021) split-chain R-hat on ``(n_chains, n_draws, n_dim)``."""
    arr = _validate_chains(chains)
    _, n_draws, n_dim = arr.shape
    half = n_draws // 2
    split = np.concatenate([arr[:, :half, :], arr[:, half : 2 * half, :]], axis=0)

    chain_means = np.mean(split, axis=1)
    s2 = np.var(split, axis=1, ddof=1)
    W = np.mean(s2, axis=0)
    B = half * np.var(chain_means, axis=0, ddof=1)
    var_hat = ((half - 1.0) / half) * W + B / half

    rhat = np.empty(n_dim, dtype=float)
    for j in range(n_dim):
        if W[j] <= 0.0:
            rhat[j] = 1.0 if B[j] <= 0.0 else np.inf
        else:
            rhat[j] = math.sqrt(float(var_hat[j] / W[j]))
    return rhat


def ess_mcmc(chains: np.ndarray) -> np.ndarray:
    """Compute FFT-accelerated multi-chain effective sample size via Geyer's initial positive sequence."""
    arr = _validate_chains(chains)
    n_chains, n_draws, n_dim = arr.shape
    n_total = float(n_chains * n_draws)

    half = n_draws // 2
    split = np.concatenate([arr[:, :half, :], arr[:, half : 2 * half, :]], axis=0)
    _, N, _ = split.shape

    s2 = np.var(split, axis=1, ddof=1)
    W = np.mean(s2, axis=0)
    chain_means = np.mean(split, axis=1)
    B = N * np.var(chain_means, axis=0, ddof=1)
    var_plus = ((N - 1.0) / N) * W + B / N

    centered = split - chain_means[:, None, :]
    n_fft = 1 << int(math.ceil(math.log2(2 * N)))
    freq = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(freq * np.conj(freq), n=n_fft, axis=1)[:, :N, :] / float(N)
    mean_acov = np.mean(acov, axis=0)  # (N, n_dim)

    ess = np.empty(n_dim, dtype=float)
    max_pairs = N // 2
    for j in range(n_dim):
        if W[j] <= 0.0 or var_plus[j] <= 0.0:
            ess[j] = 1.0
            continue
        rho = 1.0 - (W[j] - mean_acov[:, j]) / var_plus[j]
        rho[0] = 1.0

        sum_p = 0.0
        for k in range(max_pairs):
            pk = float(rho[2 * k] + rho[2 * k + 1])
            if pk <= 0.0:
                break
            sum_p += pk

        tau = max(-1.0 + 2.0 * sum_p, 1.0 / n_total)
        ess[j] = n_total / tau
    return ess


@dataclass
class MCMCResult:
    """Multi-chain MCMC posterior sample container with R-hat and ESS diagnostics."""

    samples: np.ndarray
    chains: np.ndarray
    accept_rate: float
    rhat: np.ndarray
    ess: np.ndarray
    param_names: list[str]

    def ci(self, conf: float = 0.95) -> np.ndarray:
        """Return equal-tail posterior credible intervals of shape ``(n_dim, 2)``."""
        c = check_conf(conf)
        alpha = 1.0 - c
        qs = np.quantile(self.samples, [0.5 * alpha, 1.0 - 0.5 * alpha], axis=0)
        return np.asarray(qs.T, dtype=float)

    def summary(self, conf: float = 0.95) -> str:
        """Return a human-readable MCMC diagnostic summary table."""
        cis = self.ci(conf)
        means = np.mean(self.samples, axis=0)
        sds = np.std(self.samples, axis=0, ddof=1)
        rows = [
            [
                self.param_names[j],
                float(means[j]),
                float(sds[j]),
                float(cis[j, 0]),
                float(cis[j, 1]),
                float(self.rhat[j]),
                float(self.ess[j]),
            ]
            for j in range(len(self.param_names))
        ]
        n_chains, n_draws, _ = self.chains.shape
        hdr = f"MCMC Summary (chains={n_chains}, draws={n_draws}, accept_rate={self.accept_rate:.3f})"
        tbl = table(["Param", "Mean", "SD", "CI Low", "CI High", "R-hat", "ESS"], rows)
        return f"{hdr}\n{tbl}"

    def __str__(self) -> str:
        return self.summary()


def _eval_log_prob(log_prob_fn, theta: np.ndarray) -> float:
    val = float(log_prob_fn(theta))
    if np.isnan(val) or val == np.inf:
        return -np.inf
    return val


def _validate_param_names(param_names, n_dim: int) -> list[str]:
    if param_names is None:
        return [f"theta_{i}" for i in range(n_dim)]
    names = [str(name) for name in param_names]
    if len(names) != n_dim:
        raise ValueError(f"param_names length ({len(names)}) must match theta0 dimension ({n_dim}).")
    return names


def _init_dispersed_points(
    log_prob_fn,
    th0: np.ndarray,
    scale_vec: np.ndarray,
    n_points: int,
    rng: np.random.Generator,
    jitter_factor: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Initialize dispersed starting states around ``th0`` guaranteed to have finite log-density."""
    d = th0.size
    lp0 = _eval_log_prob(log_prob_fn, th0)
    if not np.isfinite(lp0):
        raise ValueError("log_prob_fn(theta0) must be finite.")

    pts = np.empty((n_points, d), dtype=float)
    lps = np.empty(n_points, dtype=float)
    for m in range(n_points):
        jf = jitter_factor
        placed = False
        for _ in range(30):
            cand = th0 + jf * scale_vec * rng.standard_normal(d)
            lp_cand = _eval_log_prob(log_prob_fn, cand)
            if np.isfinite(lp_cand):
                pts[m] = cand
                lps[m] = lp_cand
                placed = True
                break
            jf *= 0.5
        if not placed:
            pts[m] = th0.copy()
            lps[m] = lp0
    return pts, lps


def metropolis(
    log_prob_fn,
    theta0,
    n_samples: int = 2000,
    burn_in: int = 500,
    n_chains: int = 4,
    step_scale=None,
    param_names=None,
    seed: int = 42,
) -> MCMCResult:
    """Multi-chain adaptive Random-Walk Metropolis (adapting proposal covariance during ``burn_in`` only)."""
    if not callable(log_prob_fn):
        raise TypeError("log_prob_fn must be callable.")
    th0 = as_1d(theta0, "theta0", min_n=1)
    d = th0.size
    ns = as_int_param(n_samples, "n_samples", min_val=4)
    bi = as_int_param(burn_in, "burn_in", min_val=0)
    nc = as_int_param(n_chains, "n_chains", min_val=1)
    sd_seed = as_int_param(seed, "seed")
    names = _validate_param_names(param_names, d)

    if step_scale is None:
        scale_vec = np.sqrt(_estimate_initial_inv_mass(log_prob_fn, th0))
    elif np.ndim(step_scale) == 0:
        s_val = as_positive_float(step_scale, "step_scale")
        scale_vec = np.full(d, s_val, dtype=float)
    else:
        scale_vec = as_1d(step_scale, "step_scale", min_n=d)
        if scale_vec.size != d:
            raise ValueError(f"step_scale length ({scale_vec.size}) must match theta0 dimension ({d}).")
        if np.any(scale_vec <= 0.0):
            raise ValueError("step_scale entries must all be > 0.")

    rng = np.random.default_rng(sd_seed)
    init_pts, init_lps = _init_dispersed_points(log_prob_fn, th0, scale_vec, nc, rng, jitter_factor=0.1)

    chains = np.empty((nc, ns, d), dtype=float)
    total_accept = 0
    target_acc = 0.44 if d == 1 else 0.234
    opt_factor = 2.38 / math.sqrt(d)

    for m in range(nc):
        curr = init_pts[m].copy()
        lp_curr = float(init_lps[m])
        L_cov = np.diag(scale_vec)
        log_sf = math.log(opt_factor)
        cov_adapted = False

        if bi > 0:
            warm_buf = np.empty((bi, d), dtype=float)
            cov_start = max(80, 5 * d)
            warm_accepts = 0
            for t in range(bi):
                prop = curr + math.exp(log_sf) * (L_cov @ rng.standard_normal(d))
                lp_prop = _eval_log_prob(log_prob_fn, prop)
                if np.isfinite(lp_prop):
                    log_alpha = min(0.0, lp_prop - lp_curr)
                    acc_prob = math.exp(log_alpha)
                    if math.log(rng.uniform()) < log_alpha:
                        curr = prop
                        lp_curr = lp_prop
                        warm_accepts += 1
                else:
                    acc_prob = 0.0

                warm_buf[t] = curr
                gamma_t = (t + 10.0) ** (-0.6)
                log_sf = float(np.clip(log_sf + gamma_t * (acc_prob - target_acc), -15.0, 15.0))

                if warm_accepts >= max(15, 3 * d) and (t + 1) >= cov_start and ((t + 1) % 25 == 0 or t == bi - 1):
                    window = warm_buf[max(0, (t + 1) // 5) : t + 1]
                    if d == 1:
                        var_1d = float(np.var(window[:, 0], ddof=1))
                        c_mat = np.array([[var_1d + 1e-4 * (scale_vec[0] ** 2)]], dtype=float)
                    else:
                        c_mat = np.cov(window, rowvar=False) + 1e-4 * np.diag(scale_vec ** 2)
                    try:
                        L_cov = np.linalg.cholesky(0.5 * (c_mat + c_mat.T))
                        if not cov_adapted:
                            log_sf = math.log(opt_factor)
                            cov_adapted = True
                    except np.linalg.LinAlgError:
                        pass

        # Freeze proposal covariance strictly after burn-in for exact Markov ergodicity
        prop_chol = math.exp(log_sf) * L_cov
        z_draws = rng.standard_normal((ns, d))
        u_draws = np.log(rng.uniform(size=ns))
        for t in range(ns):
            prop = curr + prop_chol @ z_draws[t]
            lp_prop = _eval_log_prob(log_prob_fn, prop)
            if np.isfinite(lp_prop) and u_draws[t] < (lp_prop - lp_curr):
                curr = prop
                lp_curr = lp_prop
                total_accept += 1
            chains[m, t] = curr

    accept_rate = float(total_accept) / float(nc * ns)
    samples = chains.reshape(-1, d)
    return MCMCResult(
        samples=samples,
        chains=chains,
        accept_rate=accept_rate,
        rhat=split_rhat(chains),
        ess=ess_mcmc(chains),
        param_names=names,
    )


def ensemble_sampler(
    log_prob_fn,
    theta0,
    n_walkers: int = 24,
    n_steps: int = 1200,
    burn_in: int = 400,
    a_stretch: float = 2.0,
    param_names=None,
    seed: int = 42,
) -> MCMCResult:
    """Goodman & Weare (2010) affine-invariant two-subensemble stretch-move MCMC sampler."""
    if not callable(log_prob_fn):
        raise TypeError("log_prob_fn must be callable.")
    th0 = as_1d(theta0, "theta0", min_n=1)
    d = th0.size
    min_walkers = max(4, 2 * d)
    nw = as_int_param(n_walkers, "n_walkers", min_val=min_walkers)
    if nw % 2 != 0:
        raise ValueError(f"n_walkers must be an even integer >= {min_walkers}, got {nw}.")
    ns = as_int_param(n_steps, "n_steps", min_val=4)
    bi = as_int_param(burn_in, "burn_in", min_val=0)
    a = as_positive_float(a_stretch, "a_stretch")
    if a <= 1.0:
        raise ValueError(f"a_stretch must be > 1.0, got {a}.")
    sd_seed = as_int_param(seed, "seed")
    names = _validate_param_names(param_names, d)

    rng = np.random.default_rng(sd_seed)
    scale_vec = 0.25 * np.sqrt(_estimate_initial_inv_mass(log_prob_fn, th0))
    walkers, lps = _init_dispersed_points(log_prob_fn, th0, scale_vec, nw, rng, jitter_factor=1.0)

    half = nw // 2
    idx_first = np.arange(0, half)
    idx_second = np.arange(half, nw)

    chains = np.empty((nw, ns, d), dtype=float)
    total_accept = 0
    total_iters = bi + ns

    for step in range(total_iters):
        for active, comp in ((idx_first, idx_second), (idx_second, idx_first)):
            u = rng.uniform(size=half)
            z = (((a - 1.0) * u + 1.0) ** 2) / a
            comp_choice = comp[rng.integers(0, half, size=half)]
            props = walkers[comp_choice] + z[:, None] * (walkers[active] - walkers[comp_choice])

            lp_props = np.array([_eval_log_prob(log_prob_fn, props[k]) for k in range(half)], dtype=float)
            log_acc = (d - 1.0) * np.log(z) + (lp_props - lps[active])
            accept_mask = np.isfinite(lp_props) & (np.log(rng.uniform(size=half)) < log_acc)

            walkers[active[accept_mask]] = props[accept_mask]
            lps[active[accept_mask]] = lp_props[accept_mask]
            if step >= bi:
                total_accept += int(np.sum(accept_mask))

        if step >= bi:
            chains[:, step - bi, :] = walkers

    accept_rate = float(total_accept) / float(nw * ns)
    samples = chains.reshape(-1, d)
    return MCMCResult(
        samples=samples,
        chains=chains,
        accept_rate=accept_rate,
        rhat=split_rhat(chains),
        ess=ess_mcmc(chains),
        param_names=names,
    )


def _finite_diff_grad(log_prob_fn, q: np.ndarray) -> np.ndarray:
    """Scale-adaptive central finite-difference gradient of ``log_prob_fn`` at ``q``."""
    d = q.size
    grad = np.empty(d, dtype=float)
    abs_q = np.abs(q)
    h_vec = 1e-6 * np.where(abs_q > 1e-4, abs_q, 1.0)
    lp_center: float | None = None

    for i in range(d):
        hi = float(h_vec[i])
        q_plus = q.copy()
        q_minus = q.copy()
        q_plus[i] += hi
        q_minus[i] -= hi
        lp_plus = _eval_log_prob(log_prob_fn, q_plus)
        lp_minus = _eval_log_prob(log_prob_fn, q_minus)
        if np.isfinite(lp_plus) and np.isfinite(lp_minus):
            grad[i] = (lp_plus - lp_minus) / (2.0 * hi)
        else:
            if lp_center is None:
                lp_center = _eval_log_prob(log_prob_fn, q)
            if not np.isfinite(lp_center):
                return np.full(d, np.nan, dtype=float)
            if np.isfinite(lp_plus):
                grad[i] = (lp_plus - lp_center) / hi
            elif np.isfinite(lp_minus):
                grad[i] = (lp_center - lp_minus) / hi
            else:
                return np.full(d, np.nan, dtype=float)
    return grad


def _estimate_initial_inv_mass(log_prob_fn, th0: np.ndarray) -> np.ndarray:
    """Estimate initial diagonal inverse mass (coordinate variance scale) from local curvature at ``th0``."""
    d = th0.size
    lp0 = _eval_log_prob(log_prob_fn, th0)
    inv_m = np.ones(d, dtype=float)
    for i in range(d):
        base = abs(float(th0[i]))
        hi = 1e-4 * (base if base > 0.0 else 1.0)
        for _ in range(8):
            qp = th0.copy()
            qm = th0.copy()
            qp[i] += hi
            qm[i] -= hi
            lpp = _eval_log_prob(log_prob_fn, qp)
            lpm = _eval_log_prob(log_prob_fn, qm)
            if not (np.isfinite(lpp) and np.isfinite(lpm)):
                break
            diff2 = -(lpp - 2.0 * lp0 + lpm)
            if abs(diff2) >= 1e-7:
                if diff2 > 0.0:
                    curv = diff2 / (hi * hi)
                    inv_m[i] = float(np.clip(1.0 / curv, 1e-18, 1e18))
                elif base > 0.0:
                    inv_m[i] = (0.1 * base) ** 2
                break
            hi *= 4.0
    return inv_m


def _leapfrog_step(
    q_curr: np.ndarray,
    lp_curr: float,
    grad_curr: np.ndarray,
    grad_fn,
    log_prob_fn,
    eps: float,
    n_leapfrog: int,
    inv_m: np.ndarray,
    sqrt_m: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, np.ndarray, bool, float]:
    """Execute one symplectic leapfrog HMC trajectory with diagonal metric ``M = diag(1 / inv_m)``."""
    z0 = rng.standard_normal(q_curr.size)
    p = sqrt_m * z0
    kin_init = 0.5 * float(np.dot(z0, z0))

    q = q_curr.copy()
    p = p + 0.5 * eps * grad_curr
    g = grad_curr

    for step in range(n_leapfrog):
        q = q + eps * (inv_m * p)
        g = np.asarray(grad_fn(q), dtype=float)
        if not np.isfinite(g).all():
            return q_curr, lp_curr, grad_curr, False, 0.0
        if step < n_leapfrog - 1:
            p = p + eps * g
        else:
            p = p + 0.5 * eps * g

    lp_new = _eval_log_prob(log_prob_fn, q)
    if not np.isfinite(lp_new):
        return q_curr, lp_curr, grad_curr, False, 0.0

    kin_final = 0.5 * float(np.sum(inv_m * (p * p)))
    log_acc = (lp_new - kin_final) - (lp_curr - kin_init)
    if np.isnan(log_acc):
        return q_curr, lp_curr, grad_curr, False, 0.0

    acc_prob = 1.0 if log_acc >= 0.0 else math.exp(max(log_acc, -700.0))
    if math.log(rng.uniform()) < log_acc:
        return q, lp_new, g, True, acc_prob
    return q_curr, lp_curr, grad_curr, False, acc_prob


def hmc(
    log_prob_fn,
    theta0,
    grad_log_prob_fn=None,
    n_samples: int = 1000,
    burn_in: int = 300,
    n_chains: int = 4,
    step_size: float = 0.04,
    n_leapfrog: int = 15,
    param_names=None,
    seed: int = 42,
) -> MCMCResult:
    """Symplectic leapfrog Hamiltonian Monte Carlo (using central finite-difference gradient if needed)."""
    if not callable(log_prob_fn):
        raise TypeError("log_prob_fn must be callable.")
    if grad_log_prob_fn is not None and not callable(grad_log_prob_fn):
        raise TypeError("grad_log_prob_fn must be callable or None.")

    th0 = as_1d(theta0, "theta0", min_n=1)
    d = th0.size
    ns = as_int_param(n_samples, "n_samples", min_val=4)
    bi = as_int_param(burn_in, "burn_in", min_val=0)
    nc = as_int_param(n_chains, "n_chains", min_val=1)
    eps0 = as_positive_float(step_size, "step_size")
    n_lf = as_int_param(n_leapfrog, "n_leapfrog", min_val=1)
    sd_seed = as_int_param(seed, "seed")
    names = _validate_param_names(param_names, d)

    grad_fn = grad_log_prob_fn if grad_log_prob_fn is not None else (lambda q: _finite_diff_grad(log_prob_fn, q))

    base_inv_m = _estimate_initial_inv_mass(log_prob_fn, th0)

    rng = np.random.default_rng(sd_seed)
    init_scale = np.sqrt(base_inv_m)
    init_pts, init_lps = _init_dispersed_points(log_prob_fn, th0, init_scale, nc, rng, jitter_factor=0.05)

    chains = np.empty((nc, ns, d), dtype=float)
    total_accept = 0

    for m in range(nc):
        q = init_pts[m].copy()
        lp = float(init_lps[m])
        g = np.asarray(grad_fn(q), dtype=float)
        if not np.isfinite(g).all():
            raise ValueError("Gradient at initial HMC state is not finite.")

        inv_m = base_inv_m.copy()
        sqrt_m = 1.0 / np.sqrt(inv_m)
        eps = eps0

        if bi >= 50:
            # Dual averaging step-size & diagonal mass warmup, strictly frozen at t == bi
            max_norm_eps = max(eps0, 1.75 / float(max(n_lf, 1)))
            log_eps_cap = math.log(max_norm_eps)
            eps_init = min(eps0, max_norm_eps)
            mu_da = math.log(min(10.0 * eps_init, max_norm_eps))
            log_eps_bar = math.log(eps_init)
            eps = eps_init
            h_bar = 0.0
            gamma_da = 0.05
            t0_da = 10.0
            kappa_da = 0.75
            target_delta = 0.75
            warm_buf = np.empty((bi, d), dtype=float)
            mid_adapt = bi // 2
            m_step = 0

            for t in range(bi):
                m_step += 1
                eps_try = eps * float(rng.uniform(0.85, 1.15))
                q, lp, g, _, acc_prob = _leapfrog_step(
                    q, lp, g, grad_fn, log_prob_fn, eps_try, n_lf, inv_m, sqrt_m, rng
                )
                warm_buf[t] = q

                eta_m = 1.0 / (m_step + t0_da)
                h_bar = (1.0 - eta_m) * h_bar + eta_m * (target_delta - acc_prob)
                log_eps = float(np.clip(mu_da - (math.sqrt(m_step) / gamma_da) * h_bar, -18.0, log_eps_cap))
                eps = math.exp(log_eps)
                eta_bar = m_step ** (-kappa_da)
                log_eps_bar = eta_bar * log_eps + (1.0 - eta_bar) * log_eps_bar

                if bi >= 100 and (t + 1) == mid_adapt:
                    win = warm_buf[bi // 6 : mid_adapt]
                    var_emp = np.var(win, axis=0, ddof=1)
                    if np.all(var_emp > 1e-14):
                        inv_m = np.clip(var_emp, 1e-12, 1e12)
                        sqrt_m = 1.0 / np.sqrt(inv_m)
                        eps_restart = min(math.exp(log_eps_bar), max_norm_eps)
                        log_eps_bar = math.log(eps_restart)
                        mu_da = math.log(min(5.0 * eps_restart, max_norm_eps))
                        h_bar = 0.0
                        m_step = 0

            eps = min(math.exp(log_eps_bar), max_norm_eps)
        elif bi > 0:
            for _ in range(bi):
                q, lp, g, _, _ = _leapfrog_step(
                    q, lp, g, grad_fn, log_prob_fn, eps, n_lf, inv_m, sqrt_m, rng
                )

        # Strictly fixed (eps, inv_m) reversible leapfrog transitions (Neal 2011 +-15% IID step jitter)
        for t in range(ns):
            eps_traj = eps * float(rng.uniform(0.85, 1.15))
            q, lp, g, accepted, _ = _leapfrog_step(
                q, lp, g, grad_fn, log_prob_fn, eps_traj, n_lf, inv_m, sqrt_m, rng
            )
            if accepted:
                total_accept += 1
            chains[m, t] = q

    accept_rate = float(total_accept) / float(nc * ns)
    samples = chains.reshape(-1, d)
    return MCMCResult(
        samples=samples,
        chains=chains,
        accept_rate=accept_rate,
        rhat=split_rhat(chains),
        ess=ess_mcmc(chains),
        param_names=names,
    )
