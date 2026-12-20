"""Rigorous numerical and statistical verification suite for Pillar IV (bayes, mcmc, hierarchical, sequential)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from engstat_adv import bayes, datasets, hierarchical, mcmc, sequential

SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "engstat_adv"


# ---------------------------------------------------------------------------
# 0. Dependency hygiene
# ---------------------------------------------------------------------------


def test_zero_forbidden_runtime_imports():
    """Verify none of the Pillar IV modules import matplotlib, pandas, or statsmodels."""
    forbidden = {"matplotlib", "pandas", "statsmodels"}
    for mod_name in ("bayes.py", "mcmc.py", "hierarchical.py", "sequential.py"):
        tree = ast.parse((SRC_DIR / mod_name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden, f"{mod_name} imports {root}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"{mod_name} imports from {root}"


# ---------------------------------------------------------------------------
# 1. bayes.py tests
# ---------------------------------------------------------------------------


def test_beta_binomial_exact_moments_and_hpd_interior():
    """Verify Beta-Binomial conjugate moments, credible mass, equal-density HPD, and HPD < equal-tail width."""
    res = bayes.beta_binomial(successes=2, n=25, prior_a=1.0, prior_b=1.0, conf=0.95)
    assert res.family == "beta"
    assert res.post_params == (3.0, 24.0)
    assert math.isclose(res.mean, 3.0 / 27.0, rel_tol=1e-13)
    assert math.isclose(res.std, math.sqrt(3.0 * 24.0 / (27.0**2 * 28.0)), rel_tol=1e-13)
    assert res.mode is not None and math.isclose(res.mode, 2.0 / 25.0, rel_tol=1e-13)

    eq_mass = res.cdf(res.ci_equal_tail[1]) - res.cdf(res.ci_equal_tail[0])
    hpd_mass = res.cdf(res.ci_hpd[1]) - res.cdf(res.ci_hpd[0])
    assert math.isclose(eq_mass, 0.95, abs_tol=1e-12)
    assert math.isclose(hpd_mass, 0.95, abs_tol=1e-12)

    eq_width = res.ci_equal_tail[1] - res.ci_equal_tail[0]
    hpd_width = res.ci_hpd[1] - res.ci_hpd[0]
    assert hpd_width < eq_width
    assert math.isclose(res.pdf(res.ci_hpd[0]), res.pdf(res.ci_hpd[1]), rel_tol=1e-7)

    grid = np.array([0.05, 0.10, 0.20])
    assert np.allclose(res.pdf(grid), stats.beta.pdf(grid, 3.0, 24.0))
    assert np.allclose(res.cdf(grid), stats.beta.cdf(grid, 3.0, 24.0))
    assert "beta" in str(res)


def test_beta_binomial_boundary_and_symmetric_modes():
    """Verify boundary HPD handling when a_post <= 1 or b_post <= 1, plus symmetric modes."""
    zero_succ = bayes.beta_binomial(0, 20, prior_a=1.0, prior_b=1.0, conf=0.95)
    assert zero_succ.mode == 0.0
    assert zero_succ.ci_hpd[0] == 0.0
    assert math.isclose(zero_succ.cdf(zero_succ.ci_hpd[1]), 0.95, abs_tol=1e-12)
    assert (zero_succ.ci_hpd[1] - zero_succ.ci_hpd[0]) < (
        zero_succ.ci_equal_tail[1] - zero_succ.ci_equal_tail[0]
    )

    all_succ = bayes.beta_binomial(20, 20, prior_a=1.0, prior_b=1.0, conf=0.95)
    assert all_succ.mode == 1.0
    assert all_succ.ci_hpd[1] == 1.0
    assert math.isclose(1.0 - all_succ.cdf(all_succ.ci_hpd[0]), 0.95, abs_tol=1e-12)

    sym = bayes.beta_binomial(10, 20, prior_a=2.0, prior_b=2.0, conf=0.95)
    assert math.isclose(sym.mean, 0.5, abs_tol=1e-14)
    assert np.allclose(sym.ci_hpd, sym.ci_equal_tail, rtol=1e-12)

    unif = bayes.beta_binomial(0, 0, prior_a=1.0, prior_b=1.0, conf=0.90)
    assert unif.mode is None
    assert np.allclose(unif.ci_hpd, (0.05, 0.95))

    jeff_prior = bayes.beta_binomial(0, 0, prior_a=0.5, prior_b=0.5, conf=0.90)
    assert jeff_prior.mode is None
    assert math.isclose(
        jeff_prior.cdf(jeff_prior.ci_hpd[1]) - jeff_prior.cdf(jeff_prior.ci_hpd[0]),
        0.90,
        abs_tol=1e-12,
    )

    # Asymmetric (a < 1, b == 1) and (a == 1, b < 1) boundary modes and exact closed-form HPD bounds
    b_half_one = bayes.beta_binomial(0, 0, prior_a=0.5, prior_b=1.0, conf=0.95)
    assert b_half_one.mode == 0.0
    assert b_half_one.ci_hpd[0] == 0.0
    assert math.isclose(b_half_one.ci_hpd[1], 0.95**2, rel_tol=1e-13)

    b_one_half = bayes.beta_binomial(0, 0, prior_a=1.0, prior_b=0.5, conf=0.95)
    assert b_one_half.mode == 1.0
    assert b_one_half.ci_hpd[1] == 1.0
    assert math.isclose(b_one_half.ci_hpd[0], 1.0 - 0.95**2, rel_tol=1e-13)


def test_gamma_poisson_hpd_and_boundary_mode():
    """Verify Gamma-Poisson moments, HPD <= equal-tail width, and boundary shape <= 1."""
    res = bayes.gamma_poisson(events=3, exposure=100.0, prior_shape=0.5, prior_rate=0.0, conf=0.95)
    assert res.family == "gamma"
    assert res.post_params == (3.5, 100.0)
    assert math.isclose(res.mean, 0.035, rel_tol=1e-13)
    assert math.isclose(res.std, math.sqrt(3.5) / 100.0, rel_tol=1e-13)
    assert res.mode is not None and math.isclose(res.mode, 2.5 / 100.0, rel_tol=1e-13)

    hpd_w = res.ci_hpd[1] - res.ci_hpd[0]
    eq_w = res.ci_equal_tail[1] - res.ci_equal_tail[0]
    assert hpd_w < eq_w
    assert math.isclose(res.cdf(res.ci_hpd[1]) - res.cdf(res.ci_hpd[0]), 0.95, abs_tol=1e-12)
    assert math.isclose(res.pdf(res.ci_hpd[0]), res.pdf(res.ci_hpd[1]), rel_tol=1e-7)

    res0 = bayes.gamma_poisson(events=0, exposure=50.0, prior_shape=0.5, prior_rate=0.0, conf=0.95)
    assert res0.mode == 0.0
    assert res0.ci_hpd[0] == 0.0
    assert (res0.ci_hpd[1] - res0.ci_hpd[0]) < (res0.ci_equal_tail[1] - res0.ci_equal_tail[0])


def test_gamma_poisson_extreme_scale_equivariance():
    """Verify Gamma-Poisson HPD and equal-tail intervals scale identically across 18 orders of magnitude."""
    r_small = bayes.gamma_poisson(events=4, exposure=1e-9, prior_shape=0.5, prior_rate=0.0, conf=0.95)
    r_large = bayes.gamma_poisson(events=4, exposure=1e9, prior_shape=0.5, prior_rate=0.0, conf=0.95)
    assert math.isclose(r_large.mean, r_small.mean * 1e-18, rel_tol=1e-12)
    assert np.allclose(r_large.ci_hpd, np.asarray(r_small.ci_hpd) * 1e-18, rtol=1e-10)
    assert np.allclose(r_large.ci_equal_tail, np.asarray(r_small.ci_equal_tail) * 1e-18, rtol=1e-12)


def test_weibayes_zero_failure_scaling_and_reliability_bound():
    """Verify Weibayes zero-failure test time scales as n_units**(-1/beta) and demonstrates target reliability."""
    beta = 2.4
    target_life = 5000.0
    rel = 0.92
    conf = 0.95

    p8 = bayes.weibayes_zero_failure(8, target_life, beta, reliability_target=rel, conf=conf)
    p27 = bayes.weibayes_zero_failure(27, target_life, beta, reliability_target=rel, conf=conf)

    expected_ratio = (27.0 / 8.0) ** (-1.0 / beta)
    assert math.isclose(p27.required_test_time / p8.required_test_time, expected_ratio, rel_tol=1e-13)
    assert math.isclose(p8.eta_lower_bound, p27.eta_lower_bound, rel_tol=1e-13)

    eta_demo = ((p8.n_units * (p8.required_test_time ** beta)) / (-math.log(1.0 - conf))) ** (1.0 / beta)
    assert math.isclose(eta_demo, p8.eta_lower_bound, rel_tol=1e-12)
    r_demo = math.exp(-((target_life / p8.eta_lower_bound) ** beta))
    assert math.isclose(r_demo, rel, rel_tol=1e-12)
    assert "required_test_time" in p8.summary()


def test_bayesian_weibull_grid_zero_failure_normalization_and_survival():
    """Verify 2D Weibull grid posterior normalization and survival consistency when sum(failed) == 0."""
    t_zero = np.full(12, 1000.0)
    f_zero = np.zeros(12, dtype=int)
    post0 = bayes.bayesian_weibull_grid(t_zero, f_zero, beta_prior_mean=2.5, beta_prior_sd=0.4, grid_size=100)

    assert post0.posterior_2d.shape == (100, 100)
    assert np.all(post0.posterior_2d >= 0.0)
    assert math.isclose(float(np.sum(post0.posterior_2d)), 1.0, rel_tol=1e-12)
    assert post0.eta_median > 1000.0
    assert post0.b10_ci[0] < post0.b10_median < post0.b10_ci[1]
    assert post0.b10_median < post0.eta_median

    surv_grid = np.exp(-((post0.b10_median / post0.eta_grid[None, :]) ** post0.beta_grid[:, None]))
    # Posterior mass with R(b10_median | beta, eta) >= 0.90 equals P(B10 >= b10_median) == 0.50
    mass_above_90 = float(np.sum(post0.posterior_2d[surv_grid >= 0.90]))
    assert 0.47 < mass_above_90 < 0.53
    plug_in_surv = math.exp(-((post0.b10_median / post0.eta_median) ** post0.beta_mean))
    assert 0.87 < plug_in_surv < 0.93


def test_bayesian_weibull_grid_recovery_and_scale_equivariance():
    """Verify 2D Weibull grid parameter recovery and exact time-unit scale equivariance."""
    rng = np.random.default_rng(123)
    true_beta, true_eta = 2.6, 500.0
    raw_t = true_eta * rng.weibull(true_beta, size=35)
    censor_t = 650.0
    obs_t = np.minimum(raw_t, censor_t)
    failed = (raw_t <= censor_t).astype(int)

    post1 = bayes.bayesian_weibull_grid(obs_t, failed, grid_size=110)
    assert post1.beta_ci[0] < true_beta < post1.beta_ci[1]
    assert post1.eta_ci[0] < true_eta < post1.eta_ci[1]

    scale = 1e8
    post_scaled = bayes.bayesian_weibull_grid(obs_t * scale, failed, grid_size=110)
    assert math.isclose(post_scaled.beta_mean, post1.beta_mean, rel_tol=1e-6)
    assert math.isclose(post_scaled.eta_median, post1.eta_median * scale, rel_tol=1e-6)
    assert math.isclose(post_scaled.b10_median, post1.b10_median * scale, rel_tol=1e-6)
    assert "B10" in str(post1)

    # Prior mean far below data scale (triggering expo > 700 at prior seed) still converges to true posterior
    post_far_prior = bayes.bayesian_weibull_grid(
        obs_t,
        failed,
        beta_prior_mean=3.5,
        beta_prior_sd=1.0,
        log_eta_prior_mean=-4.0,
        log_eta_prior_sd=10.0,
        grid_size=100,
    )
    assert math.isclose(float(np.sum(post_far_prior.posterior_2d)), 1.0, rel_tol=1e-12)
    assert post_far_prior.eta_ci[0] < true_eta < post_far_prior.eta_ci[1]


# ---------------------------------------------------------------------------
# 2. mcmc.py tests
# ---------------------------------------------------------------------------


def test_split_rhat_well_mixed_vs_unmixed_chains():
    """Verify split_rhat distinguishes well-mixed IID chains (< 1.02) from separated chains (> 3.0)."""
    rng = np.random.default_rng(77)
    iid = rng.standard_normal((4, 1000, 2))
    assert np.all(mcmc.split_rhat(iid) < 1.02)

    bad = iid.copy()
    for c in range(4):
        bad[c, :, 0] += 10.0 * c
    rhat_bad = mcmc.split_rhat(bad)
    assert rhat_bad[0] > 3.0
    assert rhat_bad[1] < 1.02


def test_ess_mcmc_ar1_theoretical_agreement():
    """Verify FFT Geyer initial-positive-sequence ESS matches theoretical AR(1) ESS."""
    rng = np.random.default_rng(88)
    n_c, n_d = 4, 2000
    ar = np.zeros((n_c, n_d, 1))
    phi = 0.7
    sd_innov = math.sqrt(1.0 - phi * phi)
    ar[:, 0, 0] = rng.standard_normal(n_c)
    for t in range(1, n_d):
        ar[:, t, 0] = phi * ar[:, t - 1, 0] + sd_innov * rng.standard_normal(n_c)
    ess_ar = mcmc.ess_mcmc(ar)[0]
    theo_ess = (n_c * n_d) * (1.0 - phi) / (1.0 + phi)
    assert 0.65 * theo_ess < ess_ar < 1.35 * theo_ess


def _correlated_gaussian_target():
    mu = np.array([2.5, -1.5], dtype=float)
    cov = np.array([[1.44, 0.864], [0.864, 0.81]], dtype=float)
    prec = np.linalg.inv(cov)

    def log_prob(th: np.ndarray) -> float:
        d = th - mu
        return -0.5 * float(d @ prec @ d)

    def grad_log_prob(th: np.ndarray) -> np.ndarray:
        return -prec @ (th - mu)

    return mu, cov, log_prob, grad_log_prob


def test_metropolis_2d_correlated_gaussian():
    """Verify adaptive Random-Walk Metropolis recovers exact 2D correlated Gaussian mean & covariance."""
    mu, cov, log_prob, _ = _correlated_gaussian_target()
    res = mcmc.metropolis(
        log_prob,
        theta0=np.array([0.0, 0.0]),
        n_samples=2000,
        burn_in=600,
        n_chains=4,
        param_names=["mu_x", "mu_y"],
        seed=42,
    )
    assert res.samples.shape == (8000, 2)
    assert res.chains.shape == (4, 2000, 2)
    assert np.all(res.rhat < 1.05)
    assert np.all(res.ess > 200.0)
    assert np.allclose(np.mean(res.samples, axis=0), mu, atol=0.09)
    assert np.allclose(np.cov(res.samples, rowvar=False), cov, atol=0.12)
    assert res.ci(0.95).shape == (2, 2)
    assert "mu_x" in res.summary()


def test_ensemble_sampler_2d_correlated_and_anisotropic_gaussian():
    """Verify Goodman-Weare affine-invariant ensemble sampler on 2D correlated and 1000:1 anisotropic Gaussian."""
    mu, cov, log_prob, _ = _correlated_gaussian_target()
    res = mcmc.ensemble_sampler(
        log_prob,
        theta0=np.array([0.0, 0.0]),
        n_walkers=24,
        n_steps=1000,
        burn_in=400,
        seed=42,
    )
    assert res.samples.shape == (24000, 2)
    assert np.all(res.rhat < 1.05)
    assert np.all(res.ess > 200.0)
    assert np.allclose(np.mean(res.samples, axis=0), mu, atol=0.08)
    assert np.allclose(np.cov(res.samples, rowvar=False), cov, atol=0.11)

    # Affine invariance check: 1000x coordinate scaling
    scales = np.array([1000.0, 0.001])
    res_aniso = mcmc.ensemble_sampler(
        lambda th: log_prob(th / scales),
        theta0=np.array([100.0, -0.001]),
        n_walkers=24,
        n_steps=1200,
        burn_in=400,
        seed=7,
    )
    assert np.all(res_aniso.rhat < 1.05)
    assert np.allclose(np.mean(res_aniso.samples, axis=0) / scales, mu, atol=0.10)


def test_hmc_2d_correlated_gaussian_analytic_gradient():
    """Verify symplectic leapfrog HMC with analytical gradient recovers 2D correlated Gaussian."""
    mu, cov, log_prob, grad_fn = _correlated_gaussian_target()
    res = mcmc.hmc(
        log_prob,
        theta0=np.array([0.0, 0.0]),
        grad_log_prob_fn=grad_fn,
        n_samples=800,
        burn_in=250,
        n_chains=4,
        seed=42,
    )
    assert np.all(res.rhat < 1.05)
    assert np.all(res.ess > 200.0)
    assert np.allclose(np.mean(res.samples, axis=0), mu, atol=0.07)
    assert np.allclose(np.cov(res.samples, rowvar=False), cov, atol=0.10)


def test_hmc_2d_correlated_gaussian_finite_diff_gradient():
    """Verify symplectic leapfrog HMC with central finite-difference gradient recovers 2D correlated Gaussian."""
    mu, cov, log_prob, _ = _correlated_gaussian_target()
    res = mcmc.hmc(
        log_prob,
        theta0=np.array([0.0, 0.0]),
        grad_log_prob_fn=None,
        n_samples=600,
        burn_in=200,
        n_chains=4,
        seed=99,
    )
    assert np.all(res.rhat < 1.05)
    assert np.all(res.ess > 200.0)
    assert np.allclose(np.mean(res.samples, axis=0), mu, atol=0.08)
    assert np.allclose(np.cov(res.samples, rowvar=False), cov, atol=0.11)


def test_mcmc_nist_boxbod_nonlinear_posterior():
    """Verify nonlinear Bayesian posterior recovery on archival NIST BoxBOD reaction kinetics benchmark."""
    data = datasets.load("nist_boxbod")
    x = data["day"].astype(float)
    y = data["bod_mg_l"].astype(float)

    def log_post(th: np.ndarray) -> float:
        b1, b2, log_sig = float(th[0]), float(th[1]), float(th[2])
        if b1 <= 10.0 or b1 >= 600.0 or b2 <= 0.01 or b2 >= 5.0 or log_sig < 0.0 or log_sig > 6.0:
            return -np.inf
        sig = math.exp(log_sig)
        pred = b1 * (1.0 - np.exp(-b2 * x))
        resid = (y - pred) / sig
        ll = -x.size * log_sig - 0.5 * float(np.dot(resid, resid))
        lp = (
            -0.5 * ((b1 - 210.0) / 80.0) ** 2
            - 0.5 * ((b2 - 0.55) / 0.40) ** 2
            - 0.5 * ((log_sig - 2.84) / 0.40) ** 2
        )
        return ll + lp

    # Test both adaptive Metropolis and HMC on NIST BoxBOD
    res_mh = mcmc.metropolis(
        log_post,
        theta0=np.array([210.0, 0.5, math.log(17.0)]),
        n_samples=2000,
        burn_in=600,
        n_chains=4,
        param_names=["b1", "b2", "log_sigma"],
        seed=101,
    )
    assert np.all(res_mh.rhat < 1.05)
    assert np.all(res_mh.ess > 200.0)

    res = mcmc.hmc(
        log_post,
        theta0=np.array([210.0, 0.5, math.log(17.0)]),
        n_samples=900,
        burn_in=250,
        n_chains=4,
        n_leapfrog=10,
        param_names=["b1", "b2", "log_sigma"],
        seed=101,
    )
    assert np.all(res.rhat < 1.05)
    assert np.all(res.ess > 200.0)
    post_med = np.median(res.samples, axis=0)
    cis = res.ci(0.95)
    assert cis[0, 0] < 213.8094 < cis[0, 1]
    assert cis[1, 0] < 0.547237 < cis[1, 1]
    assert abs(post_med[0] - 213.8094) < 12.0
    assert abs(post_med[1] - 0.547237) < 0.12


def test_hmc_short_burn_in_estimates_anisotropic_inv_mass():
    """Verify HMC estimates initial diagonal inverse mass from curvature even when burn_in < 50."""
    scales = np.array([500.0, 0.002])

    def log_p(th: np.ndarray) -> float:
        z = th / scales
        return -0.5 * float(np.dot(z, z))

    def grad_p(th: np.ndarray) -> np.ndarray:
        return -th / (scales**2)

    res = mcmc.hmc(
        log_p,
        theta0=np.array([100.0, -0.001]),
        grad_log_prob_fn=grad_p,
        n_samples=300,
        burn_in=15,
        n_chains=2,
        step_size=0.15,
        n_leapfrog=10,
        seed=123,
    )
    assert res.accept_rate > 0.5
    assert np.allclose(np.std(res.samples, axis=0, ddof=1), scales, rtol=0.25)


# ---------------------------------------------------------------------------
# 3. hierarchical.py tests
# ---------------------------------------------------------------------------


def test_partial_pooling_polymer_heats_hierarchical():
    """Verify REML partial pooling on polymer_heats_hierarchical: tau_between > 0 and n_j=3 shrinks more than n_j=10."""
    d = datasets.load("polymer_heats_hierarchical")
    res = hierarchical.partial_pooling(d["ln_eta0"], d["lot_id"], conf=0.95)

    assert res.group_ids.size == 12
    assert res.tau_between > 0.05
    assert res.sigma_within > 0.02
    assert res.grand_mean_ci[0] < res.grand_mean < res.grand_mean_ci[1]

    b_small = res.shrinkage_factors[res.group_n == 3]
    b_large = res.shrinkage_factors[res.group_n == 10]
    assert b_small.size >= 1 and b_large.size >= 1
    assert float(np.min(b_small)) > float(np.max(b_large))

    for j in range(res.group_ids.size):
        lo = min(res.raw_means[j], res.grand_mean)
        hi = max(res.raw_means[j], res.grand_mean)
        assert lo - 1e-12 <= res.shrunk_means[j] <= hi + 1e-12
        assert res.shrunk_ses[j] <= res.raw_ses[j]
    assert "Hierarchical Partial Pooling" in str(res)


def test_partial_pooling_zero_tau_complete_shrinkage_limit():
    """Verify REML hits tau_between == 0 when between-group spread < within-group noise and recovers N - 1 df."""
    vals = np.array([-1.0, 0.0, 1.0, -1.02, 0.0, 1.02, -0.98, 0.0, 0.98])
    grps = np.array(["A", "A", "A", "B", "B", "B", "C", "C", "C"])
    res0 = hierarchical.partial_pooling(vals, grps)
    assert res0.tau_between == 0.0
    assert math.isclose(res0.sigma_within, float(np.std(vals, ddof=1)), rel_tol=1e-13)
    assert np.allclose(res0.shrinkage_factors, 1.0)
    assert np.allclose(res0.shrunk_means, res0.grand_mean)


def test_partial_pooling_extreme_location_scale_invariance():
    """Verify partial_pooling is immune to catastrophic cancellation on extreme offsets and 1e-12..1e12 scales."""
    d = datasets.load("polymer_heats_hierarchical")
    y_orig = d["ln_eta0"]
    r1 = hierarchical.partial_pooling(y_orig, d["lot_id"])

    # Pure extreme scale invariance across 1e-12 and 1e12
    for sc in (1e-12, 1e12):
        rs = hierarchical.partial_pooling(sc * y_orig, d["lot_id"])
        assert math.isclose(rs.tau_between, r1.tau_between * sc, rel_tol=1e-11)
        assert math.isclose(rs.sigma_within, r1.sigma_within * sc, rel_tol=1e-11)
        assert np.allclose(rs.shrinkage_factors, r1.shrinkage_factors, atol=1e-12)

    # Offset/scale ratio 1e9 (naive one-pass sum(y^2) - N*y_bar^2 squares to 1e18 and loses all variance digits)
    offset = 1e6
    scale = 1e-3
    r2 = hierarchical.partial_pooling(offset + scale * y_orig, d["lot_id"])
    assert math.isclose(r2.tau_between, r1.tau_between * scale, rel_tol=1e-6)
    assert math.isclose(r2.sigma_within, r1.sigma_within * scale, rel_tol=1e-6)
    assert np.allclose(r2.shrinkage_factors, r1.shrinkage_factors, atol=1e-6)
    assert np.allclose(r2.shrunk_means, offset + scale * r1.shrunk_means, rtol=0, atol=1e-8)


def test_consensus_metrology_mandel_paule_exact_score():
    """Verify Mandel-Paule solves Q(tau^2) == k - 1 to machine precision when Q > k - 1."""
    lab_means = np.array([10.12, 10.45, 9.88, 10.61, 10.05, 10.33])
    lab_ses = np.array([0.06, 0.08, 0.07, 0.09, 0.05, 0.10])
    k = lab_means.size

    mp = hierarchical.consensus_metrology(lab_means, lab_ses, method="mandel_paule", conf=0.95)
    assert mp.tau_dark > 0.0
    assert mp.chi2_q > (k - 1)
    assert math.isclose(float(np.sum(mp.weights)), 1.0, rel_tol=1e-14)

    q_mp = float(np.sum(((lab_means - mp.consensus_mean) ** 2) / (lab_ses**2 + mp.tau_dark**2)))
    assert math.isclose(q_mp, float(k - 1), rel_tol=1e-11, abs_tol=1e-11)
    assert "mandel_paule" in str(mp)


def test_consensus_metrology_dl_homogeneous_and_scale_invariance():
    """Verify DerSimonian-Laird estimator, homogeneous tau_dark == 0 limit, and extreme unit invariance."""
    lab_means = np.array([10.12, 10.45, 9.88, 10.61, 10.05, 10.33])
    lab_ses = np.array([0.06, 0.08, 0.07, 0.09, 0.05, 0.10])

    dl = hierarchical.consensus_metrology(lab_means, lab_ses, method="dersimonian_laird", conf=0.95)
    assert dl.tau_dark > 0.0
    assert dl.ci[0] < dl.consensus_mean < dl.ci[1]

    # Pure extreme scale invariance (1e-12 and 1e12) + large offset invariance
    for sc in (1e-12, 1e12):
        dl_sc = hierarchical.consensus_metrology(sc * lab_means, sc * lab_ses, method="dersimonian_laird", conf=0.95)
        assert math.isclose(dl_sc.tau_dark, dl.tau_dark * sc, rel_tol=1e-12)
        assert np.allclose(dl_sc.weights, dl.weights, atol=1e-13)

    dl_shifted = hierarchical.consensus_metrology(
        1e6 + 1e-3 * lab_means, 1e-3 * lab_ses, method="dersimonian_laird", conf=0.95
    )
    assert math.isclose(dl_shifted.tau_dark, dl.tau_dark * 1e-3, rel_tol=1e-6)
    assert np.allclose(dl_shifted.weights, dl.weights, atol=1e-6)

    hom = hierarchical.consensus_metrology(np.array([10.00, 10.01, 9.99, 10.00]), np.array([0.1, 0.1, 0.1, 0.1]))
    assert hom.tau_dark == 0.0
    assert hom.p_homogeneity > 0.9


def test_calibrate_with_discrepancy_inflates_se_and_recovers_bias():
    """Verify Kennedy-O'Hagan GP discrepancy calibration inflates SEs honestly and recovers systematic model bias."""
    rng = np.random.default_rng(2026)
    x = np.linspace(0.2, 4.0, 28)
    true_bias = 0.35 * np.sin(1.1 * x)
    sigma_noise = 0.025
    y_obs = (2.5 * x / (1.0 + 0.4 * x)) + true_bias + rng.normal(0.0, sigma_noise, size=x.size)

    def phys_model(x_in: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return theta[0] * x_in / (1.0 + theta[1] * x_in)

    fit = hierarchical.calibrate_with_discrepancy(
        x=x,
        y_obs=y_obs,
        phys_model_fn=phys_model,
        p0=np.array([2.0, 0.5]),
        sigma_noise=sigma_noise,
        disc_sd=0.30,
        disc_length_scale=1.2,
    )

    assert np.all(fit.se_discrepancy > 2.0 * fit.se_naive)
    rmse_naive = float(np.sqrt(np.mean((y_obs - phys_model(x, fit.params_naive)) ** 2)))
    rmse_disc = float(np.sqrt(np.mean((y_obs - fit.pred_mean_discrepancy) ** 2)))
    assert rmse_disc < 0.25 * rmse_naive
    assert np.all(fit.pred_sd_discrepancy > 0.0)
    assert "Discrepancy SE" in str(fit)


def test_calibrate_with_discrepancy_zero_discrepancy_limit():
    """Verify disc_sd == 0.0 reduces calibrate_with_discrepancy identically to naive white-noise MLE."""
    x = np.linspace(0.5, 5.0, 20)
    y_obs = 3.2 * x / (1.0 + 0.5 * x)

    fit_zero = hierarchical.calibrate_with_discrepancy(
        x=x,
        y_obs=y_obs,
        phys_model_fn=lambda xv, a, b: a * xv / (1.0 + b * xv),
        p0=np.array([2.5, 0.4]),
        sigma_noise=0.05,
        disc_sd=0.0,
        disc_length_scale=1.0,
    )
    assert np.allclose(fit_zero.params_discrepancy, fit_zero.params_naive, rtol=1e-8)
    assert np.allclose(fit_zero.se_discrepancy, fit_zero.se_naive, rtol=1e-7)
    assert np.allclose(fit_zero.discrepancy_mean, 0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# 4. sequential.py tests
# ---------------------------------------------------------------------------


def test_sprt_binomial_decisions_and_bounds():
    """Verify Binomial SPRT exact boundaries and accept_h0 / accept_h1 / continue decisions."""
    alpha, beta = 0.05, 0.10
    lo_expected = math.log(beta / (1.0 - alpha))
    hi_expected = math.log((1.0 - beta) / alpha)

    b_h0 = sequential.sprt_binomial(np.zeros(80), p0=0.02, p1=0.10, alpha=alpha, beta=beta)
    assert b_h0.decision == "accept_h0"
    assert b_h0.stop_index is not None and b_h0.n_used == b_h0.stop_index + 1
    assert math.isclose(b_h0.lower_bound, lo_expected, rel_tol=1e-14)
    assert math.isclose(b_h0.upper_bound, hi_expected, rel_tol=1e-14)

    b_h1 = sequential.sprt_binomial(np.ones(10), p0=0.02, p1=0.10, alpha=alpha, beta=beta)
    assert b_h1.decision == "accept_h1"
    assert b_h1.n_used <= 3

    b_cont = sequential.sprt_binomial(np.array([0.0]), p0=0.02, p1=0.10, alpha=alpha, beta=beta)
    assert b_cont.decision == "continue"
    assert b_cont.stop_index is None and b_cont.n_used == 1


def test_sprt_normal_offset_invariance_and_exponential_rate():
    """Verify Normal SPRT 1e12 offset invariance and Exponential/Poisson failure-rate SPRT."""
    rng = np.random.default_rng(55)
    x_h1 = rng.normal(loc=1.0, scale=1.0, size=50)
    n1 = sequential.sprt_normal(x_h1, mu0=0.0, mu1=1.0, sigma=1.0, alpha=0.05, beta=0.10)
    n_e8 = sequential.sprt_normal(x_h1 + 1e8, mu0=1e8, mu1=1e8 + 1.0, sigma=1.0, alpha=0.05, beta=0.10)
    n_e12 = sequential.sprt_normal(x_h1 + 1e12, mu0=1e12, mu1=1e12 + 1.0, sigma=1.0, alpha=0.05, beta=0.10)
    assert n1.decision == "accept_h1"
    assert n_e8.decision == n1.decision and n_e8.stop_index == n1.stop_index
    assert np.allclose(n_e8.llr_path, n1.llr_path, rtol=1e-7, atol=1e-7)
    assert n_e12.decision == n1.decision and n_e12.stop_index == n1.stop_index
    assert np.allclose(n_e12.llr_path, n1.llr_path, rtol=1e-3, atol=1e-3)

    events = np.zeros(30)
    exposures = np.full(30, 50.0)
    exp_res = sequential.sprt_exponential_rate(events, exposures, rate0=0.002, rate1=0.008, alpha=0.05, beta=0.10)
    assert exp_res.decision == "accept_h0"
    assert exp_res.stop_index is not None
    assert "accept_h0" in str(exp_res)


def test_sprt_oc_asn_normal_efficiency_and_midpoint_lhopital():
    """Verify Normal SPRT ASN < 60% of fixed_n at H0/H1 and smooth L'Hopital continuity at (mu0 + mu1)/2."""
    alpha, beta = 0.05, 0.10
    mu0, mu1, sigma = 10.0, 10.5, 1.0
    mid = 0.5 * (mu0 + mu1)
    norm_grid = np.array([mu0, mid - 1e-7, mid - 1e-10, mid, mid + 1e-10, mid + 1e-7, mu1])
    oc_norm = sequential.sprt_oc_asn(norm_grid, mu0, mu1, alpha=alpha, beta=beta, kind="normal", sigma=sigma)

    assert math.isclose(oc_norm.oc_accept_h0[0], 1.0 - alpha, rel_tol=1e-13)
    assert math.isclose(oc_norm.oc_accept_h0[-1], beta, rel_tol=1e-13)
    assert oc_norm.asn[0] < 0.60 * oc_norm.fixed_n
    assert oc_norm.asn[-1] < 0.60 * oc_norm.fixed_n

    a_b = math.log(beta / (1.0 - alpha))
    b_b = math.log((1.0 - beta) / alpha)
    var_z = ((mu1 - mu0) / sigma) ** 2
    expected_oc_mid = b_b / (b_b - a_b)
    expected_asn_mid = (-a_b * b_b) / var_z
    assert np.allclose(oc_norm.oc_accept_h0[1:6], expected_oc_mid, rtol=1e-6, atol=1e-6)
    assert np.allclose(oc_norm.asn[1:6], expected_asn_mid, rtol=1e-6, atol=1e-6)
    assert "fixed_n" in str(oc_norm)


def test_sprt_oc_asn_binomial_efficiency_and_critical_continuity():
    """Verify Binomial SPRT ASN < 60% of fixed_n at H0/H1 and smooth continuity at critical p_star."""
    alpha, beta = 0.05, 0.10
    p0, p1 = 0.03, 0.10
    z1 = math.log(p1 / p0)
    z0 = math.log1p(-p1) - math.log1p(-p0)
    p_star = -z0 / (z1 - z0)
    bin_grid = np.array([0.0, p0, p_star - 1e-8, p_star, p_star + 1e-8, p1, 1.0])
    oc_bin = sequential.sprt_oc_asn(bin_grid, p0, p1, alpha=alpha, beta=beta, kind="binomial")

    assert math.isclose(oc_bin.oc_accept_h0[1], 1.0 - alpha, rel_tol=1e-12)
    assert math.isclose(oc_bin.oc_accept_h0[5], beta, rel_tol=1e-12)
    assert oc_bin.asn[1] < 0.60 * oc_bin.fixed_n
    assert oc_bin.asn[5] < 0.60 * oc_bin.fixed_n

    a_b = math.log(beta / (1.0 - alpha))
    b_b = math.log((1.0 - beta) / alpha)
    expected_asn_pstar = (-a_b * b_b) / (p_star * (1.0 - p_star) * ((z1 - z0) ** 2))
    assert np.allclose(oc_bin.asn[2:5], expected_asn_pstar, rtol=1e-5)

    oc_exp = sequential.sprt_oc_asn(np.array([0.5, 1.0, 2.0]), 0.5, 2.0, alpha=alpha, beta=beta, kind="exponential")
    assert math.isclose(oc_exp.oc_accept_h0[0], 1.0 - alpha, rel_tol=1e-12)
    assert math.isclose(oc_exp.oc_accept_h0[-1], beta, rel_tol=1e-12)
    assert isinstance(oc_exp.fixed_n, float)
    assert isinstance(oc_bin.fixed_n, int)

    # Exact exposure-time scale equivariance between h^-1 and kh^-1 for kind="exponential"
    oc_exp_h = sequential.sprt_oc_asn(
        np.array([5e-4, 1e-3, 2e-3]), 5e-4, 2e-3, alpha=alpha, beta=beta, kind="exponential"
    )
    assert math.isclose(oc_exp_h.fixed_n, 1000.0 * oc_exp.fixed_n, rel_tol=1e-13)
    assert np.allclose(oc_exp_h.asn, 1000.0 * oc_exp.asn, rtol=1e-13)


def test_pillar4_explicit_dunder_all_exports():
    for mod in (bayes, mcmc, hierarchical, sequential):
        assert hasattr(mod, "__all__")
        assert len(mod.__all__) >= 4
        for sym in mod.__all__:
            assert hasattr(mod, sym)


def test_group_sequential_bounds_precision_and_single_look_limit():
    """Verify group_sequential_bounds hits cumulative_alpha == alpha to < 1e-10 and K=1 reduces to z_{1-alpha/2}."""
    z_single_05 = float(stats.norm.ppf(0.975))
    for design in ("obrien_fleming", "pocock"):
        b1 = sequential.group_sequential_bounds(1, alpha=0.05, design=design)
        assert math.isclose(float(b1.z_bounds[0]), z_single_05, rel_tol=1e-13, abs_tol=1e-13)
        assert abs(b1.cumulative_alpha - 0.05) < 1e-14

    for k_looks in (2, 3, 5, 8):
        for alpha_val in (0.01, 0.05, 0.10):
            obf = sequential.group_sequential_bounds(k_looks, alpha=alpha_val, design="obrien_fleming")
            poc = sequential.group_sequential_bounds(k_looks, alpha=alpha_val, design="pocock")

            assert abs(obf.cumulative_alpha - alpha_val) < 1e-12
            assert abs(poc.cumulative_alpha - alpha_val) < 1e-12
            assert math.isclose(float(np.sum(obf.incremental_alpha)), obf.cumulative_alpha, rel_tol=1e-14)

            prod_obf = obf.z_bounds * np.sqrt(obf.info_fractions)
            assert np.allclose(prod_obf, prod_obf[0], rtol=1e-13)
            assert np.allclose(poc.z_bounds, poc.z_bounds[0], rtol=1e-13)
            assert obf.z_bounds[0] > poc.z_bounds[0]
            assert obf.z_bounds[-1] < poc.z_bounds[-1]

    obf5 = sequential.group_sequential_bounds(5, alpha=0.05, design="obrien_fleming")
    poc5 = sequential.group_sequential_bounds(5, alpha=0.05, design="pocock")
    assert math.isclose(float(obf5.z_bounds[-1]), 2.040, abs_tol=1e-3)
    assert math.isclose(float(poc5.z_bounds[0]), 2.413, abs_tol=1e-3)
    assert "obrien_fleming" in str(obf5)


def test_group_sequential_bounds_monte_carlo_type1_error():
    """Cross-check quadrature cumulative_alpha against 120,000 simulated Brownian motion trajectories."""
    rng = np.random.default_rng(2025)
    k_looks = 4
    alpha_target = 0.05
    poc = sequential.group_sequential_bounds(k_looks, alpha=alpha_target, design="pocock")

    n_sim = 120000
    inc = rng.normal(0.0, 1.0 / math.sqrt(k_looks), size=(n_sim, k_looks))
    brown = np.cumsum(inc, axis=1)
    z_sim = brown / np.sqrt(poc.info_fractions[None, :])
    rejected = np.any(np.abs(z_sim) >= poc.z_bounds[None, :], axis=1)
    emp_alpha = float(np.mean(rejected))
    assert abs(emp_alpha - alpha_target) < 0.003


# ---------------------------------------------------------------------------
# 5. Strict input-validation rejection tests (bool, complex, NaN, inf, domain)
# ---------------------------------------------------------------------------


def test_bayes_input_validation_rejections():
    with pytest.raises(TypeError):
        bayes.beta_binomial(True, 10)
    with pytest.raises(TypeError):
        bayes.beta_binomial(2, True)
    with pytest.raises(ValueError):
        bayes.beta_binomial(12, 10)
    with pytest.raises(ValueError):
        bayes.beta_binomial(0, 5, prior_a=0.0, prior_b=1.0)
    with pytest.raises(ValueError):
        bayes.beta_binomial(2, 5, conf=1.0)

    post = bayes.beta_binomial(2, 5)
    with pytest.raises(TypeError):
        post.pdf(True)
    with pytest.raises(TypeError):
        post.cdf(1.0 + 2.0j)
    with pytest.raises(ValueError):
        post.pdf(np.array([0.2, np.nan]))

    with pytest.raises(ValueError):
        bayes.gamma_poisson(0, 0.0, prior_shape=0.5, prior_rate=0.0)
    with pytest.raises(ValueError):
        bayes.gamma_poisson(0, 10.0, prior_shape=0.0, prior_rate=1.0)
    with pytest.raises(ValueError):
        bayes.gamma_poisson(2, -1.0)

    with pytest.raises(ValueError):
        bayes.weibayes_zero_failure(0, 100.0, 2.0)
    with pytest.raises(ValueError):
        bayes.weibayes_zero_failure(5, 100.0, -1.0)
    with pytest.raises(ValueError):
        bayes.weibayes_zero_failure(5, 100.0, 2.0, reliability_target=1.0)

    with pytest.raises(ValueError):
        bayes.bayesian_weibull_grid([0.0, 10.0], [1, 0])
    with pytest.raises(TypeError):
        bayes.bayesian_weibull_grid([True, False], [1, 0])
    with pytest.raises(ValueError):
        bayes.bayesian_weibull_grid([10.0, np.nan], [1, 0])


def test_mcmc_input_validation_rejections():
    with pytest.raises(ValueError):
        mcmc.split_rhat(np.ones((4, 10)))
    with pytest.raises(TypeError):
        mcmc.split_rhat(np.ones((2, 10, 2), dtype=bool))
    with pytest.raises(ValueError):
        mcmc.ess_mcmc(np.full((2, 10, 1), np.nan))

    lp = lambda th: -0.5 * float(np.dot(th, th))
    with pytest.raises(TypeError):
        mcmc.metropolis("not_callable", [0.0])
    with pytest.raises(TypeError):
        mcmc.metropolis(lp, [True])
    with pytest.raises(ValueError):
        mcmc.metropolis(lambda th: -np.inf, [0.0])
    with pytest.raises(ValueError):
        mcmc.ensemble_sampler(lp, [0.0, 0.0], n_walkers=5)
    with pytest.raises(ValueError):
        mcmc.ensemble_sampler(lp, [0.0, 0.0], n_walkers=6, a_stretch=1.0)
    with pytest.raises(ValueError):
        mcmc.hmc(lp, [0.0], step_size=-0.01)


def test_hierarchical_input_validation_rejections():
    with pytest.raises(TypeError):
        hierarchical.partial_pooling([True, False, True, False], [1, 1, 2, 2])
    with pytest.raises(ValueError):
        hierarchical.partial_pooling([1.0, 2.0, 3.0], [1, 1, 1])
    with pytest.raises(ValueError):
        hierarchical.partial_pooling([1.0, 2.0, 3.0], [1, 2, 3])
    with pytest.raises(ValueError):
        hierarchical.partial_pooling([1.0, np.inf, 2.0, 3.0], [1, 1, 2, 2])

    with pytest.raises(ValueError):
        hierarchical.consensus_metrology([1.0, 2.0], [0.1, 0.0])
    with pytest.raises(ValueError):
        hierarchical.consensus_metrology([1.0, 2.0], [0.1, 0.2], method="unknown")

    lin_fn = lambda x, p: p[0] * x
    with pytest.raises(ValueError):
        hierarchical.calibrate_with_discrepancy([1.0, 2.0], [1.0, 2.0], lin_fn, [1.0, 2.0], 0.1, 0.1, 1.0)
    with pytest.raises(ValueError):
        hierarchical.calibrate_with_discrepancy([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], lin_fn, [1.0], 0.1, -0.1, 1.0)


def test_sequential_input_validation_rejections():
    with pytest.raises(TypeError):
        sequential.sprt_binomial([True, False], 0.1, 0.3)
    with pytest.raises(ValueError):
        sequential.sprt_binomial([0, 2], 0.1, 0.3)
    with pytest.raises(ValueError):
        sequential.sprt_binomial([0, 1], 0.2, 0.2)
    with pytest.raises(ValueError):
        sequential.sprt_normal([1.0, 2.0], 0.0, 1.0, sigma=0.0)
    with pytest.raises(ValueError):
        sequential.sprt_normal([1.0, 2.0], 0.0, 1.0, sigma=1.0, alpha=0.6, beta=0.5)

    with pytest.raises(ValueError):
        sequential.sprt_exponential_rate([0.5, 1.0], [10.0, 10.0], 0.1, 0.2)
    with pytest.raises(ValueError):
        sequential.sprt_exponential_rate([0, 1], [10.0, 0.0], 0.1, 0.2)

    with pytest.raises(ValueError):
        sequential.sprt_oc_asn([0.1, 0.2], 0.1, 0.2, kind="unknown")
    with pytest.raises(ValueError):
        sequential.sprt_oc_asn([-0.1, 0.2], 0.1, 0.2, kind="binomial")

    with pytest.raises(ValueError):
        sequential.group_sequential_bounds(0)
    with pytest.raises(ValueError):
        sequential.group_sequential_bounds(3, design="haybittle_peto")
    with pytest.raises(TypeError):
        sequential.group_sequential_bounds(True)
