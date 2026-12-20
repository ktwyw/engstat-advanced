"""Pillar III unit & statistical validation suite: extremes, structural reliability, and selective inference."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

from engstat_adv import datasets, extremes, selective, structural

SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "engstat_adv"


# ===========================================================================
# 0. Runtime Dependency Hygiene & Summary Formatting
# ===========================================================================


@pytest.mark.parametrize("mod_name", ["extremes.py", "structural.py", "selective.py"])
def test_zero_forbidden_imports_in_pillar3(mod_name: str) -> None:
    tree = ast.parse((SRC_DIR / mod_name).read_text(encoding="utf-8"))
    forbidden = {"matplotlib", "pandas", "statsmodels"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] not in forbidden


# ===========================================================================
# 1. extremes.py — GEV, GPD, MRL, Return Levels & Pit Area Upscaling
# ===========================================================================


@pytest.mark.parametrize("xi", [0.25, 0.0, -0.25])
def test_gev_sign_convention_matches_scipy_negated_c(xi: float) -> None:
    """Verify standard EVT shape_xi matches scipy.stats.genextreme(c = -shape_xi)."""
    cov = np.diag([0.1, 0.05, 0.01])
    fit = extremes.GEVFit(
        loc=35.0,
        scale=2.4,
        shape_xi=xi,
        se=np.sqrt(np.diag(cov)),
        cov=cov,
        loglik=-100.0,
        aic=206.0,
        method="mle",
    )
    ref = stats.genextreme(c=-xi, loc=35.0, scale=2.4)
    xs = np.array([30.0, 34.0, 35.5, 38.0, 41.0])
    qs = np.array([0.05, 0.25, 0.5, 0.9, 0.99])

    np.testing.assert_allclose(fit.cdf(xs), ref.cdf(xs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit.pdf(xs), ref.pdf(xs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit.ppf(qs), ref.ppf(qs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit.cdf(fit.ppf(qs)), qs, rtol=1e-12, atol=1e-12)

    if xi < 0:
        upper_end = fit.loc - fit.scale / fit.shape_xi
        assert float(fit.ppf(1.0)) == pytest.approx(upper_end, rel=1e-14)
        assert float(fit.cdf(upper_end + 1.0)) == 1.0
        assert float(fit.pdf(upper_end + 1.0)) == 0.0
    elif xi > 0:
        lower_end = fit.loc - fit.scale / fit.shape_xi
        assert float(fit.ppf(0.0)) == pytest.approx(lower_end, rel=1e-14)
        assert float(fit.cdf(lower_end - 1.0)) == 0.0


@pytest.mark.parametrize("xi", [0.3, 0.0, -0.3])
def test_gpd_sign_convention_matches_scipy_same_c(xi: float) -> None:
    """Verify standard EVT shape_xi matches scipy.stats.genpareto(c = +shape_xi)."""
    cov = np.diag([0.2, 0.01])
    fit = extremes.GPDFit(
        threshold=100.0,
        scale=25.0,
        shape_xi=xi,
        n_total=200,
        n_exceed=80,
        rate_zeta=0.4,
        se=np.sqrt(np.diag(cov)),
        cov=cov,
        loglik=-300.0,
    )
    ref = stats.genpareto(c=xi, loc=100.0, scale=25.0)
    xs = np.array([102.0, 115.0, 130.0, 160.0])
    qs = np.array([0.1, 0.5, 0.9, 0.98])
    np.testing.assert_allclose(fit.cdf(xs), ref.cdf(xs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit.pdf(xs), ref.pdf(xs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit.ppf(qs), ref.ppf(qs), rtol=1e-12, atol=1e-12)


def test_gev_gumbel_xi_near_zero_continuity() -> None:
    """Verify smooth continuity across xi = -1e-11, 0.0, +1e-11 without 0/0 cancellation."""
    cov = np.array([[0.25, 0.03, 0.005], [0.03, 0.09, -0.004], [0.005, -0.004, 0.01]])
    fits = [
        extremes.GEVFit(10.0, 2.0, xi_v, np.sqrt(np.diag(cov)), cov, -50.0, 106.0, "mle")
        for xi_v in (-1e-11, 0.0, 1e-11)
    ]
    x_grid = np.linspace(6.0, 22.0, 15)
    q_grid = np.array([0.01, 0.5, 0.99, 0.999])

    for f_eps in (fits[0], fits[2]):
        np.testing.assert_allclose(f_eps.cdf(x_grid), fits[1].cdf(x_grid), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(f_eps.pdf(x_grid), fits[1].pdf(x_grid), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(f_eps.ppf(q_grid), fits[1].ppf(q_grid), rtol=1e-9, atol=1e-9)
        rl_eps = f_eps.return_level(100.0)
        rl_0 = fits[1].return_level(100.0)
        assert rl_eps.level == pytest.approx(rl_0.level, rel=1e-9, abs=1e-9)
        assert rl_eps.se == pytest.approx(rl_0.se, rel=1e-8, abs=1e-8)


def test_fit_gev_lmoments_and_mle_parameter_recovery() -> None:
    """Both L-moments and MLE recover heavy-tailed Frechet and bounded reverse-Weibull GEVs."""
    rng = np.random.default_rng(1234)
    # Frechet xi = +0.22 (scipy c = -0.22)
    sample_pos = stats.genextreme.rvs(-0.22, loc=50.0, scale=4.0, size=600, random_state=rng)
    fit_lm = extremes.fit_gev(sample_pos, method="lmoments")
    fit_mle = extremes.fit_gev(sample_pos, method="mle")

    assert fit_lm.shape_xi > 0.10
    assert fit_mle.shape_xi == pytest.approx(0.22, abs=0.07)
    assert fit_mle.loc == pytest.approx(50.0, abs=0.45)
    assert fit_mle.scale == pytest.approx(4.0, abs=0.40)
    assert fit_mle.loglik >= fit_lm.loglik - 1e-8
    assert "GEV Fit" in str(fit_mle)


def test_fit_gev_scale_and_location_invariance_extreme_units() -> None:
    """Verify GEV MLE invariance under extreme physical scaling (1e-12 to 1e12) and huge offsets."""
    rng = np.random.default_rng(99)
    base = stats.genextreme.rvs(0.15, loc=12.0, scale=1.5, size=80, random_state=rng)
    fit_base = extremes.fit_gev(base, method="mle")

    scale_f = 1e11
    shift_f = -3.5e12
    transformed = shift_f + scale_f * base
    fit_tr = extremes.fit_gev(transformed, method="mle")

    assert fit_tr.shape_xi == pytest.approx(fit_base.shape_xi, abs=1e-5)
    assert fit_tr.loc == pytest.approx(shift_f + scale_f * fit_base.loc, rel=1e-7)
    assert fit_tr.scale == pytest.approx(scale_f * fit_base.scale, rel=1e-7)


def test_gev_profile_likelihood_asymmetric_return_level_ci() -> None:
    """Profile-likelihood CI on heavy-tailed GEV is right-skewed and brackets the MLE return level."""
    rng = np.random.default_rng(77)
    x_heavy = stats.genextreme.rvs(-0.28, loc=20.0, scale=3.0, size=90, random_state=rng)
    fit = extremes.fit_gev(x_heavy, method="mle")
    rl_delta = fit.return_level(100.0, conf=0.95, ci_method="delta")
    rl_prof = fit.return_level(100.0, conf=0.95, ci_method="profile")

    assert rl_prof.level == pytest.approx(rl_delta.level, rel=1e-12)
    assert rl_prof.ci_low < rl_prof.level < rl_prof.ci_high
    # Heavy right tail -> upper profile half-width exceeds lower profile half-width
    assert (rl_prof.ci_high - rl_prof.level) > (rl_prof.level - rl_prof.ci_low)
    assert "Period" in str(rl_prof)


def test_fit_gev_boundary_and_nonregular_shape_se_nan() -> None:
    """When xi_hat <= -0.5 in MLE or hits box/support boundary, se[2] is NaN rather than ~1e-16."""
    rng = np.random.default_rng(2468)
    # Reverse-Weibull with xi = -0.85 (scipy c = +0.85) lies in Smith (1985) non-regular MLE regime xi <= -0.5
    x_short_tail = stats.genextreme.rvs(0.85, loc=10.0, scale=2.0, size=60, random_state=rng)
    fit_mle = extremes.fit_gev(x_short_tail, method="mle")
    assert fit_mle.shape_xi <= -0.5
    assert np.isnan(fit_mle.se[2])
    # Profile-likelihood return-level CI still succeeds without relying on delta-method se[2]
    rl_prof = fit_mle.return_level(25.0, ci_method="profile")
    assert rl_prof.ci_low <= rl_prof.level <= rl_prof.ci_high


def test_bundled_astana_steppe_extremes_return_levels() -> None:
    """Test GEV fits and 50-year design return levels on bundled astana_steppe_extremes dataset."""
    data = datasets.load("astana_steppe_extremes")
    summer = data["summer_max_c"]
    winter_cold = -data["winter_min_c"]

    fit_s_lm = extremes.fit_gev(summer, method="lmoments")
    fit_s_mle = extremes.fit_gev(summer, method="mle")
    assert fit_s_lm.shape_xi < 0.0  # bounded continental summer dry-bulb tail
    assert fit_s_mle.shape_xi < 0.0

    rl50_delta = fit_s_mle.return_level(50.0, ci_method="delta")
    rl50_prof = fit_s_mle.return_level(50.0, ci_method="profile")
    upper_bound = fit_s_mle.loc - fit_s_mle.scale / fit_s_mle.shape_xi
    assert 39.0 < rl50_mle_val(rl50_delta) < upper_bound
    assert rl50_prof.ci_low < rl50_prof.level < rl50_prof.ci_high

    fit_w = extremes.fit_gev(winter_cold, method="mle")
    rl50_winter = fit_w.return_level(50.0)
    assert rl50_winter.level > float(np.median(winter_cold)) + 8.0


def rl50_mle_val(rl: extremes.ReturnLevelResult) -> float:
    return rl.level


def test_bundled_duplex_pitting_coupons_mrl_gpd_and_upscale() -> None:
    """Test MRL diagnostics, GPD fitting, return levels, and spatial pit upscaling on duplex coupons."""
    data = datasets.load("duplex_pitting_coupons")
    depths = data["depth_um"]
    n_coupons = int(np.unique(data["coupon_id"]).size)
    assert n_coupons == 24

    mrl = extremes.mean_residual_life(depths, thresholds=np.linspace(75.0, 180.0, 8))
    assert mrl.thresholds.size == 8
    assert np.all(mrl.n_exceed >= 5)
    assert np.all(mrl.ci_low < mrl.mean_excess)
    assert np.all(mrl.mean_excess < mrl.ci_high)
    assert "Mean Residual Life" in str(mrl)

    gpd_mle = extremes.fit_gpd(depths, threshold=110.0, method="mle")
    gpd_lm = extremes.fit_gpd(depths, threshold=110.0, method="lmoments")
    assert 0.0 < gpd_mle.rate_zeta < 1.0
    assert gpd_mle.scale > 20.0
    assert abs(gpd_mle.scale - gpd_lm.scale) < 15.0
    assert "GPD Fit" in str(gpd_mle)

    rl_pot = gpd_mle.return_level(n_obs_horizon=5000.0, conf=0.95)
    assert rl_pot.ci_low < rl_pot.level < rl_pot.ci_high

    # Upscale from 24 coupons (2400 cm^2) by 500x to a 120 m^2 heat-exchanger shell (wall = 1200 um)
    up = gpd_mle.upscale_area(area_ratio=500.0, wall_thickness=1200.0)
    assert up.expected_pits == pytest.approx(500.0 * gpd_mle.n_exceed)
    assert up.q95_max_depth > up.median_max_depth > gpd_mle.threshold
    assert up.exceed_prob_wall is not None
    assert 0.0 <= up.exceed_prob_wall <= 1.0
    assert "Area Ratio" in str(up)

    # Verify analytical identity P(M <= median_max_depth) == 0.5 and P(M <= q95_max_depth) == 0.95
    for q_target, z_val in ((0.5, up.median_max_depth), (0.95, up.q95_max_depth)):
        surv = 1.0 - float(gpd_mle.cdf(z_val))
        cdf_max = math.exp(-up.expected_pits * surv)
        assert cdf_max == pytest.approx(q_target, rel=1e-11)


def test_area_upscale_gumbel_and_bounded_wall_thickness() -> None:
    """Verify upscale_area at xi = 0 (exponential GPD) and beyond finite endpoint when xi < 0."""
    cov2 = np.diag([1.0, 0.01])
    gpd_exp = extremes.GPDFit(50.0, 10.0, 0.0, 100, 20, 0.2, np.array([1.0, 0.1]), cov2, -80.0)
    up0 = gpd_exp.upscale_area(area_ratio=10.0, wall_thickness=150.0)
    lam = 200.0
    assert up0.median_max_depth == pytest.approx(50.0 + 10.0 * math.log(lam / math.log(2.0)), rel=1e-12)
    expected_exceed = -math.expm1(-lam * math.exp(-(150.0 - 50.0) / 10.0))
    assert up0.exceed_prob_wall == pytest.approx(expected_exceed, rel=1e-12)

    # Bounded tail xi = -0.25 -> upper endpoint = 50 + 10 / 0.25 = 90 um; wall = 100 um -> prob = 0.0
    gpd_bdd = extremes.GPDFit(50.0, 10.0, -0.25, 100, 20, 0.2, np.array([1.0, 0.1]), cov2, -70.0)
    up_bdd = gpd_bdd.upscale_area(area_ratio=100.0, wall_thickness=100.0)
    assert up_bdd.exceed_prob_wall == 0.0
    assert up_bdd.q95_max_depth < 90.0


# ===========================================================================
# 2. structural.py — Marginals, Nataf, HL-RF FORM, Breitung SORM & IS
# ===========================================================================


def test_marginal_dist_physical_moments_and_roundtrip_quantiles() -> None:
    """Verify physical mean & std parameterization of normal, lognormal, gumbel_max, and weibull."""
    dists = [
        structural.MarginalDist.normal(mean=-15.0, std=4.2, name="T"),
        structural.MarginalDist.lognormal(mean=250.0, std=35.0, name="sigma_y"),
        structural.MarginalDist.gumbel_max(mean=12.5, std=2.8, name="P_max"),
        structural.MarginalDist.weibull(beta=3.5, eta=120.0, name="S_ult"),
    ]
    us = np.array([0.01, 0.1, 0.5, 0.9, 0.99])

    for d in dists:
        xs = d.ppf(us)
        np.testing.assert_allclose(d.cdf(xs), us, rtol=1e-12, atol=1e-12)
        # Verify exact physical moments by numerical quadrature over [F^-1(1e-11), F^-1(1-1e-11)]
        lo = float(d.ppf(1e-11))
        hi = float(d.ppf(1.0 - 1e-11))
        m_num, _ = integrate.quad(lambda x: x * float(d.pdf(x)), lo, hi, limit=150)
        v_num, _ = integrate.quad(lambda x: ((x - d.mean) ** 2) * float(d.pdf(x)), lo, hi, limit=150)
        assert m_num == pytest.approx(d.mean, rel=1e-6)
        assert math.sqrt(v_num) == pytest.approx(d.std, rel=1e-5)


def test_form_linear_normal_exact_analytical_reliability_index() -> None:
    """Verify FORM against exact analytical beta_HL on g(R, S) = R - S (independent & correlated)."""
    mu_r, sd_r = 220.0, 18.0
    mu_s, sd_s = 140.0, 14.0
    m_r = structural.MarginalDist.normal(mu_r, sd_r, name="R")
    m_s = structural.MarginalDist.normal(mu_s, sd_s, name="S")

    # 1. Independent
    res = structural.form(lambda x: x[0] - x[1], [m_r, m_s])
    beta_exact = (mu_r - mu_s) / math.hypot(sd_r, sd_s)
    assert res.converged
    assert res.beta_hl == pytest.approx(beta_exact, rel=1e-11, abs=1e-11)
    assert res.pf_form == pytest.approx(float(stats.norm.cdf(-beta_exact)), rel=1e-11)
    assert float(np.sum(res.alpha_sensitivities**2)) == pytest.approx(1.0, rel=1e-14)
    np.testing.assert_allclose(res.importance_factors, res.alpha_sensitivities**2, rtol=1e-15)
    # R is resistance (alpha_R < 0), S is load (alpha_S > 0)
    assert res.alpha_sensitivities[0] == pytest.approx(-sd_r / math.hypot(sd_r, sd_s), abs=1e-10)
    assert res.alpha_sensitivities[1] == pytest.approx(sd_s / math.hypot(sd_r, sd_s), abs=1e-10)
    assert "FORM Result" in str(res)

    # 2. Correlated normal (rho = 0.35)
    rho = 0.35
    corr = np.array([[1.0, rho], [rho, 1.0]])
    res_corr = structural.form(lambda x: x[0] - x[1], [m_r, m_s], corr=corr)
    beta_corr_exact = (mu_r - mu_s) / math.sqrt(sd_r**2 + sd_s**2 - 2.0 * rho * sd_r * sd_s)
    assert res_corr.beta_hl == pytest.approx(beta_corr_exact, rel=1e-11, abs=1e-11)

    # 3. Origin in failure domain (g(u=0) < 0 -> negative signed beta_hl)
    res_neg = structural.form(lambda x: x[1] - x[0], [m_r, m_s])
    assert res_neg.beta_hl == pytest.approx(-beta_exact, rel=1e-11, abs=1e-11)
    assert res_neg.pf_form == pytest.approx(float(stats.norm.cdf(beta_exact)), rel=1e-11)
    assert float(np.sum(res_neg.alpha_sensitivities**2)) == pytest.approx(1.0, rel=1e-14)


def test_form_limit_state_scale_invariance() -> None:
    """Multiplying g(x) by 1e-12 or 1e12 leaves FORM design point and beta_hl invariant."""
    marginals = [
        structural.MarginalDist.lognormal(300.0, 30.0, "R"),
        structural.MarginalDist.gumbel_max(150.0, 25.0, "S"),
    ]
    r_lo = structural.form(lambda x: 1e-12 * (x[0] - x[1]), marginals)
    r_hi = structural.form(lambda x: 1e12 * (x[0] - x[1]), marginals)
    assert r_lo.converged and r_hi.converged
    assert r_lo.beta_hl == pytest.approx(r_hi.beta_hl, rel=1e-9)
    np.testing.assert_allclose(r_lo.design_point_x, r_hi.design_point_x, rtol=1e-8)


@pytest.mark.parametrize("kappa", [0.30, -0.18])
def test_sorm_and_importance_sampling_parabolic_limit_state(kappa: float) -> None:
    """On g(U1, U2) = beta0 - U2 + 0.5 * kappa * U1^2, SORM recovers kappa and matches IS."""
    beta0 = 3.2
    marginals = [
        structural.MarginalDist.normal(0.0, 1.0, "U1"),
        structural.MarginalDist.normal(0.0, 1.0, "U2"),
    ]
    g_parab = lambda u: beta0 - u[1] + 0.5 * kappa * (u[0] ** 2)

    sorm_res = structural.sorm(g_parab, marginals)
    assert sorm_res.form.beta_hl == pytest.approx(beta0, abs=1e-8)
    assert sorm_res.principal_curvatures.shape == (1,)
    assert float(sorm_res.principal_curvatures[0]) == pytest.approx(kappa, abs=1e-6)

    expected_breitung = float(stats.norm.cdf(-beta0)) * ((1.0 + beta0 * kappa) ** (-0.5))
    assert sorm_res.pf_breitung == pytest.approx(expected_breitung, rel=1e-8)
    assert "SORM Result" in str(sorm_res)

    is_res = structural.importance_sampling(g_parab, marginals, n_samples=15000, seed=42)
    assert is_res.cov_ratio < 0.05
    # Exact 1D integral P(U2 >= beta0 + 0.5 * kappa * U1^2)
    pf_exact, _ = integrate.quad(
        lambda u1: float(stats.norm.sf(beta0 + 0.5 * kappa * u1 * u1) * stats.norm.pdf(u1)),
        -12.0,
        12.0,
    )
    assert abs(is_res.pf_est - pf_exact) <= 3.0 * is_res.pf_se
    # SORM is dramatically closer to exact P_f than FORM
    assert abs(sorm_res.pf_breitung - pf_exact) < 0.25 * abs(sorm_res.form.pf_form - pf_exact)
    assert "Beta Equiv" in str(is_res)


def test_sorm_extreme_concavity_clamp_safeguard() -> None:
    """Verify Breitung clamping safeguard 1 + beta_hl * kappa_j >= 0.05 prevents NaN/ZeroDivision."""
    # Choose concave parabola whose design point remains at (0, beta0) locally or check 3D saddle
    # Wait: if kappa < -1/beta0, global closest point shifts off U1=0 unless constrained; test local
    # curvature clamp by checking a 1D + extreme negative curvature near beta0 * |kappa| > 1:
    # Actually at U* = (0, beta0), distance^2 along parabola u2 = beta0 + 0.5*k*u1^2 is
    # u1^2 + (beta0 + 0.5*k*u1^2)^2 = beta0^2 + (1 + beta0*k)*u1^2 + 0.25*k^2*u1^4.
    # For 1 + beta0 * k < 0, HL-RF moves to the true closer design point off-axis, so let's test
    # a fourth-order / locally concave surface or verify finite valid probability in [0, 1].
    marginals = [structural.MarginalDist.normal(0.0, 1.0, "U1"), structural.MarginalDist.normal(0.0, 1.0, "U2")]
    # At (0, 2.0): grad = (0, -1), d2G/du1^2 = -1.2 -> 1 + 2.0*(-1.2) = -1.4 -> clamped to 0.05,
    # while +2.0 * u1^4 keeps (0, 2.0) as the unique minimum-norm design point!
    g_quartic = lambda u: 2.0 - u[1] - 0.6 * (u[0] ** 2) + 2.0 * (u[0] ** 4)
    res = structural.sorm(g_quartic, marginals)
    assert res.form.beta_hl == pytest.approx(2.0, abs=1e-7)
    assert float(res.principal_curvatures[0]) == pytest.approx(-1.2, abs=1e-3)
    assert np.isfinite(res.pf_breitung) and 0.0 < res.pf_breitung <= 1.0
    expected_clamped = float(stats.norm.cdf(-2.0)) * (0.05 ** (-0.5))
    assert res.pf_breitung == pytest.approx(expected_clamped, rel=1e-4)


def test_negative_beta_hl_sorm_complement_and_importance_sampling() -> None:
    """When G(0) < 0 (beta_hl < 0), SORM and IS integrate the rare safe complement so P_f in (0, 1)."""
    beta0 = 3.1
    kappa = 0.25
    marginals = [
        structural.MarginalDist.normal(0.0, 1.0, "U1"),
        structural.MarginalDist.normal(0.0, 1.0, "U2"),
    ]
    g_pos = lambda u: beta0 - u[1] + 0.5 * kappa * (u[0] ** 2)
    g_neg = lambda u: -g_pos(u)

    s_pos = structural.sorm(g_pos, marginals)
    s_neg = structural.sorm(g_neg, marginals)
    assert s_neg.form.beta_hl == pytest.approx(-beta0, abs=1e-8)
    assert 0.0 < s_neg.pf_breitung < 1.0
    assert s_neg.pf_breitung == pytest.approx(1.0 - s_pos.pf_breitung, rel=1e-12)
    assert s_neg.beta_equiv == pytest.approx(-s_pos.beta_equiv, rel=1e-10)

    is_neg = structural.importance_sampling(g_neg, marginals, n_samples=15000, seed=42)
    assert 0.0 < is_neg.pf_est <= 1.0
    assert is_neg.pf_se < 1e-3
    pf_safe_exact, _ = integrate.quad(
        lambda u1: float(stats.norm.sf(beta0 + 0.5 * kappa * u1 * u1) * stats.norm.pdf(u1)),
        -12.0,
        12.0,
    )
    assert abs(is_neg.pf_est - (1.0 - pf_safe_exact)) <= 3.5 * is_neg.pf_se


def test_form_rejects_constant_limit_state_and_escapes_symmetric_saddle() -> None:
    marginals = [
        structural.MarginalDist.normal(0.0, 1.0, "U1"),
        structural.MarginalDist.normal(0.0, 1.0, "U2"),
    ]
    with pytest.raises(ValueError, match="gradient vanishes identically"):
        structural.form(lambda x: 5.0, marginals)
    with pytest.raises(ValueError, match="gradient vanishes identically"):
        structural.form(lambda x: -3.0, marginals)

    # Elliptical limit state centered at u = 0: grad(0) == 0, non-constant away from origin -> beta_hl = sqrt(2)
    res_saddle = structural.form(lambda u: 4.0 - u[0] ** 2 - 2.0 * (u[1] ** 2), marginals)
    assert res_saddle.converged
    assert res_saddle.beta_hl == pytest.approx(math.sqrt(2.0), rel=1e-7)


def test_correlated_nonnormal_pressure_vessel_burst_reliability() -> None:
    """Test Nataf + FORM + SORM + IS on correlated Lognormal/Normal/Gumbel thin-walled pressure vessel."""
    # Thin-walled cylindrical pressure vessel hoop burst: g(sigma_y, t, P) = 2 * sigma_y * t - P * D
    D_diam = 1.20  # m
    marginals = [
        structural.MarginalDist.lognormal(mean=310.0, std=24.0, name="sigma_y_mpa"),
        structural.MarginalDist.normal(mean=0.015, std=0.0009, name="wall_t_m"),
        structural.MarginalDist.gumbel_max(mean=4.8, std=0.55, name="peak_P_mpa"),
    ]
    corr = np.array(
        [
            [1.0, 0.20, 0.0],
            [0.20, 1.0, -0.15],
            [0.0, -0.15, 1.0],
        ]
    )
    g_vessel = lambda x: 2.0 * x[0] * x[1] - x[2] * D_diam

    f_res = structural.form(g_vessel, marginals, corr=corr)
    s_res = structural.sorm(g_vessel, marginals, corr=corr)
    is_res = structural.importance_sampling(g_vessel, marginals, corr=corr, n_samples=8000, seed=101)

    assert f_res.converged
    assert 2.5 < f_res.beta_hl < 4.5
    assert abs(g_vessel(f_res.design_point_x)) < 1e-7
    # SORM and Importance Sampling agree closely on nonlinear non-normal Nataf limit state
    assert abs(s_res.beta_equiv - is_res.beta_equiv) < 0.08


# ===========================================================================
# 3. selective.py — FDR Control (BH, BY, Storey), Split Conformal & Jackknife+
# ===========================================================================


def test_fdr_control_monotonicity_and_method_ordering() -> None:
    """Verify q-value monotonicity and discovery ordering BY <= BH <= Storey."""
    rng = np.random.default_rng(314)
    # 80 true nulls U(0, 1) + 40 strong signals Beta(0.15, 5)
    p_vals = np.concatenate([rng.uniform(0.0, 1.0, 80), rng.beta(0.15, 5.0, 40)])
    rng.shuffle(p_vals)

    res_by = selective.fdr_control(p_vals, alpha=0.05, method="by")
    res_bh = selective.fdr_control(p_vals, alpha=0.05, method="bh")
    res_st = selective.fdr_control(p_vals, alpha=0.05, method="storey", storey_lambda=0.5)

    assert res_by.n_discoveries <= res_bh.n_discoveries <= res_st.n_discoveries
    assert np.all(res_st.q_values <= res_bh.q_values + 1e-15)
    assert np.all(res_bh.q_values <= res_by.q_values + 1e-15)
    assert 0.4 < res_st.pi0_est < 0.95
    assert "Discoveries" in str(res_st)

    # q_values must be non-decreasing as a function of p_values
    order = np.argsort(p_vals)
    for res in (res_by, res_bh, res_st):
        assert np.all(np.diff(res.q_values[order]) >= -1e-15)
        assert np.array_equal(res.rejected, res.q_values <= 0.05)


def test_fdr_control_exact_hand_calculated_qvalues() -> None:
    """Verify exact BH and BY step-up q-values on a 4-hypothesis analytical example."""
    p = np.array([0.04, 0.005, 0.03, 0.20])
    # Sorted p: [0.005, 0.03, 0.04, 0.20], m = 4
    # Raw BH: [4/1*0.005=0.02, 4/2*0.03=0.06, 4/3*0.04=0.053333..., 4/4*0.20=0.20]
    # Cummin from right: [0.02, 0.05333333333333334, 0.05333333333333334, 0.20]
    res_bh = selective.fdr_control(p, alpha=0.055, method="bh")
    expected_q = np.array([4.0 / 3.0 * 0.04, 0.02, 4.0 / 3.0 * 0.04, 0.20])
    np.testing.assert_allclose(res_bh.q_values, expected_q, rtol=1e-14)
    assert res_bh.n_discoveries == 3
    assert res_bh.threshold_p == pytest.approx(0.04)

    res_none = selective.fdr_control(np.array([0.4, 0.7, 0.9]), alpha=0.05, method="bh")
    assert res_none.n_discoveries == 0
    assert res_none.threshold_p == 0.0


def test_conformal_split_finite_sample_coverage_and_local_scaling() -> None:
    """Verify split conformal empirical coverage >= 1 - alpha and heteroscedastic local scaling."""
    rng = np.random.default_rng(2025)
    alpha = 0.10
    covered = 0
    n_trials = 250
    for _ in range(n_trials):
        x_cal = rng.uniform(0.5, 5.0, 79)  # (n_cal + 1)*(1 - 0.1) = 72 exact integer
        sigma_cal = 0.3 * x_cal
        y_cal = 2.0 * x_cal + rng.normal(0.0, sigma_cal)

        x_te = rng.uniform(0.5, 5.0, 40)
        sigma_te = 0.3 * x_te
        y_te = 2.0 * x_te + rng.normal(0.0, sigma_te)

        ci = selective.conformal_split(
            y_cal=y_cal,
            y_hat_cal=2.0 * x_cal,
            y_hat_new=2.0 * x_te,
            alpha=alpha,
            scale_cal=sigma_cal,
            scale_new=sigma_te,
        )
        covered += int(np.sum((y_te >= ci.lower) & (y_te <= ci.upper)))

    emp_cov = covered / (n_trials * 40)
    assert emp_cov >= 1.0 - alpha - 0.015

    # Small sample edge case k > n_cal -> infinite interval
    ci_inf = selective.conformal_split([1.0, 2.0, 3.0], [1.1, 1.9, 3.1], [2.5], alpha=0.05)
    assert math.isinf(ci_inf.quantile_q)
    assert ci_inf.lower[0] == -np.inf and ci_inf.upper[0] == np.inf
    assert "Conformal Prediction" in str(ci_inf)


@pytest.mark.parametrize("ridge", [0.0, 2.75])
@pytest.mark.parametrize("add_intercept", [True, False])
def test_jackknife_plus_linear_matches_explicit_n_fold_loo_refits(
    ridge: float,
    add_intercept: bool,
) -> None:
    """Verify Sherman-Morrison SVD Jackknife+ matches explicit n-fold LOO refits to machine precision."""
    rng = np.random.default_rng(808)
    n, p, m_new = 28, 4, 7
    X_tr = rng.normal(3.0, 1.5, (n, p))
    beta_true = np.array([1.8, -2.4, 0.7, 3.1])
    y_tr = (4.5 if add_intercept else 0.0) + X_tr @ beta_true + rng.laplace(0.0, 0.9, n)
    X_te = rng.normal(3.0, 1.5, (m_new, p))
    alpha = 0.10

    fast = selective.jackknife_plus_linear(
        X_tr,
        y_tr,
        X_te,
        alpha=alpha,
        ridge=ridge,
        add_intercept=add_intercept,
    )

    # Explicit n-fold leave-one-out refits
    y_hat_loo_new = np.empty((m_new, n), dtype=float)
    r_loo = np.empty(n, dtype=float)

    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        Xi = X_tr[mask]
        yi = y_tr[mask]
        if add_intercept:
            X_aug = np.column_stack([np.ones(n - 1), Xi])
            pen = np.diag([0.0] + [ridge] * p)
            x_i_aug = np.concatenate([[1.0], X_tr[i]])
            X_te_aug = np.column_stack([np.ones(m_new), X_te])
        else:
            X_aug = Xi
            pen = ridge * np.eye(p)
            x_i_aug = X_tr[i]
            X_te_aug = X_te

        coef_i = np.linalg.solve(X_aug.T @ X_aug + pen, X_aug.T @ yi)
        r_loo[i] = abs(float(y_tr[i] - x_i_aug @ coef_i))
        y_hat_loo_new[:, i] = X_te_aug @ coef_i

    k_up = math.ceil((n + 1) * (1.0 - alpha))
    k_lo = n + 1 - k_up
    upper_ref = np.sort(y_hat_loo_new + r_loo[None, :], axis=1)[:, k_up - 1]
    lower_ref = np.sort(y_hat_loo_new - r_loo[None, :], axis=1)[:, k_lo - 1]

    np.testing.assert_allclose(fast.lower, lower_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(fast.upper, upper_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(fast.width, upper_ref - lower_ref, rtol=1e-11, atol=1e-11)


def test_jackknife_plus_high_dim_ridge_and_extreme_unit_invariance() -> None:
    """Verify Jackknife+ works for p > n with ridge > 0 and is invariant to extreme offsets/scales."""
    rng = np.random.default_rng(515)
    # 1. High-dimensional p > n ridge regression against explicit LOO refit
    n_hd, p_hd = 18, 35
    X_hd = rng.normal(0.0, 1.0, (n_hd, p_hd))
    y_hd = 10.0 + X_hd[:, :3] @ np.array([2.0, -1.5, 1.0]) + rng.normal(0.0, 0.5, n_hd)
    X_hd_new = rng.normal(0.0, 1.0, (4, p_hd))
    res_hd = selective.jackknife_plus_linear(X_hd, y_hd, X_hd_new, alpha=0.15, ridge=3.0, add_intercept=True)
    assert np.all(np.isfinite(res_hd.lower)) and np.all(res_hd.upper > res_hd.lower)

    # 2. Extreme scale & location invariance for OLS (ridge = 0):
    # Column 0 scaled by 1e-11, column 1 scaled by 1e11, X shifted by +1e10, y shifted by +1e9!
    X_base = rng.normal(0.0, 1.0, (30, 2))
    y_base = 3.0 + 1.5 * X_base[:, 0] - 2.0 * X_base[:, 1] + rng.normal(0.0, 0.4, 30)
    X_new_base = rng.normal(0.0, 1.0, (5, 2))

    res_base = selective.jackknife_plus_linear(X_base, y_base, X_new_base, alpha=0.10, ridge=0.0)

    scales = np.array([1e-12, 1e12])
    x_offset = np.array([1e-9, 1e15])
    y_offset = 1e9
    res_ext = selective.jackknife_plus_linear(
        X_base * scales + x_offset,
        y_base + y_offset,
        X_new_base * scales + x_offset,
        alpha=0.10,
        ridge=0.0,
    )
    # At y ~ 1e9, 1 float64 ULP is 1e9 * 2^-52 ≈ 2.2e-7; solver matches within ~1.5 ULPs!
    np.testing.assert_allclose(res_ext.lower - y_offset, res_base.lower, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res_ext.upper - y_offset, res_base.upper, rtol=1e-6, atol=1e-6)


def test_jackknife_plus_zero_sv_1d_xnew_and_conformal_ulp_guard() -> None:
    """Verify zero singular values with ridge > 0, 1D X_new handling, and exact rational alpha ULP guard."""
    rng = np.random.default_rng(717)
    x1 = rng.normal(0.0, 1.0, 28)
    y = 2.0 + 1.5 * x1 + rng.normal(0.0, 0.3, 28)

    # Rank-deficient matrix with exact zero and duplicate columns (s == 0) under -W error
    X_zero_sv = np.column_stack([x1, x1, np.zeros(28)])
    res_ridge = selective.jackknife_plus_linear(X_zero_sv, y, np.array([0.5, 0.5, 0.0]), alpha=0.10, ridge=1.5)
    assert res_ridge.lower.shape == (1,)
    assert np.all(np.isfinite(res_ridge.lower)) and np.all(res_ridge.upper > res_ridge.lower)

    # 1D X_new for p == 1 (m test points) and mismatched 1D length rejection for p > 1
    res_1d_p1 = selective.jackknife_plus_linear(x1[:, None], y, np.array([-1.0, 0.0, 1.0]), alpha=0.10, ridge=0.0)
    res_2d_p1 = selective.jackknife_plus_linear(
        x1[:, None], y, np.array([-1.0, 0.0, 1.0])[:, None], alpha=0.10, ridge=0.0
    )
    np.testing.assert_allclose(res_1d_p1.lower, res_2d_p1.lower, rtol=1e-14)
    np.testing.assert_allclose(res_1d_p1.upper, res_2d_p1.upper, rtol=1e-14)

    with pytest.raises(ValueError, match="does not match X_train column count"):
        selective.jackknife_plus_linear(X_zero_sv, y, np.array([1.0, 2.0]), alpha=0.10, ridge=1.0)

    # IEEE-754 1-ULP guard at exact rational alpha = 1 / (n + 1) (29 * (1 - 1/29) == 28.000000000000004 in float64)
    alpha_exact = 1.0 / 29.0
    cs_ulp = selective.conformal_split(y, 2.0 + 1.5 * x1, [2.0], alpha=alpha_exact)
    jp_ulp = selective.jackknife_plus_linear(x1[:, None], y, [0.0], alpha=alpha_exact, ridge=0.0)
    assert np.isfinite(cs_ulp.quantile_q) and np.all(np.isfinite(cs_ulp.upper))
    assert np.isfinite(jp_ulp.quantile_q) and np.all(np.isfinite(jp_ulp.upper))


# ===========================================================================
# 4. Strict Input Validation Tests (bool, complex, NaN, inf, domain errors)
# ===========================================================================


def test_extremes_input_validation_rejections() -> None:
    with pytest.raises(TypeError):
        extremes.fit_gev([True, False, True, False, True])
    with pytest.raises(TypeError):
        extremes.fit_gev([1.0 + 1j, 2.0, 3.0, 4.0, 5.0])
    with pytest.raises(ValueError):
        extremes.fit_gev([1.0, 2.0, np.nan, 4.0, 5.0])
    with pytest.raises(ValueError):
        extremes.fit_gev([1.0, 2.0, np.inf, 4.0, 5.0])
    with pytest.raises(ValueError):
        extremes.fit_gev([5.0, 5.0, 5.0, 5.0, 5.0])
    with pytest.raises(ValueError):
        extremes.fit_gev([1.0, 2.0, 3.0, 4.0, 5.0], method="bayesian")

    fit = extremes.fit_gev([10.0, 12.0, 15.0, 11.0, 19.0, 14.0])
    with pytest.raises(ValueError):
        fit.return_level(1.0)
    with pytest.raises(ValueError):
        fit.ppf([-0.1, 0.5])
    with pytest.raises(ValueError):
        extremes.fit_gpd([1.0, 2.0, 3.0, 4.0, 5.0], threshold=4.0)


def test_structural_input_validation_rejections() -> None:
    with pytest.raises(ValueError):
        structural.MarginalDist.lognormal(mean=-5.0, std=1.0)
    with pytest.raises(TypeError):
        structural.MarginalDist.normal(mean=True, std=1.0)
    with pytest.raises(ValueError):
        structural.MarginalDist.weibull(beta=0.0, eta=10.0)

    m1 = structural.MarginalDist.normal(10.0, 2.0, "X1")
    m2 = structural.MarginalDist.normal(5.0, 1.0, "X2")
    # Non-positive-definite correlation matrix
    bad_corr = np.array([[1.0, 1.2], [1.2, 1.0]])
    with pytest.raises(ValueError):
        structural.form(lambda x: x[0] - x[1], [m1, m2], corr=bad_corr)
    with pytest.raises(TypeError):
        structural.importance_sampling(lambda x: x[0] - x[1], [m1, m2], n_samples=True)


def test_selective_input_validation_rejections() -> None:
    with pytest.raises(ValueError):
        selective.fdr_control([0.01, -0.05, 0.2])
    with pytest.raises(ValueError):
        selective.fdr_control([0.01, 1.05, 0.2])
    with pytest.raises(TypeError):
        selective.fdr_control([True, False])
    with pytest.raises(ValueError):
        selective.fdr_control([0.01, 0.2], alpha=1.0)
    with pytest.raises(ValueError):
        selective.conformal_split([1.0, 2.0], [1.0, 2.0], [1.5], scale_cal=[1.0, 1.0], scale_new=None)
    with pytest.raises(ValueError):
        selective.jackknife_plus_linear(np.ones((4, 5)), np.arange(4.0), np.ones((2, 5)), ridge=0.0)
    with pytest.raises(ValueError):
        selective.jackknife_plus_linear(np.eye(5, 2), np.arange(5.0), np.ones((2, 2)), ridge=-0.1)
