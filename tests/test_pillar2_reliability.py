"""Rigorous verification tests for Pillar II reliability modules (censored, alt, degradation, repairable)."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from scipy import integrate, special, stats

import engstat_adv as esa
from engstat_adv import alt, censored, datasets, degradation, repairable

# =============================================================================
# 1. CENSORED DATA: fit_interval, turnbull, competing_risks
# =============================================================================


def test_fit_interval_reduces_to_exact_and_right_censored_lognorm():
    rng = np.random.default_rng(1234)
    true_t = np.exp(rng.normal(4.2, 0.55, size=60))
    censor_t = np.exp(rng.normal(4.6, 0.50, size=60))
    obs_t = np.minimum(true_t, censor_t)
    failed = true_t <= censor_t

    lower = obs_t.copy()
    upper = np.where(failed, obs_t, np.inf)

    fit_ic = censored.fit_interval(lower, upper, dist="lognorm")
    assert fit_ic.n_exact == int(np.sum(failed))
    assert fit_ic.n_right == int(np.sum(~failed))
    assert fit_ic.n_left == 0
    assert fit_ic.n_interval == 0
    assert np.isclose(fit_ic.params["median"], np.exp(fit_ic.params["mu_log"]), rtol=1e-12)

    fit_unc = censored.fit_interval(true_t, true_t, dist="lognorm")
    ln_t = np.log(true_t)
    assert np.isclose(fit_unc.params["mu_log"], np.mean(ln_t), rtol=1e-7)
    assert np.isclose(fit_unc.params["sigma_log"], np.std(ln_t, ddof=0), rtol=1e-6)


def test_fit_interval_reduces_to_right_censored_weibull_and_uncensored_scipy():
    rng = np.random.default_rng(2026)
    t_unc = stats.weibull_min.rvs(2.4, scale=150.0, size=80, random_state=rng)
    fit_w = censored.fit_interval(t_unc, t_unc, dist="weibull")
    c_sp, _, scale_sp = stats.weibull_min.fit(t_unc, floc=0.0)
    assert np.isclose(fit_w.params["beta"], c_sp, rtol=1e-4)
    assert np.isclose(fit_w.params["eta"], scale_sp, rtol=1e-4)

    cens = np.full_like(t_unc, 175.0)
    obs = np.minimum(t_unc, cens)
    d = t_unc <= cens
    fit_rc = censored.fit_interval(obs, np.where(d, obs, np.inf), dist="weibull")
    beta_hat = fit_rc.params["beta"]
    eta_closed = (np.sum(obs**beta_hat) / np.sum(d)) ** (1.0 / beta_hat)
    assert np.isclose(fit_rc.params["eta"], eta_closed, rtol=1e-6)


@pytest.mark.parametrize("dist_name", ["weibull", "lognorm"])
def test_fit_interval_scale_invariance_extreme_units(dist_name: str):
    lower = np.array([0.0, 0.0, 12.0, 25.0, 30.0, 48.0, 60.0, 75.0, 90.0, 110.0, 130.0, 150.0])
    upper = np.array([10.0, 18.0, 12.0, 40.0, 30.0, 70.0, 60.0, 95.0, np.inf, 140.0, np.inf, np.inf])

    f_base = censored.fit_interval(lower, upper, dist=dist_name)
    f_micro = censored.fit_interval(1e-6 * lower, 1e-6 * upper, dist=dist_name)
    f_mega = censored.fit_interval(1e6 * lower, 1e6 * upper, dist=dist_name)

    assert (f_base.n_exact, f_base.n_right, f_base.n_left, f_base.n_interval) == (3, 3, 2, 4)

    if dist_name == "weibull":
        assert np.isclose(f_micro.params["beta"], f_base.params["beta"], rtol=1e-7)
        assert np.isclose(f_mega.params["beta"], f_base.params["beta"], rtol=1e-7)
        assert np.isclose(f_micro.params["eta"], 1e-6 * f_base.params["eta"], rtol=1e-7)
        assert np.isclose(f_mega.params["eta"], 1e6 * f_base.params["eta"], rtol=1e-7)
    else:
        assert np.isclose(f_micro.params["sigma_log"], f_base.params["sigma_log"], rtol=1e-7)
        assert np.isclose(f_mega.params["sigma_log"], f_base.params["sigma_log"], rtol=1e-7)
        assert np.isclose(f_micro.params["median"], 1e-6 * f_base.params["median"], rtol=1e-7)
        assert np.isclose(f_mega.params["median"], 1e6 * f_base.params["median"], rtol=1e-7)

    b10_base = f_base.b_life(10.0)
    assert np.isclose(f_micro.b_life(10.0), 1e-6 * b10_base, rtol=1e-7)
    assert np.isclose(f_mega.b_life(10.0), 1e6 * b10_base, rtol=1e-7)

    ci_base = f_base.b_life_ci(10.0, conf=0.95)
    ci_micro = f_micro.b_life_ci(10.0, conf=0.95)
    assert ci_base[0] > 0.0 and ci_base[0] < b10_base < ci_base[1]
    assert np.allclose(ci_micro, (1e-6 * ci_base[0], 1e-6 * ci_base[1]), rtol=1e-6)

    grid = np.array([0.0, 25.0, 80.0, np.inf])
    surv_base = f_base.survival(grid)
    assert surv_base[0] == 1.0 and surv_base[-1] == 0.0
    assert np.allclose(f_mega.survival(1e6 * grid), surv_base, atol=1e-9)
    assert "Interval-Censored" in str(f_base)


@pytest.mark.parametrize("dist_name", ["weibull", "lognorm"])
def test_fit_interval_ultra_narrow_1e13_and_eager_where_overflow_safety(dist_name: str):
    rng = np.random.default_rng(9191)
    t_unc = np.exp(rng.normal(3.8, 0.48, size=55))
    f_exact = censored.fit_interval(t_unc, t_unc, dist=dist_name)
    f_narrow = censored.fit_interval(t_unc * (1.0 - 1e-13), t_unc * (1.0 + 1e-13), dist=dist_name)
    assert f_narrow.n_interval == t_unc.size
    for key in f_exact.params:
        assert f_narrow.params[key] == pytest.approx(f_exact.params[key], rel=1e-6)
        assert f_narrow.se[key] == pytest.approx(f_exact.se[key], rel=1e-3)

    # Direct extreme-argument check on _log_sev_cdf and _log_sev_cdf_diff under -W error
    w_ext = np.array([-1200.0, -750.0, -35.0, -1.0, 0.5, 10.0, 850.0, 1500.0])
    l_cdf = censored._log_sev_cdf(w_ext)
    assert np.all(np.isfinite(l_cdf))
    w_lo = np.array([-900.0, -30.0, -2.0, 0.0, 5.0])
    dw = np.array([1.0, 1e-13, 1e-13, 0.5, 900.0])
    l_diff = censored._log_sev_cdf_diff(w_lo, w_lo + dw, dw=dw)
    assert np.all(np.isfinite(l_diff))


def test_fit_interval_asymptotic_consistency_on_periodic_inspections():
    rng = np.random.default_rng(777)
    t_true = stats.weibull_min.rvs(3.0, scale=100.0, size=400, random_state=rng)
    # Periodic inspection schedule every 15 hours up to 150 hours
    grid = np.arange(0.0, 165.0, 15.0)
    idx = np.searchsorted(grid, t_true, side="left")
    lo = np.where(idx == 0, 0.0, np.where(idx >= grid.size, grid[-1], grid[np.minimum(idx - 1, grid.size - 1)]))
    hi = np.where(idx >= grid.size, np.inf, grid[np.minimum(idx, grid.size - 1)])

    fit = censored.fit_interval(lo, hi, dist="weibull")
    assert np.isclose(fit.params["beta"], 3.0, atol=0.35)
    assert np.isclose(fit.params["eta"], 100.0, atol=6.0)
    assert np.isclose(float(fit.survival(fit.b_life(10.0))), 0.90, atol=1e-12)


def test_turnbull_reduces_to_exact_kaplan_meier_with_ties_and_tail_censoring():
    times = np.array([2.0, 2.0, 4.0, 6.0, 6.0, 6.0, 8.0, 10.0])
    failed = np.array([True, False, True, True, True, False, True, False])
    lower = times
    upper = np.where(failed, times, np.inf)

    tb = censored.turnbull(lower, upper, tol=1e-12, max_iter=2000)
    assert tb.converged
    assert np.isclose(np.sum(tb.mass), 1.0, atol=1e-12)

    expected_times = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    expected_surv = np.array([1.0, 7.0 / 8.0, 35.0 / 48.0, 7.0 / 16.0, 7.0 / 32.0, 7.0 / 32.0])
    assert np.allclose(tb.time, expected_times)
    assert np.allclose(tb.survival, expected_surv, atol=1e-8)
    assert "Turnbull" in tb.summary()


def test_turnbull_disjoint_intervals_closed_form_masses():
    # 4 non-overlapping intervals with counts 1, 2, 1, 1 -> exact NPMLE masses [0.2, 0.4, 0.2, 0.2]
    lower = np.array([0.0, 2.0, 2.0, 5.0, 9.0])
    upper = np.array([1.0, 4.0, 4.0, 7.0, np.inf])
    tb = censored.turnbull(lower, upper, tol=1e-12)
    assert tb.converged
    assert tb.intervals.shape == (4, 2)
    assert np.allclose(tb.mass, np.array([0.2, 0.4, 0.2, 0.2]), atol=1e-10)


def test_turnbull_general_interval_censoring_properties():
    lower = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 6.0])
    upper = np.array([2.5, 3.5, 4.0, 7.0, 8.0, np.inf])
    tb = censored.turnbull(lower, upper, tol=1e-10)
    assert tb.converged
    assert tb.intervals.ndim == 2 and tb.intervals.shape[1] == 2
    assert np.all(tb.mass >= 0.0) and np.isclose(np.sum(tb.mass), 1.0)
    assert tb.time[0] == 0.0 and tb.survival[0] == 1.0
    assert np.all(np.diff(tb.time) > 0.0)
    assert np.all(np.diff(tb.survival) <= 1e-12)


def test_competing_risks_partition_of_unity_and_naive_km_upward_bias():
    times = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0])
    cause = np.array([1, 2, 0, 1, 2, 1, 0, 2, 1, 2, 1, 0])

    cr = censored.competing_risks(times, cause)
    assert cr.causes == [1, 2]
    assert cr.times[0] == 0.0

    total_prob = cr.overall_survival + cr.cif[1] + cr.cif[2]
    assert np.allclose(total_prob, 1.0, atol=1e-14)

    assert np.all(cr.naive_km_incidence[1] >= cr.cif[1] - 1e-15)
    assert np.all(cr.naive_km_incidence[2] >= cr.cif[2] - 1e-15)
    assert np.all(cr.naive_km_incidence[1][cr.times >= 3.0] > cr.cif[1][cr.times >= 3.0])
    assert np.all(cr.naive_km_incidence[2][cr.times >= 4.0] > cr.cif[2][cr.times >= 4.0])
    assert (cr.naive_km_incidence[1][-1] + cr.naive_km_incidence[2][-1] + cr.overall_survival[-1]) > 1.05
    assert "Competing Risks" in str(cr)


def test_competing_risks_three_modes_uncensored_reduces_to_empirical_proportions():
    # With zero right-censoring, Aalen-Johansen CIF_k(t) equals exact empirical sub-distribution P_n(T <= t, C == k)
    times = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    cause = np.array([1, 2, 3, 1, 2, 1, 3, 2, 1, 3])
    cr = censored.competing_risks(times, cause)
    assert cr.causes == [1, 2, 3]
    for k in (1, 2, 3):
        emp = np.array([np.mean((times <= t) & (cause == k)) for t in cr.times])
        assert np.allclose(cr.cif[k], emp, atol=1e-14)
    assert np.isclose(cr.overall_survival[-1], 0.0, atol=1e-14)


# =============================================================================
# 2. ACCELERATED LIFE TESTING: fit_arrhenius, fit_ipl, test_common_shape
# =============================================================================


def test_fit_arrhenius_nelson_insulation_lognorm():
    ins = datasets.load("nelson_insulation")
    fit_ln = alt.fit_arrhenius(ins["hours"], ins["temp_c"], ins["failed"], dist="lognorm")

    assert fit_ln.dist == "lognorm"
    assert fit_ln.beta is None
    assert fit_ln.activation_energy_ev > 0.5
    assert np.isclose(
        fit_ln.activation_energy_kj_mol / fit_ln.activation_energy_ev,
        96.48533212331002,
        rtol=1e-12,
    )
    assert fit_ln.max_temp_c == 220.0

    pred_130 = fit_ln.predict_use(130.0, p=10.0, conf=0.95)
    assert pred_130.median_life > 8064.0
    assert pred_130.b_life > 8064.0
    assert pred_130.b_life_ci[0] > 0.0
    assert pred_130.b_life_ci[0] < pred_130.b_life < pred_130.b_life_ci[1]
    assert pred_130.acceleration_factor > 10.0
    assert np.isclose(fit_ln.predict_use(130.0, p=50.0).b_life, pred_130.median_life, rtol=1e-12)
    assert np.isclose(fit_ln.predict_use(220.0).acceleration_factor, 1.0, rtol=1e-12)
    assert "Arrhenius ALT" in str(fit_ln) and "ALT Use-Stress" in str(pred_130)


def test_fit_arrhenius_nelson_insulation_weibull_and_ci_monotonicity():
    ins = datasets.load("nelson_insulation")
    fit_wb = alt.fit_arrhenius(ins["hours"], ins["temp_c"], ins["failed"], dist="weibull")
    assert fit_wb.beta is not None and fit_wb.beta > 1.5
    assert fit_wb.activation_energy_ev > 0.5

    pred_90 = fit_wb.predict_use(130.0, p=10.0, conf=0.90)
    pred_99 = fit_wb.predict_use(130.0, p=10.0, conf=0.99)
    assert pred_99.b_life_ci[0] < pred_90.b_life_ci[0] < pred_90.b_life < pred_90.b_life_ci[1] < pred_99.b_life_ci[1]
    pred_50 = fit_wb.predict_use(130.0, p=50.0)
    assert np.isclose(pred_50.b_life, pred_50.median_life, rtol=1e-12)


def test_fit_arrhenius_scale_invariance_time_units():
    ins = datasets.load("nelson_insulation")
    fit_h = alt.fit_arrhenius(ins["hours"], ins["temp_c"], ins["failed"], dist="lognorm")
    fit_s = alt.fit_arrhenius(3600.0 * ins["hours"], ins["temp_c"], ins["failed"], dist="lognorm")
    assert np.isclose(fit_h.gamma1, fit_s.gamma1, rtol=1e-9)
    assert np.isclose(fit_h.activation_energy_ev, fit_s.activation_energy_ev, rtol=1e-9)
    assert np.isclose(fit_s.gamma0, fit_h.gamma0 + np.log(3600.0), rtol=1e-9)
    assert np.isclose(fit_s.predict_use(130.0).b_life, 3600.0 * fit_h.predict_use(130.0).b_life, rtol=1e-8)


def test_fit_ipl_recovery_and_predictions():
    rng = np.random.default_rng(9876)
    stresses = np.repeat([15.0, 25.0, 40.0, 60.0], 25)
    gamma0_true = 14.5
    n_true = 2.8
    beta_true = 2.5
    sigma_true = 1.0 / beta_true

    w = np.log(rng.exponential(1.0, size=stresses.size))
    ln_t = gamma0_true - n_true * np.log(stresses) + sigma_true * w
    t_true = np.exp(ln_t)
    censor = np.exp(gamma0_true - n_true * np.log(stresses) + 0.45)
    hours = np.minimum(t_true, censor)
    failed = t_true <= censor

    fit = alt.fit_ipl(hours, stresses, failed, dist="weibull")
    assert np.isclose(fit.power_n, n_true, atol=0.35)
    assert np.isclose(fit.gamma0, gamma0_true, atol=1.2)
    assert fit.beta is not None and np.isclose(fit.beta, beta_true, atol=0.5)

    pred = fit.predict_use(8.0, p=10.0, conf=0.95)
    assert np.isclose(pred.acceleration_factor, (60.0 / 8.0) ** fit.power_n, rtol=1e-10)
    assert pred.b_life_ci[0] > 0.0 and pred.b_life_ci[0] < pred.b_life < pred.b_life_ci[1]
    assert np.isclose(fit.predict_use(8.0, p=50.0).b_life, pred.median_life, rtol=1e-12)
    assert "Inverse Power Law" in str(fit)


def test_common_shape_lrt_homogeneous_nelson_insulation():
    ins = datasets.load("nelson_insulation")
    res_ins = alt.test_common_shape(ins["hours"], ins["temp_c"], ins["failed"], dist="lognorm")
    assert np.array_equal(res_ins.stress_levels, np.array([170.0, 190.0, 220.0]))
    assert res_ins.df == 2
    assert res_ins.lrt_stat >= 0.0
    assert 0.0 <= res_ins.p_value <= 1.0


def test_common_shape_lrt_rejects_heterogeneous_weibull_shapes():
    rng = np.random.default_rng(31415)
    t_low = stats.weibull_min.rvs(1.1, scale=500.0, size=45, random_state=rng)
    t_high = stats.weibull_min.rvs(5.0, scale=80.0, size=45, random_state=rng)
    hrs = np.concatenate([t_low, t_high])
    st = np.concatenate([np.full(45, 10.0), np.full(45, 20.0)])
    fl = np.ones(90, dtype=int)

    res_het = alt.test_common_shape(hrs, st, fl, dist="weibull")
    assert res_het.df == 1
    assert res_het.p_value < 1e-4
    assert res_het.group_shapes[0] < res_het.pooled_shape < res_het.group_shapes[1]
    assert "Shape-Invariance LRT" in str(res_het)


# =============================================================================
# 3. DEGRADATION PROCESSES: fit_wiener, fit_gamma_process, conditional RUL
# =============================================================================


def test_fit_wiener_inverse_gaussian_moments_and_scipy_match():
    rng = np.random.default_rng(4242)
    drift_true = 0.08
    sigma_true = 0.16
    threshold = 12.0

    times_all, vals_all, uids_all = [], [], []
    grid_t = np.linspace(0.0, 100.0, 21)
    for uid in range(1, 21):
        dt = np.diff(grid_t)
        inc = rng.normal(drift_true * dt, sigma_true * np.sqrt(dt))
        y = np.concatenate([[0.0], np.cumsum(inc)])
        perm = rng.permutation(grid_t.size)
        times_all.append(grid_t[perm])
        vals_all.append(y[perm])
        uids_all.append(np.full(grid_t.size, f"U{uid}"))

    fit = degradation.fit_wiener(
        np.concatenate(times_all),
        np.concatenate(vals_all),
        np.concatenate(uids_all),
        threshold=threshold,
    )
    assert fit.n_increments == 400
    assert np.isclose(fit.drift, drift_true, atol=0.015)
    assert np.isclose(fit.sigma_b, sigma_true, atol=0.015)
    assert np.isclose(fit.mttf, threshold / fit.drift, rtol=1e-12)

    lam = (threshold**2) / (fit.sigma_b**2)
    mu_sp = (fit.sigma_b**2) / (fit.drift * threshold)
    ig_dist = stats.invgauss(mu=mu_sp, scale=lam)

    t_eval = np.linspace(40.0, 320.0, 50)
    assert np.allclose(fit.fpt_cdf(t_eval), ig_dist.cdf(t_eval), rtol=1e-12, atol=1e-12)
    assert np.allclose(fit.fpt_pdf(t_eval), ig_dist.pdf(t_eval), rtol=1e-12, atol=1e-12)
    assert np.isclose(fit.b_life(10.0), ig_dist.ppf(0.10), rtol=1e-11)
    assert float(fit.fpt_cdf(0.0)) == 0.0 and float(fit.fpt_pdf(0.0)) == 0.0

    mean_quad, _ = integrate.quad(lambda x: x * float(fit.fpt_pdf(x)), 0.0, 1200.0, epsrel=1e-10)
    var_quad, _ = integrate.quad(
        lambda x: ((x - fit.mttf) ** 2) * float(fit.fpt_pdf(x)), 0.0, 1200.0, epsrel=1e-10
    )
    assert np.isclose(mean_quad, threshold / fit.drift, rtol=1e-8)
    assert np.isclose(var_quad, threshold * (fit.sigma_b**2) / (fit.drift**3), rtol=1e-7)
    assert "Wiener Degradation" in str(fit)


def test_wiener_high_peclet_overflow_safety():
    high_peclet = degradation.WienerDegradationFit(
        drift=2.0,
        sigma_b=0.1,
        drift_se=0.01,
        sigma_b_se=0.005,
        threshold=10.0,
        mttf=5.0,
        n_increments=100,
        loglik=0.0,
    )
    cdf_hp = high_peclet.fpt_cdf(np.array([0.0, 4.5, 5.0, 5.5, np.inf]))
    assert np.all(np.isfinite(cdf_hp))
    assert cdf_hp[0] == 0.0 and 0.45 < cdf_hp[2] < 0.55 and cdf_hp[-1] == 1.0


def test_fit_gamma_process_battery_dataset_and_scale_invariance():
    bat = datasets.load("battery_degradation")
    fit = degradation.fit_gamma_process(
        bat["cycles"],
        bat["capacity_loss_pct"],
        bat["cell_id"],
        threshold=20.0,
    )
    assert fit.n_increments == 160
    assert np.isclose(fit.shape_rate, 0.11, rtol=0.22)
    assert np.isclose(fit.scale_beta, 0.30, rtol=0.22)
    assert np.isclose(fit.mean_rate, fit.shape_rate * fit.scale_beta, rtol=1e-12)
    assert 500.0 < fit.b_life(50.0) < 700.0
    assert np.isclose(float(fit.fpt_cdf(fit.b_life(10.0))), 0.10, atol=1e-11)
    assert float(fit.fpt_cdf(0.0)) == 0.0 and float(fit.fpt_cdf(np.inf)) == 1.0

    fit_scaled = degradation.fit_gamma_process(
        1e-6 * bat["cycles"],
        1e6 * bat["capacity_loss_pct"],
        bat["cell_id"],
        threshold=1e6 * 20.0,
    )
    assert np.isclose(fit_scaled.shape_rate, 1e6 * fit.shape_rate, rtol=1e-7)
    assert np.isclose(fit_scaled.scale_beta, 1e6 * fit.scale_beta, rtol=1e-7)
    assert np.isclose(fit_scaled.b_life(10.0), 1e-6 * fit.b_life(10.0), rtol=1e-7)
    assert "Gamma Degradation" in str(fit)


@pytest.mark.parametrize("proc", ["wiener", "gamma"])
def test_conditional_rul_narrowing_as_degradation_approaches_threshold(proc: str):
    bat = datasets.load("battery_degradation")
    if proc == "gamma":
        model = degradation.fit_gamma_process(bat["cycles"], bat["capacity_loss_pct"], bat["cell_id"], threshold=20.0)
    else:
        model = degradation.fit_wiener(bat["cycles"], bat["capacity_loss_pct"], bat["cell_id"], threshold=20.0)

    rul_early = model.update_rul(current_time=100.0, current_deg=3.5, conf=0.95)
    rul_mid = model.update_rul(current_time=300.0, current_deg=11.0, conf=0.95)
    rul_late = model.update_rul(current_time=450.0, current_deg=17.5, conf=0.95)

    assert np.isclose(rul_early.remaining_distance, 16.5)
    assert np.isclose(rul_late.remaining_distance, 2.5)
    assert rul_early.mean_rul > rul_mid.mean_rul > rul_late.mean_rul > 0.0

    w_early = rul_early.ci[1] - rul_early.ci[0]
    w_mid = rul_mid.ci[1] - rul_mid.ci[0]
    w_late = rul_late.ci[1] - rul_late.ci[0]
    assert w_early > w_mid > w_late > 0.0
    assert rul_late.ci[0] < rul_late.median_rul < rul_late.ci[1]

    area = float(np.trapezoid(rul_mid.rul_pdf, rul_mid.rul_grid))
    assert 0.99 < area <= 1.005
    assert "Remaining Useful Life" in str(rul_mid)


# =============================================================================
# 4. REPAIRABLE SYSTEMS: laplace_trend_test, crow_amsaa, mcf
# =============================================================================


def test_uss_halfbeak_crow_amsaa_benchmark():
    hb = datasets.load("uss_halfbeak")
    nhpp = repairable.crow_amsaa(hb["hours"])
    nhpp_kh = repairable.crow_amsaa(hb["hours_kh"])

    assert nhpp.n_events == 71
    assert not nhpp.time_truncated
    assert nhpp.beta > 2.5
    assert np.isclose(nhpp.beta, 2.67491123, atol=1e-5)
    assert nhpp.beta_ci[0] > 2.0 and nhpp.beta_ci[0] < nhpp.beta < nhpp.beta_ci[1]

    assert np.isclose(nhpp.beta, nhpp_kh.beta, rtol=1e-12)
    assert np.isclose(nhpp.eta, 1000.0 * nhpp_kh.eta, rtol=1e-12)
    assert np.isclose(float(nhpp.mean_cumulative(nhpp.end_time)), 71.0, rtol=1e-12)
    assert float(nhpp.mean_cumulative(0.0)) == 0.0
    assert np.isclose(float(nhpp.intensity(nhpp.end_time)), nhpp.intensity_at_end, rtol=1e-12)
    assert np.isclose(nhpp.mtbf_instantaneous, 1.0 / nhpp.intensity_at_end, rtol=1e-12)
    assert "Crow-AMSAA" in str(nhpp)


def test_uss_halfbeak_optimal_overhaul_and_laplace_trend():
    hb = datasets.load("uss_halfbeak")
    nhpp = repairable.crow_amsaa(hb["hours"])
    c_ov, c_mr = 45000.0, 1800.0
    t_opt = nhpp.optimal_overhaul_time(c_ov, c_mr)
    g_opt = (c_ov + c_mr * float(nhpp.mean_cumulative(t_opt))) / t_opt
    for factor in (0.85, 0.99, 1.01, 1.15):
        t_alt = factor * t_opt
        g_alt = (c_ov + c_mr * float(nhpp.mean_cumulative(t_alt))) / t_alt
        assert g_alt > g_opt

    lap = repairable.laplace_trend_test(hb["hours"])
    lap_kh = repairable.laplace_trend_test(hb["hours_kh"])
    assert lap.z_stat > 6.0
    assert lap.p_value < 1e-6
    assert lap.trend == "deteriorating"
    assert np.isclose(lap.z_stat, lap_kh.z_stat, rtol=1e-12)
    assert "Laplace" in str(lap)


def test_laplace_and_crow_amsaa_time_truncated_and_improving_regime():
    events = np.array([4.0, 12.0, 28.0, 65.0, 130.0, 260.0, 510.0])
    lap = repairable.laplace_trend_test(events, end_time=1000.0)
    expected_z = (np.mean(events) - 500.0) / (1000.0 / np.sqrt(12.0 * 7.0))
    assert np.isclose(lap.z_stat, expected_z, rtol=1e-12)
    assert lap.trend == "improving"

    fit = repairable.crow_amsaa(events, end_time=1000.0, conf=0.90)
    assert fit.time_truncated
    assert fit.beta < 1.0
    sum_log = np.sum(np.log(1000.0 / events))
    assert np.isclose(fit.beta_ci[0], stats.chi2.ppf(0.05, df=14) / (2.0 * sum_log), rtol=1e-12)
    assert np.isclose(fit.beta_ci[1], stats.chi2.ppf(0.95, df=14) / (2.0 * sum_log), rtol=1e-12)
    with pytest.raises(ValueError, match="beta > 1"):
        fit.optimal_overhaul_time(1000.0, 100.0)

    even = np.array([100.0, 300.0, 500.0, 700.0, 900.0])
    lap_stat = repairable.laplace_trend_test(even, end_time=1000.0)
    assert np.isclose(lap_stat.z_stat, 0.0, atol=1e-12)
    assert lap_stat.trend == "stationary"


def test_mcf_equal_censoring_reduces_to_events_over_k_and_positive_log_cis():
    sys_events = [
        np.array([10.0, 25.0, 40.0]),
        np.array([15.0, 25.0]),
        np.array([], dtype=float),
        np.array([10.0, 50.0, 80.0, 95.0]),
    ]
    censor = np.array([100.0, 100.0, 100.0, 100.0])
    res = repairable.mcf(sys_events, censor, conf=0.95)

    all_ev = np.sort(np.concatenate([e for e in sys_events if e.size > 0]))
    uniq_t = np.unique(all_ev)
    expected_mcf = np.array([np.sum(all_ev <= t) / 4.0 for t in uniq_t])

    assert np.allclose(res.times, uniq_t)
    assert np.array_equal(res.n_at_risk, np.full(uniq_t.size, 4))
    assert np.allclose(res.mcf, expected_mcf, rtol=1e-12)
    assert np.all(res.ci_low > 0.0)
    assert np.all(res.ci_low <= res.mcf) and np.all(res.mcf <= res.ci_high)

    n_per_sys = np.array([3.0, 2.0, 0.0, 4.0])
    expected_se_end = np.sqrt(np.sum((n_per_sys - np.mean(n_per_sys)) ** 2) / 16.0)
    assert np.isclose(res.se[-1], expected_se_end, rtol=1e-12)
    assert "Mean Cumulative Function" in str(res)


def test_mcf_staggered_censoring_risk_sets():
    sys_events = [
        np.array([5.0, 15.0]),
        np.array([5.0, 20.0, 35.0]),
        np.array([15.0, 30.0, 45.0, 48.0]),
    ]
    censor = np.array([18.0, 36.0, 50.0])
    res = repairable.mcf(sys_events, censor)
    assert np.array_equal(res.n_at_risk, np.array([3, 3, 2, 2, 2, 1, 1]))
    expected_jumps = np.array([2.0 / 3.0, 2.0 / 3.0, 1.0 / 2.0, 1.0 / 2.0, 1.0 / 2.0, 1.0 / 1.0, 1.0 / 1.0])
    assert np.allclose(res.mcf, np.cumsum(expected_jumps), rtol=1e-12)
    # Single-survivor tail steps (n_at_risk == 1) add Poisson jump variance so SE grows strictly
    assert res.se[-2] > res.se[-3]
    assert res.se[-1] > res.se[-2]
    assert np.all(res.ci_high > res.ci_low)
    assert np.all(res.ci_low > 0.0)

    # Edge case where n_at_risk == 1 for all failure times (system 1 censored early with 0 events)
    res_single_tail = repairable.mcf([np.array([], dtype=float), np.array([10.0, 20.0, 30.0])], [5.0, 40.0])
    assert np.array_equal(res_single_tail.n_at_risk, np.array([1, 1, 1]))
    assert np.allclose(res_single_tail.se, np.sqrt([1.0, 2.0, 3.0]), rtol=1e-12)
    assert np.all(res_single_tail.ci_high > res_single_tail.ci_low)


def test_crow_amsaa_beta_unbiased_tied_terminal_and_laplace_min_n():
    assert repairable.CrowAMSAAResult is repairable.CrowAMSAAFit
    # Tied terminal failures t == T contribute 0 to sum_log while m counts all events <= T
    t_tied = np.array([10.0, 40.0, 100.0, 100.0])
    sum_log = float(np.log(100.0 / 10.0) + np.log(100.0 / 40.0))
    fit_ft = repairable.crow_amsaa(t_tied)
    assert fit_ft.n_events == 4
    assert fit_ft.beta == pytest.approx(4.0 / sum_log, rel=1e-13)
    assert fit_ft.beta_unbiased == pytest.approx(2.0 / sum_log, rel=1e-13)

    fit_tt = repairable.crow_amsaa(t_tied, end_time=100.0)
    assert fit_tt.beta_unbiased == pytest.approx(3.0 / sum_log, rel=1e-13)

    fit_m2_ft = repairable.crow_amsaa([10.0, 50.0])
    assert np.isnan(fit_m2_ft.beta_unbiased)
    fit_m2_tt = repairable.crow_amsaa([10.0, 50.0], end_time=80.0)
    assert np.isfinite(fit_m2_tt.beta_unbiased)

    # Failure-truncated Laplace requires m >= 3; time-truncated accepts m >= 2
    with pytest.raises(ValueError, match="at least 3"):
        repairable.laplace_trend_test([10.0, 25.0])
    lap_m2_tt = repairable.laplace_trend_test([10.0, 25.0], end_time=50.0)
    assert lap_m2_tt.n_events == 2


# =============================================================================
# 5. STRICT INPUT VALIDATION & RUNTIME DEPENDENCY HYGIENE
# =============================================================================


def test_censored_input_validation_rejections():
    with pytest.raises(TypeError):
        censored.fit_interval([True, False], [1.0, 2.0])
    with pytest.raises(TypeError):
        censored.fit_interval([1.0, 2.0], [1.0 + 1j, 2.0])
    with pytest.raises(ValueError):
        censored.fit_interval([np.nan, 2.0], [1.0, 3.0])
    with pytest.raises(ValueError):
        censored.fit_interval([-1.0, 2.0], [1.0, 3.0])
    with pytest.raises(ValueError):
        censored.fit_interval([5.0, 2.0], [3.0, 4.0])
    with pytest.raises(ValueError):
        censored.fit_interval([0.0, 2.0], [0.0, 4.0])
    with pytest.raises(ValueError):
        censored.fit_interval([0.0, 2.0], [np.inf, 4.0])
    with pytest.raises(ValueError):
        censored.fit_interval([2.0, 4.0], [np.inf, np.inf])
    with pytest.raises(ValueError):
        censored.fit_interval([1.0, 2.0], [1.0, 2.0], dist="gamma")

    fit_ok = censored.fit_interval([1.0, 2.0, 3.0], [1.0, 2.0, np.inf])
    with pytest.raises(ValueError):
        fit_ok.b_life(0.0)
    with pytest.raises(ValueError):
        fit_ok.b_life(100.0)
    with pytest.raises(ValueError):
        fit_ok.b_life_ci(10.0, conf=1.0)
    with pytest.raises(ValueError):
        fit_ok.survival(-1.0)

    with pytest.raises(TypeError):
        censored.competing_risks([1.0, 2.0], [True, False])
    with pytest.raises(ValueError):
        censored.competing_risks([1.0, 2.0], [0, 0])
    with pytest.raises(ValueError):
        censored.competing_risks([1.0, 2.0], [1.5, 0.0])


def test_alt_input_validation_rejections():
    with pytest.raises(TypeError):
        alt.fit_arrhenius([True, False, True], [150.0, 170.0, 190.0], [1, 1, 1])
    with pytest.raises(ValueError):
        alt.fit_arrhenius([10.0, 20.0, 30.0], [-300.0, 100.0, 150.0], [1, 1, 1])
    with pytest.raises(ValueError):
        alt.fit_arrhenius([10.0, 20.0, 30.0], [150.0, 150.0, 150.0], [1, 1, 1])
    with pytest.raises(ValueError):
        alt.fit_arrhenius([10.0, 20.0, 30.0], [150.0, 170.0, 190.0], [1, 0, 0])
    with pytest.raises(ValueError):
        alt.fit_ipl([10.0, 20.0, 30.0], [0.0, 10.0, 20.0], [1, 1, 1])
    with pytest.raises(ValueError):
        alt.test_common_shape([10.0, 20.0, 30.0, 40.0], [1.0, 1.0, 2.0, 2.0], [1, 0, 1, 1])


def test_degradation_input_validation_rejections():
    with pytest.raises(TypeError):
        degradation.fit_wiener([0.0, 1.0, 2.0], [True, False, True], [1, 1, 1], threshold=5.0)
    with pytest.raises(ValueError):
        degradation.fit_gamma_process([0.0, 1.0, 2.0], [0.0, 1.5, 1.2], [1, 1, 1], threshold=5.0)
    with pytest.raises(ValueError):
        degradation.fit_wiener([0.0, 1.0, 1.0], [0.0, 0.5, 0.8], [1, 1, 1], threshold=5.0)
    with pytest.raises(ValueError):
        degradation.fit_wiener([0.0, 1.0, 2.0], [0.0, -0.5, -1.2], [1, 1, 1], threshold=5.0)

    w_ok = degradation.fit_wiener([0.0, 1.0, 2.0, 3.0], [0.0, 1.1, 1.9, 3.2], [1, 1, 1, 1], threshold=5.0)
    with pytest.raises(ValueError):
        w_ok.update_rul(3.0, 5.0)
    with pytest.raises(ValueError):
        w_ok.update_rul(-1.0, 2.0)


def test_repairable_input_validation_rejections():
    with pytest.raises(TypeError):
        repairable.crow_amsaa([True, False])
    with pytest.raises(ValueError):
        repairable.laplace_trend_test([10.0, 20.0, 30.0], end_time=25.0)
    with pytest.raises(ValueError):
        repairable.crow_amsaa([0.0, 10.0, 20.0])
    with pytest.raises(ValueError):
        repairable.mcf([np.array([1.0, 2.0])], [5.0])
    with pytest.raises(ValueError):
        repairable.mcf([np.array([1.0, 6.0]), np.array([2.0])], [5.0, 5.0])
    with pytest.raises(ValueError):
        repairable.mcf([np.array([], dtype=float), np.array([], dtype=float)], [5.0, 5.0])


def test_ci_workflow_smoke_assertions_and_zero_heavy_imports():
    hb = esa.datasets.load("uss_halfbeak")
    nhpp = esa.repairable.crow_amsaa(hb["hours"])
    assert nhpp.beta > 2.5
    ins = esa.datasets.load("nelson_insulation")
    alt_fit = esa.alt.fit_arrhenius(ins["hours"], ins["temp_c"], ins["failed"], dist="lognorm")
    assert alt_fit.activation_energy_ev > 0.5

    for mod_name in ("censored", "alt", "degradation", "repairable"):
        mod = getattr(esa, mod_name)
        src_path = mod.__file__
        assert src_path is not None
        with open(src_path, encoding="utf-8") as fh:
            text = fh.read()
        for forbidden in ("import matplotlib", "import pandas", "import statsmodels", "from matplotlib", "from pandas"):
            assert forbidden not in text
    assert special.erf(0.0) == 0.0 and isinstance(sys.modules["engstat_adv.alt"], object)
