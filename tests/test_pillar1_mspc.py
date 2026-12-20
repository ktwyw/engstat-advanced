"""Rigorous mathematical, numerical, and benchmark tests for Pillar I (autocorr, mspc, changepoint)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from scipy import stats

from engstat_adv import autocorr, changepoint, datasets, mspc

# =============================================================================
# 1. Autocorrelation, Effective Sample Size & AR Innovation Charts (autocorr.py)
# =============================================================================


def test_pillar1_zero_forbidden_runtime_imports():
    """Verify autocorr, mspc, and changepoint never import matplotlib, pandas, or statsmodels."""
    code = (
        "import sys; "
        "import engstat_adv.autocorr, engstat_adv.mspc, engstat_adv.changepoint; "
        "forbidden = {'matplotlib', 'pandas', 'statsmodels'} & set(sys.modules); "
        "assert not forbidden, f'Forbidden modules imported: {forbidden}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_acf_white_noise_and_ess():
    rng = np.random.default_rng(42)
    n = 1200
    x = rng.normal(15.0, 2.5, size=n)

    res = autocorr.acf(x, max_lag=20, conf=0.95)
    assert res.lags.shape == (21,)
    assert res.acf[0] == pytest.approx(1.0)
    assert res.pacf[0] == pytest.approx(1.0)
    assert res.bartlett_se[0] == 0.0
    assert res.bartlett_se[1] == pytest.approx(1.0 / np.sqrt(n), rel=1e-12)
    assert np.max(np.abs(res.acf[1:])) < 0.10
    assert np.max(np.abs(res.pacf[1:])) < 0.10

    neff_ar1 = autocorr.effective_sample_size(x, method="ar1")
    neff_bart = autocorr.effective_sample_size(x, method="bartlett")
    assert 0.80 * n <= neff_ar1 <= n
    assert 0.80 * n <= neff_bart <= n
    assert "Bartlett SE" in str(res)


def test_acf_short_series_clamps_max_lag_and_negative_corr_ess_clamped():
    x_short = np.array([1.0, -1.0, 1.2, -0.9, 1.1, -1.2, 0.8, -1.0])
    ac = autocorr.acf(x_short, max_lag=20)
    assert ac.lags[-1] == x_short.size - 1
    assert autocorr.effective_sample_size(x_short, method="ar1") == pytest.approx(float(x_short.size))
    assert autocorr.effective_sample_size(x_short, method="bartlett", max_lag=4) == pytest.approx(
        float(x_short.size)
    )


def test_ar1_theoretical_acf_pacf_ess_and_naive_mr_bias():
    rng = np.random.default_rng(1234)
    n = 6000
    phi = 0.75
    sigma_e = 0.40
    sigma_x = sigma_e / np.sqrt(1.0 - phi**2)

    eps = rng.normal(0.0, sigma_e, size=n)
    x = np.empty(n, dtype=float)
    x[0] = 50.0 + eps[0] / np.sqrt(1.0 - phi**2)
    for t in range(1, n):
        x[t] = 50.0 + phi * (x[t - 1] - 50.0) + eps[t]

    ac = autocorr.acf(x, max_lag=8)
    expected_acf = phi ** np.arange(9)
    np.testing.assert_allclose(ac.acf[:6], expected_acf[:6], atol=0.04)
    assert ac.pacf[1] == pytest.approx(phi, abs=0.03)
    assert np.max(np.abs(ac.pacf[2:])) < 0.05

    ess_true = n * (1.0 - phi) / (1.0 + phi)
    assert autocorr.effective_sample_size(x, method="ar1") == pytest.approx(ess_true, rel=0.12)
    assert autocorr.effective_sample_size(x, method="bartlett") == pytest.approx(ess_true, rel=0.20)

    diff_var = float(np.var(np.diff(x), ddof=1))
    assert diff_var == pytest.approx(2.0 * (1.0 - phi) * (sigma_x**2), rel=0.05)

    chart = autocorr.residual_chart(x, order=1, L=3.0)
    assert chart.naive_mr_sigma == pytest.approx(np.sqrt(1.0 - phi) * sigma_x, rel=0.04)
    assert chart.ar_fit.sigma_innov == pytest.approx(sigma_e, rel=0.03)
    assert chart.ucl == pytest.approx(3.0 * sigma_e, rel=0.04)
    assert np.mean(chart.out_of_control) < 0.01
    assert np.mean(chart.naive_out_of_control) > 0.08
    assert "Naive raw I-MR chart" in str(chart)


def test_fit_ar_order0_order2_and_extreme_scale_invariance():
    rng = np.random.default_rng(77)
    n = 800
    e = rng.normal(0.0, 1.0, size=n)
    y = np.zeros(n, dtype=float)
    for t in range(2, n):
        y[t] = 0.55 * y[t - 1] - 0.25 * y[t - 2] + e[t]

    fit0 = autocorr.fit_ar(y, order=0)
    assert fit0.order == 0
    assert fit0.ar_coefs.size == 0
    np.testing.assert_allclose(fit0.residuals, y - fit0.fitted, atol=1e-15)

    rc0 = autocorr.residual_chart(y, order=0, L=3.0)
    np.testing.assert_array_equal(rc0.out_of_control, rc0.naive_out_of_control)

    fit2 = autocorr.fit_ar(y, order=2)
    assert fit2.order == 2
    np.testing.assert_allclose(fit2.ar_coefs, [0.55, -0.25], atol=0.08)
    np.testing.assert_allclose(fit2.residuals, y - fit2.fitted, atol=1e-15)
    assert fit2.aic < fit0.aic
    assert "phi_2" in str(fit2)

    # Extreme physical scales (1e-12 and 1e12) and large location offset (1e8 + y)
    ac_base = autocorr.acf(y, max_lag=5)
    np.testing.assert_allclose(autocorr.acf(1e-12 * y, max_lag=5).acf, ac_base.acf, atol=1e-13)
    np.testing.assert_allclose(autocorr.acf(1e12 * y, max_lag=5).acf, ac_base.acf, atol=1e-13)
    np.testing.assert_allclose(autocorr.acf(1e8 + y, max_lag=5).acf, ac_base.acf, atol=1e-7)

    fit2_pico = autocorr.fit_ar(1e-12 * y, order=2)
    fit2_tera = autocorr.fit_ar(1e12 * y, order=2)
    np.testing.assert_allclose(fit2_pico.ar_coefs, fit2.ar_coefs, rtol=1e-12)
    np.testing.assert_allclose(fit2_tera.ar_coefs, fit2.ar_coefs, rtol=1e-12)
    assert fit2_pico.sigma_innov == pytest.approx(1e-12 * fit2.sigma_innov, rel=1e-12)
    assert fit2_tera.sigma_innov == pytest.approx(1e12 * fit2.sigma_innov, rel=1e-12)


def test_cstr_autocorr_dataset_residual_chart_and_shift_detection():
    d = datasets.load("cstr_autocorr")
    conv = d["conversion_pct"]
    assert conv.size == 240

    chart = autocorr.residual_chart(conv, order=1, n_baseline=160, L=3.0)
    assert chart.ar_fit.ar_coefs[0] == pytest.approx(0.72, abs=0.12)
    # Naive I-MR chart triggers massive false alarms on the in-control baseline [:160]
    naive_ic_alarms = int(np.sum(chart.naive_out_of_control[:160]))
    ar_ic_alarms = int(np.sum(chart.out_of_control[:160]))
    assert naive_ic_alarms >= 10
    assert ar_ic_alarms <= 2

    # Baseline AR(1) innovations triple effective sample size relative to raw autocorrelated stream
    ess_raw = autocorr.effective_sample_size(conv[:160])
    ess_innov = autocorr.effective_sample_size(chart.residuals[:160])
    assert ess_innov > 3.0 * ess_raw
    assert ess_innov > 100.0
    # Post-160 innovations exhibit negative mean shift (-(1 - phi) * 0.9 ~ -0.33 %)
    assert float(np.mean(chart.residuals[160:])) < -0.22
    # PELT, BOCPD, and MEWMA on the whitened AR(1) innovations detect the shift near index 160
    pelt_res = changepoint.pelt(chart.residuals, penalty="bic")
    assert len(pelt_res.changepoints) == 1
    assert abs(pelt_res.changepoints[0] - 160) <= 3
    bocpd_res = changepoint.bocpd(chart.residuals)
    assert bocpd_res.alert_indices.size >= 1
    assert abs(int(bocpd_res.alert_indices[0]) - 160) <= 10

    # Large sudden upset on autocorrelated stream triggers AR(1) Shewhart residual chart immediately
    conv_spike = conv.copy()
    conv_spike[200] -= 1.5
    chart_spike = autocorr.residual_chart(conv_spike, order=1, n_baseline=160, L=3.0)
    assert chart_spike.out_of_control[200]


# =============================================================================
# 2. Multivariate SPC & PCA Fault Isolation (mspc.py)
# =============================================================================


def test_hotelling_t2_p1_equivalence_to_univariate_t():
    rng = np.random.default_rng(99)
    X_ref = rng.normal(10.0, 2.0, size=(25, 1))
    X_new = rng.normal(10.5, 2.0, size=(12, 1))
    alpha = 0.01

    res2 = mspc.hotelling_t2(X_new, X_ref=X_ref, alpha=alpha)
    m = X_ref.shape[0]
    xbar = float(np.mean(X_ref[:, 0]))
    s2 = float(np.var(X_ref[:, 0], ddof=1))
    np.testing.assert_allclose(res2.t2, ((X_new[:, 0] - xbar) ** 2) / s2, rtol=1e-12)
    t_crit = float(stats.t.ppf(1.0 - 0.5 * alpha, df=m - 1))
    assert res2.ucl == pytest.approx(((m + 1.0) / m) * (t_crit**2), rel=1e-10)
    assert res2.phase == 2

    res1 = mspc.hotelling_t2(X_ref, alpha=alpha)
    np.testing.assert_allclose(res1.t2, ((X_ref[:, 0] - xbar) ** 2) / s2, rtol=1e-12)
    t_p1 = float(stats.t.ppf(1.0 - 0.5 * alpha, df=m - 2))
    ucl_thompson = ((m - 1) ** 2 / m) * (t_p1**2) / (m - 2.0 + t_p1**2)
    assert res1.ucl == pytest.approx(ucl_thompson, rel=1e-10)
    assert res1.phase == 1
    assert "Phase I" in str(res1)


def test_hotelling_mewma_mcusum_affine_and_extreme_scale_invariance():
    rng = np.random.default_rng(2026)
    X_ref = rng.normal(0.0, 1.0, size=(80, 4))
    X_mon = rng.normal(0.4, 1.0, size=(30, 4))

    A = np.array(
        [
            [2.5, -0.7, 0.3, 1.1],
            [0.4, 1.8, -0.5, 0.2],
            [-0.9, 0.2, 3.1, -0.4],
            [0.1, -0.6, 0.8, 2.2],
        ]
    )
    b = np.array([100.0, -250.0, 1e6, -42.0])

    X_ref_aff = X_ref @ A + b
    X_mon_aff = X_mon @ A + b

    h1 = mspc.hotelling_t2(X_mon, X_ref=X_ref)
    h2 = mspc.hotelling_t2(X_mon_aff, X_ref=X_ref_aff)
    np.testing.assert_allclose(h2.t2, h1.t2, rtol=1e-10)
    assert h2.ucl == pytest.approx(h1.ucl, rel=1e-12)

    ew1 = mspc.mewma(X_mon, X_ref=X_ref, lam=0.25)
    ew2 = mspc.mewma(X_mon_aff, X_ref=X_ref_aff, lam=0.25)
    np.testing.assert_allclose(ew2.t2, ew1.t2, rtol=1e-10)

    cu1 = mspc.mcusum(X_mon, X_ref=X_ref, k=0.5, h=5.0)
    cu2 = mspc.mcusum(X_mon_aff, X_ref=X_ref_aff, k=0.5, h=5.0)
    np.testing.assert_allclose(cu2.stat, cu1.stat, rtol=1e-10)

    scales = np.array([1e-12, 1e-4, 1e4, 1e12])
    h_ext = mspc.hotelling_t2(X_mon * scales, X_ref=X_ref * scales)
    np.testing.assert_allclose(h_ext.t2, h1.t2, rtol=1e-11)


def test_t2_contributions_nonnegative_and_exact_sum():
    rng = np.random.default_rng(314)
    X_ref = rng.normal(0.0, 1.0, size=(100, 5)) @ np.array(
        [
            [1.5, 0.8, 0.0, 0.2, -0.3],
            [0.0, 1.2, 0.6, -0.4, 0.1],
            [0.2, 0.0, 1.1, 0.5, 0.3],
            [0.0, 0.1, 0.0, 1.3, -0.7],
            [-0.2, 0.0, 0.2, 0.0, 0.9],
        ]
    )
    X_test = rng.normal(0.5, 1.2, size=(15, 5))
    ht = mspc.hotelling_t2(X_test, X_ref=X_ref)

    for i in range(X_test.shape[0]):
        c = mspc.t2_contributions(X_test[i], ht.mean, ht.cov)
        assert c.shape == (5,)
        assert np.all(c >= 0.0)
        assert float(np.sum(c)) == pytest.approx(float(ht.t2[i]), rel=1e-12)


def test_mewma_reduces_to_hotelling_at_lam1_and_explicit_h_override():
    rng = np.random.default_rng(515)
    X_ref = rng.normal(0.0, 1.0, size=(200, 3))
    X_shift = np.vstack([rng.normal(0.0, 1.0, size=(20, 3)), rng.normal(0.9, 1.0, size=(40, 3))])

    ht = mspc.hotelling_t2(X_shift, X_ref=X_ref, alpha=0.0027)
    ew_lam1 = mspc.mewma(X_shift, X_ref=X_ref, lam=1.0, alpha=0.0027)
    np.testing.assert_allclose(ew_lam1.t2, ht.t2, rtol=1e-12)

    ew_h = mspc.mewma(X_shift, X_ref=X_ref, lam=0.2, h=11.5)
    assert ew_h.ucl == 11.5

    ew = mspc.mewma(X_shift, X_ref=X_ref, lam=0.2, alpha=0.0027)
    cu = mspc.mcusum(X_shift, X_ref=X_ref, k=0.5, h=5.5)
    assert np.sum(ew.out_of_control[20:]) > np.sum(ht.out_of_control[20:])
    assert np.sum(cu.out_of_control[20:]) >= 25
    assert "MEWMA" in str(ew)
    assert "MCUSUM" in str(cu)


def test_pca_monitor_extruder_mspc_fault_detection_and_sensor_isolation():
    ext = datasets.load("extruder_mspc")
    sensor_cols = [
        "T_zone1_c",
        "T_zone2_c",
        "T_zone3_c",
        "T_melt_c",
        "screw_rpm",
        "torque_nm",
        "die_pressure_mpa",
        "slit_eta_pas",
    ]
    X = np.column_stack([ext[c] for c in sensor_cols])
    regimes = ext["regime"]

    X_ic = X[regimes == "normal"]
    X_clog = X[regimes == "screen_clog"]
    X_tc3 = X[regimes == "tc_zone3_drift"]

    model = mspc.pca_monitor(X_ic, n_components=None, alpha=0.01, standardize=True)
    assert model.n_components == 3
    assert "Explained variance" in str(model)

    res_ic = model.evaluate(X_ic)
    res_clog = model.evaluate(X_clog)
    res_tc3 = model.evaluate(X_tc3)
    assert "Residual Q" in str(res_tc3)

    # Normal operation stays near nominal alpha=0.01; progressive screen-clog ramp triggers Q strongly
    assert np.mean(res_ic.out_of_control_q) <= 0.05
    assert np.mean(res_clog.out_of_control_q[15:]) >= 0.85
    assert np.all(res_tc3.out_of_control_q)

    for row_idx in [0, 10, 25]:
        cont = model.contributions(X_tc3[row_idx])
        assert np.all(cont["t2"] >= 0.0)
        assert np.all(cont["q"] >= 0.0)
        assert float(np.sum(cont["t2"])) == pytest.approx(float(res_tc3.t2[row_idx]), rel=1e-12)
        assert float(np.sum(cont["q"])) == pytest.approx(float(res_tc3.q_spe[row_idx]), rel=1e-12)

    # Dunia & Qin (1998) single-sensor reconstruction isolates sensor index 2 (T_zone3_c) across all 30 runs
    isolated = [model.isolate_sensor_fault(x_row) for x_row in X_tc3]
    best_sensors = np.array([iso.best_sensor for iso in isolated])
    assert np.all(best_sensors == 2)

    est_mags = np.array([iso.fault_magnitude for iso in isolated])
    assert float(np.mean(est_mags)) == pytest.approx(3.6, abs=0.25)

    iso0 = isolated[0]
    assert "Isolated sensor index" in str(iso0)
    x_repaired = X_tc3[0].copy()
    x_repaired[iso0.best_sensor] = iso0.reconstructed_value
    res_rep = model.evaluate(x_repaired[None, :])
    assert float(res_rep.q_spe[0]) == pytest.approx(float(iso0.q_reconstructed[2]), rel=1e-11)
    assert float(res_rep.q_spe[0]) < model.q_ucl


def test_pca_monitor_full_rank_zero_residual_limit():
    rng = np.random.default_rng(88)
    X_ref = rng.normal(0.0, 1.0, size=(60, 4))
    model_full = mspc.pca_monitor(X_ref, n_components=4, alpha=0.01, standardize=False)
    assert model_full.q_ucl == 0.0

    res = model_full.evaluate(X_ref[:5])
    assert np.all(res.q_spe == 0.0)
    assert not np.any(res.out_of_control_q)
    cont_full = model_full.contributions(X_ref[0])
    assert np.all(cont_full["q"] == 0.0)
    with pytest.raises(ValueError, match="n_components < p"):
        model_full.isolate_sensor_fault(X_ref[0])

    ht = mspc.hotelling_t2(X_ref[:5], X_ref=X_ref, alpha=0.01)
    np.testing.assert_allclose(res.t2, ht.t2, rtol=1e-12)
    assert model_full.t2_ucl == pytest.approx(ht.ucl, rel=1e-12)


def test_residual_chart_startup_innovation_standardization():
    rng = np.random.default_rng(1701)
    phi = 0.92
    sigma_e = 0.5
    e0_vals = []
    e_rest_vals = []
    for _ in range(300):
        eps = rng.normal(0.0, sigma_e, size=120)
        x = np.empty(120, dtype=float)
        x[0] = eps[0] / np.sqrt(1.0 - phi**2)
        for t in range(1, 120):
            x[t] = phi * x[t - 1] + eps[t]
        rc = autocorr.residual_chart(x, order=1, L=3.0)
        e0_vals.append(float(rc.residuals[0]))
        e_rest_vals.append(float(rc.residuals[50]))
    assert float(np.std(e0_vals, ddof=1)) == pytest.approx(sigma_e, rel=0.12)
    assert float(np.std(e_rest_vals, ddof=1)) == pytest.approx(sigma_e, rel=0.12)


def test_mewma_and_mcusum_phase1_successive_differences_and_arl0_calibration():
    rng = np.random.default_rng(4242)
    # Phase I stream with large sustained step shift at midpoint: successive differences prevent masking
    X_p1 = np.vstack([rng.normal(0.0, 1.0, size=(60, 3)), rng.normal(3.0, 1.0, size=(60, 3))])
    mew_p1 = mspc.mewma(X_p1, X_ref=None, lam=0.2)
    mcu_p1 = mspc.mcusum(X_p1, X_ref=None, k=0.5)
    assert int(np.sum(mew_p1.out_of_control)) >= 20
    assert int(np.sum(mcu_p1.out_of_control)) >= 20

    # Crosier (1988) Table 1 p-scaled default h calibration (ARL0 = 200)
    X_ref2 = rng.normal(0.0, 1.0, size=(80, 2))
    X_ref8 = rng.normal(0.0, 1.0, size=(80, 8))
    mc2 = mspc.mcusum(X_ref2[:10], X_ref=X_ref2, k=0.5, h=None, arl0=200.0)
    mc8 = mspc.mcusum(X_ref8[:10], X_ref=X_ref8, k=0.5, h=None, arl0=200.0)
    assert mc2.h == pytest.approx(5.50, abs=0.03)
    assert mc8.h > 12.0

    # MEWMA optional arl0 calibration
    ew2_arl = mspc.mewma(X_ref2[:10], X_ref=X_ref2, lam=0.2, arl0=200.0)
    ew8_arl = mspc.mewma(X_ref8[:10], X_ref=X_ref8, lam=0.2, arl0=200.0)
    assert 9.4 < ew2_arl.ucl < 10.1
    assert ew8_arl.ucl > 20.0
    ew_lam1_arl = mspc.mewma(X_ref2[:10], X_ref=X_ref2, lam=1.0, arl0=200.0)
    assert ew_lam1_arl.ucl == pytest.approx(float(stats.chi2.ppf(1.0 - 1.0 / 200.0, df=2)), rel=1e-10)

    with pytest.raises(ValueError, match="arl0 must be > 1"):
        mspc.mcusum(X_ref2, arl0=1.0)
    with pytest.raises(ValueError, match="arl0 must be > 1"):
        mspc.mewma(X_ref2, arl0=0.5)


# =============================================================================
# 3. Profile Monitoring, Exact Offline PELT & Bayesian Online BOCPD (changepoint.py)
# =============================================================================


def test_profile_monitor_carreau_flow_profiles_catches_all_6_ooc_batches():
    cy = datasets.load("carreau_flow_profiles")
    gdot = cy["shear_rate_s_inv"][:12]
    Y_eta = cy["viscosity_pas"].reshape(28, 12)
    log_x = np.log10(gdot)
    log_Y = np.log10(Y_eta)

    pm_p1 = changepoint.profile_monitor(log_x, log_Y, baseline_idx=None, degree=2, alpha=0.005)
    assert np.sum(pm_p1.out_of_control[:22]) == 0
    assert np.all(pm_p1.out_of_control[22:28])
    assert "Polynomial terms p" in str(pm_p1)

    pm_p2 = changepoint.profile_monitor(log_x, log_Y, baseline_idx=np.arange(22), degree=2, alpha=0.005)
    assert np.sum(pm_p2.out_of_control[:22]) == 0
    assert np.all(pm_p2.out_of_control[22:28])

    mask_ic = np.arange(28) < 22
    pm_mask = changepoint.profile_monitor(log_x, log_Y, baseline_idx=mask_ic, degree=2, alpha=0.005)
    np.testing.assert_allclose(pm_mask.coef_t2, pm_p2.coef_t2, rtol=1e-13)

    # Invariance under extreme pure scaling (1e-12 and 1e12) and large location offsets (1e6 + log_Y)
    pm_pico = changepoint.profile_monitor(
        1e-12 * log_x, 1e-12 * log_Y, baseline_idx=np.arange(22), degree=2, alpha=0.005
    )
    pm_offset = changepoint.profile_monitor(
        1e6 + log_x, 1e6 + log_Y, baseline_idx=np.arange(22), degree=2, alpha=0.005
    )
    np.testing.assert_allclose(pm_pico.coef_t2, pm_p2.coef_t2, rtol=1e-11)
    np.testing.assert_allclose(pm_offset.coef_t2, pm_p2.coef_t2, rtol=1e-7)


def test_profile_monitor_detects_within_profile_mse_distortion():
    rng = np.random.default_rng(701)
    x_grid = np.linspace(-1.0, 1.0, 15)
    m_batches = 24
    Y = np.empty((m_batches, x_grid.size), dtype=float)
    for b in range(m_batches):
        b0 = rng.normal(5.0, 0.08)
        b1 = rng.normal(-1.2, 0.04)
        Y[b] = b0 + b1 * x_grid + rng.normal(0.0, 0.015, size=x_grid.size)

    Y[23] += 0.14 * np.sin(4.0 * np.pi * x_grid)
    res = changepoint.profile_monitor(x_grid, Y, baseline_idx=slice(0, 20), degree=1, alpha=0.005)
    assert not np.any(res.out_of_control_mse[:23])
    assert res.out_of_control_mse[23]
    assert res.out_of_control[23]


def test_pelt_stationary_single_and_multiple_step_changes():
    rng = np.random.default_rng(404)

    y0 = rng.normal(10.0, 0.5, size=180)
    r0 = changepoint.pelt(y0, penalty="bic", model="normal_mean")
    assert r0.changepoints == []
    assert r0.segment_bounds == [(0, 180)]

    y1 = np.concatenate([rng.normal(0.0, 0.25, 100), rng.normal(8.0, 0.25, 100)])
    for pen_name in ("bic", "mbic"):
        r1 = changepoint.pelt(y1, penalty=pen_name, model="normal_mean")
        assert r1.changepoints == [100]

    r1_bic = changepoint.pelt(y1, penalty="bic", model="normal_mean")
    np.testing.assert_allclose(r1_bic.segment_means, [0.0, 8.0], atol=0.1)
    assert "changepoints=[100]" in str(r1_bic)

    y_multi = np.concatenate(
        [
            rng.normal(2.0, 0.3, 70),
            rng.normal(4.0, 0.3, 70),
            rng.normal(0.5, 0.3, 70),
            rng.normal(3.0, 0.3, 70),
        ]
    )
    rm = changepoint.pelt(y_multi, penalty="bic", model="normal_mean")
    assert len(rm.changepoints) == 3
    for cp_est, cp_true in zip(rm.changepoints, [70, 140, 210]):
        assert abs(cp_est - cp_true) <= 2


def test_pelt_normal_meanvar_and_exact_dp_equivalence_and_scale_invariance():
    rng = np.random.default_rng(808)
    y_var = np.concatenate(
        [
            rng.normal(0.0, 0.15, 90),
            rng.normal(0.0, 1.40, 90),
            rng.normal(0.0, 0.15, 90),
        ]
    )
    rv = changepoint.pelt(y_var, penalty="bic", min_size=5, model="normal_meanvar")
    assert len(rv.changepoints) == 2
    assert abs(rv.changepoints[0] - 90) <= 3
    assert abs(rv.changepoints[1] - 180) <= 3

    y_small = np.concatenate(
        [rng.normal(0.0, 1.0, 22), rng.normal(2.2, 1.0, 18), rng.normal(-1.5, 1.0, 20)]
    )
    sig = 1.0
    pen = 7.5
    ms = 5
    res_pelt = changepoint.pelt(y_small, penalty=pen, min_size=ms, model="normal_mean", sigma=sig)

    n = y_small.size
    dp = np.full(n + 1, np.inf)
    dp[0] = -pen
    prev = np.zeros(n + 1, dtype=int)
    for t in range(ms, n + 1):
        for s in range(0, t - ms + 1):
            if np.isfinite(dp[s]):
                seg = y_small[s:t]
                cost = float(np.sum((seg - np.mean(seg)) ** 2)) / (sig**2)
                cand = dp[s] + cost + pen
                if cand < dp[t]:
                    dp[t] = cand
                    prev[t] = s
    cps_dp = []
    cur = n
    while cur > 0:
        cur = int(prev[cur])
        if cur > 0:
            cps_dp.append(cur)
    cps_dp.reverse()
    assert res_pelt.changepoints == cps_dp
    assert res_pelt.total_cost == pytest.approx(float(dp[n]), rel=1e-12)

    # Extreme pure scale (1e-12 and 1e12) and large location offset (1e8 + y_small)
    assert (
        changepoint.pelt(1e-12 * y_small, penalty=pen, min_size=ms, sigma=1e-12).changepoints
        == res_pelt.changepoints
    )
    assert (
        changepoint.pelt(1e12 * y_small, penalty=pen, min_size=ms, sigma=1e12).changepoints
        == res_pelt.changepoints
    )
    assert (
        changepoint.pelt(1e8 + y_small, penalty=pen, min_size=ms, sigma=1.0).changepoints
        == res_pelt.changepoints
    )


def test_bocpd_single_multiple_shifts_and_scale_invariance():
    rng = np.random.default_rng(909)
    y1 = np.concatenate([rng.normal(10.0, 0.3, 80), rng.normal(12.5, 0.3, 80)])
    b1 = changepoint.bocpd(y1, hazard=1.0 / 80.0)

    assert b1.run_length_probs.shape == (160, 160)
    np.testing.assert_allclose(np.sum(b1.run_length_probs, axis=1), 1.0, atol=1e-12)
    assert b1.alert_indices.size == 1
    assert abs(int(b1.alert_indices[0]) - 80) <= 2
    assert b1.changepoint_prob[80] > 0.5
    assert "Final MAP run length" in str(b1)

    y2 = np.concatenate(
        [
            rng.normal(0.0, 0.25, 60),
            rng.normal(2.2, 0.25, 60),
            rng.normal(-1.5, 0.25, 60),
        ]
    )
    b2 = changepoint.bocpd(y2, hazard=1.0 / 60.0)
    assert b2.alert_indices.size == 2
    assert abs(int(b2.alert_indices[0]) - 60) <= 2
    assert abs(int(b2.alert_indices[1]) - 120) <= 2

    # Extreme scale (1e-12 and 1e12) and large location offset (-1e7 + y2)
    b2_pico = changepoint.bocpd(1e-12 * y2, hazard=1.0 / 60.0)
    b2_tera = changepoint.bocpd(1e12 * y2, hazard=1.0 / 60.0)
    b2_off = changepoint.bocpd(-1e7 + y2, hazard=1.0 / 60.0)
    np.testing.assert_array_equal(b2_pico.alert_indices, b2.alert_indices)
    np.testing.assert_array_equal(b2_tera.alert_indices, b2.alert_indices)
    np.testing.assert_array_equal(b2_off.alert_indices, b2.alert_indices)
    np.testing.assert_allclose(b2_pico.predictive_mean, 1e-12 * b2.predictive_mean, rtol=1e-11)
    np.testing.assert_allclose(b2_off.predictive_mean, -1e7 + b2.predictive_mean, rtol=1e-7)


def test_bocpd_extreme_jump_logspace_stability():
    """Verify log-space Student-t predictive density never underflows to NaN on a 200-sigma jump."""
    rng = np.random.default_rng(111)
    y_jump = np.concatenate([rng.normal(0.0, 0.05, 50), rng.normal(25.0, 0.05, 50)])
    res = changepoint.bocpd(y_jump, hazard=1.0 / 50.0, mu0=0.0, beta0=0.01)
    assert np.all(np.isfinite(res.run_length_probs))
    assert np.all(np.isfinite(res.changepoint_prob))
    assert np.all(np.isfinite(res.predictive_mean))
    assert int(res.alert_indices[0]) == 50


def test_bocpd_hazard_reset_predictive_mean_and_max_run_length():
    y = np.array([10.0, 12.0, 11.0, 11.5, 20.0, 20.5, 20.2, 19.8, 20.1, 20.3])
    hz = 0.2
    mu0 = 4.0
    kap0 = 0.5
    res = changepoint.bocpd(y, hazard=hz, mu0=mu0, kappa0=kap0, alpha0=1.5, beta0=1.5, alert_drop=2)
    # At t = 1: posterior mean after y[0]=10 is (kap0*mu0 + y[0])/(kap0 + 1) = (2 + 10)/1.5 = 8.0
    # Hazard-reset predictive mean = (1 - hz) * 8.0 + hz * 4.0 = 6.4 + 0.8 = 7.2
    expected_pm1 = (1.0 - hz) * ((kap0 * mu0 + y[0]) / (kap0 + 1.0)) + hz * mu0
    assert res.predictive_mean[1] == pytest.approx(expected_pm1, rel=1e-13)

    rng = np.random.default_rng(313)
    y_long = np.concatenate([rng.normal(0.0, 0.25, 70), rng.normal(2.5, 0.25, 70)])
    b_cap = changepoint.bocpd(y_long, hazard=1.0 / 60.0, max_run_length=25)
    assert b_cap.run_length_probs.shape == (140, 26)
    np.testing.assert_allclose(np.sum(b_cap.run_length_probs, axis=1), 1.0, atol=1e-12)
    assert b_cap.alert_indices.size == 1
    assert abs(int(b_cap.alert_indices[0]) - 70) <= 2


# =============================================================================
# 4. Strict Input Validation Rejections (bool, complex, NaN, inf, domains)
# =============================================================================


@pytest.mark.parametrize(
    "bad_1d,exc",
    [
        (np.array([True, False, True, False, True]), TypeError),
        (np.array([1.0 + 0j, 2.0 + 1j, 3.0, 4.0, 5.0]), TypeError),
        (np.array([1.0, 2.0, np.nan, 4.0, 5.0]), ValueError),
        (np.array([1.0, 2.0, np.inf, 4.0, 5.0]), ValueError),
    ],
)
def test_1d_validators_reject_bool_complex_nan_inf(bad_1d, exc):
    with pytest.raises(exc):
        autocorr.acf(bad_1d)
    with pytest.raises(exc):
        autocorr.effective_sample_size(bad_1d)
    with pytest.raises(exc):
        autocorr.fit_ar(bad_1d)
    with pytest.raises(exc):
        autocorr.residual_chart(bad_1d)
    with pytest.raises(exc):
        changepoint.pelt(bad_1d)
    with pytest.raises(exc):
        changepoint.bocpd(bad_1d)


@pytest.mark.parametrize(
    "bad_2d,exc",
    [
        (np.ones((10, 3), dtype=bool), TypeError),
        (np.ones((10, 3), dtype=complex), TypeError),
        (np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]), ValueError),
        (np.array([[1.0, -np.inf], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]), ValueError),
    ],
)
def test_2d_validators_reject_bool_complex_nan_inf(bad_2d, exc):
    with pytest.raises(exc):
        mspc.hotelling_t2(bad_2d)
    with pytest.raises(exc):
        mspc.mewma(bad_2d)
    with pytest.raises(exc):
        mspc.mcusum(bad_2d)
    with pytest.raises(exc):
        mspc.pca_monitor(bad_2d)


def test_parameter_domain_and_singularity_rejections():
    x = np.linspace(0.0, 10.0, 30)
    X = np.column_stack([np.sin(x), np.cos(x)])

    with pytest.raises(TypeError):
        autocorr.acf(x, max_lag=True)
    with pytest.raises(ValueError):
        autocorr.acf(x, conf=1.0)
    with pytest.raises(ValueError):
        autocorr.acf(np.ones(20))
    with pytest.raises(ValueError):
        autocorr.effective_sample_size(x, method="invalid")
    with pytest.raises(ValueError):
        autocorr.fit_ar(x, order=-1)

    with pytest.raises(ValueError):
        mspc.hotelling_t2(X, alpha=0.0)
    with pytest.raises(ValueError):
        mspc.mewma(X, lam=0.0)
    with pytest.raises(ValueError):
        mspc.mewma(X, lam=1.2)
    with pytest.raises(ValueError):
        mspc.mcusum(X, k=-0.1)
    X_collinear = np.column_stack([x, 2.0 * x])
    with pytest.raises(ValueError):
        mspc.hotelling_t2(X_collinear)
    with pytest.raises(ValueError):
        mspc.t2_contributions([1.0, 2.0], [0.0, 0.0], [[1.0, 2.0], [0.0, 1.0]])

    with pytest.raises(TypeError):
        changepoint.pelt(x, penalty=True)
    with pytest.raises(ValueError):
        changepoint.pelt(x, penalty=-1.0)
    with pytest.raises(ValueError):
        changepoint.pelt(x, model="l1")
    with pytest.raises(ValueError):
        changepoint.bocpd(x, hazard=1.0)
    with pytest.raises(ValueError):
        changepoint.profile_monitor(np.arange(4.0), np.ones((8, 5)))
