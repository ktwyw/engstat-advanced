"""Generate bundled datasets under ``src/engstat_adv/data/``.

Writes:
- 4 verified archival datasets (NIST Misra1a, NIST BoxBOD, Nelson & Hahn 1972 Class-B motorette
  thermal insulation ALT, and Ascher & Feingold 1984 USS Halfbeak diesel-engine failure times).
- 7 deterministic synthetic teaching datasets explicitly tagged ``# [SYNTHETIC TEACHING DATASET]``
  spanning rheology (Carreau-Yasuda flow-curve batch profiles, polymer synthesis-lot viscosity
  hierarchy, single-screw extruder 8-sensor telemetry), chemical engineering (autocorrelated CSTR
  stream), and materials/energy engineering (NMC Li-ion Gamma degradation, continental steppe
  ambient extremes, and duplex stainless-steel pitting-corrosion coupons).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "src" / "engstat_adv" / "data"


def _write_csv(path: Path, comments: list[str], header: str, rows: list[str]) -> None:
    lines = [f"# {c}" for c in comments] + [header] + rows
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path.name} ({len(rows)} rows)")


def build_archival() -> None:
    # 1. NIST StRD Misra1a (monomolecular water-vapor adsorption on solid material, N = 14)
    x_misra = [77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8, 477.3, 536.8, 593.1, 689.1, 760.0]
    y_misra = [10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76, 55.05, 61.01, 66.40, 75.47, 81.78]
    _write_csv(
        DATA_DIR / "nist_misra1a.csv",
        [
            "Archival public-domain NIST Statistical Reference Dataset: Misra1a (Misra, 1978).",
            "Model: y = b1 * (1 - exp(-b2 * x)); "
            "certified b1 = 238.94212918, b2 = 5.5015643181e-4, sigma = 0.10187876330.",
        ],
        "pressure_torr,volume_adsorbed",
        [f"{x:.1f},{y:.2f}" for x, y in zip(x_misra, y_misra)],
    )

    # 2. NIST StRD BoxBOD (biochemical oxygen demand exponential incubation kinetics, N = 6)
    x_bod = [1, 2, 3, 5, 7, 10]
    y_bod = [109, 149, 149, 191, 213, 224]
    _write_csv(
        DATA_DIR / "nist_boxbod.csv",
        [
            "Archival public-domain NIST Statistical Reference Dataset: BoxBOD (Box, Hunter & Hunter, 1978).",
            "Model: y = b1 * (1 - exp(-b2 * x)); "
            "certified b1 = 213.80940889, b2 = 0.54723748542, sigma = 17.088072423.",
        ],
        "day,bod_mg_l",
        [f"{x},{y}" for x, y in zip(x_bod, y_bod)],
    )

    # 3. Nelson & Hahn (1972) / Nelson (1982, 1990) Class-B motorette insulation thermal ALT (N = 40)
    ins_rows: list[tuple[int, int, int]] = (
        [(150, 8064, 0)] * 10
        + [
            (170, 1764, 1),
            (170, 2772, 1),
            (170, 3444, 1),
            (170, 3542, 1),
            (170, 3780, 1),
            (170, 4860, 1),
            (170, 5196, 1),
            (170, 5448, 0),
            (170, 5448, 0),
            (170, 5448, 0),
        ]
        + [
            (190, 408, 1),
            (190, 408, 1),
            (190, 1344, 1),
            (190, 1344, 1),
            (190, 1440, 1),
            (190, 1680, 0),
            (190, 1680, 0),
            (190, 1680, 0),
            (190, 1680, 0),
            (190, 1680, 0),
        ]
        + [
            (220, 408, 1),
            (220, 408, 1),
            (220, 504, 1),
            (220, 504, 1),
            (220, 504, 1),
            (220, 528, 0),
            (220, 528, 0),
            (220, 528, 0),
            (220, 528, 0),
            (220, 528, 0),
        ]
    )
    _write_csv(
        DATA_DIR / "nelson_insulation.csv",
        [
            "Published archival dataset: Class-B electrical motorette thermal accelerated life test (N = 40).",
            "Source: Nelson, W. B., & Hahn, G. J. (1972), Technometrics 14(2), 247-269; Nelson (1990) Table 2.1.",
        ],
        "temp_c,hours,failed",
        [f"{t},{h},{f}" for t, h, f in ins_rows],
    )

    # 4. Ascher & Feingold (1984) USS Halfbeak diesel-engine cumulative failure hours (N = 71, in kh)
    hb_kh = [
        1.382, 2.990, 4.124, 6.827, 7.472, 7.567, 8.845, 9.450, 9.794, 10.848,
        11.993, 11.993, 12.300, 15.413, 16.497, 17.352, 17.632, 18.122, 19.067, 19.172,
        19.299, 19.360, 19.686, 19.940, 19.944, 20.121, 20.132, 20.431, 20.525, 21.057,
        21.061, 21.309, 21.310, 21.378, 21.391, 21.456, 21.461, 21.603, 21.658, 21.688,
        21.750, 21.815, 21.820, 21.822, 21.888, 21.930, 21.943, 21.946, 22.181, 22.311,
        22.634, 22.635, 22.669, 22.691, 22.846, 22.947, 23.149, 23.305, 23.491, 23.526,
        23.774, 23.791, 23.822, 24.006, 24.006, 24.286, 25.000, 25.000, 25.010, 25.048,
        25.518,
    ]
    assert len(hb_kh) == 71
    _write_csv(
        DATA_DIR / "uss_halfbeak.csv",
        [
            "Published archival dataset: USS Halfbeak submarine diesel-engine unscheduled failure events (N = 71).",
            "Source: Ascher, H., & Feingold, H. (1984), Repairable Systems Reliability, Marcel Dekker, Table 3-3.",
            "Cumulative operating time reported in thousands of hours (kh) up to overhaul at 25.518 kh.",
        ],
        "event_index,hours_kh,hours",
        [f"{i + 1},{kh:.3f},{kh * 1000.0:.1f}" for i, kh in enumerate(hb_kh)],
    )


def build_synthetic() -> None:
    # 5. Autocorrelated CSTR outlet conversion (%) & jacket temperature (degC), N = 240
    rng5 = np.random.default_rng(101)
    n_cstr = 240
    phi = 0.72
    sigma_e = 0.35
    eps = rng5.normal(0.0, sigma_e, n_cstr)
    conv = np.empty(n_cstr)
    conv[0] = 88.5 + eps[0] / np.sqrt(1.0 - phi**2)
    for t in range(1, n_cstr):
        mu_t = 88.5 if t < 160 else 87.6  # catalyst-deactivation step shift after t = 160
        mu_prev = 88.5 if (t - 1) < 160 else 87.6
        conv[t] = mu_t + phi * (conv[t - 1] - mu_prev) + eps[t]
    t_jacket = 342.0 - 0.85 * (conv - 88.5) + rng5.normal(0.0, 0.18, n_cstr)
    _write_csv(
        DATA_DIR / "cstr_autocorr.csv",
        [
            "[SYNTHETIC TEACHING DATASET] Generated by tools/make_course_data.py (seed=101).",
            "Continuous stirred-tank reactor (CSTR) conversion (%) with AR(1) phi = 0.72 and shift at sample 161.",
        ],
        "sample,time_min,conversion_pct,jacket_temp_c",
        [f"{i + 1},{(i + 1) * 2},{conv[i]:.4f},{t_jacket[i]:.3f}" for i in range(n_cstr)],
    )

    # 6. Single-screw polymer melt extruder 8-sensor MSPC log (N = 220: 160 normal, 30 screen clog, 30 TC3 drift)
    rng6 = np.random.default_rng(202)
    n_ic, n_f1, n_f2 = 160, 30, 30
    n_tot = n_ic + n_f1 + n_f2
    # 3 latent physical factors: z0 = feed throughput, z1 = melt thermal level, z2 = resin Mw fluctuation
    Z = rng6.normal(0.0, 1.0, (n_tot, 3))
    # Fault 1 (rows 160..189): die screen-pack clogging raises head pressure & torque out of physical balance
    # Fault 2 (rows 190..219): Zone-3 barrel thermocouple positive drift (+3.6 degC on Zone 3 (index 2))
    # 8 sensors: [T_zone1_c, T_zone2_c, T_zone3_c, T_melt_c, screw_rpm, torque_nm, die_pressure_mpa, slit_eta_pas]
    means_ext = np.array([185.0, 200.0, 212.0, 215.0, 65.0, 142.0, 14.8, 620.0])
    L_mat = np.array(
        [
            [0.3, 1.8, 0.0],
            [0.2, 2.1, 0.0],
            [0.2, 2.3, 0.1],
            [0.5, 2.4, 0.3],
            [3.2, 0.1, -0.2],
            [8.5, -5.2, 6.4],
            [0.95, -0.62, 0.78],
            [-14.0, -28.0, 36.0],
        ]
    )
    noise_sd = np.array([0.35, 0.35, 0.35, 0.30, 0.40, 1.6, 0.16, 6.5])
    X_ext = means_ext + Z @ L_mat.T + rng6.normal(0.0, 1.0, (n_tot, 8)) * noise_sd
    regimes = ["normal"] * n_ic + ["screen_clog"] * n_f1 + ["tc_zone3_drift"] * n_f2
    # Screen-pack clogging: die pressure rises +1.35 MPa and torque rises +9.5 N*m without throughput rise
    X_ext[n_ic : n_ic + n_f1, 6] += np.linspace(0.55, 1.45, n_f1)
    X_ext[n_ic : n_ic + n_f1, 5] += np.linspace(4.0, 10.5, n_f1)
    # Zone-3 thermocouple sensor fault: +3.6 degC pure additive offset on column 2 only
    X_ext[n_ic + n_f1 :, 2] += 3.6
    _write_csv(
        DATA_DIR / "extruder_mspc.csv",
        [
            "[SYNTHETIC TEACHING DATASET] Generated by tools/make_course_data.py (seed=202).",
            "8-channel polymer melt extruder telemetry: "
            "160 normal runs, 30 screen-clog runs, 30 Zone-3 TC sensor faults.",
        ],
        "run,regime,T_zone1_c,T_zone2_c,T_zone3_c,T_melt_c,screw_rpm,torque_nm,die_pressure_mpa,slit_eta_pas",
        [
            f"{i + 1},{regimes[i]}," + ",".join(f"{X_ext[i, j]:.3f}" for j in range(8))
            for i in range(n_tot)
        ],
    )

    # 7. Carreau-Yasuda rotational rheometry batch flow-curve profiles (28 batches x 12 shear rates)
    rng7 = np.random.default_rng(303)
    gdot = np.geomspace(0.05, 500.0, 12)
    cy_rows = []
    for b in range(28):
        if b < 22:
            status = "in_control"
            eta0 = rng7.normal(850.0, 18.0)
            lam = rng7.normal(1.80, 0.05)
            n_cy = rng7.normal(0.38, 0.008)
        elif b < 25:
            status = "high_mw_shift"
            eta0 = rng7.normal(1040.0, 22.0)
            lam = rng7.normal(2.35, 0.06)
            n_cy = rng7.normal(0.37, 0.008)
        else:
            status = "broad_mwd_shift"
            eta0 = rng7.normal(845.0, 18.0)
            lam = rng7.normal(1.85, 0.05)
            n_cy = rng7.normal(0.49, 0.010)
        a_cy = 1.4
        eta_true = eta0 * (1.0 + (lam * gdot) ** a_cy) ** ((n_cy - 1.0) / a_cy)
        eta_obs = eta_true * np.exp(rng7.normal(0.0, 0.016, gdot.size))
        for k in range(gdot.size):
            cy_rows.append(f"{b + 1},{status},{gdot[k]:.5f},{eta_obs[k]:.3f}")
    _write_csv(
        DATA_DIR / "carreau_flow_profiles.csv",
        [
            "[SYNTHETIC TEACHING DATASET] Generated by tools/make_course_data.py (seed=303).",
            "Carreau-Yasuda steady-shear viscosity curves eta(gamma_dot) across 28 polymer dispersion batches.",
        ],
        "batch,status,shear_rate_s_inv,viscosity_pas",
        cy_rows,
    )

    # 8. Li-ion NMC cyclic capacity-fade degradation paths (16 cells x 11 inspections up to 500 cycles)
    rng8 = np.random.default_rng(404)
    cycles = np.arange(0, 550, 50, dtype=float)
    # Monotone Gamma increments: shape = alpha_rate * dt, scale = beta_scale
    # Mean fade at 500 cycles ~ 16.5% (EOL threshold = 20.0%)
    alpha_per_cycle = 0.11
    beta_scale = 0.30  # mean rate = 0.033 % / cycle -> 16.5% at 500 cycles
    bat_rows = []
    for cell_id in range(1, 17):
        fade = 0.0
        bat_rows.append(f"{cell_id},0,0.0000")
        for k in range(1, cycles.size):
            dt = float(cycles[k] - cycles[k - 1])
            inc = float(rng8.gamma(shape=alpha_per_cycle * dt, scale=beta_scale))
            fade += inc
            bat_rows.append(f"{cell_id},{int(cycles[k])},{fade:.4f}")
    _write_csv(
        DATA_DIR / "battery_degradation.csv",
        [
            "[SYNTHETIC TEACHING DATASET] Generated by tools/make_course_data.py (seed=404).",
            "Monotone Gamma capacity-fade paths (% loss) for 16 NMC Li-ion pouch cells (EOL = 20.0 %).",
        ],
        "cell_id,cycles,capacity_loss_pct",
        bat_rows,
    )

    # 9. Continental Eurasian steppe 60-year extreme temperatures (summer max & winter min, degC)
    rng9 = np.random.default_rng(505)
    from scipy import stats

    years = np.arange(1966, 2026)
    # Summer peak dry-bulb: reverse-Weibull GEV (xi = -0.14, loc = 36.2, scale = 1.85 -> scipy c = +0.14)
    summer_max = stats.genextreme.rvs(0.14, loc=36.2, scale=1.85, size=years.size, random_state=rng9)
    # Negated winter extreme cold (-T_min): GEV (xi = +0.05, loc = 35.8, scale = 3.1 -> T_min ~ -36 to -48 C)
    winter_cold_mag = stats.genextreme.rvs(-0.05, loc=35.8, scale=3.1, size=years.size, random_state=rng9)
    winter_min = -winter_cold_mag
    _write_csv(
        DATA_DIR / "astana_steppe_extremes.csv",
        [
            "[SYNTHETIC TEACHING DATASET] Generated by tools/make_course_data.py (seed=505).",
            "60 simulated annual summer maximum and winter minimum ambient temperatures (degC) "
            "for continental steppe design.",
        ],
        "year,summer_max_c,winter_min_c",
        [f"{yr},{smax:.2f},{wmin:.2f}" for yr, smax, wmin in zip(years, summer_max, winter_min)],
    )

    # 10. Duplex stainless-steel pitting-corrosion ultrasonic scans across 24 sour-brine coupons (100 cm^2 each)
    rng10 = np.random.default_rng(606)
    pit_rows = []
    pit_id = 0
    for c_id in range(1, 25):
        # All detected pits >= 70 um so learners can also perform MRL threshold selection near u = 120 um
        n_pits = int(rng10.poisson(14.0))
        depths = 70.0 + stats.genpareto.rvs(0.12, loc=0.0, scale=42.0, size=n_pits, random_state=rng10)
        for d in np.sort(depths):
            pit_id += 1
            pit_rows.append(f"{pit_id},{c_id},{d:.2f}")
    _write_csv(
        DATA_DIR / "duplex_pitting_coupons.csv",
        [
            "[SYNTHETIC TEACHING DATASET] Generated by tools/make_course_data.py (seed=606).",
            "Ultrasonic corrosion pit depths (um >= 70 um) across 24 duplex stainless-steel "
            "sour-brine coupons (100 cm^2 each).",
        ],
        "pit_id,coupon_id,depth_um",
        pit_rows,
    )

    # 11. Specialty polyamide synthesis lots: unequal small sample sizes n_j in [3, 10] for log(eta0 [Pa*s])
    rng11 = np.random.default_rng(707)
    n_per_lot = [8, 4, 9, 3, 7, 5, 10, 3, 6, 4, 8, 3]
    mu_true = 6.75     # ln(Pa*s) -> ~854 Pa*s
    tau_true = 0.085   # lot-to-lot SD
    sig_true = 0.065   # within-lot rheometer repeatability SD
    lot_means = rng11.normal(mu_true, tau_true, len(n_per_lot))
    hier_rows = []
    for j, (nj, theta_j) in enumerate(zip(n_per_lot, lot_means), start=1):
        obs = rng11.normal(theta_j, sig_true, nj)
        for r_idx, val in enumerate(obs, start=1):
            hier_rows.append(f"{j},{r_idx},{val:.5f},{np.exp(val):.2f}")
    _write_csv(
        DATA_DIR / "polymer_heats_hierarchical.csv",
        [
            "[SYNTHETIC TEACHING DATASET] Generated by tools/make_course_data.py (seed=707).",
            "Zero-shear melt viscosity across 12 specialty polyamide synthesis lots (n_j in [3, 10]).",
        ],
        "lot_id,replicate,ln_eta0,eta0_pas",
        hier_rows,
    )


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    build_archival()
    build_synthetic()
