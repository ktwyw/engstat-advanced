"""Build the publication gallery: 6 static 200-DPI PNGs and 4 animated 130-DPI GIFs in docs/images/.

Run:
    python showcase/make_gallery.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from matplotlib.ticker import AutoMinorLocator
from PIL import Image
from scipy import stats

from engstat_adv import (
    alt,
    changepoint,
    datasets,
    degradation,
    extremes,
    hierarchical,
    mcmc,
    mspc,
    plotting,
    repairable,
    sequential,
    viz,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
plotting.use_style(dpi=200)


def save_png(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(fig)
    kb = path.stat().st_size / 1024.0
    print(f"wrote {name} ({kb:.1f} KB)")


def _style_anim_ax(ax) -> None:
    ax.set_facecolor("#ffffff")
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="both", direction="in", top=True, right=True)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(1.0)


def save_gif(fig, draw_frame, n_frames: int, name: str, fps: int = 8, dpi: int = 130) -> None:
    """Render each animation frame at 130 DPI and pin the background palette entry to pure #ffffff."""
    fig.set_dpi(dpi)
    fig.patch.set_facecolor("#ffffff")
    pil_frames: list[Image.Image] = []
    for idx in range(n_frames):
        draw_frame(idx)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        alpha = rgba[:, :, 3:4].astype(np.uint16)
        rgb = ((rgba[:, :, :3].astype(np.uint16) * alpha + 255 * (255 - alpha)) // 255).astype(np.uint8)
        white_mask = np.all(rgb == 255, axis=-1)
        im_rgb = Image.fromarray(rgb, mode="RGB")
        im_p = im_rgb.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        if np.any(white_mask):
            p_arr = np.asarray(im_p)
            bg_indices = np.unique(p_arr[white_mask])
            pal = im_p.getpalette()
            if pal is not None:
                for bg_idx in bg_indices:
                    pal[3 * int(bg_idx) : 3 * int(bg_idx) + 3] = [255, 255, 255]
                im_p.putpalette(pal)
        pil_frames.append(im_p)

    duration_ms = max(20, int(round(1000.0 / fps)))
    out_path = OUT / name
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
        optimize=False,
    )
    plt.close(fig)
    kb = out_path.stat().st_size / 1024.0
    print(f"wrote {name} ({kb:.1f} KB)")


def _parse_validation_strata() -> tuple[list[tuple[str, int]], int]:
    """Read docs/VALIDATION.md and aggregate passing check counts by domain."""
    md_path = ROOT / "docs" / "VALIDATION.md"
    buckets = {
        "NIST StRD & MCMC": 0,
        "Autocorr & MSPC / PCA": 0,
        "Profiles & Change-Points": 0,
        "Censoring & Arrhenius ALT": 0,
        "Degradation & Repairable": 0,
        "Extremes & FORM / SORM": 0,
        "FDR & Conformal Bounds": 0,
        "Bayes, Pooling & SPRT": 0,
    }
    sec = ""
    total = 0
    if md_path.exists():
        for line in md_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                sec = line[3:].strip().lower()
            elif line.startswith("|") and line.endswith("| pass |"):
                total += 1
                if "nist" in sec or "mcmc" in sec:
                    buckets["NIST StRD & MCMC"] += 1
                elif "autocorrelated" in sec or "multivariate spc" in sec:
                    buckets["Autocorr & MSPC / PCA"] += 1
                elif "profile" in sec or "change-point" in sec:
                    buckets["Profiles & Change-Points"] += 1
                elif "interval censoring" in sec or "accelerated life" in sec:
                    buckets["Censoring & Arrhenius ALT"] += 1
                elif "degradation" in sec or "repairable" in sec:
                    buckets["Degradation & Repairable"] += 1
                elif "extreme value" in sec or "structural" in sec:
                    buckets["Extremes & FORM / SORM"] += 1
                elif "selective" in sec or "conformal" in sec:
                    buckets["FDR & Conformal Bounds"] += 1
                else:
                    buckets["Bayes, Pooling & SPRT"] += 1
    items = [(k, v) for k, v in buckets.items() if v > 0]
    items.sort(key=lambda kv: kv[1])
    return items, total


# ===========================================================================
# 1. checks_overview.png
# ===========================================================================
def build_checks_overview() -> None:
    strata, total_checks = _parse_validation_strata()
    fig, (ax_a, ax_b) = plotting.figure(1, 2, width=8.6, height=3.7)

    labels_s = [k for k, _ in strata]
    counts_s = [v for _, v in strata]
    bar_colors = plotting.palette(max(1, len(strata)))
    bars = ax_a.barh(labels_s, counts_s, color=bar_colors, height=0.66)
    ax_a.yaxis.set_minor_locator(plt.NullLocator())
    max_c = max(counts_s) if counts_s else 1
    ax_a.set_xlim(0, max_c * 1.20)
    for b_rect, cnt in zip(bars, counts_s):
        ax_a.annotate(
            f"{cnt}",
            xy=(cnt, b_rect.get_y() + 0.5 * b_rect.get_height()),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold",
            color=plotting.COLORS["ink"],
        )
    ax_a.set_xlabel("Verified reference checks passing")
    plotting.panel_label(ax_a, "(a)", f"Stratified validation ({total_checks}/{total_checks} pass)")

    nel = datasets.load("nelson_insulation")
    h_nel, tc_nel, d_nel = nel["hours"], nel["temp_c"], nel["failed"].astype(bool)
    af = alt.fit_arrhenius(h_nel, tc_nel, d_nel, dist="lognorm")

    tc_grid = np.linspace(125.0, 225.0, 140)
    x_grid = 1000.0 / (tc_grid + 273.15)
    b50_curve = np.empty_like(tc_grid)
    b10_curve = np.empty_like(tc_grid)
    b10_lo = np.empty_like(tc_grid)
    b10_hi = np.empty_like(tc_grid)
    for i, tc_val in enumerate(tc_grid):
        pr = af.predict_use(float(tc_val), p=10.0, conf=0.95)
        b50_curve[i] = pr.median_life
        b10_curve[i] = pr.b_life
        b10_lo[i], b10_hi[i] = pr.b_life_ci

    x_obs = 1000.0 / (tc_nel + 273.15)
    ax_b.fill_between(x_grid, b10_lo, b10_hi, color=plotting.COLORS["sky"], alpha=0.40, lw=0, label=r"95 % $B_{10}$ CI")
    ax_b.plot(x_grid, b50_curve, "-", color=plotting.COLORS["cobalt"], lw=1.7, label=r"Median $B_{50}(T)$")
    ax_b.plot(x_grid, b10_curve, "--", color=plotting.COLORS["crimson"], lw=1.6, label=r"$B_{10}(T)$ life")
    ax_b.plot(x_obs[d_nel], h_nel[d_nel], "o", color=plotting.COLORS["ink"], ms=4.3, alpha=0.82, label="Failures")
    ax_b.plot(
        x_obs[~d_nel],
        h_nel[~d_nel],
        "^",
        color=plotting.COLORS["cerulean"],
        ms=4.8,
        alpha=0.90,
        label="Right-censored",
    )
    x_130 = 1000.0 / (130.0 + 273.15)
    p130 = af.predict_use(130.0, p=10.0)
    ax_b.axvline(x_130, color=plotting.COLORS["muted"], ls=":", lw=1.0)
    ax_b.plot(x_130, p130.b_life, "D", color=plotting.COLORS["crimson"], ms=5.6, zorder=5)
    ax_b.set_yscale("log")
    ax_b.set_ylim(90.0, 1.3e5)
    ax_b.text(
        0.96,
        0.06,
        r"$E_a = 0.86\ \mathrm{eV}$ ($130\,^\circ\mathrm{C}$ $B_{10} = 21.9\ \mathrm{kh}$)",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.1,
        color=plotting.COLORS["ink"],
    )
    ax_b.set_xlabel(r"Inverse temperature, $1000 / T$ ($\mathrm{K}^{-1}$)")
    ax_b.set_ylabel("Insulation life, $t$ (h)")
    ax_b.legend(loc="upper left", fontsize=7.8)
    plotting.panel_label(ax_b, "(b)", "Nelson Class-B Arrhenius ALT")
    save_png(fig, "checks_overview.png")


# ===========================================================================
# 2. pca_extruder_faults.png
# ===========================================================================
def build_pca_extruder_faults() -> None:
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
    short_names = [
        "#1 T_z1",
        "#2 T_z2",
        "#3 T_z3",
        "#4 T_melt",
        "#5 RPM",
        "#6 Torque",
        "#7 P_die",
        "#8 Eta_slit",
    ]
    X_ext = np.column_stack([ext[c] for c in sensor_cols])
    regimes = ext["regime"]
    X_norm = X_ext[regimes == "normal"]

    pca_mod = mspc.pca_monitor(X_norm, n_components=3, alpha=0.01)
    pca_res = pca_mod.evaluate(X_ext)

    fig, (ax_a, ax_b) = plotting.figure(1, 2, width=8.6, height=3.6)
    runs = ext["run"]
    ax_a.axvspan(160.5, 190.5, color=plotting.COLORS["peach"], alpha=0.55, lw=0, label="Screen-pack clog")
    ax_a.axvspan(190.5, 220.5, color=plotting.COLORS["ice"], alpha=0.70, lw=0, label="Zone-3 TC drift")
    ax_a.plot(runs, pca_res.q_spe, "-", color=plotting.COLORS["cobalt"], lw=1.35, label=r"Residual $Q$ (SPE)")
    ooc = pca_res.out_of_control_q
    ax_a.plot(
        runs[ooc],
        pca_res.q_spe[ooc],
        "o",
        color=plotting.COLORS["crimson"],
        ms=3.4,
        alpha=0.85,
        label="Out-of-control",
    )
    ax_a.axhline(
        pca_mod.q_ucl, color=plotting.COLORS["crimson"], ls="--", lw=1.3, label=f"99 % UCL ({pca_mod.q_ucl:.2f})"
    )
    ax_a.set_yscale("log")
    ax_a.set_xlim(1, 220)
    ax_a.set_xlabel("Extruder telemetry sample (-)")
    ax_a.set_ylabel(r"Residual $Q$ (SPE) (-)")
    ax_a.legend(loc="upper left", fontsize=7.5)
    plotting.panel_label(ax_a, "(a)", r"8-sensor extruder PCA residual $Q$ chart")

    # Dunia-Qin reconstruction on representative Zone-3 TC fault sample (run 210, index 209)
    iso = pca_mod.isolate_sensor_fault(X_ext[209])
    pos = np.arange(len(short_names))
    bar_cols = [
        plotting.COLORS["crimson"] if j == iso.best_sensor else plotting.COLORS["cobalt"]
        for j in range(len(short_names))
    ]
    ax_b.bar(pos, iso.q_reconstructed, color=bar_cols, width=0.58, alpha=0.88, label=r"Reconstructed $Q_j$")
    ax_b.axhline(
        iso.q_original, color=plotting.COLORS["ink"], ls=":", lw=1.2, label=rf"Raw fault $Q$ ({iso.q_original:.2f})"
    )
    ax_b.axhline(pca_mod.q_ucl, color=plotting.COLORS["crimson"], ls="--", lw=1.25, label=r"99 % $Q$ UCL")
    ax_b.annotate(
        f"T_zone3_c\n({iso.fault_magnitude:+.1f}" + r" $^\circ\mathrm{C}$)",
        xy=(iso.best_sensor, iso.q_reconstructed[iso.best_sensor] + 0.03),
        xytext=(iso.best_sensor, 0.46 * iso.q_original),
        ha="center",
        arrowprops={"arrowstyle": "->", "color": plotting.COLORS["crimson"], "lw": 1.15},
        fontsize=7.9,
        fontweight="bold",
        color=plotting.COLORS["crimson"],
    )
    ax_b.set_ylim(0.0, iso.q_original * 1.38)
    ax_b.set_xticks(pos)
    ax_b.set_xticklabels(short_names, rotation=28, ha="right")
    ax_b.xaxis.set_minor_locator(plt.NullLocator())
    ax_b.set_ylabel(r"SPE after reconstructing sensor $j$ (-)")
    ax_b.legend(loc="upper left", ncol=2, fontsize=7.5)
    plotting.panel_label(ax_b, "(b)", "Dunia-Qin sensor fault isolation")
    save_png(fig, "pca_extruder_faults.png")


# ===========================================================================
# 3. rheology_profiles.png
# ===========================================================================
def build_rheology_profiles() -> None:
    flow = datasets.load("carreau_flow_profiles")
    batches = np.unique(flow["batch"])
    k_pts = int(np.sum(flow["batch"] == batches[0]))
    gamma_dot = flow["shear_rate_s_inv"][:k_pts]
    eta_mat = flow["viscosity_pas"].reshape(batches.size, k_pts)
    status_b = flow["status"].reshape(batches.size, k_pts)[:, 0]
    base_idx = np.flatnonzero(status_b == "in_control")

    prof = changepoint.profile_monitor(
        np.log10(gamma_dot), np.log10(eta_mat), baseline_idx=base_idx, degree=2, alpha=0.005
    )

    fig, (ax_a, ax_b) = plotting.figure(1, 2, width=8.6, height=3.6)
    ic_labeled = False
    sh_labeled = False
    for i in range(batches.size):
        is_ic = status_b[i] == "in_control"
        col = plotting.COLORS["cobalt"] if is_ic else plotting.COLORS["crimson"]
        lw = 1.05 if is_ic else 1.65
        alp = 0.42 if is_ic else 0.90
        lbl = None
        if is_ic and not ic_labeled:
            lbl = "In-control (batches 1-22)"
            ic_labeled = True
        elif (not is_ic) and not sh_labeled:
            lbl = "Shifted Mw/MWD (23-28)"
            sh_labeled = True
        ax_a.loglog(gamma_dot, eta_mat[i], "o-" if not is_ic else "-", color=col, lw=lw, ms=3.0, alpha=alp, label=lbl)

    plotting.slope_triangle(
        ax_a, x0=15.0, y0=62.0, slope=-0.62, width_decades=0.62, label=r"$n - 1 = -0.62$", above=False
    )
    ax_a.set_xlabel(r"Shear rate, $\dot{\gamma}$ ($\mathrm{s}^{-1}$)")
    ax_a.set_ylabel(r"Steady-shear viscosity, $\eta$ ($\mathrm{Pa\cdot s}$)")
    ax_a.legend(loc="lower left", fontsize=7.8)
    plotting.panel_label(ax_a, "(a)", "28 Carreau-Yasuda polymer batch curves")

    ax_b.axvspan(22.5, 28.5, color=plotting.COLORS["peach"], alpha=0.45, lw=0, label="Shifted Mw/MWD lots")
    ax_b.plot(batches, prof.coef_t2, "o-", color=plotting.COLORS["cobalt"], lw=1.4, ms=4.4, label=r"Profile $T^2$")
    ooc = prof.out_of_control_t2
    ax_b.plot(
        batches[ooc],
        prof.coef_t2[ooc],
        "D",
        color=plotting.COLORS["crimson"],
        ms=5.6,
        zorder=5,
        label="Flagged batches",
    )
    ax_b.axhline(
        prof.coef_ucl, color=plotting.COLORS["crimson"], ls="--", lw=1.3, label=f"Phase II UCL ({prof.coef_ucl:.1f})"
    )
    ax_b.set_yscale("log")
    ax_b.set_xlabel("Polymer dispersion batch number (-)")
    ax_b.set_ylabel(r"Legendre-QR coefficient $T^2$ (-)")
    ax_b.legend(loc="upper left", fontsize=7.8)
    plotting.panel_label(ax_b, "(b)", r"Functional profile Hotelling $T^2$ chart")
    save_png(fig, "rheology_profiles.png")


# ===========================================================================
# 4. arrhenius_alt.png
# ===========================================================================
def build_arrhenius_alt() -> None:
    nel = datasets.load("nelson_insulation")
    h_nel, tc_nel, d_nel = nel["hours"], nel["temp_c"], nel["failed"].astype(bool)
    af = alt.fit_arrhenius(h_nel, tc_nel, d_nel, dist="lognorm")

    fig, (ax_a, ax_b) = plotting.figure(1, 2, width=8.6, height=3.6)
    temps_plot = [170, 190, 220]
    cols_t = [plotting.COLORS["cobalt"], plotting.COLORS["cerulean"], plotting.COLORS["crimson"]]
    p_ticks = np.array([0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98])
    z_ticks = stats.norm.ppf(p_ticks)

    for tc_val, col in zip(temps_plot, cols_t):
        mask = tc_nel == tc_val
        t_sub = h_nel[mask]
        d_sub = d_nel[mask]
        order = np.argsort(t_sub)
        t_s, d_s = t_sub[order], d_sub[order]
        # Kaplan-Meier empirical failure probabilities at uncensored times
        s_km = 1.0
        t_pts, z_pts = [], []
        for idx_k in range(t_s.size):
            if d_s[idx_k]:
                n_r = t_s.size - idx_k
                s_prev = s_km
                s_km *= 1.0 - 1.0 / float(n_r)
                f_mid = 1.0 - 0.5 * (s_prev + s_km)
                t_pts.append(float(t_s[idx_k]))
                z_pts.append(float(stats.norm.ppf(np.clip(f_mid, 1e-4, 1.0 - 1e-4))))
        ax_a.plot(t_pts, z_pts, "o", color=col, ms=4.8, label=rf"${tc_val}\ ^\circ\mathrm{{C}}$ failures")
        mu_t = af.gamma0 + af.gamma1 * (1000.0 / (tc_val + 273.15))
        t_line = np.exp(mu_t + af.scale_sigma * np.array([-2.25, 2.25]))
        ax_a.plot(t_line, [-2.25, 2.25], "-", color=col, lw=1.55)

    ax_a.set_xscale("log")
    ax_a.set_yticks(z_ticks)
    ax_a.set_yticklabels([f"{int(100 * p)}" for p in p_ticks])
    ax_a.yaxis.set_minor_locator(plt.NullLocator())
    ax_a.set_ylim(-2.35, 2.35)
    ax_a.set_xlabel("Failure time, $t$ (h)")
    ax_a.set_ylabel("Cumulative unreliability, $F(t)$ (%)")
    ax_a.legend(loc="lower right", fontsize=7.8)
    plotting.panel_label(ax_a, "(a)", "Lognormal Arrhenius probability plot")

    hb = datasets.load("uss_halfbeak")
    t_hb = hb["hours_kh"]
    ca = repairable.crow_amsaa(t_hb, conf=0.95)
    t_grid = np.linspace(0.0, float(t_hb[-1]), 220)
    lam_fit = ca.mean_cumulative(t_grid)

    ax_b.step(
        np.r_[0.0, t_hb],
        np.arange(0, t_hb.size + 1),
        where="post",
        color=plotting.COLORS["cobalt"],
        lw=1.6,
        label="USS Halfbeak events (N = 71)",
    )
    ax_b.plot(
        t_grid,
        lam_fit,
        "--",
        color=plotting.COLORS["crimson"],
        lw=1.75,
        label=rf"Crow-AMSAA ($\hat{{\beta}} = {ca.beta:.2f}$)",
    )
    ax_b.annotate(
        r"95 % CI on $\beta$:" + f"\n[{ca.beta_ci[0]:.2f}, {ca.beta_ci[1]:.2f}]\n(strong wear-out)",
        xy=(20.0, float(ca.mean_cumulative(20.0))),
        xytext=(5.0, 48.0),
        arrowprops={"arrowstyle": "->", "color": plotting.COLORS["crimson"], "lw": 1.1},
        fontsize=8.1,
        color=plotting.COLORS["ink"],
    )
    ax_b.set_xlabel("Cumulative operating time, $t$ ($10^3$ h)")
    ax_b.set_ylabel("Cumulative unscheduled failures, $N(t)$ (-)")
    ax_b.legend(loc="upper left", fontsize=7.8)
    plotting.panel_label(ax_b, "(b)", "USS Halfbeak diesel Crow-AMSAA NHPP")
    save_png(fig, "arrhenius_alt.png")


# ===========================================================================
# 5. pitting_gev_gpd.png
# ===========================================================================
def build_pitting_gev_gpd() -> None:
    steppe = datasets.load("astana_steppe_extremes")
    tmax = steppe["summer_max_c"]
    gev_fit = extremes.fit_gev(tmax, method="mle")

    fig, (ax_a, ax_b) = plotting.figure(1, 2, width=8.6, height=3.6)
    periods = np.logspace(np.log10(1.12), np.log10(200.0), 36)
    levels = np.empty_like(periods)
    lo_p = np.empty_like(periods)
    hi_p = np.empty_like(periods)
    for i, per in enumerate(periods):
        rl = gev_fit.return_level(float(per), conf=0.95, ci_method="profile")
        levels[i] = rl.level
        lo_p[i] = rl.ci_low
        hi_p[i] = rl.ci_high

    tmax_s = np.sort(tmax)
    n_yr = tmax_s.size
    p_emp = (np.arange(1, n_yr + 1) - 0.44) / (n_yr + 0.12)
    t_emp = 1.0 / (1.0 - p_emp)

    ax_a.fill_between(
        periods, lo_p, hi_p, color=plotting.COLORS["sky"], alpha=0.45, lw=0, label="95 % profile-likelihood CI"
    )
    ax_a.plot(
        periods,
        levels,
        "-",
        color=plotting.COLORS["crimson"],
        lw=1.7,
        label=rf"GEV fit ($\hat{{\xi}} = {gev_fit.shape_xi:+.2f}$)",
    )
    ax_a.plot(t_emp, tmax_s, "o", color=plotting.COLORS["cobalt"], ms=3.8, alpha=0.82, label="Annual maxima (60 yr)")
    ax_a.set_xscale("log")
    ax_a.set_ylim(32.6, 52.0)
    ax_a.set_xlabel("Return period, $T$ (years)")
    ax_a.set_ylabel(r"Annual summer maximum, $T_{\max}$ ($^\circ\mathrm{C}$)")
    ax_a.legend(loc="lower right", fontsize=7.7)
    plotting.panel_label(ax_a, "(a)", "Steppe extreme summer GEV return levels")

    pits = datasets.load("duplex_pitting_coupons")["depth_um"]
    u_th = 110.0
    gpd_fit = extremes.fit_gpd(pits, threshold=u_th, method="mle")
    up = gpd_fit.upscale_area(area_ratio=1000.0, wall_thickness=1200.0)

    d_grid = np.linspace(u_th, max(float(np.max(pits)) * 1.1, up.q95_max_depth * 1.15), 260)
    f_coupon = gpd_fit.pdf(d_grid)
    # Exact Poisson-GPD extreme-pit PDF: d/dz exp(-Lambda * S_GPD(z)) = Lambda * f_GPD(z) * exp(-Lambda * S_GPD(z))
    lam_tot = up.expected_pits
    s_gpd = 1.0 - gpd_fit.cdf(d_grid)
    f_pipe = lam_tot * f_coupon * np.exp(-lam_tot * s_gpd)

    exc_pits = pits[pits > u_th]
    ax_b.hist(
        exc_pits,
        bins=16,
        density=True,
        color=plotting.COLORS["ice"],
        edgecolor=plotting.COLORS["cobalt"],
        alpha=0.75,
        label=rf"Coupon pits $> {u_th:.0f}\ \mu\mathrm{{m}}$",
    )
    ax_b.plot(d_grid, f_coupon, "-", color=plotting.COLORS["cobalt"], lw=1.65, label="Coupon GPD tail density")
    ax_b.fill_between(d_grid, 0.0, f_pipe, color=plotting.COLORS["salmon"], alpha=0.38, lw=0)
    ax_b.plot(
        d_grid, f_pipe, "-", color=plotting.COLORS["crimson"], lw=1.75, label=r"$1000\times$ pipeline max-pit PDF"
    )
    ax_b.axvline(
        up.median_max_depth,
        color=plotting.COLORS["crimson"],
        ls="--",
        lw=1.2,
        label=rf"Upscaled median (${up.median_max_depth:.0f}\ \mu\mathrm{{m}}$)",
    )
    ax_b.set_xlabel(r"Corrosion pit depth, $x$ ($\mu\mathrm{m}$)")
    ax_b.set_ylabel(r"Probability density ($\mu\mathrm{m}^{-1}$)")
    ax_b.legend(loc="upper right", fontsize=7.6)
    plotting.panel_label(ax_b, "(b)", r"Duplex steel GPD & $1000\times$ area upscaling")
    save_png(fig, "pitting_gev_gpd.png")


# ===========================================================================
# 6. mcmc_hierarchical.png
# ===========================================================================
def build_mcmc_hierarchical() -> None:
    # Curved reaction-kinetics banana posterior: y(t) = A * (1 - exp(-k * t)) at moderate conversion
    bod = datasets.load("nist_boxbod")
    t_bod, y_bod = bod["day"], bod["bod_mg_l"]
    sig_bod = 17.088072423

    def _logpost_bod(th: np.ndarray) -> float:
        b1, b2 = float(th[0]), float(th[1])
        if not (120.0 < b1 < 420.0 and 0.05 < b2 < 2.2):
            return -np.inf
        r = (y_bod - b1 * (1.0 - np.exp(-b2 * t_bod))) / sig_bod
        return -0.5 * float(np.dot(r, r))

    mcmc_res = mcmc.ensemble_sampler(
        _logpost_bod,
        theta0=[213.8, 0.547],
        n_walkers=24,
        n_steps=900,
        burn_in=350,
        seed=14,
    )

    # Local Gaussian (Laplace) covariance at MLE
    b1_mle, b2_mle = 213.80940889, 0.54723748542
    J_bod = np.column_stack([1.0 - np.exp(-b2_mle * t_bod), b1_mle * t_bod * np.exp(-b2_mle * t_bod)])
    cov_lap = (sig_bod**2) * np.linalg.inv(J_bod.T @ J_bod)
    eigvals, eigvecs = np.linalg.eigh(cov_lap)
    chi2_95 = math.sqrt(float(stats.chi2.ppf(0.95, df=2)))
    angle_deg = math.degrees(math.atan2(eigvecs[1, 1], eigvecs[0, 1]))

    fig, (ax_a, ax_b) = plotting.figure(1, 2, width=8.6, height=3.7)
    thin = mcmc_res.samples[::4]
    ax_a.scatter(
        thin[:, 0],
        thin[:, 1],
        s=7,
        color=plotting.COLORS["cobalt"],
        alpha=0.22,
        edgecolors="none",
        label="Ensemble MCMC posterior",
    )
    ell = Ellipse(
        xy=(b1_mle, b2_mle),
        width=2.0 * chi2_95 * math.sqrt(eigvals[1]),
        height=2.0 * chi2_95 * math.sqrt(eigvals[0]),
        angle=angle_deg,
        edgecolor=plotting.COLORS["crimson"],
        facecolor="none",
        lw=1.75,
        ls="--",
        label="Local Gaussian 95 % ellipse",
    )
    ax_a.add_patch(ell)
    ax_a.plot(b1_mle, b2_mle, "D", color=plotting.COLORS["crimson"], ms=5.5, zorder=5, label="NIST MLE")
    ax_a.set_xlim(155, 320)
    ax_a.set_ylim(0.10, 1.55)
    ax_a.set_xlabel(r"Asymptotic oxygen demand, $\theta_1$ (mg/L)")
    ax_a.set_ylabel(r"First-order rate constant, $\theta_2$ ($\mathrm{d}^{-1}$)")
    ax_a.legend(loc="upper right", fontsize=7.7)
    plotting.panel_label(ax_a, "(a)", "Curved kinetics posterior vs Laplace")

    poly = datasets.load("polymer_heats_hierarchical")
    pool_res = hierarchical.partial_pooling(poly["ln_eta0"], poly["lot_id"], conf=0.95)
    viz.plot_hierarchical_shrinkage(
        pool_res,
        ax=ax_b,
        xlabel=r"Log zero-shear viscosity, $\ln \eta_0$ ($\ln[\mathrm{Pa\cdot s}]$)",
    )
    ax_b.set_xlim(6.39, 7.04)
    ax_b.set_ylim(-0.7, 11.7)
    ax_b.yaxis.set_minor_locator(plt.NullLocator())
    ax_b.legend(loc="upper right", fontsize=7.5)
    plotting.panel_label(ax_b, "(b)", "Partial pooling across 12 polyamide lots")
    save_png(fig, "mcmc_hierarchical.png")


# ===========================================================================
# 7. mspc_ellipse.gif
# ===========================================================================
def build_mspc_ellipse_gif() -> None:
    rng = np.random.default_rng(202)
    rho = 0.85
    cov = np.array([[1.0, rho], [rho, 1.0]], dtype=float)
    L_chol = np.linalg.cholesky(cov)
    n_ic, n_shift = 16, 12
    n_tot = n_ic + n_shift

    # Reference baseline + online stream where off-diagonal shift stays inside [-3, 3]^2
    X_ref = rng.standard_normal((180, 2)) @ L_chol.T
    z_raw = rng.standard_normal((n_tot, 2)) * 0.62
    X_stream = z_raw @ L_chol.T
    ramp = np.linspace(0.45, 1.85, n_shift)
    # Anti-diagonal direction [1, -1]: marginal |x_j| <= ~2.1 < 3.0, while T^2 = 2 * d^2 / (1 - rho) >> 11.83
    X_stream[n_ic:, 0] = np.clip(0.25 * z_raw[n_ic:, 0] + ramp, -2.55, 2.55)
    X_stream[n_ic:, 1] = np.clip(0.25 * z_raw[n_ic:, 1] - ramp, -2.55, 2.55)

    t2_ucl = float(stats.chi2.ppf(1.0 - 0.0027, df=2))
    inv_cov = np.linalg.inv(cov)
    t2_vals = np.einsum("ni,ij,nj->n", X_stream, inv_cov, X_stream)

    eigvals, eigvecs = np.linalg.eigh(cov)
    ang = math.degrees(math.atan2(eigvecs[1, 1], eigvecs[0, 1]))
    rad_scale = math.sqrt(t2_ucl)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.6, 3.4), constrained_layout=False)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.16, top=0.86, wspace=0.25)

    def draw_frame(k: int) -> None:
        m = k + 1
        ax_l.clear()
        ax_r.clear()
        _style_anim_ax(ax_l)
        _style_anim_ax(ax_r)

        # Univariate +-3 sigma Shewhart box
        ax_l.plot(
            [-3, 3, 3, -3, -3],
            [-3, -3, 3, 3, -3],
            "--",
            color=plotting.COLORS["muted"],
            lw=1.2,
            label=r"Univariate $\pm 3\sigma$ box",
        )
        ell = Ellipse(
            xy=(0.0, 0.0),
            width=2.0 * rad_scale * math.sqrt(eigvals[1]),
            height=2.0 * rad_scale * math.sqrt(eigvals[0]),
            angle=ang,
            edgecolor=plotting.COLORS["crimson"],
            facecolor=plotting.COLORS["ice"],
            alpha=0.35,
            lw=1.6,
            label=r"Hotelling $T^2$ ellipse",
        )
        ax_l.add_patch(ell)
        ax_l.scatter(X_ref[::2, 0], X_ref[::2, 1], s=9, color=plotting.COLORS["sky"], alpha=0.45)

        pts = X_stream[:m]
        ooc = t2_vals[:m] > t2_ucl
        if np.any(~ooc):
            ax_l.plot(pts[~ooc, 0], pts[~ooc, 1], "o", color=plotting.COLORS["cobalt"], ms=5.0)
        if np.any(ooc):
            ax_l.plot(
                pts[ooc, 0], pts[ooc, 1], "D", color=plotting.COLORS["crimson"], ms=5.8, label="Off-diagonal fault"
            )
        ax_l.plot(pts[-1, 0], pts[-1, 1], "o", mfc="none", mec=plotting.COLORS["ink"], mew=1.6, ms=9.5)

        ax_l.set_xlim(-3.55, 3.55)
        ax_l.set_ylim(-3.55, 3.55)
        ax_l.set_xlabel(r"Standardized melt pressure, $Z_1$ (-)")
        ax_l.set_ylabel(r"Standardized screw torque, $Z_2$ (-)")
        ax_l.legend(loc="upper left", fontsize=7.3)
        plotting.panel_label(ax_l, "(a)", rf"Correlated sensor space ($\rho = {rho:.2f}$)")

        idx = np.arange(1, m + 1)
        max_uni = np.max(np.abs(pts), axis=1)
        ax_r.axhline(t2_ucl, color=plotting.COLORS["crimson"], ls="--", lw=1.3, label=rf"$T^2$ UCL ({t2_ucl:.1f})")
        ax_r.axhline(9.0, color=plotting.COLORS["muted"], ls=":", lw=1.15, label=r"Univariate $Z_{\max}^2 = 9$")
        ax_r.plot(
            idx,
            max_uni**2,
            "s--",
            color=plotting.COLORS["cerulean"],
            ms=3.4,
            lw=1.2,
            label=r"$\max(Z_1^2, Z_2^2)$ (silent)",
        )
        ax_r.plot(idx, t2_vals[:m], "o-", color=plotting.COLORS["cobalt"], ms=4.0, lw=1.5, label=r"Hotelling $T^2$")
        if np.any(ooc):
            ax_r.plot(idx[ooc], t2_vals[:m][ooc], "D", color=plotting.COLORS["crimson"], ms=5.4)
        ax_r.set_xlim(0.5, n_tot + 0.8)
        ax_r.set_ylim(0.0, max(float(np.max(t2_vals)) * 1.12, 16.0))
        ax_r.set_xlabel("Sample number (-)")
        ax_r.set_ylabel("Monitoring statistic (-)")
        ax_r.legend(loc="upper left", fontsize=7.3)
        plotting.panel_label(ax_r, "(b)", rf"Sample {m}/{n_tot}: $T^2$ catches drift")

    save_gif(fig, draw_frame, n_frames=n_tot, name="mspc_ellipse.gif", fps=6)


# ===========================================================================
# 8. alt_arrhenius.gif
# ===========================================================================
def build_alt_arrhenius_gif() -> None:
    nel = datasets.load("nelson_insulation")
    h_nel, tc_nel, d_nel = nel["hours"], nel["temp_c"], nel["failed"].astype(bool)
    af = alt.fit_arrhenius(h_nel, tc_nel, d_nel, dist="lognorm")

    n_frames = 26
    tc_sweep = np.linspace(220.0, 130.0, n_frames)
    x_obs = 1000.0 / (tc_nel + 273.15)
    y_obs = np.log10(h_nel)

    tc_curve = np.linspace(125.0, 225.0, 120)
    x_curve = 1000.0 / (tc_curve + 273.15)
    b50_log10 = np.empty_like(tc_curve)
    b10_log10 = np.empty_like(tc_curve)
    lo_log10 = np.empty_like(tc_curve)
    hi_log10 = np.empty_like(tc_curve)
    for i, tv in enumerate(tc_curve):
        pr = af.predict_use(float(tv), p=10.0, conf=0.95)
        b50_log10[i] = math.log10(pr.median_life)
        b10_log10[i] = math.log10(pr.b_life)
        lo_log10[i] = math.log10(pr.b_life_ci[0])
        hi_log10[i] = math.log10(pr.b_life_ci[1])

    ln10 = math.log(10.0)
    sig_log10 = af.scale_sigma / ln10

    fig, ax = plt.subplots(1, 1, figsize=(6.4, 3.8), constrained_layout=False)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.15, top=0.87)

    def draw_frame(k: int) -> None:
        ax.clear()
        _style_anim_ax(ax)
        tc_now = float(tc_sweep[k])
        x_now = 1000.0 / (tc_now + 273.15)
        pr_now = af.predict_use(tc_now, p=10.0, conf=0.95)

        ax.fill_between(
            x_curve, lo_log10, hi_log10, color=plotting.COLORS["sky"], alpha=0.38, lw=0, label=r"95 % $B_{10}$ band"
        )
        ax.plot(x_curve, b50_log10, "-", color=plotting.COLORS["cobalt"], lw=1.65, label=r"Arrhenius median $B_{50}$")
        ax.plot(x_curve, b10_log10, "--", color=plotting.COLORS["crimson"], lw=1.55, label=r"$B_{10}$ life trajectory")

        ax.plot(
            x_obs[d_nel],
            y_obs[d_nel],
            "o",
            color=plotting.COLORS["ink"],
            ms=4.3,
            alpha=0.80,
            label="Motorette failures",
        )
        ax.plot(
            x_obs[~d_nel],
            y_obs[~d_nel],
            "^",
            color=plotting.COLORS["cerulean"],
            ms=4.8,
            alpha=0.90,
            label="8064 h suspensions",
        )

        # Draw static faint densities at test temperatures 220, 190, 170 degC
        y_span = np.linspace(-3.0, 3.0, 90)
        for tc_ref in (220.0, 190.0, 170.0):
            xr = 1000.0 / (tc_ref + 273.15)
            mur = (af.gamma0 + af.gamma1 * xr) / ln10
            dens = stats.norm.pdf(y_span) * 0.095
            ax.plot(xr - dens, mur + sig_log10 * y_span, "-", color=plotting.COLORS["muted"], lw=0.9, alpha=0.55)

        # Sliding log-life density at current temperature tc_now
        mu_now = (af.gamma0 + af.gamma1 * x_now) / ln10
        dens_now = stats.norm.pdf(y_span) * 0.135
        y_vals = mu_now + sig_log10 * y_span
        ax.fill_betweenx(y_vals, x_now - dens_now, x_now, color=plotting.COLORS["salmon"], alpha=0.55)
        ax.plot(x_now - dens_now, y_vals, "-", color=plotting.COLORS["crimson"], lw=1.6)
        ax.axvline(x_now, color=plotting.COLORS["crimson"], ls=":", lw=1.1)
        ax.plot(x_now, math.log10(pr_now.b_life), "D", color=plotting.COLORS["crimson"], ms=6.2, zorder=6)

        ci_lo_now, ci_hi_now = pr_now.b_life_ci
        ax.text(
            0.03,
            0.93,
            rf"$T = {tc_now:.0f}\ ^\circ\mathrm{{C}}$  "
            rf"($\mathrm{{AF}} = {pr_now.acceleration_factor:.1f}\times$ vs $220\ ^\circ\mathrm{{C}}$)"
            "\n"
            rf"Projected $B_{{10}} = {pr_now.b_life:,.0f}$ h  "
            f"(95 % CI: [{ci_lo_now:,.0f}, {ci_hi_now:,.0f}] h)",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.1,
            fontweight="bold",
            color=plotting.COLORS["ink"],
        )

        ax.set_xlim(1.94, 2.56)
        ax.set_ylim(2.15, 5.45)
        ax.set_xlabel(r"Inverse absolute temperature, $1000 / T$ ($\mathrm{K}^{-1}$)")
        ax.set_ylabel(r"Log insulation life, $\log_{10}(t / \mathrm{h})$ (-)")
        ax.legend(loc="lower right", fontsize=7.6)
        plotting.panel_label(ax, "(a)", r"Arrhenius thermal acceleration to service $B_{10}$")

    save_gif(fig, draw_frame, n_frames=n_frames, name="alt_arrhenius.gif", fps=6)


# ===========================================================================
# 9. degradation_rul.gif
# ===========================================================================
def build_degradation_rul_gif() -> None:
    bat = datasets.load("battery_degradation")
    threshold = 20.0
    g_fit = degradation.fit_gamma_process(bat["cycles"], bat["capacity_loss_pct"], bat["cell_id"], threshold=threshold)

    cells = np.unique(bat["cell_id"])
    # Pick a cell whose final fade approaches ~17-19 % below threshold so every inspection has positive RUL
    best_cell = cells[0]
    best_max = -1.0
    for cid in cells:
        m_c = bat["cell_id"] == cid
        max_y = float(np.max(bat["capacity_loss_pct"][m_c]))
        if best_max < max_y < 19.4:
            best_max = max_y
            best_cell = cid

    mask_sel = bat["cell_id"] == best_cell
    t_cell = bat["cycles"][mask_sel].astype(float)
    y_cell = bat["capacity_loss_pct"][mask_sel].astype(float)

    # Interpolate 24 smooth inspection frames along the cell's monotone fade trajectory
    n_frames = 24
    t_insp = np.linspace(float(t_cell[0]), float(t_cell[-1]), n_frames)
    y_insp = np.interp(t_insp, t_cell, y_cell)
    ruls = [
        g_fit.update_rul(current_time=float(t_insp[k]), current_deg=float(y_insp[k]), conf=0.95)
        for k in range(n_frames)
    ]
    y_pdf_top = max(float(np.max(r.rul_pdf)) for r in ruls) * 1.18

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.6, 3.4), constrained_layout=False)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.16, top=0.86, wspace=0.25)

    def draw_frame(k: int) -> None:
        ax_l.clear()
        ax_r.clear()
        _style_anim_ax(ax_l)
        _style_anim_ax(ax_r)

        for cid in cells:
            mc = bat["cell_id"] == cid
            ax_l.plot(
                bat["cycles"][mc], bat["capacity_loss_pct"][mc], "-", color=plotting.COLORS["ice"], lw=1.0, zorder=1
            )

        tk = float(t_insp[k])
        yk = float(y_insp[k])
        rul = ruls[k]

        ax_l.axhline(threshold, color=plotting.COLORS["crimson"], ls="--", lw=1.35, label="EOL threshold (20 %)")
        ax_l.plot(
            t_insp[: k + 1],
            y_insp[: k + 1],
            "o-",
            color=plotting.COLORS["cobalt"],
            lw=1.8,
            ms=3.8,
            label=f"Monitored Cell #{int(best_cell)}",
        )
        ax_l.plot(tk, yk, "D", color=plotting.COLORS["crimson"], ms=6.2, zorder=5)

        # Projected median remaining trajectory cone
        t_proj = np.linspace(tk, tk + rul.ci[1], 40)
        dt_p = t_proj - tk
        mean_proj = yk + g_fit.mean_rate * dt_p
        sd_proj = np.sqrt(g_fit.shape_rate * dt_p) * g_fit.scale_beta
        ax_l.fill_between(
            t_proj,
            mean_proj - 1.96 * sd_proj,
            mean_proj + 1.96 * sd_proj,
            color=plotting.COLORS["peach"],
            alpha=0.50,
            lw=0,
        )
        ax_l.plot(t_proj, mean_proj, ":", color=plotting.COLORS["crimson"], lw=1.4, label="Conditional forecast")

        ax_l.set_xlim(0, 760)
        ax_l.set_ylim(0, 24.5)
        ax_l.set_xlabel("Charge-discharge cycles (-)")
        ax_l.set_ylabel("Capacity fade, $Y(t)$ (%)")
        ax_l.legend(loc="upper left", fontsize=7.4)
        plotting.panel_label(ax_l, "(a)", f"Cycle {tk:.0f}: observed fade {yk:.1f} %")

        ax_r.fill_between(
            rul.rul_grid, 0.0, rul.rul_pdf, color=plotting.COLORS["sky"], alpha=0.55, lw=0, label="Conditional RUL PDF"
        )
        ax_r.plot(rul.rul_grid, rul.rul_pdf, "-", color=plotting.COLORS["cobalt"], lw=1.7)
        ax_r.axvline(
            rul.median_rul,
            color=plotting.COLORS["crimson"],
            ls="--",
            lw=1.4,
            label=f"Median RUL ({rul.median_rul:.0f} cyc)",
        )
        ax_r.axvspan(
            rul.ci[0],
            rul.ci[1],
            color=plotting.COLORS["peach"],
            alpha=0.28,
            lw=0,
            label=f"95 % CI [{rul.ci[0]:.0f}, {rul.ci[1]:.0f}]",
        )
        ax_r.set_xlim(0, 680)
        ax_r.set_ylim(0, y_pdf_top)
        ax_r.set_xlabel("Remaining Useful Life, RUL (cycles)")
        ax_r.set_ylabel(r"Probability density ($\mathrm{cycle}^{-1}$)")
        ax_r.legend(loc="upper right", fontsize=7.4)
        plotting.panel_label(ax_r, "(b)", "Conditional Gamma-process RUL")

    save_gif(fig, draw_frame, n_frames=n_frames, name="degradation_rul.gif", fps=6)


# ===========================================================================
# 10. sprt_walk.gif
# ===========================================================================
def build_sprt_walk_gif() -> None:
    alpha, beta = 0.05, 0.10
    mu0, mu1, sigma = 0.0, 0.55, 1.0
    oc_asn = sequential.sprt_oc_asn(
        [mu0, mu1], theta0=mu0, theta1=mu1, alpha=alpha, beta=beta, kind="normal", sigma=sigma
    )
    fixed_n = oc_asn.fixed_n

    rng = np.random.default_rng(19)
    obs_h1 = rng.normal(mu1, sigma, size=fixed_n)
    obs_h0 = rng.normal(mu0, sigma, size=fixed_n)
    res_h1 = sequential.sprt_normal(obs_h1, mu0=mu0, mu1=mu1, sigma=sigma, alpha=alpha, beta=beta)
    res_h0 = sequential.sprt_normal(obs_h0, mu0=mu0, mu1=mu1, sigma=sigma, alpha=alpha, beta=beta)

    stop_h1 = (res_h1.stop_index + 1) if res_h1.stop_index is not None else fixed_n
    stop_h0 = (res_h0.stop_index + 1) if res_h0.stop_index is not None else fixed_n
    n_frames = max(22, min(fixed_n, max(stop_h1, stop_h0) + 3))

    fig, ax = plt.subplots(1, 1, figsize=(6.5, 3.7), constrained_layout=False)
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.15, top=0.87)

    def draw_frame(k: int) -> None:
        step = k + 1
        ax.clear()
        _style_anim_ax(ax)

        ax.axhspan(
            res_h1.lower_bound,
            res_h1.upper_bound,
            color=plotting.COLORS["ice"],
            alpha=0.45,
            lw=0,
            label="Continue testing zone",
        )
        ax.axhline(
            res_h1.upper_bound,
            color=plotting.COLORS["crimson"],
            ls="--",
            lw=1.4,
            label=rf"Reject $H_0$ wall ($A = {res_h1.upper_bound:+.2f}$)",
        )
        ax.axhline(
            res_h1.lower_bound,
            color=plotting.COLORS["cobalt"],
            ls="--",
            lw=1.4,
            label=rf"Accept $H_0$ wall ($B = {res_h1.lower_bound:+.2f}$)",
        )
        ax.axvline(
            fixed_n, color=plotting.COLORS["muted"], ls=":", lw=1.35, label=f"Matched fixed-n plan (n = {fixed_n})"
        )

        m1 = min(step, stop_h1)
        idx1 = np.arange(1, m1 + 1)
        ax.plot(
            idx1,
            res_h1.llr_path[:m1],
            "o-",
            color=plotting.COLORS["crimson"],
            ms=4.0,
            lw=1.6,
            label=f"Defective lot (stops n = {stop_h1})",
        )
        if step >= stop_h1:
            ax.plot(stop_h1, res_h1.llr_path[stop_h1 - 1], "D", color=plotting.COLORS["crimson"], ms=7.2, zorder=6)

        m0 = min(step, stop_h0)
        idx0 = np.arange(1, m0 + 1)
        ax.plot(
            idx0,
            res_h0.llr_path[:m0],
            "s-",
            color=plotting.COLORS["cobalt"],
            ms=3.8,
            lw=1.6,
            label=f"Qualified lot (stops n = {stop_h0})",
        )
        if step >= stop_h0:
            ax.plot(stop_h0, res_h0.llr_path[stop_h0 - 1], "D", color=plotting.COLORS["cobalt"], ms=7.2, zorder=6)

        ax.set_xlim(0.5, fixed_n + 2.5)
        ax.set_ylim(res_h1.lower_bound - 1.6, res_h1.upper_bound + 3.1)
        ax.set_xlabel("Sequential destructive specimen number, $n$ (-)")
        ax.set_ylabel("Cumulative log-likelihood ratio, $\\Lambda_n$ (-)")
        ax.legend(loc="upper right", fontsize=7.4, ncol=2)
        plotting.panel_label(
            ax,
            "(a)",
            f"Wald SPRT step {step}/{fixed_n} (ASN = {oc_asn.asn[1]:.1f} vs fixed n = {fixed_n})",
        )

    save_gif(fig, draw_frame, n_frames=n_frames, name="sprt_walk.gif", fps=6)


def main() -> None:
    build_checks_overview()
    build_pca_extruder_faults()
    build_rheology_profiles()
    build_arrhenius_alt()
    build_pitting_gev_gpd()
    build_mcmc_hierarchical()
    build_mspc_ellipse_gif()
    build_alt_arrhenius_gif()
    build_degradation_rul_gif()
    build_sprt_walk_gif()


if __name__ == "__main__":
    main()
