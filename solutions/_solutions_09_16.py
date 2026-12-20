"""Worked solutions for Chapters 09 through 16 (24 solved exercises across Parts III and IV)."""

from __future__ import annotations

import sys
from pathlib import Path

_NB_DIR = str(Path(__file__).resolve().parents[1] / "notebooks")
if _NB_DIR not in sys.path:
    sys.path.insert(0, _NB_DIR)

from _helpers import code, md  # noqa: E402

SOLUTIONS_09_16: dict[str, dict] = {}

# ===========================================================================
# 09 · Block Maxima and Generalized Extreme Value Return Levels
# ===========================================================================
SOLUTIONS_09_16["09_extreme_value_gev"] = {
    "title": "09 · Block Maxima and Generalized Extreme Value Return Levels",
    "imports": [
        "from scipy import optimize, special, stats",
        "from engstat_adv import datasets, extremes",
    ],
    "setup": "",
    "answers": [
        # --- Exercise 1 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Load `astana_steppe_extremes` (60 annual summer maxima and winter minima in degrees Celsius). Because Extreme Value Theory models upper-tail block maxima, negate the winter minima via $M_{\mathrm{cold}} = -T_{\mathrm{min}}$ so extreme winter cold snaps become positive cold-magnitude maxima, then transform return levels and interval endpoints back to signed Celsius temperatures.
2. Fit Generalized Extreme Value (GEV) models to both seasonal series with `extremes.fit_gev` and evaluate the $T$ year return level $z_T$, which expresses the block maximum exceeded on average once every $T$ years by adding a shape-warped logarithmic tail factor to the typical annual maximum location $\mu$:

$$
z_T = \mu + \frac{\sigma}{\xi}\left[\left(-\ln\left(1 - \frac{1}{T}\right)\right)^{-\xi} - 1\right]
$$

| Symbol | Meaning | Units |
|---|---|---|
| $z_T$ | Design return level exceeded with annual probability $1 / T$ | $^\circ\mathrm{C}$ |
| $\mu, \sigma$ | GEV block-maximum location and positive scale parameters | $^\circ\mathrm{C}$ |
| $\xi$ | Tail shape index controlling bounded (for $\xi < 0$ tails), Gumbel (for $\xi = 0$ tails), or heavy (for $\xi > 0$ tails) decay | - |
| $T$ | Design return period | $\mathrm{yr}$ |

3. Compare symmetric delta-method 95 % intervals against asymmetric profile-likelihood 95 % intervals at $T = 50$ and $T = 100$ years, and plot both seasonal return-level curves across $T \in [1.08, 200]$ years."""
            ),
            code(
                r"""astana = datasets.load("astana_steppe_extremes")
summer_max = astana["summer_max_c"]
winter_min = astana["winter_min_c"]
cold_mag = -winter_min

gev_sum = extremes.fit_gev(summer_max, method="mle")
gev_win = extremes.fit_gev(cold_mag, method="mle")

heading("Astana Continental Steppe GEV Parameter Estimates")
print(f"Summer max : mu = {gev_sum.loc:.3f} degC, sigma = {gev_sum.scale:.3f} degC, xi = {gev_sum.shape_xi:+.4f}")
print(f"Winter -min: mu = {gev_win.loc:.3f} degC, sigma = {gev_win.scale:.3f} degC, xi = {gev_win.shape_xi:+.4f}")

sum_prof: dict[int, extremes.ReturnLevelResult] = {}
win_prof: dict[int, extremes.ReturnLevelResult] = {}

for T in (50, 100):
    s_del = gev_sum.return_level(T, ci_method="delta")
    s_pro = gev_sum.return_level(T, ci_method="profile")
    w_del = gev_win.return_level(T, ci_method="delta")
    w_pro = gev_win.return_level(T, ci_method="profile")
    sum_prof[T] = s_pro
    win_prof[T] = w_pro
    print(
        f"\nT = {T:3d} yr Summer Max : {s_del.level:.2f} degC | "
        f"Delta [{s_del.ci_low:.2f}, {s_del.ci_high:.2f}] | "
        f"Profile [{s_pro.ci_low:.2f}, {s_pro.ci_high:.2f}]"
    )
    print(
        f"T = {T:3d} yr Winter Min : {-w_del.level:.2f} degC | "
        f"Delta [{-w_del.ci_high:.2f}, {-w_del.ci_low:.2f}] | "
        f"Profile [{-w_pro.ci_high:.2f}, {-w_pro.ci_low:.2f}]"
    )

s100_del = gev_sum.return_level(100, ci_method="delta")
s100_pro = sum_prof[100]
w100_del = gev_win.return_level(100, ci_method="delta")
w100_pro = win_prof[100]

assert gev_sum.shape_xi < 0.0 and gev_win.shape_xi < 0.0
assert s100_pro.ci_high - s100_pro.level > s100_pro.level - s100_pro.ci_low
assert w100_pro.ci_high > w100_del.ci_high + 4.0

periods = np.geomspace(1.08, 200.0, 60)
n_yr = summer_max.size
p_emp = (np.arange(1, n_yr + 1) - 0.44) / (n_yr + 0.12)
T_emp = 1.0 / (1.0 - p_emp)

fig, (ax_a, ax_b) = plotting.figure(1, 2)

for ax, fit, prof_map, emp_sorted, col, ylabel in (
    (ax_a, gev_sum, sum_prof, np.sort(summer_max), plotting.COLORS["crimson"], r"Summer maximum temperature ($^\circ\mathrm{C}$)"),
    (ax_b, gev_win, win_prof, np.sort(cold_mag), plotting.COLORS["cobalt"], r"Winter cold magnitude $-T_{\min}$ ($^\circ\mathrm{C}$)"),
):
    rls = [fit.return_level(float(p), ci_method="delta") for p in periods]
    lv = np.array([r.level for r in rls])
    lo = np.array([r.ci_low for r in rls])
    hi = np.array([r.ci_high for r in rls])
    ax.fill_between(periods, lo, hi, color=plotting.COLORS["ice"], alpha=0.8, label="95 % delta CI")
    ax.plot(periods, lv, "-", color=col, lw=1.7, label="Fitted GEV curve")
    ax.plot(T_emp, emp_sorted, "o", color=plotting.COLORS["ink"], ms=3.5, alpha=0.75, label="Gringorten empirical")
    for idx_t, T_mark in enumerate((50, 100)):
        rp = prof_map[T_mark]
        lbl = "95 % profile CI" if idx_t == 0 else None
        ax.errorbar(
            [float(T_mark)],
            [rp.level],
            yerr=[[rp.level - rp.ci_low], [rp.ci_high - rp.level]],
            fmt="s",
            color=plotting.COLORS["plum"],
            ms=4.8,
            capsize=3.5,
            lw=1.4,
            label=lbl,
        )
    ax.set_xscale("log")
    ax.set_xlabel(r"Return period $T$ (yr)")
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right")

plotting.panel_label(ax_a, "(a)", "Summer heat design levels")
plotting.panel_label(ax_b, "(b)", "Winter cold-snap magnitudes")
plt.show()"""
            ),
            md(
                r"""**How to Read the Figure:** Panel (a) plots the 60 sorted annual summer maxima against logarithmic return period $T$, showing mild downward reverse-Weibull curvature (where $\hat\xi = -0.1009 < 0$ reflects solar-radiation and convective mixing ceilings) alongside asymmetric profile-likelihood error bars at 50 and 100 years. Panel (b) plots negated winter minima $\mathstrut -T_{\mathrm{min}}$, where $\hat\xi = -0.0303$ lies very close to $\xi = 0$ Gumbel behavior, producing an almost straight return curve on logarithmic $T$ axes whose profile-likelihood upper tail stretches sharply above the symmetric delta-method band.

**Engineering Takeaway:** For a 100-year continental steppe process plant, the point-estimate ambient design envelope spans -50.52 $^\circ\mathrm{C}$ to +44.10 $^\circ\mathrm{C}$, but relying on symmetric delta-method bounds understates extreme tail uncertainty because positive $\xi$ values remain statistically plausible in a 60-year weather record. At $T = 100$ years, the winter profile-likelihood lower bound reaches -61.92 $^\circ\mathrm{C}$ versus -56.58 $^\circ\mathrm{C}$ under the delta method, a $5.3$ $^\circ\mathrm{C}$ difference that requires low-temperature killed carbon steel or stainless alloy piping rather than ordinary structural carbon steel to prevent brittle fracture."""
            ),
        ],
        # --- Exercise 2 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Generate heavy-tailed Fréchet structural load maxima with known location $\mu = 40.0$ $\mathrm{kPa}$, scale $\sigma = 6.0$ $\mathrm{kPa}$, and positive shape $\xi = +0.28$, comparing a single 80-year record and 60 Monte Carlo campaigns against the naive Gaussian bell-curve quantile extrapolation:

$$
\hat z_{T,\mathrm{Gauss}} = \bar x + \Phi^{-1}\!\left(1 - \frac{1}{T}\right) s
$$

| Symbol | Meaning | Units |
|---|---|---|
| $\hat z_{T,\mathrm{Gauss}}$ | Naive normal-tail $T$ year load extrapolation | $\mathrm{kPa}$ |
| $\bar x, s$ | Sample mean and sample standard deviation of annual maxima | $\mathrm{kPa}$ |
| $\Phi^{-1}(1 - 1 / T)$ | Standard normal upper quantile at exceedance probability $1 / T$ | - |

2. Evaluate the true Fréchet quantile, fitted GEV MLE quantile, and naive Gaussian quantile across return periods $T \in \{10, 25, 50, 100, 250\}$ years to quantify the downward load underestimation caused by super-exponential Gaussian tail decay."""
            ),
            code(
                r"""mu_true, sig_true, xi_true = 40.0, 6.0, 0.28
rng = np.random.default_rng(902)


def draw_gev(n_obs: int, rng_obj: np.random.Generator) -> np.ndarray:
    u = rng_obj.uniform(1e-12, 1.0 - 1e-12, size=n_obs)
    w = -np.log(-np.log(u))
    return mu_true + sig_true * np.expm1(xi_true * w) / xi_true


def true_gev_rl(period: float) -> float:
    w = -np.log(-np.log1p(-1.0 / period))
    return float(mu_true + sig_true * np.expm1(xi_true * w) / xi_true)


sample_80 = draw_gev(80, rng)
fit_frechet = extremes.fit_gev(sample_80, method="mle")
x_bar = float(np.mean(sample_80))
s_emp = float(np.std(sample_80, ddof=1))

heading("Frechet (xi = +0.28) vs. Naive Gaussian Return-Level Extrapolation")
for T in (10, 25, 50, 100, 250):
    z_true = true_gev_rl(T)
    z_gev = fit_frechet.return_level(T).level
    z_norm = x_bar + float(stats.norm.ppf(1.0 - 1.0 / T)) * s_emp
    print(
        f"T = {T:3d} yr | True = {z_true:6.2f} kPa | GEV Fit = {z_gev:6.2f} kPa | "
        f"Naive Gaussian = {z_norm:6.2f} kPa (shortfall = {z_true - z_norm:+6.2f} kPa)"
    )

# Monte Carlo average bias at T = 100 years across 60 independent 80-year records
norm_100 = np.empty(60, dtype=float)
gev_100 = np.empty(60, dtype=float)
z_crit_100 = float(stats.norm.ppf(0.99))
for k in range(60):
    xk = draw_gev(80, rng)
    norm_100[k] = float(np.mean(xk)) + z_crit_100 * float(np.std(xk, ddof=1))
    gev_100[k] = extremes.fit_gev(xk, method="lmoments").return_level(100).level

z100_true = true_gev_rl(100.0)
shortfall_pct = 100.0 * (z100_true - float(np.mean(norm_100))) / z100_true
print(
    f"\nMC 60x80-yr T=100 mean: True = {z100_true:.2f} kPa, "
    f"GEV L-moments = {np.mean(gev_100):.2f} kPa, Naive Gaussian = {np.mean(norm_100):.2f} kPa "
    f"({shortfall_pct:.1f} % mean underestimation)"
)

assert float(np.mean(norm_100)) < 0.83 * z100_true
assert abs(float(np.mean(gev_100)) - z100_true) < 3.0"""
            ),
            md(
                r"""**Engineering Takeaway:** Because a Gaussian density decays as $\exp(-z^2 / 2)$ whereas a Fréchet tail with $\xi = +0.28$ decays algebraically as $z^{-1/\xi - 1}$, applying $\bar x + 2.326 s$ at $T = 100$ years underestimates the true $96.26$ $\mathrm{kPa}$ structural load by roughly 21 % on average, predicting about $76$ $\mathrm{kPa}$ (and falling nearly 30 % short at $T = 250$ years). In wind-gust bracing or flare-header pressure relief sizing, a 21 % downward bias consumes virtually an entire 1.25 allowable-stress safety factor, turning a nominal 100-year design into an event exceeded roughly once every 25 to 30 years."""
            ),
        ],
        # --- Exercise 3 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Sort the $n$ annual maxima in ascending order $x_{(0)} \le x_{(1)} \le \dots \le x_{(n-1)}$ and evaluate Hosking's unbiased sample probability-weighted moments $b_0, b_1, b_2$, where the numerator weights each order statistic by the combinatorial count of smaller observations and the denominator normalizes by total ordered subsets:

$$
b_r = \frac{1}{n}\sum_{j=r}^{n-1} \frac{\binom{j}{r}}{\binom{n - 1}{r}}\, x_{(j)}, \qquad r \in \{0, 1, 2\}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $b_0, b_1, b_2$ | Unbiased sample probability-weighted moments of orders $0, 1, 2$ | $^\circ\mathrm{C}$ |
| $x_{(j)}$ | Ascending-sorted block maximum at 0-based rank $j$ | $^\circ\mathrm{C}$ |
| $l_1, l_2, t_3$ | Sample L-location, L-scale, and dimensionless L-skewness $l_3 / l_2$ | $^\circ\mathrm{C}$, $^\circ\mathrm{C}$, - |

2. Convert $(b_0, b_1, b_2)$ into sample L-moments $l_1 = b_0$, $l_2 = 2 b_1 - b_0$, $l_3 = 6 b_2 - 6 b_1 + b_0$, and L-skewness $t_3 = l_3 / l_2$, solve the exact theoretical GEV L-skewness equation $2(3^{\xi} - 1)/(2^{\xi} - 1) - 3 = t_3$ for $\hat\xi$ via `scipy.optimize.brentq`, recover $(\hat\sigma, \hat\mu)$, and verify machine-precision agreement with `extremes.fit_gev(..., method='lmoments')`."""
            ),
            code(
                r"""x_sorted = np.sort(summer_max)
n = x_sorted.size
j = np.arange(n, dtype=float)

# Unbiased probability-weighted moments b0, b1, b2
b0 = float(np.mean(x_sorted))
b1 = float(np.dot(j, x_sorted) / (n * (n - 1.0)))
b2 = float(np.dot(j * (j - 1.0), x_sorted) / (n * (n - 1.0) * (n - 2.0)))

# Sample L-moments and L-skewness ratio t3
l1 = b0
l2 = 2.0 * b1 - b0
l3 = 6.0 * b2 - 6.0 * b1 + b0
t3 = l3 / l2


def gev_tau3(xi: float) -> float:
    if abs(xi) < 1e-9:
        return 2.0 * (np.log(3.0) / np.log(2.0)) - 3.0
    return 2.0 * (np.expm1(xi * np.log(3.0)) / np.expm1(xi * np.log(2.0))) - 3.0


xi_hat = float(optimize.brentq(lambda xi: gev_tau3(xi) - t3, -0.94, 0.94, xtol=1e-14))
gamma_1m = float(np.exp(special.gammaln(1.0 - xi_hat)))
scale_hat = l2 * xi_hat / (gamma_1m * np.expm1(xi_hat * np.log(2.0)))
loc_hat = l1 - scale_hat * (gamma_1m - 1.0) / xi_hat

ref_lm = extremes.fit_gev(summer_max, method="lmoments")

heading("Plain-NumPy L-Moments vs. engstat_adv.extremes.fit_gev(method='lmoments')")
print(f"PWMs         : b0 = {b0:.6f}, b1 = {b1:.6f}, b2 = {b2:.6f} (t3 = {t3:+.6f})")
print(f"From-scratch : mu = {loc_hat:.8f}, sigma = {scale_hat:.8f}, xi = {xi_hat:+.8f}")
print(f"engstat_adv  : mu = {ref_lm.loc:.8f}, sigma = {ref_lm.scale:.8f}, xi = {ref_lm.shape_xi:+.8f}")

assert np.isclose(loc_hat, ref_lm.loc, rtol=1e-11, atol=1e-11)
assert np.isclose(scale_hat, ref_lm.scale, rtol=1e-11, atol=1e-11)
assert np.isclose(xi_hat, ref_lm.shape_xi, rtol=1e-11, atol=1e-11)"""
            ),
            md(
                r"""**Engineering Takeaway:** Because L-moments are linear combinations of order statistics rather than cubed sample deviations, they avoid the severe small-sample downward bias and numerical divergence that afflict method-of-moments skewness and unseeded MLE on short 15-to-30-year hydrometeorological or corrosion inspection records. Here the L-moment estimates $\hat\mu = 36.72$ $^\circ\mathrm{C}$, $\hat\sigma = 2.02$ $^\circ\mathrm{C}$, and $\hat\xi = -0.111$ sit right beside the full MLE values while requiring only a 1D monotone root solve, which is why `extremes.fit_gev` uses Hosking's L-moments as its guaranteed starting seed."""
            ),
        ],
    ],
}

# ===========================================================================
# 10 · Peaks Over Threshold and Pitting-Corrosion Upscaling
# ===========================================================================
SOLUTIONS_09_16["10_peaks_over_threshold_gpd"] = {
    "title": "10 · Peaks Over Threshold and Pitting-Corrosion Upscaling",
    "imports": [
        "from scipy import optimize",
        "from engstat_adv import datasets, extremes",
    ],
    "setup": "",
    "answers": [
        # --- Exercise 1 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Load `duplex_pitting_coupons` (ultrasonic pit depths $\ge 70$ $\mu\mathrm{m}$ across 24 duplex stainless-steel coupons totaling $A_0 = 0.24$ $\mathrm{m}^2$ of scanned area) and evaluate the empirical Mean Residual Life curve $e(u) = \mathrm{E}[X - u \mid X > u]$ across $u \in [70, 180]$ $\mu\mathrm{m}$ via `extremes.mean_residual_life`.
2. Fit a Generalized Pareto Distribution (GPD) above $u_0 = 110$ $\mu\mathrm{m}$. Under a Poisson point process of pits exceeding $u_0$ with expected count $\Lambda = n_u (A / A_0)$ over target pipe area $A$, the probability that the deepest pit $M_A$ on the pipe exceeds wall allowance $w$ follows from thinning the Poisson rate by the GPD survival tail:

$$
\Pr(M_A > w) = 1 - \exp\!\left[-\Lambda \left(1 + \frac{\xi (w - u_0)}{\sigma_{u_0}}\right)_+^{-1/\xi}\right]
$$

| Symbol | Meaning | Units |
|---|---|---|
| $M_A$ | Deepest corrosion pit depth across upscaled surface area $A$ | $\mu\mathrm{m}$ |
| $u_0, \sigma_{u_0}, \xi$ | Threshold, GPD excess scale at $u_0$, and dimensionless tail shape | $\mu\mathrm{m}$, $\mu\mathrm{m}$, - |
| $\Lambda$ | Expected count of pits exceeding $u_0$ on area $A$, equal to $n_u (A / A_0)$ | - |
| $w$ | Design corrosion wall allowance equal to $1200$ $\mu\mathrm{m}$ | $\mu\mathrm{m}$ |

3. Upscale 1000-fold from $0.24$ $\mathrm{m}^2$ to the $240$ $\mathrm{m}^2$ brine-header pipe via `gpd.upscale_area(area_ratio=1000.0, wall_thickness=1200.0)` and plot both the Mean Residual Life diagnostic and the area-upscaling risk curve."""
            ),
            code(
                r"""pitting = datasets.load("duplex_pitting_coupons")
depths = pitting["depth_um"]

u_grid = np.linspace(70.0, 180.0, 45)
mrl = extremes.mean_residual_life(depths, thresholds=u_grid)
gpd_110 = extremes.fit_gpd(depths, threshold=110.0, method="mle")
upscaled = gpd_110.upscale_area(area_ratio=240.0 / 0.24, wall_thickness=1200.0)

heading("Duplex Pitting GPD Fit (u = 110 um) & 1000x Brine-Header Upscaling")
print(f"Coupon scan summary: n_total = {depths.size} pits >= 70 um, max observed = {np.max(depths):.1f} um")
print(gpd_110.summary())
print("\nUpscaled 240 m^2 Header Risk (wall allowance = 1200 um):")
print(upscaled.summary())

# Direct analytical verification of Poisson-GPD perforation probability
lam_pipe = gpd_110.n_exceed * 1000.0
tail_1200 = (1.0 + gpd_110.shape_xi * (1200.0 - 110.0) / gpd_110.scale) ** (-1.0 / gpd_110.shape_xi)
p_exceed_direct = float(-np.expm1(-lam_pipe * tail_1200))

assert np.isclose(upscaled.exceed_prob_wall, p_exceed_direct, rtol=1e-12)
assert upscaled.median_max_depth > 2.0 * float(np.max(depths))
assert 0.40 < upscaled.exceed_prob_wall < 0.55

fig, (ax_a, ax_b) = plotting.figure(1, 2)

ax_a.fill_between(mrl.thresholds, mrl.ci_low, mrl.ci_high, color=plotting.COLORS["ice"], alpha=0.85, label=r"95 % Student-$t$ CI")
ax_a.plot(mrl.thresholds, mrl.mean_excess, "o-", color=plotting.COLORS["cobalt"], ms=3.2, lw=1.4, label="Empirical MRL")
u_line = np.linspace(110.0, 180.0, 40)
mrl_theo = (gpd_110.scale + gpd_110.shape_xi * (u_line - 110.0)) / (1.0 - gpd_110.shape_xi)
ax_a.plot(u_line, mrl_theo, "--", color=plotting.COLORS["crimson"], lw=1.7, label=r"GPD linear trend ($u \geq 110\ \mu\mathrm{m}$)")
ax_a.axvline(110.0, color=plotting.COLORS["muted"], ls=":", lw=1.2)
ax_a.set_ylim(37.0, 88.0)
ax_a.set_xlabel(r"Candidate threshold $u$ ($\mu\mathrm{m}$)")
ax_a.set_ylabel(r"Mean excess depth $\mathbb{E}[X - u \mid X > u]$ ($\mu\mathrm{m}$)")
ax_a.legend(loc="upper left")

ratios = np.geomspace(1.0, 2500.0, 120)
up_curve = [gpd_110.upscale_area(float(ar), wall_thickness=1200.0) for ar in ratios]
med_d = np.array([r.median_max_depth for r in up_curve])
q95_d = np.array([r.q95_max_depth for r in up_curve])

ax_b.plot(ratios, med_d, "-", color=plotting.COLORS["cobalt"], lw=1.7, label="Median deepest pit")
ax_b.plot(ratios, q95_d, "-", color=plotting.COLORS["crimson"], lw=1.7, label="95th-percentile deepest pit")
ax_b.axhline(1200.0, color=plotting.COLORS["ink"], ls="--", lw=1.2, label=r"$1200\ \mu\mathrm{m}$ allowance")
ax_b.axvline(1000.0, color=plotting.COLORS["muted"], ls=":", lw=1.2)
ax_b.set_xscale("log")
ax_b.set_xlabel(r"Surface area upscaling ratio $A / A_0$ (-)")
ax_b.set_ylabel(r"Projected maximum pit depth ($\mu\mathrm{m}$)")
ax_b.legend(loc="upper left")

plotting.panel_label(ax_a, "(a)", "Mean residual life threshold check")
plotting.panel_label(ax_b, "(b)", "Poisson-GPD area upscaling")
plt.show()"""
            ),
            md(
                r"""**How to Read the Figure:** Panel (a) shows the empirical mean excess pit depth curving sharply between $70$ and $105$ $\mu\mathrm{m}$ where metastable nucleation pits contaminate the sample, before settling into an approximately linear trend above $u_0 = 110$ $\mu\mathrm{m}$ matched by the dashed GPD line with positive slope $\hat\xi / (1 - \hat\xi)$. Panel (b) tracks the median and 95th-percentile deepest pit as exposed steel surface scales from coupon scale (ratio $A / A_0 = 1$ at left) to full pipeline scale (ratio $A / A_0 = 1000$ at the dotted vertical line), crossing the dashed $1200$ $\mu\mathrm{m}$ wall-allowance line right near the $240$ $\mathrm{m}^2$ header scale.

**Engineering Takeaway:** Even though the deepest pit measured across all 24 laboratory coupons was only $513.9$ $\mu\mathrm{m}$, less than half of the $1200$ $\mu\mathrm{m}$ corrosion allowance, upscaling 1000-fold to a $240$ $\mathrm{m}^2$ sour-brine header generates $\Lambda = 1.36 \times 10^5$ expected tail pits (136 000 pits) with a slightly heavy tail (where $\hat\xi = +0.074$ holds), pushing the median maximum pit to $1182$ $\mu\mathrm{m}$, the 95th percentile to $1567$ $\mu\mathrm{m}$, and the allowance exceedance risk to $45.5$ %. Treating the raw coupon maximum as safe with a $2.3\times$ margin is a classic area-extrapolation failure in corrosion engineering; the header requires either a $\ge 1.8$ $\mathrm{mm}$ corrosion allowance or upgraded super-duplex metallurgy."""
            ),
        ],
        # --- Exercise 2 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Sweep candidate thresholds $u$ from $72$ $\mu\mathrm{m}$ (inside the bulk pit-nucleation regime) up to $220$ $\mu\mathrm{m}$ (where very few tail exceedances $n_u$ remain).
2. Because the raw GPD scale $\sigma_u = \sigma_{u_0} + \xi (u - u_0)$ grows linearly with $u$ whenever $\xi \ne 0$, compute the threshold-invariant modified scale $\hat\sigma^{\ast}$ and its delta-method standard error from the $2 \times 2$ parameter covariance matrix $\widehat{\boldsymbol{\Sigma}}$:

$$
\begin{aligned}
\hat\sigma^{\ast} &= \hat\sigma_u - \hat\xi\, u, \qquad \mathbf{g}_u = (1, -u)^{\mathsf{T}} \\
\mathrm{SE}(\hat\sigma^{\ast}) &= \sqrt{\mathbf{g}_u^{\mathsf{T}} \widehat{\boldsymbol{\Sigma}} \mathbf{g}_u}
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $\hat\sigma^{\ast}$ | Modified GPD scale invariant to threshold shifts inside the true tail | $\mu\mathrm{m}$ |
| $\hat\sigma_u, \hat\xi$ | Fitted GPD scale and shape above candidate threshold $u$ | $\mu\mathrm{m}$, - |
| $\widehat{\boldsymbol{\Sigma}}$ | Observed Fisher $2 \times 2$ covariance matrix of $(\hat\sigma_u, \hat\xi)$ | $\mu\mathrm{m}^2$ / mixed |

3. Inspect the bias-variance trade-off across $u$ to verify stability on the $[110, 165]$ $\mu\mathrm{m}$ plateau and variance inflation at extreme thresholds."""
            ),
            code(
                r"""u_candidates = np.array([72.0, 80.0, 90.0, 100.0, 110.0, 125.0, 140.0, 165.0, 190.0, 220.0])

heading("GPD Threshold Stability Sweep: Modified Scale sigma* and Shape xi")
print(f"{'u (um)':>7s} | {'n_u':>4s} | {'xi_hat':>8s} | {'SE(xi)':>7s} | {'sigma* (um)':>11s} | {'SE(sigma*)':>10s}")
print("-" * 62)

xi_list, se_xi_list, sig_star_list, se_star_list = [], [], [], []
for u_val in u_candidates:
    fit_u = extremes.fit_gpd(depths, threshold=float(u_val))
    sig_star = fit_u.scale - fit_u.shape_xi * float(u_val)
    grad = np.array([1.0, -float(u_val)])
    se_star = float(np.sqrt(max(0.0, float(grad @ fit_u.cov @ grad))))
    xi_list.append(fit_u.shape_xi)
    se_xi_list.append(float(fit_u.se[1]))
    sig_star_list.append(sig_star)
    se_star_list.append(se_star)
    print(
        f"{u_val:7.1f} | {fit_u.n_exceed:4d} | {fit_u.shape_xi:+8.4f} | "
        f"{fit_u.se[1]:7.4f} | {sig_star:11.2f} | {se_star:10.2f}"
    )

# Verify plateau stability across u in {110, 125, 140, 165} and variance explosion at u = 220
plateau_sig = sig_star_list[4:8]
assert max(plateau_sig) - min(plateau_sig) < 13.0
assert float(np.mean(sig_star_list[:4])) < float(np.mean(plateau_sig)) - 15.0
assert se_star_list[-1] > 3.5 * se_star_list[4]
assert se_xi_list[-1] > 2.2 * se_xi_list[4]"""
            ),
            md(
                r"""**Engineering Takeaway:** Choosing $u \le 100$ $\mu\mathrm{m}$ mixes shallow metastable nucleation pits with actively propagating pits, biasing $\hat\sigma^{\ast}$ downward to $26$ to $35$ $\mu\mathrm{m}$ and inflating $\hat\xi$ up to $+0.18$, whereas pushing $u$ to $220$ $\mu\mathrm{m}$ leaves only $n_u = 22$ pits and inflates $\mathrm{SE}(\hat\sigma^{\ast})$ more than fourfold to $67.1$ $\mu\mathrm{m}$. Both $\hat\sigma^{\ast} \approx 46$ to $57$ $\mu\mathrm{m}$ and $\hat\xi \approx +0.03$ to $+0.07$ stabilize within one standard error across $u \in [110, 165]$ $\mu\mathrm{m}$, confirming $u_0 = 110$ $\mu\mathrm{m}$ (retaining $n_u = 136$ pits) as the lowest threshold where asymptotic Pareto tail behavior holds without wasting tail sample size."""
            ),
        ],
        # --- Exercise 3 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Extract the strictly positive pit depth excesses $y_i = x_i - u_0 > 0$ above $u_0 = 110$ $\mu\mathrm{m}$ and write the Generalized Pareto log-likelihood over $(\sigma_u, \xi)$, which sums log-scale normalization and power-law tail decay across all $n_u$ exceedances:

$$
\begin{aligned}
\ell(\sigma_u, \xi) &= -n_u \ln \sigma_u \\
&\quad {}- \left(1 + \frac{1}{\xi}\right)\sum_{i=1}^{n_u} \ln\!\left(1 + \frac{\xi y_i}{\sigma_u}\right)
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $\ell(\sigma_u, \xi)$ | Conditional Generalized Pareto log-likelihood of pit excesses | - |
| $y_i$ | Pit depth excess $x_i - u_0 > 0$ above threshold $u_0$ | $\mu\mathrm{m}$ |
| $n_u$ | Number of pits strictly exceeding $u_0$ | - |

2. Evaluate $\xi^{-1}\ln(1 + \xi y_i / \sigma_u)$ via a fourth-order Taylor expansion whenever $\lvert \xi y_i / \sigma_u \rvert < 10^{-5}$ so $\ell(\sigma_u, \xi)$ transitions smoothly to the exponential log-likelihood $\ell_0(\sigma_u) = -n_u \ln \sigma_u - \sum y_i / \sigma_u$ as $\xi \to 0$ without $0 / 0$ cancellation. Maximize $\ell$ via `scipy.optimize.minimize` and cross-check against `extremes.fit_gpd`."""
            ),
            code(
                r"""y_exc = depths[depths > 110.0] - 110.0


def gpd_loglik_plain(scale: float, xi: float, y: np.ndarray) -> float:
    if scale <= 0.0 or not (-0.95 < xi < 1.5):
        return -np.inf
    z = y / scale
    arg = xi * z
    if xi != 0.0 and np.any(arg <= -1.0 + 1e-11):
        return -np.inf
    small = np.abs(arg) < 1e-5
    log_over_xi = np.empty_like(z)
    if np.any(small):
        zs, us = z[small], arg[small]
        log_over_xi[small] = zs * (1.0 - us * (0.5 - us * (1.0 / 3.0 - 0.25 * us)))
    if np.any(~small):
        log_over_xi[~small] = np.log1p(arg[~small]) / xi
    return float(-y.size * np.log(scale) - (1.0 + xi) * np.sum(log_over_xi))


# Verify smooth continuity across xi = 0 against exact exponential limit
s_test = float(np.mean(y_exc))
ll_exp_exact = float(-y_exc.size * np.log(s_test) - np.sum(y_exc) / s_test)
ll_tiny_pos = gpd_loglik_plain(s_test, +1e-11, y_exc)
ll_tiny_neg = gpd_loglik_plain(s_test, -1e-11, y_exc)

opt_res = optimize.minimize(
    lambda p: -gpd_loglik_plain(float(np.exp(p[0])), float(p[1]), y_exc),
    x0=np.array([np.log(s_test), 0.05]),
    method="Nelder-Mead",
    options={"xatol": 1e-11, "fatol": 1e-13, "maxiter": 1500},
)
sig_mle = float(np.exp(opt_res.x[0]))
xi_mle = float(opt_res.x[1])
ll_mle = -float(opt_res.fun)

heading("Plain-Python GPD MLE vs. engstat_adv.extremes.fit_gpd")
print(f"xi -> 0 limit check: exact exp = {ll_exp_exact:.8f}, xi=+1e-11 = {ll_tiny_pos:.8f}, xi=-1e-11 = {ll_tiny_neg:.8f}")
print(f"From-scratch : sigma_u = {sig_mle:.6f} um, xi = {xi_mle:+.6f}, loglik = {ll_mle:.6f}")
print(f"engstat_adv  : sigma_u = {gpd_110.scale:.6f} um, xi = {gpd_110.shape_xi:+.6f}, loglik = {gpd_110.loglik:.6f}")

assert np.isclose(ll_tiny_pos, ll_exp_exact, rtol=1e-10, atol=1e-10)
assert np.isclose(ll_tiny_neg, ll_exp_exact, rtol=1e-10, atol=1e-10)
assert np.isclose(sig_mle, gpd_110.scale, rtol=1e-5)
assert np.isclose(xi_mle, gpd_110.shape_xi, atol=1e-5)"""
            ),
            md(
                r"""**Engineering Takeaway:** Many corrosion and fatigue tail datasets sit close to the exponential Gumbel-attractor boundary $\xi \approx 0$, where naive division $\ln(1 + \xi z) / \xi$ loses significant digits and destabilizes gradient optimizers. Replacing $\ln(1 + u) / \xi$ by its Taylor expansion for small $\lvert u \rvert$ eliminates the removable singularity at $\xi = 0$ so one unified likelihood handles light exponential, bounded alloy-thickness, and heavy Pareto pitting regimes seamlessly."""
            ),
        ],
    ],
}

# ===========================================================================
# 11 · Structural Limit States: FORM, SORM & Importance Sampling
# ===========================================================================
SOLUTIONS_09_16["11_structural_reliability_form"] = {
    "title": "11 · Structural Limit States: FORM, SORM & Importance Sampling",
    "imports": [
        "from scipy import stats",
        "from engstat_adv import structural",
        "from engstat_adv.structural import MarginalDist",
    ],
    "setup": "",
    "answers": [
        # --- Exercise 1 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Model an alloy pressure vessel with hoop-stress burst limit state $g(Y, P, t, R) = Y t / R - P$ under physically non-normal marginals: lognormal yield strength $Y \sim \mathrm{Lognormal}(320.0, 28.0)$ $\mathrm{MPa}$, Gumbel annual peak surge pressure $P \sim \mathrm{GumbelMax}(5.0, 0.75)$ $\mathrm{MPa}$, normal wall thickness $t \sim \mathcal{N}(12.0, 0.45^2)$ $\mathrm{mm}$, and normal inner radius $R \sim \mathcal{N}(450.0, 2.5^2)$ $\mathrm{mm}$.
2. Map each physical variable into independent standard-normal coordinates $u_j = \Phi^{-1}(F_j(x_j))$ so the Hasofer–Lind reliability index $\beta_{\mathrm{HL}}$ measures the Euclidean distance from the origin to the most probable failure point $\mathbf{u}^{\ast}$ on $G(\mathbf{u}) = 0$, while Breitung's SORM scales the planar FORM estimate $\Phi(-\beta_{\mathrm{HL}})$ by the $d - 1$ principal surface curvatures $\kappa_j$:

$$
\begin{aligned}
P_{f,\mathrm{FORM}} &= \Phi(-\beta_{\mathrm{HL}}) \\
P_{f,\mathrm{SORM}} &\approx \Phi(-\beta_{\mathrm{HL}})\prod_{j=1}^{d-1}(1 + \beta_{\mathrm{HL}} \kappa_j)^{-1/2}
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $\beta_{\mathrm{HL}}$ | Signed Hasofer–Lind distance $\lVert \mathbf{u}^{\ast} \rVert_2$ to the limit-state boundary | - |
| $\boldsymbol{\alpha}$ | Unit outward sensitivity cosines $\mathbf{u}^{\ast} / \beta_{\mathrm{HL}}$ satisfying $\sum \alpha_j^2 = 1$ | - |
| $\kappa_j$ | Principal curvatures of $G(\mathbf{u}) = 0$ at $\mathbf{u}^{\ast}$ in standard-normal space | - |

3. Compare `structural.form`, `structural.sorm`, and design-point `structural.importance_sampling`, and plot variable importance factors alongside Importance Sampling convergence."""
            ),
            code(
                r"""marginals_vessel = [
    MarginalDist.lognormal(320.0, 28.0, name="Y_MPa"),
    MarginalDist.gumbel_max(5.0, 0.75, name="P_MPa"),
    MarginalDist.normal(12.0, 0.45, name="t_mm"),
    MarginalDist.normal(450.0, 2.5, name="R_mm"),
]


def g_vessel(x: np.ndarray) -> float:
    Y, P, t, R = x[0], x[1], x[2], x[3]
    return Y * t / R - P


res_form = structural.form(g_vessel, marginals_vessel)
res_sorm = structural.sorm(g_vessel, marginals_vessel)
res_is = structural.importance_sampling(g_vessel, marginals_vessel, n_samples=5000, seed=1101)

heading("Thin-Walled Pressure Vessel Reliability: FORM, SORM & Importance Sampling")
print(res_form.summary())
print("\n" + res_sorm.summary())
print("\nImportance Sampling Verification (N = 5000):")
print(res_is.summary())

assert res_form.converged
assert abs(g_vessel(res_form.design_point_x)) < 1e-7
assert np.isclose(np.sum(res_form.importance_factors), 1.0, atol=1e-12)
assert abs(res_sorm.pf_breitung - res_is.pf_est) < 2.5 * res_is.pf_se

# Track IS convergence across sample prefixes using shifted normal draws around u*
rng_is = np.random.default_rng(1101)
n_max = 5000
u_star = res_form.design_point_u
eps_draws = rng_is.standard_normal((n_max, 4))
U_draws = u_star[None, :] + eps_draws
X_draws = np.column_stack([m.ppf(stats.norm.cdf(U_draws[:, j])) for j, m in enumerate(marginals_vessel)])
failed_mask = (X_draws[:, 0] * X_draws[:, 2] / X_draws[:, 3] - X_draws[:, 1]) <= 0.0
weights = np.where(failed_mask, np.exp(-(eps_draws @ u_star) - 0.5 * float(u_star @ u_star)), 0.0)

n_grid = np.arange(100, n_max + 1, 50)
cum_mean = np.array([np.mean(weights[:n]) for n in n_grid])
cum_se = np.array([np.std(weights[:n], ddof=1) / np.sqrt(n) for n in n_grid])

fig, (ax_a, ax_b) = plotting.figure(1, 2)

labels = ["Yield Y", "Surge P", "Wall t", "Radius R"]
pos = np.arange(4)
cols = [plotting.COLORS["crimson"] if a > 0 else plotting.COLORS["cobalt"] for a in res_form.alpha_sensitivities]
ax_a.bar(pos - 0.17, res_form.alpha_sensitivities, width=0.32, color=cols, alpha=0.88, label=r"Signed cosine $\alpha_j$")
ax_a.bar(pos + 0.17, res_form.importance_factors, width=0.32, color=plotting.COLORS["plum"], alpha=0.85, label=r"Variance share $\alpha_j^2$")
ax_a.axhline(0.0, color=plotting.COLORS["ink"], lw=0.8)
ax_a.set_xticks(pos)
ax_a.set_xticklabels(labels)
ax_a.set_ylabel("Sensitivity / importance (-)")
ax_a.legend(loc="upper right")

ax_b.fill_between(
    n_grid,
    1e3 * (cum_mean - 1.96 * cum_se),
    1e3 * (cum_mean + 1.96 * cum_se),
    color=plotting.COLORS["ice"],
    alpha=0.85,
    label="IS 95 % CI",
)
ax_b.plot(n_grid, 1e3 * cum_mean, "-", color=plotting.COLORS["cobalt"], lw=1.6, label="Design-point IS")
ax_b.axhline(1e3 * res_form.pf_form, color=plotting.COLORS["coral"], ls="--", lw=1.4, label="FORM")
ax_b.axhline(1e3 * res_sorm.pf_breitung, color=plotting.COLORS["crimson"], ls="-.", lw=1.4, label="Breitung SORM")
ax_b.set_xlabel("Importance sampling evaluations N (-)")
ax_b.set_ylabel(r"Failure probability $10^3 P_f$ (-)")
ax_b.legend(loc="upper right")

plotting.panel_label(ax_a, "(a)", "Design-point sensitivity cosines")
plotting.panel_label(ax_b, "(b)", "Tail probability verification")
plt.show()"""
            ),
            md(
                r"""**How to Read the Figure:** Panel (a) displays the signed direction cosines $\alpha_j$ and squared importance shares $\alpha_j^2$ at the physical design point $\mathbf{x}^{\ast} = (291.9, 7.65, 11.80, 450.2)$ in $(\mathrm{MPa}, \mathrm{MPa}, \mathrm{mm}, \mathrm{mm})$: load variable $P$ carries positive $\alpha_P = +0.915$ (accounting for $\alpha_P^2 = 83.8$ % of total failure variance), while resistance variables $Y$ (with $\alpha_Y = -0.368$ and $\alpha_Y^2 = 13.6$ %) and $t$ (with $\alpha_t = -0.161$ and $\alpha_t^2 = 2.6$ %) oppose failure. Panel (b) confirms that design-point Importance Sampling stabilizes rapidly around $P_f = 3.21 \times 10^{-3}$ (achieving 2.45 % CoV at $N = 5000$ samples), bracketing Breitung's SORM correction of $3.12 \times 10^{-3}$ slightly above planar FORM at $3.04 \times 10^{-3}$.

**Engineering Takeaway:** Because the Gumbel right tail of peak surge pressure $P$ accounts for $83.8$ % of burst risk whereas vessel radius tolerance $R$ contributes less than $0.1$ %, tightening shell-rolling dimensional tolerances buys almost zero safety improvement. Adding a fast-acting surge relief valve or pressure snubber that trims the Gumbel surge standard deviation is six times more effective at raising $\beta_{\mathrm{HL}}$ than upgrading plate thickness tolerance."""
            ),
        ],
        # --- Exercise 2 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Decompose effective alloy yield strength during an exothermic reactor upset into room-temperature baseline strength $Y_0 \sim \mathrm{Lognormal}(355.0, 24.0)$ $\mathrm{MPa}$ minus temperature-induced thermal strength degradation $D \sim \mathrm{Lognormal}(35.0, 14.0)$ $\mathrm{MPa}$, giving limit state $g(Y_0, D, P, t, R) = (Y_0 - D) t / R - P$.
2. Introduce positive physical Pearson correlation $\rho_{D, P} = +0.5$ between thermal strength degradation $D$ and internal surge pressure $P$ via `corr=` in `structural.form`. Internally, Nataf's transformation solves for the latent Gaussian correlation $\rho_{0, ij}$ whose Cholesky factor $\mathbf{L}$ couples standard-normal space $\mathbf{u}$ to correlated Gaussian space $\mathbf{z} = \mathbf{L}\mathbf{u}$:

$$
\begin{aligned}
\rho_{X, ij} &= \iint \left(\frac{F_i^{-1}(\Phi(z_i)) - \mu_i}{\sigma_i}\right) \\
&\quad \times \left(\frac{F_j^{-1}(\Phi(z_j)) - \mu_j}{\sigma_j}\right) \\
&\quad \times \phi_2(z_i, z_j; \rho_{0, ij})\,\mathrm{d}z_i\,\mathrm{d}z_j
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $\rho_{X, ij}$ | Physical Pearson correlation between non-normal variables $X_i$ and $X_j$ | - |
| $\rho_{0, ij}$ | Nataf-adjusted correlation in latent bivariate standard-normal space | - |
| $\phi_2(\cdot; \rho_0)$ | Bivariate standard normal density with correlation $\rho_0$ | - |

3. Sweep $\rho_{D, P} \in [0.0, 0.75]$ to quantify how assuming independence (where $\rho = 0$ is imposed) overstates $\beta_{\mathrm{HL}}$ and understates burst probability."""
            ),
            code(
                r"""marginals_coupled = [
    MarginalDist.lognormal(355.0, 24.0, name="Y0_MPa"),
    MarginalDist.lognormal(35.0, 14.0, name="D_MPa"),
    MarginalDist.gumbel_max(5.0, 0.75, name="P_MPa"),
    MarginalDist.normal(12.0, 0.45, name="t_mm"),
    MarginalDist.normal(450.0, 2.5, name="R_mm"),
]


def g_thermal_vessel(x: np.ndarray) -> float:
    Y0, D, P, t, R = x[0], x[1], x[2], x[3], x[4]
    return (Y0 - D) * t / R - P


heading("Effect of Positive Surge-Degradation Correlation on Reliability Index")
rhos = [0.0, 0.25, 0.50, 0.75]
results_corr = {}
for rho in rhos:
    C = np.eye(5)
    C[1, 2] = C[2, 1] = rho
    res_c = structural.form(g_thermal_vessel, marginals_coupled, corr=C)
    results_corr[rho] = res_c
    print(
        f"rho(D, P) = {rho:4.2f} | beta_HL = {res_c.beta_hl:.4f} | "
        f"P_f = {res_c.pf_form:.5f} | Design (D*, P*) = ({res_c.design_point_x[1]:.1f}, {res_c.design_point_x[2]:.2f}) MPa"
    )

res_ind = results_corr[0.0]
res_p50 = results_corr[0.50]
pf_ratio = res_p50.pf_form / res_ind.pf_form
print(
    f"\nIgnoring rho = 0.50 overstates beta_HL by +{res_ind.beta_hl - res_p50.beta_hl:.4f} "
    f"and underestimates burst probability by {pf_ratio:.2f}x"
)

assert res_ind.beta_hl > res_p50.beta_hl + 0.25
assert pf_ratio > 2.2"""
            ),
            md(
                r"""**Engineering Takeaway:** Because runaway reactor temperature excursions simultaneously raise vapor surge pressure $P$ and soften alloy yield strength through higher degradation $D$, treating load and strength degradation as independent assumes simultaneous extremes are rare products of marginal tail probabilities. Accounting for $\rho_{D, P} = +0.50$ via Nataf coupling drops $\beta_{\mathrm{HL}}$ from $2.78$ to $2.47$ and more than doubles burst probability from $2.74 \times 10^{-3}$ to $6.81 \times 10^{-3}$, a 2.49-fold increase in failure risk that demonstrates why thermally coupled pressure-relief calculations must include joint load-resistance correlation."""
            ),
        ],
        # --- Exercise 3 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Define a two-variable nonlinear structural limit state $g(R_s, S) = R_s - S^2 / 70$ with non-normal resistance $R_s \sim \mathrm{Lognormal}(120.0, 18.0)$ and Gumbel load $S \sim \mathrm{GumbelMax}(65.0, 9.0)$.
2. Transform standard-normal vector $\mathbf{u} = [u_1, u_2]^{\mathsf{T}}$ to physical coordinates via $x_j(u_j) = F_j^{-1}(\Phi(u_j))$, evaluate central-difference gradients $\nabla G(\mathbf{u}\mathstrut_k)$, and iterate the Rackwitz–Fiessler (HL-RF) fixed-point projection onto the linearized tangent plane $G(\mathbf{u}\mathstrut_k) + \nabla G(\mathbf{u}\mathstrut_k)^{\mathsf{T}}(\mathbf{u} - \mathbf{u}\mathstrut_k) = 0$:

$$
\begin{aligned}
\mathbf{g}_k &= \nabla G(\mathbf{u}\mathstrut_k) \\
s_k &= \mathbf{g}_k^{\mathsf{T}}\mathbf{u}\mathstrut_k - G(\mathbf{u}\mathstrut_k) \\
\mathbf{u}\mathstrut_{k+1} &= \frac{s_k}{\lVert \mathbf{g}_k \rVert_2^2} \mathbf{g}_k
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $\mathbf{u}\mathstrut_k$ | Standard-normal iterate at step $k$ | - |
| $G(\mathbf{u}\mathstrut_k)$ | Limit-state value evaluated at transformed physical point $\mathbf{x}(\mathbf{u}\mathstrut_k)$ | $\mathrm{MPa}$ |
| $\nabla G(\mathbf{u}\mathstrut_k)$ | Gradient of $G$ with respect to standard-normal coordinates $\mathbf{u}$ | $\mathrm{MPa}$ |

3. Iterate to convergence where $\lVert \mathbf{u}\mathstrut_{k+1} - \mathbf{u}\mathstrut_k \rVert_2 < 10^{-11}$ and verify machine-precision agreement with `structural.form`."""
            ),
            code(
                r"""m_two = [
    MarginalDist.lognormal(120.0, 18.0, name="Rs"),
    MarginalDist.gumbel_max(65.0, 9.0, name="S"),
]


def g_two(x: np.ndarray) -> float:
    return float(x[0] - (x[1] ** 2) / 70.0)


def G_std_normal(u: np.ndarray) -> float:
    x = np.array([m_two[j].ppf(float(stats.norm.cdf(u[j]))) for j in range(2)])
    return g_two(x)


def grad_G_central(u: np.ndarray, h: float = 1e-5) -> np.ndarray:
    grad = np.empty(2, dtype=float)
    for j in range(2):
        du = np.zeros(2, dtype=float)
        du[j] = h
        grad[j] = (G_std_normal(u + du) - G_std_normal(u - du)) / (2.0 * h)
    return grad


u_k = np.zeros(2, dtype=float)
for step in range(1, 50):
    Gk = G_std_normal(u_k)
    gk = grad_G_central(u_k)
    u_next = ((float(gk @ u_k) - Gk) / float(gk @ gk)) * gk
    if float(np.linalg.norm(u_next - u_k)) < 1e-11 and abs(Gk) < 1e-11:
        u_k = u_next
        break
    u_k = u_next

beta_plain = float(np.linalg.norm(u_k))
alpha_plain = u_k / beta_plain
x_star_plain = np.array([m_two[j].ppf(float(stats.norm.cdf(u_k[j]))) for j in range(2)])

ref_two = structural.form(g_two, m_two, tol=1e-11)

heading("Plain-NumPy HL-RF Iteration vs. engstat_adv.structural.form")
print(f"From-scratch ({step} iters): beta_HL = {beta_plain:.9f}, u* = {u_k}, x* = {x_star_plain}")
print(f"engstat_adv  ({ref_two.n_iter} iters): beta_HL = {ref_two.beta_hl:.9f}, u* = {ref_two.design_point_u}, x* = {ref_two.design_point_x}")

assert np.isclose(beta_plain, ref_two.beta_hl, rtol=1e-8, atol=1e-8)
assert np.allclose(u_k, ref_two.design_point_u, rtol=1e-7, atol=1e-7)
assert np.allclose(alpha_plain, ref_two.alpha_sensitivities, rtol=1e-7, atol=1e-7)"""
            ),
            md(
                r"""**Engineering Takeaway:** Each HL-RF step solves an exact quadratic minimum-distance projection onto the local tangent hyperplane of $G(\mathbf{u}) = 0$, converging here in under 10 iterations while accounting for both lognormal resistance skewness and Gumbel load tail heaviness through the chain-rule Jacobian $\partial x_j / \partial u_j = \phi(u_j) / f_j(x_j)$. On strongly curved limit states where undamped HL-RF can oscillate, `structural.form` augments this exact projection direction with Zhang–Der Kiureghian Armijo merit backtracking."""
            ),
        ],
    ],
}

# ===========================================================================
# 12 · False Discovery Control and Conformal Prediction Intervals
# ===========================================================================
SOLUTIONS_09_16["12_fdr_and_conformal_prediction"] = {
    "title": "12 · False Discovery Control and Conformal Prediction Intervals",
    "imports": [
        "from scipy import stats",
        "from engstat_adv import selective",
    ],
    "setup": "",
    "answers": [
        # --- Exercise 1 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Simulate high-throughput catalyst descriptor screening across $m = 300$ candidates where $m_0 = 270$ descriptors are inactive noise (drawn from $\mathcal{N}(0, 1)$ noise) and $m_1 = 30$ carry a genuine $+3.2\sigma$ yield shift (drawn from $\mathcal{N}(3.2, 1)$ signals), converting test statistics to two-sided $p$ values $p_j = 2\Phi(-\lvert Z_j \rvert)$.
2. Sort the $m$ $p$ values in ascending order $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$ and compare unadjusted thresholding where $p_j \le \alpha$, Bonferroni familywise control where $p_j \le \alpha / m$, and the Benjamini–Hochberg (BH) step-up rule (`selective.fdr_control`), which finds the largest rank $k^{\ast}$ below a linearly rising critical line:

$$
k^{\ast} = \max\!\left\{k \in \{1, \dots, m\} : p_{(k)} \le \frac{k}{m}\,\alpha\right\}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $p_{(k)}$ | Ascending-ordered $p$ value at discovery rank $k$ | - |
| $m, m_0$ | Total descriptors screened (300 total) and true inactive null count (270 null) | - |
| $\alpha$ | Target False Discovery Rate ceiling set to $0.05$ | - |

3. Evaluate false discoveries, true catalyst hits recovered, and empirical FDR across both a single campaign (plotted alongside Monte Carlo averages) and 500 repeated screening campaigns."""
            ),
            code(
                r"""m_tot, m_null, m_act = 300, 270, 30
alpha_lvl = 0.05
is_active = np.zeros(m_tot, dtype=bool)
is_active[:m_act] = True

rng = np.random.default_rng(1201)

# Single representative campaign for sorted p-value step-up plot
z_one = rng.standard_normal(m_tot) + np.where(is_active, 3.2, 0.0)
p_one = 2.0 * stats.norm.sf(np.abs(z_one))
bh_one = selective.fdr_control(p_one, alpha=alpha_lvl, method="bh")

# 500 Monte Carlo campaigns to audit expected False Discovery Rate and power
n_mc = 500
tp_counts = np.zeros((n_mc, 3), dtype=int)
fp_counts = np.zeros((n_mc, 3), dtype=int)
fdp_vals = np.zeros((n_mc, 3), dtype=float)

for s in range(n_mc):
    z_s = rng.standard_normal(m_tot) + np.where(is_active, 3.2, 0.0)
    p_s = 2.0 * stats.norm.sf(np.abs(z_s))
    rej_list = [
        p_s <= alpha_lvl,
        p_s <= (alpha_lvl / m_tot),
        selective.fdr_control(p_s, alpha=alpha_lvl, method="bh").rejected,
    ]
    for j, rej in enumerate(rej_list):
        tp = int(np.sum(rej & is_active))
        fp = int(np.sum(rej & (~is_active)))
        tp_counts[s, j] = tp
        fp_counts[s, j] = fp
        fdp_vals[s, j] = fp / max(1, tp + fp)

methods = ["Unadjusted p<=0.05", "Bonferroni a/m", "Benjamini-Hochberg"]
heading("Catalyst Descriptor Screening (m = 300, 30 True Hits at +3.2 sigma, 500 MC Runs)")
for j, name in enumerate(methods):
    print(
        f"{name:19s} | Mean True Hits = {np.mean(tp_counts[:, j]):5.2f}/30 | "
        f"Mean False Hits = {np.mean(fp_counts[:, j]):5.2f} | Empirical FDR = {100.0 * np.mean(fdp_vals[:, j]):5.2f} %"
    )

assert float(np.mean(fp_counts[:, 0])) > 11.0
assert float(np.mean(fdp_vals[:, 2])) <= alpha_lvl + 0.005
assert float(np.mean(tp_counts[:, 2])) > 1.7 * float(np.mean(tp_counts[:, 1]))

fig, (ax_a, ax_b) = plotting.figure(1, 2)

order = np.argsort(p_one)
k_top = 55
ranks = np.arange(1, k_top + 1)
p_top = p_one[order][:k_top]
act_top = is_active[order][:k_top]

ax_a.plot(ranks[act_top], p_top[act_top], "o", color=plotting.COLORS["cobalt"], ms=4.6, label="True active catalyst")
ax_a.plot(ranks[~act_top], p_top[~act_top], "x", color=plotting.COLORS["coral"], ms=4.8, mew=1.3, label="Null noise descriptor")
ax_a.axhline(alpha_lvl, color=plotting.COLORS["muted"], ls=":", lw=1.2, label="Unadjusted 0.05")
ax_a.plot(ranks, (ranks / m_tot) * alpha_lvl, "-", color=plotting.COLORS["crimson"], lw=1.6, label="BH step-up (k/m) alpha")
ax_a.axhline(alpha_lvl / m_tot, color=plotting.COLORS["plum"], ls="--", lw=1.3, label="Bonferroni alpha/m")
ax_a.set_yscale("log")
ax_a.set_xlabel("Sorted p-value rank k (-)")
ax_a.set_ylabel("Two-sided p-value (-)")
ax_a.legend(loc="lower right")

x_pos = np.arange(3)
ax_b.bar(x_pos - 0.17, np.mean(tp_counts, axis=0), width=0.32, color=plotting.COLORS["cobalt"], label="Mean true hits (/30)")
ax_b.bar(x_pos + 0.17, np.mean(fp_counts, axis=0), width=0.32, color=plotting.COLORS["crimson"], label="Mean false discoveries")
ax_b.set_xticks(x_pos)
ax_b.set_xticklabels(["Unadjusted", "Bonferroni", "BH FDR"])
ax_b.set_ylabel("Average descriptors selected (-)")
ax_b.legend(loc="upper right")

plotting.panel_label(ax_a, "(a)", "BH step-up threshold geometry")
plotting.panel_label(ax_b, "(b)", "True hits vs. false leads (500 MC)")
plt.show()"""
            ),
            md(
                r"""**How to Read the Figure:** Panel (a) zooms into the 55 smallest $p$ values of a single 300-descriptor campaign on a logarithmic scale: the flat dotted unadjusted $0.05$ cutoff sweeps in a long tail of coral null crosses, the dashed purple Bonferroni line $\alpha / 300 = 1.67 \times 10^{-4}$ cuts off many genuine blue catalyst circles, and the sloped crimson BH line $(k / m)\alpha$ adapts its threshold upward as genuine discoveries accumulate. Panel (b) summarizes 500 campaigns, contrasting average true hits recovered (blue) against false leads sent to synthesis (crimson).

**Engineering Takeaway:** Screening 270 inactive descriptors at unadjusted $p \le 0.05$ generates 13.5 false leads per campaign (33.1 % empirical FDR), wasting reactor validation capacity on dead-end formulations. Conversely, Bonferroni eliminates false leads (0.05 per campaign) at the cost of missing more than two-thirds of the real catalysts (8.4 out of 30 recovered). Benjamini–Hochberg FDR recovers 17.7 out of 30 true catalysts, more than doubling Bonferroni's hit count while keeping false leads to 0.87 per campaign (4.4 % empirical FDR, matching the theoretical $(m_0 / m)\alpha = 0.045$ ceiling)."""
            ),
        ],
        # --- Exercise 2 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Simulate rotational rheometry steady-shear stress measurements across $\dot\gamma \in [0.5, 200]$ $\mathrm{s}^{-1}$ where true shear stress follows a power-law surrogate $\tau(\dot\gamma) = 18.0 \dot\gamma^{0.55}$ $\mathrm{Pa}$ and torque transducer plus wall-slip scatter scales proportionally with stress according to $\sigma(\dot\gamma) = 0.14 \tau(\dot\gamma)$.
2. Compare unweighted split conformal intervals (where $s_i \equiv 1$ everywhere) against locally studentized split conformal intervals (where $s_i = \hat\tau(\dot\gamma_i)$ scales by stress) at $\alpha = 0.10$ (targeting 90 % nominal coverage) via `selective.conformal_split`, which scales each new prediction's half-width by the finite-sample order statistic $\hat q_{1-\alpha}$ of normalized calibration residuals:

$$
\begin{aligned}
C(\dot\gamma_{\mathrm{new}}) &= \left[\hat y_{\mathrm{new}} \pm \hat q_{1-\alpha} s_{\mathrm{new}}\right] \\
k &= \lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $\hat y_{\mathrm{new}}$ | Point shear-stress prediction from fitted rheology surrogate | $\mathrm{Pa}$ |
| $s_{\mathrm{new}}$ | Local residual spread scale (equal to $1$ for unweighted or $\hat y_{\mathrm{new}}$ for studentized) | $\mathrm{Pa}$ or - |
| $\hat q_{1-\alpha}$ | Order-statistic rank $k$ normalized calibration score $\lvert y_i - \hat y_i \rvert / s_i$ | - or $\mathrm{Pa}$ |

3. Audit both marginal coverage across all 1500 test points and conditional coverage across low-, mid-, and high-shear-stress tertiles."""
            ),
            code(
                r"""rng = np.random.default_rng(1202)
n_cal, n_test = 500, 1500

gdot_cal = np.exp(rng.uniform(np.log(0.5), np.log(200.0), size=n_cal))
gdot_test = np.exp(rng.uniform(np.log(0.5), np.log(200.0), size=n_test))

y_hat_cal = 18.0 * (gdot_cal ** 0.55)
y_hat_test = 18.0 * (gdot_test ** 0.55)

# Proportional heteroscedastic scatter (14 % relative torque/slip noise)
y_cal = y_hat_cal + rng.normal(0.0, 0.14 * y_hat_cal)
y_test = y_hat_test + rng.normal(0.0, 0.14 * y_hat_test)

ci_unw = selective.conformal_split(y_cal, y_hat_cal, y_hat_test, alpha=0.10)
ci_loc = selective.conformal_split(
    y_cal, y_hat_cal, y_hat_test, alpha=0.10, scale_cal=y_hat_cal, scale_new=y_hat_test
)

cov_unw_all = float(np.mean((y_test >= ci_unw.lower) & (y_test <= ci_unw.upper)))
cov_loc_all = float(np.mean((y_test >= ci_loc.lower) & (y_test <= ci_loc.upper)))

heading("Heteroscedastic Shear-Stress Conformal Coverage & Width (Target = 90 %)")
print(f"Overall marginal coverage: Unweighted = {100.0 * cov_unw_all:.2f} %, Locally scaled = {100.0 * cov_loc_all:.2f} %\n")

edges = np.quantile(y_hat_test, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
tertile_cov_unw, tertile_cov_loc = [], []
for idx, label in enumerate(("Low stress ", "Mid stress ", "High stress")):
    if idx < 2:
        mask = (y_hat_test >= edges[idx]) & (y_hat_test < edges[idx + 1])
    else:
        mask = (y_hat_test >= edges[idx]) & (y_hat_test <= edges[idx + 1])
    cu = float(np.mean((y_test[mask] >= ci_unw.lower[mask]) & (y_test[mask] <= ci_unw.upper[mask])))
    cl = float(np.mean((y_test[mask] >= ci_loc.lower[mask]) & (y_test[mask] <= ci_loc.upper[mask])))
    wu = float(np.mean(ci_unw.width[mask]))
    wl = float(np.mean(ci_loc.width[mask]))
    tertile_cov_unw.append(cu)
    tertile_cov_loc.append(cl)
    print(
        f"{label} | Unweighted: cov = {100.0 * cu:5.1f} %, width = {wu:6.1f} Pa | "
        f"Locally scaled: cov = {100.0 * cl:5.1f} %, width = {wl:6.1f} Pa"
    )

assert abs(cov_unw_all - 0.90) < 0.035 and abs(cov_loc_all - 0.90) < 0.035
assert tertile_cov_unw[0] > 0.98 and tertile_cov_unw[2] < 0.80
assert all(0.86 <= c <= 0.94 for c in tertile_cov_loc)"""
            ),
            md(
                r"""**Engineering Takeaway:** Unweighted split conformal satisfies the 90 % *average* coverage theorem by averaging 100 % over-coverage at low shear stress (where a fixed constant band is wider than the fluid's actual stress) with severe under-coverage below 75 % in the high-shear extrusion regime where pressure-drop safety margins matter most. Dividing nonconformity scores by the local stress scale $s(\dot\gamma) = \hat\tau(\dot\gamma)$ yields uniform $\approx 90$ % coverage in every shear-rate regime while shrinking low-shear interval widths more than threefold."""
            ),
        ],
        # --- Exercise 3 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Generate an $n = 36$, $p = 3$ polymer melt-index formulation training dataset and $m = 8$ new candidate formulations.
2. Refit ordinary least squares explicitly across all $n$ leave-one-out (LOO) folds $i = 1, \dots, n$, recording each held-out residual $R_i^{\mathrm{LOO}} = \lvert y_i - \hat\mu_{-i}(\mathbf{x}\mathstrut_i) \rvert$ and each fold's prediction $\hat\mu_{-i}(\mathbf{x}\mathstrut_{\mathrm{new}})$ to form Barber et al.'s Jackknife+ interval endpoints via empirical order statistics $k_{\mathrm{up}} = \lceil (n + 1)(1 - \alpha) \rceil$ and $k_{\mathrm{lo}} = n + 1 - k_{\mathrm{up}}$:

$$
\begin{aligned}
\hat y_{-i} &= \hat\mu_{-i}(\mathbf{x}\mathstrut_{\mathrm{new}}) \\
\mathrm{PI}_{1-\alpha}^{\mathrm{J+}} &= \bigl[Q_{k_{\mathrm{lo}}}(\hat y_{-i} - R_i^{\mathrm{LOO}}), \\
&\qquad Q_{k_{\mathrm{up}}}(\hat y_{-i} + R_i^{\mathrm{LOO}})\bigr]
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $\hat\mu_{-i}(\mathbf{x}\mathstrut_{\mathrm{new}})$ | Regression prediction at $\mathbf{x}\mathstrut_{\mathrm{new}}$ fitted without training row $i$ | $\mathrm{g/(10\cdot min)}$ |
| $R_i^{\mathrm{LOO}}$ | Leave-one-out absolute residual $\lvert y_i - \hat\mu_{-i}(\mathbf{x}\mathstrut_i) \rvert$ | $\mathrm{g/(10\cdot min)}$ |
| $Q_k(\cdot)$ | Order statistic at 1-indexed rank $k$ across $i = 1, \dots, n$ | $\mathrm{g/(10\cdot min)}$ |

3. Compare the explicit $n$ refit endpoints against the single-SVD Sherman–Morrison solver `selective.jackknife_plus_linear`."""
            ),
            code(
                r"""rng = np.random.default_rng(1203)
n_tr, p_dim, m_new = 36, 3, 8
X_tr = rng.normal(size=(n_tr, p_dim))
beta_true = np.array([2.4, -1.5, 0.9])
y_tr = 12.0 + X_tr @ beta_true + rng.standard_t(df=4, size=n_tr) * 0.65
X_te = rng.normal(size=(m_new, p_dim))
alpha_jp = 0.10

# Explicit n-fold leave-one-out OLS refits with intercept column
X_tr_aug = np.column_stack([np.ones(n_tr), X_tr])
X_te_aug = np.column_stack([np.ones(m_new), X_te])

r_loo_explicit = np.empty(n_tr, dtype=float)
y_loo_new = np.empty((m_new, n_tr), dtype=float)

for i in range(n_tr):
    keep = np.arange(n_tr) != i
    coef_i, _, _, _ = np.linalg.lstsq(X_tr_aug[keep], y_tr[keep], rcond=None)
    pred_i = float(X_tr_aug[i] @ coef_i)
    r_loo_explicit[i] = abs(float(y_tr[i]) - pred_i)
    y_loo_new[:, i] = X_te_aug @ coef_i

k_up = int(np.ceil((n_tr + 1) * (1.0 - alpha_jp)))
k_lo = n_tr + 1 - k_up

lower_explicit = np.sort(y_loo_new - r_loo_explicit[None, :], axis=1)[:, k_lo - 1]
upper_explicit = np.sort(y_loo_new + r_loo_explicit[None, :], axis=1)[:, k_up - 1]

fast_jp = selective.jackknife_plus_linear(X_tr, y_tr, X_te, alpha=alpha_jp, ridge=0.0, add_intercept=True)

heading("Explicit n-Fold Jackknife+ vs. Fast Thin-SVD Sherman-Morrison Solver")
print(f"Max |lower_explicit - lower_fast| = {np.max(np.abs(lower_explicit - fast_jp.lower)):.3e}")
print(f"Max |upper_explicit - upper_fast| = {np.max(np.abs(upper_explicit - fast_jp.upper)):.3e}")
print(fast_jp.summary())

assert np.allclose(lower_explicit, fast_jp.lower, rtol=1e-12, atol=1e-12)
assert np.allclose(upper_explicit, fast_jp.upper, rtol=1e-12, atol=1e-12)"""
            ),
            md(
                r"""**Engineering Takeaway:** When pilot polymer synthesis campaigns yield only $n = 30$ to $50$ batches, setting aside half the data for split conformal calibration degrades regression accuracy, while standard textbook OLS Student $t$ prediction bands fail under heavy-tailed $t_4$ outliers. Jackknife+ retains $n - 1$ batches for every prediction while providing distribution-free finite-sample validity, and Sherman–Morrison rank-one hat-matrix updates reproduce all $n$ refits to $10^{-14}$ precision in a single SVD."""
            ),
        ],
    ],
}

# ===========================================================================
# 13 · Bayesian Inference and Zero-Failure Qualification
# ===========================================================================
SOLUTIONS_09_16["13_bayesian_reliability"] = {
    "title": "13 · Bayesian Inference and Zero-Failure Qualification",
    "imports": [
        "from scipy import optimize, stats",
        "from engstat_adv import bayes",
    ],
    "setup": "",
    "answers": [
        # --- Exercise 1 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Design a zero-failure qualification test (`bayes.weibayes_zero_failure`) for $n = 6$ high-pressure hydrogen regulator valves required to demonstrate $R(t_{\mathrm{target}}) \ge 0.90$ at $t_{\mathrm{target}} = 2000$ $\mathrm{h}$ with $C = 95$ % confidence.
2. When all $n$ units survive test duration $t_{\mathrm{req}}$ with zero failures under known Weibull shape $\beta$, the 95 % lower confidence bound on characteristic life is $\eta_{\mathrm{low}} = [n t_{\mathrm{req}}^{\beta} / (-\ln(1 - C))]^{1/\beta}$; equating $\exp[-(t_{\mathrm{target}} / \eta_{\mathrm{low}})^{\beta}] = R_{\mathrm{target}}$ gives the required test duration per valve:

$$
t_{\mathrm{req}} = t_{\mathrm{target}}\left(\frac{-\ln(1 - C)}{-n\,\ln R_{\mathrm{target}}}\right)^{1/\beta}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $t_{\mathrm{req}}$ | Required zero-failure test duration on each of the $n$ test valves | $\mathrm{h}$ |
| $t_{\mathrm{target}}, R_{\mathrm{target}}$ | Target service life of $2000$ $\mathrm{h}$ and minimum reliability of $0.90$ | $\mathrm{h}$, - |
| $C, n$ | Demonstration confidence level of $0.95$ and test sample count of $6$ | -, - |
| $\beta$ | Physics-established Weibull wear-out shape parameter | - |

3. Compare $t_{\mathrm{req}}$ and $\eta_{\mathrm{low}}$ across $\beta \in \{1.0, 2.0, 2.8, 3.5\}$, and plot required test hours across fleet sizes alongside the demonstrated 95 % lower reliability curves."""
            ),
            code(
                r"""betas = [1.0, 2.0, 2.8, 3.5]
plans = {b: bayes.weibayes_zero_failure(6, 2000.0, beta=b, reliability_target=0.90, conf=0.95) for b in betas}

heading("Zero-Failure Weibayes Qualification Plans (n = 6 Valves, R(2000 h) >= 0.90 @ 95 % Conf)")
for b, pl in plans.items():
    print(f"beta = {b:3.1f} | Required test time = {pl.required_test_time:7.1f} h | eta_lower_95 = {pl.eta_lower_bound:8.1f} h")

p_28 = plans[2.8]
t_req_formula = 2000.0 * ((-np.log(0.05)) / (-6.0 * np.log(0.90))) ** (1.0 / 2.8)
assert np.isclose(p_28.required_test_time, t_req_formula, rtol=1e-13)
assert plans[1.0].required_test_time > 2.5 * plans[2.8].required_test_time

fig, (ax_a, ax_b) = plotting.figure(1, 2)

beta_fine = np.linspace(1.0, 4.0, 120)
for n_v, col in zip((3, 6, 12), (plotting.COLORS["crimson"], plotting.COLORS["cobalt"], plotting.COLORS["cerulean"])):
    t_curve = [
        bayes.weibayes_zero_failure(n_v, 2000.0, beta=float(bf), reliability_target=0.90, conf=0.95).required_test_time
        for bf in beta_fine
    ]
    ax_a.plot(beta_fine, t_curve, "-", color=col, lw=1.6, label=f"n = {n_v} valves")
ax_a.plot([2.8], [p_28.required_test_time], "D", color=plotting.COLORS["plum"], ms=6.2, zorder=5, label="Design (n=6, beta=2.8)")
ax_a.set_xlabel(r"Weibull shape parameter $\beta$ (-)")
ax_a.set_ylabel("Required zero-failure test time (h)")
ax_a.legend(loc="upper right")

t_service = np.linspace(0.0, 3600.0, 150)
for b, col in zip(betas, plotting.palette(4)):
    eta_lo = plans[b].eta_lower_bound
    r_lo = np.exp(-((t_service / eta_lo) ** b))
    ax_b.plot(
        t_service,
        r_lo,
        "-",
        color=col,
        lw=1.6,
        label=rf"$\beta = {b:.1f}$ ($t_{{\mathrm{{req}}}}={plans[b].required_test_time:.0f}$ h)",
    )
ax_b.plot([2000.0], [0.90], "o", color=plotting.COLORS["ink"], ms=5.5, zorder=5)
ax_b.axhline(0.90, color=plotting.COLORS["muted"], ls="--", lw=1.0)
ax_b.axvline(2000.0, color=plotting.COLORS["muted"], ls=":", lw=1.0)
ax_b.set_xlabel("Operating service time t (h)")
ax_b.set_ylabel("95 % lower-bound reliability R_low(t) (-)")
ax_b.legend(loc="lower left")

plotting.panel_label(ax_a, "(a)", "Test hours vs. physics shape beta")
plotting.panel_label(ax_b, "(b)", "Demonstrated reliability envelopes")
plt.show()"""
            ),
            md(
                r"""**How to Read the Figure:** Panel (a) shows required zero-failure test hours dropping steeply with Weibull shape $\beta$ across fleet sizes $n \in \{3, 6, 12\}$, with the purple diamond marking $t_{\mathrm{req}} = 3486$ $\mathrm{h}$ at $n = 6, \beta = 2.8$. Panel (b) plots the demonstrated 95 % lower-bound reliability curves $R_{\mathrm{low}}(t) = \exp[-(t / \eta_{\mathrm{low}})^{\beta}]$ for each $\beta$: all four curves pass exactly through the $R(2000) = 0.90$ qualification target at $2000$ $\mathrm{h}$, with higher $\beta$ maintaining flatter early-life reliability before steeper late wear-out.

**Engineering Takeaway:** Under memoryless exponential assumptions where $\beta = 1.0$, qualifying 6 hydrogen valves requires $9478$ $\mathrm{h}$ (13 months of continuous rig time), whereas elastomer fatigue wear-out physics with $\beta = 2.8$ compresses qualification to $3486$ $\mathrm{h}$ (4.8 months), nearly a threefold schedule reduction. Because $t_{\mathrm{req}} \propto n^{-1/\beta}$, doubling the rig capacity from 6 to 12 valves at $\beta = 2.8$ further trims required test duration by $2^{-1/2.8} \approx 22$ % down to $2721$ $\mathrm{h}$."""
            ),
        ],
        # --- Exercise 2 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Suppose $n = 6$ hydrogen regulator valves survive $t_0 = 2400$ $\mathrm{h}$ with zero failures (`failed = [False] * 6`). Unlike plug-in Weibayes which treats $\beta$ as known without error, `bayes.bayesian_weibull_grid` integrates the joint right-censored likelihood and prior over a 2D $(\beta, \ln\eta)$ quadrature grid:

$$
\begin{aligned}
p(\beta, \ln\eta \mid \text{0 fails}) &\propto \exp\!\left[-\sum_{i=1}^n (t_i / \eta)^{\beta}\right] \\
&\quad \times p(\beta)\,p(\ln\eta)
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $p(\beta, \ln\eta \mid \text{data})$ | Joint posterior density over Weibull shape and log characteristic life | - |
| $t_i$ | Right-censored survival duration of valve $i$ equal to $2400$ $\mathrm{h}$ | $\mathrm{h}$ |
| $B_{10}$ | Tenth-percentile life $\eta (-\ln 0.90)^{1/\beta}$ propagated across the 2D grid | $\mathrm{h}$ |

2. Sweep the prior standard deviation on $\beta$ across `beta_prior_sd` $\in \{0.15, 0.40, 0.80, 1.30\}$ around `beta_prior_mean = 2.8` (holding a fixed weakly informative $\ln\eta$ prior centered at $\ln 6500$ in log-hours) to audit how uncertainty in $\beta$ erodes the 2.5 % lower credible bound on $B_{10}$."""
            ),
            code(
                r"""t_surv = np.full(6, 2400.0)
d_zero = np.zeros(6, dtype=bool)
sd_grid = [0.15, 0.40, 0.80, 1.30]

# Fixed-beta=2.8 Weibayes plug-in lower bound after 2400 h survival (97.5 % one-sided matches two-sided 95 % CI low)
eta_wb_975 = float((6.0 * (2400.0 ** 2.8) / (-np.log(0.025))) ** (1.0 / 2.8))
b10_wb_975 = eta_wb_975 * ((-np.log(0.90)) ** (1.0 / 2.8))

heading("2D Weibull Grid Posterior Sensitivity to Prior Certainty on Shape beta")
print(f"Plug-in Weibayes (exact beta = 2.80, 97.5 % lower bound): B10_low = {b10_wb_975:.1f} h\n")

b10_lows = []
for sd_b in sd_grid:
    post = bayes.bayesian_weibull_grid(
        t_surv,
        d_zero,
        beta_prior_mean=2.8,
        beta_prior_sd=sd_b,
        log_eta_prior_mean=float(np.log(6500.0)),
        log_eta_prior_sd=1.8,
        conf=0.95,
        grid_size=120,
    )
    b10_lows.append(post.b10_ci[0])
    print(
        f"prior_sd(beta) = {sd_b:4.2f} | post beta 95 % CI = [{post.beta_ci[0]:.2f}, {post.beta_ci[1]:.2f}] | "
        f"B10 median = {post.b10_median:7.1f} h | B10 2.5 % lower = {post.b10_ci[0]:6.1f} h"
    )

assert all(b10_lows[i] > b10_lows[i + 1] for i in range(len(b10_lows) - 1))
assert b10_lows[0] - b10_lows[-1] > 200.0"""
            ),
            md(
                r"""**Engineering Takeaway:** With zero observed failures, the sample contains zero empirical curvature information to separate $\beta$ from $\eta$: every survival observation only constrains the tail product $(2400 / \eta)^{\beta}$. When archival fleet data tightly anchors $\beta = 2.8 \pm 0.15$ alongside the weakly informative $\ln\eta$ prior, the 2D Bayesian lower credible bound on $B_{10}$ reaches 1938 h (above the conservative prior-free frequentist Weibayes 97.5 % lower bound of 1278 h), whereas relaxing the shape prior to $\mathrm{SD} = 1.30$ (allowing $\beta$ down to 1.20) erodes the $B_{10}$ lower credible bound by nearly 240 h down to $1700$ $\mathrm{h}$. Never claim a high zero-failure qualification margin unless historical failure-mode physics genuinely justifies a tight prior on $\beta$."""
            ),
        ],
        # --- Exercise 3 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Consider an asymmetric $\mathrm{Beta}(2, 14)$ defect-rate posterior arising from $k = 1$ defective membrane module out of $n = 14$ tested under a uniform $\mathrm{Beta}(1, 1)$ prior (`bayes.beta_binomial(1, 14, 1.0, 1.0, conf=0.95)`).
2. Any $100 C$ % credible interval can be indexed by its lower tail probability $u \in (0, 1 - C)$ as $[q(u), q(u + C)]$, where $q(p) = F_{\mathrm{Beta}}^{-1}(p; a, b)$. Differentiating interval width $W(u) = q(u + C) - q(u)$ with respect to $u$ yields $W'(u) = 1 / f(q(u + C)) - 1 / f(q(u))$, proving that the shortest Highest Posterior Density (HPD) interval satisfies equal endpoint density:

$$
g(u) = \ln f_{\mathrm{Beta}}(q(u + C); a, b) - \ln f_{\mathrm{Beta}}(q(u); a, b) = 0
$$

| Symbol | Meaning | Units |
|---|---|---|
| $u$ | Lower tail probability excluded below the HPD interval, bounded by $0 < u < 1 - C$ | - |
| $q(p)$ | Beta posterior quantile function $F_{\mathrm{Beta}}^{-1}(p; 2, 14)$ | - |
| $f_{\mathrm{Beta}}(\theta; 2, 14)$ | Beta posterior probability density evaluated at defect rate $\theta$ | - |

3. Solve $g(u^{\ast}) = 0$ via 60-step bisection on $(0, 1 - C)$, compare HPD width against the equal-tail 95 % interval, and verify machine-precision agreement with `bayes.beta_binomial`."""
            ),
            code(
                r"""a_post, b_post, conf_lvl = 2.0, 14.0, 0.95
alpha_rem = 1.0 - conf_lvl


def g_equal_logpdf(u: float) -> float:
    lo = float(stats.beta.ppf(u, a_post, b_post))
    hi = float(stats.beta.ppf(u + conf_lvl, a_post, b_post))
    return float(stats.beta.logpdf(hi, a_post, b_post) - stats.beta.logpdf(lo, a_post, b_post))


# Exact 60-step bisection bracket on (eps, alpha_rem - eps)
u_lo, u_hi = 1e-14, alpha_rem - 1e-14
f_lo = g_equal_logpdf(u_lo)
for _ in range(60):
    u_mid = 0.5 * (u_lo + u_hi)
    f_mid = g_equal_logpdf(u_mid)
    if f_lo * f_mid <= 0.0:
        u_hi = u_mid
    else:
        u_lo, f_lo = u_mid, f_mid

u_star = 0.5 * (u_lo + u_hi)

hpd_plain = (
    float(stats.beta.ppf(u_star, a_post, b_post)),
    float(stats.beta.ppf(u_star + conf_lvl, a_post, b_post)),
)
ref_bb = bayes.beta_binomial(successes=1, n=14, prior_a=1.0, prior_b=1.0, conf=0.95)

w_eq = ref_bb.ci_equal_tail[1] - ref_bb.ci_equal_tail[0]
w_hpd = hpd_plain[1] - hpd_plain[0]

heading("Plain-Python Bisection HPD Solver vs. engstat_adv.bayes.beta_binomial")
print(f"Optimal lower tail mass u* = {u_star:.8f} (vs. equal-tail 0.02500000)")
print(f"Equal-tail 95 % CI : [{ref_bb.ci_equal_tail[0]:.8f}, {ref_bb.ci_equal_tail[1]:.8f}] (width = {w_eq:.6f})")
print(f"From-scratch HPD   : [{hpd_plain[0]:.8f}, {hpd_plain[1]:.8f}] (width = {w_hpd:.6f})")
print(f"engstat_adv HPD    : [{ref_bb.ci_hpd[0]:.8f}, {ref_bb.ci_hpd[1]:.8f}]")

assert np.allclose(hpd_plain, ref_bb.ci_hpd, rtol=1e-8, atol=1e-9)
assert w_hpd < w_eq - 0.02
assert abs(g_equal_logpdf(u_star)) < 1e-6"""
            ),
            md(
                r"""**Engineering Takeaway:** Because $\mathrm{Beta}(2, 14)$ is strongly right-skewed near zero defect rate (mode at $1 / 14 = 7.14$ %, mean at 12.50 %), splitting the 5 % excluded probability equally (2.5 % in each tail) excludes high-density defect rates below 1.66 % while retaining low-density rates up to 31.95 %. Shifting almost all excluded probability into the long right tail (leaving only $u^{\ast} = 0.00165$ in the left tail) yields the HPD interval $[0.0040, 0.2814]$, trimming total credible width by 8.4 % while ensuring every defect rate inside the interval has higher posterior density than every rate outside."""
            ),
        ],
    ],
}

# ===========================================================================
# 14 · MCMC Physical Calibration and Identifiability Ridges
# ===========================================================================
SOLUTIONS_09_16["14_mcmc_physical_calibration"] = {
    "title": "14 · MCMC Physical Calibration and Identifiability Ridges",
    "imports": [
        "from scipy import optimize",
        "from engstat_adv import datasets, mcmc",
    ],
    "setup": "",
    "answers": [
        # --- Exercise 1 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Load the archival NIST `nist_boxbod` benchmark (containing $n = 6$ biochemical oxygen demand observations $y_i$ in $\mathrm{mg / L}$ across $t_i \in [1, 10]$ days) and calibrate the two-parameter exponential saturation rate law $f(t; b_1, b_2) = b_1(1 - e^{-b_2 t})$ under a flat physical box prior on $b_1 \in (50, 500)$ $\mathrm{mg / L}$ and $b_2 \in (0.01, 5.0)$ $\mathrm{d}^{-1}$ with certified residual scale $\sigma = 17.0881$ $\mathrm{mg / L}$:

$$
\begin{aligned}
\ln p(b_1, b_2 \mid \mathbf{y}) &= -\frac{1}{2\sigma^2}\sum_{i=1}^n \left[y_i - b_1(1 - e^{-b_2 t_i})\right]^2 \\
&\quad {}+ \mathrm{const}
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $b_1$ | Asymptotic ultimate oxygen demand plateau | $\mathrm{mg / L}$ |
| $b_2$ | First-order oxidation rate constant | $\mathrm{d}^{-1}$ |
| $\sigma$ | Residual measurement standard deviation of $17.0881$ | $\mathrm{mg / L}$ |

2. Sample the curved joint posterior with both `mcmc.ensemble_sampler` (Goodman–Weare affine-invariant stretch moves) and `mcmc.hmc` (symplectic leapfrog Hamiltonian Monte Carlo), verify $\hat R < 1.03$ and $\mathrm{ESS} > 300$ on both samplers, and propagate posterior draws into 95 % mean-kinetic and new-observation predictive bands."""
            ),
            code(
                r"""bod = datasets.load("nist_boxbod")
t_bod = bod["day"].astype(float)
y_bod = bod["bod_mg_l"].astype(float)
sigma_bod = 17.088072423


def log_post_bod(theta: np.ndarray) -> float:
    b1, b2 = float(theta[0]), float(theta[1])
    if not (50.0 < b1 < 500.0 and 0.01 < b2 < 5.0):
        return -np.inf
    pred = b1 * (1.0 - np.exp(-b2 * t_bod))
    res = (y_bod - pred) / sigma_bod
    return -0.5 * float(np.dot(res, res))


theta_nist = np.array([213.8094, 0.54724])
res_ens = mcmc.ensemble_sampler(
    log_post_bod,
    theta_nist,
    n_walkers=8,
    n_steps=3500,
    burn_in=800,
    param_names=["b1_mg_L", "b2_day_inv"],
    seed=1401,
)
res_hmc = mcmc.hmc(
    log_post_bod,
    theta_nist,
    n_samples=750,
    burn_in=250,
    n_chains=4,
    step_size=0.05,
    n_leapfrog=12,
    param_names=["b1_mg_L", "b2_day_inv"],
    seed=1402,
)

heading("NIST BoxBOD Nonlinear Kinetics Calibration: Ensemble vs. HMC")
print("Goodman-Weare Ensemble Sampler:")
print(res_ens.summary())
print("\nSymplectic Leapfrog HMC:")
print(res_hmc.summary())

assert np.all(res_ens.rhat < 1.03) and np.all(res_hmc.rhat < 1.03)
assert np.all(res_ens.ess > 300.0) and np.all(res_hmc.ess > 300.0)
assert np.allclose(np.mean(res_ens.samples, axis=0), np.mean(res_hmc.samples, axis=0), rtol=0.06)

# Propagate HMC posterior draws into 95 % mean-curve and new-observation predictive bands
t_grid = np.linspace(0.0, 11.5, 120)
b1_s = res_hmc.samples[:, 0:1]
b2_s = res_hmc.samples[:, 1:2]
curves_mean = b1_s * (1.0 - np.exp(-b2_s * t_grid[None, :]))
rng_pred = np.random.default_rng(1403)
curves_obs = curves_mean + rng_pred.normal(0.0, sigma_bod, size=curves_mean.shape)

q_mean = np.quantile(curves_mean, [0.025, 0.50, 0.975], axis=0)
q_obs = np.quantile(curves_obs, [0.025, 0.975], axis=0)

fig, (ax_a, ax_b) = plotting.figure(1, 2)

ax_a.scatter(
    res_ens.samples[::14, 0],
    res_ens.samples[::14, 1],
    s=7,
    alpha=0.28,
    color=plotting.COLORS["cerulean"],
    label="Ensemble draws",
)
ax_a.scatter(
    res_hmc.samples[::4, 0],
    res_hmc.samples[::4, 1],
    s=7,
    alpha=0.35,
    color=plotting.COLORS["cobalt"],
    label="HMC draws",
)
ax_a.plot([theta_nist[0]], [theta_nist[1]], "*", color=plotting.COLORS["crimson"], ms=8.5, zorder=5, label="NIST MLE")
ax_a.set_xlabel(r"Asymptotic demand $b_1$ (mg/L)")
ax_a.set_ylabel(r"Rate constant $b_2$ ($\mathrm{d}^{-1}$)")
ax_a.legend(loc="upper right")

ax_b.fill_between(t_grid, q_obs[0], q_obs[1], color=plotting.COLORS["peach"], alpha=0.70, label="95 % predictive band")
ax_b.fill_between(t_grid, q_mean[0], q_mean[2], color=plotting.COLORS["ice"], alpha=0.90, label="95 % mean kinetic CI")
ax_b.plot(t_grid, q_mean[1], "-", color=plotting.COLORS["cobalt"], lw=1.7, label="Posterior median curve")
ax_b.plot(t_bod, y_bod, "o", color=plotting.COLORS["crimson"], ms=5.0, zorder=5, label="NIST BoxBOD data")
ax_b.set_xlabel("Incubation time t (d)")
ax_b.set_ylabel("Biochemical oxygen demand (mg/L)")
ax_b.legend(loc="lower right")

plotting.panel_label(ax_a, "(a)", "Curved joint posterior (b1, b2)")
plotting.panel_label(ax_b, "(b)", "Propagated BOD kinetic bands")
plt.show()"""
            ),
            md(
                r"""**How to Read the Figure:** Panel (a) overlays thinned draws from the affine-invariant ensemble sampler and symplectic HMC around the crimson NIST MLE star at $(213.81, 0.547)$ in $(\mathrm{mg / L}, \mathrm{d}^{-1})$, revealing a banana-shaped negative trade-off where higher plateau $b_1$ compensates for slower rate constant $b_2$ (along with an upward right skew in $b_2$ up to $\approx 1.1$ $\mathrm{d}^{-1}$ because fast saturation before day 2 fits the sparse early points). Panel (b) separates the narrow blue 95 % credible band of the true underlying kinetic curve from the wider peach 95 % posterior predictive band that includes $\pm 17.1$ $\mathrm{mg / L}$ assay noise for future measurements.

**Engineering Takeaway:** On small, nonlinear kinetic datasets with $n = 6$ runs, symmetric local Gauss–Newton standard errors miss the long right tail of $b_2$, whereas both HMC (achieving $\hat R \approx 1.005$ and $\mathrm{ESS} \approx 1000$ draws) and affine-invariant ensemble MCMC (achieving $\hat R \approx 1.01$ and $\mathrm{ESS} > 650$ draws) capture the exact curved trade-off and propagate asymmetric parameter skew directly into reactor residence-time predictions without first-order Taylor linearization."""
            ),
        ],
        # --- Exercise 2 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Consider consecutive first-order catalytic reaction kinetics $A \xrightarrow{k_1} B \xrightarrow{k_2} C$ monitored via inline UV-Vis absorbance of unisolated intermediate $B(t)$ with assay noise $\sigma = 0.024$ AU when true rate constants $k_1 = 0.62$ $\mathrm{min}^{-1}$ and $k_2 = 0.46$ $\mathrm{min}^{-1}$ are nearly equal. Profiling out the unknown molar-absorptivity scale $\alpha = \varepsilon_B C_{A0} k_1 > 0$ exposes the symmetric Bateman time kernel $g(t; k_1, k_2)$:

$$
\begin{aligned}
y_B(t) &= \alpha\,g(t; k_1, k_2) + \varepsilon \\
g(t; k_1, k_2) &= \frac{e^{-k_1 t} - e^{-k_2 t}}{k_2 - k_1} \\
\lim_{k_2 \to k_1} g(t; k_1, k_2) &= t\,e^{-k_1 t}
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $y_B(t)$ | Inline spectroscopic absorbance of intermediate species $B$ at time $t$ | $\mathrm{AU}$ |
| $g(t; k_1, k_2)$ | Exchange-symmetric Bateman intermediate time kernel | $\mathrm{min}$ |
| $k_1, k_2$ | Formation and consumption first-order rate constants | $\mathrm{min}^{-1}$ |
| $\alpha$ | Profiled spectroscopic amplitude $\varepsilon_B C_{A0} k_1$ | $\mathrm{AU / min}$ |

2. Sample $(k_1, k_2)$ via `mcmc.ensemble_sampler` and contrast the curved two-mode boomerang MCMC posterior against the local Laplace Gaussian covariance ellipse $\widehat{\boldsymbol{\Sigma}}\mathstrut_{\mathrm{Laplace}} = (-\nabla^2 \ln p(\hat{\boldsymbol{\theta}}\mathstrut_{\mathrm{MAP}}))^{-1}$ centered at one mode."""
            ),
            code(
                r"""rng = np.random.default_rng(1404)
t_rxn = np.array([0.4, 0.8, 1.3, 2.0, 2.8, 3.8, 5.0, 6.5, 8.5])
sig_abs = 0.024


def g_bateman(t: np.ndarray, k1: float, k2: float) -> np.ndarray:
    dk = k2 - k1
    if abs(dk) < 1e-7:
        km = 0.5 * (k1 + k2)
        return t * np.exp(-km * t) * (1.0 + ((dk * t) ** 2) / 24.0)
    return (np.exp(-k1 * t) - np.exp(-k2 * t)) / dk


y_abs = (1.2 * 0.62) * g_bateman(t_rxn, 0.62, 0.46) + rng.normal(0.0, sig_abs, size=t_rxn.size)


def log_post_rxn(th: np.ndarray) -> float:
    k1, k2 = float(th[0]), float(th[1])
    if not (0.05 < k1 < 2.0 and 0.05 < k2 < 2.0):
        return -np.inf
    g = g_bateman(t_rxn, k1, k2)
    amp_hat = max(0.0, float(np.dot(g, y_abs) / np.dot(g, g)))
    r = (y_abs - amp_hat * g) / sig_abs
    return -0.5 * float(np.dot(r, r))


# Local MAP in k1 > k2 branch and numerical Hessian for local Gaussian ellipse
opt_map = optimize.minimize(lambda th: -log_post_rxn(th), x0=np.array([0.70, 0.40]), method="Nelder-Mead")
th_map = opt_map.x
th_swap = th_map[::-1]

h_fd = 1e-4
H_neg = np.zeros((2, 2), dtype=float)
f0 = -log_post_rxn(th_map)
for i in range(2):
    ei = np.eye(1, 2, i).ravel() * h_fd
    H_neg[i, i] = (-log_post_rxn(th_map + ei) - 2.0 * f0 - log_post_rxn(th_map - ei)) / (h_fd ** 2)
e0, e1 = np.array([h_fd, 0.0]), np.array([0.0, h_fd])
H_neg[0, 1] = H_neg[1, 0] = (
    -log_post_rxn(th_map + e0 + e1)
    + log_post_rxn(th_map + e0 - e1)
    + log_post_rxn(th_map - e0 + e1)
    - log_post_rxn(th_map - e0 - e1)
) / (4.0 * h_fd * h_fd)
cov_laplace = np.linalg.inv(H_neg)

# Compare local Gaussian quadratic penalty at swapped mode against exact zero drop
diff_swap = th_swap - th_map
quad_drop_laplace = 0.5 * float(diff_swap @ H_neg @ diff_swap)
true_drop_swap = log_post_rxn(th_map) - log_post_rxn(th_swap)

res_rxn = mcmc.ensemble_sampler(
    log_post_rxn, np.array([0.54, 0.54]), n_walkers=8, n_steps=2600, burn_in=600, param_names=["k1", "k2"], seed=1405
)
frac_upper = float(np.mean(res_rxn.samples[:, 0] > res_rxn.samples[:, 1]))

heading("Consecutive Kinetics A -> B -> C Near k1 ~ k2: Curved Two-Mode Ridge vs. Local Ellipse")
print(res_rxn.summary())
print(f"\nMode 1 (k1 > k2) = ({th_map[0]:.4f}, {th_map[1]:.4f}) min^-1 | Twin Mode 2 = ({th_swap[0]:.4f}, {th_swap[1]:.4f}) min^-1")
print(f"MCMC posterior mass in k1 > k2 branch: {100.0 * frac_upper:.1f} % (twin branch: {100.0 * (1.0 - frac_upper):.1f} %)")
print(f"Log-posterior drop at Twin Mode 2: local Gaussian predicts {quad_drop_laplace:.2f} vs. exact {true_drop_swap:.6f}")

assert np.isclose(true_drop_swap, 0.0, atol=1e-12)
assert quad_drop_laplace > 3.5
assert 0.30 < frac_upper < 0.70"""
            ),
            md(
                r"""**Engineering Takeaway:** Because the Bateman time kernel $(e^{-k_1 t} - e^{-k_2 t}) / (k_2 - k_1)$ is invariant under exchanging $k_1 \leftrightarrow k_2$, monitoring an uncalibrated intermediate peak $B(t)$ without simultaneously tracking reactant decay $A(t)$ cannot distinguish fast-formation / slow-consumption from slow-formation / fast-consumption. When $k_1 \approx k_2$, the two symmetric modes merge into a curved L-shaped ridge across $k_1 = k_2$: affine-invariant MCMC splits posterior probability evenly across both branches, whereas a local Gauss–Newton ellipse centered at one optimum completely excludes the equally probable twin kinetic regime. Co-measuring $C_A(t)$ or calibrating molar absorptivity $\varepsilon_B$ is essential to break the symmetry."""
            ),
        ],
        # --- Exercise 3 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Target a correlated bivariate Gaussian posterior $\boldsymbol{\theta} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ with correlation $\rho = 0.82$, running $C = 2$ independent Random-Walk Metropolis chains of $N = 1800$ post-warmup draws each in plain NumPy.
2. Split each chain of even length $N$ into two halves of length $M = N / 2$ (forming $S = 2C = 4$ split chains $\theta_{s, t}$ in total), and compute Vehtari's split $\hat R$ from the ratio of the pooled marginal variance estimator $\widehat{\mathrm{Var}}^+$ to the mean within-split-chain variance $W$:

$$
\begin{aligned}
W &= \frac{1}{S}\sum_{s=1}^S s_s^2, \qquad B = \frac{M}{S - 1}\sum_{s=1}^S (\bar\theta_s - \bar\theta)^2 \\
\hat R &= \sqrt{\frac{\frac{M - 1}{M}W + \frac{1}{M}B}{W}}
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $S, M$ | Number of split half-chains (equal to $2C = 4$ chains) and draws per half-chain (equal to $N / 2 = 900$ draws) | - |
| $W$ | Average within-half-chain sample variance across the $S$ split chains | $(\mathrm{param})^2$ |
| $B / M$ | Between-half-chain variance of the $S$ split-chain sample means | $(\mathrm{param})^2$ |
| $\hat R$ | Dimensionless potential scale reduction factor approaching $1$ at stationarity | - |

3. Verify machine-precision agreement with `mcmc.split_rhat` and check that the empirical posterior correlation matches $\rho = 0.82$."""
            ),
            code(
                r"""mu_target = np.array([3.0, -1.5])
cov_target = np.array([[1.0, 0.82], [0.82, 1.0]])
prec_target = np.linalg.inv(cov_target)


def log_prob_biv(th: np.ndarray) -> float:
    d = th - mu_target
    return -0.5 * float(d @ prec_target @ d)


rng = np.random.default_rng(1406)
n_chains, n_burn, n_keep = 2, 400, 1800
step_sd = 0.85
chains_rw = np.empty((n_chains, n_keep, 2), dtype=float)
accepts = 0

for c in range(n_chains):
    curr = mu_target + np.array([2.0 * ((-1) ** c), -2.0 * ((-1) ** c)])
    lp_curr = log_prob_biv(curr)
    for t in range(n_burn + n_keep):
        prop = curr + step_sd * rng.standard_normal(2)
        lp_prop = log_prob_biv(prop)
        if np.log(rng.uniform()) < (lp_prop - lp_curr):
            curr, lp_curr = prop, lp_prop
            if t >= n_burn:
                accepts += 1
        if t >= n_burn:
            chains_rw[c, t - n_burn] = curr

# Plain-NumPy Vehtari split-Rhat
M = n_keep // 2
split_chains = np.concatenate([chains_rw[:, :M, :], chains_rw[:, M : 2 * M, :]], axis=0)
means_s = np.mean(split_chains, axis=1)
vars_s = np.var(split_chains, axis=1, ddof=1)
W_plain = np.mean(vars_s, axis=0)
B_plain = M * np.var(means_s, axis=0, ddof=1)
var_plus = ((M - 1.0) / M) * W_plain + B_plain / M
rhat_plain = np.sqrt(var_plus / W_plain)

rhat_ref = mcmc.split_rhat(chains_rw)
all_draws = chains_rw.reshape(-1, 2)
rho_emp = float(np.corrcoef(all_draws.T)[0, 1])

heading("Plain-NumPy 2-Chain Metropolis & Split-Rhat Verification")
print(f"Acceptance rate = {accepts / (n_chains * n_keep):.3f}, Empirical correlation = {rho_emp:.4f} (true = 0.8200)")
print(f"From-scratch split R-hat : {rhat_plain}")
print(f"engstat_adv split_rhat   : {rhat_ref}")

assert np.allclose(rhat_plain, rhat_ref, rtol=1e-13, atol=1e-13)
assert np.all(rhat_plain < 1.03)
assert abs(rho_emp - 0.82) < 0.05"""
            ),
            md(
                r"""**Engineering Takeaway:** Classical unsplit Gelman–Rubin $\hat R$ can falsely read $\approx 1.00$ when two chains drift monotonically in parallel at the same rate without ever reaching equilibrium. Splitting every chain in half before comparing between-chain and within-chain variances catches both non-stationary within-chain drift and between-chain mode trapping in ten lines of NumPy."""
            ),
        ],
    ],
}

# ===========================================================================
# 15 · Hierarchical Multi-Lot Pooling and Model Discrepancy
# ===========================================================================
SOLUTIONS_09_16["15_hierarchical_and_discrepancy"] = {
    "title": "15 · Hierarchical Multi-Lot Pooling and Model Discrepancy",
    "imports": [
        "from scipy import optimize, stats",
        "from engstat_adv import datasets, hierarchical, viz",
    ],
    "setup": "",
    "answers": [
        # --- Exercise 1 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Load `polymer_heats_hierarchical` (zero-shear melt viscosity $\eta_0$ in $\mathrm{Pa\cdot s}$ across 12 specialty polyamide synthesis lots with unbalanced sample counts $n_j \in [3, 10]$ per lot) and fit REML one-way random-effects partial pooling directly on $\eta_0$ (`eta0_pas`) via `hierarchical.partial_pooling`. (Modeling note: Chapter 15 Case Study 1 pools on log viscosity $\ln\eta_0$ to stabilize multiplicative cup-to-cup CV across wide molecular-weight spans; here lot means remain within $\sim 10$ % of $836$ $\mathrm{Pa\cdot s}$, allowing a direct additive-scale comparison in engineering $\mathrm{Pa\cdot s}$ units while yielding virtually identical shrinkage weights $B_j \approx 10.6\text{–}10.9$ % on the $n_j = 3$ lots.)
2. Each lot's empirical-Bayes shrunk estimate $\hat\theta_j$ blends its noisy raw lot mean $\bar y_j$ toward the precision-weighted grand mean $\hat\mu$ using shrinkage weight $B_j$, which compares within-lot sampling variance $\hat\sigma^2 / n_j$ to total lot variance $\hat\tau^2 + \hat\sigma^2 / n_j$:

$$
\begin{aligned}
\hat\theta_j &= (1 - B_j)\bar y_j + B_j\hat\mu \\
B_j &= \frac{\hat\sigma^2 / n_j}{\hat\tau^2 + \hat\sigma^2 / n_j}
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $\bar y_j, \hat\theta_j$ | Raw unpooled lot mean and partially pooled shrunk lot estimate | $\mathrm{Pa\cdot s}$ |
| $\hat\tau, \hat\sigma$ | REML between-lot and pooled within-lot standard deviations | $\mathrm{Pa\cdot s}$ |
| $n_j, B_j$ | Replicate count in lot $j$ and dimensionless shrinkage factor in $[0, 1]$ | -, - |

3. Compare interval widths on the $n_j = 3$ small lots against standalone within-lot Student $t$ 95 % intervals $\bar y_j \pm t_{0.975, n_j - 1} s_j / \sqrt{n_j}$ and pooled $\hat\sigma$ unpooled intervals, and plot the multi-lot forest shrinkage chart."""
            ),
            code(
                r"""poly = datasets.load("polymer_heats_hierarchical")
lots = poly["lot_id"]
eta0 = poly["eta0_pas"]

pool = hierarchical.partial_pooling(eta0, lots, conf=0.95)

# Standalone within-lot Student-t 95 % interval widths (no variance or mean borrowing across lots)
standalone_widths = np.empty(pool.group_ids.size, dtype=float)
for idx, gid in enumerate(pool.group_ids):
    yj = eta0[lots == gid]
    sj = float(np.std(yj, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=yj.size - 1))
    standalone_widths[idx] = 2.0 * t_crit * sj / np.sqrt(yj.size)

unpooled_pooled_sig_widths = 2.0 * float(stats.norm.ppf(0.975)) * pool.raw_ses
shrunk_widths = pool.shrunk_cis[:, 1] - pool.shrunk_cis[:, 0]

heading("Polyamide Multi-Lot Zero-Shear Viscosity Partial Pooling")
print(pool.summary())

small_mask = pool.group_n == 3
print(
    f"\nSmall lots (n_j = 3, Lots {[int(g) for g in pool.group_ids[small_mask]]}): "
    f"Shrinkage B_j = {pool.shrinkage_factors[small_mask][0]:.3f}, "
    f"mean standalone t-CI width = {np.mean(standalone_widths[small_mask]):.1f} Pa.s -> "
    f"partially pooled width = {np.mean(shrunk_widths[small_mask]):.1f} Pa.s"
)

assert np.all(pool.shrinkage_factors[small_mask] > pool.shrinkage_factors[pool.group_n == 10][0] * 2.5)
assert np.all(shrunk_widths < unpooled_pooled_sig_widths)
assert float(np.mean(shrunk_widths[small_mask])) < 0.65 * float(np.mean(standalone_widths[small_mask]))

fig, (ax_a, ax_b) = plotting.figure(1, 2)

viz.plot_hierarchical_shrinkage(pool, ax=ax_a, xlabel=r"Zero-shear viscosity $\eta_0$ ($\mathrm{Pa\cdot s}$)")
ax_a.set_xlim(585.0, 1190.0)
ax_a.legend(loc="upper right")

order_n = np.argsort(pool.group_n)
ax_b.plot(
    pool.group_n[order_n],
    100.0 * pool.shrinkage_factors[order_n],
    "o-",
    color=plotting.COLORS["cobalt"],
    lw=1.6,
    label=r"Shrinkage weight $B_j$ (%)",
)
ax_b.plot(
    pool.group_n[small_mask],
    100.0 * pool.shrinkage_factors[small_mask],
    "D",
    color=plotting.COLORS["crimson"],
    ms=6.0,
    label=r"Small lots ($n_j = 3$)",
)
ax_b.set_xlabel(r"Replicate measurements per lot $n_j$ (-)")
ax_b.set_ylabel("Shrinkage pull toward grand mean (%)")
ax_b.legend(loc="upper right")

plotting.panel_label(ax_a, "(a)", "Multi-lot viscosity shrinkage")
plotting.panel_label(ax_b, "(b)", r"Adaptive pooling vs. lot size $n_j$")
plt.show()"""
            ),
            md(
                r"""**How to Read the Figure:** Panel (a) contrasts raw unpooled lot means (coral circles with $\pm 1.96 \hat\sigma / \sqrt{n_j}$ bars) against partially pooled empirical-Bayes estimates (cobalt squares) relative to the dashed grand mean of $836.4$ $\mathrm{Pa\cdot s}$: extreme small-sample lots such as Lot 12 (with $n = 3$, raw $735.6$ $\mathrm{Pa\cdot s}$ pulled to $746.6$ $\mathrm{Pa\cdot s}$ after pooling) shift noticeably inward while well-sampled lots such as Lot 7 (with $n = 10$ replicates) barely move. Panel (b) confirms that shrinkage weight $B_j$ scales inversely with lot sample size from 10.9 % at $n_j = 3$ (crimson diamonds) down to 3.6 % at $n_j = 10$.

**Engineering Takeaway:** Grading sparse $n_j = 3$ QA retain samples in isolation inflates 95 % confidence widths via the $t_{0.975, 2} = 4.303$ multiplier to an average of $186.0$ $\mathrm{Pa\cdot s}$, triggering false off-spec rejections and over-blending adjustments. Hierarchical partial pooling borrows both the 58 pooled within-lot degrees of freedom (giving $\hat\sigma = 52.7$ $\mathrm{Pa\cdot s}$ within lots) and the real lot-to-lot distribution (with $\hat\tau = 86.8$ $\mathrm{Pa\cdot s}$ between lots), cutting $n_j = 3$ interval widths by 39 % down to $113.1$ $\mathrm{Pa\cdot s}$ without erasing genuine lot-to-lot molecular-weight differences."""
            ),
        ],
        # --- Exercise 2 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Generate steady-shear viscosity data across $\dot\gamma \in [0.8, 400]$ $\mathrm{s}^{-1}$ from a true Carreau–Yasuda polymer melt $\eta_{\mathrm{true}}(\dot\gamma) = \eta_0 [1 + (\lambda\dot\gamma)^2]^{(n_{\mathrm{true}} - 1)/2}$ (with $\eta_0 = 1200$ $\mathrm{Pa\cdot s}$, $\lambda = 0.8$ $\mathrm{s}$, and true high-shear index $n_{\mathrm{true}} = 0.38$ asymptotically) and fit the simplified power-law model $\ln\eta_{\mathrm{phys}}(x) = \ln K + (n - 1)x$ in log-shear coordinates $x = \ln\dot\gamma$.
2. Because a two-parameter power law cannot bend onto the low-shear Newtonian plateau, Kennedy and O'Hagan add a zero-mean Gaussian-process structural discrepancy $\delta(x) \sim \mathcal{GP}(0, k_{\mathrm{SE}})$ to the observation covariance matrix $\boldsymbol{\Sigma}\mathstrut_{\mathrm{GP}}$:

$$
\begin{aligned}
y_i &= f_{\mathrm{phys}}(x_i; \boldsymbol{\theta}) + \delta(x_i) + \varepsilon_i \\
\Sigma_{\mathrm{GP}, ij} &= \sigma_{\mathrm{disc}}^2 \exp\!\left[-\frac{(x_i - x_j)^2}{2\ell^2}\right] \\
&\quad {}+ \sigma_{\mathrm{noise}}^2 \delta_{ij}
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $f_{\mathrm{phys}}(x; \boldsymbol{\theta})$ | Simplified log power-law model $\ln K + (n - 1)\ln\dot\gamma$ | $\ln(\mathrm{Pa\cdot s})$ |
| $\delta(x)$ | Smooth GP model-discrepancy function absorbing plateau curvature | $\ln(\mathrm{Pa\cdot s})$ |
| $\sigma_{\mathrm{disc}}, \ell$ | Discrepancy amplitude of $0.35$ and log-shear correlation length of $1.5$ | $\ln(\mathrm{Pa\cdot s})$, - |
| $\sigma_{\mathrm{noise}}$ | Instrument repeatability noise swept from $0.06$ down to $0.002$ | $\ln(\mathrm{Pa\cdot s})$ |

3. Sweep decreasing $\sigma_{\mathrm{noise}}$ with `hierarchical.calibrate_with_discrepancy` to contrast overconfident white-noise parameter collapse against discrepancy-aware uncertainty."""
            ),
            code(
                r"""gdot = np.geomspace(0.8, 400.0, 18)
n_true = 0.38
eta_cy = 1200.0 * ((1.0 + (0.8 * gdot) ** 2) ** ((n_true - 1.0) / 2.0))
x_log = np.log(gdot)
y_clean = np.log(eta_cy)


def log_power_law(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    ln_K, n_idx = theta[0], theta[1]
    return ln_K + (n_idx - 1.0) * x


heading("Power-Law Calibration on Carreau-Yasuda Data Across Instrument Precision (True n = 0.3800)")
noise_levels = [0.06, 0.02, 0.006, 0.002]
z_err_naive = []
se_disc_list = []

for sn in noise_levels:
    y_obs = y_clean + np.random.default_rng(1502).normal(0.0, sn, size=x_log.size)
    cal = hierarchical.calibrate_with_discrepancy(
        x_log, y_obs, log_power_law, p0=[7.0, 0.40], sigma_noise=sn, disc_sd=0.35, disc_length_scale=1.5
    )
    n_nv, se_nv = float(cal.params_naive[1]), float(cal.se_naive[1])
    n_gp, se_gp = float(cal.params_discrepancy[1]), float(cal.se_discrepancy[1])
    z_nv = abs(n_nv - n_true) / se_nv
    z_gp = abs(n_gp - n_true) / se_gp
    z_err_naive.append(z_nv)
    se_disc_list.append(se_gp)
    print(
        f"sigma_noise = {sn:5.3f} | Naive n = {n_nv:.4f} +- {se_nv:.4f} ({z_nv:5.1f} SE from true) | "
        f"GP-Disc n = {n_gp:.4f} +- {se_gp:.4f} ({z_gp:4.2f} SE from true)"
    )

assert z_err_naive[-1] > 100.0
assert se_disc_list[-1] > 0.05
assert abs(cal.params_discrepancy[1] - n_true) <= 1.96 * se_disc_list[-1]"""
            ),
            md(
                r"""**Engineering Takeaway:** As rheometer torque precision improves from 6 % down to 0.2 % (`sigma_noise = 0.002`), ordinary white-noise regression mistakes systematic Newtonian-plateau curvature for random error and shrinks $\mathrm{SE}(\hat n)$ down to $\pm 0.0002$ around a biased compromise slope $\hat n = 0.4173$, sitting 150 standard errors away from the true shear-thinning index $n_{\mathrm{true}} = 0.38$. Including a GP discrepancy kernel recognizes that smooth residuals across neighboring shear rates are structural model error rather than independent replicates, keeping $\mathrm{SE}(\hat n) \approx 0.063$ so the 95 % interval honestly covers $0.38$."""
            ),
        ],
        # --- Exercise 3 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Take $k = 7$ rheology round-robin laboratories reporting zero-shear viscosity means $y_i$ and within-lab standard errors $s_i$ on a reference PDMS standard where between-lab protocol differences cause Cochran's homogeneity statistic $Q_0 = \sum (y_i - \hat\mu_0)^2 / s_i^2$ to exceed $k - 1 = 6$.
2. Solve the 1D monotone Mandel–Paule consensus equation for between-laboratory dark variance $\tau^2 \ge 0$ via `scipy.optimize.brentq`, equating the dark-variance-adjusted generalized chi-square statistic to its degrees of freedom $k - 1$:

$$
\begin{aligned}
g(\tau^2) &= \sum_{i=1}^k w_i(\tau^2)\,\left[y_i - \hat\mu(\tau^2)\right]^2 - (k - 1) = 0 \\
w_i(\tau^2) &= \frac{1}{s_i^2 + \tau^2}
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $y_i, s_i$ | Reported viscosity mean and within-lab standard error of laboratory $i$ | $\mathrm{Pa\cdot s}$ |
| $\tau$ | Between-laboratory dark uncertainty standard deviation | $\mathrm{Pa\cdot s}$ |
| $w_i(\tau^2)$ | Inverse total variance weight assigned to laboratory $i$ | $(\mathrm{Pa\cdot s})^{-2}$ |
| $\hat\mu(\tau^2)$ | Weighted interlaboratory consensus mean $\sum w_i y_i / \sum w_i$ | $\mathrm{Pa\cdot s}$ |

3. Compute $\hat\tau_{\mathrm{dark}}$, $\hat\mu$, $\mathrm{SE}(\hat\mu) = (\sum w_i)^{-1/2}$, and the Student $t_{k-1}$ 95 % consensus interval, verifying exact agreement with `hierarchical.consensus_metrology`."""
            ),
            code(
                r"""lab_means = np.array([98.4, 101.2, 99.7, 103.5, 97.8, 100.6, 102.1])
lab_ses = np.array([0.45, 0.60, 0.35, 0.80, 0.50, 0.40, 0.55])
k_labs = lab_means.size
df_mp = float(k_labs - 1)


def mp_residual(tau2: float) -> float:
    w = 1.0 / (lab_ses ** 2 + tau2)
    mu = float(np.sum(w * lab_means) / np.sum(w))
    return float(np.sum(w * ((lab_means - mu) ** 2))) - df_mp


assert mp_residual(0.0) > 0.0  # heterogeneity present (Q > k - 1)
tau2_hat = float(optimize.brentq(mp_residual, 0.0, 50.0, xtol=1e-14))
tau_plain = float(np.sqrt(tau2_hat))

w_hat = 1.0 / (lab_ses ** 2 + tau2_hat)
mu_plain = float(np.sum(w_hat * lab_means) / np.sum(w_hat))
se_plain = float(1.0 / np.sqrt(np.sum(w_hat)))
t_crit = float(stats.t.ppf(0.975, df=k_labs - 1))
ci_plain = (mu_plain - t_crit * se_plain, mu_plain + t_crit * se_plain)

ref_mp = hierarchical.consensus_metrology(lab_means, lab_ses, method="mandel_paule", conf=0.95)

heading("Plain-Python Mandel-Paule Root Solve vs. engstat_adv.hierarchical.consensus_metrology")
print(f"Cochran Q at tau=0 : {ref_mp.chi2_q:.2f} (p = {ref_mp.p_homogeneity:.3e} vs. df = {int(df_mp)})")
print(
    f"From-scratch : mu = {mu_plain:.6f} +- {se_plain:.6f} Pa.s, "
    f"tau_dark = {tau_plain:.6f} Pa.s, CI = [{ci_plain[0]:.4f}, {ci_plain[1]:.4f}]"
)
print(
    f"engstat_adv  : mu = {ref_mp.consensus_mean:.6f} +- {ref_mp.consensus_se:.6f} Pa.s, "
    f"tau_dark = {ref_mp.tau_dark:.6f} Pa.s, CI = [{ref_mp.ci[0]:.4f}, {ref_mp.ci[1]:.4f}]"
)

assert np.isclose(tau_plain, ref_mp.tau_dark, rtol=1e-12, atol=1e-12)
assert np.isclose(mu_plain, ref_mp.consensus_mean, rtol=1e-12, atol=1e-12)
assert np.allclose(ci_plain, ref_mp.ci, rtol=1e-12, atol=1e-12)"""
            ),
            md(
                r"""**Engineering Takeaway:** Every laboratory reported tight internal repeatability with $s_i \in [0.35, 0.80]$ $\mathrm{Pa\cdot s}$, yet their means span $97.8$ to $103.5$ $\mathrm{Pa\cdot s}$ (yielding $Q = 72.70$ on 6 degrees of freedom and $p = 1.14 \times 10^{-13}$ heterogeneity) due to unmodeled temperature-bath, gap-zeroing, and edge-trimming differences. Naive inverse-variance weighting by $1 / s_i^2$ lets the single lab reporting the smallest internal $s_i$ dominate with an unrealistically narrow $\pm 0.18$ $\mathrm{Pa\cdot s}$ SE, whereas Mandel–Paule quantifies $\hat\tau_{\mathrm{dark}} = 1.92$ $\mathrm{Pa\cdot s}$ of between-lab dark uncertainty, equalizes lab weights, and produces a realistic certified reference interval $[98.58, 102.26]$ $\mathrm{Pa\cdot s}$."""
            ),
        ],
    ],
}

# ===========================================================================
# 16 · Sequential Testing (Wald SPRT) and Interim Stopping
# ===========================================================================
SOLUTIONS_09_16["16_sequential_testing_sprt"] = {
    "title": "16 · Sequential Testing (Wald SPRT) and Interim Stopping",
    "imports": [
        "from scipy import optimize, stats",
        "from engstat_adv import sequential, viz",
    ],
    "setup": "",
    "answers": [
        # --- Exercise 1 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Size a sequential destructive weld/vessel burst-pressure acceptance test comparing good-lot mean $\mu_0 = 42.0$ $\mathrm{MPa}$ against degraded-lot mean $\mu_1 = 39.5$ $\mathrm{MPa}$ with known standard deviation $\sigma = 3.0$ $\mathrm{MPa}$, producer risk $\alpha = 0.05$, and consumer risk $\beta = 0.10$.
2. After each burst specimen $x_i$, Wald's Sequential Probability Ratio Test updates the cumulative Gaussian log-likelihood ratio $\Lambda_n$ and stops as soon as $\Lambda_n$ crosses lower acceptance wall $B = \ln[\beta / (1 - \alpha)]$ or upper rejection wall $A = \ln[(1 - \beta) / \alpha]$:

$$
\begin{aligned}
\Lambda_n &= \sum_{i=1}^n \frac{\mu_1 - \mu_0}{\sigma^2}\left(x_i - \frac{\mu_0 + \mu_1}{2}\right) \\
n_{\mathrm{fixed}} &= \left\lceil \frac{(z_{1-\alpha} + z_{1-\beta})^2 \sigma^2}{(\mu_1 - \mu_0)^2} \right\rceil
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $\Lambda_n$ | Cumulative log-likelihood ratio $\ln[L(\mu_1) / L(\mu_0)]$ after $n$ burst specimens | - |
| $B, A$ | Wald lower (accept $H_0$ wall) and upper (accept $H_1$ wall) stopping boundaries | - |
| $n_{\mathrm{fixed}}$ | Matched fixed-sample destructive test count of 13 specimens | - |

3. Compare analytical `sequential.sprt_oc_asn` curves against 3000 Monte Carlo sequential burst streams at $\mu_0$ and $\mu_1$, and plot a sample degraded-lot trajectory alongside the ASN savings curve."""
            ),
            code(
                r"""mu0, mu1, sig = 42.0, 39.5, 3.0
alpha_w, beta_w = 0.05, 0.10

mu_grid = np.linspace(37.5, 44.0, 131)
oc_asn = sequential.sprt_oc_asn(mu_grid, theta0=mu0, theta1=mu1, alpha=alpha_w, beta=beta_w, kind="normal", sigma=sig)
ref_pts = sequential.sprt_oc_asn([mu1, mu0], theta0=mu0, theta1=mu1, alpha=alpha_w, beta=beta_w, kind="normal", sigma=sig)

rng = np.random.default_rng(1601)
n_trials = 3000
n_used_h0 = np.empty(n_trials, dtype=int)
n_used_h1 = np.empty(n_trials, dtype=int)
rej_h0 = 0
acc_h0_under_h1 = 0

for k in range(n_trials):
    r0 = sequential.sprt_normal(rng.normal(mu0, sig, size=120), mu0, mu1, sig, alpha=alpha_w, beta=beta_w)
    r1 = sequential.sprt_normal(rng.normal(mu1, sig, size=120), mu0, mu1, sig, alpha=alpha_w, beta=beta_w)
    n_used_h0[k] = r0.n_used
    n_used_h1[k] = r1.n_used
    rej_h0 += int(r0.decision == "accept_h1")
    acc_h0_under_h1 += int(r1.decision == "accept_h0")

heading("Destructive Burst-Pressure Wald SPRT vs. Fixed-Sample Plan")
print(f"Matched fixed-sample test count: n_fixed = {oc_asn.fixed_n} specimens")
print(
    f"Under H0 (mu=42.0 MPa): Wald ASN = {ref_pts.asn[1]:.2f}, MC mean N = {np.mean(n_used_h0):.2f} "
    f"({100.0 * (1.0 - np.mean(n_used_h0) / oc_asn.fixed_n):.1f} % savings), Type-I = {rej_h0 / n_trials:.4f}"
)
print(
    f"Under H1 (mu=39.5 MPa): Wald ASN = {ref_pts.asn[0]:.2f}, MC mean N = {np.mean(n_used_h1):.2f} "
    f"({100.0 * (1.0 - np.mean(n_used_h1) / oc_asn.fixed_n):.1f} % savings), Type-II = {acc_h0_under_h1 / n_trials:.4f}"
)

assert np.all(ref_pts.asn < 0.55 * oc_asn.fixed_n)
assert float(np.mean(n_used_h0)) < 0.62 * oc_asn.fixed_n
assert float(np.mean(n_used_h1)) < 0.72 * oc_asn.fixed_n
assert (rej_h0 / n_trials) <= alpha_w + 0.005 and (acc_h0_under_h1 / n_trials) <= beta_w + 0.005

# Representative degraded-lot trajectory stopping early at n = 6
demo_stream = np.random.default_rng(1609).normal(mu1, sig, size=20)
demo_res = sequential.sprt_normal(demo_stream, mu0, mu1, sig, alpha=alpha_w, beta=beta_w)
assert demo_res.decision == "accept_h1" and demo_res.n_used == 6
demo_trim = sequential.sprt_normal(demo_stream[: demo_res.n_used], mu0, mu1, sig, alpha=alpha_w, beta=beta_w)

fig, (ax_a, ax_b) = plotting.figure(1, 2)

viz.plot_sprt(demo_trim, ax=ax_a, xlabel="Burst specimen number n (-)")
ax_a.legend(loc="lower right")

ax_b.axhline(
    oc_asn.fixed_n,
    color=plotting.COLORS["crimson"],
    ls="--",
    lw=1.5,
    label=f"Fixed-sample test (n = {oc_asn.fixed_n})",
)
ax_b.plot(oc_asn.param_grid, oc_asn.asn, "-", color=plotting.COLORS["cobalt"], lw=1.7, label="Wald analytical ASN")
ax_b.plot(
    [mu1, mu0],
    [np.mean(n_used_h1), np.mean(n_used_h0)],
    "D",
    color=plotting.COLORS["plum"],
    ms=5.8,
    label="MC mean N (w/ overshoot)",
)
ax_b.axvline(mu0, color=plotting.COLORS["muted"], ls=":", lw=1.0)
ax_b.axvline(mu1, color=plotting.COLORS["muted"], ls=":", lw=1.0)
ax_b.set_ylim(2.0, 17.5)
ax_b.set_xlabel("True lot mean burst pressure (MPa)")
ax_b.set_ylabel("Expected specimens destroyed E[N] (-)")
ax_b.legend(loc="upper right")

plotting.panel_label(ax_a, "(a)", "Sequential burst LLR stopping path")
plotting.panel_label(ax_b, "(b)", "Average sample number vs. fixed n")
plt.show()"""
            ),
            md(
                r"""**How to Read the Figure:** Panel (a) traces a degraded lot with true mean $\mu = 39.5$ $\mathrm{MPa}$ whose cumulative log-likelihood ratio climbs out of the shaded continuation corridor across the dashed upper rejection boundary $A = +2.890$ on specimen $n = 6$ (crimson diamond), halting destructive testing early. Panel (b) compares the horizontal fixed-sample requirement of $n_{\mathrm{fixed}} = 13$ vessels against Wald's analytical ASN curve (peaking near 9.4 at the midpoint $40.75$ $\mathrm{MPa}$ and dropping to 5.74 at $\mu_0$ and 6.84 at $\mu_1$ values); the purple Monte Carlo diamonds sit roughly two specimens above Wald's continuous-boundary formula due to discrete step overshoot across $A$ and $B$.

**Engineering Takeaway:** When each hydro-burst prototype costs thousands of dollars in precision welding and machining, fixed-sample testing destroys 13 vessels on every incoming lot regardless of how clearly early bursts pass or fail. Wald's analytical ASN predicts 5.74 and 6.84 specimens (cutting testing in half), while real discrete-step testing with boundary overshoot averages 7.66 vessels on good lots (41.0 % savings versus $n = 13$ fixed tests) and 8.86 vessels on degraded lots (31.8 % savings) while tightening empirical Type-I (3.7 %) and Type-II (5.8 %) error rates well below the nominal 5 % Type-I and 10 % Type-II specification (cutting sample size by roughly half relative to the 17-specimen fixed test required to match those stricter realized error rates)."""
            ),
        ],
        # --- Exercise 2 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. Simulate 50 000 null pilot-plant catalyst trials under $H_0 : \delta = 0$ of maximum length $N_{\max} = 25$ runs where an engineer peeks after every 5 runs at $n_k \in \{5, 10, 15, 20, 25\}$, giving $K = 5$ equally spaced information fractions $t_k = k / 5$.
2. Contrast naive repeated two-sided $p < 0.05$ stopping (where $\lvert Z_k \rvert \ge 1.960$ triggers termination at any look) against O'Brien–Fleming group-sequential boundaries (`sequential.group_sequential_bounds`), which scale critical $Z$ cutoffs inversely with $\sqrt{t_k}$ so early small-sample looks require decisive evidence while the final look stays close to $1.96$:

$$
Z_k = \frac{1}{\sqrt{n_k}}\sum_{i=1}^{n_k} X_i, \qquad c_k^{\mathrm{OBF}} = \frac{c_{\mathrm{OBF}}}{\sqrt{k / K}}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $Z_k$ | Standardized cumulative yield-difference statistic at interim look $k$ | - |
| $t_k$ | Information fraction $n_k / N_{\max} = k / K$ at look $k$ | - |
| $c_k^{\mathrm{OBF}}$ | O'Brien–Fleming two-sided critical boundary calibrated to total $\alpha = 0.05$ | - |

3. Quantify the Type-I false-alarm inflation under naive peeking and verify exact 5 % overall error restoration under O'Brien–Fleming boundaries."""
            ),
            code(
                r"""rng = np.random.default_rng(1602)
n_sim = 50_000
look_ns = np.array([5, 10, 15, 20, 25])
K_looks = look_ns.size

# Vectorized simulation of 50,000 null 25-run catalyst campaigns
X_null = rng.standard_normal((n_sim, 25))
cum_sums = np.cumsum(X_null, axis=1)[:, look_ns - 1]
Z_looks = cum_sums / np.sqrt(look_ns[None, :])

z_naive = float(stats.norm.ppf(0.975))
obf = sequential.group_sequential_bounds(n_looks=K_looks, alpha=0.05, design="obrien_fleming")

fa_naive = float(np.mean(np.any(np.abs(Z_looks) >= z_naive, axis=1)))
fa_obf = float(np.mean(np.any(np.abs(Z_looks) >= obf.z_bounds[None, :], axis=1)))

heading("5-Look Interim Peeking in a 25-Run Catalyst Trial (50,000 Null Campaigns)")
print(obf.summary())
print(f"\nNaive p < 0.05 peeking false-alarm rate : {100.0 * fa_naive:.2f} % (nearly 3x nominal 5.00 %)")
print(f"O'Brien-Fleming overall false-alarm rate: {100.0 * fa_obf:.2f} % (target = 5.00 %)")

assert fa_naive > 0.135
assert abs(fa_obf - 0.05) < 0.004"""
            ),
            md(
                r"""**Engineering Takeaway:** Checking $p < 0.05$ every 5 runs in a 25-run pilot reactor campaign inflates the false-discovery rate from 5.0 % to 14.2 %, nearly tripling the chance of halting a baseline run and claiming a phantom catalyst improvement from random transient drift. O'Brien–Fleming boundaries demand $\lvert Z_1 \rvert \ge 4.56$ (nominal $p \le 5.1 \times 10^{-6}$ cutoff) at $n = 5$ to stop for a massive breakthrough while relaxing smoothly to $\lvert Z_5 \rvert \ge 2.04$ (nominal $p \le 0.041$ cutoff) at run 25, restoring exact 5.0 % familywise Type-I error with minimal loss of final-look power."""
            ),
        ],
        # --- Exercise 3 ---
        [
            md(
                r"""**Step-by-Step Plan:**

1. For $K = 4$ equally spaced interim looks (where $t_k = k / 4$ denotes information fraction) under Pocock's constant $Z$ boundary $\lvert Z_k \rvert \ge c_P$, map $Z_k$ to standard Brownian motion $W_k = \sqrt{t_k} Z_k$, which starts at $W_0 = 0$, evolves by independent Gaussian increments $\Delta W_k \sim \mathcal{N}(0, 1 / K)$, and continues while $\lvert W_k \rvert < b_k = c_P\sqrt{t_k}$.
2. Because the null density $f_k(x)$ on $(-b_k, b_k)$ is symmetric, fold the continuation integral onto $[0, b_k]$ using Gauss–Legendre quadrature nodes to propagate the unstopped density and accumulate each look's exit probability $\Delta\alpha_k(c_P)$:

$$
\begin{aligned}
K_s(x, y) &= \sigma_s^{-1}\phi((x - y)/\sigma_s) + \sigma_s^{-1}\phi((x + y)/\sigma_s) \\
f_k(x) &= \int_0^{b_{k-1}} K_s(x, y) f_{k-1}(y)\,\mathrm{d}y, \qquad \sigma_s = \frac{1}{\sqrt{K}}
\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $f_k(x)$ | Folded density of Brownian path surviving looks $1, \dots, k$ at $\lvert W_k \rvert = x \in [0, b_k)$ | - |
| $b_k$ | Brownian continuation threshold $c_P\sqrt{k / K}$ at look $k$ | - |
| $\sigma_s$ | Brownian step standard deviation $1 / \sqrt{K} = 0.5$ between looks | - |
| $c_P$ | Pocock constant critical $Z$ cutoff solved so $\sum_{k=1}^K \Delta\alpha_k(c_P) = \alpha$ | - |

3. Solve $\sum_{k=1}^4 \Delta\alpha_k(c_P) = 0.05$ via `scipy.optimize.brentq` and verify machine-precision agreement with `sequential.group_sequential_bounds(4, alpha=0.05, design='pocock')`."""
            ),
            code(
                r"""K = 4
alpha_target = 0.05
s_step = 1.0 / np.sqrt(float(K))
t_frac = np.arange(1, K + 1, dtype=float) / float(K)
sqrt_t = np.sqrt(t_frac)

# 64-point Gauss-Legendre quadrature mapped to [0, 1]
u_leg, w_leg = np.polynomial.legendre.leggauss(64)
u01 = 0.5 * (u_leg + 1.0)
w01 = 0.5 * w_leg


def pocock_spending(c_p: float) -> np.ndarray:
    b = c_p * sqrt_t
    inc = np.empty(K, dtype=float)
    inc[0] = 2.0 * float(stats.norm.sf(c_p))

    x_prev = b[0] * u01
    w_prev = b[0] * w01
    f_prev = (2.0 / s_step) * stats.norm.pdf(x_prev / s_step)

    for k in range(1, K):
        wf = w_prev * f_prev
        p_exit = stats.norm.sf((b[k] + x_prev) / s_step) + stats.norm.sf((b[k] - x_prev) / s_step)
        inc[k] = float(np.dot(wf, p_exit))
        if k < K - 1:
            x_curr = b[k] * u01
            w_curr = b[k] * w01
            kern = (
                stats.norm.pdf((x_curr[:, None] - x_prev[None, :]) / s_step)
                + stats.norm.pdf((x_curr[:, None] + x_prev[None, :]) / s_step)
            ) / s_step
            f_prev = kern @ wf
            x_prev, w_prev = x_curr, w_curr
    return inc


c_pocock = float(optimize.brentq(lambda c: float(np.sum(pocock_spending(c))) - alpha_target, 1.96, 3.0, xtol=1e-14))
inc_plain = pocock_spending(c_pocock)

ref_pocock = sequential.group_sequential_bounds(n_looks=4, alpha=0.05, design="pocock")

heading("Plain-Python Brownian Quadrature Pocock Solver vs. engstat_adv.sequential")
print(
    f"From-scratch : c_P = {c_pocock:.10f}, nominal p = {2.0 * stats.norm.sf(c_pocock):.6f}, "
    f"spend = {np.round(inc_plain, 6)}"
)
print(
    f"engstat_adv  : c_P = {ref_pocock.z_bounds[0]:.10f}, nominal p = {ref_pocock.nominal_p_bounds[0]:.6f}, "
    f"spend = {np.round(ref_pocock.incremental_alpha, 6)}"
)

assert np.isclose(c_pocock, ref_pocock.z_bounds[0], rtol=1e-12, atol=1e-12)
assert np.allclose(inc_plain, ref_pocock.incremental_alpha, rtol=1e-11, atol=1e-11)
assert np.isclose(np.sum(inc_plain), alpha_target, atol=1e-13)"""
            ),
            md(
                r"""**Engineering Takeaway:** Because cumulative interim $Z_1, \dots, Z_4$ share overlapping observations (where $\mathrm{Corr}(Z_j, Z_k) = \sqrt{j / k}$ links successive looks), Pocock's exact boundary $c_P = 2.3613$ (nominal $p = 0.0182$ per look) is noticeably less conservative than an independent Bonferroni split at $\Phi^{-1}(1 - 0.05 / 8) = 2.4977$ (nominal $p = 0.0125$ per look). Recursive 1D Brownian quadrature evaluates this correlated 4D Gaussian orthant integral to 14-digit accuracy in milliseconds without Monte Carlo noise."""
            ),
        ],
    ],
}
