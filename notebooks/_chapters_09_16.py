"""Chapters 09 through 16 generator specifications for engstat-advanced."""

from __future__ import annotations

from _exercises import EXERCISES
from _helpers import code, colab_badge, md, setup_cell

CHAPTERS_09_16: dict[str, list] = {}

# ============================================================================
# Chapter 09: Block Maxima and Generalized Extreme Value Return Levels
# ============================================================================
CHAPTERS_09_16["09_extreme_value_gev"] = [
    md(
        colab_badge("notebooks/09_extreme_value_gev.ipynb")
        + "\n\n"
        + """# 09 · Block Maxima and Generalized Extreme Value Return Levels

**Prerequisites:** [Volume I Ch. 02 (Distributions & Central Limit Theorem)](https://ktwyw.github.io/engstat/notebooks/distributions), [Volume I Ch. 03 (Confidence Intervals)](https://ktwyw.github.io/engstat/notebooks/confidence-and-tolerance-intervals), order statistics, maximum likelihood estimation | **Estimated Study Time:** 90 minutes

Process cooling towers, air-cooled condensers, and outdoor winterized heat-rejection loops on the Eurasian steppe (`astana_steppe_extremes`, synthetic continental-climate teaching dataset, $N = 60$ annual extremes) do not fail at average July or January temperatures. A mechanical-draft cooling loop trips when wet- and dry-bulb temperatures hit a 50-year or 100-year summer peak, while carbon-steel manifolds and instrumentation impulse lines embrittle or freeze during a 100-year winter cold snap.

A common but hazardous shortcut is to compute the sample mean $\\bar x$ and standard deviation $s$ of annual peak temperatures and extrapolate a Gaussian quantile $\\bar x + z_{1 - 1/T} s$. That shortcut misapplies the Central Limit Theorem. The Central Limit Theorem governs *sums and averages* of observations, whereas structural and thermal survival is governed by the *maximum* $M_m = \\max(X_1, \\dots, X_m)$ of each annual block. Even modest heavy-tailed skewness causes a Gaussian bell curve to underpredict 100-year extremes by several degrees Celsius or tens of percent in wind and surge load, whereas bounded physical ceilings curve below a straight Gumbel line.

### Learning Objectives

1. **Conceptual:** Explain why the Fisher–Tippett–Gnedenko theorem replaces the Gaussian bell curve with the three-regime Generalized Extreme Value (GEV) family across Gumbel (where $\\xi = 0$ holds), Fréchet heavy-tailed (where $\\xi > 0$ holds), and reverse-Weibull bounded (where $\\xi < 0$ holds) domains of attraction.
2. **Algorithmic:** Compute Hosking's unbiased Probability-Weighted Moments (PWMs) and L-moments in plain NumPy, invert L-skewness $\\tau_3$ for $\\xi$, and evaluate the $T$ year return level $z_T$ smoothly across $\\xi \\to 0$ without floating-point cancellation.
3. **Verification:** Cross-check from-scratch L-moment and return-level calculations against `extremes.fit_gev` on the 60-year `astana_steppe_extremes` synthetic continental design benchmark, and contrast symmetric delta-method confidence bars against asymmetric profile-likelihood intervals."""
    ),
    setup_cell(
        [
            "from scipy import optimize, special, stats",
            "from engstat_adv import datasets, extremes",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### Block Maxima and the Unified GEV Distribution

Suppose a chemical facility logs daily peak ambient temperatures or wind gusts $X_1, \\dots, X_m$ within each year, and records the annual block maximum $M_m = \\max(X_1, \\dots, X_m)$. When linearly rescaled block maxima $(M_m - b_m)/a_m$ converge to a non-degenerate limit distribution as block length $m$ grows, the Fisher–Tippett–Gnedenko theorem guarantees that the limit belongs to the **Generalized Extreme Value (GEV)** family.

In the GEV cumulative distribution function below, the standardized offset $(x - \\mu)/\\sigma$ measures how many scale units $x$ sits above the block-maxima location $\\mu$, while the shape parameter $\\xi$ controls how rapidly the upper tail decays — yielding polynomial Fréchet heavy tails for $\\xi > 0$, exponential Gumbel light tails for $\\xi = 0$, and a hard physical ceiling at $\\mu - \\sigma / \\xi$ for $\\xi < 0$:

$$
F_{\\mathrm{GEV}}(x; \\mu, \\sigma, \\xi)
= \\exp\\!\\left\\{-\\left[1 + \\xi\\left(\\frac{x - \\mu}{\\sigma}\\right)\\right]_+^{-1/\\xi}\\right\\},
\\qquad \\sigma > 0.
$$

### Return Periods, Return Levels, and Continuous Evaluation Across the Gumbel Limit

Engineers design equipment against a **design return level** $z_T$ for return period $T$: the load or temperature exceeded in any single annual block with probability $1 / T$, corresponding to non-exceedance probability $F_{\\mathrm{GEV}}(z_T) = 1 - 1/T$ for $T > 1$. Because independent years behave like Bernoulli trials with exceedance probability $p = 1/T$, the probability of experiencing at least one $T$ year event during an $L$ year plant service life is $1 - (1 - 1/T)^L$; for $L = T = 100$ years, this lifetime encounter probability is $1 - 0.99^{100} \\approx 0.634$, or $63.4$ %.

Setting $F_{\\mathrm{GEV}}(z_T) = 1 - 1/T$ and defining the Gumbel reduced variate $w_T = {-\\ln[-\\ln(1 - 1/T)]}$ isolates $z_T$. In the return-level equation below, the numerator $\\exp(\\xi w_T) - 1$ measures nonlinear tail curvature relative to the Gumbel variate $w_T$, the denominator $\\xi$ normalizes that curvature so the ratio approaches $w_T$ smoothly as $\\xi \\to 0$, and $\\sigma$ scales the excursion above $\\mu$:

$$
z_T = \\mu + \\sigma\\,\\frac{\\exp(\\xi w_T) - 1}{\\xi},
\\qquad w_T = -\\ln\\!\\bigl(-\\ln(1 - 1/T)\\bigr).
$$

### Unbiased Probability-Weighted Moments and L-Moments

For moderate historical records spanning $n = 30$ to $80$ years, ordinary sample skewness is dominated by the single largest observation, and unconstrained maximum likelihood can wander when $\\xi$ is uncertain. Hosking (1990) stabilized small-sample extreme-value estimation using **Probability-Weighted Moments** $\\beta_r = \\mathbb{E}[X \\{F(X)\\}^r]$ and their linear combinations, the **L-moments** $\\lambda_1, \\lambda_2, \\lambda_3$.

Given ascending order statistics $x_{(1)} \\le x_{(2)} \\le \\dots \\le x_{(n)}$, the unbiased sample PWM estimators $b_0, b_1, b_2$ weight each sorted observation by the combinatorial count of smaller sample elements in the numerator, divided by the total number of $(r + 1)$ tuples in the denominator:

$$
b_0 = \\frac{1}{n}\\sum_{i=1}^{n} x_{(i)}, \\qquad
b_1 = \\frac{1}{n(n - 1)}\\sum_{i=1}^{n} (i - 1)x_{(i)}, \\qquad
b_2 = \\frac{1}{n(n - 1)(n - 2)}\\sum_{i=1}^{n} (i - 1)(i - 2)x_{(i)}.
$$

The first three sample L-moments are $l_1 = b_0$ (location), $l_2 = 2b_1 - b_0$ (L-scale), and $l_3 = 6b_2 - 6b_1 + b_0$, giving dimensionless L-skewness $t_3 = l_3 / l_2 \\in (-1, 1)$. For a GEV distribution with $\\xi < 1$, population L-skewness depends solely on $\\xi$; in the ratio below, the numerator measures the Box–Cox stretched log-3 spacing and the denominator measures the stretched log-2 spacing:

$$
\\tau_3(\\xi) = 2\\,\\frac{(3^{\\xi} - 1)/\\xi}{(2^{\\xi} - 1)/\\xi} - 3, \\qquad
\\sigma = \\frac{\\lambda_2}{\\Gamma(1 - \\xi)\\,[(2^{\\xi} - 1)/\\xi]}, \\qquad
\\mu = \\lambda_1 - \\sigma\\,\\frac{\\Gamma(1 - \\xi) - 1}{\\xi}.
$$

| Symbol | Meaning | Units |
|---|---|---|
| $M_m$ | Annual or fixed-duration block maximum over $m$ sub-observations | physical unit of $X$ such as $^\\circ\\mathrm{C}$ or $\\mathrm{MPa}$ |
| $\\mu, \\sigma$ | GEV block-maxima location and positive scale parameters | unit of $X$ |
| $\\xi$ | GEV tail-shape parameter across Fréchet $\\xi > 0$, Gumbel $\\xi = 0$, and bounded $\\xi < 0$ regimes | dimensionless |
| $T, w_T$ | Return period in blocks with $T > 1$ and Gumbel reduced variate ${-\\ln[-\\ln(1 - 1/T)]}$ | blocks or years; dimensionless |
| $z_T$ | Design return level exceeded with probability $1/T$ per block | unit of $X$ |
| $b_r, l_r, t_3$ | Unbiased sample PWMs, sample L-moments, and sample L-skewness $l_3 / l_2$ | unit of $X$; dimensionless for $t_3$ |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

To fit a GEV distribution by L-moments and evaluate $z_T$ without black-box wrappers:

1. **Sort block maxima ascending:** Compute unbiased PWMs $b_0, b_1, b_2$ using 0-based index array $k = i - 1 \\in \\{0, 1, \\dots, n - 1\\}$.
2. **Form linear L-moment combinations:** Compute $l_1 = b_0$, $l_2 = 2b_1 - b_0$, $l_3 = 6b_2 - 6b_1 + b_0$, and L-skewness $t_3 = l_3 / l_2$.
3. **Invert L-skewness for shape:** Solve $\\tau_3(\\hat\\xi) = t_3$ via 1D bracketed root-finding (`scipy.optimize.brentq`) using a Taylor-safe Box–Cox helper `boxcox_exp(w, xi)` that switches cleanly from `np.expm1(xi * w) / xi` to $w(1 + \\tfrac{1}{2}\\xi w + \\tfrac{1}{6}\\xi^2 w^2)$ when $\\lvert \\xi \\rvert < 10^{-8}$.
4. **Recover scale, location, and return level:** Compute $\\hat\\sigma$ and $\\hat\\mu$ from $l_2$, $l_1$, and $\\Gamma(1 - \\hat\\xi)$, then evaluate $z_T = \\hat\\mu + \\hat\\sigma \\cdot \\mathrm{boxcox\\_exp}(w_T, \\hat\\xi)$.

> **Common Pitfalls and Watch-Outs:**
> - **Opposite shape-sign convention in SciPy:** `scipy.stats.genextreme` defines its shape parameter as $c = -\\xi$, whereas standard Extreme Value Theory (Coles 2001; `engstat_adv.extremes`) uses $+\\xi$ (positive for heavy Fréchet tails, negative for bounded upper tails). Passing $\\hat\\xi$ directly into `scipy.stats.genextreme` without negating flips heavy tails into bounded ceilings.
> - **Catastrophic cancellation near zero shape:** Evaluating `(np.exp(xi * w) - 1.0) / xi` naively loses all significant digits as $\\xi \\to 0$; always use `np.expm1` with a fourth-order Taylor branch for $\\lvert \\xi \\rvert < 10^{-8}$.
> - **Minima require negation before block-maxima fitting:** Because the GEV theorem applies to *maxima*, extreme cold snaps $X_{\\min}$ must be negated to cold-severity maxima $Y = -X_{\\min}$, fitted to GEV, and negated back via $z_{T,\\mathrm{cold}} = -z_{T,Y}$, reversing lower and upper confidence endpoints."""
    ),
    code(
        """# Load 60 years of synthetic continental steppe extremes [SYNTHETIC TEACHING DATASET]
steppe = datasets.load("astana_steppe_extremes")
years = steppe["year"]
summer_max = steppe["summer_max_c"]
winter_min = steppe["winter_min_c"]


def boxcox_exp(w: float, xi: float) -> float:
    \"\"\"Evaluate (exp(xi * w) - 1) / xi smoothly across xi -> 0.\"\"\"
    if abs(xi) < 1e-8:
        u = xi * w
        return float(w * (1.0 + u * (0.5 + u * (1.0 / 6.0 + u / 24.0))))
    return float(np.expm1(xi * w) / xi)


# Step 1-2: Unbiased sample PWMs (b0, b1, b2) and L-moments (l1, l2, t3)
x_sorted = np.sort(summer_max)
n = x_sorted.size
k = np.arange(n, dtype=float)  # k = i - 1 in 0-based indexing
b0 = float(np.mean(x_sorted))
b1 = float(np.dot(k, x_sorted) / (n * (n - 1.0)))
b2 = float(np.dot(k * (k - 1.0), x_sorted) / (n * (n - 1.0) * (n - 2.0)))
l1, l2, l3 = b0, 2.0 * b1 - b0, 6.0 * b2 - 6.0 * b1 + b0
t3 = l3 / l2

# Step 3-4: Exact root of theoretical GEV L-skewness tau3(xi) == t3
tau3_gev = lambda xi: 2.0 * (boxcox_exp(np.log(3.0), xi) / boxcox_exp(np.log(2.0), xi)) - 3.0
xi_manual = float(optimize.brentq(lambda xi: tau3_gev(xi) - t3, -0.90, 0.90, xtol=1e-13))
g1 = float(np.exp(special.gammaln(1.0 - xi_manual)))
scale_manual = l2 / (g1 * boxcox_exp(np.log(2.0), xi_manual))
loc_manual = l1 - scale_manual * ((g1 - 1.0) / xi_manual)

# 100-year return level from plain-NumPy parameters
w_100 = float(-np.log(-np.log1p(-1.0 / 100.0)))
z100_manual = loc_manual + scale_manual * boxcox_exp(w_100, xi_manual)

# Cross-check against engstat_adv.extremes.fit_gev(method="lmoments")
fit_lm = extremes.fit_gev(summer_max, method="lmoments")
rl100_lm = fit_lm.return_level(100.0, ci_method="delta")

heading("Plain-NumPy L-Moments vs extremes.fit_gev(method='lmoments')")
print(f"Manual   (mu, sigma, xi) = ({loc_manual:.6f}, {scale_manual:.6f}, {xi_manual:.6f}), z_100 = {z100_manual:.4f} degC")
print(f"Package  (mu, sigma, xi) = ({fit_lm.loc:.6f}, {fit_lm.scale:.6f}, {fit_lm.shape_xi:.6f}), z_100 = {rl100_lm.level:.4f} degC")

assert np.isclose(loc_manual, fit_lm.loc, rtol=1e-11, atol=1e-11)
assert np.isclose(scale_manual, fit_lm.scale, rtol=1e-11, atol=1e-11)
assert np.isclose(xi_manual, fit_lm.shape_xi, rtol=1e-11, atol=1e-11)
assert np.isclose(z100_manual, rl100_lm.level, rtol=1e-11, atol=1e-11)"""
    ),
    md(
        """## Case Study 1: Why Tail Shape Governs Structural and Thermal Survival

Before examining the steppe facility record, we visualize how the dimensionless shape parameter $\\xi$ alters upper-tail densities and Gumbel return-level plots even when location $\\mu = 36.0$ $^\\circ\\mathrm{C}$ and scale $\\sigma = 2.0$ $^\\circ\\mathrm{C}$ are held identical, and compare them against a moment-matched Gaussian curve."""
    ),
    code(
        """# Compare three analytical GEV tail regimes with identical (mu=36.0, sigma=2.0)
gev_models = [
    ("Reverse-Weibull ($\\\\xi = -0.22$)", extremes.GEVFit(36.0, 2.0, -0.22, np.zeros(3), np.zeros((3, 3)), 0.0, 0.0, "analytic")),
    ("Gumbel ($\\\\xi = 0.00$)", extremes.GEVFit(36.0, 2.0, 0.0, np.zeros(3), np.zeros((3, 3)), 0.0, 0.0, "analytic")),
    ("Fréchet ($\\\\xi = +0.25$)", extremes.GEVFit(36.0, 2.0, 0.25, np.zeros(3), np.zeros((3, 3)), 0.0, 0.0, "analytic")),
]

x_grid = np.linspace(31.0, 56.5, 420)
periods = np.logspace(np.log10(1.15), np.log10(250.0), 160)
probs = 1.0 - 1.0 / periods

# Moment-matched Gaussian approximation to the Frechet (xi = +0.25) distribution
g_m1 = float(special.gamma(1.0 - 0.25))
g_m2 = float(special.gamma(1.0 - 0.50))
mu_frechet_mean = 36.0 + 2.0 * (g_m1 - 1.0) / 0.25
sd_frechet = 2.0 * np.sqrt(g_m2 - g_m1**2) / 0.25
gauss_rl = stats.norm.ppf(probs, loc=mu_frechet_mean, scale=sd_frechet)
frechet_rl = gev_models[2][1].ppf(probs)

fig, (ax1, ax2) = plotting.figure(1, 2)
cols = plotting.palette(3)

for (label, mdl), col in zip(gev_models, cols):
    ax1.plot(x_grid, mdl.pdf(x_grid), color=col, lw=1.75, label=label)
    ax2.plot(periods, mdl.ppf(probs), color=col, lw=1.75, label=label)

ax2.plot(
    periods,
    gauss_rl,
    "--",
    color=plotting.COLORS["ink"],
    lw=1.35,
    label="Moment-matched Gaussian (to $\\\\xi=+0.25$)",
)

ax1.axvline(36.0 - 2.0 / (-0.22), color=cols[0], ls=":", lw=1.15, label="Upper endpoint ($45.1$ $^\\\\circ$C)")
ax1.set_xlim(31.0, 56.5)
ax1.set_xlabel("Annual peak load / temperature ($^\\\\circ$C)")
ax1.set_ylabel("Probability density ($^\\\\circ\\\\mathrm{C}^{-1}$)")
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "Analytical GEV tail densities")

ax2.set_xscale("log")
ax2.set_ylim(31.0, 64.0)
ax2.set_xlabel("Return period $T$ (years)")
ax2.set_ylabel("Return level $z_T$ ($^\\\\circ$C)")
ax2.legend(loc="upper left")
plotting.panel_label(ax2, "(b)", "Return-level curvature vs Gaussian")
plt.show()

idx_100 = int(np.argmin(np.abs(periods - 100.0)))
underprediction_100 = float(frechet_rl[idx_100] - gauss_rl[idx_100])
print(f"At T = 100 yr (xi = +0.25): GEV z_100 = {frechet_rl[idx_100]:.2f} degC vs Gaussian {gauss_rl[idx_100]:.2f} degC (gap = {underprediction_100:.2f} degC)")
assert underprediction_100 > 4.5"""
    ),
    md(
        """**How to Read Figure 9.1:**
- **Panel (a) — Exact analytical GEV densities:** All three curves share identical location $\\mu = 36.0$ $^\\circ\\mathrm{C}$ and scale $\\sigma = 2.0$ $^\\circ\\mathrm{C}$. The reverse-Weibull indigo curve with $\\xi = -0.22$ terminates strictly at its finite physical ceiling $\\mu - \\sigma / \\xi = 45.09$ $^\\circ\\mathrm{C}$ (dotted line), the Gumbel cerulean curve with $\\xi = 0$ decays exponentially, and the Fréchet crimson curve with $\\xi = +0.25$ carries a polynomial upper tail.
- **Panel (b) — Analytical return-level curves on log-period axes:** On logarithmic return-period axes, Gumbel return levels rise nearly linearly for $T \\ge 10$ years, reverse-Weibull bends concave-downward toward its horizontal ceiling, and Fréchet curves convex-upward. The dashed charcoal line fits a moment-matched Gaussian to the exact mean and variance of the $\\xi = +0.25$ Fréchet model; by $T = 100$ years, the Gaussian bell curve underpredicts the true Fréchet return level by $5.79$ $^\\circ\\mathrm{C}$, giving $47.49$ $^\\circ\\mathrm{C}$ instead of $53.28$ $^\\circ\\mathrm{C}$.

## Case Study 2: Astana Steppe Cooling-Tower Summer Maxima and Winter Cold-Snap Design

We now fit maximum-likelihood GEV models (`extremes.fit_gev(..., method='mle')`) to both the 60 annual summer maxima and the 60 negated annual winter minima in `astana_steppe_extremes`, comparing symmetric delta-method uncertainty bands against exact profile-likelihood 95 % confidence intervals."""
    ),
    code(
        """fit_summer = extremes.fit_gev(summer_max, method="mle")
fit_winter_neg = extremes.fit_gev(-winter_min, method="mle")

rl50_sum = fit_summer.return_level(50.0, ci_method="profile")
rl100_sum_prof = fit_summer.return_level(100.0, ci_method="profile")
rl100_sum_delta = fit_summer.return_level(100.0, ci_method="delta")

rl50_win_neg = fit_winter_neg.return_level(50.0, ci_method="profile")
rl100_win_neg = fit_winter_neg.return_level(100.0, ci_method="profile")

heading("Astana Steppe 60-Year GEV Design Summary (Synthetic Continental Benchmark)")
print("Summer Maxima MLE:")
print(fit_summer.summary())
print("Negated Winter Minima (-T_min) MLE:")
print(fit_winter_neg.summary())
print(
    f"100-yr Summer Peak: {rl100_sum_prof.level:.2f} degC | "
    f"Profile 95 % CI [{rl100_sum_prof.ci_low:.2f}, {rl100_sum_prof.ci_high:.2f}] vs "
    f"Delta [{rl100_sum_delta.ci_low:.2f}, {rl100_sum_delta.ci_high:.2f}]"
)
print(
    f"100-yr Winter Minimum: {-rl100_win_neg.level:.2f} degC | "
    f"Profile 95 % CI [{-rl100_win_neg.ci_high:.2f}, {-rl100_win_neg.ci_low:.2f}]"
)

# Evaluate smooth return-level curves across T in [1.2, 150] years and 6 profile-CI anchor periods
T_grid = np.geomspace(1.2, 150.0, 40)
T_prof = np.array([1.2, 2.5, 7.0, 20.0, 50.0, 150.0])

sum_lvl = np.array([fit_summer.return_level(float(t), ci_method="delta").level for t in T_grid])
sum_del_lo = np.array([fit_summer.return_level(float(t), ci_method="delta").ci_low for t in T_grid])
sum_del_hi = np.array([fit_summer.return_level(float(t), ci_method="delta").ci_high for t in T_grid])

s_prof_pts = [fit_summer.return_level(float(t), ci_method="profile") for t in T_prof]
sum_prof_lo = np.interp(np.log(T_grid), np.log(T_prof), [r.ci_low for r in s_prof_pts])
sum_prof_hi = np.interp(np.log(T_grid), np.log(T_prof), [r.ci_high for r in s_prof_pts])

win_lvl = np.array([-fit_winter_neg.return_level(float(t), ci_method="delta").level for t in T_grid])
w_prof_pts = [fit_winter_neg.return_level(float(t), ci_method="profile") for t in T_prof]
win_prof_lo = np.interp(np.log(T_grid), np.log(T_prof), [-r.ci_high for r in w_prof_pts])
win_prof_hi = np.interp(np.log(T_grid), np.log(T_prof), [-r.ci_low for r in w_prof_pts])

# Empirical Weibull plotting positions T_emp = (n + 1) / (n + 1 - i)
i_rank = np.arange(1, summer_max.size + 1, dtype=float)
T_emp = (summer_max.size + 1.0) / (summer_max.size + 1.0 - i_rank)

fig, (ax1, ax2) = plotting.figure(1, 2)

ax1.fill_between(T_grid, sum_prof_lo, sum_prof_hi, color=plotting.COLORS["peach"], alpha=0.85, label="Profile-likelihood 95 % CI")
ax1.plot(T_grid, sum_del_lo, "--", color=plotting.COLORS["muted"], lw=1.1, label="Symmetric delta 95 % CI")
ax1.plot(T_grid, sum_del_hi, "--", color=plotting.COLORS["muted"], lw=1.1)
ax1.plot(T_grid, sum_lvl, "-", color=plotting.COLORS["crimson"], lw=1.8, label="Summer GEV MLE ($\\\\hat\\\\xi = -0.10$)")
ax1.plot(T_emp, np.sort(summer_max), "o", color=plotting.COLORS["ink"], ms=3.8, alpha=0.8, label="60 annual maxima")
ax1.set_xscale("log")
ax1.set_xlabel("Return period $T$ (years)")
ax1.set_ylabel("Summer maximum temperature ($^\\\\circ$C)")
ax1.legend(loc="lower right")
plotting.panel_label(ax1, "(a)", "Cooling-tower summer design curve")

# Winter minima sorted from mildest cold to severest cold: (-winter_min) ascending
win_sorted_severe = -np.sort(-winter_min)
ax2.fill_between(T_grid, win_prof_lo, win_prof_hi, color=plotting.COLORS["ice"], alpha=0.85, label="Profile-likelihood 95 % CI")
ax2.plot(T_grid, win_lvl, "-", color=plotting.COLORS["cobalt"], lw=1.8, label="Winter GEV MLE ($\\\\hat\\\\xi = -0.03$)")
ax2.plot(T_emp, win_sorted_severe, "s", color=plotting.COLORS["ink"], ms=3.8, alpha=0.8, label="60 annual minima")
ax2.axhline(-50.0, color=plotting.COLORS["crimson"], ls=":", lw=1.2, label="Carbon-steel brittle limit ($-50$ $^\\\\circ$C)")
ax2.set_xscale("log")
ax2.set_xlabel("Return period $T$ (years)")
ax2.set_ylabel("Winter minimum temperature ($^\\\\circ$C)")
ax2.legend(loc="lower left")
plotting.panel_label(ax2, "(b)", "Winterization cold-snap design curve")
plt.show()

# Verify positive asymmetry of profile-likelihood upper tail uncertainty
upper_arm_prof = rl100_sum_prof.ci_high - rl100_sum_prof.level
lower_arm_prof = rl100_sum_prof.level - rl100_sum_prof.ci_low
assert upper_arm_prof > 2.0 * lower_arm_prof
assert -rl100_win_neg.level < -50.0"""
    ),
    md(
        """**How to Read Figure 9.2:**
- **Panel (a) — Synthetic 60-year continental summer maxima fit:** The crimson curve shows the GEV maximum-likelihood return-level trajectory with $\\hat\\mu = 36.71$ $^\\circ\\mathrm{C}$, $\\hat\\sigma = 2.01$ $^\\circ\\mathrm{C}$, and $\\hat\\xi = -0.101$ passing through the 60 empirical Weibull plotting positions (black circles). At $T = 100$ years, the point estimate is $44.10$ $^\\circ\\mathrm{C}$, yet the shaded profile-likelihood 95 % band spanning $42.56$ to $48.15$ $^\\circ\\mathrm{C}$ is strongly asymmetric: its upper arm of $+4.04$ $^\\circ\\mathrm{C}$ is more than twice its lower arm of ${-1.55}$ $^\\circ\\mathrm{C}$ because the 60-year likelihood surface still permits slightly heavier upper-tail shapes $\\xi > 0$ than the symmetric dashed delta-method interval from $41.80$ to $46.41$ $^\\circ\\mathrm{C}$ recognizes.
- **Panel (b) — Negated winter minima cold-snap design curve:** Fitting GEV to negated winter minima ${-T_{\\min}}$ yields $\\hat\\mu = 35.80$ $^\\circ\\mathrm{C}$, $\\hat\\sigma = 3.43$ $^\\circ\\mathrm{C}$, and $\\hat\\xi = -0.030$ (nearly Gumbel). Reversing sign back to Celsius shows a 50-year design minimum of ${-48.42}$ $^\\circ\\mathrm{C}$ and a 100-year design minimum of ${-50.52}$ $^\\circ\\mathrm{C}$ with asymmetric 95 % profile interval from ${-61.92}$ to ${-46.70}$ $^\\circ\\mathrm{C}$, crossing below a standard ${-50}$ $^\\circ\\mathrm{C}$ carbon-steel ductile-to-brittle transition limit (dotted crimson line) and justifying low-temperature alloy selection.

## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 9.1:</strong> A process heat-rejection unit is sized for the 50-year summer return temperature $z_{50} = 43.19$ $^\\circ\\mathrm{C}$. If the chemical complex operates for 30 independent years under stationary climate conditions, what is the probability that ambient temperature exceeds $z_{50}$ in at least one summer?</summary>

Each independent year has non-exceedance probability $1 - 1/50 = 0.98$. Over $L = 30$ years, the probability of *zero* exceedances is $0.98^{30} \\approx 0.5455$, so the probability of at least one exceedance is $1 - 0.98^{30} \\approx 0.4545$, or $45.5$ %. Designing for a 50-year return period leaves nearly a coin-flip chance of exceedance during a 30-year plant life; holding lifetime exceedance risk below $10$ % over 30 years requires a return period $T \\approx 1 / (1 - 0.90^{1/30}) \\approx 285$ years.
</details>

<details>
<summary><strong>Question 9.2:</strong> Why is the 95 % profile-likelihood interval for $z_{100}$ skewed upward on maxima (and downward on winter minima) compared with the symmetric delta-method interval $z_{100} \\pm 1.96\\mathrm{SE}(z_{100})$?</summary>

The return level $z_T(\\mu, \\sigma, \\xi)$ is a convex, exponential function of $\\xi$ via $[\\exp(\\xi w_T) - 1]/\\xi$. A small positive perturbation $+\\Delta\\xi$ expands the 100-year quantile far more rapidly than an equal negative perturbation ${-\\Delta\\xi}$ compresses it. The delta method linearizes $z_T$ at $\\hat\\xi$, erasing that exponential asymmetry, whereas profiling the GEV log-likelihood directly over fixed $z_T$ values tracks the true nonlinear likelihood ridge.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["09_extreme_value_gev"], 1))),
    md(
        """## References

1. **Coles, S.** (2001). *An Introduction to Statistical Modeling of Extreme Values* (Ch. 3: Classical Extreme Value Theory and Models). Springer. https://doi.org/10.1007/978-1-4471-3675-0
2. **Hosking, J. R. M.** (1990). L-moments: Analysis and estimation of distributions using linear combinations of order statistics. *Journal of the Royal Statistical Society: Series B (Methodological)*, **52**(1), 105–124. https://doi.org/10.1111/j.2517-6161.1990.tb01775.x"""
    ),
]

# ============================================================================
# Chapter 10: Peaks Over Threshold and Pitting-Corrosion Upscaling
# ============================================================================
CHAPTERS_09_16["10_peaks_over_threshold_gpd"] = [
    md(
        colab_badge("notebooks/10_peaks_over_threshold_gpd.ipynb")
        + "\n\n"
        + """# 10 · Peaks Over Threshold and Pitting-Corrosion Upscaling

**Prerequisites:** [Volume I Ch. 02 (Poisson & Exponential Models)](https://ktwyw.github.io/engstat/notebooks/distributions), Chapter 09 (GEV block maxima), maximum likelihood | **Estimated Study Time:** 90 minutes

During a turnaround inspection of a sour-brine handling unit, ultrasonic scanning across 24 duplex stainless-steel corrosion coupons (`duplex_pitting_coupons`, synthetic teaching dataset of 24 coupons covering $100$ $\\mathrm{cm}^2$ each, totaling $A_0 = 0.24$ $\\mathrm{m}^2$ total) detects 343 localized corrosion pits deeper than the $70$ $\\mu\\mathrm{m}$ scanner resolution, with the deepest observed pit measuring $513.9$ $\\mu\\mathrm{m}$.

Two elementary mistakes routinely derail pipeline integrity assessments from coupon data. First, reducing all 343 pits to just 24 coupon-maximum values for a block-maxima GEV fit discards over $90$ % of the measured deep-tail exceedances on coupons that suffered multiple severe pits. Second, comparing the $513.9$ $\\mu\\mathrm{m}$ maximum coupon pit directly against a $1200$ $\\mu\\mathrm{m}$ pipe-wall corrosion allowance ignores **spatial area upscaling**: the actual brine-header pipeline exposes $A = 240$ $\\mathrm{m}^2$ of wetted steel — $M = 1000$ times the scanned coupon surface area, where roughly 136 000 deep pits nucleate simultaneously and the deepest single pit across the entire header governs through-wall perforation.

### Learning Objectives

1. **Conceptual:** State the Pickands–Balkema–de Haan theorem linking exceedances $Y = X - u$ above a high threshold $u$ to the Generalized Pareto Distribution (GPD), and explain how the linear slope of the Mean Residual Life (MRL) plot diagnoses a valid asymptotic tail threshold.
2. **Algorithmic:** Implement empirical Mean Residual Life diagnostics, the Taylor-safe GPD log-likelihood across $\\xi \\to 0$, and exact Poisson–GPD spatial area upscaling across area ratio $M = A / A_0$ in plain NumPy/SciPy.
3. **Verification:** Verify from-scratch MRL, GPD MLE, and Poisson–GPD upscaling calculations against `extremes.mean_residual_life` and `extremes.fit_gpd` on `duplex_pitting_coupons`, quantifying wall-allowance exceedance risk from $1\\times$ coupon scale covering $0.24$ $\\mathrm{m}^2$ to $1000\\times$ header scale covering $240$ $\\mathrm{m}^2$."""
    ),
    setup_cell(
        [
            "from scipy import optimize, stats",
            "from engstat_adv import datasets, extremes",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### Threshold Exceedances and the Generalized Pareto Distribution

Whenever block maxima of an underlying physical measurement $X$ belong to the GEV domain of attraction with tail shape $\\xi$, the Pickands–Balkema–de Haan theorem (Pickands 1975; Coles 2001, Ch. 4) shows that for a sufficiently high threshold $u$, the conditional excesses $Y = X - u$ given $X > u$ follow the **Generalized Pareto Distribution (GPD)**.

In the conditional GPD survival probability below, the ratio $y / \\sigma_u$ measures pit excess depth above threshold $u$ in units of the threshold-dependent scale $\\sigma_u > 0$, while $\\xi$ is the *exact same* tail-shape index governing block maxima — giving exponential decay for $\\xi = 0$, heavy Pareto decay for $\\xi > 0$, and a finite upper bound $y_{\\max} = -\\sigma_u / \\xi$ for $\\xi < 0$:

$$
\\mathbb{P}(X - u > y \\mid X > u) = 1 - F_{\\mathrm{GPD}}(y; \\sigma_u, \\xi)
= \\left(1 + \\frac{\\xi y}{\\sigma_u}\\right)_+^{-1/\\xi},
\\qquad y > 0.
$$

Taking the derivative with respect to $y$ yields the log-likelihood over $n_u$ observed exceedances $y_1, \\dots, y_{n_u} > 0$:

$$
\\ell(\\sigma_u, \\xi) = -n_u \\ln \\sigma_u
{}- \\left(1 + \\frac{1}{\\xi}\\right)\\sum_{i=1}^{n_u} \\ln\\!\\left(1 + \\frac{\\xi y_i}{\\sigma_u}\\right),
\\qquad 1 + \\frac{\\xi y_i}{\\sigma_u} > 0.
$$

### Threshold Selection via Mean Residual Life Linearity and Modified Scale Stability

Choosing $u$ balances bias against variance: setting $u$ too low mixes shallow metastable pits with stable propagating pits (violating asymptotic GPD behavior), whereas setting $u$ too high leaves too few exceedances $n_u$ for stable shape estimation. If $X - u_0 \\mid X > u_0 \\sim \\mathrm{GPD}(\\sigma_{u_0}, \\xi)$ with $\\xi < 1$, threshold stability implies that for every higher cutoff $u > u_0$, excesses remain GPD with invariant shape $\\xi$ and linearly shifted scale $\\sigma_u = \\sigma_{u_0} + \\xi(u - u_0)$.

Consequently, the **Mean Residual Life** — the mean excess depth above threshold $u$ — is strictly linear in $u$ for all $u \\ge u_0$. In the expectation formula below, the numerator $\\sigma_{u_0} + \\xi(u - u_0)$ tracks the local GPD scale at threshold $u$, and the denominator $1 - \\xi$ inflates the mean excess when $\\xi > 0$:

$$
e(u) = \\mathbb{E}[X - u \\mid X > u]
= \\frac{\\sigma_u}{1 - \\xi}
= \\frac{\\sigma_{u_0} - \\xi u_0}{1 - \\xi} + \\frac{\\xi}{1 - \\xi}\\,u,
\\qquad u \\ge u_0,\\; \\xi < 1.
$$

Similarly, the **modified scale** $\\sigma^{\\ast} = \\sigma_u - \\xi u$ remains constant with respect to $u$ across all valid thresholds $u \\ge u_0$.

### Poisson–GPD Spatial Area Upscaling

Suppose ultrasonic inspection over reference coupon area $A_0$ observes pit exceedances above $u$ arriving as a spatial Poisson process with expected count $\\Lambda_0$, estimated empirically by $n_u$. Over a plant pipeline of wetted surface area $A = M A_0$ with area ratio $M = A / A_0$, the total number of pits exceeding $u$ is Poisson distributed with mean $\\Lambda = M \\Lambda_0$. For any depth $z > u$, thinned Poisson pits deeper than $z$ occur at rate $\\Lambda [1 + \\xi(z - u)/\\sigma_u]\\mathstrut_+^{-1/\\xi}$. The maximum pit depth $M_{\\max}$ over the entire pipeline is at most $z$ if and only if *zero* pits exceed $z$.

In the Poisson–GPD maximum distribution and quantile equations below, the numerator $\\Lambda = M\\Lambda_0$ inside $\\ln[\\Lambda / (-\\ln p)]$ accounts for the $M$ fold larger pipeline surface area, while ${-\\ln p}$ in the denominator selects probability quantile $p$ of the extreme-pit distribution:

$$
F_{M_{\\max}}(z) = \\mathbb{P}(M_{\\max} \\le z)
= \\exp\\!\\left\\{-M\\Lambda_0\\left[1 + \\xi\\left(\\frac{z - u}{\\sigma_u}\\right)\\right]_+^{-1/\\xi}\\right\\},
$$

$$
z_p(M) = u + \\sigma_u\\,\\frac{\\exp\\!\\bigl(\\xi \\ln[M\\Lambda_0 / (-\\ln p)]\\bigr) - 1}{\\xi},
\\qquad p \\in (0, 1).
$$

Notice that $F_{M_{\\max}}(z)$ is algebraically an exact GEV distribution over $z > u$ with effective location $\\mu_M = u + \\sigma_u[(M\\Lambda_0)^{\\xi} - 1]/\\xi$ and scale $\\sigma_M = \\sigma_u (M\\Lambda_0)^{\\xi}$, unifying Peaks Over Threshold directly with Chapter 09's block-maxima theory.

| Symbol | Meaning | Units |
|---|---|---|
| $u, n_u$ | Selected pit-depth threshold and number of pits strictly exceeding $u$ | $\\mu\\mathrm{m}$; count |
| $Y = X - u$ | Conditional pit-depth excess above threshold $u$ | $\\mu\\mathrm{m}$ |
| $\\sigma_u, \\xi$ | GPD scale at threshold $u$ and tail-shape parameter | $\\mu\\mathrm{m}$; dimensionless |
| $e(u), \\sigma^{\\ast}$ | Mean Residual Life $\\mathbb{E}[X - u \\mid X > u]$ and invariant modified scale $\\sigma_u - \\xi u$ | $\\mu\\mathrm{m}$ |
| $A_0, A, M$ | Scanned coupon area, full pipeline wetted area, and area ratio $M = A / A_0$ | $\\mathrm{m}^2$; dimensionless for $M$ |
| $\\Lambda_0, M_{\\max}$ | Expected pits $> u$ on reference area $A_0$ and deepest pit across pipeline area $M A_0$ | count; $\\mu\\mathrm{m}$ |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

To go from raw coupon pit depths to full-header perforation probability in plain Python:

1. **Evaluate empirical Mean Residual Life:** At candidate thresholds $u_j$, extract strictly positive excesses $y = x[x > u_j] - u_j$ and form sample means and $(k - 1)$ degree-of-freedom Student $t$ confidence bounds.
2. **Evaluate the GPD log-likelihood smoothly near zero shape:** Write $\\frac{1}{\\xi}\\ln(1 + \\xi z)$ via `np.log1p(xi * z) / xi` outside $\\lvert \\xi z \\rvert < 10^{-5}$ and its fourth-order alternating Taylor series $z(1 - \\tfrac{1}{2}a + \\tfrac{1}{3}a^2 - \\tfrac{1}{4}a^3)$ with $a = \\xi z$ near the exponential limit $\\xi = 0$.
3. **Maximize the exceedance log-likelihood:** Optimize $\\ell(\\sigma_u, \\xi)$ over $\\ln\\sigma_u \\in \\mathbb{R}$ and constrained $\\xi > -0.95$, ensuring $1 + \\xi y_i / \\sigma_u > 0$ for every excess.
4. **Upscale across pipeline surface area:** Multiply $\\Lambda = M n_u$ for area factor $M$ to obtain extreme-pit quantiles $z_p(M)$ and wall-allowance exceedance probability $1 - \\exp(-\\Lambda_{\\mathrm{wall}}) = {-\\mathrm{expm1}(-\\Lambda_{\\mathrm{wall}})}$.

> **Common Pitfalls and Watch-Outs:**
> - **Including zero excesses at the boundary:** Threshold exceedances must satisfy $x > u$ strictly so that $y = x - u > 0$. Including tied boundary points $y = 0$ biases $\\hat\\sigma_u$ downward and corrupts boundary derivatives when $\\xi < 0$.
> - **Underflow in small perforation probabilities:** When wall thickness $w$ is thick relative to coupon pits, $\\Lambda_{\\mathrm{wall}} = M\\Lambda_0 [1 + \\xi(w - u)/\\sigma_u]^{-1/\\xi}$ can be $10^{-7}$. Computing `1.0 - np.exp(-rate)` loses precision; always compute `-np.expm1(-rate)`.
> - **Confusing conditional exceedance quantiles with spatial maximum quantiles:** `gpd.ppf(0.95)` gives the 95th percentile of *individual* pits above $u$, whereas `gpd.upscale_area(M)` gives quantiles of the *worst single pit* among $\\approx M n_u$ pits across the entire pipe."""
    ),
    code(
        """# Load synthetic duplex stainless-steel pitting coupon scan [SYNTHETIC TEACHING DATASET]
pitting = datasets.load("duplex_pitting_coupons")
depths = pitting["depth_um"]
u_sel = 110.0
y_exc = depths[depths > u_sel] - u_sel


def log1p_over_xi(z: np.ndarray, xi: float) -> np.ndarray:
    \"\"\"Evaluate log(1 + xi * z) / xi smoothly across xi -> 0.\"\"\"
    a = xi * z
    out = np.empty_like(z, dtype=float)
    small = np.abs(a) < 1e-5
    out[small] = z[small] * (1.0 - a[small] * (0.5 - a[small] * (1.0 / 3.0 - 0.25 * a[small])))
    if np.any(~small):
        out[~small] = np.log1p(a[~small]) / xi
    return out


def gpd_neg_loglik(params: np.ndarray) -> float:
    sigma = float(np.exp(np.clip(params[0], -20.0, 20.0)))
    xi = float(params[1])
    if not (-0.95 < xi < 1.5) or (xi != 0.0 and np.any(1.0 + xi * (y_exc / sigma) <= 1e-11)):
        return 1e30
    lt = log1p_over_xi(y_exc / sigma, xi)
    return float(y_exc.size * np.log(sigma) + (1.0 + xi) * np.sum(lt))


# Step 1: Plain-NumPy Mean Residual Life at u = 110 um
mrl_110_manual = float(np.mean(y_exc))
mrl_pkg = extremes.mean_residual_life(depths, thresholds=[u_sel])

# Step 2-3: Plain-SciPy GPD MLE vs extremes.fit_gpd
opt_gpd = optimize.minimize(
    gpd_neg_loglik,
    x0=np.array([np.log(np.mean(y_exc)), 0.05]),
    method="Nelder-Mead",
    options={"xatol": 1e-12, "fatol": 1e-13, "maxiter": 1500},
)
sigma_manual = float(np.exp(opt_gpd.x[0]))
xi_manual = float(opt_gpd.x[1])
gpd_fit = extremes.fit_gpd(depths, threshold=u_sel)

# Step 4: Plain-NumPy 1000x area upscaling (0.24 m^2 -> 240 m^2) vs wall allowance w = 1200 um
M_ratio, wall_um = 1000.0, 1200.0
lam_tot = M_ratio * y_exc.size
w_med = np.log(lam_tot / (-np.log(0.50)))
med_max_manual = float(u_sel + sigma_manual * (np.expm1(xi_manual * w_med) / xi_manual))
lt_wall = float(log1p_over_xi(np.array([(wall_um - u_sel) / sigma_manual]), xi_manual)[0])
p_wall_manual = float(-np.expm1(-lam_tot * np.exp(-lt_wall)))
up_1000 = gpd_fit.upscale_area(M_ratio, wall_thickness=wall_um)

heading("Plain-NumPy GPD & 1000x Upscaling vs engstat_adv.extremes")
print(f"Manual   (sigma_u, xi) = ({sigma_manual:.5f} um, {xi_manual:.6f}) | M=1000 median max = {med_max_manual:.2f} um, P(>1200) = {p_wall_manual:.5f}")
print(f"Package  (sigma_u, xi) = ({gpd_fit.scale:.5f} um, {gpd_fit.shape_xi:.6f}) | M=1000 median max = {up_1000.median_max_depth:.2f} um, P(>1200) = {up_1000.exceed_prob_wall:.5f}")

assert np.isclose(mrl_110_manual, mrl_pkg.mean_excess[0], rtol=1e-12)
assert np.isclose(sigma_manual, gpd_fit.scale, rtol=1e-6)
assert np.isclose(xi_manual, gpd_fit.shape_xi, rtol=1e-5)
assert np.isclose(med_max_manual, up_1000.median_max_depth, rtol=1e-6)
assert np.isclose(p_wall_manual, up_1000.exceed_prob_wall, rtol=1e-6)"""
    ),
    md(
        """## Case Study 1: Threshold Diagnostics and Exceedance Tail Verification on Duplex Coupons

We evaluate `extremes.mean_residual_life` across candidate cutoffs $u \\in [70, 190]$ $\\mu\\mathrm{m}$ on all 343 scanned pits from `duplex_pitting_coupons` to verify threshold linearity above $u = 110$ $\\mu\\mathrm{m}$, and check the conditional GPD exceedance survival curve $1 - F_{\\mathrm{GPD}}(x - u)$ against the empirical complementary CDF of the $n_u = 136$ deep pits."""
    ),
    code(
        """u_grid = np.linspace(70.0, 190.0, 25)
mrl_res = extremes.mean_residual_life(depths, thresholds=u_grid)

# Theoretical MRL line implied by the GPD fit at u_0 = 110 um for u >= 110 um
u_line = np.linspace(110.0, 190.0, 50)
mrl_theory = (gpd_fit.scale + gpd_fit.shape_xi * (u_line - u_sel)) / (1.0 - gpd_fit.shape_xi)

# Empirical vs fitted conditional exceedance survival P(X > x | X > 110 um)
x_exc_sorted = np.sort(depths[depths > u_sel])
surv_emp = 1.0 - (np.arange(1, x_exc_sorted.size + 1) - 0.5) / x_exc_sorted.size
x_tail_grid = np.linspace(u_sel, 560.0, 250)
surv_gpd = 1.0 - gpd_fit.cdf(x_tail_grid)

fig, (ax1, ax2) = plotting.figure(1, 2)

ax1.fill_between(mrl_res.thresholds, mrl_res.ci_low, mrl_res.ci_high, color=plotting.COLORS["ice"], alpha=0.85, label="95 % Student $t$ band")
ax1.plot(mrl_res.thresholds, mrl_res.mean_excess, "o-", color=plotting.COLORS["cobalt"], ms=3.8, lw=1.5, label="Empirical MRL $e(u)$")
ax1.plot(u_line, mrl_theory, "--", color=plotting.COLORS["crimson"], lw=1.6, label="GPD slope $\\\\hat\\\\xi/(1-\\\\hat\\\\xi)$")
ax1.axvline(u_sel, color=plotting.COLORS["ink"], ls=":", lw=1.2, label="Chosen $u = 110$ $\\\\mu$m ($n_u=136$)")
ax1.set_ylim(37.5, 96.0)
ax1.set_xlabel("Candidate threshold $u$ ($\\\\mu$m)")
ax1.set_ylabel("Mean excess depth $e(u)$ ($\\\\mu$m)")
ax1.legend(loc="upper left")
plotting.panel_label(ax1, "(a)", "Mean Residual Life diagnostic")

ax2.semilogy(x_exc_sorted, surv_emp, "o", color=plotting.COLORS["ink"], ms=3.6, alpha=0.78, label="136 coupon pits $> 110$ $\\\\mu$m")
ax2.semilogy(x_tail_grid, surv_gpd, "-", color=plotting.COLORS["crimson"], lw=1.8, label="Fitted GPD ($\\\\hat\\\\sigma_u=54.1$, $\\\\hat\\\\xi=+0.074$)")
ax2.set_xlabel("Pit depth $x$ ($\\\\mu$m)")
ax2.set_ylabel("Conditional survival $\\\\mathbb{P}(X > x \\\\mid X > 110)$ (-)")
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "Conditional GPD tail survival fit")
plt.show()"""
    ),
    md(
        """**How to Read Figure 10.1:**
- **Panel (a) — Synthetic pitting-coupon MRL threshold diagnostic:** Below $u = 105$ $\\mu\\mathrm{m}$, the empirical Mean Residual Life curve (cobalt circles) bends steeply upward as shallow metastable pits drop out of the sample. Above $u = 110$ $\\mu\\mathrm{m}$ (vertical dotted line, retaining $n_u = 136$ of the $343$ total pits), $e(u)$ tracks a gently rising straight line consistent with the theoretical GPD slope $\\hat\\xi / (1 - \\hat\\xi) = +0.080$ (dashed crimson line) well inside the shaded 95 % Student $t$ band, while thresholds above $165$ $\\mu\\mathrm{m}$ suffer rapid confidence-band widening as $n_u$ drops below $45$.
- **Panel (b) — Conditional exceedance tail survival on semi-log axes:** Plotting $\\mathbb{P}(X > x \\mid X > 110)$ on logarithmic vertical axes reveals mild positive heavy-tail curvature with $\\hat\\xi = +0.0744$ and $\\hat\\sigma_u = 54.05$ $\\mu\\mathrm{m}$, tracking the empirical plotting positions all the way to the deepest $513.9$ $\\mu\\mathrm{m}$ coupon pit.

## Case Study 2: Spatial Upscaling from $0.24$ $\\mathrm{m}^2$ Coupons to a $240$ $\\mathrm{m}^2$ Sour-Brine Header

Now we answer the plant integrity question: if 24 coupons covering $0.24$ $\\mathrm{m}^2$ had a deepest pit of $513.9$ $\\mu\\mathrm{m}$, is a $1200$ $\\mu\\mathrm{m}$ (or 1.2 mm) corrosion allowance adequate across a $2.4$ $\\mathrm{m}^2$ spool at $10\\times$ scale, a $24$ $\\mathrm{m}^2$ branch line at $100\\times$ scale, and the full $240$ $\\mathrm{m}^2$ brine header at $1000\\times$ scale?"""
    ),
    code(
        """wall_allowance = 1200.0
z_grid = np.linspace(250.0, 2000.0, 450)
area_scales = [
    (1.0, "Coupons $1\\\\times$ ($0.24$ $\\\\mathrm{m}^2$)"),
    (10.0, "Spool $10\\\\times$ ($2.4$ $\\\\mathrm{m}^2$)"),
    (100.0, "Branch $100\\\\times$ ($24$ $\\\\mathrm{m}^2$)"),
    (1000.0, "Header $1000\\\\times$ ($240$ $\\\\mathrm{m}^2$)"),
]

heading("Spatial Pit-Depth Upscaling Summary (Wall Allowance = 1200 um)")
for M_val, lbl in area_scales:
    res_m = gpd_fit.upscale_area(M_val, wall_thickness=wall_allowance)
    print(
        f"M = {M_val:6.0f}x | E[pits > 110] = {res_m.expected_pits:8.0f} | "
        f"Median max = {res_m.median_max_depth:6.1f} um | Q95 max = {res_m.q95_max_depth:6.1f} um | "
        f"P(M_max > 1200 um) = {100.0 * res_m.exceed_prob_wall:6.2f} %"
    )

fig, (ax1, ax2) = plotting.figure(1, 2)
cols4 = plotting.palette(4)

for (M_val, lbl), col in zip(area_scales, cols4):
    lam_m = M_val * gpd_fit.n_exceed
    # Exact Poisson-GPD extreme-pit PDF d/dz exp(-Lambda * (1 + xi*(z-u)/sigma)^{-1/xi})
    zz = (z_grid - gpd_fit.threshold) / gpd_fit.scale
    lt = log1p_over_xi(zz, gpd_fit.shape_xi)
    rate_z = lam_m * np.exp(-lt)
    cdf_max = np.exp(-rate_z)
    pdf_max = cdf_max * rate_z / (gpd_fit.scale * (1.0 + gpd_fit.shape_xi * zz))
    ax1.plot(z_grid, pdf_max * 1e3, color=col, lw=1.7, label=lbl)

ax1.axvline(wall_allowance, color=plotting.COLORS["crimson"], ls="--", lw=1.3, label="Allowance ($1200$ $\\\\mu$m)")
ax1.set_ylim(0.0, 5.4)
ax1.set_xlabel("Maximum pit depth $M_{\\\\max}$ ($\\\\mu$m)")
ax1.set_ylabel("Density ($10^{-3}$ $\\\\mu\\\\mathrm{m}^{-1}$)")
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "Upscaled deepest-pit distributions")

M_sweep = np.logspace(0.0, 3.3, 90)
med_curve = np.empty_like(M_sweep)
q95_curve = np.empty_like(M_sweep)
for i, mv in enumerate(M_sweep):
    up_i = gpd_fit.upscale_area(float(mv), wall_thickness=wall_allowance)
    med_curve[i] = up_i.median_max_depth
    q95_curve[i] = up_i.q95_max_depth

ax2.plot(0.24 * M_sweep, med_curve, "-", color=plotting.COLORS["cobalt"], lw=1.75, label="Median $M_{\\\\max}$ ($50$ %)")
ax2.plot(0.24 * M_sweep, q95_curve, "-", color=plotting.COLORS["crimson"], lw=1.75, label="95th percentile $M_{\\\\max}$")
ax2.axhline(wall_allowance, color=plotting.COLORS["ink"], ls="--", lw=1.2, label="Allowance ($1200$ $\\\\mu$m)")
ax2.axvline(240.0, color=plotting.COLORS["muted"], ls=":", lw=1.15, label="Header area ($240$ $\\\\mathrm{m}^2$)")
ax2.set_xscale("log")
ax2.set_xlabel("Wetted pipeline surface area $A$ ($\\\\mathrm{m}^2$)")
ax2.set_ylabel("Projected maximum pit depth ($\\\\mu$m)")
ax2.legend(loc="upper left")
plotting.panel_label(ax2, "(b)", "Deepest pit vs wetted area")
plt.show()

assert gpd_fit.upscale_area(1.0, wall_thickness=wall_allowance).exceed_prob_wall < 0.002
assert gpd_fit.upscale_area(1000.0, wall_thickness=wall_allowance).exceed_prob_wall > 0.40"""
    ),
    md(
        """**How to Read Figure 10.2:**
- **Panel (a) — Analytical Poisson–GPD extreme-pit density shifts across spatial scale:** Each 10-fold increase in exposed surface area shifts the entire distribution of the deepest pit $M_{\\max}$ rightward and slightly widens its upper tail because $\\hat\\xi = +0.0744 > 0$. At $1\\times$ coupon area covering $0.24$ $\\mathrm{m}^2$ (indigo), the median deepest pit is $459.5$ $\\mu\\mathrm{m}$ — matching the observed $513.9$ $\\mu\\mathrm{m}$ maximum — and the chance of breaching the $1200$ $\\mu\\mathrm{m}$ allowance (dashed crimson line) is just $0.06$ %. By $1000\\times$ header area covering $240$ $\\mathrm{m}^2$ (carmine), nearly half of the probability mass sits to the right of $1200$ $\\mu\\mathrm{m}$, representing a $45.54$ % exceedance risk.
- **Panel (b) — Extreme-pit quantiles versus wetted pipeline area on log-area axes:** Because $\\hat\\xi > 0$, both the median deepest pit (cobalt) and 95th-percentile deepest pit (crimson) curve upward faster than logarithmic Gumbel growth as wetted area spans $0.24$ to $480$ $\\mathrm{m}^2$. The 95th-percentile curve crosses the $1200$ $\\mu\\mathrm{m}$ corrosion allowance just below $24$ $\\mathrm{m}^2$ (at $100\\times$ area, where $Q_{95} = 1223.0$ $\\mu\\mathrm{m}$ holds) and reaches $1566.7$ $\\mu\\mathrm{m}$ at the $240$ $\\mathrm{m}^2$ header (vertical dotted line), proving that coupon maxima must never be compared unscaled against plant wall allowances.

## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 10.1:</strong> Electrochemical passivation sometimes causes pits to stifle once diffusion paths lengthen, producing $\\xi < 0$, whereas autocatalytic chloride acidification inside occluded pits can produce $\\xi \\ge 0$. How does the area-upscaling curve in Figure 10.2(b) behave as $M \\to \\infty$ in each regime?</summary>

When $\\xi < 0$, pit depth has a hard physical ceiling $z_{\\max} = u - \\sigma_u / \\xi$, so $z_p(M)$ bends concave-downward and approaches $z_{\\max}$ asymptotically regardless of how large the pipeline is. When $\\xi = 0$ (exponential tail), $z_p(M) = u + \\sigma_u \\ln[M\\Lambda_0 / (-\\ln p)]$ grows strictly linearly with $\\ln M$, adding $\\sigma_u \\ln 10 \\approx 2.303\\sigma_u$ per decade of pipe area. When $\\xi > 0$, $z_p(M)$ grows algebraically as $M^{\\xi}$, curving convex-upward on semi-log area axes and making large-area headers substantially more vulnerable to perforation.
</details>

<details>
<summary><strong>Question 10.2:</strong> If $u_0 = 110$ $\\mu\\mathrm{m}$ yields $\\hat\\sigma_{110} = 54.05$ $\\mu\\mathrm{m}$ and $\\hat\\xi = +0.0744$, what GPD scale $\\sigma_{150}$ should we expect if we raise the cutoff to $u = 150$ $\\mu\\mathrm{m}$, and why do analysts plot $\\hat\\sigma^{\\ast} = \\hat\\sigma_u - \\hat\\xi u$ instead of $\\hat\\sigma_u$?</summary>

By GPD threshold stability, $\\sigma_u = \\sigma_{u_0} + \\xi(u - u_0) \\approx 54.05 + 0.0744 \\times (150 - 110) = 57.03$ $\\mu\\mathrm{m}$. Because $\\sigma_u$ drifts linearly with $u$ whenever $\\xi \\ne 0$, inspecting $\\hat\\sigma_u$ directly makes it hard to spot where asymptotic stability begins; subtracting $\\hat\\xi u$ produces $\\hat\\sigma^{\\ast} = \\hat\\sigma_u - \\hat\\xi u \\approx 45.87$ $\\mu\\mathrm{m}$, which stays flat across all valid thresholds $u \\ge u_0$.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["10_peaks_over_threshold_gpd"], 1))),
    md(
        """## References

1. **Coles, S.** (2001). *An Introduction to Statistical Modeling of Extreme Values* (Ch. 4: Threshold Models). Springer. https://doi.org/10.1007/978-1-4471-3675-0
2. **Pickands, J.** (1975). Statistical inference using extreme order statistics. *The Annals of Statistics*, **3**(1), 119–131. https://doi.org/10.1214/aos/1176343003"""
    ),
]

# ============================================================================
# Chapter 11: Structural Limit States: FORM, SORM, and Importance Sampling
# ============================================================================
CHAPTERS_09_16["11_structural_reliability_form"] = [
    md(
        colab_badge("notebooks/11_structural_reliability_form.ipynb")
        + "\n\n"
        + """# 11 · Structural Limit States: FORM, SORM, and Importance Sampling

**Prerequisites:** [Volume I Ch. 02 (Lognormal & Weibull Distributions)](https://ktwyw.github.io/engstat/notebooks/distributions), [Volume I Ch. 14 (GUM Uncertainty Propagation & Monte Carlo)](https://ktwyw.github.io/engstat/notebooks/measurement-uncertainty), Cholesky factorization, nonlinear optimization | **Estimated Study Time:** 95 minutes

Standard ISO/GUM first-order propagation of error linearizes a performance equation around the nominal mean $\\boldsymbol{\\mu}\\mathstrut_X$ and reports a central $\\pm 2\\sigma$ uncertainty bar. For a high-pressure chemical separator or composite hydrogen storage vessel, knowing that nominal hoop stress sits $3.5$ standard deviations below nominal yield strength does *not* tell us whether burst probability $P_f = \\mathbb{P}[g(\\mathbf{X}) \\le 0]$ is $2.3 \\times 10^{-4}$ under a Gaussian assumption or $5 \\times 10^{-3}$ — an unsafe twenty-fold jump.

Three physical realities invalidate nominal-mean Gaussian error propagation in structural and process reliability. First, failure occurs far out in the simultaneous *lower tail* of lognormal or Weibull material strength and *upper tail* of Gumbel surge pressure, where skew densities depart drastically from a bell curve matched at the mean. Second, the naive mean-value safety ratio $\\mu_g / \\sigma_g$ is **not invariant** to algebraically equivalent restatements of the same failure boundary (for example, $R - S = 0$ versus $R / S - 1 = 0$ or $\\ln R - \\ln S = 0$ forms). Third, estimating $P_f \\sim 10^{-4}\\text{–}10^{-6}$ by crude Monte Carlo requires millions of finite-element or thermodynamic evaluations just to observe a handful of failures.

### Learning Objectives

1. **Conceptual:** Define the isoprobabilistic Nataf mapping from physical random variables $\\mathbf{X}$ to standard normal coordinates $\\mathbf{U} \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{I})$, and explain why the Hasofer–Lind reliability index $\\beta_{\\mathrm{HL}} = \\lVert \\mathbf{u}^{\\ast} \\rVert$ is invariant to algebraic reformulations of $g(\\mathbf{X}) = 0$.
2. **Algorithmic:** Implement tail-safe normal-to-physical mappings and the Hasofer–Lind–Rackwitz–Fiessler (HL-RF) fixed-point iteration in plain NumPy to locate the Most Probable Failure Point $\\mathbf{u}^{\\ast}$, directional sensitivity cosines $\\boldsymbol{\\alpha}$, and importance factors $\\alpha_j^2$.
3. **Verification:** Cross-check plain-NumPy HL-RF against `structural.form`, audit boundary curvature via Breitung's Second-Order Reliability Method (`structural.sorm`), and verify exact unbiased tail probabilities with $> 100\\times$ variance reduction using design-point Importance Sampling (`structural.importance_sampling`)."""
    ),
    setup_cell(
        [
            "from scipy import stats",
            "from engstat_adv import structural",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### Limit-State Functions and Isoprobabilistic Transformation

Let $\\mathbf{X} = (X_1, \\dots, X_d)^{\\mathsf{T}}$ collect uncertain physical resistances and loads (alloy yield strength, peak surge pressure, wall thickness, flaw size), and let $g(\\mathbf{X})$ be the **limit-state function** defined so that $g(\\mathbf{X}) > 0$ denotes safe operation, $g(\\mathbf{X}) = 0$ is the limit-state boundary, and $g(\\mathbf{X}) \\le 0$ denotes structural or process failure:

$$
P_f = \\mathbb{P}\\bigl[g(\\mathbf{X}) \\le 0\\bigr]
= \\int_{g(\\mathbf{x}) \\le 0} f_{\\mathbf{X}}(\\mathbf{x})\\,\\mathrm{d}\\mathbf{x}.
$$

To eliminate marginal skewness and enforce invariance to how $g(\\mathbf{x}) = 0$ is written, Rackwitz & Fiessler (1978) and Liu & Der Kiureghian (1986) map independent standard normal coordinates $\\mathbf{U} \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{I}\\mathstrut_d)$ first to correlated Gaussian variables $\\mathbf{Z} = \\mathbf{L}\\mathbf{U}$ (where $\\mathbf{L}\\mathbf{L}^{\\mathsf{T}} = \\mathbf{R}\\mathstrut_0$ is the Nataf-adjusted correlation matrix) and then component-wise via the probability integral transform $X_j = F_j^{-1}(\\Phi(Z_j))$. This maps the physical limit state $g(\\mathbf{x}) = 0$ onto a smooth surface $G(\\mathbf{u}) = g(\\mathbf{T}(\\mathbf{u})) = 0$ in rotationally symmetric standard normal space, where joint probability density $\\phi_d(\\mathbf{u}) = (2\\pi)^{-d/2}\\exp(-\\tfrac{1}{2}\\lVert \\mathbf{u} \\rVert^2)$ decays exponentially with squared Euclidean distance from the origin.

### First-Order Reliability Method (FORM) and the HL-RF Iteration

Because $\\phi_d(\\mathbf{u})$ peaks at $\\mathbf{u} = \\mathbf{0}$ and drops rapidly with $\\lVert \\mathbf{u} \\rVert$, failure probability is dominated by the point on the failure surface $G(\\mathbf{u}) = 0$ closest to the origin — the **Most Probable Failure Point** (or **design point**) $\\mathbf{u}^{\\ast} = \\arg\\min\\{\\lVert \\mathbf{u} \\rVert : G(\\mathbf{u}) \\le 0\\}$. Hasofer & Lind (1974) defined the signed reliability index $\\beta_{\\mathrm{HL}} = \\mathrm{sign}(G(\\mathbf{0}))\\lVert \\mathbf{u}^{\\ast} \\rVert$. Approximating $G(\\mathbf{u}) \\le 0$ by its tangent hyperplane at $\\mathbf{u}^{\\ast}$ yields the **FORM** failure probability $P_{f,\\mathrm{FORM}} = \\Phi(-\\beta_{\\mathrm{HL}})$.

At each step $k$, the **HL-RF iteration** linearizes $G(\\mathbf{u}) \\approx G(\\mathbf{u}\\mathstrut_k) + \\nabla G(\\mathbf{u}\\mathstrut_k)^{\\mathsf{T}}(\\mathbf{u} - \\mathbf{u}\\mathstrut_k) = 0$ and projects the origin orthogonally onto that tangent hyperplane. In the HL-RF update formula below, the numerator $\\nabla G(\\mathbf{u}\\mathstrut_k)^{\\mathsf{T}}\\mathbf{u}\\mathstrut_k - G(\\mathbf{u}\\mathstrut_k)$ measures the signed normal offset of the linearized failure plane from the origin, and the denominator $\\lVert \\nabla G(\\mathbf{u}\\mathstrut_k) \\rVert^2$ normalizes the gradient into an exact projection vector:

$$
\\begin{aligned}
\\mathbf{u}_{k+1} &= \\frac{\\nabla G(\\mathbf{u}_k)^{\\mathsf{T}}\\mathbf{u}_k - G(\\mathbf{u}_k)}
{\\lVert \\nabla G(\\mathbf{u}_k) \\rVert^2}\\,\\nabla G(\\mathbf{u}_k), \\\\
\\boldsymbol{\\alpha} &= \\frac{\\mathbf{u}^{\\ast}}{\\beta_{\\mathrm{HL}}}
= -\\frac{\\nabla G(\\mathbf{u}^{\\ast})}{\\lVert \\nabla G(\\mathbf{u}^{\\ast}) \\rVert}.
\\end{aligned}
$$

The unit vector $\\boldsymbol{\\alpha}$ contains the **directional sensitivity cosines**, and its squared entries $\\alpha_j^2$ satisfying $\\sum_{j=1}^d \\alpha_j^2 = 1$ quantify the fraction of total tail variance contributed by variable $j$ at the failure boundary.

### Breitung SORM Curvature Correction and Design-Point Importance Sampling

When $G(\\mathbf{u}) = 0$ curves substantially around $\\mathbf{u}^{\\ast}$, a flat tangent hyperplane either overstates or understates the failure domain. Rotating coordinates so $\\boldsymbol{\\alpha}$ aligns with axis $d$ and extracting the $d - 1$ principal curvatures $\\kappa_1, \\dots, \\kappa_{d-1}$ of the failure surface at $\\mathbf{u}^{\\ast}$ (signed positive when the failure domain bends *away* from the origin) yields Breitung's (1984) asymptotic **Second-Order Reliability Method (SORM)** correction:

$$
P_{f,\\mathrm{SORM}} \\approx \\Phi(-\\beta_{\\mathrm{HL}})\\prod_{j=1}^{d-1}(1 + \\beta_{\\mathrm{HL}}\\kappa_j)^{-1/2}.
$$

Finally, centering a unit-covariance Gaussian proposal $h(\\mathbf{u}) = \\phi_d(\\mathbf{u} - \\mathbf{u}^{\\ast})$ directly on the design point puts roughly $50$ % of Monte Carlo draws inside the failure region regardless of whether $P_f$ is $10^{-2}$ or $10^{-9}$. In the **Importance Sampling** estimator below, the indicator $\\mathbb{I}[G(\\mathbf{U}\\mathstrut_i) \\le 0]$ selects failed draws from $\\mathcal{N}(\\mathbf{u}^{\\ast}, \\mathbf{I}\\mathstrut_d)$, while the exponential Radon–Nikodym weight $\\phi_d(\\mathbf{U}\\mathstrut_i) / h(\\mathbf{U}\\mathstrut_i)$ corrects exactly for shifting the sampling center from $\\mathbf{0}$ to $\\mathbf{u}^{\\ast}$:

$$
\\begin{aligned}
\\hat P_{f,\\mathrm{IS}} &= \\frac{1}{N}\\sum_{i=1}^{N} \\mathbb{I}\\!\\bigl[G(\\mathbf{U}_i) \\le 0\\bigr]
\\exp\\!\\bigl(-\\mathbf{u}^{\\ast\\mathsf{T}}\\mathbf{U}_i
{}+ \\tfrac{1}{2}\\lVert \\mathbf{u}^{\\ast} \\rVert^2\\bigr), \\\\
\\mathbf{U}_i &\\sim \\mathcal{N}(\\mathbf{u}^{\\ast}, \\mathbf{I}_d).
\\end{aligned}
$$

| Symbol | Meaning | Units |
|---|---|---|
| $\\mathbf{X}, g(\\mathbf{X})$ | Vector of physical random variables and physical limit-state margin where $g \\le 0$ fails | physical units |
| $\\mathbf{U}, G(\\mathbf{U})$ | Independent standard normal vector $\\mathcal{N}(\\mathbf{0}, \\mathbf{I})$ and mapped limit state | dimensionless; unit of $g$ |
| $\\mathbf{u}^{\\ast}, \\mathbf{x}^{\\ast}$ | Most Probable Failure Point (design point) in $\\mathbf{u}$ space and physical $\\mathbf{x}$ space | dimensionless; physical |
| $\\beta_{\\mathrm{HL}}$ | Hasofer–Lind reliability index $\\mathrm{sign}(G(\\mathbf{0}))\\lVert \\mathbf{u}^{\\ast} \\rVert$ | dimensionless |
| $\\boldsymbol{\\alpha}, \\alpha_j^2$ | Outward failure unit normal cosines and importance factors summing to $\\sum \\alpha_j^2 = 1$ | dimensionless |
| $\\kappa_j$ | Principal curvatures of $G(\\mathbf{u}) = 0$ orthogonal to $\\boldsymbol{\\alpha}$ at $\\mathbf{u}^{\\ast}$ | dimensionless |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

To implement HL-RF FORM in plain NumPy on independent non-normal physical variables such as lognormal resistance $R$ and Gumbel surge load $S$:

1. **Write tail-safe standard-normal maps:** For lognormal $(m, s)$, convert moments to log-scale $\\zeta = \\sqrt{\\ln(1 + (s/m)^2)}$ and $\\lambda = \\ln m - \\tfrac{1}{2}\\zeta^2$ so $x = \\exp(\\lambda + \\zeta u)$ never calls `norm.cdf` near $1.0$. For Gumbel maxima $(m, s)$ with $\\theta = s\\sqrt{6}/\\pi$ and $\\mu_G = m - \\gamma_E\\theta$, evaluate ${-\\ln \\Phi(u)}$ via `-stats.norm.logcdf(u)` for $u \\le 0$ and `-np.log1p(-np.exp(stats.norm.logcdf(-u)))` for $u > 0$ so $x = \\mu_G - \\theta\\ln(-\\ln\\Phi(u))$ stays exact even at $u = +15$.
2. **Evaluate central-difference gradients:** Perturb each coordinate in $\\mathbf{u}$ space to compute $\\nabla G(\\mathbf{u}\\mathstrut_k)$.
3. **Iterate the HL-RF projection:** Update $\\mathbf{u}\\mathstrut_{k+1} = [(\\nabla G^{\\mathsf{T}}\\mathbf{u}\\mathstrut_k - G(\\mathbf{u}\\mathstrut_k)) / \\lVert \\nabla G \\rVert^2]\\nabla G$ until $\\lvert G(\\mathbf{u}\\mathstrut_k) \\rvert / \\lVert \\nabla G \\rVert$ and $\\lVert \\mathbf{u}\\mathstrut_{k+1} - \\mathbf{u}\\mathstrut_k \\rVert$ drop below $10^{-9}$.

> **Common Pitfalls and Watch-Outs:**
> - **Float64 `Phi(u) == 1.0` saturation in upper Gumbel/Weibull tails:** For $u > 8.3$, `scipy.stats.norm.cdf(u)` rounds to `1.0` in 64-bit floating point, causing `gumbel_r.ppf(norm.cdf(u))` to return `+inf` and aborting finite-difference gradients. Always map through `stats.norm.logcdf(-u)` as shown below.
> - **Oscillation on strongly curved limit states:** Undamped HL-RF can cycle on highly nonlinear limit states; `structural.form` wraps the HL-RF direction in Zhang & Der Kiureghian's (1995) merit-function Armijo line search $\\tfrac{1}{2}\\lVert \\mathbf{u} \\rVert^2 + c\\lvert G(\\mathbf{u}) \\rvert$.
> - **Nataf correlation distortion:** Specifying Pearson correlation $\\rho_X$ between non-normal variables is *not* identical to setting Gaussian correlation $\\rho_0 = \\rho_X$; `structural.form(..., corr=R)` solves the 2D Gauss–Hermite Nataf integral automatically for $\\rho_0$."""
    ),
    code(
        """# 2D curved biaxial/strain-hardening limit state: Lognormal alloy resistance R vs Gumbel surge stress S
m_R = structural.MarginalDist.lognormal(mean=260.0, std=28.0, name="R_MPa")
m_S = structural.MarginalDist.gumbel_max(mean=120.0, std=22.0, name="S_MPa")
g_2d = lambda x: x[0] - x[1] + 0.0055 * ((x[0] - 235.0) ** 2) - 10.0

zeta_R = np.sqrt(np.log1p((28.0 / 260.0) ** 2))
lam_R = np.log(260.0) - 0.5 * (zeta_R**2)
scale_S = 22.0 * np.sqrt(6.0) / np.pi
loc_S = 120.0 - float(np.euler_gamma) * scale_S


def u_to_x_2d(u: np.ndarray) -> np.ndarray:
    r_val = np.exp(lam_R + zeta_R * u[0])
    lc_neg = float(stats.norm.logcdf(-u[1]))
    neg_ln_phi = (
        float(-stats.norm.logcdf(u[1]))
        if u[1] <= 0.0
        else (np.exp(lc_neg) if lc_neg < -36.0 else float(-np.log1p(-np.exp(lc_neg))))
    )
    s_val = loc_S - scale_S * np.log(neg_ln_phi)
    return np.array([r_val, s_val], dtype=float)


G_2d = lambda u: float(g_2d(u_to_x_2d(u)))

# Plain-NumPy HL-RF fixed-point loop in 2D standard normal space
u_k = np.zeros(2, dtype=float)
h_fd = 1e-5
for _ in range(40):
    Gk = G_2d(u_k)
    grad = np.array(
        [
            (G_2d(u_k + np.array([h_fd, 0.0])) - G_2d(u_k - np.array([h_fd, 0.0]))) / (2.0 * h_fd),
            (G_2d(u_k + np.array([0.0, h_fd])) - G_2d(u_k - np.array([0.0, h_fd]))) / (2.0 * h_fd),
        ]
    )
    gn2 = float(np.dot(grad, grad))
    u_next = ((float(np.dot(grad, u_k)) - Gk) / gn2) * grad
    if np.linalg.norm(u_next - u_k) < 1e-10 and abs(Gk) / np.sqrt(gn2) < 1e-10:
        u_k = u_next
        break
    u_k = u_next

beta_manual = float(np.linalg.norm(u_k))
alpha_manual = u_k / beta_manual
pf_manual = float(stats.norm.cdf(-beta_manual))

form_2d = structural.form(g_2d, [m_R, m_S])
sorm_2d = structural.sorm(g_2d, [m_R, m_S])
is_2d = structural.importance_sampling(g_2d, [m_R, m_S], n_samples=8000, seed=42)

heading("Plain-NumPy HL-RF vs structural.form / sorm / importance_sampling")
print(f"Manual HL-RF : beta_HL = {beta_manual:.6f}, u* = {np.round(u_k, 5)}, P_f(FORM) = {pf_manual:.5e}")
print(f"Package FORM : beta_HL = {form_2d.beta_hl:.6f}, u* = {np.round(form_2d.design_point_u, 5)}, P_f(FORM) = {form_2d.pf_form:.5e}")
print(f"Package SORM : beta_eq = {sorm_2d.beta_equiv:.6f}, kappa = {sorm_2d.principal_curvatures[0]:.4f}, P_f(SORM) = {sorm_2d.pf_breitung:.5e}")
print(f"Package IS   : beta_eq = {is_2d.beta_equiv:.6f}, P_f(IS)   = {is_2d.pf_est:.5e} +- {is_2d.pf_se:.2e} (CoV = {is_2d.cov_ratio:.3f})")

assert np.isclose(beta_manual, form_2d.beta_hl, rtol=1e-8)
assert np.allclose(u_k, form_2d.design_point_u, rtol=1e-7, atol=1e-7)
assert np.allclose(alpha_manual, form_2d.alpha_sensitivities, rtol=1e-7)
assert abs(sorm_2d.pf_breitung - is_2d.pf_est) < 0.35 * abs(form_2d.pf_form - is_2d.pf_est)"""
    ),
    md(
        """## Case Study 1: Visualizing Standard-Normal Geometry — Design Point, FORM Hyperplane, and SORM Boundary

To see *why* FORM, SORM, and design-point Importance Sampling work together so cleanly, we plot the exact mapped limit-state contour $G(u_1, u_2) = 0$ in 2D standard normal space alongside circular iso-density rings $\\lVert \\mathbf{u} \\rVert = r$, the tangent FORM hyperplane at $\\mathbf{u}^{\\ast}$, and the shifted Importance Sampling cloud $\\mathcal{N}(\\mathbf{u}^{\\ast}, \\mathbf{I}\\mathstrut_2)$."""
    ),
    code(
        """u1_g = np.linspace(-3.8, 2.2, 160)
u2_g = np.linspace(-1.0, 4.8, 160)
U1, U2 = np.meshgrid(u1_g, u2_g)
R_grid = np.exp(lam_R + zeta_R * U1)
# Safe vectorized Gumbel mapping across U2
lc_neg_g = stats.norm.logcdf(-U2)
neg_ln_phi_g = np.where(U2 <= 0.0, -stats.norm.logcdf(U2), -np.log1p(-np.exp(lc_neg_g)))
S_grid = loc_S - scale_S * np.log(neg_ln_phi_g)
G_grid = R_grid - S_grid + 0.0055 * ((R_grid - 235.0) ** 2) - 10.0

u_star = form_2d.design_point_u
alpha_vec = form_2d.alpha_sensitivities
u1_line = np.linspace(-3.6, 1.8, 100)
u2_form_line = (form_2d.beta_hl - alpha_vec[0] * u1_line) / alpha_vec[1]

t_tan = np.array([-alpha_vec[1], alpha_vec[0]])
v1_pts = np.linspace(-2.6, 2.6, 120)
kappa = float(sorm_2d.principal_curvatures[0])
u_sorm_pts = u_star[:, None] + t_tan[:, None] * v1_pts[None, :] + alpha_vec[:, None] * (0.5 * kappa * (v1_pts**2))[None, :]

rng_vis = np.random.default_rng(42)
U_is_vis = u_star[None, :] + rng_vis.standard_normal((250, 2))
G_is_vis = np.array([G_2d(pt) for pt in U_is_vis])

fig, (ax1, ax2) = plotting.figure(1, 2)

ax1.contourf(U1, U2, G_grid, levels=[-1e6, 0.0], colors=[plotting.COLORS["peach"]], alpha=0.65)
for rad in (1.0, 2.0, form_2d.beta_hl):
    th = np.linspace(0.0, 2.0 * np.pi, 200)
    ls_c = ":" if rad != form_2d.beta_hl else "-."
    col_c = plotting.COLORS["muted"] if rad != form_2d.beta_hl else plotting.COLORS["cobalt"]
    ax1.plot(rad * np.cos(th), rad * np.sin(th), ls=ls_c, color=col_c, lw=1.05)

ax1.contour(U1, U2, G_grid, levels=[0.0], colors=[plotting.COLORS["crimson"]], linewidths=1.9)
ax1.plot(u1_line, u2_form_line, "--", color=plotting.COLORS["cobalt"], lw=1.5, label="FORM tangent plane")
ax1.plot(u_sorm_pts[0], u_sorm_pts[1], ":", color=plotting.COLORS["plum"], lw=1.8, label="SORM osculating quadric")
ax1.plot([0.0, u_star[0]], [0.0, u_star[1]], "-", color=plotting.COLORS["ink"], lw=1.4)
ax1.plot(u_star[0], u_star[1], "D", color=plotting.COLORS["crimson"], ms=6.2, zorder=5, label=f"$\\\\mathbf{{u}}^{{\\\\ast}}$ ($\\\\beta_{{\\\\mathrm{{HL}}}}={form_2d.beta_hl:.2f}$)")
ax1.set_xlim(-3.5, 2.0)
ax1.set_ylim(-0.8, 4.6)
ax1.set_xlabel("Standard normal resistance $u_1$ (-)")
ax1.set_ylabel("Standard normal surge load $u_2$ (-)")
ax1.legend(loc="lower left")
plotting.panel_label(ax1, "(a)", "Standard-normal limit-state geometry")

ax2.contourf(U1, U2, G_grid, levels=[-1e6, 0.0], colors=[plotting.COLORS["peach"]], alpha=0.55)
ax2.contour(U1, U2, G_grid, levels=[0.0], colors=[plotting.COLORS["crimson"]], linewidths=1.7)
ax2.plot(U_is_vis[G_is_vis > 0, 0], U_is_vis[G_is_vis > 0, 1], "o", color=plotting.COLORS["cerulean"], ms=3.4, alpha=0.65, label="IS safe draws ($G > 0$)")
ax2.plot(U_is_vis[G_is_vis <= 0, 0], U_is_vis[G_is_vis <= 0, 1], "s", color=plotting.COLORS["crimson"], ms=3.6, alpha=0.80, label="IS failed draws ($G \\\\leq 0$)")
ax2.plot(0.0, 0.0, "+", color=plotting.COLORS["ink"], ms=8.0, mew=1.6, label="Nominal origin $\\\\mathbf{0}$")
ax2.plot(u_star[0], u_star[1], "D", color=plotting.COLORS["ink"], ms=6.0, zorder=5, label="IS center $\\\\mathbf{u}^{\\\\ast}$")
ax2.set_xlim(-3.5, 2.0)
ax2.set_ylim(-0.8, 4.6)
ax2.set_xlabel("Standard normal resistance $u_1$ (-)")
ax2.set_ylabel("Standard normal surge load $u_2$ (-)")
ax2.legend(loc="lower left")
plotting.panel_label(ax2, "(b)", "Design-point IS sample cloud")
plt.show()"""
    ),
    md(
        """**How to Read Figure 11.1:**
- **Panel (a) — Exact 2D standard-normal limit-state contour vs FORM/SORM approximations:** The solid crimson curve is the exact mapped limit state $G(u_1, u_2) = 0$ separating the white safe domain from the peach failure domain where $G \\le 0$ holds. The black ray from the origin touches $G = 0$ orthogonally at the Most Probable Failure Point $\\mathbf{u}^{\\ast} = (-1.19, +2.90)$ where the $\\beta_{\\mathrm{HL}} = 3.13$ iso-density circle (cobalt dash-dot) is tangent to $G = 0$. Notice how the true crimson failure boundary curves *away* from the origin relative to the flat dashed cobalt FORM tangent plane with positive curvature $\\kappa_1 = +0.092$, so FORM overstates failure probability at $8.64 \\times 10^{-4}$, whereas the dotted plum SORM quadric hugs the curved boundary and lowers $P_f$ to $7.61 \\times 10^{-4}$, closely tracking unbiased Importance Sampling at $7.33 \\times 10^{-4}$.
- **Panel (b) — Design-point Importance Sampling targeting:** Whereas crude Monte Carlo centered at the nominal origin $+$ wastes $> 99.9$ % of draws in the safe white interior, shifting the Gaussian proposal center to $\\mathbf{u}^{\\ast}$ places roughly half of all draws (crimson squares) directly inside the highest-density region of the failure domain, achieving a $2.2$ % coefficient of variation in $8000$ evaluations.

## Case Study 2: Four-Variable Thin-Walled Pressure Vessel Reliability and Variance Reduction

Consider a high-pressure alloy separator vessel of nominal radius $R = 140.0$ mm and wall thickness $t = 8.2$ mm subject to hoop-stress burst limit state $g(Y, P, t, R) = Y t / R - P$, where yield strength $Y \\sim \\mathrm{Lognormal}(340, 32)$ MPa, annual peak surge pressure $P \\sim \\mathrm{GumbelMax}(9.2, 1.55)$ MPa, $t \\sim \\mathcal{N}(8.2, 0.35)$ mm, and $R \\sim \\mathcal{N}(140.0, 1.4)$ mm. We compute sensitivity importance factors $\\alpha_j^2$, test the impact of thermal-surge coupling $\\rho_{Y,P} = -0.45$ (simultaneous pressure spike and high-temperature yield drop), and compare crude Monte Carlo convergence against design-point Importance Sampling."""
    ),
    code(
        """pv_marginals = [
    structural.MarginalDist.lognormal(340.0, 32.0, name="Yield Y"),
    structural.MarginalDist.gumbel_max(9.2, 1.55, name="Surge P"),
    structural.MarginalDist.normal(8.2, 0.35, name="Wall t"),
    structural.MarginalDist.normal(140.0, 1.4, name="Radius R"),
]
g_vessel = lambda x: x[0] * x[2] / x[3] - x[1]

pv_form = structural.form(g_vessel, pv_marginals)
pv_sorm = structural.sorm(g_vessel, pv_marginals)
pv_is = structural.importance_sampling(g_vessel, pv_marginals, n_samples=5000, seed=42)

# Correlated thermal-surge case: surge P negatively correlated with yield Y (rho = -0.45)
corr_thermal = np.eye(4)
corr_thermal[0, 1] = corr_thermal[1, 0] = -0.45
pv_form_corr = structural.form(g_vessel, pv_marginals, corr=corr_thermal)

heading("4-Variable Pressure Vessel Reliability Audit")
print(pv_form.summary())
print(f"SORM P_f = {pv_sorm.pf_breitung:.4e} | IS P_f = {pv_is.pf_est:.4e} +- {pv_is.pf_se:.2e} (CoV = {pv_is.cov_ratio:.3f})")
print(
    f"Uncorrelated beta_HL = {pv_form.beta_hl:.4f} (P_f = {pv_form.pf_form:.4e}) vs "
    f"Thermal-coupled (rho_YP=-0.45) beta_HL = {pv_form_corr.beta_hl:.4f} (P_f = {pv_form_corr.pf_form:.4e})"
)

# Compare running estimate convergence across N in [100, 8000]: Crude MC vs Design-Point IS
N_max = 8000
rng_mc = np.random.default_rng(1107)
U_crude = rng_mc.standard_normal((N_max, 4))
X_crude = np.column_stack([m._z_to_x_vec(U_crude[:, j]) for j, m in enumerate(pv_marginals)])
fail_crude = (X_crude[:, 0] * X_crude[:, 2] / X_crude[:, 3] - X_crude[:, 1] <= 0.0).astype(float)

u_st = pv_form.design_point_u
eps_is = rng_mc.standard_normal((N_max, 4))
U_shift = u_st[None, :] + eps_is
X_shift = np.column_stack([m._z_to_x_vec(U_shift[:, j]) for j, m in enumerate(pv_marginals)])
fail_shift = X_shift[:, 0] * X_shift[:, 2] / X_shift[:, 3] - X_shift[:, 1] <= 0.0
w_is = np.where(fail_shift, np.exp(-(eps_is @ u_st) - 0.5 * float(np.dot(u_st, u_st))), 0.0)

n_seq = np.arange(1, N_max + 1, dtype=float)
run_crude = np.cumsum(fail_crude) / n_seq
run_is = np.cumsum(w_is) / n_seq
idx_plot = np.unique(np.geomspace(50, N_max, 140).astype(int)) - 1

fig, (ax1, ax2) = plotting.figure(1, 2)

names_pv = [m.name for m in pv_marginals]
imp_pct = 100.0 * pv_form.importance_factors
bar_cols = [plotting.COLORS["crimson"] if v == imp_pct.max() else plotting.COLORS["cobalt"] for v in imp_pct]
ax1.barh(np.arange(4), imp_pct, color=bar_cols, height=0.56, alpha=0.9)
ax1.set_yticks(np.arange(4))
ax1.set_yticklabels(names_pv)
ax1.set_xlabel("FORM variance importance $100\\\\,\\\\alpha_j^2$ (%)")
ax1.set_xlim(0.0, 103.0)
for j, val in enumerate(imp_pct):
    ax1.text(val + 1.5, j, f"{val:.1f} %", va="center", fontsize=8.5)
plotting.panel_label(ax1, "(a)", "Sensitivity importance factors")

ax2.plot(idx_plot + 1, run_crude[idx_plot] * 1e4, "--", color=plotting.COLORS["coral"], lw=1.45, label="Crude Monte Carlo")
ax2.plot(idx_plot + 1, run_is[idx_plot] * 1e4, "-", color=plotting.COLORS["cobalt"], lw=1.75, label="Design-point IS")
ax2.axhline(pv_sorm.pf_breitung * 1e4, color=plotting.COLORS["ink"], ls=":", lw=1.2, label="SORM ($2.78\\\\times 10^{-4}$)")
ax2.set_xscale("log")
ax2.set_xlabel("Limit-state evaluations $N$ (-)")
ax2.set_ylabel("Estimated failure probability $P_f \\\\times 10^4$ (-)")
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "IS vs crude MC convergence")
plt.show()

# Verify importance factors sum to 1 and negative resistance-load correlation raises P_f
assert np.isclose(np.sum(pv_form.importance_factors), 1.0, rtol=1e-12)
assert pv_form_corr.pf_form > 2.5 * pv_form.pf_form"""
    ),
    md(
        """**How to Read Figure 11.2:**
- **Panel (a) — Analytical FORM directional importance decomposition:** Even though nominal surge pressure of $9.2$ MPa has a modest $16.8$ % coefficient of variation, its right-skewed Gumbel extreme-value tail dominates vessel burst risk, accounting for $100\\alpha_P^2 = 84.4$ % of the design-point distance (at $u_P^{\\ast} = +3.18$, corresponding to a $17.21$ MPa surge), compared with $12.7$ % from lognormal alloy yield strength (at $u_Y^{\\ast} = -1.23$, or $301.5$ MPa), $2.8$ % from wall thickness, and $0.1$ % from vessel radius. Engineering effort should therefore target surge-relief valve sizing rather than tighter radius tolerances.
- **Panel (b) — Monte Carlo variance-reduction verification:** At true burst probability $P_f \\approx 2.8 \\times 10^{-4}$, crude Monte Carlo (dashed coral curve) hits zero failures for the first several thousand draws and only encounters 2 discrete failures in $8000$ evaluations, oscillating wildly. Design-point Importance Sampling (solid cobalt curve) locks onto the dotted black SORM reference line at $2.78 \\times 10^{-4}$ within the first $300$ evaluations and reaches a $2.8$ % relative standard error by $N = 8000$ — equivalent to $> 4 \\times 10^6$ crude Monte Carlo runs.

## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 11.1:</strong> Suppose two engineers analyze the exact same burst boundary using physical variables $R$ (strength) and $S$ (stress). Engineer A writes $g_1(R, S) = R - S$, while Engineer B writes $g_2(R, S) = \\ln(R / S)$. Do first-order mean-value indices $\\mu_{g} / \\sigma_{g}$ linearized at $(\\mu_R, \\mu_S)$ agree, and why do their Hasofer–Lind indices $\\beta_{\\mathrm{HL}}$ agree identically?</summary>

Mean-value indices $\\mu_{g_1}/\\sigma_{g_1}$ and $\\mu_{g_2}/\\sigma_{g_2}$ disagree because Taylor-expanding a nonlinear transformation $\\ln(R/S)$ at the nominal mean $(\\mu_R, \\mu_S)$ changes the ratio of value to gradient away from the zero set. By contrast, $g_1(R, S) = 0$ and $g_2(R, S) = 0$ define the *exact same zero-level point set* in physical space and therefore map to the *exact same surface* $G(\\mathbf{u}) = 0$ in standard normal space. Since $\\beta_{\\mathrm{HL}} = \\min\\{\\lVert \\mathbf{u} \\rVert : G(\\mathbf{u}) = 0\\}$ depends only on the geometric surface $G(\\mathbf{u}) = 0$, both engineers obtain the identical design point $\\mathbf{u}^{\\ast}$ and identical $\\beta_{\\mathrm{HL}}$.
</details>

<details>
<summary><strong>Question 11.2:</strong> In Case Study 2, introducing Pearson correlation $\\rho_{Y,P} = -0.45$ between alloy yield strength $Y$ and surge pressure $P$ (representing an exothermic runaway where high temperature simultaneously raises pressure and softens the alloy) dropped $\\beta_{\\mathrm{HL}}$ from $3.458$ to $3.023$ and more than quadrupled $P_f$ from $2.73 \\times 10^{-4}$ to $1.25 \\times 10^{-3}$. Why does negative correlation between resistance and load shrink $\\beta_{\\mathrm{HL}}$?</summary>

In uncorrelated coordinates, reaching failure requires an unlikely coincidence of low independent yield $Z_Y < 0$ and high independent surge $Z_P > 0$. Under $\\rho_{Y,P} = -0.45$, the Nataf Cholesky factor $\\mathbf{L}$ couples positive surge excursions $+U_2$ directly with negative yield excursions in $Z_Y$, pulling the mapped failure boundary $G(\\mathbf{u}) = 0$ closer to the origin along the joint failure quadrant.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["11_structural_reliability_form"], 1))),
    md(
        """## References

1. **Hasofer, A. M., & Lind, N. C.** (1974). Exact and invariant second-moment code format. *Journal of the Engineering Mechanics Division*, **100**(1), 111–121. https://doi.org/10.1061/JMCEA3.0001848
2. **Rackwitz, R., & Fiessler, B.** (1978). Structural reliability under combined random load sequences. *Computers & Structures*, **9**(5), 489–494. https://doi.org/10.1016/0045-7949(78)90046-9
3. **Breitung, K.** (1984). Asymptotic approximations for multinormal integrals. *Journal of Engineering Mechanics*, **110**(3), 357–366. https://doi.org/10.1061/(ASCE)0733-9399(1984)110:3(357)
4. **Liu, P.-L., & Der Kiureghian, A.** (1986). Multivariate distribution models with prescribed marginals and covariances. *Probabilistic Engineering Mechanics*, **1**(2), 105–112. https://doi.org/10.1016/0266-8920(86)90033-0
5. **Melchers, R. E., & Beck, A. T.** (2018). *Structural Reliability Analysis and Prediction* (3rd ed.). Wiley. https://doi.org/10.1002/9781119266105
6. **Zhang, Y., & Der Kiureghian, A.** (1995). Two improved algorithms for reliability analysis. In R. Rackwitz, G. Augusti, & A. Borri (Eds.), *Reliability and Optimization of Structural Systems* (pp. 297–304). Chapman & Hall. https://doi.org/10.1007/978-0-387-34866-7_32"""
    ),
]

# ============================================================================
# Chapter 12: False Discovery Control and Conformal Prediction Intervals
# ============================================================================
CHAPTERS_09_16["12_fdr_and_conformal_prediction"] = [
    md(
        colab_badge("notebooks/12_fdr_and_conformal_prediction.ipynb")
        + "\n\n"
        + """# 12 · False Discovery Control and Conformal Prediction Intervals

**Prerequisites:** [Volume I Ch. 05 (Hypothesis Testing & Multiple Comparisons)](https://ktwyw.github.io/engstat/notebooks/hypothesis-tests), [Volume I Ch. 07 (Linear Least Squares & Prediction Bands)](https://ktwyw.github.io/engstat/notebooks/linear-regression), order statistics | **Estimated Study Time:** 85 minutes

High-throughput materials and chemical-engineering workflows break two pillars of single-variable Gaussian inference at once. First, suppose an electrocatalysis or polymer-formulation campaign screens $m = 300$ candidate descriptors (ligand electronic features, calcination schedules, comonomer ratios) for conversion improvement. Testing each candidate separately at $p < 0.05$ produces roughly $0.05 \\times 270 \\approx 13.5$ false leads even when $270$ descriptors are pure noise — wasting months of pilot-reactor validation — while a classical Bonferroni cutoff $\\alpha / 300 = 1.67 \\times 10^{-4}$ guards against a *single* false alarm at the cost of throwing away over half of the real catalytic hits.

Second, once active descriptors are fed into a machine-learning or ridge-regression surrogate to predict polymer melt shear viscosity $\\eta(\\dot\\gamma)$ or reactor yield, engineers need reliable $90$ % or $95$ % prediction bands on new formulations. Textbook Gaussian prediction intervals $\\hat y \\pm t_{1-\\alpha/2}\\hat\\sigma\\sqrt{1 + \\mathbf{x}\\mathstrut_{\\mathrm{new}}^{\\mathsf{T}}(\\mathbf{X}^{\\mathsf{T}}\\mathbf{X})^{-1}\\mathbf{x}\\mathstrut_{\\mathrm{new}}}$ fail whenever surrogate residuals are skewed, heavy-tailed, or heteroscedastic (for instance, rotational rheometer scatter growing proportionally with shear stress), or when the surrogate is a nonlinear black box without an analytical hat matrix.

### Learning Objectives

1. **Conceptual:** Distinguish Family-Wise Error Rate (FWER, Bonferroni) from Benjamini–Hochberg False Discovery Rate (FDR), and explain how exchangeability of calibration residuals guarantees finite-sample conformal coverage $\\mathbb{P}(Y_{\\mathrm{new}} \\in \\hat C_{1-\\alpha}(X_{\\mathrm{new}})) \\ge 1 - \\alpha$ for *any* point predictor without distributional assumptions.
2. **Algorithmic:** Implement Benjamini–Hochberg step-up adjusted $q$ values, locally studentized split conformal quantiles, and leave-one-out Jackknife+ intervals in plain NumPy.
3. **Verification:** Cross-check plain-NumPy implementations against `selective.fdr_control`, `selective.conformal_split`, and the fast SVD Sherman–Morrison solver `selective.jackknife_plus_linear`, demonstrating adaptive conditional interval widths on heteroscedastic rheological viscosity data."""
    ),
    setup_cell(
        [
            "from scipy import stats",
            "from engstat_adv import selective",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### Controlling the False Discovery Rate Across High-Throughput Screens

When screening $m$ candidate descriptors simultaneously, let $V$ denote the number of true null descriptors falsely flagged as active, and let $R$ denote the total number of flagged discoveries. Rather than forcing $\\mathbb{P}(V \\ge 1) \\le \\alpha$ (Family-Wise Error Rate, appropriate only when a single false lead is catastrophic), Benjamini & Hochberg (1995) control the **False Discovery Rate** — the expected *proportion* of flagged leads that turn out to be false alarms, defined as zero whenever $R = 0$:

$$
\\mathrm{FDR} = \\mathbb{E}\\!\\left[\\frac{V}{\\max(R, 1)}\\right] \\le \\alpha.
$$

Sorting the $m$ observed $p$ values in ascending order $p_{(1)} \\le p_{(2)} \\le \\dots \\le p_{(m)}$, the **Benjamini–Hochberg (BH) step-up rule** finds the largest rank $k^{\\ast}$ satisfying $p_{(k)} \\le (k / m)\\alpha$ and rejects all hypotheses $1, \\dots, k^{\\ast}$. Equivalently, each sorted hypothesis receives a monotone **adjusted q-value** $q_{(i)}$ (the minimum target FDR at which that descriptor would be selected). In the $q$ value equation below, the numerator $m\\hat\\pi_0 c_m p_{(j)}$ inflates the raw $p$ value by the effective number of null tests, while the rank $j$ in the denominator rewards top-ranked signals proportionally as discoveries accumulate:

$$
q_{(i)} = \\min\\!\\left(1,\\; \\min_{j \\ge i} \\frac{m\\,\\hat\\pi_0\\,c_m}{j}\\,p_{(j)}\\right),
$$

where standard BH sets $\\hat\\pi_0 = 1$ and $c_m = 1$; Benjamini–Yekutieli (2001) sets $c_m = \\sum_{k=1}^m 1/k$ to guarantee $\\mathrm{FDR} \\le \\alpha$ under *arbitrary* correlation; and Storey (2002) estimates the true null fraction $\\hat\\pi_0(\\lambda) = \\min\\!\\bigl(1, [1 + \\#\\{p_i > \\lambda\\}] / [m(1 - \\lambda)]\\bigr)$ to gain extra power when many descriptors are genuinely active.

### Split Conformal Prediction and Locally Scaled Nonconformity Scores

Suppose a regression surrogate $\\hat\\mu(x)$ is trained on a proper training split, and evaluated on $n_{\\mathrm{cal}}$ fresh calibration pairs $(X_1, Y_1), \\dots, (X_{n_{\\mathrm{cal}}}, Y_{n_{\\mathrm{cal}}})$ that are exchangeable with a future test pair $(X_{\\mathrm{new}}, Y_{\\mathrm{new}})$. Given any positive local spread predictor $\\hat s(x) > 0$ (with $\\hat s(x) \\equiv 1$ for constant-width intervals), define the scaled **nonconformity score** $R_i = \\lvert Y_i - \\hat\\mu(X_i) \\rvert / \\hat s(X_i)$.

Because $(R_1, \\dots, R_{n_{\\mathrm{cal}}}, R_{\\mathrm{new}})$ are exchangeable, the rank of $R_{\\mathrm{new}}$ among all $n_{\\mathrm{cal}} + 1$ scores is discrete uniform on $\\{1, \\dots, n_{\\mathrm{cal}} + 1\\}$. Selecting order statistic index $k = \\lceil (n_{\\mathrm{cal}} + 1)(1 - \\alpha) \\rceil$ of the calibration scores $R_{(1)} \\le \\dots \\le R_{(n_{\\mathrm{cal}})}$ yields quantile $\\hat q = R_{(k)}$ and the **locally scaled split conformal interval** (Lei et al. 2018):

$$
\\begin{aligned}
\\hat C_{1-\\alpha}(x_{\\mathrm{new}}) &= \\Bigl[\\hat\\mu(x_{\\mathrm{new}}) - \\hat q\\,\\hat s(x_{\\mathrm{new}}),\\;
\\hat\\mu(x_{\\mathrm{new}}) + \\hat q\\,\\hat s(x_{\\mathrm{new}})\\Bigr], \\\\
\\mathbb{P}\\!\\bigl(Y_{\\mathrm{new}} &\\in \\hat C_{1-\\alpha}(X_{\\mathrm{new}})\\bigr) \\ge 1 - \\alpha.
\\end{aligned}
$$

### Small-Sample Efficiency Without Data Splitting: Jackknife+

When an experimental rheology or catalysis campaign has only $n = 25\\text{–}40$ expensive runs, setting aside half the data for a separate calibration split degrades surrogate accuracy. Barber, Candès, Ramdas & Tibshirani (2021) introduced **Jackknife+**, which combines leave-one-out predictions $\\hat\\mu_{-i}(x_{\\mathrm{new}})$ with leave-one-out residuals $R_i^{\\mathrm{LOO}} = \\lvert y_i - \\hat\\mu_{-i}(x_i) \\rvert$. For linear or ridge regression, the Sherman–Morrison rank-one formula computes all $n$ leave-one-out residuals and test predictions from a *single* thin SVD using diagonal leverages $h_{ii}$ and cross-leverages $h_{\\mathrm{new}, i}$:

$$
\\begin{aligned}
R_i^{\\mathrm{LOO}} &= \\frac{\\lvert y_i - \\hat y_i \\rvert}{1 - h_{ii}}, \\\\
\\hat\\mu_{-i}(x_{\\mathrm{new}}) &= \\hat\\mu(x_{\\mathrm{new}})
{}- h_{\\mathrm{new}, i}\\,\\frac{y_i - \\hat y_i}{1 - h_{ii}},
\\end{aligned}
$$

and forms the lower and upper endpoints from order statistics $k_{\\mathrm{lo}} = \\lfloor \\alpha(n + 1) \\rfloor$ of $\\{\\hat\\mu_{-i}(x_{\\mathrm{new}}) - R_i^{\\mathrm{LOO}}\\}$ and $k_{\\mathrm{up}} = \\lceil (1 - \\alpha)(n + 1) \\rceil$ of $\\{\\hat\\mu_{-i}(x_{\\mathrm{new}}) + R_i^{\\mathrm{LOO}}\\}$.

| Symbol | Meaning | Units |
|---|---|---|
| $m, p_{(i)}, q_{(i)}$ | Number of screened hypotheses, sorted $p$ values, and monotone FDR $q$ values | count; dimensionless |
| $\\alpha$ | Target FDR level (multiple testing) or miscoverage rate (conformal interval) | dimensionless |
| $n_{\\mathrm{cal}}, R_i$ | Calibration sample size and scaled residual score $\\lvert Y_i - \\hat\\mu(X_i) \\rvert / \\hat s(X_i)$ | count; dimensionless (scaled) |
| $\\hat q$ | Finite-sample conformal quantile at order statistic $\\lceil (n_{\\mathrm{cal}} + 1)(1 - \\alpha) \\rceil$ | unit of $R_i$ |
| $h_{ii}, R_i^{\\mathrm{LOO}}$ | Hat-matrix leverage of training point $i$ and exact leave-one-out residual | dimensionless; unit of $Y$ |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

Below we implement all three distribution-free building blocks in plain NumPy and verify exact agreement against `engstat_adv.selective`:

1. **Monotone Benjamini–Hochberg q-values:** Sort $p$ values via `order = np.argsort(p)`, form raw ratios $(m / i)p_{(i)}$, enforce right-to-left monotonicity with reverse cumulative minimum `np.minimum.accumulate(raw[::-1])[::-1]`, clip at `1.0`, and scatter back to original descriptor positions.
2. **Finite-sample split conformal quantile:** Compute $k = \\lceil (n_{\\mathrm{cal}} + 1)(1 - \\alpha) \\rceil$ and extract 0-indexed sorted element $k - 1$ via `np.sort(scores)[k - 1]` — never `np.quantile(scores, 1 - alpha)`, which omits the $+1$ exchangeability correction and under-covers in small calibration sets.
3. **Brute-force LOO Jackknife+ versus fast SVD Sherman–Morrison:** Explicitly refit ordinary least squares $n$ times leaving out one row at a time, and verify machine-precision agreement with `selective.jackknife_plus_linear`.

> **Common Pitfalls and Watch-Outs:**
> - **Using empirical quantile interpolation instead of the finite-sample ceiling index:** On $n_{\\mathrm{cal}} = 19$ calibration points at $\\alpha = 0.05$, $(19 + 1) \\times 0.95 = 19$, selecting the *maximum* calibration residual $R_{(19)}$; naive linear-interpolated `np.quantile` picks a smaller value and loses the finite-sample coverage guarantee.
> - **Re-fitting the local spread model on the calibration split:** Both the mean predictor $\\hat\\mu(x)$ and local spread predictor $\\hat s(x)$ must be fitted *exclusively* on the training split so that calibration scores $R_1, \\dots, R_{n_{\\mathrm{cal}}}, R_{\\mathrm{new}}$ remain exchangeable.
> - **Confusing an FDR q-value cutoff with a single-test p-value cutoff:** A $q$ value of $0.05$ means that *among the entire batch of descriptors flagged at that threshold*, roughly $5$ % are expected to be false leads."""
    ),
    code(
        """# 1. Plain-NumPy Benjamini-Hochberg q-values on m = 300 catalyst descriptors
rng = np.random.default_rng(1201)
m_tests, n_active = 300, 30
is_active = np.zeros(m_tests, dtype=bool)
is_active[-n_active:] = True
z_scores = np.where(is_active, rng.normal(3.25, 1.0, m_tests), rng.normal(0.0, 1.0, m_tests))
p_vals = 2.0 * stats.norm.sf(np.abs(z_scores))

order = np.argsort(p_vals, kind="mergesort")
ranks = np.arange(1, m_tests + 1, dtype=float)
raw_bh = (m_tests / ranks) * p_vals[order]
q_sorted = np.minimum(1.0, np.minimum.accumulate(raw_bh[::-1])[::-1])
q_manual = np.empty(m_tests, dtype=float)
q_manual[order] = q_sorted

fdr_pkg = selective.fdr_control(p_vals, alpha=0.05, method="bh")

# 2. Plain-NumPy explicit n-refit Jackknife+ on n = 28 polymer melt formulation runs
n_tr, p_dim = 28, 3
X_tr = rng.normal(0.0, 1.0, size=(n_tr, p_dim))
y_tr = 4.5 + X_tr @ np.array([1.4, -0.9, 0.6]) + rng.standard_t(df=3, size=n_tr) * 0.35
X_new = rng.normal(0.0, 1.0, size=(6, p_dim))

r_loo_manual = np.empty(n_tr, dtype=float)
pred_loo_manual = np.empty((X_new.shape[0], n_tr), dtype=float)
X_aug = np.column_stack([np.ones(n_tr), X_tr])
X_new_aug = np.column_stack([np.ones(X_new.shape[0]), X_new])

for i in range(n_tr):
    mask = np.arange(n_tr) != i
    beta_mi, *_ = np.linalg.lstsq(X_aug[mask], y_tr[mask], rcond=None)
    r_loo_manual[i] = abs(float(y_tr[i] - X_aug[i] @ beta_mi))
    pred_loo_manual[:, i] = X_new_aug @ beta_mi

alpha_jp = 0.10
k_up = int(np.ceil((n_tr + 1) * (1.0 - alpha_jp)))
k_lo = n_tr + 1 - k_up
hi_manual = np.sort(pred_loo_manual + r_loo_manual[None, :], axis=1)[:, k_up - 1]
lo_manual = np.sort(pred_loo_manual - r_loo_manual[None, :], axis=1)[:, k_lo - 1]

jp_pkg = selective.jackknife_plus_linear(X_tr, y_tr, X_new, alpha=alpha_jp)

heading("Plain-NumPy BH & Explicit LOO Jackknife+ vs engstat_adv.selective")
print(f"Max |q_manual - fdr_pkg.q_values| = {np.max(np.abs(q_manual - fdr_pkg.q_values)):.3e}")
print(f"Max |Jackknife+ lower diff|       = {np.max(np.abs(lo_manual - jp_pkg.lower)):.3e}")
print(f"Max |Jackknife+ upper diff|       = {np.max(np.abs(hi_manual - jp_pkg.upper)):.3e}")

assert np.allclose(q_manual, fdr_pkg.q_values, rtol=1e-13, atol=1e-13)
assert np.allclose(lo_manual, jp_pkg.lower, rtol=1e-11, atol=1e-11)
assert np.allclose(hi_manual, jp_pkg.upper, rtol=1e-11, atol=1e-11)"""
    ),
    md(
        """## Case Study 1: Screening 300 Heterogeneous Catalyst Descriptors Without Drowning in False Leads

In our 300-descriptor screening benchmark containing $270$ true nulls and $30$ active descriptors carrying a $+3.25\\sigma$ yield shift, we compare unadjusted $p < 0.05$ screening, Bonferroni FWER control at $p \\le 0.05 / 300$, Benjamini–Hochberg FDR (`method='bh'`), and Storey's null-adaptive FDR (`method='storey'`)."""
    ),
    code(
        """fdr_storey = selective.fdr_control(p_vals, alpha=0.05, method="storey")
rej_unadj = p_vals <= 0.05
rej_bonf = p_vals <= (0.05 / m_tests)

methods_cmp = [
    ("Unadjusted (p <= 0.05)", rej_unadj),
    ("Bonferroni (alpha / 300)", rej_bonf),
    ("Benjamini-Hochberg (q <= 0.05)", fdr_pkg.rejected),
    ("Storey adaptive (q <= 0.05)", fdr_storey.rejected),
]

heading("300-Descriptor Catalyst Screen Audit (270 Null, 30 Active)")
for name_m, mask_m in methods_cmp:
    tp = int(np.sum(mask_m & is_active))
    fp = int(np.sum(mask_m & (~is_active)))
    tot = tp + fp
    fdp = (fp / tot) if tot > 0 else 0.0
    print(f"{name_m:32s} | Total = {tot:2d} | True Hits = {tp:2d}/30 | False Leads = {fp:2d} | Realized FDP = {100.0 * fdp:5.1f} %")

p_ord = p_vals[order]
act_ord = is_active[order]
k_zoom = 55
idx_zoom = np.arange(1, k_zoom + 1)

fig, (ax1, ax2) = plotting.figure(1, 2)

null_mask_z = ~act_ord[:k_zoom]
act_mask_z = act_ord[:k_zoom]
ax1.plot(idx_zoom[null_mask_z], p_ord[:k_zoom][null_mask_z], "o", color=plotting.COLORS["muted"], ms=4.0, alpha=0.8, label="Null descriptors")
ax1.plot(idx_zoom[act_mask_z], p_ord[:k_zoom][act_mask_z], "D", color=plotting.COLORS["crimson"], ms=4.4, label="True active catalysts")
ax1.plot(idx_zoom, (idx_zoom / m_tests) * 0.05, "-", color=plotting.COLORS["cobalt"], lw=1.65, label="BH line $(k / 300)\\\\alpha$")
ax1.axhline(0.05 / m_tests, color=plotting.COLORS["plum"], ls="--", lw=1.25, label="Bonferroni $\\\\alpha / 300$")
ax1.axhline(0.05, color=plotting.COLORS["coral"], ls=":", lw=1.2, label="Unadjusted $0.05$")
ax1.set_yscale("log")
ax1.set_xlabel("Ordered hypothesis rank $k$ (-)")
ax1.set_ylabel("Ordered $p$ value $p_{(k)}$ (log scale)")
ax1.legend(loc="lower right")
plotting.panel_label(ax1, "(a)", "Step-up BH crossing vs Bonferroni")

methods_short = ["Unadjusted", "Bonferroni", "BH FDR", "Storey FDR"]
tp_counts = [int(np.sum(m & is_active)) for _, m in methods_cmp]
fp_counts = [int(np.sum(m & (~is_active))) for _, m in methods_cmp]
xpos = np.arange(len(methods_short))
ax2.bar(xpos - 0.17, tp_counts, width=0.34, color=plotting.COLORS["cobalt"], label="True catalyst hits")
ax2.bar(xpos + 0.17, fp_counts, width=0.34, color=plotting.COLORS["coral"], label="False leads (noise)")
ax2.set_xticks(xpos)
ax2.set_xticklabels(methods_short, rotation=16, ha="right")
ax2.set_ylabel("Flagged descriptor count (-)")
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "True hits recovered vs false leads")
plt.show()

assert int(np.sum(fdr_pkg.rejected & is_active)) > 2 * int(np.sum(rej_bonf & is_active))"""
    ),
    md(
        """**How to Read Figure 12.1:**
- **Panel (a) — Synthetic 300-descriptor high-throughput screening step-up geometry:** Ordering the smallest $55$ $p$ values on a logarithmic vertical scale reveals why step-up FDR adapts automatically to signal density. The flat dotted coral threshold at $p = 0.05$ sweeps in a cloud of gray null descriptors at ranks $20$ through $40$. The dashed plum Bonferroni line at $1.67 \\times 10^{-4}$ stops after rank $7$, discarding more than three-quarters of the crimson active-catalyst diamonds. The sloped solid cobalt Benjamini–Hochberg line $(k / 300)\\alpha$ rises proportionally with discovery rank $k$, crossing below the ordered $p$ values right where the crimson active cluster ends and the gray null cloud begins.
- **Panel (b) — Discovery yield versus false-lead audit:** Unadjusted $p \\le 0.05$ flags $13$ false leads alongside $27$ true hits (a 32.5 % false-discovery proportion), Bonferroni flags $0$ false leads but recovers only $7$ of the $30$ true catalysts, whereas BH and Storey adaptive FDR recover $18$ and $19$ true hits — more than double Bonferroni's yield — with just $1$ false lead (giving 5.0 to 5.3 % realized FDP, matching target $\\alpha = 0.05$ closely).

## Case Study 2: Locally Scaled Conformal Prediction Bands for Heteroscedastic Melt Rheology

Suppose a quadratic log-shear surrogate predicts apparent polymer melt shear stress $\\tau(\\dot\\gamma)$ in kPa across shear rates $\\dot\\gamma \\in [0.2, 200]$ $\\mathrm{s}^{-1}$, where transducer and slip noise exhibit heavy-tailed Student $t_4$ scatter whose amplitude grows three-fold across the high-stress regime. We compare constant-width unweighted `conformal_split` against locally studentized `conformal_split(..., scale_cal=..., scale_new=...)` at $90$ % target coverage where $\\alpha = 0.10$ holds."""
    ),
    code(
        """rng_rheo = np.random.default_rng(1209)


def sample_rheo_data(n_pts: int):
    log10_gdot = rng_rheo.uniform(-0.7, 2.3, size=n_pts)
    tau_true = 12.0 + 18.5 * (log10_gdot + 0.8) + 6.2 * ((log10_gdot + 0.8) ** 2)
    noise_sd = 1.4 + 2.8 * ((log10_gdot + 0.7) / 3.0) ** 1.6
    y_tau = tau_true + noise_sd * rng_rheo.standard_t(df=4, size=n_pts)
    return log10_gdot, y_tau


# Split strictly into proper training (n=140), calibration (n=120), and independent test set (n=1500)
x_tr_r, y_tr_r = sample_rheo_data(140)
x_cal_r, y_cal_r = sample_rheo_data(120)
x_te_r, y_te_r = sample_rheo_data(1500)
x_grid_r = np.linspace(-0.7, 2.3, 180)

# Fit quadratic mean surrogate AND log-absolute-residual spread model ONLY on proper training split
poly_mean = np.polyfit(x_tr_r, y_tr_r, deg=2)
res_tr_abs = np.maximum(0.25, np.abs(y_tr_r - np.polyval(poly_mean, x_tr_r)))
poly_log_scale = np.polyfit(x_tr_r, np.log(res_tr_abs), deg=1)

y_hat_cal = np.polyval(poly_mean, x_cal_r)
y_hat_te = np.polyval(poly_mean, x_te_r)
y_hat_grid = np.polyval(poly_mean, x_grid_r)

s_cal = np.exp(np.polyval(poly_log_scale, x_cal_r))
s_te = np.exp(np.polyval(poly_log_scale, x_te_r))
s_grid = np.exp(np.polyval(poly_log_scale, x_grid_r))

# Compare constant-width vs locally scaled 90 % split conformal bands
conf_const_grid = selective.conformal_split(y_cal_r, y_hat_cal, y_hat_grid, alpha=0.10)
conf_local_grid = selective.conformal_split(y_cal_r, y_hat_cal, y_hat_grid, alpha=0.10, scale_cal=s_cal, scale_new=s_grid)

conf_const_te = selective.conformal_split(y_cal_r, y_hat_cal, y_hat_te, alpha=0.10)
conf_local_te = selective.conformal_split(y_cal_r, y_hat_cal, y_hat_te, alpha=0.10, scale_cal=s_cal, scale_new=s_te)

cov_const_all = float(np.mean((y_te_r >= conf_const_te.lower) & (y_te_r <= conf_const_te.upper)))
cov_local_all = float(np.mean((y_te_r >= conf_local_te.lower) & (y_te_r <= conf_local_te.upper)))

# Evaluate conditional coverage across 5 shear-rate bins
bins = np.linspace(-0.7, 2.3, 6)
bin_centers = 0.5 * (bins[:-1] + bins[1:])
cov_const_bins = np.empty(5)
cov_local_bins = np.empty(5)
for b in range(5):
    in_b = (x_te_r >= bins[b]) & (x_te_r < bins[b + 1])
    cov_const_bins[b] = float(np.mean((y_te_r[in_b] >= conf_const_te.lower[in_b]) & (y_te_r[in_b] <= conf_const_te.upper[in_b])))
    cov_local_bins[b] = float(np.mean((y_te_r[in_b] >= conf_local_te.lower[in_b]) & (y_te_r[in_b] <= conf_local_te.upper[in_b])))

heading("90 % Split Conformal Rheology Surrogate Audit (n_test = 1500)")
print(f"Constant-width marginal coverage = {100.0 * cov_const_all:.2f} % | Bin range [{100.0 * cov_const_bins.min():.1f} %, {100.0 * cov_const_bins.max():.1f} %]")
print(f"Locally scaled marginal coverage = {100.0 * cov_local_all:.2f} % | Bin range [{100.0 * cov_local_bins.min():.1f} %, {100.0 * cov_local_bins.max():.1f} %]")

fig, (ax1, ax2) = plotting.figure(1, 2)

gdot_grid = 10.0**x_grid_r
ax1.fill_between(gdot_grid, conf_local_grid.lower, conf_local_grid.upper, color=plotting.COLORS["ice"], alpha=0.88, label="Locally scaled 90 % conformal")
ax1.plot(gdot_grid, conf_const_grid.lower, "--", color=plotting.COLORS["crimson"], lw=1.35, label="Constant-width 90 % conformal")
ax1.plot(gdot_grid, conf_const_grid.upper, "--", color=plotting.COLORS["crimson"], lw=1.35)
ax1.plot(gdot_grid, y_hat_grid, "-", color=plotting.COLORS["cobalt"], lw=1.7, label="Surrogate $\\\\hat\\\\tau(\\\\dot\\\\gamma)$")
ax1.plot(10.0 ** x_te_r[:180], y_te_r[:180], "o", color=plotting.COLORS["ink"], ms=2.8, alpha=0.55, label="Test rheometer runs")
ax1.set_xscale("log")
ax1.set_xlabel("Shear rate $\\\\dot\\\\gamma$ ($\\\\mathrm{s}^{-1}$)")
ax1.set_ylabel("Apparent shear stress $\\\\tau$ (kPa)")
ax1.legend(loc="upper left")
plotting.panel_label(ax1, "(a)", "Adaptive vs constant conformal bands")

ax2.plot(10.0**bin_centers, 100.0 * cov_const_bins, "s--", color=plotting.COLORS["crimson"], lw=1.6, label="Constant-width conformal")
ax2.plot(10.0**bin_centers, 100.0 * cov_local_bins, "o-", color=plotting.COLORS["cobalt"], lw=1.75, label="Locally scaled conformal")
ax2.axhline(90.0, color=plotting.COLORS["ink"], ls=":", lw=1.25, label="Target $90$ % coverage")
ax2.set_xscale("log")
ax2.set_ylim(68.0, 102.0)
ax2.set_xlabel("Shear-rate bin center $\\\\dot\\\\gamma$ ($\\\\mathrm{s}^{-1}$)")
ax2.set_ylabel("Empirical conditional coverage (%)")
ax2.legend(loc="lower left")
plotting.panel_label(ax2, "(b)", "Conditional coverage vs shear")
plt.show()

assert cov_const_all >= 0.87 and cov_local_all >= 0.87
assert (cov_local_bins.max() - cov_local_bins.min()) < 0.5 * (cov_const_bins.max() - cov_const_bins.min())"""
    ),
    md(
        """**How to Read Figure 12.2:**
- **Panel (a) — Heteroscedastic heavy-tailed melt-rheology prediction bands:** Both methods achieve $\\approx 92$ % *overall* marginal coverage across $1500$ independent Student $t_4$ test runs without assuming Gaussian residuals. However, the constant-width band (dashed crimson lines) is wastefully wide at low shear rates where $\\dot\\gamma < 1$ $\\mathrm{s}^{-1}$ holds and dangerously narrow at high shear rates where $\\dot\\gamma > 50$ $\\mathrm{s}^{-1}$ holds. The locally studentized conformal band (shaded ice envelope) narrows tightly where low-shear measurements are quiet and flares smoothly as high-shear slip scatter grows.
- **Panel (b) — Conditional coverage audit across five shear-rate decades:** Marginal coverage alone can mask local under-coverage: constant-width conformal over-covers at $98.7$ % in the quiet low-shear bin while dropping to $82.7$ % in the noisy high-shear bin. Normalizing nonconformity scores by the training-fitted spread predictor $\\hat s(\\dot\\gamma)$ holds conditional coverage tightly between $88.4$ % and $95.8$ % around the $90$ % target line across all five shear-rate regimes.

## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 12.1:</strong> Split conformal prediction guarantees $\\mathbb{P}(Y_{\\mathrm{new}} \\in \\hat C_{1-\\alpha}(X_{\\mathrm{new}})) \\ge 1 - \\alpha$ without any assumption on the model $\\hat\\mu(x)$ or noise distribution, relying solely on exchangeability of calibration and test pairs. Give a concrete chemical-plant scenario where exchangeability fails and explain the consequence.</summary>

If calibration data are collected during fresh-catalyst operation in January and test predictions are made after six months of catalyst coking or feedstock drift in July (covariate shift or temporal non-stationarity), $(X_{\\mathrm{new}}, Y_{\\mathrm{new}})$ is no longer exchangeable with the January calibration set. Calibration residuals then understate July prediction errors, causing empirical coverage to drop below $1 - \\alpha$ unless calibration scores are updated with a rolling online window or weighted by likelihood ratios.
</details>

<details>
<summary><strong>Question 12.2:</strong> Why does Barber et al.'s (2021) Jackknife+ center each candidate bound at its own leave-one-out prediction $\\hat\\mu_{-i}(x_{\\mathrm{new}}) \\pm R_i^{\\mathrm{LOO}}$ rather than centering around the full-sample fit $\\hat\\mu(x_{\\mathrm{new}}) \\pm \\hat q(R^{\\mathrm{LOO}})$?</summary>

When sample size $n$ is close to parameter count $p$ (or near an unstable interpolation threshold), the full-sample fit $\\hat\\mu(x_{\\mathrm{new}})$ can shift noticeably when a single training point $i$ is added or removed, breaking symmetry between in-sample and test-point perturbations and allowing ordinary Jackknife coverage to collapse toward $0$. Pairing each LOO residual $R_i^{\\mathrm{LOO}}$ directly with its own LOO predictor $\\hat\\mu_{-i}(x_{\\mathrm{new}})$ restores pairwise exchangeability between training point $i$ and the new test point.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["12_fdr_and_conformal_prediction"], 1))),
    md(
        """## References

1. **Benjamini, Y., & Hochberg, Y.** (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B (Methodological)*, **57**(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
2. **Benjamini, Y., & Yekutieli, D.** (2001). The control of the false discovery rate in multiple testing under dependency. *The Annals of Statistics*, **29**(4), 1165–1188. https://doi.org/10.1214/aos/1013699998
3. **Storey, J. D.** (2002). A direct approach to false discovery rates. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, **64**(3), 479–498. https://doi.org/10.1111/1467-9868.00346
4. **Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L.** (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association*, **113**(523), 1094–1111. https://doi.org/10.1080/01621459.2017.1307116
5. **Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J.** (2021). Predictive inference with the jackknife+. *The Annals of Statistics*, **49**(1), 486–507. https://doi.org/10.1214/20-AOS1965"""
    ),
]


# ============================================================================
# Chapter 13: Bayesian Inference and Zero-Failure Qualification
# ============================================================================
CHAPTERS_09_16["13_bayesian_reliability"] = [
    md(
        colab_badge("notebooks/13_bayesian_reliability.ipynb")
        + "\n\n"
        + """# 13 · Bayesian Inference and Zero-Failure Qualification

**Prerequisites:** [Volume I Ch. 03 (Confidence & Tolerance Bounds)](https://ktwyw.github.io/engstat/notebooks/confidence-and-tolerance-intervals), [Volume I Ch. 13 (Right-Censored Weibull Reliability)](https://ktwyw.github.io/engstat/notebooks/reliability), Bayes' rule, numerical quadrature | **Estimated Study Time:** 90 minutes

Suppose a hydrogen-station equipment team redesigns a 700-bar regulator valve or PEM electrolyzer membrane seal to achieve a target service life of $t_{\\mathrm{target}} = 2000$ hours with at least $90$ % reliability (meaning $B_{10} \\ge 2000$ h). Because each prototype test rig costs tens of thousands of dollars, engineering management allocates only $n = 6$ valves, runs all 6 rigs for $2400$ hours, and observes **zero failures**.

At that moment, purely frequentist two-parameter Weibull maximum likelihood breaks down completely. With $r = 0$ failures and 6 right-censored survivors at $t_i = 2400$ h, the Weibull log-likelihood reduces to $\\ell(\\beta, \\eta) = -6(2400 / \\eta)^{\\beta}$: sending $\\eta \\to \\infty$ drives $\\ell \\to 0$ for *any* value of the shape exponent $\\beta$, so the data alone cannot separate $\\beta$ from $\\eta$ or yield a finite Fisher information matrix. Yet decades of elastomer fatigue and creep testing on prior valve generations already establish wear-out physics with $\\beta \\approx 2.8$. Incorporating prior physical knowledge is not subjective guesswork here — it is the *only* mathematically coherent way to turn zero-failure survival hours into a falsifiable $B_{10}$ qualification bound, provided we audit how sensitive that bound is to uncertainty in $\\beta$.

### Learning Objectives

1. **Conceptual:** Formulate conjugate Beta–Binomial and Gamma–Poisson posterior updating, distinguish equal-tail credible intervals from minimum-width Highest Posterior Density (HPD) intervals on skewed zero-event posteriors, and explain why Weibull zero-failure data require prior shape information.
2. **Algorithmic:** Implement exact zero-failure **Weibayes** test-duration sizing, 1D HPD optimization, and deterministic 2D trapezoidal grid quadrature over $(\\ln\\beta, \\ln\\eta)$ in plain NumPy/SciPy.
3. **Verification:** Cross-check plain-NumPy implementations against `bayes.beta_binomial`, `bayes.weibayes_zero_failure`, and `bayes.bayesian_weibull_grid`, and conduct a prior-sensitivity audit on $B_{10}$ lower bounds across narrow versus wide lognormal shape priors."""
    ),
    setup_cell(
        [
            "from scipy import optimize, special, stats",
            "from engstat_adv import bayes",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### Conjugate Updating and Highest Posterior Density (HPD) Intervals

For binary pass/fail qualification observing $k$ defects in $n$ trials with defect probability $p$ under a $\\mathrm{Beta}(a_0, b_0)$ prior, or rare Poisson failure counts observing $k$ events over cumulative operating exposure $T$ under a $\\mathrm{Gamma}(s_0, r_0)$ rate prior, Bayes' theorem updates hyperparameters in closed form without numerical integration:

$$
p \\mid k, n \\sim \\mathrm{Beta}(a_0 + k,\\; b_0 + n - k), \\qquad
\\lambda \\mid k, T \\sim \\mathrm{Gamma}(s_0 + k,\\; r_0 + T).
$$

When $k = 0$ defects occur in $n$ units, the posterior density piles up monotonically against the boundary $p = 0$ (whenever $a_0 + k \\le 1$ holds) or skews sharply rightward. An equal-tail $100\\gamma$ % credible interval clips $(1 - \\gamma)/2$ mass from *both* ends — excluding $p = 0$ even though $p = 0$ has the highest posterior density in the entire support. By contrast, the **Highest Posterior Density (HPD)** interval $[\\theta_{\\mathrm{lo}}, \\theta_{\\mathrm{hi}}]$ minimizes interval length $\\theta_{\\mathrm{hi}} - \\theta_{\\mathrm{lo}}$ subject to $\\int_{\\theta_{\\mathrm{lo}}}^{\\theta_{\\mathrm{hi}}} \\pi(\\theta \\mid \\mathbf{y})\\mathrm{d}\\theta = \\gamma$, automatically anchoring at $0$ when the posterior mode sits at the boundary.

### Fixed-Shape Weibayes Zero-Failure Demonstration Plans

Suppose component lifetimes follow a two-parameter Weibull survival law $R(t) = \\exp[-(t/\\eta)^{\\beta}]$ where failure-mode physics fixes $\\beta$. Observing $n$ units surviving test duration $t_{\\mathrm{test}}$ with zero failures is equivalent to observing zero events in cumulative transformed Weibull exposure $W = \\sum_{i=1}^n t_i^{\\beta} = n t_{\\mathrm{test}}^{\\beta}$ under scale parameter $\\theta = \\eta^{\\beta}$ with likelihood $L(\\theta) = \\exp(-W / \\theta)$. Under the scale-invariant Jeffreys/flat limit on $\\theta^{-1}$ (which coincides exactly with the frequentist chi-square lower confidence bound at level $\\gamma$ here), the posterior for $\\psi = \\eta^{-\\beta}$ given $0$ failures is $\\mathrm{Exponential}(W)$, so $\\mathbb{P}(\\eta^{\\beta} \\ge \\eta_{\\mathrm{lo}}^{\\beta}) = \\gamma$ yields $\\eta_{\\mathrm{lo}}^{\\beta} = n t_{\\mathrm{test}}^{\\beta} / [-\\ln(1 - \\gamma)]$.

Requiring reliability at target mission life $t_{\\mathrm{target}}$ to meet $R(t_{\\mathrm{target}}) = \\exp[-(t_{\\mathrm{target}}/\\eta_{\\mathrm{lo}})^{\\beta}] \\ge R_0$ determines the required zero-failure test duration per unit. In the **Weibayes test-sizing formula** below, the numerator ${-\\ln(1 - \\gamma)}$ sets the statistical confidence demand, the denominator $n(-\\ln R_0)$ pools all $n$ test rigs against the allowable mission unreliability, and the exponent $1 / \\beta$ compresses required test hours strongly when wear-out $\\beta > 1$:

$$
t_{\\mathrm{test}} = t_{\\mathrm{target}}\\left[\\frac{-\\ln(1 - \\gamma)}{n\\,(-\\ln R_0)}\\right]^{1 / \\beta},
\\qquad
\\eta_{\\mathrm{lo}} = \\frac{t_{\\mathrm{target}}}{(-\\ln R_0)^{1 / \\beta}}.
$$

### Full Two-Parameter Joint Weibull Posterior over Log-Shape and Log-Scale

Fixing $\\beta$ to a single number ignores uncertainty in the wear-out exponent. Given failure/censoring times $t_1, \\dots, t_n$ with failure indicators $d_i \\in \\{0, 1\\}$ and $r = \\sum d_i$ observed failures, parameterizing in unconstrained log coordinates $(u, w) = (\\ln\\beta, \\ln\\eta)$ with independent Gaussian priors $u \\sim \\mathcal{N}(\\mu_u, \\sigma_u^2)$ (meaning $\\beta$ is lognormal) and $w \\sim \\mathcal{N}(\\mu_w, \\sigma_w^2)$ preserves positivity and yields the exact log-posterior density in $(u, w)$ measure:

$$
\\begin{aligned}
\\ln \\pi(u, w \\mid \\mathbf{t}, \\mathbf{d}) &= \\mathrm{const} + r u - r e^{u} w
{}+ (e^{u} - 1)\\sum_{d_i = 1}\\ln t_i - \\sum_{i=1}^{n} \\exp\\!\\bigl[e^{u}(\\ln t_i - w)\\bigr] \\\\
&\\quad {}- \\frac{(u - \\mu_u)^2}{2\\sigma_u^2} - \\frac{(w - \\mu_w)^2}{2\\sigma_w^2}.
\\end{aligned}
$$

Because $(u, w)$ is only two-dimensional, deterministic 2D trapezoidal quadrature on a $100 \\times 100$ grid normalizes $\\pi(u, w \\mid \\mathbf{t}, \\mathbf{d})$ in milliseconds with zero Monte Carlo sampling noise and yields exact posterior distributions for any functional such as $B_{10}(\\beta, \\eta) = \\eta(-\\ln 0.90)^{1/\\beta}$.

| Symbol | Meaning | Units |
|---|---|---|
| $\\gamma, R_0$ | Qualification confidence/credibility level and target mission reliability | dimensionless |
| $t_{\\mathrm{target}}, t_{\\mathrm{test}}$ | Required service life and zero-failure rig test duration per unit | hours or cycles |
| $\\beta, \\eta$ | Weibull wear-out shape exponent and characteristic life at the $63.2$ % failure quantile | dimensionless; hours |
| $B_{10}$ | Tenth-percentile life where $90$ % of units survive: $\\eta(-\\ln 0.90)^{1/\\beta}$ | hours |
| $u = \\ln\\beta, w = \\ln\\eta$ | Log-transformed Weibull parameters integrated by 2D trapezoidal quadrature | dimensionless; $\\ln(\\mathrm{h})$ |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

Let us verify the three core Bayesian reliability calculations in plain Python:

1. **Minimum-width HPD interval for unimodal Beta posteriors:** Whenever $a, b > 1$ hold for $\\mathrm{Beta}(a, b)$, minimize quantile span $F_{\\mathrm{Beta}}^{-1}(u + \\gamma) - F_{\\mathrm{Beta}}^{-1}(u)$ over lower tail mass $u \\in [0, 1 - \\gamma]$, where the optimum satisfies the equal-density condition $f_{\\mathrm{Beta}}(\\theta_{\\mathrm{lo}}) = f_{\\mathrm{Beta}}(\\theta_{\\mathrm{hi}})$.
2. **Exact Weibayes zero-failure duration:** Evaluate $t_{\\mathrm{test}}$ directly from `target_life * ((-np.log1p(-conf)) / (n * (-np.log(R0)))) ** (1.0 / beta)`.
3. **Log-sum-exp stabilized 2D trapezoidal quadrature:** Evaluate $\\ln\\pi(u, w) + \\ln W_{\\mathrm{trap}}$ on a 2D mesh, subtract `scipy.special.logsumexp` before exponentiating so `np.exp` never underflows or overflows, and integrate weighted quantiles of $B_{10}(u, w)$.

> **Common Pitfalls and Watch-Outs:**
> - **Directional sensitivity to assumed Weibull shape in zero-failure sizing:** Notice how $(t_{\\mathrm{test}} / t_{\\mathrm{target}})^{\\beta} = [-\\ln(1-\\gamma)] / [n(-\\ln R_0)]$. When few units are available so $t_{\\mathrm{test}} > t_{\\mathrm{target}}$ (accelerated time extension), assuming an overly high $\\beta$ *reduces* required test hours and can pass weak hardware if actual $\\beta$ is smaller. Conversely, if many units are tested for a short duration $t_{\\mathrm{test}} < t_{\\mathrm{target}}$, assuming an overly high $\\beta$ is conservative, while assuming $\\beta = 1$ exponentially over-credits short survival. Always match $\\beta$ to verified failure physics and run a 2D prior-sensitivity check.
> - **Double-counting the log-parameter Jacobian on grid posteriors:** A lognormal prior density $p(\\beta)\\mathrm{d}\\beta$ equals a Gaussian density $\\mathcal{N}(u; \\mu_u, \\sigma_u^2)\\mathrm{d}u$ directly in $u = \\ln\\beta$ without an extra $+u$ Jacobian term; adding $+u$ twice shifts the prior mean upward."""
    ),
    code(
        """# 1. Plain-SciPy minimum-width 95 % HPD interval on Beta(2, 16) vs bayes.beta_binomial
a_post, b_post, conf_lvl = 2.0, 16.0, 0.95
alpha_tail = 1.0 - conf_lvl
opt_hpd = optimize.minimize_scalar(
    lambda u: float(stats.beta.ppf(u + conf_lvl, a_post, b_post) - stats.beta.ppf(u, a_post, b_post)),
    bounds=(0.0, alpha_tail),
    method="bounded",
    options={"xatol": 1e-14},
)
hpd_manual = (
    float(stats.beta.ppf(opt_hpd.x, a_post, b_post)),
    float(stats.beta.ppf(opt_hpd.x + conf_lvl, a_post, b_post)),
)
bb_pkg = bayes.beta_binomial(successes=1, n=16, prior_a=1.0, prior_b=1.0, conf=conf_lvl)

# 2. Plain-NumPy Weibayes zero-failure plan (n=6 valves, target=2000 h, R0=0.90, conf=0.95, beta=2.8)
n_valves, t_targ, beta_wb, r_targ = 6, 2000.0, 2.8, 0.90
eta_lo_manual = t_targ / ((-np.log(r_targ)) ** (1.0 / beta_wb))
t_req_manual = t_targ * ((-np.log1p(-conf_lvl) / (n_valves * (-np.log(r_targ)))) ** (1.0 / beta_wb))
wb_pkg = bayes.weibayes_zero_failure(n_valves, t_targ, beta=beta_wb, reliability_target=r_targ, conf=conf_lvl)

# 3. Plain-NumPy 2D trapezoidal grid posterior on 6 valves surviving 2400 h (0 failures)
t_surv = np.full(6, 2400.0)
d_surv = np.zeros(6, dtype=bool)
b_mean, b_sd = 2.8, 0.35
le_mean, le_sd = float(np.log(7500.0)), 0.80
sig_u = float(np.sqrt(np.log1p((b_sd / b_mean) ** 2)))
mu_u = float(np.log(b_mean) - 0.5 * sig_u**2)

u_g = np.linspace(mu_u - 5.5 * sig_u, mu_u + 5.5 * sig_u, 110)
w_g = np.linspace(le_mean - 5.5 * le_sd, le_mean + 5.5 * le_sd, 110)
beta_g, eta_g = np.exp(u_g), np.exp(w_g)

ll_2d = -np.sum(
    np.exp(np.clip(beta_g[:, None, None] * (np.log(t_surv)[None, None, :] - w_g[None, :, None]), -700, 700)),
    axis=2,
)
lp_2d = -0.5 * ((u_g[:, None] - mu_u) / sig_u) ** 2 - 0.5 * ((w_g[None, :] - le_mean) / le_sd) ** 2
trap = np.ones(110)
trap[[0, -1]] = 0.5
log_w = ll_2d + lp_2d + np.log(trap[:, None] * trap[None, :])
post_manual = np.exp(log_w - special.logsumexp(log_w))
beta_mean_manual = float(np.sum(beta_g * np.sum(post_manual, axis=1)))

grid_pkg = bayes.bayesian_weibull_grid(
    t_surv, d_surv, beta_prior_mean=b_mean, beta_prior_sd=b_sd, log_eta_prior_mean=le_mean, log_eta_prior_sd=le_sd, grid_size=110
)

heading("Plain-NumPy Bayesian Calculations vs engstat_adv.bayes")
print(f"Beta(2,16) HPD   : manual = [{hpd_manual[0]:.6f}, {hpd_manual[1]:.6f}] vs pkg = [{bb_pkg.ci_hpd[0]:.6f}, {bb_pkg.ci_hpd[1]:.6f}]")
print(f"Weibayes t_req   : manual = {t_req_manual:.3f} h vs pkg = {wb_pkg.required_test_time:.3f} h")
print(f"2D Grid E[beta]  : manual = {beta_mean_manual:.5f} vs pkg = {grid_pkg.beta_mean:.5f}")

assert np.allclose(hpd_manual, bb_pkg.ci_hpd, rtol=1e-7, atol=1e-7)
assert np.isclose(t_req_manual, wb_pkg.required_test_time, rtol=1e-12)
assert np.isclose(eta_lo_manual, wb_pkg.eta_lower_bound, rtol=1e-12)
assert np.isclose(beta_mean_manual, grid_pkg.beta_mean, rtol=2e-3)"""
    ),
    md(
        """## Case Study 1: Planning a Zero-Failure Qualification Test and Skewed Credible Intervals

Before committing test rigs to the hydrogen laboratory, engineers must trade off prototype unit count $n$ against required zero-failure test duration $t_{\\mathrm{test}}$ to demonstrate $R(2000\\text{ h}) \\ge 0.90$ at $95$ % confidence. Panel (a) maps this hardware-versus-hours trade-off across four physical failure regimes spanning $\\beta \\in \\{1.0, 2.0, 2.8, 3.5\\}$, while Panel (b) illustrates why HPD credible intervals outperform equal-tail intervals on small-sample pass/fail qualification."""
    ),
    code(
        """n_grid = np.arange(2, 25)
betas_plan = [
    (1.0, "Random shocks ($\\\\beta = 1.0$)"),
    (2.0, "Moderate wear ($\\\\beta = 2.0$)"),
    (2.8, "Elastomer fatigue ($\\\\beta = 2.8$)"),
    (3.5, "Rapid embrittlement ($\\\\beta = 3.5$)"),
]

fig, (ax1, ax2) = plotting.figure(1, 2)
cols_b = plotting.palette(4)

for (b_val, lbl), col in zip(betas_plan, cols_b):
    t_reqs = np.array(
        [bayes.weibayes_zero_failure(int(nv), 2000.0, beta=b_val, reliability_target=0.90, conf=0.95).required_test_time for nv in n_grid]
    )
    ax1.plot(n_grid, t_reqs / 1000.0, "o-", color=col, ms=3.3, lw=1.6, label=lbl)

ax1.axhline(2.4, color=plotting.COLORS["ink"], ls="--", lw=1.2, label="Lab budget ($2400$ h)")
ax1.set_yscale("log")
ax1.set_xlabel("Zero-failure test units $n$ (-)")
ax1.set_ylabel("Required test duration $t_{\\\\mathrm{test}}$ ($10^3$ h)")
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "Weibayes duration vs units")

# Panel (b): Skewed Beta(1.5, 14.5) posterior showing HPD vs equal-tail 95 % credible interval
post_skew = bayes.beta_binomial(successes=1, n=14, prior_a=0.5, prior_b=0.5, conf=0.95)
p_grid = np.linspace(1e-4, 0.42, 400)
pdf_p = post_skew.pdf(p_grid)
lo_eq, hi_eq = post_skew.ci_equal_tail
lo_hp, hi_hp = post_skew.ci_hpd

ax2.plot(100.0 * p_grid, pdf_p, "-", color=plotting.COLORS["cobalt"], lw=1.85, label="Posterior $\\\\mathrm{Beta}(1.5, 14.5)$")
ax2.axvspan(100.0 * lo_hp, 100.0 * hi_hp, color=plotting.COLORS["ice"], alpha=0.80, label=f"95 % HPD [{100*lo_hp:.2f}, {100*hi_hp:.1f}] %")
ax2.axvline(100.0 * lo_eq, color=plotting.COLORS["crimson"], ls="--", lw=1.35, label=f"Equal-tail [{100*lo_eq:.2f}, {100*hi_eq:.1f}] %")
ax2.axvline(100.0 * hi_eq, color=plotting.COLORS["crimson"], ls="--", lw=1.35)
ax2.axhline(post_skew.pdf(lo_hp), color=plotting.COLORS["muted"], ls=":", lw=1.1, label="Equal-density HPD level")
ax2.set_xlabel("Component defect probability $p$ (%)")
ax2.set_ylabel("Posterior density (-)")
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "Shortest HPD vs equal-tail CI")
plt.show()

# Verify that at beta = 2.8, n = 6 requires 3486 h whereas n = 18 fits inside 2400 h
assert bayes.weibayes_zero_failure(6, 2000.0, beta=2.8).required_test_time > 3400.0
assert bayes.weibayes_zero_failure(18, 2000.0, beta=2.8).required_test_time < 2400.0"""
    ),
    md(
        """**How to Read Figure 13.1:**
- **Panel (a) — Exact Weibayes zero-failure demonstration curves:** Under pure memoryless exponential shocks where $\\beta = 1.0$ (indigo), demonstrating $R(2000\\text{ h}) \\ge 0.90$ at $95$ % confidence with $n = 6$ valves would require $9475$ hours (more than one full year) of continuous rig time. When verified elastomer wear-out physics establishes $\\beta = 2.8$ (coral), required zero-failure duration drops to $3486$ hours for $n = 6$ units, and crosses below the $2400$ hour test-stand window (dashed black line) once $n \\ge 18$ units survive without failure.
- **Panel (b) — Exact HPD versus equal-tail credible intervals on a right-skewed Jeffreys posterior:** Observing $1$ defect in $14$ prototypes under Jeffreys' $\\mathrm{Beta}(0.5, 0.5)$ prior yields $\\mathrm{Beta}(1.5, 14.5)$. Because the density is strongly right-skewed, the minimum-width 95 % HPD region (shaded ice band from $0.02$ % to $24.8$ %, where the horizontal dotted line marks $f(\\theta_{\\mathrm{lo}}) = f(\\theta_{\\mathrm{hi}})$ equality) is noticeably shorter and tighter on the upper risk bound than the symmetric-tail interval (dashed crimson lines from $0.78$ % to $28.8$ %).

## Case Study 2: Joint 2D Posterior Contours and Prior-Sensitivity Audit on Zero-Failure Valve Data

What can we claim if only $n = 6$ valves were tested for $2400$ hours with $0$ failures (plus, for comparison, a companion rig run where 1 early fatigue failure occurred at $2250$ h while 5 survived $2400$ h)? Using `bayes.bayesian_weibull_grid`, we map the joint $(\\beta, \\eta)$ posterior surface and audit how the posterior median and lower $2.5$ % credible bound of $B_{10}$ shift as prior uncertainty $\\mathrm{SD}(\\beta)$ widens from tight (at $0.20$ units) to vague (at $1.15$ units)."""
    ),
    code(
        """le_m, le_s = float(np.log(7200.0)), 0.75
post_0fail = bayes.bayesian_weibull_grid(
    t_surv, d_surv, beta_prior_mean=2.8, beta_prior_sd=0.45, log_eta_prior_mean=le_m, log_eta_prior_sd=le_s, grid_size=120
)
t_1fail = np.array([2250.0, 2400.0, 2400.0, 2400.0, 2400.0, 2400.0])
d_1fail = np.array([True, False, False, False, False, False])
post_1fail = bayes.bayesian_weibull_grid(
    t_1fail, d_1fail, beta_prior_mean=2.8, beta_prior_sd=0.45, log_eta_prior_mean=le_m, log_eta_prior_sd=le_s, grid_size=120
)

sd_sweep = np.linspace(0.15, 1.15, 11)
b10_med_0, b10_lo_0, b10_hi_0 = [], [], []
b10_med_1, b10_lo_1 = [], []
for sdb in sd_sweep:
    p0 = bayes.bayesian_weibull_grid(t_surv, d_surv, beta_prior_mean=2.8, beta_prior_sd=float(sdb), log_eta_prior_mean=le_m, log_eta_prior_sd=le_s, grid_size=90)
    p1 = bayes.bayesian_weibull_grid(t_1fail, d_1fail, beta_prior_mean=2.8, beta_prior_sd=float(sdb), log_eta_prior_mean=le_m, log_eta_prior_sd=le_s, grid_size=90)
    b10_med_0.append(p0.b10_median)
    b10_lo_0.append(p0.b10_ci[0])
    b10_hi_0.append(p0.b10_ci[1])
    b10_med_1.append(p1.b10_median)
    b10_lo_1.append(p1.b10_ci[0])

heading("2D Weibull Posterior Summary: 0 Failures vs 1 Failure in 6 Valves at 2400 h")
print("Zero failures (6 x 2400 h censored):")
print(post_0fail.summary())
print("One failure at 2250 h + 5 x 2400 h censored:")
print(post_1fail.summary())

fig, (ax1, ax2) = plotting.figure(1, 2)

ETA_K, BETA_G = np.meshgrid(post_0fail.eta_grid / 1000.0, post_0fail.beta_grid)
Z0 = post_0fail.posterior_2d / post_0fail.posterior_2d.max()
ETA_K1, BETA_G1 = np.meshgrid(post_1fail.eta_grid / 1000.0, post_1fail.beta_grid)
Z1 = post_1fail.posterior_2d / post_1fail.posterior_2d.max()

ax1.contourf(ETA_K, BETA_G, Z0, levels=[0.10, 0.35, 0.65, 1.0], colors=[plotting.COLORS["ice"], plotting.COLORS["sky"], plotting.COLORS["cerulean"]], alpha=0.80)
ax1.contour(ETA_K, BETA_G, Z0, levels=[0.15, 0.50], colors=[plotting.COLORS["cobalt"]], linewidths=1.35)
ax1.contour(ETA_K1, BETA_G1, Z1, levels=[0.15, 0.50], colors=[plotting.COLORS["crimson"]], linestyles="--", linewidths=1.45)
ax1.plot([], [], "-", color=plotting.COLORS["cobalt"], lw=1.4, label="0 failures ($6\\\\times 2400$ h)")
ax1.plot([], [], "--", color=plotting.COLORS["crimson"], lw=1.4, label="1 failure ($2250$ h) + 5 surv.")
ax1.set_xscale("log")
ax1.set_xlim(2.0, 32.0)
ax1.set_xticks([2, 4, 8, 16, 32])
ax1.xaxis.set_major_formatter(plt.ScalarFormatter())
ax1.xaxis.set_minor_formatter(plt.NullFormatter())
ax1.set_ylim(1.4, 4.7)
ax1.set_xlabel("Characteristic life $\\\\eta$ ($10^3$ h, log scale)")
ax1.set_ylabel("Weibull wear-out shape $\\\\beta$ (-)")
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "Joint 2D Weibull contours")

ax2.plot(sd_sweep, np.array(b10_med_0) / 1000.0, "o-", color=plotting.COLORS["cobalt"], lw=1.7, label="0-fail median $B_{10}$")
ax2.plot(sd_sweep, np.array(b10_lo_0) / 1000.0, "s--", color=plotting.COLORS["cerulean"], lw=1.5, label="0-fail 2.5 % lower $B_{10}$")
ax2.plot(sd_sweep, np.array(b10_med_1) / 1000.0, "o-", color=plotting.COLORS["crimson"], lw=1.7, label="1-fail median $B_{10}$")
ax2.plot(sd_sweep, np.array(b10_lo_1) / 1000.0, "s--", color=plotting.COLORS["coral"], lw=1.5, label="1-fail 2.5 % lower $B_{10}$")
ax2.axhline(2.0, color=plotting.COLORS["ink"], ls=":", lw=1.2, label="Target $B_{10} = 2000$ h")
ax2.set_ylim(0.8, 6.5)
ax2.set_xlabel("Prior shape uncertainty $\\\\mathrm{SD}(\\\\beta)$ (-)")
ax2.set_ylabel("Posterior $B_{10}$ life ($10^3$ h)")
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "Prior sensitivity of $B_{10}$")
plt.show()

assert post_0fail.b10_median > post_1fail.b10_median
assert b10_lo_0[-1] < b10_lo_0[0]"""
    ),
    md(
        """**How to Read Figure 13.2:**
- **Panel (a) — Deterministic 2D quadrature Weibull posterior contours:** With $0$ failures across $6 \\times 2400$ h (shaded blue and solid cobalt $15$ % and $50$ % peak-density contours), the likelihood truncates small values of $\\eta < 2500$ h sharply on the left — where at least one failure would almost certainly have occurred — while leaning on the prior on the right with $\\eta_{\\mathrm{med}} = 10.16 \\times 10^3$ h and $B_{10,\\mathrm{med}} = 4.51 \\times 10^3$ h. Observing even a single failure at $2250$ h (dashed crimson contours) immediately pins the upper scale tail inward to $\\eta_{\\mathrm{med}} = 5.47 \\times 10^3$ h and $B_{10,\\mathrm{med}} = 2.41 \\times 10^3$ h.
- **Panel (b) — Prior-sensitivity audit across widening shape prior standard deviation:** Across $\\mathrm{SD}(\\beta) \\in [0.15, 1.15]$, while the posterior median $B_{10}$ stays steady near $4.5 \\times 10^3$ h (0 failures) and $2.4 \\times 10^3$ h (1 failure), widening prior shape uncertainty allows smaller $\\beta$ trajectories into the lower tail, pulling the conservative $2.5$ % lower $B_{10}$ bound downward below the $2000$ h target line. Notice that $6 \\times 2400$ h zero-failure survival falls slightly short of placing the $2.5$ % lower bound above the $2000$ h dotted line — consistent with Figure 13.1(a), which showed $3486$ h per unit is required when $n = 6$.

## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 13.1:</strong> When testing discrete single-shot safety devices (such as rupture discs) with zero observed failures in $n$ trials under a flat $\\mathrm{Beta}(1, 1)$ prior, show that the 95 % Bayesian HPD upper bound on defect probability $p$ satisfies $p_{\\mathrm{hi}} \\approx 3 / (n + 1)$.</summary>

With $k = 0$ defects under $\\mathrm{Beta}(1, 1)$, the posterior is $\\mathrm{Beta}(1, n + 1)$ with monotonically decreasing density $f(p) = (n + 1)(1 - p)^n$ on $[0, 1]$. Because $f(p)$ peaks at $p = 0$, the 95 % HPD interval starts at $p_{\\mathrm{lo}} = 0$ and ends where $F(p_{\\mathrm{hi}}) = 1 - (1 - p_{\\mathrm{hi}})^{n+1} = 0.95$, giving $p_{\\mathrm{hi}} = 1 - 0.05^{1/(n+1)} \\approx (-\\ln 0.05)/(n + 1) = 2.996 / (n + 1) \\approx 3 / (n + 1)$.
</details>

<details>
<summary><strong>Question 13.2:</strong> In Case Study 2, we placed a weakly informative proper Gaussian prior on $w = \\ln\\eta$. What happens to the 2D posterior integral if one instead uses an improper flat prior $\\pi(w) \\propto 1$ over $w \\in (-\\infty, +\\infty)$ when $r = 0$ failures are observed?</summary>

When $r = 0$, the Weibull likelihood $\\exp[-\\sum_i (t_i / e^w)^{\\beta}]$ approaches $1$ rather than $0$ as $w = \\ln\\eta \\to +\\infty$. Multiplying a likelihood that asymptotes to $1$ by a non-integrable flat prior $\\pi(w) = 1$ yields $\\int^{+\\infty} 1\\mathrm{d}w = \\infty$ — an **improper posterior** that assigns $100$ % of its mass to infinite lifetime. Zero-failure Bayesian inference with unknown scale always requires either a proper upper-bounded/lognormal scale prior (grounded in physical degradation limits) or a lower-confidence likelihood pivotal bound as in Weibayes sizing.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["13_bayesian_reliability"], 1))),
    md(
        """## References

1. **Meeker, W. Q., Escobar, L. A., & Pascual, F. G.** (2022). *Statistical Methods for Reliability Data* (2nd ed., Ch. 10 & Ch. 14: Bayesian Reliability Methods and Demonstration Plans). Wiley. ISBN 978-1-118-11545-9.
2. **Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B.** (2013). *Bayesian Data Analysis* (3rd ed.). Chapman & Hall/CRC. https://doi.org/10.1201/b16018
3. **Nelson, W. B.** (1985). Weibull analysis of reliability data with few or no failures. *Journal of Quality Technology*, **17**(3), 140–146. https://doi.org/10.1080/00224065.1985.11978953"""
    ),
]

# ============================================================================
# Chapter 14: MCMC Physical Calibration and Identifiability Ridges
# ============================================================================
CHAPTERS_09_16["14_mcmc_physical_calibration"] = [
    md(
        colab_badge("notebooks/14_mcmc_physical_calibration.ipynb")
        + "\n\n"
        + """# 14 · MCMC Physical Calibration and Identifiability Ridges

**Prerequisites:** [Volume I Ch. 08 (Nonlinear Curve Fitting & Kinetics)](https://ktwyw.github.io/engstat/notebooks/calibration-and-nonlinear), [Volume I Ch. 14 (Monte Carlo Uncertainty Propagation)](https://ktwyw.github.io/engstat/notebooks/measurement-uncertainty), Chapter 13 (Bayes' theorem), Markov chains | **Estimated Study Time:** 95 minutes

When chemical and materials engineers fit nonlinear mechanistic ODE or algebraic models — consecutive catalytic kinetics $A \\xrightarrow{k_1} B \\xrightarrow{k_2} C$, multi-mode Prony viscoelastic relaxation spectra $G(t) = \\sum_m G_m e^{-t/\\tau_m}$, or asymptotic biochemical oxygen demand $y(t) = b_1(1 - e^{-b_2 t})$ (`nist_boxbod`) — `scipy.optimize.curve_fit` returns a point estimate $\\hat{\\boldsymbol{\\theta}}$ and a symmetric covariance matrix $\\hat\\sigma^2 (\\mathbf{J}^{\\mathsf{T}}\\mathbf{J})^{-1}$ linearized at the peak.

That local Gaussian error ellipse fails whenever parameters trade off nonlinearly. In saturation kinetics, raising asymptote $b_1$ while lowering rate constant $b_2$ leaves early-time predictions almost unchanged, bending the true likelihood surface into an asymmetric banana ridge. Worse still, in consecutive reactions $A \\xrightarrow{k_1} B \\xrightarrow{k_2} C$ measured through intermediate concentration $C_B(t)$ when $k_1$ and $k_2$ have similar magnitudes, the joint posterior bends into a curved, non-elliptical boomerang where local $(\\mathbf{J}^{\\mathsf{T}}\\mathbf{J})^{-1}$ ellipses slice across low-probability valleys or spill directly into unphysical negative rate constants $k < 0$. Beyond three or four parameters, deterministic grid quadrature (Chapter 13) scales exponentially as $G^d$, making **Markov chain Monte Carlo (MCMC)** the workhorse for exact finite-sample uncertainty propagation.

### Learning Objectives

1. **Conceptual:** Explain why nonlinear parameter trade-offs create curved non-Gaussian identifiability ridges, why naive isotropic Random-Walk Metropolis stalls along narrow tilted valleys, and how affine-invariant stretch moves and Hamiltonian Monte Carlo (HMC) overcome poor conditioning.
2. **Algorithmic:** Implement Goodman & Weare's two-subensemble affine-invariant stretch move and Vehtari's split-chain $\\hat R$ diagnostic in plain NumPy.
3. **Verification:** Cross-check plain-NumPy split $\\hat R$ and ensemble sampling against `mcmc.split_rhat`, `mcmc.ess_mcmc`, `mcmc.ensemble_sampler`, and `mcmc.hmc` on the archival NIST `nist_boxbod` benchmark achieving $\\hat R < 1.03$ and $\\mathrm{ESS} > 400$, and map the curved identifiability ridge of consecutive $A \\to B \\to C$ reaction kinetics."""
    ),
    setup_cell(
        [
            "from scipy import optimize",
            "from engstat_adv import datasets, mcmc",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### Target Posterior Geometry and Why Isotropic Proposals Stall

Given experimental measurements $\\mathbf{y} = (y_1, \\dots, y_n)^{\\mathsf{T}}$ of a physical forward model $\\mathbf{f}(\\boldsymbol{\\theta})$ for $\\boldsymbol{\\theta} \\in \\mathbb{R}^d$ under independent Gaussian sensor noise $\\sigma$ and prior $\\pi_0(\\boldsymbol{\\theta})$, MCMC explores the unnormalized log-posterior density without ever evaluating the intractable $d$ dimensional normalizing constant:

$$
\\ln \\pi(\\boldsymbol{\\theta} \\mid \\mathbf{y})
= -\\frac{1}{2\\sigma^2}\\sum_{i=1}^{n} \\bigl[y_i - f_i(\\boldsymbol{\\theta})\\bigr]^2
{}+ \\ln \\pi_0(\\boldsymbol{\\theta}).
$$

When $\\boldsymbol{\\theta}$ has wildly different physical units (for example, $b_1 \\sim 214$ mg/L versus $b_2 \\sim 0.55$ per day) or strong diagonal correlation along a curved ridge, an unscaled isotropic Random-Walk Metropolis proposal $\\boldsymbol{\\theta}' = \\boldsymbol{\\theta} + \\epsilon\\mathbf{z}$ faces a dilemma: a large step $\\epsilon$ jumps off the narrow ridge wall and is rejected $> 98$ % of the time, whereas a tiny step $\\epsilon$ crawls along the ridge by diffusive random walk requiring $O(\\kappa^2)$ evaluations.

### Goodman–Weare Affine-Invariant Stretch Moves and Leapfrog HMC

Goodman & Weare (2010) eliminated manual covariance tuning in low-to-moderate dimensions where $d \\lesssim 15$ by evolving an ensemble of $K$ parallel walkers partitioned into two disjoint sub-ensembles. To update active walker $\\boldsymbol{\\theta}\\mathstrut_k$, we pick a random complementary walker $\\boldsymbol{\\theta}\\mathstrut_j$ from the *other* sub-ensemble and propose a **stretch move** along the chord connecting them:

$$
\\begin{aligned}
\\boldsymbol{\\theta}'_k &= \\boldsymbol{\\theta}_j + Z\\,(\\boldsymbol{\\theta}_k - \\boldsymbol{\\theta}_j), \\\\
Z &= \\frac{[(a - 1)U + 1]^2}{a},\\; U \\sim \\mathrm{Uniform}(0, 1),
\\end{aligned}
$$

which draws stretch factor $Z \\in [1/a, a]$ (typically with $a = 2$ default) from the symmetric density $g(z) \\propto z^{-1/2}$ satisfying $g(1/z) = z g(z)$. In $d$ dimensions, stretching radial volume around $\\boldsymbol{\\theta}\\mathstrut_j$ introduces Jacobian factor $Z^{d-1}$ into the Metropolis–Hastings acceptance probability:

$$
\\begin{aligned}
\\alpha(\\boldsymbol{\\theta}_k \\to \\boldsymbol{\\theta}'_k)
&= \\min\\!\\Bigl(1,\\; Z^{d - 1}
\\exp\\!\\bigl[\\ln\\pi(\\boldsymbol{\\theta}'_k \\mid \\mathbf{y})
{}- \\ln\\pi(\\boldsymbol{\\theta}_k \\mid \\mathbf{y})\\bigr]\\Bigr).
\\end{aligned}
$$

Because walker chords automatically align with any invertible affine rescaling or rotation $\\tilde{\\boldsymbol{\\theta}} = \\mathbf{A}\\boldsymbol{\\theta} + \\mathbf{b}$, acceptance rate and mixing speed are completely invariant to parameter units and linear correlation. For higher-dimensional differentiable models, **Hamiltonian Monte Carlo (HMC)** (Neal 2011; `mcmc.hmc`) augments $\\boldsymbol{\\theta}$ with auxiliary momentum $\\mathbf{p} \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{M})$ and integrates symplectic leapfrog trajectories driven by $\\nabla_{\\boldsymbol{\\theta}}\\ln\\pi(\\boldsymbol{\\theta} \\mid \\mathbf{y})$, surfing long distances coherently along curved energy contours.

### Falsifiable Convergence Diagnostics: Split R-hat and Effective Sample Size

A raw trace plot that looks steady over a short window can still reflect chains trapped in different local basins or drifting slowly. Following Gelman et al. (2013) and Vehtari et al. (2021), we split each of $M$ post-burn-in chains of even length $2N$ in half to form $2M$ sub-chains of length $N$, detecting both between-chain disagreement *and* within-chain non-stationarity.

In the **split R-hat diagnostic** below, the numerator $\\widehat{\\mathrm{Var}}^+(\\theta) = \\frac{N - 1}{N}W + \\frac{1}{N}B$ pools mean within-subchain variance $W$ with between-subchain mean variance $B / N$, while the denominator $W$ measures local variance inside individual subchains:

$$
\\hat R = \\sqrt{\\frac{\\frac{N - 1}{N}\\,W + \\frac{1}{N}\\,B}{W}}, \\qquad
W = \\frac{1}{2M}\\sum_{m=1}^{2M} s_m^2, \\qquad
B = \\frac{N}{2M - 1}\\sum_{m=1}^{2M}(\\bar\\theta_m - \\bar\\theta_{\\bullet})^2.
$$

When all chains mix stationarily across the same posterior, $B \\approx W$ and $\\hat R \\to 1.00$; any $\\hat R > 1.05$ signals incomplete mixing. Because successive Markov states are positively autocorrelated at lags $k \\ge 1$, Geyer's initial-positive-sequence **Effective Sample Size** $\\mathrm{ESS} = M_{\\mathrm{tot}} / \\bigl(-1 + 2\\sum_{k \\ge 0}(\\hat\\rho_{2k} + \\hat\\rho_{2k+1})\\mathstrut_+\\bigr)$ counts the equivalent number of independent posterior draws (targeting $\\mathrm{ESS} > 300\\text{–}400$ for stable $95$ % credible bounds).

| Symbol | Meaning | Units |
|---|---|---|
| $\\boldsymbol{\\theta}, \\ln\\pi(\\boldsymbol{\\theta} \\mid \\mathbf{y})$ | Physical parameter vector in $\\mathbb{R}^d$ and unnormalized log-posterior density | physical units; dimensionless |
| $K, a, Z$ | Even number of ensemble walkers, stretch scale such as $a = 2$, and random stretch factor | count; dimensionless |
| $W, B$ | Mean within-subchain sample variance and scaled between-subchain variance | $(\\text{unit of } \\theta)^2$ |
| $\\hat R$ | Split-chain potential scale reduction factor, converged when $\\hat R < 1.03\\text{–}1.05$ holds | dimensionless |
| $\\mathrm{ESS}$ | Autocorrelation-adjusted effective independent posterior draw count | effective draws |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

Let us implement a complete two-subensemble Goodman–Weare stretch sampler and Vehtari's split $\\hat R$ in ~25 lines of plain NumPy and cross-check both against `engstat_adv.mcmc`:

1. **Two-subensemble split update:** Partition $K$ walkers into `idx_a = 0..K/2 - 1` and `idx_b = K/2..K - 1`. Update all walkers in `idx_a` simultaneously using random anchor walkers drawn only from `idx_b` (preserving detailed balance, because anchor positions do not depend on the active walkers being moved), then swap roles.
2. **Radial stretch volume Jacobian:** Include `(d - 1) * np.log(z)` in `log_acc`; omitting $(d - 1)\\ln Z$ biases radial spread whenever $d \\ge 2$.
3. **Split-chain variance ratio:** Halve the `n_draws` axis of shape `(n_chains, n_draws, n_dim)`, stack into `(2 * n_chains, n_draws // 2, n_dim)`, and evaluate $\\sqrt{[((N - 1)/N)W + B/N] / W}$.

> **Common Pitfalls and Watch-Outs:**
> - **Updating an active walker against any random walker in the full array at once:** Vectorizing a stretch step by picking anchors from the *same* active batch violates Markov reversibility; always alternate disjoint half-ensembles.
> - **Adapting Metropolis step covariance after burn-in:** Continually adapting proposal covariance using full sample history destroys the Markov property unless adaptation decays to zero or freezes strictly at the end of burn-in (as enforced in `mcmc.metropolis` and `mcmc.hmc`).
> - **Initializing all ensemble walkers at an identical point:** If $\\boldsymbol{\\theta}\\mathstrut_k - \\boldsymbol{\\theta}\\mathstrut_j = \\mathbf{0}$, stretch moves multiply zero by $Z$ and never move; always initialize walkers in a small dispersed ball of finite log-posterior around $\\boldsymbol{\\theta}\\mathstrut_0$."""
    ),
    code(
        """# Test target: strongly correlated 100:1 scale-disparate bivariate posterior
mu_true = np.array([210.0, 0.55])
cov_true = np.array([[225.0, -0.95], [-0.95, 0.0064]])
prec_true = np.linalg.inv(cov_true)
lp_biv = lambda th: -0.5 * float((th - mu_true) @ prec_true @ (th - mu_true))


def plain_stretch_mcmc(log_prob_fn, th0: np.ndarray, n_walkers: int = 12, n_steps: int = 1600, burn: int = 400, a: float = 2.0, seed: int = 14):
    rng = np.random.default_rng(seed)
    d = th0.size
    half = n_walkers // 2
    walkers = th0[None, :] + rng.normal(0.0, 1.0, size=(n_walkers, d)) * np.array([2.0, 0.02])
    lps = np.array([log_prob_fn(w) for w in walkers], dtype=float)
    chains = np.empty((n_walkers, n_steps, d), dtype=float)

    for step in range(burn + n_steps):
        for act, comp in ((np.arange(half), np.arange(half, n_walkers)), (np.arange(half, n_walkers), np.arange(half))):
            u = rng.uniform(size=half)
            z = (((a - 1.0) * u + 1.0) ** 2) / a
            anchors = walkers[comp[rng.integers(0, half, size=half)]]
            props = anchors + z[:, None] * (walkers[act] - anchors)
            lp_p = np.array([log_prob_fn(p) for p in props], dtype=float)
            acc = np.log(rng.uniform(size=half)) < ((d - 1.0) * np.log(z) + lp_p - lps[act])
            walkers[act[acc]] = props[acc]
            lps[act[acc]] = lp_p[acc]
        if step >= burn:
            chains[:, step - burn, :] = walkers
    return chains


def plain_split_rhat(chains: np.ndarray) -> np.ndarray:
    half_n = chains.shape[1] // 2
    split = np.concatenate([chains[:, :half_n, :], chains[:, half_n : 2 * half_n, :]], axis=0)
    W = np.mean(np.var(split, axis=1, ddof=1), axis=0)
    B = half_n * np.var(np.mean(split, axis=1), axis=0, ddof=1)
    return np.sqrt((((half_n - 1.0) / half_n) * W + B / half_n) / W)


chains_manual = plain_stretch_mcmc(lp_biv, mu_true)
rhat_manual = plain_split_rhat(chains_manual)
rhat_pkg_check = mcmc.split_rhat(chains_manual)
ess_pkg_check = mcmc.ess_mcmc(chains_manual)

heading("Plain-NumPy Stretch MCMC & Split R-hat Verification")
print(f"Sample mean = {np.round(chains_manual.reshape(-1, 2).mean(axis=0), 4)} vs exact {mu_true}")
print("Sample cov =", np.round(np.cov(chains_manual.reshape(-1, 2), rowvar=False), 4).tolist(), "vs exact", cov_true.tolist())
print(f"Manual split R-hat = {np.round(rhat_manual, 6)} vs mcmc.split_rhat = {np.round(rhat_pkg_check, 6)} | ESS = {np.round(ess_pkg_check, 1)}")

assert np.allclose(rhat_manual, rhat_pkg_check, rtol=1e-13, atol=1e-13)
assert np.all(rhat_manual < 1.03)
assert np.allclose(chains_manual.reshape(-1, 2).mean(axis=0), mu_true, rtol=0.03)"""
    ),
    md(
        """## Case Study 1: Archival NIST `BoxBOD` Biochemical Kinetics — Banana Posterior vs Local Gaussian Ellipse

We load the archival NIST Statistical Reference Dataset `nist_boxbod` (Box, Hunter & Hunter 1978), measuring biochemical oxygen demand $y(t)$ in mg/L over $t \\in \\{1, 2, 3, 5, 7, 10\\}$ incubation days under exponential saturation kinetics $y(t) = b_1(1 - e^{-b_2 t})$ with certified residual scale $\\sigma = 17.088$ mg/L. We sample $(b_1, b_2)$ with both `mcmc.ensemble_sampler` and `mcmc.hmc`, overlay the classical Gauss–Newton 95 % error ellipse $(\\boldsymbol{\\theta} - \\hat{\\boldsymbol{\\theta}})^{\\mathsf{T}}(\\mathbf{J}^{\\mathsf{T}}\\mathbf{J}/\\sigma^2)(\\boldsymbol{\\theta} - \\hat{\\boldsymbol{\\theta}}) = \\chi^2_{2, 0.95}$, and propagate posterior parameter draws into full kinetic predictive bands."""
    ),
    code(
        """boxbod = datasets.load("nist_boxbod")
t_bod = boxbod["day"].astype(float)
y_bod = boxbod["bod_mg_l"].astype(float)
sigma_bod = 17.088072423


def log_post_boxbod(theta: np.ndarray) -> float:
    b1, b2 = float(theta[0]), float(theta[1])
    if not (80.0 < b1 < 450.0 and 0.02 < b2 < 2.5):
        return -np.inf
    pred = b1 * (1.0 - np.exp(-b2 * t_bod))
    return -0.5 * float(np.sum(((y_bod - pred) / sigma_bod) ** 2))


th_mle = np.array([213.8094, 0.54724])
bod_ens = mcmc.ensemble_sampler(log_post_boxbod, th_mle, n_walkers=10, n_steps=2400, burn_in=600, param_names=["b1_mg_L", "b2_day_inv"], seed=42)
bod_hmc = mcmc.hmc(log_post_boxbod, th_mle, n_samples=700, burn_in=250, n_chains=4, step_size=0.05, n_leapfrog=12, param_names=["b1_mg_L", "b2_day_inv"], seed=42)

heading("NIST BoxBOD Archival Calibration: Ensemble MCMC & HMC")
print("Affine-Invariant Ensemble:")
print(bod_ens.summary())
print("Hamiltonian Monte Carlo:")
print(bod_hmc.summary())

# Local Gauss-Newton Jacobian covariance at certified MLE
eb = np.exp(-th_mle[1] * t_bod)
J_bod = np.column_stack([1.0 - eb, th_mle[0] * t_bod * eb])
cov_gn = (sigma_bod**2) * np.linalg.inv(J_bod.T @ J_bod)
eig_vals, eig_vecs = np.linalg.eigh(cov_gn)
ang = np.linspace(0.0, 2.0 * np.pi, 200)
rad95 = np.sqrt(5.99146)  # sqrt(chi2.ppf(0.95, df=2))
ell_pts = th_mle[:, None] + eig_vecs @ (np.sqrt(eig_vals)[:, None] * rad95 * np.vstack([np.cos(ang), np.sin(ang)]))

# Propagate posterior draws into kinetic mean curve and predictive bands across t in [0, 12] days
t_fine = np.linspace(0.0, 12.0, 150)
sub_draws = bod_ens.samples[::12]
curves_post = sub_draws[:, 0:1] * (1.0 - np.exp(-sub_draws[:, 1:2] * t_fine[None, :]))
q_lo, q_med, q_hi = np.quantile(curves_post, [0.025, 0.50, 0.975], axis=0)

fig, (ax1, ax2) = plotting.figure(1, 2)

ax1.plot(bod_ens.samples[::8, 0], bod_ens.samples[::8, 1], "o", color=plotting.COLORS["cerulean"], ms=2.2, alpha=0.35, label="Ensemble MCMC draws")
ax1.plot(ell_pts[0], ell_pts[1], "--", color=plotting.COLORS["crimson"], lw=1.6, label="Local $\\\\mathbf{J}^{\\\\mathsf{T}}\\\\mathbf{J}$ 95 % ellipse")
ax1.plot(th_mle[0], th_mle[1], "D", color=plotting.COLORS["ink"], ms=5.5, label="NIST certified MLE")
ax1.set_xlabel("Asymptotic oxygen demand $b_1$ (mg/L)")
ax1.set_ylabel("First-order rate constant $b_2$ ($\\\\mathrm{day}^{-1}$)")
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "Curved BoxBOD posterior vs Gaussian")

ax2.fill_between(t_fine, q_lo, q_hi, color=plotting.COLORS["ice"], alpha=0.88, label="95 % credible mean band")
ax2.plot(t_fine, q_med, "-", color=plotting.COLORS["cobalt"], lw=1.8, label="Posterior median curve")
ax2.plot(t_fine, th_mle[0] * (1.0 - np.exp(-th_mle[1] * t_fine)), "--", color=plotting.COLORS["crimson"], lw=1.3, label="NIST MLE curve")
ax2.plot(t_bod, y_bod, "s", color=plotting.COLORS["ink"], ms=5.0, label="Archival NIST observations")
ax2.set_xlabel("Incubation time $t$ (days)")
ax2.set_ylabel("Biochemical oxygen demand (mg/L)")
ax2.legend(loc="lower right")
plotting.panel_label(ax2, "(b)", "Propagated kinetic band")
plt.show()

assert np.all(bod_ens.rhat < 1.03) and np.all(bod_hmc.rhat < 1.02)
assert np.all(bod_ens.ess > 400.0) and np.all(bod_hmc.ess > 800.0)
assert np.allclose(np.mean(bod_ens.samples, axis=0), np.mean(bod_hmc.samples, axis=0), rtol=0.04)"""
    ),
    md(
        """**How to Read Figure 14.1:**
- **Panel (a) — Archival NIST `BoxBOD` nonlinear likelihood geometry verified across Ensemble MCMC and HMC:** Both independent MCMC algorithms converge cleanly (with $\\hat R \\le 1.02$ and $\\mathrm{ESS} > 450$ draws) to the exact same curved hyperbolic ridge around the certified NIST peak $(213.81, 0.5472)$. Notice how the symmetric dashed crimson Gauss–Newton ellipse misses the upward-curving tail at high rate constants where $b_2 > 1.0$ $\\mathrm{day}^{-1}$ holds (saturation before Day 3) and instead bulges downward toward $b_2 \\approx 0.10$ $\\mathrm{day}^{-1}$ where true posterior density is zero.
- **Panel (b) — Forward posterior uncertainty propagation:** Passing posterior draws $(b_1^{(s)}, b_2^{(s)})$ directly through $b_1(1 - e^{-b_2 t})$ accounts automatically for their strong negative correlation: high $b_2$ with moderate $b_1$ draws and moderate $b_2$ with higher $b_1$ draws cross near $t = 4$ days, producing a physically realistic shaded 95 % credible band that pinches to zero at $t = 0$ where $y(0) \\equiv 0$ holds identically and widens smoothly toward the long-time asymptote.

## Case Study 2: Consecutive Catalytic Reaction Kinetics $A \\xrightarrow{k_1} B \\xrightarrow{k_2} C$ Identifiability Ridge

In a batch catalytic reactor starting from unit dimensionless feed $C_A(0) = 1, C_B(0) = 0$, the intermediate concentration obeys $C_B(t) = \\frac{k_1}{k_2 - k_1}(e^{-k_1 t} - e^{-k_2 t})$, approaching the smooth limit $k_1 t e^{-k_1 t}$ as $k_2 \\to k_1$. When spectroscopy monitors *only* intermediate $C_B(t)$ under $2.4$ % sensor noise and true rates $(k_1, k_2) = (0.45, 0.62)$ $\\mathrm{h}^{-1}$ are close, we map the curved posterior ridge against the local Laplace Gaussian covariance $(-\\nabla^2 \\ln\\pi(\\hat{\\mathbf{k}}\\mathstrut_{\\mathrm{MAP}} \\mid \\mathbf{y}))^{-1}$ evaluated at the MAP mode."""
    ),
    code(
        """t_rxn = np.array([0.35, 0.75, 1.25, 1.90, 2.70, 3.80, 5.20, 7.20])


def cb_kinetics(t: np.ndarray, k1: float, k2: float) -> np.ndarray:
    dk = k2 - k1
    if abs(dk) < 1e-7:
        return k1 * t * np.exp(-0.5 * (k1 + k2) * t)
    return (k1 / dk) * (np.exp(-k1 * t) - np.exp(-k2 * t))


rng_rxn = np.random.default_rng(1408)
k1_true, k2_true, sig_cb = 0.45, 0.62, 0.024
y_cb_obs = cb_kinetics(t_rxn, k1_true, k2_true) + rng_rxn.normal(0.0, sig_cb, size=t_rxn.size)


def log_post_rxn(theta: np.ndarray) -> float:
    k1, k2 = float(theta[0]), float(theta[1])
    if not (0.01 < k1 < 2.2 and 0.01 < k2 < 2.2):
        return -np.inf
    pred = cb_kinetics(t_rxn, k1, k2)
    lp_prior = -0.5 * ((np.log(k1 / 0.5) / 1.2) ** 2 + (np.log(k2 / 0.5) / 1.2) ** 2)
    return -0.5 * float(np.sum(((y_cb_obs - pred) / sig_cb) ** 2)) + float(lp_prior)


opt_rxn = optimize.minimize(
    lambda th: -log_post_rxn(th),
    x0=np.array([0.45, 0.62]),
    method="Nelder-Mead",
    options={"xatol": 1e-11, "fatol": 1e-12},
)
k_map = opt_rxn.x
rxn_mcmc = mcmc.ensemble_sampler(log_post_rxn, k_map, n_walkers=14, n_steps=1800, burn_in=600, param_names=["k1_h_inv", "k2_h_inv"], seed=21)

# Exact finite-difference negative Hessian Laplace covariance of log_post_rxn at k_map
h_k = 1e-4
H_neg_rxn = np.zeros((2, 2), dtype=float)
f0_rxn = -log_post_rxn(k_map)
for idx_h in range(2):
    step_h = np.eye(1, 2, idx_h).ravel() * h_k
    H_neg_rxn[idx_h, idx_h] = (
        -log_post_rxn(k_map + step_h) - 2.0 * f0_rxn - log_post_rxn(k_map - step_h)
    ) / (h_k**2)
e0_k, e1_k = np.array([h_k, 0.0]), np.array([0.0, h_k])
H_neg_rxn[0, 1] = H_neg_rxn[1, 0] = (
    -log_post_rxn(k_map + e0_k + e1_k)
    + log_post_rxn(k_map + e0_k - e1_k)
    + log_post_rxn(k_map - e0_k + e1_k)
    - log_post_rxn(k_map - e0_k - e1_k)
) / (4.0 * h_k * h_k)
cov_rxn_laplace = np.linalg.inv(H_neg_rxn)
ev_r, evec_r = np.linalg.eigh(cov_rxn_laplace)
ell_rxn = k_map[:, None] + evec_r @ (np.sqrt(ev_r)[:, None] * rad95 * np.vstack([np.cos(ang), np.sin(ang)]))

heading("Consecutive Kinetics A -> B -> C Posterior Diagnostics (Synthetic Recovery)")
print(rxn_mcmc.summary())
print(f"Laplace 95 % ellipse k2 span = [{ell_rxn[1].min():.3f}, {ell_rxn[1].max():.3f}] h^-1 vs MCMC k2 span = [{rxn_mcmc.samples[:, 1].min():.3f}, {rxn_mcmc.samples[:, 1].max():.3f}] h^-1")

fig, (ax1, ax2) = plotting.figure(1, 2)

ax1.plot(rxn_mcmc.samples[::7, 0], rxn_mcmc.samples[::7, 1], "o", color=plotting.COLORS["cerulean"], ms=2.2, alpha=0.35, label="Ensemble MCMC draws")
ax1.plot(ell_rxn[0], ell_rxn[1], "--", color=plotting.COLORS["crimson"], lw=1.6, label="Local Laplace / MAP 95 % ellipse")
ax1.axhline(0.0, color=plotting.COLORS["ink"], ls=":", lw=1.1, label="Physical boundary $k_2 = 0$")
ax1.plot(k1_true, k2_true, "*", color=plotting.COLORS["ink"], ms=8.0, label="True $(0.45, 0.62)$ $\\\\mathrm{h}^{-1}$")
ax1.set_xlabel("Formation rate $k_1$ ($\\\\mathrm{h}^{-1}$)")
ax1.set_ylabel("Consumption rate $k_2$ ($\\\\mathrm{h}^{-1}$)")
ax1.legend(loc="lower right")
plotting.panel_label(ax1, "(a)", "Curved identifiability ridge")

t_rxn_fine = np.linspace(0.0, 8.0, 160)
sub_k = rxn_mcmc.samples[::25]
cb_draws = np.array([cb_kinetics(t_rxn_fine, float(r[0]), float(r[1])) for r in sub_k])
cb_lo, cb_med, cb_hi = np.quantile(cb_draws, [0.025, 0.50, 0.975], axis=0)

ax2.fill_between(t_rxn_fine, cb_lo, cb_hi, color=plotting.COLORS["ice"], alpha=0.88, label="95 % posterior $C_B(t)$ band")
ax2.plot(t_rxn_fine, cb_med, "-", color=plotting.COLORS["cobalt"], lw=1.8, label="Posterior median $C_B(t)$")
ax2.plot(t_rxn_fine, cb_kinetics(t_rxn_fine, k1_true, k2_true), "--", color=plotting.COLORS["crimson"], lw=1.35, label="True generating kinetics")
ax2.plot(t_rxn, y_cb_obs, "o", color=plotting.COLORS["ink"], ms=4.8, label="Noisy $C_B$ measurements")
ax2.set_ylim(0.0, 0.38)
ax2.set_xlabel("Reaction time $t$ (h)")
ax2.set_ylabel("Intermediate fraction $C_B(t) / C_{A0}$ (-)")
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "Posterior intermediate $C_B(t)$")
plt.show()

assert np.all(rxn_mcmc.rhat < 1.04)
assert np.min(rxn_mcmc.samples) > 0.0"""
    ),
    md(
        """**How to Read Figure 14.2:**
- **Panel (a) — Synthetic inverse identifiability test for consecutive catalytic kinetics:** Measuring only intermediate $C_B(t)$ in $A \\xrightarrow{k_1} B \\xrightarrow{k_2} C$ tightly fixes the initial slope $k_1$ near $0.45$ $\\mathrm{h}^{-1}$ at short times, while $k_1$ and $k_2$ trade off nonlinearly around the peak time $t_{\\max} = \\ln(k_2 / k_1)/(k_2 - k_1)$, bending the blue MCMC posterior cloud into an asymmetric curved ridge containing the true rates $(0.45, 0.62)$ $\\mathrm{h}^{-1}$ (black star). Because the local Laplace Gaussian covariance forces central elliptical symmetry around the MAP mode, the dashed crimson 95 % ellipse misses the elongated upper-right tail of the ridge while bulging into empty low-probability parameter space.
- **Panel (b) — Sloppy-parameter predictive compression:** Despite wide marginal uncertainty along the curved $(k_1, k_2)$ ridge in Panel (a), every draw *on* that ridge produces virtually the same $C_B(t)$ trajectory (narrow shaded 95 % band hugging the dashed crimson ground truth). To break the $(k_1, k_2)$ ridge itself — for instance, to size a downstream reactor operating at a different residence time — an experimentalist need only add a single reactant measurement $C_A(t) = e^{-k_1 t}$ near $t = 2$ h to pin $k_1$ independently.

## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 14.1:</strong> Suppose all 4 parallel MCMC chains are initialized at the exact same point in the tail and drift slowly upward in lockstep throughout a short 500-step run without yet reaching the posterior mode. What would an unsplit between-chain $\\hat R$ report, and how does Vehtari's split $\\hat R$ catch the failure?</summary>

Because all 4 chains drift together with nearly identical full-chain means, unsplit between-chain variance $B$ is close to zero and unsplit $\\hat R$ can sit falsely near $1.00$. Splitting each chain into its first half (steps 1 to 250) and second half (steps 251 to 500) separates the early low-mean halves from the late high-mean halves, making between-subchain variance $B$ large relative to within-half variance $W$ and driving split $\\hat R \\gg 1.05$.
</details>

<details>
<summary><strong>Question 14.2:</strong> Goodman–Weare stretch moves require zero gradients and excel on $d = 2\\text{–}10$ parameter kinetic and rheological models, yet struggle when $d = 80$. Why does chord stretching lose efficiency in high dimensions whereas leapfrog HMC scales as $O(d^{1/4})$?</summary>

In high dimensions where $d \\gg 15$ holds, probability mass concentrates in a thin curved shell (the *typical set*). A straight 1D chord $\\boldsymbol{\\theta}\\mathstrut_j + Z(\\boldsymbol{\\theta}\\mathstrut_k - \\boldsymbol{\\theta}\\mathstrut_j)$ between two points on a $d$ dimensional curved shell almost immediately exits the shell unless $Z \\approx 1$, driving the acceptance probability (which carries the steep $Z^{d-1}$ volume factor) toward zero. HMC uses gradient forces $\\nabla\\ln\\pi(\\boldsymbol{\\theta})$ at every leapfrog sub-step to curve its trajectory continuously *inside* the high-dimensional shell.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["14_mcmc_physical_calibration"], 1))),
    md(
        """## References

1. **Goodman, J., & Weare, J.** (2010). Ensemble samplers with affine invariance. *Communications in Applied Mathematics and Computational Science*, **5**(1), 65–80. https://doi.org/10.2140/camcos.2010.5.65
2. **Neal, R. M.** (2011). MCMC using Hamiltonian dynamics. In S. Brooks, A. Gelman, G. L. Jones, & X.-L. Meng (Eds.), *Handbook of Markov Chain Monte Carlo* (pp. 113–162). Chapman & Hall/CRC. https://doi.org/10.1201/b10905-6
3. **Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C.** (2021). Rank-normalization, folding, and localization: An improved $\\hat R$ for assessing convergence of MCMC. *Bayesian Analysis*, **16**(2), 667–718. https://doi.org/10.1214/20-BA1221
4. **NIST/ITL** (1998). *Statistical Reference Datasets (StRD) Archive: BoxBOD* (Box, Hunter & Hunter, 1978). National Institute of Standards and Technology. https://www.itl.nist.gov/div898/strd/"""
    ),
]

# ============================================================================
# Chapter 15: Hierarchical Multi-Lot Pooling and Model Discrepancy
# ============================================================================
CHAPTERS_09_16["15_hierarchical_and_discrepancy"] = [
    md(
        colab_badge("notebooks/15_hierarchical_and_discrepancy.ipynb")
        + "\n\n"
        + """# 15 · Hierarchical Multi-Lot Pooling and Model Discrepancy

**Prerequisites:** [Volume I Ch. 08 (Nonlinear Curve Fitting)](https://ktwyw.github.io/engstat/notebooks/calibration-and-nonlinear), [Volume I Ch. 09 (One-Way ANOVA Variance Components)](https://ktwyw.github.io/engstat/notebooks/anova), [Volume I Ch. 12 (Gauge R&R Repeatability)](https://ktwyw.github.io/engstat/notebooks/measurement-systems), Cholesky linear algebra | **Estimated Study Time:** 90 minutes

Consider two everyday data-pooling traps in polymer processing and materials metrology. First, a specialty resin plant characterizes log zero-shear melt viscosity $\\ln\\eta_0$ across 12 polyamide synthesis lots (`polymer_heats_hierarchical`, synthetic multi-lot rheology teaching dataset), where routine production lots have $n_j = 8\\text{–}10$ rheometer replicates while rush pilot lots have only $n_j = 3$ replicates. Analyzing each lot in isolation (*no pooling*) leaves the $n_j = 3$ pilot lots with wide, noisy estimates swayed by a single outlier cup, whereas lumping all 70 measurements into one grand average (*complete pooling*) ignores genuine lot-to-lot molecular-weight variation $\\tau_{\\mathrm{between}}$. The same issue arises in inter-laboratory round-robin metrology when 7 certified rheology labs report mutually inconsistent standard errors that fail homogeneity because $Q > k - 1$ holds under unmodeled lab-to-lab **dark uncertainty**.

Second, suppose an extrusion engineer calibrates the two-parameter Ostwald–de Waele power-law viscosity formula $\\eta_{\\mathrm{phys}}(\\dot\\gamma) = K\\dot\\gamma^{n - 1}$ against high-precision rotational rheometer data spanning the curved Newtonian-plateau-to-shear-thinning Carreau–Yasuda transition. Because the straight log-log power law is structurally misspecified across the transition knee, collecting *more* high-precision data under a white-noise regression assumption does not converge to physical truth — instead, parameter standard errors collapse toward zero around biased $(K, n)$ values, making extrapolations to die-lip shear rates dangerously overconfident.

### Learning Objectives

1. **Conceptual:** Explain how hierarchical random-effects **partial pooling** borrows strength across unbalanced lots via empirical-Bayes shrinkage $B_j$, how Mandel–Paule consensus metrology quantifies inter-laboratory dark uncertainty $\\tau_{\\mathrm{dark}}$, and why Kennedy–O'Hagan **Gaussian-process model discrepancy** $\\delta(x)$ prevents overconfident calibration of approximate physical laws.
2. **Algorithmic:** Implement 1D Restricted Maximum Likelihood (REML) partial pooling and Mandel–Paule root-finding in plain NumPy/SciPy.
3. **Verification:** Cross-check plain-NumPy solvers against `hierarchical.partial_pooling`, `hierarchical.consensus_metrology`, and `hierarchical.calibrate_with_discrepancy` on `polymer_heats_hierarchical`, a 7-lab viscosity round-robin, and power-law calibration across Carreau–Yasuda rheology data."""
    ),
    setup_cell(
        [
            "from scipy import optimize, stats",
            "from engstat_adv import datasets, hierarchical, viz",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### One-Way Hierarchical Partial Pooling and Empirical-Bayes Shrinkage

Let $y_{ji}$ denote replicate $i \\in \\{1, \\dots, n_j\\}$ measured on synthesis lot $j \\in \\{1, \\dots, J\\}$, totaling $N = \\sum_{j=1}^J n_j$ measurements overall. A two-level hierarchical model posits that each lot possesses its own true latent mean $\\theta_j$, drawn from a plant-wide synthesis distribution $\\theta_j \\sim \\mathcal{N}(\\mu, \\tau^2)$ with between-lot standard deviation $\\tau$, while individual rheometer cups scatter around $\\theta_j$ as $y_{ji} \\mid \\theta_j \\sim \\mathcal{N}(\\theta_j, \\sigma^2)$.

Pooling within-lot residuals estimates repeatability variance $\\hat\\sigma^2 = \\mathrm{SSE}\\mathstrut_{\\mathrm{within}} / (N - J)$, and maximizing the **Restricted Maximum Likelihood (REML)** profile over $u = \\tau^2 / \\sigma^2 \\ge 0$ estimates $\\hat\\tau^2$ without downward degrees-of-freedom bias from estimating $\\mu$. Conditional on $(\\hat\\mu, \\hat\\tau^2, \\hat\\sigma^2)$, the posterior mean for lot $j$ is a convex combination of the lot's raw average $\\bar y_j$ and the precision-weighted grand mean $\\hat\\mu$.

In the **empirical-Bayes shrinkage formula** below, the numerator $\\hat\\sigma^2 / n_j$ measures within-lot sampling variance of $\\bar y_j$, and the denominator $\\hat\\tau^2 + \\hat\\sigma^2 / n_j$ measures total marginal variance of $\\bar y_j$:

$$
\\hat\\theta_j = (1 - B_j)\\bar y_j + B_j\\hat\\mu, \\qquad
B_j = \\frac{\\hat\\sigma^2 / n_j}{\\hat\\tau^2 + \\hat\\sigma^2 / n_j} \\in [0, 1].
$$

When a lot has many replicates (large $n_j$ count) or between-lot heterogeneity dominates (where $\\hat\\tau \\gg \\hat\\sigma / \\sqrt{n_j}$ holds), $B_j \\to 0$ and $\\hat\\theta_j$ trusts $\\bar y_j$; when a rush pilot lot has only $n_j = 3$ noisy readings, $B_j$ grows larger and pulls extreme noise gently toward $\\hat\\mu$.

### Inter-Laboratory Consensus Metrology and Mandel–Paule Dark Uncertainty

When $k$ independent laboratories report summary means $y_1, \\dots, y_k$ with stated within-lab standard uncertainties $s_1, \\dots, s_k$ (already varying across instruments), Cochran's homogeneity statistic $Q(0) = \\sum_{i=1}^k (y_i - \\hat\\mu_0)^2 / s_i^2$ tests whether stated uncertainties explain observed inter-lab spread under $\\chi^2_{k-1}$. Whenever $Q(0) > k - 1$, Paule & Mandel (1982) introduce an additive between-lab **dark uncertainty** variance $\\tau_{\\mathrm{dark}}^2 \\ge 0$ solving the exact moment balance:

$$
\\begin{aligned}
Q(\\tau_{\\mathrm{dark}}^2) &= \\sum_{i=1}^{k}
\\frac{[y_i - \\hat\\mu(\\tau_{\\mathrm{dark}}^2)]^2}{s_i^2 + \\tau_{\\mathrm{dark}}^2} = k - 1, \\\\
\\hat\\mu(\\tau^2) &= \\frac{\\sum_{i=1}^k y_i / (s_i^2 + \\tau^2)}{\\sum_{i=1}^k 1 / (s_i^2 + \\tau^2)}.
\\end{aligned}
$$

### Structural Model Discrepancy: Kennedy–O'Hagan Calibration

Suppose a true rheological response $y_{\\mathrm{true}}(x)$ (such as a Carreau–Yasuda flow curve over log shear rate $x = \\ln\\dot\\gamma$ coordinates) is approximated by a simplified engineering formula $f_{\\mathrm{phys}}(x; \\boldsymbol{\\theta})$ (such as a straight log-log power law). Writing $y_i = f_{\\mathrm{phys}}(x_i; \\boldsymbol{\\theta}) + \\varepsilon_i$ with $\\varepsilon_i \\stackrel{\\mathrm{i.i.d.}}{\\sim} \\mathcal{N}(0, \\sigma_n^2)$ pretends structural mismatch is zero, yielding false parameter precision $\\mathrm{SE}(\\hat{\\boldsymbol{\\theta}}) \\propto \\sigma_n / \\sqrt{n} \\to 0$.

Kennedy & O'Hagan (2001) restore physical honesty by adding a smooth zero-mean Gaussian-process **model discrepancy** $\\delta(x) \\sim \\mathcal{GP}(0, k_{\\mathrm{SE}})$ capturing correlated systematic form error across neighboring shear rates:

$$
y_i = f_{\\mathrm{phys}}(x_i; \\boldsymbol{\\theta}) + \\delta(x_i) + \\varepsilon_i, \\qquad
\\Sigma_{ij} = \\sigma_n^2 \\delta_{ij} + \\sigma_{\\delta}^2 \\exp\\!\\left[-\\frac{(x_i - x_j)^2}{2\\ell^2}\\right].
$$

Marginalizing $\\delta(x)$ analytically replaces naive least squares with generalized Cholesky-whitened likelihood $\\tfrac{1}{2}\\ln\\det\\boldsymbol{\\Sigma} + \\tfrac{1}{2}(\\mathbf{y} - \\mathbf{f})^{\\mathsf{T}}\\boldsymbol{\\Sigma}^{-1}(\\mathbf{y} - \\mathbf{f})$, preventing correlated model bias from masquerading as independent sensor replicates and yielding the conditional discrepancy profile $\\hat{\\boldsymbol{\\delta}} = \\mathbf{K}\\mathstrut_{\\delta}\\boldsymbol{\\Sigma}^{-1}(\\mathbf{y} - \\mathbf{f}(\\hat{\\boldsymbol{\\theta}}))$.

| Symbol | Meaning | Units |
|---|---|---|
| $J, n_j, \\bar y_j$ | Number of lots, replicate count in lot $j$, and unpooled lot mean | count; unit of $y$ |
| $\\sigma, \\tau, B_j$ | Within-lot repeatability SD, between-lot SD, and shrinkage weight | unit of $y$; dimensionless |
| $\\tau_{\\mathrm{dark}}$ | Mandel–Paule inter-laboratory dark uncertainty SD | unit of $y$ |
| $f_{\\mathrm{phys}}(x; \\boldsymbol{\\theta}), \\delta(x)$ | Approximate engineering model and structural GP discrepancy function | unit of $y$ |
| $\\sigma_n, \\sigma_{\\delta}, \\ell$ | Sensor white-noise SD, discrepancy amplitude SD, and input correlation length | unit of $y$; unit of $x$ |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

Let us implement both variance-component algorithms in plain NumPy/SciPy and cross-check against `engstat_adv.hierarchical`:

1. **REML partial pooling:** Compute lot counts $n_j$, lot means $\\bar y_j$, and within-lot sum of squares $S_W = \\sum_{j,i}(y_{ji} - \\bar y_j)^2$. Minimize the 1D profiled joint REML negative log-likelihood $(N - 1)\\ln[S_W + \\sum_j w_j(\\bar y_j - \\hat\\mu_u)^2] + \\sum_j \\ln(u + n_j^{-1}) + \\ln(\\sum_j w_j)$ over $u = \\tau^2 / \\sigma^2 \\ge 0$ where $w_j = (u + n_j^{-1})^{-1}$, recover $\\hat\\sigma^2 = [S_W + Q(\\hat u)] / (N - 1)$ and $\\hat\\tau^2 = \\hat u \\hat\\sigma^2$, and form $B_j = (\\hat\\sigma^2 / n_j) / (\\hat\\tau^2 + \\hat\\sigma^2 / n_j)$.
2. **Mandel–Paule dark uncertainty:** Since $Q(\\tau^2)$ is strictly decreasing for $\\tau^2 \\ge 0$ whenever $Q(0) > k - 1$, solve $Q(\\tau^2) - (k - 1) = 0$ via `scipy.optimize.brentq`.

> **Common Pitfalls and Watch-Outs:**
> - **Using unconstrained ML instead of REML for between-lot variance on small lot counts:** Ordinary maximum likelihood divides between-lot dispersion by $J$ rather than $J - 1$, biasing $\\hat\\tau^2$ downward and *over-shrinking* genuine lot differences; REML includes the $+\\ln(\\sum w_j)$ projection determinant to eliminate that bias.
> - **Interpreting GP-calibrated parameters as uniquely identifiable constants under flexible discrepancy:** Because $f_{\\mathrm{phys}}(x; \\boldsymbol{\\theta}) + \\delta(x)$ trades off linear slope shifts in $f_{\\mathrm{phys}}$ against smooth trends in $\\delta(x)$, wider parameter standard errors under `calibrate_with_discrepancy` are a *feature*, reflecting structural ambiguity of fitting an idealized functional form."""
    ),
    code(
        """# Load synthetic 12-lot polyamide zero-shear viscosity dataset [SYNTHETIC TEACHING DATASET]
poly = datasets.load("polymer_heats_hierarchical")
lots = poly["lot_id"]
ln_eta0 = poly["ln_eta0"]

# 1. Plain-NumPy/SciPy profiled joint REML partial pooling on 12 polyamide lots
uniq, inv, counts = np.unique(lots, return_inverse=True, return_counts=True)
n_f = counts.astype(float)
raw_m = np.bincount(inv, weights=ln_eta0) / n_f
sse_within = float(np.sum((ln_eta0 - raw_m[inv]) ** 2))
df_reml = float(ln_eta0.size - 1)


def reml_obj(u: float) -> float:
    v = u + 1.0 / n_f
    w = 1.0 / v
    sw = float(np.sum(w))
    mu_u = float(np.sum(w * raw_m)) / sw
    q_u = float(np.sum(w * (raw_m - mu_u) ** 2))
    return float(df_reml * np.log(sse_within + q_u) + np.sum(np.log(v)) + np.log(sw))


opt_u = optimize.minimize_scalar(reml_obj, bounds=(0.0, 50.0), method="bounded", options={"xatol": 1e-13})
u_hat = float(opt_u.x)
w_opt = 1.0 / (u_hat + 1.0 / n_f)
mu_opt = float(np.sum(w_opt * raw_m) / np.sum(w_opt))
sigma2 = (sse_within + float(np.sum(w_opt * (raw_m - mu_opt) ** 2))) / df_reml
tau2 = u_hat * sigma2
s2_grp = sigma2 / n_f
w_prec = 1.0 / (tau2 + s2_grp)
grand_manual = float(np.sum(w_prec * raw_m) / np.sum(w_prec))
B_manual = s2_grp / (tau2 + s2_grp)
shrunk_manual = (1.0 - B_manual) * raw_m + B_manual * grand_manual

pool_pkg = hierarchical.partial_pooling(ln_eta0, lots)

# 2. Plain-SciPy Mandel-Paule consensus on 7 round-robin rheology labs reporting eta_0 (Pa.s)
lab_y = np.array([882.0, 915.0, 864.0, 941.0, 895.0, 848.0, 910.0])
lab_s = np.array([9.0, 11.0, 14.0, 12.0, 8.5, 15.0, 10.0])


def mp_residual(tau2_val: float) -> float:
    w = 1.0 / (lab_s**2 + tau2_val)
    mu = float(np.sum(w * lab_y) / np.sum(w))
    return float(np.sum(w * (lab_y - mu) ** 2)) - (lab_y.size - 1.0)


tau2_mp = float(optimize.brentq(mp_residual, 0.0, 5000.0, xtol=1e-12))
w_mp = 1.0 / (lab_s**2 + tau2_mp)
mu_mp_manual = float(np.sum(w_mp * lab_y) / np.sum(w_mp))
cons_pkg = hierarchical.consensus_metrology(lab_y, lab_s, method="mandel_paule")

heading("Plain-NumPy REML Pooling & Mandel-Paule vs engstat_adv.hierarchical")
print(f"REML grand mean : manual = {grand_manual:.6f} vs pkg = {pool_pkg.grand_mean:.6f} | tau = {np.sqrt(tau2):.6f} vs {pool_pkg.tau_between:.6f}")
print(f"Mandel-Paule    : manual mu = {mu_mp_manual:.4f} Pa.s, tau_dark = {np.sqrt(tau2_mp):.4f} vs pkg mu = {cons_pkg.consensus_mean:.4f}, tau_dark = {cons_pkg.tau_dark:.4f}")

assert np.isclose(grand_manual, pool_pkg.grand_mean, rtol=1e-10)
assert np.allclose(shrunk_manual, pool_pkg.shrunk_means, rtol=1e-10)
assert np.isclose(mu_mp_manual, cons_pkg.consensus_mean, rtol=1e-11)
assert np.isclose(np.sqrt(tau2_mp), cons_pkg.tau_dark, rtol=1e-10)"""
    ),
    md(
        """## Case Study 1: Partial Pooling Across 12 Unbalanced Polyamide Synthesis Lots

We visualize how `hierarchical.partial_pooling` balances within-lot repeatability where $\\hat\\sigma_{\\mathrm{within}} = 0.0630$ in $\\ln\\eta_0$ (about $6.3$ % cup-to-cup CV) against genuine lot-to-lot molecular-weight spread where $\\hat\\tau_{\\mathrm{between}} = 0.1058$ across the 12 lots of `polymer_heats_hierarchical`."""
    ),
    code(
        """heading("12-Lot Polyamide Zero-Shear Viscosity Partial-Pooling Summary")
print(pool_pkg.summary())

fig, (ax1, ax2) = plotting.figure(1, 2)

viz.plot_hierarchical_shrinkage(
    pool_pkg,
    ax=ax1,
    xlabel="Log zero-shear viscosity $\\\\ln\\\\eta_0$ ($\\\\eta_0$ in Pa$\\\\cdot$s)",
)
plotting.panel_label(ax1, "(a)", "Unpooled vs pooled lot means")

n_curve = np.linspace(1.0, 14.0, 120)
B_theory = (pool_pkg.sigma_within**2 / n_curve) / (pool_pkg.tau_between**2 + pool_pkg.sigma_within**2 / n_curve)
ax2.plot(n_curve, 100.0 * B_theory, "-", color=plotting.COLORS["cobalt"], lw=1.75, label="REML curve $100\\\\,B(n_j)$")
ax2.plot(pool_pkg.group_n, 100.0 * pool_pkg.shrinkage_factors, "D", color=plotting.COLORS["crimson"], ms=5.5, label="12 polyamide lots")
ax2.set_xlabel("Replicate rheometer runs in lot $n_j$ (-)")
ax2.set_ylabel("Shrinkage weight $100\\\\,B_j$ (%)")
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "Shrinkage weight vs lot size")
plt.show()

# Smallest lots (n_j = 3) shrink more than 3x as strongly as n_j = 10 lots and have narrower posterior SEs
idx_n3 = np.where(pool_pkg.group_n == 3)[0][0]
idx_n10 = np.where(pool_pkg.group_n == 10)[0][0]
assert pool_pkg.shrinkage_factors[idx_n3] > 3.0 * pool_pkg.shrinkage_factors[idx_n10]
assert np.all(pool_pkg.shrunk_ses < pool_pkg.raw_ses)"""
    ),
    md(
        """**How to Read Figure 15.1:**
- **Panel (a) — Synthetic 12-lot polyamide forest and shrinkage plot:** Each row compares a lot's raw unpooled mean with $\\pm 1.96\\mathrm{SE}$ bars (coral circles) against its partially pooled empirical-Bayes estimate (cobalt squares) relative to the plant grand mean $\\hat\\mu = 6.722$, corresponding to $\\approx 830$ $\\mathrm{Pa\\cdot s}$ (vertical dashed line). Notice that well-replicated high- and low-viscosity lots such as Lot 3 with $n = 9$ runs and Lot 7 with $n = 10$ runs barely move because genuine lot-to-lot variation $\\hat\\tau = 0.106$ exceeds within-lot error, whereas data-poor rush lots with $n = 3$ runs (Lots 4, 8, and 12) pull noticeably inward and gain tighter standard errors.
- **Panel (b) — Exact hyperbolic shrinkage law across lot replicate count:** Plotting shrinkage percentage $100 B_j$ against lot replicate count $n_j$ shows why partial pooling is self-calibrating: single-cup checks with $n = 1$ run would shrink $26.2$ % toward the plant consensus, $n_j = 3$ rush lots shrink $10.6$ %, and $n_j = 10$ production lots shrink only $3.4$ %.

## Case Study 2: Calibrating an Approximate Power-Law Viscosity Formula to Carreau–Yasuda Rheology

A polymer melt actually obeys the Carreau–Yasuda constitutive law $\\eta_{\\mathrm{CY}}(\\dot\\gamma) = \\eta_0 [1 + (\\lambda\\dot\\gamma)^a]^{(n_{\\mathrm{CY}} - 1)/a}$ with Newtonian plateau $\\eta_0 = 850$ $\\mathrm{Pa\\cdot s}$, relaxation time $\\lambda = 0.65$ s, transition parameter $a = 1.4$, and asymptotic thinning index $n_{\\mathrm{CY}} = 0.38$. Suppose an engineer measures 24 high-precision viscosity points under $2.5$ % sensor noise across $\\dot\\gamma \\in [0.06, 160]$ $\\mathrm{s}^{-1}$ and fits a two-parameter log-space power law $\\ln\\eta_{\\mathrm{phys}}(\\dot\\gamma) = \\ln K + (n - 1)\\ln\\dot\\gamma$ using `hierarchical.calibrate_with_discrepancy`."""
    ),
    code(
        """gdot = np.logspace(-1.2, 2.2, 24)
ln_gdot = np.log(gdot)
eta_cy_true = 850.0 * ((1.0 + (0.65 * gdot) ** 1.4) ** ((0.38 - 1.0) / 1.4))
ln_eta_true = np.log(eta_cy_true)

rng_cy = np.random.default_rng(1502)
sig_rheo = 0.025
ln_eta_obs = ln_eta_true + rng_cy.normal(0.0, sig_rheo, size=gdot.size)

power_law_ln = lambda lg, th: th[0] + (th[1] - 1.0) * lg
cal_res = hierarchical.calibrate_with_discrepancy(
    x=ln_gdot,
    y_obs=ln_eta_obs,
    phys_model_fn=power_law_ln,
    p0=[6.2, 0.50],
    sigma_noise=sig_rheo,
    disc_sd=0.35,
    disc_length_scale=1.6,
)

heading("Power-Law Calibration on Carreau-Yasuda Data: White Noise vs GP Discrepancy")
print("theta_0 = ln(K), theta_1 = flow index n (true asymptotic n_CY = 0.38):")
print(cal_res.summary())

ln_eta_naive = power_law_ln(ln_gdot, cal_res.params_naive)
# Propagate naive parameter covariance into 95 % mean curve band (falsely narrow)
se_curve_naive = np.sqrt((cal_res.se_naive[0] ** 2) + (ln_gdot**2) * (cal_res.se_naive[1] ** 2))

fig, (ax1, ax2) = plotting.figure(1, 2)

ax1.fill_between(
    gdot,
    np.exp(cal_res.pred_mean_discrepancy - 1.96 * cal_res.pred_sd_discrepancy),
    np.exp(cal_res.pred_mean_discrepancy + 1.96 * cal_res.pred_sd_discrepancy),
    color=plotting.COLORS["ice"],
    alpha=0.90,
    label="Model + GP discrepancy 95 % band",
)
ax1.plot(gdot, eta_cy_true, "-", color=plotting.COLORS["cobalt"], lw=1.8, label="True Carreau–Yasuda curve")
ax1.plot(gdot, np.exp(ln_eta_naive), "--", color=plotting.COLORS["crimson"], lw=1.6, label=f"Naive power law ($\\\\hat n={cal_res.params_naive[1]:.3f}\\\\pm{cal_res.se_naive[1]:.3f}$)")
ax1.plot(gdot, np.exp(ln_eta_obs), "o", color=plotting.COLORS["ink"], ms=3.8, label="Rheometer data ($2.5$ % noise)")
ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xlabel("Shear rate $\\\\dot\\\\gamma$ ($\\\\mathrm{s}^{-1}$)")
ax1.set_ylabel("Steady-shear viscosity $\\\\eta$ (Pa$\\\\cdot$s)")
ax1.legend(loc="lower left")
plotting.panel_label(ax1, "(a)", "Misspecified power law vs Carreau–Yasuda")

res_naive = ln_eta_obs - ln_eta_naive
ax2.plot(gdot, res_naive, "s--", color=plotting.COLORS["crimson"], ms=3.8, lw=1.3, label="Naive power-law residuals")
ax2.fill_between(gdot, -1.96 * se_curve_naive, 1.96 * se_curve_naive, color=plotting.COLORS["peach"], alpha=0.85, label="Naive $\\\\pm 1.96\\\\,\\\\mathrm{SE}$ (falsely tiny)")
ax2.plot(gdot, cal_res.discrepancy_mean, "-", color=plotting.COLORS["cobalt"], lw=1.8, label="Inferred GP discrepancy $\\\\hat\\\\delta(\\\\dot\\\\gamma)$")
ax2.axhline(0.0, color=plotting.COLORS["ink"], ls=":", lw=1.1)
ax2.set_xscale("log")
ax2.set_xlabel("Shear rate $\\\\dot\\\\gamma$ ($\\\\mathrm{s}^{-1}$)")
ax2.set_ylabel("Log-viscosity residual / discrepancy (-)")
ax2.legend(loc="lower left")
plotting.panel_label(ax2, "(b)", "Discrepancy vs false precision")
plt.show()

# Verify that GP discrepancy calibration prevents overconfident SE collapse and recovers reality
assert cal_res.se_discrepancy[1] > 15.0 * cal_res.se_naive[1]
assert np.max(np.abs(cal_res.pred_mean_discrepancy - ln_eta_true)) < 0.04"""
    ),
    md(
        """**How to Read Figure 15.2:**
- **Panel (a) — Misspecified power-law calibration against curved Carreau–Yasuda ground truth:** Across three decades of shear rate, the true Carreau–Yasuda melt bends smoothly from its $850$ $\\mathrm{Pa\\cdot s}$ Newtonian plateau into its high-shear power-law slope $n_{\\mathrm{CY}} - 1 = -0.62$. Naive white-noise regression forces a straight log-log chord across the curve (dashed crimson line), locking onto a compromised exponent $\\hat n = 0.614 \\pm 0.0022$ — more than **100 standard errors away** from the true asymptotic thinning index $0.380$ — while overpredicting viscosity at both ends by $> 40$ %. Including Kennedy–O'Hagan GP discrepancy widens $\\mathrm{SE}(\\hat n)$ honestly by $26\\times$ to $\\pm 0.058$ and tracks the curved flow response $f_{\\mathrm{phys}} + \\hat\\delta$ accurately inside the shaded 95 % band.
- **Panel (b) — Structural residual pattern versus false white-noise confidence:** Naive residuals (crimson squares) form a deterministic inverted-U arch ten times wider than the falsely narrow peach $\\pm 1.96\\mathrm{SE}$ regression band. Whenever calibration residuals vary smoothly across an operating variable rather than alternating randomly like white sensor noise, augmenting the likelihood with $\\delta(x)$ (solid cobalt curve) diagnoses the missing constitutive physics — here, the finite polymer relaxation time $\\lambda$.

## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 15.1:</strong> Check the algebraic limits of $\\hat\\theta_j = (1 - B_j)\\bar y_j + B_j\\hat\\mu$ with $B_j = (\\sigma^2/n_j)/(\\tau^2 + \\sigma^2/n_j)$ when (a) $\\tau \\to 0$ and (b) $\\tau \\to \\infty$.</summary>

(a) When $\\tau \\to 0$ (zero true lot-to-lot variation), $B_j \\to 1$ for every lot and precision weights $w_j = 1/(\\sigma^2/n_j) = n_j/\\sigma^2$ weight lots strictly by sample count $n_j$, so every $\\hat\\theta_j$ collapses identically onto the **complete-pooling** sample average $\\sum n_j\\bar y_j / \\sum n_j$. (b) When $\\tau \\to \\infty$ (vastly different independent lots), $B_j \\to 0$ and every $\\hat\\theta_j \\to \\bar y_j$, recovering **no-pooling** separate lot averages.
</details>

<details>
<summary><strong>Question 15.2:</strong> If the rheometer operator in Case Study 2 increases sample size from $n = 24$ points to $n = 2400$ points across the same shear-rate window $[0.06, 160]$ $\\mathrm{s}^{-1}$, what happens to the naive white-noise 95 % confidence interval on flow index $n$?</summary>

Under white-noise least squares, the biased point estimate $\\hat n \\approx 0.614$ converges to the Kullback–Leibler pseudo-true chord slope over $[0.06, 160]$ $\\mathrm{s}^{-1}$, while its reported standard error shrinks by $\\sqrt{100} = 10\\times$ to $\\pm 0.00022$. Collecting $100\\times$ more data without acknowledging structural model discrepancy makes the wrong power-law slope $10\\times$ more overconfident.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["15_hierarchical_and_discrepancy"], 1))),
    md(
        """## References

1. **Efron, B., & Morris, C.** (1977). Stein's paradox in statistics. *Scientific American*, **236**(5), 119–127. https://doi.org/10.1038/scientificamerican0577-119
2. **Paule, R. C., & Mandel, J.** (1982). Consensus values and weighting factors. *Journal of Research of the National Bureau of Standards*, **87**(5), 377–385. https://doi.org/10.6028/jres.087.022
3. **Kennedy, M. C., & O'Hagan, A.** (2001). Bayesian calibration of computer models. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, **63**(3), 425–464. https://doi.org/10.1111/1467-9868.00294
4. **Macosko, C. W.** (1994). *Rheology: Principles, Measurements, and Applications*. Wiley-VCH. ISBN 978-0-471-18575-8."""
    ),
]

# ============================================================================
# Chapter 16: Sequential Testing (Wald SPRT) and Interim Stopping
# ============================================================================
CHAPTERS_09_16["16_sequential_testing_sprt"] = [
    md(
        colab_badge("notebooks/16_sequential_testing_sprt.ipynb")
        + "\n\n"
        + """# 16 · Sequential Testing (Wald SPRT) and Interim Stopping

**Prerequisites:** [Volume I Ch. 05 (Hypothesis Tests)](https://ktwyw.github.io/engstat/notebooks/hypothesis-tests), [Volume I Ch. 06 (Sample Size & Statistical Power)](https://ktwyw.github.io/engstat/notebooks/power-and-equivalence), [Volume I Ch. 16 (Lot Acceptance Sampling)](https://ktwyw.github.io/engstat/notebooks/acceptance-sampling), likelihood ratios | **Estimated Study Time:** 85 minutes

Destructive hydro-burst testing of filament-wound composite hydrogen tanks costs thousands of dollars per vessel, and pilot-plant catalyst deactivation trials consume three days of reactor time per run. Under a classical fixed-sample-size protocol sized for $\\alpha = 0.05$ and $\\beta = 0.10$ (meaning $90$ % statistical power), an engineer testing whether mean burst pressure meets $\\mu_0 = 42.0$ MPa versus degraded $\\mu_1 = 39.5$ MPa under repeatability $\\sigma = 3.0$ MPa must burst $n_{\\mathrm{fixed}} = 13$ vessels before looking at the outcome — even if the first 4 vessels already burst dangerously low near $36$ MPa.

Tempted to save hardware, engineers frequently **peek** at a standard fixed-sample $t$ or $Z$ test after every specimen (or every 5 runs) and stop early whenever nominal $p < 0.05$. That informal peeking breaks the single-look sampling distribution: checking $p < 0.05$ across 5 interim looks inflates the true Type-I false-alarm rate from $5$ % to over $14$ %, and peeking after every specimen over 25 runs inflates false alarms past $25$ %. Abraham Wald's **Sequential Probability Ratio Test (SPRT)** and group-sequential **O'Brien–Fleming / Pocock** interim boundaries solve this dilemma rigorously — cutting expected destructively tested specimens nearly in half while preserving guaranteed overall error rates.

### Learning Objectives

1. **Conceptual:** Explain why repeated peeking at fixed-sample $p < 0.05$ thresholds inflates Type-I error, how Wald's log-likelihood ratio boundaries $(B, A)$ control both $(\\alpha, \\beta)$ continuously after every specimen, and when fixed-horizon group-sequential boundaries (O'Brien–Fleming versus Pocock) are preferred over open-ended SPRT.
2. **Algorithmic:** Implement Gaussian and Binomial cumulative log-likelihood ratio paths, Wald's analytical Operating Characteristic (OC) and Average Sample Number (ASN) curves (including the smooth L'Hôpital peak where $\\mathbb{E}[Z] = 0$ holds), and multi-look Brownian quadrature in plain NumPy/SciPy.
3. **Verification:** Cross-check plain-NumPy implementations against `sequential.sprt_normal`, `sequential.sprt_binomial`, `sequential.sprt_oc_asn`, and `sequential.group_sequential_bounds`, verifying analytical ASN savings against 4000 Monte Carlo burst-test trajectories per mean level."""
    ),
    setup_cell(
        [
            "from scipy import stats",
            "from engstat_adv import sequential, viz",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### Wald's Sequential Probability Ratio Test (SPRT)

Suppose observations $X_1, X_2, \\dots$ arrive one specimen at a time, and we wish to decide between acceptable baseline quality $H_0 \\colon \\theta = \\theta_0$ (with Type-I false-rejection tolerance $\\alpha$ allowed) and degraded quality $H_1 \\colon \\theta = \\theta_1$ (with Type-II missed-detection tolerance $\\beta$ allowed). After specimen $m$, Wald (1945) accumulates the **log-likelihood ratio** $\\Lambda_m = \\sum_{i=1}^m Z_i$, where each single-specimen increment $Z_i = \\ln[f(X_i \\mid \\theta_1) / f(X_i \\mid \\theta_0)]$ measures the log-odds evidence favoring $H_1$ over $H_0$.

For a Gaussian burst-pressure stream $X_i \\sim \\mathcal{N}(\\mu, \\sigma^2)$ with known repeatability $\\sigma$, each increment $Z_i$ is proportional to how far $X_i$ falls past the midpoint $(\\mu_0 + \\mu_1)/2$ toward $\\mu_1$:

$$
Z_i = \\frac{\\mu_1 - \\mu_0}{\\sigma^2}\\left(X_i - \\frac{\\mu_0 + \\mu_1}{2}\\right), \\qquad
B = \\ln\\!\\left(\\frac{\\beta}{1 - \\alpha}\\right) < \\Lambda_m < \\ln\\!\\left(\\frac{1 - \\beta}{\\alpha}\\right) = A.
$$

After each specimen $m$, we **accept the null hypothesis** $H_0$ immediately if $\\Lambda_m \\le B$, **reject the null in favor of the alternative** $H_1$ immediately if $\\Lambda_m \\ge A$, and **continue to the next specimen** $m + 1$ only while $\\Lambda_m \\in (B, A)$. By Wald's likelihood-ratio martingale identity (neglecting discrete overshoot past the walls), $(B, A)$ enforce Type-I error $\\le \\alpha / (1 - \\beta) \\approx \\alpha$ and Type-II error $\\le \\beta$.

### Operating Characteristic (OC) and Average Sample Number (ASN) Curves

What if true mean burst strength $\\theta$ sits somewhere *between* $\\theta_0$ and $\\theta_1$? For any true parameter $\\theta$, let $h(\\theta) \\ne 0$ be the unique nonzero root of the moment-generating identity $\\mathbb{E}\\mathstrut_{\\theta}[e^{h Z}] = 1$; for Gaussian $Z$ with mean $\\mu_Z = \\frac{\\mu_1 - \\mu_0}{\\sigma^2}(\\theta - \\frac{\\mu_0 + \\mu_1}{2})$ and variance $\\sigma_Z^2 = [(\\mu_1 - \\mu_0)/\\sigma]^2$, this tilt root has the exact closed form $h(\\theta) = -2\\mu_Z / \\sigma_Z^2 = [(\\mu_0 - \\theta) + (\\mu_1 - \\theta)] / (\\mu_1 - \\mu_0)$.

Applying optional stopping to the exponential martingale $e^{h\\Lambda_M}$ and to $\\Lambda_M - M\\mathbb{E}\\mathstrut_{\\theta}[Z]$ yields Wald's **Operating Characteristic** $\\mathrm{OC}(\\theta) = \\mathbb{P}\\mathstrut_{\\theta}(\\text{Accept } H_0)$ and **Average Sample Number** $\\mathrm{ASN}(\\theta) = \\mathbb{E}\\mathstrut_{\\theta}[M]$. In the ASN equation below, the numerator measures expected stopping log-likelihood at exit, and the denominator $\\mathbb{E}\\mathstrut_{\\theta}[Z]$ measures average drift per specimen — approaching the finite L'Hôpital peak ${-A B / \\mathrm{Var}(Z)}$ when drift vanishes at the midpoint $h = 0$:

$$
\\begin{aligned}
\\mathrm{OC}(\\theta) &\\approx \\frac{\\exp[h(\\theta)A] - 1}{\\exp[h(\\theta)A] - \\exp[h(\\theta)B]}, \\\\
\\mathrm{ASN}(\\theta) &\\approx \\frac{B\\,\\mathrm{OC}(\\theta) + A\\,[1 - \\mathrm{OC}(\\theta)]}{\\mathbb{E}_{\\theta}[Z]}.
\\end{aligned}
$$

### Fixed-Horizon Group-Sequential Interim Boundaries: O'Brien–Fleming vs Pocock

Because open-ended SPRT has a random stopping time that peaks near the indifferent midpoint $\\theta^{\\ast} = (\\mu_0 + \\mu_1)/2$, plant trials with fixed reactor schedules often prefer **group-sequential designs** (Pocock 1977; O'Brien & Fleming 1979; Jennison & Turnbull 1999) that cap total sample size at $N_{\\max}$ and inspect cumulative standardized test statistics $Z_k$ at $K$ scheduled information fractions $t_k = k / K \\in (0, 1]$:

$$
\\begin{aligned}
\\text{Pocock: } c_k &= C_P \\quad (\\text{constant } Z\\text{ cutoff}), \\\\
\\text{O'Brien–Fleming: } c_k &= \\frac{C_{\\mathrm{OBF}}}{\\sqrt{t_k}} \\quad (c_K \\approx z_{1 - \\alpha/2}),
\\end{aligned}
$$

where $C_P$ or $C_{\\mathrm{OBF}}$ is solved by recursive 1D Gaussian quadrature over correlated Brownian increments $B(t_k) = \\sqrt{t_k}Z_k$ so total cumulative Type-I error across all $K$ looks equals $\\alpha$ **exactly**.

| Symbol | Meaning | Units |
|---|---|---|
| $Z_i, \\Lambda_m$ | Per-specimen log-likelihood ratio and cumulative LLR after $m$ specimens | dimensionless (nats) |
| $B, A$ | Lower accept $H_0$ wall $\\ln[\\beta/(1-\\alpha)]$ and upper accept $H_1$ wall $\\ln[(1-\\beta)/\\alpha]$ | dimensionless (nats) |
| $\\mathrm{OC}(\\theta), \\mathrm{ASN}(\\theta)$ | Probability of accepting $H_0$ and expected specimens tested at true parameter $\\theta$ | probability; specimens |
| $K, t_k = k / K$ | Total scheduled interim looks and cumulative information fraction at look $k$ | count; dimensionless |
| $c_k$ | Two-sided critical boundary $\\lvert Z_k \\rvert \\ge c_k$ preserving overall Type-I error $\\alpha$ | dimensionless |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

Let us implement Gaussian SPRT path evaluation and Wald's analytical OC/ASN curve (including a smooth L'Hôpital transition near zero tilt) in plain NumPy and cross-check against `engstat_adv.sequential`:

1. **Cumulative LLR and first-passage index:** Compute walls $B = \\ln(\\beta / (1 - \\alpha))$ and $A = \\ln((1 - \\beta) / \\alpha)$, accumulate `llr = np.cumsum(delta * (x - midpoint) / sigma)` where `delta = (mu1 - mu0) / sigma`, and stop at the *first* index `np.flatnonzero((llr <= B) | (llr >= A))[0]`.
2. **Cancellation-free OC and ASN near zero drift:** At the midpoint $\\theta^{\\ast} = (\\mu_0 + \\mu_1)/2$, both numerator and denominator of $\\mathrm{OC}(\\theta)$ and $\\mathrm{ASN}(\\theta)$ vanish as $0 / 0$. Using smooth Taylor helpers $\\phi_1(u) = \\mathrm{expm1}(u)/u \\to 1 + u/2$ and $\\phi_2(u) = (\\mathrm{expm1}(u) - u)/u^2 \\to 1/2 + u/6$ evaluates the midpoint limit $\\mathrm{OC}(\\theta^{\\ast}) = A / (A - B)$ and $\\mathrm{ASN}(\\theta^{\\ast}) = {-A B / \\delta^2}$ continuously without branching jumps.

> **Common Pitfalls and Watch-Outs:**
> - **Neglecting discrete boundary overshoot when single-step increments are large:** Wald's analytical formulas $A, B$ and $\\mathrm{ASN}(\\theta)$ assume $\\Lambda_M$ exits right on $A$ or $B$; when effect size $\\lvert \\mu_1 - \\mu_0 \\rvert / \\sigma \\lesssim 1.2$, discrete overshoot makes actual error rates slightly *more conservative* (smaller than $\\alpha$ and $\\beta$ targets) and simulated $\\mathbb{E}[M]$ slightly higher by $0.5\\text{–}1.2$ specimens, which Monte Carlo simulation quantifies directly.
> - **Adjusting p-values informally without pre-specifying look schedules:** Both SPRT and group-sequential boundaries require fixing the stopping design *before* inspecting test outcomes."""
    ),
    code(
        """# Composite hydrogen tank burst test: H0: mu0 = 42.0 MPa vs H1: mu1 = 39.5 MPa (sigma = 3.0 MPa)
mu0, mu1, sig_b = 42.0, 39.5, 3.0
alpha_s, beta_s = 0.05, 0.10
B_wall = float(np.log(beta_s / (1.0 - alpha_s)))
A_wall = float(np.log((1.0 - beta_s) / alpha_s))

rng_s = np.random.default_rng(1600)
burst_degraded = rng_s.normal(mu1, sig_b, size=25)

# Step 1: Plain-NumPy Gaussian SPRT LLR path and stopping rule
delta_s = (mu1 - mu0) / sig_b
mid_s = 0.5 * (mu0 + mu1)
llr_manual = np.cumsum(delta_s * ((burst_degraded - mid_s) / sig_b))
hit_idx = int(np.flatnonzero((llr_manual <= B_wall) | (llr_manual >= A_wall))[0])

sprt_pkg = sequential.sprt_normal(burst_degraded, mu0=mu0, mu1=mu1, sigma=sig_b, alpha=alpha_s, beta=beta_s)

# Step 2: Plain-NumPy analytical Wald OC & ASN across mu_grid (including exact midpoint 40.75 MPa)
mu_grid = np.linspace(38.0, 43.5, 23)  # index 11 is exact midpoint 40.75 MPa where h == 0
var_z = delta_s**2
oc_manual = np.empty_like(mu_grid)
asn_manual = np.empty_like(mu_grid)

for i, th in enumerate(mu_grid):
    h = ((mu0 - th) + (mu1 - th)) / (mu1 - mu0)
    if abs(h) < 1e-6:
        oc_manual[i] = A_wall / (A_wall - B_wall)
        asn_manual[i] = (-A_wall * B_wall) / var_z
    else:
        ea, eb = np.expm1(h * A_wall), np.expm1(h * B_wall)
        oc_manual[i] = ea / (ea - eb)
        mu_z = -0.5 * var_z * h
        asn_manual[i] = (oc_manual[i] * B_wall + (1.0 - oc_manual[i]) * A_wall) / mu_z

oc_asn_pkg = sequential.sprt_oc_asn(mu_grid, theta0=mu0, theta1=mu1, alpha=alpha_s, beta=beta_s, kind="normal", sigma=sig_b)

heading("Plain-NumPy SPRT Path & Analytical OC/ASN vs engstat_adv.sequential")
print(f"Degraded lot stop : manual n = {hit_idx + 1} (LLR = {llr_manual[hit_idx]:.4f}) vs pkg n = {sprt_pkg.n_used} ({sprt_pkg.decision})")
print(f"Max |OC diff|     = {np.max(np.abs(oc_manual - oc_asn_pkg.oc_accept_h0)):.3e}")
print(f"Max |ASN diff|    = {np.max(np.abs(asn_manual - oc_asn_pkg.asn)):.3e} | Midpoint ASN(40.75) = {asn_manual[11]:.3f} vs fixed_n = {oc_asn_pkg.fixed_n}")

assert hit_idx + 1 == sprt_pkg.n_used
assert np.allclose(llr_manual, sprt_pkg.llr_path, rtol=1e-13)
assert np.allclose(oc_manual, oc_asn_pkg.oc_accept_h0, rtol=1e-11)
assert np.allclose(asn_manual, oc_asn_pkg.asn, rtol=1e-11)"""
    ),
    md(
        """## Case Study 1: Destructive Composite-Tank Burst Trajectories and Monte Carlo ASN Savings

Let us trace two physical composite-vessel burst lots in Figure 16.1(a) — an on-spec baseline lot with $\\mu = 42.0$ MPa and a resin-starved degraded lot with $\\mu = 39.5$ MPa — and verify Wald's analytical ASN curve in Figure 16.1(b) against $4000$ simulated sequential burst campaigns at each true strength level."""
    ),
    code(
        """rng_burst = np.random.default_rng(1610)
lot_good = rng_burst.normal(mu0, sig_b, size=20)
lot_bad = burst_degraded[:20]

res_good = sequential.sprt_normal(lot_good, mu0=mu0, mu1=mu1, sigma=sig_b, alpha=alpha_s, beta=beta_s)
res_bad = sequential.sprt_normal(lot_bad, mu0=mu0, mu1=mu1, sigma=sig_b, alpha=alpha_s, beta=beta_s)

# Monte Carlo verification of stopping sample count across 10 true mean burst strengths (4000 trials each)
mu_mc_pts = np.linspace(38.5, 43.0, 10)
n_trials, max_cap = 4000, 120
mc_mean_n = np.empty_like(mu_mc_pts)
mc_accept_h0 = np.empty_like(mu_mc_pts)

for j, mu_true_j in enumerate(mu_mc_pts):
    X_sim = rng_burst.normal(mu_true_j, sig_b, size=(n_trials, max_cap))
    LLR_sim = np.cumsum(delta_s * ((X_sim - mid_s) / sig_b), axis=1)
    crossed = (LLR_sim <= B_wall) | (LLR_sim >= A_wall)
    has_hit = np.any(crossed, axis=1)
    first_idx = np.where(has_hit, np.argmax(crossed, axis=1), max_cap - 1)
    mc_mean_n[j] = float(np.mean(first_idx + 1))
    final_llr = LLR_sim[np.arange(n_trials), first_idx]
    mc_accept_h0[j] = float(np.mean(final_llr <= B_wall))

mu_fine = np.linspace(38.0, 43.5, 120)
wald_fine = sequential.sprt_oc_asn(mu_fine, theta0=mu0, theta1=mu1, alpha=alpha_s, beta=beta_s, kind="normal", sigma=sig_b)

heading("Destructive Burst-Test SPRT Summary (Fixed-n Baseline = 13 Vessels)")
print(f"On-spec lot (42.0 MPa)   -> {res_good.decision} after n = {res_good.n_used} tanks")
print(f"Degraded lot (39.5 MPa)  -> {res_bad.decision} after n = {res_bad.n_used} tanks")
print(
    f"Analytical ASN(H0) = {wald_fine.asn[np.argmin(np.abs(mu_fine - mu0))]:.2f}, "
    f"ASN(H1) = {wald_fine.asn[np.argmin(np.abs(mu_fine - mu1))]:.2f} vs Fixed n = {wald_fine.fixed_n}"
)

fig, (ax1, ax2) = plotting.figure(1, 2)

ax1.axhspan(B_wall, A_wall, color=plotting.COLORS["ice"], alpha=0.45, lw=0)
ax1.axhline(A_wall, color=plotting.COLORS["crimson"], ls="--", lw=1.3, label=f"Reject $H_0$ ($A = +{A_wall:.2f}$)")
ax1.axhline(B_wall, color=plotting.COLORS["cobalt"], ls="--", lw=1.3, label=f"Accept $H_0$ ($B = {B_wall:.2f}$)")
n_b = res_bad.n_used
n_g = res_good.n_used
ax1.plot(np.arange(1, n_b + 1), res_bad.llr_path[:n_b], "s-", color=plotting.COLORS["crimson"], ms=4.2, lw=1.55, label=f"Degraded lot (stop $n={n_b}$)")
ax1.plot(np.arange(1, n_g + 1), res_good.llr_path[:n_g], "o-", color=plotting.COLORS["cobalt"], ms=4.2, lw=1.55, label=f"On-spec lot (stop $n={n_g}$)")
ax1.set_xlabel("Sequentially burst composite vessels $m$ (-)")
ax1.set_ylabel("Cumulative log-likelihood ratio $\\\\Lambda_m$ (-)")
ax1.legend(loc="center left")
plotting.panel_label(ax1, "(a)", "Sequential LLR trajectories")

ax2.axhline(wald_fine.fixed_n, color=plotting.COLORS["ink"], ls="--", lw=1.35, label=f"Fixed-sample test ($n = {wald_fine.fixed_n}$)")
ax2.plot(mu_fine, wald_fine.asn, "-", color=plotting.COLORS["cobalt"], lw=1.8, label="Wald analytical $\\\\mathrm{ASN}(\\\\mu)$")
ax2.plot(mu_mc_pts, mc_mean_n, "o", color=plotting.COLORS["crimson"], ms=4.6, label="Monte Carlo $\\\\mathbb{E}[N]$ (with overshoot)")
ax2.axvline(mu1, color=plotting.COLORS["muted"], ls=":", lw=1.05)
ax2.axvline(mu0, color=plotting.COLORS["muted"], ls=":", lw=1.05)
ax2.set_ylim(2.0, 15.0)
ax2.set_xlabel("True lot mean burst pressure $\\\\mu$ (MPa)")
ax2.set_ylabel("Expected vessels burst $\\\\mathbb{E}[N]$ (-)")
ax2.legend(loc="lower right")
plotting.panel_label(ax2, "(b)", "SPRT savings vs fixed-n test")
plt.show()

# Verify ~40-50 % average sample reduction at H0 and H1 while keeping Type-I/II errors below (alpha, beta)
idx_mc_h0 = int(np.argmin(np.abs(mu_mc_pts - mu0)))
assert mc_mean_n[idx_mc_h0] < 0.65 * wald_fine.fixed_n
assert (1.0 - mc_accept_h0[idx_mc_h0]) <= alpha_s + 0.005"""
    ),
    md(
        """**How to Read Figure 16.1:**
- **Panel (a) — Sequential burst-test trajectories hitting Wald's stopping walls:** Each burst vessel below the $40.75$ MPa midpoint steps $\\Lambda_m$ upward toward the dashed crimson rejection wall $A = +2.890$, while each strong vessel above $40.75$ MPa steps $\\Lambda_m$ downward toward the dashed cobalt acceptance wall $B = -2.251$. Both the degraded lot (crimson squares) and the on-spec lot (cobalt circles) reach decisive stopping decisions in roughly half of the 13 vessels required by a fixed-sample protocol.
- **Panel (b) — Analytical Wald ASN curve versus discrete-overshoot Monte Carlo verification:** Compared against the dashed black fixed-sample baseline requiring $n_{\\mathrm{fixed}} = 13$ vessels, Wald's analytical $\\mathrm{ASN}(\\mu)$ (solid cobalt curve) requires only $5.74$ vessels under $H_0$ at $42.0$ MPa and $6.84$ vessels under $H_1$ at $39.5$ MPa — saving nearly $50$ % of destructively tested hardware. Notice how the crimson Monte Carlo circles sit roughly $1.5$ to $4$ vessels above the no-overshoot analytical curve because discrete single-vessel increments jump past $A$ and $B$ — briefly peaking at $13.7$ vessels right at the indifferent midpoint $40.75$ MPa while cutting expected destructive tests to $7.5$ vessels at $H_0$ and $8.9$ vessels at $H_1$ and holding realized Type-I false alarms even safer around $3.4$ % versus nominal $5.0$ %.

## Case Study 2: Quantifying False-Alarm Inflation from Informal Peeking and Restoring Exact Alpha via Group-Sequential Boundaries

Suppose a 25-run pilot catalyst trial schedules $K = 5$ interim reviews after runs $5, 10, 15, 20,$ and $25$, corresponding to information fractions $t_k \\in \\{0.2, 0.4, 0.6, 0.8, 1.0\\}$. We simulate 50 000 null catalyst trials where $H_0$ holds to measure how severely naive $\\lvert Z_k \\rvert \\ge 1.960$ peeking at nominal $p < 0.05$ inflates false alarms, and show how `sequential.group_sequential_bounds` restores exact $5.00$ % cumulative Type-I error under O'Brien–Fleming and Pocock designs."""
    ),
    code(
        """K_looks = 5
obf_5 = sequential.group_sequential_bounds(K_looks, alpha=0.05, design="obrien_fleming")
poc_5 = sequential.group_sequential_bounds(K_looks, alpha=0.05, design="pocock")

heading("5-Look Group-Sequential Critical Boundaries (Overall Two-Sided Alpha = 0.05)")
print(obf_5.summary())
print(poc_5.summary())

# Simulate 50,000 null Brownian paths across K = 1..12 interim peeks to measure false-alarm inflation
rng_gs = np.random.default_rng(1622)
n_sim_gs = 50000
K_sweep = np.arange(1, 13)
naive_fwer = np.empty(K_sweep.size, dtype=float)
obf_fwer = np.empty(K_sweep.size, dtype=float)

for idx_k, kv in enumerate(K_sweep):
    dW = rng_gs.normal(0.0, 1.0 / np.sqrt(kv), size=(n_sim_gs, kv))
    B_path = np.cumsum(dW, axis=1)
    t_frac = np.arange(1, kv + 1, dtype=float) / kv
    Z_path = np.abs(B_path) / np.sqrt(t_frac)[None, :]
    naive_fwer[idx_k] = float(np.mean(np.any(Z_path >= 1.959964, axis=1)))
    b_obf_k = sequential.group_sequential_bounds(int(kv), alpha=0.05, design="obrien_fleming").z_bounds
    obf_fwer[idx_k] = float(np.mean(np.any(Z_path >= b_obf_k[None, :], axis=1)))

fig, (ax1, ax2) = plotting.figure(1, 2)

ax1.plot(obf_5.looks, obf_5.z_bounds, "o-", color=plotting.COLORS["cobalt"], lw=1.75, label="O'Brien–Fleming $C_{\\\\mathrm{OBF}}/\\\\sqrt{t_k}$")
ax1.plot(poc_5.looks, poc_5.z_bounds, "s-", color=plotting.COLORS["cerulean"], lw=1.75, label="Pocock constant $C_P = 2.413$")
ax1.axhline(1.960, color=plotting.COLORS["crimson"], ls="--", lw=1.35, label="Naive fixed-$n$ ($Z = 1.960$)")
ax1.set_xticks(obf_5.looks)
ax1.set_ylim(1.7, 4.9)
ax1.set_xlabel("Scheduled interim look $k$ ($t_k = k / 5$)")
ax1.set_ylabel("Two-sided critical $|Z_k|$ threshold (-)")
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "Interim stopping boundaries (K = 5)")

ax2.plot(K_sweep, 100.0 * naive_fwer, "s--", color=plotting.COLORS["crimson"], lw=1.7, label="Naive $p < 0.05$ peeking")
ax2.plot(K_sweep, 100.0 * obf_fwer, "o-", color=plotting.COLORS["cobalt"], lw=1.75, label="O'Brien–Fleming controlled")
ax2.axhline(5.0, color=plotting.COLORS["ink"], ls=":", lw=1.2, label="Nominal $5.0$ % Type-I target")
ax2.set_xlabel("Number of interim peeks $K$ (-)")
ax2.set_ylabel("Realized overall false-alarm rate (%)")
ax2.set_ylim(2.0, 24.0)
ax2.legend(loc="upper left")
plotting.panel_label(ax2, "(b)", "False alarms from peeking")
plt.show()

assert np.isclose(obf_5.cumulative_alpha, 0.05, rtol=1e-10)
assert np.isclose(poc_5.cumulative_alpha, 0.05, rtol=1e-10)
assert naive_fwer[4] > 0.13 and abs(obf_fwer[4] - 0.05) < 0.004"""
    ),
    md(
        """**How to Read Figure 16.2:**
- **Panel (a) — Exact five-look O'Brien–Fleming versus Pocock critical boundaries:** Across $K = 5$ looks, Pocock's flat threshold (cerulean squares) demands $\\lvert Z_k \\rvert \\ge 2.413$ (nominal $p \\le 0.0158$ per look) at every stage — making early stopping straightforward if a large shift occurs, at the price of a stiff final-look hurdle of $2.413$ instead of $1.960$. O'Brien–Fleming (cobalt circles) demands strong evidence at Look 1 where $\\lvert Z_1 \\rvert \\ge 4.562$ holds (stopping early only for unmistakable runaway shifts) and relaxes as $1/\\sqrt{t_k}$ down to $\\lvert Z_5 \\rvert = 2.040$ at the final look — sacrificing almost zero final-sample power relative to a single fixed-sample test at $1.960$ (dashed crimson line).
- **Panel (b) — Monte Carlo audit of Type-I error inflation under informal peeking:** Peeking with naive $\\lvert Z_k \\rvert \\ge 1.960$ (crimson squares) drives false alarms to $14.2$ % at $K = 5$ looks and past $20$ % by $K = 12$ looks, whereas O'Brien–Fleming boundaries (cobalt circles) hold overall false-alarm risk flat at $5.0$ % across every look count $K$.

## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 16.1:</strong> When should a testing team choose Wald's continuous SPRT versus a 4- or 5-look O'Brien–Fleming group-sequential plan?</summary>

Choose **Wald's SPRT** when specimens are tested one at a time on a single rig (such as destructive vessel burst tests or sequential incoming lot acceptance) with a well-defined minimum unacceptable shift $\\theta_1$: SPRT minimizes expected sample size at $\\theta_0$ and $\\theta_1$. Choose **O'Brien–Fleming group-sequential bounds** when maximum budget/duration $N_{\\max}$ must be capped rigidly in advance (such as a 25-run pilot campaign or multi-rig batch schedule) and reviews naturally occur in batches without risking an open-ended walk near the indifferent midpoint.
</details>

<details>
<summary><strong>Question 16.2:</strong> For $K = 5$ scheduled looks at overall $\\alpha = 0.05$, a Bonferroni correction sets each look cutoff at $\\alpha / 5 = 0.010$, requiring $\\lvert Z_k \\rvert \\ge 2.576$, whereas Pocock's exact constant cutoff is noticeably lower at $\\lvert Z_k \\rvert \\ge 2.413$ with nominal $p = 0.0158$. Why is Pocock able to use a smaller cutoff without exceeding $\\alpha = 0.05$?</summary>

Consecutive cumulative test statistics $Z_1, \\dots, Z_5$ share overlapping earlier observations with positive correlation $\\mathrm{Corr}(Z_j, Z_k) = \\sqrt{j / k} > 0$. Bonferroni's union bound $\\sum_{k=1}^5 \\mathbb{P}(\\lvert Z_k \\rvert \\ge c)$ treats the 5 looks as disjoint worst-case events, double-counting paths that cross the boundary at Look 2 and stay above it at Looks 3–5. Integrating the exact correlated Brownian continuation density accounts for that positive overlap and recovers extra detection power.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["16_sequential_testing_sprt"], 1))),
    md(
        """## References

1. **Wald, A.** (1945). Sequential tests of statistical hypotheses. *The Annals of Mathematical Statistics*, **16**(2), 117–186. https://doi.org/10.1214/aoms/1177731118
2. **Pocock, S. J.** (1977). Group sequential methods in the design and analysis of clinical trials. *Biometrika*, **64**(2), 191–199. https://doi.org/10.1093/biomet/64.2.191
3. **O'Brien, P. C., & Fleming, T. R.** (1979). A multiple testing procedure for clinical trials. *Biometrics*, **35**(3), 549–556. https://doi.org/10.2307/2530245
4. **Jennison, C., & Turnbull, B. W.** (1999). *Group Sequential Methods with Applications to Clinical Trials*. Chapman & Hall/CRC. https://doi.org/10.1201/9780367805326"""
    ),
]
