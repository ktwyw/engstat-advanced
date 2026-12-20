"""Generator definitions for Chapters 01 through 08 of engstat-advanced."""

from __future__ import annotations

from _exercises import EXERCISES
from _helpers import code, colab_badge, md, setup_cell

# ---------------------------------------------------------------------------
# Chapter 01 · Autocorrelated Process Streams and Innovation Charts
# ---------------------------------------------------------------------------
_CH01 = [
    md(
        colab_badge("notebooks/01_autocorrelated_spc.ipynb")
        + "\n\n"
        """# 01 · Autocorrelated Process Streams and Innovation Charts

**Prerequisites:** [Volume I Ch. 03 (Confidence Intervals)](https://ktwyw.github.io/engstat/notebooks/confidence-and-tolerance-intervals), [Volume I Ch. 11 (Shewhart & EWMA Control Charts)](https://ktwyw.github.io/engstat/notebooks/spc-and-capability), first-order linear differential balances | **Estimated Study Time:** 60 min

An online infrared analyzer samples outlet reactant conversion every $\\Delta t = 2$ min on a continuous stirred-tank reactor (`cstr_autocorr`, synthetic teaching dataset, $N = 240$ readings) whose mean hydraulic residence time is $\\tau \\approx 6.1$ min. Because fluid elements remain inside the vessel across several sampling intervals, consecutive conversion readings inherit strong residence-time memory with lag-1 autocorrelation $\\phi_1 = \\exp(-\\Delta t / \\tau) \\approx 0.72$. When a process engineer applies an elementary Shewhart individuals and moving-range chart that assumes independent, identically distributed readings, two failures occur at once:

1. **Shrunken moving ranges trigger chronic false alarms:** Adjacent readings stay close to one another, shrinking the expected span-2 moving range by $\\sqrt{1 - \\phi_1}$. The moving-range spread estimator understates true process variability by roughly 40 percent and rings constant false alarms while the reactor is operating normally.
2. **Inflated uncertainty of time averages:** Slow, persistent meanders reduce the information content of $n$ consecutive samples to an effective independent sample size $n_{\\mathrm{eff}} = n(1 - \\phi_1)/(1 + \\phi_1)$, so a 160-point shift log carries the statistical precision of only about 33 independent laboratory assays.

### Learning Objectives

- **Conceptual:** Explain why positive residence-time autocorrelation simultaneously shrinks short-lag moving ranges and inflates the standard error of time-averaged reactor metrics.
- **Algorithmic:** Compute positive-definite sample autocorrelations, Bartlett large-lag confidence bands, effective sample size $n_{\\mathrm{eff}}$, and stationary first-order autoregressive one-step-ahead innovation residuals in plain NumPy.
- **Verification:** Cross-check from-scratch NumPy diagnostics against `autocorr.acf`, `autocorr.effective_sample_size`, and `autocorr.residual_chart` on `cstr_autocorr`, and verify by Monte Carlo simulation that correlated block-mean spread scales as $\\sigma_X / \\sqrt{n_{\\mathrm{eff}}}$."""
    ),
    setup_cell(
        [
            "from engstat_adv import autocorr, datasets, mspc",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### 1. Sample Autocorrelation and Bartlett Large-Lag Uncertainty

Consider a weakly stationary process stream $X_1, X_2, \\dots, X_n$ fluctuating around steady-state mean $\\mu$ with marginal variance $\\sigma_X^2$. Whenever a tank, furnace, or distillation column is sampled faster than its physical holdup time, a positive excursion at tick $t - k$ tends to be followed by another positive excursion $k$ ticks later.

To measure that persistence without creating ill-conditioned matrices, we form the sample autocorrelation $\\hat r_k$: the numerator sums lagged deviation cross-products $(x_t - \\bar x)(x_{t-k} - \\bar x)$ over the $n - k$ overlapping pairs, while the denominator divides by the *total* sum of squared deviations across all $n$ readings so the resulting Toeplitz correlation matrix stays positive-semidefinite at every sample size. Once true correlations vanish beyond lag $q$, Bartlett's (1946) large-lag formula shows how the standard error of $\\hat r_k$ accumulates earlier squared correlations and decays as $1 / \\sqrt{n}$:

$$
\\hat r_k = \\frac{\\sum_{t=k+1}^{n} (x_t - \\bar x)(x_{t-k} - \\bar x)}{\\sum_{t=1}^{n} (x_t - \\bar x)^2},
\\qquad
\\mathrm{SE}(\\hat r_k) = \\sqrt{\\frac{1 + 2\\sum_{j=1}^{k-1} \\hat r_j^2}{n}}.
$$

### 2. Residence-Time Memory, Moving-Range Bias, and Effective Sample Size

Linearizing a first-order isothermal CSTR species balance around steady-state conversion $\\mu$ under white feed-disturbance shocks $e_t \\sim \\mathcal{N}(0, \\sigma_e^2)$ sampled every $\\Delta t$ produces a first-order autoregressive stream, denoted $\\mathrm{AR}(1)$. Each reading carries over fraction $\\phi_1 \\in (-1, 1)$ of the previous deviation plus fresh disturbance $e_t$, so geometric accumulation of past shocks raises marginal process variance to $\\sigma_X^2 = \\sigma_e^2 / (1 - \\phi_1^2)$.

Positive carryover pulls short-term and long-term spreads in opposite directions in the three formulas below. Consecutive differences satisfy $\\mathrm{Var}(X_t - X_{t-1}) = 2\\sigma_X^2(1 - \\phi_1)$ rather than $2\\sigma_X^2$, shrinking the expected span-2 moving range by $\\sqrt{1 - \\phi_1}$; conversely, positive pairwise covariances inflate the variance of a block average $\\bar X_n$ by $(1 + \\phi_1)/(1 - \\phi_1)$, reducing $n$ raw measurements to $n_{\\mathrm{eff}}$ effective independent observations:

$$
X_t - \\mu = \\phi_1 (X_{t-1} - \\mu) + e_t, \\qquad
\\mathbb{E}[\\lvert X_t - X_{t-1}\\rvert] = d_2(2)\\,\\sigma_X\\sqrt{1 - \\phi_1}, \\qquad
n_{\\mathrm{eff}} = n\\,\\frac{1 - \\phi_1}{1 + \\phi_1}.
$$

### 3. $\\mathrm{AR}(p)$ One-Step Innovation Residuals and Step-Shift Attenuation

Rather than plotting raw correlated measurements $X_t$ directly on a Shewhart chart, an **innovation control chart** subtracts the causal one-step-ahead linear forecast $\\hat X_{t \\mid t-1}$ predicted from the previous $p$ readings (Montgomery & Mastrangelo 1991). When the fitted order $p$ model matches baseline residence-time dynamics, only the fresh, serially independent shock $\\hat e_t$ remains.

Notice in the piecewise expectation below how a sustained step shift of size $\\Delta\\mu$ appears in an $\\mathrm{AR}(1)$ innovation stream: at the exact onset tick $t^{\\ast}$ of an abrupt jump, the lagged reading has not yet moved so the expected innovation equals the full step $\\Delta\\mu$, whereas on subsequent ticks $t > t^{\\ast}$ the lagged reading $X_{t-1}$ has also shifted by $\\Delta\\mu$, attenuating the steady-state innovation mean to $(1 - \\phi_1)\\Delta\\mu$:

$$
\\hat e_t = x_t - \\hat\\mu - \\sum_{j=1}^{p} \\hat\\phi_j (x_{t-j} - \\hat\\mu),
\\qquad
\\mathbb{E}[\\hat e_t]_{\\text{post-shift}} =
\\begin{cases}
\\Delta\\mu, & t = t^{\\ast}, \\\\
(1 - \\phi_1)\\,\\Delta\\mu, & t > t^{\\ast}.
\\end{cases}
$$

Because strong positive autocorrelation (where $\\phi_1 \\to 1$ approaches unity) attenuates sustained step shifts in $\\hat e_t$ after the first sample, pairing whitened autoregressive innovations of order $p$ with an Exponentially Weighted Moving Average (EWMA) smoother combines zero baseline false-alarm inflation with rapid detection of moderate catalyst-deactivation shifts.

| Symbol | Meaning | Units |
|---|---|---|
| $X_t, \\mu, \\sigma_X$ | Process stream reading at tick $t$, steady-state mean, and marginal standard deviation | conversion (%) |
| $\\hat r_k, \\mathrm{SE}(\\hat r_k)$ | Sample lag $k$ autocorrelation and Bartlett large-lag standard error | dimensionless |
| $\\phi_1, \\dots, \\phi_p$ | Autoregressive memory coefficients of order $p$ | dimensionless |
| $e_t, \\sigma_e$ | One-step-ahead white innovation shock and innovation standard deviation | conversion (%) |
| $d_2(2)$ | Expected moving-range constant $2 / \\sqrt{\\pi} \\approx 1.1284$ for two standard normal draws | dimensionless |
| $n, n_{\\mathrm{eff}}$ | Raw sample count and effective independent sample count | samples |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

To inspect how `engstat_adv.autocorr` turns raw telemetry into a calibrated innovation chart without black boxes, we implement the core AR(1) pipeline in plain NumPy on the first $n_{\\mathrm{base}} = 160$ in-control readings of `cstr_autocorr`:

1. Center the baseline stream around $\\hat\\mu$ and normalize lag $k$ dot products by the full lag-0 sum of squares $c_0 = \\sum_{t=1}^{n} u_t^2$.
2. Evaluate $n_{\\mathrm{eff}} = n(1 - \\hat r_1)/(1 + \\hat r_1)$ from the sample lag-1 correlation.
3. Estimate the stationary Burg reflection coefficient $\\hat\\phi_1 = 2\\mathbf{f}^{\\mathsf{T}}\\mathbf{b} / (\\lVert\\mathbf{f}\\rVert^2 + \\lVert\\mathbf{b}\\rVert^2)$ (guaranteed strictly inside $(-1, 1)$ regardless of finite-sample boundary effects), compute causal one-step-ahead forecasts across all $240$ samples (standardizing the $t = 0$ startup deviation by $\\sqrt{1 - \\hat\\phi_1^2}$ so its variance matches $\\sigma_e^2$ at step zero), and scale the $3\\sigma$ innovation limits from the baseline innovation moving range $\\overline{\\mathrm{MR}}\\mathstrut_e / d_2(2)$.

> **Common Pitfalls and Watch-Outs:**
> - **Unbiased lag denominator traps:** Dividing the lag $k$ cross-product by $n - k$ instead of $n$ can yield sample correlation matrices with negative eigenvalues at large lags, causing Levinson–Durbin and Yule–Walker linear solves to blow up. Always divide by $n$ (using $c_0 = \\mathbf{u}^{\\mathsf{T}}\\mathbf{u}$ in the denominator).
> - **Fitting AR parameters across an unsegmented shift:** Estimating $\\hat\\phi_1$ over all $240$ samples including the catalyst drop at sample 161 mistakes a deterministic step change for extra persistence, biasing $\\hat\\phi_1$ upward toward $1.0$. Fit the time-series model strictly on a verified Phase I baseline window.
> - **Overlooking steady-state residual attenuation:** Because $\\mathbb{E}[\\hat e_t] = (1 - \\phi_1)\\Delta\\mu$ for $t > t^{\\ast}$, a moderate step shift of ${-1.8\\sigma_X}$ at $\\phi_1 \\approx 0.66$ produces steady-state innovations near ${-0.95\\sigma_e}$ that can sit inside $\\pm 3\\sigma_e$ Shewhart limits unless supplemented by an EWMA or CUSUM accumulator on $\\hat e_t$."""
    ),
    code(
        r"""# Load synthetic CSTR residence-time stream [SYNTHETIC TEACHING DATASET]
cstr = datasets.load("cstr_autocorr")
conv = cstr["conversion_pct"]
n_base = 160
x_base = conv[:n_base]

# 1. Positive-definite sample ACF and AR(1) effective sample size in plain NumPy
mu_hat = float(np.mean(x_base))
u_base = x_base - mu_hat
c0 = float(np.dot(u_base, u_base))
r_manual = np.array([1.0] + [float(np.dot(u_base[: n_base - k], u_base[k:]) / c0) for k in range(1, 16)])
neff_manual = n_base * (1.0 - r_manual[1]) / (1.0 + r_manual[1])

# 2. Stationary Burg AR(1) coefficient and causal one-step innovations across all 240 samples
f1, b1 = u_base[1:], u_base[:-1]
phi1_manual = float(2.0 * np.dot(f1, b1) / (np.dot(f1, f1) + np.dot(b1, b1)))
fitted_manual = np.empty_like(conv)
fitted_manual[0] = mu_hat
fitted_manual[1:] = mu_hat + phi1_manual * (conv[:-1] - mu_hat)
resid_manual = conv - fitted_manual
resid_manual[0] *= np.sqrt(1.0 - phi1_manual**2)

# 3. Baseline innovation moving-range 3-sigma limits vs. engstat_adv
d2_mr2 = 2.0 / np.sqrt(np.pi)
ucl_manual = 3.0 * float(np.mean(np.abs(np.diff(resid_manual[1:n_base])))) / d2_mr2

acf_pkg = autocorr.acf(x_base, max_lag=15)
neff_pkg = autocorr.effective_sample_size(x_base, method="ar1")
rc_pkg = autocorr.residual_chart(conv, order=1, n_baseline=n_base, L=3.0)

assert np.allclose(r_manual, acf_pkg.acf, rtol=1e-12, atol=1e-12)
assert np.isclose(neff_manual, neff_pkg, rtol=1e-12)
assert np.isclose(phi1_manual, rc_pkg.ar_fit.ar_coefs[0], rtol=1e-12)
assert np.allclose(resid_manual, rc_pkg.residuals, rtol=1e-12, atol=1e-12)
assert np.isclose(ucl_manual, rc_pkg.ucl, rtol=1e-12)

heading("Plain-NumPy vs. engstat_adv AR(1) Innovation Verification")
print(f"Baseline mean conversion : {mu_hat:.4f} %   (marginal SD = {np.std(x_base, ddof=1):.4f} %)")
print(f"Sample lag-1 ACF r_1     : {r_manual[1]:.4f}     (Burg phi_1  = {phi1_manual:.4f})")
print(f"Effective sample size    : n_eff = {neff_manual:.2f} effective samples out of n = {n_base}")
print(f"Naive MR sigma vs true   : {rc_pkg.naive_mr_sigma:.4f} % vs {np.std(x_base, ddof=1):.4f} %")
print(rc_pkg.summary())"""
    ),
    md(
        """## Engineering Case Studies and Visualization

### Case Study 1.1 — Eliminating Residence-Time False Alarms and Detecting Catalyst Deactivation

In `cstr_autocorr` (physics-grounded synthetic benchmark generated with true baseline mean $88.50$ %, $\\phi_1 = 0.72$, innovation spread $\\sigma_e = 0.35$ %, and an abrupt catalyst-deactivation step drop to $87.60$ % starting at sample $161$, time $322$ min), we compare the raw naive moving-range individuals chart against the $\\mathrm{AR}(1)$ innovation chart paired with an EWMA accumulator at smoothing weight $\\lambda = 0.20$ applied to the whitened innovations."""
    ),
    code(
        r"""samples = cstr["sample"]
ewma_innov = mspc.mewma(
    rc_pkg.residuals[:, None],
    X_ref=rc_pkg.residuals[1:n_base, None],
    lam=0.20,
    alpha=0.0027,
)
# Signed 1D EWMA trace z_t and exact time-varying 3-sigma envelope
sigma_e_ref = float(np.std(rc_pkg.residuals[1:n_base], ddof=1))
i_idx = np.arange(1, conv.size + 1, dtype=float)
c_factor = (0.20 / 1.80) * (1.0 - (0.80 ** (2.0 * i_idx)))
ewma_lim = float(np.sqrt(ewma_innov.ucl)) * sigma_e_ref * np.sqrt(c_factor)
z_trace = ewma_innov.Z[:, 0]

base_false_naive = int(np.sum(rc_pkg.naive_out_of_control[:n_base]))
base_false_innov = int(np.sum(rc_pkg.out_of_control[:n_base]))
base_false_ewma = int(np.sum(ewma_innov.out_of_control[:n_base]))
first_ewma_alarm = int(samples[n_base + int(np.flatnonzero(ewma_innov.out_of_control[n_base:])[0])])

assert base_false_naive >= 10
assert base_false_ewma == 0 and first_ewma_alarm == 167

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): Naive raw I-MR chart ringing false alarms across baseline
ax1.axvline(160.5, color=plotting.COLORS["muted"], ls=":", lw=1.1)
ax1.plot(samples, conv, "-", color=plotting.COLORS["cobalt"], lw=1.25, label="Raw conversion")
ax1.axhline(rc_pkg.ar_fit.mean, color=plotting.COLORS["ink"], lw=0.9)
ax1.axhline(rc_pkg.naive_ucl, color=plotting.COLORS["crimson"], ls="--", lw=1.15, label="Naive I-MR limits")
ax1.axhline(rc_pkg.naive_lcl, color=plotting.COLORS["crimson"], ls="--", lw=1.15)
ooc_naive_base = np.zeros_like(rc_pkg.naive_out_of_control)
ooc_naive_base[:n_base] = rc_pkg.naive_out_of_control[:n_base]
ax1.plot(
    samples[ooc_naive_base],
    conv[ooc_naive_base],
    "o",
    color=plotting.COLORS["crimson"],
    ms=4.4,
    label=f"Baseline false alarms ({base_false_naive})",
)
plotting.panel_label(ax1, "(a)", "Naive Raw I-MR Chart")
ax1.set_xlabel("Sample number (2 min / sample)")
ax1.set_ylabel("CSTR conversion (%)")
ax1.set_ylim(85.3, 90.4)
ax1.legend(loc="lower left")

# Panel (b): Whitened AR(1) innovations + innovation EWMA catching shift cleanly
ax2.axvline(160.5, color=plotting.COLORS["muted"], ls=":", lw=1.1)
ax2.plot(samples, rc_pkg.residuals, "-", color=plotting.COLORS["sky"], lw=0.95, label=r"Innovation $\hat e_t$")
ax2.axhline(rc_pkg.ucl, color=plotting.COLORS["cerulean"], ls="--", lw=1.0, label=r"Shewhart $\pm 3\hat\sigma_e$")
ax2.axhline(rc_pkg.lcl, color=plotting.COLORS["cerulean"], ls="--", lw=1.0)
ax2.plot(samples, z_trace, "-", color=plotting.COLORS["cobalt"], lw=1.65, label=r"EWMA ($\lambda=0.2$)")
ax2.plot(samples, ewma_lim, "--", color=plotting.COLORS["crimson"], lw=1.15, label=r"EWMA $\pm 3\sigma$")
ax2.plot(samples, -ewma_lim, "--", color=plotting.COLORS["crimson"], lw=1.15)
ooc_ew = ewma_innov.out_of_control
ax2.plot(samples[ooc_ew], z_trace[ooc_ew], "o", color=plotting.COLORS["crimson"], ms=3.8)
plotting.panel_label(ax2, "(b)", "AR(1) Innovations & EWMA")
ax2.set_xlabel("Sample number (2 min / sample)")
ax2.set_ylabel("Innovation / EWMA (%)")
ax2.set_ylim(-1.62, 1.45)
ax2.legend(loc="lower left", ncol=2, fontsize=7.6, columnspacing=0.8)

plt.show()

print(f"Baseline false alarms (samples 1..160): Naive I-MR = {base_false_naive}, AR(1) Shewhart = {base_false_innov}, Innovation EWMA = {base_false_ewma}")
print(f"Post-shift mean AR(1) innovation (samples 161..240): {np.mean(rc_pkg.residuals[n_base:]):.3f} %; first EWMA alarm at sample {first_ewma_alarm}")"""
    ),
    md(
        """**How to Read Figure 1.1:**
- **Panel (a)** plots the raw CSTR outlet conversion stream (`cstr_autocorr`, physics-grounded synthetic benchmark; vertical dotted line marks the catalyst-deactivation shift between samples $160$ and $161$ at $321$ min). Because $\\hat\\phi_1 = 0.6607$ shrinks adjacent differences, the naive moving-range estimator computes $\\hat\\sigma_{\\mathrm{MR}} = 0.3041$ % instead of the true baseline spread $0.5050$ %, squeezing the dashed crimson limits to $[87.51, 89.34]$ % and triggering $13$ crimson false-alarm markers during steady baseline operation.
- **Panel (b)** plots the whitened one-step $\\mathrm{AR}(1)$ innovations $\\hat e_t$ (pale sky trace) inside their $\\pm 3\\hat\\sigma_e = \\pm 1.030$ % Shewhart bands (dashed cerulean, producing only $1$ isolated baseline excursion across $160$ points), overlaid with the $\\lambda = 0.20$ innovation EWMA $z_t$ (bold cobalt curve) and its exact finite-sample $\\pm 3\\sigma$ envelope (dashed crimson). After sample $160$, $(1 - \\hat\\phi_1)\\Delta\\mu$ attenuation shifts the innovation mean to ${-0.331}$ %; the innovation EWMA experiences $0$ baseline false alarms and crosses the lower limit cleanly at sample $167$, just $14$ min after catalyst deactivation begins.

### Case Study 1.2 — Correlated Correlogram Identification and $n_{\\mathrm{eff}}$ Block-Mean Scaling

Next we inspect the sample ACF and Levinson–Durbin partial autocorrelation function (PACF) of the $160$ baseline CSTR readings alongside a Monte Carlo experiment (using $4000$ independent AR(1) blocks at $\\phi_1 = 0.72, \\sigma_X = 0.50$ % across block lengths $n \\in \\{20, 40, 80, 160, 320\\}$ samples) testing whether block-mean standard errors follow $\\sigma_X / \\sqrt{n}$ or $\\sigma_X / \\sqrt{n_{\\mathrm{eff}}}$."""
    ),
    code(
        r"""rng_mc = np.random.default_rng(2026)
phi_true = 0.72
sigma_x_true = 0.50
sigma_e_true = sigma_x_true * np.sqrt(1.0 - phi_true**2)
block_sizes = np.array([20, 40, 80, 160, 320], dtype=int)
n_rep = 4000

emp_se = np.empty(block_sizes.size, dtype=float)
n_max = int(block_sizes[-1])
# Vectorized AR(1) simulation of 4000 trajectories of length 320
shocks = rng_mc.normal(0.0, sigma_e_true, size=(n_rep, n_max))
paths = np.empty((n_rep, n_max), dtype=float)
paths[:, 0] = rng_mc.normal(0.0, sigma_x_true, size=n_rep)
for t in range(1, n_max):
    paths[:, t] = phi_true * paths[:, t - 1] + shocks[:, t]

for idx, nb in enumerate(block_sizes):
    emp_se[idx] = float(np.std(np.mean(paths[:, :nb], axis=1), ddof=1))

n_grid = np.geomspace(18.0, 350.0, 120)
neff_grid = n_grid * (1.0 - phi_true) / (1.0 + phi_true)
se_neff_theory = sigma_x_true / np.sqrt(neff_grid)
se_iid_naive = sigma_x_true / np.sqrt(n_grid)

# At n = 160, empirical SE must agree closely with sigma_X / sqrt(n_eff) and exceed naive SE by >2x
se_160_theory = sigma_x_true / np.sqrt(160.0 * (1.0 - phi_true) / (1.0 + phi_true))
assert np.isclose(emp_se[3], se_160_theory, rtol=0.06)

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): Baseline ACF & PACF with 95 % Bartlett confidence envelope
lags = acf_pkg.lags[1:]
ax1.axhline(0.0, color=plotting.COLORS["ink"], lw=0.8)
ax1.fill_between(
    lags,
    -acf_pkg.ci_halfwidth[1:],
    acf_pkg.ci_halfwidth[1:],
    color=plotting.COLORS["ice"],
    alpha=0.85,
    label="95 % Bartlett band",
)
ax1.bar(lags - 0.16, acf_pkg.acf[1:], width=0.30, color=plotting.COLORS["cobalt"], label="Sample ACF")
ax1.bar(lags + 0.16, acf_pkg.pacf[1:], width=0.30, color=plotting.COLORS["crimson"], label="Levinson-Durbin PACF")
plotting.panel_label(ax1, "(a)", "Baseline CSTR Correlogram")
ax1.set_xlabel("Lag k (samples)")
ax1.set_ylabel("Correlation (-)")
ax1.set_xlim(0.3, 15.7)
ax1.set_ylim(-0.45, 0.85)
ax1.legend(loc="upper right")

# Panel (b): Block-mean SE scaling on log-log coordinates
ax2.loglog(n_grid, se_neff_theory, "-", color=plotting.COLORS["cobalt"], lw=1.7, label=r"Correlated $\sigma_X / \sqrt{n_{\mathrm{eff}}}$")
ax2.loglog(block_sizes, emp_se, "o", color=plotting.COLORS["crimson"], ms=5.4, label="Monte Carlo block-mean SD")
ax2.loglog(n_grid, se_iid_naive, "--", color=plotting.COLORS["muted"], lw=1.3, label=r"Naive i.i.d. $\sigma_X / \sqrt{n}$")
plotting.slope_triangle(ax2, 55.0, 0.135, slope=-0.5, width_decades=0.40, label=r"slope $-1/2$", above=False)
plotting.panel_label(ax2, "(b)", "Block-Mean Uncertainty Scaling")
ax2.set_xticks(block_sizes)
ax2.set_xticklabels([str(int(b)) for b in block_sizes])
ax2.xaxis.set_minor_formatter(plt.NullFormatter())
ax2.set_ylim(0.024, 0.42)
ax2.set_xlabel("Raw block length n (samples)")
ax2.set_ylabel("Standard error of block mean (%)")
ax2.legend(loc="upper right")

plt.show()

print(f"At n = 160 (phi_1 = 0.72): empirical SE = {emp_se[3]:.4f} %, theory sigma_X/sqrt(n_eff) = {se_160_theory:.4f} %, naive sigma_X/sqrt(n) = {sigma_x_true / np.sqrt(160.0):.4f} %")"""
    ),
    md(
        """**How to Read Figure 1.2:**
- **Panel (a)** contrasts the sample ACF (cobalt bars) and Levinson–Durbin PACF (crimson bars) across lags $1$ through $15$ on the $160$ baseline samples of `cstr_autocorr`, shaded with the 95 % Bartlett large-lag noise envelope. The geometric decay of the ACF from $\\hat r_1 = 0.659$ alongside the single dominant lag-1 PACF spike confirms a first-order autoregressive residence-time signature.
- **Panel (b)** compares the empirical standard deviation of $4000$ simulated $\\mathrm{AR}(1)$ block averages (crimson circles, analytical and Monte Carlo verification at $\\phi_1 = 0.72$ memory) against the effective-sample-size law $\\sigma_X / \\sqrt{n_{\\mathrm{eff}}}$ (solid cobalt line) and the naive i.i.d. formula $\\sigma_X / \\sqrt{n}$ (dashed gray line). Both curves decay with log-log slope ${-1/2}$ as $n$ grows, yet the naive i.i.d. formula understates true mean uncertainty by the constant factor $\\sqrt{(1 + \\phi_1)/(1 - \\phi_1)} = 2.48$ across all block lengths (giving $0.0395$ % vs $0.0980$ % at $n = 160$ samples)."""
    ),
    md(
        """## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 1.1:</strong> What happens to a naive moving-range individuals chart when consecutive readings are negatively autocorrelated?</summary>

When $\\phi_1 < 0$ (as frequently occurs in batch-to-batch proportional over-correction or alternating dual-cavity injection molding), consecutive readings swing back and forth across $\\mu$. Because $\\mathbb{E}[\\lvert X_t - X_{t-1}\\rvert] = d_2(2)\\sigma_X\\sqrt{1 - \\phi_1}$ has $1 - \\phi_1 > 1$, the moving-range spread estimator *overestimates* $\\sigma_X$, pushing the naive $\\pm 3\\hat\\sigma_{\\mathrm{MR}}$ limits too wide and blinding the chart to genuine shifts. Fitting an $\\mathrm{AR}(1)$ model with $\\hat\\phi_1 < 0$ removes the saw-tooth alternation and restores tight innovation control limits.
</details>

<details>
<summary><strong>Question 1.2:</strong> If sampling a CSTR twice as fast increases raw sample count $n$ over a fixed 8-hour shift, why does the precision of the 8-hour shift mean barely improve once $\\Delta t \\ll \\tau$?</summary>

Over a fixed physical horizon $T = n\\Delta t$ with residence correlation $\\phi_1 = \\exp(-\\Delta t / \\tau)$, taking the rapid-sampling limit $\\Delta t / \\tau \\to 0$ gives $1 - \\phi_1 \\approx \\Delta t / \\tau$ and $1 + \\phi_1 \\approx 2$. Substituting into $n_{\\mathrm{eff}} = n(1 - \\phi_1)/(1 + \\phi_1)$ yields $n_{\\mathrm{eff}} \\to (T / \\Delta t)(\\Delta t / 2\\tau) = T / (2\\tau)$. Once $\\Delta t \\ll \\tau$, effective sample size is governed strictly by the number of hydraulic residence turnovers $T / (2\\tau)$ inside the shift rather than how many kilohertz the digital sensor logs.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["01_autocorrelated_spc"], 1))),
    md(
        """## References

1. **Bartlett, M. S.** (1946). On the theoretical specification and sampling properties of autocorrelated time-series. *Supplement to the Journal of the Royal Statistical Society*, **8**(1), 27–41. https://doi.org/10.2307/2983611
2. **Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M.** (2015). *Time Series Analysis: Forecasting and Control* (5th ed.). Wiley. ISBN 978-1-118-67502-1.
3. **Montgomery, D. C.** (2019). *Introduction to Statistical Quality Control* (8th ed., Sec. 10.4: Process Monitoring with Autocorrelated Data). Wiley. ISBN 978-1-119-39930-8.
4. **Montgomery, D. C., & Mastrangelo, C. M.** (1991). Some statistical process control methods for autocorrelated data. *Journal of Quality Technology*, **23**(3), 179–193. https://doi.org/10.1080/00224065.1991.11979321"""
    ),
]


# ---------------------------------------------------------------------------
# Chapter 02 · Multivariate Control Charts: Hotelling T2, MEWMA, and MCUSUM
# ---------------------------------------------------------------------------
_CH02 = [
    md(
        colab_badge("notebooks/02_multivariate_spc.ipynb")
        + "\n\n"
        """# 02 · Multivariate Control Charts: Hotelling T2, MEWMA, and MCUSUM

**Prerequisites:** [Volume I Ch. 11 (Shewhart, EWMA & CUSUM Charts)](https://ktwyw.github.io/engstat/notebooks/spc-and-capability), `Chapter 01`, sample covariance matrices, matrix eigendecomposition | **Estimated Study Time:** 60 min

On a biaxial polymer-film casting line, an optical scanner and inline tensile gauge record web thickness in $\\mu\\mathrm{m}$ and elastic modulus in $\\mathrm{GPa}$ on every master reel. Under normal crystallization conditions, denser and slightly thicker reels exhibit proportionally higher stiffness at correlation $\\rho \\approx 0.84$, so healthy reels populate a narrow tilted ellipse in the thickness–modulus plane. Watching two separate univariate $\\pm 3\\sigma$ Shewhart charts creates a rectangular acceptance box that breaks down in two ways simultaneously:

1. **Blindness to off-diagonal correlation upsets:** Suppose resin moisture absorption plasticizes the polymer, dropping modulus by ${-1.9\\sigma}$ while die swell raises thickness by $+1.9\\sigma$. Both univariate charts stay comfortably inside $\\pm 3\\sigma$ and stay silent, even though the reel sits more than six Mahalanobis standard deviations outside normal physical coupling.
2. **False-alarm multiplication across $p$ channels:** When $p$ independent sensors are monitored separately at per-chart false-alarm rate $\\alpha_1 = 0.0027$, the probability of at least one false alarm per sample climbs to $1 - (1 - \\alpha_1)^p$ — exceeding $10$ percent per sample once $p = 40$.

### Learning Objectives

- **Conceptual:** Contrast rectangular univariate $\\pm 3\\sigma$ limits against elliptical Mahalanobis contours, and distinguish retrospective Phase I Beta control limits from prospective Phase II Tracy–Young–Mason $F$ control limits.
- **Algorithmic:** Compute squared Mahalanobis distance $T^2$, symmetric whitening variable contributions $\\mathbf{u}^2 = [\\mathbf{S}^{-1/2}(\\mathbf{x} - \\bar{\\mathbf{x}})]^2$, and Lowry's Multivariate EWMA recursion with exact finite-step variance scaling in plain NumPy.
- **Verification:** Cross-check plain-NumPy implementations against `mspc.hotelling_t2`, `mspc.t2_contributions`, `mspc.mewma`, and `mspc.mcusum`, demonstrating rapid small-shift detection where memoryless Phase II $T^2$ fails."""
    ),
    setup_cell(
        [
            "from scipy import stats",
            "from engstat_adv import mspc",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### 1. Hotelling's $T^2$ Statistic and Exact Finite-Sample Phase I / Phase II Cutoffs

Let $\\mathbf{X}\\mathstrut_{\\mathrm{ref}} \\in \\mathbb{R}^{m \\times p}$ collect $m > p$ baseline quality vectors of dimension $p$, summarized by sample mean $\\bar{\\mathbf{x}}$ and unbiased sample covariance matrix $\\mathbf{S} = (m - 1)^{-1}\\sum_{i=1}^{m}(\\mathbf{x}\\mathstrut_i - \\bar{\\mathbf{x}})(\\mathbf{x}\\mathstrut_i - \\bar{\\mathbf{x}})^{\\mathsf{T}}$. Instead of checking each axis independently, Hotelling's $T_i^2$ rotates deviations onto the principal axes of $\\mathbf{S}$ and divides by each directional variance so tight off-diagonal physical correlations receive proportionally tighter tolerance.

Crucially, the upper control limit depends on how $\\mathbf{x}\\mathstrut_i$ relates to $(\\bar{\\mathbf{x}}, \\mathbf{S})$ in the two formulas below. In **Phase I** retrospective screening, $\\mathbf{x}\\mathstrut_i$ helped form $\\mathbf{S}$, bounding $T_i^2$ strictly below $(m - 1)^2 / m$ under an exact Beta quantile; in **Phase II** online monitoring, $\\mathbf{x}\\mathstrut_i$ is an independent future reel, inflating sampling spread into the Tracy–Young–Mason (1992) $F_{p, m - p}$ cutoff:

$$
T_i^2 = (\\mathbf{x}_i - \\bar{\\mathbf{x}})^{\\mathsf{T}}\\mathbf{S}^{-1}(\\mathbf{x}_i - \\bar{\\mathbf{x}}),
$$

$$
\\mathrm{UCL}_{\\mathrm{I}} = \\frac{(m - 1)^2}{m}\\,B_{1 - \\alpha}\\!\\left(\\frac{p}{2},\\,\\frac{m - p - 1}{2}\\right),
\\qquad
\\mathrm{UCL}_{\\mathrm{II}} = \\frac{p(m + 1)(m - 1)}{m(m - p)}\\,F_{1 - \\alpha,\\,p,\\,m - p}.
$$

Only in the limit $m \\to \\infty$ do both cutoffs collapse to the chi-squared quantile $\\chi^2_{1 - \\alpha, p}$. When $m$ is moderate relative to $p$, substituting $\\chi^2_{1 - \\alpha, p}$ ignores baseline estimation noise in $\\mathbf{S}^{-1}$ and triggers severe Phase II false-alarm inflation.

### 2. Symmetric Whitening Variable Contributions

When $T_i^2 > \\mathrm{UCL}$, operators need to see which sensors drove the excursion. From the spectral factorization $\\mathbf{S} = \\mathbf{V}\\boldsymbol{\\Lambda}\\mathbf{V}^{\\mathsf{T}}$, the unique symmetric inverse square root $\\mathbf{S}^{-1/2} = \\mathbf{V}\\boldsymbol{\\Lambda}^{-1/2}\\mathbf{V}^{\\mathsf{T}}$ maps $\\mathbf{x}\\mathstrut_i - \\bar{\\mathbf{x}}$ into whitened coordinates $\\mathbf{u}\\mathstrut_i$ aligned as closely as possible with the original physical axes while guaranteeing non-negative variable contributions $c_{ij} = u_{ij}^2$ that sum identically to $T_i^2$:

$$
\\mathbf{u}\\mathstrut_i = \\mathbf{S}^{-1/2}(\\mathbf{x}\\mathstrut_i - \\bar{\\mathbf{x}}),
\\qquad
c_{ij} = u_{ij}^2 \\ge 0,
\\qquad
\\sum_{j=1}^{p} c_{ij} = \\lVert \\mathbf{u}\\mathstrut_i \\rVert_2^2 = T_i^2.
$$

### 3. MEWMA and Crosier's MCUSUM for Persistent Small Shifts

Like univariate Shewhart charts, Hotelling's $T^2$ uses only the current observation and is insensitive to persistent shifts of $0.5\\sigma\\text{–}1.5\\sigma$. **Lowry's Multivariate EWMA (MEWMA)** smooths centered vectors recursively with weight $\\lambda \\in (0, 1]$ starting from $\\mathbf{z}\\mathstrut_0 = \\mathbf{0}$; at sample $i$, the exact covariance of $\\mathbf{z}\\mathstrut_i$ equals $c_i \\mathbf{S}$ where $c_i$ captures finite-sample startup from zero before approaching $\\lambda / (2 - \\lambda)$:

$$
\\mathbf{z}_i = \\lambda(\\mathbf{x}_i - \\bar{\\mathbf{x}}) + (1 - \\lambda)\\mathbf{z}_{i-1},
\\qquad
c_i = \\frac{\\lambda}{2 - \\lambda}\\bigl[1 - (1 - \\lambda)^{2i}\\bigr],
\\qquad
T_{\\mathrm{MEWMA}, i}^2 = \\frac{1}{c_i}\\,\\mathbf{z}_i^{\\mathsf{T}}\\mathbf{S}^{-1}\\mathbf{z}_i.
$$

Complementarily, **Crosier's Multivariate CUSUM (MCUSUM)** operates on whitened vectors $\\mathbf{u}\\mathstrut_i = \\mathbf{S}^{-1/2}(\\mathbf{x}\\mathstrut_i - \\bar{\\mathbf{x}})$ by adding $\\mathbf{u}\\mathstrut_i$ to a running vector $\\mathbf{s}\\mathstrut_{i-1}$ and shrinking the resultant vector radially toward the origin by reference allowance $k > 0$ at every tick (resetting $\\mathbf{s}\\mathstrut_i = \\mathbf{0}$ whenever $\\lVert \\mathbf{s}\\mathstrut_{i-1} + \\mathbf{u}\\mathstrut_i\\rVert_2 \\le k$ holds), signaling when $C_i = \\max(0, \\lVert \\mathbf{s}\\mathstrut_{i-1} + \\mathbf{u}\\mathstrut_i\\rVert_2 - k) > h$.

| Symbol | Meaning | Units |
|---|---|---|
| $m, p$ | Number of Phase I baseline runs and number of monitored quality variables | runs; sensors |
| $\\bar{\\mathbf{x}}, \\mathbf{S}$ | Baseline sample mean vector and unbiased $p \\times p$ sample covariance matrix | physical; squared physical |
| $T_i^2, c_{ij}$ | Squared Mahalanobis distance of sample $i$ and symmetric whitening contribution of variable $j$ | dimensionless |
| $\\lambda, c_i$ | MEWMA smoothing weight in $(0, 1]$ and exact step $i$ covariance multiplier | dimensionless |
| $k, h$ | Crosier MCUSUM radial shrinkage allowance and decision interval threshold | dimensionless |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

Below we implement Phase I and Phase II Hotelling $T^2$, symmetric whitening contributions, and Lowry's MEWMA recursion directly in NumPy and cross-check every array against `engstat_adv.mspc`.

> **Common Pitfalls and Watch-Outs:**
> - **Asymptotic $\\chi^2_p$ cutoffs on short baselines:** With $p = 4$ sensors and $m = 25$ baseline runs at $\\alpha = 0.0027$, $\\chi^2_{0.9973, 4} = 16.25$ whereas the exact Tracy–Young–Mason Phase II limit is $\\mathrm{UCL}\\mathstrut_{\\mathrm{II}} = 26.55$. Using $\\chi^2_p$ inflates the actual Phase II false-alarm rate nearly tenfold.
> - **Explicit matrix inversion:** Forming `np.linalg.inv(S)` directly loses accuracy when sensor units differ by orders of magnitude (e.g., modulus in $\\mathrm{GPa}$ versus thickness in $\\mathrm{m}$ units). Diagonal equilibration onto the correlation matrix before symmetric eigendecomposition (`np.linalg.eigh`) preserves full machine precision.
> - **Omitting finite-step $c_i$ scaling in MEWMA:** Replacing $c_i = [\\lambda / (2 - \\lambda)][1 - (1 - \\lambda)^{2i}]$ by its steady-state limit $\\lambda / (2 - \\lambda)$ under-weights early observations $i = 1, \\dots, 10$, delaying detection of faults that are already present when monitoring starts."""
    ),
    code(
        r"""rng = np.random.default_rng(204)
m_ref, p_dim, alpha = 60, 4, 0.0027
# Correlated 4-channel baseline quality matrix and 30 Phase II test runs (shift after run 15)
A_mix = np.array([[1.0, 0.82, 0.45, -0.30], [0.0, 0.57, 0.35, -0.25], [0.0, 0.0, 0.82, -0.40], [0.0, 0.0, 0.0, 0.83]])
X_ref = rng.standard_normal((m_ref, p_dim)) @ A_mix
X_new = rng.standard_normal((30, p_dim)) @ A_mix
X_new[15:] += np.array([0.85, -0.75, 0.60, 0.50])

# 1. Plain-NumPy mean, covariance, symmetric inverse square root S^{-1/2}, and T^2
mu_ref = np.mean(X_ref, axis=0)
S_ref = ((X_ref - mu_ref).T @ (X_ref - mu_ref)) / float(m_ref - 1)
eigvals, V = np.linalg.eigh(S_ref)
S_inv_sqrt = (V / np.sqrt(eigvals)) @ V.T

u_new = (X_new - mu_ref) @ S_inv_sqrt
t2_p2_manual = np.sum(u_new**2, axis=1)
ucl_p1_manual = ((m_ref - 1) ** 2 / m_ref) * float(stats.beta.ppf(1.0 - alpha, 0.5 * p_dim, 0.5 * (m_ref - p_dim - 1)))
ucl_p2_manual = (p_dim * (m_ref + 1) * (m_ref - 1) / (m_ref * (m_ref - p_dim))) * float(
    stats.f.ppf(1.0 - alpha, p_dim, m_ref - p_dim)
)

# 2. Plain-NumPy Lowry MEWMA with exact time-varying c_i scaling
lam = 0.20
Z_manual = np.zeros_like(X_new)
for i in range(X_new.shape[0]):
    Z_manual[i] = lam * (X_new[i] - mu_ref) + (1.0 - lam) * (Z_manual[i - 1] if i > 0 else 0.0)
i_steps = np.arange(1, X_new.shape[0] + 1, dtype=float)
c_steps = (lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2.0 * i_steps))
mewma_manual = np.sum((Z_manual @ S_inv_sqrt) ** 2, axis=1) / c_steps

res_p1 = mspc.hotelling_t2(X_ref, alpha=alpha)
res_p2 = mspc.hotelling_t2(X_new, X_ref=X_ref, alpha=alpha)
contrib_20 = mspc.t2_contributions(X_new[20], mu_ref, S_ref)
mewma_pkg = mspc.mewma(X_new, X_ref=X_ref, lam=lam, alpha=alpha)

assert np.isclose(ucl_p1_manual, res_p1.ucl, rtol=1e-12)
assert np.isclose(ucl_p2_manual, res_p2.ucl, rtol=1e-12)
assert np.allclose(t2_p2_manual, res_p2.t2, rtol=1e-11, atol=1e-11)
assert np.allclose(u_new[20] ** 2, contrib_20, rtol=1e-11, atol=1e-11)
assert np.allclose(mewma_manual, mewma_pkg.t2, rtol=1e-11, atol=1e-11)

heading("Plain-NumPy vs. engstat_adv Multivariate Verification")
print(f"Phase I Beta UCL (m={m_ref}, p={p_dim}) : {res_p1.ucl:.4f}   (chi2 asymptotic = {stats.chi2.ppf(1 - alpha, p_dim):.4f})")
print(f"Phase II F UCL   (m={m_ref}, p={p_dim}) : {res_p2.ucl:.4f}")
print(f"Run 21 T^2 = {res_p2.t2[20]:.4f}, sum(contributions) = {np.sum(contrib_20):.4f}")"""
    ),
    md(
        """## Engineering Case Studies and Visualization

### Case Study 2.1 — Polymer-Film Correlation Ellipse vs. Separate Shewhart Limits and Baseline Size Effects

We simulate $m = 140$ in-control biaxial polypropylene film reels (`thickness` mean $25.0$ $\\mu\\mathrm{m}$, SD $0.80$ $\\mu\\mathrm{m}$; `modulus` mean $2.40$ $\\mathrm{GPa}$, SD $0.14$ $\\mathrm{GPa}$; correlation $\\rho = 0.85$ between channels) followed by $12$ moisture-plasticized reels shifted by $(+1.8\\sigma_1, -1.8\\sigma_2)$. In Panel (b), we evaluate how Phase II control limits and false-alarm rates behave across baseline sample sizes $m \\in [12, 200]$ for $p = 6$ sensors."""
    ),
    code(
        r"""rng_film = np.random.default_rng(312)
mu_film = np.array([25.0, 2.40])
sd_film = np.array([0.80, 0.14])
rho_film = 0.85
cov_film = np.array(
    [
        [sd_film[0] ** 2, rho_film * sd_film[0] * sd_film[1]],
        [rho_film * sd_film[0] * sd_film[1], sd_film[1] ** 2],
    ]
)
L_film = np.linalg.cholesky(cov_film)
X_film_base = mu_film + rng_film.standard_normal((140, 2)) @ L_film.T
X_film_upset = (
    mu_film
    + np.array([1.8 * sd_film[0], -1.8 * sd_film[1]])
    + 0.35 * (rng_film.standard_normal((12, 2)) @ L_film.T)
)

ht_film = mspc.hotelling_t2(X_film_upset, X_ref=X_film_base, alpha=0.0027)
xbar_f, S_f = ht_film.mean, ht_film.cov
sd_hat = np.sqrt(np.diag(S_f))
inside_univ_box = np.all(np.abs(X_film_upset - xbar_f) <= 3.0 * sd_hat, axis=1)

assert int(np.sum(inside_univ_box)) == 12
assert int(np.sum(ht_film.out_of_control)) == 12

# Boundary coordinates of Phase II Hotelling ellipse: xbar + S^{1/2} * sqrt(UCL) * [cos t, sin t]
theta_grid = np.linspace(0.0, 2.0 * np.pi, 240)
evals_f, evecs_f = np.linalg.eigh(S_f)
circle = np.vstack([np.cos(theta_grid), np.sin(theta_grid)])
ellipse_pts = xbar_f[:, None] + evecs_f @ (np.sqrt(evals_f * ht_film.ucl)[:, None] * circle)

# Panel (b) exact Phase II F limit vs naive chi-squared limit across m for p = 6
p6 = 6
m_grid = np.arange(12, 205, 4)
chi2_cut = float(stats.chi2.ppf(1.0 - 0.0027, p6))
tym_ucl_grid = (p6 * (m_grid + 1) * (m_grid - 1) / (m_grid * (m_grid - p6))) * stats.f.ppf(
    1.0 - 0.0027, p6, m_grid - p6
)
# Exact probability that Phase II T^2 exceeds naive chi2_cut when true baseline size is m:
f_equiv = chi2_cut * (m_grid * (m_grid - p6)) / (p6 * (m_grid + 1) * (m_grid - 1))
naive_far_pct = 100.0 * stats.f.sf(f_equiv, p6, m_grid - p6)

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): Univariate rectangle vs Hotelling ellipse
rect_x = [xbar_f[0] - 3 * sd_hat[0], xbar_f[0] + 3 * sd_hat[0], xbar_f[0] + 3 * sd_hat[0], xbar_f[0] - 3 * sd_hat[0], xbar_f[0] - 3 * sd_hat[0]]
rect_y = [xbar_f[1] - 3 * sd_hat[1], xbar_f[1] - 3 * sd_hat[1], xbar_f[1] + 3 * sd_hat[1], xbar_f[1] + 3 * sd_hat[1], xbar_f[1] - 3 * sd_hat[1]]
ax1.plot(X_film_base[:, 0], X_film_base[:, 1], "o", color=plotting.COLORS["sky"], ms=3.8, alpha=0.85, label="Baseline reels (m=140)")
ax1.plot(rect_x, rect_y, "--", color=plotting.COLORS["muted"], lw=1.25, label=r"Separate $\pm 3\sigma$ box")
ax1.plot(ellipse_pts[0], ellipse_pts[1], "-", color=plotting.COLORS["cobalt"], lw=1.75, label=r"Phase II $T^2$ ellipse")
ax1.plot(X_film_upset[:, 0], X_film_upset[:, 1], "s", color=plotting.COLORS["crimson"], ms=5.0, label="Plasticized upset (12/12)")
plotting.panel_label(ax1, "(a)", "Correlation Ellipse vs. 3-Sigma Box")
ax1.set_ylim(1.85, 3.12)
ax1.set_xlabel(r"Film thickness ($\mu\mathrm{m}$)")
ax1.set_ylabel("Tensile modulus (GPa)")
ax1.legend(loc="upper left")

# Panel (b): Naive chi-squared false-alarm inflation at finite baseline m (p = 6)
ax2.plot(m_grid, naive_far_pct, "-", color=plotting.COLORS["crimson"], lw=1.7, label=r"Naive $\chi^2_6$ cutoff FAR")
ax2.axhline(0.27, color=plotting.COLORS["cobalt"], ls="--", lw=1.35, label="Exact Tracy-Young-Mason F (0.27 %)")
plotting.panel_label(ax2, "(b)", "Phase II False-Alarm Rate (p = 6)")
ax2.set_xlabel("Baseline sample count m (runs)")
ax2.set_ylabel("Actual Phase II false-alarm rate (%)")
ax2.set_ylim(0.0, 12.5)
ax2.legend(loc="upper right")

plt.show()

print(f"Plasticized reels caught by univariate +/-3 sigma charts: {12 - int(np.sum(inside_univ_box))} / 12")
print(f"Plasticized reels caught by Hotelling T^2 (min T^2 = {np.min(ht_film.t2):.1f} > UCL = {ht_film.ucl:.2f}): {int(np.sum(ht_film.out_of_control))} / 12")
print(f"At m = 20, p = 6: naive chi^2 false-alarm rate = {naive_far_pct[m_grid == 20][0]:.2f} % vs nominal 0.27 %")"""
    ),
    md(
        """**How to Read Figure 2.1:**
- **Panel (a)** contrasts the rectangular $\\pm 3\\hat\\sigma$ univariate acceptance region (dashed gray box) with the tilted 99.73 % Phase II Hotelling $T^2$ ellipse (solid cobalt contour, where $\\mathrm{UCL}\\mathstrut_{\\mathrm{II}} = 12.53$ sets the boundary) on $140$ correlated polymer-film reels (synthetic correlation-upset benchmark). All $12$ moisture-plasticized upset reels (crimson squares) fall inside both univariate $\\pm 3\\hat\\sigma$ limits (producing $0 / 12$ univariate alarms), yet every single one breaks out of the minor axis of the correlation ellipse with $\\min T^2 = 42.5 > 12.53$, so $12 / 12$ are caught.
- **Panel (b)** plots the exact Phase II false-alarm rate incurred when an engineer applies the asymptotic $\\chi^2_{0.9973, 6} = 20.06$ cutoff instead of the finite-sample Tracy–Young–Mason $F_{6, m-6}$ cutoff (exact analytical distribution check). At $m = 20$ baseline runs, estimation noise in $\\mathbf{S}^{-1}$ drives the naive $\\chi^2_6$ false-alarm rate up to $8.85$ % — nearly $33$ times the nominal $0.27$ % rate preserved by `mspc.hotelling_t2`.

### Case Study 2.2 — Catching a Subtle $1.1\\sigma$ Extrusion Drift with MEWMA and MCUSUM

Now suppose a $p = 4$ extrusion quality vector (`thickness`, `modulus`, `haze`, `melt_index`) undergoes a small, persistent off-diagonal mean drift of total Mahalanobis magnitude $\\delta = \\sqrt{\\boldsymbol{\\delta}^{\\mathsf{T}}\\boldsymbol{\\Sigma}^{-1}\\boldsymbol{\\delta}} \\approx 1.15$ starting at production reel $61$ against $m = 200$ baseline reels. We compare instantaneous Phase II Hotelling $T^2$ against Lowry's MEWMA at smoothing weight $\\lambda = 0.15$ and Crosier's vector-shrinkage MCUSUM at $k = 0.50, h = 6.80$."""
    ),
    code(
        r"""rng_sm = np.random.default_rng(518)
X_base4 = rng_sm.standard_normal((200, 4)) @ A_mix
X_stream4 = rng_sm.standard_normal((120, 4)) @ A_mix
# Inject subtle persistent shift starting at index 60 (reel 61)
X_stream4[60:] += np.array([0.45, -0.35, 0.30, 0.25])

ht_sm = mspc.hotelling_t2(X_stream4, X_ref=X_base4, alpha=0.0027)
mew_sm = mspc.mewma(X_stream4, X_ref=X_base4, lam=0.15, alpha=0.0027)
mcu_sm = mspc.mcusum(X_stream4, X_ref=X_base4, k=0.50, h=6.80)

t2_post_alarms = int(np.sum(ht_sm.out_of_control[60:]))
mew_post_alarms = int(np.sum(mew_sm.out_of_control[60:]))
mcu_post_alarms = int(np.sum(mcu_sm.out_of_control[60:]))
assert mew_post_alarms > t2_post_alarms + 30
assert mcu_post_alarms > t2_post_alarms + 30

reels = np.arange(1, 121)
fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): Memoryless Phase II Hotelling T^2 misses subtle sustained shift
ax1.axvline(60.5, color=plotting.COLORS["muted"], ls=":", lw=1.1)
ax1.plot(reels, ht_sm.t2, "-", color=plotting.COLORS["cobalt"], lw=1.25, label=r"Phase II $T^2$")
ax1.axhline(ht_sm.ucl, color=plotting.COLORS["crimson"], ls="--", lw=1.2, label=f"UCL = {ht_sm.ucl:.2f}")
if np.any(ht_sm.out_of_control):
    ax1.plot(reels[ht_sm.out_of_control], ht_sm.t2[ht_sm.out_of_control], "o", color=plotting.COLORS["crimson"], ms=4.5)
plotting.panel_label(ax1, "(a)", r"Memoryless Hotelling $T^2$")
ax1.set_ylim(0.0, 23.0)
ax1.set_xlabel("Production reel number (-)")
ax1.set_ylabel(r"Hotelling $T^2$ (-)")
ax1.legend(loc="upper left")

# Panel (b): MEWMA and Crosier MCUSUM normalized by their decision thresholds
ax2.axvline(60.5, color=plotting.COLORS["muted"], ls=":", lw=1.1)
ax2.plot(
    reels,
    mew_sm.t2 / mew_sm.ucl,
    "-",
    color=plotting.COLORS["cobalt"],
    lw=1.55,
    label=r"MEWMA $T^2 / \mathrm{UCL}$ ($\lambda=0.15$)",
)
ax2.plot(
    reels,
    mcu_sm.stat / mcu_sm.h,
    "-",
    color=plotting.COLORS["cerulean"],
    lw=1.55,
    label=r"MCUSUM $C_i / h$ ($k=0.5, h=6.8$)",
)
ax2.axhline(1.0, color=plotting.COLORS["crimson"], ls="--", lw=1.2, label="Normalized alarm limit (1.0)")
plotting.panel_label(ax2, "(b)", "MEWMA & Crosier MCUSUM")
ax2.set_xlabel("Production reel number (-)")
ax2.set_ylabel("Statistic / decision limit (-)")
ax2.legend(loc="upper left")

plt.show()

first_mew = int(reels[60 + int(np.flatnonzero(mew_sm.out_of_control[60:])[0])])
first_mcu = int(reels[60 + int(np.flatnonzero(mcu_sm.out_of_control[60:])[0])])
print(f"Post-shift alarms (reels 61..120): Hotelling T^2 = {t2_post_alarms}/60, MEWMA = {mew_post_alarms}/60 (first at reel {first_mew}), MCUSUM = {mcu_post_alarms}/60 (first at reel {first_mcu})")"""
    ),
    md(
        """**How to Read Figure 2.2:**
- **Panel (a)** shows instantaneous Phase II Hotelling $T^2$ across $120$ reels when a persistent $\\approx 1.15$ Mahalanobis-unit shift starts after the dotted vertical line at reel $60$ (synthetic small-shift benchmark). Because single-sample $T^2$ discards directional history after every reel, almost the entire shifted regime stays below $\\mathrm{UCL} = 17.20$, flagging only $1 / 60$ shifted reels.
- **Panel (b)** plots both Lowry's MEWMA at $\\lambda = 0.15$ (cobalt curve) and Crosier's vector-shrinkage MCUSUM at $k = 0.50, h = 6.80$ (cerulean curve) divided by their respective upper control limits so both share the horizontal alarm threshold $1.0$ (dashed crimson line). Both charts remain quiet throughout reels $1\\text{–}60$ with zero baseline false alarms and climb decisively past $1.0$ within roughly ten reels of shift onset because consecutive small deviations add coherently along the shifted vector direction."""
    ),
    md(
        """## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 2.1:</strong> Why does Phase I Hotelling $T^2$ obey a bounded Beta distribution whereas Phase II Hotelling $T^2$ follows an unbounded $F$ distribution?</summary>

In Phase I, baseline vector $\\mathbf{x}\\mathstrut_i$ of index $i$ participates in forming $\\mathbf{S} = (m - 1)^{-1}\\sum_{\\ell=1}^{m}(\\mathbf{x}\\mathstrut_{\\ell} - \\bar{\\mathbf{x}})(\\mathbf{x}\\mathstrut_{\\ell} - \\bar{\\mathbf{x}})^{\\mathsf{T}}$. By the Sherman–Morrison rank-one matrix identity, no single vector included in $\\mathbf{S}$ can ever achieve $T_i^2 > (m - 1)^2 / m$, because pulling $\\mathbf{x}\\mathstrut_i$ toward infinity stretches $\\mathbf{S}$ quadratically in the exact same direction. In Phase II, $\\mathbf{x}\\mathstrut_{\\mathrm{new}}$ is statistically independent of $\\mathbf{S}$, so its squared distance is unbounded and ratios of independent Gaussian and Wishart forms produce Hotelling's scaled $F_{p, m - p}$ law.
</details>

<details>
<summary><strong>Question 2.2:</strong> Why cannot we build a multivariate CUSUM simply by accumulating scalar $T_i^2$ values over time?</summary>

Accumulating scalar $T_i^2 = \\lVert \\mathbf{u}\\mathstrut_i \\rVert_2^2$ throws away the *sign and direction* of each deviation vector $\\mathbf{u}\\mathstrut_i$ before summing. Random isotropic noise vectors pointing in opposite directions still have positive squared norms that add up rather than canceling, whereas Crosier's vector-shrinkage MCUSUM (and Lowry's MEWMA) averages the *vectors* first so zero-mean noise cancels in $\\mathbb{R}^p$ while a persistent directional shift reinforces coherently.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["02_multivariate_spc"], 1))),
    md(
        """## References

1. **Crosier, R. B.** (1988). Multivariate generalizations of cumulative sum quality-control schemes. *Technometrics*, **30**(3), 291–303. https://doi.org/10.1080/00401706.1988.10488402
2. **Hotelling, H.** (1947). Multivariate quality control, illustrated by the air testing of sample bombsights. In C. Eisenhart, M. W. Hastay, & W. A. Wallis (Eds.), *Techniques of Statistical Analysis* (pp. 111–184). McGraw-Hill.
3. **Lowry, C. A., Woodall, W. H., Champ, C. W., & Rigdon, S. E.** (1992). A multivariate exponentially weighted moving average control chart. *Technometrics*, **34**(1), 46–53. https://doi.org/10.2307/1269551
4. **Mason, R. L., Tracy, N. D., & Young, J. C.** (1995). Decomposition of $T^2$ for multivariate control chart interpretation. *Journal of Quality Technology*, **27**(2), 99–108. https://doi.org/10.1080/00224065.1995.11979573
5. **Tracy, N. D., Young, J. C., & Mason, R. L.** (1992). Multivariate control charts for individual observations. *Journal of Quality Technology*, **24**(2), 88–95. https://doi.org/10.1080/00224065.1992.12015232"""
    ),
]


# ---------------------------------------------------------------------------
# Chapter 03 · PCA Latent-Space Monitoring (T2 + Q) and Sensor Fault Isolation
# ---------------------------------------------------------------------------
_CH03 = [
    md(
        colab_badge("notebooks/03_pca_fault_diagnosis.ipynb")
        + "\n\n"
        """# 03 · PCA Latent-Space Monitoring (T2 + Q) and Sensor Fault Isolation

**Prerequisites:** [Volume I Ch. 07 (Collinearity & Leverage)](https://ktwyw.github.io/engstat/notebooks/linear-regression), [Volume I Ch. 11 (Control Charts)](https://ktwyw.github.io/engstat/notebooks/spc-and-capability), Hotelling $T^2$ in `Chapter 02`, Singular Value Decomposition (SVD) | **Estimated Study Time:** 75 min

A single-screw polymer melt extruder (`extruder_mspc`, synthetic teaching dataset, $N = 220$ runs across $p = 8$ sensors) logs three barrel zone temperatures (`T_zone1_c`, `T_zone2_c`, `T_zone3_c`), melt exit temperature (`T_melt_c`), screw speed (`screw_rpm`), drive torque (`torque_nm`), die head pressure (`die_pressure_mpa`), and inline slit-die viscosity (`slit_eta_pas`). Although eight wires enter the data historian, mass conservation, axial heat conduction, viscous dissipation, and shear-thinning melt rheology constrain normal operation to just $a = 3$ latent physical degrees of freedom: feed throughput, barrel thermal setpoint level, and resin molecular-weight variation (capturing $98.8$ % of standardized variance).

Applying full-rank 8-variable Hotelling $T^2$ directly to collinear plant arrays causes two engineering problems:
1. Five tiny residual eigenvalues (namely $\\lambda_4, \\dots, \\lambda_8 \\ll 1$ in the tail) dominate $\\mathbf{S}^{-1}$, mixing normal large-amplitude throughput swings with subtle conservation-balance violations into a single undifferentiated number.
2. When an alarm sounds, plant operators face a high-stakes diagnostic choice: is the die **breaker-plate screen pack clogging** (runs $161\\text{–}190$, requiring a line shutdown to swap the screen), or has the **Zone-3 barrel thermocouple drifted** by $+3.6$ $^\\circ\\mathrm{C}$ (runs $191\\text{–}220$, an instrument offset that can be recalibrated without pulling the screw)?

### Learning Objectives

- **Conceptual:** Partition collinear sensor space into the $a$ dimensional PCA physical-correlation subspace (monitored by $T_a^2$ scores) and its $(p - a)$ dimensional orthogonal residual subspace (monitored by Squared Prediction Error $Q$ residuals), and explain why residual contribution bars suffer cross-sensor smearing.
- **Algorithmic:** Implement standardized SVD-PCA projection, the Jackson–Mudholkar three-moment upper control limit $Q_{\\alpha}$, and Dunia–Qin single-sensor subspace fault reconstruction in plain NumPy.
- **Verification:** Cross-check plain-NumPy values against `mspc.pca_monitor`, `PCAMonitorModel.evaluate`, `contributions`, and `isolate_sensor_fault` across all $220$ extruder runs, recovering the $+3.6$ $^\\circ\\mathrm{C}$ `T_zone3_c` sensor offset."""
    ),
    setup_cell(
        [
            "from scipy import stats",
            "from engstat_adv import datasets, mspc, viz",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### 1. Standardized Latent-Subspace Decomposition: $T_a^2$ and $Q$

Because extruder telemetry mixes barrel temperatures near $200$ $^\\circ\\mathrm{C}$, die pressures near $15$ $\\mathrm{MPa}$, and melt viscosities near $620$ $\\mathrm{Pa\\cdot s}$, we first put every channel on dimensionless equal footing by standardizing against the $m$ Phase I normal runs: $z_{ij} = (x_{ij} - \\bar x_j) / s_j$. Taking the Singular Value Decomposition of $\\mathbf{Z}\\mathstrut_{\\mathrm{ref}} / \\sqrt{m - 1}$ extracts the sorted correlation eigenvalues $\\lambda_1 \\ge \\dots \\ge \\lambda_p \\ge 0$ and orthonormal loading vectors.

Retaining the top $a < p$ physical directions in $\\mathbf{P} \\in \\mathbb{R}^{p \\times a}$ splits any standardized vector $\\mathbf{z} \\in \\mathbb{R}^p$ into two orthogonal pieces in the equations below: latent scores $\\mathbf{t} = \\mathbf{P}^{\\mathsf{T}}\\mathbf{z}$ measuring motion *along* the normal operating manifold (summarized by $T_a^2$ scores), and residual vector $\\mathbf{e} = \\tilde{\\mathbf{C}}\\mathbf{z}$ with $\\tilde{\\mathbf{C}} = \\mathbf{I}\\mathstrut_p - \\mathbf{P}\\mathbf{P}^{\\mathsf{T}}$ measuring how far the point breaks *out* of normal physical balances (summarized by Squared Prediction Error $Q$ residuals):

$$
\\mathbf{z} = \\mathbf{P}\\mathbf{t} + \\mathbf{e}, \\qquad
T_a^2 = \\sum_{j=1}^{a} \\frac{t_j^2}{\\lambda_j}, \\qquad
Q = \\lVert \\mathbf{e} \\rVert_2^2 = \\mathbf{z}^{\\mathsf{T}}\\tilde{\\mathbf{C}}\\mathbf{z}.
$$

In-model $T_a^2$ obeys the Phase II Tracy–Young–Mason cutoff with $a$ and $m - a$ degrees of freedom, whereas residual $Q$ flags broken conservation laws or drifting sensors.

### 2. Jackson–Mudholkar Three-Moment Control Limit $Q_{\\alpha}$

Under normal operation, $Q = \\sum_{j=a+1}^{p} \\lambda_j w_j^2$ is a weighted sum of $p - a$ independent $\\chi^2_1$ noise components with unequal residual variances $\\lambda_{a+1}, \\dots, \\lambda_p$, so an ordinary unweighted chi-squared table does not apply.

Jackson and Mudholkar (1979) approximate the upper $1 - \\alpha$ quantile of $Q$ by matching the first three residual eigenvalue power sums $\\theta_r = \\sum_{j=a+1}^{p} \\lambda_j^r$ for $r = 1, 2, 3$ through a Wilson–Hilferty power exponent $h_0$ to standard normal quantile $z_{1 - \\alpha}$:

$$
Q_{\\alpha} = \\theta_1\\left[1 + \\frac{z_{1 - \\alpha}\\sqrt{2\\theta_2 h_0^2}}{\\theta_1}
{}+ \\frac{\\theta_2 h_0 (h_0 - 1)}{\\theta_1^2}\\right]^{1 / h_0},
\\qquad
h_0 = 1 - \\frac{2\\theta_1\\theta_3}{3\\theta_2^2}.
$$

### 3. Dunia–Qin Single-Sensor Subspace Fault Reconstruction

When sensor $j$ develops an additive bias of $\\Delta x_j$ physical units (or $\\delta_j = \\Delta x_j / s_j$ standardized units along unit coordinate axis $\\boldsymbol{\\xi}\\mathstrut_j$ of sensor space), the observed residual vector becomes $\\mathbf{e} = \\tilde{\\mathbf{C}}(\\mathbf{z}^{\\ast} + \\delta_j\\boldsymbol{\\xi}\\mathstrut_j)$. Because off-diagonal entries of $\\tilde{\\mathbf{C}}$ are nonzero, raw contribution bars $e_k^2$ smear one broken probe's offset across healthy correlated neighbors.

Dunia and Qin (1998) eliminate smearing by asking a direct counterfactual question for each candidate sensor $j \\in \\{1, \\dots, p\\}$: how small does $Q$ become if we slide sensor $j$ freely along $\\boldsymbol{\\xi}\\mathstrut_j$ to best restore the PCA balance? Minimizing $Q_{\\mathrm{rec}, j}(\\delta) = \\lVert \\tilde{\\mathbf{C}}(\\mathbf{z} - \\delta\\boldsymbol{\\xi}\\mathstrut_j)\\rVert_2^2$ using $\\tilde{\\mathbf{C}}^2 = \\tilde{\\mathbf{C}}$ yields closed-form expressions for the optimal standardized shift $\\hat\\delta_j$, reconstructed residual norm $Q_{\\mathrm{rec}, j}$, and physical bias estimate $\\widehat{\\Delta x}\\mathstrut_j$:

$$
\\hat\\delta_j = \\frac{\\boldsymbol{\\xi}_j^{\\mathsf{T}}\\tilde{\\mathbf{C}}\\mathbf{z}}{\\tilde C_{jj}}
= \\frac{e_j}{\\tilde C_{jj}},
\\qquad
Q_{\\mathrm{rec}, j} = Q - \\frac{e_j^2}{\\tilde C_{jj}},
\\qquad
\\widehat{\\Delta x}_j = s_j\\,\\hat\\delta_j.
$$

If sensor $j^{\\ast}$ really is the sole faulty sensor, reconstructing coordinate $j^{\\ast}$ strips out $\\delta_{j^{\\ast}}\\tilde{\\mathbf{C}}\\boldsymbol{\\xi}\\mathstrut_{j^{\\ast}}$ completely and drops $Q_{\\mathrm{rec}, j^{\\ast}}$ back below $Q_{\\alpha}$, simultaneously estimating the physical sensor offset $\\widehat{\\Delta x}\\mathstrut_{j^{\\ast}}$.

| Symbol | Meaning | Units |
|---|---|---|
| $p, a, m$ | Total sensor channels, retained principal components, and baseline run count | sensors; PCs; runs |
| $\\mathbf{P}, \\tilde{\\mathbf{C}}$ | Retained loading matrix of shape $p \\times a$ and residual projection matrix $\\mathbf{I}\\mathstrut_p - \\mathbf{P}\\mathbf{P}^{\\mathsf{T}}$ | dimensionless |
| $T_a^2, Q$ | Latent-subspace Hotelling statistic and orthogonal Squared Prediction Error (SPE) | dimensionless |
| $\\theta_1, \\theta_2, \\theta_3, h_0$ | Residual eigenvalue power sums and Jackson–Mudholkar power exponent | dimensionless |
| $Q_{\\mathrm{rec}, j}, \\widehat{\\Delta x}\\mathstrut_j$ | Reconstructed SPE assuming sensor $j$ is faulty, and estimated physical fault offset | dimensionless; sensor unit |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

We fit a 3-component SVD-PCA model to the $m = 160$ normal baseline runs of `extruder_mspc` in plain NumPy, evaluate Jackson–Mudholkar's $Q_{0.01}$ threshold, and perform Dunia–Qin single-sensor reconstruction on run $201$ (`index 200`, inside the Zone-3 thermocouple drift regime), verifying exact agreement with `mspc.pca_monitor`.

> **Common Pitfalls and Watch-Outs:**
> - **Forgetting standardization on mixed-unit telemetry:** Without dividing by baseline column standard deviations $s_j$, `slit_eta_pas` (SD $\\approx 52$ $\\mathrm{Pa\\cdot s}$ baseline) accounts for $>95$ % of raw Euclidean variance, blinding PC1 and PC2 to die pressure (SD $\\approx 1.3$ $\\mathrm{MPa}$ baseline) and barrel temperatures.
> - **Watching $T_a^2$ without $Q$:** Because thermocouple drift and screen clogging violate the normal correlation equations orthogonally to $\\mathbf{P}$, $T_a^2$ barely moves during either fault. An un-paired PCA $T_a^2$ chart is dangerously blind to broken conservation laws.
> - **Trusting raw contribution bars without reconstruction:** Smearing through off-diagonal entries of $\\tilde{\\mathbf{C}}$ makes healthy barrel thermocouples look partially guilty when Zone 3 drifts; always confirm single-sensor faults via $Q_{\\mathrm{rec}, j} < Q_{\\alpha}$."""
    ),
    code(
        r"""# Load synthetic 8-sensor polymer melt extruder log [SYNTHETIC TEACHING DATASET]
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
X_ext = np.column_stack([ext[c] for c in sensor_cols])
X_base = X_ext[:160]
m, p = X_base.shape
a, alpha_pca = 3, 0.01

# 1. Plain-NumPy standardization and SVD of Z_base
mu_b = np.mean(X_base, axis=0)
sd_b = np.std(X_base, axis=0, ddof=1)
Z_base = (X_base - mu_b) / sd_b
_, s_vals, Vt = np.linalg.svd(Z_base, full_matrices=True)
all_eigs = (s_vals**2) / float(m - 1)
P = Vt[:a].T.copy()
for j in range(a):
    if P[np.argmax(np.abs(P[:, j])), j] < 0.0:
        P[:, j] = -P[:, j]

# 2. Jackson-Mudholkar three-moment Q_alpha cutoff from residual eigenvalues
res_eigs = all_eigs[a:]
th1, th2, th3 = float(np.sum(res_eigs)), float(np.sum(res_eigs**2)), float(np.sum(res_eigs**3))
h0 = 1.0 - (2.0 * th1 * th3) / (3.0 * th2**2)
z_crit = float(stats.norm.ppf(1.0 - alpha_pca))
q_ucl_manual = th1 * (1.0 + z_crit * np.sqrt(2.0 * th2 * h0**2) / th1 + th2 * h0 * (h0 - 1.0) / (th1**2)) ** (1.0 / h0)

# 3. Dunia-Qin single-sensor reconstruction on run 201 (index 200)
C_tilde = np.eye(p) - P @ P.T
z_200 = (X_ext[200] - mu_b) / sd_b
e_200 = C_tilde @ z_200
q_200 = float(np.dot(e_200, e_200))
q_rec_manual = q_200 - (e_200**2) / np.diag(C_tilde)
best_j_manual = int(np.argmin(q_rec_manual))
fault_mag_manual = float((e_200[best_j_manual] / C_tilde[best_j_manual, best_j_manual]) * sd_b[best_j_manual])

pca_mod = mspc.pca_monitor(X_base, n_components=a, alpha=alpha_pca)
pca_ev = pca_mod.evaluate(X_ext)
iso_200 = pca_mod.isolate_sensor_fault(X_ext[200])

assert np.allclose(P, pca_mod.loadings, rtol=1e-12, atol=1e-12)
assert np.isclose(q_ucl_manual, pca_mod.q_ucl, rtol=1e-12)
assert np.isclose(q_200, pca_ev.q_spe[200], rtol=1e-12)
assert np.allclose(q_rec_manual, iso_200.q_reconstructed, rtol=1e-12, atol=1e-12)
assert best_j_manual == iso_200.best_sensor == 2
assert np.isclose(fault_mag_manual, iso_200.fault_magnitude, rtol=1e-12)

heading("Plain-NumPy vs. engstat_adv PCA Monitoring & Reconstruction")
print(pca_mod.summary())
print("\nRun 201 Dunia-Qin Isolation:")
print(iso_200.summary())"""
    ),
    md(
        """## Engineering Case Studies and Visualization

### Case Study 3.1 — Paired $T^2$ and $Q$ Extruder Monitoring Across Normal, Clogging, and Sensor-Drift Regimes

Across all $220$ runs of `extruder_mspc` (physics-grounded synthetic extruder benchmark: runs $1\\text{–}160$ `normal`, runs $161\\text{–}190$ progressive die `screen_clog` ramping head pressure $+0.55 \\to +1.45$ $\\mathrm{MPa}$ and torque $+4.0 \\to +10.5$ $\\mathrm{N\\cdot m}$ without throughput increase, and runs $191\\text{–}220$ pure $+3.60$ $^\\circ\\mathrm{C}$ additive offset on `T_zone3_c`), we plot the paired PCA $T_3^2$ and $Q$ charts."""
    ),
    code(
        r"""runs = ext["run"]
fig, (ax_t2, ax_q) = plotting.figure(1, 2)
viz.plot_t2_spe(pca_ev, ax_t2=ax_t2, ax_q=ax_q)

for ax in (ax_t2, ax_q):
    ax.axvline(160.5, color=plotting.COLORS["muted"], ls=":", lw=1.1)
    ax.axvline(190.5, color=plotting.COLORS["muted"], ls="--", lw=1.1)
    ax.set_xlabel("Extruder run number (-)")

ax_t2.set_ylim(0.0, 15.2)
plotting.panel_label(ax_t2, "(a)", r"In-Model PCA $T^2$ ($a = 3$)")
plotting.panel_label(ax_q, "(b)", r"Residual $Q$ (SPE) Chart")

plt.show()

print(
    f"In-model T^2 alarms -> normal (1..160): {int(np.sum(pca_ev.out_of_control_t2[:160]))}, "
    f"screen_clog (161..190): {int(np.sum(pca_ev.out_of_control_t2[160:190]))}, "
    f"tc_zone3_drift (191..220): {int(np.sum(pca_ev.out_of_control_t2[190:]))}"
)
print(
    f"Residual Q alarms   -> normal (1..160): {int(np.sum(pca_ev.out_of_control_q[:160]))}, "
    f"screen_clog (161..190): {int(np.sum(pca_ev.out_of_control_q[160:190]))}, "
    f"tc_zone3_drift (191..220): {int(np.sum(pca_ev.out_of_control_q[190:]))}"
)"""
    ),
    md(
        """**How to Read Figure 3.1:**
- **Panel (a)** plots in-model PCA Hotelling $T_3^2$ (cobalt trace) against the 99 % Phase II Tracy–Young–Mason limit $\\mathrm{UCL} = 11.95$ (dashed crimson; dotted vertical line at run $160.5$ marks screen-clog onset, dashed vertical line at run $190.5$ marks Zone-3 thermocouple drift). Only $1 / 160$ baseline runs exceeds $11.95$ (matching nominal $\\alpha = 0.01$ rate), and $0 / 60$ faulty runs trigger $T_3^2$ because neither fault moves within the normal throughput–temperature–viscosity plane.
- **Panel (b)** plots the orthogonal Squared Prediction Error $Q$ (cerulean trace) against Jackson–Mudholkar's $Q_{0.01} = 0.303$ limit. During normal runs only $1 / 160$ false alarm occurs; during progressive screen-pack clogging (`161..190`) $Q$ ramps smoothly upward as die pressure decouples from screw RPM (triggering $16 / 30$ alarms once clogging builds); and during Zone-3 thermocouple drift (`191..220`) $Q$ jumps immediately to $1.4\\text{–}2.7$, flagging $30 / 30$ runs.

### Case Study 3.2 — Contribution Smearing vs. Dunia–Qin Fault Reconstruction on Zone-3 Thermocouple Drift

To isolate why $Q$ jumped on run $201$ (and verify consistency across all $30$ sensor-drift runs `191..220`), Panel (a) displays the additive residual contributions $e_j^2$ (`pca_mod.contributions`), while Panel (b) displays Dunia–Qin's reconstructed residual norm $Q_{\\mathrm{rec}, j}$ when each of the eight sensors is tested in turn as the sole fault source."""
    ),
    code(
        r"""short_names = ["T_z1", "T_z2", "T_z3", "T_melt", "RPM", "Torque", "P_die", "Eta_slit"]
contrib_200 = pca_mod.contributions(X_ext[200])

all_tc_isolations = [pca_mod.isolate_sensor_fault(X_ext[i]) for i in range(190, 220)]
isolated_indices = np.array([r.best_sensor for r in all_tc_isolations])
est_drifts_c = np.array([r.fault_magnitude for r in all_tc_isolations])

assert np.all(isolated_indices == 2)
assert np.all(np.array([r.q_reconstructed[2] for r in all_tc_isolations]) < pca_mod.q_ucl * 1.5)
assert np.isclose(np.mean(est_drifts_c), 3.60, atol=0.15)

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): Raw Q contribution bars showing smearing onto T_z1, T_z2, T_melt
viz.plot_contributions(short_names, contrib_200["q"], ax=ax1, ylabel=r"Additive $Q$ contribution (-)")
plotting.panel_label(ax1, "(a)", r"Run 201 Raw $Q$ Contributions")

# Panel (b): Dunia-Qin reconstructed Q across all 8 candidate sensors
pos = np.arange(len(short_names))
cols_rec = [
    plotting.COLORS["crimson"] if j == iso_200.best_sensor else plotting.COLORS["cerulean"]
    for j in range(len(short_names))
]
ax2.bar(pos, iso_200.q_reconstructed, color=cols_rec, width=0.62, alpha=0.90, label=r"Reconstructed $Q_{\mathrm{rec}, j}$")
ax2.axhline(iso_200.q_original, color=plotting.COLORS["ink"], ls=":", lw=1.1, label=f"Original Q = {iso_200.q_original:.2f}")
ax2.axhline(pca_mod.q_ucl, color=plotting.COLORS["crimson"], ls="--", lw=1.25, label=f"Q UCL = {pca_mod.q_ucl:.3f}")
ax2.set_xticks(pos)
ax2.set_xticklabels(short_names, rotation=28, ha="right")
ax2.set_ylabel(r"Reconstructed SPE $Q_{\mathrm{rec}, j}$ (-)")
ax2.set_ylim(0.0, 2.75)
plotting.panel_label(ax2, "(b)", "Dunia-Qin Subspace Reconstruction")
ax2.legend(loc="upper left", ncol=2, fontsize=7.8)

plt.show()

print(f"Sensor isolated across runs 191..220: index 2 ({sensor_cols[2]}) on {int(np.sum(isolated_indices == 2))}/30 runs")
print(f"Estimated Zone-3 TC drift across runs 191..220: mean = +{np.mean(est_drifts_c):.2f} degC (SD = {np.std(est_drifts_c, ddof=1):.2f} degC vs true +3.60 degC)")"""
    ),
    md(
        """**How to Read Figure 3.2:**
- **Panel (a)** displays the eight additive $Q$ contributions $e_j^2$ on run $201$ (`sum = 2.079`). Although `T_z3` (`T_zone3_c`, sensor `#3`, crimson bar at $1.513$ units) is largest, off-diagonal projection smearing through $\\tilde{\\mathbf{C}}$ induces substantial secondary bars on `T_z1` (at $0.240$ units), `T_z2` (at $0.182$ units), and `T_melt` (at $0.112$ units) even though those three thermocouples are completely healthy.
- **Panel (b)** evaluates Dunia–Qin single-sensor reconstruction $Q_{\\mathrm{rec}, j}$ across all eight candidate channels. Reconstructing any of the seven healthy sensors leaves $Q_{\\mathrm{rec}, j} \\in [1.76, 2.08]$, far above the dashed crimson control limit $Q_{0.01} = 0.303$. Reconstructing candidate `#3` (`T_z3`, crimson bar) collapses $Q_{\\mathrm{rec}, 2}$ all the way down to $0.047 < 0.303$, proving that a single instrument offset explains the entire correlation break. Across all $30$ drift runs (`191..220`), `isolate_sensor_fault` identifies `T_zone3_c` $30 / 30$ times with mean estimated offset $+3.64$ $^\\circ\\mathrm{C}$ (versus true injected drift $+3.60$ $^\\circ\\mathrm{C}$ on channel 3)."""
    ),
    md(
        """## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 3.1:</strong> What would happen if we retained all $a = p = 8$ principal components in `pca_monitor`?</summary>

When $a = p$, the loading matrix $\\mathbf{P}$ is an $8 \\times 8$ orthogonal matrix spanning all of $\\mathbb{R}^8$, so $\\mathbf{P}\\mathbf{P}^{\\mathsf{T}} = \\mathbf{I}\\mathstrut_8$ and the residual projection matrix vanishes identically (giving $\\tilde{\\mathbf{C}} = \\mathbf{0}$ and $Q \\equiv 0$ everywhere). At that point $T_p^2$ reduces algebraically to full-rank Hotelling $T^2$, sacrificing the physical separation between normal operating-plane movements and conservation-law / sensor-consistency violations.
</details>

<details>
<summary><strong>Question 3.2:</strong> Under what geometric condition can a single-sensor bias on sensor $j$ fail to be reconstructible from $Q$?</summary>

Look at the denominator of $\\hat\\delta_j = e_j / \\tilde C_{jj}$ where $\\tilde C_{jj} = \\lVert \\tilde{\\mathbf{C}}\\boldsymbol{\\xi}\\mathstrut_j \\rVert_2^2$. If $\\tilde C_{jj} = 0$, unit coordinate vector $\\boldsymbol{\\xi}\\mathstrut_j$ lies entirely inside the retained principal subspace $\\mathrm{span}(\\mathbf{P})$ — meaning sensor $j$ varies completely independently of the remaining $p - 1$ sensors with zero analytical redundancy. Physical hardware redundancy (such as four thermally coupled barrel/melt zones) guarantees $\\tilde C_{jj} > 0$ so any single drifting probe is observable in $Q$.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["03_pca_fault_diagnosis"], 1))),
    md(
        """## References

1. **Dunia, R., & Qin, S. J.** (1998). Subspace approach to multidimensional fault identification and reconstruction. *AIChE Journal*, **44**(8), 1813–1831. https://doi.org/10.1002/aic.690440812
2. **Jackson, J. E., & Mudholkar, G. S.** (1979). Control procedures for residuals associated with principal component analysis. *Technometrics*, **21**(3), 341–349. https://doi.org/10.1080/00401706.1979.10489779
3. **Montgomery, D. C.** (2019). *Introduction to Statistical Quality Control* (8th ed., Ch. 11). Wiley. ISBN 978-1-119-39930-8."""
    ),
]


# ---------------------------------------------------------------------------
# Chapter 04 · Rheological Profile Monitoring and Change-Point Detection
# ---------------------------------------------------------------------------
_CH04 = [
    md(
        colab_badge("notebooks/04_profiles_and_changepoints.ipynb")
        + "\n\n"
        """# 04 · Rheological Profile Monitoring and Change-Point Detection

**Prerequisites:** [Volume I Ch. 07 (Linear Least Squares)](https://ktwyw.github.io/engstat/notebooks/linear-regression), [Volume I Ch. 11 (Control Charts)](https://ktwyw.github.io/engstat/notebooks/spc-and-capability), Hotelling $T^2$ in `Chapter 02`, QR orthogonalization | **Estimated Study Time:** 60 min

Quality release of a polymer dispersion or coating slurry rarely boils down to one scalar number per batch. On a rotational rheometer (`carreau_flow_profiles`, synthetic teaching dataset, $28$ batches swept across $k = 12$ logarithmically spaced shear rates $\\dot\\gamma \\in [0.05, 500]$ $\\mathrm{s}^{-1}$ per sweep), every batch traces a continuous shear-thinning flow curve spanning three distinct physical regimes:

1. **Low-shear Newtonian plateau where $\\dot\\gamma \\ll 1 / \\lambda$:** Polymer chains relax faster than shear deforms them, holding viscosity flat at the zero-shear plateau $\\eta_0$ (sensitive primarily to weight-average molecular weight $M_w$ variations).
2. **Curved viscoelastic transition knee where $\\dot\\gamma \\sim 1 / \\lambda$:** Chain disentanglement begins once shear rate approaches the reciprocal of the characteristic relaxation time $\\lambda$, with the dimensionless Yasuda exponent $a > 0$ governing how sharply the plateau bends into thinning (broad molecular-weight distributions soften this knee through smaller $a$ values).
3. **High-shear power-law thinning regime where $\\dot\\gamma \\gg 1 / \\lambda$:** Viscosity falls linearly on log-log axes with slope $n - 1 < 0$, governed by the dimensionless flow behavior index $n \\in (0, 1)$.

The **Carreau–Yasuda constitutive equation** joins all three regimes smoothly in one formula:

$$
\\eta(\\dot\\gamma) = \\eta_0\\bigl[1 + (\\lambda\\dot\\gamma)^a\\bigr]^{(n - 1)/a}.
$$

Checking a single mid-range spindle speed fails whenever distinct molecular upsets perturb different shear regimes: batches $23\\text{–}25$ carry excess weight-average molecular weight $M_w$ (lifting the low-shear Newtonian plateau $\\eta_0$ while high-shear viscosity barely changes), whereas batches $26\\text{–}28$ suffer broadened molecular-weight distribution (raising the power-law exponent $n$ from $0.38$ to $0.49$ so low-shear $\\eta_0$ looks normal while high-shear coating viscosity climbs excessively). Meanwhile, continuous process historians present the complementary temporal problem: abrupt catalyst or feed regime shifts occur at *unknown* timestamps that must be segmented accurately offline (**PELT**) or flagged live as samples arrive (**BOCPD**).

### Learning Objectives

- **Conceptual:** Explain why mapping functional curves onto an orthonormal polynomial basis with successive-difference Phase I covariance avoids Vandermonde ill-conditioning and shift self-masking, and contrast offline penalized dynamic programming (PELT) against online Bayesian run-length filtering (BOCPD).
- **Algorithmic:** Project log-log rheological flow curves onto a discrete orthonormal Legendre–QR basis to compute profile $T^2$ and residual MSE, and implement exact penalized dynamic-programming segmentation in plain NumPy.
- **Verification:** Cross-check plain-NumPy profile $T^2$ and dynamic-programming segmentation against `changepoint.profile_monitor`, `changepoint.pelt`, and `changepoint.bocpd`."""
    ),
    setup_cell(
        [
            "from scipy import stats",
            "from engstat_adv import changepoint, datasets",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### 1. Orthonormal Legendre–QR Functional Profile Monitoring

Let batch $i \\in \\{1, \\dots, m\\}$ be measured at $k$ common grid coordinates $x_1 < \\dots < x_k$, where $x_j = \\log_{10}\\dot\\gamma_j$ and $y_{ij} = \\log_{10}\\eta_i(\\dot\\gamma_j)$. Fitting raw powers $1, x, x^2$ couples the intercept and curvature columns strongly, so we rescale $x_j$ affinely onto $\\xi_j \\in [-1, 1]$ and take a reduced QR factorization of the degree $d$ Legendre matrix to obtain a discrete orthonormal basis $\\mathbf{B} \\in \\mathbb{R}^{k \\times p}$ satisfying $\\mathbf{B}^{\\mathsf{T}}\\mathbf{B} = \\mathbf{I}\\mathstrut_p$ with $p = d + 1 < k$.

For quadratic profiles of degree $d = 2$ with $p = 3$ basis terms, projecting each log-viscosity curve onto $\\mathbf{B}$ extracts three physically interpretable coordinates in $\\mathbf{c}\\mathstrut_i$ — overall log-viscosity level, average shear-thinning slope, and plateau-to-thinning transition curvature — while the orthogonal remainder measures within-curve lack-of-fit $\\mathrm{MSE}\\mathstrut_i$:

$$
\\mathbf{c}_i = \\mathbf{B}^{\\mathsf{T}}\\mathbf{y}_i,
\\qquad
\\mathrm{MSE}_i = \\frac{\\lVert \\mathbf{y}_i - \\mathbf{B}\\mathbf{c}_i \\rVert_2^2}{k - p}.
$$

When monitoring against $m_b$ designated Phase II baseline batches, $\\mathbf{c}\\mathstrut_i$ is tested via Hotelling $T^2$ against the Tracy–Young–Mason $F_{p, m_b - p}$ cutoff. When screening an unlabeled Phase I archive that may already contain sustained batch shifts, Kang & Albin (2000) and Woodall et al. (2004) estimate baseline covariance from **successive batch differences** so step shifts between regimes cancel except at the single transition pair:

$$
\\mathbf{S}_{\\mathrm{diff}} = \\frac{1}{2(m - 1)}\\sum_{i=1}^{m-1}
(\\mathbf{c}_{i+1} - \\mathbf{c}_i)(\\mathbf{c}_{i+1} - \\mathbf{c}_i)^{\\mathsf{T}}.
$$

### 2. Offline Exact Change-Point Segmentation via PELT

Now consider a continuous 1D historian stream $y_{1:N}$ containing an unknown number $K$ of step-change regime boundaries $0 = \\tau_0 < \\tau_1 < \\dots < \\tau_K < \\tau_{K+1} = N$. Adding more split points always lowers the within-segment sum of squared errors, so we add a complexity penalty $\\beta_{\\mathrm{pen}}$ for every declared change-point (under Gaussian mean shifts scaled by noise variance $\\sigma^2$, segment cost is $\\mathcal{C}(y_{(\\tau+1):t}) = \\sigma^{-2}\\sum_{s=\\tau+1}^{t}(y_s - \\bar y_{(\\tau+1):t})^2$ and BIC sets $\\beta_{\\mathrm{pen}} = 2\\ln N$ units).

In the Bellman dynamic-programming recursion below (initialized at $F(0) = -\\beta_{\\mathrm{pen}}$ so the first segment carries zero penalty), $F(t)$ stores the minimum total penalized cost through timestamp $t$ by testing candidate last-change locations $\\tau$ in the active set $R_t$:

$$
F(t) = \\min_{\\tau \\in R_t}\\Bigl[F(\\tau) + \\mathcal{C}(y_{(\\tau+1):t}) + \\beta_{\\mathrm{pen}}\\Bigr].
$$

Killick, Fearnhead, and Eckley's (2012) **Pruned Exact Linear Time (PELT)** algorithm proves that whenever $F(\\tau) + \\mathcal{C}(y_{(\\tau+1):t}) > F(t)$, split point $\\tau$ can *never* be the optimal predecessor at any future time $s > t$ and can be pruned permanently from $R_s$, reducing computational cost from $O(N^2)$ to expected $O(N)$ with zero approximation error.

### 3. Bayesian Online Change-Point Detection (Adams–MacKay BOCPD)

In live streaming telemetry where future data $y_{(t+1):N}$ have not yet arrived, Adams and MacKay (2007) track the posterior probability distribution over the current **run length** $r_t \\in \\{0, 1, \\dots, t\\}$ — the number of samples elapsed since the most recent regime shift. At each new sample $y_t$, every existing run-length hypothesis either resets to $r_t = 0$ with constant geometric hazard $H \\in (0, 1)$ or grows to $r_t = r_{t-1} + 1$ with survival weight $1 - H$, weighted by its conjugate Normal–Inverse-Gamma Student $t$ predictive density $\\pi(y_t \\mid r_{t-1})$:

$$
P(r_t, y_{1:t}) =
\\begin{cases}
H\\,\\pi(y_t \\mid \\text{prior}) \\sum_{r_{t-1}=0}^{t-1} P(r_{t-1}, y_{1:(t-1)}), & r_t = 0, \\\\
(1 - H)\\,\\pi(y_t \\mid r_{t-1})\\,P(r_{t-1}, y_{1:(t-1)}), & r_t = r_{t-1} + 1.
\\end{cases}
$$

When a genuine regime shift arrives, $\\pi(y_t \\mid \\text{prior})$ strongly dominates the stale long-run predictive density, causing the maximum *a posteriori* (MAP) run length $r_t^{\\mathrm{MAP}}$ to drop abruptly back near zero.

| Symbol | Meaning | Units |
|---|---|---|
| $\\eta_0, \\lambda$ | Zero-shear Newtonian plateau viscosity and characteristic polymer relaxation time | $\\mathrm{Pa\\cdot s}$; $\\mathrm{s}$ |
| $a, n$ | Yasuda transition-breadth parameter and high-shear power-law flow index | dimensionless |
| $k, p = d + 1$ | Grid points per batch profile and retained orthonormal polynomial basis dimension | points; terms |
| $\\mathbf{B}, \\mathbf{c}\\mathstrut_i, \\mathrm{MSE}\\mathstrut_i$ | Discrete Legendre–QR basis of shape $k \\times p$, batch $i$ coefficient vector, and residual curve MSE | dimensionless; $(\\log_{10}\\eta)^2$ |
| $F(t), \\beta_{\\mathrm{pen}}$ | Minimum penalized segmentation cost through sample $t$ and complexity penalty per change-point | log-likelihood units |
| $r_t, H$ | Online run length since last regime shift and prior change-point hazard rate | samples; $\\text{sample}^{-1}$ |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

Below we build both core solvers in plain NumPy: (1) discrete Legendre–QR orthonormal projection and Phase II profile $T^2$ on `carreau_flow_profiles` (`22` baseline batches + `6` out-of-control rheology batches), and (2) exact dynamic-programming mean-shift segmentation on a three-regime reactor signal, verifying machine-precision agreement with `changepoint.profile_monitor` and `changepoint.pelt`.

> **Common Pitfalls and Watch-Outs:**
> - **Raw monomial Vandermonde matrices:** Fitting $y = a_0 + a_1 x + a_2 x^2 + \\dots$ without QR orthogonalization couples $a_0$ and $a_2$ strongly and destroys numerical conditioning once $d \\ge 3$. Discrete Legendre–QR gives $\\mathbf{B}^{\\mathsf{T}}\\mathbf{B} = \\mathbf{I}\\mathstrut_p$ at machine precision on any grid.
> - **Estimating PELT noise scale from overall `np.std(y)`:** On a multi-regime log containing large step shifts, `np.std(y)` is dominated by the jumps between regimes rather than within-regime sensor noise, blinding penalized likelihood to real shifts. Estimate $\\hat\\sigma$ from first differences via $\\mathrm{MAD}(\\Delta y / \\sqrt{2}) / 0.6745$.
> - **AIC penalty over-segmentation:** An $O(1)$ AIC penalty (where $\\beta_{\\mathrm{pen}} = 4$ stays fixed) does not grow with series length $N$ and fragments long stationary series into false micro-segments; BIC (using $2\\ln N$ penalty) scales consistently with $N$."""
    ),
    code(
        r"""# Load synthetic Carreau-Yasuda rotational rheometry batch curves [SYNTHETIC TEACHING DATASET]
cy = datasets.load("carreau_flow_profiles")
gdot = cy["shear_rate_s_inv"][:12]
xg = np.log10(gdot)
Y_log = np.log10(cy["viscosity_pas"].reshape(28, 12))

# 1. Plain-NumPy discrete Legendre-QR basis B (12 x 3) and Phase II profile T^2
xi = (xg - 0.5 * (xg[0] + xg[-1])) / (0.5 * (xg[-1] - xg[0]))
Q_qr, R_qr = np.linalg.qr(np.polynomial.legendre.legvander(xi, 2), mode="reduced")
B = Q_qr * np.where(np.diag(R_qr) >= 0.0, 1.0, -1.0)
coefs_manual = Y_log @ B
res_curves = Y_log - coefs_manual @ B.T
mse_manual = np.sum(res_curves**2, axis=1) / float(12 - 3)

C_base = coefs_manual[:22]
mu_c = np.mean(C_base, axis=0)
S_c = ((C_base - mu_c).T @ (C_base - mu_c)) / 21.0
# Factor S_c = L_c @ L_c.T and whiten centered profile coefficients without explicit matrix inversion
L_c = np.linalg.cholesky(S_c)
whitened_coefs = np.linalg.solve(L_c, (coefs_manual - mu_c).T).T
t2_prof_manual = np.sum(whitened_coefs**2, axis=1)

pm_pkg = changepoint.profile_monitor(xg, Y_log, baseline_idx=slice(0, 22), degree=2, alpha=0.005)
assert np.allclose(coefs_manual, pm_pkg.coefs, rtol=1e-12, atol=1e-12)
assert np.allclose(mse_manual, pm_pkg.mse, rtol=1e-12, atol=1e-12)
assert np.allclose(t2_prof_manual, pm_pkg.coef_t2, rtol=1e-11, atol=1e-11)

# 2. Plain-NumPy exact O(N^2) dynamic programming vs. O(N) pruned PELT on a 3-regime signal
rng_cp = np.random.default_rng(408)
y_reg = np.concatenate([rng_cp.normal(12.0, 0.35, 60), rng_cp.normal(14.2, 0.35, 65), rng_cp.normal(11.1, 0.35, 55)])
n_pts, min_sz, sig_known = y_reg.size, 5, 0.35
pen_bic = 2.0 * np.log(float(n_pts))
z_reg = (y_reg - np.mean(y_reg)) / sig_known
s1 = np.r_[0.0, np.cumsum(z_reg)]
s2 = np.r_[0.0, np.cumsum(z_reg**2)]

F_dp = np.full(n_pts + 1, np.inf)
F_dp[0] = -pen_bic
prev_dp = np.zeros(n_pts + 1, dtype=int)
for t in range(min_sz, n_pts + 1):
    taus = np.array([0] + list(range(min_sz, t - min_sz + 1)), dtype=int)
    lens = (t - taus).astype(float)
    sse = (s2[t] - s2[taus]) - ((s1[t] - s1[taus]) ** 2) / lens
    costs = F_dp[taus] + sse + pen_bic
    best = int(np.argmin(costs))
    F_dp[t], prev_dp[t] = float(costs[best]), int(taus[best])

cps_dp = []
cur = int(prev_dp[n_pts])
while cur > 0:
    cps_dp.append(cur)
    cur = int(prev_dp[cur])
cps_dp.reverse()

pelt_pkg = changepoint.pelt(y_reg, penalty="bic", min_size=min_sz, sigma=sig_known)
assert cps_dp == pelt_pkg.changepoints == [60, 125]
assert np.isclose(F_dp[n_pts], pelt_pkg.total_cost, rtol=1e-12)

heading("Plain-NumPy vs. engstat_adv Profile & PELT Verification")
print(pm_pkg.summary())
print("\n" + pelt_pkg.summary())"""
    ),
    md(
        """## Engineering Case Studies and Visualization

### Case Study 4.1 — Rotational Rheometry Quality Control Across 28 Carreau–Yasuda Polymer Batches

Figure 4.1 pairs the $28$ measured viscosity flow curves $\\eta(\\dot\\gamma)$ of `carreau_flow_profiles` (synthetic rotational-rheometry benchmark) with the resulting orthonormal Legendre–QR profile coefficient $T^2$ chart."""
    ),
    code(
        r"""eta_mat = cy["viscosity_pas"].reshape(28, 12)
batches = np.arange(1, 29)

assert int(np.sum(pm_pkg.out_of_control[:22])) == 0
assert int(np.sum(pm_pkg.out_of_control[22:])) == 6

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): 28 Carreau-Yasuda flow curves distinguishing Mw vs MWD shifts
for b in range(22):
    lbl = "In-control (batches 1-22)" if b == 0 else None
    ax1.loglog(gdot, eta_mat[b], "-", color=plotting.COLORS["sky"], lw=1.0, alpha=0.85, label=lbl)
for b in range(22, 25):
    lbl = r"High-$M_w$ shift (23-25)" if b == 22 else None
    ax1.loglog(gdot, eta_mat[b], "o-", color=plotting.COLORS["cobalt"], lw=1.45, ms=3.4, label=lbl)
for b in range(25, 28):
    lbl = "Broad-MWD shift (26-28)" if b == 25 else None
    ax1.loglog(gdot, eta_mat[b], "s-", color=plotting.COLORS["crimson"], lw=1.45, ms=3.4, label=lbl)

plotting.slope_triangle(ax1, 22.0, 42.0, slope=-0.62, width_decades=0.55, label=r"$n - 1 = -0.62$", above=False)
plotting.panel_label(ax1, "(a)", "Carreau-Yasuda Batch Flow Curves")
ax1.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s}^{-1}$)")
ax1.set_ylabel(r"Steady-shear viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1.legend(loc="lower left")

# Panel (b): Orthonormal profile coefficient T^2 chart (log scale for 100-430 excursion clarity)
ax2.axvline(22.5, color=plotting.COLORS["muted"], ls=":", lw=1.1)
ax2.semilogy(batches, pm_pkg.coef_t2, "o-", color=plotting.COLORS["cobalt"], lw=1.4, ms=4.3, label=r"Profile $T^2$ ($p=3$)")
ax2.axhline(pm_pkg.coef_ucl, color=plotting.COLORS["crimson"], ls="--", lw=1.25, label=f"Phase II UCL = {pm_pkg.coef_ucl:.1f}")
ooc_p = pm_pkg.out_of_control_t2
ax2.semilogy(batches[ooc_p], pm_pkg.coef_t2[ooc_p], "s", color=plotting.COLORS["crimson"], ms=5.4, label="Flagged batches (23-28)")
plotting.panel_label(ax2, "(b)", r"Legendre-QR Profile $T^2$ Chart")
ax2.set_xlabel("Polymer dispersion batch number (-)")
ax2.set_ylabel(r"Profile coefficient $T^2$ (-)")
ax2.legend(loc="upper left")

plt.show()

print(f"Max baseline T^2 (batches 1..22): {np.max(pm_pkg.coef_t2[:22]):.2f} < UCL = {pm_pkg.coef_ucl:.2f}")
print(f"High-Mw batches (23..25) T^2   : {np.round(pm_pkg.coef_t2[22:25], 1)}")
print(f"Broad-MWD batches (26..28) T^2 : {np.round(pm_pkg.coef_t2[25:28], 1)}")"""
    ),
    md(
        """**How to Read Figure 4.1:**
- **Panel (a)** plots all $28$ steady-shear viscosity curves $\\eta(\\dot\\gamma)$ of `carreau_flow_profiles` on log-log axes with a reference slope triangle marking the nominal power-law thinning exponent $n - 1 = -0.62$. Notice why single-point viscometry fails: at $\\dot\\gamma = 500$ $\\mathrm{s}^{-1}$, high $M_w$ batches $23\\text{–}25$ (cobalt circles) overlap the pale-sky baseline bundle, whereas at $\\dot\\gamma = 0.05$ $\\mathrm{s}^{-1}$, broad-MWD batches $26\\text{–}28$ (crimson squares) start on the exact same $\\sim 845$ $\\mathrm{Pa\\cdot s}$ Newtonian plateau as normal batches.
- **Panel (b)** plots the 3-term Legendre–QR profile Hotelling $T^2$ across batches $1\\text{–}28$ on a logarithmic vertical scale. All $22$ baseline batches remain well below $\\mathrm{UCL} = 20.51$ (with $\\max T^2 = 5.83$, zero false alarms), while every high $M_w$ batch (reaching $T^2 \\in [119.8, 136.5]$ values) and every broad-MWD batch (reaching $T^2 \\in [314.1, 431.9]$ values) is caught decisively because level, slope, and transition curvature are monitored jointly.

### Case Study 4.2 — Offline PELT vs. Online BOCPD on a Multi-Regime Fixed-Bed Reactor Differential Pressure Log

Next we analyze our $N = 180$ fixed-bed catalytic reactor differential-pressure stream (measuring $\\Delta P$ in $\\mathrm{kPa}$, experiencing bed-compaction and purge regime shifts at timestamps $60$ and $125$ in the log) using both offline exact PELT (`changepoint.pelt` with unknown noise estimated via first-difference MAD) and live streaming BOCPD (`changepoint.bocpd` with hazard $H = 1 / 60$ per sample)."""
    ),
    code(
        r"""pelt_auto = changepoint.pelt(y_reg, penalty="bic", min_size=5)
bocpd_res = changepoint.bocpd(y_reg, hazard=1.0 / 60.0, alert_drop=8)

assert pelt_auto.changepoints == [60, 125]
assert len(bocpd_res.alert_indices) == 2

t_idx = np.arange(n_pts)
piecewise_fit = np.empty_like(y_reg)
for (s_i, e_i), m_i in zip(pelt_auto.segment_bounds, pelt_auto.segment_means):
    piecewise_fit[s_i:e_i] = m_i

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): Offline exact PELT segmentation
ax1.plot(t_idx, y_reg, "-", color=plotting.COLORS["sky"], lw=1.05, label=r"Reactor $\Delta P$ stream")
ax1.plot(t_idx, piecewise_fit, "-", color=plotting.COLORS["cobalt"], lw=1.85, label="PELT segment means")
for k_cp, cp in enumerate(pelt_auto.changepoints):
    lbl = f"Detected CPs ({pelt_auto.changepoints})" if k_cp == 0 else None
    ax1.axvline(cp, color=plotting.COLORS["crimson"], ls="--", lw=1.3, label=lbl)
plotting.panel_label(ax1, "(a)", "Offline Exact PELT Segmentation")
ax1.set_xlabel("Historian timestamp index (-)")
ax1.set_ylabel(r"Bed pressure drop $\Delta P$ (kPa)")
ax1.set_ylim(9.8, 16.9)
ax1.legend(loc="upper right")

# Panel (b): Online Adams-MacKay BOCPD MAP run-length sawtooth
ax2.plot(t_idx, bocpd_res.map_run_length, "-", color=plotting.COLORS["cobalt"], lw=1.55, label=r"MAP run length $r_t^{\mathrm{MAP}}$")
for k_al, al in enumerate(bocpd_res.alert_indices):
    lbl = f"Online alerts ({[int(i) for i in bocpd_res.alert_indices]})" if k_al == 0 else None
    ax2.axvline(al, color=plotting.COLORS["crimson"], ls="--", lw=1.25, label=lbl)
    ax2.plot(al, bocpd_res.map_run_length[al], "o", color=plotting.COLORS["crimson"], ms=5.0)
plotting.panel_label(ax2, "(b)", "Online BOCPD Run-Length Reset")
ax2.set_xlabel("Historian timestamp index (-)")
ax2.set_ylabel("Samples since last regime shift (-)")
ax2.set_ylim(-3.0, 82.0)
ax2.legend(loc="upper left")

plt.show()

print(f"Offline PELT (MAD sigma) detected change-points: {pelt_auto.changepoints} (true = [60, 125])")
print(f"Online BOCPD live alert timestamps             : {[int(i) for i in bocpd_res.alert_indices]}")"""
    ),
    md(
        """**How to Read Figure 4.2:**
- **Panel (a)** overlays offline PELT segmentation (`changepoint.pelt`, cobalt step line and crimson dashed boundaries) onto the $180$ point reactor $\\Delta P$ log (pale-sky trace, synthetic multi-regime benchmark with true shifts at indices $60$ and $125$ in the stream). Even with unknown noise scale estimated automatically via first-difference MAD, PELT recovers the exact change-point indices `[60, 125]` with zero spurious splits.
- **Panel (b)** shows the live online MAP run length $r_t^{\\mathrm{MAP}}$ produced sample-by-sample by `changepoint.bocpd` without looking ahead. Within each steady regime, $r_t^{\\mathrm{MAP}}$ climbs linearly with slope $+1$; immediately upon encountering the step jumps at indices $60$ and $125$, the Student $t$ prior reset hypothesis overtakes the stale regime posterior, snapping $r_t^{\\mathrm{MAP}}$ back to zero and triggering real-time alerts."""
    ),
    md(
        """## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 4.1:</strong> Why does Phase I profile monitoring use the successive-difference covariance $\\mathbf{S}\\mathstrut_{\\mathrm{diff}}$ rather than the ordinary sample covariance across all historical batches?</summary>

Suppose the last $10$ batches of a $30$ batch historical archive suffered an undetected catalyst shift that lifted the intercept coefficient $c_{i1}$ by $+4\\sigma$. The ordinary sample covariance across all $30$ batches absorbs that between-regime step into $\\mathbf{S}$, inflating the estimated variance of $c_1$ roughly fourfold and pushing $T^2$ back below $\\mathrm{UCL}$ (self-masking). Successive differences $\\mathbf{c}\\mathstrut_{i+1} - \\mathbf{c}\\mathstrut_i$ vanish inside both steady regimes except at the single transition pair, preserving an uncontaminated estimate of short-term batch-to-batch variability.
</details>

<details>
<summary><strong>Question 4.2:</strong> When should an engineer deploy PELT versus BOCPD on industrial sensor data?</summary>

Use **PELT** for retrospective historian analysis — cleaning multi-month operating logs into quasi-steady operating campaigns before fitting kinetic or thermodynamic models, where seeing data on *both* sides of a transition pinpoints exact boundary timestamps in $O(N)$ time. Use **BOCPD** for live streaming alarm dashboards where decisions must be taken causally as each sample $y_t$ arrives without waiting for future data.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["04_profiles_and_changepoints"], 1))),
    md(
        """## References

1. **Adams, R. P., & MacKay, D. J. C.** (2007). Bayesian online changepoint detection. *arXiv preprint* arXiv:0710.3742. https://doi.org/10.48550/arXiv.0710.3742
2. **Kang, L., & Albin, S. L.** (2000). On-line monitoring when the process yields a linear profile. *Journal of Quality Technology*, **32**(4), 418–426. https://doi.org/10.1080/00224065.2000.11980027
3. **Killick, R., Fearnhead, P., & Eckley, I. A.** (2012). Optimal detection of changepoints with a linear computational cost. *Journal of the American Statistical Association*, **107**(500), 1590–1598. https://doi.org/10.1080/01621459.2012.737745
4. **Macosko, C. W.** (1994). *Rheology: Principles, Measurements, and Applications*. Wiley-VCH. ISBN 978-0-471-18575-8.
5. **Woodall, W. H., Spitzner, D. J., Montgomery, D. C., & Gupta, S.** (2004). Using control charts to monitor process and product quality profiles. *Journal of Quality Technology*, **36**(3), 309–320. https://doi.org/10.1080/00224065.2004.11980276"""
    ),
]


# ---------------------------------------------------------------------------
# Chapter 05 · Interval Censoring, Turnbull Survival, and Competing Risks
# ---------------------------------------------------------------------------
_CH05 = [
    md(
        colab_badge("notebooks/05_interval_censoring_competing_risks.ipynb")
        + "\n\n"
        """# 05 · Interval Censoring, Turnbull Survival, and Competing Risks

**Prerequisites:** [Volume I Ch. 02 (Weibull & Lognormal Distributions)](https://ktwyw.github.io/engstat/notebooks/distributions), [Volume I Ch. 13 (Right-Censored Reliability & Kaplan–Meier)](https://ktwyw.github.io/engstat/notebooks/reliability), maximum-likelihood optimization | **Estimated Study Time:** 60 min

Two everyday field-reliability realities break elementary exact-failure-time and single-cause Kaplan–Meier formulas:

1. **Scheduled turnaround inspections (interval censoring):** Shell-and-tube heat-exchanger bundles and sour-gas fluoroelastomer flange seals cannot be monitored continuously inside a pressurized process loop. Ultrasonic or eddy-current inspection happens only during scheduled plant turnarounds every $\\Delta t = 300\\text{–}600$ hours. When a tube passes inspection at $t_{k-1} = 600$ h and fails eddy-current wall-thickness criteria at $t_k = 1200$ h, all we know is $T_i \\in (600, 1200]$ h. Treating discovery time $1200$ h as an exact failure time systematically overstates safe $B_{10}$ operating life, whereas plugging in the midpoint $900$ h fabricates artificial precision and biases the Weibull shape parameter $\\hat\\beta$.
2. **Multiple failure mechanisms (competing risks):** Steam-reformer catalyst tubes are retired either when thermal catalyst sintering drops conversion below target (Cause 1) or when outlet-pigtail weld creep initiates a crack (Cause 2). Computing a standard single-mode Kaplan–Meier curve for weld creep by treating sintered tubes as ordinary right-censored survivors assumes a tube removed for sintering at $8000$ h remains just as likely to suffer weld creep later in that campaign — inflating apparent failure probabilities until cause-specific curves sum to well above $100$ percent total failure incidence.

### Learning Objectives

- **Conceptual:** Formulate the general censoring bracket $[L_i, R_i]$ unifying exact, left-, right-, and interval-censored observations, and explain why competing failure modes require Aalen–Johansen Cumulative Incidence Functions rather than $1 - \\hat S_{\\mathrm{KM}, k}(t)$.
- **Algorithmic:** Maximize the interval-censored Weibull log-likelihood in plain NumPy/SciPy without tail cancellation, trace Turnbull's self-consistent EM survival estimator, and implement Aalen–Johansen competing-risk incidence updates.
- **Verification:** Cross-check plain-NumPy solvers against `censored.fit_interval`, `censored.turnbull`, and `censored.competing_risks`, verifying exact probability conservation $\\hat S(t) + \\sum_k \\mathrm{CIF}\\mathstrut_k(t) = 1$."""
    ),
    setup_cell(
        [
            "from scipy import optimize",
            "from engstat_adv import censored",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### 1. Unified Censoring Bracket Likelihood $[L_i, R_i]$

Every inspected component $i = 1, \\dots, n$ can be recorded by two timestamps: the last age $L_i \\ge 0$ at which it was verified intact and the earliest age $R_i \\ge L_i$ at which failure was discovered. This single $[L_i, R_i]$ bracket unifies four seemingly different observation types under one probability law.

In the log-likelihood sum below, exact failures where $L_i = R_i = t_i$ contribute probability density $\\ln f(L_i)$, unfailed right-censored survivors where $R_i = \\infty$ contribute survival probability $\\ln S(L_i)$, left-censored failures already broken at first check where $L_i = 0$ contribute cumulative probability $\\ln F(R_i)$, and turnaround interval-censored failures where $0 < L_i < R_i < \\infty$ contribute the probability $\\ln[F(R_i) - F(L_i)]$ of failing inside the window:

$$
\\ell(\\boldsymbol{\\theta}) = \\sum_{L_i = R_i} \\ln f(L_i; \\boldsymbol{\\theta})
{}+ \\sum_{R_i = \\infty} \\ln S(L_i; \\boldsymbol{\\theta})
{}+ \\sum_{L_i = 0} \\ln F(R_i; \\boldsymbol{\\theta})
{}+ \\sum_{0 < L_i < R_i < \\infty} \\ln\\bigl[F(R_i; \\boldsymbol{\\theta}) - F(L_i; \\boldsymbol{\\theta})\\bigr].
$$

For a two-parameter Weibull lifetime distribution with shape $\\beta > 0$ and characteristic life $\\eta > 0$, $S(t) = \\exp[-(t / \\eta)^{\\beta}]$, and the quantile $B_p$ at percentage $p$ (such as $B_{10}$ at $p = 10$ %) satisfies $B_p = \\eta[-\\ln(1 - p/100)]^{1/\\beta}$.

### 2. Turnbull's Self-Consistent Nonparametric EM Estimator

To check parametric Weibull or lognormal fits without assuming any functional family, Turnbull (1976) partitions the timeline into $M$ elementary **equivalence intervals** $[q_j, p_j]$ — minimal sub-intervals between observed left and right endpoints across which the data cannot resolve finer timing.

Assigning probability mass $s_j \\ge 0$ to interval $j$ with $\\sum_{j=1}^{M} s_j = 1$ and setting containment indicator $A_{ij} = 1$ whenever $[q_j, p_j]$ lies inside unit $i$'s observed bracket (and $0$ otherwise), Expectation–Maximization updates each mass iteratively by averaging every unit's conditional failure share across all $n$ components:

$$
s_j^{(r+1)} = \\frac{1}{n} \\sum_{i=1}^{n} \\frac{A_{ij}\\,s_j^{(r)}}{\\sum_{\\ell=1}^{M} A_{i\\ell}\\,s_{\\ell}^{(r)}},
\\qquad
\\hat S_{\\mathrm{TB}}(t) = 1 - \\sum_{p_j \\le t} \\hat s_j.
$$

### 3. Competing Risks and Aalen–Johansen Cumulative Incidence Functions

Suppose $n$ components operate under $K$ mutually exclusive failure mechanisms $k \\in \\{1, \\dots, K\\}$, with $c_i = 0$ denoting right-censored survival (Prentice et al. 1978). At ordered event time $t_j$ where $n_j$ units remain active just before $t_j$, let $d_{jk}$ units fail from cause $k$ and $d_j = \\sum_{k=1}^{K} d_{jk}$ fail from all causes combined, so overall event-free survival follows the standard Kaplan–Meier step $\\hat S(t_j) = \\hat S(t_{j-1})(1 - d_j / n_j)$.

For a component to fail specifically from cause $k$ at time $t_j$, two things must happen in sequence: first, it must survive *all* competing causes up to $t_{j-1}$ with probability $\\hat S(t_{j-1})$, and second, it must fail from cause $k$ at $t_j$ with conditional hazard $d_{jk} / n_j$. Summing those products yields the Aalen–Johansen (1978) **Cumulative Incidence Function**, which partitions total unreliability exactly:

$$
\\mathrm{CIF}\\mathstrut_k(t) = \\sum_{t_j \\le t} \\hat S(t_{j-1})\\,\\frac{d_{jk}}{n_j},
\\qquad
\\hat S(t) + \\sum_{k=1}^{K} \\mathrm{CIF}\\mathstrut_k(t) = 1.
$$

By contrast, naive single-cause Kaplan–Meier replaces $\\hat S(t_{j-1})$ with the larger single-cause survival $\\hat S_{\\mathrm{KM}, k}(t_{j-1}) \\ge \\hat S(t_{j-1})$, biasing $1 - \\hat S_{\\mathrm{KM}, k}(t)$ strictly upward whenever at least one earlier competing event has occurred.

| Symbol | Meaning | Units |
|---|---|---|
| $[L_i, R_i]$ | Inspection survival lower bound and failure discovery upper bound for unit $i$ | hours |
| $\\beta, \\eta, B_{10}$ | Weibull shape, characteristic life (the $63.2$ % quantile), and $10$ % failure life | dimless; hours |
| $A_{ij}, s_j$ | Turnbull containment indicator and nonparametric probability mass on $[q_j, p_j]$ | dimensionless |
| $n_j, d_{jk}$ | Active units at risk just before $t_j$ and observed failures from cause $k$ at $t_j$ | components |
| $\\hat S(t), \\mathrm{CIF}\\mathstrut_k(t)$ | Overall event-free survival and Aalen–Johansen cumulative incidence of cause $k$ | probability |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

We write two transparent from-scratch calculations in NumPy/SciPy: (1) an interval-censored Weibull negative log-likelihood minimized on periodic seal-inspection data, and (2) the Aalen–Johansen competing-risk incidence loop across dual failure causes, verifying both against `engstat_adv.censored`.

> **Common Pitfalls and Watch-Outs:**
> - **Right-endpoint discovery bias:** Logging the turnaround timestamp $R_i$ when a cracked heat-exchanger tube is *discovered* as an exact failure time shifts the entire empirical survival curve rightward by up to $\\Delta t$, dangerously inflating estimated $B_{10}$ replacement intervals.
> - **Catastrophic cancellation in $S(L_i) - S(R_i)$:** Evaluating `np.exp(-(L/eta)**beta) - np.exp(-(R/eta)**beta)` directly in float64 underflows to `0.0` during optimizer line searches if trial parameters place $(L_i, R_i)$ in an extreme tail, generating `-inf` log-likelihoods. Factor out `-(L/eta)**beta + np.log(-np.expm1(-delta))` in log-space.
> - **Censoring competing failure modes in Kaplan–Meier:** Never pass failures from Cause 2 as `censored` (`event = 0`) into a single-cause Kaplan–Meier routine when predicting field warranty replacements for Cause 1; always report $\\mathrm{CIF}\\mathstrut_1(t)$."""
    ),
    code(
        r"""rng = np.random.default_rng(509)
# 140 fluoroelastomer seals (true Weibull beta = 2.60, eta = 1200 h) inspected every 300 h up to 1800 h
beta_true, eta_true = 2.60, 1200.0
t_true = eta_true * rng.weibull(beta_true, size=140)
grid_insp = np.arange(0.0, 1801.0, 300.0)
idx_hi = np.searchsorted(grid_insp, t_true, side="left")
lo_seal = np.where(idx_hi >= grid_insp.size, grid_insp[-1], grid_insp[np.maximum(idx_hi - 1, 0)])
hi_seal = np.where(idx_hi >= grid_insp.size, np.inf, grid_insp[np.minimum(idx_hi, grid_insp.size - 1)])


# 1. Plain-NumPy/SciPy log-space interval-censored Weibull MLE
def weibull_interval_nll(th: np.ndarray) -> float:
    eta_val, beta_val = np.exp(th[0]), np.exp(th[1])
    m_r = np.isposinf(hi_seal)
    m_l = (lo_seal == 0.0) & ~m_r
    m_i = ~(m_r | m_l)
    ll = -np.sum((lo_seal[m_r] / eta_val) ** beta_val)
    if np.any(m_l):
        ll += np.sum(np.log(-np.expm1(-((hi_seal[m_l] / eta_val) ** beta_val))))
    if np.any(m_i):
        u_lo = (lo_seal[m_i] / eta_val) ** beta_val
        u_hi = (hi_seal[m_i] / eta_val) ** beta_val
        ll += np.sum(-u_lo + np.log(-np.expm1(-(u_hi - u_lo))))
    return -float(ll)


opt_wb = optimize.minimize(weibull_interval_nll, np.array([np.log(1000.0), np.log(2.0)]), method="BFGS")
eta_manual, beta_manual = float(np.exp(opt_wb.x[0])), float(np.exp(opt_wb.x[1]))

fit_pkg = censored.fit_interval(lo_seal, hi_seal, dist="weibull")
tb_pkg = censored.turnbull(lo_seal, hi_seal)

assert np.isclose(beta_manual, fit_pkg.params["beta"], rtol=1e-5)
assert np.isclose(eta_manual, fit_pkg.params["eta"], rtol=1e-5)
assert tb_pkg.converged

# 2. Plain-NumPy Aalen-Johansen Competing Risks across 90 reformer catalyst tubes
t_cause1 = rng.weibull(2.2, size=90) * 14000.0  # thermal sintering
t_cause2 = rng.weibull(3.1, size=90) * 15500.0  # weld-neck creep
t_cens = np.full(90, 14500.0)
t_obs = np.minimum(np.minimum(t_cause1, t_cause2), t_cens)
cause_obs = np.where(t_obs == t_cens, 0, np.where(t_cause1 <= t_cause2, 1, 2))

ev_times = np.r_[0.0, np.unique(t_obs)]
s_all = np.ones(ev_times.size)
cif1_manual = np.zeros(ev_times.size)
cif2_manual = np.zeros(ev_times.size)
for j in range(1, ev_times.size):
    n_rk = float(np.sum(t_obs >= ev_times[j]))
    d1 = float(np.sum((t_obs == ev_times[j]) & (cause_obs == 1)))
    d2 = float(np.sum((t_obs == ev_times[j]) & (cause_obs == 2)))
    cif1_manual[j] = cif1_manual[j - 1] + s_all[j - 1] * (d1 / n_rk)
    cif2_manual[j] = cif2_manual[j - 1] + s_all[j - 1] * (d2 / n_rk)
    s_all[j] = s_all[j - 1] * (1.0 - (d1 + d2) / n_rk)

cr_pkg = censored.competing_risks(t_obs, cause_obs)
assert np.allclose(cif1_manual, cr_pkg.cif[1], rtol=1e-12, atol=1e-12)
assert np.allclose(cif2_manual, cr_pkg.cif[2], rtol=1e-12, atol=1e-12)
assert np.allclose(cr_pkg.overall_survival + cr_pkg.cif[1] + cr_pkg.cif[2], 1.0, atol=1e-12)

heading("Plain-NumPy vs. engstat_adv Interval Censoring & Competing Risks")
print(fit_pkg.summary())
print("\n" + cr_pkg.summary())"""
    ),
    md(
        """## Engineering Case Studies and Visualization

### Case Study 5.1 — Turnaround Seal Inspections: Turnbull EM vs. Parametric Interval MLE and Substitution Bias

Figure 5.1 compares Turnbull's nonparametric survival staircase and the exact interval-censored Weibull MLE against biased right-endpoint discovery substitution on our $140$ sour-gas seals, then sweeps turnaround spacing $\\Delta t \\in \\{100, 200, 300, 450, 600\\}$ h in Panel (b) to quantify how severely ad-hoc substitution distorts $B_{10}$ seal replacement life."""
    ),
    code(
        r"""# Biased right-endpoint substitution (treating discovery time hi_seal as exact failure time)
lo_right_sub = np.where(np.isfinite(hi_seal), hi_seal, lo_seal)
fit_right_sub = censored.fit_interval(lo_right_sub, hi_seal, dist="weibull")

t_plot = np.linspace(0.0, 1950.0, 250)
s_true_curve = np.exp(-((t_plot / eta_true) ** beta_true))
b10_true = float(eta_true * (-np.log(0.90)) ** (1.0 / beta_true))

# Sweep turnaround inspection spacing dt to measure B10 bias across 140 seals
dt_list = np.array([100.0, 200.0, 300.0, 450.0, 600.0])
b10_int_mle = np.empty_like(dt_list)
b10_mid_sub = np.empty_like(dt_list)
b10_end_sub = np.empty_like(dt_list)

for k_dt, dt_val in enumerate(dt_list):
    g_k = np.arange(0.0, 1801.0, dt_val)
    ih = np.searchsorted(g_k, t_true, side="left")
    lo_k = np.where(ih >= g_k.size, g_k[-1], g_k[np.maximum(ih - 1, 0)])
    hi_k = np.where(ih >= g_k.size, np.inf, g_k[np.minimum(ih, g_k.size - 1)])
    b10_int_mle[k_dt] = censored.fit_interval(lo_k, hi_k, dist="weibull").b_life(10.0)

    mid_pts = np.where(np.isfinite(hi_k), 0.5 * (lo_k + hi_k), lo_k)
    hi_mid = np.where(np.isfinite(hi_k), mid_pts, np.inf)
    b10_mid_sub[k_dt] = censored.fit_interval(mid_pts, hi_mid, dist="weibull").b_life(10.0)

    end_pts = np.where(np.isfinite(hi_k), hi_k, lo_k)
    b10_end_sub[k_dt] = censored.fit_interval(end_pts, hi_k, dist="weibull").b_life(10.0)

assert b10_end_sub[-1] > b10_int_mle[-1] + 150.0

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): Turnbull EM staircase vs Interval Weibull MLE vs Right-Endpoint Substitution
ax1.plot(t_plot, s_true_curve, ":", color=plotting.COLORS["ink"], lw=1.35, label="True Weibull survival")
ax1.step(tb_pkg.time, tb_pkg.survival, where="post", color=plotting.COLORS["cerulean"], lw=1.6, label="Turnbull EM nonparametric")
ax1.plot(t_plot, fit_pkg.survival(t_plot), "-", color=plotting.COLORS["cobalt"], lw=1.75, label="Interval Weibull MLE")
ax1.plot(
    t_plot,
    fit_right_sub.survival(t_plot),
    "--",
    color=plotting.COLORS["crimson"],
    lw=1.45,
    label="Right-endpoint substitution",
)
plotting.panel_label(ax1, "(a)", "Turnbull EM & Interval Weibull Fit")
ax1.set_xlabel("Operating time t (h)")
ax1.set_ylabel("Seal survival probability S(t) (-)")
ax1.legend(loc="lower left")

# Panel (b): B10 life bias across turnaround inspection spacings
ax2.axhline(b10_true, color=plotting.COLORS["ink"], ls=":", lw=1.2, label=f"True B10 = {b10_true:.0f} h")
ax2.plot(dt_list, b10_int_mle, "o-", color=plotting.COLORS["cobalt"], lw=1.65, label="Exact interval MLE")
ax2.plot(dt_list, b10_mid_sub, "s--", color=plotting.COLORS["coral"], lw=1.4, label="Midpoint substitution")
ax2.plot(dt_list, b10_end_sub, "^--", color=plotting.COLORS["crimson"], lw=1.5, label="Right-endpoint discovery")
plotting.panel_label(ax2, "(b)", "Turnaround Grid Bias on B10 Life")
ax2.set_xlabel(r"Inspection interval $\Delta t$ (h)")
ax2.set_ylabel("Estimated B10 seal life (h)")
ax2.legend(loc="upper left")

plt.show()

print(f"True B10 = {b10_true:.1f} h | At dt = 300 h: Interval MLE B10 = {fit_pkg.b_life(10):.1f} h (95% CI {fit_pkg.b_life_ci(10)[0]:.1f}..{fit_pkg.b_life_ci(10)[1]:.1f} h), Right-endpoint B10 = {fit_right_sub.b_life(10):.1f} h")"""
    ),
    md(
        """**How to Read Figure 5.1:**
- **Panel (a)** compares Turnbull's self-consistent nonparametric survival step curve (cerulean steps) and the parametric interval-censored Weibull MLE (solid cobalt curve) against the true generating Weibull survival function (dotted black, synthetic turnaround-inspection benchmark at $\\beta = 2.60, \\eta = 1200$ h, $\\Delta t = 300$ h). Both interval-aware estimators hug the true reliability curve closely, whereas naive right-endpoint discovery substitution (dashed crimson) shifts survival horizontally rightward by roughly half an inspection interval.
- **Panel (b)** tracks estimated $B_{10}$ seal life across turnaround spacings $\\Delta t$ from $100$ h to $600$ h. Exact interval MLE (cobalt circles) stays anchored near the true $B_{10} = 505$ h even on coarse $600$ h turnaround grids, while right-endpoint discovery substitution (crimson triangles) climbs steadily upward past $780$ h — non-conservatively overpredicting safe seal life by more than $50$ percent.

### Case Study 5.2 — Dual-Mode Reformer Tube Competing Risks: Aalen–Johansen CIF vs. Naive $1 - \\mathrm{KM}$

Figure 5.2 contrasts Aalen–Johansen Cumulative Incidence Functions against upward-biased single-cause $1 - \\hat S_{\\mathrm{KM}, k}(t)$ curves on our $90$ reformer catalyst tubes failing from thermal sintering (Cause 1) or weld-neck creep (Cause 2)."""
    ),
    code(
        r"""t_cr = cr_pkg.times / 1000.0  # thousands of operating hours (kh)
sum_cif = cr_pkg.cif[1] + cr_pkg.cif[2]
sum_naive_km = cr_pkg.naive_km_incidence[1] + cr_pkg.naive_km_incidence[2]
total_unrel = 1.0 - cr_pkg.overall_survival

assert float(sum_naive_km[-1]) > float(total_unrel[-1]) + 0.15

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): Cause-by-cause CIF vs biased naive 1 - KM
ax1.step(t_cr, cr_pkg.cif[1], where="post", color=plotting.COLORS["cobalt"], lw=1.7, label="Cause 1 CIF (sintering)")
ax1.step(
    t_cr,
    cr_pkg.naive_km_incidence[1],
    where="post",
    color=plotting.COLORS["cobalt"],
    ls="--",
    lw=1.25,
    label="Cause 1 naive 1 - KM",
)
ax1.step(t_cr, cr_pkg.cif[2], where="post", color=plotting.COLORS["crimson"], lw=1.7, label="Cause 2 CIF (weld creep)")
ax1.step(
    t_cr,
    cr_pkg.naive_km_incidence[2],
    where="post",
    color=plotting.COLORS["crimson"],
    ls="--",
    lw=1.25,
    label="Cause 2 naive 1 - KM",
)
plotting.panel_label(ax1, "(a)", "Aalen-Johansen CIF vs. Naive 1-KM")
ax1.set_xlabel("Operating time (1000 h)")
ax1.set_ylabel("Cumulative failure incidence (-)")
ax1.legend(loc="upper left")

# Panel (b): Stacked probability conservation vs impossible >100 % naive sum
ax2.fill_between(
    t_cr,
    0.0,
    cr_pkg.cif[1],
    step="post",
    color=plotting.COLORS["sky"],
    alpha=0.85,
    label="CIF 1 (sintering)",
)
ax2.fill_between(
    t_cr,
    cr_pkg.cif[1],
    sum_cif,
    step="post",
    color=plotting.COLORS["salmon"],
    alpha=0.85,
    label="CIF 2 (weld creep)",
)
ax2.step(t_cr, total_unrel, where="post", color=plotting.COLORS["cobalt"], lw=1.7, label=r"True $1 - \hat S(t) = \sum \mathrm{CIF}_k$")
ax2.step(t_cr, sum_naive_km, where="post", color=plotting.COLORS["crimson"], ls="--", lw=1.6, label=r"Biased $\sum (1 - \hat S_{\mathrm{KM}, k})$")
ax2.axhline(1.0, color=plotting.COLORS["ink"], ls=":", lw=1.0)
plotting.panel_label(ax2, "(b)", "Probability Conservation Audit")
ax2.set_xlabel("Operating time (1000 h)")
ax2.set_ylabel("Total failure probability (-)")
ax2.legend(loc="upper left")

plt.show()

print(f"At campaign end (14.5 kh): CIF_1 = {cr_pkg.cif[1][-1]:.3f}, CIF_2 = {cr_pkg.cif[2][-1]:.3f}, S_overall = {cr_pkg.overall_survival[-1]:.3f} (sum = {sum_cif[-1] + cr_pkg.overall_survival[-1]:.6f})")
print(f"Sum of naive 1 - KM curves at 14.5 kh: {sum_naive_km[-1]:.3f} vs true total failure fraction {total_unrel[-1]:.3f}")"""
    ),
    md(
        """**How to Read Figure 5.2:**
- **Panel (a)** contrasts the Aalen–Johansen Cumulative Incidence Functions (solid step curves) against single-cause $1 - \\hat S_{\\mathrm{KM}, k}(t)$ estimates (dashed step curves) for thermal sintering (cobalt) and weld-neck creep (crimson). Once early sintering retirements remove tubes from the active risk set, naive $1 - \\mathrm{KM}$ progressively overstates late-campaign weld-creep and sintering incidence.
- **Panel (b)** stacks $\\mathrm{CIF}\\mathstrut_1(t)$ (sky band) and $\\mathrm{CIF}\\mathstrut_2(t)$ (salmon band), confirming that their sum matches true overall unreliability $1 - \\hat S(t)$ identically at every event timestamp. By contrast, summing the two naive $1 - \\hat S_{\\mathrm{KM}, k}(t)$ curves (dashed crimson) overshoots $1 - \\hat S(t)$ markedly and even exceeds the physical probability ceiling of $1.0$ late in the campaign."""
    ),
    md(
        """## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 5.1:</strong> Under what special dataset structure does Turnbull's self-consistent EM estimator reduce identically to the classical Kaplan–Meier product-limit curve?</summary>

Whenever every observation in the dataset is either an exact failure with $L_i = R_i = t_i$ or a right-censored survivor on $[c_i, \\infty)$, with zero finite interval brackets $(L_i, R_i]$ and zero left-censored observations, Turnbull's equivalence intervals collapse to the exact observed failure timestamps $\\{[t_j, t_j]\\}$ plus a trailing tail interval above the largest censored time, and the self-consistent EM fixed point matches the Kaplan–Meier estimator to machine precision.
</details>

<details>
<summary><strong>Question 5.2:</strong> Is single-cause Kaplan–Meier completely useless when competing failure modes exist, or does it answer a different counterfactual engineering question?</summary>

Under the strong assumption that the competing failure mechanisms act *statistically independently* within each component, $1 - \\hat S_{\\mathrm{KM}, 2}(t)$ estimates the counterfactual *net* probability of weld-creep failure in a hypothetical redesigned reactor where catalyst sintering (Cause 1) has been completely engineered out of existence. By contrast, $\\mathrm{CIF}\\mathstrut_2(t)$ answers the *crude* real-world fleet question: what fraction of tubes installed in the current plant will actually fail from weld creep by time $t$ while sintering is also active?
</details>"""
    ),
    md(
        "## Exercises\n\n"
        + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["05_interval_censoring_competing_risks"], 1))
    ),
    md(
        """## References

1. **Aalen, O. O., & Johansen, S.** (1978). An empirical transition matrix for non-homogeneous Markov chains based on censored observations. *Scandinavian Journal of Statistics*, **5**(3), 141–150. https://www.jstor.org/stable/4615704
2. **Meeker, W. Q., Escobar, L. A., & Pascual, F. G.** (2022). *Statistical Methods for Reliability Data* (2nd ed., Chs. 3 & 16). Wiley. ISBN 978-1-118-11545-9.
3. **Prentice, R. L., Kalbfleisch, J. D., Peterson, A. V., Jr., Flournoy, N., Farewell, V. T., & Breslow, N. E.** (1978). The analysis of failure times in the presence of competing risks. *Biometrics*, **34**(4), 541–554. https://doi.org/10.2307/2530374
4. **Turnbull, B. W.** (1976). The empirical distribution function with arbitrarily grouped, censored and truncated data. *Journal of the Royal Statistical Society: Series B (Methodological)*, **38**(3), 290–295. https://doi.org/10.1111/j.2517-6161.1976.tb01597.x"""
    ),
]


# ---------------------------------------------------------------------------
# Chapter 06 · Accelerated Life Testing: Arrhenius Thermal & Inverse-Power-Law Models
# ---------------------------------------------------------------------------
_CH06 = [
    md(
        colab_badge("notebooks/06_accelerated_life_testing.ipynb")
        + "\n\n"
        """# 06 · Accelerated Life Testing: Arrhenius Thermal & Inverse-Power-Law Models

**Prerequisites:** [Volume I Ch. 08 (Arrhenius & Nonlinear Fitting)](https://ktwyw.github.io/engstat/notebooks/calibration-and-nonlinear), [Volume I Ch. 13 (Right-Censored Weibull Reliability)](https://ktwyw.github.io/engstat/notebooks/reliability), `Chapter 05`, delta-method error propagation | **Estimated Study Time:** 75 min

Nelson and Hahn's archival Class-B electrical motor-insulation experiment (`nelson_insulation`, published archival dataset, $N = 40$ motorettes aged across $150, 170, 190,$ and $220$ $^\\circ\\mathrm{C}$ ovens) captures the fundamental challenge of long-life materials qualification. At $150$ $^\\circ\\mathrm{C}$, *all ten* motorettes ran for $8064$ hours — nearly eleven months of continuous oven time — with **zero failures**, yet the insulation must be rated for multi-year endurance at its $130$ $^\\circ\\mathrm{C}$ Class-B operating temperature.

Elementary regression tactics fail immediately on this dataset:
1. **Testing at $130$ $^\\circ\\mathrm{C}$ directly** would require five to ten years before even $10$ percent of specimens fail.
2. **Fitting ordinary least squares (OLS) to uncensored failures only** throws away all ten zero-failure $150$ $^\\circ\\mathrm{C}$ survivors plus thirteen right-censored survivors at $170\\text{–}220$ $^\\circ\\mathrm{C}$, severely biasing the extrapolated $130$ $^\\circ\\mathrm{C}$ lifetime downward.
3. **Cranking stress arbitrarily high** risks crossing a polymer glass transition or thermal decomposition threshold that triggers a brand-new failure physics with a different Weibull shape $\\beta$, invalidating any extrapolation back to service conditions.

### Learning Objectives

- **Conceptual:** Formulate thermal Arrhenius and voltage/load Inverse Power Law (IPL) Accelerated Failure Time (AFT) models (noting Eyring's transition-state generalization), and explain why constant shape $\\beta$ (or constant log-scale $\\sigma$ parameter) across stress levels is a physical prerequisite for valid extrapolation.
- **Algorithmic:** Maximize the centered right-censored Arrhenius lognormal AFT log-likelihood in plain NumPy/SciPy to extract thermal activation energy $E_a$ and positive delta-method $B_{10}$ confidence intervals at nominal use stress.
- **Verification:** Cross-check plain-NumPy estimates against `alt.fit_arrhenius` on `nelson_insulation`, verify voltage endurance via `alt.fit_ipl`, and audit mechanism-shift invalidation via `alt.test_common_shape`."""
    ),
    setup_cell(
        [
            "from scipy import optimize, special",
            "from engstat_adv import alt, censored, datasets",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### 1. Accelerated Failure Time (AFT) Physics: Arrhenius Thermal and Inverse-Power-Law Models

Suppose failure occurs when an underlying chemical oxidation or dielectric wear reaction reaches a critical damage state. Under the **Arrhenius rate law**, reaction speed scales exponentially with reciprocal absolute Kelvin temperature $T_K = T_C + 273.15$ as $r(T_K) \\propto \\exp[-E_a / (k_B T_K)]$, where $E_a$ is activation energy and $k_B = 8.617333 \\times 10^{-5}$ $\\mathrm{eV/K}$ is Boltzmann's constant (equivalently $R_{\\mathrm{gas}} = 8.31446$ $\\mathrm{J/(mol\\cdot K)}$ per mole).

Because time to reach critical damage is inversely proportional to reaction speed, log-lifetime obeys a linear location-scale AFT model in scaled reciprocal temperature $x = 1000 / T_K$:

$$
\\ln T = \\mu(S) + \\sigma W, \\qquad
\\mu_{\\mathrm{Arr}}(T_K) = \\gamma_0 + \\gamma_1\\left(\\frac{1000}{T_K}\\right), \\qquad
E_a = 1000\\,k_B\\,\\gamma_1.
$$

Here $W$ follows either the standard normal distribution $W \\sim \\mathcal{N}(0, 1)$ (**lognormal AFT**) or the standard smallest-extreme-value distribution $f_W(w) = \\exp(w - e^w)$ (**Weibull AFT**, where Weibull shape is $\\beta = 1 / \\sigma$ and characteristic life is $\\eta(S) = \\exp[\\mu(S)]$ in physical time). More general **Eyring** models add ${-\\ln T_K}$ prefactors and secondary stress interactions (such as humidity or mechanical stress), while non-thermal electrical dielectric breakdown, capacitor voltage endurance, and mechanical fatigue obey the **Inverse Power Law (IPL)** in positive stress $S > 0$:

$$
\\mu_{\\mathrm{IPL}}(S) = \\gamma_0 - n\\,\\ln S, \\qquad
\\mathrm{AF}(S_1, S_{\\mathrm{use}}) = \\exp\\bigl[\\mu(S_{\\mathrm{use}}) - \\mu(S_1)\\bigr].
$$

Notice that $\\sigma$ (and therefore Weibull $\\beta = 1/\\sigma$ shape) does **not** depend on stress $S$: true physical acceleration stretches or compresses the time axis by $\\mathrm{AF}$ without altering the shape of the failure distribution.

### 2. Right-Censored AFT Log-Likelihood and Positive Delta-Method $B_p$ Intervals

Given $N$ specimens with observed hours $t_i > 0$, log-times $y_i = \\ln t_i$, stress covariates $\\mathbf{x}\\mathstrut_i$, and failure indicators $d_i \\in \\{0, 1\\}$ (with $d_i = 1$ failed and $d_i = 0$ right-censored), defining standardized residuals $w_i = (y_i - \\mu_i) / \\sigma$ yields the exact right-censored log-likelihood across all failed *and* zero-failure stress cells:

$$
\\ell(\\boldsymbol{\\gamma}, \\ln\\sigma) = \\sum_{d_i = 1}\\Bigl[-\\ln\\sigma + \\ln f_W(w_i) - y_i\\Bigr]
{}+ \\sum_{d_i = 0} \\ln S_W(w_i).
$$

At design use condition $S_{\\mathrm{use}}$, the log quantile life at percentage $p$ is $\\ln \\hat B_p(S_{\\mathrm{use}}) = \\hat\\mu(S_{\\mathrm{use}}) + \\hat\\sigma w_{p/100}$ (where $w_q = \\Phi^{-1}(q)$ for lognormal or $\\ln[-\\ln(1 - q)]$ for Weibull). Propagating the $3 \\times 3$ observed Fisher covariance matrix $\\widehat{\\boldsymbol{\\Sigma}}$ of $(\\hat\\gamma_0, \\hat\\gamma_1, \\ln\\hat\\sigma)$ via $\\nabla(\\ln B_p) = [1, x_{\\mathrm{use}}, \\hat\\sigma w_q]^{\\mathsf{T}}$ constructs symmetric normal bounds on $\\ln B_p$ that exponentiate to strictly positive confidence limits on $B_p$.

### 3. Likelihood-Ratio Test for Common Shape Across Stress Levels

Before trusting any low-stress extrapolation, we test whether all stress levels having $\\ge 2$ failures share a common shape parameter. Comparing the sum of unconstrained within-stress log-likelihoods $\\sum_{k=1}^{K} \\ell_k(\\hat\\mu_k, \\hat\\sigma_k)$ against a pooled common-scale one-way AFT model $\\ell_{\\mathrm{pool}}(\\hat\\mu_1, \\dots, \\hat\\mu_K, \\hat\\sigma_{\\mathrm{pool}})$ gives Wilks' likelihood-ratio statistic $G^2 = 2(\\sum_k \\ell_k - \\ell_{\\mathrm{pool}}) \\sim \\chi^2_{K - 1}$ under mechanism invariance.

| Symbol | Meaning | Units |
|---|---|---|
| $T_K, x = 1000 / T_K$ | Absolute test/use temperature and scaled reciprocal Kelvin covariate | $\\mathrm{K}$; $1000/\\mathrm{K}$ |
| $\\gamma_0, \\gamma_1, E_a$ | Arrhenius AFT intercept, reciprocal-temperature slope, and activation energy | $\\ln\\mathrm{h}$; $\\mathrm{K}/1000$; $\\mathrm{eV}$ |
| $n, S$ | Inverse Power Law stress exponent and positive voltage/mechanical stress | dimless; $\\mathrm{V}$ or $\\mathrm{MPa}$ |
| $\\sigma, \\beta = 1/\\sigma$ | Log-lifetime scale parameter and corresponding Weibull shape | dimensionless |
| $\\mathrm{AF}, B_{10}(S_{\\mathrm{use}})$ | Acceleration factor from max test stress to use stress, and $10$ % failure life | dimless; hours |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

To keep numerical optimization well-conditioned when $1000 / T_K$ clusters inside a narrow interval $[2.03, 2.36]$ $\\mathrm{K}^{-1}$, `engstat_adv.alt` centers and standardizes $z_i = (x_i - \\bar x) / s_x$ during likelihood maximization so intercept and slope curvatures decouple, then maps $(\\hat a_0, \\hat a_1)$ back to $(\\hat\\gamma_0, \\hat\\gamma_1)$. Below we write that exact centered Arrhenius lognormal AFT log-likelihood in plain NumPy/SciPy on `nelson_insulation` and verify machine-precision agreement with `alt.fit_arrhenius`.

> **Common Pitfalls and Watch-Outs:**
> - **Plugging Celsius into Arrhenius formulas:** Using $1 / T_C$ instead of $1 / (T_C + 273.15)$ violates Boltzmann statistical mechanics and blows up whenever service temperatures approach $0$ $^\\circ\\mathrm{C}$.
> - **Dropping zero-failure low-stress cells:** Even though $150$ $^\\circ\\mathrm{C}$ produced $0 / 10$ failures in `nelson_insulation`, those ten $\\ln S_W(w_i)$ survival terms at $8064$ h strongly anchor the Arrhenius slope $\\hat\\gamma_1$; discarding them biases $130$ $^\\circ\\mathrm{C}$ life estimates sharply downward.
> - **Unchecked over-stress mechanism shifts:** Always inspect probability plots across stress levels and run `alt.test_common_shape`; if a high-stress cell exhibits a markedly steeper or shallower slope, exclude that over-stressed cell before extrapolating."""
    ),
    code(
        r"""ins = datasets.load("nelson_insulation")
hours = ins["hours"].astype(float)
temp_c = ins["temp_c"].astype(float)
failed = ins["failed"].astype(bool)

# 1. Centered reciprocal Kelvin covariate z and log-hours y in plain NumPy
x_inv = 1000.0 / (temp_c + 273.15)
x_bar, s_x = float(np.mean(x_inv)), float(np.std(x_inv))
z_cov = (x_inv - x_bar) / s_x
y_log = np.log(hours)
y_bar = float(np.mean(y_log))
y_cent = y_log - y_bar


def arrhenius_lognorm_nll(th: np.ndarray) -> float:
    a0, a1, log_sig = th[0], th[1], th[2]
    sig = np.exp(log_sig)
    w = (y_cent - (a0 + a1 * z_cov)) / sig
    ll_f = -log_sig - 0.5 * np.log(2.0 * np.pi) - 0.5 * (w[failed] ** 2)
    ll_c = special.log_ndtr(-w[~failed])
    return -float(np.sum(ll_f) + np.sum(ll_c))


opt_arr = optimize.minimize(arrhenius_lognorm_nll, np.array([0.0, 1.0, -0.5]), method="BFGS")
a0_hat, a1_hat, kappa_hat = opt_arr.x
gamma1_manual = float(a1_hat / s_x)
gamma0_manual = float(y_bar + a0_hat - gamma1_manual * x_bar)
sigma_manual = float(np.exp(kappa_hat))
ea_ev_manual = gamma1_manual * 1000.0 * 8.617333262e-5
b10_130_manual = float(
    np.exp(gamma0_manual + gamma1_manual * (1000.0 / (130.0 + 273.15)) + sigma_manual * special.ndtri(0.10))
)

arr_ln = alt.fit_arrhenius(hours, temp_c, failed, dist="lognorm")
arr_wb = alt.fit_arrhenius(hours, temp_c, failed, dist="weibull")
pred_130 = arr_ln.predict_use(130.0, p=10.0)

assert np.isclose(gamma0_manual, arr_ln.gamma0, rtol=1e-6)
assert np.isclose(gamma1_manual, arr_ln.gamma1, rtol=1e-6)
assert np.isclose(sigma_manual, arr_ln.scale_sigma, rtol=1e-6)
assert np.isclose(ea_ev_manual, arr_ln.activation_energy_ev, rtol=1e-6)
assert np.isclose(b10_130_manual, pred_130.b_life, rtol=1e-6)

heading("Plain-NumPy vs. engstat_adv Arrhenius ALT Verification (nelson_insulation)")
print(arr_ln.summary())
print(f"\nWeibull Arrhenius AIC = {arr_wb.aic:.2f} vs Lognormal Arrhenius AIC = {arr_ln.aic:.2f}")
print("\n" + pred_130.summary())"""
    ),
    md(
        """## Engineering Case Studies and Visualization

### Case Study 6.1 — Extrapolating Class-B Motorette Insulation Life to $130$ $^\\circ\\mathrm{C}$ (`nelson_insulation`)

In Figure 6.1 (`nelson_insulation`, archival published benchmark from Nelson & Hahn 1972), Panel (a) projects median $B_{50}$, early-failure $B_{10}$, and the 95 % delta-method $B_{10}$ confidence band across reciprocal temperature back to the $130$ $^\\circ\\mathrm{C}$ Class-B design point — contrasting exact right-censored MLE against naive OLS fitted to failed specimens only. Panel (b) plots the family of lognormal survival curves across $130, 150, 170, 190,$ and $220$ $^\\circ\\mathrm{C}$ alongside empirical Kaplan–Meier steps at each test temperature."""
    ),
    code(
        r"""# Naive OLS on uncensored failures only (ignoring all 23 right-censored survivors)
xf, yf = x_inv[failed], y_log[failed]
slope_ols, inter_ols = np.polyfit(xf, yf, 1)

tc_grid = np.linspace(125.0, 228.0, 160)
x_grid = 1000.0 / (tc_grid + 273.15)
preds_grid = [arr_ln.predict_use(float(tc), p=10.0) for tc in tc_grid]
med_grid = np.array([pr.median_life for pr in preds_grid])
b10_grid = np.array([pr.b_life for pr in preds_grid])
ci_lo_grid = np.array([pr.b_life_ci[0] for pr in preds_grid])
ci_hi_grid = np.array([pr.b_life_ci[1] for pr in preds_grid])
med_ols_grid = np.exp(inter_ols + slope_ols * x_grid)

assert med_ols_grid[0] < 0.50 * med_grid[0]

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): Arrhenius life vs 1000 / T_K projection to 130 degC
ax1.fill_between(x_grid, ci_lo_grid, ci_hi_grid, color=plotting.COLORS["ice"], alpha=0.85, label="95 % B10 band")
ax1.semilogy(x_grid, med_grid, "-", color=plotting.COLORS["cobalt"], lw=1.7, label="Censored MLE median (B50)")
ax1.semilogy(x_grid, b10_grid, "--", color=plotting.COLORS["cerulean"], lw=1.55, label="Censored MLE B10")
ax1.semilogy(x_grid, med_ols_grid, ":", color=plotting.COLORS["crimson"], lw=1.45, label="Biased failures-only OLS")
ax1.semilogy(x_inv[failed], hours[failed], "o", color=plotting.COLORS["ink"], ms=4.2, label="Observed failures (17)")
ax1.semilogy(x_inv[~failed], hours[~failed], "^", color=plotting.COLORS["coral"], ms=5.0, label="Right-censored (23)")
x_130 = 1000.0 / (130.0 + 273.15)
ax1.axvline(x_130, color=plotting.COLORS["muted"], ls=":", lw=1.0)
ax1.semilogy([x_130], [pred_130.b_life], "D", color=plotting.COLORS["crimson"], ms=5.6)
plotting.panel_label(ax1, "(a)", r"Arrhenius Projection to $130\ ^\circ\mathrm{C}$")
ax1.set_xlabel(r"Reciprocal temperature $1000 / T_K$ ($\mathrm{K}^{-1}$)")
ax1.set_ylabel("Insulation life (h)")
ax1.legend(loc="upper left")

# Panel (b): Multi-temperature lognormal AFT survival curves + empirical KM steps
t_surv = np.geomspace(150.0, 1.5e5, 220)
temps_show = [220.0, 190.0, 170.0, 150.0, 130.0]
cols_t = plotting.palette(5)[::-1]
for tc_val, col_c in zip(temps_show, cols_t):
    mu_tc = arr_ln.gamma0 + arr_ln.gamma1 * (1000.0 / (tc_val + 273.15))
    s_curve = special.ndtr(-(np.log(t_surv) - mu_tc) / arr_ln.scale_sigma)
    ls_c = "--" if tc_val == 130.0 else "-"
    ax2.semilogx(t_surv, s_curve, ls=ls_c, color=col_c, lw=1.55, label=rf"${int(tc_val)}\ ^\circ\mathrm{{C}}$")
    mask_t = temp_c == tc_val
    if np.any(failed[mask_t]):
        lo_t = hours[mask_t]
        hi_t = np.where(failed[mask_t], hours[mask_t], np.inf)
        tb_t = censored.turnbull(lo_t, hi_t)
        ax2.step(tb_t.time, tb_t.survival, where="post", color=col_c, lw=1.0, alpha=0.65)

ax2.plot([8064.0], [1.0], "^", color=cols_t[3], ms=6.0)
plotting.panel_label(ax2, "(b)", "Multi-Temperature Survival Family")
ax2.set_xlabel("Operating time t (h)")
ax2.set_ylabel("Survival probability S(t) (-)")
ax2.set_ylim(-0.03, 1.05)
ax2.legend(loc="lower left")

plt.show()

print(f"130 degC censored MLE: B50 = {pred_130.median_life:,.0f} h, B10 = {pred_130.b_life:,.0f} h (95% CI [{pred_130.b_life_ci[0]:,.0f}, {pred_130.b_life_ci[1]:,.0f}] h), AF = {pred_130.acceleration_factor:.1f}x")
print(f"130 degC naive failures-only OLS median = {np.exp(inter_ols + slope_ols * x_130):,.0f} h (downward bias > 55 %)")"""
    ),
    md(
        """**How to Read Figure 6.1:**
- **Panel (a)** plots all $40$ Class-B motorettes from `nelson_insulation` (archival motorette benchmark: black circles mark the $17$ exact failures at $170\\text{–}220$ $^\\circ\\mathrm{C}$, warm coral upward triangles mark the $23$ right-censored survivors including all $10$ survivors stacked at $150$ $^\\circ\\mathrm{C}$, $8064$ h) against $1000 / T_K$. Right-censored lognormal MLE estimates $\\hat E_a = 0.855$ $\\mathrm{eV}$ and projects $130$ $^\\circ\\mathrm{C}$ median life $B_{50} = 47135$ h and $B_{10} = 21938$ h (crimson diamond at dotted $130$ $^\\circ\\mathrm{C}$ line, 95 % CI $[11781, 40852]$ h, acceleration factor $89.4\\times$ relative to $220$ $^\\circ\\mathrm{C}$ max stress). By contrast, naive OLS on failed units alone (dotted crimson line) ignores the $150$ $^\\circ\\mathrm{C}$ survivors and predicts a severely biased median of $21001$ h (more than $55$ % downward bias).
- **Panel (b)** shows the parallel horizontal translation of the fitted lognormal survival curves on a logarithmic time axis across $220, 190, 170, 150,$ and $130$ $^\\circ\\mathrm{C}$ (with nonparametric empirical steps overlaid at $170\\text{–}220$ $^\\circ\\mathrm{C}$ and the $0 / 10$ survivor triangle at $150$ $^\\circ\\mathrm{C}$, $8064$ h, where predicted survival is still $86$ %).

### Case Study 6.2 — Detecting High-Stress Mechanism Shifts (`test_common_shape`) and Capacitor Voltage IPL (`fit_ipl`)

In Figure 6.2, Panel (a) audits a four-temperature polymer aging study where $110, 125,$ and $140$ $^\\circ\\mathrm{C}$ follow normal thermo-oxidative embrittlement at true Weibull shape $\\beta = 2.8$ while over-stressing at $180$ $^\\circ\\mathrm{C}$ crosses the polymer melting transition into rapid thermal decomposition at true shape $\\beta = 6.8$. Panel (b) fits an Inverse Power Law Weibull AFT model (`alt.fit_ipl`) to multilayer ceramic capacitor (MLCC) dielectric endurance across $25, 35, 50,$ and $70$ $\\mathrm{V}$, projecting $B_{10}$ life down to a $12$ $\\mathrm{V}$ automotive rail."""
    ),
    code(
        r"""rng_alt = np.random.default_rng(614)

# Panel (a): Two-mechanism polymer thermal aging simulation (180 degC breaks common-shape assumption)
temps_mech = np.repeat([110.0, 125.0, 140.0, 180.0], 18)
betas_mech = np.where(temps_mech < 160.0, 2.8, 6.8)
etas_mech = np.where(
    temps_mech < 160.0,
    np.exp(-11.5 + 7.8 * (1000.0 / (temps_mech + 273.15))),
    85.0,
)
t_mech_raw = np.array([et * rng_alt.weibull(bt) for et, bt in zip(etas_mech, betas_mech)])
c_cap = np.where(temps_mech == 110.0, 9500.0, 20000.0)
h_mech = np.minimum(t_mech_raw, c_cap)
d_mech = t_mech_raw <= c_cap

shape_all4 = alt.test_common_shape(h_mech, temps_mech, d_mech, dist="weibull")
valid_3 = temps_mech < 160.0
shape_low3 = alt.test_common_shape(h_mech[valid_3], temps_mech[valid_3], d_mech[valid_3], dist="weibull")

assert shape_all4.p_value < 0.005
assert shape_low3.p_value > 0.15

# Panel (b): MLCC dielectric breakdown Inverse Power Law across 25, 35, 50, 70 V -> 12 V rail
volts = np.repeat([25.0, 35.0, 50.0, 70.0], 15)
eta_v = np.exp(19.2 - 3.6 * np.log(volts))
t_v_raw = eta_v * rng_alt.weibull(2.4, size=volts.size)
cap_v = np.where(volts == 25.0, 4000.0, 8000.0)
h_v = np.minimum(t_v_raw, cap_v)
d_v = t_v_raw <= cap_v

ipl_fit = alt.fit_ipl(h_v, volts, d_v, dist="weibull")
ipl_12v = ipl_fit.predict_use(12.0, p=10.0)
assert np.isclose(ipl_fit.power_n, 3.6, atol=0.45)

v_grid = np.geomspace(10.5, 78.0, 120)
ipl_preds = [ipl_fit.predict_use(float(vv), p=10.0) for vv in v_grid]
v_med = np.array([p.median_life for p in ipl_preds])
v_b10 = np.array([p.b_life for p in ipl_preds])
v_lo = np.array([p.b_life_ci[0] for p in ipl_preds])
v_hi = np.array([p.b_life_ci[1] for p in ipl_preds])

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): Weibull group shapes revealing 180 degC mechanism breakdown
pos_s = np.arange(shape_all4.stress_levels.size)
bar_cols = [
    plotting.COLORS["crimson"] if sv > 160.0 else plotting.COLORS["cobalt"]
    for sv in shape_all4.stress_levels
]
ax1.bar(pos_s, shape_all4.group_shapes, color=bar_cols, width=0.56, alpha=0.88, label=r"Within-stress $\hat\beta_k$")
ax1.axhline(
    shape_low3.pooled_shape,
    color=plotting.COLORS["cobalt"],
    ls="--",
    lw=1.3,
    label=rf"110–140 $^\circ\mathrm{{C}}$ pooled $\hat\beta = {shape_low3.pooled_shape:.2f}$",
)
ax1.set_xticks(pos_s)
ax1.set_xticklabels([rf"${int(sv)}\ ^\circ\mathrm{{C}}$" for sv in shape_all4.stress_levels])
ax1.set_ylabel(r"Estimated Weibull shape $\hat{\beta}$ (-)")
plotting.panel_label(ax1, "(a)", f"Mechanism Audit (LRT p = {shape_all4.p_value:.1e})")
ax1.legend(loc="upper left")

# Panel (b): Capacitor Voltage Inverse Power Law projection to 12 V
ax2.fill_between(v_grid, v_lo, v_hi, color=plotting.COLORS["ice"], alpha=0.85, label="95 % B10 band")
ax2.loglog(v_grid, v_med, "-", color=plotting.COLORS["cobalt"], lw=1.7, label="IPL Weibull median (B50)")
ax2.loglog(v_grid, v_b10, "--", color=plotting.COLORS["cerulean"], lw=1.55, label="IPL Weibull B10")
ax2.loglog(volts[d_v], h_v[d_v], "o", color=plotting.COLORS["ink"], ms=4.0, label="Dielectric failures")
ax2.loglog(volts[~d_v], h_v[~d_v], "^", color=plotting.COLORS["coral"], ms=4.8, label="Right-censored")
ax2.axvline(12.0, color=plotting.COLORS["muted"], ls=":", lw=1.0)
ax2.loglog([12.0], [ipl_12v.b_life], "D", color=plotting.COLORS["crimson"], ms=5.5)
plotting.slope_triangle(ax2, 32.0, 4200.0, slope=-ipl_fit.power_n, width_decades=0.26, label=f"slope -{ipl_fit.power_n:.2f}", above=True)
plotting.panel_label(ax2, "(b)", "Capacitor Voltage IPL Projection")
ax2.set_xticks([12, 20, 35, 50, 70])
ax2.set_xticklabels(["12", "20", "35", "50", "70"])
ax2.xaxis.set_minor_formatter(plt.NullFormatter())
ax2.set_xlabel("Applied DC voltage S (V)")
ax2.set_ylabel("Dielectric life (h)")
ax2.legend(loc="lower left")

plt.show()

print(f"Shape invariance LRT: all 4 temps G^2 = {shape_all4.lrt_stat:.2f} (p = {shape_all4.p_value:.4g}) vs valid 110-140 degC G^2 = {shape_low3.lrt_stat:.2f} (p = {shape_low3.p_value:.3f})")
print(f"MLCC 12 V IPL projection (n_hat = {ipl_fit.power_n:.2f}, beta_hat = {ipl_fit.beta:.2f}): B10 = {ipl_12v.b_life:,.0f} h (95% CI [{ipl_12v.b_life_ci[0]:,.0f}, {ipl_12v.b_life_ci[1]:,.0f}] h)")"""
    ),
    md(
        """**How to Read Figure 6.2:**
- **Panel (a)** audits the fitted Weibull shape parameter $\\hat\\beta_k$ across four aging ovens (`alt.test_common_shape`, synthetic mechanism-shift diagnostic). Across $110, 125,$ and $140$ $^\\circ\\mathrm{C}$ (cobalt bars), $\\hat\\beta_k$ remains consistent with a single pooled oxidative mechanism at $\\hat\\beta_{\\mathrm{pool}} = 2.37, p = 0.604$. At $180$ $^\\circ\\mathrm{C}$ (crimson bar), thermal decomposition jumps to $\\hat\\beta = 7.34$, driving the four-level likelihood-ratio test to reject shape invariance decisively with $p = 1.2 \\times 10^{-4}$ and warning the analyst to drop the $180$ $^\\circ\\mathrm{C}$ cell before extrapolating.
- **Panel (b)** plots MLCC capacitor breakdown times against applied voltage on log-log axes (`alt.fit_ipl`, synthetic voltage-endurance benchmark with true $n = 3.6$ and $\\beta = 2.4$ parameters). On log-log coordinates the Inverse Power Law forms parallel straight percentile lines of slope ${-\\hat n} = -3.81$, projecting $12$ $\\mathrm{V}$ $B_{10} = 13944$ h endurance (crimson diamond) with strictly positive 95 % confidence bounds.

## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 6.1:</strong> Why should confidence intervals on $B_{10}(S_{\\mathrm{use}})$ be constructed via the delta method on $\\ln B_{10}$ and exponentiated rather than computed symmetrically as $\\hat B_{10} \\pm z_{1 - \\alpha/2}\\mathrm{SE}(\\hat B_{10})$?</summary>

When extrapolating two or three orders of magnitude below accelerated test stresses, the sampling distribution of $\\hat B_{10}$ is strongly right-skewed while $\\ln \\hat B_{10} = \\hat\\gamma_0 + \\hat\\gamma_1 x_{\\mathrm{use}} + \\hat\\sigma w_{0.10}$ is an almost linear function of the unconstrained maximum-likelihood parameters. Direct normal intervals $\\hat B_{10} \\pm 1.96\\mathrm{SE}(\\hat B_{10})$ frequently produce physically impossible negative lower lifetime bounds, whereas exponentiating the log-scale interval $\\exp[\\ln \\hat B_{10} \\pm 1.96\\mathrm{SE}(\\ln \\hat B_{10})]$ respects multiplicative lifetime uncertainty and guarantees strictly positive bounds.
</details>

<details>
<summary><strong>Question 6.2:</strong> In an optimal two-stress or three-stress ALT test plan, why do reliability engineers allocate more test specimens to the lowest accelerated stress level than to the highest stress level?</summary>

The lowest accelerated stress sits closest to $S_{\\mathrm{use}}$ (carrying the largest leverage on extrapolated $\\ln B_{10}(S_{\\mathrm{use}})$ precision) *and* suffers the highest fraction of right-censored survivors within a fixed calendar test budget. Allocating more units to the mildest stress level compensates for censoring so sufficient uncensored failures occur at low stress to pin down the Arrhenius or IPL slope accurately.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["06_accelerated_life_testing"], 1))),
    md(
        """## References

1. **Meeker, W. Q., Escobar, L. A., & Pascual, F. G.** (2022). *Statistical Methods for Reliability Data* (2nd ed., Chs. 19–20). Wiley. ISBN 978-1-118-11545-9.
2. **Nelson, W. B.** (1990). *Accelerated Testing: Statistical Models, Test Plans, and Data Analyses*. Wiley. https://doi.org/10.1002/9780470316795
3. **Nelson, W. B., & Hahn, G. J.** (1972). Linear estimation of a regression relationship from censored data — Part I. Simple methods and their application. *Technometrics*, **14**(2), 247–269. https://doi.org/10.1080/00401706.1972.10488912"""
    ),
]


# ---------------------------------------------------------------------------
# Chapter 07 · Degradation-Path Reliability and Remaining Useful Life
# ---------------------------------------------------------------------------
_CH07 = [
    md(
        colab_badge("notebooks/07_degradation_and_rul.ipynb")
        + "\n\n"
        """# 07 · Degradation-Path Reliability and Remaining Useful Life

**Prerequisites:** [Volume I Ch. 02 (Common Distributions)](https://ktwyw.github.io/engstat/notebooks/distributions), [Volume I Ch. 13 (Reliability & B10 Life)](https://ktwyw.github.io/engstat/notebooks/reliability), independent-increment stochastic processes, root finding | **Estimated Study Time:** 60 min

Sixteen nickel–manganese–cobalt (NMC) lithium-ion pouch cells (`battery_degradation`, synthetic teaching dataset, $16$ cells inspected every $\\Delta t = 50$ charge–discharge cycles from $0$ to $500$ cycles) fade gradually toward an automotive end-of-life (EOL) threshold of $D = 20.0$ % capacity loss. At cycle $500$, fifteen of the sixteen cells remain below $20.0$ % loss (spanning $13.0$ % to $19.3$ %), with only Cell 13 just crossing $20.2$ % at the final check.

A traditional binary pass/fail life-table analysis sees fifteen right-censored survivors and just one failure at $500$ cycles, leaving Weibull shape and fleet $B_{10}$ cycle life poorly identified. Yet every $50$ cycle checkup logs continuous, irreversible solid-electrolyte-interphase (SEI) capacity increments $\\Delta Y_k > 0$. Modeling those stochastic **degradation increments** unlocks two capabilities that binary failure times never provide:

1. **High-precision fleet qualification:** Tight $B_{10}$ and $B_{50}$ first-passage cycle-life distributions extracted directly from pre-failure wear trajectories.
2. **Individualized online Remaining Useful Life (RUL):** Live conditional RUL densities updated for a specific in-service battery pack or thermally aged elastomer seal after each health checkup $Y(t_c) = y_c < D$.

### Learning Objectives

- **Conceptual:** Contrast reversible Wiener drift–diffusion processes against strictly monotone Gamma degradation processes, and explain why independent stationary increments reduce online RUL updating to evaluating first-passage time across remaining margin $D - y_c$.
- **Algorithmic:** Compute closed-form Wiener increment MLEs, overflow-proof Inverse-Gaussian first-passage probabilities, and incomplete-gamma first-passage quantiles in plain NumPy/SciPy.
- **Verification:** Cross-check plain-NumPy increment MLEs and first-passage quantiles against `degradation.fit_wiener`, `degradation.fit_gamma_process`, and `update_rul` across `battery_degradation`."""
    ),
    setup_cell(
        [
            "from scipy import optimize, special",
            "from engstat_adv import datasets, degradation",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### 1. Wiener Drift–Diffusion Degradation and Inverse-Gaussian First-Passage Time

When a measured degradation signal $Y(t)$ combines steady average wear rate $\\eta > 0$ with reversible environmental or instrument jitter scaled by diffusion $\\sigma_B > 0$, we model the path as $Y(t) = \\eta t + \\sigma_B B(t)$ driven by standard Brownian motion $B(t)$.

Over $M$ non-overlapping within-unit inspection intervals $\\Delta t_k > 0$, the increments $\\Delta Y_k \\sim \\mathcal{N}(\\eta\\Delta t_k, \\sigma_B^2\\Delta t_k)$ are independent, yielding two simple closed-form maximum-likelihood estimators: total accumulated wear divided by total elapsed time gives drift $\\hat\\eta$, and the average time-normalized squared residual gives diffusion variance $\\hat\\sigma_B^2$:

$$
\\hat\\eta = \\frac{\\sum_{k=1}^{M} \\Delta y_k}{\\sum_{k=1}^{M} \\Delta t_k},
\\qquad
\\hat\\sigma_B^2 = \\frac{1}{M} \\sum_{k=1}^{M} \\frac{(\\Delta y_k - \\hat\\eta\\,\\Delta t_k)^2}{\\Delta t_k}.
$$

The first-passage time $T = \\inf\\{t > 0 : Y(t) \\ge D\\}$ to cross end-of-life threshold $D > 0$ obeys the **Inverse-Gaussian** distribution $\\mathrm{IG}(\\mu_{\\mathrm{IG}} = D / \\eta, \\lambda_{\\mathrm{IG}} = D^2 / \\sigma_B^2)$ with mean $\\mathrm{MTTF} = D / \\eta$ and exact cumulative failure distribution:

$$
F_{T,\\mathrm{W}}(t; D) = \\Phi\\!\\left(\\frac{\\eta t - D}{\\sigma_B\\sqrt{t}}\\right)
{}+ \\exp\\!\\left(\\frac{2\\eta D}{\\sigma_B^2}\\right)\\Phi\\!\\left(-\\frac{\\eta t + D}{\\sigma_B\\sqrt{t}}\\right).
$$

### 2. Monotone Gamma Degradation Process

Irreversible physical damage mechanisms — corrosion wall loss, fatigue crack extension, and SEI lithium inventory loss — never heal spontaneously, requiring $\\Delta Y_k > 0$ on every step. A stationary **Gamma degradation process** models independent increments as $\\Delta Y_k \\sim \\mathrm{Gamma}(\\alpha\\Delta t_k, \\beta)$ with shape rate $\\alpha > 0$, jump scale $\\beta > 0$, mean wear rate $\\alpha\\beta$, and variance rate $\\alpha\\beta^2$.

Because sample paths $Y(t)$ never move backward, a cell has crossed threshold $D$ by cycle $t$ *if and only if* its current state satisfies $Y(t) \\ge D$. Evaluating the upper tail of $Y(t) \\sim \\mathrm{Gamma}(\\alpha t, \\beta)$ gives the exact first-passage CDF via the regularized upper incomplete gamma function $\\Gamma(\\alpha t, D/\\beta)/\\Gamma(\\alpha t)$ (`scipy.special.gammaincc`):

$$
F_{T,\\Gamma}(t; D) = \\mathbb{P}(T \\le t) = \\mathbb{P}\\bigl(Y(t) \\ge D\\bigr)
= \\frac{\\Gamma(\\alpha t,\\, D / \\beta)}{\\Gamma(\\alpha t)}.
$$

### 3. Dynamic Online Remaining Useful Life (RUL) Updating

Suppose an individual cell is inspected at current cycle $t_c$ and found at degradation state $Y(t_c) = y_c < D$. By the Markov independent-increment property of both Wiener and Gamma processes, future evolution $Y(t_c + \\tau) - y_c$ over remaining time $\\tau > 0$ is independent of how the unit reached $y_c$ and obeys the exact same process starting from zero against the **remaining threshold margin** $D_{\\mathrm{rem}} = D - y_c$:

$$
F_{\\mathrm{RUL}}(\\tau \\mid Y(t_c) = y_c) = \\mathbb{P}(T - t_c \\le \\tau \\mid Y(t_c) = y_c) = F_T(\\tau;\\, D - y_c).
$$

| Symbol | Meaning | Units |
|---|---|---|
| $\\Delta t_k, \\Delta y_k, M$ | Inspection time step, observed degradation increment, and total increment count | cycles; % fade; count |
| $D, D_{\\mathrm{rem}} = D - y_c$ | End-of-life failure threshold and remaining margin from current state $y_c$ | % capacity loss |
| $\\eta, \\sigma_B$ | Wiener degradation drift rate and Brownian diffusion coefficient | % per cycle; % per $\\text{cycle}^{1/2}$ |
| $\\alpha, \\beta$ | Gamma process shape rate per unit time and jump scale parameter | $\\text{cycle}^{-1}$; % fade |
| $\\tau = T - t_c$ | Conditional Remaining Useful Life (RUL) from inspection age $t_c$ | cycles |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

Below we extract all $16 \\times 10 = 160$ within-cell $50$ cycle capacity-fade increments from `battery_degradation` in plain NumPy, evaluate the closed-form Wiener MLEs and log-space Inverse-Gaussian $B_{10}$ quantile, and evaluate the Gamma-process incomplete-gamma first-passage $B_{10}$ quantile, verifying machine-precision agreement with `degradation.fit_wiener` and `degradation.fit_gamma_process`.

> **Common Pitfalls and Watch-Outs:**
> - **Regressing cumulative levels $Y(t_j)$ via ordinary least squares:** Cumulative readings along a degradation path form a random walk whose errors accumulate variance $\\propto t_j$ and strong serial correlation across timestamps. Always difference within each unit first (computing $\\Delta y_k = y_{i, j} - y_{i, j-1}$ per interval) before computing likelihoods.
> - **Floating-point overflow in $\\exp(2\\eta D / \\sigma_B^2)$:** When drift dominates diffusion (so $2\\eta D / \\sigma_B^2 > 710$ in float64), `np.exp(2*eta*D / sigma_b**2)` overflows to `inf` even though multiplying by $\\Phi(-(\\eta t + D)/(\\sigma_B\\sqrt{t}))$ yields a tiny probability $\\le 1$. Always combine `(2*eta*D/sigma_b**2) + special.log_ndtr(z2)` in log-space before exponentiating.
> - **Unphysical negative increments in low-drift Wiener fits:** Over a step $\\Delta t$, a Wiener model predicts negative ("self-healing") degradation with probability $\\Phi(-\\eta\\sqrt{\\Delta t}/\\sigma_B)$; whenever wear is physically monotone and $\\eta\\sqrt{\\Delta t}/\\sigma_B \\lesssim 2.5$, prefer `fit_gamma_process`."""
    ),
    code(
        r"""# Load synthetic NMC Li-ion pouch-cell capacity-fade trajectories [SYNTHETIC TEACHING DATASET]
bat = datasets.load("battery_degradation")
cells = bat["cell_id"]
cyc_all = bat["cycles"].astype(float)
loss_all = bat["capacity_loss_pct"].astype(float)
D_eol = 20.0

# 1. Extract within-cell (dt, dy) increments across all 16 NMC pouch cells in plain NumPy
dt_list, dy_list = [], []
for cid in np.unique(cells):
    m_c = cells == cid
    dt_list.append(np.diff(cyc_all[m_c]))
    dy_list.append(np.diff(loss_all[m_c]))
dt_inc = np.concatenate(dt_list)
dy_inc = np.concatenate(dy_list)

# 2. Closed-form Wiener increment MLE + overflow-safe Inverse-Gaussian B10 root
eta_manual = float(np.sum(dy_inc) / np.sum(dt_inc))
sig_b_manual = float(np.sqrt(np.mean(((dy_inc - eta_manual * dt_inc) ** 2) / dt_inc)))


def ig_cdf_safe(t_val: float, dist_d: float) -> float:
    s_t = sig_b_manual * np.sqrt(t_val)
    z1 = (eta_manual * t_val - dist_d) / s_t
    z2 = -(eta_manual * t_val + dist_d) / s_t
    return float(special.ndtr(z1) + np.exp((2.0 * eta_manual * dist_d) / (sig_b_manual**2) + special.log_ndtr(z2)))


b10_wiener_manual = float(optimize.brentq(lambda t: ig_cdf_safe(t, D_eol) - 0.10, 200.0, 900.0))

w_pkg = degradation.fit_wiener(cyc_all, loss_all, cells, threshold=D_eol)
g_pkg = degradation.fit_gamma_process(cyc_all, loss_all, cells, threshold=D_eol)

# 3. Verify Gamma incomplete-gamma FPT quantile P(T <= t) = gammaincc(alpha * t, D / beta)
b10_gamma_manual = float(
    optimize.brentq(
        lambda t: float(special.gammaincc(g_pkg.shape_rate * t, D_eol / g_pkg.scale_beta)) - 0.10,
        200.0,
        900.0,
    )
)

assert np.isclose(eta_manual, w_pkg.drift, rtol=1e-12)
assert np.isclose(sig_b_manual, w_pkg.sigma_b, rtol=1e-12)
assert np.isclose(b10_wiener_manual, w_pkg.b_life(10.0), rtol=1e-11)
assert np.isclose(b10_gamma_manual, g_pkg.b_life(10.0), rtol=1e-11)

heading("Plain-NumPy vs. engstat_adv Degradation Verification (battery_degradation)")
print(g_pkg.summary())
print("\n" + w_pkg.summary())"""
    ),
    md(
        """## Engineering Case Studies and Visualization

### Case Study 7.1 — Pre-Failure Fleet Qualification Across 16 NMC Pouch Cells (`battery_degradation`)

Figure 7.1 plots all $16$ measured capacity-fade trajectories of `battery_degradation` (synthetic cyclic-aging benchmark generated with true $\\alpha = 0.11$ $\\text{cycle}^{-1}$, $\\beta = 0.30$ %, with $15$ of $16$ cells still below $20.0$ % at cycle $500$ end-of-test) alongside the projected Gamma-process 10th–90th percentile trajectory fan through cycle $780$, and compares the resulting Gamma and Wiener fleet first-passage cycle-life distributions in Panel (b)."""
    ),
    code(
        r"""t_proj = np.linspace(1.0, 780.0, 220)
# Pointwise 10th, 50th, 90th percentiles of Gamma degradation state Y(t) ~ Gamma(alpha * t, beta)
y_p10 = g_pkg.scale_beta * special.gammaincinv(g_pkg.shape_rate * t_proj, 0.10)
y_p90 = g_pkg.scale_beta * special.gammaincinv(g_pkg.shape_rate * t_proj, 0.90)
y_mean = g_pkg.mean_rate * t_proj

t_fpt = np.linspace(380.0, 880.0, 240)
cdf_gamma = g_pkg.fpt_cdf(t_fpt)
cdf_wiener = w_pkg.fpt_cdf(t_fpt)

final_500 = np.array([float(loss_all[(cells == cid) & (cyc_all == 500)][0]) for cid in range(1, 17)])
assert int(np.sum(final_500 >= D_eol)) == 1
assert 510.0 < g_pkg.b_life(10.0) < 535.0

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): 16 Li-ion trajectories + Gamma fan approaching 20 % EOL threshold
ax1.fill_between(t_proj, y_p10, y_p90, color=plotting.COLORS["ice"], alpha=0.80, label="Gamma 10-90 % path fan")
for cid in np.unique(cells):
    mc = cells == cid
    if cid == 1:
        ax1.plot(cyc_all[mc], loss_all[mc], "o-", color=plotting.COLORS["cobalt"], lw=1.6, ms=3.5, zorder=4, label="Cell 1 (tracked)")
    else:
        lbl = "Cells 2-16 (15 surviving)" if cid == 2 else None
        ax1.plot(cyc_all[mc], loss_all[mc], "-", color=plotting.COLORS["cerulean"], lw=0.95, alpha=0.65, label=lbl)
ax1.plot(t_proj, y_mean, "--", color=plotting.COLORS["ink"], lw=1.3, label=r"Mean path $\hat{\alpha}\hat{\beta}t$")
ax1.axhline(D_eol, color=plotting.COLORS["crimson"], ls="--", lw=1.35, label="EOL threshold (20.0 %)")
plotting.panel_label(ax1, "(a)", "16 NMC Li-Ion Fade Paths")
ax1.set_xlabel("Charge-discharge cycles (-)")
ax1.set_ylabel("Capacity loss (%)")
ax1.set_xlim(0, 780)
ax1.set_ylim(0.0, 33.5)
ax1.legend(loc="upper left")

# Panel (b): Fleet first-passage failure CDF (Gamma vs Wiener)
ax2.plot(t_fpt, cdf_gamma, "-", color=plotting.COLORS["cobalt"], lw=1.75, label=f"Gamma FPT (B10 = {g_pkg.b_life(10):.0f})")
ax2.plot(t_fpt, cdf_wiener, "--", color=plotting.COLORS["crimson"], lw=1.45, label=f"Wiener IG FPT (B10 = {w_pkg.b_life(10):.0f})")
ax2.axhline(0.10, color=plotting.COLORS["muted"], ls=":", lw=1.0)
ax2.axhline(0.50, color=plotting.COLORS["muted"], ls=":", lw=1.0)
ax2.plot([g_pkg.b_life(10)], [0.10], "o", color=plotting.COLORS["cobalt"], ms=5.2)
ax2.plot([g_pkg.b_life(50)], [0.50], "s", color=plotting.COLORS["cobalt"], ms=5.2, label=f"Gamma B50 = {g_pkg.b_life(50):.0f}")
plotting.panel_label(ax2, "(b)", "Fleet First-Passage Cycle-Life CDF")
ax2.set_xlabel("Cycle life to 20 % fade (cycles)")
ax2.set_ylabel("Cumulative failure probability F(t) (-)")
ax2.legend(loc="lower right")

plt.show()

print(f"Estimated Gamma parameters: alpha_hat = {g_pkg.shape_rate:.4f}/cycle (true 0.1100), beta_hat = {g_pkg.scale_beta:.4f} % (true 0.3000)")
print(f"Fleet cycle-life quantiles: Gamma B10 = {g_pkg.b_life(10):.1f}, B50 = {g_pkg.b_life(50):.1f} | Wiener B10 = {w_pkg.b_life(10):.1f}, MTTF = {w_pkg.mttf:.1f}")"""
    ),
    md(
        """**How to Read Figure 7.1:**
- **Panel (a)** displays the $16$ NMC pouch-cell trajectories observed up to $500$ cycles (`battery_degradation`, synthetic cyclic-aging benchmark), with $15$ of $16$ cells still below the dashed crimson $20.0$ % EOL threshold (only Cell 13 reaches $20.20$ % at cycle $500$ end-of-test). Fitting the $160$ strictly positive $50$ cycle increments recovers $\\hat\\alpha = 0.1090$ $\\text{cycle}^{-1}$ and $\\hat\\beta = 0.3006$ %, projecting the mean fade line and 10th–90th percentile trajectory fan across the $20.0$ % threshold between $520$ and $720$ cycles.
- **Panel (b)** plots the resulting fleet first-passage cumulative failure distributions $F_T(t)$ for both the monotone Gamma process (`B10 = 520.2` cycles, `B50 = 613.5` cycles) and the Wiener Inverse-Gaussian approximation (`B10 = 511.8` cycles), demonstrating tight fleet reliability qualification when $15 / 16$ test cells remain right-censored.

### Case Study 7.2 — Live Online Remaining Useful Life (RUL) Updating as Individual Cells Age

Next we follow Cell 1 after capacity checkups at $150$, $300$, and $450$ cycles (`g_pkg.update_rul`), and in Panel (b) we compare total predicted EOL cycle $t_c + \\mathrm{RUL}$ uncertainty narrowing across every checkup from cycle $50$ to $500$ for the slowest-fading cell versus the fastest-fading surviving cell in the fleet."""
    ),
    code(
        r"""c1_mask = cells == 1
c1_cyc, c1_loss = cyc_all[c1_mask], loss_all[c1_mask]
check_cycles = [150.0, 300.0, 450.0]
ruls_c1 = []
for ct in check_cycles:
    yc = float(c1_loss[c1_cyc == ct][0])
    ruls_c1.append((ct, yc, g_pkg.update_rul(ct, yc, conf=0.95)))

# Compare fastest-fading surviving cell vs slowest-fading cell total EOL (t_c + RUL) across checkups
surv_ids = np.where(final_500 < D_eol)[0] + 1
fast_id = int(surv_ids[np.argmax(final_500[surv_ids - 1])])
slow_id = int(surv_ids[np.argmin(final_500[surv_ids - 1])])

insp_grid = np.arange(50.0, 501.0, 50.0)


def track_total_eol(cid: int):
    meds, los, his = [], [], []
    for ct in insp_grid:
        yc = float(loss_all[(cells == cid) & (cyc_all == ct)][0])
        r = g_pkg.update_rul(ct, yc, conf=0.95)
        meds.append(ct + r.median_rul)
        los.append(ct + r.ci[0])
        his.append(ct + r.ci[1])
    return np.array(meds), np.array(los), np.array(his)


f_med, f_lo, f_hi = track_total_eol(fast_id)
s_med, s_lo, s_hi = track_total_eol(slow_id)

# Verify RUL 95% CI width shrinks strictly from 150 -> 300 -> 450 cycles
widths_c1 = [r.ci[1] - r.ci[0] for _, _, r in ruls_c1]
assert widths_c1[0] > widths_c1[1] > widths_c1[2]

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): Live conditional RUL PDFs for Cell 1 at 150, 300, and 450 cycles
cols_rul = [plotting.COLORS["indigo"], plotting.COLORS["cerulean"], plotting.COLORS["crimson"]]
for (ct, yc, r_obj), col_r in zip(ruls_c1, cols_rul):
    ax1.plot(
        r_obj.rul_grid,
        r_obj.rul_pdf,
        "-",
        color=col_r,
        lw=1.7,
        label=f"t={int(ct)} ({yc:.1f}%): med {r_obj.median_rul:.0f} cyc",
    )
    ax1.fill_between(r_obj.rul_grid, 0.0, r_obj.rul_pdf, color=col_r, alpha=0.14)

plotting.panel_label(ax1, "(a)", "Cell 1 Conditional RUL Densities")
ax1.set_xlabel(r"Remaining Useful Life $\tau = T - t_c$ (cycles)")
ax1.set_ylabel("Conditional RUL density (1/cycle)")
ax1.set_ylim(0.0, 0.0108)
ax1.legend(loc="upper right")

# Panel (b): Individualized total EOL cycle (t_c + RUL) narrowing vs static fleet prior
ax2.axhspan(g_pkg.b_life(2.5), g_pkg.b_life(97.5), color=plotting.COLORS["ice"], alpha=0.55, label="Static fleet 95 % band")
ax2.fill_between(insp_grid, s_lo, s_hi, color=plotting.COLORS["cobalt"], alpha=0.20)
ax2.plot(insp_grid, s_med, "o-", color=plotting.COLORS["cobalt"], lw=1.6, ms=4.0, label=f"Slowest Cell {slow_id} EOL")
ax2.fill_between(insp_grid, f_lo, f_hi, color=plotting.COLORS["crimson"], alpha=0.20)
ax2.plot(insp_grid, f_med, "s-", color=plotting.COLORS["crimson"], lw=1.6, ms=4.0, label=f"Fastest Cell {fast_id} EOL")
plotting.panel_label(ax2, "(b)", "Individualized EOL Funneling")
ax2.set_xlabel(r"Current inspection cycle $t_c$ (-)")
ax2.set_ylabel(r"Predicted total EOL cycle $t_c + \mathrm{RUL}$ (-)")
ax2.set_ylim(445.0, 860.0)
ax2.legend(loc="upper right")

plt.show()

for ct, yc, r_obj in ruls_c1:
    print(f"Cell 1 at cycle {int(ct):3d} (loss = {yc:5.2f} %, rem = {r_obj.remaining_distance:5.2f} %): median RUL = {r_obj.median_rul:5.1f} cycles, 95% CI [{r_obj.ci[0]:5.1f}, {r_obj.ci[1]:5.1f}] (width = {r_obj.ci[1] - r_obj.ci[0]:5.1f})")"""
    ),
    md(
        """**How to Read Figure 7.2:**
- **Panel (a)** plots Cell 1's conditional Remaining Useful Life density (`g_pkg.update_rul`) after capacity checks at $150$ cycles (at $5.48$ % fade, indigo curve, median RUL $= 446.2$ cycles, 95 % CI width $= 249.5$ cycles), $300$ cycles (at $9.23$ % fade, cerulean curve, median RUL $= 331.9$ cycles, width $= 214.8$ cycles), and $450$ cycles (at $13.68$ % fade, crimson curve, median RUL $= 195.9$ cycles, width $= 164.2$ cycles). As remaining margin $D - y_c$ shrinks, future random jump accumulation spans fewer cycles, shifting the RUL density leftward and sharpening its peak.
- **Panel (b)** tracks predicted total end-of-life cycle $t_c + \\mathrm{RUL}$ (with shaded 95 % conditional bands) across checkups $50\\text{–}500$ for the slowest-fading cell (Cell 16) versus the fastest-fading surviving cell (Cell 12), contrasted against the unconditioned static fleet 95 % interval (`[481, 767]` cycles, pale ice background). By cycle $500$, online health conditioning separates the two individual packs cleanly with 95 % bands more than three times narrower than the static fleet average."""
    ),
    md(
        """## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 7.1:</strong> Why does the variance of Remaining Useful Life shrink linearly with remaining degradation margin $D - y_c$ under both Wiener and stationary Gamma processes?</summary>

For a Wiener process, conditional RUL follows $\\mathrm{IG}(\\mu = D_{\\mathrm{rem}} / \\eta, \\lambda = D_{\\mathrm{rem}}^2 / \\sigma_B^2)$, whose exact variance is $\\mu^3 / \\lambda = D_{\\mathrm{rem}}\\sigma_B^2 / \\eta^3$ — strictly proportional to $D_{\\mathrm{rem}} = D - y_c$. Intuitively, uncertainty already realized in the historical trajectory $[0, t_c]$ is locked in once $Y(t_c) = y_c$ is measured; only future diffusion across the remaining distance $D - y_c$ remains random.
</details>

<details>
<summary><strong>Question 7.2:</strong> If solid-state diffusion causes battery capacity fade to scale with $\\sqrt{t}$ rather than linearly with cycle count $t$, how can we still apply a stationary Gamma degradation process?</summary>

Transform the time coordinate via a monotone physical time-scale change $\\tilde t = t^q$ (with $q = 0.5$ for parabolic SEI diffusion growth). A non-stationary Gamma process with shape function $A(t) = \\alpha t^q$ becomes an exact stationary Gamma process with constant shape rate $\\alpha$ against transformed age $\\tilde t$, so `fit_gamma_process` can be applied directly to `times = cycles**0.5` and mapped back via $T = \\tilde T^{1/q}$.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["07_degradation_and_rul"], 1))),
    md(
        """## References

1. **Meeker, W. Q., Escobar, L. A., & Pascual, F. G.** (2022). *Statistical Methods for Reliability Data* (2nd ed., Ch. 21: Degradation Data Analysis). Wiley. ISBN 978-1-118-11545-9.
2. **van Noortwijk, J. M.** (2009). A survey of the application of gamma processes in maintenance. *Reliability Engineering & System Safety*, **94**(1), 2–21. https://doi.org/10.1016/j.ress.2007.03.019"""
    ),
]


# ---------------------------------------------------------------------------
# Chapter 08 · Repairable Systems: Crow–AMSAA Processes and MCF
# ---------------------------------------------------------------------------
_CH08 = [
    md(
        colab_badge("notebooks/08_repairable_systems.ipynb")
        + "\n\n"
        """# 08 · Repairable Systems: Crow–AMSAA Processes and MCF

**Prerequisites:** [Volume I Ch. 02 (Poisson & Exponential Laws)](https://ktwyw.github.io/engstat/notebooks/distributions), [Volume I Ch. 13 (Component Weibull Reliability)](https://ktwyw.github.io/engstat/notebooks/reliability), non-homogeneous Poisson processes, maximum-likelihood estimation | **Estimated Study Time:** 60 min

Ascher and Feingold's archival maintenance log of the USS *Halfbeak* No. 3 main propulsion diesel engine (`uss_halfbeak`, published archival benchmark, $m = 71$ unscheduled breakdowns recorded over $T = 25518$ cumulative operating hours) illustrates one of the costliest errors in industrial reliability engineering — **Ascher's renewal fallacy**.

When a 20 000 hour marine diesel engine or refinery compressor suffers a cracked fuel line or failed injector valve, technicians replace only the broken sub-part (*minimal repair*), leaving the remaining thousands of bearings, seals, and cylinder liners at 20 000 hours of accumulated wear. In the USS *Halfbeak* log, the first $17$ breakdowns took $17632$ hours to occur, whereas the remaining $54$ breakdowns erupted inside just the final $7886$ hours. If an engineer computes the $71$ inter-failure gaps $\\Delta t_i = t_i - t_{i-1}$, sorts them from smallest to largest, and plots them on an ordinary i.i.d. Weibull probability chart, chronological order is destroyed completely — masking a severe $\\hat\\beta = 2.67$ wear-out acceleration and overstating the engine's current mean time between failures by nearly threefold.

### Learning Objectives

- **Conceptual:** Distinguish **as-good-as-new renewal** (i.i.d. component replacement) from **as-bad-as-old minimal repair** (Non-Homogeneous Poisson Process, NHPP, governed by time-varying Rate of Occurrence of Failures $\\lambda(t)$ intensity).
- **Algorithmic:** Implement the MIL-HDBK-189 Laplace centroid trend statistic, closed-form Crow–AMSAA power-law MLEs $(\\hat\\beta, \\hat\\eta)$ with pivotal $\\chi^2$ shape bounds, cost-optimal preventive overhaul timing $\\tau^{\\ast}$, and Nelson's multi-system Mean Cumulative Function (MCF) in plain NumPy.
- **Verification:** Cross-check plain-NumPy calculations against `repairable.laplace_trend_test`, `repairable.crow_amsaa`, and `repairable.mcf` on `uss_halfbeak` and a staggered chemical slurry-pump fleet."""
    ),
    setup_cell(
        [
            "from scipy import stats",
            "from engstat_adv import datasets, repairable, viz",
        ]
    ),
    md(
        """## Physical Principles and Statistical Formulation

### 1. Minimal Repair, Rate of Occurrence of Failures (ROCOF), and the Laplace Trend Test

Track a single repairable asset across cumulative operating age $t \\in (0, T]$ with ordered failure timestamps $0 < t_1 \\le t_2 \\le \\dots \\le t_m \\le T$. Under ideal **minimal repair**, each repair restores the asset to the exact failure intensity $\\lambda(t)$ (also called ROCOF) it had immediately before breaking down, generating a **Non-Homogeneous Poisson Process (NHPP)** with expected cumulative failure count $\\Lambda(t) = \\int_0^t \\lambda(u)\\mathrm{d}u$.

Before fitting any parametric curve, we check whether breakdown intensity is staying flat under $H_0 \\colon \\lambda(t) = \\lambda_0$ using the **MIL-HDBK-189 Laplace centroid statistic** $U$. Under constant-rate operation, failures arrive uniformly across $(0, T]$ with expected average timestamp $T / 2$ and single-event variance $T^2 / 12$; comparing the observed failure centroid $\\bar t_{m^{\\ast}}$ against $T / 2$ (using $m^{\\ast} = m - 1$ interior events when observation ends at failure $T = t_m$, or $m^{\\ast} = m$ when stopped at fixed clock horizon $T > t_m$ after the last event) produces a standard normal $Z$ score:

$$
U = \\frac{\\bar t_{m^{\\ast}} - T / 2}{T / \\sqrt{12\\,m^{\\ast}}} \\;\\xrightarrow{H_0}\\; \\mathcal{N}(0, 1).
$$

Large positive values (such as $U > +1.96$ at 5 % two-sided level) diagnose **deteriorating wear-out** (events bunching toward horizon $T$ late in life), whereas large negative values (such as $U < -1.96$ at 5 % level) diagnose **reliability growth** (early debugging failures thinning out over time).

### 2. Crow–AMSAA Power-Law NHPP and Optimal Preventive Overhaul Age

Crow (1974) parameterized the NHPP mean cumulative function and instantaneous failure intensity as a Weibull-type power law in cumulative system age $t$:

$$
\\Lambda(t) = \\left(\\frac{t}{\\eta}\\right)^{\\beta},
\\qquad
\\lambda(t) = \\frac{\\mathrm{d}\\Lambda}{\\mathrm{d}t} = \\frac{\\beta}{\\eta}\\left(\\frac{t}{\\eta}\\right)^{\\beta - 1},
$$

where $\\beta > 1$ captures wear-out acceleration, $\\beta = 1$ reduces to a constant-rate HPP, and $\\beta < 1$ captures reliability growth. Maximizing the NHPP point-process log-likelihood $\\ell(\\beta, \\eta) = \\sum_{i=1}^{m} \\ln\\lambda(t_i) - \\Lambda(T)$ yields exact closed-form estimators and an exact chi-squared pivot (namely $2m\\beta / \\hat\\beta \\sim \\chi^2_{\\nu}$ with $\\nu = 2m$ when time-truncated or $\\nu = 2(m - 1)$ when failure-truncated at $T = t_m$ end-of-test):

$$
\\hat\\beta = \\frac{m}{\\sum_{t_i < T} \\ln(T / t_i)},
\\qquad
\\hat\\eta = T\\,m^{-1 / \\hat\\beta}.
$$

When wear-out is active (with $\\beta > 1$ confirmed), suppose an unplanned breakdown minimal repair costs $C_{\\mathrm{mr}}$ while a scheduled major overhaul that resets the engine as-good-as-new at operating age $\\tau$ costs $C_{\\mathrm{ov}}$. Minimizing long-run expected maintenance cost per operating hour $c(\\tau) = [C_{\\mathrm{ov}} + C_{\\mathrm{mr}}(\\tau / \\eta)^{\\beta}] / \\tau$ by setting $\\mathrm{d}c / \\mathrm{d}\\tau = 0$ gives the closed-form optimal overhaul interval:

$$
\\tau^{\\ast} = \\eta\\left[\\frac{C_{\\mathrm{ov}}}{(\\beta - 1)\\,C_{\\mathrm{mr}}}\\right]^{1 / \\beta} \\qquad (\\beta > 1).
$$

### 3. Nelson's Nonparametric Mean Cumulative Function (MCF) Across Censored Fleets

When monitoring a fleet of $K \\ge 2$ repairable pumps or compressors put into service at staggered dates with censoring horizons $C_1, \\dots, C_K$, Nelson (2003) estimates $\\Lambda(t)$ nonparametrically without assuming a power law. At each distinct recurrence timestamp $t_j$ across the fleet, let $R(t_j) = \\sum_{k=1}^{K} \\mathbb{I}(C_k \\ge t_j)$ count systems still under observation and $d_j$ count total repair events recorded at $t_j$:

$$
\\widehat{\\mathrm{MCF}}(t) = \\sum_{t_j \\le t} \\frac{d_j}{R(t_j)}.
$$

Lawless and Nadeau (1995) compute robust nonparametric standard errors directly from system-level empirical martingale residuals without even assuming Poisson independence within each unit.

| Symbol | Meaning | Units |
|---|---|---|
| $t_1 \\le \\dots \\le t_m, T$ | Cumulative operating ages at breakdown events and observation end horizon | hours |
| $U$ | MIL-HDBK-189 Laplace centroid trend test statistic | dimensionless $Z$ score |
| $\\Lambda(t), \\lambda(t)$ | Expected cumulative failure count and instantaneous ROCOF failure intensity | failures; $\\mathrm{h}^{-1}$ |
| $\\beta, \\eta$ | Crow–AMSAA NHPP power-law exponent and scale age where $\\Lambda(\\eta) = 1$ | dimless; hours |
| $C_{\\mathrm{ov}}, C_{\\mathrm{mr}}, \\tau^{\\ast}$ | Scheduled overhaul cost, unplanned minimal-repair cost, and optimal overhaul age | USD; USD; hours |
| $R(t_j), \\widehat{\\mathrm{MCF}}(t)$ | Active fleet units under observation at $t_j$ and Nelson Mean Cumulative Function | systems; failures/system |"""
    ),
    md(
        """## Inside the Algorithm: Step by Step in Plain Python

We implement the failure-truncated Laplace centroid statistic, closed-form Crow–AMSAA MLEs with exact $\\chi^2_{2(m-1)}$ pivotal bounds, optimal overhaul timing on `uss_halfbeak`, and Nelson's multi-system MCF step estimator in plain NumPy, cross-checking every result against `engstat_adv.repairable`.

> **Common Pitfalls and Watch-Outs:**
> - **Ascher's renewal fallacy:** Never sort inter-failure gaps $\\Delta t_i = t_i - t_{i-1}$ into a standard Weibull life-test routine before checking chronological trend with `laplace_trend_test`. Sorting destroys time order and treats the $1382$ hour initial gap and the $38$ hour late-life gaps of `uss_halfbeak` as exchangeable draws from one static distribution.
> - **Confusing NHPP $\\beta$ with component Weibull $\\beta$:** In a single-part Weibull distribution, $\\beta > 1$ governs one part's hazard before replacement. In an NHPP, $\\beta > 1$ governs how *system-level* breakdown frequency accelerates with cumulative asset age; replacing worn components one by one in a large system actually converges toward a *stationary* HPP (having $\\beta_{\\mathrm{NHPP}} \\approx 1$ asymptotically) by Drenick's theorem unless system-wide degradation is occurring.
> - **Failure-truncated $\\ln(T / t_m) = 0$ terms and degrees of freedom:** When observation stops right at failure event $m$ (so $T = t_m$ holds), $\\ln(T / t_m) = 0$ contributes zero to the denominator sum and exact pivotal degrees of freedom drop from $2m$ to $2(m - 1)$."""
    ),
    code(
        r"""hb = datasets.load("uss_halfbeak")
t_hb = hb["hours"].astype(float)
m_hb = t_hb.size
T_hb = float(t_hb[-1])

# 1. Plain-NumPy failure-truncated Laplace trend test & Crow-AMSAA MLE on USS Halfbeak
z_lap_manual = float((np.mean(t_hb[:-1]) - 0.5 * T_hb) / (T_hb / np.sqrt(12.0 * (m_hb - 1))))
sum_ln = float(np.sum(np.log(T_hb / t_hb[t_hb < T_hb])))
beta_ca_manual = m_hb / sum_ln
eta_ca_manual = T_hb * (m_hb ** (-1.0 / beta_ca_manual))
ci_beta_manual = (
    float(stats.chi2.ppf(0.025, df=2 * (m_hb - 1)) / (2.0 * sum_ln)),
    float(stats.chi2.ppf(0.975, df=2 * (m_hb - 1)) / (2.0 * sum_ln)),
)
tau_opt_manual = float(eta_ca_manual * (28000.0 / ((beta_ca_manual - 1.0) * 2500.0)) ** (1.0 / beta_ca_manual))

lap_pkg = repairable.laplace_trend_test(t_hb)
ca_pkg = repairable.crow_amsaa(t_hb)
tau_opt_pkg = ca_pkg.optimal_overhaul_time(cost_overhaul=28000.0, cost_minimal_repair=2500.0)

assert np.isclose(z_lap_manual, lap_pkg.z_stat, rtol=1e-12)
assert np.isclose(beta_ca_manual, ca_pkg.beta, rtol=1e-12)
assert np.isclose(eta_ca_manual, ca_pkg.eta, rtol=1e-12)
assert np.allclose(ci_beta_manual, ca_pkg.beta_ci, rtol=1e-12)
assert np.isclose(tau_opt_manual, tau_opt_pkg, rtol=1e-12)

# 2. Plain-NumPy Nelson MCF across a fleet of K = 14 censored chemical slurry transfer pumps
rng_p = np.random.default_rng(815)
censor_pumps = rng_p.uniform(4500.0, 12000.0, size=14)
pump_events = []
for c_k in censor_pumps:
    # Simulate NHPP events via inverse transform Lambda^{-1}(E_1 + ... + E_j) with beta=1.85, eta=2600 h
    u_cum = np.cumsum(rng_p.exponential(1.0, size=40))
    ev_k = 2600.0 * (u_cum ** (1.0 / 1.85))
    pump_events.append(ev_k[ev_k <= c_k])

uniq_ev = np.unique(np.concatenate(pump_events))
r_at_risk = np.array([np.sum(censor_pumps >= tj) for tj in uniq_ev], dtype=float)
d_counts = np.array([sum(np.sum(ev == tj) for ev in pump_events) for tj in uniq_ev], dtype=float)
mcf_manual = np.cumsum(d_counts / r_at_risk)

mcf_pkg = repairable.mcf(pump_events, censor_pumps)
assert np.allclose(mcf_manual, mcf_pkg.mcf, rtol=1e-12, atol=1e-12)

heading("Plain-NumPy vs. engstat_adv Repairable Systems Verification (uss_halfbeak)")
print(lap_pkg.summary())
print("\n" + ca_pkg.summary())
print(f"\nCost-minimizing overhaul interval (C_ov=$28k, C_mr=$2.5k): {tau_opt_pkg:,.1f} h")"""
    ),
    md(
        """## Engineering Case Studies and Visualization

### Case Study 8.1 — USS *Halfbeak* Diesel Engine Wear-Out vs. Ascher's Naive Renewal Fallacy

Figure 8.1 plots the archival USS *Halfbeak* cumulative failure history (`uss_halfbeak`, archival published benchmark from Ascher & Feingold 1984, $71$ events up to $25.518$ kh) alongside the fitted Crow–AMSAA power-law expectation $\\hat\\Lambda(t)$ and the straight-line i.i.d. renewal / HPP assumption, while Panel (b) contrasts the steeply rising instantaneous failure intensity $\\hat\\lambda(t)$ against the naive average rate $m / T$."""
    ),
    code(
        r"""t_kh = t_hb / 1000.0
grid_h = np.linspace(200.0, T_hb, 240)
grid_kh = grid_h / 1000.0
naive_rate_per_kh = 1000.0 * (m_hb / T_hb)
naive_mtbf_h = T_hb / m_hb

assert ca_pkg.mtbf_instantaneous < 0.40 * naive_mtbf_h

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): Empirical cumulative failures vs Crow-AMSAA vs stationary renewal line
ax1.step(
    np.r_[0.0, t_kh],
    np.arange(0, m_hb + 1),
    where="post",
    color=plotting.COLORS["ink"],
    lw=1.45,
    label="USS Halfbeak (71 failures)",
)
ax1.plot(
    grid_kh,
    ca_pkg.mean_cumulative(grid_h),
    "-",
    color=plotting.COLORS["cobalt"],
    lw=1.75,
    label=rf"Crow-AMSAA ($\hat\beta = {ca_pkg.beta:.2f}$)",
)
ax1.plot(
    [0.0, T_hb / 1000.0],
    [0.0, float(m_hb)],
    "--",
    color=plotting.COLORS["crimson"],
    lw=1.35,
    label="Naive i.i.d. / HPP line",
)
plotting.panel_label(ax1, "(a)", "USS Halfbeak Cumulative Breakdowns")
ax1.set_xlabel("Cumulative engine operating time (1000 h)")
ax1.set_ylabel("Cumulative unscheduled failures (-)")
ax1.legend(loc="upper left")

# Panel (b): Accelerating ROCOF failure intensity vs naive constant failure rate
ax2.plot(
    grid_kh,
    1000.0 * ca_pkg.intensity(grid_h),
    "-",
    color=plotting.COLORS["cobalt"],
    lw=1.75,
    label=r"Crow-AMSAA ROCOF $\hat\lambda(t)$",
)
ax2.axhline(
    naive_rate_per_kh,
    color=plotting.COLORS["crimson"],
    ls="--",
    lw=1.35,
    label=f"Naive constant rate ({naive_rate_per_kh:.2f}/kh)",
)
ax2.axvline(tau_opt_pkg / 1000.0, color=plotting.COLORS["cerulean"], ls=":", lw=1.3, label=f"Optimal overhaul ({tau_opt_pkg / 1000.0:.2f} kh)")
plotting.panel_label(ax2, "(b)", "Accelerating Failure Intensity")
ax2.set_xlabel("Cumulative engine operating time (1000 h)")
ax2.set_ylabel("Failure rate (failures / 1000 h)")
ax2.legend(loc="upper left")

plt.show()

print(f"Laplace Z = +{lap_pkg.z_stat:.2f} (p = {lap_pkg.p_value:.2e}, {lap_pkg.trend})")
print(f"At T = 25,518 h: Crow-AMSAA instantaneous MTBF = {ca_pkg.mtbf_instantaneous:.1f} h vs naive average MTBF = {naive_mtbf_h:.1f} h (2.67x overstatement)")"""
    ),
    md(
        """**How to Read Figure 8.1:**
- **Panel (a)** plots the $71$ cumulative unscheduled breakdowns of the USS *Halfbeak* propulsion diesel engine (`uss_halfbeak`, archival propulsion-engine benchmark, black staircase). Rather than tracking the dashed crimson straight line implied by an i.i.d. renewal or stationary Poisson assumption (rejected at Laplace $U = +7.20$ and $p = 6.2 \\times 10^{-13}$ level), breakdown frequency bends steeply upward along the cobalt Crow–AMSAA curve $\\hat\\Lambda(t) = (t / 5185.2)^{2.675}$ with 95 % pivotal $\\beta$ CI $[2.06, 3.29]$.
- **Panel (b)** converts $\\hat\\Lambda(t)$ into the instantaneous Rate of Occurrence of Failures $\\hat\\lambda(t)$ per $1000$ operating hours. Treating the $71$ gaps as exchangeable i.i.d. lifetimes predicts a flat rate of $2.78$ failures per $1000$ h (mean gap $359.4$ h), whereas actual late-life intensity at $25.5$ kh has surged to $7.44$ failures per $1000$ h — shrinking instantaneous MTBF down to just $134.4$ h.

### Case Study 8.2 — Staggered Slurry-Pump Fleet MCF and Preventive Overhaul Cost Optimization

Figure 8.2 pairs Nelson's nonparametric Mean Cumulative Function across our $14$ staggered chemical slurry pumps (`viz.plot_mcf`, with 95 % Lawless–Nadeau log-confidence bands) against the economic overhaul trade-off curve $c(\\tau)$ for the USS *Halfbeak* engine (comparing $C_{\\mathrm{ov}} = 28000$ USD major overhaul versus $C_{\\mathrm{mr}} = 2500$ USD minimal breakdown repair)."""
    ),
    code(
        r"""tau_grid = np.linspace(3500.0, 25500.0, 240)
c_ov_val, c_mr_val = 28000.0, 2500.0
cost_ov_hr = c_ov_val / tau_grid
cost_mr_hr = c_mr_val * ca_pkg.mean_cumulative(tau_grid) / tau_grid
cost_tot_hr = cost_ov_hr + cost_mr_hr
cost_min_hr = float(
    (c_ov_val + c_mr_val * float(ca_pkg.mean_cumulative(tau_opt_pkg))) / tau_opt_pkg
)
cost_at_25k = float((c_ov_val + c_mr_val * float(ca_pkg.mean_cumulative(T_hb))) / T_hb)

assert cost_min_hr < 0.60 * cost_at_25k

fig, (ax1, ax2) = plotting.figure(1, 2)

# Panel (a): Fleet Nelson MCF with 95 % Lawless-Nadeau confidence band
viz.plot_mcf(
    mcf_pkg,
    ax=ax1,
    xlabel="Pump cumulative operating time (h)",
    ylabel="Mean cumulative repairs / pump (-)",
)
t_mcf_ref = np.linspace(0.0, float(np.max(censor_pumps)), 150)
ax1.plot(t_mcf_ref, (t_mcf_ref / 2600.0) ** 1.85, "--", color=plotting.COLORS["crimson"], lw=1.35, label="True fleet Lambda(t)")
ax1.plot(censor_pumps, np.interp(censor_pumps, mcf_pkg.times, mcf_pkg.mcf), "^", color=plotting.COLORS["coral"], ms=4.6, label="Pump censor ages (14)")
plotting.panel_label(ax1, "(a)", "Staggered Slurry-Pump Fleet MCF")
ax1.legend(loc="upper left")

# Panel (b): Preventive overhaul cost per operating hour decomposition
tk_grid = tau_grid / 1000.0
ax2.plot(tk_grid, cost_tot_hr, "-", color=plotting.COLORS["cobalt"], lw=1.8, label="Total maintenance cost")
ax2.plot(tk_grid, cost_ov_hr, "--", color=plotting.COLORS["cerulean"], lw=1.3, label=r"Overhaul amortization $C_{\mathrm{ov}}/\tau$")
ax2.plot(tk_grid, cost_mr_hr, "--", color=plotting.COLORS["coral"], lw=1.3, label=r"Minimal repairs $C_{\mathrm{mr}}\Lambda(\tau)/\tau$")
ax2.axvline(tau_opt_pkg / 1000.0, color=plotting.COLORS["crimson"], ls=":", lw=1.25)
ax2.plot([tau_opt_pkg / 1000.0], [cost_min_hr], "D", color=plotting.COLORS["crimson"], ms=5.8, label=rf"Optimal $\tau^\ast = {tau_opt_pkg / 1000.0:.2f}$ kh")
plotting.panel_label(ax2, "(b)", "Overhaul Age Cost Trade-Off")
ax2.set_xlabel(r"Scheduled overhaul interval $\tau$ (1000 h)")
ax2.set_ylabel("Expected maintenance cost (USD / h)")
ax2.set_ylim(0.0, 9.8)
ax2.legend(loc="upper right")

plt.show()

print(f"Optimal overhaul age tau* = {tau_opt_pkg:,.0f} h: min cost = {cost_min_hr:.2f} USD/h vs delaying overhaul to 25,518 h = {cost_at_25k:.2f} USD/h")"""
    ),
    md(
        """**How to Read Figure 8.2:**
- **Panel (a)** displays Nelson's nonparametric Mean Cumulative Function (cobalt step curve) and its 95 % Lawless–Nadeau log-confidence band (pale ice shading) across $14$ chemical slurry pumps with staggered service ages between $4.5$ kh and $12.0$ kh (coral triangles, synthetic staggered-fleet benchmark). Even though individual pumps drop out of the risk set $R(t)$ as their censoring ages pass, $\\widehat{\\mathrm{MCF}}(t)$ tracks the true underlying fleet expectation $(t / 2600)^{1.85}$ (dashed crimson) without bias.
- **Panel (b)** decomposes expected hourly maintenance cost $c(\\tau)$ on the USS *Halfbeak* engine into declining overhaul amortization $C_{\\mathrm{ov}} / \\tau$ (dashed cerulean) plus accelerating breakdown repair cost $C_{\\mathrm{mr}}\\hat\\Lambda(\\tau) / \\tau$ (dashed coral). Their sum reaches a sharp economic minimum at $\\tau^{\\ast} = 10.55$ kh (giving $4.24$ USD/h, crimson diamond), whereas running the engine without overhaul out to $25.52$ kh nearly doubles hourly cost to $8.05$ USD/h."""
    ),
    md(
        """## Conceptual Exploration and Self-Check Questions

<details>
<summary><strong>Question 8.1:</strong> Why does `optimal_overhaul_time` raise a `ValueError` whenever $\\hat\\beta \\le 1$?</summary>

When $\\beta = 1$ (constant failure rate), minimal repair and full overhaul both leave the system with the exact same future failure rate $\\lambda_0$, so paying $C_{\\mathrm{ov}}$ ahead of time wastes money (since $c(\\tau) = C_{\\mathrm{ov}}/\\tau + C_{\\mathrm{mr}}\\lambda_0$ decreases strictly as $\\tau \\to \\infty$ grows). Worse, when $\\beta < 1$ (infant-mortality reliability growth), overhauling resets an engine that has already survived early manufacturing shake-out back to its highest-risk infant state, increasing failure frequency. Preventive age-based overhaul is economically rational *only* under genuine wear-out where $\\beta > 1$.
</details>

<details>
<summary><strong>Question 8.2:</strong> Why do Lawless–Nadeau MCF confidence bands widen noticeably near the right-hand tail of Figure 8.2(a)?</summary>

Each MCF step increment $\\Delta\\widehat{\\mathrm{MCF}}(t_j) = d_j / R(t_j)$ divides by the number of systems $R(t_j)$ still observed up to age $t_j$. As younger pumps hit their censoring ages $C_k$ and exit the risk set, $R(t_j)$ drops from $14$ down toward $2\\text{–}3$ senior units, increasing incremental sampling variance proportionally to $1 / R(t_j)^2$.
</details>"""
    ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES["08_repairable_systems"], 1))),
    md(
        """## References

1. **Ascher, H., & Feingold, H.** (1984). *Repairable Systems Reliability: Modeling, Inference, Misconceptions and Their Causes*. Marcel Dekker. ISBN 978-0-8247-7276-5.
2. **Crow, L. H.** (1974). Reliability analysis for complex, repairable systems. In F. Proschan & R. J. Serfling (Eds.), *Reliability and Biometry* (pp. 379–410). SIAM. ISBN 978-0-89871-031-1.
3. **Lawless, J. F., & Nadeau, C.** (1995). Some simple robust methods for the analysis of recurrent events. *Technometrics*, **37**(2), 158–168. https://doi.org/10.1080/00401706.1995.10484300
4. **MIL-HDBK-189** (1981). *Reliability Growth Management*. U.S. Department of Defense, Washington, DC.
5. **Nelson, W. B.** (2003). *Recurrent Events Data Analysis for Product Repairs, Disease Recurrences, and Other Applications*. ASA-SIAM. https://doi.org/10.1137/1.9780898718454"""
    ),
]


CHAPTERS_01_08: dict[str, list] = {
    "01_autocorrelated_spc": _CH01,
    "02_multivariate_spc": _CH02,
    "03_pca_fault_diagnosis": _CH03,
    "04_profiles_and_changepoints": _CH04,
    "05_interval_censoring_competing_risks": _CH05,
    "06_accelerated_life_testing": _CH06,
    "07_degradation_and_rul": _CH07,
    "08_repairable_systems": _CH08,
}
