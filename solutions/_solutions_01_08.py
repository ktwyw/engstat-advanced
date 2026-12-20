"""Worked-solution specifications for Chapters 01 through 08 (24 solved exercises)."""

from __future__ import annotations

import sys
from pathlib import Path

_NB_DIR = str(Path(__file__).resolve().parents[1] / "notebooks")
if _NB_DIR not in sys.path:
    sys.path.insert(0, _NB_DIR)

from _helpers import code, md  # noqa: E402

SOLUTIONS_01_08: dict[str, dict] = {}

# ---------------------------------------------------------------------------
# 01 · Autocorrelated Process Streams and Innovation Charts
# ---------------------------------------------------------------------------
SOLUTIONS_01_08["01_autocorrelated_spc"] = {
    "title": "01 · Autocorrelated Process Streams and Innovation Charts",
    "imports": [
        "from engstat_adv import autocorr, datasets",
    ],
    "setup": "",
    "answers": [
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "In a continuous stirred-tank reactor, liquid holdup damps concentration fluctuations from one "
                "sampling instant to the next, creating positive lag-1 autocorrelation $\\phi_1 > 0$. "
                "To isolate the effect of $\\phi_1$ at fixed marginal process spread $\\sigma_X = 1.0$, we scale "
                "the white-noise innovation standard deviation as $\\sigma_{\\varepsilon} = \\sigma_X \\sqrt{1 - \\phi_1^2}$. "
                "Because consecutive readings $X_t$ and $X_{t-1}$ share correlation $\\phi_1$, the variance of "
                "their first difference $X_t - X_{t-1}$ shrinks by a factor of $1 - \\phi_1$, pulling the naive "
                "moving-range spread estimator downward relative to $\\sigma_X$:\n\n"
                "$$\n"
                "\\frac{\\mathbb{E}[\\overline{\\mathrm{MR}}] / d_2(2)}{\\sigma_X} = \\sqrt{1 - \\phi_1},\n"
                "\\qquad\n"
                "d_2(2) = \\frac{2}{\\sqrt{\\pi}} \\approx 1.12838\n"
                "$$\n\n"
                "We simulate $N = 2000$ in-control samples at each $\\phi_1 \\in \\{0.0, 0.4, 0.7, 0.9\\}$, "
                "evaluate `autocorr.residual_chart` at $L = 3.0$, verify the moving-range downward bias against "
                "$\\sqrt{1 - \\phi_1}$, and plot both the spread attenuation and the false-alarm explosion."
            ),
            code(
                r'''rng = np.random.default_rng(202601)
phi_grid = [0.0, 0.4, 0.7, 0.9]
n_samples = 2000
sigma_x = 1.0

mr_ratios = []
naive_far = []
innov_far = []

heading("AR(1) Moving-Range Bias and False-Alarm Comparison (N = 2000)")
print(f"{'phi_1':>6s} | {'Theory sqrt(1-phi)':>18s} | {'Emp MR/sigma_X':>15s} | {'Naive FAR (%)':>14s} | {'Innov FAR (%)':>14s}")
print("-" * 78)

for phi in phi_grid:
    sigma_eps = sigma_x * np.sqrt(1.0 - phi**2)
    eps = rng.normal(0.0, sigma_eps, size=n_samples)
    x = np.empty(n_samples, dtype=float)
    x[0] = rng.normal(0.0, sigma_x)
    for t in range(1, n_samples):
        x[t] = phi * x[t - 1] + eps[t]

    res = autocorr.residual_chart(x, order=1, L=3.0)
    ratio = res.naive_mr_sigma / sigma_x
    far_naive = 100.0 * float(np.mean(res.naive_out_of_control))
    far_innov = 100.0 * float(np.mean(res.out_of_control))

    mr_ratios.append(ratio)
    naive_far.append(far_naive)
    innov_far.append(far_innov)
    print(f"{phi:6.1f} | {np.sqrt(1.0 - phi):18.4f} | {ratio:15.4f} | {far_naive:14.2f} | {far_innov:14.2f}")

mr_ratios_arr = np.asarray(mr_ratios)
theory_ratios = np.sqrt(1.0 - np.asarray(phi_grid))
assert np.allclose(mr_ratios_arr, theory_ratios, atol=0.04)
assert naive_far[-1] > 20.0 and innov_far[-1] < 1.0

fig, (ax1, ax2) = plotting.figure(1, 2)
phi_dense = np.linspace(0.0, 0.95, 200)
ax1.plot(phi_dense, np.sqrt(1.0 - phi_dense), "--", color=plotting.COLORS["ink"], label=r"Analytical $\sqrt{1 - \phi_1}$")
ax1.plot(phi_grid, mr_ratios_arr, "o-", color=plotting.COLORS["cobalt"], ms=5.5, label=r"Simulated $\hat{\sigma}_{\mathrm{MR}} / \sigma_X$")
ax1.set_xlabel(r"Lag-1 autocorrelation $\phi_1$ (-)")
ax1.set_ylabel(r"Relative spread estimate $\hat{\sigma}_{\mathrm{MR}} / \sigma_X$ (-)")
ax1.set_ylim(0.2, 1.08)
ax1.legend(loc="lower left")
plotting.panel_label(ax1, "(a)", "Moving-range spread bias")

ax2.plot(phi_grid, naive_far, "s-", color=plotting.COLORS["crimson"], ms=5.5, label="Naive raw I-MR chart")
ax2.plot(phi_grid, innov_far, "o-", color=plotting.COLORS["cobalt"], ms=5.5, label="AR(1) innovation chart")
ax2.axhline(0.27, color=plotting.COLORS["muted"], ls=":", lw=1.2, label="Nominal 0.27 % (3-sigma)")
ax2.set_xlabel(r"Lag-1 autocorrelation $\phi_1$ (-)")
ax2.set_ylabel("In-control false-alarm rate (%)")
ax2.legend(loc="upper left")
plotting.panel_label(ax2, "(b)", "False-alarm inflation vs. AR(1) filter")
plt.show()'''
            ),
            md(
                "**How to Read the Figure:** Panel (a) compares the empirical moving-range spread ratio "
                "$\\hat\\sigma_{\\mathrm{MR}} / \\sigma_X$ (cobalt circles) against the exact analytical curve "
                "$\\sqrt{1 - \\phi_1}$ (dashed charcoal line), showing progressive downward bias from $1.00$ at "
                "$\\phi_1 = 0$ down to $0.32$ at $\\phi_1 = 0.9$. Panel (b) tracks the resulting in-control "
                "false-alarm percentage: the naive raw I-MR chart (crimson squares) climbs past $30$ % false "
                "alarms as $\\phi_1$ approaches $0.9$, whereas the whitened $\\mathrm{AR}(1)$ innovation chart "
                "(cobalt circles) holds flat near the nominal $0.27$ % $3\\sigma$ reference line.\n\n"
                "**Engineering Takeaway:**\n\n"
                "At $\\phi_1 = 0.9$ (typical of a CSTR sampled ten times per mean residence time), consecutive "
                "concentration readings barely move from step to step, so $\\overline{\\mathrm{MR}} / d_2(2)$ "
                "underestimates the true process spread $\\sigma_X$ by nearly a factor of three, "
                "yielding $\\sqrt{1 - 0.9} \\approx 0.316$ times $\\sigma_X$. Applying $\\pm 3 \\hat\\sigma_{\\mathrm{MR}}$ "
                "limits to the raw concentration stream triggers false alarms on roughly a third of all normal readings, "
                "causing operators to disable alarms or over-adjust feed valves; charting the one-step AR(1) "
                "innovations restores the nominal $\\approx 0.27$ % false-alarm rate across every $\\phi_1$."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "When $n$ consecutive reactor measurements carry positive serial correlation, averaging them "
                "does not cancel noise as rapidly as $n$ independent grab samples because nearby deviations "
                "reinforce one another. Under a stationary AR(1) model with lag-1 correlation $\\hat\\phi_1$, "
                "summing all off-diagonal covariances $\\mathrm{Cov}(X_i, X_j) = \\sigma_X^2 \\hat\\phi_1^{\\lvert i - j \\rvert}$ "
                "reduces the large-sample information content of $n$ readings to an effective sample size $n_{\\mathrm{eff}}$:\n\n"
                "$$\n"
                "n_{\\mathrm{eff}} = n \\frac{1 - \\hat\\phi_1}{1 + \\hat\\phi_1},\n"
                "\\qquad\n"
                "\\mathrm{SE}(\\bar X_n) \\approx \\frac{\\sigma_X}{\\sqrt{n_{\\mathrm{eff}}}}\n"
                "$$\n\n"
                "We load the first $n = 160$ baseline conversion readings of `cstr_autocorr`, compute "
                "$n_{\\mathrm{eff}}$ via both the lag-1 ACF formula and `autocorr.effective_sample_size`, and "
                "simulate $4000$ independent AR(1) blocks of length $160$ to compare the empirical block-mean "
                "standard error against $\\hat\\sigma_X / \\sqrt{n_{\\mathrm{eff}}}$ and naive $\\hat\\sigma_X / \\sqrt{n}$."
            ),
            code(
                r'''cstr = datasets.load("cstr_autocorr")
x_base = cstr["conversion_pct"][:160]
n_base = x_base.size

acf_res = autocorr.acf(x_base, max_lag=5)
phi_hat = float(acf_res.acf[1])
n_eff_formula = n_base * (1.0 - phi_hat) / (1.0 + phi_hat)
n_eff_pkg = autocorr.effective_sample_size(x_base, method="ar1")

ar1_fit = autocorr.fit_ar(x_base, order=1)
phi_burg = float(ar1_fit.ar_coefs[0])
sigma_eps_hat = ar1_fit.sigma_innov
sigma_x_hat = sigma_eps_hat / np.sqrt(1.0 - phi_burg**2)
n_eff_burg = n_base * (1.0 - phi_burg) / (1.0 + phi_burg)

# Vectorized Monte Carlo simulation of 4 000 independent AR(1) blocks of length n = 160
rng_mc = np.random.default_rng(202602)
n_rep = 4000
blocks = np.empty((n_rep, n_base), dtype=float)
blocks[:, 0] = rng_mc.normal(0.0, sigma_x_hat, size=n_rep)
innovs = rng_mc.normal(0.0, sigma_eps_hat, size=(n_rep, n_base - 1))
for t in range(1, n_base):
    blocks[:, t] = phi_burg * blocks[:, t - 1] + innovs[:, t - 1]

se_empirical = float(np.std(np.mean(blocks, axis=1), ddof=1))
se_neff = sigma_x_hat / np.sqrt(n_eff_burg)
se_naive = sigma_x_hat / np.sqrt(n_base)

heading("Effective Sample Size and Block-Mean Standard Error on cstr_autocorr[:160]")
print(f"Lag-1 ACF phi_hat          = {phi_hat:.4f} (Burg phi_1 = {phi_burg:.4f})")
print(f"n_eff (formula / package)  = {n_eff_formula:.2f} / {n_eff_pkg:.2f} (from n = {n_base})")
print(f"Empirical MC block-mean SE = {se_empirical:.4f} %")
print(f"Predicted sigma_X/sqrt(n_eff) = {se_neff:.4f} %")
print(f"Naive i.i.d. sigma_X/sqrt(n)  = {se_naive:.4f} %")

assert np.isclose(n_eff_formula, n_eff_pkg, rtol=1e-12)
assert abs(se_empirical - se_neff) / se_neff < 0.06
assert se_empirical > 2.0 * se_naive'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "Although the historian records $n = 160$ conversion values over 320 minutes of baseline CSTR "
                "operation, serial correlation $\\hat\\phi_1 \\approx 0.66$ collapses their independent information "
                "content to $n_{\\mathrm{eff}} \\approx 33$ equivalent uncorrelated samples. Constructing a Phase I "
                "confidence interval for mean conversion with $\\hat\\sigma_X / \\sqrt{160}$ understates uncertainty "
                "by more than a factor of two, whereas $\\hat\\sigma_X / \\sqrt{n_{\\mathrm{eff}}}$ matches the "
                "true Monte Carlo block-mean spread to within a few percent."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Exothermic reactors under proportional-integral jacket cooling often exhibit damped thermal "
                "oscillations requiring a second-order autoregressive model $X_t - \\mu = \\phi_1 (X_{t-1} - \\mu) + "
                "\\phi_2 (X_{t-2} - \\mu) + \\varepsilon_t$. Multiplying this recursion by $X_{t-1} - \\mu$ and "
                "$X_{t-2} - \\mu$ and taking expectations yields the two-equation Yule–Walker linear system "
                "linking the sample autocorrelations $(r_1, r_2)$ directly to $(\\hat\\phi_1, \\hat\\phi_2)$:\n\n"
                "$$\n"
                "\\begin{bmatrix} 1 & r_1 \\\\ r_1 & 1 \\end{bmatrix}\n"
                "\\begin{bmatrix} \\hat\\phi_1 \\\\ \\hat\\phi_2 \\end{bmatrix} =\n"
                "\\begin{bmatrix} r_1 \\\\ r_2 \\end{bmatrix},\n"
                "\\qquad\n"
                "e_t = (X_t - \\bar X) - \\hat\\phi_1 (X_{t-1} - \\bar X) - \\hat\\phi_2 (X_{t-2} - \\bar X)\n"
                "$$\n\n"
                "We simulate a stationary damped-oscillatory reactor temperature stream with $\\phi_1 = 1.15$ and "
                "$\\phi_2 = -0.55$ (whose complex-conjugate roots have modulus $\\sqrt{0.55} \\approx 0.742 < 1$, "
                "confirming stationarity), solve the $2 \\times 2$ Yule–Walker system in plain NumPy, extract the "
                "one-step innovation residuals, and verify close agreement with `autocorr.fit_ar(..., order=2)`."
            ),
            code(
                r'''rng_ar2 = np.random.default_rng(202603)
n_osc = 2500
mu_true = 342.0
phi_true = np.array([1.15, -0.55])
sigma_e_true = 0.25

temp_stream = np.empty(n_osc, dtype=float)
temp_stream[0] = mu_true
temp_stream[1] = mu_true + rng_ar2.normal(0.0, sigma_e_true)
shocks = rng_ar2.normal(0.0, sigma_e_true, size=n_osc)
for t in range(2, n_osc):
    temp_stream[t] = (
        mu_true
        + phi_true[0] * (temp_stream[t - 1] - mu_true)
        + phi_true[1] * (temp_stream[t - 2] - mu_true)
        + shocks[t]
    )

# Plain-NumPy Yule-Walker AR(2) solver
x_bar = float(np.mean(temp_stream))
xc = temp_stream - x_bar
c0 = float(np.dot(xc, xc))
r1 = float(np.dot(xc[:-1], xc[1:]) / c0)
r2 = float(np.dot(xc[:-2], xc[2:]) / c0)

R_yw = np.array([[1.0, r1], [r1, 1.0]], dtype=float)
phi_yw = np.linalg.solve(R_yw, np.array([r1, r2], dtype=float))

# One-step-ahead innovation residuals for t >= 2 (with stationary AR(1) startup at t = 1)
e_yw = np.zeros(n_osc, dtype=float)
e_yw[0] = xc[0]
e_yw[1] = xc[1] - r1 * xc[0]
e_yw[2:] = xc[2:] - phi_yw[0] * xc[1:-1] - phi_yw[1] * xc[:-2]
sigma_yw = float(np.sqrt(np.dot(e_yw[2:], e_yw[2:]) / (n_osc - 3)))

fit_pkg = autocorr.fit_ar(temp_stream, order=2)

heading("Plain-NumPy Yule-Walker AR(2) vs. autocorr.fit_ar(order=2)")
print(f"True (phi_1, phi_2)        = ({phi_true[0]:.4f}, {phi_true[1]:.4f})")
print(f"Yule-Walker (phi_1, phi_2) = ({phi_yw[0]:.4f}, {phi_yw[1]:.4f}), sigma_e = {sigma_yw:.4f} K")
print(f"Burg fit_ar (phi_1, phi_2) = ({fit_pkg.ar_coefs[0]:.4f}, {fit_pkg.ar_coefs[1]:.4f}), sigma_e = {fit_pkg.sigma_innov:.4f} K")
print(f"Max interior residual diff = {np.max(np.abs(e_yw[2:] - fit_pkg.residuals[2:])):.4e} K")

assert np.allclose(phi_yw, fit_pkg.ar_coefs, atol=5e-3)
assert np.allclose(e_yw[2:], fit_pkg.residuals[2:], atol=5e-3)
assert abs(float(autocorr.acf(e_yw[2:], max_lag=5).acf[1])) < 0.05'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "An AR(1) filter cannot whiten an underdamped jacket-cooling loop because oscillatory dynamics "
                "require a negative lag-2 restoring term such as $\\hat\\phi_2 \\approx -0.55 < 0$. Solving the "
                "$2 \\times 2$ Yule–Walker equations recovers both autoregressive coefficients within "
                "$3 \\times 10^{-3}$ of `autocorr.fit_ar(..., order=2)` and reduces the innovation lag-1 "
                "autocorrelation below noise level, yielding an uncorrelated residual stream ready for Shewhart "
                "or EWMA fault detection."
            ),
        ],
    ],
}

# ---------------------------------------------------------------------------
# 02 · Multivariate Control Charts: Hotelling T2, MEWMA & MCUSUM
# ---------------------------------------------------------------------------
SOLUTIONS_01_08["02_multivariate_spc"] = {
    "title": "02 · Multivariate Control Charts: Hotelling T2, MEWMA & MCUSUM",
    "imports": [
        "from scipy import stats",
        "from engstat_adv import mspc",
    ],
    "setup": "",
    "answers": [
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Biaxially stretched polymer film exhibits strong positive correlation $\\rho = 0.85$ between "
                "thickness and tensile modulus under normal crystallization conditions. When an orientation "
                "upset shifts thickness up by $+1.8\\sigma_1$ while dropping modulus by ${-1.8}\\sigma_2$, each "
                "separate variable remains comfortably inside its $\\pm 3\\sigma_j$ univariate Shewhart limits. "
                "Hotelling's $T^2$ exposes this relational breakdown by measuring squared Mahalanobis distance "
                "relative to the correlated covariance matrix $\\boldsymbol{\\Sigma}$:\n\n"
                "$$\n"
                "T_i^2 = (\\mathbf{x}\\mathstrut_i - \\bar{\\mathbf{x}})^{\\mathsf{T}} \\mathbf{S}^{-1}\n"
                "(\\mathbf{x}\\mathstrut_i - \\bar{\\mathbf{x}})\n"
                "$$\n\n"
                "$$\n"
                "\\delta_M^2 = \\boldsymbol{\\delta}^{\\mathsf{T}} \\boldsymbol{\\Sigma}^{-1} \\boldsymbol{\\delta}\n"
                "= \\frac{2 \\cdot 1.8^2 (1 + \\rho)}{1 - \\rho^2} = 43.2\n"
                "$$\n\n"
                "We simulate 10 000 in-control calibration pairs and 10 000 shifted pairs with "
                "$\\rho = 0.85$ and $\\boldsymbol{\\delta} = (+1.8\\sigma_1, -1.8\\sigma_2)$, compare separate "
                "and combined univariate $\\pm 3\\sigma$ detection rates against Phase II `mspc.hotelling_t2`, "
                "and plot the acceptance box versus the $T^2$ ellipse."
            ),
            code(
                r'''rng_mv = np.random.default_rng(202604)
n_sim = 10_000
mu_film = np.array([50.0, 2400.0])       # [thickness (um), modulus (MPa)]
sd_film = np.array([2.0, 120.0])
rho = 0.85
cov_film = np.array(
    [
        [sd_film[0] ** 2, rho * sd_film[0] * sd_film[1]],
        [rho * sd_film[0] * sd_film[1], sd_film[1] ** 2],
    ]
)

X_ref = rng_mv.multivariate_normal(mu_film, cov_film, size=n_sim)
shift_vec = np.array([1.8 * sd_film[0], -1.8 * sd_film[1]])
X_shift = rng_mv.multivariate_normal(mu_film + shift_vec, cov_film, size=n_sim)

# Univariate +/- 3*s Shewhart limits calibrated on X_ref
x_bar = np.mean(X_ref, axis=0)
s_ref = np.std(X_ref, axis=0, ddof=1)
uni_alarm_1 = np.abs(X_shift[:, 0] - x_bar[0]) > 3.0 * s_ref[0]
uni_alarm_2 = np.abs(X_shift[:, 1] - x_bar[1]) > 3.0 * s_ref[1]
uni_union = uni_alarm_1 | uni_alarm_2

t2_res = mspc.hotelling_t2(X_shift, X_ref=X_ref, alpha=0.0027)

rate_u1 = 100.0 * float(np.mean(uni_alarm_1))
rate_u2 = 100.0 * float(np.mean(uni_alarm_2))
rate_union = 100.0 * float(np.mean(uni_union))
rate_t2 = 100.0 * float(np.mean(t2_res.out_of_control))

heading("Off-Correlation Shift Detection: Univariate Shewhart vs. Hotelling T^2")
print(f"Thickness +/-3s detection rate : {rate_u1:6.2f} %")
print(f"Modulus   +/-3s detection rate : {rate_u2:6.2f} %")
print(f"Union of two univariate charts : {rate_union:6.2f} %")
print(f"Hotelling T^2 (alpha = 0.0027) : {rate_t2:6.2f} % (UCL = {t2_res.ucl:.3f})")

assert rate_union < 25.0
assert rate_t2 > 99.5

fig, (ax1, ax2) = plotting.figure(1, 2)
sub = slice(0, 350)
ax1.scatter(X_ref[sub, 0], X_ref[sub, 1], s=11, alpha=0.45, color=plotting.COLORS["cobalt"], label="In-control film")
ax1.scatter(X_shift[sub, 0], X_shift[sub, 1], s=11, alpha=0.55, color=plotting.COLORS["crimson"], label="Off-correlation shift")

# Draw univariate +/-3s acceptance box and Hotelling T^2 control ellipse
box_x = [x_bar[0] - 3 * s_ref[0], x_bar[0] + 3 * s_ref[0], x_bar[0] + 3 * s_ref[0], x_bar[0] - 3 * s_ref[0], x_bar[0] - 3 * s_ref[0]]
box_y = [x_bar[1] - 3 * s_ref[1], x_bar[1] - 3 * s_ref[1], x_bar[1] + 3 * s_ref[1], x_bar[1] + 3 * s_ref[1], x_bar[1] - 3 * s_ref[1]]
ax1.plot(box_x, box_y, "--", color=plotting.COLORS["ink"], lw=1.2, label=r"Univariate $\pm 3s$ box")

eigvals, eigvecs = np.linalg.eigh(t2_res.cov)
ang = np.linspace(0.0, 2.0 * np.pi, 240)
circle = np.vstack([np.cos(ang), np.sin(ang)])
ellipse = x_bar[:, None] + eigvecs @ (np.sqrt(t2_res.ucl * eigvals)[:, None] * circle)
ax1.plot(ellipse[0], ellipse[1], "-", color=plotting.COLORS["indigo"], lw=1.6, label=r"Hotelling $T^2$ ellipse")
ax1.set_xlabel(r"Film thickness ($\mu\mathrm{m}$)")
ax1.set_ylabel("Tensile modulus (MPa)")
ax1.set_xlim(42.2, 61.8)
ax1.set_ylim(1640.0, 2900.0)
ax1.legend(loc="lower right", fontsize=7.6)
plotting.panel_label(ax1, "(a)", "Geometry of correlation breakdown")

labels = ["Thickness\n3-sigma", "Modulus\n3-sigma", "Univariate\nunion", "Hotelling\n$T^2$"]
rates = [rate_u1, rate_u2, rate_union, rate_t2]
bar_cols = [plotting.COLORS["cerulean"], plotting.COLORS["cerulean"], plotting.COLORS["coral"], plotting.COLORS["crimson"]]
ax2.bar(np.arange(4), rates, color=bar_cols, width=0.58)
ax2.set_xticks(np.arange(4))
ax2.set_xticklabels(labels)
ax2.set_ylabel("Shift detection rate (%)")
ax2.set_ylim(0.0, 108.0)
plotting.panel_label(ax2, "(b)", "Power on (+1.8s, -1.8s) shift")
plt.show()'''
            ),
            md(
                "**How to Read the Figure:** Panel (a) plots 350 baseline polymer-film rolls (cobalt dots) "
                "inside the tilted Hotelling $T^2$ ellipse (solid indigo contour) alongside 350 off-correlation "
                "upset rolls shifted by $(+1.8\\sigma_1, -1.8\\sigma_2)$ (crimson dots): nearly the entire "
                "crimson cloud hides inside the dashed univariate $\\pm 3s$ acceptance rectangle while sitting "
                "far outside the narrow minor axis of the $T^2$ ellipse. Panel (b) compares shift-detection "
                "power across 10 000 simulated rolls, contrasting single-chart power below $13$ % and combined "
                "univariate power of $23.2$ % against $99.9$ % detection on Hotelling's $T^2$ chart.\n\n"
                "**Engineering Takeaway:**\n\n"
                "Separate univariate charts miss more than three out of four defective film rolls, catching only "
                "$23.2$ % jointly because $+1.8\\sigma$ and ${-1.8}\\sigma$ sit well inside each marginal "
                "$\\pm 3\\sigma$ band. Along the narrow minor axis of the $\\rho = 0.85$ correlation ellipse, "
                "however, that same shift represents a $6.57$ unit Mahalanobis excursion where $\\delta_M^2 = 43.2$, "
                "allowing Hotelling's $T^2$ to flag $99.93$ % of off-spec rolls immediately."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "When a new $p$ channel extruder grade starts up with only $m = 25$ Phase I baseline runs for "
                "$p = 6$ sensors, the sample covariance matrix $\\mathbf{S}$ has just $m - 1 = 24$ degrees of "
                "freedom, and its inverse $\\mathbf{S}^{-1}$ fluctuates substantially across calibration datasets. "
                "As a result, Phase II $T^2$ on an independent future vector $\\mathbf{x}\\mathstrut_{\\mathrm{new}}$ follows "
                "Tracy, Young, and Mason's scaled $F_{p, m - p}$ distribution rather than the large-sample "
                "$\\chi^2_p$ limit:\n\n"
                "$$\n"
                "\\mathrm{UCL}_{F} = \\frac{p(m + 1)(m - 1)}{m(m - p)} F_{p, m - p, 1 - \\alpha},\n"
                "\\qquad\n"
                "\\mathrm{UCL}_{\\chi^2} = \\chi^2_{p, 1 - \\alpha}\n"
                "$$\n\n"
                "We compute both cutoffs at $\\alpha = 0.0027$ for $(m = 25, p = 6)$, evaluate the exact analytical "
                "false-alarm probability of the naive $\\chi^2_6$ cutoff under the true $F_{6, 19}$ law, and verify "
                "both false-alarm rates empirically across 1500 independent baseline-and-monitoring Monte Carlo "
                "experiments calling `mspc.hotelling_t2`."
            ),
            code(
                r'''m_base = 25
p_dim = 6
alpha_nom = 0.0027

scale_tym = (p_dim * (m_base + 1) * (m_base - 1)) / float(m_base * (m_base - p_dim))
ucl_chi2 = float(stats.chi2.ppf(1.0 - alpha_nom, df=p_dim))
ucl_tym = float(scale_tym * stats.f.ppf(1.0 - alpha_nom, p_dim, m_base - p_dim))
exact_chi2_far = float(stats.f.sf(ucl_chi2 / scale_tym, p_dim, m_base - p_dim))

rng_tym = np.random.default_rng(202605)
n_trials = 1500
n_future_per_trial = 40
chi2_alarms = 0
tym_alarms = 0

for _ in range(n_trials):
    X_cal = rng_tym.standard_normal((m_base, p_dim))
    X_fut = rng_tym.standard_normal((n_future_per_trial, p_dim))
    res_p2 = mspc.hotelling_t2(X_fut, X_ref=X_cal, alpha=alpha_nom)
    chi2_alarms += int(np.sum(res_p2.t2 > ucl_chi2))
    tym_alarms += int(np.sum(res_p2.out_of_control))

tot_pts = n_trials * n_future_per_trial
emp_chi2_far = chi2_alarms / float(tot_pts)
emp_tym_far = tym_alarms / float(tot_pts)

heading("Small-Baseline Phase II Hotelling T^2 Cutoffs (m = 25, p = 6, alpha = 0.0027)")
print(f"Naive asymptotic chi2_6 UCL     = {ucl_chi2:7.3f}")
print(f"Exact Tracy-Young-Mason F UCL   = {ucl_tym:7.3f}")
print(f"Analytical FAR of naive chi2_6  = {100.0 * exact_chi2_far:6.3f} % ({exact_chi2_far / alpha_nom:.1f}x nominal)")
print(f"Monte Carlo FAR (naive chi2_6)  = {100.0 * emp_chi2_far:6.3f} %")
print(f"Monte Carlo FAR (exact TYM F)   = {100.0 * emp_tym_far:6.3f} % (nominal {100.0 * alpha_nom:.3f} %)")

assert np.isclose(res_p2.ucl, ucl_tym, rtol=1e-12)
assert emp_chi2_far > 10.0 * alpha_nom
assert abs(emp_tym_far - alpha_nom) < 0.001'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "With only $m = 25$ baseline runs for $p = 6$ extruder channels, using the textbook asymptotic "
                "cutoff $\\chi^2_{6, 0.9973} = 20.06$ instead of the exact Tracy–Young–Mason cutoff "
                "$\\mathrm{UCL}\\mathstrut_F = 40.59$ inflates the Phase II false-alarm rate more than twenty-fold "
                "(from $0.27$ % to $5.58$ %, or roughly one false alarm every 18 samples instead of every 370). "
                "Always use the exact $F_{p, m - p}$ limit whenever baseline run count $m$ is less than roughly $20 p$."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Hotelling's $T^2$ uses only the single latest observation, making it insensitive to gradual "
                "drift such as catalyst deactivation or slow die fouling. Lowry's Multivariate EWMA smooths "
                "centered observations recursively with weight $\\lambda \\in (0, 1]$ starting from "
                "$\\mathbf{z}\\mathstrut_0 = \\mathbf{0}$, and scales the covariance matrix $\\mathbf{S}$ by the "
                "exact finite-sample geometric sum $c_i$ so early startup points have properly tightened variance:\n\n"
                "$$\n"
                "\\mathbf{z}\\mathstrut_i = \\lambda (\\mathbf{x}\\mathstrut_i - \\bar{\\mathbf{x}})\n"
                "{}+ (1 - \\lambda)\\mathbf{z}\\mathstrut_{i-1}\n"
                "$$\n\n"
                "$$\n"
                "c_i = \\frac{\\lambda}{2 - \\lambda}\\left[1 - (1 - \\lambda)^{2i}\\right],\n"
                "\\qquad\n"
                "T_{\\mathrm{MEWMA}, i}^2 = \\frac{1}{c_i} \\mathbf{z}\\mathstrut_i^{\\mathsf{T}}\n"
                "\\mathbf{S}^{-1} \\mathbf{z}\\mathstrut_i\n"
                "$$\n\n"
                "We implement this exact recursion in plain NumPy on a 4-channel stream calibrated against "
                "an in-control reference matrix `X_ref` and verify machine-precision agreement with `mspc.mewma`."
            ),
            code(
                r'''rng_ew = np.random.default_rng(202606)
m_ref, n_mon, p_ch = 120, 60, 4
lam = 0.2

A_mix = np.array(
    [
        [1.0, 0.4, 0.2, 0.0],
        [0.4, 1.2, 0.5, 0.2],
        [0.2, 0.5, 0.9, 0.3],
        [0.0, 0.2, 0.3, 1.1],
    ]
)
X_ref_ew = rng_ew.standard_normal((m_ref, p_ch)) @ A_mix.T
X_mon_ew = rng_ew.standard_normal((n_mon, p_ch)) @ A_mix.T
X_mon_ew[30:] += np.array([0.8, -0.6, 0.5, 0.0])  # sustained moderate multivariate shift

# Plain-NumPy Lowry MEWMA implementation
mu_ref = np.mean(X_ref_ew, axis=0)
Xc_ref = X_ref_ew - mu_ref
S_ref = (Xc_ref.T @ Xc_ref) / float(m_ref - 1)
S_inv = np.linalg.inv(S_ref)

Z_manual = np.zeros((n_mon, p_ch), dtype=float)
z_prev = np.zeros(p_ch, dtype=float)
for i in range(n_mon):
    z_prev = lam * (X_mon_ew[i] - mu_ref) + (1.0 - lam) * z_prev
    Z_manual[i] = z_prev

idx_1 = np.arange(1, n_mon + 1, dtype=float)
c_vec = (lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2.0 * idx_1))
t2_manual = np.einsum("ij,jk,ik->i", Z_manual, S_inv, Z_manual) / c_vec

mewma_pkg = mspc.mewma(X_mon_ew, X_ref=X_ref_ew, lam=lam, alpha=0.0027)

heading("Plain-NumPy Lowry MEWMA vs. mspc.mewma Verification")
print(f"Max |Z_manual - mewma.Z|     = {np.max(np.abs(Z_manual - mewma_pkg.Z)):.3e}")
print(f"Max |T2_manual - mewma.t2|   = {np.max(np.abs(t2_manual - mewma_pkg.t2)):.3e}")
print(f"Startup c_1 vs asymptotic c  = {c_vec[0]:.5f} vs {lam / (2.0 - lam):.5f}")
print(f"Alarms before / after shift  = {int(np.sum(mewma_pkg.out_of_control[:30]))} / {int(np.sum(mewma_pkg.out_of_control[30:]))}")

assert np.allclose(Z_manual, mewma_pkg.Z, rtol=1e-12, atol=1e-13)
assert np.allclose(t2_manual, mewma_pkg.t2, rtol=1e-11, atol=1e-12)
assert int(np.sum(mewma_pkg.out_of_control[30:])) >= 20'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "At the very first online reading at step $i = 1$, the exact factor $c_1 = \\lambda^2 = 0.04$ is nearly "
                "three times smaller than the asymptotic variance factor $\\lambda / (2 - \\lambda) = 1/9 \\approx 0.1111$; "
                "omitting the finite-sample term $[1 - (1 - \\lambda)^{2i}]$ makes the chart blind during startup "
                "after every grade change. With exact $c_i$ scaling, our plain-NumPy recursion reproduces "
                "`mspc.mewma` to $10^{-13}$ and rapidly detects the sustained multi-channel drift after sample 30."
            ),
        ],
    ],
}

# ---------------------------------------------------------------------------
# 03 · PCA Latent-Space Monitoring (T2 + Q) and Sensor Fault Isolation
# ---------------------------------------------------------------------------
SOLUTIONS_01_08["03_pca_fault_diagnosis"] = {
    "title": "03 · PCA Latent-Space Monitoring (T2 + Q) and Sensor Fault Isolation",
    "imports": [
        "from scipy import stats",
        "from engstat_adv import datasets, mspc, viz",
    ],
    "setup": (
        'ext_data = datasets.load("extruder_mspc")\n'
        "SENSOR_NAMES = [\n"
        '    "T_zone1_c",\n'
        '    "T_zone2_c",\n'
        '    "T_zone3_c",\n'
        '    "T_melt_c",\n'
        '    "screw_rpm",\n'
        '    "torque_nm",\n'
        '    "die_pressure_mpa",\n'
        '    "slit_eta_pas",\n'
        "]\n"
        "X_all = np.column_stack([ext_data[col] for col in SENSOR_NAMES])\n"
        "X_norm = X_all[:160]\n"
        "X_clog = X_all[160:190]\n"
        "X_tc3 = X_all[190:220]"
    ),
    "answers": [
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "An 8-sensor single-screw polymer melt extruder is governed by $a = 3$ physical degrees of "
                "freedom (screw throughput, barrel thermal level, and feed molecular weight), confining normal "
                "standardized telemetry vectors $\\mathbf{z}\\mathstrut_i$ to a 3D principal subspace spanned by "
                "$\\mathbf{P} \\in \\mathbb{R}^{8 \\times 3}$. Decomposing each observation into its in-model "
                "score vector $\\mathbf{t}\\mathstrut_i = \\mathbf{P}^{\\mathsf{T}} \\mathbf{z}\\mathstrut_i$ and "
                "orthogonal residual $\\mathbf{e}\\mathstrut_i = (\\mathbf{I} - \\mathbf{P}\\mathbf{P}^{\\mathsf{T}})\\mathbf{z}\\mathstrut_i$ "
                "separates large excursions along normal operating directions captured by $T^2$ from faults that "
                "break physical cross-sensor balances captured by $Q$ (SPE):\n\n"
                "$$\n"
                "T_i^2 = \\sum_{r=1}^{a} \\frac{t_{i,r}^2}{\\lambda_r},\n"
                "\\qquad\n"
                "Q_i = \\lVert \\mathbf{z}\\mathstrut_i - \\mathbf{P}\\mathbf{P}^{\\mathsf{T}}\\mathbf{z}\\mathstrut_i \\rVert_2^2\n"
                "$$\n\n"
                "We fit a 3-component PCA model (`mspc.pca_monitor`) to the 160 normal extruder runs at "
                "$\\alpha = 0.01$, evaluate all 220 runs, compare $T^2$ and $Q$ alarm rates across the 30 "
                "screen-pack clogging runs and 30 Zone-3 thermocouple drift runs, and plot both charts."
            ),
            code(
                r'''pca_mod = mspc.pca_monitor(X_norm, n_components=3, alpha=0.01, standardize=True)
eval_all = pca_mod.evaluate(X_all)

reg_slices = {
    "Normal baseline (1-160)": slice(0, 160),
    "Screen-pack clog (161-190)": slice(160, 190),
    "Zone-3 TC drift (191-220)": slice(190, 220),
}

heading("3-PC Extruder Monitoring: In-Model T^2 vs. Residual Q Alarm Rates")
print(f"Explained variance (3 PCs) = {100.0 * float(np.sum(pca_mod.explained_variance_ratio)):.2f} %")
print(f"Control limits (alpha=0.01): T^2 UCL = {pca_mod.t2_ucl:.3f}, Q UCL = {pca_mod.q_ucl:.3f}\n")
print(f"{'Regime':<28s} | {'T^2 Alarms (%)':>15s} | {'Q (SPE) Alarms (%)':>19s}")
print("-" * 68)
for name, sl in reg_slices.items():
    r_t2 = 100.0 * float(np.mean(eval_all.out_of_control_t2[sl]))
    r_q = 100.0 * float(np.mean(eval_all.out_of_control_q[sl]))
    print(f"{name:<28s} | {r_t2:15.1f} | {r_q:19.1f}")

clog_q_rate = float(np.mean(eval_all.out_of_control_q[160:190]))
clog_late_q_rate = float(np.mean(eval_all.out_of_control_q[175:190]))
tc3_q_rate = float(np.mean(eval_all.out_of_control_q[190:220]))
tc3_t2_rate = float(np.mean(eval_all.out_of_control_t2[190:220]))
print(f"Developed screen-clog Q alarm rate (runs 176-190) = {100.0 * clog_late_q_rate:.1f} %")
assert clog_q_rate > 0.50 and clog_late_q_rate >= 0.80
assert tc3_q_rate == 1.0 and tc3_t2_rate == 0.0

fig, (ax1, ax2) = plotting.figure(1, 2)
viz.plot_t2_spe(eval_all, ax_t2=ax1, ax_q=ax2)
for ax in (ax1, ax2):
    ax.axvline(160.5, color=plotting.COLORS["muted"], ls=":", lw=1.1)
    ax.axvline(190.5, color=plotting.COLORS["muted"], ls=":", lw=1.1)
ax1.set_ylim(0.0, 16.5)
ax2.set_yscale("log")
ax2.set_ylim(8e-3, 6.5)
plotting.panel_label(ax1, "(a)", r"Latent-subspace Hotelling $T^2$")
plotting.panel_label(ax2, "(b)", r"Residual $Q$ (SPE) fault detector")
plt.show()'''
            ),
            md(
                "**How to Read the Figure:** Panel (a) traces the 3-component latent-subspace Hotelling $T^2$ "
                "statistic across all 220 extruder runs (dotted vertical dividers mark screen-pack clogging at "
                "run 161 and Zone-3 thermocouple drift at run 191), staying below $\\mathrm{UCL} = 11.95$ across "
                "both fault regimes. Panel (b) plots the orthogonal residual $Q$ (SPE) on a logarithmic axis: "
                "$Q$ remains quiet below $Q_{\\mathrm{UCL}} = 0.303$ throughout runs 1–160, ramps steadily above "
                "the dashed crimson limit during progressive screen clogging (runs 161–190), and jumps immediately "
                "above $1.0$ across every Zone-3 thermocouple drift run (runs 191–220).\n\n"
                "**Engineering Takeaway:**\n\n"
                "Three principal components capture $98.8$ % of normal 8-sensor extruder variance, leaving a "
                "tight residual threshold $Q_{\\mathrm{UCL}} = 0.303$. Because both progressive screen-pack clogging "
                "(die pressure and torque ramping up without a throughput or viscosity shift) and Zone-3 thermocouple "
                "drift act orthogonal to the normal operating subspace, in-model $T^2$ misses both faults with "
                "0.0 % alarms, whereas residual $Q$ flags $53.3$ % of the progressive clogging ramp (exceeding "
                "80 % on the second half of the ramp, runs 176 to 190) and $100.0$ % of the thermocouple drift runs."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "When residual $Q$ alarms, operators must distinguish a genuine mechanical upset (such as a "
                "clogged breaker plate requiring a line stop) from a single drifting thermocouple that can be "
                "compensated online. Dunia and Qin's single-sensor reconstruction slides each candidate sensor "
                "$j \\in \\{0, \\dots, p - 1\\}$ along its coordinate axis $\\boldsymbol{\\xi}\\mathstrut_j$ to find "
                "the standardized offset $\\hat f_j$ that minimizes residual $Q$ in closed form:\n\n"
                "$$\n"
                "\\hat f_j = \\frac{e_j}{\\tilde C_{jj}},\n"
                "\\qquad\n"
                "Q_{\\mathrm{rec}, j} = Q - \\frac{e_j^2}{\\tilde C_{jj}},\n"
                "\\qquad\n"
                "\\tilde{\\mathbf{C}} = \\mathbf{I}_p - \\mathbf{P}\\mathbf{P}^{\\mathsf{T}}\n"
                "$$\n\n"
                "We apply `pca_mod.isolate_sensor_fault` to every one of the 30 Zone-3 thermocouple drift "
                "observations (`X_tc3`), verify that sensor index `2` (`T_zone3_c`) minimizes reconstructed $Q$ "
                "on all 30 runs and restores $Q_{\\mathrm{rec}}$ below `q_ucl`, and compare the estimated physical "
                "drift magnitude against the true $+3.6$ $^\\circ\\mathrm{C}$ offset."
            ),
            code(
                r'''pca_mod = mspc.pca_monitor(X_norm, n_components=3, alpha=0.01, standardize=True)

best_sensors = []
est_drifts = []
q_before = []
q_after = []

for x_obs in X_tc3:
    iso = pca_mod.isolate_sensor_fault(x_obs)
    best_sensors.append(iso.best_sensor)
    est_drifts.append(iso.fault_magnitude)
    q_before.append(iso.q_original)
    q_after.append(float(iso.q_reconstructed[iso.best_sensor]))

best_sensors_arr = np.asarray(best_sensors, dtype=int)
est_drifts_arr = np.asarray(est_drifts, dtype=float)
q_after_arr = np.asarray(q_after, dtype=float)

mean_drift = float(np.mean(est_drifts_arr))
sd_drift = float(np.std(est_drifts_arr, ddof=1))

heading("Single-Sensor Subspace Reconstruction Across 30 Zone-3 TC Drift Runs")
print(f"Runs isolating index 2 (T_zone3_c) : {int(np.sum(best_sensors_arr == 2))} / {X_tc3.shape[0]}")
print(f"Mean original Q -> reconstructed Q : {np.mean(q_before):.3f} -> {np.mean(q_after_arr):.3f} (UCL = {pca_mod.q_ucl:.3f})")
print(f"Runs restored below Q UCL          : {int(np.sum(q_after_arr <= pca_mod.q_ucl))} / {X_tc3.shape[0]}")
print(f"Estimated drift magnitude          : {mean_drift:+.3f} +/- {sd_drift:.3f} degC (true +3.600 degC)")

assert np.all(best_sensors_arr == 2)
assert abs(mean_drift - 3.6) < 0.25
assert int(np.sum(q_after_arr <= pca_mod.q_ucl)) >= 28'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "Because barrel Zones 1, 2, 3 and melt-exit temperature are tightly coupled along the thermal "
                "latent factor, projecting out sensor 2 (`T_zone3_c`) collapses mean $Q$ from $1.76$ back "
                "down to normal background noise near $0.079 < 0.303$ on all 30 runs while recovering the "
                "true $+3.6$ $^\\circ\\mathrm{C}$ bias within $0.04$ $^\\circ\\mathrm{C}$. Plant engineers can "
                "therefore schedule thermocouple replacement at the next planned die change rather than "
                "shutting down an otherwise healthy extrusion line."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Under normal operation, the squared prediction error $Q = \\sum_{r=a+1}^{p} t_r^2$ is a weighted "
                "sum of $(p - a)$ independent $\\chi^2_1$ variables weighted by the unretained correlation "
                "eigenvalues $\\lambda_{a+1}, \\dots, \\lambda_p$. Jackson and Mudholkar's power transformation "
                "matches the first three cumulants $\\theta_k = \\sum_{r=a+1}^{p} \\lambda_r^k$ for $k = 1, 2, 3$ "
                "to a standard normal quantile $c_{\\alpha} = \\Phi^{-1}(1 - \\alpha)$:\n\n"
                "$$\n"
                "h_0 = 1 - \\frac{2\\theta_1\\theta_3}{3\\theta_2^2}\n"
                "$$\n\n"
                "$$\n"
                "Q_{\\alpha} = \\theta_1 \\left[1 + \\frac{c_{\\alpha}\\sqrt{2\\theta_2 h_0^2}}{\\theta_1}\n"
                "{}+ \\frac{\\theta_2 h_0 (h_0 - 1)}{\\theta_1^2}\\right]^{1 / h_0}\n"
                "$$\n\n"
                "We compute the sample correlation eigenvalues of `X_norm` in plain NumPy, evaluate "
                "$(\\theta_1, \\theta_2, \\theta_3, h_0)$ and $Q_{\\alpha}$ for $a = 3$ and $\\alpha = 0.01$, "
                "and verify exact agreement with `pca_mod.q_ucl`."
            ),
            code(
                r'''a_keep = 3
alpha_q = 0.01
m_norm = X_norm.shape[0]

# Plain-NumPy standardization and residual eigenvalue extraction
mu_n = np.mean(X_norm, axis=0)
sd_n = np.std(X_norm - mu_n, axis=0, ddof=1)
Z_norm = (X_norm - mu_n) / sd_n
R_corr = (Z_norm.T @ Z_norm) / float(m_norm - 1)

all_eigs = np.linalg.eigvalsh(R_corr)[::-1]
res_eigs = all_eigs[a_keep:]

theta1 = float(np.sum(res_eigs))
theta2 = float(np.sum(res_eigs**2))
theta3 = float(np.sum(res_eigs**3))
h0 = 1.0 - (2.0 * theta1 * theta3) / (3.0 * theta2**2)
c_alpha = float(stats.norm.ppf(1.0 - alpha_q))

q_ucl_manual = theta1 * (
    1.0
    + (c_alpha * np.sqrt(2.0 * theta2 * h0**2)) / theta1
    + (theta2 * h0 * (h0 - 1.0)) / (theta1**2)
) ** (1.0 / h0)

pca_mod = mspc.pca_monitor(X_norm, n_components=a_keep, alpha=alpha_q, standardize=True)

heading("Plain-NumPy Jackson-Mudholkar Q_alpha vs. PCAMonitorModel.q_ucl")
print(f"Residual eigenvalues (r = 4..8) : {np.array2string(res_eigs, precision=5)}")
print(f"Moments theta_1, theta_2, theta_3 : {theta1:.6f}, {theta2:.6f}, {theta3:.6f}")
print(f"Power exponent h_0                : {h0:.6f}")
print(f"Manual Q_alpha                    : {q_ucl_manual:.10f}")
print(f"Package pca_mod.q_ucl             : {pca_mod.q_ucl:.10f}")

assert np.allclose(all_eigs[:a_keep], pca_mod.eigenvalues, rtol=1e-12)
assert np.isclose(q_ucl_manual, pca_mod.q_ucl, rtol=1e-12, atol=1e-14)'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "Because the five residual extruder eigenvalues span nearly an order of magnitude (reflecting "
                "unequal sensor noise between die-pressure transducers, thermocouples, and inline slit rheometry), "
                "an unscaled $\\chi^2_{p-a}$ cutoff would be wildly miscalibrated. Matching the three eigenvalue "
                "power sums $(\\theta_1, \\theta_2, \\theta_3)$ adjusts automatically for unequal residual sensor "
                "variances and matches `PCAMonitorModel.q_ucl` to machine precision."
            ),
        ],
    ],
}

# ---------------------------------------------------------------------------
# 04 · Rheological Profile Monitoring and Change-Point Detection
# ---------------------------------------------------------------------------
SOLUTIONS_01_08["04_profiles_and_changepoints"] = {
    "title": "04 · Rheological Profile Monitoring and Change-Point Detection",
    "imports": [
        "from engstat_adv import changepoint, datasets",
    ],
    "setup": "",
    "answers": [
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Quality control of a polymer dispersion cannot rely on a single-point Brookfield viscosity check: "
                "a shift in weight-average molecular weight $M_w$ raises the low-shear Newtonian plateau $\\eta_0$, "
                "whereas broadening the molecular-weight distribution alters the shear-thinning curvature and "
                "power-law slope without shifting $\\eta_0$. Transforming the 12-point sweep into log-log "
                "coordinates $x_l = \\log_{10} \\dot\\gamma_l$ and $y_{i,l} = \\log_{10} \\eta_{i,l}$ allows an "
                "orthonormal quadratic Legendre-QR basis with $p = 3$ terms (level, slope, and onset curvature) to "
                "summarize each batch curve cleanly:\n\n"
                "$$\n"
                "\\mathbf{c}\\mathstrut_i = \\mathbf{B}^{\\mathsf{T}} \\mathbf{y}\\mathstrut_i,\n"
                "\\qquad\n"
                "T_{\\mathrm{coef}, i}^2 = (\\mathbf{c}\\mathstrut_i - \\bar{\\mathbf{c}})\\mathstrut^{\\mathsf{T}}\n"
                "\\mathbf{S}_{\\mathbf{c}}^{-1} (\\mathbf{c}\\mathstrut_i - \\bar{\\mathbf{c}})\n"
                "$$\n\n"
                "We reshape `carreau_flow_profiles` into 28 batch rows by 12 shear rates, run "
                "`changepoint.profile_monitor` using batches `1`–`22` (`slice(0, 22)`) as the Phase II baseline, "
                "verify that all 6 shifted batches (`23`–`28`) trigger alarms, and plot the flow curves alongside "
                "the profile $T^2$ chart."
            ),
            code(
                r'''cy = datasets.load("carreau_flow_profiles")
n_batches = 28
k_pts = 12

gdot = cy["shear_rate_s_inv"][:k_pts]
eta_mat = cy["viscosity_pas"].reshape(n_batches, k_pts)
status_per_batch = cy["status"][::k_pts]

x_log = np.log10(gdot)
Y_log = np.log10(eta_mat)

prof_res = changepoint.profile_monitor(
    x_log,
    Y_log,
    baseline_idx=slice(0, 22),
    degree=2,
    alpha=0.005,
)

heading("Carreau-Yasuda Flow-Curve Profile Monitoring (22 Baseline + 6 Shifted Batches)")
print(f"Phase II coefficient T^2 UCL = {prof_res.coef_ucl:.3f}, Residual MSE UCL = {prof_res.mse_ucl:.5f}")
print(f"In-control alarms (batches 1-22) : {int(np.sum(prof_res.out_of_control[:22]))} / 22")
print(f"Shifted alarms    (batches 23-28): {int(np.sum(prof_res.out_of_control[22:]))} / 6\n")
for b in range(22, n_batches):
    print(
        f"Batch {b + 1:2d} ({status_per_batch[b]:<15s}): "
        f"coef T^2 = {prof_res.coef_t2[b]:7.2f}, MSE = {prof_res.mse[b]:.5f}, alarm = {bool(prof_res.out_of_control[b])}"
    )

assert int(np.sum(prof_res.out_of_control[:22])) == 0
assert np.all(prof_res.out_of_control[22:])
assert np.all(prof_res.out_of_control_t2[22:])

fig, (ax1, ax2) = plotting.figure(1, 2)
for b in range(22):
    lbl = "In-control (1-22)" if b == 0 else None
    ax1.loglog(gdot, eta_mat[b], "-", color=plotting.COLORS["sky"], lw=1.0, alpha=0.75, label=lbl)
for b in range(22, 25):
    lbl = "High-Mw shift (23-25)" if b == 22 else None
    ax1.loglog(gdot, eta_mat[b], "o-", color=plotting.COLORS["cobalt"], ms=3.4, lw=1.35, label=lbl)
for b in range(25, 28):
    lbl = "Broad-MWD shift (26-28)" if b == 25 else None
    ax1.loglog(gdot, eta_mat[b], "s--", color=plotting.COLORS["crimson"], ms=3.4, lw=1.35, label=lbl)
ax1.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s}^{-1}$)")
ax1.set_ylabel(r"Steady-shear viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1.legend(loc="lower left", fontsize=7.8)
plotting.panel_label(ax1, "(a)", "Batch Carreau-Yasuda flow curves")

batch_idx = np.arange(1, n_batches + 1)
ax2.plot(batch_idx, prof_res.coef_t2, "o-", color=plotting.COLORS["cobalt"], ms=4.5, label=r"Profile $T^2$")
ax2.plot(
    batch_idx[prof_res.out_of_control_t2],
    prof_res.coef_t2[prof_res.out_of_control_t2],
    "o",
    color=plotting.COLORS["crimson"],
    ms=5.8,
    label="Out-of-control batch",
)
ax2.axhline(prof_res.coef_ucl, color=plotting.COLORS["crimson"], ls="--", lw=1.2, label="Phase II F UCL")
ax2.axvline(22.5, color=plotting.COLORS["muted"], ls=":", lw=1.1)
ax2.set_yscale("log")
ax2.set_xlabel("Dispersion batch number (-)")
ax2.set_ylabel(r"Basis coefficient $T^2$ (-)")
ax2.legend(loc="upper left", fontsize=7.8)
plotting.panel_label(ax2, "(b)", r"Orthonormal basis $T^2$ chart")
plt.show()'''
            ),
            md(
                "**How to Read the Figure:** Panel (a) overlays all 28 steady-shear Carreau–Yasuda viscosity "
                "curves $\\eta(\\dot\\gamma)$ on log-log axes: batches 23–25 (cobalt circles, elevated $M_w$ grade) "
                "lift the low-shear plateau while converging onto the pale-sky baseline bundle at high shear, "
                "whereas batches 26–28 (crimson squares, broadened MWD) match the baseline low-shear plateau "
                "while diverging upward at high shear rates. Panel (b) plots the quadratic Legendre–QR profile "
                "coefficient $T^2$ on a logarithmic vertical scale, holding all 22 baseline batches quietly "
                "below the dashed Phase II $F$ limit while flagging all 6 shifted batches (crimson circles) by "
                "nearly an order of magnitude.\n\n"
                "**Engineering Takeaway:**\n\n"
                "Notice in Panel (a) that batches `26`–`28` (`broad_mwd_shift`) overlap the in-control bundle "
                "near $\\dot\\gamma = 0.05$ $\\mathrm{s}^{-1}$, so a low-shear zero-shear viscosity spec would pass "
                "all three defective batches into coating production where high-shear die streaking occurs. "
                "Projecting the entire $\\log_{10} \\eta(\\dot\\gamma)$ profile onto orthonormal Legendre modes "
                "drives $T^2 \\ge 119.8$ against $\\mathrm{UCL} = 20.51$, catching all six molecular-weight and "
                "polydispersity excursions with zero baseline false alarms."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "In offline segmentation of a fixed-bed catalytic reactor pressure-drop log $y_{1:N}$ of length "
                "$N$, adding a change-point always reduces within-segment sum of squared errors, so we penalize "
                "each split by a complexity cost $\\beta_{\\mathrm{pen}} = c \\ln N$ (in noise-standardized units):\n\n"
                "$$\n"
                "\\min_{m, \\boldsymbol{\\tau}} \\left\\{\\sum_{j=0}^{m}\n"
                "\\frac{1}{\\hat\\sigma^2} \\sum_{t=\\tau_j + 1}^{\\tau_{j+1}} (y_t - \\bar y_j)^2\n"
                "{}+ m \\beta_{\\mathrm{pen}}\\right\\},\n"
                "\\qquad\n"
                "\\beta_{\\mathrm{BIC}} = 2 \\ln N\n"
                "$$\n\n"
                "Because each new mean-shift regime introduces two effective degrees of freedom (the segment "
                "location plus its mean), `penalty='bic'` corresponds to $c = 2$. We simulate a 3-regime "
                "$N = 240$ pressure-drop stream with true step jumps at indices `80` and `165` (due to catalyst "
                "fines settling and partial bed coking) and sweep $c \\in \\{0.5, 1.0, 1.5, 2.0, 3.0, 4.0\\}$."
            ),
            code(
                r'''rng_cp = np.random.default_rng(202607)
n_log = 240
true_cps = [80, 165]
sigma_dp = 0.45

dp_kpa = np.empty(n_log, dtype=float)
dp_kpa[:80] = 42.0
dp_kpa[80:165] = 44.2
dp_kpa[165:] = 47.0
dp_kpa += rng_cp.normal(0.0, sigma_dp, size=n_log)

mult_grid = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
results_by_mult = {}

heading("PELT Penalty-Multiplier Sensitivity on 3-Regime Pressure-Drop Log (N = 240)")
print(f"{'Multiplier c':>12s} | {'Penalty c*ln(N)':>15s} | {'Count':>5s} | {'Detected Change-Points'}")
print("-" * 74)
for c_mult in mult_grid:
    pen_val = c_mult * float(np.log(n_log))
    res_p = changepoint.pelt(dp_kpa, penalty=pen_val, model="normal_mean")
    results_by_mult[c_mult] = res_p
    print(f"{c_mult:12.1f} | {pen_val:15.3f} | {len(res_p.changepoints):5d} | {res_p.changepoints}")

res_bic = changepoint.pelt(dp_kpa, penalty="bic", model="normal_mean")
print(f"\nDefault penalty='bic' (2*ln N = {res_bic.penalty_value:.3f}) -> {res_bic.changepoints}")

assert len(results_by_mult[0.5].changepoints) > len(true_cps) + 4
assert res_bic.changepoints == true_cps
assert results_by_mult[2.0].changepoints == res_bic.changepoints'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "An under-penalized threshold of $0.5 \\ln N$ mistakes ordinary pressure-transducer turbulence for "
                "dozens of regime transitions, cluttering a root-cause audit with phantom shifts. Conversely, "
                "BIC with penalty $2 \\ln N \\approx 10.96$ balances likelihood gain against model complexity to "
                "recover the exact fouling events at samples `80` and `165` without spurious fragmentation."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "To see why Killick, Fearnhead, and Eckley's PELT algorithm is an exact global optimizer rather "
                "than a greedy heuristic, we write the unpruned $O(N^2)$ dynamic-programming recursion directly. "
                "Using cumulative sums $S_1(t) = \\sum_{i=1}^t z_i$ and $S_2(t) = \\sum_{i=1}^t z_i^2$ of "
                "standardized observations $z_i = (y_i - \\bar y) / \\sigma$ evaluates any candidate segment cost "
                "$\\mathcal{C}(\\tau, t)$ in $O(1)$ arithmetic:\n\n"
                "$$\n"
                "\\mathcal{C}(\\tau, t) = \\left[S_2(t) - S_2(\\tau)\\right]\n"
                "{}- \\frac{\\left[S_1(t) - S_1(\\tau)\\right]^2}{t - \\tau}\n"
                "$$\n\n"
                "$$\n"
                "F(t) = \\min_{\\tau \\in \\mathcal{A}_t} \\left\\{F(\\tau) + \\mathcal{C}(\\tau, t)\n"
                "{}+ \\beta_{\\mathrm{pen}}\\right\\}\n"
                "$$\n\n"
                "Initializing $F(0) = -\\beta_{\\mathrm{pen}}$ cancels the penalty on the first segment so $m$ "
                "change-points incur exactly $m \\beta_{\\mathrm{pen}}$. We solve this full DP table in plain "
                "NumPy with minimum segment length `min_size = 3` and verify exact agreement on both "
                "`changepoints` and `total_cost` against `changepoint.pelt`."
            ),
            code(
                r'''rng_dp = np.random.default_rng(202608)
n_dp = 150
sigma_known = 0.50
beta_pen = 2.0 * float(np.log(n_dp))
min_sz = 3

y_seq = np.concatenate(
    [
        np.full(45, 10.0),
        np.full(55, 11.8),
        np.full(50, 9.4),
    ]
) + rng_dp.normal(0.0, sigma_known, size=n_dp)

# Plain-NumPy exact O(N^2) dynamic-programming segmentation solver
z_seq = (y_seq - np.mean(y_seq)) / sigma_known
s1 = np.concatenate(([0.0], np.cumsum(z_seq)))
s2 = np.concatenate(([0.0], np.cumsum(z_seq**2)))

F_dp = np.full(n_dp + 1, np.inf, dtype=float)
F_dp[0] = -beta_pen
back_ptr = np.zeros(n_dp + 1, dtype=int)

for t in range(min_sz, n_dp + 1):
    # Admissible split indices tau: 0 or [min_sz .. t - min_sz]
    valid_taus = [0] + list(range(min_sz, t - min_sz + 1))
    taus = np.asarray([tau for tau in valid_taus if t - tau >= min_sz], dtype=int)
    lengths = (t - taus).astype(float)
    seg_sse = (s2[t] - s2[taus]) - ((s1[t] - s1[taus]) ** 2) / lengths
    cand_costs = F_dp[taus] + seg_sse + beta_pen
    best_k = int(np.argmin(cand_costs))
    F_dp[t] = float(cand_costs[best_k])
    back_ptr[t] = int(taus[best_k])

cps_manual = []
cur = n_dp
while cur > 0:
    prev = int(back_ptr[cur])
    if prev > 0:
        cps_manual.append(prev)
    cur = prev
cps_manual.reverse()

pelt_pkg = changepoint.pelt(
    y_seq,
    penalty=beta_pen,
    min_size=min_sz,
    model="normal_mean",
    sigma=sigma_known,
)

heading("Plain-NumPy Dynamic Programming vs. Pruned changepoint.pelt")
print(f"Manual DP changepoints   : {cps_manual}")
print(f"Package PELT changepoints: {pelt_pkg.changepoints}")
print(f"Manual DP total cost     : {F_dp[n_dp]:.10f}")
print(f"Package PELT total cost  : {pelt_pkg.total_cost:.10f}")

assert cps_manual == pelt_pkg.changepoints == [45, 100]
assert np.isclose(F_dp[n_dp], pelt_pkg.total_cost, rtol=1e-12, atol=1e-12)'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "Our unpruned $O(N^2)$ dynamic program and `changepoint.pelt` return the identical global optimum "
                "(`changepoints = [45, 100]`) and match total penalized cost to 12 significant digits. PELT's "
                "inequality pruning discards provably suboptimal historical split candidates without sacrificing "
                "exactness, letting engineers segment year-long $10^5$ sample historian trends in milliseconds."
            ),
        ],
    ],
}

# ---------------------------------------------------------------------------
# 05 · Interval Censoring, Turnbull Survival & Competing Risks
# ---------------------------------------------------------------------------
SOLUTIONS_01_08["05_interval_censoring_competing_risks"] = {
    "title": "05 · Interval Censoring, Turnbull Survival & Competing Risks",
    "imports": [
        "from engstat_adv import censored",
    ],
    "setup": "",
    "answers": [
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Elastomer mechanical seals inside opaque chemical vessels cannot be observed continuously; "
                "leakage is discovered only during scheduled shutdowns every $\\Delta t = 300$ h. If a seal "
                "intact at $L_i$ is found failed at $R_i = L_i + \\Delta t$, replacing the bracket $(L_i, R_i]$ "
                "with a fake exact timestamp such as $R_i$ or $(L_i + R_i)/2$ distorts early-failure curvature, especially "
                "in the first window $(0, 300]$ where all early failures get piled onto $300$ h or $150$ h. "
                "Exact interval-censored likelihood integrates the survival drop across each bracket directly:\n\n"
                "$$\n"
                "\\ell(\\beta, \\eta) = \\sum_{i \\in \\mathcal{I}}\n"
                "\\ln\\left[\\exp\\left(-\\left(\\frac{L_i}{\\eta}\\right)^{\\beta}\\right)\n"
                "{}- \\exp\\left(-\\left(\\frac{R_i}{\\eta}\\right)^{\\beta}\\right)\\right]\n"
                "{}- \\sum_{i \\in \\mathcal{R}} \\left(\\frac{L_i}{\\eta}\\right)^{\\beta}\n"
                "$$\n\n"
                "For true Weibull parameters $\\beta = 2.6$ and $\\eta = 1200$ h where true $B_{10} = \\eta (-\\ln 0.9)^{1/\\beta} "
                "\\approx 505.0$ h, we evaluate 24 Monte Carlo replicates of $n = 200$ seals inspected every "
                "$300$ h up to $2400$ h, comparing right-endpoint substitution, midpoint substitution, and "
                "interval-censored MLE (`censored.fit_interval`)."
            ),
            code(
                r'''rng_ic = np.random.default_rng(202609)
beta_true = 2.6
eta_true = 1200.0
b10_true = eta_true * ((-np.log(0.9)) ** (1.0 / beta_true))
dt_insp = 300.0
t_max_insp = 2400.0
grid_insp = np.arange(dt_insp, t_max_insp + dt_insp, dt_insp)

n_seals = 200
n_mc = 24
est_right = np.empty((n_mc, 2))
est_mid = np.empty((n_mc, 2))
est_int = np.empty((n_mc, 2))

sample_fits = None

for r in range(n_mc):
    u = rng_ic.uniform(0.0, 1.0, size=n_seals)
    t_fail = eta_true * ((-np.log(u)) ** (1.0 / beta_true))

    idx = np.searchsorted(grid_insp, t_fail, side="left")
    survived = idx >= grid_insp.size
    lo = np.where(survived, t_max_insp, np.where(idx == 0, 0.0, grid_insp[np.minimum(idx, grid_insp.size - 1) - 1]))
    hi = np.where(survived, np.inf, grid_insp[np.minimum(idx, grid_insp.size - 1)])

    # Right-endpoint substitution: treat failed brackets (lo, hi] as exact failures at hi
    hi_right = np.where(survived, np.inf, hi)
    lo_right = np.where(survived, t_max_insp, hi)
    f_right = censored.fit_interval(lo_right, hi_right, dist="weibull")

    # Midpoint substitution: treat failed brackets (lo, hi] as exact failures at 0.5*(lo + hi)
    mid_pt = 0.5 * (lo + np.where(survived, t_max_insp, hi))
    lo_mid = np.where(survived, t_max_insp, mid_pt)
    hi_mid = np.where(survived, np.inf, mid_pt)
    f_mid = censored.fit_interval(lo_mid, hi_mid, dist="weibull")

    # Exact interval-censored likelihood
    f_int = censored.fit_interval(lo, hi, dist="weibull")

    est_right[r] = [f_right.params["beta"], f_right.b_life(10.0)]
    est_mid[r] = [f_mid.params["beta"], f_mid.b_life(10.0)]
    est_int[r] = [f_int.params["beta"], f_int.b_life(10.0)]
    if r == 0:
        sample_fits = (f_right, f_mid, f_int, censored.turnbull(lo, hi))

heading(f"Periodic Inspection Bias (n = 200 seals, dt = 300 h, {n_mc} MC trials)")
print(f"True Weibull parameters    : beta = {beta_true:.3f}, B10 = {b10_true:.1f} h")
print(f"Right-endpoint substitution: beta = {np.mean(est_right[:, 0]):.3f}, B10 = {np.mean(est_right[:, 1]):.1f} h")
print(f"Midpoint substitution      : beta = {np.mean(est_mid[:, 0]):.3f}, B10 = {np.mean(est_mid[:, 1]):.1f} h")
print(f"Exact interval-censored MLE: beta = {np.mean(est_int[:, 0]):.3f}, B10 = {np.mean(est_int[:, 1]):.1f} h")

f_r0, f_m0, f_i0, tb0 = sample_fits
print(f"Replicate-1 SE(beta)       : Midpoint = {f_m0.se['beta']:.4f} (ignores window width) vs. Interval MLE = {f_i0.se['beta']:.4f}")

b10_err_right = abs(float(np.mean(est_right[:, 1])) - b10_true)
b10_err_int = abs(float(np.mean(est_int[:, 1])) - b10_true)
beta_err_right = abs(float(np.mean(est_right[:, 0])) - beta_true)
beta_err_int = abs(float(np.mean(est_int[:, 0])) - beta_true)

assert b10_err_int < 15.0 and b10_err_right > 120.0
assert beta_err_int < 0.10 and beta_err_right > 0.30
assert f_i0.se["beta"] > f_m0.se["beta"]

t_plot = np.linspace(1.0, 2400.0, 300)
s_true = np.exp(-((t_plot / eta_true) ** beta_true))

fig, (ax1, ax2) = plotting.figure(1, 2)
ax1.plot(t_plot, s_true, "--", color=plotting.COLORS["ink"], lw=1.4, label="True Weibull S(t)")
ax1.step(tb0.time, tb0.survival, where="post", color=plotting.COLORS["sky"], lw=1.4, label="Turnbull EM")
ax1.plot(t_plot, f_i0.survival(t_plot), "-", color=plotting.COLORS["cobalt"], lw=1.6, label="Interval MLE")
ax1.plot(t_plot, f_m0.survival(t_plot), "-.", color=plotting.COLORS["coral"], lw=1.4, label="Midpoint subst.")
ax1.plot(t_plot, f_r0.survival(t_plot), ":", color=plotting.COLORS["crimson"], lw=1.6, label="Right-endpoint subst.")
ax1.set_xlabel("Operating time (h)")
ax1.set_ylabel("Seal survival probability S(t) (-)")
ax1.legend(loc="upper right", fontsize=7.6)
plotting.panel_label(ax1, "(a)", "Survival curves (replicate 1)")

methods = ["Right\nendpoint", "Midpoint\nsubst.", "Interval\nMLE"]
means_b10 = [float(np.mean(est_right[:, 1])), float(np.mean(est_mid[:, 1])), float(np.mean(est_int[:, 1]))]
sds_b10 = [float(np.std(est_right[:, 1], ddof=1)), float(np.std(est_mid[:, 1], ddof=1)), float(np.std(est_int[:, 1], ddof=1))]
cols = [plotting.COLORS["crimson"], plotting.COLORS["coral"], plotting.COLORS["cobalt"]]
ax2.bar(np.arange(3), means_b10, yerr=sds_b10, capsize=3.5, color=cols, width=0.52)
ax2.axhline(b10_true, color=plotting.COLORS["ink"], ls="--", lw=1.3, label=f"True B10 = {b10_true:.0f} h")
ax2.set_xticks(np.arange(3))
ax2.set_xticklabels(methods)
ax2.set_ylabel("Estimated B10 seal life (h)")
ax2.legend(loc="upper right", fontsize=7.8)
plotting.panel_label(ax2, "(b)", "Monte Carlo B10 bias (+/-1 SD)")
plt.show()'''
            ),
            md(
                "**How to Read the Figure:** Panel (a) compares survival curves on a single 200-seal turnaround "
                "dataset inspected every $300$ h: Turnbull's nonparametric EM staircase (pale-sky steps) and "
                "exact interval-censored Weibull MLE (solid cobalt curve) track the true Weibull survival curve "
                "(dashed charcoal) closely, whereas right-endpoint discovery substitution (dotted crimson) shifts "
                "survival artificially rightward. Panel (b) summarizes $B_{10}$ seal-life estimates with $\\pm 1$ SD "
                "error bars across 24 Monte Carlo trials against the true $505$ h dashed reference line, showing "
                "substantial upward bias under right-endpoint substitution versus unbiased recovery under "
                "interval-censored MLE.\n\n"
                "**Engineering Takeaway:**\n\n"
                "Right-endpoint substitution systematically shifts every failure to the end of its $300$ h "
                "inspection window, inflating $\\hat\\beta$ to $3.01$ and overstating $B_{10}$ seal life by "
                "$+140$ h (nearly $28$ % non-conservative error) that invites unexpected leaks before preventive "
                "replacement. Although midpoint substitution yields small point bias at moderate $\\Delta t / \\eta = 0.25$, "
                "it treats imputed midpoints as exact timestamps and understates parameter standard errors, whereas "
                "exact interval-censored likelihood propagates the full $(L_i, R_i]$ window uncertainty cleanly."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Steam-reformer catalyst tubes retire through two mutually exclusive failure modes: catalyst "
                "thermal sintering (Cause 1) or manifold weld creep (Cause 2), alongside surviving tubes right-censored "
                "at turnaround (Cause 0). Fitting a separate Kaplan–Meier curve to Cause $k$ while treating the "
                "competing cause as independent right censoring imagines a fictional plant where weld-ruptured "
                "tubes remain eligible to sinter later, inflating $1 - \\hat S_{\\mathrm{KM}, k}(t)$. The "
                "Aalen–Johansen Cumulative Incidence Function weights each cause-specific hazard jump $d_{j,k} / n_j$ "
                "by the overall all-cause survival $\\hat S(t_{j-1})$ just prior to $t_j$:\n\n"
                "$$\n"
                "\\mathrm{CIF}\\mathstrut_k(t) = \\sum_{t_j \\le t} \\hat S(t_{j-1}) \\frac{d_{j,k}}{n_j},\n"
                "\\qquad\n"
                "\\hat S(t) + \\mathrm{CIF}\\mathstrut_1(t) + \\mathrm{CIF}\\mathstrut_2(t) = 1\n"
                "$$\n\n"
                "We simulate an 80-tube dual-mode reformer dataset censored at 35 000 h and verify the "
                "exact probability-partition identity of `censored.competing_risks` versus the upward bias of "
                "naive $1 - \\hat S_{\\mathrm{KM}, k}(t)$."
            ),
            code(
                r'''rng_cr = np.random.default_rng(202610)
n_tubes = 80
t_turnaround = 35_000.0

t_sinter = 28_000.0 * ((-np.log(rng_cr.uniform(size=n_tubes))) ** (1.0 / 2.2))
t_creep = 31_000.0 * ((-np.log(rng_cr.uniform(size=n_tubes))) ** (1.0 / 3.1))

t_obs = np.minimum(np.minimum(t_sinter, t_creep), t_turnaround)
cause = np.zeros(n_tubes, dtype=int)
failed_mask = t_obs < t_turnaround
cause[failed_mask & (t_sinter <= t_creep)] = 1
cause[failed_mask & (t_creep < t_sinter)] = 2

cr_res = censored.competing_risks(t_obs, cause)

prob_sum = cr_res.overall_survival + cr_res.cif[1] + cr_res.cif[2]
naive_sum = cr_res.naive_km_incidence[1] + cr_res.naive_km_incidence[2]
true_cum_fail = 1.0 - cr_res.overall_survival

heading("Competing-Risks Reformer Tube Audit: Aalen-Johansen CIF vs. Naive 1 - KM")
print(f"Observed counts: Cause 1 (sinter) = {int(np.sum(cause == 1))}, Cause 2 (creep) = {int(np.sum(cause == 2))}, Censored = {int(np.sum(cause == 0))}")
print(f"Max |S(t) + CIF_1(t) + CIF_2(t) - 1| = {np.max(np.abs(prob_sum - 1.0)):.3e}")
print(f"At turnaround ({t_turnaround:.0f} h):")
print(f"  Overall failed fraction 1 - S(T) = {true_cum_fail[-1]:.4f}")
print(f"  CIF_1 + CIF_2                    = {(cr_res.cif[1][-1] + cr_res.cif[2][-1]):.4f} ({cr_res.cif[1][-1]:.4f} + {cr_res.cif[2][-1]:.4f})")
print(f"  Naive (1 - KM_1) + (1 - KM_2)    = {naive_sum[-1]:.4f} ({cr_res.naive_km_incidence[1][-1]:.4f} + {cr_res.naive_km_incidence[2][-1]:.4f})")

assert np.allclose(prob_sum, 1.0, atol=1e-14)
assert np.all(cr_res.naive_km_incidence[1] >= cr_res.cif[1] - 1e-14)
assert naive_sum[-1] > true_cum_fail[-1] + 0.10'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "Summing the two separate $1 - \\hat S_{\\mathrm{KM}, k}$ curves predicts more than $100$ % total "
                "failure incidence by turnaround—exceeding the true all-cause failure fraction $1 - \\hat S(T)$ "
                "by over 15 percentage points and over-ordering spare catalyst charges and weld repair kits. "
                "Aalen–Johansen CIFs conserve probability exactly so that $\\hat S + \\mathrm{CIF}\\mathstrut_1 + "
                "\\mathrm{CIF}\\mathstrut_2 = 1$ holds at every failure timestamp."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Turnbull's nonparametric estimator finds the maximum-likelihood survival step function without "
                "assuming a Weibull or lognormal shape. Given $n$ half-open inspection brackets $(L_i, R_i]$, "
                "probability mass can only concentrate on minimal candidate equivalence intervals $(q_j, p_j]$ "
                "where an ordered left endpoint $q_j \\in \\{L_i\\}$ is immediately followed by an ordered right "
                "endpoint $p_j \\in \\{R_i\\}$. Defining the inclusion matrix $A_{ij} = \\mathbb{I}[(q_j, p_j] \\subseteq (L_i, R_i]]$, "
                "the self-consistent Expectation-Maximization update reallocates each tube's $1/n$ weight "
                "proportionally across the equivalence intervals inside its observed bracket:\n\n"
                "$$\n"
                "p_j^{(t+1)} = \\frac{1}{n} \\sum_{i=1}^{n}\n"
                "\\frac{A_{ij} p_j^{(t)}}{\\sum_{l=1}^{m} A_{il} p_l^{(t)}},\n"
                "\\qquad j = 1, \\dots, m\n"
                "$$\n\n"
                "We construct the equivalence classes and matrix $\\mathbf{A}$ in plain NumPy on staggered "
                "heat-exchanger eddy-current inspection brackets and verify convergence against `censored.turnbull`."
            ),
            code(
                r'''# Staggered heat-exchanger tube eddy-current inspection intervals (thousands of hours)
lo_hx = np.array([0.0, 0.0, 4.0, 4.0, 4.0, 8.0, 8.0, 8.0, 12.0, 12.0, 16.0, 16.0, 20.0, 20.0])
hi_hx = np.array([4.0, 8.0, 8.0, 12.0, 12.0, 12.0, 16.0, 20.0, 16.0, 20.0, 20.0, np.inf, np.inf, np.inf])
n_hx = lo_hx.size

# Build candidate equivalence intervals (q_j, p_j] where '(' token precedes ']' token
tokens = sorted(
    {(float(l), 2) for l in lo_hx} | {(float(r), 1) for r in hi_hx},
    key=lambda tk: (tk[0], tk[1]),
)
eq_ints = []
for k in range(len(tokens) - 1):
    if tokens[k][1] == 2 and tokens[k + 1][1] == 1:
        eq_ints.append((tokens[k][0], tokens[k + 1][0]))
eq_arr = np.asarray(eq_ints, dtype=float)
m_eq = eq_arr.shape[0]

# Indicator matrix A[i, j] = 1 iff (q_j, p_j] lies inside (lo_i, hi_i]
A_mat = ((lo_hx[:, None] <= eq_arr[None, :, 0]) & (eq_arr[None, :, 1] <= hi_hx[:, None])).astype(float)

mass_em = np.full(m_eq, 1.0 / m_eq, dtype=float)
for _ in range(3000):
    denom = A_mat @ mass_em
    mass_next = mass_em * ((1.0 / denom) @ A_mat) / float(n_hx)
    mass_next /= np.sum(mass_next)
    if float(np.max(np.abs(mass_next - mass_em))) < 1e-11:
        mass_em = mass_next
        break
    mass_em = mass_next

tb_pkg = censored.turnbull(lo_hx, hi_hx, tol=1e-11)

heading("Plain-NumPy Turnbull EM vs. censored.turnbull on Heat-Exchanger Tubes")
print(f"{'Equivalence (q_j, p_j]':<24s} | {'Manual EM Mass':>15s} | {'Package Mass':>15s}")
print("-" * 60)
for j in range(m_eq):
    lbl = f"({eq_arr[j, 0]:.1f}, {eq_arr[j, 1]:.1f}]"
    print(f"{lbl:<24s} | {mass_em[j]:15.6f} | {tb_pkg.mass[j]:15.6f}")

assert np.array_equal(eq_arr, tb_pkg.intervals)
assert np.allclose(mass_em, tb_pkg.mass, atol=1e-7)'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "Even when heat-exchanger units follow irregular, overlapping turnaround schedules (`(0, 8]` "
                "overlapping `(4, 12]`), Turnbull's self-consistent EM loop automatically identifies the five "
                "finite 4 kh equivalence intervals (plus the right-censored tail above 20 kh) where failure "
                "probability is identifiable and matches `censored.turnbull` to seven decimal places without "
                "parametric assumptions."
            ),
        ],
    ],
}

# ---------------------------------------------------------------------------
# 06 · Accelerated Life Testing: Arrhenius Thermal & Inverse-Power-Law Models
# ---------------------------------------------------------------------------
SOLUTIONS_01_08["06_accelerated_life_testing"] = {
    "title": "06 · Accelerated Life Testing: Arrhenius Thermal & Inverse-Power-Law Models",
    "imports": [
        "from scipy import optimize",
        "from engstat_adv import alt, datasets",
    ],
    "setup": "",
    "answers": [
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Thermal oxidation and depolymerization of electrical winding insulation follow Arrhenius "
                "reaction-rate kinetics, making log-lifetime linear in inverse absolute temperature "
                "$x = 1000 / T_{\\mathrm{K}}$ under an Accelerated Failure Time (AFT) model:\n\n"
                "$$\n"
                "\\ln T = \\gamma_0 + \\gamma_1 \\left(\\frac{1000}{T_{\\mathrm{K}}}\\right) + \\sigma W,\n"
                "\\qquad\n"
                "E_a = 1000 \\, k_{\\mathrm{B}} \\gamma_1\n"
                "$$\n\n"
                "Here $W$ is standard normal for a lognormal life distribution or standard smallest-extreme-value "
                "(with Weibull shape $\\beta = 1 / \\sigma$ in log-time) for a Weibull life distribution. Notice in "
                "`nelson_insulation` that all 10 motorettes at $150$ $^\\circ\\mathrm{C}$ were right-censored at "
                "$8064$ h with zero failures, so censoring-aware MLE is essential. We fit both lognormal and "
                "Weibull Arrhenius models (`alt.fit_arrhenius`), compare AIC and $E_a$, extrapolate median and "
                "$B_{10}$ life to the $130$ $^\\circ\\mathrm{C}$ Class-B design rating, and plot the Arrhenius "
                "extrapolation."
            ),
            code(
                r'''ins = datasets.load("nelson_insulation")
hours = ins["hours"]
temp_c = ins["temp_c"]
failed = ins["failed"].astype(bool)

fit_ln = alt.fit_arrhenius(hours, temp_c, failed, dist="lognorm")
fit_wb = alt.fit_arrhenius(hours, temp_c, failed, dist="weibull")

pred_ln = fit_ln.predict_use(130.0, p=10.0, conf=0.95)
pred_wb = fit_wb.predict_use(130.0, p=10.0, conf=0.95)

heading("Nelson Class-B Motorette Insulation ALT: Lognormal vs. Weibull at 130 degC")
print(f"{'Model':<10s} | {'AIC':>8s} | {'E_a (eV)':>9s} | {'Median B50 (h)':>15s} | {'B10 (h)':>11s} | {'95% B10 CI (h)'}")
print("-" * 84)
print(
    f"{'Lognormal':<10s} | {fit_ln.aic:8.2f} | {fit_ln.activation_energy_ev:9.4f} | "
    f"{pred_ln.median_life:15.0f} | {pred_ln.b_life:11.0f} | "
    f"[{pred_ln.b_life_ci[0]:.0f}, {pred_ln.b_life_ci[1]:.0f}]"
)
print(
    f"{'Weibull':<10s} | {fit_wb.aic:8.2f} | {fit_wb.activation_energy_ev:9.4f} | "
    f"{pred_wb.median_life:15.0f} | {pred_wb.b_life:11.0f} | "
    f"[{pred_wb.b_life_ci[0]:.0f}, {pred_wb.b_life_ci[1]:.0f}]"
)

assert 0.75 < fit_ln.activation_energy_ev < 1.05
assert 0.75 < fit_wb.activation_energy_ev < 1.05
assert fit_wb.aic < fit_ln.aic
assert 20_000.0 < pred_ln.b_life < pred_ln.median_life

fig, (ax1, ax2) = plotting.figure(1, 2)
inv_tk_obs = 1000.0 / (temp_c + 273.15)
ax1.scatter(inv_tk_obs[failed], hours[failed], s=24, color=plotting.COLORS["crimson"], label="Observed failure")
ax1.scatter(inv_tk_obs[~failed], hours[~failed], marker="^", s=28, facecolors="none", edgecolors=plotting.COLORS["cobalt"], lw=1.3, label="Right-censored")

tc_grid = np.linspace(125.0, 225.0, 120)
x_grid = 1000.0 / (tc_grid + 273.15)
b50_ln = [fit_ln.predict_use(t, p=10.0).median_life for t in tc_grid]
b10_ln = [fit_ln.predict_use(t, p=10.0).b_life for t in tc_grid]
b10_wb = [fit_wb.predict_use(t, p=10.0).b_life for t in tc_grid]

ax1.plot(x_grid, b50_ln, "-", color=plotting.COLORS["ink"], lw=1.5, label="Lognormal B50")
ax1.plot(x_grid, b10_ln, "--", color=plotting.COLORS["cobalt"], lw=1.5, label="Lognormal B10")
ax1.plot(x_grid, b10_wb, "-.", color=plotting.COLORS["crimson"], lw=1.5, label="Weibull B10")
ax1.axvline(1000.0 / (130.0 + 273.15), color=plotting.COLORS["muted"], ls=":", lw=1.1)
ax1.set_yscale("log")
ax1.set_xlabel(r"Inverse temperature $1000 / T_{\mathrm{K}}$ ($\mathrm{K}^{-1}$)")
ax1.set_ylabel("Insulation life (h)")
ax1.legend(loc="upper left", fontsize=7.5)
plotting.panel_label(ax1, "(a)", r"Arrhenius extrapolation to $130\ ^\circ\mathrm{C}$")

y_pos = np.array([0, 1])
b10_pts = np.array([pred_ln.b_life, pred_wb.b_life]) / 1000.0
ci_lo = np.array([pred_ln.b_life - pred_ln.b_life_ci[0], pred_wb.b_life - pred_wb.b_life_ci[0]]) / 1000.0
ci_hi = np.array([pred_ln.b_life_ci[1] - pred_ln.b_life, pred_wb.b_life_ci[1] - pred_wb.b_life]) / 1000.0
ax2.errorbar(b10_pts, y_pos, xerr=[ci_lo, ci_hi], fmt="o", color=plotting.COLORS["cobalt"], ms=6, capsize=4, lw=1.5, label="B10 (95 % CI)")
ax2.scatter([pred_ln.median_life / 1000.0, pred_wb.median_life / 1000.0], y_pos, marker="s", s=38, color=plotting.COLORS["crimson"], zorder=4, label="Median B50")
ax2.set_yticks(y_pos)
ax2.set_yticklabels(["Lognormal", "Weibull"])
ax2.set_xscale("log")
ax2.set_xlabel(r"Projected life at $130^\circ\mathrm{C}$ ($\times 10^3$ h)")
ax2.set_ylim(-0.6, 1.6)
ax2.legend(loc="lower right", fontsize=7.8)
plotting.panel_label(ax2, "(b)", r"Projected life at $130\ ^\circ\mathrm{C}$")
plt.show()'''
            ),
            md(
                "**How to Read the Figure:** Panel (a) plots all 40 Class-B motorette specimens against "
                "reciprocal absolute temperature $1000 / T_{\\mathrm{K}}$ on a logarithmic lifetime axis "
                "(crimson circles mark exact failures at $170\\text{–}220$ $^\\circ\\mathrm{C}$; open cobalt "
                "triangles mark right-censored survivors including all 10 units at $150$ $^\\circ\\mathrm{C}$, "
                "$8064$ h), projecting lognormal $B_{50}$, lognormal $B_{10}$, and Weibull $B_{10}$ lines "
                "out to the dotted $130$ $^\\circ\\mathrm{C}$ service line. Panel (b) compares the extrapolated "
                "$130$ $^\\circ\\mathrm{C}$ $B_{10}$ point estimates and 95 % delta-method confidence bars "
                "(cobalt circles) alongside median $B_{50}$ lives (crimson squares) for both AFT families.\n\n"
                "**Engineering Takeaway:**\n\n"
                "Both AFT distributions yield consistent thermal activation energies of $E_a = 0.855$ eV for lognormal "
                "and $0.838$ eV for Weibull (typical of ester/varnish oxidation), with Weibull achieving a lower "
                "AIC of 298.51 versus 303.07. At the $130$ $^\\circ\\mathrm{C}$ Class-B rating, both models "
                "project median insulation life above 42 000 h and $B_{10}$ life near 21 900 to 22 800 h, with "
                "95 % lower confidence bounds safely exceeding 11 700 h."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Valid ALT extrapolation requires pure time-scale acceleration: raising stress must compress "
                "lifetimes without altering the physical failure mechanism, implying a stress-invariant Weibull "
                "shape $\\beta_1 = \\dots = \\beta_K = \\beta$. Over-stressing a polymer above its glass-transition "
                "or decomposition onset activates a new rapid mechanism with a steeper shape $\\beta_{\\mathrm{high}}$. "
                "The likelihood-ratio test in `alt.test_common_shape` compares separate per-level Weibull fits "
                "with log-likelihood $\\ell_{\\mathrm{sep}}$ against a pooled common-shape model "
                "with log-likelihood $\\ell_{\\mathrm{pool}}$:\n\n"
                "$$\n"
                "G^2 = 2\\left(\\ell_{\\mathrm{sep}} - \\ell_{\\mathrm{pool}}\\right)\n"
                "\\;\\xrightarrow{H_0}\\; \\chi^2_{K - 1}\n"
                "$$\n\n"
                "We simulate 30 specimens at each of $100, 120, 140$ $^\\circ\\mathrm{C}$ with $\\beta = 2.8$ and "
                "$E_a = 0.78$ eV plus an over-stressed $180$ $^\\circ\\mathrm{C}$ cell triggered into rapid "
                "thermal decomposition with $\\beta = 6.5$, and run `alt.test_common_shape` with and without the "
                "$180$ $^\\circ\\mathrm{C}$ cell."
            ),
            code(
                r'''rng_alt = np.random.default_rng(202611)
kb_ev = 8.617333262e-5
ea_low = 0.78
n_per_cell = 30

temps_valid = [100.0, 120.0, 140.0]
t_all_list, s_all_list, d_all_list = [], [], []

# Low/moderate regime (<= 140 degC): single oxidative aging mechanism with beta = 2.8
for tc in temps_valid:
    tk = tc + 273.15
    eta_tc = 0.85 * np.exp((ea_low / (kb_ev * tk)) - 15.2)
    u = rng_alt.uniform(size=n_per_cell)
    tf = eta_tc * ((-np.log(u)) ** (1.0 / 2.8))
    censor_h = 1.45 * eta_tc
    t_all_list.append(np.minimum(tf, censor_h))
    s_all_list.append(np.full(n_per_cell, tc))
    d_all_list.append(tf <= censor_h)

# Over-stressed regime (180 degC): rapid chain-scission decomposition with beta = 6.5
eta_180 = 28.0
tf_180 = eta_180 * ((-np.log(rng_alt.uniform(size=n_per_cell))) ** (1.0 / 6.5))
t_all_list.append(tf_180)
s_all_list.append(np.full(n_per_cell, 180.0))
d_all_list.append(np.ones(n_per_cell, dtype=bool))

h_full = np.concatenate(t_all_list)
s_full = np.concatenate(s_all_list)
d_full = np.concatenate(d_all_list)

test_all4 = alt.test_common_shape(h_full, s_full, d_full, dist="weibull")
mask_le140 = s_full <= 140.0
test_valid3 = alt.test_common_shape(h_full[mask_le140], s_full[mask_le140], d_full[mask_le140], dist="weibull")

heading("Shape-Invariance LRT: Detecting Mechanism Shift at 180 degC")
print("All 4 temperatures (100, 120, 140, 180 degC):")
print(test_all4)
print("\nValid regime only (100, 120, 140 degC):")
print(test_valid3)

assert test_all4.p_value < 0.01
assert test_all4.group_shapes[-1] > 4.5
assert test_valid3.p_value > 0.20'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "Pooling the $180$ $^\\circ\\mathrm{C}$ thermal-decomposition cell into an Arrhenius fit steepens "
                "the apparent slope and artificially inflates $\\hat\\beta$, producing dangerous over-predictions "
                "of room-temperature service life. Running `alt.test_common_shape` catches the jump from "
                "$\\hat\\beta \\approx 3.0$ to $\\hat\\beta = 5.45$ with $p = 0.0072 < 0.01$ (versus $p = 0.62$ "
                "across the $100$ to $140$ $^\\circ\\mathrm{C}$ cells), instructing the reliability engineer to discard "
                "the $180$ $^\\circ\\mathrm{C}$ cell before extrapolating."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Multilayer ceramic capacitors (MLCCs) tested across elevated DC voltages $V_i$ follow the "
                "Inverse Power Law (IPL) Weibull AFT model $\\ln T_i = \\gamma_0 - n \\ln V_i + \\sigma W_i$, "
                "where $n$ is the voltage-endurance exponent and $\\beta = 1 / \\sigma$ is the Weibull shape. "
                "Writing $w_i = (\\ln t_i - \\gamma_0 + n \\ln V_i) / \\sigma$ and $d_i \\in \\{0, 1\\}$ for the "
                "failure indicator gives the exact right-censored Weibull log-likelihood:\n\n"
                "$$\n"
                "\\ell(\\gamma_0, n, \\ln \\sigma) = \\sum_{i=1}^{N}\n"
                "\\left[d_i \\left(-\\ln \\sigma - \\ln t_i + w_i\\right) - \\exp(w_i)\\right]\n"
                "$$\n\n"
                "We simulate a 4-voltage MLCC dielectric breakdown test across 200, 250, 300, and 360 V with right "
                "censoring at the lowest voltages, maximize $\\ell$ directly with `scipy.optimize.minimize`, "
                "and verify tight agreement with `alt.fit_ipl`."
            ),
            code(
                r'''rng_ipl = np.random.default_rng(202612)
gamma0_true = 27.5
n_true = 3.8
beta_true = 2.4
sigma_true = 1.0 / beta_true

voltages = np.repeat([200.0, 250.0, 300.0, 360.0], 22)
censor_caps = np.repeat([2500.0, 1400.0, 800.0, 450.0], 22)

u_mlcc = rng_ipl.uniform(size=voltages.size)
w_sev = np.log(-np.log(u_mlcc))
t_true = np.exp(gamma0_true - n_true * np.log(voltages) + sigma_true * w_sev)

t_mlcc = np.minimum(t_true, censor_caps)
d_mlcc = t_true <= censor_caps

# Center log(V) for well-conditioned plain-SciPy BFGS optimization
ln_t = np.log(t_mlcc)
ln_v = np.log(voltages)
ln_v_mean = float(np.mean(ln_v))
xv_c = ln_v - ln_v_mean


def neg_loglik_ipl(theta: np.ndarray) -> float:
    a0, n_pow, log_sig = float(theta[0]), float(theta[1]), float(np.clip(theta[2], -10.0, 10.0))
    sig = np.exp(log_sig)
    w = np.clip((ln_t - (a0 - n_pow * xv_c)) / sig, -700.0, 700.0)
    ll = np.sum(np.where(d_mlcc, -log_sig - ln_t + w, 0.0) - np.exp(w))
    return -float(ll)


opt = optimize.minimize(
    neg_loglik_ipl,
    x0=np.array([float(np.mean(ln_t)), 3.0, np.log(0.5)]),
    method="BFGS",
    options={"gtol": 1e-10},
)
a0_hat, n_hat, log_sig_hat = opt.x
gamma0_hat = float(a0_hat + n_hat * ln_v_mean)
beta_hat = float(np.exp(-log_sig_hat))
ll_manual = -float(opt.fun)

ipl_pkg = alt.fit_ipl(t_mlcc, voltages, d_mlcc, dist="weibull")

heading("Plain-SciPy Right-Censored IPL Weibull MLE vs. alt.fit_ipl")
print(f"Manual MLE : gamma0 = {gamma0_hat:.6f}, n = {n_hat:.6f}, beta = {beta_hat:.6f}, logLik = {ll_manual:.6f}")
print(f"alt.fit_ipl: gamma0 = {ipl_pkg.gamma0:.6f}, n = {ipl_pkg.power_n:.6f}, beta = {ipl_pkg.beta:.6f}, logLik = {ipl_pkg.loglik:.6f}")

pred_50v = ipl_pkg.predict_use(50.0, p=10.0)
print(f"Projected 50 V rated B10 life = {pred_50v.b_life / 8760.0:.1f} years (AF = {pred_50v.acceleration_factor:.0f}x)")

assert np.isclose(gamma0_hat, ipl_pkg.gamma0, rtol=1e-5)
assert np.isclose(n_hat, ipl_pkg.power_n, rtol=1e-5)
assert np.isclose(beta_hat, ipl_pkg.beta, rtol=1e-5)
assert np.isclose(ll_manual, ipl_pkg.loglik, rtol=1e-7)'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "Centering $\\ln V$ decouples the intercept $\\gamma_0$ from the voltage exponent $n$ so plain "
                "BFGS converges in a handful of iterations to six-digit agreement with `alt.fit_ipl`, even with "
                "heavy right censoring at $200$ V. Because dielectric breakdown scales as $V^{-3.8}$, stepping "
                "down from the $360$ V test ceiling to a $50$ V DC bus rating multiplies capacitor lifetime by "
                "an acceleration factor exceeding $1800\\times$."
            ),
        ],
    ],
}

# ---------------------------------------------------------------------------
# 07 · Degradation-Path Reliability and Remaining Useful Life
# ---------------------------------------------------------------------------
SOLUTIONS_01_08["07_degradation_and_rul"] = {
    "title": "07 · Degradation-Path Reliability and Remaining Useful Life",
    "imports": [
        "from scipy import optimize, special, stats",
        "from engstat_adv import datasets, degradation",
    ],
    "setup": "",
    "answers": [
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Irreversible SEI growth and active-lithium loss in NMC pouch cells accumulate monotonically with "
                "charge-discharge cycling. Under a stationary Gamma degradation process, independent fade increments "
                "$\\Delta Y_k \\sim \\mathrm{Gamma}(\\alpha \\Delta t_k, \\beta)$ guarantee strictly positive "
                "capacity loss, and the first-passage time $T_D$ to cross the $D = 20.0$ % end-of-life threshold "
                "has an exact closed-form CDF via the upper regularized incomplete Gamma function $Q(a, x)$:\n\n"
                "$$\n"
                "F_{T_D}(t) = P\\left(Y(t) \\ge D\\right) = Q\\left(\\alpha t, \\frac{D}{\\beta}\\right),\n"
                "\\qquad\n"
                "F_{\\mathrm{RUL}}(u \\mid Y(t_c) = y_c) = Q\\left(\\alpha u, \\frac{D - y_c}{\\beta}\\right)\n"
                "$$\n\n"
                "We fit `degradation.fit_gamma_process` to all 16 cells in `battery_degradation` (`threshold = 20.0`), "
                "compute fleet $B_{10}$ and $B_{50}$ cycle lives, update Cell 1's conditional RUL at `150`, `300`, "
                "and `450` cycles, and plot the fleet fade paths alongside the sharpening RUL densities."
            ),
            code(
                r'''bat = datasets.load("battery_degradation")
cycles = bat["cycles"]
loss_pct = bat["capacity_loss_pct"]
cell_ids = bat["cell_id"]

gfit = degradation.fit_gamma_process(cycles, loss_pct, cell_ids, threshold=20.0)
b10_fleet = gfit.b_life(10.0)
b50_fleet = gfit.b_life(50.0)

m_c1 = cell_ids == 1
c1_cyc = cycles[m_c1]
c1_loss = loss_pct[m_c1]

checkpoints = [150, 300, 450]
rul_updates = {}

heading("NMC Pouch-Cell Gamma Degradation Fleet Fit & Cell 1 Dynamic RUL")
print(f"Gamma shape_rate alpha = {gfit.shape_rate:.5f} /cycle, scale beta = {gfit.scale_beta:.5f} %")
print(f"Mean fade rate         = {gfit.mean_rate:.5f} %/cycle")
print(f"Fleet B10 = {b10_fleet:.1f} cycles, Fleet median B50 = {b50_fleet:.1f} cycles\n")
print(f"{'Cycle':>6s} | {'Loss (%)':>9s} | {'Margin (%)':>10s} | {'Mean RUL':>10s} | {'95% RUL CI (cycles)':>22s} | {'CI Width':>9s}")
print("-" * 80)

widths = []
means_rul = []
for cp in checkpoints:
    y_cp = float(c1_loss[c1_cyc == cp][0])
    rul = gfit.update_rul(float(cp), y_cp, conf=0.95)
    rul_updates[cp] = (y_cp, rul)
    w = rul.ci[1] - rul.ci[0]
    widths.append(w)
    means_rul.append(rul.mean_rul)
    print(f"{cp:6d} | {y_cp:9.3f} | {rul.remaining_distance:10.3f} | {rul.mean_rul:10.1f} | [{rul.ci[0]:7.1f}, {rul.ci[1]:7.1f}] | {w:9.1f}")

assert 480.0 < b10_fleet < b50_fleet < 700.0
assert means_rul[0] > means_rul[1] > means_rul[2]
assert widths[0] > widths[1] > widths[2]

fig, (ax1, ax2) = plotting.figure(1, 2)
for cid in np.unique(cell_ids):
    mc = cell_ids == cid
    if cid == 1:
        ax1.plot(cycles[mc], loss_pct[mc], "o-", color=plotting.COLORS["cobalt"], ms=3.8, lw=1.8, zorder=4, label="Cell 1 (monitored)")
    else:
        lbl = "Fleet cells 2-16" if cid == 2 else None
        ax1.plot(cycles[mc], loss_pct[mc], "-", color=plotting.COLORS["sky"], lw=1.0, alpha=0.8, label=lbl)
ax1.axhline(20.0, color=plotting.COLORS["crimson"], ls="--", lw=1.3, label="20 % EOL threshold")
ax1.set_xlabel("Charge-discharge cycles (-)")
ax1.set_ylabel("Capacity fade (%)")
ax1.set_ylim(-0.6, 26.8)
ax1.legend(loc="upper left", fontsize=7.8)
plotting.panel_label(ax1, "(a)", "Monotone Gamma capacity-fade paths")

cp_cols = [plotting.COLORS["indigo"], plotting.COLORS["cerulean"], plotting.COLORS["crimson"]]
for cp, col in zip(checkpoints, cp_cols):
    y_cp, rul = rul_updates[cp]
    ax2.plot(rul.rul_grid, rul.rul_pdf, "-", color=col, lw=1.6, label=f"t = {cp} cyc (loss {y_cp:.1f} %)")
    ax2.fill_between(rul.rul_grid, 0.0, rul.rul_pdf, color=col, alpha=0.14)
ax2.set_xlabel("Conditional Remaining Useful Life (cycles)")
ax2.set_ylabel("RUL probability density (1/cycle)")
ax2.set_ylim(0.0, 0.0118)
ax2.legend(loc="upper right", fontsize=7.6)
plotting.panel_label(ax2, "(b)", "Cell 1 RUL uncertainty narrowing")
plt.show()'''
            ),
            md(
                "**How to Read the Figure:** Panel (a) displays the monotone capacity-fade trajectories of all "
                "16 NMC Li-ion pouch cells through cycle 500 against the dashed crimson $20$ % end-of-life "
                "threshold, highlighting monitored Cell 1 (bold cobalt circles) while 15 of the 16 cells remain "
                "unfailed below threshold. Panel (b) overlays Cell 1's conditional Gamma-process Remaining Useful "
                "Life probability density updated at cycles 150 (indigo), 300 (cerulean), and 450 (crimson), "
                "showing the distribution translating leftward and narrowing sharply as remaining degradation "
                "margin shrinks.\n\n"
                "**Engineering Takeaway:**\n\n"
                "Even though 15 of the 16 cells in the qualification lot have not yet crossed $20$ % capacity fade by "
                "cycle 500, increment MLE extracts $160$ informative 50-cycle fade steps to pin down fleet "
                "$B_{10} = 520.2$ cycles and median $B_{50} = 613.5$ cycles. Conditioning on Cell 1's actual "
                "measured trajectory shrinks its 95 % RUL prediction interval width by $34$ % (from $249.5$ to "
                "$164.2$ cycles) between cycle 150 and cycle 450, enabling condition-based module retirement "
                "instead of premature fleet-wide replacement."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Protective polymer barrier coatings on outdoor chemical tanks lose thickness irreversibly by "
                "UV photo-oxidation and rain erosion. Fitting a Wiener drift-diffusion model "
                "$Y(t) = \\eta t + \\sigma_B B(t)$ assumes Gaussian increments $\\Delta Y(\\Delta t) \\sim "
                "\\mathcal{N}(\\eta \\Delta t, \\sigma_B^2 \\Delta t)$, whose diffusive scatter $\\sigma_B \\sqrt{\\Delta t}$ "
                "dominates deterministic drift $\\eta \\Delta t$ at short inspection intervals $\\Delta t \\ll (\\sigma_B / \\eta)^2$, "
                "assigning non-zero probability to unphysical coating thickness self-healing where $\\Delta Y < 0$:\n\n"
                "$$\n"
                "P_{\\mathrm{Wiener}}\\left(\\Delta Y(\\Delta t) < 0\\right)\n"
                "= \\Phi\\left(-\\frac{\\eta \\sqrt{\\Delta t}}{\\sigma_B}\\right),\n"
                "\\qquad\n"
                "P_{\\mathrm{Gamma}}\\left(\\Delta Y(\\Delta t) \\le 0\\right) = 0\n"
                "$$\n\n"
                "We simulate 14 polymer-coated coupons eroding monotonically via a low-drift Gamma process "
                "(with threshold $D = 40$ $\\mu\\mathrm{m}$ loss and quarterly inspections every $\\Delta t = 0.25$ yr), "
                "fit both `fit_wiener` and `fit_gamma_process`, and quantify the implied Wiener self-healing "
                "probabilities across monthly, quarterly, and annual intervals."
            ),
            code(
                r'''rng_coat = np.random.default_rng(202613)
n_coupons = 14
t_years = np.arange(0.0, 5.25, 0.25)  # quarterly ultrasonic thickness checks over 5 years
alpha_yr = 1.6                        # low shape rate -> bursty weather-driven erosion
beta_um = 2.8                         # mean erosion rate = 4.48 um/yr, EOL threshold = 40 um

uid_list, t_list, y_list = [], [], []
for cid in range(1, n_coupons + 1):
    loss = 0.0
    for k, ty in enumerate(t_years):
        if k > 0:
            loss += float(rng_coat.gamma(shape=alpha_yr * 0.25, scale=beta_um))
        uid_list.append(cid)
        t_list.append(float(ty))
        y_list.append(loss)

t_arr = np.asarray(t_list)
y_arr = np.asarray(y_list)
u_arr = np.asarray(uid_list)

w_fit = degradation.fit_wiener(t_arr, y_arr, u_arr, threshold=40.0)
g_fit = degradation.fit_gamma_process(t_arr, y_arr, u_arr, threshold=40.0)

dt_checks = {"Monthly (1/12 yr)": 1.0 / 12.0, "Quarterly (0.25 yr)": 0.25, "Annual (1.0 yr)": 1.0}
p_neg = {
    lbl: float(stats.norm.cdf(-w_fit.drift * np.sqrt(dt) / w_fit.sigma_b))
    for lbl, dt in dt_checks.items()
}

heading("Reversible Wiener vs. Monotone Gamma Fit on Polymer Coating Erosion")
print(f"Wiener fit : drift = {w_fit.drift:.3f} um/yr, sigma_B = {w_fit.sigma_b:.3f} um/sqrt(yr), logLik = {w_fit.loglik:.2f}, B10 = {w_fit.b_life(10.0):.2f} yr")
print(f"Gamma fit  : mean  = {g_fit.mean_rate:.3f} um/yr, alpha   = {g_fit.shape_rate:.3f} /yr,       logLik = {g_fit.loglik:.2f}, B10 = {g_fit.b_life(10.0):.2f} yr\n")
for lbl, prob in p_neg.items():
    print(f"Wiener implied P(dY < 0) [{lbl:<19s}] = {100.0 * prob:6.2f} % (Gamma = 0.00 %)")

assert p_neg["Monthly (1/12 yr)"] > 0.30
assert p_neg["Quarterly (0.25 yr)"] > 0.20
assert g_fit.loglik > w_fit.loglik'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "When storm-driven coating erosion exhibits high relative scatter around "
                "$\\sigma_B / \\eta \\approx 0.8$ $\\sqrt{\\mathrm{yr}}$, "
                "a Wiener diffusion fit implies that coatings spontaneously gain thickness on more than $25$ % of "
                "quarterly inspections and $35$ % of monthly inspections. Reserve Wiener models for noisy "
                "reversible sensor signals (such as contact resistance with measurement jitter) and use a Gamma "
                "process whenever physical damage is strictly irreversible."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Across $m$ independent Wiener increments $\\Delta y_k \\sim \\mathcal{N}(\\eta \\Delta t_k, "
                "\\sigma_B^2 \\Delta t_k)$, differentiating the Gaussian log-likelihood "
                "$\\ell(\\eta, \\sigma_B^2) = -\\frac{1}{2} \\sum_{k=1}^m [\\ln(2\\pi \\sigma_B^2 \\Delta t_k) "
                "+ (\\Delta y_k - \\eta \\Delta t_k)^2 / (\\sigma_B^2 \\Delta t_k)]$ yields weighted-least-squares "
                "closed-form maximum-likelihood estimators, and the barrier-crossing time $T_D$ follows the "
                "exact Inverse-Gaussian first-passage CDF:\n\n"
                "$$\n"
                "\\hat\\eta = \\frac{\\sum_{k=1}^m \\Delta y_k}{\\sum_{k=1}^m \\Delta t_k},\n"
                "\\qquad\n"
                "\\hat\\sigma_B^2 = \\frac{1}{m} \\sum_{k=1}^m \\frac{(\\Delta y_k - \\hat\\eta \\Delta t_k)^2}{\\Delta t_k}\n"
                "$$\n\n"
                "$$\n"
                "F_{T_D}(t) = \\Phi\\left(\\frac{\\hat\\eta t - D}{\\hat\\sigma_B \\sqrt{t}}\\right)\n"
                "{}+ \\exp\\left(\\frac{2 \\hat\\eta D}{\\hat\\sigma_B^2}\n"
                "{}+ \\ln \\Phi\\left(-\\frac{\\hat\\eta t + D}{\\hat\\sigma_B \\sqrt{t}}\\right)\\right)\n"
                "$$\n\n"
                "Evaluating the second term in log-space via `scipy.special.log_ndtr` prevents `exp(2*eta*D/sigma_B^2)` "
                "overflow at low diffusion. We implement both the closed-form MLE and `brentq` quantile inversion "
                "in plain Python and verify machine-precision agreement with `degradation.fit_wiener`."
            ),
            code(
                r'''rng_w = np.random.default_rng(202614)
eta_true = 0.042      # drift (mm / kh)
sigb_true = 0.035     # diffusion (mm / sqrt(kh))
D_thr = 0.80          # 0.80 mm valve-stem wear allowance

# Unequally spaced inspection schedule across 10 control valves
t_sched = np.array([0.0, 1.5, 3.0, 5.5, 8.0, 11.0, 14.5])
u_w, t_w, y_w = [], [], []
for vid in range(1, 11):
    dt_step = np.diff(t_sched)
    incs = rng_w.normal(eta_true * dt_step, sigb_true * np.sqrt(dt_step))
    path = np.concatenate(([0.0], np.cumsum(incs)))
    u_w.extend([vid] * t_sched.size)
    t_w.extend(t_sched.tolist())
    y_w.extend(path.tolist())

t_w_arr = np.asarray(t_w)
y_w_arr = np.asarray(y_w)
u_w_arr = np.asarray(u_w)

# Plain-NumPy increment extraction and closed-form Wiener MLE
dt_all, dy_all = [], []
for vid in np.unique(u_w_arr):
    mv = u_w_arr == vid
    ord_v = np.argsort(t_w_arr[mv])
    dt_all.append(np.diff(t_w_arr[mv][ord_v]))
    dy_all.append(np.diff(y_w_arr[mv][ord_v]))
dt_vec = np.concatenate(dt_all)
dy_vec = np.concatenate(dy_all)

eta_hat = float(np.sum(dy_vec) / np.sum(dt_vec))
sigb2_hat = float(np.mean(((dy_vec - eta_hat * dt_vec) ** 2) / dt_vec))
sigb_hat = float(np.sqrt(sigb2_hat))


def ig_cdf_manual(t_val: float) -> float:
    s = sigb_hat * np.sqrt(t_val)
    z1 = (eta_hat * t_val - D_thr) / s
    z2 = -(eta_hat * t_val + D_thr) / s
    log_t2 = (2.0 * eta_hat * D_thr) / sigb2_hat + float(special.log_ndtr(z2))
    return float(special.ndtr(z1) + np.exp(log_t2))


mttf_hat = D_thr / eta_hat
b10_manual = float(optimize.brentq(lambda t: ig_cdf_manual(t) - 0.10, 0.1 * mttf_hat, 3.0 * mttf_hat, xtol=1e-12))
b50_manual = float(optimize.brentq(lambda t: ig_cdf_manual(t) - 0.50, 0.1 * mttf_hat, 3.0 * mttf_hat, xtol=1e-12))

w_pkg = degradation.fit_wiener(t_w_arr, y_w_arr, u_w_arr, threshold=D_thr)

heading("Closed-Form Wiener MLE & Inverse-Gaussian Quantiles vs. degradation.fit_wiener")
print(f"Manual  : eta = {eta_hat:.8f}, sigma_B = {sigb_hat:.8f}, B10 = {b10_manual:.6f} kh, B50 = {b50_manual:.6f} kh")
print(f"Package : eta = {w_pkg.drift:.8f}, sigma_B = {w_pkg.sigma_b:.8f}, B10 = {w_pkg.b_life(10.0):.6f} kh, B50 = {w_pkg.b_life(50.0):.6f} kh")

assert np.isclose(eta_hat, w_pkg.drift, rtol=1e-13)
assert np.isclose(sigb_hat, w_pkg.sigma_b, rtol=1e-13)
assert np.isclose(b10_manual, w_pkg.b_life(10.0), rtol=1e-11)
assert np.isclose(b50_manual, w_pkg.b_life(50.0), rtol=1e-11)'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "Notice that $\\hat\\eta = \\sum \\Delta y_k / \\sum \\Delta t_k$ telescope-sums to total cumulative "
                "wear divided by total operating hours regardless of irregular inspection spacing, while dividing "
                "each squared residual by $\\Delta t_k$ weights short and long intervals optimally. Combining "
                "`special.log_ndtr` with `brentq` reproduces `degradation.fit_wiener` first-passage quantiles "
                "to 11 digits without numerical overflow."
            ),
        ],
    ],
}

# ---------------------------------------------------------------------------
# 08 · Repairable Systems: Crow–AMSAA Processes and MCF
# ---------------------------------------------------------------------------
SOLUTIONS_01_08["08_repairable_systems"] = {
    "title": "08 · Repairable Systems: Crow–AMSAA Processes and MCF",
    "imports": [
        "from engstat_adv import datasets, repairable",
    ],
    "setup": "",
    "answers": [
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Sorting the 71 inter-failure gaps $\\Delta t_i = t_i - t_{i-1}$ of the USS *Halfbeak* submarine "
                "main propulsion engine treats minimal in-situ repairs as if each repair replaced the entire "
                "25 000-hour diesel engine with a brand-new engine, assuming a constant renewal rate "
                "$\\hat\\lambda_{\\mathrm{iid}} = m / T$. In reality, minimal repair restores operation while "
                "leaving the engine in its aged state (`as-bad-as-old`), governed by a Non-Homogeneous Poisson "
                "Process (NHPP) with Crow–AMSAA cumulative mean $\\Lambda(t) = (t / \\eta)^{\\beta}$ and "
                "time-varying Rate of Occurrence of Failures (ROCOF) $\\rho(t)$:\n\n"
                "$$\n"
                "U = \\frac{\\frac{1}{m - 1}\\sum_{i=1}^{m-1} t_i - T / 2}{T / \\sqrt{12(m - 1)}},\n"
                "\\qquad\n"
                "\\hat\\beta = \\frac{m}{\\sum_{t_i < T} \\ln(T / t_i)},\n"
                "\\qquad\n"
                "\\hat\\rho(T) = \\frac{\\hat\\beta m}{T}\n"
                "$$\n\n"
                "Notice that $\\hat\\rho(T) / \\hat\\lambda_{\\mathrm{iid}} = \\hat\\beta$: when $\\hat\\beta > 1$, "
                "the naive i.i.d. renewal model understates late-life failure intensity by a factor of $\\hat\\beta$. "
                "We test `uss_halfbeak` with `repairable.laplace_trend_test` and `repairable.crow_amsaa`, compare "
                "forecasts over the next 5000 operating hours, and plot both cumulative failures and ROCOF."
            ),
            code(
                r'''hb = datasets.load("uss_halfbeak")
t_ev = hb["hours"]
m_ev = t_ev.size
T_end = float(t_ev[-1])

# Naive i.i.d. renewal treatment of sorted inter-failure gaps
gaps_sorted = np.sort(np.diff(np.r_[0.0, t_ev]))
mtbf_iid = float(np.mean(gaps_sorted))
rate_iid = 1.0 / mtbf_iid

lap = repairable.laplace_trend_test(t_ev)
ca = repairable.crow_amsaa(t_ev)

horizon_h = 5000.0
forecast_iid = rate_iid * horizon_h
forecast_ca = float(ca.mean_cumulative(T_end + horizon_h) - ca.mean_cumulative(T_end))

heading("USS Halfbeak (71 Failures over 25,518 h): Naive i.i.d. vs. Crow-AMSAA NHPP")
print(f"Laplace trend statistic U    = {lap.z_stat:+.3f} (p = {lap.p_value:.3e}, {lap.trend})")
print(f"Crow-AMSAA shape beta        = {ca.beta:.4f} (95 % CI [{ca.beta_ci[0]:.3f}, {ca.beta_ci[1]:.3f}]), eta = {ca.eta:.1f} h")
print(f"Naive i.i.d. MTBF / ROCOF    = {mtbf_iid:6.1f} h  / {1000.0 * rate_iid:.3f} failures per 1000 h")
print(f"Late-life NHPP MTBF / ROCOF  = {ca.mtbf_instantaneous:6.1f} h  / {1000.0 * ca.intensity_at_end:.3f} failures per 1000 h")
print(f"Next 5,000 h failure forecast: Naive i.i.d. = {forecast_iid:.1f} vs. Crow-AMSAA = {forecast_ca:.1f}")

assert lap.z_stat > 6.0 and lap.p_value < 1e-9
assert ca.beta > 2.5
assert np.isclose(ca.intensity_at_end / rate_iid, ca.beta, rtol=1e-12)
assert forecast_ca > 3.0 * forecast_iid

fig, (ax1, ax2) = plotting.figure(1, 2)
t_ext = np.linspace(100.0, T_end + horizon_h, 300)
ax1.step(np.r_[0.0, t_ev] / 1000.0, np.arange(m_ev + 1), where="post", color=plotting.COLORS["ink"], lw=1.4, label="Observed N(t) (71 events)")
ax1.plot(t_ext / 1000.0, ca.mean_cumulative(t_ext), "-", color=plotting.COLORS["crimson"], lw=1.7, label=f"Crow-AMSAA (beta={ca.beta:.2f})")
ax1.plot(t_ext / 1000.0, rate_iid * t_ext, "--", color=plotting.COLORS["cobalt"], lw=1.5, label="Naive i.i.d. renewal line")
ax1.axvline(T_end / 1000.0, color=plotting.COLORS["muted"], ls=":", lw=1.1)
ax1.set_xlim(0.0, (T_end + horizon_h) / 1000.0)
ax1.set_xlabel(r"Cumulative operating time ($\times 10^3$ h)")
ax1.set_ylabel("Cumulative unscheduled failures (-)")
ax1.legend(loc="upper left", fontsize=7.6)
plotting.panel_label(ax1, "(a)", "Cumulative failures & 5,000 h forecast")

ax2.plot(t_ext / 1000.0, 1000.0 * ca.intensity(t_ext), "-", color=plotting.COLORS["crimson"], lw=1.7, label=r"Crow-AMSAA ROCOF $\hat{\rho}(t)$")
ax2.axhline(1000.0 * rate_iid, color=plotting.COLORS["cobalt"], ls="--", lw=1.5, label="Naive i.i.d. constant rate")
ax2.axvline(T_end / 1000.0, color=plotting.COLORS["muted"], ls=":", lw=1.1)
ax2.set_xlabel(r"Cumulative operating time ($\times 10^3$ h)")
ax2.set_ylabel("Failure intensity (failures / 1000 h)")
ax2.legend(loc="upper left", fontsize=7.8)
plotting.panel_label(ax2, "(b)", "Late-life ROCOF escalation")
plt.show()'''
            ),
            md(
                "**How to Read the Figure:** Panel (a) plots the 71 cumulative unscheduled breakdowns of the "
                "USS *Halfbeak* main propulsion diesel engine (charcoal step staircase up to the dotted "
                "$25.518$ kh observation horizon) and extends a $5000$ h forecast to $30.5$ kh: the Crow–AMSAA "
                "power-law fit with $\\hat\\beta = 2.68$ (solid crimson curve) tracks the accelerating late-life "
                "bend closely, whereas the naive i.i.d. renewal line (dashed cobalt) misses the curvature "
                "entirely. Panel (b) contrasts the rising Crow–AMSAA instantaneous failure intensity $\\hat\\rho(t)$ "
                "against the flat $2.78$ failures per $1000$ h constant rate implied by sorting inter-failure gaps.\n\n"
                "**Engineering Takeaway:**\n\n"
                "Early in life (below 10 000 h), the USS *Halfbeak* engine averaged over $1000$ h between failures, "
                "whereas by 25 518 h failures were arriving every $134.4$ h at $7.44$ failures per 1000 h. "
                "Shuffling and sorting the 71 gaps erases their chronological order where Laplace $U = +7.20$ gives "
                "$p < 10^{-12}$, understating current failure intensity by $2.67\\times$ and predicting only "
                "$13.9$ breakdowns over the next 5000 h instead of the $43.6$ breakdowns implied by Crow–AMSAA wear-out."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "When a repairable machine wears out with $\\beta > 1$, performing minimal emergency repairs "
                "(costing $C_{\\mathrm{mr}} = 2500$ USD each) allows ROCOF to climb without bound, whereas overhauling "
                "too frequently wastes major rebuild capital (costing $C_{\\mathrm{ov}} = 28000$ USD) to reset the "
                "engine `as-good-as-new`. Over a renewal cycle of length $\\tau$, expected total cost per "
                "operating hour $g(\\tau)$ has a unique analytical minimum $\\tau^{\\ast}$ where marginal repair "
                "expense equals average cycle cost:\n\n"
                "$$\n"
                "g(\\tau) = \\frac{C_{\\mathrm{ov}} + C_{\\mathrm{mr}} (\\tau / \\hat\\eta)^{\\hat\\beta}}{\\tau},\n"
                "\\qquad\n"
                "\\tau^{\\ast} = \\hat\\eta \\left[\\frac{C_{\\mathrm{ov}}}{(\\hat\\beta - 1) C_{\\mathrm{mr}}}\\right]^{1 / \\hat\\beta}\n"
                "$$\n\n"
                "We evaluate `ca.optimal_overhaul_time` on `uss_halfbeak`, verify that $g'(\\tau^{\\ast}) = 0$, "
                "and quantify the hourly cost savings relative to running to 25 518 h without overhaul."
            ),
            code(
                r'''hb = datasets.load("uss_halfbeak")
ca = repairable.crow_amsaa(hb["hours"])

c_mr = 2_500.0
c_ov = 28_000.0

tau_opt = ca.optimal_overhaul_time(cost_overhaul=c_ov, cost_minimal_repair=c_mr)
tau_formula = ca.eta * ((c_ov / ((ca.beta - 1.0) * c_mr)) ** (1.0 / ca.beta))


def hourly_cost_rate(tau: np.ndarray | float) -> np.ndarray | float:
    return (c_ov + c_mr * ((np.asarray(tau) / ca.eta) ** ca.beta)) / np.asarray(tau)


cost_opt = float(hourly_cost_rate(tau_opt))
cost_25k = float(hourly_cost_rate(ca.end_time))
expected_repairs_at_opt = float(ca.mean_cumulative(tau_opt))

tau_grid = np.linspace(4_000.0, 30_000.0, 5000)
tau_grid_min = float(tau_grid[int(np.argmin(hourly_cost_rate(tau_grid)))])

heading("Crow-AMSAA Economic Overhaul Optimization on USS Halfbeak")
print(f"Optimal overhaul age tau*          = {tau_opt:,.1f} h ({tau_opt / 1000.0:.3f} kh)")
print(f"Expected failures before overhaul  = {expected_repairs_at_opt:.2f} repairs")
print(f"Minimum long-run cost rate g(tau*) = {cost_opt:.3f} USD / operating h")
print(f"Cost rate if delayed to 25,518 h   = {cost_25k:.3f} USD / operating h (+{100.0 * (cost_25k / cost_opt - 1.0):.1f} %)")

assert np.isclose(tau_opt, tau_formula, rtol=1e-13)
assert abs(tau_opt - tau_grid_min) < 10.0
assert cost_opt < 0.65 * cost_25k'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "With $\\hat\\beta = 2.675$, scheduling a major overhaul every $\\tau^{\\ast} \\approx 10550$ h "
                "(after roughly $6.7$ expected minor repairs) minimizes lifecycle maintenance expenditure at "
                "$4.24$ USD/h. Deferring the overhaul to 25 518 h allows late-life breakdowns to "
                "snowball to 71 repairs, inflating hourly maintenance cost by $90$ % to $8.05$ USD/h."
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:**\n\n"
                "Across a plant fleet of $K$ repairable chemical transfer pumps placed into service at staggered "
                "dates (so pump $k$ is observed up to right-censoring hours $C_k$ without replacement), Nelson's "
                "nonparametric Mean Cumulative Function estimates the expected cumulative repair count "
                "$\\widehat{\\mathrm{MCF}}(t)$ without assuming a power-law functional form. At each distinct "
                "repair time $t_j$, the step jump divides total observed seal/bearing repairs $d_j$ across the "
                "$R(t_j)$ pumps still under observation:\n\n"
                "$$\n"
                "R(t_j) = \\sum_{k=1}^{K} \\mathbb{I}(C_k \\ge t_j),\n"
                "\\qquad\n"
                "\\Delta \\widehat{\\mathrm{MCF}}(t_j) = \\frac{d_j}{R(t_j)},\n"
                "\\qquad\n"
                "\\widehat{\\mathrm{MCF}}(t) = \\sum_{t_j \\le t} \\Delta \\widehat{\\mathrm{MCF}}(t_j)\n"
                "$$\n\n"
                "We also compute Lawless and Nadeau's system-level martingale variance in plain NumPy:\n\n"
                "$$\n"
                "\\widehat{\\mathrm{Var}}\\left[\\widehat{\\mathrm{MCF}}(t)\\right] = \\sum_{k=1}^{K}\n"
                "\\left[\\sum_{t_j \\le t} \\frac{\\mathbb{I}(C_k \\ge t_j)}{R(t_j)}\n"
                "\\left(d_{k,j} - \\Delta \\widehat{\\mathrm{MCF}}(t_j)\\right)\\right]^2\n"
                "$$\n\n"
                "We evaluate both quantities across 12 staggered chemical transfer pumps and verify exact "
                "agreement with `repairable.mcf`."
            ),
            code(
                r'''rng_mcf = np.random.default_rng(202615)
k_pumps = 12
censor_h = np.array([1800, 2200, 2600, 3100, 3500, 4000, 4400, 4800, 5200, 5600, 6000, 6000], dtype=float)

# Generate NHPP pump seal/bearing repair events with wear-out shape beta = 1.8, eta = 1900 h
beta_p, eta_p = 1.8, 1900.0
pump_events = []
for c_k in censor_h:
    lam_max = (c_k / eta_p) ** beta_p
    n_k = int(rng_mcf.poisson(lam_max))
    u_k = np.sort(rng_mcf.uniform(0.0, lam_max, size=n_k))
    ev_k = np.round(eta_p * (u_k ** (1.0 / beta_p)), 1)
    ev_k = ev_k[(ev_k > 0.0) & (ev_k <= c_k)]
    pump_events.append(ev_k)

# Plain-NumPy Nelson MCF & Lawless-Nadeau standard error
uniq_t = np.unique(np.concatenate([ev for ev in pump_events if ev.size > 0]))
at_risk_mat = censor_h[:, None] >= uniq_t[None, :]
R_t = np.sum(at_risk_mat, axis=0).astype(float)

counts_kj = np.zeros((k_pumps, uniq_t.size), dtype=float)
for k, ev_k in enumerate(pump_events):
    for t_val in ev_k:
        j = int(np.searchsorted(uniq_t, t_val))
        counts_kj[k, j] += 1.0

d_j = np.sum(counts_kj, axis=0)
delta_mcf = d_j / R_t
mcf_manual = np.cumsum(delta_mcf)

u_kj = (at_risk_mat.astype(float) / R_t[None, :]) * (counts_kj - delta_mcf[None, :])
se_manual = np.sqrt(np.sum(np.cumsum(u_kj, axis=1) ** 2, axis=0))

mcf_pkg = repairable.mcf(pump_events, censor_h, conf=0.95)

heading("Plain-NumPy Nelson MCF vs. repairable.mcf Across 12 Staggered Transfer Pumps")
print(f"Total distinct repair timestamps = {uniq_t.size}, Final MCF(6000 h) = {mcf_manual[-1]:.4f} +/- {1.96 * se_manual[-1]:.4f}")
print(f"Max |mcf_manual - mcf_pkg.mcf|   = {np.max(np.abs(mcf_manual - mcf_pkg.mcf)):.3e}")
print(f"Max |se_manual  - mcf_pkg.se|    = {np.max(np.abs(se_manual - mcf_pkg.se)):.3e}")

assert np.array_equal(uniq_t, mcf_pkg.times)
assert np.allclose(mcf_manual, mcf_pkg.mcf, rtol=1e-13, atol=1e-14)
assert np.allclose(se_manual, mcf_pkg.se, rtol=1e-13, atol=1e-14)'''
            ),
            md(
                "**Engineering Takeaway:**\n\n"
                "Dividing total fleet repairs by total pump count via $\\sum d_j / K$ severely underestimates "
                "high-hour maintenance burden because younger pumps censored at 1800 to 3500 h have not yet "
                "experienced 5000 h seal wear-out. Weighting each increment by the active risk set $R(t_j)$ "
                "yields an unbiased fleet repair curve and matches `repairable.mcf` (including Lawless–Nadeau "
                "system-clustered standard errors) to $10^{-14}$."
            ),
        ],
    ],
}
