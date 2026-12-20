"""Canonical, GFM-safe 3-part exercise prompts for all 16 chapters (48 exercises total)."""

from __future__ import annotations

EXERCISES: dict[str, list[str]] = {
    '01_autocorrelated_spc': [
        '**[Diagnose]** Simulate 2 000 in-control samples of a continuous stirred-tank reactor (CSTR) concentration stream following an AR(1) process across $\\phi_1 \\in \\{0.0, 0.4, 0.7, 0.9\\}$. Measure the downward bias in the naive moving-range spread estimate $\\overline{\\mathrm{MR}} / d_2(2)$ relative to the marginal process spread $\\sigma_X$, and compare the false-alarm rate of a naive individuals chart against an AR(1) innovation chart.',
        '**[Verify]** On the first 160 baseline readings of `cstr_autocorr`, compute the effective sample size $n_{\\mathrm{eff}} = n(1 - \\hat\\phi_1)/(1 + \\hat\\phi_1)$ and verify by Monte Carlo simulation of repeated AR(1) blocks that the standard error of the block mean scales as $\\sigma_X / \\sqrt{n_{\\mathrm{eff}}}$ rather than $\\sigma_X / \\sqrt{n}$.',
        '**[Extend — Implement It Yourself]** Solve the two-equation Yule–Walker linear system in plain NumPy to fit an AR(2) model on a damped oscillatory reactor temperature stream, extract one-step-ahead innovation residuals, and verify agreement with `autocorr.fit_ar(..., order=2)`.',
    ],
    '02_multivariate_spc': [
        '**[Diagnose]** Simulate 10 000 bivariate normal polymer-film thickness and modulus pairs with correlation $\\rho = 0.85$. Inject a diagonal off-correlation shift $\\boldsymbol{\\delta} = (+1.8\\sigma, -1.8\\sigma)$ that stays inside both separate $\\pm 3\\sigma$ univariate Shewhart limits, and compare univariate detection rates against `mspc.hotelling_t2`.',
        '**[Verify]** Compare the in-control false-alarm rate of Phase II Hotelling $T^2$ using a naive asymptotic $\\chi^2_p$ cutoff versus the exact Tracy–Young–Mason $F_{p, m - p}$ cutoff when only $m = 25$ baseline runs are available for $p = 6$ extruder channels.',
        '**[Extend — Implement It Yourself]** Implement Lowry\'s Multivariate EWMA recursion $\\mathbf{z}\\mathstrut_i = \\lambda (\\mathbf{x}\\mathstrut_i - \\boldsymbol{\\mu}) + (1 - \\lambda)\\mathbf{z}\\mathstrut_{i-1}$ with exact finite-sample covariance scaling $c_i = [\\lambda / (2 - \\lambda)][1 - (1 - \\lambda)^{2i}]$ in plain NumPy, and verify machine-precision agreement with `mspc.mewma`.',
    ],
    '03_pca_fault_diagnosis': [
        '**[Verify]** Fit a 3-component PCA monitoring model (`mspc.pca_monitor`) to the 160 normal runs of `extruder_mspc`. Compare in-model $T^2$ and residual $Q$ alarm rates across the 30 screen-clogging runs versus the 30 Zone-3 thermocouple drift runs.',
        '**[Diagnose]** Apply single-sensor reconstruction (`model.isolate_sensor_fault`) across all 30 Zone-3 thermocouple drift observations in `extruder_mspc`, verify that sensor index 2 (`T_zone3_c`) minimizes reconstructed $Q$ on every run, and compare its estimated drift magnitude against the true $+3.6$ $^\\circ\\mathrm{C}$ offset.',
        '**[Extend — Implement It Yourself]** Compute the Jackson–Mudholkar three-moment normal approximation cutoff $Q_{\\alpha}$ directly from the residual covariance eigenvalues $\\lambda_{a+1}, \\dots, \\lambda_p$ in plain NumPy and verify exact agreement with `PCAMonitorModel.q_ucl`.',
    ],
    '04_profiles_and_changepoints': [
        '**[Verify]** Transform `carreau_flow_profiles` into log-viscosity versus log-shear-rate coordinates, run `changepoint.profile_monitor` using the first 22 batches as baseline, and verify that all 6 out-of-control molecular-weight and polydispersity batches (`23`–`28`) trigger profile alarms.',
        '**[Diagnose]** Simulate a three-regime catalytic reactor pressure-drop log with two step jumps and compare `changepoint.pelt` under penalty multipliers spanning $0.5 \\ln N$ to $4 \\ln N$, showing how under-penalization fragments noise while BIC (with $\\approx 2 \\ln N$ for mean-only shifts) recovers the true regime boundaries.',
        '**[Extend — Implement It Yourself]** Write a self-contained dynamic-programming mean-shift segmentation solver in plain NumPy for fixed penalty $\\beta_{\\mathrm{pen}}$ and verify that its detected change-points and total penalized cost match `changepoint.pelt`.',
    ],
    '05_interval_censoring_competing_risks': [
        '**[Diagnose]** Simulate 200 elastomer seal failure times from a Weibull distribution (with $\\beta = 2.6, \\eta = 1200$ h) inspected only every $\\Delta t = 300$ h. Compare right-endpoint substitution, midpoint substitution, and exact interval-censored likelihood (`censored.fit_interval`) on $\\hat\\beta$ and $\\hat B_{10}$.',
        '**[Verify]** On a dual-mode catalyst tube dataset failing either by thermal sintering (Cause 1) or weld creep (Cause 2) plus surviving censored tubes, verify that Aalen–Johansen Cumulative Incidence Functions (`censored.competing_risks`) satisfy $\\hat S(t) + \\mathrm{CIF}\\mathstrut_1(t) + \\mathrm{CIF}\\mathstrut_2(t) = 1$ at every event time whereas naive $1 - \\hat S_{\\mathrm{KM}, k}(t)$ sums exceed $1 - \\hat S(t)$.',
        '**[Extend — Implement It Yourself]** Implement Turnbull\'s self-consistent EM loop over candidate equivalence intervals in plain NumPy and verify convergence against `censored.turnbull` on periodic heat-exchanger tube inspection intervals.',
    ],
    '06_accelerated_life_testing': [
        '**[Verify]** Fit both lognormal and Weibull Arrhenius ALT models (`alt.fit_arrhenius`) to `nelson_insulation`, compare their AIC scores and estimated activation energies $E_a$ in eV, and project median and $B_{10}$ insulation life at the $130$ $^\\circ\\mathrm{C}$ design rating.',
        '**[Diagnose]** Simulate a two-mechanism polymer aging experiment where temperatures up to $140$ $^\\circ\\mathrm{C}$ follow Weibull shape $\\beta = 2.8$ while over-stressing at $180$ $^\\circ\\mathrm{C}$ triggers thermal decomposition with $\\beta = 6.5$. Show how `alt.test_common_shape` flags the invalid high-stress regime.',
        '**[Extend — Implement It Yourself]** Write the right-censored Inverse-Power-Law Weibull log-likelihood in plain NumPy/SciPy for ceramic capacitor dielectric breakdown across voltage levels, maximize it, and verify agreement with `alt.fit_ipl`.',
    ],
    '07_degradation_and_rul': [
        '**[Verify]** Fit a monotone Gamma degradation process (`degradation.fit_gamma_process`) to `battery_degradation` (`threshold = 20.0` % capacity loss), estimate the fleet $B_{10}$ cycle life, and track how conditional Remaining Useful Life (`update_rul`) narrows for Cell 1 at 150, 300, and 450 cycles.',
        '**[Diagnose]** Compare fitting a reversible Wiener degradation model versus a monotone Gamma process to low-drift polymer coating thickness loss, quantifying the unphysical probability of negative degradation increments implied by Wiener diffusion over short inspection intervals.',
        '**[Extend — Implement It Yourself]** Derive and evaluate the closed-form Wiener increment MLE — $\\hat\\eta = \\sum \\Delta y / \\sum \\Delta t$ and $\\hat\\sigma_B^2 = m^{-1}\\sum (\\Delta y - \\hat\\eta \\Delta t)^2 / \\Delta t$ — plus exact Inverse-Gaussian first-passage quantiles in plain SciPy, verifying agreement with `degradation.fit_wiener`.',
    ],
    '08_repairable_systems': [
        '**[Diagnose]** Sort the 71 inter-failure gaps of `uss_halfbeak` as if they were independent identically distributed component lifetimes and compare the resulting naive renewal forecast against `repairable.laplace_trend_test` and `repairable.crow_amsaa`, quantifying how severely the i.i.d. fallacy understates late-life failure rate.',
        '**[Verify]** Using the fitted Crow–AMSAA power-law parameters on `uss_halfbeak`, compute the cost-minimizing major overhaul interval (`optimal_overhaul_time`) when an unplanned failure repair costs 2 500 USD and a scheduled overhaul costs 28 000 USD.',
        '**[Extend — Implement It Yourself]** Implement Nelson\'s nonparametric Mean Cumulative Function step increments $\\Delta \\widehat{\\mathrm{MCF}}(t_j) = d_j / R(t_j)$ across a fleet of censored chemical transfer pumps in plain NumPy and verify exact agreement with `repairable.mcf`.',
    ],
    '09_extreme_value_gev': [
        '**[Verify]** Fit GEV models to both `summer_max_c` and negated `winter_min_c` in `astana_steppe_extremes` using `extremes.fit_gev`, interpret the sign of $\\hat\\xi$, and compute 50-year and 100-year design return temperatures with profile-likelihood versus delta-method 95 % intervals.',
        '**[Diagnose]** Extrapolate a naive Gaussian fit $\\bar x + z_{1 - 1/T} s$ on heavy-tailed Fréchet maxima with $\\xi = +0.28$ at $T = 100$ years and quantify how severely bell-curve tail extrapolation underestimates extreme structural wind/thermal loads.',
        '**[Extend — Implement It Yourself]** Compute Hosking\'s unbiased sample probability-weighted moments $b_0, b_1, b_2$ and L-moment GEV parameter estimates in plain NumPy, verifying agreement with `extremes.fit_gev(..., method=\'lmoments\')`.',
    ],
    '10_peaks_over_threshold_gpd': [
        '**[Verify]** Plot the Mean Residual Life curve (`extremes.mean_residual_life`) across candidate thresholds $u \\in [70, 180]$ $\\mu\\mathrm{m}$ on `duplex_pitting_coupons`, fit a Generalized Pareto model above $u = 110$ $\\mu\\mathrm{m}$, and upscale from the 24 scanned coupons covering $0.24$ $\\mathrm{m}^2$ to a $240$ $\\mathrm{m}^2$ brine-header pipe (a 1000-fold area increase) to estimate the probability of exceeding a $1200$ $\\mu\\mathrm{m}$ corrosion allowance.',
        '**[Diagnose]** Sweep the GPD threshold $u$ from too low (bias from bulk non-tail pits) to too high (variance explosion from small exceedance count $n_u$ values) and inspect stability of the modified scale $\\hat\\sigma^{\\ast} = \\hat\\sigma_u - \\hat\\xi u$ and $\\hat\\xi$.',
        '**[Extend — Implement It Yourself]** Write the Generalized Pareto log-likelihood with smooth $\\xi \\to 0$ exponential fallback in plain NumPy/SciPy, maximize it on pit exceedances, and verify agreement with `extremes.fit_gpd`.',
    ],
    '11_structural_reliability_form': [
        '**[Verify]** For a thin-walled composite/alloy pressure vessel with limit state $g(Y, P, t, R) = Y t / R - P$ under lognormal yield strength $Y$, Gumbel peak surge pressure $P$, and normal wall thickness $t$ and radius $R$, compute the Hasofer–Lind reliability index $\\beta_{\\mathrm{HL}}$, sensitivity cosines $\\boldsymbol{\\alpha}$, SORM correction, and design-point Importance Sampling check.',
        '**[Diagnose]** Introduce positive correlation $\\rho = 0.5$ between internal temperature-induced pressure surge and strength degradation via `corr=` in `structural.form`, and quantify how ignoring correlation overstates $\\beta_{\\mathrm{HL}}$.',
        '**[Extend — Implement It Yourself]** Implement the HL-RF fixed-point iteration in standard normal space $\\mathbf{u}\\mathstrut_{k+1} = [(\\nabla G^{\\mathsf{T}}\\mathbf{u}\\mathstrut_k - G(\\mathbf{u}\\mathstrut_k)) / \\lVert \\nabla G \\rVert^2] \\nabla G$ on a two-variable limit state in plain NumPy and verify exact agreement with `structural.form`.',
    ],
    '12_fdr_and_conformal_prediction': [
        '**[Diagnose]** Simulate screening $m = 300$ candidate catalyst descriptors where $270$ are pure noise and $30$ carry a true $+3.2\\sigma$ yield effect. Compare unadjusted $p < 0.05$, Bonferroni $\\alpha / m$, and Benjamini–Hochberg FDR (`selective.fdr_control`) on false discoveries and true catalyst hits recovered.',
        '**[Verify]** On a heteroscedastic shear-viscosity surrogate whose residual scatter grows proportionally with shear stress, compare empirical 90 % coverage and conditional width of unweighted split conformal intervals versus locally scaled split conformal intervals (`selective.conformal_split`).',
        '**[Extend — Implement It Yourself]** Implement Barber et al.\'s Jackknife+ prediction interval for linear regression via explicit $n$ fold leave-one-out refits and verify machine-precision agreement with the fast hat-matrix solver `selective.jackknife_plus_linear`.',
    ],
    '13_bayesian_reliability': [
        '**[Verify]** Plan a zero-failure qualification test (`bayes.weibayes_zero_failure`) to demonstrate $R(2000\\text{ h}) \\ge 0.90$ at 95 % confidence when only $n = 6$ hydrogen regulator valves are available and elastomer/fatigue physics establishes $\\beta \\approx 2.8$. Compare required test hours across $\\beta \\in \\{1.0, 2.0, 2.8, 3.5\\}$.',
        '**[Diagnose]** Evaluate the full 2D posterior (`bayes.bayesian_weibull_grid`) on 6 valves surviving $2400$ h with 0 failures under narrow versus wide lognormal priors on $\\beta$, auditing how strongly $B_{10}$ lower bounds depend on prior shape certainty.',
        '**[Extend — Implement It Yourself]** Implement a 1D Newton/bisection solver for the shortest 95 % Highest Posterior Density (HPD) interval of an asymmetric $\\mathrm{Beta}(2, 14)$ defect-rate posterior and verify exact agreement with `bayes.beta_binomial`.',
    ],
    '14_mcmc_physical_calibration': [
        '**[Verify]** Sample the joint posterior of the two parameters $(b_1, b_2)$ in NIST `nist_boxbod` using `mcmc.ensemble_sampler` and `mcmc.hmc`, verify multi-chain convergence with $\\hat R < 1.03$ and $\\mathrm{ESS} > 300$, and propagate posterior draws into 95 % BOD kinetic predictive bands.',
        '**[Diagnose]** Fit consecutive first-order catalytic reaction kinetics $A \\xrightarrow{k_1} B \\xrightarrow{k_2} C$ from noisy measurements of intermediate $B(t)$ when $k_1$ and $k_2$ are nearly equal, contrasting the curved two-mode/ridge MCMC posterior against misleading local Gaussian error ellipses.',
        '**[Extend — Implement It Yourself]** Implement a two-chain Random-Walk Metropolis sampler and Vehtari\'s split $\\hat R$ convergence diagnostic in plain NumPy on a correlated bivariate posterior, verifying agreement with `mcmc.split_rhat`.',
    ],
    '15_hierarchical_and_discrepancy': [
        '**[Verify]** Apply `hierarchical.partial_pooling` to `polymer_heats_hierarchical` across 12 polyamide synthesis lots with $n_j \\in [3, 10]$, plot the shrinkage of the $n_j = 3$ small lots toward the grand mean, and compare interval widths against unpooled lot estimates.',
        '**[Diagnose]** Fit a simplified power-law viscosity model $\\eta_{\\mathrm{phys}}(\\dot\\gamma) = K \\dot\\gamma^{n - 1}$ to true Carreau–Yasuda plateau-to-thinning data across increasing measurement precision: show with `hierarchical.calibrate_with_discrepancy` how white-noise calibration locks onto biased $(K, n)$ with falsely tiny error bars while a GP discrepancy term restores honest uncertainty.',
        '**[Extend — Implement It Yourself]** Solve the Mandel–Paule interlaboratory consensus variance equation $\\sum (y_i - \\hat\\mu(\\tau^2))^2 / (s_i^2 + \\tau^2) = k - 1$ via `scipy.optimize.brentq` on 7 rheology round-robin labs and verify exact agreement with `hierarchical.consensus_metrology`.',
    ],
    '16_sequential_testing_sprt': [
        '**[Verify]** Size a sequential destructive burst-pressure test (`sequential.sprt_normal` and `sprt_oc_asn`) comparing $\\mu_0 = 42.0$ MPa against $\\mu_1 = 39.5$ MPa at $\\sigma = 3.0$ MPa, $\\alpha = 0.05$, and $\\beta = 0.10$, verifying by Monte Carlo simulation that Wald\'s SPRT cuts average specimens tested by roughly half relative to a fixed $n$ test.',
        '**[Diagnose]** Simulate peeking after every 5 runs in a 25-run catalyst trial using naive $p < 0.05$ stopping, quantify the Type-I false-alarm inflation above 5 %, and show how O\'Brien–Fleming boundaries (`sequential.group_sequential_bounds`) restore exact 5 % overall Type-I error.',
        '**[Extend — Implement It Yourself]** Implement the sequential Gaussian quadrature convolution of Brownian-motion increments across $K = 4$ interim looks to solve for Pocock\'s constant $Z$ boundary $c_P$ at $\\alpha = 0.05$, verifying exact agreement with `sequential.group_sequential_bounds(..., design=\'pocock\')`.',
    ],
}
