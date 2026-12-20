# Changelog

## [1.1.0] - 2026-12-20

Mathematical hardening, cross-volume navigation, pedagogical clarity, and visual-layout refinements across Volume II (`engstat-advanced`), expanding stratified reference verification to **202 / 202** checks.

- **Mathematical, numerical, and API upgrades (`src/engstat_adv/`, `docs/validate.py`, `tests/`):**
  - Added second-order midpoint density Taylor expansions via `log1p((hi - lo) / lo)` and safe exponent clipping in `censored.fit_interval` so ultra-narrow inspection brackets down to $10^{-13}$ converge warning-free to exact uncensored Weibull and lognormal MLEs.
  - Added rare-complement Breitung Laplace SORM and Importance Sampling when $\beta_{\mathrm{HL}} < 0$ with $G(\mathbf{0}) < 0$ and constant-limit-state gradient validation in `structural`; guarded zero singular values under ridge regularization and exact rational $\alpha$ IEEE-754 ULP boundaries in `selective.conformal_split` and `jackknife_plus_linear`.
  - Handled full-rank zero-residual `pca_monitor` (`n_components == p`), added Holmes–Mergen / Sullivan–Woodall successive-difference Phase I covariance estimation and dimension $p$ calibrated Nyström radial Markov-chain $\mathrm{ARL}_0$ thresholds in `mspc.mewma` and `mcusum`, and standardized startup innovations in `autocorr.residual_chart`.
  - Added single-survivor Poisson tail variance fallback in `repairable.mcf` and `beta_unbiased` on `CrowAMSAAFit`; fixed boundary $a \le 1, b \ge 1$ modes/HPDs in `bayes.beta_binomial` and multi-seed $C^1$ MAP location in `bayesian_weibull_grid`; implemented exact profiled joint REML in `hierarchical.partial_pooling`; preserved continuous exposure `fixed_n` in exponential `sequential.sprt_oc_asn`; removed the `plt.tight_layout` monkeypatch in `viz.py`; added `__dir__()` to `engstat_adv`, explicit `__all__` across all modules, translucent legend frames in `plotting.py`, and root `.gitattributes`, `CONTRIBUTING.md`, `showcase/README.md`, and `requirements.txt`.

- **Scientific, gallery, and equation-to-code alignment (`showcase/make_gallery.py`, `notebooks/`, `CITATION.cff`):**
  - Updated `showcase/make_gallery.py` so `pitting_gev_gpd.png` uses the Chapter 10 threshold $u = 110$ $\mu\mathrm{m}$ and upscales the full $0.24$ $\mathrm{m}^2$ 24-coupon survey $1000\times$ to $240$ $\mathrm{m}^2$ (yielding `median_max_depth` $\approx 1182$ $\mu\mathrm{m}$ median pit depth), `rheology_profiles.png` matches Chapter 04's quadratic Legendre–QR basis (`degree=2`) and $n - 1 = -0.62$ power-law slope annotation, and all gallery panel titles, legends, and callouts use LaTeX math symbols (`$^\circ\mathrm{C}$`, `$\mu\mathrm{m}$`, `$T^2$`).
  - Replaced the regularized Gauss–Newton covariance approximation in Chapter 14 Case Study 2 with the exact finite-difference negative Hessian Laplace covariance at $\hat{\mathbf{k}}\mathstrut_{\mathrm{MAP}}$.
  - Aligned Chapter 06 titles and `CITATION.cff` metadata (`Arrhenius Thermal & Inverse-Power-Law Models`) directly with the implemented `alt.fit_arrhenius` and `alt.fit_ipl` solvers.
- **Cross-volume navigation & pedagogical parity (`myst.yml`, `notebooks/`, `solutions/`, `docs/`):**
  - Linked Volume I ([`engstat` Online Book](https://ktwyw.github.io/engstat/) and [GitHub repository](https://github.com/ktwyw/engstat)) in `myst.yml` `site.actions`, `README.md`, `docs/intro.md`, `notebooks/README.md`, `solutions/README.md`, and the prerequisite header of all 16 chapters.
  - Added two-step plain-English formula lead-ins and Carreau–Yasuda regime explanations in Chapters 01–08, moved full self-check question prompts into clickable `<summary>` headers in Chapters 09–16, added panel-by-panel `How to Read the Figure` guides across Solutions 01–08, added `# [SYNTHETIC TEACHING DATASET]` source disclosures, and tuned figure axis headroom across chapters and solutions.
- **Bibliography & dataset licensing (`docs/references.md`, `DATA_LICENSE.md`):**
  - Expanded `docs/references.md` from 50 to 63 verified primary references and added explicit third-party archival dataset, benchmark-table, and palette attributions excluded from the author CC BY 4.0 claim in `DATA_LICENSE.md`.

## [1.0.0] - 2026-12-20

Initial flagship *Learning by Computing* open-textbook release of `engstat-advanced` (Volume II companion to `engstat`).

- **Lightweight NumPy/SciPy statistical package (`src/engstat_adv/`):**
  - 15 core modules (`autocorr`, `mspc`, `changepoint`, `censored`, `alt`, `degradation`, `repairable`, `extremes`, `structural`, `selective`, `bayes`, `mcmc`, `hierarchical`, `sequential`, `datasets`) requiring only `numpy>=1.24` and `scipy>=1.11` at runtime, plus lazy-loaded `plotting` and `viz` modules using the Josey et al. (*Nature* **636**, 635–639, 2024) 14-stop diverging scientific palette.
  - Bundled 4 verified archival benchmarks (`nist_misra1a`, `nist_boxbod`, `nelson_insulation`, `uss_halfbeak`) and 7 deterministically generated `# [SYNTHETIC TEACHING DATASET]` CSV files across chemical reaction engineering, rotational/inline rheometry, and materials reliability.
- **32 executed 180-DPI notebooks & 37-page MyST / Jupyter Book 2 online textbook (`myst.yml`, `notebooks/`, `solutions/`, `docs/`):**
  - 16 step-by-step chapters and 16 worked-solution tutorials (`48` solved exercises) leading with physical intuition before mathematical notation, ~15-line commented plain-NumPy implementations, annotated 180-DPI figures, `<details>` self-check cards, Colab badges, and standalone `importlib.util.find_spec` bootstrap cells.
  - Plain-English glossary and symbol reference (`docs/notation.md`), mathematical derivations (`docs/THEORY.md`), automated stratified validation report (`193/193` passing checks in `docs/validate.py` & `docs/VALIDATION.md`), and DOI/ISBN-verified bibliography (`docs/references.md`).
