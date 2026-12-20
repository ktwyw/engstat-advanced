<div align="center">

# Advanced Engineering Statistics in Python

## Volume II · When real chemical, rheological, and materials data break simple textbook assumptions — learned step by step in Python

**An open online textbook of 32 executed Jupyter notebooks — 16 chapters and 16 worked-solution tutorials (48 exercises) — paired with `engstat_adv`, a lightweight NumPy/SciPy library for multivariate process monitoring, accelerated life and degradation reliability, extreme value risk, and Bayesian/sequential decisions.**

[![Read the Online Book](https://img.shields.io/badge/read%20online-ktwyw.github.io%2Fengstat--advanced-0a66c2)](https://ktwyw.github.io/engstat-advanced/)
[![book](https://github.com/ktwyw/engstat-advanced/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engstat-advanced/)
[![tests](https://github.com/ktwyw/engstat-advanced/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engstat-advanced/actions/workflows/tests.yml)
[![notebooks](https://img.shields.io/badge/notebooks-16%20chapters%20%2B%2016%20solutions-007ec6)](#chapters-and-worked-solutions)
[![validation](https://img.shields.io/badge/verified-202%2F202%20reference%20checks-brightgreen)](docs/VALIDATION.md)
[![companion](https://img.shields.io/badge/Volume%20I-ktwyw.github.io%2Fengstat-5c2d91)](https://ktwyw.github.io/engstat/)
[![python](https://img.shields.io/badge/python-3.10%E2%80%933.14-blue)](pyproject.toml)
[![code license](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![content license](https://img.shields.io/badge/text%20%26%20figures-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

</div>

| | |
|:-:|:-:|
| [<img src="docs/images/mspc_ellipse.gif" width="410" alt="Animation of Hotelling T2 ellipse catching an off-diagonal drift missed by two separate univariate Shewhart limits">](https://ktwyw.github.io/engstat-advanced/notebooks/multivariate-spc)<br><sub><b>Why watching sensors one at a time fails (Chs. 02–03):</b> Correlated extruder pressure and torque live inside a tilted ellipse; an off-diagonal fault stays inside both separate &plusmn;3&sigma; walls while crossing Hotelling's <i>T</i><sup>2</sup> boundary.</sub> | [<img src="docs/images/degradation_rul.gif" width="410" alt="Animation of cyclic battery capacity-fade inspections narrowing Remaining Useful Life distribution">](https://ktwyw.github.io/engstat-advanced/notebooks/degradation-and-rul)<br><sub><b>Predicting lifetime before failure happens (Ch. 07):</b> As cyclic Li-ion capacity fade approaches the 20 % end-of-life threshold, each inspection updates and narrows Remaining Useful Life (RUL).</sub> |

In Volume I ([**online textbook**](https://ktwyw.github.io/engstat/) · [**`engstat` repository**](https://github.com/ktwyw/engstat)), standard formulas assume measurements arrive **one variable at a time**, readings are **independent from sample to sample**, lifetimes are recorded **under normal service stress**, and decisions wait for a **fixed sample size $n$**.

Real chemical reactors, polymer extruders, rheometers, battery cyclers, and corrosion inspections break all four assumptions. Volume II (**`engstat-advanced`**) picks up right where Volume I stops, keeping the **same clear, intuition-first teaching style**:

1. **Show where the simple formula breaks** on a concrete chemical, rheological, or materials problem.
2. **Explain the governing idea in plain English** before writing any `$$...$$` equation.
3. **Build the core solver in ~15 lines of commented plain NumPy** so every step is transparent.
4. **Cross-check in one line with `engstat_adv`** and inspect annotated 180-DPI multi-panel figures.
5. **Reinforce with self-check cards and 3 graded exercises**, each solved step by step in [`solutions/`](solutions/).

---

## Read Online or Run in 60 Seconds

- **Read in your browser (zero install):** [**https://ktwyw.github.io/engstat-advanced/**](https://ktwyw.github.io/engstat-advanced/)
- **Run in Google Colab (zero install):** Open any notebook in [`notebooks/`](notebooks/) or [`solutions/`](solutions/) and click **Open in Colab** at the top.
- **Run locally on your machine:**

```bash
git clone https://github.com/ktwyw/engstat-advanced.git
cd engstat-advanced
pip install -e ".[notebooks]"
jupyter lab notebooks/01_autocorrelated_spc.ipynb
```

---

## Which Chapter Answers My Question?

| When Your Engineering Problem Looks Like This... | Go To |
| :--- | :--- |
| "My continuous reactor or furnace is sampled every 2 minutes, and standard control charts ring false alarms constantly." | [**Ch. 01**](notebooks/01_autocorrelated_spc.ipynb) |
| "My extruder streams 8 correlated temperatures, pressures, and viscosities — is the die clogging, or did one thermocouple drift?" | [**Ch. 02**](notebooks/02_multivariate_spc.ipynb) · [**Ch. 03**](notebooks/03_pca_fault_diagnosis.ipynb) (PCA fault isolation) |
| "Each polymer batch produces an entire shear-thinning viscosity curve $\eta(\dot\gamma)$ instead of one scalar number — how do I monitor a curve?" | [**Ch. 04**](notebooks/04_profiles_and_changepoints.ipynb) (profiles, PELT & online BOCPD) |
| "Cracks are checked only at scheduled turnarounds, or parts fail from two competing mechanisms (sintering vs. weld creep)." | [**Ch. 05**](notebooks/05_interval_censoring_competing_risks.ipynb) |
| "Zero insulation units failed at 150 °C — how do elevated-temperature tests at 170–220 °C project 10-year service life at 130 °C?" | [**Ch. 06**](notebooks/06_accelerated_life_testing.ipynb) |
| "Our batteries or polymer seals haven't failed yet, but capacity or modulus is drifting — how many cycles of life remain?" | [**Ch. 07**](notebooks/07_degradation_and_rul.ipynb) |
| "A repaired pump or engine is not 'as good as new' — how do we model worsening breakdown frequency and pick an overhaul interval?" | [**Ch. 08**](notebooks/08_repairable_systems.ipynb) |
| "What 100-year extreme winter/summer temperature must our steppe cooling system survive, or will corrosion pits perforate 240 m² of pipe?" | [**Ch. 09**](notebooks/09_extreme_value_gev.ipynb) (GEV) · [**Ch. 10**](notebooks/10_peaks_over_threshold_gpd.ipynb) (GPD pit upscaling) |
| "How do correlated non-normal pressure surges and alloy strengths combine into a $10^{-5}$ vessel burst probability?" | [**Ch. 11**](notebooks/11_structural_reliability_form.ipynb) (FORM, SORM & Importance Sampling) |
| "I am screening 300 catalyst descriptors — how do I control false discoveries and put distribution-free bands on surrogate predictions?" | [**Ch. 12**](notebooks/12_fdr_and_conformal_prediction.ipynb) (Benjamini–Hochberg FDR & Conformal) |
| "Only 6 hydrogen valves can be tested and zero failed — how much test time proves 90 % reliability using prior physics on $\beta$?" | [**Ch. 13**](notebooks/13_bayesian_reliability.ipynb) |
| "My reaction-kinetics or viscoelastic parameters form a curved banana ridge, or my simplified power-law model has systematic curvature bias." | [**Ch. 14**](notebooks/14_mcmc_physical_calibration.ipynb) (MCMC) · [**Ch. 15**](notebooks/15_hierarchical_and_discrepancy.ipynb) (hierarchical pooling & discrepancy) |
| "Can I stop an expensive destructive burst test at specimen 6 instead of 15 without inflating my false-alarm risk?" | [**Ch. 16**](notebooks/16_sequential_testing_sprt.ipynb) (Wald SPRT & O'Brien–Fleming bounds) |

---

## Quick Start in Python

`engstat_adv` requires only **NumPy** and **SciPy** at runtime (`Matplotlib` loads on demand for plotting):

```python
import numpy as np
import engstat_adv as esa

# 1. Isolate a drifting thermocouple on an 8-sensor polymer melt extruder (Chapter 03)
ext = esa.datasets.load("extruder_mspc")
cols = ["T_zone1_c", "T_zone2_c", "T_zone3_c", "T_melt_c", "screw_rpm", "torque_nm", "die_pressure_mpa", "slit_eta_pas"]
X_ext = np.column_stack([ext[c] for c in cols])
pca = esa.mspc.pca_monitor(X_ext[:160], n_components=3, alpha=0.01)
iso = pca.isolate_sensor_fault(X_ext[195])
print(f"Faulty sensor: {cols[iso.best_sensor]} | Q drops {iso.q_original:.1f} -> {iso.q_reconstructed[iso.best_sensor]:.2f} (UCL = {pca.q_ucl:.2f})")
# -> Faulty sensor: T_zone3_c | Q drops 2.0 -> 0.22 (UCL = 0.30)

# 2. Arrhenius accelerated thermal life extrapolation to 130 degC service rating (Chapter 06)
ins = esa.datasets.load("nelson_insulation")
alt_fit = esa.alt.fit_arrhenius(ins["hours"], ins["temp_c"], ins["failed"], dist="lognorm")
use130 = alt_fit.predict_use(130.0, p=10.0)
print(f"Ea = {alt_fit.activation_energy_ev:.3f} eV | 130 C B10 = {use130.b_life:.0f} h (95% CI [{use130.b_life_ci[0]:.0f}, {use130.b_life_ci[1]:.0f}] h)")
# -> Ea = 0.855 eV | 130 C B10 = 21938 h (95% CI [11781, 40852] h)

# 3. Li-ion pouch-cell Gamma degradation and live Remaining Useful Life at cycle 300 (Chapter 07)
bat = esa.datasets.load("battery_degradation")
g_fit = esa.degradation.fit_gamma_process(bat["cycles"], bat["capacity_loss_pct"], bat["cell_id"], threshold=20.0)
rul = g_fit.update_rul(current_time=300.0, current_deg=9.8)
print(f"Fleet B10 = {g_fit.b_life(10):.0f} cycles | Cell RUL from 9.8% loss = {rul.median_rul:.0f} cycles (95% CI [{rul.ci[0]:.0f}, {rul.ci[1]:.0f}])")
# -> Fleet B10 = 520 cycles | Cell RUL from 9.8% loss = 314 cycles (95% CI [216, 425])

# 4. Upscale 24 duplex stainless pitting coupons (0.24 m^2) 1000x to 240 m^2 piping (Chapter 10)
pits = esa.datasets.load("duplex_pitting_coupons")
gpd = esa.extremes.fit_gpd(pits["depth_um"], threshold=110.0)
up = gpd.upscale_area(area_ratio=1000.0, wall_thickness=1200.0)
print(f"1000x area median max pit = {up.median_max_depth:.0f} um (95th pct = {up.q95_max_depth:.0f} um) | P(depth > 1200 um) = {up.exceed_prob_wall:.3f}")
# -> 1000x area median max pit = 1182 um (95th pct = 1567 um) | P(depth > 1200 um) = 0.455

# 5. Hierarchical partial pooling across 12 polyamide viscosity lots & Wald SPRT test savings (Chapters 15-16)
lots = esa.datasets.load("polymer_heats_hierarchical")
pool = esa.hierarchical.partial_pooling(lots["ln_eta0"], lots["lot_id"])
sprt_plan = esa.sequential.sprt_oc_asn([42.0, 39.5], theta0=42.0, theta1=39.5, alpha=0.05, beta=0.10, kind="normal", sigma=3.0)
print(f"Grand mean ln(eta0) = {pool.grand_mean:.3f} (tau = {pool.tau_between:.3f}) | SPRT ASN at H0 = {sprt_plan.asn[0]:.1f} vs fixed n = {sprt_plan.fixed_n}")
# -> Grand mean ln(eta0) = 6.722 (tau = 0.106) | SPRT ASN at H0 = 5.7 vs fixed n = 13
```

---

## Visual Tour Across the Four Pillars

| | |
|:-:|:-:|
| [<img src="docs/images/alt_arrhenius.gif" width="410" alt="Animation of Arrhenius thermal accelerated life testing extrapolation">](https://ktwyw.github.io/engstat-advanced/notebooks/accelerated-life-testing)<br><sub><b>Ch. 06 · Thermal Acceleration:</b> Elevated-temperature aging distributions linked by activation energy <i>E<sub>a</sub></i> project 10-year service life bounds.</sub> | [<img src="docs/images/sprt_walk.gif" width="410" alt="Animation of Wald SPRT log-likelihood trajectories hitting stopping walls">](https://ktwyw.github.io/engstat-advanced/notebooks/sequential-testing-sprt)<br><sub><b>Ch. 16 · Early Sequential Stopping:</b> Cumulative log-likelihood evidence stops destructive tests in roughly half the fixed-<i>n</i> run count.</sub> |
| [<img src="docs/images/pca_extruder_faults.png" width="415" alt="PCA residual Q chart and Dunia-Qin sensor fault reconstruction on an 8-sensor polymer melt extruder">](https://ktwyw.github.io/engstat-advanced/notebooks/pca-fault-diagnosis)<br><sub><b>Ch. 03 · Extruder Fault Isolation:</b> PCA residual <i>Q</i> detects off-plane upsets and pinpoints Zone-3 thermocouple drift (#3) vs. screen-pack clogging.</sub> | [<img src="docs/images/rheology_profiles.png" width="415" alt="Carreau-Yasuda shear-viscosity flow curves across 28 polymer batches and profile Hotelling T2 chart">](https://ktwyw.github.io/engstat-advanced/notebooks/profiles-and-changepoints)<br><sub><b>Ch. 04 · Rheological Flow-Curve Monitoring:</b> Profile <i>T</i><sup>2</sup> flags all 6 batches with shifted molecular weight or polydispersity.</sub> |
| [<img src="docs/images/pitting_gev_gpd.png" width="415" alt="Astana steppe GEV return levels and Generalized Pareto pitting-corrosion area upscaling">](https://ktwyw.github.io/engstat-advanced/notebooks/peaks-over-threshold-gpd)<br><sub><b>Chs. 09–10 · Climate & Corrosion Extremes:</b> Continental steppe GEV return temperatures and 1000&times; pipeline pitting-corrosion upscaling.</sub> | [<img src="docs/images/mcmc_hierarchical.png" width="415" alt="Curved reaction-kinetics MCMC posterior ridge and hierarchical partial pooling across 12 polymer synthesis lots">](https://ktwyw.github.io/engstat-advanced/notebooks/hierarchical-and-discrepancy)<br><sub><b>Chs. 14–15 · Kinetics Ridges & Multi-Lot Pooling:</b> Curved MCMC posteriors vs. Gaussian ellipses and shrinkage across 12 polyamide viscosity lots.</sub> |

---

<a id="chapters-and-worked-solutions"></a>

## Chapters and Worked Solutions (`01`–`16`)

| Ch | Chapter Notebook | Worked Solutions | Engineering Case Studies & Methods |
|:---:|---|:-:|---|
| **Part&nbsp;I** | **Autocorrelated & Multivariate Process Monitoring** | | |
| `01` | [Autocorrelated Process Streams and Innovation Charts](notebooks/01_autocorrelated_spc.ipynb) | [S01](solutions/01_solutions.ipynb) | Why continuous CSTR residence time shrinks moving ranges; $n_{\mathrm{eff}}$ and $\mathrm{AR}(p)$ one-step innovation charts |
| `02` | [Multivariate Control Charts: Hotelling T2, MEWMA & MCUSUM](notebooks/02_multivariate_spc.ipynb) | [S02](solutions/02_solutions.ipynb) | Correlated polymer/alloy properties, Phase I Beta vs. Phase II Tracy–Young–Mason $F$ limits, MEWMA & Crosier MCUSUM |
| `03` | [PCA Latent-Space Monitoring (T2 + Q) and Sensor Fault Isolation](notebooks/03_pca_fault_diagnosis.ipynb) | [S03](solutions/03_solutions.ipynb) | 8-sensor polymer melt extruder: Jackson–Mudholkar $Q$ limit, contributions, and Dunia–Qin sensor fault reconstruction |
| `04` | [Rheological Profile Monitoring and Change-Point Detection](notebooks/04_profiles_and_changepoints.ipynb) | [S04](solutions/04_solutions.ipynb) | Monitoring full Carreau–Yasuda $\eta(\dot\gamma)$ flow curves per batch, exact $O(N)$ PELT segmentation, and online BOCPD |
| **Part&nbsp;II** | **Accelerated Life, Degradation & Repairable Systems** | | |
| `05` | [Interval Censoring, Turnbull Survival & Competing Risks](notebooks/05_interval_censoring_competing_risks.ipynb) | [S05](solutions/05_solutions.ipynb) | Scheduled turnaround crack brackets, Turnbull EM curve, and competing sintering vs. weld-creep failure modes (CIF) |
| `06` | [Accelerated Life Testing: Arrhenius Thermal & Inverse-Power-Law Models](notebooks/06_accelerated_life_testing.ipynb) | [S06](solutions/06_solutions.ipynb) | Nelson Class-B motor insulation (from $150\text{–}220$ $^\circ\mathrm{C}$ down to $130$ $^\circ\mathrm{C}$ service), activation energy $E_a$, and constant $\beta$ mechanism checks |
| `07` | [Degradation-Path Reliability and Remaining Useful Life](notebooks/07_degradation_and_rul.ipynb) | [S07](solutions/07_solutions.ipynb) | NMC Li-ion pouch-cell Gamma capacity fade and Wiener elastomer stiffening with live conditional RUL updating |
| `08` | [Repairable Systems: Crow–AMSAA Processes and MCF](notebooks/08_repairable_systems.ipynb) | [S08](solutions/08_solutions.ipynb) | USS *Halfbeak* 71 engine failures (*Ascher's fallacy*), Laplace trend test, Nelson fleet MCF, and optimal overhaul age |
| **Part&nbsp;III** | **Extreme Values, Structural Risk & Modern Screening** | | |
| `09` | [Block Maxima and Generalized Extreme Value Return Levels](notebooks/09_extreme_value_gev.ipynb) | [S09](solutions/09_solutions.ipynb) | Astana continental steppe 100-year cooling/heating return levels, Hosking L-moments, and asymmetric profile CIs |
| `10` | [Peaks Over Threshold and Pitting-Corrosion Upscaling](notebooks/10_peaks_over_threshold_gpd.ipynb) | [S10](solutions/10_solutions.ipynb) | Mean Residual Life threshold plots and Generalized Pareto $1000\times$ coupon-to-pipeline corrosion wall-perforation risk |
| `11` | [Structural Limit States: FORM, SORM & Importance Sampling](notebooks/11_structural_reliability_form.ipynb) | [S11](solutions/11_solutions.ipynb) | Correlated non-normal pressure-vessel burst probability via Nataf HL-RF FORM, Breitung SORM, and design-point IS |
| `12` | [False Discovery Control and Conformal Prediction Intervals](notebooks/12_fdr_and_conformal_prediction.ipynb) | [S12](solutions/12_solutions.ipynb) | Screening 300 catalyst descriptors with Benjamini–Hochberg FDR and distribution-free split / Jackknife+ conformal bands |
| **Part&nbsp;IV** | **Bayesian Calibration, Pooling & Sequential Decisions** | | |
| `13` | [Bayesian Inference and Zero-Failure Qualification](notebooks/13_bayesian_reliability.ipynb) | [S13](solutions/13_solutions.ipynb) | Zero-failure hydrogen valve qualification ("Weibayes" test sizing) and 2D prior-sensitivity quadrature audits |
| `14` | [MCMC Physical Calibration and Identifiability Ridges](notebooks/14_mcmc_physical_calibration.ipynb) | [S14](solutions/14_solutions.ipynb) | Consecutive catalytic kinetics $A \to B \to C$ and NIST `BoxBOD` posteriors via Goodman–Weare ensemble & HMC samplers |
| `15` | [Hierarchical Multi-Lot Pooling and Model Discrepancy](notebooks/15_hierarchical_and_discrepancy.ipynb) | [S15](solutions/15_solutions.ipynb) | Partial pooling across 12 polyamide $\ln\eta_0$ synthesis lots, Mandel–Paule consensus, and power-law vs. Carreau–Yasuda model bias |
| `16` | [Sequential Testing (Wald SPRT) and Interim Stopping](notebooks/16_sequential_testing_sprt.ipynb) | [S16](solutions/16_solutions.ipynb) | Cutting destructive test counts in half via Wald's SPRT and exact Pocock / O'Brien–Fleming interim stopping walls |

---

## Package Overview and Reference Verification

Every push executes `python docs/validate.py --check` ([`docs/VALIDATION.md`](docs/VALIDATION.md)), verifying all 15 modules in [`src/engstat_adv/`](src/engstat_adv/) against certified **NIST StRD** benchmarks (`Misra1a`, `BoxBOD`), archival reliability datasets (`nelson_insulation`, `uss_halfbeak`), published tabular constants (Tracy–Young–Mason, Jackson–Mudholkar, Jennison–Turnbull), `scipy`/`statsmodels` cross-checks, and analytical limit identities.

```text
engstat-advanced/
├── notebooks/        # 16 executed 180-DPI chapter notebooks (.ipynb)
├── solutions/        # 16 executed 180-DPI worked-solution notebooks (.ipynb, 48 solved exercises)
├── src/engstat_adv/  # Lightweight NumPy/SciPy package (15 core modules + lazy plotting/viz + 11 datasets)
├── docs/             # Study guide, plain-English glossary, theory derivations, validation report, 63 references
├── showcase/         # 200-DPI gallery & 130-DPI GIF generator (make_gallery.py)
├── tests/            # Unit, invariance/falsifiability, minimal-wheel, and 32-notebook GFM hygiene suites
└── myst.yml          # 37-page Jupyter Book 2 online textbook configuration
```

### Installation Options

Requires Python 3.10 or newer:

```bash
pip install -e .                 # minimal NumPy + SciPy statistical core only
pip install -e ".[viz]"          # plus Matplotlib publication plotting helpers
pip install -e ".[notebooks]"    # plus pandas, Pillow, and JupyterLab for all 32 notebooks
pip install -e ".[dev,book]"     # plus pytest, ruff, statsmodels, and Jupyter Book 2
```

---

## Companion Open Textbooks

- **Volume I:** [*Engineering Statistics in Python* (Online Book)](https://ktwyw.github.io/engstat/) · [`engstat` Repository](https://github.com/ktwyw/engstat) — 38 executed notebooks covering exploratory summaries, intervals, bootstrap, hypothesis/equivalence tests, calibration, ANOVA, $2^k$ DOE, univariate SPC, Gauge R&R, lot sampling, right-censored Weibull, and GUM uncertainty.
- **Specialized Statistics, Optimization & Error Analysis:** [`engdoe`](https://github.com/ktwyw/engdoe), [`engregress`](https://github.com/ktwyw/engregress), [`engstoch`](https://github.com/ktwyw/engstoch), [`engbayesopt`](https://github.com/ktwyw/engbayesopt), and [`error-analysis`](https://github.com/ktwyw/error-analysis).
- **Numerical Methods & Engineering Mathematics:** [`numerical-methods-101`](https://github.com/ktwyw/numerical-methods-101), [`engmath`](https://github.com/ktwyw/engmath), and [`engnumeric`](https://github.com/ktwyw/engnumeric).
- **Rheology & Complex Fluids Trilogies:** [`rheology-constitutive-laws`](https://github.com/ktwyw/rheology-constitutive-laws), [`rheometry-by-computing`](https://github.com/ktwyw/rheometry-by-computing), [`rheology-complex-fluids`](https://github.com/ktwyw/rheology-complex-fluids), [`computational-rheology-fundamentals`](https://github.com/ktwyw/computational-rheology-fundamentals), [`computational-rheology-applied`](https://github.com/ktwyw/computational-rheology-applied), and [`computational-rheology-advanced`](https://github.com/ktwyw/computational-rheology-advanced).

---

## Author, Citation, and License

**Yanwei Wang** · School of Engineering, Nazarbayev University, Astana, Kazakhstan  
[wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · GitHub [@ktwyw](https://github.com/ktwyw)

If you use this book or `engstat-advanced` in teaching or research, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{Wang2026engstat_advanced,
  author  = {Wang, Yanwei},
  title   = {Advanced Engineering Statistics in Python --- Volume II},
  version = {1.1.0},
  year    = {2026},
  url     = {https://github.com/ktwyw/engstat-advanced}
}
```

- **Code** (`src/engstat_adv/`, `tests/`, `tools/`, `showcase/`, notebook/solution builders): [MIT License](LICENSE).
- **Text, figures, animations, notebook outputs, and synthetic teaching CSVs**: [CC BY 4.0](DATA_LICENSE.md); bundled archival NIST datasets are public domain and published benchmark tables cite their original sources (see [`DATA_LICENSE.md`](DATA_LICENSE.md)).
