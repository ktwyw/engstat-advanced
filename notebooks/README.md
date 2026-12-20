# Chapter Notebooks (`notebooks/`)

Sixteen executed 180-DPI chapters (`01`–`16`) forming Volume II of *Engineering Statistics in Python*. Each chapter begins by showing where an elementary assumption from Volume I ([online textbook](https://ktwyw.github.io/engstat/) · [`engstat` repository](https://github.com/ktwyw/engstat)) breaks on real chemical, rheological, or materials-engineering measurements, develops plain-English intuition before formulas, walks through a ~15-line plain-NumPy calculation, cross-checks with `engstat_adv`, and closes with `<details>` self-check cards and three graded exercises paired 1-to-1 with [`../solutions/`](../solutions/).

| Ch | Chapter Notebook | Worked Solutions | Study Time | Core Topic & Engineering Application |
|:---:|---|---|:---:|---|
| `01` | [Autocorrelated Process Streams and Innovation Charts](01_autocorrelated_spc.ipynb) | [S01](../solutions/01_solutions.ipynb) | 60 min | CSTR residence-time autocorrelation, $n_{\mathrm{eff}}$, $\mathrm{AR}(p)$ one-step innovation charts |
| `02` | [Multivariate Control Charts: Hotelling T2, MEWMA & MCUSUM](02_multivariate_spc.ipynb) | [S02](../solutions/02_solutions.ipynb) | 60 min | Correlated alloy/polymer quality vectors, Phase I Beta vs. Phase II $F$ limits, MEWMA & MCUSUM |
| `03` | [PCA Latent-Space Monitoring (T2 + Q) and Sensor Fault Isolation](03_pca_fault_diagnosis.ipynb) | [S03](../solutions/03_solutions.ipynb) | 75 min | 8-sensor polymer melt extruder: separating screen-pack clogging from Zone-3 thermocouple drift |
| `04` | [Rheological Profile Monitoring and Change-Point Detection](04_profiles_and_changepoints.ipynb) | [S04](../solutions/04_solutions.ipynb) | 60 min | Carreau–Yasuda batch flow-curve monitoring, exact $O(N)$ PELT, and online BOCPD |
| `05` | [Interval Censoring, Turnbull Survival & Competing Risks](05_interval_censoring_competing_risks.ipynb) | [S05](../solutions/05_solutions.ipynb) | 60 min | Periodic heat-exchanger/seal inspections, Turnbull EM, and competing failure modes (CIF) |
| `06` | [Accelerated Life Testing: Arrhenius Thermal & Inverse-Power-Law Models](06_accelerated_life_testing.ipynb) | [S06](../solutions/06_solutions.ipynb) | 75 min | Nelson Class-B motorette thermal endurance from $150\text{–}220$ $^\circ\mathrm{C}$ down to $130$ $^\circ\mathrm{C}$ & common $\beta$ checks |
| `07` | [Degradation-Path Reliability and Remaining Useful Life](07_degradation_and_rul.ipynb) | [S07](../solutions/07_solutions.ipynb) | 60 min | NMC Li-ion pouch-cell Gamma fade & elastomer stiffening RUL before catastrophic failure |
| `08` | [Repairable Systems: Crow–AMSAA Processes and MCF](08_repairable_systems.ipynb) | [S08](../solutions/08_solutions.ipynb) | 60 min | USS *Halfbeak* 71 engine failures, Laplace trend test, Nelson MCF, and optimal overhaul age |
| `09` | [Block Maxima and Generalized Extreme Value Return Levels](09_extreme_value_gev.ipynb) | [S09](../solutions/09_solutions.ipynb) | 90 min | Astana continental steppe extreme cooling/heating temperatures, Hosking L-moments, profile CIs |
| `10` | [Peaks Over Threshold and Pitting-Corrosion Upscaling](10_peaks_over_threshold_gpd.ipynb) | [S10](../solutions/10_solutions.ipynb) | 90 min | Duplex stainless-steel sour-brine coupon pit scans upscaled $1000\times$ to pipeline wall perforation |
| `11` | [Structural Limit States: FORM, SORM & Importance Sampling](11_structural_reliability_form.ipynb) | [S11](../solutions/11_solutions.ipynb) | 95 min | Correlated non-normal pressure-vessel burst & brittle-ceramic risk via Nataf HL-RF FORM/SORM |
| `12` | [False Discovery Control and Conformal Prediction Intervals](12_fdr_and_conformal_prediction.ipynb) | [S12](../solutions/12_solutions.ipynb) | 85 min | High-throughput catalyst descriptor screening (BH FDR) & distribution-free conformal rheology bounds |
| `13` | [Bayesian Inference and Zero-Failure Qualification](13_bayesian_reliability.ipynb) | [S13](../solutions/13_solutions.ipynb) | 90 min | Zero-failure hydrogen valve qualification ("Weibayes") & 2D prior-sensitivity auditing |
| `14` | [MCMC Physical Calibration and Identifiability Ridges](14_mcmc_physical_calibration.ipynb) | [S14](../solutions/14_solutions.ipynb) | 95 min | Consecutive catalytic kinetics $A \to B \to C$ & viscoelastic/NIST `BoxBOD` ensemble/HMC posteriors |
| `15` | [Hierarchical Multi-Lot Pooling and Model Discrepancy](15_hierarchical_and_discrepancy.ipynb) | [S15](../solutions/15_solutions.ipynb) | 90 min | Partial pooling across 12 polyamide viscosity lots, Mandel–Paule consensus, and power-law model bias |
| `16` | [Sequential Testing (Wald SPRT) and Interim Stopping](16_sequential_testing_sprt.ipynb) | [S16](../solutions/16_solutions.ipynb) | 85 min | Cutting destructive weld/membrane test counts in half via Wald SPRT & O'Brien–Fleming boundaries |

## Running and Rebuilding

```bash
python notebooks/build_notebooks.py            # rebuild and execute all 16 chapters
python notebooks/build_notebooks.py 03 07      # rebuild selected chapters only
python notebooks/build_notebooks.py --check    # verify stored .ipynb files match generator sources
```
