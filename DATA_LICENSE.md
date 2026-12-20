# Data, Text, and Figure Licensing & Provenance (`v1.1.0`, 2026-12-20)

## Dual-License Structure

- **Source code** (`src/engstat_adv/*.py`, `tests/`, `tools/`, `showcase/`, `notebooks/*.py`, `solutions/*.py`): licensed under the **[MIT License](LICENSE)**.
- **Original textbook prose, figures, animations, executed notebook outputs, and synthetic teaching CSV files**: licensed under **[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)** by Yanwei Wang (`School of Engineering, Nazarbayev University, Astana, Kazakhstan`), subject to the explicit third-party archival exclusions listed below.

---

## Bundled Dataset Provenance (`src/engstat_adv/data/`)

Every file in `src/engstat_adv/data/` and every dataset accessible through `engstat_adv.datasets` carries explicit provenance metadata (`engstat_adv.datasets.info(name)`). Synthetic teaching files are never presented as experimental measurements.

### 1. Public-Domain & Published Archival Benchmarks (`4` Files)

1. **`nist_misra1a.csv`** — Public-domain **NIST Statistical Reference Datasets (StRD)** nonlinear regression benchmark (`Misra1a`, Misra 1978, comprising $N = 14$ monomolecular water-vapor adsorption measurements on solid material, https://www.itl.nist.gov/div898/strd/).
2. **`nist_boxbod.csv`** — Public-domain **NIST StRD** nonlinear regression benchmark (`BoxBOD`, Box, Hunter & Hunter 1978, comprising $N = 6$ biochemical oxygen demand incubation kinetics observations, https://www.itl.nist.gov/div898/strd/).
3. **`nelson_insulation.csv`** — Published accelerated thermal life test of $N = 40$ Class-B electrical motorette insulation specimens — $10$ units each at $150, 170, 190,$ and $220$ $^\circ\mathrm{C}$ under Type-I right censoring, including zero failures at $150$ $^\circ\mathrm{C}$ through $8064$ h — from Nelson, W. B., & Hahn, G. J. (1972), *Technometrics* **14**(2), 247–269, and Nelson, W. B. (1990), *Accelerated Testing*, Wiley, Table 2.1.
4. **`uss_halfbeak.csv`** — Published recurrent unscheduled maintenance failure times comprising $N = 71$ cumulative operating-hour events up to `25.518` kh for the USS *Halfbeak* main propulsion diesel engine, from Ascher, H., & Feingold, H. (1984), *Repairable Systems Reliability*, Marcel Dekker, Table 3-3, p. 75.

### 2. Deterministic Synthetic Teaching Datasets (`7` Files — Tagged `# [SYNTHETIC TEACHING DATASET]`)

Generated deterministically by [`tools/make_course_data.py`](tools/make_course_data.py) with fixed `numpy.random.default_rng` seeds and physics-based governing equations in chemical engineering, rheology, and materials science:

5. **`cstr_autocorr.csv`** — `# [SYNTHETIC TEACHING DATASET]` Continuous stirred-tank reactor (CSTR) outlet conversion and jacket temperature stream of $N = 240$ samples at $\Delta t = 2$ min with residence-time $\mathrm{AR}(1)$ persistence $\phi_1 = 0.72$ and a catalyst-deactivation step shift after sample $160$.
6. **`extruder_mspc.csv`** — `# [SYNTHETIC TEACHING DATASET]` Eight-channel single-screw polymer melt extruder sensor log comprising $N = 220$ runs: $160$ in-control baseline runs, $30$ die-screen-pack clogging fault runs, and $30$ Zone-3 thermocouple drift fault runs.
7. **`carreau_flow_profiles.csv`** — `# [SYNTHETIC TEACHING DATASET]` Rotational rheometer steady-shear viscosity curves $\eta(\dot\gamma)$ across $12$ shear rates $\dot\gamma \in [0.05, 500]$ $\mathrm{s}^{-1}$ for $28$ polymer melt batches: $22$ in-control Carreau–Yasuda batches and $6$ shifted molecular-weight or polydispersity batches.
8. **`battery_degradation.csv`** — `# [SYNTHETIC TEACHING DATASET]` Cyclic capacity-fade trajectories (% capacity loss across $0\text{–}500$ cycles toward a $20$ % end-of-life threshold) for $16$ NMC Li-ion pouch cells simulated from a monotone Gamma degradation process.
9. **`astana_steppe_extremes.csv`** — `# [SYNTHETIC TEACHING DATASET]` Sixty simulated annual extreme winter minimum and summer maximum dry-bulb ambient temperatures in degrees Celsius calibrated to continental Eurasian steppe climatology for chemical-plant and data-center cooling return-level analysis.
10. **`duplex_pitting_coupons.csv`** — `# [SYNTHETIC TEACHING DATASET]` Ultrasonic corrosion pit depths comprising $N = 343$ pits recorded above a $70$ $\mu\mathrm{m}$ ultrasonic scanner recording threshold (Peaks-Over-Threshold tail cutoff $u = 110$ $\mu\mathrm{m}$ retaining $n_u = 136$ deep pits) across $24$ duplex stainless-steel sour-brine coupons of $100$ $\mathrm{cm}^2$ each, totaling $0.24$ $\mathrm{m}^2$, for Generalized Pareto spatial upscaling.
11. **`polymer_heats_hierarchical.csv`** — `# [SYNTHETIC TEACHING DATASET]` Zero-shear melt viscosity $\eta_0$ in $\mathrm{Pa\cdot s}$ and log viscosity $\ln \eta_0$ across $12$ specialty polyamide synthesis lots with unequal small sample sizes $n_j \in [3, 10]$ for Empirical-Bayes and REML hierarchical partial pooling.

---

## Third-Party Archival Data & Published Benchmark Vectors (Excluded from Author CC BY 4.0 Claim)

The author's Creative Commons Attribution 4.0 International (CC BY 4.0) license applies exclusively to original prose, code-generated figures, animations, and synthetic teaching datasets authored for `engstat-advanced`. The following third-party public-domain works, archival experimental tables, and published reference constants retain their respective legal status and must be cited to their primary creators:

- **NIST Statistical Reference Datasets (`nist_misra1a.csv`, `nist_boxbod.csv`, and certified NIST parameter digits in `docs/validate.py`):** Public-domain works of the National Institute of Standards and Technology under **17 U.S.C. § 105** (NIST/ITL 1998; Misra 1978; original BOD measurements from Box, Hunter & Hunter 1978).
- **Published Reliability Benchmark Tables (`nelson_insulation.csv` and `uss_halfbeak.csv`):** Short factual numerical tables reproduced for educational verification and scholarly comparison from **Nelson & Hahn (1972)** / **Nelson (1990, Table 2.1)** and **Ascher & Feingold (1984, Table 3-3, p. 75)**. These archival tables are excluded from the author's CC BY 4.0 grant; downstream users reproducing them separately should cite the original monographs and articles listed in [`docs/references.md`](docs/references.md).
- **Published Statistical Critical Values & Validation Vectors (`docs/validate.py`, `docs/VALIDATION.md`):** Tabulated critical constants and benchmark checks quoted for software verification from Tracy, Young & Mason (1992), Jackson & Mudholkar (1979), Paule & Mandel (1982), Jennison & Turnbull (1999), and Coles (2001) remain attributed to their respective primary publications.
- **Scientific Diverging Color Palette (`src/engstat_adv/plotting.py`):** The 14-stop diverging hex color sequence used in publication figures is adapted with attribution from **Josey et al. (2024)**, *Nature* **636**, 635–639 (https://doi.org/10.1038/s41586-024-08368-y).
