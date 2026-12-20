# Data, Text, and Figure Licensing & Provenance

## Dual-License Structure

- **Source code** (`src/engstat_adv/*.py`, `tests/`, `tools/`, `showcase/`, `notebooks/*.py`, `solutions/*.py`): licensed under the **[MIT License](LICENSE)**.
- **Original textbook prose, figures, animations, executed notebook outputs, and synthetic teaching CSV files**: licensed under **[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)** by Yanwei Wang.

---

## Bundled Dataset Provenance (`src/engstat_adv/data/`)

Every file in `src/engstat_adv/data/` and every dataset accessible through `engstat_adv.datasets` carries explicit provenance metadata (`engstat_adv.datasets.info(name)`). Synthetic teaching files are never presented as experimental measurements.

### 1. Public-Domain & Published Archival Benchmarks (`4` Files)

1. **`nist_misra1a.csv`** — Public-domain **NIST Statistical Reference Datasets (StRD)** nonlinear regression benchmark (`Misra1a`, Misra 1978, $N = 14$ monomolecular water-vapor adsorption measurements on solid material, https://www.itl.nist.gov/div898/strd/).
2. **`nist_boxbod.csv`** — Public-domain **NIST StRD** nonlinear regression benchmark (`BoxBOD`, Box, Hunter & Hunter 1978, $N = 6$ biochemical oxygen demand incubation kinetics observations, https://www.itl.nist.gov/div898/strd/).
3. **`nelson_insulation.csv`** — Published accelerated thermal life test of $N = 40$ Class-B electrical motorette insulation specimens (with $10$ units each at $150, 170, 190, 220 ^\circ\mathrm{C}$ with Type-I right censoring, including zero failures at $150 ^\circ\mathrm{C}$ through $8064$ h), from Nelson, W. B., & Hahn, G. J. (1972), *Technometrics* **14**(2), 247–269, and Nelson, W. B. (1990), *Accelerated Testing*, Wiley, Table 2.1.
4. **`uss_halfbeak.csv`** — Published recurrent unscheduled maintenance failure times (with $N = 71$ cumulative operating-hour events in thousands of hours up to `25.518` kh) for the USS *Halfbeak* main propulsion diesel engine, from Ascher, H., & Feingold, H. (1984), *Repairable Systems Reliability*, Marcel Dekker, Table 3-3, p. 75.

### 2. Deterministic Synthetic Teaching Datasets (`7` Files — Tagged `# [SYNTHETIC TEACHING DATASET]`)

Generated deterministically by [`tools/make_course_data.py`](tools/make_course_data.py) with fixed `numpy.random.default_rng` seeds and physics-based governing equations in chemical engineering, rheology, and materials science:

5. **`cstr_autocorr.csv`** — `# [SYNTHETIC TEACHING DATASET]` Continuous stirred-tank reactor (CSTR) outlet conversion and jacket temperature stream (with $N = 240$ samples at $\Delta t = 2$ min with residence-time AR(1) persistence $\phi_1 = 0.72$ and a catalyst-deactivation mean shift after sample $160$ included).
6. **`extruder_mspc.csv`** — `# [SYNTHETIC TEACHING DATASET]` Eight-channel single-screw polymer melt extruder sensor log (comprising $N = 220$ runs: $160$ in-control baseline runs, $30$ die-screen-pack clogging fault runs, and $30$ Zone-3 thermocouple drift fault runs).
7. **`carreau_flow_profiles.csv`** — `# [SYNTHETIC TEACHING DATASET]` Rotational rheometer steady-shear viscosity curves $\eta(\dot\gamma)$ across $12$ shear rates $\dot\gamma \in [0.05, 500] \mathrm{s}^{-1}$ for $28$ polymer melt batches (with $22$ in-control Carreau–Yasuda batches and $6$ shifted molecular-weight / polydispersity batches).
8. **`battery_degradation.csv`** — `# [SYNTHETIC TEACHING DATASET]` Cyclic capacity-fade trajectories (% capacity loss across $0\text{–}500$ cycles toward a $20$ % end-of-life threshold) for $16$ NMC Li-ion pouch cells simulated from a monotone Gamma degradation process.
9. **`astana_steppe_extremes.csv`** — `# [SYNTHETIC TEACHING DATASET]` Sixty simulated annual extreme winter minimum and summer maximum dry-bulb ambient temperatures in degrees Celsius calibrated to continental Eurasian steppe climatology for chemical-plant and data-center cooling return-level analysis.
10. **`duplex_pitting_coupons.csv`** — `# [SYNTHETIC TEACHING DATASET]` Ultrasonic corrosion pit depths (with $\mu\mathrm{m}$ above a $120 \mu\mathrm{m}$ inspection threshold) across $24$ duplex stainless-steel sour-brine coupons (with $100 \mathrm{cm}^2$ each) for Generalized Pareto spatial upscaling.
11. **`polymer_heats_hierarchical.csv`** — `# [SYNTHETIC TEACHING DATASET]` Log zero-shear melt viscosity $\ln \eta_0$ (with $\eta_0$ in $\mathrm{Pa\cdot s}$ included) across $12$ specialty polyamide synthesis lots with unequal small sample sizes $n_j \in [3, 10]$ for Empirical-Bayes and hierarchical partial pooling.
