# Advanced Engineering Statistics in Python (Volume II)

## When Everyday Statistical Assumptions Break on Real Processes

In Volume I ([online textbook](https://ktwyw.github.io/engstat/) · [`engstat` repository](https://github.com/ktwyw/engstat)), almost every formula relied on four quiet simplifying assumptions: measurements arrive **one variable at a time**, readings are **independent from sample to sample**, lifetimes are measured **under normal service conditions**, and we wait for a **fixed sample size $n$** before making a decision.

Walk into a continuous chemical plant, a polymer extrusion line, a rheology or battery-aging laboratory, or a materials corrosion inspection, and all four assumptions break in predictable, physical ways:

- **Continuous tanks and extruders have memory and coupled sensors:** Sample a continuous stirred-tank reactor (CSTR) every two minutes and each reading remembers 70 % of the previous reading — shrinking moving ranges and causing a standard Shewhart chart to ring false alarms every ~15 samples *(Chapter 01)*. Meanwhile, eight barrel temperatures, torque, die pressure, and slit-die viscosity drift together along three physical balances; watching eight separate charts misses screen-pack clogging and cannot tell a real process upset apart from a single drifting thermocouple *(Chapters 02–03)*, or monitor an entire Carreau–Yasuda shear-thinning flow curve per batch *(Chapter 04)*.
- **High-reliability materials cannot be tested for 10 years at room temperature:** Qualifying motor insulation, elastomer seals, or Li-ion pouch cells requires testing at elevated temperatures (Arrhenius accelerated life testing, *Chapter 06*), tracking periodic crack inspections and competing failure modes *(Chapter 05)*, predicting Remaining Useful Life from smooth capacity fade *before* any cell fails *(Chapter 07)*, or modeling repairable pumps and engines whose failure rate climbs with age *(Chapter 08)*.
- **Structural and corrosion failures live in the extremes, not the average:** The Central Limit Theorem governs *averages*, whereas cooling-tower failures in continental steppe winters/summers and pipeline leaks depend on the *single worst temperature* or the *single deepest corrosion pit* across $240$ $\mathrm{m}^2$ of steel *(Chapters 09–11)*, while screening 300 catalyst descriptors requires false-discovery control rather than single-test $p$ values *(Chapter 12)*.
- **Destructive tests are expensive, models are imperfect, and batches are small:** When only $n = 6$ hydrogen valves can be tested with zero failures *(Chapter 13)*, when reaction-kinetics parameters form curved banana ridges *(Chapter 14)*, when 12 polymer synthesis lots have only 3 to 10 rheology runs each or a simplified power-law model has systematic curvature bias *(Chapter 15)*, or when a clearly defective lot can be stopped at specimen 8 instead of waiting for specimen 40 *(Chapter 16)*, Bayesian updating, hierarchical partial pooling, and sequential stopping rules turn scarce measurements into honest engineering decisions.

Even though these 16 topics are advanced, **the teaching style remains step-by-step and intuition-first**: every chapter opens by showing *why* the elementary formula misleads on a concrete engineering problem, explains each term of the governing equation in plain words before displaying math, walks through a ~15-line calculation in plain NumPy, and then cross-checks with **`engstat_adv`**.

---

## Four Pillars at a Glance

```mermaid
flowchart TD
    Q["Which Volume I assumption broke?"] --> B{"Type of complication"}
    B -->|"Readings are time-correlated, multi-sensor, or full curves"| P1["Part I (Chs. 01-04): Autocorrelated & Multivariate Monitoring"]
    P1 --> C1["Ch 01: AR(p) Innovation Charts & Effective Sample Size"]
    P1 --> C2["Ch 02-03: Hotelling T2, MEWMA, PCA T2+Q & Sensor Fault Isolation"]
    P1 --> C4["Ch 04: Rheological Flow-Curve Profiles, PELT & Online BOCPD"]
    B -->|"Tests use elevated stress, smooth degradation, or repairs"| P2["Part II (Chs. 05-08): Accelerated, Degradation & Repairable Life"]
    P2 --> C5["Ch 05-06: Interval Censoring, Competing Risks & Arrhenius ALT"]
    P2 --> C7["Ch 07-08: Wiener/Gamma Remaining Useful Life & Crow-AMSAA / MCF"]
    B -->|"Risk depends on maxima, rare failure surfaces, or 300+ features"| P3["Part III (Chs. 09-12): Extremes, Structural FORM & Modern Screening"]
    P3 --> C9["Ch 09-10: GEV Maxima Return Levels & GPD Pit-Depth Upscaling"]
    P3 --> C11["Ch 11-12: Nataf FORM/SORM, Benjamini-Hochberg FDR & Conformal Bounds"]
    B -->|"Samples are tiny, ODEs have ridges, lots vary, or tests stop early"| P4["Part IV (Chs. 13-16): Bayesian Calibration, Pooling & Sequential SPRT"]
    P4 --> C13["Ch 13-14: Zero-Failure Bayesian Plans & Ensemble/HMC Calibration"]
    P4 --> C15["Ch 15-16: Hierarchical Multi-Lot Pooling, Discrepancy & Wald SPRT"]
```

---

## Key Concepts in Motion

![Multivariate Hotelling T2 ellipse catching an off-diagonal drift missed by two separate Shewhart boxes](images/mspc_ellipse.gif)

Two correlated process variables (such as melt pressure and screw torque) concentrate along a tilted ellipse. Separate $\pm 3\sigma$ univariate limits form a wide rectangle that completely misses an off-diagonal shift where pressure climbs while torque drops, whereas Hotelling's $T^2$ ellipse and PCA residual $Q$ flag the broken physical correlation immediately *(Chapters 02–03)*.

![Arrhenius accelerated life testing projecting high-temperature failure distributions down to service temperature](images/alt_arrhenius.gif)

By testing polymer insulation or elastomer seals at elevated temperatures between $150$ and $220$ $^\circ\mathrm{C}$, an Arrhenius Accelerated Failure Time model links all stress levels through activation energy $E_a$ to project $B_{10}$ service life and 95 % uncertainty bands at normal operating temperature *(Chapter 06)*.

![Remaining useful life probability density narrowing as cyclic degradation measurements approach threshold](images/degradation_rul.gif)

Instead of waiting for catastrophic failure, tracking cyclic battery capacity fade or polymer stiffening updates an individual asset's conditional **Remaining Useful Life (RUL)** distribution after every inspection *(Chapter 07)*.

![Wald sequential probability ratio test stopping early when cumulative evidence crosses accept or reject walls](images/sprt_walk.gif)

Wald's Sequential Probability Ratio Test (SPRT) updates a log-likelihood score after each specimen and stops as soon as cumulative evidence crosses the accept or reject wall — cutting destructive testing in half on average while preserving exact $\alpha$ and $\beta$ error guarantees *(Chapter 16)*.

---

## Suggested Reading Paths

Each of the four parts is self-contained once you know basic intervals, regression, and Weibull distributions from Volume I ([online textbook](https://ktwyw.github.io/engstat/) · [`engstat` repository](https://github.com/ktwyw/engstat)):

| Reading Path | Focus Area | Chapter Sequence |
| :--- | :--- | :--- |
| **Chemical Process & Polymer Extrusion Monitoring** | Autocorrelated reactors, multivariate sensor fusion, thermocouple vs. process fault isolation, rheological flow-curve profiles, and online regime shifts | `01` → `02` → `03` → `04` → `12` |
| **Materials, Battery & Equipment Reliability** | Periodic crack inspections, competing failure modes, Arrhenius thermal aging, capacity-fade Remaining Useful Life, repairable fleets, and zero-failure qualification | `05` → `06` → `07` → `08` → `13` → `16` |
| **Corrosion, Structural Safety & Climate Extremes** | 100-year steppe thermal return levels, pitting-corrosion coupon-to-pipeline upscaling, Nataf FORM/SORM failure probabilities, and importance sampling | `09` → `10` → `11` |
| **Physical Model Calibration & R&D Experimentation** | High-throughput descriptor screening, conformal prediction, MCMC kinetic/rheological posteriors, hierarchical batch pooling, model discrepancy, and sequential testing | `12` → `13` → `14` → `15` → `16` |

> [!TIP]
> **Companion Textbooks in the Series:**
> - [**`engstat` (Volume I Online Book)**](https://ktwyw.github.io/engstat/) · [**GitHub**](https://github.com/ktwyw/engstat) — Everyday lab summaries, confidence/prediction/tolerance bounds, $t$ tests, linear calibration, ANOVA, $2^k$ DOE, Shewhart/EWMA charts, Gauge R&R, right-censored Weibull, and GUM uncertainty.
> - [**`engdoe`**](https://github.com/ktwyw/engdoe), [**`engregress`**](https://github.com/ktwyw/engregress), [**`engstoch`**](https://github.com/ktwyw/engstoch), [**`engbayesopt`**](https://github.com/ktwyw/engbayesopt), and [**`error-analysis`**](https://github.com/ktwyw/error-analysis) — Specialized courses on optimal/mixture DOE, GLMs/PLS/robust regression, stochastic simulation, Bayesian optimization, and error propagation.
> - [**`rheology-constitutive-laws`**](https://github.com/ktwyw/rheology-constitutive-laws), [**`rheometry-by-computing`**](https://github.com/ktwyw/rheometry-by-computing), and [**`rheology-complex-fluids`**](https://github.com/ktwyw/rheology-complex-fluids) — Constitutive modeling and rheometry companions.

---

## Bundled Archival and Synthetic Teaching Datasets

> [!NOTE]
> Every dataset in `engstat_adv.datasets` documents its exact provenance (`datasets.info(name)` and `DATA_LICENSE.md`):
> - **Verified archival benchmarks (`4` files):** `nist_misra1a.csv` comprising $N = 14$ water-vapor adsorption observations (NIST StRD), `nist_boxbod.csv` comprising $N = 6$ BOD kinetic observations (NIST StRD), `nelson_insulation.csv` comprising $N = 40$ Class-B motorette thermal aging specimens across $150\text{–}220$ $^\circ\mathrm{C}$ (Nelson & Hahn 1972), and `uss_halfbeak.csv` comprising $N = 71$ submarine diesel-engine unscheduled failure events (Ascher & Feingold 1984).
> - **Physics-grounded synthetic teaching datasets (`7` files tagged `# [SYNTHETIC TEACHING DATASET]`):** `cstr_autocorr.csv`, `extruder_mspc.csv`, `carreau_flow_profiles.csv`, `battery_degradation.csv`, `astana_steppe_extremes.csv`, `duplex_pitting_coupons.csv`, and `polymer_heats_hierarchical.csv`.

![Stratified reference validation checks and Arrhenius thermal life extrapolation overview](images/checks_overview.png)

---

## Running the Notebooks

All 32 notebooks are pre-executed at 180 DPI so you can read the entire book online without installing anything. To run or modify any chapter yourself:

- **In Google Colab:** Click **Open in Colab** at the top of any chapter or solution notebook; the setup cell installs `engstat-advanced` automatically.
- **On your machine:**

```bash
git clone https://github.com/ktwyw/engstat-advanced.git
cd engstat-advanced
pip install -e ".[notebooks]"
jupyter lab notebooks/01_autocorrelated_spc.ipynb
```
