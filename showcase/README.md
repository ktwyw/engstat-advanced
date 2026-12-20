# Visual Gallery Generator (`showcase/`)

[`make_gallery.py`](make_gallery.py) deterministically builds all visual assets stored in [`../docs/images/`](../docs/images/) and displayed across [`../README.md`](../README.md) and [`../docs/intro.md`](../docs/intro.md):

- **Six static 200-DPI overview figures (`.png`):**
  1. `checks_overview.png` — Stratified reference validation summary (`docs/VALIDATION.md`) paired with Nelson Class-B Arrhenius thermal life extrapolation (`alt.fit_arrhenius`).
  2. `pca_extruder_faults.png` — Eight-sensor polymer melt extruder PCA residual $Q$ chart and Dunia–Qin sensor fault isolation (`mspc.pca_monitor`).
  3. `rheology_profiles.png` — Twenty-eight Carreau–Yasuda shear-viscosity flow curves and quadratic Legendre–QR profile Hotelling $T^2$ chart (`changepoint.profile_monitor`).
  4. `arrhenius_alt.png` — Multi-temperature lognormal Arrhenius probability plot and USS *Halfbeak* Crow–AMSAA repairable-system fit (`repairable.crow_amsaa`).
  5. `pitting_gev_gpd.png` — Astana continental steppe GEV summer return levels and $1000\times$ duplex stainless-steel pitting-corrosion area upscaling above $u = 110$ $\mu\mathrm{m}$ (`extremes.fit_gev`, `extremes.fit_gpd`).
  6. `mcmc_hierarchical.png` — Archival NIST `BoxBOD` curved MCMC posterior versus local Laplace ellipse (`mcmc.ensemble_sampler`) and partial pooling across 12 polyamide synthesis lots (`hierarchical.partial_pooling`).
- **Four animated 130-DPI concept walkthroughs (`.gif`):**
  1. `mspc_ellipse.gif` — Correlated sensor Hotelling $T^2$ ellipse catching an off-diagonal drift missed by separate $\pm 3\sigma$ univariate limits.
  2. `alt_arrhenius.gif` — Elevated-temperature log-lifetime densities sliding along the Arrhenius line down to the $130$ $^\circ\mathrm{C}$ service rating.
  3. `degradation_rul.gif` — Live conditional Gamma-process Remaining Useful Life updating as cyclic Li-ion capacity fade approaches the $20$ % end-of-life threshold.
  4. `sprt_walk.gif` — Wald Sequential Probability Ratio Test cumulative log-likelihood walks crossing early accept and reject walls.

## Regenerating All Assets

Install the notebook/visualization dependencies (`matplotlib` and `Pillow`) and run from the repository root:

```bash
pip install -e ".[notebooks]"
python showcase/make_gallery.py
```
