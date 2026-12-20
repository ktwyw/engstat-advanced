# Changelog

## 1.0.0 (2026-12-20)

Initial flagship *Learning by Computing* open-textbook release of `engstat-advanced` (Volume II companion to `engstat`).

- **Lightweight NumPy/SciPy statistical package (`src/engstat_adv/`):**
  - 15 core modules (`autocorr`, `mspc`, `changepoint`, `censored`, `alt`, `degradation`, `repairable`, `extremes`, `structural`, `selective`, `bayes`, `mcmc`, `hierarchical`, `sequential`, `datasets`) requiring only `numpy>=1.24` and `scipy>=1.11` at runtime, plus lazy-loaded `plotting` and `viz` modules using the Josey et al. (*Nature* **636**, 635–639, 2024) 14-stop diverging scientific palette.
  - Bundled 4 verified archival benchmarks (`nist_misra1a`, `nist_boxbod`, `nelson_insulation`, `uss_halfbeak`) and 7 deterministically generated `# [SYNTHETIC TEACHING DATASET]` CSV files across chemical reaction engineering, rotational/inline rheometry, and materials reliability.
- **32 executed 180-DPI notebooks & 37-page MyST / Jupyter Book 2 online textbook (`myst.yml`, `notebooks/`, `solutions/`, `docs/`):**
  - 16 step-by-step chapters and 16 worked-solution tutorials (`48` solved exercises) leading with physical intuition before mathematical notation, ~15-line commented plain-NumPy implementations, annotated 180-DPI figures, `<details>` self-check cards, Colab badges, and standalone `importlib.util.find_spec` bootstrap cells.
  - Plain-English glossary and symbol reference (`docs/notation.md`), mathematical derivations (`docs/THEORY.md`), automated stratified validation report (`193/193` passing checks in `docs/validate.py` & `docs/VALIDATION.md`), and DOI/ISBN-verified bibliography (`docs/references.md`).
