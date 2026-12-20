"""engstat_adv — Volume II companion library for Advanced Engineering Statistics in Python.

Built strictly on NumPy and SciPy at runtime, with Matplotlib publication plotting lazy-loaded on demand.

Modules:
autocorr       ACF/PACF, correlated effective sample size, AR/ARMA innovation control charts
mspc           Hotelling T2 (Phase I Beta / Phase II F), MEWMA, MCUSUM, MYT, PCA T2+Q & fault isolation
changepoint    Linear/rheological profile monitoring, exact O(N) PELT, Bayesian online BOCPD
censored       Left/interval/right Weibull & lognormal MLE, Turnbull EM, competing-risk CIF, mixtures
alt            Arrhenius, Eyring, IPL & Peck accelerated life AFT models, use-stress B_p CIs, shape LRT
degradation    Linear mixed paths, Wiener (Inverse-Gaussian FPT) & Gamma processes, conditional RUL
repairable     Laplace trend test, Nelson nonparametric MCF, Crow-AMSAA NHPP, optimal overhaul age
extremes       GEV & GPD (Hosking L-moments + profile MLE), MRL diagnostics, pit-area upscaling
structural     Nataf transform, HL-RF FORM, sensitivity cosines, Breitung SORM, importance sampling
selective      Benjamini-Hochberg/BY FDR, Storey q-values, split & jackknife+ conformal intervals
bayes          Conjugate posteriors, zero-failure Weibayes test sizing, Laplace & Gauss-Hermite posteriors
mcmc           Adaptive Metropolis, Goodman-Weare ensemble sampler, HMC, split-Rhat, ESS, PPC
hierarchical   Empirical-Bayes REML & hierarchical pooling, Mandel-Paule consensus, discrepancy
sequential     Wald SPRT (binomial/Poisson/normal/MTBF), Fredholm ASN/OC, Pocock & O'Brien-Fleming
datasets       Bundled archival benchmarks and tagged synthetic chemical/rheology/materials datasets
plotting, viz  Josey (2024) publication Matplotlib style and specialized diagnostic plots (lazy-loaded)
"""

from __future__ import annotations

import importlib

__version__ = "1.0.0"

_CORE_SUBMODULES = {
    "alt",
    "autocorr",
    "bayes",
    "censored",
    "changepoint",
    "datasets",
    "degradation",
    "extremes",
    "hierarchical",
    "mcmc",
    "mspc",
    "repairable",
    "selective",
    "sequential",
    "structural",
}
_LAZY_VIZ_MODULES = {"plotting", "viz"}
_PLOTTING_HELPERS = {"figure", "palette", "panel_label", "set_plot_style", "slope_triangle", "use_style"}

__all__ = [
    "__version__",
    *sorted(_CORE_SUBMODULES),
    *sorted(_LAZY_VIZ_MODULES),
    *sorted(_PLOTTING_HELPERS),
]


def __getattr__(name: str):
    if name in _CORE_SUBMODULES or name in _LAZY_VIZ_MODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name in _PLOTTING_HELPERS:
        mod = importlib.import_module(".plotting", __name__)
        globals()["plotting"] = mod
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
