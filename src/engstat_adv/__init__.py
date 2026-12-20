"""engstat_adv — Volume II companion library for Advanced Engineering Statistics in Python.

Built strictly on NumPy and SciPy at runtime, with Matplotlib publication plotting lazy-loaded on demand.

Modules:
autocorr       ACF/PACF, correlated effective sample size, Burg AR(p) innovation control charts
mspc           Hotelling T2 (Phase I Beta / Phase II F), MEWMA, MCUSUM, PCA T2+Q & fault isolation
changepoint    Legendre-QR profile monitoring, exact O(N) PELT, Bayesian online BOCPD
censored       Left/interval/right Weibull & lognormal MLE, Turnbull EM, competing-risk CIF
alt            Arrhenius & Inverse Power Law accelerated life AFT models, use-stress B_p CIs, shape LRT
degradation    Wiener (Inverse-Gaussian FPT) & Gamma degradation processes, conditional RUL
repairable     Laplace trend test, Nelson nonparametric MCF, Crow-AMSAA NHPP, optimal overhaul age
extremes       GEV & GPD (Hosking L-moments + profile MLE), MRL diagnostics, pit-area upscaling
structural     Nataf transform, HL-RF FORM, sensitivity cosines, Breitung SORM, importance sampling
selective      Benjamini-Hochberg/BY FDR, Storey q-values, split & jackknife+ conformal intervals
bayes          Beta-Binomial & Gamma-Poisson posteriors, zero-failure Weibayes sizing, 2D Weibull grid
mcmc           Adaptive Metropolis, Goodman-Weare ensemble sampler, HMC, split-Rhat, multi-chain ESS
hierarchical   REML partial pooling, Mandel-Paule & DerSimonian-Laird consensus, GP discrepancy
sequential     Wald SPRT (binomial/normal/exponential), analytical OC/ASN, Pocock & O'Brien-Fleming
datasets       Bundled archival benchmarks and tagged synthetic chemical/rheology/materials datasets
plotting, viz  Josey (2024) publication Matplotlib style and specialized diagnostic plots (lazy-loaded)
"""

from __future__ import annotations

import importlib

__version__ = "1.1.0"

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


def __dir__() -> list[str]:
    return sorted({*globals().keys(), *__all__})
