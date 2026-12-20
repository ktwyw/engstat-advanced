"""Structural reliability methods: physical marginals, Nataf transform, HL-RF FORM, Breitung SORM, and IS.

Implements smooth log-space probability integral transforms :math:`x_j = F_j^{-1}(\\Phi(z_j))` valid
far into the tails (:math:`|z| > 25`), Liu & Der Kiureghian (1986) Gauss-Hermite Nataf correlation
distortion, Zhang & Der Kiureghian (1995) Armijo merit-function HL-RF First-Order Reliability Method
(FORM), Breitung (1984) Second-Order Reliability Method (SORM), and design-point Importance Sampling.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats

from ._common import (
    _reject_bool_complex,
    as_int_param,
    as_positive_float,
    as_real_float,
    check_corr_matrix,
    table,
)

__all__ = [
    "FORMResult",
    "ISResult",
    "MarginalDist",
    "SORMResult",
    "form",
    "importance_sampling",
    "sorm",
]

_EULER_GAMMA = 0.5772156649015329
_SQRT6_OVER_PI = math.sqrt(6.0) / math.pi
_GH_NODES, _GH_WEIGHTS = special.roots_hermite(16)


def _as_num_array(x, name: str = "x") -> np.ndarray:
    raw = np.asarray(x)
    _reject_bool_complex(raw, name)
    arr = np.asarray(raw, dtype=float)
    if np.isnan(arr).any():
        raise ValueError(f"{name} must not contain NaN values.")
    return arr


def _neg_log_norm_cdf(z: float) -> float:
    """Compute ``-ln(Phi(z)) > 0`` accurately across all real ``z`` without float64 saturation."""
    if z <= 0.0:
        return float(-stats.norm.logcdf(z))
    # Phi(z) = 1 - Phi(-z) -> -ln(Phi(z)) = -log1p(-Phi(-z))
    lc_neg = float(stats.norm.logcdf(-z))
    if lc_neg < -36.0:
        return math.exp(lc_neg)
    p_neg = math.exp(lc_neg)
    return float(-math.log1p(-p_neg))


def _neg_log_norm_cdf_vec(z: np.ndarray) -> np.ndarray:
    """Vectorized ``-ln(Phi(z)) > 0`` without underflow or ``1 - 1 = 0`` cancellation."""
    out = np.empty_like(z, dtype=float)
    neg = z <= 0.0
    if np.any(neg):
        out[neg] = -stats.norm.logcdf(z[neg])
    if np.any(~neg):
        zp = z[~neg]
        lc_neg = stats.norm.logcdf(-zp)
        far = lc_neg < -36.0
        vals = np.empty_like(zp)
        if np.any(far):
            vals[far] = np.exp(lc_neg[far])
        if np.any(~far):
            vals[~far] = -np.log1p(-np.exp(lc_neg[~far]))
        out[~neg] = vals
    return out


# ---------------------------------------------------------------------------
# Marginal Distributions (Physical Moment Parameterization)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MarginalDist:
    """Univariate physical marginal distribution for structural reliability analysis."""

    name: str
    dist_type: str
    params: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string.")
        if not isinstance(self.dist_type, str):
            raise TypeError("dist_type must be a string.")
        dt = self.dist_type.strip().lower()
        if dt not in {"normal", "lognormal", "gumbel_max", "weibull"}:
            raise ValueError(f"Unsupported dist_type {self.dist_type!r}.")
        object.__setattr__(self, "dist_type", dt)

        if not isinstance(self.params, (tuple, list)) or len(self.params) != 2:
            raise ValueError("params must contain exactly 2 distribution parameters.")
        if dt in {"normal", "gumbel_max"}:
            p0 = as_real_float(self.params[0], "mean")
            p1 = as_positive_float(self.params[1], "std")
        elif dt == "lognormal":
            p0 = as_positive_float(self.params[0], "mean")
            p1 = as_positive_float(self.params[1], "std")
        else:  # weibull (beta, eta)
            p0 = as_positive_float(self.params[0], "beta")
            p1 = as_positive_float(self.params[1], "eta")
        object.__setattr__(self, "params", (p0, p1))

    @classmethod
    def normal(cls, mean: float, std: float, name: str = "X") -> MarginalDist:
        """Gaussian distribution with physical ``mean`` and ``std > 0``."""
        return cls(name=name, dist_type="normal", params=(as_real_float(mean, "mean"), as_positive_float(std, "std")))

    @classmethod
    def lognormal(cls, mean: float, std: float, name: str = "X") -> MarginalDist:
        """Lognormal distribution parameterized directly by physical ``mean > 0`` and ``std > 0``."""
        return cls(
            name=name,
            dist_type="lognormal",
            params=(as_positive_float(mean, "mean"), as_positive_float(std, "std")),
        )

    @classmethod
    def gumbel_max(cls, mean: float, std: float, name: str = "X") -> MarginalDist:
        """Type-I extreme value (Gumbel maxima) distribution with physical ``mean`` and ``std > 0``."""
        return cls(
            name=name,
            dist_type="gumbel_max",
            params=(as_real_float(mean, "mean"), as_positive_float(std, "std")),
        )

    @classmethod
    def weibull(cls, beta: float, eta: float, name: str = "X") -> MarginalDist:
        """Two-parameter Weibull distribution with shape ``beta > 0`` and scale ``eta > 0``."""
        return cls(
            name=name,
            dist_type="weibull",
            params=(as_positive_float(beta, "beta"), as_positive_float(eta, "eta")),
        )

    def _lognormal_lam_zeta(self) -> tuple[float, float]:
        m, s = self.params
        zeta2 = math.log1p((s / m) ** 2)
        zeta = math.sqrt(zeta2)
        lam = math.log(m) - 0.5 * zeta2
        return lam, zeta

    def _gumbel_loc_scale(self) -> tuple[float, float]:
        m, s = self.params
        scale = s * _SQRT6_OVER_PI
        loc = m - _EULER_GAMMA * scale
        return loc, scale

    @property
    def mean(self) -> float:
        if self.dist_type in {"normal", "lognormal", "gumbel_max"}:
            return float(self.params[0])
        beta, eta = self.params
        return float(eta * math.exp(special.gammaln(1.0 + 1.0 / beta)))

    @property
    def std(self) -> float:
        if self.dist_type in {"normal", "lognormal", "gumbel_max"}:
            return float(self.params[1])
        beta, eta = self.params
        g1 = float(special.gammaln(1.0 + 1.0 / beta))
        g2 = float(special.gammaln(1.0 + 2.0 / beta))
        var_unit = math.exp(2.0 * g1) * max(0.0, math.expm1(g2 - 2.0 * g1))
        return float(eta * math.sqrt(var_unit))

    def cdf(self, x) -> np.ndarray:
        """Cumulative distribution function :math:`F(x)`."""
        arr = _as_num_array(x, "x")
        if self.dist_type == "normal":
            mu, sd = self.params
            return np.asarray(stats.norm.cdf(arr, loc=mu, scale=sd), dtype=float)
        if self.dist_type == "lognormal":
            lam, zeta = self._lognormal_lam_zeta()
            flat = arr.ravel()
            out = np.zeros_like(flat, dtype=float)
            pos = flat > 0.0
            if np.any(pos):
                out[pos] = stats.norm.cdf((np.log(flat[pos]) - lam) / zeta)
            return out.reshape(arr.shape)
        if self.dist_type == "gumbel_max":
            loc, scale = self._gumbel_loc_scale()
            return np.asarray(stats.gumbel_r.cdf(arr, loc=loc, scale=scale), dtype=float)
        # weibull
        beta, eta = self.params
        flat = arr.ravel()
        out = np.zeros_like(flat, dtype=float)
        pos = flat > 0.0
        if np.any(pos):
            xp = flat[pos]
            fin = np.isfinite(xp)
            vals = np.ones_like(xp)
            if np.any(fin):
                t = (xp[fin] / eta) ** beta
                vals[fin] = -np.expm1(-t)
            out[pos] = vals
        return out.reshape(arr.shape)

    def pdf(self, x) -> np.ndarray:
        """Probability density function :math:`f(x)`."""
        arr = _as_num_array(x, "x")
        if self.dist_type == "normal":
            mu, sd = self.params
            return np.asarray(stats.norm.pdf(arr, loc=mu, scale=sd), dtype=float)
        if self.dist_type == "lognormal":
            lam, zeta = self._lognormal_lam_zeta()
            flat = arr.ravel()
            out = np.zeros_like(flat, dtype=float)
            pos = (flat > 0.0) & np.isfinite(flat)
            if np.any(pos):
                lx = np.log(flat[pos])
                out[pos] = stats.norm.pdf((lx - lam) / zeta) / (zeta * flat[pos])
            return out.reshape(arr.shape)
        if self.dist_type == "gumbel_max":
            loc, scale = self._gumbel_loc_scale()
            return np.asarray(stats.gumbel_r.pdf(arr, loc=loc, scale=scale), dtype=float)
        beta, eta = self.params
        flat = arr.ravel()
        out = np.zeros_like(flat, dtype=float)
        pos = (flat > 0.0) & np.isfinite(flat)
        if np.any(pos):
            lx = np.log(flat[pos] / eta)
            log_f = math.log(beta) - math.log(eta) + (beta - 1.0) * lx - np.exp(np.clip(beta * lx, -700.0, 700.0))
            out[pos] = np.where(beta * lx > 700.0, 0.0, np.exp(np.clip(log_f, -745.0, 700.0)))
        return out.reshape(arr.shape)

    def ppf(self, u) -> np.ndarray:
        """Percent-point (inverse CDF) function :math:`F^{-1}(u)` for ``u`` in ``[0, 1]``."""
        arr = _as_num_array(u, "u")
        if np.any((arr < 0.0) | (arr > 1.0)):
            raise ValueError("Probabilities u must lie in [0, 1].")
        if self.dist_type == "normal":
            mu, sd = self.params
            return np.asarray(stats.norm.ppf(arr, loc=mu, scale=sd), dtype=float)
        if self.dist_type == "lognormal":
            lam, zeta = self._lognormal_lam_zeta()
            flat = arr.ravel()
            out = np.empty_like(flat, dtype=float)
            out[flat == 0.0] = 0.0
            out[flat == 1.0] = np.inf
            mid = (flat > 0.0) & (flat < 1.0)
            if np.any(mid):
                out[mid] = np.exp(lam + zeta * stats.norm.ppf(flat[mid]))
            return out.reshape(arr.shape)
        if self.dist_type == "gumbel_max":
            loc, scale = self._gumbel_loc_scale()
            return np.asarray(stats.gumbel_r.ppf(arr, loc=loc, scale=scale), dtype=float)
        beta, eta = self.params
        flat = arr.ravel()
        out = np.empty_like(flat, dtype=float)
        out[flat == 0.0] = 0.0
        out[flat == 1.0] = np.inf
        mid = (flat > 0.0) & (flat < 1.0)
        if np.any(mid):
            out[mid] = eta * ((-np.log1p(-flat[mid])) ** (1.0 / beta))
        return out.reshape(arr.shape)

    def _z_to_x_scalar(self, z: float) -> tuple[float, float]:
        """Exact tail-safe map ``z -> (x, dx/dz)`` from standard normal ``z``."""
        if self.dist_type == "normal":
            mu, sd = self.params
            return mu + sd * z, sd
        if self.dist_type == "lognormal":
            lam, zeta = self._lognormal_lam_zeta()
            x_val = math.exp(np.clip(lam + zeta * z, -700.0, 700.0))
            return x_val, zeta * x_val
        if self.dist_type == "gumbel_max":
            loc, scale = self._gumbel_loc_scale()
            nlc = _neg_log_norm_cdf(z)
            ln_nlc = math.log(nlc)
            x_val = loc - scale * ln_nlc
            log_dx = math.log(scale) + float(stats.norm.logpdf(z)) - float(stats.norm.logcdf(z)) - ln_nlc
            return x_val, math.exp(np.clip(log_dx, -700.0, 700.0))
        # weibull: 1 - exp(-(x/eta)^beta) = Phi(z) -> (x/eta)^beta = -ln(Phi(-z))
        beta, eta = self.params
        t = _neg_log_norm_cdf(-z)
        ln_t = math.log(t)
        x_val = eta * math.exp(np.clip(ln_t / beta, -700.0, 700.0))
        log_dx = (
            math.log(eta)
            - math.log(beta)
            + (1.0 / beta - 1.0) * ln_t
            + float(stats.norm.logpdf(z))
            - float(stats.norm.logcdf(-z))
        )
        return x_val, math.exp(np.clip(log_dx, -700.0, 700.0))

    def _z_to_x_vec(self, z: np.ndarray) -> np.ndarray:
        """Vectorized tail-safe map ``z -> x`` from 1D standard normal array ``z``."""
        if self.dist_type == "normal":
            mu, sd = self.params
            return mu + sd * z
        if self.dist_type == "lognormal":
            lam, zeta = self._lognormal_lam_zeta()
            return np.exp(np.clip(lam + zeta * z, -700.0, 700.0))
        if self.dist_type == "gumbel_max":
            loc, scale = self._gumbel_loc_scale()
            nlc = _neg_log_norm_cdf_vec(z)
            return loc - scale * np.log(nlc)
        beta, eta = self.params
        t = _neg_log_norm_cdf_vec(-z)
        return eta * np.exp(np.clip(np.log(t) / beta, -700.0, 700.0))


# ---------------------------------------------------------------------------
# Liu & Der Kiureghian (1986) Nataf Correlation Distortion & Cholesky Map
# ---------------------------------------------------------------------------


def _nataf_pair_rho0(m_i: MarginalDist, m_j: MarginalDist, rho_x: float) -> float:
    """Solve for latent Gaussian correlation ``rho_0`` matching physical Pearson ``rho_x``."""
    if abs(rho_x) < 1e-14:
        return 0.0
    if m_i.dist_type == "normal" and m_j.dist_type == "normal":
        return float(rho_x)
    if m_i.dist_type == "lognormal" and m_j.dist_type == "lognormal":
        _, zi = m_i._lognormal_lam_zeta()
        _, zj = m_j._lognormal_lam_zeta()
        vi = m_i.params[1] / m_i.params[0]
        vj = m_j.params[1] / m_j.params[0]
        arg = rho_x * vi * vj
        if arg <= -1.0:
            raise ValueError(f"Incompatible lognormal correlation {rho_x} for {m_i.name} and {m_j.name}.")
        return float(np.clip(math.log1p(arg) / (zi * zj), -0.9999, 0.9999))
    if m_i.dist_type == "normal" and m_j.dist_type == "lognormal":
        _, zj = m_j._lognormal_lam_zeta()
        vj = m_j.params[1] / m_j.params[0]
        return float(np.clip(rho_x * vj / zj, -0.9999, 0.9999))
    if m_i.dist_type == "lognormal" and m_j.dist_type == "normal":
        _, zi = m_i._lognormal_lam_zeta()
        vi = m_i.params[1] / m_i.params[0]
        return float(np.clip(rho_x * vi / zi, -0.9999, 0.9999))

    # 2D Gauss-Hermite quadrature on standard normal space
    z1_nodes = math.sqrt(2.0) * _GH_NODES
    t2_scaled = math.sqrt(2.0) * _GH_NODES
    mu_i, sd_i = m_i.mean, m_i.std
    mu_j, sd_j = m_j.mean, m_j.std
    h_i = (m_i._z_to_x_vec(z1_nodes) - mu_i) / sd_i
    w1 = _GH_WEIGHTS / math.sqrt(math.pi)
    w2 = _GH_WEIGHTS / math.sqrt(math.pi)

    def _corr_diff(r0: float) -> float:
        s_comp = math.sqrt(max(0.0, 1.0 - r0 * r0))
        # Z2[a, b] = r0 * z1[a] + sqrt(1 - r0^2) * t2_scaled[b]
        z2_grid = r0 * z1_nodes[:, None] + s_comp * t2_scaled[None, :]
        h_j_grid = (m_j._z_to_x_vec(z2_grid.ravel()).reshape(z2_grid.shape) - mu_j) / sd_j
        inner = h_j_grid @ w2
        est = float(np.dot(w1 * h_i, inner))
        return est - rho_x

    f_lo = _corr_diff(-0.9995)
    f_hi = _corr_diff(0.9995)
    if f_lo > 0.0 or f_hi < 0.0:
        raise ValueError(
            f"Target correlation {rho_x} lies outside attainable Nataf range for ({m_i.name}, {m_j.name})."
        )
    return float(optimize.brentq(_corr_diff, -0.9995, 0.9995, xtol=1e-12))


def _build_nataf_cholesky(marginals: Sequence[MarginalDist], corr) -> np.ndarray:
    """Validate ``marginals`` and ``corr`` and return lower-triangular Nataf Cholesky factor ``L``."""
    if not isinstance(marginals, Sequence) or len(marginals) == 0:
        raise ValueError("marginals must be a non-empty sequence of MarginalDist instances.")
    for m in marginals:
        if not isinstance(m, MarginalDist):
            raise TypeError(f"Each element of marginals must be a MarginalDist, got {type(m).__name__}.")
    d = len(marginals)
    if corr is None:
        return np.eye(d, dtype=float)

    R_x = check_corr_matrix(corr, d)
    R_z = np.eye(d, dtype=float)
    for i in range(d):
        for j in range(i + 1, d):
            r0 = _nataf_pair_rho0(marginals[i], marginals[j], float(R_x[i, j]))
            R_z[i, j] = R_z[j, i] = r0

    eigvals = np.linalg.eigvalsh(R_z)
    if float(np.min(eigvals)) <= 0.0:
        raise ValueError("Nataf-distorted Gaussian correlation matrix is not positive-definite.")
    return np.linalg.cholesky(R_z)


def _u_to_x(u: np.ndarray, marginals: Sequence[MarginalDist], L: np.ndarray) -> np.ndarray:
    """Map standard normal vector ``u`` (shape ``(d,)``) to physical coordinates ``x``."""
    z = L @ u
    x = np.empty_like(u, dtype=float)
    for j, m in enumerate(marginals):
        x[j], _ = m._z_to_x_scalar(float(z[j]))
    return x


def _u_batch_to_x(U: np.ndarray, marginals: Sequence[MarginalDist], L: np.ndarray) -> np.ndarray:
    """Map batch ``U`` (shape ``(N, d)``) of standard normal vectors to physical ``X`` (``(N, d)``)."""
    Z = U @ L.T
    X = np.empty_like(Z, dtype=float)
    for j, m in enumerate(marginals):
        X[:, j] = m._z_to_x_vec(Z[:, j])
    return X


def _wrap_limit_state(limit_state_fn: Callable, x_probe: np.ndarray) -> Callable[[np.ndarray], float]:
    """Normalize ``limit_state_fn`` so it accepts a 1D ``x`` vector and returns a finite float."""
    if not callable(limit_state_fn):
        raise TypeError("limit_state_fn must be callable.")
    unpack_args = False
    try:
        v0 = limit_state_fn(x_probe)
    except TypeError:
        v0 = limit_state_fn(*x_probe)
        unpack_args = True
    _ = as_real_float(v0, "limit_state_fn(x0)")

    if unpack_args:
        return lambda xv: as_real_float(limit_state_fn(*xv), "limit_state_fn(x)")
    return lambda xv: as_real_float(limit_state_fn(xv), "limit_state_fn(x)")


# ---------------------------------------------------------------------------
# Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FORMResult:
    """First-Order Reliability Method (HL-RF FORM) design point, reliability index, and sensitivities."""

    beta_hl: float
    pf_form: float
    design_point_u: np.ndarray
    design_point_x: np.ndarray
    alpha_sensitivities: np.ndarray
    importance_factors: np.ndarray
    converged: bool
    n_iter: int

    def summary(self) -> str:
        head = (
            f"FORM Result (beta_HL={self.beta_hl:.5g}, P_f={self.pf_form:.4e}, "
            f"converged={self.converged}, n_iter={self.n_iter})\n"
        )
        rows = [
            [
                i,
                float(self.design_point_u[i]),
                float(self.design_point_x[i]),
                float(self.alpha_sensitivities[i]),
                float(self.importance_factors[i]),
            ]
            for i in range(self.design_point_u.size)
        ]
        return head + table(["Var", "u*", "x*", "alpha", "alpha^2"], rows, floatfmt=".5g")

    def __str__(self) -> str:
        return self.summary()


@dataclass
class SORMResult:
    """Second-Order Reliability Method (Breitung asymptotic SORM) result."""

    form: FORMResult
    principal_curvatures: np.ndarray
    pf_breitung: float
    beta_equiv: float

    def summary(self) -> str:
        if self.principal_curvatures.size:
            curv_str = ", ".join(f"{k:.4g}" for k in self.principal_curvatures)
        else:
            curv_str = "none"
        rows = [
            ["FORM", self.form.beta_hl, self.form.pf_form],
            ["SORM (Breitung)", self.beta_equiv, self.pf_breitung],
        ]
        return f"SORM Result (curvatures=[{curv_str}])\n" + table(["Method", "Beta", "P_f"], rows, floatfmt=".5g")

    def __str__(self) -> str:
        return self.summary()


@dataclass
class ISResult:
    """Design-point Importance Sampling structural reliability estimate."""

    pf_est: float
    pf_se: float
    cov_ratio: float
    ci_low: float
    ci_high: float
    beta_equiv: float
    n_samples: int

    def summary(self) -> str:
        rows = [[self.pf_est, self.pf_se, self.cov_ratio, self.ci_low, self.ci_high, self.beta_equiv, self.n_samples]]
        return table(["P_f", "SE", "CoV", "CI Low", "CI High", "Beta Equiv", "N"], rows, floatfmt=".5g")

    def __str__(self) -> str:
        return self.summary()


# ---------------------------------------------------------------------------
# Solvers: FORM, SORM, Importance Sampling
# ---------------------------------------------------------------------------


def _grad_G_u(G_fn: Callable[[np.ndarray], float], u: np.ndarray, h: float = 1e-4) -> np.ndarray:
    """Fourth-order central finite-difference gradient of ``G(u)`` in standard-normal space."""
    d = u.size
    grad = np.empty(d, dtype=float)
    for j in range(d):
        u_p1 = u.copy()
        u_m1 = u.copy()
        u_p2 = u.copy()
        u_m2 = u.copy()
        u_p1[j] += h
        u_m1[j] -= h
        u_p2[j] += 2.0 * h
        u_m2[j] -= 2.0 * h
        grad[j] = (-G_fn(u_p2) + 8.0 * G_fn(u_p1) - 8.0 * G_fn(u_m1) + G_fn(u_m2)) / (12.0 * h)
    return grad


def form(
    limit_state_fn: Callable,
    marginals: list[MarginalDist],
    corr=None,
    tol: float = 1e-8,
    max_iter: int = 150,
) -> FORMResult:
    """Compute the Hasofer-Lind-Rackwitz-Fiessler (HL-RF) FORM reliability index and design point.

    Uses Nataf transformation :math:`u \\mapsto z = L u \\mapsto x` and Zhang & Der Kiureghian (1995)
    Armijo merit-function backtracking line search for robust convergence on nonlinear limit states.
    """
    tol_v = as_positive_float(tol, "tol")
    max_it = as_int_param(max_iter, "max_iter", min_val=1)
    L = _build_nataf_cholesky(marginals, corr)
    d = len(marginals)

    u_curr = np.zeros(d, dtype=float)
    x0 = _u_to_x(u_curr, marginals, L)
    g_x = _wrap_limit_state(limit_state_fn, x0)
    G_fn = lambda uv: g_x(_u_to_x(uv, marginals, L))

    g_origin = G_fn(u_curr)
    sign_origin = 1.0 if g_origin >= 0.0 else -1.0

    grad0 = _grad_G_u(G_fn, u_curr)
    norm_grad0 = float(np.linalg.norm(grad0))
    if norm_grad0 == 0.0:
        # Perturb anisotropically off critical saddle at u=0; reject genuinely flat/constant limit states
        ramp = np.arange(1, d + 1, dtype=float)
        u_trial = 0.1 * ramp / float(np.linalg.norm(ramp))
        grad_trial = _grad_G_u(G_fn, u_trial)
        norm_trial = float(np.linalg.norm(grad_trial))
        if norm_trial == 0.0:
            raise ValueError(
                "Limit-state gradient vanishes identically; FORM requires a non-constant limit-state function."
            )
        u_curr = u_trial
        grad0 = grad_trial
        norm_grad0 = norm_trial

    # Scale-invariant Zhang-Der Kiureghian merit penalty parameter
    c_pen = 2.0 * abs(g_origin) / (norm_grad0**2) + 10.0 / norm_grad0
    converged = False
    n_iter = 0

    for it in range(1, max_it + 1):
        n_iter = it
        Gk = G_fn(u_curr)
        gk = _grad_G_u(G_fn, u_curr)
        gnorm = float(np.linalg.norm(gk))
        if gnorm < 1e-30:
            break

        # Exact HL-RF target point & step direction
        u_hlrf = ((float(np.dot(gk, u_curr)) - Gk) / (gnorm * gnorm)) * gk
        dk = u_hlrf - u_curr
        step_norm = float(np.linalg.norm(dk))
        g_dist = abs(Gk) / gnorm

        if g_dist <= tol_v and step_norm <= tol_v * (1.0 + float(np.linalg.norm(u_curr))):
            u_curr = u_hlrf
            converged = True
            break

        c_pen = max(c_pen, 2.0 * float(np.linalg.norm(u_curr)) / gnorm + 10.0 / norm_grad0)
        merit_curr = 0.5 * float(np.dot(u_curr, u_curr)) + c_pen * abs(Gk)
        slope = float(np.dot(u_curr, dk)) - c_pen * abs(Gk)
        if slope >= 0.0:
            slope = -0.5 * (step_norm**2)

        lam = 1.0
        u_next = u_hlrf
        for _ in range(25):
            u_try = u_curr + lam * dk
            G_try = G_fn(u_try)
            merit_try = 0.5 * float(np.dot(u_try, u_try)) + c_pen * abs(G_try)
            if merit_try <= merit_curr + 1e-4 * lam * slope:
                u_next = u_try
                break
            lam *= 0.5
        else:
            u_next = u_curr + lam * dk

        diff_norm = float(np.linalg.norm(u_next - u_curr))
        u_curr = u_next
        G_new = G_fn(u_curr)
        if abs(G_new) / gnorm <= tol_v and diff_norm <= tol_v * (1.0 + float(np.linalg.norm(u_curr))):
            converged = True
            break

    norm_u = float(np.linalg.norm(u_curr))
    beta_hl = 0.0 if norm_u == 0.0 else sign_origin * norm_u
    pf_form = float(stats.norm.cdf(-beta_hl))

    if norm_u > 1e-15:
        alpha = u_curr / beta_hl
    else:
        g_star = _grad_G_u(G_fn, u_curr)
        gn = float(np.linalg.norm(g_star))
        alpha = (-g_star / gn) if gn > 0.0 else np.eye(1, d, 0, dtype=float).ravel()

    alpha = alpha / float(np.linalg.norm(alpha))
    imp = alpha * alpha
    x_star = _u_to_x(u_curr, marginals, L)

    return FORMResult(
        beta_hl=float(beta_hl),
        pf_form=pf_form,
        design_point_u=u_curr.copy(),
        design_point_x=x_star,
        alpha_sensitivities=alpha,
        importance_factors=imp,
        converged=converged,
        n_iter=n_iter,
    )


def _orthogonal_rotation_last_row(unit_vec: np.ndarray) -> np.ndarray:
    """Construct an orthogonal matrix ``Q`` (``Q @ Q.T = I``) whose last row equals ``unit_vec``."""
    d = unit_vec.size
    v = unit_vec / float(np.linalg.norm(unit_vec))
    _, _, vt = np.linalg.svd(v.reshape(1, d), full_matrices=True)
    Q = np.empty((d, d), dtype=float)
    if d > 1:
        Q[:-1, :] = vt[1:, :]
    Q[-1, :] = v
    # Ensure right-handed det(Q) = +1 when d > 1
    if d > 1 and np.linalg.det(Q) < 0.0:
        Q[0, :] = -Q[0, :]
    return Q


def sorm(
    limit_state_fn: Callable,
    marginals: list[MarginalDist],
    corr=None,
) -> SORMResult:
    """Compute Breitung's asymptotic Second-Order Reliability Method (SORM) failure probability."""
    form_res = form(limit_state_fn, marginals, corr=corr)
    d = len(marginals)
    if d == 1:
        return SORMResult(
            form=form_res,
            principal_curvatures=np.empty(0, dtype=float),
            pf_breitung=form_res.pf_form,
            beta_equiv=form_res.beta_hl,
        )

    L = _build_nataf_cholesky(marginals, corr)
    u_star = form_res.design_point_u
    g_x = _wrap_limit_state(limit_state_fn, form_res.design_point_x)
    G_fn = lambda uv: g_x(_u_to_x(uv, marginals, L))

    norm_u = float(np.linalg.norm(u_star))
    last_row = (u_star / norm_u) if norm_u > 1e-15 else form_res.alpha_sensitivities
    Q = _orthogonal_rotation_last_row(last_row)
    tangent_basis = Q[:-1, :]  # (d - 1, d)

    grad_star = _grad_G_u(G_fn, u_star)
    grad_norm = max(float(np.linalg.norm(grad_star)), 1e-30)

    # Compute (d - 1) x (d - 1) reduced Hessian directly in the tangent subspace
    m = d - 1
    H_tan = np.zeros((m, m), dtype=float)
    G0 = G_fn(u_star)
    h = 1e-4
    for a in range(m):
        qa = tangent_basis[a]
        H_tan[a, a] = (G_fn(u_star + h * qa) - 2.0 * G0 + G_fn(u_star - h * qa)) / (h * h)
        for b in range(a + 1, m):
            qb = tangent_basis[b]
            g_pp = G_fn(u_star + h * qa + h * qb)
            g_pm = G_fn(u_star + h * qa - h * qb)
            g_mp = G_fn(u_star - h * qa + h * qb)
            g_mm = G_fn(u_star - h * qa - h * qb)
            val = (g_pp - g_pm - g_mp + g_mm) / (4.0 * h * h)
            H_tan[a, b] = H_tan[b, a] = val

    # Align curvature sign with outward failure normal alpha = -grad G(u*) / ||grad G(u*)||
    # Since grad G(u*) points into safe region (opposite alpha), +H_tan / ||grad G|| gives
    # positive kappa when failure region curves away from origin (smaller P_f).
    sign_align = -1.0 if float(np.dot(grad_star, form_res.alpha_sensitivities)) > 0.0 else 1.0
    A = sign_align * (0.5 * (H_tan + H_tan.T)) / grad_norm
    kappas = np.linalg.eigvalsh(A)

    if form_res.beta_hl < 0.0:
        # Origin lies inside failure domain: apply Breitung's Laplace curvature integral
        # to the rare safe complement {G(u) > 0} with beta_safe = -beta_hl > 0 and kappa_safe = -kappa.
        beta_safe = -form_res.beta_hl
        kappas_safe = -kappas
        factors_safe = np.maximum(0.05, 1.0 + beta_safe * kappas_safe)
        scale_safe = float(np.prod(factors_safe ** (-0.5)))
        p_safe = float(np.clip(float(stats.norm.cdf(-beta_safe)) * scale_safe, 0.0, 1.0))
        pf_sorm = float(np.clip(1.0 - p_safe, 0.0, 1.0))
        if p_safe >= 1.0:
            beta_eq = float("inf")
        elif p_safe <= 0.0:
            beta_eq = -float("inf")
        else:
            beta_eq = -float(stats.norm.isf(p_safe))
    else:
        factors = np.maximum(0.05, 1.0 + form_res.beta_hl * kappas)
        scale_factor = float(np.prod(factors ** (-0.5)))
        pf_sorm = float(np.clip(form_res.pf_form * scale_factor, 0.0, 1.0))
        if pf_sorm <= 0.0:
            beta_eq = float("inf")
        elif pf_sorm >= 1.0:
            beta_eq = -float("inf")
        else:
            beta_eq = float(stats.norm.isf(pf_sorm))

    return SORMResult(
        form=form_res,
        principal_curvatures=kappas,
        pf_breitung=pf_sorm,
        beta_equiv=beta_eq,
    )


def importance_sampling(
    limit_state_fn: Callable,
    marginals: list[MarginalDist],
    corr=None,
    n_samples: int = 4000,
    seed: int = 42,
) -> ISResult:
    """Estimate failure probability via Gaussian Importance Sampling centered at the FORM design point ``u*``."""
    n_s = as_int_param(n_samples, "n_samples", min_val=10)
    seed_i = as_int_param(seed, "seed")
    form_res = form(limit_state_fn, marginals, corr=corr)
    L = _build_nataf_cholesky(marginals, corr)
    d = len(marginals)
    u_star = form_res.design_point_u

    rng = np.random.default_rng(seed_i)
    eps = rng.standard_normal((n_s, d))
    U = u_star[None, :] + eps
    X = _u_batch_to_x(U, marginals, L)

    g_row = _wrap_limit_state(limit_state_fn, form_res.design_point_x)

    # Safely test whether limit_state_fn supports column-unpacked vectorized evaluation X.T
    g_vals: np.ndarray | None = None
    n_probe = min(4, n_s)
    ref_probe = np.array([g_row(X[k]) for k in range(n_probe)], dtype=float)
    try:
        cand_probe = np.asarray(limit_state_fn(X[:n_probe].T), dtype=float)
        if cand_probe.shape == (n_probe,) and np.allclose(cand_probe, ref_probe, rtol=1e-12, atol=1e-12):
            cand_all = np.asarray(limit_state_fn(X.T), dtype=float)
            if cand_all.shape == (n_s,) and np.isfinite(cand_all).all():
                g_vals = cand_all
    except Exception:
        g_vals = None

    if g_vals is None:
        g_vals = np.array([g_row(X[k]) for k in range(n_s)], dtype=float)

    # Exact log likelihood ratio: -u*^T U + 0.5 ||u*||^2 = -u*^T eps - 0.5 ||u*||^2
    log_w = -(eps @ u_star) - 0.5 * float(np.dot(u_star, u_star))
    weights = np.zeros(n_s, dtype=float)
    if form_res.beta_hl < 0.0:
        # Origin lies inside failure domain: integrate rare safe complement I{G(U) > 0} around u*
        safe = g_vals > 0.0
        if np.any(safe):
            weights[safe] = np.exp(np.clip(log_w[safe], -745.0, 700.0))
        p_safe = float(np.mean(weights))
        pf_se = float(np.std(weights, ddof=1) / math.sqrt(n_s))
        pf_est = float(np.clip(1.0 - p_safe, 0.0, 1.0))
        if p_safe >= 1.0:
            beta_eq = float("inf")
        elif p_safe <= 0.0:
            beta_eq = -float("inf")
        else:
            beta_eq = -float(stats.norm.isf(p_safe))
    else:
        failed = g_vals <= 0.0
        if np.any(failed):
            weights[failed] = np.exp(np.clip(log_w[failed], -745.0, 700.0))
        pf_est = float(np.mean(weights))
        pf_se = float(np.std(weights, ddof=1) / math.sqrt(n_s))
        if pf_est <= 0.0:
            beta_eq = float("inf")
        elif pf_est >= 1.0:
            beta_eq = -float("inf")
        else:
            beta_eq = float(stats.norm.isf(pf_est))

    cov_ratio = (pf_se / pf_est) if pf_est > 0.0 else float("inf")
    z95 = 1.959963984540054
    ci_low = max(0.0, pf_est - z95 * pf_se)
    ci_high = min(1.0, pf_est + z95 * pf_se)

    return ISResult(
        pf_est=pf_est,
        pf_se=pf_se,
        cov_ratio=cov_ratio,
        ci_low=ci_low,
        ci_high=ci_high,
        beta_equiv=beta_eq,
        n_samples=n_s,
    )
