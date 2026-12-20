"""Repairable systems reliability: Laplace trend test, Crow-AMSAA NHPP, and Nelson MCF.

Distinguishes non-homogeneous Poisson process (NHPP) point-process modeling of repairable assets
from i.i.d. renewal assumptions, providing MIL-HDBK-189 Laplace centroid trend testing, exact
Crow (1974) Power-Law NHPP estimation with pivotal chi-square shape intervals and optimal
overhaul age, and Nelson's nonparametric Mean Cumulative Function with Lawless-Nadeau variance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special, stats

from ._common import (
    _reject_bool_complex,
    as_1d,
    as_positive_float,
    check_conf,
    table,
)

__all__ = [
    "CrowAMSAAFit",
    "CrowAMSAAResult",
    "LaplaceTrendResult",
    "MCFResult",
    "crow_amsaa",
    "laplace_trend_test",
    "mcf",
]


def _validate_event_times(event_times, min_n: int = 2) -> np.ndarray:
    t = as_1d(event_times, "event_times", min_n=min_n)
    if np.any(t <= 0.0):
        raise ValueError("event_times must be strictly > 0.")
    return np.sort(t)


def _validate_nonneg_times(t, name: str = "t", *, strictly_positive: bool = False) -> np.ndarray:
    raw = np.asarray(t)
    _reject_bool_complex(raw, name)
    arr = np.asarray(raw, dtype=float)
    if arr.ndim > 1:
        raise ValueError(f"{name} must be a scalar or 1D array, got {arr.ndim}D.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain finite numeric values.")
    if strictly_positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be strictly > 0.")
    if not strictly_positive and np.any(arr < 0.0):
        raise ValueError(f"{name} must be >= 0.")
    return arr


@dataclass
class LaplaceTrendResult:
    """MIL-HDBK-189 / Cox-Lewis Laplace centroid test for HPP vs. monotonic intensity trend."""

    z_stat: float
    p_value: float
    n_events: int
    end_time: float
    trend: str

    def summary(self) -> str:
        rows = [
            ["Laplace U (Z)", self.z_stat],
            ["Two-sided p-value", self.p_value],
            ["Observed events", self.n_events],
            ["Observation end time", self.end_time],
            ["Trend classification", self.trend],
        ]
        return "Laplace Centroid Trend Test\n" + table(["Metric", "Value"], rows)

    def __str__(self) -> str:
        return self.summary()


def laplace_trend_test(event_times, end_time: float | None = None) -> LaplaceTrendResult:
    """Test homogeneous Poisson process (HPP) against improving or deteriorating ROCOF trend.

    When ``end_time`` is provided (time-truncated at ``T >= max(event_times)``), all ``m >= 2`` events
    are included. When ``end_time is None`` (failure-truncated at ``T = t_m``), the test conditions
    on ``t_m`` using the first ``m - 1`` failure times and requires ``m >= 3``.
    """
    req_min_n = 2 if end_time is not None else 3
    t = _validate_event_times(event_times, min_n=req_min_n)
    m = int(t.size)
    if end_time is not None:
        T = as_positive_float(end_time, "end_time")
        if T < float(t[-1]):
            raise ValueError(f"end_time ({T}) must be >= max(event_times) ({t[-1]}).")
        z_stat = float((np.mean(t) - 0.5 * T) / (T / np.sqrt(12.0 * float(m))))
    else:
        T = float(t[-1])
        z_stat = float((np.mean(t[:-1]) - 0.5 * T) / (T / np.sqrt(12.0 * float(m - 1))))

    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    if p_val < 0.05:
        trend = "deteriorating" if z_stat > 0.0 else "improving"
    else:
        trend = "stationary"

    return LaplaceTrendResult(
        z_stat=z_stat,
        p_value=p_val,
        n_events=m,
        end_time=T,
        trend=trend,
    )


@dataclass
class CrowAMSAAFit:
    """Crow (1974) / AMSAA Power-Law Non-Homogeneous Poisson Process Lambda(t) = (t / eta)**beta."""

    beta: float
    eta: float
    lam_coef: float
    n_events: int
    end_time: float
    time_truncated: bool
    beta_ci: tuple[float, float]
    intensity_at_end: float
    mtbf_instantaneous: float
    beta_unbiased: float = float("nan")

    def mean_cumulative(self, t) -> np.ndarray:
        """Evaluate expected cumulative number of failures Lambda(t) = (t / eta)**beta for t >= 0."""
        arr = _validate_nonneg_times(t, "t", strictly_positive=False)
        out = np.zeros_like(arr, dtype=float)
        pos = arr > 0.0
        if np.any(pos):
            log_val = self.beta * (np.log(arr[pos]) - np.log(self.eta))
            out[pos] = np.exp(np.clip(log_val, -745.0, 700.0))
        return np.asarray(out, dtype=float)

    def intensity(self, t) -> np.ndarray:
        """Evaluate ROCOF / failure intensity rho(t) = (beta / eta) * (t / eta)**(beta - 1) for t > 0."""
        arr = _validate_nonneg_times(t, "t", strictly_positive=True)
        log_val = np.log(self.beta) - np.log(self.eta) + (self.beta - 1.0) * (np.log(arr) - np.log(self.eta))
        return np.asarray(np.exp(np.clip(log_val, -745.0, 700.0)), dtype=float)

    def optimal_overhaul_time(self, cost_overhaul: float, cost_minimal_repair: float) -> float:
        """Return long-run cost-minimizing overhaul interval under minimal repair (requires beta > 1)."""
        c_ov = as_positive_float(cost_overhaul, "cost_overhaul")
        c_mr = as_positive_float(cost_minimal_repair, "cost_minimal_repair")
        if self.beta <= 1.0:
            raise ValueError(
                f"Optimal preventive overhaul requires wear-out (beta > 1), got beta={self.beta:.4g}."
            )
        ratio = c_ov / ((self.beta - 1.0) * c_mr)
        return float(self.eta * np.exp(np.log(ratio) / self.beta))

    def summary(self) -> str:
        trunc = "time-truncated" if self.time_truncated else "failure-truncated"
        rows = [
            ["beta (shape)", self.beta],
            ["beta_unbiased", self.beta_unbiased],
            ["beta CI low", self.beta_ci[0]],
            ["beta CI high", self.beta_ci[1]],
            ["eta (scale)", self.eta],
            ["lambda (eta^-beta)", self.lam_coef],
            ["Intensity at T", self.intensity_at_end],
            ["Instantaneous MTBF at T", self.mtbf_instantaneous],
        ]
        hdr = f"Crow-AMSAA Power-Law NHPP ({trunc}, m={self.n_events}, T={self.end_time:g})\n"
        return hdr + table(["Parameter", "Estimate"], rows)

    def __str__(self) -> str:
        return self.summary()


def crow_amsaa(
    event_times,
    end_time: float | None = None,
    conf: float = 0.95,
) -> CrowAMSAAFit:
    """Fit Crow (1974) Power-Law NHPP Lambda(t) = (t / eta)**beta with exact pivotal chi-square CI."""
    t = _validate_event_times(event_times, min_n=2)
    c = check_conf(conf)
    time_truncated = end_time is not None
    T = as_positive_float(end_time, "end_time") if time_truncated else float(t[-1])
    if T < float(t[-1]):
        raise ValueError(f"end_time ({T}) must be >= max(event_times) ({t[-1]}).")

    m = int(t.size)
    lt_mask = t < T
    if not np.any(lt_mask):
        raise ValueError("At least one event time must be strictly less than end_time.")

    # Tied terminal failures t == T have ln(T / T) == 0.0 while m counts all events <= T
    sum_log = float(np.sum(np.log(T) - np.log(t[lt_mask])))
    beta = float(m) / sum_log
    if time_truncated:
        beta_unbiased = float(m - 1) / sum_log
    elif m > 2:
        beta_unbiased = float(m - 2) / sum_log
    else:
        beta_unbiased = float("nan")
    eta = float(T * np.exp(-np.log(float(m)) / beta))
    log_lam = -beta * np.log(eta)
    lam_coef = float(np.exp(np.clip(log_lam, -745.0, 700.0)))

    df = 2 * m if time_truncated else 2 * (m - 1)
    alpha = 1.0 - c
    beta_lo = float(stats.chi2.ppf(0.5 * alpha, df=df) / (2.0 * sum_log))
    beta_hi = float(stats.chi2.ppf(1.0 - 0.5 * alpha, df=df) / (2.0 * sum_log))

    intensity_end = float(beta * float(m) / T)
    mtbf_inst = float(1.0 / intensity_end)

    return CrowAMSAAFit(
        beta=beta,
        eta=eta,
        lam_coef=lam_coef,
        n_events=m,
        end_time=T,
        time_truncated=time_truncated,
        beta_ci=(beta_lo, beta_hi),
        intensity_at_end=intensity_end,
        mtbf_instantaneous=mtbf_inst,
        beta_unbiased=beta_unbiased,
    )


CrowAMSAAResult = CrowAMSAAFit


@dataclass
class MCFResult:
    """Nelson (2003) nonparametric Mean Cumulative Function with Lawless-Nadeau variance & log-CIs."""

    times: np.ndarray
    mcf: np.ndarray
    se: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    n_at_risk: np.ndarray

    def summary(self) -> str:
        idx = np.linspace(0, self.times.size - 1, min(self.times.size, 12), dtype=int)
        idx = np.unique(idx)
        rows = [
            [
                float(self.times[j]),
                int(self.n_at_risk[j]),
                float(self.mcf[j]),
                float(self.se[j]),
                float(self.ci_low[j]),
                float(self.ci_high[j]),
            ]
            for j in idx
        ]
        return "Nelson Nonparametric Mean Cumulative Function (MCF)\n" + table(
            ["Time", "AtRisk", "MCF", "SE", "CI Low", "CI High"], rows
        )

    def __str__(self) -> str:
        return self.summary()


def mcf(system_events: list[np.ndarray], censor_times, conf: float = 0.95) -> MCFResult:
    """Estimate nonparametric Mean Cumulative Function across K censored repairable systems.

    Uses Lawless & Nadeau (1995) robust system-level martingale residual variance estimation
    and log-transformed confidence intervals so ``ci_low`` is strictly positive everywhere.
    """
    if not isinstance(system_events, (list, tuple)):
        raise TypeError("system_events must be a list or tuple of 1D event-time arrays.")
    k_sys = len(system_events)
    if k_sys < 2:
        raise ValueError(f"mcf requires at least 2 systems, got {k_sys}.")

    c_times = as_1d(censor_times, "censor_times", min_n=k_sys)
    if c_times.size != k_sys:
        raise ValueError(f"censor_times length ({c_times.size}) must match len(system_events) ({k_sys}).")
    if np.any(c_times <= 0.0):
        raise ValueError("censor_times must be strictly > 0.")
    c = check_conf(conf)

    cleaned: list[np.ndarray] = []
    for k, ev in enumerate(system_events):
        raw_k = np.asarray(ev)
        _reject_bool_complex(raw_k, f"system_events[{k}]")
        arr_k = np.asarray(raw_k, dtype=float).ravel()
        if not np.isfinite(arr_k).all():
            raise ValueError(f"system_events[{k}] must contain finite numeric values.")
        if arr_k.size > 0:
            if np.any(arr_k <= 0.0):
                raise ValueError(f"system_events[{k}] event times must be strictly > 0.")
            if np.any(arr_k > c_times[k]):
                raise ValueError(
                    f"system_events[{k}] contains event time > censor_times[{k}] ({c_times[k]})."
                )
        cleaned.append(np.sort(arr_k))

    non_empty = [a for a in cleaned if a.size > 0]
    if not non_empty:
        raise ValueError("At least one recurrence event is required across system_events.")

    uniq_t = np.unique(np.concatenate(non_empty))
    m_pts = uniq_t.size

    at_risk = c_times[:, None] >= uniq_t[None, :]
    n_at_risk = np.sum(at_risk, axis=0).astype(int)

    counts = np.zeros((k_sys, m_pts), dtype=float)
    for k, arr_k in enumerate(cleaned):
        if arr_k.size > 0:
            pos = np.searchsorted(uniq_t, arr_k)
            np.add.at(counts[k], pos, 1.0)

    risk_f = n_at_risk.astype(float)
    dmcf = np.sum(counts, axis=0) / risk_f
    mcf_vals = np.cumsum(dmcf)

    # Lawless & Nadeau (1995, Eq. 2.6) nonparametric variance across K systems,
    # augmented with Poisson jump variance d_j / 1^2 = dmcf[j] on single-survivor tail steps (n_at_risk == 1).
    inc_u = (at_risk.astype(float) / risk_f[None, :]) * (counts - dmcf[None, :])
    cum_u = np.cumsum(inc_u, axis=1)
    poisson_tail_var = np.cumsum(np.where(n_at_risk == 1, dmcf, 0.0))
    var_mcf = np.sum(cum_u * cum_u, axis=0) + poisson_tail_var
    se_vals = np.sqrt(np.maximum(var_mcf, 0.0))

    z_crit = float(special.ndtri(0.5 + 0.5 * c))
    rel_se = se_vals / mcf_vals
    factor = np.exp(np.minimum(z_crit * rel_se, 700.0))
    ci_low = mcf_vals / factor
    ci_high = mcf_vals * factor

    return MCFResult(
        times=uniq_t,
        mcf=mcf_vals,
        se=se_vals,
        ci_low=ci_low,
        ci_high=ci_high,
        n_at_risk=n_at_risk,
    )
