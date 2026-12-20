"""Specialized statistical diagnostic plots for engstat_adv (lazy-loaded Matplotlib layer)."""

from __future__ import annotations

import numpy as np

from . import plotting

__all__ = [
    "plot_contributions",
    "plot_hierarchical_shrinkage",
    "plot_mcf",
    "plot_sprt",
    "plot_t2_spe",
]


def plot_t2_spe(pca_res, ax_t2=None, ax_q=None):
    """Plot paired PCA Hotelling T^2 and Squared Prediction Error (Q / SPE) monitoring charts."""
    if ax_t2 is None or ax_q is None:
        fig, (ax_t2, ax_q) = plotting.figure(1, 2)
    else:
        fig = ax_t2.figure
    idx = np.arange(1, pca_res.t2.size + 1)

    ax_t2.plot(idx, pca_res.t2, "-", color=plotting.COLORS["cobalt"], lw=1.3, label=r"In-model $T^2$")
    ax_t2.axhline(pca_res.t2_ucl, color=plotting.COLORS["crimson"], ls="--", lw=1.2, label="UCL")
    if np.any(pca_res.out_of_control_t2):
        ooc = pca_res.out_of_control_t2
        ax_t2.plot(
            idx[ooc],
            pca_res.t2[ooc],
            "o",
            color=plotting.COLORS["crimson"],
            ms=4.6,
            label="Out-of-control",
        )
    ax_t2.set_xlabel("Sample index (-)")
    ax_t2.set_ylabel(r"Hotelling $T^2$ (-)")
    ax_t2.legend(loc="upper left")

    ax_q.plot(idx, pca_res.q_spe, "-", color=plotting.COLORS["cerulean"], lw=1.3, label=r"Residual $Q$ (SPE)")
    ax_q.axhline(pca_res.q_ucl, color=plotting.COLORS["crimson"], ls="--", lw=1.2, label="UCL")
    if np.any(pca_res.out_of_control_q):
        ooc_q = pca_res.out_of_control_q
        ax_q.plot(
            idx[ooc_q],
            pca_res.q_spe[ooc_q],
            "s",
            color=plotting.COLORS["crimson"],
            ms=4.6,
            label="Out-of-control",
        )
    ax_q.set_xlabel("Sample index (-)")
    ax_q.set_ylabel(r"Squared prediction error $Q$ (-)")
    ax_q.legend(loc="upper left")
    return fig, (ax_t2, ax_q)


def plot_contributions(names, contrib, ax=None, ylabel: str = "Contribution (-)"):
    """Bar chart of variable contributions to T^2 or Q (SPE), highlighting the dominant sensor."""
    if ax is None:
        _, ax = plotting.figure(1, 1)
    vals = np.asarray(contrib, dtype=float)
    pos = np.arange(vals.size)
    top = int(np.argmax(np.abs(vals)))
    cols = [plotting.COLORS["crimson"] if i == top else plotting.COLORS["cobalt"] for i in range(vals.size)]
    ax.bar(pos, vals, color=cols, width=0.62, alpha=0.88)
    ax.set_xticks(pos)
    ax.set_xticklabels(list(names), rotation=28, ha="right")
    ax.set_ylabel(ylabel)
    return ax


def plot_mcf(mcf_res, ax=None, xlabel: str = "Cumulative operating time", ylabel: str = "Mean cumulative failures"):
    """Step plot of Nelson's nonparametric Mean Cumulative Function with pointwise confidence band."""
    if ax is None:
        _, ax = plotting.figure(1, 1)
    t = np.r_[0.0, mcf_res.times]
    m = np.r_[0.0, mcf_res.mcf]
    lo = np.r_[0.0, mcf_res.ci_low]
    hi = np.r_[0.0, mcf_res.ci_high]
    ax.fill_between(t, lo, hi, step="post", color=plotting.COLORS["ice"], alpha=0.85, label="95 % CI")
    ax.step(t, m, where="post", color=plotting.COLORS["cobalt"], lw=1.7, label="Empirical MCF")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left")
    return ax


def plot_sprt(sprt_res, ax=None, xlabel: str = "Sequential specimen number"):
    """Plot Wald's Sequential Probability Ratio Test log-likelihood trajectory and stopping walls."""
    if ax is None:
        _, ax = plotting.figure(1, 1)
    n_idx = np.arange(1, sprt_res.llr_path.size + 1)
    ax.axhspan(
        sprt_res.lower_bound,
        sprt_res.upper_bound,
        color=plotting.COLORS["ice"],
        alpha=0.45,
        lw=0,
        label="Continue sampling zone",
    )
    ax.axhline(sprt_res.upper_bound, color=plotting.COLORS["crimson"], ls="--", lw=1.3, label=r"Reject $H_0$ ($A$)")
    ax.axhline(sprt_res.lower_bound, color=plotting.COLORS["cobalt"], ls="--", lw=1.3, label=r"Accept $H_0$ ($B$)")
    ax.plot(n_idx, sprt_res.llr_path, "o-", color=plotting.COLORS["ink"], ms=3.8, lw=1.4, label="Cumulative LLR")
    if sprt_res.stop_index is not None:
        si = sprt_res.stop_index
        col = plotting.COLORS["crimson"] if sprt_res.decision == "accept_h1" else plotting.COLORS["cobalt"]
        ax.plot(si + 1, sprt_res.llr_path[si], "D", color=col, ms=6.8, zorder=5, label=f"Stop (n = {si + 1})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Log-likelihood ratio (-)")
    ax.legend(loc="best")
    return ax


def plot_hierarchical_shrinkage(pool_res, ax=None, xlabel: str = "Estimated lot mean"):
    """Forest/shrinkage comparison contrasting unpooled lot means against partially pooled estimates."""
    if ax is None:
        _, ax = plotting.figure(1, 1)
    k = pool_res.group_ids.size
    y_pos = np.arange(k)
    ax.axvline(pool_res.grand_mean, color=plotting.COLORS["ink"], ls="--", lw=1.1, label="Grand mean")
    ax.errorbar(
        pool_res.raw_means,
        y_pos + 0.14,
        xerr=1.96 * pool_res.raw_ses,
        fmt="o",
        color=plotting.COLORS["coral"],
        ms=4.4,
        capsize=2.5,
        lw=1.1,
        label="Unpooled lot mean",
    )
    ax.errorbar(
        pool_res.shrunk_means,
        y_pos - 0.14,
        xerr=1.96 * pool_res.shrunk_ses,
        fmt="s",
        color=plotting.COLORS["cobalt"],
        ms=4.4,
        capsize=2.5,
        lw=1.3,
        label="Partially pooled",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [
            f"Lot {int(g)} (n={int(n)})" if isinstance(g, (int, np.integer)) else f"{g} (n={int(n)})"
            for g, n in zip(pool_res.group_ids, pool_res.group_n)
        ]
    )
    ax.set_xlabel(xlabel)
    ax.legend(loc="best")
    return ax
