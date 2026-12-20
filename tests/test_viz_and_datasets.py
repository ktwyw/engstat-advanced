"""Tests for bundled datasets, lazy module loading, and Matplotlib plotting/viz helpers."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import engstat_adv as esa


def test_all_eleven_datasets_load_and_report_provenance():
    assert esa.__version__ == "1.1.0"
    assert "mspc" in dir(esa)
    assert "use_style" in dir(esa)
    for mod in (esa.datasets, esa.plotting, esa.viz):
        assert hasattr(mod, "__all__") and len(mod.__all__) >= 4

    names = esa.datasets.list_datasets()
    assert len(names) == 11
    archival = [n for n in names if esa.datasets.info(n).provenance == "archival"]
    synthetic = [n for n in names if esa.datasets.info(n).provenance == "synthetic"]
    assert sorted(archival) == ["nelson_insulation", "nist_boxbod", "nist_misra1a", "uss_halfbeak"]
    assert len(synthetic) == 7
    assert esa.datasets.info("duplex_pitting_coupons").n_rows == 343

    for n in names:
        meta = esa.datasets.info(n)
        d = esa.datasets.load(n)
        first_col = next(iter(d.values()))
        assert len(first_col) == meta.n_rows > 0
        raw_head = esa.datasets.path(n).read_text(encoding="utf-8").splitlines()[0]
        if meta.provenance == "synthetic":
            assert "[SYNTHETIC TEACHING DATASET]" in raw_head
            assert "[SYNTHETIC TEACHING DATASET]" in meta.description

    with pytest.raises(KeyError):
        esa.datasets.load("nonexistent_dataset")


def test_plotting_and_viz_helpers_smoke():
    orig_tight_layout = plt.tight_layout
    esa.use_style(dpi=120)
    assert esa.plotting.STYLE_RCPARAMS["legend.frameon"] is True
    assert esa.plotting.STYLE_RCPARAMS["legend.facecolor"] == "#ffffff"
    assert esa.plotting.STYLE_RCPARAMS["legend.edgecolor"] == "none"
    assert esa.plotting.STYLE_RCPARAMS["legend.framealpha"] == 0.88
    assert matplotlib.rcParams["legend.frameon"] is True
    assert len(esa.palette(4)) == 4
    with pytest.raises(ValueError):
        esa.figure(1, 3)

    ext = esa.datasets.load("extruder_mspc")
    cols = [
        "T_zone1_c",
        "T_zone2_c",
        "T_zone3_c",
        "T_melt_c",
        "screw_rpm",
        "torque_nm",
        "die_pressure_mpa",
        "slit_eta_pas",
    ]
    X = np.column_stack([ext[c] for c in cols])
    pca = esa.mspc.pca_monitor(X[:160], n_components=3)
    res = pca.evaluate(X)
    fig1, (ax_t2, ax_q) = esa.viz.plot_t2_spe(res)
    _, labels_t2 = ax_t2.get_legend_handles_labels()
    _, labels_q = ax_q.get_legend_handles_labels()
    assert "Out-of-control" in labels_t2
    assert "Out-of-control" in labels_q
    plt.close(fig1)

    fig2, ax2 = esa.figure(1, 1)
    esa.viz.plot_contributions(cols, pca.contributions(X[195])["q"], ax=ax2)
    esa.panel_label(ax2, "(a)", "Q contributions")
    plt.close(fig2)

    mcf_res = esa.repairable.mcf([np.array([10.0, 25.0]), np.array([15.0])], [30.0, 20.0])
    fig3, ax3 = esa.figure(1, 1)
    esa.viz.plot_mcf(mcf_res, ax=ax3)
    plt.close(fig3)

    sprt_res = esa.sequential.sprt_normal(np.linspace(40.0, 38.0, 12), mu0=42.0, mu1=39.5, sigma=3.0)
    fig4, ax4 = esa.figure(1, 1)
    esa.viz.plot_sprt(sprt_res, ax=ax4)
    plt.close(fig4)

    lots = esa.datasets.load("polymer_heats_hierarchical")
    pool = esa.hierarchical.partial_pooling(lots["ln_eta0"], lots["lot_id"])
    fig5, ax5 = esa.figure(1, 1)
    esa.viz.plot_hierarchical_shrinkage(pool, ax=ax5)
    assert ax5.get_yticklabels()[0].get_text().startswith("Lot 1 ")
    plt.close(fig5)

    # String group_ids support and preservation of global plt.tight_layout
    pool_str = esa.hierarchical.partial_pooling(
        [1.0, 1.2, 1.1, 2.0, 2.1, 1.9],
        ["Reactor_A", "Reactor_A", "Reactor_A", "Reactor_B", "Reactor_B", "Reactor_B"],
    )
    fig6, ax6 = esa.figure(1, 1)
    esa.viz.plot_hierarchical_shrinkage(pool_str, ax=ax6)
    assert ax6.get_yticklabels()[0].get_text() == "Reactor_A (n=3)"
    plt.close(fig6)
    assert plt.tight_layout is orig_tight_layout
