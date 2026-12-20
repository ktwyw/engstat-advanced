"""Bundled archival benchmarks and tagged synthetic engineering teaching datasets.

Every dataset carries explicit provenance metadata accessible via :func:`info` and :func:`list_datasets`.
Requires only Python's standard ``csv`` module and NumPy (zero pandas runtime dependency).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"

__all__ = [
    "DATA_DIR",
    "DatasetInfo",
    "info",
    "list_datasets",
    "load",
    "path",
]


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    filename: str
    provenance: str  # "archival" or "synthetic"
    n_rows: int
    domain: str
    citation: str
    description: str


_CATALOG: dict[str, DatasetInfo] = {
    "nist_misra1a": DatasetInfo(
        name="nist_misra1a",
        filename="nist_misra1a.csv",
        provenance="archival",
        n_rows=14,
        domain="Materials adsorption isotherm (NIST StRD)",
        citation="Misra (1978); NIST Statistical Reference Datasets (StRD) archive.",
        description=(
            "Monomolecular water-vapor adsorption volume vs. pressure on solid material "
            "(certified nonlinear benchmark)."
        ),
    ),
    "nist_boxbod": DatasetInfo(
        name="nist_boxbod",
        filename="nist_boxbod.csv",
        provenance="archival",
        n_rows=6,
        domain="Biochemical reaction kinetics (NIST StRD)",
        citation="Box, Hunter & Hunter (1978); NIST Statistical Reference Datasets (StRD) archive.",
        description="Biochemical oxygen demand (mg/L) vs. incubation days (certified nonlinear benchmark).",
    ),
    "nelson_insulation": DatasetInfo(
        name="nelson_insulation",
        filename="nelson_insulation.csv",
        provenance="archival",
        n_rows=40,
        domain="Materials / electrical thermal endurance ALT",
        citation="Nelson & Hahn (1972), Technometrics 14(2), 247-269; Nelson (1990) Table 2.1.",
        description="Class-B motorette insulation failure and right-censoring hours at 150, 170, 190, and 220 degC.",
    ),
    "uss_halfbeak": DatasetInfo(
        name="uss_halfbeak",
        filename="uss_halfbeak.csv",
        provenance="archival",
        n_rows=71,
        domain="Repairable mechanical propulsion system",
        citation="Ascher & Feingold (1984), Repairable Systems Reliability, Marcel Dekker, Table 3-3.",
        description=(
            "71 cumulative operating-hour unscheduled failure events (up to 25,518 h) on a submarine diesel engine."
        ),
    ),
    "cstr_autocorr": DatasetInfo(
        name="cstr_autocorr",
        filename="cstr_autocorr.csv",
        provenance="synthetic",
        n_rows=240,
        domain="Chemical reaction engineering (CSTR)",
        citation="[SYNTHETIC TEACHING DATASET] Generated deterministically by tools/make_course_data.py (seed=101).",
        description=(
            "[SYNTHETIC TEACHING DATASET] Autocorrelated CSTR conversion (%) and jacket temperature (degC) "
            "with phi=0.72 and shift at sample 161."
        ),
    ),
    "extruder_mspc": DatasetInfo(
        name="extruder_mspc",
        filename="extruder_mspc.csv",
        provenance="synthetic",
        n_rows=220,
        domain="Polymer processing & inline rheometry",
        citation="[SYNTHETIC TEACHING DATASET] Generated deterministically by tools/make_course_data.py (seed=202).",
        description=(
            "[SYNTHETIC TEACHING DATASET] 8-sensor polymer melt extruder telemetry across normal operation, "
            "screen-pack clogging, and Zone-3 TC drift (+3.6 degC)."
        ),
    ),
    "carreau_flow_profiles": DatasetInfo(
        name="carreau_flow_profiles",
        filename="carreau_flow_profiles.csv",
        provenance="synthetic",
        n_rows=336,
        domain="Rotational rheometry (Carreau-Yasuda flow curves)",
        citation="[SYNTHETIC TEACHING DATASET] Generated deterministically by tools/make_course_data.py (seed=303).",
        description=(
            "[SYNTHETIC TEACHING DATASET] Steady-shear viscosity curves across 12 shear rates "
            "for 28 polymer batches (22 in-control, 6 shifted)."
        ),
    ),
    "battery_degradation": DatasetInfo(
        name="battery_degradation",
        filename="battery_degradation.csv",
        provenance="synthetic",
        n_rows=176,
        domain="Electrochemical energy materials (Li-ion fade)",
        citation="[SYNTHETIC TEACHING DATASET] Generated deterministically by tools/make_course_data.py (seed=404).",
        description=(
            "[SYNTHETIC TEACHING DATASET] Monotone Gamma capacity-fade trajectories "
            "(% loss over 0-500 cycles) for 16 NMC pouch cells."
        ),
    ),
    "astana_steppe_extremes": DatasetInfo(
        name="astana_steppe_extremes",
        filename="astana_steppe_extremes.csv",
        provenance="synthetic",
        n_rows=60,
        domain="Process cooling & continental climate extremes",
        citation="[SYNTHETIC TEACHING DATASET] Generated deterministically by tools/make_course_data.py (seed=505).",
        description=(
            "[SYNTHETIC TEACHING DATASET] 60 annual extreme summer maximum and winter minimum "
            "temperatures (degC) for steppe facility design."
        ),
    ),
    "duplex_pitting_coupons": DatasetInfo(
        name="duplex_pitting_coupons",
        filename="duplex_pitting_coupons.csv",
        provenance="synthetic",
        n_rows=343,
        domain="Materials corrosion & pipeline integrity",
        citation="[SYNTHETIC TEACHING DATASET] Generated deterministically by tools/make_course_data.py (seed=606).",
        description=(
            "[SYNTHETIC TEACHING DATASET] Ultrasonic corrosion pit depths (um >= 70 um) "
            "across 24 duplex stainless-steel sour-brine coupons."
        ),
    ),
    "polymer_heats_hierarchical": DatasetInfo(
        name="polymer_heats_hierarchical",
        filename="polymer_heats_hierarchical.csv",
        provenance="synthetic",
        n_rows=70,
        domain="Polymer synthesis lot-to-lot rheology",
        citation="[SYNTHETIC TEACHING DATASET] Generated deterministically by tools/make_course_data.py (seed=707).",
        description=(
            "[SYNTHETIC TEACHING DATASET] Zero-shear melt viscosity across 12 specialty polyamide "
            "synthesis lots of varying sizes n_j in [3, 10]."
        ),
    ),
}


def list_datasets() -> list[str]:
    """Return sorted names of all bundled datasets."""
    return sorted(_CATALOG.keys())


def path(name: str) -> Path:
    """Return absolute :class:`~pathlib.Path` to a bundled dataset CSV."""
    key = name[:-4] if name.endswith(".csv") else name
    if key not in _CATALOG:
        raise KeyError(f"Unknown dataset {name!r}. Available: {list_datasets()}")
    return DATA_DIR / _CATALOG[key].filename


def info(name: str) -> DatasetInfo:
    """Return provenance and citation metadata for ``name``."""
    key = name[:-4] if name.endswith(".csv") else name
    if key not in _CATALOG:
        raise KeyError(f"Unknown dataset {name!r}. Available: {list_datasets()}")
    meta = _CATALOG[key]
    if meta.n_rows == 0:
        raw = load(key)
        first_col = next(iter(raw.values()))
        return DatasetInfo(
            name=meta.name,
            filename=meta.filename,
            provenance=meta.provenance,
            n_rows=int(len(first_col)),
            domain=meta.domain,
            citation=meta.citation,
            description=meta.description,
        )
    return meta


def load(name: str) -> dict[str, np.ndarray]:
    """Load a bundled CSV into a dictionary mapping column names to NumPy arrays (no pandas required)."""
    csv_path = path(name)
    with csv_path.open("r", encoding="utf-8") as fh:
        data_lines = [ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(data_lines)
    assert reader.fieldnames is not None
    cols_raw: dict[str, list[str]] = {fn: [] for fn in reader.fieldnames}
    for row in reader:
        for fn in reader.fieldnames:
            cols_raw[fn].append(row[fn].strip())

    out: dict[str, np.ndarray] = {}
    for fn, vals in cols_raw.items():
        # Try int -> float -> string
        try:
            ints = [int(v) for v in vals]
            if all(str(iv) == v for iv, v in zip(ints, vals)):
                out[fn] = np.asarray(ints, dtype=int)
                continue
        except ValueError:
            pass
        try:
            floats = [float(v) for v in vals]
            out[fn] = np.asarray(floats, dtype=float)
        except ValueError:
            out[fn] = np.asarray(vals, dtype=str)
    return out
