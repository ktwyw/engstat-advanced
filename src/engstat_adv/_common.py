"""Shared helpers: strict numeric input validation, paired NaN masking, PSD checks, and tables."""

from __future__ import annotations

import numbers

import numpy as np

BOLTZMANN_EV_PER_K = 8.617333262145e-5  # exact 2019 SI eV / K
GAS_CONST_J_MOL_K = 8.31446261815324    # exact 2019 SI J / (mol * K)


def _reject_bool_complex(raw: np.ndarray, name: str) -> None:
    if np.issubdtype(raw.dtype, np.bool_):
        raise TypeError(f"{name} must be numeric, not boolean.")
    if np.iscomplexobj(raw):
        raise TypeError(f"{name} must be real-valued, not complex.")
    if raw.dtype == object and any(isinstance(v, (bool, np.bool_, complex)) for v in raw.ravel()):
        raise TypeError(f"{name} must contain real numeric values, not boolean or complex elements.")


def as_real_float(val, name: str = "value") -> float:
    """Validate and return a finite real scalar float (rejecting booleans, complex values, NaN, and inf)."""
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not boolean.")
    if isinstance(val, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real number, not complex.")
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number.") from exc
    if not np.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return 0.0 if f == 0.0 else f


def as_positive_float(val, name: str = "value") -> float:
    f = as_real_float(val, name)
    if f <= 0.0:
        raise ValueError(f"{name} must be > 0, got {f}.")
    return f


def as_int_param(val, name: str = "n", min_val: int | None = None) -> int:
    """Validate an integer parameter (rejecting booleans and non-integral floats)."""
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not boolean.")
    if isinstance(val, numbers.Integral):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        if not np.isfinite(val) or float(val) != int(val):
            raise TypeError(f"{name} must be an exact integer, got {val!r}.")
        iv = int(val)
    else:
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}.")
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {iv}.")
    return iv


def as_1d(x, name: str = "x", min_n: int = 1, *, allow_nan: bool = False) -> np.ndarray:
    """Convert to a 1D float64 array, rejecting bool/complex/inf and validating length."""
    raw = np.asarray(x)
    _reject_bool_complex(raw, name)
    arr = np.asarray(raw, dtype=float).ravel()
    if np.isinf(arr).any():
        raise ValueError(f"{name} must not contain infinite values.")
    if allow_nan:
        arr = arr[~np.isnan(arr)]
    elif np.isnan(arr).any():
        raise ValueError(f"{name} must not contain NaN values.")
    if arr.size < min_n:
        raise ValueError(f"{name} needs at least {min_n} values, got {arr.size}.")
    return arr


def as_2d(X, name: str = "X", *, min_rows: int = 1, min_cols: int = 1) -> np.ndarray:
    """Convert to a finite 2D float64 array, rejecting booleans, complex values, NaN, and inf."""
    raw = np.asarray(X)
    _reject_bool_complex(raw, name)
    arr = np.asarray(raw, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got {arr.ndim}D.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite numeric values.")
    if arr.shape[0] < min_rows or arr.shape[1] < min_cols:
        raise ValueError(f"{name} must have shape >= ({min_rows}, {min_cols}), got {arr.shape}.")
    return arr


def as_bool_mask(flag, n: int, name: str = "failed") -> np.ndarray:
    """Convert failure/censoring 0/1 or boolean vector of length n into boolean mask."""
    raw = np.asarray(flag)
    if np.iscomplexobj(raw):
        raise TypeError(f"{name} must not be complex.")
    if np.issubdtype(raw.dtype, np.bool_):
        b = raw.ravel().copy()
    else:
        arr = np.asarray(raw, dtype=float).ravel()
        if not np.isfinite(arr).all() or not np.all((arr == 0.0) | (arr == 1.0)):
            raise ValueError(f"{name} must contain only booleans or 0/1 indicators.")
        b = arr == 1.0
    if b.size != n:
        raise ValueError(f"{name} length ({b.size}) must match data length ({n}).")
    return b


def check_conf(conf: float = 0.95) -> float:
    c = as_real_float(conf, "conf")
    if not 0.0 < c < 1.0:
        raise ValueError("Confidence level must be strictly between 0 and 1 (e.g. 0.95).")
    return c


def check_alpha(alpha: float = 0.05, name: str = "alpha") -> float:
    a = as_real_float(alpha, name)
    if not 0.0 < a < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1 (e.g. 0.05).")
    return a


def check_corr_matrix(corr, dim: int) -> np.ndarray:
    """Validate a symmetric positive-definite correlation matrix with unit diagonal."""
    R = as_2d(corr, "corr", min_rows=dim, min_cols=dim)
    if R.shape != (dim, dim):
        raise ValueError(f"corr must have shape ({dim}, {dim}), got {R.shape}.")
    if not np.allclose(R, R.T, atol=1e-10):
        raise ValueError("corr must be symmetric.")
    if not np.allclose(np.diag(R), 1.0, atol=1e-10):
        raise ValueError("corr must have unit diagonal entries.")
    eigvals = np.linalg.eigvalsh(0.5 * (R + R.T))
    if float(np.min(eigvals)) <= 0.0:
        raise ValueError("corr must be strictly positive-definite.")
    return 0.5 * (R + R.T)


def table(headers, rows, floatfmt: str = ".4g") -> str:
    """Format rows as a plain-text table (right-aligned numbers, eliminating negative zero)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return "nan"
            fv = 0.0 if float(v) == 0.0 else float(v)
            s = format(fv, floatfmt)
            return s[1:] if s.startswith("-0") and float(s) == 0.0 else s
        return str(v)

    cells = [[fmt(v) for v in r] for r in rows]
    widths = [
        max(len(str(h)), *(len(c[i]) for c in cells)) if cells else len(str(h))
        for i, h in enumerate(headers)
    ]
    line = "  ".join(str(h).rjust(w) for h, w in zip(headers, widths))
    out = [line, "-" * len(line)]
    out += ["  ".join(c.rjust(w) for c, w in zip(r, widths)) for r in cells]
    return "\n".join(out)
