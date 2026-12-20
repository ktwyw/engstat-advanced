# Contributing

Contributions are welcome — bug reports, new reference validation checks, notebooks, exercises, and statistical methods.

```bash
git clone https://github.com/ktwyw/engstat-advanced
cd engstat-advanced
pip install -e ".[dev]"
ruff check .                # lint and import hygiene
pytest -W error             # unit tests + doctests
python docs/validate.py     # stratified reference accuracy checks
```

## Guidelines

- **Every new statistical method requires a stratified validation check** in `docs/validate.py` against an authoritative reference (certified NIST datasets, a published archival table or worked example, an independent `scipy` or `statsmodels` implementation, or an exact analytical theorem) — not only a unit test.
- Keep the runtime statistical core strictly limited to NumPy and SciPy (`matplotlib` is lazy-loaded only through `engstat_adv.plotting` and `engstat_adv.viz`; `pandas` and `statsmodels` belong exclusively to validation and optional developer extras).
- Return plain Python floats, NumPy arrays, and small dataclasses with a readable `summary()` and `__str__()`.
- State the mathematical formulation, sign convention, and primary literature reference in docstrings.
- Maintain a calm academic tone (zero prose exclamation marks, zero promotional adjectives) and GitHub-safe Markdown math (`$...$` and `$$...$$`).
- Run `ruff check .` and `pytest -W error` before opening a pull request.
