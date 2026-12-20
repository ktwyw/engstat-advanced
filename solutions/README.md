# Worked Solutions (`solutions/`)

Sixteen executed 180-DPI worked-solution notebooks covering all **48 graded exercises** (`3` per chapter: `[Verify]`, `[Diagnose]`, and `[Extend — Implement It Yourself]`). Exercise prompts are imported directly from [`../notebooks/_exercises.py`](../notebooks/_exercises.py) so chapter exercises and worked solutions stay synchronized 1-to-1.

Every worked exercise outlines its **Step-by-Step Plan** in plain English before the calculation, verifies results programmatically via non-vacuous `assert` statements, includes 180-DPI diagnostic plots, and closes with a practical **Engineering Takeaway**.

## Rebuilding and Checking Synchronization

```bash
python solutions/build_solutions.py            # rebuild and execute all 16 solution notebooks
python solutions/build_solutions.py 04 14      # rebuild selected solution notebooks
python solutions/build_solutions.py --check    # verify stored .ipynb files match generator sources
```
