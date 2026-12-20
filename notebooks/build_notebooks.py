"""Generate, execute, or verify sync for all 16 engstat-advanced chapter notebooks."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _chapters_01_08 import CHAPTERS_01_08  # noqa: E402
from _chapters_09_16 import CHAPTERS_09_16  # noqa: E402
from _exercises import EXERCISES  # noqa: E402
from _helpers import execute_and_write, verify_notebook_sync  # noqa: E402

NOTEBOOKS: dict[str, list] = dict(sorted({**CHAPTERS_01_08, **CHAPTERS_09_16}.items()))


def build_chapter_cells(name: str) -> list:
    if name not in NOTEBOOKS:
        raise KeyError(f"Unknown chapter {name!r}.")
    if name not in EXERCISES or len(EXERCISES[name]) != 3:
        raise ValueError(f"Chapter {name!r} must have 3 canonical exercises in _exercises.py.")
    return [c.copy() for c in NOTEBOOKS[name]]


def write_all(*, run: bool = True, check: bool = False, only=()) -> None:
    prefixes = tuple(only)
    for name in NOTEBOOKS:
        if prefixes and not name.startswith(prefixes):
            continue
        cells = build_chapter_cells(name)
        out_path = HERE / f"{name}.ipynb"
        id_prefix = f"ch{name[:2]}"
        if check:
            verify_notebook_sync(cells, out_path, id_prefix)
        else:
            execute_and_write(cells, out_path, id_prefix, run=run)
    if check:
        print(f"OK: verified {len(NOTEBOOKS) if not prefixes else len(prefixes)} chapter notebook(s) in sync.")


if __name__ == "__main__":
    args = sys.argv[1:]
    write_all(
        run="--no-run" not in args,
        check="--check" in args,
        only=[a for a in args if not a.startswith("--")],
    )
