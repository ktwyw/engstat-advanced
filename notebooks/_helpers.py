"""Shared notebook builder helpers for engstat-advanced chapters and worked solutions."""

from __future__ import annotations

import time
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_URL = "https://github.com/ktwyw/engstat-advanced"


def colab_badge(rel_posix_path: str) -> str:
    """Return a Markdown Google Colab badge pointing to ``rel_posix_path`` on main."""
    return (
        f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
        f"(https://colab.research.google.com/github/ktwyw/engstat-advanced/blob/main/{rel_posix_path})"
    )


BOOTSTRAP_CODE = '''import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path("..").resolve()
if (ROOT / "src" / "engstat_adv").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
elif importlib.util.find_spec("engstat_adv") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engstat-advanced.git"]
    )'''

STYLE_CODE = '''from engstat_adv import plotting

plotting.use_style(dpi=180)


def heading(text: str) -> None:
    print(f"\\n{text}\\n" + "=" * len(text))'''


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


def setup_cell(extra_imports=()):
    """Return the standalone local/Colab bootstrap + 180-DPI plotting setup code cell."""
    lines = ["import matplotlib.pyplot as plt", "import numpy as np"]
    for imp in extra_imports:
        for ln in imp.splitlines():
            s = ln.strip()
            if s and s not in lines:
                lines.append(s)
    return code(BOOTSTRAP_CODE + "\n\n" + "\n".join(lines) + "\n\n" + STYLE_CODE)


def assign_deterministic_ids(cells: list, prefix: str) -> list:
    for idx, cell in enumerate(cells):
        cell["id"] = f"{prefix}-{idx:02d}"
        cell.get("metadata", {}).pop("execution", None)
    return cells


def clean_executed_notebook(nb) -> None:
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    nb.metadata["language_info"] = {"name": "python"}
    for idx, cell in enumerate(nb.cells):
        cell.get("metadata", {}).pop("execution", None)
        if cell.cell_type == "code":
            for out in cell.get("outputs", []):
                if out.get("output_type") == "error":
                    raise RuntimeError(
                        f"Code cell {idx} stored error output: {out.get('ename')}: {out.get('evalue')}"
                    )
                if out.get("output_type") == "stream" and out.get("name") == "stderr":
                    txt = "".join(out.get("text", "")).strip()
                    if txt:
                        raise RuntimeError(f"Code cell {idx} emitted unexpected stderr: {txt!r}")


def execute_and_write(cells: list, out_path: Path, id_prefix: str, *, run: bool = True) -> None:
    import nbclient

    assign_deterministic_ids(cells, id_prefix)
    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
    )
    if run:
        for attempt in range(3):
            nb_try = nbformat.from_dict(nb)
            try:
                nbclient.NotebookClient(
                    nb_try,
                    timeout=900,
                    kernel_name="python3",
                    resources={"metadata": {"path": str(out_path.parent)}},
                ).execute()
                nb = nb_try
                break
            except RuntimeError as exc:
                if "Kernel died before replying" in str(exc) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
    clean_executed_notebook(nb)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        nbformat.write(nb, fh)
    print(f"wrote {out_path.name}")


def verify_notebook_sync(cells: list, out_path: Path, id_prefix: str) -> None:
    if not out_path.exists():
        raise AssertionError(f"Missing generated notebook: {out_path}")
    assign_deterministic_ids(cells, id_prefix)
    stored = nbformat.read(out_path, as_version=4)
    if len(stored.cells) != len(cells):
        raise AssertionError(
            f"{out_path.name}: stored cell count {len(stored.cells)} != generator {len(cells)}"
        )
    for idx, (sc, gc) in enumerate(zip(stored.cells, cells)):
        if sc.cell_type != gc.cell_type:
            raise AssertionError(f"{out_path.name}[{idx}]: cell_type {sc.cell_type} != {gc.cell_type}")
        if sc.get("id") != gc.get("id"):
            raise AssertionError(f"{out_path.name}[{idx}]: id {sc.get('id')!r} != {gc.get('id')!r}")
        if sc.source.strip() != gc.source.strip():
            raise AssertionError(
                f"{out_path.name}[{idx}] source out of sync with generator.\n"
                f"--- stored ---\n{sc.source[:240]}\n--- generator ---\n{gc.source[:240]}"
            )
        if sc.cell_type == "code" and sc.get("execution_count") is None:
            raise AssertionError(f"{out_path.name}[{idx}]: unexecuted code cell (execution_count is None)")
