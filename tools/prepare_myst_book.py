"""Transform HTML <details><summary>...</summary>...</details> cards in executed .ipynb files into
native MyST `:::{dropdown}` directives prior to `jupyter-book build --html`.
"""

from __future__ import annotations

import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]

DETAILS_RE = re.compile(
    r"<details>\s*<summary>\s*(?:<strong>)?(.*?)(?:</strong>)?\s*</summary>\s*(.*?)\s*</details>",
    flags=re.DOTALL,
)


def _convert_markdown(src: str) -> tuple[str, int]:
    count = 0

    def repl(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        title = " ".join(match.group(1).strip().splitlines()).strip()
        body = match.group(2).strip()
        return f":::{{dropdown}} **{title}**\n{body}\n:::"

    return DETAILS_RE.sub(repl, src), count


def main() -> None:
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb")) + sorted((ROOT / "solutions").glob("*.ipynb"))
    total_cards = 0
    touched_files = 0
    for path in notebooks:
        nb = nbformat.read(path, as_version=4)
        file_cards = 0
        for cell in nb.cells:
            if cell.cell_type == "markdown":
                new_src, c = _convert_markdown(cell.source)
                if c:
                    cell.source = new_src
                    file_cards += c
        if file_cards:
            nbformat.write(nb, path)
            touched_files += 1
            total_cards += file_cards
    print(f"Converted {total_cards} <details> cards into MyST dropdowns across {touched_files} notebooks.")


if __name__ == "__main__":
    main()
