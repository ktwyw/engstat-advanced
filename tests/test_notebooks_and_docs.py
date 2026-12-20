"""Comprehensive hygiene, sync, GFM math, MyST TOC, visual asset, and metadata tests for engstat-advanced."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _chapter_notebooks() -> list[Path]:
    return sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))


def _solution_notebooks() -> list[Path]:
    return sorted((ROOT / "solutions").glob("[0-9][0-9]_solutions.ipynb"))


def _all_notebooks() -> list[Path]:
    return _chapter_notebooks() + _solution_notebooks()


def test_notebook_counts_generator_sync_and_clean_metadata():
    chapters = _chapter_notebooks()
    solutions = _solution_notebooks()
    assert len(chapters) == 16
    assert len(solutions) == 16

    res_ch = subprocess.run(
        [sys.executable, str(ROOT / "notebooks" / "build_notebooks.py"), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert res_ch.returncode == 0, f"Chapter sync failed:\n{res_ch.stdout}\n{res_ch.stderr}"

    res_sol = subprocess.run(
        [sys.executable, str(ROOT / "solutions" / "build_solutions.py"), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert res_sol.returncode == 0, f"Solution sync failed:\n{res_sol.stdout}\n{res_sol.stderr}"

    for path in _all_notebooks():
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert "version" not in raw.get("metadata", {}).get("language_info", {}), (
            f"{path.name}: language_info.version must be stripped"
        )
        ids = [c.get("id") for c in raw["cells"]]
        assert all(ids), f"{path.name}: missing cell id"
        assert len(ids) == len(set(ids)), f"{path.name}: duplicate cell ids"
        for idx, cell in enumerate(raw["cells"]):
            assert "execution" not in cell.get("metadata", {}), (
                f"{path.name}[{idx}]: execution timestamps must be stripped"
            )
            if cell["cell_type"] == "code":
                assert cell.get("execution_count") is not None, (
                    f"{path.name}[{idx}]: unexecuted code cell"
                )
                for out in cell.get("outputs", []):
                    assert out.get("output_type") != "error", (
                        f"{path.name}[{idx}]: stored error output"
                    )
                    if out.get("output_type") == "stream":
                        assert out.get("name") != "stderr", (
                            f"{path.name}[{idx}]: stored stderr stream"
                        )


def test_pedagogical_structure_colab_badges_figures_and_assertions():
    for path in _chapter_notebooks():
        nb = nbformat.read(path, as_version=4)
        first_md = nb.cells[0].source
        rel = path.relative_to(ROOT).as_posix()
        assert f"colab.research.google.com/github/ktwyw/engstat-advanced/blob/main/{rel}" in first_md
        setup_src = nb.cells[1].source
        assert 'importlib.util.find_spec("engstat_adv")' in setup_src
        assert "git+https://github.com/ktwyw/engstat-advanced.git" in setup_src

        md_all = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
        md_lower = md_all.lower()
        required_sections = (
            "learning objectives",
            "physical principles",
            "inside the algorithm",
            "exercises",
            "references",
        )
        for section in required_sections:
            assert section in md_lower, f"{path.name}: missing section {section!r}"
        assert "<details>" in md_all, f"{path.name}: missing <details> self-check Q&A cards"
        assert "watch-out" in md_lower, f"{path.name}: missing Watch-Outs callout"
        assert "how to read figure" in md_lower, f"{path.name}: missing How to Read Figure guide"

        code_all = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        assert "assert True" not in code_all, f"{path.name}: vacuous assert True"
        assert_lines = [ln for ln in code_all.splitlines() if ln.lstrip().startswith("assert ")]
        assert len(assert_lines) >= 4, f"{path.name}: expected >= 4 assertions, got {len(assert_lines)}"

        png_count = sum(
            1
            for c in nb.cells
            if c.cell_type == "code"
            for out in c.get("outputs", [])
            if "image/png" in out.get("data", {})
        )
        assert png_count >= 2, f"{path.name}: expected >= 2 rendered inline PNGs, got {png_count}"

    for path in _solution_notebooks():
        nb = nbformat.read(path, as_version=4)
        first_md = nb.cells[0].source
        rel = path.relative_to(ROOT).as_posix()
        assert f"colab.research.google.com/github/ktwyw/engstat-advanced/blob/main/{rel}" in first_md
        setup_src = nb.cells[1].source
        assert 'importlib.util.find_spec("engstat_adv")' in setup_src

        code_all = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        assert "assert True" not in code_all, f"{path.name}: vacuous assert True"
        assert_lines = [ln for ln in code_all.splitlines() if ln.lstrip().startswith("assert ")]
        assert len(assert_lines) >= 3, f"{path.name}: expected >= 3 assertions, got {len(assert_lines)}"

        png_count = sum(
            1
            for c in nb.cells
            if c.cell_type == "code"
            for out in c.get("outputs", [])
            if "image/png" in out.get("data", {})
        )
        assert png_count >= 1, f"{path.name}: expected >= 1 rendered inline PNG, got {png_count}"


def test_gfm_math_tone_and_display_width_hygiene():
    markdown_it = pytest.importorskip("markdown_it")
    md = markdown_it.MarkdownIt()
    rm_re = re.compile(r"\\rm\b")

    def check_md_block(label: str, text: str) -> None:
        no_img = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
        no_img = re.sub(r"<!--.*?-->", "", no_img, flags=re.S)
        no_img = re.sub(r"\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]", "", no_img)
        no_code = re.sub(r"```.*?```", "", no_img, flags=re.S)
        no_code = re.sub(r"`+[^`\n]+`+", "", no_code)
        bangs = re.findall(r"(?<!\\)!(?!=)", no_code)
        assert not bangs, f"{label}: prose exclamation mark found"

        tokens = md.parse(text)
        for tok in tokens:
            if tok.type == "inline" and tok.children:
                prose = "".join(c.content for c in tok.children if c.type == "text")
                assert r"\operatorname" not in prose, f"{label}: unsupported \\operatorname"
                assert "^*" not in prose, f"{label}: bare ^*"
                assert not rm_re.search(prose), f"{label}: legacy \\rm"
                cleaned = prose.replace(r"\$", "")
                assert cleaned.count("$") % 2 == 0, f"{label}: unmatched '$' in {prose!r}"

        for dm in re.finditer(r"\$\$(.*?)\$\$", no_code, flags=re.S):
            for ln in dm.group(1).splitlines():
                s = ln.strip()
                assert len(s) <= 115, f"{label}: wide display-math line ({len(s)} chars): {s!r}"
                assert s != "=", f"{label}: lone '=' line inside $$...$$ triggers CommonMark Setext heading"
                assert not re.match(r"^[+\-*]\s", s), (
                    f"{label}: display-math line starts with list marker {s[:20]!r}; prefix with '{{}}'"
                )

        no_disp = re.sub(r"\$\$.*?\$\$", "", no_code, flags=re.S)
        assert "($" not in no_disp, f"{label}: avoid '($' breaking GFM math"
        assert "$)" not in no_disp, f"{label}: avoid '$)' breaking GFM math"
        assert "-$" not in no_disp, f"{label}: avoid '-$' breaking GFM math"
        assert "$-" not in no_disp, f"{label}: avoid '$-' breaking GFM math"
        for m in re.finditer(r"(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$", no_disp):
            expr = m.group(0)
            inner = m.group(1)
            start, end = m.span()
            prev_ch = no_disp[start - 1] if start > 0 else " "
            next_ch = no_disp[end] if end < len(no_disp) else " "
            assert not inner[0].isspace() and not inner[-1].isspace(), f"{label}: space inside {expr!r}"
            assert "%" not in inner, f"{label}: '%' inside inline math {expr!r}"
            assert not prev_ch.isalnum(), f"{label}: char {prev_ch!r} attached before {expr!r}"
            assert not next_ch.isalnum(), f"{label}: char {next_ch!r} attached after {expr!r}"
            assert not re.search(r"\\[,;: ]", inner), f"{label}: backslash space inside {expr!r}"
            assert "'_" not in inner and ")_" not in inner, f"{label}: punct-underscore inside {expr!r}"
        for line in no_disp.splitlines():
            if line.lstrip().startswith("|"):
                for m in re.finditer(r"(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$", line):
                    assert "|" not in m.group(0), f"{label}: '|' inside table inline math {m.group(0)!r}"

    doc_files = [
        ROOT / "README.md",
        ROOT / "CHANGELOG.md",
        ROOT / "DATA_LICENSE.md",
        ROOT / "notebooks" / "README.md",
        ROOT / "solutions" / "README.md",
        ROOT / "docs" / "intro.md",
        ROOT / "docs" / "notation.md",
        ROOT / "docs" / "THEORY.md",
        ROOT / "docs" / "references.md",
    ]
    for doc in doc_files:
        check_md_block(doc.relative_to(ROOT).as_posix(), doc.read_text(encoding="utf-8"))

    for path in _all_notebooks():
        nb = nbformat.read(path, as_version=4)
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type == "markdown":
                check_md_block(f"{path.name}[{idx}]", cell.source)


def test_myst_toc_visuals_links_and_author_metadata():
    yaml = pytest.importorskip("yaml")
    import engstat_adv

    ver = "1.1.0"
    assert engstat_adv.__version__ == ver

    myst = yaml.safe_load((ROOT / "myst.yml").read_text(encoding="utf-8"))
    proj = myst["project"]
    author = proj["authors"][0]
    assert author["name"] == "Yanwei Wang"
    assert author["email"] == "wangyanwei@gmail.com"
    assert "School of Engineering, Nazarbayev University" in author["affiliations"][0]
    assert "Digital Sciences" not in author["affiliations"][0]

    def collect_files(entries):
        found = []
        for item in entries:
            if "file" in item:
                found.append(item["file"])
            if "children" in item:
                found.extend(collect_files(item["children"]))
        return found

    toc_files = collect_files(proj["toc"])
    assert len(toc_files) == 37  # intro + 16 chapters + 16 solutions + 4 appendices
    for rel in toc_files:
        assert (ROOT / rel).exists(), f"Missing MyST TOC file: {rel}"

    for img in (
        "checks_overview.png",
        "pca_extruder_faults.png",
        "rheology_profiles.png",
        "arrhenius_alt.png",
        "pitting_gev_gpd.png",
        "mcmc_hierarchical.png",
        "mspc_ellipse.gif",
        "alt_arrhenius.gif",
        "degradation_rul.gif",
        "sprt_walk.gif",
    ):
        p = ROOT / "docs" / "images" / img
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or empty asset: {img}"

    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert str(cff["version"]) == ver
    assert cff["license"] == ["MIT", "CC-BY-4.0"]
    assert "School of Engineering, Nazarbayev University" in cff["authors"][0]["affiliation"]

    assert f"v{ver}" in (ROOT / "DATA_LICENSE.md").read_text(encoding="utf-8")
    assert f'version = "{ver}"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert ver in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")

    # Verify all relative Markdown file links resolve cleanly on disk
    link_re = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")
    md_sources = [
        ROOT / "README.md",
        ROOT / "DATA_LICENSE.md",
        ROOT / "CHANGELOG.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "notebooks" / "README.md",
        ROOT / "solutions" / "README.md",
        ROOT / "showcase" / "README.md",
        ROOT / "docs" / "intro.md",
        ROOT / "docs" / "notation.md",
        ROOT / "docs" / "THEORY.md",
        ROOT / "docs" / "references.md",
    ]
    for md_file in md_sources:
        raw_no_code = re.sub(r"```.*?```", "", md_file.read_text(encoding="utf-8"), flags=re.S)
        raw_no_code = re.sub(r"\$\$.*?\$\$", "", raw_no_code, flags=re.S)
        for m in link_re.finditer(raw_no_code):
            target = m.group(1).strip().split()[0].split("#")[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md_file.parent / target).resolve()
            assert resolved.exists(), f"{md_file.relative_to(ROOT)}: broken relative link {m.group(1)!r}"
