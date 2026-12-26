"""TC-NF5-02: every published HTML page is generated from the exact Markdown a person approved (NF-5).

In plain words: each specification is written in Markdown (the text people approve) and published as an HTML
page (the version people read). These tests check that every page carries the SHA-256 fingerprint of its
Markdown's exact bytes, and that the page is byte for byte what the generator makes from that Markdown. A page
edited by hand, or left behind when its Markdown changed, fails.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from wmj.harness import docs

ROOT = Path(__file__).resolve().parents[2]


def test_the_set_of_generated_pages_is_every_markdown_with_an_html_twin():
    pairs = docs.doc_pairs(ROOT)
    assert [str(md.relative_to(ROOT)) for md, _ in pairs] == [
        "requirements/requirements.md", "specs/architecture-overview.md", "specs/cross-cutting.md",
        "specs/implementation-guide.md", "specs/judge.md", "specs/models.md", "specs/reporting.md",
        "specs/worlds.md",
    ]


@pytest.mark.parametrize("md", [md for md, _ in docs.doc_pairs(ROOT)], ids=lambda p: p.name)
def test_tc_nf5_02_each_page_carries_the_fingerprint_of_its_markdown(md):
    html = md.with_suffix(".html").read_text(encoding="utf-8")
    digest = hashlib.sha256(md.read_bytes()).hexdigest()
    second_line = html.split("\n")[1]
    assert second_line == f"<!-- generated-from: {md.relative_to(ROOT).as_posix()} sha256:{digest} -->"


@pytest.mark.parametrize("md", [md for md, _ in docs.doc_pairs(ROOT)], ids=lambda p: p.name)
def test_each_page_is_exactly_what_the_generator_makes(md):
    assert md.with_suffix(".html").read_text(encoding="utf-8") == docs.render_page(md, ROOT)


def test_the_check_command_passes_on_the_repository():
    result = subprocess.run([sys.executable, "-m", "wmj.harness.docs", "--check"], cwd=ROOT, capture_output=True,
                            text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_the_check_names_a_page_whose_markdown_changed(tmp_path):
    for md, html in docs.doc_pairs(ROOT):
        target = tmp_path / md.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(md.read_bytes())
        target.with_suffix(".html").write_bytes(html.read_bytes())
    changed = tmp_path / "specs" / "judge.md"
    changed.write_bytes(changed.read_bytes() + b"\nOne more line.\n")
    assert docs.stale_pages(tmp_path) == ["specs/judge.html"]


def test_the_pre_commit_hook_refuses_a_markdown_change_without_its_page(tmp_path):
    from tests.unit.harness.test_confidentiality import (
        TERM,
        _commit_with_env,
        _repo,
        _with_hooks,
    )

    repo = _repo(tmp_path, {"specs/note.md": "# Note\n\nfirst\n"})
    (repo / "specs" / "note.html").write_text(docs.render_page(repo / "specs" / "note.md", repo), encoding="utf-8")
    _commit_with_env(repo, "page", TERM)  # no hooks yet
    _with_hooks(repo)
    (repo / "specs" / "note.md").write_text("# Note\n\nfirst\nsecond\n")
    result = _commit_with_env(repo, "change the text only", TERM)
    assert result.returncode != 0 and "specs/note.html" in result.stderr
    (repo / "specs" / "note.html").write_text(docs.render_page(repo / "specs" / "note.md", repo), encoding="utf-8")
    assert _commit_with_env(repo, "text and page together", TERM).returncode == 0
