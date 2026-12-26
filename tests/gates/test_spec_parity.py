"""TC-NF5-02: every published HTML page is generated from the exact Markdown a person approved (NF-5).

In plain words: each specification is written in Markdown (the text people approve) and published as an HTML
page (the version people read). These tests check that every page carries the SHA-256 fingerprint of its
Markdown's exact bytes, and that the page is byte for byte what the generator makes from that Markdown. A page
edited by hand, or left behind when its Markdown changed, fails.
"""

from __future__ import annotations

import hashlib
import os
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


def _docs_repo(tmp_path):
    from tests.unit.harness.test_confidentiality import _git, _repo

    repo = _repo(tmp_path, {"specs/note.md": "# Note\n\nfirst\n"})
    (repo / "specs" / "note.html").write_text(docs.render_page(repo / "specs" / "note.md", repo), encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "page")
    return repo, _git


def test_the_staged_check_catches_markdown_staged_without_its_page(tmp_path):
    repo, git = _docs_repo(tmp_path)
    (repo / "specs" / "note.md").write_text("# Note\n\nchanged\n")
    (repo / "specs" / "note.html").write_text(docs.render_page(repo / "specs" / "note.md", repo), encoding="utf-8")
    git(repo, "add", "specs/note.md")  # the page was rebuilt but not staged
    assert docs.stale_pages(repo) == []  # the working tree is consistent
    assert docs.stale_pages(repo, staged=True) == ["specs/note.html"]  # what is being committed is not


def test_an_unstaged_markdown_edit_does_not_block_an_unrelated_commit(tmp_path):
    repo, _git = _docs_repo(tmp_path)
    (repo / "specs" / "note.md").write_text("# Note\n\nstill being edited\n")  # not staged
    assert docs.stale_pages(repo, staged=True) == []


def test_a_missing_page_is_refused(tmp_path):
    repo, git = _docs_repo(tmp_path)
    git(repo, "rm", "-q", "specs/note.html")
    assert docs.stale_pages(repo) == ["specs/note.html (missing)"]
    assert docs.stale_pages(repo, staged=True) == ["specs/note.html (missing from the commit)"]


def test_no_markdown_at_all_is_refused_not_passed_in_a_repository_holding_the_generator(tmp_path):
    from tests.unit.harness.test_confidentiality import _repo

    repo = _repo(tmp_path, {"src/wmj/harness/docs.py": "# the generator\n"})
    with pytest.raises(docs.DocsError, match="nothing was checked"):
        docs.stale_pages(repo)
    assert docs.stale_pages(_repo(tmp_path / "other")) == []  # a repository with no documents has none to check


def test_a_page_with_different_line_endings_is_not_the_same_page(tmp_path):
    repo, _git = _docs_repo(tmp_path)
    page = repo / "specs" / "note.html"
    page.write_bytes(page.read_bytes().replace(b"\n", b"\r\n"))
    assert docs.stale_pages(repo) == ["specs/note.html"]


@pytest.mark.parametrize("hook", ["pre-commit", "pre-merge-commit"])
def test_both_commit_hooks_run_the_staged_page_check(hook):
    assert "-m wmj.harness.docs --check --staged" in (ROOT / ".githooks" / hook).read_text(encoding="utf-8")


def test_an_untracked_draft_does_not_block_an_unrelated_commit(tmp_path):
    repo, _git = _docs_repo(tmp_path)
    (repo / "specs" / "draft.md").write_text("# Draft, never added\n")  # no page, not tracked
    assert docs.stale_pages(repo, staged=True) == []
    assert docs.stale_pages(repo) == ["specs/draft.html (missing)"]  # the working-tree check does see it


def test_an_unstaged_generator_change_stops_the_staged_check(tmp_path):
    from tests.unit.harness.test_confidentiality import _git, _repo

    repo = _repo(tmp_path, {"specs/note.md": "# Note\n", "src/wmj/harness/docs.py": "# generator\n",
                            "src/wmj/harness/docs_style.css": "body {}\n"})
    (repo / "specs" / "note.html").write_text(docs.render_page(repo / "specs" / "note.md", repo), encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "x")
    (repo / "src" / "wmj" / "harness" / "docs_style.css").write_text("body { color: red }\n")  # not staged
    with pytest.raises(docs.DocsError, match="unstaged changes"):
        docs.stale_pages(repo, staged=True)


def test_a_page_with_no_markdown_behind_it_is_refused(tmp_path):
    repo, git = _docs_repo(tmp_path)
    (repo / "specs" / "extra.html").write_text("<p>hand made</p>\n")
    git(repo, "add", "specs/extra.html")
    assert docs.stale_pages(repo)[0].startswith("specs/extra.html (no Markdown behind it")
    assert docs.stale_pages(repo, staged=True)[0].startswith("specs/extra.html (no Markdown behind it")


def test_removing_a_specification_but_keeping_its_page_is_refused(tmp_path):
    repo, git = _docs_repo(tmp_path)
    (repo / "specs" / "other.md").write_text("# Other\n")
    (repo / "specs" / "other.html").write_text(docs.render_page(repo / "specs" / "other.md", repo), encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "rm", "-q", "specs/note.md")
    assert docs.stale_pages(repo, staged=True) == ["specs/note.html (no Markdown behind it: remove it, or restore its .md)"]


def test_the_essay_is_the_one_hand_made_page_allowed(tmp_path):
    repo, git = _docs_repo(tmp_path)
    (repo / "requirements").mkdir()
    (repo / "requirements" / "wordsareamenu.html").write_text("<p>the essay</p>\n")
    git(repo, "add", "-A")
    assert docs.stale_pages(repo) == [] and docs.stale_pages(repo, staged=True) == []


# ---- review of P6-C02b, pass 4 ----------------------------------------------------------------------------------


def test_a_file_name_that_is_not_utf8_is_refused_in_words_by_the_staged_check(tmp_path):
    repo, git = _docs_repo(tmp_path)
    (repo / "specs" / os.fsdecode(b"caf\xe9.txt")).write_text("x\n")
    git(repo, "add", "-A")
    with pytest.raises(docs.DocsError, match="is not UTF-8"):
        docs.stale_pages(repo, staged=True)


def test_a_markdown_name_that_is_not_utf8_is_refused_in_words_by_write(tmp_path, monkeypatch, capsys):
    repo, _git = _docs_repo(tmp_path)
    (repo / "specs" / os.fsdecode(b"caf\xe9.md")).write_text("# x\n")
    monkeypatch.chdir(repo)
    assert docs.main(["--write"]) == 1 and "is not UTF-8" in capsys.readouterr().err


def test_a_draft_only_marked_intent_to_add_does_not_block_an_unrelated_commit(tmp_path):
    repo, git = _docs_repo(tmp_path)
    (repo / "specs" / "draft.md").write_text("# Draft\n")
    git(repo, "add", "-N", "specs/draft.md")
    assert docs.stale_pages(repo, staged=True) == []


def test_a_commit_that_cannot_be_read_is_refused_in_words(tmp_path):
    """`git write-tree` fails on an index with unresolved conflicts: the check says so, not "nothing found"."""
    from tests.unit.harness.test_confidentiality import _git, _repo

    repo = _repo(tmp_path, {"specs/note.md": "# Note\n", "src/wmj/harness/docs.py": "# generator\n",
                            "src/wmj/harness/docs_style.css": "body {}\n"})
    _git(repo, "checkout", "-q", "-b", "side")
    (repo / "specs" / "note.md").write_text("# Side\n")
    _git(repo, "commit", "-q", "-am", "side")
    _git(repo, "checkout", "-q", "-")
    (repo / "specs" / "note.md").write_text("# Main\n")
    _git(repo, "commit", "-q", "-am", "main")
    subprocess.run(["git", "-C", str(repo), "merge", "-q", "side"], capture_output=True, check=False)  # conflicts
    with pytest.raises(docs.DocsError, match="cannot read the commit being made"):
        docs.stale_pages(repo, staged=True)
