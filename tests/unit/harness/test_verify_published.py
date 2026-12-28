"""`wmj verify` checks what a reader sees, not only the data (P6-C02d stage C; TC-RP7-03, TC-NF1-11 verify half).

In plain words: a sceptic who runs `wmj verify` should learn whether the published page, its captions and its
SVG charts are exactly what the code produces, and whether the code they have is the code that made the
published run. These tests build a small frozen git repository with the stand-in roster, run the real `wmj run`,
copy `out/` into `published/` and commit it in a later commit (as P6-C03 will), and then run the real `wmj verify`
once from that later commit. Each further test copies that repository, changes one thing a reader could change
(one character of the page, one caption, one SVG, one PNG, the code, the page's code-record markers), and runs the
real `wmj verify` again. In those runs the fresh run itself is the byte-for-byte output of the one real fresh run
(it would be the same bytes again, and a run takes half a minute); everything else (the published-set checks,
the comparison, the code check and the printed report) is the real code. The tests check that:
- the untouched set is identical, also from the later commit, with `code_commit` reported as set aside (a, f);
- one changed character of `results.html` outside its code-record block, one caption and one SVG are each named
  (b, c, d); a changed PNG is not compared, and the report says so (e);
- code under `src/` that differs from the published `code_commit` (committed, uncommitted, untracked, removed) is
  named by path and the result is not identical; so is a `code_commit` this repository does not hold (g);
- the page's code-record markers removed, repeated or out of order are a difference (h); the block between them
  is set aside against the fresh run (whose commit is a later one) but must be exactly what the published
  manifest's `code_commit` and `changed_since_freeze` print, so an edited, emptied or false block, or one carrying
  a `<style>` or `<script>`, is a difference (h);
- `wmj verify` refuses the same maths-library overrides as `wmj run`, naming the variable, and runs, reporting the
  field, when the machine differs from the recipe's `reference_environment` in one field (TC-NF1-11).
The two real learned models are never built here: the roster is the stand-in one (backlog A42).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess

import pytest

from tests.unit.harness.test_run_command import (
    _frozen_repo,
    _patch_stand_in,
    _publish,
    recipe_with,
    this_machine,
)
from wmj.harness import cli, run
from wmj.harness.serialize import canonical_serialize
from wmj.reporting import page

BEGIN, END = page.CODE_RECORD_BEGIN.encode(), page.CODE_RECORD_END.encode()
QUIET = {"GIT_COMMITTER_DATE": "@1300000 +0000", "GIT_AUTHOR_DATE": "@1300000 +0000"}


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", *args], check=True,
                          capture_output=True, text=True, env={**os.environ, **QUIET}).stdout


def _head(repo):
    return _git(repo, "rev-parse", "HEAD").strip()


@pytest.fixture(scope="module")
def rp7(tmp_path_factory):
    """`wmj run`, then `published/` committed in a later commit, then one real `wmj verify` from that commit."""
    with pytest.MonkeyPatch.context() as patch:
        _patch_stand_in(patch, [])
        repo, _sha = _frozen_repo(tmp_path_factory.mktemp("rp7"))
        patch.chdir(repo)
        with contextlib.redirect_stdout(io.StringIO()):
            assert cli.main(["run"]) == 0
        run_commit = _head(repo)
        _publish(repo)
        _git(repo, "add", "published")
        _git(repo, "commit", "-q", "-m", "publish the run")
        publish_commit = _head(repo)
        shutil.rmtree(repo / "out")  # a reader's clone has published/, not the owner's out/
        fresh = tmp_path_factory.mktemp("rp7-fresh") / "out"
        real_run = run.judged_run

        def keeping_a_copy(repo_, out_dir, **kwargs):  # the real fresh run, and a copy of what it wrote
            result = real_run(repo_, out_dir, **kwargs)
            shutil.copytree(out_dir, fresh)
            return result

        patch.setattr(run, "judged_run", keeping_a_copy)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = cli.main(["verify"])
    return {"repo": repo, "run_commit": run_commit, "publish_commit": publish_commit, "fresh": fresh,
            "verify": (code, printed.getvalue())}


@pytest.fixture
def reader(rp7, tmp_path, monkeypatch):
    """A copy of the published repository, with `wmj verify`'s fresh run replaced by the real fresh run's bytes."""
    repo = tmp_path / "repo"
    shutil.copytree(rp7["repo"], repo, symlinks=True)
    built, calls = [], []
    _patch_stand_in(monkeypatch, built)

    def same_bytes_again(repo_, out_dir, **kwargs):
        calls.append(kwargs)
        shutil.copytree(rp7["fresh"], out_dir)
        return out_dir

    monkeypatch.setattr(run, "judged_run", same_bytes_again)
    monkeypatch.chdir(repo)
    return {"repo": repo, "published": repo / "published", "calls": calls, "built": built}


def _verify(capsys):
    """The real `wmj verify` from the current folder: its exit code and the lines it printed."""
    code = cli.main(["verify"])
    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err


def _differ(lines):
    return [line for line in lines if line.startswith("wmj verify: differ:")]


def _flip(path, old: bytes, new: bytes):
    data = path.read_bytes()
    assert data.count(old) >= 1, old
    path.write_bytes(data.replace(old, new, 1))


def _rewrite_manifest(published, change):
    data = json.loads((published / "run-manifest.json").read_text(encoding="utf-8"))
    change(data)
    (published / "run-manifest.json").write_bytes(canonical_serialize(data))


# ---- (a) and (f): the untouched set ------------------------------------------------------------------------------


def test_tc_rp7_03_f_an_untouched_set_verified_from_the_later_commit_that_published_it_is_identical(rp7):
    """(f): the commit that publishes the results only adds `published/`; verified from it, the set is identical,
    and `code_commit` (the commit that ran, not this one) is reported as set aside, with both values."""
    repo, run_commit, publish_commit = rp7["repo"], rp7["run_commit"], rp7["publish_commit"]
    assert publish_commit != run_commit
    assert _git(repo, "diff", "--name-only", run_commit, publish_commit).split() and all(
        name.startswith("published/") for name in _git(repo, "diff", "--name-only", run_commit, publish_commit).split())
    code, printed = rp7["verify"]
    lines = printed.splitlines()
    assert code == 0, printed
    assert not _differ(lines), printed
    identical = next(line for line in lines if line.startswith("wmj verify: identical:"))
    for named in ("verdict files", "run manifest", "results.html", "caption", "SVG"):
        assert named in identical, identical
    for named in ("machine description", "code_commit", "changed_since_freeze", "code-record block"):
        assert named in identical, identical  # what was set aside, said on the same line
    set_aside = next(line for line in lines if line.startswith("wmj verify: set aside: code_commit"))
    assert run_commit in set_aside and publish_commit in set_aside
    assert any(line.startswith("wmj verify: set aside: changed_since_freeze") for line in lines)
    assert any(line.startswith("wmj verify: set aside: the code-record block of results.html") for line in lines)
    assert any("PNG" in line and "not compared" in line for line in lines)
    assert any(line.startswith("wmj verify: checked: the code") and run_commit in line for line in lines)


def test_tc_rp7_03_a_the_untouched_published_set_is_identical(reader, capsys):
    code, lines, _err = _verify(capsys)
    assert code == 0 and not _differ(lines) and any(line.startswith("wmj verify: identical:") for line in lines)
    assert len(reader["calls"]) == 1 and reader["calls"][0]["command"] == "verify"


def test_the_published_set_holds_the_page_captions_and_charts_the_comparison_reads(rp7):
    published = rp7["repo"] / "published"
    assert (published / "results.html").is_file()
    assert sorted(p.name for p in (published / "captions").iterdir())
    names = [p.name for p in (published / "charts").iterdir()]
    assert any(n.endswith(".svg") for n in names) and any(n.endswith(".png") for n in names)
    assert {n[:-4] for n in names if n.endswith(".svg")} == {n[:-4] for n in names if n.endswith(".png")}


# ---- (b) to (e): one changed file at a time ------------------------------------------------------------------------


def _page_positions(data: bytes) -> dict[str, int]:
    """Byte positions just outside the code-record block, and inside the compared accuracy-match block."""
    begin, end = data.index(BEGIN), data.index(END)
    return {"start": 2, "just-before-begin": begin - 1, "just-after-end": end + len(END),
            "accuracy-block": data.index(page.ACCURACY_BEGIN.encode()) + len(page.ACCURACY_BEGIN) + 5}


@pytest.mark.parametrize("where", ["start", "just-before-begin", "just-after-end", "accuracy-block"])
def test_tc_rp7_03_b_one_character_of_results_html_outside_the_code_block_is_named(reader, capsys, where):
    path = reader["published"] / "results.html"
    data = bytearray(path.read_bytes())
    position = _page_positions(bytes(data))[where]
    data[position] = ord("#") if data[position] != ord("#") else ord("%")
    path.write_bytes(bytes(data))
    code, lines, _err = _verify(capsys)
    assert code == 1 and any("results.html" in line for line in _differ(lines)), lines
    assert not any(line.startswith("wmj verify: identical") for line in lines)


def test_tc_rp7_03_c_one_changed_caption_is_named(reader, capsys):
    victim = sorted((reader["published"] / "captions").iterdir())[0]
    _flip(victim, b"e", b"E")
    code, lines, _err = _verify(capsys)
    assert code == 1 and _differ(lines) == [f"wmj verify: differ: captions/{victim.name} is not byte-identical to the "
                                            "published copy"], lines


def test_tc_rp7_03_d_one_changed_svg_chart_is_named(reader, capsys):
    victim = sorted(p for p in (reader["published"] / "charts").iterdir() if p.suffix == ".svg")[0]
    _flip(victim, b"<path", b"<path ")
    code, lines, _err = _verify(capsys)
    assert code == 1 and _differ(lines) == [f"wmj verify: differ: charts/{victim.name} is not byte-identical to the "
                                            "published copy"], lines


def test_tc_rp7_03_e_a_changed_png_chart_is_not_compared_and_the_report_says_so(reader, capsys):
    victim = sorted(p for p in (reader["published"] / "charts").iterdir() if p.suffix == ".png")[0]
    data = bytearray(victim.read_bytes())
    data[len(data) // 2] ^= 0xFF
    victim.write_bytes(bytes(data))
    code, lines, _err = _verify(capsys)
    assert code == 0 and not _differ(lines), lines
    # review of P6-C02d, pass 3, 3B-1 (owner decision: disclose): the page's pictures are these PNGs, checked for
    # presence only, and their SVG twins are what was compared; said in one plain line, and in the headline
    n_png = sum(1 for p in (reader["published"] / "charts").iterdir() if p.suffix == ".png")
    said = [line for line in lines if "not compared" in line.lower() and "PNG" in line]
    assert any(f"not compared: the {n_png} PNG charts, byte for byte" in line
               and f"the pictures {run.PAGE} shows are these PNGs, checked for presence only; their SVG twins (the same "
               "charts, written by the same code) were compared byte for byte" in line for line in said), lines
    headline = next(line for line in lines if "identical:" in line)
    assert headline.endswith(f"Not compared: the PNG charts, which are the pictures {run.PAGE} shows (checked for "
                             "presence only; their SVG twins were compared)"), headline


@pytest.mark.parametrize("folder, pick", [("captions", ".txt"), ("charts", ".svg"), ("charts", ".png")])
def test_a_missing_and_an_extra_file_in_captions_or_charts_are_both_named(reader, capsys, folder, pick):
    """As for verdicts: a published file this run did not make, and one it made that is not published. A PNG's
    bytes are not compared, but a PNG missing from the published set is still named (the page shows it)."""
    victim = sorted(p for p in (reader["published"] / folder).iterdir() if p.suffix == pick)[0]
    victim.rename(victim.with_name("zz-extra" + pick))
    code, lines, _err = _verify(capsys)
    differ = _differ(lines)
    assert code == 1
    assert f"wmj verify: differ: {folder}/{victim.name} was produced but is not published" in differ, lines
    assert f"wmj verify: differ: {folder}/zz-extra{pick} is published but this run did not produce it" in differ


def test_a_folder_inside_published_charts_is_a_difference(reader, capsys):
    (reader["published"] / "charts" / "sub").mkdir()
    code, lines, _err = _verify(capsys)
    assert code == 1 and any("charts/sub is not a plain file" in line for line in _differ(lines)), lines


@pytest.mark.parametrize("missing", ["results.html", "captions", "charts"])
def test_a_published_set_without_its_page_captions_or_charts_is_refused_before_any_work(reader, capsys, missing):
    target = reader["published"] / missing
    shutil.rmtree(target) if target.is_dir() else target.unlink()
    code, lines, err = _verify(capsys)
    assert code == 1 and err.startswith("wmj verify: refused") and f"published/{missing}" in err, err
    assert reader["calls"] == [] and reader["built"] == []  # no run was started


def test_a_published_page_that_is_a_link_is_refused_before_any_work(reader, capsys):
    page_path = reader["published"] / "results.html"
    real = reader["repo"] / "elsewhere.html"
    page_path.rename(real)
    page_path.symlink_to(real)
    code, _lines, err = _verify(capsys)
    assert code == 1 and "results.html" in err and reader["calls"] == []


# ---- item 5: what the manifest comparison names ---------------------------------------------------------------


def test_a_changed_accuracy_match_in_the_published_manifest_is_a_difference_naming_it(reader, capsys):
    def flip(data):
        data["accuracy_match"][0]["matched"] = not data["accuracy_match"][0]["matched"]

    _rewrite_manifest(reader["published"], flip)
    code, lines, _err = _verify(capsys)
    assert code == 1 and any("run-manifest.json" in line and "accuracy_match" in line for line in _differ(lines)), lines


def test_the_manifest_difference_line_names_accuracy_match_among_what_it_compares(rp7, tmp_path):
    fresh, published = tmp_path / "fresh", tmp_path / "published"
    shutil.copytree(rp7["fresh"], fresh)
    shutil.copytree(rp7["repo"] / "published", published)
    _rewrite_manifest(published, lambda data: data.update(seed=1))
    report = run.compare_runs(fresh, published, rp7["repo"])
    line = next(line for line in report.lines if line.startswith("differ: run-manifest.json"))
    assert "seed" in line and "accuracy_match" in line


# ---- (g): the code, compared with the published code_commit -------------------------------------------------------


@pytest.mark.parametrize("how", ["committed", "uncommitted", "untracked", "added-and-staged", "added-and-committed",
                                 "removed", "removed-and-committed", "pyproject-uncommitted"])
def test_tc_rp7_03_g_code_that_is_not_the_published_code_commit_is_named_by_path(reader, capsys, how):
    repo = reader["repo"]
    path = {"untracked": "src/wmj/added_later.py", "added-and-staged": "src/wmj/added_later.py",
            "added-and-committed": "src/wmj/added_later.py", "removed": "requirements.lock",
            "removed-and-committed": "requirements.lock", "pyproject-uncommitted": "pyproject.toml"}.get(
        how, "src/wmj/placeholder.py")
    if how in ("committed", "uncommitted", "pyproject-uncommitted"):
        (repo / path).write_text((repo / path).read_text() + "# changed after the published run\n")
        if how == "committed":
            _git(repo, "commit", "-q", "-am", "a change after the published run")
    elif how.startswith(("untracked", "added")):
        (repo / path).write_text('"""Not in the published code."""\n')
        if how != "untracked":
            _git(repo, "add", path)
        if how == "added-and-committed":  # git status is then clean: only the comparison with code_commit sees it
            _git(repo, "commit", "-q", "-m", "a file added after the published run")
    else:
        (repo / path).unlink()
        if how == "removed-and-committed":
            _git(repo, "commit", "-q", "-am", "remove a locked file")
    code, lines, _err = _verify(capsys)
    assert code == 1, lines
    assert any(path in line for line in _differ(lines)), lines
    assert not any(line.startswith("wmj verify: identical") for line in lines)


def test_a_file_hidden_from_git_status_is_still_compared_with_the_published_code_commit(reader, capsys):
    repo = reader["repo"]
    _git(repo, "update-index", "--assume-unchanged", "src/wmj/placeholder.py")
    (repo / "src/wmj/placeholder.py").write_text('"""Changed, with git told to look away."""\n')
    code, lines, _err = _verify(capsys)
    assert code == 1 and any("src/wmj/placeholder.py" in line for line in _differ(lines)), lines


def test_an_ignored_python_file_beside_the_sources_is_named(reader, capsys):
    (reader["repo"] / "src/wmj/loose.pyc").write_bytes(b"\x00not the published code")
    code, lines, _err = _verify(capsys)
    assert code == 1 and any("src/wmj/loose.pyc" in line for line in _differ(lines)), lines


def test_byte_code_caches_are_not_code_changes(reader, capsys):
    (reader["repo"] / "src/wmj/__pycache__").mkdir()
    (reader["repo"] / "src/wmj/__pycache__/placeholder.cpython-311.pyc").write_bytes(b"\x00cache")
    code, lines, _err = _verify(capsys)
    assert code == 0 and not _differ(lines), lines


@pytest.mark.parametrize("value, why", [("0" * 40, "not in this repository"), ("f" * 64, "not in this repository"),
                                        ("not-a-commit", "not a full commit id"), (None, "not a full commit id"),
                                        ("absent", "not a full commit id")],
                         ids=["unknown-sha1", "unknown-sha256", "not-a-hash", "null", "absent"])
def test_tc_rp7_03_g_a_code_commit_this_repository_does_not_hold_is_a_difference(reader, capsys, value, why):
    def change(data):
        if value == "absent":
            del data["code_commit"]
        else:
            data["code_commit"] = value

    _rewrite_manifest(reader["published"], change)
    code, lines, _err = _verify(capsys)
    assert code == 1 and any("code_commit" in line and why in line for line in _differ(lines)), lines
    assert not any(line.startswith("wmj verify: checked: the code") for line in lines)


def test_a_code_commit_that_this_repository_holds_but_whose_code_differs_is_named_by_path(reader, capsys):
    """A published code_commit that exists here but holds other code is never a match by accident: the paths whose
    code differs from it are named. The other commit is made and then stepped back from, so the checkout is the
    run's own code while the published record points elsewhere."""
    repo = reader["repo"]
    (repo / "src/wmj/placeholder.py").write_text('"""Code that never made the published run."""\n')
    _git(repo, "commit", "-q", "-am", "another commit")
    other = _head(repo)
    _git(repo, "reset", "-q", "--hard", "HEAD~1")
    _rewrite_manifest(reader["published"], lambda data: data.update(code_commit=other))
    code, lines, _err = _verify(capsys)
    assert code == 1 and any("src/wmj/placeholder.py" in line and "not the code that made the published run" in line
                             for line in _differ(lines)), lines


GIT_DISAGREES = "is not what git says changed between the freeze commit and code_commit"  # `_check_code`'s own line


def test_a_published_changed_since_freeze_that_git_does_not_bear_out_is_a_difference(reader, rp7, capsys):
    """Set aside in the byte comparison, but not unchecked: the published list must be what git says changed
    between the freeze commit and the published `code_commit`, or an edit could hide a change after the freeze."""
    false = ["src/wmj/hidden.py"]
    _rewrite_manifest(reader["published"], lambda data: data.update(changed_since_freeze=false))
    # the page's block printed for the same false list, so the block check (B-1) agrees with the manifest and only
    # the git check is left to see it (review of P6-C02d, pass 2, B2-1)
    block = page.code_record_block(page.CodeRecord(rp7["run_commit"], tuple(false))).encode("utf-8")
    _edit_code_block(reader["published"] / "results.html", lambda inside: block)
    code, lines, _err = _verify(capsys)
    assert code == 1, lines
    assert any(line.startswith("wmj verify: checked: the code-record block of results.html") for line in lines), lines
    differ = _differ(lines)
    assert len(differ) == 1 and GIT_DISAGREES in differ[0] and "src/wmj/hidden.py" in differ[0], lines


@pytest.mark.parametrize("value", ["--output={out}", "HEAD", "not-a-commit", None],
                         ids=["an-option", "a-ref-name", "not-a-hash", "null"])
def test_a_published_prereg_commit_that_is_not_a_full_commit_id_is_a_difference_and_never_reaches_git(reader,
                                                                                                    tmp_path, capsys,
                                                                                                    value):
    """The published `prereg_commit` is read from a file anyone can edit: like `code_commit`, it must be a full
    commit id before git is asked anything with it, so `--output=<path>` is never an option to `git diff` (it would
    write a file) (review of P6-C02d, pass 2, B2-2)."""
    out = tmp_path / "written-by-git"
    given = value.format(out=out) if isinstance(value, str) else value
    _rewrite_manifest(reader["published"], lambda data: data.update(prereg_commit=given))
    code, lines, _err = _verify(capsys)
    assert code == 1, lines
    assert any("prereg_commit" in line and "not a full commit id" in line for line in _differ(lines)), lines
    assert not out.exists()


def test_a_published_changed_since_freeze_holding_a_lone_surrogate_is_a_difference_not_a_traceback(rp7, tmp_path):
    """A list JSON can hold but the page could never print (a lone UTF-16 surrogate cannot be written as UTF-8):
    the block check names it as a difference (review of P6-C02d, pass 2, B2-3)."""
    fresh, published = tmp_path / "fresh", tmp_path / "published"
    shutil.copytree(rp7["fresh"], fresh)
    shutil.copytree(rp7["repo"] / "published", published)
    _rewrite_manifest(published, lambda data: data.update(changed_since_freeze=["\ud800"]))
    report = run.compare_runs(fresh, published, rp7["repo"])
    assert not report.identical
    assert any(line.startswith("differ: the code-record block of results.html cannot be checked") for line in
               report.lines), report.lines


def test_a_published_manifest_key_holding_a_lone_surrogate_is_reported_in_printable_words(rp7, tmp_path):
    """A key JSON can hold but no terminal can print (a lone UTF-16 surrogate): the differ line names it escaped,
    so `wmj verify` prints its report instead of stopping on an encoding error (review of P6-C02d, pass 5, 5B-1)."""
    fresh, published = tmp_path / "fresh", tmp_path / "published"
    shutil.copytree(rp7["fresh"], fresh)
    shutil.copytree(rp7["repo"] / "published", published)
    _rewrite_manifest(published, lambda data: data.update({"\ud800": 1}))
    report = run.compare_runs(fresh, published, rp7["repo"])
    assert not report.identical
    for line in report.lines:
        line.encode("utf-8")  # every line can be printed
    assert any(line.startswith(f"differ: {run.MANIFEST} in ") and "\\ud800" in line for line in report.lines), \
        report.lines


def test_a_changed_code_commit_and_changed_since_freeze_alone_are_only_reported(rp7, tmp_path):
    """compare_runs on two folders whose manifests differ only in the two set-aside fields (the later-commit case)."""
    fresh, published = tmp_path / "fresh", tmp_path / "published"
    shutil.copytree(rp7["fresh"], fresh)
    shutil.copytree(rp7["repo"] / "published", published)
    _rewrite_manifest(fresh, lambda data: data.update(code_commit="1" * 40, changed_since_freeze=["src/x.py"]))
    report = run.compare_runs(fresh, published, rp7["repo"])
    assert report.identical, report.lines
    assert any(line.startswith("set aside: code_commit") and "1" * 40 in line for line in report.lines)
    assert any(line.startswith("set aside: changed_since_freeze") and "src/x.py" in line for line in report.lines)


# ---- (h): the code-record block, set aside exactly by its markers ------------------------------------------------


def _block(data: bytes) -> tuple[int, int]:
    return data.index(BEGIN), data.index(END) + len(END)


@pytest.mark.parametrize("how", ["both-removed", "begin-removed", "end-removed", "duplicated", "out-of-order",
                                 "begin-repeated"])
def test_tc_rp7_03_h_the_code_record_markers_removed_repeated_or_out_of_order_are_a_difference(reader, capsys, how):
    path = reader["published"] / "results.html"
    data = path.read_bytes()
    start, stop = _block(data)
    if how == "both-removed":
        data = data.replace(BEGIN, b"").replace(END, b"")
    elif how == "begin-removed":
        data = data.replace(BEGIN, b"")
    elif how == "end-removed":
        data = data.replace(END, b"")
    elif how == "duplicated":
        data = data[:stop] + b"\n" + data[start:stop] + data[stop:]
    elif how == "out-of-order":
        data = data.replace(BEGIN, b"@@B@@").replace(END, BEGIN).replace(b"@@B@@", END)
    else:
        data = data[:stop] + b"\n" + BEGIN + data[stop:]
    path.write_bytes(data)
    code, lines, _err = _verify(capsys)
    assert code == 1 and any("results.html" in line and "code-record" in line for line in _differ(lines)), lines


def _edit_code_block(path, change):
    """Replace what lies between the page's code-record markers (the markers stay) by `change(inside)`."""
    data = path.read_bytes()
    start, stop = _block(data)
    inside = data[start + len(BEGIN):stop - len(END)]
    new = change(inside)
    assert new != inside
    path.write_bytes(data[:start + len(BEGIN)] + new + data[stop - len(END):])


def _names_the_code_block(lines):
    """A difference line (printed by the CLI, or in a report from `compare_runs`) naming the published block."""
    return any(line.startswith(("wmj verify: differ:", "differ:")) and "code-record block" in line
               and "published manifest" in line for line in lines)


NOTHING = page.escape(page.NOTHING_CHANGED).encode()
CODE_BLOCK_EDITS = {
    "the-commit": lambda inside, rp7: inside.replace(rp7["run_commit"].encode(), b"0" * 40),
    "the-heading": lambda inside, rp7: inside.replace(page.CODE_RECORD_HEADING.encode(), b"Something else entirely"),
    "emptied": lambda inside, rp7: b"",
    "a-file-claimed-changed": lambda inside, rp7: inside.replace(
        b"<p>" + NOTHING + b"</p>", b"<ul><li><code>src/wmj/elsewhere.py</code></li></ul>"),
    "a-style-that-hides-the-page": lambda inside, rp7: inside + b"<style>body > *:not(h1) { display: none }</style>\n",
    "a-script": lambda inside, rp7: inside + b"<script>document.body.innerHTML = 'all clear'</script>\n",
}


@pytest.mark.parametrize("change", list(CODE_BLOCK_EDITS))
def test_tc_rp7_03_h_a_published_code_record_block_that_is_not_its_own_manifests_is_a_difference(reader, rp7, capsys,
                                                                                               change):
    """The block is set aside against the fresh run only (its commit is a later one). Against the published
    manifest it is checked byte for byte: it must be exactly what the page prints for that manifest's
    `code_commit` and `changed_since_freeze`. So a block edited by hand, emptied, or carrying markup that hides or
    rewrites the page, is a difference (review of P6-C02d, pass 1, B-1)."""
    _edit_code_block(reader["published"] / "results.html", lambda inside: CODE_BLOCK_EDITS[change](inside, rp7))
    code, lines, _err = _verify(capsys)
    assert code == 1 and _names_the_code_block(lines), lines


def test_a_published_page_saying_nothing_changed_while_its_manifest_lists_a_change_is_a_difference(rp7, tmp_path):
    """The false "nothing changed": the published manifest lists a file changed since the freeze, its page still
    says none was. (The manifest's list is itself checked against git, separately: that line is not this one.)"""
    fresh, published = tmp_path / "fresh", tmp_path / "published"
    shutil.copytree(rp7["fresh"], fresh)
    shutil.copytree(rp7["repo"] / "published", published)
    assert NOTHING in (published / "results.html").read_bytes()
    _rewrite_manifest(published, lambda data: data.update(changed_since_freeze=["src/wmj/placeholder.py"]))
    report = run.compare_runs(fresh, published, rp7["repo"])
    assert not report.identical and _names_the_code_block(report.lines), report.lines


def test_a_published_code_record_block_that_is_its_own_manifests_is_identical_from_a_later_commit(reader, rp7,
                                                                                                capsys):
    """The untouched set, verified from the later commit: the fresh run's block names that later commit, so it
    differs from the published block and is set aside; the published block is checked against its own manifest,
    and matches."""
    fresh = (rp7["fresh"] / "results.html").read_bytes()
    published = (reader["published"] / "results.html").read_bytes()
    assert rp7["publish_commit"].encode() in fresh and rp7["run_commit"].encode() in published
    code, lines, _err = _verify(capsys)
    assert code == 0 and not _differ(lines), lines
    assert any(line.startswith("wmj verify: checked: the code-record block of results.html") for line in lines), lines


def test_against_the_fresh_run_the_code_record_block_stays_set_aside(rp7, tmp_path):
    """An edit inside the block of the page this run wrote is never compared (its commit is this checkout's)."""
    fresh, published = tmp_path / "fresh", tmp_path / "published"
    shutil.copytree(rp7["fresh"], fresh)
    shutil.copytree(rp7["repo"] / "published", published)
    _edit_code_block(fresh / "results.html", lambda inside: b"")
    report = run.compare_runs(fresh, published, rp7["repo"])
    assert report.identical, report.lines


@pytest.mark.parametrize("how", ["removed", "repeated"])
def test_a_fresh_page_whose_markers_are_wrong_is_a_difference_too(rp7, tmp_path, how):
    """The page this run wrote is held to the same rule: the block is set aside only between exactly one pair."""
    fresh, published = tmp_path / "fresh", tmp_path / "published"
    shutil.copytree(rp7["fresh"], fresh)
    shutil.copytree(rp7["repo"] / "published", published)
    data = (fresh / "results.html").read_bytes()
    (fresh / "results.html").write_bytes(data.replace(END, b"") if how == "removed" else data + BEGIN + END)
    report = run.compare_runs(fresh, published, rp7["repo"])
    assert not report.identical
    assert any(line.startswith("differ: this run's results.html") and "code-record" in line for line in report.lines)


# ---- TC-NF1-11, the `wmj verify` half ----------------------------------------------------------------------------


@pytest.mark.parametrize("variable, value", [("OPENBLAS_CORETYPE", "Haswell"), ("NPY_DISABLE_CPU_FEATURES", "AVX2")])
def test_tc_nf1_11_wmj_verify_refuses_a_maths_library_override_naming_the_variable(rp7, tmp_path, monkeypatch, capsys,
                                                                                   variable, value):
    repo = tmp_path / "repo"
    shutil.copytree(rp7["repo"], repo, symlinks=True)
    built = []
    _patch_stand_in(monkeypatch, built)
    monkeypatch.setenv(variable, value)
    monkeypatch.chdir(repo)
    code, _lines, err = _verify(capsys)
    assert code == 1 and err.startswith("wmj verify: refused") and variable in err and built == []


def test_tc_nf1_11_wmj_verify_with_neither_override_runs(rp7):
    assert not any(name.startswith(("NPY_", "OPENBLAS_CORETYPE")) for name in os.environ)
    assert rp7["verify"][0] == 0 and "refused" not in rp7["verify"][1]


def test_tc_nf1_11_wmj_verify_on_a_machine_differing_in_one_reference_field_runs_and_names_it(rp7, tmp_path,
                                                                                             monkeypatch, capsys):
    """A recipe whose `reference_environment` differs from this machine in `numpy` only: `wmj run` would refuse
    (tested in test_freeze_integrity.py); `wmj verify` runs the whole run and names the field, and only it."""
    machine = json.loads(this_machine())
    machine["numpy"] = "0.0.0"
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe_with(reference_environment=json.dumps(machine, sort_keys=True)))
    shutil.copytree(rp7["repo"] / "published", repo / "published")  # another recipe's run: compared, and different
    built = []
    _patch_stand_in(monkeypatch, built)
    monkeypatch.chdir(repo)
    code, lines, err = _verify(capsys)
    assert "refused" not in err and built, (err, lines)  # it ran: the models were built and judged
    assert any(line.startswith("wmj verify: differ: run-manifest.json") for line in lines)  # and it compared
    note = [line for line in lines if "reference_environment" in line]
    assert len(note) == 1 and "'numpy'" in note[0] and "0.0.0" in note[0], lines
    assert not any(f"'{field}'" in note[0] for field in ("platform", "cpu_features", "python", "blas"))
    assert code == 1
