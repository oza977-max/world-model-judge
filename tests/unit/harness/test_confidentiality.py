"""The confidentiality scan (NF-4), its commit hooks and the startup gates (P6-C02a).

In plain words: these tests plant a made-up term in temporary git repositories and check that it is found:
- in a tracked file;
- in a commit message;
- in a commit that was amended away and survives only as an object.

They also check two things that make a "clean" result trustworthy: a scan with nothing to search for refuses
instead of reporting clean, and `wmj run` repeats the scan even when the hooks were never switched on. The
term used, "zorbaquix", is invented; no real term appears anywhere in this file.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from tests.unit.harness.test_prereg import _git, _init_repo
from wmj.harness import confidentiality as conf

TERM = "zorbaquix"  # invented for these tests
ROOT = Path(__file__).resolve().parents[3]


def _repo(tmp_path, files=None, message="first"):
    repo = tmp_path / "repo"
    _init_repo(repo)
    for name, text in (files or {"a.txt": "nothing to see\n"}).items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return repo


def _where(matches):
    return sorted(m.where for m in matches)


# ---- outside in, TC-NF4-03: `wmj run` repeats the scan even where the hooks were never switched on -------------


def test_tc_nf4_03_wmj_run_refuses_a_committed_term_in_a_clone_that_never_ran_the_hook_setup(tmp_path, monkeypatch, capsys):
    from wmj.harness import cli

    repo = _repo(tmp_path, {"notes.md": f"meeting with {TERM}\n"})  # committed with no hook in place
    monkeypatch.setenv(conf.TERMS_ENV, TERM)
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    assert "wmj run: refused" in err and "file notes.md, line 1" in err and TERM not in err.lower()
    assert "core.hooksPath" in err  # and the missing hook setup is named in the same refusal


# ---- TC-NF4-01: plant and detect -------------------------------------------------------------------------------


def test_a_clean_repository_has_no_matches(tmp_path):
    assert conf.scan_repository(_repo(tmp_path), (TERM,)) == []


def test_a_term_in_a_tracked_file_is_found_with_its_file_and_line(tmp_path):
    repo = _repo(tmp_path, {"docs/notes.md": "line one\nwe met the ZorbaQuix team\n"})
    places = _where(conf.scan_repository(repo, (TERM,)))
    assert "file docs/notes.md, line 2" in places  # found case-insensitively, located exactly


def test_a_term_in_a_commit_message_is_found(tmp_path):
    repo = _repo(tmp_path, message=f"thanks to {TERM} for the idea")
    assert any(p.startswith("commit message ") for p in _where(conf.scan_repository(repo, (TERM,))))


def test_a_term_in_a_commit_that_was_amended_away_is_still_found_in_the_object_store(tmp_path):
    repo = _repo(tmp_path, {"a.txt": f"draft mentioning {TERM}\n"})
    (repo / "a.txt").write_text("cleaned\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--amend", "-m", "first")
    _git(repo, "reflog", "expire", "--expire=now", "--all")  # not reachable from any ref or reflog any more
    places = _where(conf.scan_repository(repo, (TERM,)))
    assert not any(p.startswith("file ") for p in places)  # the working tree is clean
    assert any(p.startswith("object ") for p in places)  # but git still holds the old blob, and the scan reads it


def test_the_batch_command_reads_content_where_batch_check_reads_none(tmp_path):
    """design-review-006: `--batch-check` prints only `<sha> <type> <size>`, so a scan built on it searched nothing."""
    repo = _repo(tmp_path, {"a.txt": f"{TERM}\n"})
    check = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch-all-objects", "--batch-check"],
                           capture_output=True, check=True).stdout
    full = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch-all-objects", "--batch"],
                          capture_output=True, check=True).stdout
    assert TERM.encode() not in check and TERM.encode() in full
    assert conf.OBJECTS_COMMAND[-1] == "--batch"


def test_objects_are_read_by_their_own_size_headers_so_binary_content_cannot_confuse_the_parser(tmp_path):
    data = b"\x00\x01binary\n" + b"\n" * 50 + f"tail {TERM}".encode() + b"\xff\xfe"
    repo = _repo(tmp_path)
    (repo / "image.bin").write_bytes(data)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "binary")
    objects = list(conf.iter_objects(repo))
    assert any(content == data for _sha, kind, content in objects if kind == "blob")
    assert any(p.startswith("object ") for p in _where(conf.scan_repository(repo, (TERM,))))


def test_a_term_in_a_file_that_is_not_tracked_is_not_reported(tmp_path):
    repo = _repo(tmp_path)
    (repo / "out").mkdir()
    (repo / "out" / "local.txt").write_text(TERM)  # never committed, never staged: cannot reach the remote
    assert conf.scan_repository(repo, (TERM,)) == []


def test_a_generic_internal_hostname_is_found_without_any_configured_term(tmp_path):
    host = "wiki.example." + "corp"  # assembled here, so this file itself never holds the shape it tests for
    repo = _repo(tmp_path, {"a.txt": f"see https://{host}/page\n"})
    assert "file a.txt, line 1" in _where(conf.scan_repository(repo, ()))


def test_a_report_never_prints_the_term_it_found(tmp_path):
    repo = _repo(tmp_path, {"a.txt": f"{TERM}\n"}, message=f"{TERM} again")
    report = conf.format_report(conf.scan_repository(repo, (TERM,)))
    assert TERM not in report.lower() and "a configured term" in report


def test_the_real_repository_matches_none_of_the_generic_patterns():
    assert conf.scan_repository(ROOT, ()) == []


# ---- where the terms come from -------------------------------------------------------------------------------------


def test_terms_come_from_the_local_file_and_the_environment_variable_together(tmp_path, monkeypatch):
    local = tmp_path / "terms.local.txt"
    local.write_text("# a comment\nAlphaterm\n\n  betaterm  \n")
    monkeypatch.setenv(conf.TERMS_ENV, "gammaterm\nbetaterm\n")
    assert conf.load_terms(local) == ("alphaterm", "betaterm", "gammaterm")


def test_no_file_and_no_variable_means_no_terms(tmp_path, monkeypatch):
    monkeypatch.delenv(conf.TERMS_ENV, raising=False)
    assert conf.load_terms(tmp_path / "absent.txt") == ()


@pytest.mark.parametrize("bad", ["ab", "x", "  ab  "])
def test_a_term_too_short_to_mean_anything_is_refused(tmp_path, monkeypatch, bad):
    monkeypatch.setenv(conf.TERMS_ENV, f"goodterm\n{bad}")
    with pytest.raises(conf.ConfidentialityError, match="at least 3"):
        conf.load_terms(tmp_path / "absent.txt")


def test_blank_lines_and_comments_are_not_terms(tmp_path, monkeypatch):
    monkeypatch.setenv(conf.TERMS_ENV, "goodterm\n   \n# a note\n")
    assert conf.load_terms(tmp_path / "absent.txt") == ("goodterm",)


def test_the_local_terms_file_is_ignored_by_git_and_the_template_holds_no_term():
    ignored = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", str(conf.LOCAL_TERMS)], check=False)
    assert ignored.returncode == 0  # git refuses to track it
    template = (ROOT / conf.TEMPLATE).read_text(encoding="utf-8")
    assert "employer name" in template.lower()  # category labels only
    assert all(line.startswith("#") or not line.strip() for line in template.splitlines())  # every line a comment


# ---- the commit hooks ------------------------------------------------------------------------------------------------


def _with_hooks(repo):
    shutil.copytree(ROOT / ".githooks", repo / ".githooks")
    for hook in (repo / ".githooks").iterdir():
        hook.chmod(hook.stat().st_mode | stat.S_IXUSR)
    _git(repo, "config", "core.hooksPath", ".githooks")


def _commit_with_env(repo, message, env_terms):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "WMJ_PYTHON": str(ROOT / ".venv" / "bin" / "python")}
    env.pop(conf.TERMS_ENV, None)
    if env_terms is not None:
        env[conf.TERMS_ENV] = env_terms
    _git(repo, "add", "-A")
    return subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", message], capture_output=True, text=True,
                          env=env, check=False)


def test_the_pre_commit_hook_refuses_when_no_term_is_configured(tmp_path):
    repo = _repo(tmp_path)
    _with_hooks(repo)
    (repo / "b.txt").write_text("harmless\n")
    result = _commit_with_env(repo, "second", None)
    assert result.returncode != 0 and "no confidentiality terms configured" in result.stderr


def test_the_pre_commit_hook_stops_a_staged_term(tmp_path):
    repo = _repo(tmp_path)
    _with_hooks(repo)
    (repo / "b.txt").write_text(f"about {TERM}\n")
    result = _commit_with_env(repo, "second", TERM)
    assert result.returncode != 0 and "b.txt" in result.stderr and TERM not in result.stderr.lower()


def test_the_commit_msg_hook_stops_a_term_in_the_message(tmp_path):
    repo = _repo(tmp_path)
    _with_hooks(repo)
    (repo / "b.txt").write_text("harmless\n")
    result = _commit_with_env(repo, f"credit to {TERM}", TERM)
    assert result.returncode != 0 and "commit message" in result.stderr


def test_a_clean_commit_passes_both_hooks(tmp_path):
    repo = _repo(tmp_path)
    _with_hooks(repo)
    (repo / "b.txt").write_text("harmless\n")
    assert _commit_with_env(repo, "second", TERM).returncode == 0


def test_the_committed_hooks_are_executable():
    for hook in ("pre-commit", "commit-msg"):
        mode = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-s", f".githooks/{hook}"],
                              capture_output=True, text=True, check=True).stdout.split()[0]
        assert mode == "100755", hook  # git keeps the executable bit, so a fresh clone can run them
