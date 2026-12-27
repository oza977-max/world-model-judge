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
    for hook in ("pre-commit", "commit-msg", "pre-merge-commit"):
        mode = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-s", f".githooks/{hook}"],
                              capture_output=True, text=True, check=True).stdout.split()[0]
        assert mode == "100755", hook  # git keeps the executable bit, so a fresh clone can run them


# ---- review of P6-C02a, pass 1 ----------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [f"alphaterm;{TERM};gammaterm", f'"alphaterm;{TERM};gammaterm"',
                                   f"alphaterm\\n{TERM}\\ngammaterm", f"alphaterm\n{TERM}\ngammaterm",
                                   f"\ufeffalphaterm ; {TERM} ;gammaterm"],
                         ids=["semicolons", "quoted", "literal-backslash-n", "newlines", "bom-and-spaces"])
def test_every_way_the_settings_field_might_hold_the_terms_yields_the_same_terms(tmp_path, monkeypatch, value):
    monkeypatch.setenv(conf.TERMS_ENV, value)
    assert conf.load_terms(tmp_path / "absent.txt") == ("alphaterm", "gammaterm", TERM)


def test_a_byte_order_mark_in_the_local_file_does_not_hide_its_first_term(tmp_path, monkeypatch):
    monkeypatch.delenv(conf.TERMS_ENV, raising=False)
    local = tmp_path / "terms.local.txt"
    local.write_bytes(b"\xef\xbb\xbf" + TERM.encode() + b"\n")
    assert conf.load_terms(local) == (TERM,)


def test_a_term_in_a_file_name_is_found_and_withheld_from_the_report(tmp_path):
    repo = _repo(tmp_path, {f"{TERM}-notes.md": "nothing here\n"})
    report = conf.format_report(conf.scan_repository(repo, (TERM,)))
    assert "file name <withheld>-notes.md" in report and TERM not in report.lower()


def test_a_term_only_in_an_old_file_name_is_found_in_the_history_trees(tmp_path):
    repo = _repo(tmp_path, {f"{TERM}.md": "x\n"})
    _git(repo, "mv", f"{TERM}.md", "renamed.md")
    _git(repo, "commit", "-q", "-m", "rename")
    places = _where(conf.scan_repository(repo, (TERM,)))
    assert not any(p.startswith(("file ", "file name")) for p in places)  # gone from the working tree
    assert any(p.startswith("object ") and "(tree" in p for p in places)  # still in an old tree, as a name


def test_a_term_in_a_branch_name_is_found_and_withheld(tmp_path):
    repo = _repo(tmp_path)
    _git(repo, "branch", f"work-for-{TERM}")
    report = conf.format_report(conf.scan_repository(repo, (TERM,)))
    assert "branch or tag name refs/heads/work-for-<withheld>" in report


@pytest.mark.parametrize("text", ["the Zorba Quix\nGroup met", "the zorba   quix  group met", "the Zorba\tQuix group"])
def test_a_term_of_several_words_is_found_when_wrapped_or_spaced_differently(tmp_path, text):
    repo = _repo(tmp_path, {"a.md": "first line\n" + text + "\n"}, message=text)
    places = _where(conf.scan_repository(repo, ("zorba quix group",)))
    assert "file a.md, line 2" in places and any(p.startswith("commit message") for p in places)


def test_accents_written_two_ways_are_the_same_term(tmp_path):
    composed, decomposed = "caf\u00e9term", "cafe\u0301term"
    repo = _repo(tmp_path, {"a.txt": decomposed + "\n"})
    assert "file a.txt, line 1" in _where(conf.scan_repository(repo, (conf._fold(composed),)))


def test_a_short_term_must_stand_as_a_whole_word(tmp_path):
    repo = _repo(tmp_path, {"a.txt": "an abcdef word\n", "b.txt": "the ABC team\n"})
    places = _where(conf.scan_repository(repo, ("abc",)))
    assert "file b.txt, line 1" in places and "file a.txt, line 1" not in places


def test_signatures_on_commits_and_tags_are_not_read_as_words():
    commit = (b"tree 0123\nauthor A <a@x> 1 +0000\ncommitter A <a@x> 1 +0000\ngpgsig -----BEGIN SSH SIGNATURE-----\n"
              b" U1NIU0lHzorbaquixAAAA\n -----END SSH SIGNATURE-----\n\nthe message\n")
    text = conf.readable_text("commit", commit)
    assert "the message" in text and TERM not in text and "author A" in text
    tag = (b"object 0123\ntype commit\ntag v1\ntagger A <a@x> 1 +0000\n\nrelease\n-----BEGIN PGP SIGNATURE-----\n"
           b"zorbaquix\n-----END PGP SIGNATURE-----\n")
    assert conf.readable_text("tag", tag).rstrip().endswith("release")


# ---- review of P6-C02d, pass 2, B2-4: only a real signature is skipped, never message text ----------------------

HEADER = b"tree 0123\nauthor A <a@x> 1 +0000\ncommitter A <a@x> 1 +0000\n"
TAG_HEADER = b"object 0123\ntype commit\ntag v1\ntagger A <a@x> 1 +0000\n"
REAL_SIGNATURE = b"-----BEGIN PGP SIGNATURE-----\n\niQEzBAABCAAdFiEE\n=abcd\n-----END PGP SIGNATURE-----\n"


@pytest.mark.parametrize("kind, content", [
    ("commit", HEADER + b"\nsubject\n\n-----BEGIN PGP SIGNATURE-----\nthanks to zorbaquix\n"),
    ("commit", HEADER + b"\nsubject\n\ngpgsig quoted here\n zorbaquix on a line that looks like a continuation\n"),
    ("commit", HEADER + b"\nsubject\n\n-----BEGIN SSH SIGNATURE-----\nzorbaquix\n-----END SSH SIGNATURE-----\n"),
    ("tag", TAG_HEADER + b"\nrelease\n-----BEGIN PGP SIGNATURE-----\nthanks to zorbaquix\n"),
    ("tag", TAG_HEADER + b"\nrelease\n-----BEGIN PGP SIGNATURE-----\nzorbaquix\n-----END PGP SIGNATURE-----\nmore\n"),
    ("tag", TAG_HEADER + b"\nrelease\n-----BEGIN PGP SIGNATURE-----\nzorbaquix\n" + REAL_SIGNATURE),
], ids=["commit-quoted-begin", "commit-gpgsig-line", "commit-quoted-block", "tag-quoted-begin",
        "tag-block-not-at-the-end", "tag-quoted-begin-then-a-real-signature"])
def test_a_quoted_signature_marker_in_a_message_hides_nothing_after_it(kind, content):
    """A commit's signature is its `gpgsig` header, so nothing in its message is skipped; a tag's is a block that
    ends its message, so only that block is skipped. Text a person wrote after a quoted marker is searched."""
    assert TERM in conf.readable_text(kind, content)
    _header, message = conf._header_and_message(kind, content, 20)
    assert TERM in message


@pytest.mark.parametrize("kind, content", [
    ("commit", HEADER + b"gpgsig -----BEGIN PGP SIGNATURE-----\n zorbaquix\n -----END PGP SIGNATURE-----\n"
     b"\nsigned and clean\n"),
    ("commit", HEADER + b"gpgsig-sha256 -----BEGIN SSH SIGNATURE-----\n zorbaquix\n -----END SSH SIGNATURE-----\n"
     b"\nsigned and clean\n"),
    ("tag", TAG_HEADER + b"\nsigned and clean\n-----BEGIN PGP SIGNATURE-----\nzorbaquix\n-----END PGP SIGNATURE-----\n"),
], ids=["commit-gpgsig", "commit-gpgsig-sha256", "tag-signature-at-the-end"])
def test_a_real_signature_is_still_not_read_as_words(kind, content):
    text = conf.readable_text(kind, content)
    assert "signed and clean" in text and TERM not in text
    header, message = conf._header_and_message(kind, content, 20)
    assert TERM not in header and TERM not in message and "signed and clean" in message


def test_a_tree_is_read_for_its_names_never_its_binary_hashes():
    sha = TERM.encode().ljust(20, b"\0")  # hash bytes that happen to spell the term
    tree = b"100644 plain.txt\0" + sha + b"40000 docs\0" + b"\x01" * 20
    assert conf.tree_names(tree) == ["plain.txt", "docs"]
    assert TERM not in conf.readable_text("tree", tree)


def test_an_unreachable_leftover_is_marked_and_the_cleanup_command_given(tmp_path):
    repo = _repo(tmp_path)
    (repo / "b.txt").write_text(f"{TERM}\n")
    _git(repo, "add", "b.txt")  # git stores the blob now
    (repo / "b.txt").write_text("clean\n")
    _git(repo, "add", "b.txt")  # the first blob is left behind, in no commit and no index
    report = conf.format_report(conf.scan_repository(repo, (TERM,)))
    assert "unreachable" in report and conf.CLEANUP in report
    subprocess.run(["sh", "-c", conf.CLEANUP], cwd=repo, check=True, capture_output=True)
    assert conf.scan_repository(repo, (TERM,)) == []  # and the command really clears it


def test_a_reachable_match_gives_no_cleanup_advice(tmp_path):
    repo = _repo(tmp_path, {"a.txt": f"{TERM}\n"})
    assert conf.CLEANUP not in conf.format_report(conf.scan_repository(repo, (TERM,)))


def test_the_commit_msg_hook_scans_comment_lines_too(tmp_path):
    repo = _repo(tmp_path)
    _with_hooks(repo)
    (repo / "b.txt").write_text("harmless\n")
    result = _commit_with_env(repo, f"subject\n\n#42 was raised by {TERM}", TERM)
    assert result.returncode != 0 and "commit message" in result.stderr


def test_the_pre_commit_hook_checks_the_author_and_committer(tmp_path):
    repo = _repo(tmp_path)
    _with_hooks(repo)
    _git(repo, "config", "user.email", f"me@{TERM}.example")
    (repo / "b.txt").write_text("harmless\n")
    result = _commit_with_env(repo, "second", TERM)
    assert result.returncode != 0 and "author name or email" in result.stderr and TERM not in result.stderr.lower()


def test_the_pre_merge_commit_hook_stops_a_merge_bringing_in_a_term(tmp_path):
    repo = _repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "side")
    (repo / "side.txt").write_text(f"{TERM}\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--no-verify", "-m", "side")
    _git(repo, "checkout", "-q", "-")
    (repo / "main.txt").write_text("main\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "main")
    _with_hooks(repo)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "WMJ_PYTHON": str(ROOT / ".venv" / "bin" / "python"),
           conf.TERMS_ENV: TERM}
    result = subprocess.run(["git", "-C", str(repo), "merge", "--no-ff", "--no-edit", "side"], capture_output=True,
                            text=True, env=env, check=False)
    assert result.returncode != 0 and "confidentiality check: refused" in result.stderr


def test_the_hook_reports_how_many_terms_it_loaded(tmp_path):
    repo = _repo(tmp_path)
    _with_hooks(repo)
    (repo / "b.txt").write_text("harmless\n")
    result = _commit_with_env(repo, "second", f"{TERM};alphaterm")
    assert result.returncode == 0 and "clean against 2 private term(s)" in result.stderr


def test_any_fault_inside_the_hook_stops_the_commit(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path)
    monkeypatch.chdir(repo)
    monkeypatch.setenv(conf.TERMS_ENV, TERM)

    def broken(*_args, **_kwargs):
        raise RuntimeError("disk vanished")

    monkeypatch.setattr(conf, "scan_repository", broken)
    assert conf.main(["pre-commit"]) == 1
    assert "the commit is stopped" in capsys.readouterr().err


def test_hooks_path_and_hook_files_are_checked_by_the_startup_gates(tmp_path, monkeypatch):
    from wmj.harness import run

    monkeypatch.delenv(conf.TERMS_ENV, raising=False)
    repo = _repo(tmp_path)
    _with_hooks(repo)
    assert run.startup_gates(repo) == ()
    _git(repo, "config", "core.hooksPath", "elsewhere")
    with pytest.raises(run.RunCommandError, match="core.hooksPath is elsewhere"):
        run.startup_gates(repo)
    _git(repo, "config", "core.hooksPath", ".githooks")
    (repo / ".githooks" / "commit-msg").chmod(0o644)  # git would skip it silently
    with pytest.raises(run.RunCommandError, match="commit-msg.*cannot be run"):
        run.startup_gates(repo)
    (repo / ".githooks" / "commit-msg").unlink()
    with pytest.raises(run.RunCommandError, match="missing"):
        run.startup_gates(repo)


def test_a_scan_that_cannot_run_is_a_refusal_not_a_pass(tmp_path, monkeypatch):
    from wmj.harness import run

    repo = _repo(tmp_path)
    _with_hooks(repo)

    def broken(*_args, **_kwargs):
        raise conf.ConfidentialityError("git exploded")

    monkeypatch.setattr(conf, "scan_repository", broken)
    with pytest.raises(run.RunCommandError, match="could not run: git exploded"):
        run.startup_gates(repo)


def test_wmj_verify_runs_the_startup_gates_too(tmp_path, monkeypatch, capsys):
    from wmj.harness import cli

    repo = _repo(tmp_path, {"notes.md": f"{TERM}\n"})
    monkeypatch.setenv(conf.TERMS_ENV, TERM)
    monkeypatch.chdir(repo)
    assert cli.main(["verify"]) == 1
    err = capsys.readouterr().err
    assert "the confidentiality scan found" in err and "nothing to verify against" not in err


def test_the_coverage_line_counts_the_private_terms(tmp_path, monkeypatch):
    from wmj.harness import run

    monkeypatch.setenv(conf.TERMS_ENV, f"{TERM};alphaterm")
    assert "2 private term(s)" in run.scan_coverage(_repo(tmp_path))
    monkeypatch.delenv(conf.TERMS_ENV)
    assert "generic patterns only" in run.scan_coverage(tmp_path / "repo")


# ---- review of P6-C02a, pass 2 ----------------------------------------------------------------------------------


def test_copying_the_template_as_instructed_loads_no_terms(tmp_path, monkeypatch):
    monkeypatch.delenv(conf.TERMS_ENV, raising=False)
    copy = tmp_path / "confidentiality_terms.local.txt"
    copy.write_text((ROOT / conf.TEMPLATE).read_text(encoding="utf-8"))
    assert conf.load_terms(copy) == ()  # its semicolons are inside comments, and comments are never terms


def test_a_semicolon_inside_a_comment_never_makes_a_term(tmp_path, monkeypatch):
    monkeypatch.setenv(conf.TERMS_ENV, f"# team; hr; note\n{TERM};alphaterm")
    assert conf.load_terms(tmp_path / "absent.txt") == ("alphaterm", TERM)


@pytest.mark.parametrize("written", ["zorba-quix.md", "zorba_quix", "ZorbaQuix", "Zorba.Quix", "zorba - quix"])
def test_a_term_of_two_words_is_found_whatever_joins_them(tmp_path, written):
    repo = _repo(tmp_path, {"a.txt": f"see {written} today\n"})
    assert "file a.txt, line 1" in _where(conf.scan_repository(repo, ("zorba quix",)))


def test_a_two_word_term_is_found_in_a_branch_name_and_an_email(tmp_path):
    repo = _repo(tmp_path)
    _git(repo, "branch", "zorba-quix-work")
    places = _where(conf.scan_repository(repo, ("zorba quix",)))
    assert "branch or tag name refs/heads/<withheld>-work" in places


@pytest.mark.parametrize("text", ["ZQX_TEAM = 1", "zqx2 notes", "file zqx_policy.md", "(zqx)"])
def test_a_short_term_counts_next_to_underscores_digits_and_punctuation(tmp_path, text):
    repo = _repo(tmp_path, {"a.txt": text + "\n"})
    assert "file a.txt, line 1" in _where(conf.scan_repository(repo, ("zqx",)))


@pytest.mark.parametrize("text", ["azqx", "zqxb", "the zqxing method"])
def test_a_short_term_inside_a_longer_word_is_not_a_match(tmp_path, text):
    assert conf.scan_repository(_repo(tmp_path, {"a.txt": text + "\n"}), ("zqx",)) == []


def test_the_pre_commit_hook_checks_the_committer_on_its_own(tmp_path):
    repo = _repo(tmp_path)
    _with_hooks(repo)
    (repo / "b.txt").write_text("harmless\n")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "WMJ_PYTHON": str(ROOT / ".venv" / "bin" / "python"),
           conf.TERMS_ENV: TERM, "GIT_COMMITTER_EMAIL": f"ops@{TERM}.example"}  # the author stays clean
    _git(repo, "add", "-A")
    result = subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "second"], capture_output=True, text=True,
                            env=env, check=False)
    assert result.returncode != 0 and "committer name or email" in result.stderr


def test_stashes_and_staged_files_are_not_called_leftovers(tmp_path):
    repo = _repo(tmp_path)
    (repo / "a.txt").write_text(f"{TERM}\n")
    _git(repo, "stash", "-q")  # a stash: kept by refs/stash, not a leftover
    (repo / "c.txt").write_text(f"{TERM} too\n")
    _git(repo, "add", "c.txt")  # staged: kept by the index
    report = conf.format_report(conf.scan_repository(repo, (TERM,)))
    assert conf.UNREACHABLE not in report and conf.CLEANUP not in report


def test_an_amended_away_commit_is_marked_as_kept_by_the_reflog_with_the_stash_warning(tmp_path):
    repo = _repo(tmp_path, {"a.txt": f"{TERM}\n"})
    (repo / "a.txt").write_text("clean\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--amend", "-m", "first")
    report = conf.format_report(conf.scan_repository(repo, (TERM,)))
    assert conf.REFLOG_ONLY in report and conf.CLEANUP_REFLOG in report and "deletes every stash" in report
    subprocess.run(["sh", "-c", conf.CLEANUP_REFLOG], cwd=repo, check=True, capture_output=True)
    assert conf.scan_repository(repo, (TERM,)) == []


def test_a_merged_tags_signature_inside_a_commit_is_not_read_as_words():
    commit = (b"tree 0123\nauthor A <a@x> 1 +0000\nmergetag object 4567\n type commit\n tag v1\n \n release\n"
              b" -----BEGIN PGP SIGNATURE-----\n zorbaquix\n -----END PGP SIGNATURE-----\n\nmerge it\n")
    text = conf.readable_text("commit", commit)
    assert "merge it" in text and "release" in text and TERM not in text


def test_a_staged_symlinks_name_is_scanned_before_any_tree_exists(tmp_path):
    repo = _repo(tmp_path)
    (repo / f"{TERM}-link").symlink_to("a.txt")
    _git(repo, "add", "-A")  # staged only: no tree object holds the name yet
    assert "file name <withheld>-link" in _where(conf.scan_repository(repo, (TERM,)))


def test_the_startup_gates_require_the_merge_hook_too(tmp_path, monkeypatch):
    from wmj.harness import run

    monkeypatch.delenv(conf.TERMS_ENV, raising=False)
    repo = _repo(tmp_path)
    _with_hooks(repo)
    (repo / ".githooks" / "pre-merge-commit").unlink()
    with pytest.raises(run.RunCommandError, match="pre-merge-commit"):
        run.startup_gates(repo)


# ---- review of P6-C02a, pass 3 ----------------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["parent 5d5cdfa7fad01b2c3d4e5f60718293a4b5c6d7e8f", "see commit 3dfa9e1",
                                  'colour = "#cdfa00"', "ids: 24dfa2"])
def test_a_short_term_of_hex_letters_never_matches_inside_a_hash_or_colour_code(tmp_path, text):
    repo = _repo(tmp_path, {"a.txt": text + "\n"})
    assert not [p for p in _where(conf.scan_repository(repo, ("dfa",))) if p.startswith("file ")]


def test_commit_and_tag_hash_headers_are_not_read_as_words():
    commit = (b"tree 5d5cdfa7fad01b2c3d4e5f60718293a4b5c6d7e8\nparent abcdfa7fad01b2c3d4e5f60718293a4b5c6d7e80\n"
              b"author A <a@x> 1 +0000\n\nfix the dfa parser\n")
    text = conf.readable_text("commit", commit)
    assert "5d5cdfa" not in text and "parent" not in text and "fix the dfa parser" in text


def test_a_short_term_still_counts_beside_a_short_number_or_underscore(tmp_path):
    repo = _repo(tmp_path, {"a.txt": "DFA_TEAM = 1\n", "b.txt": "dfa2 notes\n"})
    places = _where(conf.scan_repository(repo, ("dfa",)))
    assert "file a.txt, line 1" in places and "file b.txt, line 1" in places


@pytest.mark.parametrize("terms, name, shown", [
    (("zorba", "zorbaquix"), "zorbaquix.md", "<withheld>.md"),
    (("zorba", "zorba quix"), "zorba-quix-notes.md", "<withheld>-notes.md"),
    (("quix", "zorba quix"), "a-zorba_quix.md", "a-<withheld>.md"),
])
def test_overlapping_terms_never_leave_part_of_the_longer_one_showing(terms, name, shown):
    assert conf.withhold(name, terms) == shown


def test_a_name_the_patterns_cannot_mask_is_withheld_whole():
    assert conf.withhold("docs/Zorba\u00df.md", ("zorbass",)) == conf.WITHHELD  # ß folds to ss; the regex does not


def test_an_internal_hostname_in_a_name_is_withheld_too():
    assert conf.withhold("notes-wiki.example." + "corp.md", ()) == "<withheld>.md"  # the whole dotted host name


def test_a_hooks_path_holding_a_term_is_withheld_from_the_gate_message(tmp_path, monkeypatch):
    from wmj.harness import run

    monkeypatch.setenv(conf.TERMS_ENV, TERM)
    repo = _repo(tmp_path)
    _git(repo, "config", "core.hooksPath", f"/opt/{TERM}/hooks")
    with pytest.raises(run.RunCommandError) as caught:
        run.startup_gates(repo)
    assert "core.hooksPath is /opt/<withheld>/hooks" in str(caught.value) and TERM not in str(caught.value).lower()


def test_an_error_message_holding_a_term_is_withheld(tmp_path, monkeypatch):
    monkeypatch.setenv(conf.TERMS_ENV, TERM)
    message = conf.safe_message(f"fatal: bad object refs/heads/{TERM}", tmp_path)
    assert message == "fatal: bad object refs/heads/<withheld>"


def test_an_error_message_is_withheld_whole_when_the_terms_cannot_be_read(tmp_path, monkeypatch):
    monkeypatch.setenv(conf.TERMS_ENV, "ok;ab")  # unusable: too short
    assert "withheld" in conf.safe_message(f"fatal: {TERM}", tmp_path) and TERM not in conf.safe_message(f"x {TERM}", tmp_path)


def test_a_term_written_with_a_hyphen_also_finds_it_with_a_space(tmp_path):
    repo = _repo(tmp_path, {"a.txt": "the Zorba Quix group\n"})
    assert "file a.txt, line 1" in _where(conf.scan_repository(repo, ("zorba-quix",)))


def test_two_neighbouring_file_names_in_a_tree_never_make_one_term():
    tree = b"100644 zorba\0" + b"\x01" * 20 + b"100644 quix\0" + b"\x02" * 20
    assert conf._found(conf.readable_text("tree", tree), ("zorba quix",)) == []


# ---- review of P6-C02a, pass 4 ----------------------------------------------------------------------------------


@pytest.mark.parametrize("term, text", [("104233", "cost centre 104233"), ("e104233", "staff id E104233"),
                                        ("ab1234", "system AB1234"), ("dfa", "ask in #dfa"),
                                        ("dfa", "(#dfa-team)"), ("facade", "see #facade"),
                                        ("decade2030", "the Decade2030 programme"), ("zorba cafe01", "zorba cafe01"),
                                        ("facade", "the facade project")])
def test_a_term_that_is_a_whole_hex_looking_token_is_still_found(tmp_path, term, text):
    repo = _repo(tmp_path, {"a.txt": text + "\n"}, message=text)
    places = _where(conf.scan_repository(repo, (term,)))
    assert "file a.txt, line 1" in places and any(p.startswith("commit message") for p in places)


def test_a_short_term_inside_a_hash_matches_nowhere_at_all(tmp_path):
    text = "fixes 5d5cdfa7fad01b2c3d4e5f60718293a4b5c6d7e8 and 3dfa9e1"
    repo = _repo(tmp_path, {"a.txt": text + "\n"}, message=text)
    assert conf.scan_repository(repo, ("dfa",)) == []  # not in the file, the message, the commit object or the tree


@pytest.mark.parametrize("term, text", [("zorba's", "Zorba\u2019s risk team"), ("zorba-quix", "Zorba\u2011Quix"),
                                        ("zorba quix", "Zorba \u2013 Quix"), ("zorba quix", "Zorba\u00a0Quix")])
def test_curly_apostrophes_unicode_dashes_and_hard_spaces_are_matched(tmp_path, term, text):
    repo = _repo(tmp_path, {"a.txt": text + "\n"})
    assert "file a.txt, line 1" in _where(conf.scan_repository(repo, (term,)))
    assert conf.WITHHELD in conf.withhold(f"x-{text}.md", (conf._fold(term),))


def test_a_fault_inside_a_hook_never_prints_a_term(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path)
    monkeypatch.chdir(repo)
    monkeypatch.setenv(conf.TERMS_ENV, TERM)

    def broken(*_args, **_kwargs):
        raise RuntimeError(f"bad object refs/heads/{TERM}")

    monkeypatch.setattr(conf, "scan_repository", broken)
    assert conf.main(["pre-commit"]) == 1
    err = capsys.readouterr().err
    assert "refs/heads/<withheld>" in err and TERM not in err.lower()


def test_an_unusable_term_still_explains_itself(tmp_path, monkeypatch):
    monkeypatch.setenv(conf.TERMS_ENV, f"{TERM};ai")
    message = conf.safe_message("anything", tmp_path)
    assert "shorter than 3 characters" in message and TERM not in message.lower()


def test_an_inline_comment_is_not_part_of_the_term(tmp_path, monkeypatch):
    monkeypatch.setenv(conf.TERMS_ENV, f"{TERM}   # the employer\nalphaterm # a team")
    assert conf.load_terms(tmp_path / "absent.txt") == ("alphaterm", TERM)


@pytest.mark.parametrize("bad", ["---", "_._", "- - -"])
def test_a_term_with_no_letter_or_digit_is_refused(tmp_path, monkeypatch, bad):
    monkeypatch.setenv(conf.TERMS_ENV, f"{TERM};{bad}")
    with pytest.raises(conf.ConfidentialityError):
        conf.load_terms(tmp_path / "absent.txt")


# ---- review of P6-C02a, pass 5 ----------------------------------------------------------------------------------


@pytest.mark.parametrize("value, expected", [
    ("Qwvm Plxt; #qwv-chan; Vrrk Zzq; Third Name", ("#qwv-chan", "qwvm plxt", "third name", "vrrk zzq")),
    ("#qwv-chan;Qwvm Plxt;Vrrk", ("#qwv-chan", "qwvm plxt", "vrrk")),
    ("Qwvm Plxt;Desk #4;Vrrk Zzq", ("desk #4", "qwvm plxt", "vrrk zzq")),
    ("Qwvm Plxt # employer; Vrrk Zzq; Jorpl", ("jorpl", "qwvm plxt", "vrrk zzq")),
    ("# a comment line; with semicolons\nQwvm Plxt", ("qwvm plxt",)),
])
def test_a_hash_mark_never_swallows_the_terms_after_it(tmp_path, monkeypatch, value, expected):
    monkeypatch.setenv(conf.TERMS_ENV, value)
    assert conf.load_terms(tmp_path / "absent.txt") == expected


def test_a_channel_name_term_is_found(tmp_path):
    repo = _repo(tmp_path, {"a.txt": "ask in #qwv-chan please\n"})
    assert "file a.txt, line 1" in _where(conf.scan_repository(repo, ("#qwv-chan",)))


# ---- review of P6-C02a, pass 6 (minors) ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["\u201cBlorvex;Snargle\u201d", "\u2018Blorvex\u2019;`Snargle`", "Blorvex\uff1bSnargle"])
def test_curly_quotes_backticks_and_full_width_semicolons_are_handled(tmp_path, monkeypatch, value):
    monkeypatch.setenv(conf.TERMS_ENV, value)
    assert conf.load_terms(tmp_path / "absent.txt") == ("blorvex", "snargle")


def test_a_dotted_short_form_is_a_short_term_matched_as_a_whole_word(tmp_path):
    repo = _repo(tmp_path, {"a.txt": "subsample_pairs\n", "b.txt": "the U.B.S. office\n"})
    places = _where(conf.scan_repository(repo, ("u.b.s.",)))
    assert "file b.txt, line 1" in places and "file a.txt, line 1" not in places


def test_an_exported_git_dir_never_redirects_the_scan_to_another_repository(tmp_path, monkeypatch):
    clean = _repo(tmp_path / "one")
    dirty = _repo(tmp_path / "two", {"a.txt": f"{TERM}\n"})
    monkeypatch.setenv("GIT_DIR", str(clean / ".git"))  # as a git hook, or a stray shell setting, would leave it
    assert "file a.txt, line 1" in _where(conf.scan_repository(dirty, (TERM,)))
