"""TC-NF4-04: the pre-push hook, the third layer of the confidentiality check (NF-4; P6-C02d, A49 item 7(c)).

In plain words: the commit hooks can be skipped (`git commit --no-verify`, a rebase, a cherry-pick). So before
anything leaves this machine, `.githooks/pre-push` searches what is being pushed: every commit in each pushed
range, its message, its author and committer, and every file in its tree. These tests build a throwaway remote
and a throwaway clone of it in a temporary folder, switch the hooks on there, make commits with the commit hooks
bypassed, and push. They check that:
- a term in a file stops the push, naming the commit and the file;
- a term only in a commit message stops the push, naming the message;
- a term in an earlier commit of a push of several is found, even when the last commit removed it;
- a clean push goes through, and deleting a branch pushes nothing to search;
- with no term configured the hook refuses, because a scan with nothing to look for always says clean.
- a commit another remote already holds is still searched when pushed to origin (only origin's own tracking
  refs say what origin has);
- a tag that points at a file or a folder (a blob or a tree, directly or through other tags) is refused,
  naming the tag, because the hook searches commits and publishes only tags on commits; a clean annotated
  tag on a commit goes through;
- a pushed line whose local side holds spaces (`HEAD@{1 second ago}`) is read correctly.

The term, "zorbaquix", is invented. It is loaded through `WMJ_CONFIDENTIALITY_TERMS` in each push's own
subprocess environment only, and no report may print it.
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


def _env(terms):
    """The push's environment: this checkout's code and Python, and the terms given (None: no term at all)."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "WMJ_PYTHON": str(ROOT / ".venv" / "bin" / "python")}
    env.pop(conf.TERMS_ENV, None)
    if terms is not None:
        env[conf.TERMS_ENV] = terms
    return env


def _clone(tmp_path):
    """A throwaway bare remote holding one clean commit on `main`, and a clone of it with the hooks switched on."""
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True, capture_output=True)
    seed = tmp_path / "seed"
    _init_repo(seed)
    (seed / "a.txt").write_text("nothing to see\n")
    _git(seed, "add", "-A")
    _git(seed, "commit", "-q", "-m", "first")
    _git(seed, "push", "-q", str(remote), "HEAD:refs/heads/main")
    work = tmp_path / "work"
    subprocess.run(["git", "clone", "-q", "-b", "main", str(remote), str(work)], check=True, capture_output=True)
    _git(work, "config", "user.email", "t@example.com")
    _git(work, "config", "user.name", "t")
    shutil.copytree(ROOT / ".githooks", work / ".githooks")
    for hook in (work / ".githooks").iterdir():
        hook.chmod(hook.stat().st_mode | stat.S_IXUSR)
    _git(work, "config", "core.hooksPath", ".githooks")  # the documented one-time setup
    return remote, work


def _commit(work, files, message):
    """A local commit made with the commit hooks bypassed, so only the push hook stands in the way."""
    for name, text in files.items():
        path = work / name
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    _git(work, "add", "-A", "--", *files)
    _git(work, "commit", "-q", "--no-verify", "-m", message)
    return _git(work, "rev-parse", "HEAD").strip()


def _push(work, terms, *refspec):
    return subprocess.run(["git", "-C", str(work), "push", "-q", "origin", *(refspec or ("HEAD:main",))],
                          capture_output=True, text=True, env=_env(terms), check=False)


def _remote_main(remote):
    return _git(remote, "rev-parse", "main").strip()


# ---- TC-NF4-04: plant and detect, at push time ------------------------------------------------------------------


def test_tc_nf4_04_a_term_in_a_file_stops_the_push_naming_the_commit_and_the_file(tmp_path):
    remote, work = _clone(tmp_path)
    before = _remote_main(remote)
    sha = _commit(work, {"notes/b.txt": f"we met the {TERM} team\n"}, "second")
    result = _push(work, TERM)
    assert result.returncode != 0
    assert f"commit {sha[:12]}, file notes/b.txt, line 1" in result.stderr
    assert TERM not in result.stderr.lower()
    assert _remote_main(remote) == before  # nothing reached the remote


def test_tc_nf4_04_a_term_only_in_a_commit_message_stops_the_push_naming_the_message(tmp_path):
    remote, work = _clone(tmp_path)
    before = _remote_main(remote)
    sha = _commit(work, {"b.txt": "harmless\n"}, f"thanks to {TERM} for the idea")
    result = _push(work, TERM)
    assert result.returncode != 0
    assert f"message of commit {sha[:12]}" in result.stderr
    assert "file b.txt" not in result.stderr  # the file is clean: only the message is named
    assert TERM not in result.stderr.lower()
    assert _remote_main(remote) == before


def test_tc_nf4_04_a_clean_push_goes_through(tmp_path):
    remote, work = _clone(tmp_path)
    sha = _commit(work, {"b.txt": "harmless\n"}, "second")
    result = _push(work, TERM)
    assert result.returncode == 0, result.stderr
    assert "clean against 1 private term(s)" in result.stderr
    assert _remote_main(remote) == sha


def test_tc_nf4_04_with_no_term_configured_the_push_is_refused(tmp_path):
    remote, work = _clone(tmp_path)
    before = _remote_main(remote)
    _commit(work, {"b.txt": "harmless\n"}, "second")
    result = _push(work, None)
    assert result.returncode != 0 and "no confidentiality terms configured" in result.stderr
    assert _remote_main(remote) == before


def test_an_empty_terms_setting_is_no_term_either(tmp_path):
    _remote, work = _clone(tmp_path)
    _commit(work, {"b.txt": "harmless\n"}, "second")
    result = _push(work, " ; ;")
    assert result.returncode != 0 and "no confidentiality terms configured" in result.stderr


# ---- every commit of a push of several, not only the last ---------------------------------------------------------


def test_a_term_in_an_earlier_commit_is_found_even_when_the_last_commit_removed_it(tmp_path):
    remote, work = _clone(tmp_path)
    before = _remote_main(remote)
    first = _commit(work, {"b.txt": f"draft mentioning {TERM}\n"}, "second")
    _commit(work, {"b.txt": "cleaned\n"}, "third")
    result = _push(work, TERM)
    assert result.returncode != 0
    assert f"commit {first[:12]}, file b.txt, line 1" in result.stderr
    assert _remote_main(remote) == before


def test_a_term_in_an_earlier_commits_message_is_found_in_a_push_of_several(tmp_path):
    _remote, work = _clone(tmp_path)
    first = _commit(work, {"b.txt": "harmless\n"}, f"credit to {TERM}")
    _commit(work, {"c.txt": "harmless too\n"}, "third")
    result = _push(work, TERM)
    assert result.returncode != 0 and f"message of commit {first[:12]}" in result.stderr


def test_a_term_in_the_author_name_of_a_pushed_commit_is_found(tmp_path):
    _remote, work = _clone(tmp_path)
    (work / "b.txt").write_text("harmless\n")
    _git(work, "add", "b.txt")
    _git(work, "commit", "-q", "--no-verify", "--author", f"A {TERM} <a@example.com>", "-m", "second")
    sha = _git(work, "rev-parse", "HEAD").strip()
    result = _push(work, TERM)
    assert result.returncode != 0 and f"header (author, committer or merged tag) of commit {sha[:12]}" in result.stderr
    assert TERM not in result.stderr.lower()


def test_a_term_in_a_file_name_is_found_and_withheld(tmp_path):
    _remote, work = _clone(tmp_path)
    sha = _commit(work, {f"docs/{TERM}-notes.txt": "harmless\n"}, "second")
    result = _push(work, TERM)
    assert result.returncode != 0
    assert f"commit {sha[:12]}, file name docs/{conf.WITHHELD}-notes.txt" in result.stderr
    assert TERM not in result.stderr.lower()


# ---- what each pushed range is ----------------------------------------------------------------------------------


def test_a_new_branch_is_searched_from_where_it_leaves_what_the_remote_already_has(tmp_path):
    _remote, work = _clone(tmp_path)
    _git(work, "checkout", "-q", "-b", "side")
    sha = _commit(work, {"b.txt": f"about {TERM}\n"}, "on a new branch")
    result = _push(work, TERM, "side")
    assert result.returncode != 0 and f"commit {sha[:12]}, file b.txt" in result.stderr


def test_commits_already_on_the_remote_are_not_searched_again(tmp_path):
    remote, work = _clone(tmp_path)
    _commit(work, {"b.txt": "harmless\n"}, f"credit to {TERM}")
    _git(work, "push", "-q", "--no-verify", "origin", "HEAD:main")  # already public, past the hook
    clean = _commit(work, {"c.txt": "harmless too\n"}, "third")
    result = _push(work, TERM)  # an update: only what follows the remote's tip is pushed
    assert result.returncode == 0, result.stderr
    assert _remote_main(remote) == clean
    _git(work, "checkout", "-q", "-b", "side")
    side = _commit(work, {"d.txt": "harmless\n"}, "side work")
    result = _push(work, TERM, "side")  # a new branch: only what no ref of origin already holds
    assert result.returncode == 0, result.stderr
    assert _git(remote, "rev-parse", "side").strip() == side


def test_a_file_already_on_the_remote_is_searched_again_while_a_pushed_tree_still_holds_it(tmp_path):
    _remote, work = _clone(tmp_path)
    _commit(work, {"b.txt": f"about {TERM}\n"}, "second")
    _git(work, "push", "-q", "--no-verify", "origin", "HEAD:main")  # already public, past the hook
    sha = _commit(work, {"c.txt": "harmless\n"}, "third")
    result = _push(work, TERM)  # every pushed commit is searched whole: its tree still holds the file
    assert result.returncode != 0 and f"commit {sha[:12]}, file b.txt, line 1" in result.stderr


def test_deleting_a_branch_pushes_nothing_to_search(tmp_path):
    remote, work = _clone(tmp_path)
    _git(work, "checkout", "-q", "-b", "side")
    _commit(work, {"b.txt": "harmless\n"}, "side work")
    assert _push(work, TERM, "side").returncode == 0
    result = _push(work, TERM, ":side")
    assert result.returncode == 0, result.stderr
    assert _git(remote, "branch", "--list", "side").strip() == ""


def test_a_term_in_an_annotated_tags_message_is_found(tmp_path):
    _remote, work = _clone(tmp_path)
    _git(work, "tag", "-a", "v1", "-m", f"release for {TERM}")
    tag = _git(work, "rev-parse", "v1").strip()
    result = _push(work, TERM, "refs/tags/v1")
    assert result.returncode != 0 and f"message of tag {tag[:12]}" in result.stderr


def test_a_term_in_the_name_of_the_pushed_branch_is_found_and_withheld(tmp_path):
    _remote, work = _clone(tmp_path)
    result = _push(work, TERM, f"HEAD:refs/heads/{TERM}-work")
    assert result.returncode != 0 and "the pushed ref name" in result.stderr
    assert TERM not in result.stderr.lower()


def test_a_push_to_a_bare_url_with_no_remote_tracking_refs_searches_the_whole_history(tmp_path):
    _remote, work = _clone(tmp_path)
    old = _commit(work, {"b.txt": "harmless\n"}, f"credit to {TERM}")
    _git(work, "push", "-q", "--no-verify", "origin", "HEAD:main")  # on origin, past the hook
    other = tmp_path / "other.git"
    subprocess.run(["git", "init", "-q", "--bare", str(other)], check=True, capture_output=True)
    result = subprocess.run(["git", "-C", str(work), "push", "-q", str(other), "HEAD:refs/heads/main"],
                            capture_output=True, text=True, env=_env(TERM), check=False)
    assert result.returncode != 0 and f"message of commit {old[:12]}" in result.stderr  # origin's refs say
    # nothing about what another remote holds


def test_a_commit_another_remote_already_holds_is_still_searched_when_pushed_to_origin(tmp_path):
    """Two remotes. The commit holding the term is already on remote B, and this clone has fetched it, so
    `refs/remotes/B/main` holds it. Pushing it to origin as a new branch must still search it: only origin's own
    tracking refs say what origin already has (review of P6-C02d, pass 1, B-3)."""
    _remote, work = _clone(tmp_path)
    other = tmp_path / "b.git"
    subprocess.run(["git", "init", "-q", "--bare", str(other)], check=True, capture_output=True)
    _git(work, "remote", "add", "B", str(other))
    sha = _commit(work, {"b.txt": f"about {TERM}\n"}, "second")
    _git(work, "push", "-q", "--no-verify", "B", "HEAD:refs/heads/main")  # on B, past the hook
    _git(work, "fetch", "-q", "B")
    assert _git(work, "rev-parse", "refs/remotes/B/main").strip() == sha
    result = _push(work, TERM, "HEAD:refs/heads/side")
    assert result.returncode != 0 and f"commit {sha[:12]}, file b.txt, line 1" in result.stderr


# ---- a tag on a file or a folder: refused, never pushed unsearched ----------------------------------------------


def _tag_on(work, how):
    """A tag pointing at something that is not a commit: a file's blob or a folder's tree, directly or by a chain."""
    blob = _git(work, "rev-parse", "HEAD:a.txt").strip()
    if how == "lightweight-on-a-blob":
        _git(work, "tag", "t", blob)
    elif how == "annotated-on-a-blob":
        _git(work, "tag", "-a", "t", "-m", "a file", blob)
    elif how == "annotated-on-a-tree":
        _git(work, "tag", "-a", "t", "-m", "a folder", "HEAD^{tree}")
    else:  # an annotated tag on an annotated tag on a blob
        _git(work, "tag", "-a", "inner", "-m", "a file", blob)
        _git(work, "tag", "-a", "t", "-m", "a tag of a tag", "inner")
    return "refs/tags/t"


@pytest.mark.parametrize("how", ["lightweight-on-a-blob", "annotated-on-a-blob", "annotated-on-a-tree",
                                 "a-chain-of-tags-to-a-blob"])
def test_a_tag_on_a_file_or_a_folder_is_refused_naming_the_tag(tmp_path, how):
    """The hook searches commits; a tag on a blob or a tree would publish content it never searched, so it is
    refused, naming the tag, never pushed (review of P6-C02d, pass 1, B-2)."""
    remote, work = _clone(tmp_path)
    ref = _tag_on(work, how)
    result = _push(work, TERM, ref)
    assert result.returncode != 0
    assert "refused" in result.stderr and f"the pushed ref {ref}" in result.stderr, result.stderr
    assert "only tags on commits" in result.stderr, result.stderr
    assert _git(remote, "tag", "--list").strip() == ""  # nothing reached the remote


def test_a_tag_on_a_file_whose_name_holds_the_term_is_refused_with_the_name_withheld(tmp_path):
    _remote, work = _clone(tmp_path)
    _git(work, "tag", f"{TERM}-v1", _git(work, "rev-parse", "HEAD:a.txt").strip())
    result = _push(work, TERM, f"refs/tags/{TERM}-v1")
    assert result.returncode != 0 and "only tags on commits" in result.stderr
    assert f"refs/tags/{conf.WITHHELD}-v1" in result.stderr and TERM not in result.stderr.lower()


def test_a_clean_annotated_tag_on_a_commit_still_goes_through(tmp_path):
    remote, work = _clone(tmp_path)
    _git(work, "tag", "-a", "v1", "-m", "a clean release")
    result = _push(work, TERM, "refs/tags/v1")
    assert result.returncode == 0, result.stderr
    assert _git(remote, "rev-parse", "v1").strip() == _git(work, "rev-parse", "v1").strip()


# ---- review of P6-C02d, pass 2, B2-4: a quoted signature marker hides nothing ------------------------------------


@pytest.mark.parametrize("message", [f"subject\n\n-----BEGIN PGP SIGNATURE-----\nthanks to {TERM}",
                                     f"subject\n\ngpgsig quoted\n {TERM} on the next line"],
                         ids=["a-quoted-begin-marker", "a-line-starting-gpgsig"])
def test_a_term_after_a_quoted_signature_marker_in_a_commit_message_stops_the_push(tmp_path, message):
    remote, work = _clone(tmp_path)
    before = _remote_main(remote)
    sha = _commit(work, {"b.txt": "harmless\n"}, message)
    result = _push(work, TERM)
    assert result.returncode != 0 and f"message of commit {sha[:12]}" in result.stderr, result.stderr
    assert TERM not in result.stderr.lower()
    assert _remote_main(remote) == before


def test_a_term_after_a_quoted_signature_marker_in_a_tag_message_stops_the_push(tmp_path):
    remote, work = _clone(tmp_path)
    _git(work, "tag", "-a", "v1", "-m", f"release\n-----BEGIN PGP SIGNATURE-----\nthanks to {TERM}")
    tag = _git(work, "rev-parse", "v1").strip()
    result = _push(work, TERM, "refs/tags/v1")
    assert result.returncode != 0 and f"message of tag {tag[:12]}" in result.stderr, result.stderr
    assert _git(remote, "tag", "--list").strip() == ""


def _hand_built(work, kind, text):
    """An object written as given (`git hash-object -w`): a signed commit or tag, built by hand so no signing key is
    needed. The "signature" holds the term: a signature is not words, so it must not be searched."""
    result = subprocess.run(["git", "-C", str(work), "hash-object", "-t", kind, "-w", "--stdin"], input=text.encode(),
                            capture_output=True, check=True)
    return result.stdout.decode().strip()


SIGNATURE = f"-----BEGIN PGP SIGNATURE-----\n\niQEz{TERM}AAAA\n=abcd\n-----END PGP SIGNATURE-----\n"


def test_a_term_in_a_merged_tag_is_located_as_the_header_never_as_the_author(tmp_path):
    """Review of P6-C02d, pass 3, 3B-2: a merge of an annotated tag carries the whole tag in its header (`mergetag`,
    each line indented by one space). A term in that tag's message is found, and the place named must say so
    truthfully (the header, which holds the author, the committer and any merged tag), never just "author or
    committer". Built by hand so no signing key is needed; the author and committer are clean."""
    remote, work = _clone(tmp_path)
    head = _git(work, "rev-parse", "HEAD").strip()
    tree = _git(work, "rev-parse", "HEAD^{tree}").strip()
    tag = f"object {head}\ntype commit\ntag v1\ntagger t <t@example.com> 1700000000 +0000\n\nmerged for {TERM}\n"
    merged = "".join(" " + line + "\n" for line in tag.splitlines())[1:]  # git's continuation lines
    sha = _hand_built(work, "commit", f"tree {tree}\nparent {head}\nauthor t <t@example.com> 1700000000 +0000\n"
                                       f"committer t <t@example.com> 1700000000 +0000\nmergetag {merged}\n"
                                       "merge tag v1\n")
    result = _push(work, TERM, f"{sha}:refs/heads/main")
    assert result.returncode != 0, result.stderr
    assert f"header (author, committer or merged tag) of commit {sha[:12]}" in result.stderr, result.stderr
    assert "author or committer of commit" not in result.stderr and TERM not in result.stderr.lower()
    assert _remote_main(remote) == head


def test_a_clean_signed_commit_goes_through_and_its_signature_is_not_searched(tmp_path):
    remote, work = _clone(tmp_path)
    head = _git(work, "rev-parse", "HEAD").strip()
    tree = _git(work, "rev-parse", "HEAD^{tree}").strip()
    signed = "".join(" " + line + "\n" for line in SIGNATURE.splitlines())[1:]  # git's continuation lines
    sha = _hand_built(work, "commit", f"tree {tree}\nparent {head}\nauthor t <t@example.com> 1700000000 +0000\n"
                                       f"committer t <t@example.com> 1700000000 +0000\ngpgsig {signed}\n"
                                       "a clean signed commit\n")
    result = _push(work, TERM, f"{sha}:refs/heads/main")
    assert result.returncode == 0, result.stderr
    assert _remote_main(remote) == sha


def test_a_clean_signed_tag_goes_through_and_its_signature_is_not_searched(tmp_path):
    remote, work = _clone(tmp_path)
    head = _git(work, "rev-parse", "HEAD").strip()
    sha = _hand_built(work, "tag", f"object {head}\ntype commit\ntag v1\ntagger t <t@example.com> 1700000000 +0000\n"
                                    f"\na clean signed release\n{SIGNATURE}")
    _git(work, "update-ref", "refs/tags/v1", sha)
    result = _push(work, TERM, "refs/tags/v1")
    assert result.returncode == 0, result.stderr
    assert _git(remote, "rev-parse", "v1").strip() == sha


def test_the_hook_reads_a_local_ref_that_holds_spaces():
    """git writes the local side as given on the command line, so `git push origin 'HEAD@{1 second ago}:old'` gives
    a local ref with spaces; the line is read from the right, where the three other fields cannot hold one (review
    of P6-C02d, pass 1, B-4)."""
    sha, zeros = "a" * 40, "0" * 40
    assert conf.pushed_updates(f"HEAD@{{1 second ago}} {sha} refs/heads/old {zeros}\n") == [
        ("HEAD@{1 second ago}", sha, "refs/heads/old", zeros)]
    for bad in (f"{sha} refs/heads/old {zeros}\n", f"x {sha} refs/heads/old\n", f"x {sha} refs/heads/o ld {zeros}\n"):
        with pytest.raises(conf.ConfidentialityError):
            conf.pushed_updates(bad)


# ---- wiring ---------------------------------------------------------------------------------------------------------


def test_hook_input_that_is_not_what_git_sends_stops_the_push(tmp_path):
    _remote, work = _clone(tmp_path)
    result = subprocess.run(
        [str(ROOT / ".venv" / "bin" / "python"), "-m", "wmj.harness.confidentiality", "pre-push", "origin",
         str(tmp_path / "remote.git")],
        input="refs/heads/main only-three fields\n", cwd=work, capture_output=True, text=True, env=_env(TERM),
        check=False,
    )
    assert result.returncode == 1 and "the push is stopped" in result.stderr


def test_the_pre_push_hook_is_committed_executable_and_calls_the_shared_scanner():
    mode = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-s", ".githooks/pre-push"],
                          capture_output=True, text=True, check=True).stdout.split()
    assert mode and mode[0] == "100755"  # git keeps the executable bit, so a fresh clone can run it
    text = (ROOT / ".githooks" / "pre-push").read_text(encoding="utf-8")
    assert "# In plain words:" in text
    assert "-m wmj.harness.confidentiality pre-push" in text  # the one scanner, never a second copy


def test_the_startup_gates_require_the_pre_push_hook_too(tmp_path, monkeypatch):
    from wmj.harness import run

    monkeypatch.delenv(conf.TERMS_ENV, raising=False)
    _remote, work = _clone(tmp_path)
    assert "pre-push" in run.HOOKS
    run.startup_gates(work)
    (work / ".githooks" / "pre-push").unlink()
    with pytest.raises(run.RunCommandError, match="pre-push"):
        run.startup_gates(work)
