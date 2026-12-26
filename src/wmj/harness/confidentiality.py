"""wmj.harness.confidentiality — the NF-4 scan: nothing from the author's professional context in a public repo.

In plain words: the repository is public from its first commit, so a forbidden word (an employer's name, an
internal team's name) must never reach it. This module searches three places:
1. every tracked file, as it is now;
2. every commit message, including those only the reflog remembers;
3. every object git still holds, read with `git cat-file --batch-all-objects --batch`. That reaches history that
   was amended away or left on a deleted branch, because git keeps those objects until it prunes them.

It searches for two kinds of thing:
- the owner's private terms;
- a few generic shapes that are safe to keep in the code, such as an internal-network hostname.

The private terms are never committed. They come from a git-ignored file, `confidentiality_terms.local.txt`
beside this module, and from the environment variable `WMJ_CONFIDENTIALITY_TERMS` (one term per line), which
the owner keeps in a private cloud-environment setting, so nothing depends on one machine. A report names
where a match is, never the matching text, so the report itself cannot leak the term.

The same scan runs in two places (cross-cutting, "Confidentiality Scan (NF-4)"):
- the commit hooks in `.githooks/`, which refuse to run with no term configured, because a scan with nothing
  to look for would always say "clean";
- the startup gates of `wmj run` and `wmj verify` (`harness.run`), which repeat it whether or not the hooks
  were ever switched on.

**What it cannot do (disclosed in the spec):** an object git has already pruned cannot be scanned. A commit made
outside a hook-running checkout (a web edit, `--no-verify`) is caught only at the next `wmj run`. A term that was
pushed and then removed was published for that window; no local scan can take that back.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from wmj.errors import WmjError

TERMS_ENV = "WMJ_CONFIDENTIALITY_TERMS"
LOCAL_TERMS = Path("src/wmj/harness/confidentiality_terms.local.txt")  # relative to the repository root
TEMPLATE = Path("src/wmj/harness/confidentiality_terms.example.txt")
MIN_TERM_LENGTH = 3
OBJECTS_COMMAND = ("cat-file", "--batch-all-objects", "--batch")  # `--batch-check` prints no content at all
TERM = "a configured term"
HOSTNAME = "an internal-network hostname"
# Generic shapes, safe to commit. `*.internal` is left out: it matches ordinary Python module paths.
STRUCTURAL = re.compile(r"\b[a-z0-9-]+\.(?:corp|intranet|lan)\b", re.IGNORECASE)
NO_TERMS = (
    "no confidentiality terms configured — copy src/wmj/harness/confidentiality_terms.example.txt to "
    "confidentiality_terms.local.txt beside it and add your terms, or set WMJ_CONFIDENTIALITY_TERMS (one per line) "
    "in your private environment settings; a scan with nothing to look for would always say clean (NF-4)"
)


class ConfidentialityError(WmjError):
    """The scan could not run as specified (git failed, or a configured term is unusable)."""


@dataclass(frozen=True)
class Match:
    where: str  # e.g. "file docs/x.md, line 3", "commit message 1a2b3c4d5e6f", "object 1a2b3c4d5e6f (blob)"
    kind: str  # TERM or HOSTNAME: what was found, never the text itself


def _clean(lines: list[str], source: str) -> list[str]:
    terms = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if len(line) < MIN_TERM_LENGTH:
            raise ConfidentialityError(
                f"a term in {source} is shorter than {MIN_TERM_LENGTH} characters; it must be at least "
                f"{MIN_TERM_LENGTH}, or it would match almost everything"
            )
        terms.append(line.casefold())
    return terms


def load_terms(local_file: Path) -> tuple[str, ...]:
    """The configured terms: the local file's and the environment variable's together, case-folded, sorted."""
    terms: list[str] = []
    path = Path(local_file)
    if path.is_file():
        try:
            terms += _clean(path.read_text(encoding="utf-8").splitlines(), path.name)
        except (OSError, UnicodeDecodeError) as error:
            raise ConfidentialityError(f"cannot read {path.name}: {error}") from error
    terms += _clean(os.environ.get(TERMS_ENV, "").splitlines(), TERMS_ENV)
    return tuple(sorted(set(terms)))


def _git(repo: Path, *args: str) -> bytes:
    try:
        result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=False)
    except OSError as error:
        raise ConfidentialityError(f"cannot run git: {error}") from error
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip()
        raise ConfidentialityError(f"`git {' '.join(args)}` failed in {repo}: {message}")
    return result.stdout


def git_config(repo: Path, key: str) -> str | None:
    """One git setting of `repo`, or None when it is not set."""
    result = subprocess.run(["git", "-C", str(repo), "config", "--get", key], capture_output=True, check=False)
    if result.returncode == 1:
        return None
    if result.returncode != 0:
        raise ConfidentialityError(f"`git config --get {key}` failed in {repo}: {result.stderr.decode().strip()}")
    return result.stdout.decode("utf-8", "replace").strip()


def _found(text: str, terms: tuple[str, ...]) -> list[str]:
    folded = text.casefold()
    kinds = [TERM] if any(term in folded for term in terms) else []
    if STRUCTURAL.search(text):
        kinds.append(HOSTNAME)
    return kinds


def iter_objects(repo: Path) -> Iterator[tuple[str, str, bytes]]:
    """Every object in the repository as `(sha, kind, content)`, read by git's own size headers.

    The content is taken by length, never by splitting on newlines, so binary data cannot shift the parser."""
    data = _git(repo, *OBJECTS_COMMAND)
    position = 0
    while position < len(data):
        end = data.index(b"\n", position)
        header = data[position:end].decode("ascii", "replace").split()
        if len(header) == 2 and header[1] == "missing":
            position = end + 1
            continue
        if len(header) != 3 or not header[2].isdigit():
            raise ConfidentialityError(f"unexpected output from git cat-file: {header!r}")
        sha, kind, size = header[0], header[1], int(header[2])
        start = end + 1
        yield sha, kind, data[start:start + size]
        position = start + size + 1  # each object's content is followed by one newline


def _has_commits(repo: Path) -> bool:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "-q", "HEAD"],
                          capture_output=True, check=False).returncode == 0


def scan_repository(repo: Path, terms: tuple[str, ...]) -> list[Match]:
    """Every match in the tracked files, the commit messages and the object store, in a fixed order."""
    repo = Path(repo)
    matches: list[Match] = []
    for raw in _git(repo, "ls-files", "-z").split(b"\0"):
        if not raw:
            continue
        name = raw.decode("utf-8", "replace")
        path = repo / name
        if path.is_symlink() or not path.is_file():
            continue  # a deleted or symlinked tracked file: its committed content is still scanned as an object
        try:
            lines = path.read_bytes().decode("utf-8", "replace").splitlines()
        except OSError as error:
            raise ConfidentialityError(f"cannot read tracked file {name}: {error}") from error
        for number, line in enumerate(lines, start=1):
            matches += [Match(f"file {name}, line {number}", kind) for kind in _found(line, terms)]
    if _has_commits(repo):
        seen = set()
        for record in _git(repo, "log", "-z", "--all", "--reflog", "--format=%H%n%B").split(b"\0"):
            sha, _, message = record.partition(b"\n")
            if not sha or sha in seen:
                continue
            seen.add(sha)
            text = message.decode("utf-8", "replace")
            matches += [Match(f"commit message {sha.decode()[:12]}", kind) for kind in _found(text, terms)]
    for sha, kind, content in iter_objects(repo):
        text = content.decode("utf-8", "replace")
        matches += [Match(f"object {sha[:12]} ({kind})", found) for found in _found(text, terms)]
    return sorted(set(matches), key=lambda m: (m.where, m.kind))


def format_report(matches: list[Match]) -> str:
    """One line per match: where, and what kind of thing. The matching text is never shown."""
    return "\n".join(f"- {m.where}: {m.kind}" for m in matches)


def _hook(argv: list[str]) -> int:
    """`python -m wmj.harness.confidentiality pre-commit` or `... commit-msg <message file>` (the git hooks)."""
    if not argv or argv[0] not in ("pre-commit", "commit-msg") or (argv[0] == "commit-msg") != (len(argv) == 2):
        print("usage: python -m wmj.harness.confidentiality pre-commit | commit-msg <message-file>", file=sys.stderr)
        return 2
    repo = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").decode().strip())
    terms = load_terms(repo / LOCAL_TERMS)
    if not terms:
        print(f"confidentiality check: refused — {NO_TERMS}", file=sys.stderr)
        return 1
    if argv[0] == "commit-msg":
        text = Path(argv[1]).read_text(encoding="utf-8", errors="replace")
        message = "\n".join(line for line in text.splitlines() if not line.startswith("#"))  # git's own comments
        matches = [Match("commit message (this commit)", kind) for kind in _found(message, terms)]
    else:
        matches = scan_repository(repo, terms)  # staged content is already in the object store, so it is covered
    if matches:
        print("confidentiality check: refused — found:\n" + format_report(matches), file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return _hook(sys.argv[1:] if argv is None else argv)
    except (ConfidentialityError, OSError) as error:
        print(f"confidentiality check: failed — {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
