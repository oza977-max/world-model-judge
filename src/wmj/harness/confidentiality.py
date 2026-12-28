"""wmj.harness.confidentiality — the NF-4 scan: nothing from the author's professional context in a public repo.

In plain words: the repository is public from its first commit, so a forbidden word (an employer's name, an
internal team's name) must never reach it. This module searches every place git publishes:
1. every tracked file, its name and its content, as it is now;
2. every commit message, including those only the reflog remembers;
3. every object git still holds, read with `git cat-file --batch-all-objects --batch`. That reaches history that
   was amended away or left on a deleted branch, because git keeps those objects until it prunes them. File
   names inside old trees are read as names; signatures on commits and tags are skipped (random letters, not
   words: a short term would match them by chance and block every commit), but only real ones: a commit's
   `gpgsig` header, and the block that ends a tag's message. Message text is never skipped, a quoted signature
   marker and the words after it included;
4. every branch and tag name;
5. at commit time, the author and committer names and emails of the commit about to be made, and its message.

It searches for two kinds of thing:
- the owner's private terms;
- a few generic shapes that are safe to keep in the code, such as an internal-network hostname.

**How terms are matched:**
- Upper and lower case, and accents written two ways (NFC), are treated alike.
- Runs of spaces and line breaks count as one space, so a name wrapped across two lines is still found.
- A term of 3 or 4 characters must stand as a whole word; a longer one is found inside other words too.

**Where the terms come from.** The private terms are never committed. They come from a git-ignored file,
`confidentiality_terms.local.txt` beside this module, and from the environment variable
`WMJ_CONFIDENTIALITY_TERMS`, which the owner keeps in a private cloud-environment setting, so nothing depends on
one machine. In either place, terms are separated by line breaks or by semicolons. A report names where a match
is, never the matching text: any term inside a file name or a message is withheld.

**Where the scan runs** (cross-cutting, "Confidentiality Scan (NF-4)"):
- the commit hooks in `.githooks/`, which refuse to run with no term configured, because a scan with nothing to
  look for would always say "clean";
- the pre-push hook, `.githooks/pre-push` (P6-C02d, the third hook layer): before anything leaves this machine,
  it searches what the push would publish (`scan_push`), so a commit that skipped the commit hooks
  (`--no-verify`, a rebase, a cherry-pick) is still searched; it too refuses with no term configured;
- the startup gates of `wmj run` and `wmj verify` (`harness.run`), which repeat it whether or not the hooks were
  ever switched on.

**What it cannot do (disclosed in the spec and backlog A47):**
- An object git has already pruned cannot be scanned.
- A commit made outside a hook-running checkout (a web edit), or pushed with `git push --no-verify`, is caught
  only at the next `wmj run`. A `--no-verify` commit or a rebase, which run no commit hook, is caught when it is
  pushed from a checkout whose hooks are switched on.
- Text inside compressed files (zip, docx, PNG data) and in encodings other than UTF-8 is not read as text.
- A term that was pushed and then removed was published for that window; no local scan can take that back.
"""

from __future__ import annotations

import bisect
import os
import re
import subprocess
import sys
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from wmj.errors import WmjError

TERMS_ENV = "WMJ_CONFIDENTIALITY_TERMS"
LOCAL_TERMS = Path("src/wmj/harness/confidentiality_terms.local.txt")  # relative to the repository root
TEMPLATE = Path("src/wmj/harness/confidentiality_terms.example.txt")
MIN_TERM_LENGTH = 3
WHOLE_WORD_UP_TO = 4  # terms this short must be whole words: as parts of words they are everywhere
OBJECTS_COMMAND = ("cat-file", "--batch-all-objects", "--batch")  # `--batch-check` prints no content at all
TERM = "a configured term"
HOSTNAME = "an internal-network hostname"
WITHHELD = "<withheld>"
# Generic shapes, safe to commit. `*.internal` is left out: it matches ordinary Python module paths.
STRUCTURAL = re.compile(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:corp|intranet|lan)\b", re.IGNORECASE)
LINES = re.compile(r"\r?\n|\\n")  # line breaks, or a literal backslash-n typed into a settings field
# A # starts a comment only when a space or the end follows it: "#team-chan" and "Desk #4" are terms.
COMMENT_LINE = re.compile(r"#(?:\s|$)")
QUOTES = "\"'`\u201c\u201d"  # straight, back and curly quotes around a term are not part of it
INLINE_NOTE = re.compile(r"(?:^|\s)#(?:\s.*|$)")
GAP = r"[\s\-_.]*"  # what may stand between the words of a term: spaces, line breaks, - _ . or nothing
LETTER = r"[^\W\d_]"  # a letter: a short term must not have one right before or after it
WORD_JOINS = re.compile(r"[\s\-_.]+")  # how the words of a term may be written apart: "zorba quix", "zorba-quix"
# A git hash, or any long run of hex digits with a digit in it, is not words: a short term made of the letters
# a-f would otherwise match inside one by chance, and every new commit brings new hashes (review of P6-C02a).
# Colour codes (#cfe8cf) are random hex too. A match is ignored only when it lies strictly inside such a run:
# a term that IS the whole token (a cost-centre code 104233, a channel #dfa) still counts (review pass 4).
HEX_TOKEN = re.compile(r"(?<![0-9a-z])#?[0-9a-f]{3,}(?![0-9a-z])")
TYPOGRAPHY = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'", "\u2032": "'", "\u2010": "-",
                            "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-",
                            "\u2212": "-", "\u00a0": " "})  # curly quotes and Unicode dashes, as pasted from Word
HASH_HEADERS = re.compile(rb"^ ?(?:tree|parent|object) [0-9a-f]{40,64}$", re.MULTILINE)
SCISSORS = "------------------------ >8 ------------------------"  # git's own "nothing below is the message" line
SIGNATURE_END = re.compile(rb"-----END (PGP|SSH) SIGNATURE-----")  # a whole line: the end of a signature block
CLEANUP = "git gc --prune=now"  # removes only objects nothing points to: refs, reflogs, stashes and the index are kept
CLEANUP_REFLOG = "git reflog expire --expire=now --all && git gc --prune=now"  # deletes every stash too
UNREACHABLE = "unreachable: left from an earlier `git add`"
REFLOG_ONLY = "kept only by a reflog: an amended or reset commit, or an older stash"
NO_TERMS = (
    "no confidentiality terms configured — set WMJ_CONFIDENTIALITY_TERMS in your private environment settings, "
    "terms separated by semicolons (for example: First Name;Second Name;THIRD), or copy "
    "src/wmj/harness/confidentiality_terms.example.txt to confidentiality_terms.local.txt beside it, one term "
    "per line; a scan with nothing to look for would always say clean (NF-4)"
)


class ConfidentialityError(WmjError):
    """The scan could not run as specified (git failed, or a configured term is unusable)."""


@dataclass(frozen=True)
class Match:
    where: str  # e.g. "file docs/x.md, line 3", "commit message 1a2b3c4d5e6f", "object 1a2b3c4d5e6f (blob)"
    kind: str  # TERM or HOSTNAME: what was found, never the text itself


def _fold(text: str) -> str:
    """The form both a term and a text take before comparing: one accent encoding, one case, single spaces."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).translate(TYPOGRAPHY).casefold())


def _hex_runs(folded: str) -> list[tuple[int, int]]:
    """Where `folded` holds a hash, hex id or colour code: 6+ hex digits with a digit in them, or # and 3-8."""
    runs = []
    for token in HEX_TOKEN.finditer(folded):
        digits = token.group().lstrip("#")
        start = token.end() - len(digits)
        if (token.group().startswith("#") and len(digits) <= 8) or (len(digits) >= 6 and any(c.isdigit() for c in digits)):
            runs.append((start, token.end()))
    return runs


def _hit(pattern: re.Pattern, folded: str, runs: list[tuple[int, int]]) -> re.Match | None:
    """The first match of `pattern` in `folded` that is not a smaller piece of a hex run."""
    starts = [s for s, _ in runs]  # runs never overlap, and come in order: the only candidate is the last one
    for found in pattern.finditer(folded):  # that starts at or before the match
        a, b = found.span()
        i = bisect.bisect_right(starts, a) - 1
        if i < 0 or not (b <= runs[i][1] and (b - a) < (runs[i][1] - runs[i][0])):
            return found
    return None


def _split(text: str, source: str) -> list[str]:
    """Lines first, then comments dropped, then each line split on semicolons: a semicolon inside a comment
    must not turn the rest of the comment into terms."""
    pieces = []
    for line in LINES.split(text.replace("\ufeff", "").replace("\uff1b", ";").translate(TYPOGRAPHY)):
        line = line.strip().strip(QUOTES).strip()
        if COMMENT_LINE.match(line):  # "# a note; another" is a comment line, semicolons and all
            continue
        pieces += line.split(";")  # split first, so a note after one term can never swallow the next
    terms = []
    for raw in pieces:
        term = INLINE_NOTE.sub("", raw).strip().strip(QUOTES).strip()  # "Acme # employer": the note is not the term
        if not term:
            continue
        folded = _fold(term).strip()
        if len(folded) < MIN_TERM_LENGTH or not any(c.isalnum() for c in folded):
            raise ConfidentialityError(
                f"a term in {source} is shorter than {MIN_TERM_LENGTH} characters; it must be at least "
                f"{MIN_TERM_LENGTH}, or it would match almost everything"
            )
        terms.append(folded)
    return terms


def load_terms(local_file: Path) -> tuple[str, ...]:
    """The configured terms: the local file's and the environment variable's together, folded, sorted."""
    terms: list[str] = []
    path = Path(local_file)
    if path.is_file():
        try:
            terms += _split(path.read_text(encoding="utf-8-sig"), path.name)
        except (OSError, UnicodeDecodeError) as error:
            raise ConfidentialityError(f"cannot read {path.name}: {error}") from error
    terms += _split(os.environ.get(TERMS_ENV, ""), TERMS_ENV)
    return tuple(sorted(set(terms)))


def _loose(term: str) -> str:
    """The term as a pattern whose words may be joined by spaces, line breaks, - _ . or nothing."""
    return GAP.join(re.escape(word) for word in WORD_JOINS.split(term) if word)


def _pattern(term: str) -> re.Pattern:
    body = _loose(term)  # "zorba quix" (or "zorba-quix") also finds zorba-quix, zorba_quix, zorbaquix
    if sum(c.isalnum() for c in term) <= WHOLE_WORD_UP_TO:  # "U.B.S." is short: three letters
        body = rf"(?<!{LETTER}){body}(?!{LETTER})"  # not inside a word, but ZQX_TEAM and zqx2 still count
    return re.compile(body)


def _found(text: str, terms: tuple[str, ...]) -> list[str]:
    """What kinds of thing `text` holds: TERM and/or HOSTNAME."""
    folded = _fold(text)
    runs = _hex_runs(folded) if terms else []
    kinds = [TERM] if any(_hit(_pattern(term), folded, runs) for term in terms) else []
    if STRUCTURAL.search(text):
        kinds.append(HOSTNAME)
    return kinds


def withhold(text: str, terms: tuple[str, ...]) -> str:
    """`text` with every configured term and internal hostname replaced, so a name or message can be shown.

    All matches are found first and overlapping ones merged, so a short term inside a longer one cannot leave
    the rest of the longer one showing. If anything is still recognisable afterwards (a case-folding the
    pattern missed, such as ß against ss), nothing of the text is shown."""
    shown = unicodedata.normalize("NFC", text)
    plain = shown.translate(TYPOGRAPHY)  # same length: each mapped character is one character
    spans = [m.span() for term in terms for m in re.finditer(_loose(term), plain, flags=re.IGNORECASE)]
    spans += [m.span() for m in STRUCTURAL.finditer(shown)]
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    out, position = [], 0
    for start, end in merged:
        out += [shown[position:start], WITHHELD]
        position = end
    masked = "".join(out) + shown[position:]
    if _found(masked.replace(WITHHELD, " "), terms):
        return WITHHELD
    return masked


def _env() -> dict[str, str]:
    """git's environment: no inherited repository location (a hook runs with `GIT_DIR` set), no replace refs."""
    drop = {"GIT_DIR", "GIT_WORK_TREE", "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE",
            "GIT_COMMON_DIR"}
    env = {key: value for key, value in os.environ.items() if key not in drop}
    env.update({"GIT_NO_REPLACE_OBJECTS": "1", "GIT_NO_LAZY_FETCH": "1"})
    return env


def _git(repo: Path, *args: str, env: dict | None = None, stdin: bytes | None = None) -> bytes:
    try:
        result = subprocess.run(["git", "-C", str(repo), "-c", "core.fsmonitor=false", *args], input=stdin,
                                capture_output=True, check=False, env=_env() if env is None else env)
    except OSError as error:
        raise ConfidentialityError(f"cannot run git: {error}") from error
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip()
        raise ConfidentialityError(f"`git {args[0]}` failed in {repo}: {message}")
    return result.stdout


def git_config(repo: Path, key: str) -> str | None:
    """One git setting of `repo` as git itself would use it, or None when it is not set."""
    result = subprocess.run(["git", "-C", str(repo), "config", "--get", key], capture_output=True, check=False,
                            env=_env())
    if result.returncode == 1:
        return None
    if result.returncode != 0:
        raise ConfidentialityError(f"`git config --get {key}` failed in {repo}: {result.stderr.decode().strip()}")
    return result.stdout.decode("utf-8", "replace").strip()


def iter_objects(repo: Path) -> Iterator[tuple[str, str, bytes]]:
    """Every object in the repository as `(sha, kind, content)`, read by git's own size headers.

    The content is taken by length, never by splitting on newlines, so binary data cannot shift the parser."""
    return _batch_objects(_git(repo, *OBJECTS_COMMAND))


def _batch_objects(data: bytes) -> Iterator[tuple[str, str, bytes]]:
    """The objects in the output of `git cat-file --batch`, as `(sha, kind, content)`, each taken by its length."""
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


def tree_names(content: bytes, hash_size: int = 20) -> list[str]:
    """The entry names in a raw tree object: `<mode> <name>\\0<hash bytes>`, repeated (20 bytes for SHA-1,
    32 for SHA-256)."""
    names, position = [], 0
    while position < len(content):
        space = content.index(b" ", position)
        nul = content.index(b"\0", space)
        names.append(content[space + 1:nul].decode("utf-8", "replace"))
        position = nul + 1 + hash_size
    return names


def _commit_header(header: bytes) -> bytes:
    """A commit's header lines without signatures: its own `gpgsig` (or `gpgsig-sha256`) header and that header's
    continuation lines, and the signature ending a merged tag (`mergetag`, a whole tag, its lines indented by one
    space; `_without_tag_signature`). Only the header is read here: a commit's message holds no signature."""
    lines, kept, position = header.split(b"\n"), [], 0
    while position < len(lines):
        line = lines[position]
        position += 1
        continuation = []
        while position < len(lines) and lines[position].startswith(b" "):
            continuation.append(lines[position][1:])
            position += 1
        if line.startswith((b"gpgsig ", b"gpgsig-sha256 ")):
            continue  # the commit's signature, all of it
        if line.startswith(b"mergetag "):
            kept.append(_without_tag_signature(b"\n".join([line, *continuation])))
        else:
            kept += [line, *(b" " + c for c in continuation)]
    return b"\n".join(kept)


def _without_tag_signature(message: bytes) -> bytes:
    """A tag's message without the signature git appends to it: from a `-----BEGIN PGP SIGNATURE-----` (or SSH)
    line through its matching END line, when that END line ends the message (blank lines aside). Anything else is
    message text and is kept, a quoted marker and the words after it included (review of P6-C02d, pass 2, B2-4)."""
    lines = message.split(b"\n")
    last = len(lines)
    while last and not lines[last - 1].strip():
        last -= 1
    ending = SIGNATURE_END.fullmatch(lines[last - 1]) if last else None
    if not ending:
        return message
    begin = b"-----BEGIN " + ending.group(1) + b" SIGNATURE-----"
    for start in range(last - 2, -1, -1):  # the nearest BEGIN before the END: a quoted one further up is text
        if lines[start] == begin:
            return b"\n".join(lines[:start])
    return message


def _split_object(kind: str, content: bytes) -> tuple[bytes, bytes, bytes]:
    """A commit or tag as (header, the blank line between, message), signatures and hash lines taken out.

    In plain words: a commit's signature lives in its header (`gpgsig`), so only the header loses lines and the
    whole message is searched as written; a tag's signature is a block that ends its message, so only that block
    goes. A message line starting `gpgsig `, or quoting a signature marker, is still searched."""
    header, blank, message = content.partition(b"\n\n")
    header = HASH_HEADERS.sub(b"", header)
    if kind == "commit":
        return _commit_header(header), blank, message
    return header, blank, _without_tag_signature(message)


def readable_text(kind: str, content: bytes, hash_size: int = 20) -> str:
    """The parts of an object that are words people wrote: names for trees, the rest without signatures."""
    if kind == "tree":  # joined by a character a term's gap cannot cross, so two names never make one term
        return "\0".join(tree_names(content, hash_size))
    if kind in ("commit", "tag"):
        content = b"".join(_split_object(kind, content))
    return content.decode("utf-8", "replace")


def _has_commits(repo: Path) -> bool:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "-q", "HEAD"],
                          capture_output=True, check=False, env=_env()).returncode == 0


def _kept(repo: Path) -> tuple[set[str], set[str]]:
    """`(by refs or index, by a reflog only)`: what a branch, tag, stash or the index still points to, and what
    only a reflog entry remembers (an amended or reset commit, an older stash)."""
    def objects(*args: str) -> set[str]:
        out = _git(repo, "rev-list", "--objects", *args).decode("ascii", "replace")
        return {line.split(" ", 1)[0] for line in out.splitlines() if line}

    has_refs = bool(_git(repo, "for-each-ref", "--format=%(refname)").strip())
    by_refs = objects("--all") if has_refs else set()
    by_reflog = (objects("--all", "--reflog") - by_refs) if (has_refs or _has_commits(repo)) else set()
    for line in _git(repo, "ls-files", "-s").decode("utf-8", "replace").splitlines():  # staged, not yet committed
        by_refs.add(line.split()[1])
    return by_refs, by_reflog - by_refs


def _file_matches(name: str, text: str, terms: tuple[str, ...]) -> list[Match]:
    """Matches in one tracked file's name and content, each located on the line where it starts."""
    return _name_matches(name, terms) + _content_matches(name, text, terms)


def _name_matches(name: str, terms: tuple[str, ...]) -> list[Match]:
    """Matches in a file's name (its path): the name is shown with every match withheld."""
    return [Match(f"file name {withhold(name, terms)}", kind) for kind in _found(name, terms)]


def _content_matches(name: str, text: str, terms: tuple[str, ...]) -> list[Match]:
    """Matches in a file's content, each located on the line where it starts; `name` is shown withheld."""
    shown = withhold(name, terms)
    matches: list[Match] = []
    lines = text.splitlines()
    joined, starts = "", []
    for line in lines:  # the whole file, folded line by line, so a term wrapped across a line break still matches
        starts.append(len(joined))
        joined += _fold(line) + "\n"
    runs = _hex_runs(joined) if terms else []
    for term in terms:
        found = _hit(_pattern(term), joined, runs)
        if found:
            matches.append(Match(f"file {shown}, line {bisect.bisect_right(starts, found.start())}", TERM))
    matches += [Match(f"file {shown}, line {i + 1}", HOSTNAME) for i, line in enumerate(lines) if STRUCTURAL.search(line)]
    return matches


def scan_repository(repo: Path, terms: tuple[str, ...]) -> list[Match]:
    """Every match in the tracked files, ref names, commit messages and object store, in a fixed order."""
    repo = Path(repo)
    matches: list[Match] = []
    for raw in _git(repo, "ls-files", "-z").split(b"\0"):
        if not raw:
            continue
        name = raw.decode("utf-8", "replace")
        path = repo / name
        if path.is_symlink() or not path.is_file():
            matches += [Match(f"file name {withhold(name, terms)}", k) for k in _found(name, terms)]
            continue  # its committed content is still scanned as an object
        try:
            text = path.read_bytes().decode("utf-8", "replace")
        except OSError as error:
            raise ConfidentialityError(f"cannot read tracked file {withhold(name, terms)}: {error.strerror}") from error
        matches += _file_matches(name, text, terms)
    for ref in _git(repo, "for-each-ref", "--format=%(refname)").decode("utf-8", "replace").splitlines():
        matches += [Match(f"branch or tag name {withhold(ref, terms)}", kind) for kind in _found(ref, terms)]
    if _has_commits(repo):
        seen = set()
        for record in _git(repo, "log", "-z", "--all", "--reflog", "--format=%H%n%B").split(b"\0"):
            sha, _, message = record.partition(b"\n")
            if not sha or sha in seen:
                continue
            seen.add(sha)
            text = message.decode("utf-8", "replace")
            matches += [Match(f"commit message {sha.decode()[:12]}", kind) for kind in _found(text, terms)]
    by_refs, by_reflog = _kept(repo)
    hash_size = 32 if _git(repo, "rev-parse", "--show-object-format").strip() == b"sha256" else 20
    for sha, kind, content in iter_objects(repo):
        found = _found(readable_text(kind, content, hash_size), terms)
        if found:
            state = "" if sha in by_refs else f", {REFLOG_ONLY}" if sha in by_reflog else f", {UNREACHABLE}"
            matches += [Match(f"object {sha[:12]} ({kind}{state})", item) for item in found]
    return sorted(set(matches), key=lambda m: (m.where, m.kind))


def format_report(matches: list[Match]) -> str:
    """One line per match: where, and what kind of thing. The matching text is never shown.

    When a match is only in an unreachable object, the report says how to remove it: such an object is no
    longer in any commit, but git keeps it until it is pruned, and a push could still send it."""
    lines = [f"- {m.where}: {m.kind}" for m in matches]
    if any(UNREACHABLE in m.where for m in matches):
        lines.append(f"  Once the files themselves are clean, remove what nothing points to with: {CLEANUP}")
    if any(REFLOG_ONLY in m.where for m in matches):
        lines.append(f"  Once the files are clean, remove what only a reflog keeps with: {CLEANUP_REFLOG}"
                     " — this also deletes every stash, so apply or save any you need first")
    return "\n".join(lines)


def _commit_identity(repo: Path, terms: tuple[str, ...]) -> list[Match]:
    """The author and committer of the commit about to be made: not an object yet, so read from git directly."""
    matches = []
    for var in ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"):  # uses the caller's environment: `--author` sets it
        ident = _git(repo, "var", var, env=dict(os.environ)).decode("utf-8", "replace")
        matches += [Match(f"the commit's {var.split('_')[1].lower()} name or email", k) for k in _found(ident, terms)]
    return matches


NOT_A_COMMIT = ("a tag on a file or a folder, not on a commit: this hook searches commits, so it publishes only "
                "tags on commits; delete the tag, or tag a commit instead")
ZERO_SHA = re.compile(r"0+")  # how git writes "no object": the local side of a deletion, the remote side of a new ref
_SHA = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def pushed_updates(text: str) -> list[tuple[str, str, str, str]]:
    """git's pre-push input: one `<local ref> <local sha> <remote ref> <remote sha>` line per ref being pushed.

    The line is read from the right: the local ref is written as it was given on the command line, so it can hold
    spaces (`git push origin 'HEAD@{1 second ago}:old'`), and the other three fields cannot. A line of any other
    shape is refused (`ConfidentialityError`): the hook cannot know what is being pushed."""
    updates = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.rsplit(" ", 3)
        if len(fields) != 4 or not (_SHA.fullmatch(fields[1]) and _SHA.fullmatch(fields[3])):
            raise ConfidentialityError(
                "the pre-push hook was given a line that is not `<local ref> <local sha> <remote ref> <remote sha>`, "
                "so what is being pushed is not known"
            )
        updates.append((fields[0], fields[1], fields[2], fields[3]))
    return updates


def _exists(repo: Path, sha: str) -> bool:
    return subprocess.run(["git", "-C", str(repo), "cat-file", "-e", sha], capture_output=True, check=False,
                          env=_env()).returncode == 0


def _remote_tips(repo: Path, remote: str) -> list[str]:
    """Where this clone last saw the branches of `remote`, if `remote` is the name of a configured remote (its
    remote-tracking refs); none when the push goes to an address, or to a remote with no tracking refs."""
    if remote not in _git(repo, "remote").decode("utf-8", "replace").split():
        return []
    out = _git(repo, "for-each-ref", "--format=%(objectname)", f"refs/remotes/{remote}/")
    return sorted(set(out.decode("ascii", "replace").split()))


def pushed_commits(repo: Path, remote: str, local_sha: str, remote_sha: str) -> list[str]:
    """The commits one pushed ref sends, newest first: none for a deletion.

    For a ref the remote already has (and this clone holds its tip), the commits after that tip. For a new ref,
    or a tip this clone does not hold, the commits that no remote-tracking ref of the remote being pushed to
    already contains; pushing to an address, or to a remote this clone has never fetched, that is the whole
    history of what is pushed (the tracking refs of another remote say nothing about what this one holds)."""
    if ZERO_SHA.fullmatch(local_sha):
        return []
    known = not ZERO_SHA.fullmatch(remote_sha) and _exists(repo, remote_sha)
    exclude = [remote_sha] if known else _remote_tips(repo, remote)
    out = _git(repo, "rev-list", local_sha, "--not", *exclude, "--")
    return out.decode("ascii", "replace").split()


def _read(repo: Path, shas: list[str]) -> dict[str, tuple[str, bytes]]:
    """Each object named, as `{sha: (kind, content)}`, read in one `git cat-file --batch`."""
    if not shas:
        return {}
    data = _git(repo, "cat-file", "--batch", stdin="".join(f"{sha}\n" for sha in shas).encode("ascii"))
    return {sha: (kind, content) for sha, kind, content in _batch_objects(data)}


def _header_and_message(kind: str, content: bytes) -> tuple[str, str]:
    """A commit's or tag's header lines (author, committer, tagger, tag name) and its message, as words, each
    without signatures (`_split_object`)."""
    header, _blank, message = _split_object(kind, content)
    return header.decode("utf-8", "replace"), message.decode("utf-8", "replace")


def scan_push(repo: Path, remote: str, updates: list[tuple[str, str, str, str]],
              terms: tuple[str, ...]) -> tuple[list[Match], int]:
    """Every match in what a push would publish, and how many commits were searched (the pre-push hook).

    In plain words: for each ref being pushed (`pushed_updates`), its name on the remote; any annotated tag on the
    way to the commit (its name, tagger and message); and every commit the ref sends (`pushed_commits`), each
    searched whole: its message, its header (author, committer and any merged tag), and every file name and file
    in its tree. A file the remote already has is searched again while a pushed commit's tree still holds it. A
    deletion sends nothing.
    A ref that points, directly or through annotated tags, at a file or a folder (a blob or a tree) rather than a
    commit is refused (`NOT_A_COMMIT`): its content is in no commit, so nothing above would search it.
    Each match names the commit or tag and the place, never the text."""
    repo = Path(repo)
    matches: list[Match] = []
    commits: list[str] = []  # in the order found, each once: several refs can send the same commits
    for _local_ref, local_sha, remote_ref, remote_sha in updates:
        if ZERO_SHA.fullmatch(local_sha):
            continue  # a deletion publishes nothing new
        matches += [Match(f"the pushed ref name {withhold(remote_ref, terms)}", k) for k in _found(remote_ref, terms)]
        sha = local_sha
        while _git(repo, "cat-file", "-t", sha).strip() == b"tag":  # an annotated tag: words of its own
            content = _git(repo, "cat-file", "tag", sha)
            header, message = _header_and_message("tag", content)
            matches += [Match(f"name or tagger of tag {sha[:12]}", k) for k in _found(header, terms)]
            matches += [Match(f"message of tag {sha[:12]}", k) for k in _found(message, terms)]
            sha = content.split(b"\n", 1)[0].split(b" ", 1)[1].decode("ascii").strip()  # "object <sha>"
        if _git(repo, "cat-file", "-t", sha).strip() != b"commit":  # a blob or a tree: nothing here searches it
            matches.append(Match(f"the pushed ref {withhold(remote_ref, terms)}", NOT_A_COMMIT))
            continue
        listed = set(commits)
        commits += [c for c in pushed_commits(repo, remote, local_sha, remote_sha) if c not in listed]
    names_seen: set[str] = set()
    blobs: dict[str, tuple[str, str]] = {}  # blob -> (the first path it was seen at, the newest commit holding it)
    for commit, (kind, content) in _read(repo, commits).items():
        header, message = _header_and_message(kind, content)
        # the header holds the author, the committer and any merged tag (`mergetag`, a whole tag): the place named
        # says all three, so a term in a merged tag is never reported as the author's (review of P6-C02d, pass 3, 3B-2)
        matches += [Match(f"header (author, committer or merged tag) of commit {commit[:12]}", k)
                    for k in _found(header, terms)]
        matches += [Match(f"message of commit {commit[:12]}", k) for k in _found(message, terms)]
        for entry in _git(repo, "ls-tree", "-r", "-t", "-z", "--full-tree", commit).split(b"\0"):
            if not entry:
                continue
            info, _, raw_path = entry.partition(b"\t")
            _mode, entry_kind, entry_sha = info.decode("ascii", "replace").split()
            path = raw_path.decode("utf-8", "replace")
            if path not in names_seen:
                names_seen.add(path)
                matches += [Match(f"commit {commit[:12]}, {m.where}", m.kind) for m in _name_matches(path, terms)]
            if entry_kind == "blob" and entry_sha not in blobs:
                blobs[entry_sha] = (path, commit)
    for blob, (_kind, content) in _read(repo, list(blobs)).items():
        path, commit = blobs[blob]
        found = _content_matches(path, content.decode("utf-8", "replace"), terms)
        matches += [Match(f"commit {commit[:12]}, {m.where}", m.kind) for m in found]
    return sorted(set(matches), key=lambda m: (m.where, m.kind)), len(commits)


def _hook(argv: list[str]) -> int:
    """`python -m wmj.harness.confidentiality pre-commit`, `... commit-msg <message file>` or
    `... pre-push <remote> <address>` with git's pre-push lines on standard input (the git hooks)."""
    arity = {"pre-commit": 1, "commit-msg": 2, "pre-push": 3}
    if not argv or arity.get(argv[0]) != len(argv):
        print("usage: python -m wmj.harness.confidentiality pre-commit | commit-msg <message-file> | "
              "pre-push <remote> <address>  (pre-push reads git's lines on standard input)", file=sys.stderr)
        return 2
    repo = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").decode().strip())
    updates = pushed_updates(sys.stdin.read()) if argv[0] == "pre-push" else []  # read all of git's input first
    terms = load_terms(repo / LOCAL_TERMS)
    if not terms:
        print(f"confidentiality check: refused — {NO_TERMS}", file=sys.stderr)
        return 1
    if argv[0] == "pre-push":
        matches, searched = scan_push(repo, argv[1], updates, terms)
        if matches:
            print("confidentiality check: refused — the push would publish:\n" + format_report(matches), file=sys.stderr)
            return 1
        print(f"confidentiality check (pre-push): clean against {len(terms)} private term(s); {searched} commit(s) "
              "searched", file=sys.stderr)
        return 0
    if argv[0] == "commit-msg":
        text = Path(argv[1]).read_text(encoding="utf-8", errors="replace").split(SCISSORS)[0]  # all of it, comments too
        matches = [Match("commit message (this commit)", kind) for kind in _found(text, terms)]
    else:  # staged content is already in the object store, so the repository scan covers it
        matches = _commit_identity(repo, terms) + scan_repository(repo, terms)
    if matches:
        print("confidentiality check: refused — found:\n" + format_report(matches), file=sys.stderr)
        return 1
    print(f"confidentiality check ({argv[0]}): clean against {len(terms)} private term(s)", file=sys.stderr)
    return 0


def safe_message(message: str, repo: Path | None = None) -> str:
    """An error message fit to print: configured terms withheld; if the terms cannot be read, only the summary."""
    try:
        terms = load_terms((repo or Path.cwd()) / LOCAL_TERMS)
    except ConfidentialityError as error:  # its own message names the problem, never a term: safe to show
        return f"(details withheld because the terms could not be read: {error})"
    except Exception:  # noqa: BLE001 — without the terms, nothing of the message is safe to show
        return "(details withheld: the confidentiality terms could not be read)"
    return withhold(message, terms) if terms else message


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        return _hook(argv)
    except Exception as error:  # noqa: BLE001 — any fault must stop the commit or push, never let it through
        stopped = "push" if argv[:1] == ["pre-push"] else "commit"
        print(f"confidentiality check: failed, so the {stopped} is stopped — {type(error).__name__}: "
              f"{safe_message(str(error))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
