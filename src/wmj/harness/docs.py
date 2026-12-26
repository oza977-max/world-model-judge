"""wmj.harness.docs — make each published HTML page from the Markdown a person approved (NF-5, TC-NF5-02).

In plain words: each specification is written in Markdown (the text people review and approve) and published as
an HTML page (the version people read). This module makes the page from the Markdown, never by hand. It stamps
the page with a fingerprint of the exact Markdown it came from, the SHA-256 hash in
`<!-- generated-from: specs/judge.md sha256:… -->`. A check can then prove that the page someone read is the
text someone approved, and not a stale or hand-edited copy.

- `python -m wmj.harness.docs --write` rebuilds every page.
- `python -m wmj.harness.docs --check` refuses, naming the page, when any page is not exactly what its Markdown
  makes. The pre-commit hook runs the check, and so does the test suite.

It uses only Python's standard library: the project's dependency budget allows no Markdown package (NF-3). So it
renders exactly the Markdown these documents use:
- headings and paragraphs;
- bulleted and numbered lists, nested by indentation;
- pipe tables;
- fenced code and block quotes;
- horizontal rules;
- inline code, bold, italic and links.

Everything is escaped: anything that looks like HTML inside the Markdown (several documents write `<sha>` or
`<spec-value>`) is shown as text and never becomes markup. The same Markdown always gives the same bytes.
"""

from __future__ import annotations

import hashlib
import html
import re
import subprocess
import sys
from pathlib import Path

DOC_FOLDERS = ("requirements", "specs")  # every Markdown file here must have its page beside it
THIS_MODULE = Path("src/wmj/harness/docs.py")  # a repository holding the generator must hold the documents too
GENERATOR = ("src/wmj/harness/docs.py", "src/wmj/harness/docs_style.css")
HAND_MADE = ("requirements/wordsareamenu.html",)  # the essay: written by hand, with no Markdown behind it
STYLE = (Path(__file__).with_name("docs_style.css")).read_text(encoding="utf-8")

FENCE = re.compile(r"^```\s*([\w+-]*)[^`]*$")  # ```python, or ```python title="x": the first word names it
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
RULE = re.compile(r"^\s{0,3}(?:-{3,}|\*{3,}|_{3,})\s*$")
ALIGN_ROW = re.compile(r"^\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
ITEM = re.compile(r"^(\s*)([-*+]|\d+\.)\s+(.*)$")
CODE_SPAN = re.compile(r"(`+)(.+?)\1")
LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
ITALIC_STAR = re.compile(r"(?<!\*)\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?!\*)")  # "*un*rewritten" works too
ITALIC_UNDERSCORE = re.compile(r"(?<![\w])_(?=\S)(.+?)(?<=\S)_(?![\w])")
TAG = re.compile(r"<[^>]*>")


def inline(text: str) -> str:
    """One run of text as HTML: code spans kept exactly, everything else escaped, then emphasis and links."""
    codes: list[str] = []

    def keep(match: re.Match) -> str:
        codes.append(match.group(2).strip() if match.group(2).strip() else match.group(2))
        return f"\x00{len(codes) - 1}\x00"

    out = html.escape(CODE_SPAN.sub(keep, text), quote=True)
    out = LINK.sub(lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>', out)
    out = _strong(out)
    out = ITALIC_STAR.sub(r"<em>\1</em>", out)
    out = ITALIC_UNDERSCORE.sub(r"<em>\1</em>", out)
    return re.sub(r"\x00(\d+)\x00", lambda m: f"<code>{html.escape(codes[int(m.group(1))], quote=True)}</code>", out)


class DocsError(Exception):
    """A page cannot be made faithfully from its Markdown; nothing is written."""


def _pipes(row: str) -> list[int]:
    """Positions of the `|` characters that could separate cells: not escaped (`\\|`), not inside a code span."""
    positions, i, ticks = [], 0, 0
    while i < len(row):
        if row[i] == "\\" and i + 1 < len(row):
            i += 2
            continue
        if row[i] == "`":
            run = len(row[i:]) - len(row[i:].lstrip("`"))
            ticks = 0 if ticks == run else (run if ticks == 0 else ticks)
            i += run
            continue
        if row[i] == "|" and ticks == 0:
            positions.append(i)
        i += 1
    return positions


def _cut(row: str, at: list[int]) -> list[str]:
    cells, start = [], 0
    for position in at:
        cells.append(row[start:position])
        start = position + 1
    cells.append(row[start:])
    return [cell.strip().replace("\\|", "|") for cell in cells]


def _strong(text: str) -> str:
    """`**…**` as bold, nested pairs included: `**a **b** c**`. A `**` opens before a non-space and closes after
    one; each closer pairs with the nearest open one. A `**` that pairs with nothing stays as it is."""
    marks = [m.start() for m in re.finditer(r"\*\*", text)]
    pairs, stack = {}, []
    for position in marks:
        before = text[position - 1] if position else " "
        after = text[position + 2] if position + 2 < len(text) else " "
        if not before.isspace() and stack:
            pairs[stack.pop()] = position
        elif not after.isspace():
            stack.append(position)
    if not pairs:
        return text
    tags = {opening: "<strong>" for opening in pairs} | {closing: "</strong>" for closing in pairs.values()}
    out, last = [], 0
    for position in sorted(tags):
        out += [text[last:position], tags[position]]
        last = position + 2
    return "".join(out) + text[last:]


def split_cells(row: str, expected: int | None = None) -> list[str]:
    """A table row's cells.

    A cell wall is a `|` with a space (or the row's edge) on each side, which is how every table here is written;
    a bare `|` inside a cell, such as the bars of `|θ₁|`, is text. If that does not give the number of cells the
    header has, every `|` is a wall. `\\|` is always a literal bar, and a code span may hold `x|y`. When neither
    reading fits the header, the page is not made: a guessed table could misstate a specification."""
    row = row.strip()
    row = row.removeprefix("|")
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    candidates = _pipes(row)
    spaced = [p for p in candidates if (p == 0 or row[p - 1].isspace()) and (p + 1 == len(row) or row[p + 1].isspace())]
    readings = [_cut(row, spaced), _cut(row, candidates)]
    if expected is None:
        return readings[0]
    for cells in readings:
        if len(cells) == expected:
            return cells
    raise DocsError(f"a table row has {len(readings[0])} cells where its header has {expected}: {row[:120]!r}")


def _slug(text: str, used: dict[str, int]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", TAG.sub("", inline(text)).lower()).strip("-") or "section"
    used[base] = used.get(base, 0) + 1
    return base if used[base] == 1 else f"{base}-{used[base]}"


def _starts_block(line: str) -> bool:
    return bool(FENCE.match(line) or HEADING.match(line) or RULE.match(line) or line.startswith((">", "|"))
                or ITEM.match(line))


class _Renderer:
    def __init__(self) -> None:
        self.ids: dict[str, int] = {}
        self.toc: list[tuple[str, str]] = []

    def blocks(self, lines: list[str]) -> list[str]:
        out, i = [], 0
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                i += 1
            elif FENCE.match(line):
                language = FENCE.match(line).group(1)
                end = i + 1
                while end < len(lines) and not FENCE.match(lines[end]):
                    end += 1
                code = "".join(f"{html.escape(code_line, quote=True)}\n" for code_line in lines[i + 1:end])
                attribute = f' class="language-{language}"' if language else ""
                out.append(f"<pre><code{attribute}>{code}</code></pre>")
                i = end + 1
            elif HEADING.match(line):
                level, text = len(HEADING.match(line).group(1)), HEADING.match(line).group(2)
                if level == 2:
                    anchor = _slug(text, self.ids)
                    self.toc.append((anchor, inline(text)))
                    out.append(f'<h2 id="{anchor}">{inline(text)}</h2>')
                else:
                    out.append(f"<h{level}>{inline(text)}</h{level}>")
                i += 1
            elif RULE.match(line):
                out.append("<hr>")
                i += 1
            elif line.startswith("|") and i + 1 < len(lines) and ALIGN_ROW.match(lines[i + 1]):
                columns = len(_cut(lines[i + 1].strip().strip("|"), _pipes(lines[i + 1].strip().strip("|"))))
                head = split_cells(line, columns)
                rows, end = [], i + 2
                while end < len(lines) and lines[end].lstrip().startswith("|"):
                    rows.append(split_cells(lines[end], columns))
                    end += 1
                table = ["<table>", "<thead>", "<tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>",
                         "</thead>", "<tbody>"]
                table += ["<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>" for row in rows]
                out.append("\n".join([*table, "</tbody>", "</table>"]))
                i = end
            elif line.startswith(">"):
                end = i
                while end < len(lines) and lines[end].startswith(">"):
                    end += 1
                inner = [re.sub(r"^> ?", "", quoted) for quoted in lines[i:end]]
                out.append("<blockquote>\n" + "\n".join(self.blocks(inner)) + "\n</blockquote>")
                i = end
            elif ITEM.match(line):
                html_list, i = self.list_at(lines, i)
                out.append(html_list)
            else:
                end = i
                while end < len(lines) and lines[end].strip() and (end == i or not _starts_block(lines[end])):
                    end += 1
                out.append("<p>" + inline("\n".join(text.strip() for text in lines[i:end])) + "</p>")
                i = end
        return out

    def list_at(self, lines: list[str], i: int) -> tuple[str, int]:
        """A list starting at line `i`, with every item at that line's indentation, and nested lists inside."""
        first = ITEM.match(lines[i])
        indent, ordered = len(first.group(1)), first.group(2)[0].isdigit()
        items: list[str] = []
        while i < len(lines):
            match = ITEM.match(lines[i])
            if not match or len(match.group(1)) != indent or match.group(2)[0].isdigit() != ordered:
                break
            body = [match.group(3)]
            i += 1
            while i < len(lines):  # the item goes on while lines are indented deeper, blank lines included
                nxt = lines[i]
                if not nxt.strip():
                    ahead = next((later for later in lines[i:] if later.strip()), "")
                    if len(ahead) - len(ahead.lstrip()) > indent:
                        body.append("")
                        i += 1
                        continue
                    sibling = ITEM.match(ahead)  # a blank line, then the next item of this same list: it goes on
                    if sibling and len(sibling.group(1)) == indent and sibling.group(2)[0].isdigit() == ordered:
                        i += 1
                        continue
                    break
                if len(nxt) - len(nxt.lstrip()) <= indent:
                    break
                body.append(nxt[indent + 2:] if nxt[:indent + 2].strip() == "" else nxt.strip())
                i += 1
            items.append(self.item(body))
        tag = "ol" if ordered else "ul"
        number = int(first.group(2)[:-1]) if ordered else 1
        opening = f'<ol start="{number}">' if ordered and number != 1 else f"<{tag}>"  # "3." and "4." stay 3 and 4
        return opening + "\n" + "\n".join(items) + f"\n</{tag}>", i

    def item(self, body: list[str]) -> str:
        """One list item: its first lines as text, then anything after (a nested list, a paragraph) as blocks."""
        text_end = 0
        while text_end < len(body) and body[text_end].strip() and not ITEM.match(body[text_end]) \
                and not (text_end and _starts_block(body[text_end])):
            text_end += 1
        text = inline("\n".join(line.strip() for line in body[:text_end]))
        rest = self.blocks(body[text_end:])
        return f"<li>{text}</li>" if not rest else f"<li>{text}\n" + "\n".join(rest) + "\n</li>"


def render_body(markdown: str) -> str:
    """The HTML for a Markdown text, without the page around it."""
    return "\n".join(_Renderer().blocks(markdown.replace("\r\n", "\n").split("\n")))


def render_page(md_path: Path, root: Path, data: bytes | None = None) -> str:
    """The whole published page for one Markdown file, stamped with the SHA-256 of its exact bytes.

    `data` is the Markdown's bytes when they come from somewhere other than the file (the commit being made)."""
    data = md_path.read_bytes() if data is None else data
    source = md_path.relative_to(root).as_posix()
    try:
        source.encode("utf-8")
    except UnicodeEncodeError as error:  # a non-UTF-8 name, carried by Python as surrogates
        raise DocsError(f"a file name is not UTF-8: {source.encode('utf-8', 'surrogateescape')!r}; rename it") from error
    try:
        markdown = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise DocsError(f"{source} is not UTF-8 text ({error.reason} at byte {error.start}); save it as UTF-8") from error
    if "\x00" in markdown:  # never in a text document, and the renderer uses it internally
        raise DocsError(f"{source} contains a NUL character, which a text document never holds")
    renderer = _Renderer()
    try:
        body = "\n".join(renderer.blocks(markdown.replace("\r\n", "\n").split("\n")))
    except DocsError as error:
        raise DocsError(f"{source}: {error}") from error
    title_match = next((HEADING.match(line) for line in markdown.split("\n") if HEADING.match(line)), None)
    title = TAG.sub("", inline(title_match.group(2))) if title_match else md_path.stem
    toc = "\n".join(f'<li><a href="#{anchor}">{text}</a></li>' for anchor, text in renderer.toc)
    return "\n".join([
        "<!DOCTYPE html>",
        f"<!-- generated-from: {source} sha256:{hashlib.sha256(data).hexdigest()} -->",
        '<html lang="en">',
        "<head>",
        '<meta charset="UTF-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">',
        f"<title>{title}</title>",
        "<style>",
        STYLE.rstrip("\n"),
        "</style>",
        "</head>",
        "<body>",
        '<nav class="toc" id="toc">',
        '<div class="toc-title">Contents</div>',
        f"<ul>\n{toc}\n</ul>" if toc else "<ul></ul>",
        "</nav>",
        "<main>",
        f'<p class="date">Generated from <code>{source}</code>; edit the Markdown, never this page.</p>',
        body,
        "</main>",
        "</body>",
        "</html>",
        "",
    ])


def doc_pairs(root: Path, names: list[str] | None = None) -> list[tuple[Path, Path]]:
    """Every Markdown file in the document folders, each with the page that must stand beside it.

    `names` are the files to consider (paths relative to `root`); by default, those in the working tree. A page
    whose Markdown is gone is not listed: removing a specification removes both files."""
    root = Path(root)
    if names is None:
        names = [p.relative_to(root).as_posix() for folder in DOC_FOLDERS for p in (root / folder).glob("*")]
    mds = sorted(n for n in names if n.endswith(".md") and n.split("/")[0] in DOC_FOLDERS and n.count("/") == 1)
    return [(root / md, (root / md).with_suffix(".html")) for md in mds]


def _commit_tree(root: Path) -> str:
    """The tree the commit being made will hold, as `git write-tree` builds it from the index (a file only marked
    with `git add -N` is not in it)."""
    result = subprocess.run(["git", "-C", str(root), "write-tree"], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise DocsError(f"cannot read the commit being made: {result.stderr.strip()}")
    return result.stdout.strip()


def _staged(root: Path, tree: str, relpath: str) -> bytes | None:
    """A file's bytes in the commit being made, or None if it is not in it."""
    result = subprocess.run(["git", "-C", str(root), "show", f"{tree}:{relpath}"], capture_output=True, check=False)
    return result.stdout if result.returncode == 0 else None


def _decoded(raw: bytes) -> str:
    """A file name from git as text, refused in words if it is not UTF-8 (the page would have to print it)."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise DocsError(f"a file name in {', '.join(DOC_FOLDERS)} is not UTF-8: "
                        f"{raw.decode('utf-8', 'backslashreplace')!r}; rename it") from error


def stale_pages(root: Path, staged: bool = False) -> list[str]:
    """The pages that are missing or not exactly what their Markdown makes, as paths relative to `root`.

    With `staged`, both files are read as they are staged for the commit being made, so a Markdown change
    committed without its page (or a page committed without its Markdown) is caught, and an unstaged edit
    elsewhere does not block an unrelated commit."""
    root = Path(root)
    names = None
    if staged and (root / THIS_MODULE).is_file():  # the pages must be checked with the generator being committed
        unstaged = subprocess.run(["git", "-C", str(root), "diff", "--quiet", "--", *GENERATOR], check=False)
        if unstaged.returncode != 0:
            raise DocsError("the page generator (docs.py or docs_style.css) has unstaged changes, so the pages "
                            "cannot be checked as they will be committed: stage the generator with its pages, "
                            "or set the change aside")
    tree = None
    if staged:
        tree = _commit_tree(root)
        listed = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "-z", "--name-only", tree, "--",
                                 *DOC_FOLDERS], capture_output=True, check=False)
        names = [_decoded(n) for n in listed.stdout.split(b"\0") if n]
    pairs = doc_pairs(root, names)
    listed = names if names is not None else [
        p.relative_to(root).as_posix() for folder in DOC_FOLDERS for p in (root / folder).glob("*")]
    orphans = sorted(n for n in listed if n.endswith(".html") and n.count("/") == 1 and n.split("/")[0] in DOC_FOLDERS
                     and n not in HAND_MADE and n[:-5] + ".md" not in listed)
    if not pairs and (root / THIS_MODULE).is_file():  # in this project, finding nothing to check is a fault
        raise DocsError(f"no Markdown found in {', '.join(DOC_FOLDERS)}: nothing was checked, so nothing is passed")
    stale = [f"{orphan} (no Markdown behind it: remove it, or restore its .md)" for orphan in orphans]
    for md, page in pairs:
        md_rel, page_rel = md.relative_to(root).as_posix(), page.relative_to(root).as_posix()
        if staged:
            md_bytes, page_bytes = _staged(root, tree, md_rel), _staged(root, tree, page_rel)
        else:
            md_bytes = md.read_bytes() if md.is_file() else None
            page_bytes = page.read_bytes() if page.is_file() else None
        if md_bytes is None or page_bytes is None:
            stale.append(f"{page_rel} (missing{' from the commit' if staged else ''})")
        elif page_bytes != render_page(md, root, md_bytes).encode("utf-8"):
            stale.append(page_rel)
    return stale


def repository_root(start: Path) -> Path:
    """The top folder of the git repository holding `start` (the check works from any folder inside it)."""
    result = subprocess.run(["git", "-C", str(start), "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                            check=False)
    if result.returncode != 0:
        raise DocsError(f"{start} is not inside a git repository: {result.stderr.strip()}")
    return Path(result.stdout.strip())


def visible_text(page: str) -> str:
    """The words a reader sees on a page: markup removed, entities decoded."""
    return html.unescape(TAG.sub(" ", page))


def plain_words(markdown: str) -> list[str]:
    """The words of a Markdown text that should appear on its page (link targets and code-fence names aside)."""
    text = re.sub(r"\]\([^)]*\)", "]", markdown)
    text = re.sub(r"^```\s*[\w+-]*\s*$", "", text, flags=re.MULTILINE)
    return re.findall(r"[A-Za-z0-9]+", text)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        root = repository_root(Path.cwd())
        if args == ["--write"]:
            for md, page in doc_pairs(root):
                if not md.is_file():
                    raise DocsError(f"{md.relative_to(root).as_posix()} is missing: a pinned page has no Markdown")
                page.write_bytes(render_page(md, root).encode("utf-8"))  # exact bytes: "\n" line ends everywhere
            print(f"docs: wrote {len(doc_pairs(root))} pages")
            return 0
        if args in (["--check"], ["--check", "--staged"]):
            stale = stale_pages(root, staged=args == ["--check", "--staged"])
            if stale:
                print("docs: refused — these pages are missing or not exactly what their Markdown makes; run "
                      f"`python -m wmj.harness.docs --write` and commit them with their Markdown (NF-5): "
                      f"{', '.join(stale)}", file=sys.stderr)
                return 1
            print(f"docs: all {len(doc_pairs(root))} pages match their Markdown", file=sys.stderr)
            return 0
    except (DocsError, OSError) as error:  # OSError: a page path that is a folder, an unreadable file
        print(f"docs: refused — {error}", file=sys.stderr)
        return 1
    print("usage: python -m wmj.harness.docs --check [--staged] | --write", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
