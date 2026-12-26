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
import sys
from pathlib import Path

DOC_FOLDERS = ("requirements", "specs")
STYLE = (Path(__file__).with_name("docs_style.css")).read_text(encoding="utf-8")

FENCE = re.compile(r"^```\s*([\w+-]*)\s*$")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
RULE = re.compile(r"^\s{0,3}(?:-{3,}|\*{3,}|_{3,})\s*$")
ALIGN_ROW = re.compile(r"^\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
ITEM = re.compile(r"^(\s*)([-*+]|\d+\.)\s+(.*)$")
CODE_SPAN = re.compile(r"(`+)(.+?)\1")
LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
ITALIC_STAR = re.compile(r"(?<![*\w])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![*\w])")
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
    out = BOLD.sub(r"<strong>\1</strong>", out)
    out = ITALIC_STAR.sub(r"<em>\1</em>", out)
    out = ITALIC_UNDERSCORE.sub(r"<em>\1</em>", out)
    return re.sub(r"\x00(\d+)\x00", lambda m: f"<code>{html.escape(codes[int(m.group(1))], quote=True)}</code>", out)


def split_cells(row: str) -> list[str]:
    """A table row's cells: split on `|`, but not inside a code span (a cell may hold `x|y`)."""
    row = row.strip()
    row = row.removeprefix("|")
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    cells, current, ticks = [], [], 0
    i = 0
    while i < len(row):
        char = row[i]
        if char == "`":
            run = len(row[i:]) - len(row[i:].lstrip("`"))
            ticks = 0 if ticks == run else (run if ticks == 0 else ticks)
            current.append(row[i:i + run])
            i += run
            continue
        if char == "|" and ticks == 0:
            cells.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        i += 1
    cells.append("".join(current).strip())
    return cells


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
                head = split_cells(line)
                rows, end = [], i + 2
                while end < len(lines) and lines[end].lstrip().startswith("|"):
                    rows.append(split_cells(lines[end]))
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
                    break
                if len(nxt) - len(nxt.lstrip()) <= indent:
                    break
                body.append(nxt[indent + 2:] if nxt[:indent + 2].strip() == "" else nxt.strip())
                i += 1
            items.append(self.item(body))
        tag = "ol" if ordered else "ul"
        return f"<{tag}>\n" + "\n".join(items) + f"\n</{tag}>", i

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


def render_page(md_path: Path, root: Path) -> str:
    """The whole published page for one Markdown file, stamped with the SHA-256 of its exact bytes."""
    data = md_path.read_bytes()
    markdown = data.decode("utf-8")
    renderer = _Renderer()
    body = "\n".join(renderer.blocks(markdown.replace("\r\n", "\n").split("\n")))
    title_match = next((HEADING.match(line) for line in markdown.split("\n") if HEADING.match(line)), None)
    title = TAG.sub("", inline(title_match.group(2))) if title_match else md_path.stem
    toc = "\n".join(f'<li><a href="#{anchor}">{text}</a></li>' for anchor, text in renderer.toc)
    source = md_path.relative_to(root).as_posix()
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


def doc_pairs(root: Path) -> list[tuple[Path, Path]]:
    """Every Markdown file in the document folders that has an HTML twin, in a fixed order."""
    pairs = []
    for folder in DOC_FOLDERS:
        for md in sorted((Path(root) / folder).glob("*.md")):
            if md.with_suffix(".html").exists():
                pairs.append((md, md.with_suffix(".html")))
    return pairs


def stale_pages(root: Path) -> list[str]:
    """The pages that are not exactly what their Markdown makes, as paths relative to `root`."""
    stale = []
    for md, page in doc_pairs(root):
        if page.read_text(encoding="utf-8") != render_page(md, Path(root)):
            stale.append(page.relative_to(root).as_posix())
    return stale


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
    root = Path.cwd()
    if args == ["--write"]:
        for md, page in doc_pairs(root):
            page.write_text(render_page(md, root), encoding="utf-8")
        print(f"docs: wrote {len(doc_pairs(root))} pages")
        return 0
    if args == ["--check"]:
        stale = stale_pages(root)
        if stale:
            print("docs: refused — these pages are not exactly what their Markdown makes; run "
                  f"`python -m wmj.harness.docs --write` and commit them (NF-5): {', '.join(stale)}", file=sys.stderr)
            return 1
        return 0
    print("usage: python -m wmj.harness.docs --check | --write", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
