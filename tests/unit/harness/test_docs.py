"""The Markdown-to-HTML generator behind the spec-parity gate (NF-5; P6-C02b).

In plain words: these tests check each kind of Markdown the documents use becomes the expected HTML, that
anything that looks like HTML inside the Markdown is shown as text and never run, and that the same Markdown
always gives the same bytes.
"""

from __future__ import annotations

import pytest

from wmj.harness import docs


def body(markdown: str) -> str:
    return docs.render_body(markdown)


@pytest.mark.parametrize("markdown, html", [
    ("# Title", "<h1>Title</h1>"),
    ("### Third", "<h3>Third</h3>"),
    ("one\ntwo\n\nthree", "<p>one\ntwo</p>\n<p>three</p>"),
    ("**bold** and *it* and _it_ and `co<de>`", ("<p><strong>bold</strong> and <em>it</em> and <em>it</em> and "
                                                 "<code>co&lt;de&gt;</code></p>")),
    ("[a link](https://example.org/x?a=1&b=2)", '<p><a href="https://example.org/x?a=1&amp;b=2">a link</a></p>'),
    ("---", "<hr>"),
])
def test_each_construct_becomes_the_expected_html(markdown, html):
    assert body(markdown) == html


def test_lists_nest_by_indentation_and_numbers_make_ordered_lists():
    html = body("- a\n  - b\n  - c\n- d\n\n1. one\n2. two")
    assert html == ("<ul>\n<li>a\n<ul>\n<li>b</li>\n<li>c</li>\n</ul>\n</li>\n<li>d</li>\n</ul>\n"
                    "<ol>\n<li>one</li>\n<li>two</li>\n</ol>")


def test_a_list_item_continued_on_the_next_line_stays_one_item():
    assert body("- first line\n  carries on\n- second") == "<ul>\n<li>first line\ncarries on</li>\n<li>second</li>\n</ul>"


def test_a_table_with_an_alignment_row_becomes_a_table():
    html = body("| A | B |\n|---|:--:|\n| 1 | `x|y` |")
    assert html == ("<table>\n<thead>\n<tr><th>A</th><th>B</th></tr>\n</thead>\n<tbody>\n"
                    "<tr><td>1</td><td><code>x|y</code></td></tr>\n</tbody>\n</table>")


def test_fenced_code_is_kept_exactly_and_escaped():
    assert body("```python\nif a < b:\n    **x**\n```") == '<pre><code class="language-python">if a &lt; b:\n    **x**\n</code></pre>'


def test_a_block_quote_renders_its_content_inside():
    assert body("> **Note.** one\n> two\n>\n> - item") == ("<blockquote>\n<p><strong>Note.</strong> one\ntwo</p>\n"
                                                         "<ul>\n<li>item</li>\n</ul>\n</blockquote>")


@pytest.mark.parametrize("markdown", ["<script>alert(1)</script>", "the <sha> of a <spec-value>",
                                      "a & b < c > d \"q\""])
def test_html_inside_the_markdown_is_shown_as_text_never_passed_through(markdown):
    html = body(markdown)
    assert "<script" not in html and "<sha>" not in html and "&lt;" in html


def test_every_word_of_the_markdown_reaches_the_page(tmp_path):
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    for md, _ in docs.doc_pairs(root):
        text = docs.visible_text(docs.render_page(md, root))
        words = [w for w in docs.plain_words(md.read_text(encoding="utf-8")) if len(w) > 3]
        missing = [w for w in words if w not in text]
        assert not missing, (md.name, missing[:10])


def test_the_same_markdown_always_gives_the_same_bytes():
    sample = "# T\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n- x\n  - y\n\n```\ncode\n```\n"
    assert docs.render_body(sample) == docs.render_body(sample)


# ---- review of P6-C02b, pass 1 ----------------------------------------------------------------------------------


def test_bars_inside_a_cell_are_text_and_an_escaped_bar_is_a_bar():
    html = body("| a | b | c |\n|---|---|---|\n| x | unwrapped |q| exceeds | z \\| w |")
    assert "<td>unwrapped |q| exceeds</td>" in html and "<td>z | w</td>" in html and html.count("<td>") == 3


def test_a_row_that_fits_no_reading_of_the_header_is_refused_not_guessed():
    with pytest.raises(docs.DocsError, match="header has 2"):
        body("| a | b |\n|---|---|\n| 1 | 2 | 3 | 4 |")


def test_every_row_on_every_real_page_has_its_headers_number_of_cells():
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    for md, _ in docs.doc_pairs(root):
        page = docs.render_page(md, root)  # refuses, naming the row, if any row does not fit
        for table in page.split("<table>")[1:]:
            table = table.split("</table>")[0]
            width = table.split("</thead>")[0].count("<th>")
            rows = table.split("<tbody>")[1].split("</tr>")[:-1]
            assert all(row.count("<td>") == width for row in rows), md.name


def test_a_numbered_list_keeps_its_first_number():
    assert body("3. three\n4. four").startswith('<ol start="3">')
    assert body("1. one").startswith("<ol>")


def test_a_blank_line_between_items_does_not_split_the_list():
    assert body("- a\n\n- b") == "<ul>\n<li>a</li>\n<li>b</li>\n</ul>"


def test_bold_inside_bold_nests():
    assert body("**Scope (x **twelve later**, not nine):**") == (
        "<p><strong>Scope (x <strong>twelve later</strong>, not nine):</strong></p>")


def test_emphasis_inside_a_word_works_and_multiplication_is_left_alone():
    assert body("*un*rewritten") == "<p><em>un</em>rewritten</p>"
    assert body("2 * 3 * 4") == "<p>2 * 3 * 4</p>"


# ---- review of P6-C02b, pass 2 ----------------------------------------------------------------------------------


def test_a_table_written_without_spaces_around_its_walls_still_renders():
    assert body("|a|b|\n|---|---|\n|1|2|").count("<td>") == 2  # the every-bar reading, when spaced bars do not fit


def test_emphasis_inside_a_word_in_the_middle_of_a_line():
    assert body("an *un*rewritten note") == "<p>an <em>un</em>rewritten note</p>"


def test_a_fence_with_a_title_after_its_language_is_still_a_fence():
    assert body('```python title="x"\ncode\n```\n\nafter') == (
        '<pre><code class="language-python">code\n</code></pre>\n<p>after</p>')


def test_a_markdown_file_that_is_not_utf8_is_refused_by_name(tmp_path):
    (tmp_path / "specs").mkdir()
    bad = tmp_path / "specs" / "x.md"
    bad.write_bytes(b"caf\xe9\n")
    with pytest.raises(docs.DocsError, match="specs/x.md is not UTF-8"):
        docs.render_page(bad, tmp_path)


def test_a_table_refusal_names_the_file(tmp_path):
    (tmp_path / "specs").mkdir()
    md = tmp_path / "specs" / "y.md"
    md.write_text("| a | b |\n|---|---|\n| 1 | 2 | 3 | 4 |\n")
    with pytest.raises(docs.DocsError, match="specs/y.md: a table row"):
        docs.render_page(md, tmp_path)


def test_the_command_refuses_in_words_on_a_file_it_cannot_read(tmp_path, monkeypatch, capsys):
    from tests.unit.harness.test_confidentiality import _repo

    repo = _repo(tmp_path, {"specs/x.md": "ok\n"})
    (repo / "specs" / "x.md").write_bytes(b"caf\xe9\n")
    monkeypatch.chdir(repo)
    assert docs.main(["--write"]) == 1
    assert "docs: refused — specs/x.md is not UTF-8" in capsys.readouterr().err


# ---- review of P6-C02b, pass 3 ----------------------------------------------------------------------------------


def test_a_nul_character_is_refused_by_name(tmp_path):
    (tmp_path / "specs").mkdir()
    md = tmp_path / "specs" / "z.md"
    md.write_bytes(b"a\x001\x00b\n")
    with pytest.raises(docs.DocsError, match="specs/z.md contains a NUL"):
        docs.render_page(md, tmp_path)


def test_the_command_refuses_in_words_when_a_page_path_is_a_folder(tmp_path, monkeypatch, capsys):
    from tests.unit.harness.test_confidentiality import _repo

    repo = _repo(tmp_path, {"specs/x.md": "# X\n"})
    (repo / "specs" / "x.html").mkdir()
    monkeypatch.chdir(repo)
    assert docs.main(["--write"]) == 1
    assert "docs: refused —" in capsys.readouterr().err
