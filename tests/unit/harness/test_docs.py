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
