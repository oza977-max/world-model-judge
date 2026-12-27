"""results.html: everything escaped, nothing fetched, the model card first, fixtures labelled.

In plain words: the page is plain text glued into HTML, so these tests check that a name can never turn
into markup, that the page links only its own images, and that a fixture model's section says in words
what it is. The MU-5 block (P6-C02d) prints every accuracy-match cell and marks each one that is not matched.
"""

from __future__ import annotations

import re

import pytest

from wmj.reporting import page, style

CARD = ("first limit", "second <limit> & more")
NEVER = ("never this",)
CODE = page.CodeRecord("2" * 40, ("src/wmj/a.py",))
MARK = "not accuracy-matched; the headline comparison is not claimed here"


def _cell(task="lv-control", region="training", baseline="persistence", a=0.3, b=0.32, matched=True, world="lv"):
    return page.AccuracyCell(world, task, region, baseline, a, b, a - b, matched)


ACCURACY = page.AccuracyRecord("direct", "ensemble", 0.05, (_cell(), _cell(baseline="linear", a=0.62, b=0.6)))


def _section(name="direct", is_fixture=False, tasks=("lv-control", "lv-planning")):
    shown = page.Shown("charts/x.png", "a caption")
    exceptions = tuple((t, r, s, page.Shown(f"charts/{t}-{r}-h{s}.png", f"{t} {r} {s}"))
                       for t in tasks for r in ("training", "out-of-range") for s in (1, 4))
    return page.ModelSection(name, is_fixture, shown, shown, exceptions, "an action sentence")


def _world(*models):
    return page.WorldSection("lv", page.Shown("charts/lv-comparison.png", "table caption"), models or (_section(),))


def test_every_text_is_escaped_so_a_name_never_becomes_markup():
    html = page.render_page(CODE, ACCURACY, CARD, NEVER, (_world(_section(name='<script>alert("x")</script>')),))
    assert "<script" not in html and "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in html
    assert "second &lt;limit&gt; &amp; more" in html


def test_the_page_is_static_and_links_only_its_own_images():
    html = page.render_page(CODE, ACCURACY, CARD, NEVER, (_world(),))
    assert "<script" not in html and "http://" not in html and "https://" not in html
    sources = [part.split('"')[0] for part in html.split('src="')[1:]]
    assert sources and all(s.startswith("charts/") and s.endswith(".png") for s in sources)


def test_the_model_card_and_methods_note_come_before_any_chart():
    html = page.render_page(CODE, ACCURACY, CARD, NEVER, (_world(),))
    first_chart = html.index("<img")
    assert html.index(page.CARD_HEADING) < html.index(page.NEVER_TESTED_HEADING) < html.index(page.METHODS_HEADING) < first_chart
    assert html.index(page.escape(page.METHODS_NOTE)) < first_chart


def test_a_tasks_exception_charts_sit_side_by_side_in_one_row():
    html = page.render_page(CODE, ACCURACY, CARD, NEVER, (_world(),))
    rows = html.split('<div class="row">')[1:]
    assert len(rows) == 2  # one row per task
    assert all(row.split("</div>")[0].count("<figure>") == 4 for row in rows)  # its regions and steps together


def test_a_fixture_section_is_labelled_in_words():
    html = page.render_page(CODE, ACCURACY, CARD, NEVER, (_world(_section(), _section(name="fx-brittle", is_fixture=True)),))
    assert "FIXTURE: fx-brittle" in html and page.escape(style.FIXTURE_LABEL) in html
    plain = page.render_page(CODE, ACCURACY, CARD, NEVER, (_world(),))
    assert page.escape(style.FIXTURE_LABEL) not in plain


@pytest.mark.parametrize(
    "args",
    [((), NEVER, None), (CARD, (), None), (CARD, NEVER, ())],
)
def test_a_page_without_its_model_card_or_results_is_refused(args):
    limitations, never, worlds = args
    with pytest.raises(page.PageError):
        page.render_page(CODE, ACCURACY, limitations, never, (_world(),) if worlds is None else worlds)


def test_only_text_goes_on_the_page():
    with pytest.raises(page.PageError):
        page.escape(3)


def test_attribute_values_are_escaped_too():
    shown = page.Shown("charts/x.png", 'say "hi" & <b>it\'s</b>')
    model = page.ModelSection("direct", False, shown, shown, (), "an action sentence")
    html = page.render_page(CODE, ACCURACY, CARD, NEVER, (page.WorldSection("lv", shown, (model,)),))
    assert 'alt="say &quot;hi&quot; &amp; &lt;b&gt;it&#x27;s&lt;/b&gt;"' in html and 'alt="say "' not in html



def test_chart_rows_are_an_equal_column_grid_at_most_two_wide_so_no_chart_is_stretched():
    # review of P5-C04, pass 2: a flex row stretched a lone chart on its line to twice the others' size
    assert "grid-template-columns: repeat(auto-fill, minmax(min(560px, 100%), 1fr))" in page.STYLE
    assert "flex" not in page.STYLE



def test_the_comparison_table_scrolls_in_its_own_box_rather_than_shrinking_on_a_narrow_screen():
    html = page.render_page(CODE, ACCURACY, CARD, NEVER, (_world(),))
    assert '<div class="scroll"><img src="charts/lv-comparison.png"' in html
    assert html.count('<div class="scroll">') == 1  # only the table: the other charts shrink with the page
    assert ".scroll { overflow-x: auto; }" in page.STYLE


def test_the_pages_claims_are_pinned_word_for_word():
    # code-review-004: flipping "not a finding" or "must be byte-for-byte identical" passed every test
    assert ("A model whose name starts with “FIXTURE:” is a deliberately broken test model; a fault found in "
            "it is the instrument working, not a finding.") in page.INTRO
    assert ("the whole run is repeated ten times, in separate processes, and the verdict files must be "
            "byte-for-byte identical every time.") in page.METHODS_NOTE
    assert "That check is a best-effort tripwire, not a guarantee" in page.METHODS_NOTE
    assert page.ACTION_BASELINE.endswith("This is expected and is not a finding.")
    assert page.ACTION_FIXTURE.endswith("the instrument working, not a finding.")


@pytest.mark.parametrize(
    "blind, fixture, baseline, expected",
    [
        (False, False, False, "Responds to its action lever: its guess or its error bar moved in 5 of 48"),
        (False, True, True, "Responds to its action lever"),
        (True, False, True, "Ignores its action lever, by construction"),
        (True, True, False, "Ignores its action lever: it is a deliberately broken test model"),
        (True, False, False, "Flagged (MU-3): this model's guess and error bar did not change with the action lever in any of 48"),
    ],
)
def test_the_action_sentence_never_calls_a_baseline_or_a_fixture_a_finding(blind, fixture, baseline, expected):
    assert page.action_sentence(blind, 48, 0 if blind else 5, is_fixture=fixture, is_baseline=baseline).startswith(expected)


# --- P6-C02c: the step-1 charts are identical across a world's two tasks, and the page says so (ADR-R2) --------


def test_beside_each_models_step_one_charts_the_page_says_the_two_tasks_charts_are_identical():
    assert page.STEP_ONE_NOTE == (
        "The calibration chart and the miss charts are graded one step ahead, at step 1, the only step a model "
        "states a range for. The step is the same for both tasks and no task tolerance enters these numbers, so "
        "a model's charts for the two tasks are identical; both are drawn, each under its task's name."
    )
    html = page.render_page(CODE, ACCURACY, CARD, NEVER, (_world(_section(), _section(name="ensemble")),))
    note = page.escape(page.STEP_ONE_NOTE)
    assert html.count(note) == 2  # once per model section
    for section in [s for s in html.split("<h3>")[1:] if not s.startswith(page.NEVER_TESTED_HEADING)]:  # the model sections
        figures = section.split("<figure>")
        assert note in figures[2] and section.index(note) < section.index("<h4>")  # after the calibration chart, before the miss rows


def test_tc_mu6_10_the_code_record_is_one_marked_block_naming_the_commit_and_each_changed_path():
    html = page.render_page(page.CodeRecord("3" * 40, ("pyproject.toml", "src/wmj/<b>.py")), ACCURACY, CARD, NEVER, (_world(),))
    begin, end = page.CODE_RECORD_BEGIN, page.CODE_RECORD_END
    assert html.count(begin) == html.count(end) == 1 and html.index(begin) < html.index(end) < html.index("<img")
    block = html[html.index(begin):html.index(end) + len(end)]
    assert "3" * 40 in block and "<li><code>pyproject.toml</code></li>" in block
    assert "<li><code>src/wmj/&lt;b&gt;.py</code></li>" in block  # a path is text, never markup


def test_tc_mu6_10_with_no_change_since_the_freeze_the_page_says_so():
    html = page.render_page(page.CodeRecord("4" * 40, ()), ACCURACY, CARD, NEVER, (_world(),))
    block = html[html.index(page.CODE_RECORD_BEGIN):html.index(page.CODE_RECORD_END)]
    assert page.escape(page.NOTHING_CHANGED) in block and "<li>" not in block


@pytest.mark.parametrize("code", [None, ("4" * 40, ()), page.CodeRecord("", ()), page.CodeRecord("4" * 40, ["a"])])
def test_the_code_record_is_required(code):
    with pytest.raises(page.PageError):
        page.render_page(code, ACCURACY, CARD, NEVER, (_world(),))


# ---- MU-5: the accuracy-match block (P6-C02d; TC-MU5-01, TC-MU5-06) -------------------------------------------

BEGIN, END = "<!-- wmj:accuracy-match:begin -->", "<!-- wmj:accuracy-match:end -->"
SOME = page.AccuracyRecord("direct", "ensemble", 0.05, (
    _cell(),  # well under: matched
    _cell(baseline="linear", a=0.1, b=0.05, matched=False),  # exactly the margin
    _cell(task="lv-planning", region="out-of-range", a=-0.4, b=0.1, matched=False),  # over
))


def _block(html):
    assert html.count(BEGIN) == 1 and html.count(END) == 1
    return html[html.index(BEGIN):html.index(END) + len(END)]


def test_the_mark_is_the_specs_words_exactly():
    assert page.ACCURACY_MARK == MARK


def test_tc_mu5_06_every_cell_is_printed_and_each_unmatched_one_reads_the_mark_exactly():
    html = page.render_page(CODE, SOME, CARD, NEVER, (_world(),))
    block = _block(html)
    rows = re.findall(r"<tr>(.*?)</tr>", block, re.S)
    assert len(rows) == 1 + len(SOME.cells)  # a header row, then one row per cell
    assert re.findall(r"<th>(.*?)</th>", rows[0]) == ["world", "task", "region", "baseline", "direct", "ensemble",
                                                       "difference (direct minus ensemble)", "result"]
    for row, cell in zip(rows[1:], SOME.cells, strict=True):
        texts = re.findall(r"<td>(.*?)</td>", row)
        assert texts == [cell.world, cell.task, cell.region, cell.baseline, repr(cell.skill_a), repr(cell.skill_b),
                         repr(cell.difference), "matched" if cell.matched else MARK]
    assert html.count(MARK) == 2 == block.count(MARK)
    assert page.SOME_NOT_MATCHED.format(k=2, n=3) in block and page.ALL_MATCHED.format(margin="0.05") not in block


def test_when_every_cell_is_matched_the_block_says_so_in_one_plain_sentence():
    block = _block(page.render_page(CODE, ACCURACY, CARD, NEVER, (_world(),)))
    assert page.ALL_MATCHED.format(margin="0.05") in block and MARK not in block


def test_the_block_sits_after_the_code_record_and_before_any_world():
    html = page.render_page(CODE, SOME, CARD, NEVER, (_world(),))
    assert html.index("<!-- wmj:code-record:end -->") < html.index(BEGIN) < html.index(END) < html.index("World: lv")


def test_the_block_explains_the_strict_margin_and_names_the_pair_escaped():
    record = page.AccuracyRecord("<a>", "b&c", 0.05, (_cell(),))
    block = _block(page.render_page(CODE, record, CARD, NEVER, (_world(),)))
    assert "<a>" not in block and "&lt;a&gt;" in block and "b&amp;c" in block
    note = " ".join(page.ACCURACY_NOTE.split())
    assert "less than the pre-registered margin" in note and "exactly {margin} is not matched" in note
    assert "published unchanged" in note and "never re-run" in note


@pytest.mark.parametrize("record", [
    None, (), page.AccuracyRecord("direct", "ensemble", 0.05, ()),
    page.AccuracyRecord("direct", "direct", 0.05, (_cell(),)),
    page.AccuracyRecord("direct", "ensemble", 0.05, [_cell()]),
    page.AccuracyRecord("direct", "ensemble", 0.05, (("lv",),)),
    page.AccuracyRecord("direct", "ensemble", "0.05", (_cell(),)),
    page.AccuracyRecord("direct", "ensemble", 0.05, (_cell(matched=None),)),
    page.AccuracyRecord("direct", "ensemble", 0.05, (_cell(a=1),)),
])
def test_the_accuracy_record_is_required_and_checked(record):
    with pytest.raises(page.PageError, match="accuracy"):
        page.render_page(CODE, record, CARD, NEVER, (_world(),))
