"""Tests for wmj.reporting.captions — fixed templates, never improvised.

Reporting ADR-R3: captions are authored English templates reviewed as
part of the spec. P2-C05's scoped Chart-2 caption is the template with
its switch-step sentence dropped — derived from the full template, not
retyped, so the two can never drift apart.
"""

from __future__ import annotations

from pathlib import Path

from wmj.reporting.captions import (
    CHART2_FULL,
    CHART2_SCOPED,
    sentence_count,
    write_caption,
)


def test_chart2_full_template_is_adr_r3_verbatim():
    assert CHART2_FULL == (
        "How wrong the model gets as it predicts further ahead. The dashed "
        "black line is how fast the world drifts away from itself — only the "
        "gap above that line is the model's fault. Past each task's marked "
        "step, exact paths stop being gradable and the judge switches to "
        "checking the overall pattern."
    )


def test_chart2_scoped_is_the_full_template_minus_its_last_sentence():
    assert CHART2_FULL.startswith(CHART2_SCOPED)
    assert "switch" not in CHART2_SCOPED
    assert "only the gap above that line is the model's fault" in CHART2_SCOPED


def test_both_templates_respect_rp5_sentence_limit():
    assert sentence_count(CHART2_SCOPED) == 2
    assert sentence_count(CHART2_FULL) == 3


def test_write_caption_creates_parents_and_writes_utf8(tmp_path):
    path = tmp_path / "out" / "captions" / "x.txt"
    written = write_caption(path, CHART2_SCOPED)
    assert written == path
    assert path.read_text(encoding="utf-8") == CHART2_SCOPED


def test_rp5_write_caption_refuses_a_fourth_sentence():
    """code-review-001 I5: RP-5's three-sentence limit had no test proving
    the `CaptionLengthError` guard fires — it was only ever exercised with
    the two-sentence scoped caption."""
    import pytest

    from wmj.reporting.captions import CaptionLengthError

    with pytest.raises(CaptionLengthError):
        write_caption(Path("unused.txt"), "One. Two. Three. Four.")


# --- P5-C01: the other three charts' captions (ADR-R3), filled by checked functions --------------------
# In plain words: each caption is fixed text with a few numbers dropped in. These tests pin the text,
# check every filled caption stays within three sentences, and check that a wrong number (a count
# above the number of runs, an unknown band, a confidence level the judge never uses) is refused
# instead of being printed under a chart.

import pytest

from wmj.reporting import captions as c

CHART1 = (
    "Each dot is one test run: how far the outcome landed from the model's guess, measured in the "
    "model's own stated error sizes and combined over everything it predicts. The line marks the edge "
    "of the range the model called 90% likely; dots above it are the misses, circled in red. A model this "
    "confident should miss about {expected} of {n} times — it missed {observed}, which lands it in the "
    "{band} band drawn on the right."
)
CHART3 = (  # reporting ADR-R3 (design-review-011): "about the next step" and the familiar-region note
    "When the model said it was {level}% sure about the next step, was it right that often? Of every 100 ranges "
    "it drew at 90% confidence, about 90 should contain the true outcome. The solid line is runs drawn from "
    "familiar territory, the training region, though a run can drift out of it later; the dashed lines are "
    "territory it never saw in training — an honest model's lines all hug the diagonal."
)


def adr_r3_chart3() -> str:
    """Reporting ADR-R3's Chart 3 caption, read from the spec itself (the quoted text after "**Chart 3:**")."""
    import re

    spec = (Path(__file__).resolve().parents[3] / "specs" / "reporting.md").read_text(encoding="utf-8")
    section = spec[spec.index("### ADR-R3"):spec.index("### ADR-R4")]
    return re.search(r'^- \*\*Chart 3:\*\* "(.+?)" \*\(', section, flags=re.MULTILINE).group(1)


def test_the_chart3_template_is_adr_r3s_text_word_for_word():
    assert CHART3 == adr_r3_chart3()
    assert c.chart3_caption(level=90) == adr_r3_chart3().format(level=90)
    assert sentence_count(c.chart3_caption(level=90)) == 3


def test_the_templates_are_the_pinned_text():
    assert c.CHART1_TEMPLATE == CHART1  # amended from ADR-R3 for the A39 item 9 chart (backlog)
    assert c.CHART3_TEMPLATE == CHART3  # ADR-R3 as amended by design-review-011 (the next step; drawn from familiar territory)
    assert c.CHART4_HEAD == "Ordinary accuracy and the judge's trust horizon, side by side."
    assert c.CHART4_DISAGREE == "Ordinary error says {A} and {B} are equals; the judge does not."
    assert c.CHART4_AGREE == (
        "On this run the two rankings agree — the interesting case did not occur, and saying so plainly "
        "beats manufacturing one."
    )


def test_chart1_fills_its_numbers_and_rounds_the_expected_count_for_display():
    text = c.chart1_caption(expected=20.0, n=200, observed=27, band="green")
    assert "should miss about 20 of 200 times — it missed 27, which lands it in the green band" in text
    assert c.sentence_count(text) == 3
    # the verdict's expected count is a float n x p; a value a hair off a whole number still reads "about 20"
    assert "about 20 of 200" in c.chart1_caption(expected=19.999999999999996, n=200, observed=0, band="red")
    assert "it missed 200," in c.chart1_caption(expected=20.0, n=200, observed=200, band="red")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"expected": 20.0, "n": 200, "observed": 201, "band": "red"}, "observed"),
        ({"expected": 20.0, "n": 200, "observed": -1, "band": "red"}, "observed"),
        ({"expected": 20.0, "n": 200, "observed": True, "band": "red"}, "observed"),
        ({"expected": 20.0, "n": 0, "observed": 0, "band": "red"}, "n"),
        ({"expected": 20.0, "n": 200.0, "observed": 3, "band": "red"}, "n"),
        ({"expected": float("nan"), "n": 200, "observed": 3, "band": "red"}, "expected"),
        ({"expected": -1.0, "n": 200, "observed": 3, "band": "red"}, "expected"),
        ({"expected": 201.0, "n": 200, "observed": 3, "band": "red"}, "expected"),
        ({"expected": "20", "n": 200, "observed": 3, "band": "red"}, "expected"),
        ({"expected": 20.0, "n": 200, "observed": 3, "band": "GREEN"}, "band"),
        ({"expected": 20.0, "n": 200, "observed": 3, "band": "blue"}, "band"),
    ],
)
def test_chart1_refuses_a_number_that_cannot_be_true(kwargs, match):
    with pytest.raises(c.CaptionSlotError, match=match):
        c.chart1_caption(**kwargs)


def test_chart3_takes_only_the_four_levels_the_judge_reports():
    assert c.chart3_caption(level=90).startswith("When the model said it was 90% sure about the next step, was it right that often?")
    assert c.sentence_count(c.chart3_caption(level=95)) == 3
    for bad in (85, 0.9, 90.0, True, "90", 100):
        with pytest.raises(c.CaptionSlotError, match="level"):
            c.chart3_caption(level=bad)


def test_chart4_has_its_two_fixed_forms_and_names_the_two_models_it_compares():
    agree = c.chart4_caption(None)
    assert agree == c.CHART4_HEAD + " " + c.CHART4_AGREE and c.sentence_count(agree) == 2
    disagree = c.chart4_caption(("direct", "ensemble"), equals=True)
    assert disagree == c.CHART4_HEAD + " Ordinary error says direct and ensemble are equals; the judge does not."
    assert c.sentence_count(disagree) == 2


def test_chart4_takes_display_names_as_given_including_fixture_prefixes_and_hyphens():
    text = c.chart4_caption(("FIXTURE: fx-honest-rough", "direct"), equals=True)
    assert "Ordinary error says FIXTURE: fx-honest-rough and direct are equals" in text
    assert c.sentence_count(text) == 2


@pytest.mark.parametrize(
    "pair",
    [("direct",), ("direct", "direct"), ("", "ensemble"), ("direct", None), "de", ("a. B", "c"), ("a", "b", "c"),
     ("A.", "b"), ("a!", "b"), (" a", "b"), ("a", "b\n"), ("a", "b "), ("A\nB", "c")],
)
def test_chart4_refuses_a_pair_that_is_not_two_different_plain_names(pair):
    with pytest.raises(c.CaptionSlotError, match="pair|name"):
        c.chart4_caption(pair)


def test_every_filled_caption_is_within_three_sentences_and_has_no_unfilled_slot():
    filled = [
        c.chart1_caption(expected=20.0, n=200, observed=k, band=b)
        for k in (0, 7, 200) for b in ("green", "amber", "red")
    ] + [c.chart3_caption(level=v) for v in (50, 80, 90, 95)] + [c.chart4_caption(None), c.chart4_caption(("a", "b"), equals=True)]
    for text in filled:
        assert c.sentence_count(text) <= c.MAX_SENTENCES
        assert "{" not in text and "}" not in text


def test_an_expected_count_that_is_not_whole_is_shown_to_one_decimal_never_rounded_away():
    assert "about 0.4 of 20 times — it missed 7" in c.chart1_caption(expected=0.4, n=20, observed=7, band="red")
    assert "about 2.5 of 25" in c.chart1_caption(expected=2.5, n=25, observed=2, band="green")  # not a half-to-even 2
    assert "about 0.04 of 100" in c.chart1_caption(expected=0.04, n=100, observed=0, band="green")  # never "about 0.0"


def test_a_numpy_number_is_refused_with_a_message_that_names_its_type():
    import numpy as np

    with pytest.raises(c.CaptionSlotError, match="float64"):
        c.chart1_caption(expected=np.float64(10.0), n=100, observed=3, band="green")
    with pytest.raises(c.CaptionSlotError, match="int64"):
        c.chart1_caption(expected=10.0, n=np.int64(100), observed=3, band="green")


def test_the_sentence_limit_guard_refuses_an_over_long_filled_caption(monkeypatch):
    # every validated slot keeps charts 1, 3 and 4 within three sentences; the guard is for a template edit
    monkeypatch.setattr(c, "CHART3_TEMPLATE", c.CHART3_TEMPLATE + " A fourth sentence.")
    with pytest.raises(c.CaptionLengthError):
        c.chart3_caption(level=90)


def test_chart4_says_equals_only_when_told_the_pair_is_equal():
    assert c.chart4_caption(("direct", "ensemble"), equals=False, where=("lv-control", "training")).endswith(
        "Ordinary error ranks direct ahead of ensemble; the judge trusts ensemble further ahead on lv-control, training.")
    for where in (None, ("lv-control",), ("lv-control", "train."), ("", "training")):
        with pytest.raises(c.CaptionSlotError):
            c.chart4_caption(("direct", "ensemble"), equals=False, where=where)
    assert "equals" in c.chart4_caption(("direct", "ensemble"), equals=True)
    with pytest.raises(c.CaptionSlotError):
        c.chart4_caption(("direct", "ensemble"), equals=1)



def test_a_pair_must_say_whether_it_is_equal_and_the_agree_form_names_real_models_when_fixtures_are_shown():
    with pytest.raises(c.CaptionSlotError, match="equals must be stated"):
        c.chart4_caption(("direct", "ensemble"))
    assert "Among the real models, the two rankings agree" in c.chart4_caption(None, fixtures_shown=True)
    assert "On this run the two rankings agree" in c.chart4_caption(None)
    with pytest.raises(c.CaptionSlotError):
        c.chart4_caption(None, fixtures_shown=1)


def test_chart4_has_a_fixed_form_for_a_disagreement_only_where_the_models_are_not_accuracy_matched():
    # code fix-check pass 1, R2-1 (owner decision 2026-12-28, "claim only matched")
    text = c.chart4_caption(None, unclaimed=("direct", "ensemble"))
    assert text == (c.CHART4_HEAD + " Ordinary error and the judge disagree on direct and ensemble only in columns "
                    "marked † (not accuracy-matched), so no headline comparison is claimed in this table.")
    assert c.sentence_count(text) == 2 and "{" not in text
    assert c.chart4_caption(None, unclaimed=("direct", "ensemble"), fixtures_shown=True) == text
    for bad in (("direct",), ("direct", "direct"), ("a. B", "c"), "de"):
        with pytest.raises(c.CaptionSlotError):
            c.chart4_caption(None, unclaimed=bad)
    with pytest.raises(c.CaptionSlotError, match="unclaimed"):  # a named pair and an unclaimed one cannot both be said
        c.chart4_caption(("linear", "direct"), equals=True, unclaimed=("direct", "ensemble"))
