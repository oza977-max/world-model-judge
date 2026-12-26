"""Tests for wmj.judge.limitations — the judge's own admissions, word for word (JU-10, ADR-J7, TC-JU10-01).

In plain words: every verdict must say, in fixed wording that nobody can quietly soften, what this judge
cannot do. The expected sentences are read straight out of the judge spec's ADR-J7 list (the numbered,
quoted sentences under its heading), so the code cannot drift from the reviewed text: the code's list must
be exactly that list, word for word, in the same order, none missing and none added. The tests also check
that the list still covers JU-10's mandatory topics, and pin the four things the verdict lists as never
tested.
"""

from __future__ import annotations

import re
from pathlib import Path

from wmj.judge.limitations import JU10_DISCLOSURES, NOT_TESTED

SPEC = Path(__file__).resolve().parents[3] / "specs" / "judge.md"
ITEM = re.compile(r'^(\d+)\. `"(.+)"`$')


def adr_j7_sentences() -> tuple[str, ...]:
    """The numbered, quoted sentences of judge ADR-J7, in the spec's order (numbered 1, 2, 3, ... with no gap)."""
    text = SPEC.read_text(encoding="utf-8")
    start = text.index("### ADR-J7")
    end = text.index("\n## ", start)
    found = [ITEM.match(line) for line in text[start:end].splitlines()]
    items = [(int(m.group(1)), m.group(2)) for m in found if m]
    assert [n for n, _ in items] == list(range(1, len(items) + 1)), "ADR-J7's list must be numbered 1, 2, 3, ... in order"
    return tuple(sentence for _, sentence in items)


def test_tc_ju10_01_the_disclosures_are_the_adr_j7_list_word_for_word_in_order():
    expected = adr_j7_sentences()
    assert len(expected) >= 7  # the spec's list was read, not an empty match
    assert isinstance(JU10_DISCLOSURES, tuple)
    assert JU10_DISCLOSURES == expected


def test_tc_ju10_01_the_list_still_covers_ju10s_mandatory_topics():
    text = [s.lower() for s in JU10_DISCLOSURES]
    topics = {
        "middle of the distribution only": "validates the middle of the distribution",
        "toy, not the field": "toy world validates the judging harness",
        "single author: blind, not independent": "single author",
        "borrowed mechanism, not the whole practice": "borrows banking's backtesting",
        "thresholds are modelling choices": "thresholds and metric choices are modelling decisions",
        "no genuine off-model surprises (WD-8)": "no genuine off-model surprises",
        "passive prediction, not action selection": "passive prediction, not a closed-loop decision",
    }
    for topic, phrase in topics.items():
        assert any(phrase in s for s in text), topic


def test_the_disclosures_are_plain_strings_with_no_placeholders_or_formatting_slots():
    for text in JU10_DISCLOSURES:
        assert type(text) is str and text.strip() == text and text.endswith(".")
        assert "{" not in text and "}" not in text and "%s" not in text


def test_the_not_tested_list_is_the_four_entries_the_spec_names():
    assert NOT_TESTED == (
        "genuine off-model surprises (WD-8)",
        "closed-loop action selection",
        "ongoing monitoring",
        "the JU-10 disclosures cover the rest of this list",
    )


def test_the_disclosures_state_the_single_author_blind_not_independent_point_in_the_text_itself():
    third = JU10_DISCLOSURES[2].lower()
    assert "single author" in third and "does not mean" in third and "independence" in third
