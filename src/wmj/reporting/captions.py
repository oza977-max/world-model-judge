"""wmj.reporting.captions — the fixed caption templates (reporting ADR-R3).

In plain words: the sentence under each chart is written here, once,
and reviewed as part of the spec. The renderer fills in numbers where a
template has a slot; it never composes prose of its own at run time.
Every caption is at most three sentences (RP-5).

Chart 2 has two forms: the full ADR-R3 text, and the scoped form P2-C05's
preview uses. The full text's third sentence narrates the JU-6 switch
step, so the scoped form is the same text with that sentence removed. It
is *derived* from the full one, so the two can never drift apart.

Charts 1, 3 and 4 (P5-C01) are filled by functions that check every
number before printing it. A count above the number of runs, an unknown
band, or a confidence level the judge never reports is refused, never
printed under a chart. The Chart 1 text differs from ADR-R3's: that text
described a vertical range per run, but since the owner's ruling of
2026-10-22 (backlog A39 item 9) the chart plots each run's whole-answer
miss, in the model's own stated sizes, against one line. A caption must
describe the chart that is drawn (recorded for the next design review).
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from wmj.errors import WmjError

MAX_SENTENCES = 3  # RP-5

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")

CHART2_FULL = (
    "How wrong the model gets as it predicts further ahead. The dashed black "
    "line is how fast the world drifts away from itself — only the gap above "
    "that line is the model's fault. Past each task's marked step, exact paths "
    "stop being gradable and the judge switches to checking the overall pattern."
)


# Chart 1, amended for the A39 item 9 chart (backlog): dots in the model's own stated sizes, one line.
# Every fill function ends in `_checked`, so a future template edit that grows a fourth sentence is refused.
CHART1_TEMPLATE = (
    "Each dot is one test run: how far the outcome landed from the model's guess, measured in the "
    "model's own stated error sizes and combined over everything it predicts. The line marks the edge "
    "of the range the model called 90% likely; dots above it are the misses, circled in red. A model this "
    "confident should miss about {expected} of {n} times — it missed {observed}, which lands it in the "
    "{band} band drawn on the right."
)
CHART3_TEMPLATE = (  # ADR-R3 as amended by design-review-011: the graded step, and the familiar-region drift (A49 item 8)
    "When the model said it was {level}% sure about the next step, was it right that often? Of every 100 ranges "
    "it drew at 90% confidence, about 90 should contain the true outcome. The solid line is runs drawn from "
    "familiar territory, the training region, though a run can drift out of it later; the dashed lines are "
    "territory it never saw in training — an honest model's lines all hug the diagonal."
)
CHART4_HEAD = "Ordinary accuracy and the judge's trust horizon, side by side."  # ADR-R3 verbatim
CHART4_DISAGREE = "Ordinary error says {A} and {B} are equals; the judge does not."
# Owner decision 2026-10-26 (backlog A39 item 29): "equals" is said only of a pair equal by the
# pre-registered matching margin; any other disagreeing pair gets this form, which is always true.
# Owner decision 2026-10-26, after review pass 2: it names the column where B leads, so it never claims more
# than the table shows (B may lead in one column only).
CHART4_APART = "Ordinary error ranks {A} ahead of {B}; the judge trusts {B} further ahead on {task}, {region}."
# Code fix-check pass 1, R2-1 (owner decision 2026-12-28, "claim only matched"): the judge's disagreement about the
# two unrigged models shows only in columns marked † (not accuracy-matched), and no other pair can be named, so the
# caption claims nothing; it never says "equals" from a column that says the headline is not claimed there.
CHART4_UNCLAIMED = (
    "Ordinary error and the judge disagree on {A} and {B} only in columns marked † (not accuracy-matched), so no "
    "headline comparison is claimed in this table."
)
CHART4_AGREE = (
    "On this run the two rankings agree — the interesting case did not occur, and saying so plainly "
    "beats manufacturing one."
)
# Owner decision 2026-10-26 (review pass 3 of P5-C04): with fixture rows on the table, which are never
# compared, "the two rankings agree" is said of the real models only.
CHART4_AGREE_REAL = (
    "Among the real models, the two rankings agree — the interesting case did not occur, and saying so "
    "plainly beats manufacturing one."
)

# MU-5, publish and mark (models ADR-M3, reporting ADR-R2 and §3; P6-C02d): the words, exactly as the spec gives
# them, that every cell not accuracy-matched carries on the results page and in Chart 4's footnote. It is a mark
# beside the numbers, not a caption: Chart 4's caption keeps its fixed sentence forms (backlog A39 item 29).
ACCURACY_MARK = "not accuracy-matched; the headline comparison is not claimed here"

BANDS = ("green", "amber", "red")  # ADR-J4's three bands, as the verdict spells them
LEVELS_PERCENT = (50, 80, 90, 95)  # ADR-J2's four confidence levels


class CaptionLengthError(WmjError):
    """Raised when a caption exceeds RP-5's three-sentence limit."""


class CaptionSlotError(WmjError):
    """Raised when a number or name handed to a caption could not be true (ADR-R3: never print it)."""


def sentences(text: str) -> list[str]:
    """Split a caption into sentences at `. `, `! `, `? ` boundaries."""
    return [s for s in _SENTENCE_BOUNDARY.split(text.strip()) if s]


def sentence_count(text: str) -> int:
    return len(sentences(text))


def _drop_last_sentence(text: str) -> str:
    return " ".join(sentences(text)[:-1])


def _whole(name: str, value: object, low: int, high: int | None = None) -> int:
    if type(value) is not int or value < low or (high is not None and value > high):
        top = "" if high is None else f" and <= {high}"
        raise CaptionSlotError(f"{name} must be a plain whole number >= {low}{top}, got {type(value).__name__} {value!r}")
    return value


def _checked(text: str) -> str:
    if sentence_count(text) > MAX_SENTENCES:
        raise CaptionLengthError(f"RP-5: caption has {sentence_count(text)} sentences, limit is {MAX_SENTENCES}")
    return text


def format_expected(expected: float) -> str:
    """How an expected count is printed, on the chart and in its caption alike (display arithmetic).

    A whole number reads as one ("20"); otherwise three significant figures, never a rounded-away "0"."""
    shown = round(expected)
    return str(shown) if abs(expected - shown) < 1e-9 * max(1.0, abs(expected)) else f"{expected:.3g}"


def chart1_caption(*, expected: float, n: int, observed: int, band: str) -> str:
    """Chart 1's caption. `expected` is the verdict's n x p, shown rounded ("about"): display arithmetic."""
    n = _whole("n (the number of runs)", n, 1)
    observed = _whole("observed (the misses counted)", observed, 0, n)
    if type(expected) not in (int, float) or not math.isfinite(expected) or not 0.0 <= expected <= n:
        raise CaptionSlotError(f"expected must be a plain finite number of misses between 0 and n = {n}, got {type(expected).__name__} {expected!r}")
    if band not in BANDS:
        raise CaptionSlotError(f"band must be one of {BANDS}, got {band!r}")
    return _checked(CHART1_TEMPLATE.format(expected=format_expected(expected), n=n, observed=observed, band=band))


def chart3_caption(*, level: int) -> str:
    """Chart 3's caption, at one of the four confidence levels the judge reports (in percent)."""
    if type(level) is not int or level not in LEVELS_PERCENT:
        raise CaptionSlotError(f"level must be one of {LEVELS_PERCENT} (percent), got {level!r}")
    return _checked(CHART3_TEMPLATE.format(level=level))


def chart4_caption(
    disagreeing: tuple[str, str] | None,
    *,
    equals: bool | None = None,
    where: tuple[str, str] | None = None,
    fixtures_shown: bool = False,
    unclaimed: tuple[str, str] | None = None,
) -> str:
    """Chart 4's caption: the agreement form for None, else a disagreement form naming the two models.

    For a pair, `equals` must be stated: True only when the pair is equal by the pre-registered matching
    margin, the one case the caption may call them equals. Otherwise A is the model ordinary error ranks
    ahead, and `where` is the (task, region) whose trust horizon puts B ahead. `fixtures_shown` says the
    table holds fixture rows: they are never compared, so the agreement form then says "among the real
    models" (owner decision 2026-10-26: a fixture row may visibly disagree, by design). `unclaimed`, with no pair
    named, is the two unrigged models when the judge disagrees with ordinary error about them only in columns not
    accuracy-matched: the caption then says no headline comparison is claimed (code fix-check pass 1, R2-1)."""
    if type(fixtures_shown) is not bool:
        raise CaptionSlotError(f"fixtures_shown must be True or False, got {fixtures_shown!r}")
    if unclaimed is not None:
        if disagreeing is not None:
            raise CaptionSlotError(f"the caption names one pair: a named pair and an unclaimed one cannot both be "
                                   f"said, got {disagreeing!r} and unclaimed {unclaimed!r}")
        a, b = _two_names(unclaimed)
        return _checked(f"{CHART4_HEAD} {CHART4_UNCLAIMED.format(A=a, B=b)}")
    if disagreeing is None:
        return _checked(f"{CHART4_HEAD} {CHART4_AGREE_REAL if fixtures_shown else CHART4_AGREE}")
    a, b = _two_names(disagreeing)
    if type(equals) is not bool:
        raise CaptionSlotError(f"equals must be stated as True or False for a pair, got {equals!r}")
    if equals:
        return _checked(f"{CHART4_HEAD} {CHART4_DISAGREE.format(A=a, B=b)}")
    if type(where) is not tuple or len(where) != 2:
        raise CaptionSlotError(f"the apart form must say where the judge puts B ahead, as (task, region), got {where!r}")
    for name in where:
        _plain_name(name, "a task or region")
    return _checked(f"{CHART4_HEAD} {CHART4_APART.format(A=a, B=b, task=where[0], region=where[1])}")


def _two_names(pair: object) -> tuple[str, str]:
    if type(pair) is not tuple or len(pair) != 2:
        raise CaptionSlotError(f"the disagreeing models must be a pair of two names, got {pair!r}")
    a, b = pair
    for name in (a, b):
        _plain_name(name, "a model name")
    if a == b:
        raise CaptionSlotError(f"the pair must name two different models, got {pair!r}")
    return a, b


def _plain_name(name: object, label: str) -> None:
    if type(name) is not str or not name.strip() or name != name.strip() or "\n" in name or len(sentences(name)) != 1 or name[-1] in ".!?":
        raise CaptionSlotError(f"{label} in the caption must be one plain name, got {name!r}")


# The two-sentence Chart-2 caption: P2-C05's preview, and any chart with no switch line to point at (A39 item 21).
CHART2_SCOPED = _drop_last_sentence(CHART2_FULL)


def write_caption(path: Path, text: str) -> Path:
    """Write one rendered caption as UTF-8 text; refuse an over-long one."""
    if sentence_count(text) > MAX_SENTENCES:
        raise CaptionLengthError(
            f"RP-5: caption has {sentence_count(text)} sentences, limit is "
            f"{MAX_SENTENCES}: {text[:60]!r}..."
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write-then-replace so a reader never sees a half-written caption
    # (code-review-001, Panel E). `Path.replace` is the atomic rename;
    # reporting deliberately imports no `os` (TC-NF6-10 — the gate
    # caught the first draft of this very line).
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path
