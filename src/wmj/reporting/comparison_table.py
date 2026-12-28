"""wmj.reporting.comparison_table — Chart 4, the comparison table (reporting ADR-R2, RP-4).

In plain words: every model judged on one world, one row each, set side by side.
- **Ordinary error.** The first columns give each model's rank on ordinary error: its CRPS on the control
  task, in the training region, one step ahead. Its skill against the two simple baselines sits beside the
  rank, so an error number never appears alone (ADR-J1).
- **Trust horizon.** The other columns give, for every task and region, how far ahead the judge says the
  model can be trusted, in steps, in world time and as a share of the world's natural cycle ("—" where the
  world has none). A horizon the judge marks `capped` never left the tolerance before the last step it is
  graded on, so it is only a floor: its cell reads "≥ N steps", with "≥" before its world time and cycle
  share too, never a bare N that would look like a measured limit (TC-JU7-03).
- **Disagreement.** Where ordinary error puts one real model strictly ahead of another and some
  trust-horizon column puts it strictly behind, both rows are marked "⇄ disagree". When no pair
  disagrees, the caption says so plainly, and no row is marked, because the marker is not decoration
  (TC-RP4-02).
- **The caption names one disagreeing pair** (owner decision 2026-10-26). It may call the two models
  "equals" only when they are equal by the pre-registered test: their one-step skill scores against both
  baselines differ by strictly less than the matching margin (MU-5's own strict test, as
  `harness.prereg.within_matching_margin` makes it; exactly the margin is not equal, P6-C02d). Such a pair
  is preferred, and among those the closest on ordinary error. Otherwise the caption names the closest
  disagreeing pair and says only what the table shows: "Ordinary error ranks A ahead of B; the judge
  trusts B further ahead on {task}, {region}", naming the column where B's lead is largest.
- **The headline is claimed only where the two unrigged models are matched** (owner decision 2026-12-28, code
  fix-check pass 1, R2-1). For the two unrigged models `wmj run` compares (the accuracy pair), the caption's claim
  may rest only on a column that is accuracy-matched (no "†" below): the pair can be named only if the judge
  trusts the second model strictly further ahead in at least one such column, and the column the caption names
  is the largest lead among those columns only. It may call them "equals" only if the ordinary-error column
  (control task, training) is matched too. When the pair's disagreement shows only in "†" columns and no other
  pair can be named, the caption says so in one fixed sentence: "Ordinary error and the judge disagree on A and B
  only in columns marked † (not accuracy-matched), so no headline comparison is claimed in this table." Any other
  pair (a real model against a baseline, say) makes no MU-5 claim and is named exactly as above. The table itself
  is unchanged: its "⇄ disagree" marks, its "†" marks and its footnote stay as they are.
- **Fixtures.** Fixture rows are shown, labelled and tinted, but never marked and never named in the
  caption: a deliberately broken model is not a finding (MU-4).
- **Not accuracy-matched (MU-5, P6-C02d).** `wmj run` hands over its accuracy-match cells (`accuracy`), one per
  (task, region, baseline); this module reads them and computes none. Each column belongs to one (task, region):
  the ordinary-error column to (control task, training), each trust-horizon column to its own. A column where
  either baseline's cell is not matched gets "†" after the first line of the two unrigged models' cells (and only
  theirs: a fixture is never marked), and a footnote under the table reads "† not accuracy-matched; the headline
  comparison is not claimed here", naming each such (task, region) and the baselines it missed against. Every
  number stays exactly as it was; the caption keeps its fixed sentence forms (backlog A39 item 29), and never
  claims the headline from a "†" column (above). The spec
  places the mark there (reporting ADR-R2): on the two models' cells, with the words in the table's footnote.

The control task is the one with the tightest tolerance: that is how the worlds define it, and the verdict
does not carry a task's kind. Ranks and markers compare verdict numbers for display; nothing here computes
a judgment (reporting §4). A block that does not add up is refused before anything is drawn or written.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.table import Table

from wmj.errors import WmjError
from wmj.reporting import captions, style
from wmj.reporting.envelope import ChartPaths, chart_paths, read_envelope

TRAINING = "training"
MARK_SYMBOL = "†"  # after the first line of an unrigged model's cell in a column not accuracy-matched (MU-5)
MATCH_BASELINES = ("persistence", "linear")  # the skill block's two comparators, in its own order
ACCURACY_FIELDS = frozenset({"world", "task", "region", "baseline", "model_a", "model_b", "matched"})  # read here
DISAGREE = "⇄ disagree"
DISAGREE_FILL = "#fbefc4"  # a light highlight for marked rows
FIXTURE_FILL = "#fbe6d2"  # a light tint of the fixture orange for fixture rows (the orange itself is for words)
HEADER_FILL = "#f2f2f2"
CHAR_INCHES = 0.062  # a generous average character width at the table's 7.5 pt, so columns never clip
SKILL_KEYS = frozenset({"task", "region", "vs_persistence", "vs_linear", "crps"})
HORIZON_KEYS = frozenset({"task", "region", "tolerance", "steps", "world_time", "natural_units", "capped"})
AT_LEAST = "≥ "  # before every unit of a capped horizon (A41 item 9)


class ComparisonBlockError(WmjError):
    """The envelopes for one world cannot be set out as Chart 4 specifies; nothing is drawn."""


@dataclass(frozen=True)
class Horizon:
    steps: int
    world_time: float
    natural_units: str | None
    capped: bool = False  # the judge's `capped`: never left tolerance up to the cap, so the number is a floor


@dataclass(frozen=True)
class Row:
    """One model's row: its name, flags, its ordinary-error entry and its trust horizon per column."""

    name: str
    is_fixture: bool
    crps: float
    vs_persistence: float
    vs_linear: float
    horizons: tuple[Horizon, ...]  # in `Comparison.columns` order


@dataclass(frozen=True)
class Comparison:
    """Chart 4's content for one world, in display order (ordinary-error rank, then name)."""

    world: str
    control_task: str
    columns: tuple[tuple[str, str], ...]  # (task, region)
    rows: tuple[Row, ...]
    ranks: tuple[int, ...]
    marked: tuple[bool, ...]
    caption_pair: tuple[str, str] | None
    pair_matched: bool  # the caption pair is equal by the pre-registered margin, so "equals" is true
    lead_column: tuple[str, str] | None  # where the judge puts the caption's second model furthest ahead
    margin: float  # the pre-registered matching margin (MU-5), named in the footnote
    accuracy_pair: tuple[str, str] | None  # the two unrigged models MU-5 compares, as `wmj run` names them
    unmatched: tuple[tuple[str, str, tuple[str, ...]], ...]  # (task, region, baselines missed), in column order
    # the accuracy pair, better-CRPS first, when the judge disagrees about it only in "†" columns and the caption
    # names no pair: the caption then says no headline comparison is claimed (code fix-check pass 1, R2-1)
    unclaimed_pair: tuple[str, str] | None = None


@dataclass(frozen=True)
class ComparisonFigure:
    figure: Figure
    table: Table
    comparison: Comparison
    caption: str


def _number(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:  # an int too large for a float
        return False


def _entries(block: object, name: str, keys: frozenset, label: str) -> list[dict]:
    if not isinstance(block, dict) or set(block) != {name} or not isinstance(block[name], list) or not block[name]:
        raise ComparisonBlockError(f"ADR-R2 Chart 4: {label} must be {{{name!r}: [...]}} with entries (judge §5)")
    for entry in block[name]:
        if not isinstance(entry, dict) or set(entry) != keys:
            raise ComparisonBlockError(f"ADR-R2 Chart 4: each {label} entry needs exactly {sorted(keys)}")
        if type(entry["task"]) is not str or not entry["task"] or type(entry["region"]) is not str or not entry["region"]:
            raise ComparisonBlockError(f"ADR-R2 Chart 4: a {label} entry's task and region must be non-empty text")
    keyed = [(e["task"], e["region"]) for e in block[name]]
    if len(set(keyed)) != len(keyed):
        raise ComparisonBlockError(f"ADR-R2 Chart 4: {label} has two entries for one (task, region)")
    return block[name]


def _columns(horizons: list[dict]) -> tuple[tuple[str, str], ...]:
    """Tasks in verdict order; within each, `training` first, then the other regions in verdict order."""
    tasks = list(dict.fromkeys(e["task"] for e in horizons))
    columns = []
    for task in tasks:
        regions = [e["region"] for e in horizons if e["task"] == task]
        if TRAINING not in regions:
            raise ComparisonBlockError(f"ADR-R2 Chart 4: task {task!r} has no {TRAINING!r} trust horizon (ADR-W4)")
        columns += [(task, TRAINING)] + [(task, r) for r in regions if r != TRAINING]
    return tuple(columns)


def _control_task(horizons: list[dict]) -> str:
    tolerances: dict[str, float] = {}
    for entry in horizons:
        tol = entry["tolerance"]
        if not _number(tol) or tol <= 0:
            raise ComparisonBlockError(f"ADR-R2 Chart 4: tolerance must be a positive number, got {tol!r}")
        if tolerances.setdefault(entry["task"], tol) != tol:
            raise ComparisonBlockError(f"ADR-R2 Chart 4: task {entry['task']!r} states two tolerances")
    tightest = min(tolerances.values())
    control = [task for task, tol in tolerances.items() if tol == tightest]
    if len(control) != 1:
        raise ComparisonBlockError(
            f"ADR-R2 Chart 4: tasks {control} share the tightest tolerance; the control task is ambiguous"
        )
    return control[0]


def _tolerances(horizons: list[dict]) -> tuple[tuple[str, float], ...]:
    """Each task's one tolerance, in verdict order (checked by `_control_task`)."""
    return tuple({e["task"]: e["tolerance"] for e in horizons}.items())


def _row(env, columns, tolerances, control: str) -> Row:
    skill = {(e["task"], e["region"]): e for e in _entries(env.verdict.get("skill"), "per_task_region", SKILL_KEYS, "skill")}
    horizons = _entries(env.verdict.get("trust_horizons"), "per_task", HORIZON_KEYS, "trust_horizons")
    _control_task(horizons)  # each task states one positive tolerance
    if _columns(horizons) != columns or _tolerances(horizons) != tolerances:
        raise ComparisonBlockError(
            f"ADR-R2 Chart 4: {env.model_name!r} was judged on different tasks, regions or tolerances from the others"
        )
    entry = skill.get((control, TRAINING))
    if entry is None:
        raise ComparisonBlockError(f"ADR-R2 Chart 4: {env.model_name!r} has no skill entry for ({control!r}, {TRAINING!r})")
    for key in ("crps", "vs_persistence", "vs_linear"):
        if not _number(entry[key]) or (key == "crps" and entry[key] < 0):
            raise ComparisonBlockError(f"ADR-R2 Chart 4: {env.model_name!r} skill {key} must be a finite number, got {entry[key]!r}")
    by_key = {(e["task"], e["region"]): e for e in horizons}
    cells = []
    for column in columns:
        h = by_key[column]
        if type(h["steps"]) is not int or h["steps"] < 0 or not _number(h["world_time"]) or h["world_time"] < 0:
            raise ComparisonBlockError(f"ADR-R2 Chart 4: {env.model_name!r} trust horizon {column} is not a valid length")
        if h["natural_units"] is not None and (type(h["natural_units"]) is not str or not h["natural_units"].strip()):
            raise ComparisonBlockError(f"ADR-R2 Chart 4: {env.model_name!r} natural_units must be text or null")
        if type(h["capped"]) is not bool:
            raise ComparisonBlockError(f"ADR-R2 Chart 4: {env.model_name!r} trust horizon {column} capped must be true or false, got {h['capped']!r}")
        cells.append(Horizon(h["steps"], h["world_time"], h["natural_units"], h["capped"]))
    return Row(env.model_name, env.is_fixture, entry["crps"], entry["vs_persistence"], entry["vs_linear"], tuple(cells))


def _discordant(a: Row, b: Row) -> bool:
    """Ordinary error puts one strictly ahead; some trust-horizon column puts the other strictly ahead."""
    if a.crps == b.crps:
        return False
    a_first = a.crps < b.crps
    return any((ha.steps < hb.steps) if a_first else (ha.steps > hb.steps) for ha, hb in zip(a.horizons, b.horizons, strict=True))


def disagreements(rows: tuple[Row, ...]) -> list[tuple[Row, Row]]:
    """Every discordant pair of real (non-fixture) models (owner decision 2026-10-26: strict pairs, no fixtures)."""
    real = [r for r in rows if not r.is_fixture]
    return [(a, b) for i, a in enumerate(real) for b in real[i + 1:] if _discordant(a, b)]


def matched(a: Row, b: Row, margin: float) -> bool:
    """Equal by the pre-registered test: one-step skill against each baseline strictly within the matching margin
    (MU-5; a difference of exactly the margin is not equal, P6-C02d)."""
    return abs(a.vs_persistence - b.vs_persistence) < margin and abs(a.vs_linear - b.vs_linear) < margin


def _ordered(pair: tuple[Row, Row]) -> tuple[Row, Row]:
    """The pair better-CRPS model first, ties broken by name."""
    return tuple(sorted(pair, key=lambda r: (r.crps, r.name)))


def _closest(pairs: list[tuple[Row, Row]], margin: float, *,
             barred: frozenset[str] = frozenset()) -> tuple[tuple[str, str] | None, bool]:
    """The pair the caption names, better-CRPS model first, and whether it may be called equal.

    A pair equal by the pre-registered margin is preferred; among the candidates, the closest on ordinary
    error (ratio of the larger CRPS to the smaller), ties broken by name. The pair whose names are `barred`
    is never called equal (the accuracy pair when its ordinary-error column is not accuracy-matched, R2-1)."""
    if not pairs:
        return None, False
    equal = [pair for pair in pairs if matched(*pair, margin) and frozenset(r.name for r in pair) != barred]
    candidates = equal or pairs

    def closeness(pair):
        better, worse = _ordered(pair)
        ratio = math.inf if better.crps == 0 else worse.crps / better.crps
        return (ratio, better.name, worse.name)

    better, worse = _ordered(min(candidates, key=closeness))
    return (better.name, worse.name), bool(equal)


def _check_margin(margin: object) -> float:
    if type(margin) is not float or not 0.0 < margin < 1.0:
        raise ComparisonBlockError(f"ADR-R2 Chart 4: the matching margin must be a number strictly between 0 and 1 (MU-5), got {margin!r}")
    return margin


def _unmatched(accuracy: object, world: str, rows: list[Row], columns: tuple[tuple[str, str], ...]):
    """The accuracy pair and every column not accuracy-matched, read from `wmj run`'s cells for this world.

    Nothing is computed: a cell says `matched` or not, and a column is unmatched when any of its cells is not.
    A cell this table cannot place (another world, a model not on the table, a fixture, an unknown column or
    baseline) is refused, so a mark can never land on the wrong cell or go missing."""
    if not isinstance(accuracy, (list, tuple)):
        raise ComparisonBlockError("ADR-R2 Chart 4: the accuracy-match cells must be a list, one per (task, region, "
                                   "baseline) (MU-5)")
    if not accuracy:
        return None, ()
    by_name = {r.name: r for r in rows}
    pairs, missed = set(), {}
    for cell in accuracy:
        if not isinstance(cell, dict) or not ACCURACY_FIELDS <= set(cell):
            raise ComparisonBlockError(f"ADR-R2 Chart 4: each accuracy-match cell needs {sorted(ACCURACY_FIELDS)} (MU-5)")
        if cell["world"] != world:
            raise ComparisonBlockError(f"ADR-R2 Chart 4: an accuracy-match cell is for world {cell['world']!r}, "
                                       f"not this table's {world!r}")
        if type(cell["matched"]) is not bool:
            raise ComparisonBlockError(f"ADR-R2 Chart 4: an accuracy-match cell's matched must be true or false, "
                                       f"got {cell['matched']!r}")
        for name in (cell["model_a"], cell["model_b"]):
            if type(name) is not str or name not in by_name:
                raise ComparisonBlockError(f"ADR-R2 Chart 4: accuracy-match model {name!r} is not on this table")
            if by_name[name].is_fixture:
                raise ComparisonBlockError(f"ADR-R2 Chart 4: {name!r} is a fixture; a fixture is never marked (MU-4)")
        if (cell["task"], cell["region"]) not in columns:
            raise ComparisonBlockError(f"ADR-R2 Chart 4: accuracy-match cell ({cell['task']!r}, {cell['region']!r}) "
                                       "is not a column of this table")
        if cell["baseline"] not in MATCH_BASELINES:
            raise ComparisonBlockError(f"ADR-R2 Chart 4: accuracy-match baseline {cell['baseline']!r} is not one of "
                                       f"{list(MATCH_BASELINES)}")
        pairs.add((cell["model_a"], cell["model_b"]))
        if not cell["matched"]:
            missed.setdefault((cell["task"], cell["region"]), set()).add(cell["baseline"])
    if len(pairs) != 1 or len(set(next(iter(pairs)))) != 2:
        raise ComparisonBlockError(f"ADR-R2 Chart 4: the accuracy-match cells must name one pair of two different "
                                   f"models, got {sorted(pairs)}")
    unmatched = tuple((task, region, tuple(b for b in MATCH_BASELINES if b in missed[(task, region)]))
                      for task, region in columns if (task, region) in missed)
    return next(iter(pairs)), unmatched


def _open_columns(pair: tuple[Row, Row], columns: tuple[tuple[str, str], ...], accuracy_pair: tuple[str, str] | None,
                  missed: set[tuple[str, str]]) -> list[int]:
    """The columns (by index) the caption's claim about this pair may rest on: every column, except that for the
    accuracy pair a column not accuracy-matched ("†", "the headline comparison is not claimed here") is left out."""
    if accuracy_pair is None or {r.name for r in pair} != set(accuracy_pair):
        return list(range(len(columns)))
    return [i for i, column in enumerate(columns) if column not in missed]


def _lead(pair: tuple[Row, Row], indices: list[int]) -> int | None:
    """The column, among `indices`, where the judge puts the worse-CRPS model furthest ahead (the first in column
    order on a tie), or None when it is strictly ahead in none of them."""
    ahead, behind = _ordered(pair)
    gaps = [(behind.horizons[i].steps - ahead.horizons[i].steps, -i) for i in indices]
    if not gaps or max(gaps)[0] <= 0:
        return None
    return -max(gaps)[1]


def comparison_rows(envelopes: list[dict], matching_margin: float, *, accuracy: list[dict]) -> Comparison:
    """Validate one world's envelopes and set out Chart 4's rows, ranks, markers and caption pair.

    `accuracy` is this world's MU-5 cells as `wmj run` computed them (the manifest's `accuracy_match`); an empty
    list marks nothing (a table drawn outside a run)."""
    margin = _check_margin(matching_margin)
    if not isinstance(envelopes, list) or not envelopes:
        raise ComparisonBlockError("ADR-R2 Chart 4: needs the envelopes of every model on one world (reporting §5)")
    try:
        envs = [read_envelope(e) for e in envelopes]
    except (ValueError, TypeError) as error:
        raise ComparisonBlockError(f"ADR-R2 Chart 4: {error}") from error
    worlds = {e.world for e in envs}
    if len(worlds) != 1:
        raise ComparisonBlockError(f"ADR-R2 Chart 4: one table per world, got envelopes for {sorted(worlds)}")
    names = [e.model_name for e in envs]
    if len(set(names)) != len(names):
        raise ComparisonBlockError(f"ADR-R2 Chart 4: a model appears twice: {sorted(n for n in set(names) if names.count(n) > 1)}")
    first = _entries(envs[0].verdict.get("trust_horizons"), "per_task", HORIZON_KEYS, "trust_horizons")
    columns = _columns(first)
    control = _control_task(first)
    tolerances = _tolerances(first)
    rows = sorted((_row(e, columns, tolerances, control) for e in envs), key=lambda r: (r.crps, r.name))
    if all(r.is_fixture for r in rows):
        raise ComparisonBlockError("ADR-R2 Chart 4: every model is a fixture; there is nothing to compare (MU-4)")
    ranks = tuple(1 + sum(other.crps < r.crps for other in rows) for r in rows)  # competition rank: ties share
    pairs = disagreements(tuple(rows))
    in_pair = {r.name for pair in pairs for r in pair}  # the table marks every disagreement, "†" columns included
    world = worlds.pop()
    accuracy_pair, unmatched = _unmatched(accuracy, world, rows, columns)
    missed = {(task, region) for task, region, _baselines in unmatched}
    # R2-1: the caption may name a pair only from a column its claim may rest on, and names the lead among those
    leads = {frozenset(r.name for r in p): _lead(p, _open_columns(p, columns, accuracy_pair, missed)) for p in pairs}
    claimable = [p for p in pairs if leads[frozenset(r.name for r in p)] is not None]
    barred = frozenset(accuracy_pair) if accuracy_pair is not None and (control, TRAINING) in missed else frozenset()
    pair, pair_matched = _closest(claimable, margin, barred=barred)
    lead = None if pair is None else columns[leads[frozenset(pair)]]
    unclaimed = None
    if pair is None and accuracy_pair is not None:
        held_back = [p for p in pairs if {r.name for r in p} == set(accuracy_pair)]  # disagrees only in "†" columns
        if held_back:
            unclaimed = tuple(r.name for r in _ordered(held_back[0]))
    marked = tuple(r.name in in_pair for r in rows)
    return Comparison(world, control, columns, tuple(rows), ranks, marked, pair, pair_matched, lead, margin,
                      accuracy_pair, unmatched, unclaimed)


def _two(value: float) -> str:
    """Two decimals, never "-0.00": a skill a hair below zero reads as zero, not as a sign without a value."""
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text


def _horizon_text(h: Horizon) -> str:
    floor = AT_LEAST if h.capped else ""  # a capped horizon is a floor in every unit; "—" (no cycle) stays a dash
    steps = f"{h.steps} step" if h.steps == 1 else f"{h.steps} steps"
    shown = f"{h.world_time:g}"
    time = f"{shown} time unit" if shown == "1" else f"{shown} time units"  # singular when it reads as 1
    cycle = "—" if h.natural_units is None else floor + h.natural_units
    return f"{floor}{steps}\n{floor}{time}\n{cycle}"


def _with_mark(text: str) -> str:
    """The cell's text with the MU-5 mark after its first line; every number left exactly as it was."""
    first, newline, rest = text.partition("\n")
    return f"{first} {MARK_SYMBOL}{newline}{rest}"


def footnote_lines(comparison: Comparison) -> list[str]:
    """The table's footnote (MU-5): the spec's words after the mark, then each (task, region) not matched, with
    the baselines it missed against. No lines when every cell is matched."""
    if not comparison.unmatched:
        return []
    a, b = comparison.accuracy_pair
    head = (f"{MARK_SYMBOL} {captions.ACCURACY_MARK}. Here the one-step skill of {a} and {b} differs by "
            f"{comparison.margin:g} or more against a baseline (MU-5):")
    return [head, *(f"    {task}, {region}: against {' and '.join(missed)}" for task, region, missed in comparison.unmatched)]


def build_comparison_figure(comparison: Comparison) -> ComparisonFigure:
    """Draw the table (one row per model) with the fixture sentence above it when any row is a fixture, and the
    MU-5 footnote under it when a column is not accuracy-matched."""
    has_fixture = any(r.is_fixture for r in comparison.rows)
    header = ["model", f"ordinary error rank\n({comparison.control_task}, {TRAINING},\none step)",
              *(f"trust horizon\n{task}\n{region}" for task, region in comparison.columns), DISAGREE]
    pair = comparison.accuracy_pair or ()
    missed = {(task, region) for task, region, _baselines in comparison.unmatched}
    body = []
    for row, rank, marked in zip(comparison.rows, comparison.ranks, comparison.marked, strict=True):
        error = f"rank {rank} · CRPS {row.crps:.3g}\nskill vs persistence {_two(row.vs_persistence)}\nskill vs linear {_two(row.vs_linear)}"
        horizons = [_horizon_text(h) for h in row.horizons]
        if row.name in pair:  # MU-5: only the two unrigged models' cells, only in a column not matched
            error = _with_mark(error) if (comparison.control_task, TRAINING) in missed else error
            horizons = [_with_mark(t) if c in missed else t for c, t in zip(comparison.columns, horizons, strict=True)]
        cells = [style.display_name(row.name, row.is_fixture), error, *horizons]
        body.append([*cells, DISAGREE if marked else ""])
    # each column as wide as its longest line (plus air), so no text leaves its cell; the figure grows to fit
    chars = [3 + max(len(line) for text in column for line in text.split("\n")) for column in zip(header, *body, strict=True)]
    footnote = footnote_lines(comparison)
    # fixed geometry in inches: a title band, the fixture band when needed, one band per table row, the footnote
    title_in, fixture_in, row_in = 0.55, (0.45 if has_fixture else 0.0), 0.62
    table_in = row_in * (len(comparison.rows) + 1)
    foot_in = 0.18 * len(footnote) + 0.1 if footnote else 0.0
    height = title_in + fixture_in + table_in + 0.1 + foot_in
    fig = style.new_figure()
    widest = max([sum(chars), *(3 + len(line) for line in footnote)])
    fig.set_size_inches(max(8.0, widest * CHAR_INCHES / 0.96), height)
    ax = fig.add_axes([0.02, (0.1 + foot_in) / height, 0.96, (fixture_in + table_in) / height])
    ax.set_axis_off()
    top = table_in / (fixture_in + table_in)
    table = ax.table(cellText=body, colLabels=header, cellLoc="center", loc="upper center", bbox=[0.0, 0.0, 1.0, top],
                     colWidths=[c / sum(chars) for c in chars])
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(HEADER_FILL)
            continue
        row = comparison.rows[r - 1]
        if row.is_fixture:
            cell.set_facecolor(FIXTURE_FILL)
            if c == 0:
                cell.get_text().set_color(style.FIXTURE_TEXT_COLOUR)  # darker, readable on the tint
        elif comparison.marked[r - 1]:
            cell.set_facecolor(DISAGREE_FILL)
    fig.suptitle(f"Ordinary error and trust horizon — {comparison.world}", fontsize=10)
    if footnote:
        fig.text(0.02, (0.05 + foot_in) / height, "\n".join(footnote), ha="left", va="top", fontsize=7.5,
                 linespacing=1.5)
    if has_fixture:
        style.mark_fixture(ax)
    caption = captions.chart4_caption(comparison.caption_pair, equals=comparison.pair_matched, where=comparison.lead_column,
                                      fixtures_shown=has_fixture, unclaimed=comparison.unclaimed_pair)
    return ComparisonFigure(fig, table, comparison, caption)


def render_comparison_chart(envelopes: list[dict], charts_dir: Path, captions_dir: Path, matching_margin: float, *,
                            accuracy: list[dict]) -> ChartPaths:
    """Chart 4 for one world: `{world}-comparison` PNG + SVG + caption; validated and drawn before writing.
    `accuracy` is this world's MU-5 cells from `wmj run` (`comparison_rows`)."""
    comparison = comparison_rows(envelopes, matching_margin, accuracy=accuracy)
    chart = build_comparison_figure(comparison)
    paths = chart_paths(charts_dir, captions_dir, f"{comparison.world}-comparison")
    style.save_figure(chart.figure, paths.png, paths.svg, contains_fixture=any(r.is_fixture for r in comparison.rows))
    captions.write_caption(paths.caption, chart.caption)
    return paths
