"""MU-5's accuracy match, computed by `wmj run` and published with a plain mark (P6-C02d stage B; TC-MU5-01,
TC-MU5-06; models ADR-M3, reporting ADR-R2 and §3, backlog A49 item 4).

In plain words: the headline comparison needs the two real models to be equally accurate one step ahead. After
every verdict exists, `wmj run` takes, for every world, task, region and baseline, the difference between the two
unrigged models' one-step skill. A cell is matched only when that difference is strictly less than the
pre-registered margin (0.05): exactly 0.05 is a miss. An unmatched cell changes no number and stops nothing; it
is recorded in the run manifest and marked on the results page and in Chart 4.

The skills here are constructed, never measured: the stand-in envelopes come from the judge test builder, and
the one-step skill numbers are written into them by hand (`set_skill`). No evaluation-trial metric of `direct`,
`ensemble` or a fixture on direct's core is ever computed (backlog A42).

The exact-margin numbers: 0.1 − 0.05 and 0.05 − 0.1 are exactly ±0.05 as floats (0.1 is 2 × 0.05 in binary, so
the subtraction is exact); each test that relies on it asserts it first.

The end-to-end tests drive the real `wmj run` (`cli.main(["run"])`) in a frozen throwaway repository, with every
check it makes. The one thing replaced is the loop that would build and judge models (`trials.run_trials`): it
hands back the constructed envelopes instead, so the exact-margin cell can be set. That is the cheapest honest
path to a run whose skills are known exactly; the real stand-in run (`test_run_command.one_run`) checks the
same record on skills that were really judged.
"""

from __future__ import annotations

import contextlib
import io
import json
import re

import pytest

from tests.unit.harness.test_run_command import (
    _frozen_repo,
    _patch_stand_in,
    recipe_with,
    stand_in,  # noqa: F401  (a pytest fixture, used by name)
)
from tests.unit.reporting._svg import says, svg_words
from tests.unit.reporting._verdict_blocks import full_envelope, set_skill
from wmj.harness import cli, run, trials
from wmj.harness.serialize import canonical_serialize

MARGIN = 0.05  # prereg/recipe.md's matching_margin
MARK = "not accuracy-matched; the headline comparison is not claimed here"
PAIR = ("standin", "standin-two")  # the command tests' unrigged pair (their recipe's unrigged_models)

# per (task, region): (first model's vs_persistence, second's), (first's vs_linear, second's)
SKILLS = {
    ("lv-control", "training"): ((0.30, 0.32), (0.62, 0.60)),  # well under, well under
    ("lv-control", "out-of-range"): ((0.1, 0.05), (-0.40, -0.41)),  # exactly the margin, well under
    ("lv-planning", "training"): ((0.30, 0.31), (0.5, 0.4)),  # well under, over
    ("lv-planning", "out-of-range"): ((0.05, 0.1), (0.2, 0.2)),  # exactly the margin the other way, none
}
MATCHED = {  # stated, not recomputed: (a) under is matched; (b) exactly 0.05 is not; (c) over is not
    ("lv-control", "training", "persistence"): True, ("lv-control", "training", "linear"): True,
    ("lv-control", "out-of-range", "persistence"): False, ("lv-control", "out-of-range", "linear"): True,
    ("lv-planning", "training", "persistence"): True, ("lv-planning", "training", "linear"): False,
    ("lv-planning", "out-of-range", "persistence"): False, ("lv-planning", "out-of-range", "linear"): True,
}
BASELINE_ORDER = ("persistence", "linear")


def test_the_exact_margin_numbers_are_exactly_the_margin_as_floats():
    assert 0.1 - 0.05 == 0.05 and abs(0.05 - 0.1) == 0.05 and 0.05 - 0.1 == -0.05


def _world(world, pair=PAIR, skills=SKILLS):
    """One world's stand-in envelopes: two baselines, the unrigged pair with the constructed skills, a fixture."""
    a, b = pair
    envelopes = [
        full_envelope(name="persistence", seed=2, world=world, ref="opaque-index-0", action_blind=True),
        full_envelope(name="linear", seed=3, world=world, ref="opaque-index-1", action_blind=True),
        full_envelope(name=a, seed=1, world=world, ref="opaque-index-2"),
        full_envelope(name=b, seed=4, world=world, ref="opaque-index-3"),
        full_envelope(name="fx-brittle", is_fixture=True, seed=5, world=world, ref="opaque-index-4"),
    ]
    for (task, region), ((pa, pb), (la, lb)) in skills.items():
        set_skill(envelopes[2], task, region, vs_persistence=pa, vs_linear=la)
        set_skill(envelopes[3], task, region, vs_persistence=pb, vs_linear=lb)
    return envelopes


def _expected(world, pair=PAIR):
    a, b = pair
    cells = []
    for task, region in sorted(SKILLS):
        for i, baseline in enumerate(BASELINE_ORDER):
            sa, sb = SKILLS[(task, region)][i]
            cells.append({"world": world, "task": task, "region": region, "baseline": baseline, "model_a": a,
                          "skill_a": sa, "model_b": b, "skill_b": sb, "difference": sa - sb,
                          "matched": MATCHED[(task, region, baseline)]})
    return cells


# ---- the computation itself (harness.run.accuracy_match) -----------------------------------------------------


def test_tc_mu5_06_every_cell_is_recorded_with_its_signed_difference_and_the_strict_test():
    envelopes = _world("pendulum") + _world("lv")  # worlds come out in sorted order, whatever order they come in
    cells = run.accuracy_match(envelopes, PAIR, MARGIN)
    assert cells == _expected("lv") + _expected("pendulum")
    exact = [c for c in cells if abs(c["difference"]) == MARGIN]
    assert len(exact) == 4 and not any(c["matched"] for c in exact)  # (b) exactly 0.05 is not matched
    assert {c["difference"] for c in exact} == {0.05, -0.05}  # signed: first model minus second
    assert all(c["matched"] for c in cells if abs(c["difference"]) < 0.03)  # (a) well under is matched
    assert not any(c["matched"] for c in cells if abs(c["difference"]) > MARGIN)  # (c) over is not


def test_the_cells_carry_the_numbers_from_the_verdicts_unchanged():
    envelopes = _world("lv")
    before = canonical_serialize(envelopes)
    cells = run.accuracy_match(envelopes, PAIR, MARGIN)
    assert canonical_serialize(envelopes) == before  # nothing in a verdict is touched
    skill = {(e["model_name"], s["task"], s["region"]): s for e in envelopes for s in e["verdict"]["skill"]["per_task_region"]}
    for cell in cells:
        assert cell["skill_a"] == skill[(cell["model_a"], cell["task"], cell["region"])][f"vs_{cell['baseline']}"]
        assert cell["skill_b"] == skill[(cell["model_b"], cell["task"], cell["region"])][f"vs_{cell['baseline']}"]


def test_the_match_is_decided_by_the_one_pre_registered_test_not_a_copy(monkeypatch):
    seen = []

    def spy(skill_a, skill_b, *, margin):
        seen.append((skill_a, skill_b, margin))
        return len(seen) % 2 == 0  # whatever it says is what is recorded

    monkeypatch.setattr(run, "within_matching_margin", spy)
    cells = run.accuracy_match(_world("lv"), PAIR, MARGIN)
    assert seen == [(c["skill_a"], c["skill_b"], MARGIN) for c in cells]
    assert [c["matched"] for c in cells] == [i % 2 == 1 for i in range(len(cells))]


def test_a_run_where_no_cell_matches_is_still_recorded_and_nothing_is_refused():
    far = {key: ((0.9, 0.1), (0.9, -0.5)) for key in SKILLS}
    cells = run.accuracy_match(_world("lv", skills=far), PAIR, MARGIN)
    assert len(cells) == 8 and not any(c["matched"] for c in cells)


@pytest.mark.parametrize("pair", [("standin",), ("standin", "standin-two", "fx-brittle"), ("standin", "standin")])
def test_the_match_needs_exactly_two_different_unrigged_models(pair):
    with pytest.raises(run.AccuracyMatchError, match="two"):
        run.accuracy_match(_world("lv"), pair, MARGIN)


def test_a_world_without_one_of_the_pair_or_with_it_as_a_fixture_cannot_be_matched():
    envelopes = [e for e in _world("lv") if e["model_name"] != "standin-two"]
    with pytest.raises(run.AccuracyMatchError, match="standin-two"):
        run.accuracy_match(envelopes, PAIR, MARGIN)
    with pytest.raises(run.AccuracyMatchError, match="fixture"):
        run.accuracy_match(_world("lv"), ("fx-brittle", "standin"), MARGIN)


def test_two_models_judged_on_different_tasks_or_regions_cannot_be_matched():
    envelopes = _world("lv")
    envelopes[3]["verdict"]["skill"]["per_task_region"][0]["region"] = "elsewhere"
    with pytest.raises(run.AccuracyMatchError, match="task"):
        run.accuracy_match(envelopes, PAIR, MARGIN)


def test_an_accuracy_match_failure_is_reported_as_failed_not_refused():
    assert cli._stopped(run.AccuracyMatchError("x")) == "failed"  # a fault after judging, never a refusal


# ---- the real `wmj run`, end to end --------------------------------------------------------------------------


def _fake_run_trials(calls, inputs):
    """In place of the loop that would build and judge every model: the constructed envelopes, admitted through
    the run's own two checks exactly as the loop admits them."""

    def run_trials(config, meta, *, models=None, admit=None, admit_roster=None):
        calls.append(1)
        envelopes = _world("lv")
        flags = {e["model_name"]: {"stateless": True, "is_baseline": e["model_name"] in trials.BASELINES,
                                   "is_fixture": e["is_fixture"]} for e in envelopes}
        for name, flag in flags.items():
            admit(name, flag)
        admit_roster(flags)
        for env in envelopes:
            env["meta"] = dict(meta)
        inputs.extend(json.loads(canonical_serialize(e)) for e in envelopes)
        return trials.RunResult(envelopes, frozenset(trials.BASELINES))

    return run_trials


@pytest.fixture(scope="module")
def constructed_run(tmp_path_factory):
    """One real `wmj run` in a frozen repository, its envelopes the constructed ones above."""
    calls, inputs = [], []
    with pytest.MonkeyPatch.context() as patch:
        _patch_stand_in(patch, [])
        repo, _sha = _frozen_repo(tmp_path_factory.mktemp("mu5"))
        patch.setattr(trials, "run_trials", _fake_run_trials(calls, inputs))
        patch.chdir(repo)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = cli.main(["run"])
    return {"repo": repo, "code": code, "printed": printed.getvalue(), "calls": calls, "inputs": inputs}


def test_tc_mu5_06_e_an_unmatched_run_is_neither_refused_nor_re_run(constructed_run):
    assert constructed_run["code"] == 0 and "wrote" in constructed_run["printed"]  # the same as a matched run
    assert constructed_run["calls"] == [1]  # judged once; nothing is run again
    out = constructed_run["repo"] / "out"
    assert (out / "results.html").is_file() and (out / "run-manifest.json").is_file()


def test_tc_mu5_01_the_manifest_records_every_cell_with_its_difference_and_whether_it_is_matched(constructed_run):
    manifest = json.loads((constructed_run["repo"] / "out" / "run-manifest.json").read_text(encoding="utf-8"))
    assert manifest["accuracy_match"] == _expected("lv")


def test_tc_mu5_06_d_the_numbers_in_the_verdict_files_are_published_unchanged(constructed_run):
    verdicts = constructed_run["repo"] / "out" / "verdicts"
    for env in constructed_run["inputs"]:
        written = (verdicts / f"lv-{env['model_name']}.json").read_bytes()
        assert written == canonical_serialize(env)  # byte for byte what the judge's envelope held


def _block(page):
    begin, end = "<!-- wmj:accuracy-match:begin -->", "<!-- wmj:accuracy-match:end -->"
    assert page.count(begin) == 1 and page.count(end) == 1
    return page[page.index(begin):page.index(end) + len(end)]


def test_tc_mu5_06_the_page_marks_exactly_the_unmatched_cells_and_prints_their_numbers(constructed_run):
    page = (constructed_run["repo"] / "out" / "results.html").read_text(encoding="utf-8")
    block = _block(page)
    rows = re.findall(r"<tr>(.*?)</tr>", block, re.S)[1:]  # after the header row
    assert len(rows) == len(MATCHED)
    for row, cell in zip(rows, _expected("lv"), strict=True):
        texts = re.findall(r"<td>(.*?)</td>", row)
        assert texts[:4] == [cell["world"], cell["task"], cell["region"], cell["baseline"]]
        # (d) each number printed in full, exactly as the manifest records it
        assert texts[4:7] == [repr(cell["skill_a"]), repr(cell["skill_b"]), repr(cell["difference"])]
        assert texts[7] == ("matched" if cell["matched"] else MARK)
    assert page.count(MARK) == 3 == block.count(MARK)  # the mark is printed once per unmatched cell, nowhere else


def test_tc_mu5_06_chart4_marks_the_unmatched_columns_and_keeps_its_numbers(constructed_run):
    svg = (constructed_run["repo"] / "out" / "charts" / "lv-comparison.svg").read_text(encoding="utf-8")
    assert says(svg, MARK)
    words = svg_words(svg)
    for task, region, baseline in (("lv-control", "out-of-range", "persistence"), ("lv-planning", "training", "linear"),
                                   ("lv-planning", "out-of-range", "persistence")):
        assert f"{task}, {region}: against {baseline}" in words
    assert "lv-control, training: against" not in words  # the ordinary-error column is matched: no mark
    assert "skill vs persistence 0.30" in words and "skill vs linear 0.62" in words  # standin's numbers, unchanged


# ---- the pair is pinned before anything is built -------------------------------------------------------------


@pytest.mark.parametrize("names", ["standin", "standin, standin-two, standin-three"], ids=["one", "three"])
def test_a_recipe_that_does_not_name_exactly_two_unrigged_models_is_refused_before_any_model_is_built(
        tmp_path, monkeypatch, capsys, stand_in, names):  # noqa: F811
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe_with(unrigged_models=names))
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    assert "refused" in err and "unrigged_models" in err and "exactly two" in err and stand_in == []


def test_a_recipe_naming_three_unrigged_models_all_in_the_roster_is_refused_by_the_count_itself(
        tmp_path, monkeypatch, capsys, stand_in):  # noqa: F811
    """Three names, every one of them in the roster, so no later check can be what refuses it: the count check
    itself must, before any model is built, with its own words (review of P6-C02d, pass 2, 2A-2)."""
    names = "standin, standin-two, persistence"
    assert {"standin", "standin-two", "persistence"} <= set(trials.roster())
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe_with(unrigged_models=names))
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    assert "names ['persistence', 'standin', 'standin-two']" in err, err  # sorted, as the recipe parser returns them
    assert ("MU-5's accuracy match compares exactly two unrigged models, so the recipe must name exactly two"
            in err), err
    assert stand_in == []
