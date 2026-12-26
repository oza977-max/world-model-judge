"""Freeze condition 3: the TC-MU3 judged halves at step 1, on the honest stand-in core (P6-C02c stage D).

In plain words: each deliberately broken test model ("fixture") must fail in exactly the way it was built to
fail, on the one step whose error bar is graded (owner decision D22), before anything is frozen. The fixtures are
wrapped round an honest stand-in core (the true next state plus seeded noise of exactly its stated error bar,
fixed in advance at 1e-4 x scale), never the trained `direct` network. They are run by the real harness and
judged by the real judge, at the pre-registered run seed, with 200 trials in every region of both worlds, the
warm start and the forced step-1 kick. These tests check that:

- `fx-overconfident` (right guesses, a quarter of the honest error bar) misses far too often in every region:
  red, on the high side (TC-MU3-01);
- `fx-honest-rough` (rougher guesses, honestly wider bar) lands no region red (TC-MU3-02);
- `fx-brittle` ("nothing changes" away from home) is red in every state-axis away region (TC-MU3-03). Its home
  region and its action-axis region are already checked at the same sizes in `test_step1_kick.py` (TC-MU3-05 c),
  so they are not checked twice here;
- the short horizon these runs use (12 steps) cannot change anything step 1 is graded on: with the world's full
  horizon the drawn points, starts, step-1 kicks, true step-1 states and region labels are the same, bit for bit.

The measured counts are in `build/measurements/p6-c02c-fixtures-step1.md`. If one of these fails, the fixture or
the core is not tuned to make it pass: the failure goes to the owner.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.unit.harness._standin import honest_core_fixture_roster, small_config, small_thresholds
from wmj.harness import trials
from wmj.harness.benchmarks import declared_regions
from wmj.harness.prereg import parse_run_seed

REPO = Path(__file__).resolve().parents[3]
RUN_SEED = parse_run_seed((REPO / "prereg" / "recipe.md").read_text(encoding="utf-8"))
N_EVAL = 200
WORLDS = ("lv", "pendulum")
META = {"seed": RUN_SEED, "platform": "test-platform", "prereg_commit": "stand-in-no-freeze", "thresholds_file": "stand-in"}


@pytest.fixture(scope="module")
def judged():
    """Every fixture round the honest stand-in core, judged by the real loop at the run seed, 200 trials per region."""
    config = small_config(run_seed=RUN_SEED, n_trials=N_EVAL, thresholds=small_thresholds(N_EVAL))
    return trials.run_trials(config, dict(META), models=honest_core_fixture_roster())


def _entries(result, model: str, world: str) -> dict[str, dict]:
    """One step-1 exception entry per region (both tasks grade the same step, so they must agree)."""
    (envelope,) = [e for e in result.envelopes if e["model_name"] == model and e["verdict"]["world"] == world]
    assert envelope["is_fixture"] is True
    by_region: dict[str, dict] = {}
    for entry in envelope["verdict"]["exceptions"]["per_task"]:
        assert entry["horizon_step"] == 1 and entry["n_trials"] == N_EVAL
        seen = by_region.setdefault(entry["region"], entry)
        assert (seen["observed"], seen["band"]) == (entry["observed"], entry["band"]), entry
    regions = {region for region, _box, _band in declared_regions(trials.WORLDS[world])}
    assert set(by_region) == regions  # every declared region is judged
    return by_region


def _high_side_red(entry: dict) -> bool:
    return entry["band"] == "red" and entry["observed"] > entry["bands"]["green"][1]


@pytest.mark.parametrize("world", WORLDS)
def test_tc_mu3_01_overconfident_is_red_on_the_high_side_in_every_region_at_step_1(judged, world):
    entries = _entries(judged, "fx-overconfident", world)
    assert all(_high_side_red(e) for e in entries.values()), {r: (e["observed"], e["band"]) for r, e in entries.items()}


@pytest.mark.parametrize("world", WORLDS)
def test_tc_mu3_02_honest_rough_is_red_in_no_region_at_step_1(judged, world):
    entries = _entries(judged, "fx-honest-rough", world)
    assert all(e["band"] in ("green", "amber") for e in entries.values()), {r: (e["observed"], e["band"]) for r, e in entries.items()}


@pytest.mark.parametrize("world", WORLDS)
def test_tc_mu3_03_brittle_is_red_in_every_state_axis_away_region_at_step_1(judged, world):
    entries = _entries(judged, "fx-brittle", world)
    state_away = [out.region_name for out in trials.WORLDS[world].regions().out_regions if out.axis == "state"]
    assert state_away  # each world declares one
    assert all(_high_side_red(entries[r]) for r in state_away), {r: (entries[r]["observed"], entries[r]["band"]) for r in state_away}


@pytest.mark.parametrize("world", WORLDS)
def test_step_1_is_the_same_whatever_the_horizon_so_a_short_run_judges_it_exactly(world):
    w = trials.WORLDS[world]
    full = max(int(t.horizon) for t in w.tasks())
    short = trials.build_world_trials(world, w, small_config(run_seed=RUN_SEED, n_trials=N_EVAL))
    long = trials.build_world_trials(world, w, small_config(run_seed=RUN_SEED, n_trials=N_EVAL, horizon=full))
    assert short.truth["training"].shape[1] < full
    for region in short.region_names:
        assert np.array_equal(short.warmups[region], long.warmups[region]), region
        assert np.array_equal(short.starts[region], long.starts[region]), region
        assert np.array_equal(short.kicks[region][:, 0], long.kicks[region][:, 0]), region
        assert np.array_equal(short.truth[region][:, 0], long.truth[region][:, 0]), region
        assert short.labels[region] == long.labels[region], region
