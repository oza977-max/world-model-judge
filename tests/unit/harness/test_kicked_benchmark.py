"""The benchmark under kicks: seeds, bands, and the null-action drift check.

In plain words: each benchmark start gets its own seeded kick sequence
(`"benchmark-kicks"`, indexed by the start), drawn from its region's band
— the trained band for the training and state-axis regions, the larger
out-of-range band for `out-large-action` — and the same sequence is
applied to the start and its twin. The energy/orbit leak check stays
kick-free, because the quantity is only conserved without kicks
(worlds ADR-W1/W3, cross-cutting ADR-002 rule 2, design-review-010).
"""

from __future__ import annotations

import numpy as np
import pytest

from wmj.harness.benchmarks import (
    benchmark_kicks,
    build_divergence_artefact,
    declared_regions,
    sample_region_starts,
)
from wmj.models.base import SeedSource
from wmj.worlds import lv, pendulum
from wmj.worlds.actions import kick_sequence, step_probability
from wmj.worlds.divergence import median_separation_curve, separation_curve

SEED = 20260825


def _seeds() -> SeedSource:
    return SeedSource(run_seed=SEED, my_name=None)


def test_declared_regions_carry_each_regions_kick_band():
    assert [(name, band) for name, _box, band in declared_regions(lv.WORLD)] == [
        ("training", "in"),
        ("out-high-amplitude", "in"),
        ("out-large-action", "out"),
    ]
    assert [band for _n, _b, band in declared_regions(pendulum.WORLD)] == ["in", "in", "out"]


def test_benchmark_kicks_use_one_seeded_stream_per_start_with_the_pinned_rule():
    horizon = 120
    kicks = benchmark_kicks("lv", lv.WORLD, "out-large-action", "out", _seeds(), 3, horizon)
    assert kicks.shape == (3, horizon, 1)
    p = step_probability(lv.KICK_RATE_PER_S, lv.DT)
    for i in range(3):
        rng = _seeds().rng_for("lv", "out-large-action", "benchmark-kicks", str(i))
        # the action-axis region's starts begin with the forced step-1 kick (worlds ADR-W3, design-review-011)
        expected = kick_sequence(rng, horizon=horizon, p_step=p, band="out", umax=0.1, force_first=True)
        assert np.array_equal(kicks[i], expected)


# TC-NF1-10 (amended design-review-011, A49 item 8): every seed purpose the code uses, named and distinct.
#
# In plain words: each random stream has its own name; the list below is the full list the code uses (found by
# reading every `rng_for(` and `seeds.rng(` call in `src/`), and no two names give the same numbers.

KEYED = ("train-starts", "eval-starts", "benchmark-starts", "climatology-starts",
         "train-kicks", "eval-kicks", "benchmark-kicks",
         "subsample-kick", "subsample-nonkick", "heldout", "heldout-kick", "gradcheck-batch")
PURPOSE_FIRST = ("action-response",)  # rng_for("action-response", world, "states")
PREVIEW_ONLY = ("one-step-eval-starts", "skeleton-train-starts", "skeleton-eval-starts")
MODEL_STREAMS = ("weights", "shuffle", "member", "noise")  # seeds.rng(...) under the model's own name
WORLD_NAMES = ("lv", "pendulum")
INDEXED = {"train-kicks", "eval-kicks", "benchmark-kicks"}


def _purposes_in_src() -> tuple[set[str], set[str]]:
    """(the purposes passed to `rng_for`, the first parts passed to `seeds.rng`), read from every file in src/."""
    import ast
    from pathlib import Path

    from wmj.harness.kicks import KICK_PURPOSES

    src = Path(__file__).resolve().parents[3] / "src"
    keyed, own = set(), set()
    for path in sorted(src.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            args = node.args
            const = [a.value if isinstance(a, ast.Constant) and isinstance(a.value, str) else None for a in args]
            if node.func.attr == "rng_for":
                if path.name == "base.py" and any(isinstance(a, ast.Starred) for a in args):
                    continue  # SeedSource.rng itself: `rng_for(self.my_name, *purpose)`, the model streams below
                if const and const[0] is not None and const[0] not in WORLD_NAMES:
                    keyed.add(const[0])  # purpose first: ("action-response", world, "states")
                elif len(args) >= 3 and const[2] is not None:
                    keyed.add(const[2])  # (world, region, purpose[, index])
                else:
                    assert path.name == "kicks.py", f"{path}: an rng_for call whose purpose this test cannot read"
                    keyed.update(KICK_PURPOSES)  # the one helper that takes the purpose as a checked argument
            elif node.func.attr == "rng" and const and const[0] is not None:
                own.add(const[0])
    return keyed, own


def test_tc_nf1_10_the_named_purposes_are_exactly_the_ones_the_code_uses():
    keyed, own = _purposes_in_src()
    assert keyed == set(KEYED) | set(PURPOSE_FIRST) | set(PREVIEW_ONLY)
    assert own == set(MODEL_STREAMS)


@pytest.mark.parametrize("world", WORLD_NAMES)
def test_tc_nf1_10_every_stream_gives_different_numbers_for_the_same_world_and_region(world):
    seeds = _seeds()
    streams = {}
    for purpose in KEYED + PREVIEW_ONLY:
        parts = (world, "training", purpose, "0") if purpose in INDEXED else (world, "training", purpose)
        streams[parts] = seeds.rng_for(*parts)
    streams[("action-response", world, "states")] = seeds.rng_for("action-response", world, "states")
    own = {
        ("direct", "weights"): (), ("direct", "shuffle", "0"): (),
        ("ensemble", "member", "0", "weights"): (), ("ensemble", "member", "0", "shuffle", "0"): (),
        ("fx-honest-rough", "noise"): (),
    }
    for name, *purpose in own:
        streams[(name, *purpose)] = SeedSource(SEED, name).rng(*purpose)
    first = {key: rng.random(4) for key, rng in streams.items()}
    keys = list(first)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert not np.array_equal(first[keys[i]], first[keys[j]]), (keys[i], keys[j])
    assert len(keys) == len(KEYED) + len(PREVIEW_ONLY) + len(PURPOSE_FIRST) + len(own)


def test_kick_streams_differ_between_starts_and_between_regions():
    a = _seeds().rng_for("lv", "training", "benchmark-kicks", "0").random(4)
    b = _seeds().rng_for("lv", "training", "benchmark-kicks", "1").random(4)
    c = _seeds().rng_for("lv", "out-high-amplitude", "benchmark-kicks", "0").random(4)
    assert not np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.fixture(scope="module")
def lv_artefact() -> dict:
    return build_divergence_artefact("lv", lv.WORLD, _seeds(), n_starts=6, horizon=120)


def test_artefact_covers_all_three_regions(lv_artefact):
    assert set(lv_artefact["regions"]) == {"training", "out-high-amplitude", "out-large-action"}
    assert [r["region"] for r in lv_artefact["drift"]["per_region"]] == [
        "training",
        "out-high-amplitude",
        "out-large-action",
    ]


def test_artefact_curve_is_the_median_of_kicked_per_start_curves(lv_artefact):
    # Recompute one region the slow, obvious way and compare exactly.
    region, band, n, horizon = "out-large-action", "out", 6, 120
    box = lv.regions().training_state_box
    starts = sample_region_starts(_seeds().rng_for("lv", region, "benchmark-starts"), box, n)
    kicks = benchmark_kicks("lv", lv.WORLD, region, band, _seeds(), n, horizon)
    curves = np.stack(
        [separation_curve(lv.transition, starts[i], horizon, lv.SCALE, 1e-6, actions=kicks[i])
         for i in range(n)]
    )
    assert lv_artefact["regions"][region]["median_separation"] == \
        median_separation_curve(curves).tolist()


def test_drift_check_stays_null_action_even_though_curves_are_kicked(lv_artefact):
    # The conserved-quantity drift under kicks would be large (kicks
    # change the orbit); a within-bound figure proves it is measured
    # kick-free (ADR-W1, TC-WD3-03).
    for entry in lv_artefact["drift"]["per_region"]:
        assert entry["conserved_rel_drift_max"] < 1e-6
