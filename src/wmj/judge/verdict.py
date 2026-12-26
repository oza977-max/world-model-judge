"""wmj.judge.verdict — the output door: a verdict that cannot exist half-finished (JU-9).

In plain words: the verdict is the product. It has nine required groups — skill scores,
error against the world's own drift, calibration and sharpness, exception counts against the
pre-registered bands, the per-trial points behind those counts, the climatology check, the
trust horizons, what was never tested, and the judge's statement of its own limits. This module makes a
`Verdict` that cannot be built unless all nine are present: it refuses (raises) if any
group is missing, empty or null, if any entry lacks one of its required fields or carries one
the spec does not define (so no identity field can ride along), if a number is not finite,
if the groups do not cover the same (task, region) pairs, if the exception counts disagree
with the per-trial points they are made of, or if a trial's miss flag is not exactly "its distance is above
the line" (`is_exception == (outcome_distance > band_hi)`, the line itself inside; judge spec §5). The four groups built from the model's stated error bars
(calibration, sharpness, exceptions and the per-trial points) are graded at step 1 only, so each of
their entries must say `horizon_step: 1` and each (task, region) has exactly one (owner decision D22,
TC-JU9-04). A trust horizon says whether it is only a floor (`capped`), and that must agree with its
switch step and with its region's error curve (within tolerance up to the horizon and, for a measured
limit, outside it at the next step). Once built, a verdict is read-only: its groups
are frozen (mappings that refuse writes, tuples instead of lists), so an inconsistent verdict
cannot be produced by editing a good one by accident. Facts that identify a model or a fixture belong to
the harness envelope that wraps a verdict (judge spec §5). The fixed text (limitations,
not-tested) is inserted here from `limitations.py` and checked word for word.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from wmj.judge._normal import LEVELS
from wmj.judge.errors import VerdictIncompleteError
from wmj.judge.errors import short_repr as _r
from wmj.judge.limitations import JU10_DISCLOSURES, NOT_TESTED

VERDICT_SCHEMA = "wmj-verdict/1"

# block name -> (name of its entry list, key fields every entry must carry) — judge spec §5's keying table
BLOCK_KEYS: dict[str, tuple[str, tuple[str, ...]]] = {
    "skill": ("per_task_region", ("task", "region")),
    "error_vs_horizon": ("per_region", ("region",)),
    "calibration": ("per_task", ("task", "region", "horizon_step")),
    "sharpness": ("per_task", ("task", "region", "horizon_step")),
    "exceptions": ("per_task", ("task", "region", "horizon_step")),
    "trials": ("per_task", ("task", "region", "horizon_step")),
    "climatology": ("per_task", ("task", "region")),
    "trust_horizons": ("per_task", ("task", "region")),
}
STEP_ONE_BLOCKS = ("calibration", "sharpness", "exceptions", "trials")  # graded at step 1 only (owner decision D22)
GRADED_STEP = 1
BANNED_KEY_SUFFIXES = ("_in", "_out", "_in_region", "_out_region")  # suffix-encoded axes are banned (§5)
TRIAL_ARRAYS = ("outcome_distance", "band_lo", "band_hi", "is_exception")
MAX_DEPTH = 40
BANDS = ("green", "amber", "red")
CALIBRATION_LEVELS = list(LEVELS)  # ADR-J2: exactly these four, in this order

# Value fields of each block's entries (judge spec §5's schema): name -> kind. The key fields
# (task/region/horizon_step) are checked separately. A field not listed here is refused, so
# nothing the spec does not define — in particular nothing identifying a model — can ride along.
# Kinds: num, nonneg, posint, nonnegint, bool, str, band, numlist, nonneglist, intlist, boollist, list,
# dict; a trailing "?" lets the value be null (only where the spec says so: no switch step — so no agreement
# score either — and no natural cycle).
ENTRY_FIELDS: dict[str, dict[str, str]] = {
    "skill": {"vs_persistence": "skill", "vs_linear": "skill", "crps": "nonneg"},
    "error_vs_horizon": {"steps": "intlist", "median_error": "nonneglist", "divergence_reference": "nonneglist"},
    "calibration": {"levels": "numlist", "coverage": "numlist", "n_trials": "posint", "per_dimension": "list"},
    "sharpness": {"mean_width_90": "nonneg"},
    "exceptions": {
        "n_trials": "posint", "expected": "nonneg", "observed": "nonnegint", "band": "band",
        "low_side_sharpness_flag": "bool", "bands": "dict",
    },
    "trials": {
        "distance_unit": "str", "outcome_distance": "nonneglist", "band_lo": "nonneglist", "band_hi": "nonneglist",
        "is_exception": "boollist",
    },
    "climatology": {"switch_step": "nonnegint?", "agreement_mean_abs_z": "nonneg?", "agreement_activity": "nonneg?", "agrees": "bool?"},
    "trust_horizons": {
        "tolerance": "pos", "steps": "nonnegint", "world_time": "nonneg", "natural_units": "str?", "capped": "bool",
    },
}
BLOCK_LEVEL_FIELDS: dict[str, tuple[str, ...]] = {"error_vs_horizon": ("dt",)}
TASK_REGION_BLOCKS = ("skill", "calibration", "sharpness", "climatology", "trust_horizons")


def _fail(message: str) -> VerdictIncompleteError:
    return VerdictIncompleteError(message)


def _is_int(x) -> bool:
    """A plain int that fits in 64 bits (a verdict never needs more, and a longer one cannot be written out)."""
    return type(x) is int and -(2**63) <= x <= 2**63


def _is_num(x) -> bool:
    """A plain int or float; an int must fit in 64 bits (a verdict never needs more, and a longer one cannot be written out)."""
    return type(x) is float or _is_int(x)


def _plain(value, path: str, depth: int = 0):
    """A deep, JSON-able copy: numpy converted, every float finite, every dict key a clean string."""
    if depth > MAX_DEPTH:
        raise _fail(f"{path} is nested more than {MAX_DEPTH} levels deep (or refers to itself)")
    if isinstance(value, np.ndarray):
        return _plain(value.tolist(), path, depth + 1)
    if isinstance(value, np.generic):
        kind = value.dtype.kind
        if kind == "b":
            return bool(value)
        if kind in "iu":
            return int(value)
        if kind == "f":
            return _plain(float(value), path, depth + 1)
        raise _fail(f"{path} holds a numpy {value.dtype} value, which a verdict cannot carry")
    if value is None or type(value) in (bool, str, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise _fail(f"{path} holds a number that is not finite ({_r(value)}); a verdict never carries NaN or infinity")
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v, f"{path}[{i}]", depth + 1) for i, v in enumerate(value)]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if type(key) is not str or not key.strip():
                raise _fail(f"{path} has a key that is not a non-blank string: {_r(key)}")
            if key.endswith(BANNED_KEY_SUFFIXES):
                raise _fail(f"{path}.{key}: suffix-encoded axes are banned — use explicit key fields (judge spec §5)")
            out[key] = _plain(item, f"{path}.{key}", depth + 1)
        return out
    raise _fail(f"{path} holds a {type(value).__name__}, which a verdict cannot carry")


class _FrozenMap(dict):
    """A mapping that refuses writes: a verdict's groups cannot be edited once built."""

    def _refuse(self, *args, **kwargs):
        raise TypeError("a verdict is read-only: its groups cannot be changed after it is built")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _refuse

    def __reduce__(self):
        return (_FrozenMap, (dict(self),))


def _freeze(value):
    if isinstance(value, dict):
        return _FrozenMap({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


def _thaw(value):
    if isinstance(value, dict):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(v) for v in value]
    return value


def _kind_ok(kind: str, value) -> bool:
    if kind.endswith("?"):
        return value is None or _kind_ok(kind[:-1], value)
    if kind == "num":
        return _is_num(value)
    if kind == "skill":
        return _is_num(value) and value <= 1.0 + 1e-12  # 1 - CRPS_model/CRPS_baseline can never exceed 1
    if kind == "nonneg":
        return _is_num(value) and value >= 0
    if kind == "pos":
        return _is_num(value) and value > 0
    if kind == "posint":
        return _is_int(value) and value >= 1
    if kind == "nonnegint":
        return _is_int(value) and value >= 0
    if kind == "bool":
        return type(value) is bool
    if kind == "str":
        return type(value) is str and bool(value.strip())
    if kind == "band":
        return value in BANDS and type(value) is str
    if kind == "nonneglist":
        return isinstance(value, list) and bool(value) and all(_is_num(v) and v >= 0 for v in value)
    if kind == "numlist":
        return isinstance(value, list) and bool(value) and all(_is_num(v) for v in value)
    if kind == "intlist":
        return isinstance(value, list) and bool(value) and all(_is_int(v) for v in value)
    if kind == "boollist":
        return isinstance(value, list) and bool(value) and all(type(v) is bool for v in value)
    if kind == "list":
        return isinstance(value, list) and bool(value)
    if kind == "dict":
        return isinstance(value, dict) and bool(value)
    raise AssertionError(kind)


def _check_key_field(name: str, i: int, field: str, value, block: str = "") -> None:
    if field == "horizon_step":
        if not _is_int(value) or value < 1:
            raise _fail(f"{name}[{i}].horizon_step must be a whole number >= 1 (steps are 1-based, ADR-J4), got {_r(value)}")
        if block in STEP_ONE_BLOCKS and value != GRADED_STEP:
            raise _fail(
                f"{name}[{i}].horizon_step must be 1, got {_r(value)}: the {block} group is graded at step 1 only, the one "
                "step a model states a range for (owner decision D22, TC-JU9-04)"
            )
    elif type(value) is not str or not value.strip():
        raise _fail(f"{name}[{i}] has no '{field}' (every entry carries its task/region/step keys)")


def _check_block(name: str, block) -> dict:
    if block is None:
        raise _fail(f"the {name} group is missing (null)")
    if not isinstance(block, dict) or not block:
        raise _fail(f"the {name} group must be a non-empty mapping, got {type(block).__name__}")
    block = _plain(block, name)
    list_name, key_fields = BLOCK_KEYS[name]
    allowed_block = {list_name, *BLOCK_LEVEL_FIELDS.get(name, ())}
    if set(block) - allowed_block:
        raise _fail(f"{name} has fields the spec does not define: {sorted(set(block) - allowed_block)}")
    entries = block.get(list_name)
    if not isinstance(entries, list) or not entries:
        raise _fail(f"{name}.{list_name} is missing or empty — a verdict never carries an empty group")
    required = ENTRY_FIELDS[name]
    seen = set()
    for i, entry in enumerate(entries):
        where = f"{name}.{list_name}[{i}]"
        if not isinstance(entry, dict):
            raise _fail(f"{where} must be a mapping")
        for field in key_fields:
            if field not in entry:
                raise _fail(f"{where} has no '{field}' (every entry carries its task/region/step keys)")
            _check_key_field(f"{name}.{list_name}", i, field, entry[field], name)
        unknown = set(entry) - set(key_fields) - set(required)
        if unknown:
            raise _fail(f"{where} has fields the spec does not define: {sorted(unknown)}")
        for field, kind in required.items():
            if field not in entry:
                raise _fail(f"{where} is missing its required field '{field}'")
            if not _kind_ok(kind, entry[field]):
                raise _fail(f"{where}.{field} must be {kind} (got {_r(entry[field])}) — a field that could not be computed aborts the run")
        key = tuple(entry[f] for f in key_fields)
        if key in seen:
            raise _fail(f"{name}.{list_name} has two entries for the same key {key}")
        seen.add(key)
    return block


def _check_calibration(block: dict) -> None:
    for i, entry in enumerate(block["per_task"]):
        levels, coverage = entry["levels"], entry["coverage"]
        if levels != CALIBRATION_LEVELS:
            raise _fail(f"calibration.per_task[{i}].levels must be exactly {CALIBRATION_LEVELS} (ADR-J2)")
        if len(levels) != len(coverage):
            raise _fail(f"calibration.per_task[{i}]: levels and coverage differ in length")
        if not all(0.0 <= v <= 1.0 for v in coverage):
            raise _fail(f"calibration.per_task[{i}]: coverage must lie in [0, 1]")
        # (the judge may not import itertools, so no `pairwise`)
        if any(b < a for a, b in zip(coverage, coverage[1:])):  # noqa: RUF007
            raise _fail(
                f"calibration.per_task[{i}]: coverage must not fall as the interval widens (the intervals are "
                "nested, so a wider one always covers at least as much)"
            )
        per_dimension = entry["per_dimension"]
        widths = {len(row) if isinstance(row, list) else -1 for row in per_dimension}
        if len(per_dimension) != len(levels) or len(widths) != 1 or -1 in widths or 0 in widths or not all(
            _is_num(v) and 0.0 <= v <= 1.0 for row in per_dimension for v in row
        ):
            raise _fail(
                f"calibration.per_task[{i}].per_dimension must be one row of per-quantity coverages (numbers in "
                f"[0, 1], the same length in every row) for each of the {len(levels)} levels"
            )


def _check_exception_bands(i: int, entry: dict) -> None:
    bands = entry["bands"]
    ok = (
        set(bands) == {"green", "amber", "red"}
        and _pair(bands["green"])
        and isinstance(bands["amber"], list)
        and len(bands["amber"]) == 2
        and all(_pair(x) for x in bands["amber"])
        and type(bands["red"]) is str
        and bool(bands["red"].strip())
    )
    if not ok:
        raise _fail(
            f"exceptions.per_task[{i}].bands must be {{green: [lo, hi], amber: [[lo, hi], [lo, hi]], red: text}} "
            "(judge spec §5)"
        )
    g_lo, g_hi = bands["green"]
    (a1_lo, a1_hi), (a2_lo, a2_hi) = bands["amber"]
    if not (a1_lo <= a1_hi and a1_hi + 1 == g_lo and g_lo <= g_hi and g_hi + 1 == a2_lo and a2_lo <= a2_hi):
        raise _fail(
            f"exceptions.per_task[{i}].bands must be contiguous whole-number ranges: amber-low, then green, then "
            "amber-high with no gap or overlap (ADR-J4)"
        )
    observed = entry["observed"]
    expected_band = "green" if g_lo <= observed <= g_hi else (
        "amber" if (a1_lo <= observed <= a1_hi or a2_lo <= observed <= a2_hi) else "red"
    )
    if entry["band"] != expected_band:
        raise _fail(
            f"exceptions.per_task[{i}]: band={_r(entry['band'])} but observed={observed} against {bands} is "
            f"{_r(expected_band)}"
        )


def _pair(x) -> bool:
    return isinstance(x, list) and len(x) == 2 and all(_is_int(v) and v >= 0 for v in x) and x[0] <= x[1]


def _check_climatology(block: dict) -> None:
    for i, entry in enumerate(block["per_task"]):
        fields = ("switch_step", "agreement_mean_abs_z", "agreement_activity", "agrees")
        if len({entry[f] is None for f in fields}) != 1:
            raise _fail(
                f"climatology.per_task[{i}]: switch_step, agreement_mean_abs_z, agreement_activity and agrees are all null "
                "(the task never left trajectory grading) or all present — never a mixture"
            )


def _check_trust_horizons(block: dict, dt: float) -> None:
    for i, entry in enumerate(block["per_task"]):
        expected = entry["steps"] * dt
        if abs(entry["world_time"] - expected) > 1e-9 * max(1.0, abs(expected)):
            raise _fail(
                f"trust_horizons.per_task[{i}]: world_time={entry['world_time']} but steps x dt = {expected}"
            )


def _check_cross_block(blocks: dict) -> None:
    """Every group covers the same (task, region) pairs; error_vs_horizon covers the same regions."""
    pairs = {name: {(e["task"], e["region"]) for e in blocks[name][BLOCK_KEYS[name][0]]} for name in TASK_REGION_BLOCKS}
    reference = pairs["skill"]
    for name in (*TASK_REGION_BLOCKS[1:], "exceptions", "trials"):
        if name in ("exceptions", "trials"):
            found = {(e["task"], e["region"]) for e in blocks[name]["per_task"]}
        else:
            found = pairs[name]
        if found != reference:
            raise _fail(
                f"{name} covers different (task, region) pairs than skill: missing {sorted(reference - found)}, "
                f"extra {sorted(found - reference)} — a verdict is complete or it is not issued (JU-9)"
            )
    sizes = {(e["task"], e["region"]): e["n_trials"] for e in blocks["calibration"]["per_task"]}
    for e in blocks["exceptions"]["per_task"]:
        if sizes[(e["task"], e["region"])] != e["n_trials"]:
            raise _fail(
                f"exceptions n_trials={e['n_trials']} differs from calibration n_trials="
                f"{sizes[(e['task'], e['region'])]} for {(e['task'], e['region'])} — one shared trial set"
            )
    switch = {(e["task"], e["region"]): e["switch_step"] for e in blocks["climatology"]["per_task"]}
    for e in blocks["trust_horizons"]["per_task"]:
        cap = switch[(e["task"], e["region"])]
        if cap is not None and e["steps"] > cap:
            raise _fail(
                f"trust_horizons steps={e['steps']} for {(e['task'], e['region'])} exceeds the switch step {cap} — "
                "the trust horizon is capped at the switch step (ADR-J5)"
            )
        if cap is not None and e["capped"] != (e["steps"] == cap):
            raise _fail(
                f"trust_horizons capped={e['capped']} for {(e['task'], e['region'])} but steps={e['steps']} and the switch "
                f"step is {cap}: a horizon is capped exactly when it reached the switch step without leaving tolerance (ADR-J5)"
            )
        if e["capped"] and e["steps"] < 1:
            raise _fail(
                f"trust_horizons capped=True for {(e['task'], e['region'])} with steps=0: a horizon that failed at step 1 "
                "is a measured zero, never a floor (ADR-J5)"
            )
    regions = {r for _, r in reference}
    covered = {e["region"] for e in blocks["error_vs_horizon"]["per_region"]}
    if covered != regions:
        raise _fail(f"error_vs_horizon covers regions {sorted(covered)} but the other groups cover {sorted(regions)}")
    _check_horizons_against_the_error_curve(blocks["trust_horizons"], blocks["error_vs_horizon"])


def _check_horizons_against_the_error_curve(trust: dict, error_vs_horizon: dict) -> None:
    """Every trust horizon must say what its own region's error curve says (ADR-J5, `horizon.py`).

    In plain words: a trust horizon of N steps is a claim about the curve of typical error printed beside it: the
    error stayed within the task's tolerance at every step up to N. If the horizon is a measured limit (not
    `capped`), the error must also have left the tolerance at step N + 1, the step that ended the trust. A verdict
    whose horizon and curve tell different stories is refused.

    The rule is exactly the producer's (`compute_trust_horizons`), no stricter and no looser. There the cap is the
    switch step, or the task's own horizon if there is none; `capped` is true when the median error is within the
    tolerance (closed: equal is within) at every step 1..cap, and then `steps` = cap; otherwise `steps` is the
    first failing step minus one, so it lies below the cap. Hence, with E the median error at a step:
      - always: E[s] <= tolerance for every s in 1..steps (and the curve reaches step `steps`);
      - not capped: the curve reaches step steps + 1 and E[steps + 1] > tolerance (steps + 1 <= cap <= the
        curve's last step, so the producer always has that step);
      - capped: steps equals the switch step when there is one, and is at least 1 (both checked in
        `_check_cross_block`); with no switch step the cap is the task's horizon, which the verdict does not
        carry, so the first rule (within tolerance through `steps`) is all the curve can confirm.
    The tolerance and the medians reach the verdict as the same floats the producer compared, so the comparison
    here is exact."""
    curves = {e["region"]: dict(zip(e["steps"], e["median_error"])) for e in error_vs_horizon["per_region"]}
    for e in trust["per_task"]:
        task, region, steps, tolerance = e["task"], e["region"], e["steps"], e["tolerance"]
        curve = curves[region]
        where = f"trust_horizons for task {task!r} in region {region!r}"
        for s in range(1, steps + 1):
            if s not in curve:
                raise _fail(f"{where}: steps={steps} but the region's error curve does not reach step {s} (ADR-J5)")
            if not curve[s] <= tolerance:
                raise _fail(
                    f"{where}: steps={steps} says the typical error stayed within the tolerance {tolerance} through "
                    f"step {steps}, but the error curve is {curve[s]} at step {s} (ADR-J5)"
                )
        if not e["capped"]:
            after = steps + 1
            if after not in curve:
                raise _fail(
                    f"{where}: capped=False says the trust ended at step {after}, but the region's error curve does "
                    f"not reach step {after} (a horizon that never left tolerance is capped, ADR-J5)"
                )
            if not curve[after] > tolerance:
                raise _fail(
                    f"{where}: capped=False says the typical error left the tolerance {tolerance} at step {after}, "
                    f"but the error curve is {curve[after]} there, within it (ADR-J5)"
                )


def _check_error_vs_horizon(block: dict) -> None:
    dt = block.get("dt")
    if not _is_num(dt) or not dt > 0:
        raise _fail("error_vs_horizon.dt must be a positive number (reporting draws world time from it)")
    for i, entry in enumerate(block["per_region"]):
        lengths = set()
        for field in ("steps", "median_error", "divergence_reference"):
            series = entry.get(field)
            if not isinstance(series, list) or not series:
                raise _fail(f"error_vs_horizon.per_region[{i}].{field} is missing or empty")
            lengths.add(len(series))
        if len(lengths) != 1:
            raise _fail(f"error_vs_horizon.per_region[{i}]: steps, median_error and divergence_reference differ in length")
        if entry["steps"][0] != 0:
            raise _fail(f"error_vs_horizon.per_region[{i}].steps must start at 0 (the shared step-zero origin)")
        if any(b <= a for a, b in zip(entry["steps"], entry["steps"][1:])):
            raise _fail(f"error_vs_horizon.per_region[{i}].steps must be strictly increasing")


def _check_trials_and_exceptions(trials: dict, exceptions: dict) -> None:
    by_key = {}
    for i, entry in enumerate(trials["per_task"]):
        lengths = {len(entry[field]) for field in TRIAL_ARRAYS}
        if len(lengths) != 1:
            raise _fail(f"trials.per_task[{i}]: the per-trial arrays differ in length")
        if any(lo != 0 for lo in entry["band_lo"]):
            raise _fail(f"trials.per_task[{i}]: band_lo is always 0 — a distance is never negative (judge spec §5)")
        # the miss flag is exactly the comparison the chart draws: above the line is a miss, on it is inside (§5)
        for trial, (distance, hi, flag) in enumerate(zip(entry["outcome_distance"], entry["band_hi"], entry["is_exception"])):
            if flag != (distance > hi):
                raise _fail(
                    f"trials.per_task[{i}] for task {entry['task']!r} in region {entry['region']!r}, trial {trial}: "
                    f"is_exception={flag} but outcome_distance={distance} and band_hi={hi} — a trial is an "
                    "exception exactly when outcome_distance > band_hi, the edge itself inside (judge spec §5, TC-JU9-03)"
                )
        by_key[(entry["task"], entry["region"], entry["horizon_step"])] = (sum(entry["is_exception"]), lengths.pop())
    for i, entry in enumerate(exceptions["per_task"]):
        key = (entry["task"], entry["region"], entry["horizon_step"])
        if key not in by_key:
            raise _fail(f"exceptions.per_task[{i}] {key} has no matching trials entry")
        observed_sum, n_points = by_key[key]
        if entry["observed"] != observed_sum:
            raise _fail(
                f"exceptions.per_task[{i}] {key}: observed={entry['observed']} but trials.is_exception sums to "
                f"{observed_sum} — they are one fact and must agree (TC-JU9-03)"
            )
        if entry["n_trials"] != n_points:
            raise _fail(
                f"exceptions.per_task[{i}] {key}: n_trials={entry['n_trials']} but the trials entry holds "
                f"{n_points} points — the header count and the points are one fact"
            )
        _check_exception_bands(i, entry)
    band_sets = {repr(e["bands"]) for e in exceptions["per_task"]}
    if len(band_sets) > 1:
        raise _fail("exceptions entries carry different `bands` — the pre-registered bands are one fixed set (JU-11)")
    if {(e["task"], e["region"], e["horizon_step"]) for e in exceptions["per_task"]} != set(by_key):
        raise _fail("every trials entry needs exactly one matching exceptions entry")


@dataclass(frozen=True, slots=True)
class Verdict:
    """The pure verdict (judge spec §5). Construction is the check: an incomplete one cannot exist."""

    world: str
    skill: dict
    error_vs_horizon: dict
    calibration: dict
    sharpness: dict
    exceptions: dict
    trials: dict
    climatology: dict
    trust_horizons: dict
    not_tested: tuple
    limitations: tuple

    def __post_init__(self) -> None:
        try:
            self._validate()
        except VerdictIncompleteError:
            raise
        except Exception as exc:
            raise _fail(f"the verdict cannot be built from this input ({type(exc).__name__})") from exc

    def _validate(self) -> None:
        if type(self.world) is not str or not self.world.strip():
            raise _fail("the verdict needs the world's name")
        checked = {name: _check_block(name, block) for name, block in self._blocks().items()}
        _check_error_vs_horizon(checked["error_vs_horizon"])
        _check_calibration(checked["calibration"])
        _check_climatology(checked["climatology"])
        _check_trust_horizons(checked["trust_horizons"], checked["error_vs_horizon"]["dt"])
        _check_trials_and_exceptions(checked["trials"], checked["exceptions"])
        _check_cross_block(checked)
        for name, block in checked.items():
            object.__setattr__(self, name, _freeze(block))
        limitations = tuple(self.limitations) if self.limitations is not None else None  # one pass: iterators too
        not_tested = tuple(self.not_tested) if self.not_tested is not None else None
        if limitations != JU10_DISCLOSURES:
            raise _fail("limitations must be the JU-10 disclosures of ADR-J7, verbatim and in order")
        if not_tested != NOT_TESTED:
            raise _fail("not_tested must be the fixed not-tested list (judge spec §5)")
        object.__setattr__(self, "limitations", JU10_DISCLOSURES)  # the constants themselves, not the caller's objects
        object.__setattr__(self, "not_tested", NOT_TESTED)

    def __init_subclass__(cls, **kwargs):
        raise TypeError("Verdict cannot be subclassed: a subclass could carry fields the verdict must not have")

    def __reduce__(self):  # copy / pickle go back through every check
        return (Verdict, (
            self.world, self.skill, self.error_vs_horizon, self.calibration, self.sharpness, self.exceptions,
            self.trials, self.climatology, self.trust_horizons, self.not_tested, self.limitations,
        ))

    def _blocks(self) -> dict:
        """The eight computed groups by name (explicit, so no name lookup by string is needed)."""
        return {
            "skill": self.skill,
            "error_vs_horizon": self.error_vs_horizon,
            "calibration": self.calibration,
            "sharpness": self.sharpness,
            "exceptions": self.exceptions,
            "trials": self.trials,
            "climatology": self.climatology,
            "trust_horizons": self.trust_horizons,
        }

    def to_dict(self) -> dict:
        """The record in schema order, as plain JSON-able data (a deep copy — editing it changes nothing)."""
        out = {"schema": VERDICT_SCHEMA, "world": self.world}
        for name, block in self._blocks().items():
            out[name] = _thaw(block)  # a fresh deep copy of plain data: editing the result changes nothing
        out["not_tested"] = list(self.not_tested)
        out["limitations"] = list(self.limitations)
        return out


def assemble_verdict(
    *, world, skill, error_vs_horizon, calibration, sharpness, exceptions, trials, climatology, trust_horizons
) -> Verdict:
    """Put the eight computed groups together with the fixed text, or refuse (TC-JU9-01/02).

    Every group is required by keyword, so a group cannot be left out by accident, and
    `Verdict` itself refuses any that is missing, null, empty, non-finite or mis-keyed.
    """
    return Verdict(
        world=world,
        skill=skill,
        error_vs_horizon=error_vs_horizon,
        calibration=calibration,
        sharpness=sharpness,
        exceptions=exceptions,
        trials=trials,
        climatology=climatology,
        trust_horizons=trust_horizons,
        not_tested=NOT_TESTED,
        limitations=JU10_DISCLOSURES,
    )
