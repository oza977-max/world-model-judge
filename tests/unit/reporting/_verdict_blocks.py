"""Verdict-shaped envelopes made by the real judge, for the reporting tests.

In plain words: the charts must be tested on what the judge actually produces, not on hand-typed
dicts that agree with the chart's own assumptions. This builds envelopes from the judge's own
`compute_*` functions on the judge test builder's input (two regions, two tasks with switch steps).
"""

from __future__ import annotations

from tests.unit.judge._builders import fit_error_curves, forecasts, judge_input_kwargs, make_input
from wmj.judge.calibration import compute_calibration
from wmj.judge.climatology import compute_climatology
from wmj.judge.horizon import compute_error_vs_horizon
from wmj.judge.sharpness import compute_sharpness
from wmj.judge.types import Forecasts, JudgeInput


def envelope(*, name="direct", is_fixture=False, inp=None, world="lv", predictions=None):
    if predictions is not None:
        kw = judge_input_kwargs()
        kw["predictions"] = predictions
        inp = JudgeInput(**kw)
    inp = inp if inp is not None else make_input()
    return {
        "model_ref": "opaque-0",
        "model_name": name,
        "is_fixture": is_fixture,
        "verdict": {
            "world": world,
            "error_vs_horizon": compute_error_vs_horizon(inp),
            "climatology": compute_climatology(inp),
            "calibration": compute_calibration(inp),
            "sharpness": compute_sharpness(inp),
        },
        "meta": {},
    }


def baseline_envelopes(seed_offset: int = 10) -> list[dict]:
    """Two baseline envelopes on the same world and trials as `envelope()` (different predictions)."""
    from tests.unit.judge._builders import forecasts

    return [
        envelope(name="persistence", predictions=forecasts(seed_offset)),
        envelope(name="linear", predictions=forecasts(seed_offset + 1)),
    ]


META = {"seed": 20260825, "platform": "linux-x86_64", "prereg_commit": "0" * 40, "thresholds_file": "prereg/thresholds.json"}


def action_response(blind=False):
    """An MU-3 result shaped as `harness.action_response.ActionResponseResult` gives it."""
    if blind:
        return {"action_blind": True, "n_probes": 48, "n_responding": 0, "largest_change": 0.0, "tolerance": 1e-9}
    return {"action_blind": False, "n_probes": 48, "n_responding": 48, "largest_change": 0.031, "tolerance": 1e-9}


# the code record and the overrides checked (P6-C02d): what `wmj run` hands the writer besides the fingerprint
PROVENANCE = {"code_commit": "1" * 40, "changed_since_freeze": ["src/wmj/a.py"],
              "environment_overrides_refused": ["NPY_*", "OPENBLAS_* (except OPENBLAS_NUM_THREADS=1)"]}
FINGERPRINT = {"python": "3.11.0", "numpy": "2.0.0", "blas": "openblas 0.3", "platform": "linux-x86_64",
               "cpu_features": ["AVX2"], "openblas_coretype_override": ""}


def full_envelope(*, name="direct", is_fixture=False, seed=1, world="lv", ref="opaque-0", action_blind=False):
    """A complete envelope: every verdict group computed by the real judge and assembled through its door."""
    from wmj.judge.calibration import compute_calibration as calibration
    from wmj.judge.exceptions import compute_exceptions_and_trials
    from wmj.judge.horizon import compute_trust_horizons
    from wmj.judge.skill import compute_skill
    from wmj.judge.verdict import assemble_verdict

    kw = judge_input_kwargs()
    kw.update(world=world, predictions=forecasts(seed))
    inp = JudgeInput(**kw)
    exceptions, trials = compute_exceptions_and_trials(inp)
    verdict = assemble_verdict(
        world=world, skill=compute_skill(inp), error_vs_horizon=compute_error_vs_horizon(inp),
        calibration=calibration(inp), sharpness=compute_sharpness(inp), exceptions=exceptions, trials=trials,
        climatology=compute_climatology(inp), trust_horizons=compute_trust_horizons(inp),
    )
    return {"model_ref": ref, "model_name": name, "is_fixture": is_fixture, "verdict": verdict.to_dict(), "meta": dict(META),
            "action_response": action_response(action_blind)}


def set_crps(env, crps, task="lv-control", region="training"):
    """Give one skill entry a chosen ordinary error (a test needs rankings it can predict)."""
    for entry in env["verdict"]["skill"]["per_task_region"]:
        if (entry["task"], entry["region"]) == (task, region):
            entry["crps"] = crps
    return env


def set_horizon(env, steps, task="lv-control", region="training", cycle=3.5, capped=None):
    """Give one trust-horizon entry a chosen length, with its world time and cycle fraction to match.

    `capped` (the horizon is only a floor, judge ADR-J5) follows the entry's switch step unless given: a horizon that
    reaches the switch step is capped there, any shorter one is measured. The region's error curve is then refitted
    so it says the same as every trust horizon read from it (the verdict door checks this, `fit_error_curves`)."""
    dt = env["verdict"]["error_vs_horizon"]["dt"]
    switch = next((c["switch_step"] for c in env["verdict"].get("climatology", {}).get("per_task", [])
                   if (c["task"], c["region"]) == (task, region)), None)
    for entry in env["verdict"]["trust_horizons"]["per_task"]:
        if (entry["task"], entry["region"]) == (task, region):
            if capped is None:
                capped = (steps == switch) if switch is not None else (bool(entry.get("capped")) and steps >= 1)
            entry.update(steps=steps, world_time=steps * dt, natural_units=f"{steps * dt / cycle:.2f} cycles", capped=capped)
    fit_error_curves(env["verdict"], strict=False)  # where no curve fits, the door (if the test reaches it) refuses
    return env


def set_skill(env, task, region, *, vs_persistence, vs_linear):
    """Give one skill entry chosen one-step skill scores against the two baselines (MU-5 tests: constructed
    stand-in skills, never a measurement of a real model)."""
    for entry in env["verdict"]["skill"]["per_task_region"]:
        if (entry["task"], entry["region"]) == (task, region):
            entry.update(vs_persistence=vs_persistence, vs_linear=vs_linear)
    return env


UNRIGGED = ("direct", "ensemble")  # the two unrigged models of `run_envelopes` (stand-in envelopes, not measurements)


def accuracy_for(envelopes, pair=UNRIGGED, margin=0.05):
    """The MU-5 accuracy-match record `wmj run` hands the writer, made by the harness's own function
    (`harness.run.accuracy_match`), so the reporting tests read what the run really produces."""
    from wmj.harness.run import accuracy_match

    return accuracy_match(envelopes, pair, margin)


def run_envelopes():
    """One world's run: two baselines, two unrigged models and a fixture, every one judged by the real judge."""
    return [
        full_envelope(name="persistence", seed=2, ref="opaque-0", action_blind=True),  # baselines ignore the action
        full_envelope(name="linear", seed=3, ref="opaque-1", action_blind=True),
        full_envelope(name="direct", seed=1, ref="opaque-2"),
        full_envelope(name="ensemble", seed=4, ref="opaque-3"),
        full_envelope(name="fx-brittle", is_fixture=True, seed=5, ref="opaque-4"),
    ]


__all__ = ["FINGERPRINT", "META", "UNRIGGED", "Forecasts", "accuracy_for", "action_response", "baseline_envelopes", "envelope",
           "full_envelope", "run_envelopes", "set_crps", "set_horizon", "set_skill"]
