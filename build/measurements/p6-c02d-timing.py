"""The whole run, timed end to end before the freeze, with real-size stand-ins (P6-C02d, freeze condition 4).

In plain words: the judged run must finish in under 600 seconds on an ordinary 4-core machine (judge ADR-J6,
TC-NF2-01). Until now that was an estimate: training was timed on its own, and the rest was a remainder. This
script times the whole thing at once, on this machine, at the pre-registered sizes: the startup scan, the
pre-run checks, building the shared exam, training, every model's rollouts, the lever check, judging, the charts
and the writer. It prints how long each part took, and the total against 600 s. Over budget is reported, not an
abort.

**What it must never do: judge a real model early.** No evaluation trial may be run on the trained `direct` or
`ensemble`, or on a test model built round `direct`'s trained core, before the freeze (models ADR-M5; the
pre-registration rule). So:
- `direct` and `ensemble` are **trained for real**, on the real training data the run builds, with the real
  recipe, inside the run exactly where the judged run trains them. Training measures nothing about the
  evaluation trials. Each trained network is timed and then thrown away; nothing ever calls it.
- Every network that runs on evaluation trials is a **real-size stand-in**: `direct`'s shape (2 hidden layers of
  64, a guess and an error bar per quantity) and the ensemble's five members of the same shape, their starting
  weights drawn from a seed stream of their own (`STAND_IN`), and never trained.
- The four fixtures wrap that same untrained stand-in core, never a trained one.
- The baselines are the real ones.
A unit test holds the script to this (`tests/unit/harness/test_timing_standins.py`): the stand-ins' weights are
exactly freshly drawn starting weights, they are not the trained networks, the fixtures wrap the stand-in core,
and training really runs.

It runs `harness.trials.run_trials` with that roster (not `wmj run`, which refuses before the freeze), then the
real writer, `reporting.writer.write_run`, into a scratch folder outside the repository, deleted afterwards
unless `--keep` is given. It prints no number about any model: only times, and what machine it ran on.

What cannot run before the freeze, and is not timed: certifying the four frozen files and checking the freeze is
on `origin` (both a few git commands). The startup scan is timed with ten invented terms, because the owner's
private list is not loaded here; the real list may be longer or shorter.

Run:  .venv/bin/python build/measurements/p6-c02d-timing.py   (about ten minutes)
"""

from __future__ import annotations

import time

_STARTED = time.perf_counter()  # the clock starts before the imports, as it would for `python -m wmj run`

from wmj.harness.thread_guard import ensure_single_threaded  # noqa: E402

ensure_single_threaded()  # before NumPy loads, as `python -m wmj` does (cross-cutting ADR-002 rule 1)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

from wmj.harness import confidentiality, freeze_integrity, run, trials  # noqa: E402
from wmj.harness.fingerprint import runtime_fingerprint  # noqa: E402
from wmj.harness.prereg import parse_matching_margin, parse_run_seed  # noqa: E402
from wmj.harness.training import parse_training_recipe  # noqa: E402
from wmj.models import baselines, direct, ensemble, fixtures  # noqa: E402
from wmj.models.base import SeedSource  # noqa: E402
from wmj.models.mlp import MLP  # noqa: E402
from wmj.reporting import writer  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BUDGET_SECONDS = 600  # judge ADR-J6, TC-NF2-01
STAND_IN = "timing-stand-in"  # the seed stream of the stand-ins' starting weights: no model's own stream
INVENTED_TERMS = tuple(f"qzvexterm{i:02d}" for i in range(10))  # invented, for timing the scan; never real terms
FIXTURES = {"fx-action-blind": fixtures.FxActionBlind, "fx-brittle": fixtures.FxBrittle,
            "fx-honest-rough": fixtures.FxHonestRough, "fx-overconfident": fixtures.FxOverconfident}
PHASE_ORDER = ("start-up: Python and the imports", "startup checks: the full confidentiality scan",
               "pre-run checks: the recipe, the measurement definitions, the code lock",
               "the shared exam: truth, divergence benchmark, climatology tables", "the training data", "training",
               "rollouts", "the lever check (action response)", "judging", "charts", "writer: verdicts, manifest, page")


class Phases:
    """Seconds spent in each phase. A phase timed inside another counts only for itself (exclusive times), so the
    phases add up to the time they cover."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self._inner: list[float] = []

    @contextlib.contextmanager
    def timed(self, phase: str):
        self._inner.append(0.0)
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.seconds[phase] = self.seconds.get(phase, 0.0) + elapsed - self._inner.pop()
            if self._inner:
                self._inner[-1] += elapsed

    def wrap(self, phase: str, function):
        def timed_call(*args, **kwargs):
            with self.timed(phase):
                return function(*args, **kwargs)

        timed_call.__wrapped__ = function
        return timed_call


def untrained(sizes: tuple[int, ...], run_seed: int, *purpose: str) -> MLP:
    """A network of the given sizes, its starting weights drawn from the stand-ins' own stream, never trained."""
    net = MLP(sizes, SeedSource(run_seed, STAND_IN).rng(*purpose))
    net.freeze()  # read-only, as a trained network is: nothing can train it afterwards either
    return net


def stand_in_roster(phases: Phases) -> dict:
    """The timing's roster: the real run's names, with real-size untrained stand-ins wherever a network is judged.

    `direct` and `ensemble` first train their real networks exactly as their real factories do (timed as
    "training"), then drop them and return the stand-in. One stand-in core per world, shared by `direct` and the
    four fixtures, as the real trained core is shared (models ADR-M4)."""
    cores: list[tuple[object, MLP]] = []  # (the world's training data, its stand-in core)

    def core(ctx, run_seed: int, training) -> MLP:
        for held, net in cores:
            if held is training:
                return net
        d, a = ctx.state_dim, ctx.action_dim
        net = untrained((d + a, direct.HIDDEN_UNITS, direct.HIDDEN_UNITS, 2 * d), run_seed, "direct", "weights")
        cores.append((training, net))
        return net

    def direct_stand_in(ctx, seeds: SeedSource, training):
        with phases.timed("training"):
            trained = direct.train_direct(ctx, SeedSource(seeds.run_seed, "direct"), training)  # as shared_direct_core
        del trained  # timed, then thrown away: it never sees an evaluation trial
        return direct.DirectModel(ctx, core(ctx, seeds.run_seed, training))

    def ensemble_stand_in(ctx, seeds: SeedSource, training):
        with phases.timed("training"):
            trained = ensemble.train_ensemble(ctx, seeds, training)  # as ensemble_factory
        del trained  # timed, then thrown away
        d, a = ctx.state_dim, ctx.action_dim
        sizes = (d + a, direct.HIDDEN_UNITS, direct.HIDDEN_UNITS, d)
        return ensemble.EnsembleModel(ctx, [untrained(sizes, seeds.run_seed, "ensemble", "member", str(k), "weights")
                                            for k in range(ensemble.ENSEMBLE_MEMBERS)])

    def fixture(cls):
        def build(ctx, seeds: SeedSource, training):
            inner = direct.DirectModel(ctx, core(ctx, seeds.run_seed, training))  # the stand-in core, never trained
            if cls is fixtures.FxHonestRough:  # its noise key from its own stream, as the real factory draws it
                return cls(ctx, inner, int(seeds.rng("noise").integers(0, 2**63 - 1)))
            return cls(ctx, inner)

        return build

    return {"direct": direct_stand_in, "ensemble": ensemble_stand_in,
            **{name: fixture(cls) for name, cls in FIXTURES.items()},
            "linear": baselines.linear_factory, "persistence": baselines.persistence_factory}


def production_config() -> trials.RunConfig:
    """The run's sizes exactly as `wmj run` builds them from the recipe, checked as `wmj run` checks them."""
    recipe = (REPO / "prereg" / "recipe.md").read_text(encoding="utf-8")
    thresholds = json.loads((REPO / run.THRESHOLDS_FILE).read_text(encoding="utf-8"), object_pairs_hook=run._no_repeats)
    config = trials.RunConfig(run_seed=parse_run_seed(recipe), recipe=parse_training_recipe(recipe),
                              thresholds=thresholds)
    freeze_integrity.check_measurement_definitions(recipe, config)  # the recipe's own sizes, or this stops
    return config


@contextlib.contextmanager
def instrumented(phases: Phases):
    """Time the run's parts where they are called, by wrapping the module functions `run_trials` and the writer
    look up; everything is put back afterwards. Nothing about what they compute changes."""
    targets = (
        (trials, "build_world_trials", PHASE_ORDER[3]), (trials, "build_training_data", PHASE_ORDER[4]),
        (trials, "_roll_all", PHASE_ORDER[6]), (trials, "check_action_response", PHASE_ORDER[7]),
        (trials, "assemble_input", PHASE_ORDER[8]), (trials, "judge_one", PHASE_ORDER[8]),
        (writer, "render_comparison_chart", PHASE_ORDER[9]), (writer, "render_horizon_charts", PHASE_ORDER[9]),
        (writer, "render_calibration_chart", PHASE_ORDER[9]), (writer, "render_exception_charts", PHASE_ORDER[9]),
        (writer, "write_run", PHASE_ORDER[10]),
    )
    saved = [(module, name, getattr(module, name)) for module, name, _phase in targets]
    try:
        for module, name, phase in targets:
            setattr(module, name, phases.wrap(phase, getattr(module, name)))
        yield
    finally:
        for module, name, function in saved:
            setattr(module, name, function)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", help="a folder outside the repository to write into (default: a temporary one)")
    parser.add_argument("--keep", action="store_true", help="keep the written folder (it holds stand-ins' output)")
    args = parser.parse_args(argv)
    imports_done = time.perf_counter()
    freeze_integrity.check_environment_overrides()  # the same refusal `wmj run` makes first
    phases = Phases()
    phases.seconds[PHASE_ORDER[0]] = imports_done - _STARTED
    with phases.timed(PHASE_ORDER[1]):
        confidentiality.scan_repository(REPO, INVENTED_TERMS)  # the result is not used: only its cost
        confidentiality.git_config(REPO, "core.hooksPath")
    with phases.timed(PHASE_ORDER[2]):
        recipe = (REPO / "prereg" / "recipe.md").read_text(encoding="utf-8")
        config = production_config()
        unrigged = freeze_integrity.parse_unrigged_models(recipe)
        margin = parse_matching_margin(recipe)
        fingerprint = runtime_fingerprint()
        try:
            freeze_integrity.check_code_lock(REPO)  # timed for its cost; its answer does not matter here
        except freeze_integrity.FreezeIntegrityError:
            pass
        commit = freeze_integrity.code_commit(REPO)
    meta = {"seed": config.run_seed, "platform": run.platform_name(), "prereg_commit": "timing-before-the-freeze",
            "thresholds_file": run.THRESHOLDS_FILE}
    scratch = Path(args.out).resolve() if args.out else Path(tempfile.mkdtemp(prefix="wmj-timing-"))
    if scratch == REPO or REPO in scratch.parents:
        raise SystemExit("the timing writes stand-ins' output: give a folder outside the repository")
    out = scratch / "out"
    print(f"timing the whole run at the recipe's sizes (run seed {config.run_seed}); writing to {out}", flush=True)
    with instrumented(phases):
        result = trials.run_trials(config, meta, models=stand_in_roster(phases),
                                   admit_roster=lambda flags: freeze_integrity.check_built_roster(unrigged, flags))
        matches = run.accuracy_match(result.envelopes, unrigged, margin)  # needed by the writer; not shown
        provenance = {"code_commit": commit, "changed_since_freeze": [],
                      "environment_overrides_refused": list(freeze_integrity.OVERRIDES_REFUSED)}
        writer.write_run(result.envelopes, result.baseline_names, out, margin, fingerprint, provenance=provenance,
                         accuracy_match=matches)
    total = time.perf_counter() - _STARTED
    del result, matches
    counted = sum(phases.seconds.values())
    print("\n| phase | seconds |\n|---|---|")
    for phase in PHASE_ORDER:
        print(f"| {phase} | {phases.seconds.get(phase, 0.0):.1f} |")
    print(f"| everything else (MU-5's match, the loop around the parts) | {total - counted:.1f} |")
    print(f"| **total, wall clock** | **{total:.1f}** |")
    verdict = "within" if total < BUDGET_SECONDS else "OVER"
    print(f"\ntotal {total:.1f} s against the {BUDGET_SECONDS} s budget: {verdict} budget "
          f"({100.0 * total / BUDGET_SECONDS:.0f}%)")
    print(f"machine: {cpu_model()}, {os.cpu_count()} cores; code commit {commit}")
    print("runtime fingerprint: " + json.dumps(fingerprint, sort_keys=True))
    if not args.keep:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
