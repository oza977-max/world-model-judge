"""`wmj run`, `wmj verify` and `wmj list-models`, driven through `cli.main` (P6-C01b).

In plain words: each test builds a small git repository in a temporary folder, with its own pre-registration
(recipe, prediction, thresholds), freezes it, and runs the real commands from inside it. The roster is the
stand-in one (`_standin.py`) and the sizes are small: the two real models are never measured before the real
freeze (backlog A42). The tests check that:
- the commands refuse without a freeze, before any model is built;
- the run records the freeze commit and the pre-registered seed;
- every model's own pre-registration entry is checked before it is run;
- `verify` reports a match, a mismatch and a different machine correctly.
"""

from __future__ import annotations

import json
import shutil

import pytest

from tests.unit.harness import _standin
from tests.unit.harness._standin import small_thresholds, standin_roster
from tests.unit.harness.test_prereg import (
    KICK_KEYS,
    _commit_prereg,
    _freeze,
    _init_repo,
)
from wmj.harness import cli, run, trials
from wmj.harness.serialize import canonical_serialize

SEED = 20260825
RECIPE = (
    "# a small recipe for the command tests\n"
    "training_trajectories: 40\nsubsample_pairs: 400\nkick_pairs: 1\nheldout_pairs: 50\ngradcheck_pairs: 4\n"
    "heldout_kick_pairs: 1\nmatching_margin: 0.05\n"
    f"run_seed: {SEED}\n" + KICK_KEYS + "models: standin\n"
)
PREDICTION = "We predict the standin model is judged.\n"
SMALL = {"n_trials": _standin.N_SMALL, "horizon": _standin.H_SMALL, "training_horizon": 60, "divergence_starts": 4,
         "climatology_starts": 4, "climatology_steps": 400, "climatology_bins": 4, "climatology_min_samples": 20,
         "probe_states": 4}


def _frozen_repo(tmp_path, *, recipe=RECIPE, prediction=PREDICTION):
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_prereg(repo, recipe=recipe, prediction=prediction,
                   thresholds=json.dumps(small_thresholds(), sort_keys=True), at=1_000_000)
    sha = _freeze(repo, at=1_100_000)
    return repo, sha


COMMAND_ROSTER = ("fx-brittle", "linear", "persistence", "standin")  # small: drawing every chart is the slow part


def _counting(name, factory, built):
    def build(ctx, seeds, training):
        built.append(name)  # so a test can tell whether any model was built at all
        return factory(ctx, seeds, training)
    return build


def _stand_in_roster(built):
    roster = standin_roster()
    return {name: _counting(name, roster[name], built) for name in COMMAND_ROSTER}


def _patch_stand_in(patch, built):
    """The stand-in roster at small sizes, through the production code path: discovery and sizes patched."""
    roster = _stand_in_roster(built)
    patch.setattr(trials, "roster", lambda: dict(roster))
    real_config = run.RunConfig
    patch.setattr(run, "RunConfig", lambda **kw: real_config(**{**kw, **SMALL}))


@pytest.fixture
def stand_in(monkeypatch):
    built = []
    _patch_stand_in(monkeypatch, built)
    return built


def _files(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def one_run(tmp_path_factory):
    """One real `wmj run` and one `wmj verify` in a frozen repository, shared by the tests that read them."""
    import contextlib
    import io

    with pytest.MonkeyPatch.context() as patch:
        _patch_stand_in(patch, [])
        repo, sha = _frozen_repo(tmp_path_factory.mktemp("one-run"))
        patch.chdir(repo)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            run_code = cli.main(["run"])
        _publish(repo)
        before = {"published": _files(repo / "published"), "out": _files(repo / "out")}
        checked = io.StringIO()
        with contextlib.redirect_stdout(checked):
            verify_code = cli.main(["verify"])
        after = {"published": _files(repo / "published"), "out": _files(repo / "out")}
    return {"repo": repo, "sha": sha, "run": (run_code, printed.getvalue()), "verify": (verify_code, checked.getvalue()),
            "before": before, "after": after}


# ---- outside in: one command runs the whole thing ------------------------------------------------------------


def test_wmj_run_in_a_frozen_repo_writes_out_with_the_freeze_commit_and_the_preregistered_seed(one_run):
    repo = one_run["repo"]
    code, printed = one_run["run"]
    assert code == 0 and "wrote" in printed
    manifest = json.loads((repo / "out" / "run-manifest.json").read_text(encoding="utf-8"))
    assert manifest["prereg_commit"] == one_run["sha"]  # TC-MU6-07, metadata half
    assert manifest["seed"] == SEED  # read from the frozen recipe, never typed on the command line
    assert manifest["thresholds_file"] == "prereg/thresholds.json"
    assert manifest["platform"] == run.platform_name() and manifest["runtime_fingerprint"]
    verdicts = sorted(p.name for p in (repo / "out" / "verdicts").iterdir())
    assert verdicts == sorted(f"{w}-{n}.json" for w in trials.WORLDS for n in COMMAND_ROSTER)
    page = (repo / "out" / "results.html").read_text(encoding="utf-8")
    assert "FIXTURE: fx-brittle" in page


def test_wmj_verify_finds_a_fresh_run_identical_to_the_published_copy_and_writes_nothing(one_run):
    code, printed = one_run["verify"]
    assert code == 0
    assert "identical: all 8 verdict files and the run manifest match" in printed and "differ" not in printed
    assert one_run["after"] == one_run["before"]  # verify never writes into published/ or out/


def _publish(repo):
    (repo / "published").mkdir()
    shutil.copytree(repo / "out" / "verdicts", repo / "published" / "verdicts")
    shutil.copy(repo / "out" / "run-manifest.json", repo / "published" / "run-manifest.json")


# ---- refusals before any work --------------------------------------------------------------------------------


def test_tc_mu6_08_without_a_freeze_wmj_run_refuses_before_any_model_is_built(tmp_path, monkeypatch, stand_in, capsys):
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_prereg(repo, recipe=RECIPE, prediction=PREDICTION,
                   thresholds=json.dumps(small_thresholds(), sort_keys=True), at=1_000_000)  # never frozen
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    assert "wmj run: refused" in capsys.readouterr().err and "FREEZE" in _last_error(repo)
    assert stand_in == []  # no factory was called: nothing trained, nothing measured
    assert not (repo / "out").exists()


def _last_error(repo):
    from wmj.harness.prereg import PreregError

    try:
        run.judged_run(repo, repo / "out-unused")
    except PreregError as error:
        return str(error)
    return ""


def test_an_edit_to_the_frozen_recipe_is_refused_before_any_model_is_built(tmp_path, monkeypatch, stand_in):
    repo, _sha = _frozen_repo(tmp_path)
    (repo / "prereg" / "recipe.md").write_text(RECIPE.replace(f"run_seed: {SEED}", "run_seed: 7"))
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    assert stand_in == []


def test_an_unrigged_model_without_a_preregistration_entry_is_refused_before_it_is_run(tmp_path, monkeypatch, stand_in, capsys):
    repo, _sha = _frozen_repo(tmp_path, recipe=RECIPE.replace("models: standin\n", ""))
    rolled = []
    real = trials.roll_out
    monkeypatch.setattr(trials, "roll_out", lambda model, *a, **k: rolled.append(type(model).__name__) or real(model, *a, **k))
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    assert "standin" in capsys.readouterr().err
    assert "StandInModel" not in rolled  # refused after it was built, before a single forecast
    assert "standin" in stand_in


@pytest.mark.parametrize("recipe, message", [
    (RECIPE.replace(f"run_seed: {SEED}\n", ""), "run_seed"),
    (RECIPE.replace(f"run_seed: {SEED}", "run_seed: 12.5"), "run_seed"),
    (RECIPE + f"run_seed: {SEED}\n", "more than once"),
])
def test_a_missing_or_malformed_run_seed_is_refused(tmp_path, monkeypatch, stand_in, capsys, recipe, message):
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe)
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    assert message in capsys.readouterr().err and stand_in == []


def test_the_real_recipe_pins_the_run_seed():
    from pathlib import Path

    from wmj.harness.prereg import parse_run_seed

    root = Path(__file__).resolve().parents[3]
    assert parse_run_seed((root / "prereg" / "recipe.md").read_text(encoding="utf-8")) == SEED


def test_the_loop_refuses_the_real_roster_without_a_preregistration_check():
    with pytest.raises(trials.TrialsError, match="admit"):
        trials.run_trials(_standin.small_config(), dict(_standin.META))


def test_the_recipe_counts_read_from_text_equal_those_read_from_the_file(tmp_path):
    from wmj.harness.training import parse_training_recipe, read_training_recipe

    (tmp_path / "recipe.md").write_text(RECIPE)
    assert parse_training_recipe(RECIPE) == read_training_recipe(tmp_path / "recipe.md")


# ---- verify's comparison, on copies of the one real run ---------------------------------------------------------


@pytest.fixture
def two_copies(one_run, tmp_path):
    fresh, published = tmp_path / "fresh", tmp_path / "published"
    shutil.copytree(one_run["repo"] / "out", fresh)
    shutil.copytree(one_run["repo"] / "published", published)
    return fresh, published


def test_identical_copies_compare_identical(two_copies):
    report = run.compare_runs(*two_copies)
    assert report.identical and report.lines[0].startswith("identical: all 8 verdict files")


def test_a_verdict_that_differs_by_one_byte_is_named(two_copies):
    fresh, published = two_copies
    victim = min((published / "verdicts").iterdir())
    victim.write_bytes(victim.read_bytes().replace(b'"world"', b'"World"', 1))
    report = run.compare_runs(fresh, published)
    assert not report.identical and report.lines == (f"differ: verdicts/{victim.name} is not byte-identical to the published copy",)


def test_a_missing_and_an_extra_verdict_are_both_named(two_copies):
    fresh, published = two_copies
    first = min((published / "verdicts").iterdir())
    first.rename(published / "verdicts" / "zz-extra.json")
    report = run.compare_runs(fresh, published)
    assert not report.identical
    assert f"differ: verdicts/{first.name} was produced but is not published" in report.lines
    assert "differ: verdicts/zz-extra.json is published but this run did not produce it" in report.lines


def test_another_machine_alone_leaves_the_run_identical_and_says_so(two_copies):
    fresh, published = two_copies
    data = json.loads((published / "run-manifest.json").read_text(encoding="utf-8"))
    data["runtime_fingerprint"] = {"machine": "some other computer"}
    (published / "run-manifest.json").write_bytes(canonical_serialize(data))
    report = run.compare_runs(fresh, published)
    assert report.identical and report.lines[-1].startswith("note: this machine is described differently")


@pytest.mark.parametrize("field", ["seed", "prereg_commit", "platform", "package_versions"])
def test_a_manifest_that_differs_in_anything_else_is_a_mismatch(two_copies, field):
    fresh, published = two_copies
    data = json.loads((published / "run-manifest.json").read_text(encoding="utf-8"))
    data[field] = {"changed": True}
    (published / "run-manifest.json").write_bytes(canonical_serialize(data))
    report = run.compare_runs(fresh, published)
    assert not report.identical and any(line.startswith("differ: run-manifest.json") for line in report.lines)


def test_verify_without_a_published_run_refuses_before_any_model_is_built(tmp_path, monkeypatch, stand_in, capsys):
    repo, _sha = _frozen_repo(tmp_path)
    monkeypatch.chdir(repo)
    assert cli.main(["verify"]) == 1
    assert "nothing to verify against" in capsys.readouterr().err and stand_in == []


# ---- list-models (TC-MU9-03) ---------------------------------------------------------------------------------------


def test_tc_mu9_03_list_models_routes_through_the_cli_to_the_harness_roster(tmp_path, monkeypatch, capsys):
    import importlib
    import sys

    import wmj.models
    from wmj.models import registry

    trials.roster()  # every real model registers before the snapshot
    snapshot = dict(registry._REGISTRY)
    (tmp_path / "zz_cli_stub.py").write_text(
        "from wmj.models.registry import register\nregister('zz-cli-stub', lambda ctx, seeds, training: None)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(wmj.models, "__path__", [*wmj.models.__path__, str(tmp_path)])
    try:
        importlib.invalidate_caches()
        capsys.readouterr()
        assert cli.main(["list-models"]) == 0
        printed = capsys.readouterr().out.split()
        assert "zz-cli-stub" in printed and "persistence" in printed and printed == sorted(printed)
    finally:
        monkeypatch.undo()
        registry._REGISTRY.clear()
        registry._REGISTRY.update(snapshot)
        sys.modules.pop("wmj.models.zz_cli_stub", None)
