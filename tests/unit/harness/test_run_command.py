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
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.harness import _standin
from tests.unit.harness._standin import small_thresholds, standin_roster
from tests.unit.harness.test_prereg import (
    KICK_KEYS,
    _commit_prereg,
    _freeze,
    _init_repo,
)
from wmj.harness import cli, freeze_integrity, run, trials
from wmj.harness.serialize import canonical_serialize

SEED = 424242  # not the project's usual seed, so a run that ignored the recipe's line would be caught
REAL_SEED = 20260825
ROOT = Path(__file__).resolve().parents[3]
TERM = "zorbaquix"  # an invented private term (NF-4 tests never use a real one)
REFERENCE_FIELDS = ("platform", "cpu_features", "python", "numpy", "blas")


def real_definitions_section() -> str:
    """The real recipe's "Measurement definitions" section, word for word (P6-C02d)."""
    text = (ROOT / "prereg" / "recipe.md").read_text(encoding="utf-8")
    start = text.index("\n## Measurement definitions\n") + 1
    return text[start:text.index("\n## ", start) + 1]


def this_machine() -> str:
    """This machine's five reference fields, written as the recipe writes `reference_environment`."""
    from wmj.harness.fingerprint import runtime_fingerprint

    fingerprint = runtime_fingerprint()
    return json.dumps({field: fingerprint[field] for field in REFERENCE_FIELDS}, sort_keys=True)


def definitions(**values) -> str:
    """The real section with some values replaced (each key must be in it exactly once)."""
    section = real_definitions_section()
    for key, value in values.items():
        section, count = re.subn(rf"^{re.escape(key)}:.*$", f"{key}: {value}", section, flags=re.MULTILINE)
        assert count == 1, key
    return section


# the run sizes the command tests use (SMALL, below), written into the recipe as the code will use them
SMALL_DEFINITIONS = {
    "trials_per_region": _standin.N_SMALL, "rollout_horizon": _standin.H_SMALL, "training_horizon": 60,
    "divergence_starts": 4, "climatology_starts": 4, "climatology_steps_per_start": 400, "climatology_bins": 4,
    "climatology_min_samples_per_bin": 20, "action_response_probe_states": 4, "unrigged_models": "standin, standin-two",
}
TRAINING_LINES = "".join(  # the real recipe's training constants, which the run compares with the code
    re.search(rf"^{key}: .*\n", (ROOT / "prereg" / "recipe.md").read_text(encoding="utf-8"), re.MULTILINE).group(0)
    for key in ("epochs", "batch_size", "beta_nll", "lr_initial", "lr_final", "ensemble_members",
                "sufficiency_tolerance", "sufficiency_seeds")
)
MODELS_LINE = "models: standin, standin-two\n"  # the two unrigged stand-ins MU-5 compares (P6-C02d)
RECIPE_HEAD = (
    "# a small recipe for the command tests\n"
    "training_trajectories: 40\nsubsample_pairs: 400\nkick_pairs: 1\nheldout_pairs: 50\ngradcheck_pairs: 4\n"
    "heldout_kick_pairs: 1\nmatching_margin: 0.05\n"
    f"run_seed: {SEED}\n" + KICK_KEYS + MODELS_LINE + TRAINING_LINES + "\n"
)


def recipe_with(**values) -> str:
    """The command tests' recipe, its measurement definitions changed as given."""
    return RECIPE_HEAD + definitions(**{**SMALL_DEFINITIONS, "reference_environment": this_machine(), **values})


RECIPE = recipe_with()
PREDICTION = "We predict the standin and standin-two models are judged.\n"
SMALL = {"n_trials": _standin.N_SMALL, "horizon": _standin.H_SMALL, "training_horizon": 60, "divergence_starts": 4,
         "climatology_starts": 4, "climatology_steps": 400, "climatology_bins": 4, "climatology_min_samples": 20,
         "probe_states": 4}
# the files a frozen test repository holds besides prereg/: code under the lock, and the real .gitignore
CODE_FILES = {
    "src/wmj/placeholder.py": '"""A stand-in source file under the code lock."""\n',
    "pyproject.toml": "[project]\nname = \"stand-in\"\n",
    "requirements.lock": "numpy==0.0.0\n",
}


def _frozen_repo(tmp_path, *, recipe=RECIPE, prediction=PREDICTION, freeze_at=1_100_000, thresholds=None,
                 files=None, witness=True):
    repo = tmp_path / "repo"
    _init_repo(repo)
    for name, text in {**CODE_FILES, ".gitignore": (ROOT / ".gitignore").read_text(encoding="utf-8"),
                       **(files or {})}.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")
    _commit_prereg(repo, recipe=recipe, prediction=prediction,
                   thresholds=json.dumps(small_thresholds(), sort_keys=True) if thresholds is None else thresholds,
                   at=1_000_000)
    sha = _freeze(repo, at=freeze_at)
    if witness:
        push_to_origin(repo)
    _switch_on_hooks(repo)  # after the commits: the hooks would refuse them, with no term configured
    return repo, sha


def push_to_origin(repo, ref="HEAD"):
    """Publish `ref` to a throwaway bare `origin` beside the repository (the freeze witnessed, TC-MU6-12)."""
    origin = repo.parent / "origin.git"
    if not origin.exists():
        subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
        subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", str(origin)], check=True)
    # --no-verify: once the hooks are switched on, the pre-push hook would refuse with no term configured (it has
    # its own tests, test_pre_push_hook.py); this helper only publishes the freeze
    subprocess.run(["git", "-C", str(repo), "push", "-q", "--no-verify", "origin", f"{ref}:refs/heads/main"],
                   check=True, capture_output=True)


def _switch_on_hooks(repo):
    """The one-time setup the startup gates check (NF-4): the hooks present and `core.hooksPath` set."""
    shutil.copytree(ROOT / ".githooks", repo / ".githooks")
    subprocess.run(["git", "-C", str(repo), "config", "core.hooksPath", ".githooks"], check=True)


COMMAND_ROSTER = ("fx-brittle", "linear", "persistence", "standin", "standin-two")  # small: drawing every chart is the slow part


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
    from wmj.harness import confidentiality

    patch.setenv(confidentiality.TERMS_ENV, TERM)  # one invented term, whatever this machine has (TC-NF4-05)
    roster = _stand_in_roster(built)
    patch.setattr(trials, "roster", lambda: dict(roster))
    # the judged run finds its models through `roster_of` (the tracked model modules, review of P6-C02d, pass 4);
    # here it hands back whatever `trials.roster` is at that moment, so a test that replaces `roster` still steers it
    patch.setattr(trials, "roster_of", lambda _modules: trials.roster())
    real_config = run.RunConfig
    patch.setattr(run, "RunConfig", lambda **kw: real_config(**{**kw, **SMALL}))
    # These runs happen inside this test process, whose `wmj` is this checkout's, not the throwaway repository's
    # (which holds only a placeholder file under src/), so the loaded-code check would rightly refuse every one.
    # It is replaced here, for the test only; the check itself is tested on real copies of the code, in subprocesses
    # that import the copy's own src (test_loaded_code.py).
    patch.setattr(freeze_integrity, "check_loaded_code", lambda _repo: None)


@pytest.fixture
def stand_in(monkeypatch):
    built = []
    _patch_stand_in(monkeypatch, built)
    return built


CHANGED_AFTER_FREEZE = "src/wmj/placeholder.py"


def _fix_after_the_freeze(repo):
    """An ordinary commit after the freeze, changing one file under the code lock (TC-MU6-10 (d)). Its date and
    author are fixed, so the same commit made in another test repository has the same id."""
    (repo / CHANGED_AFTER_FREEZE).write_text('"""Changed after the freeze: a logged crash fix."""\n')
    subprocess.run(["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", "commit", "-q", "-am",
                    "a fix after the freeze"], check=True, env={**os.environ, "GIT_COMMITTER_DATE": "@1200000 +0000",
                                                                "GIT_AUTHOR_DATE": "@1200000 +0000"})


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
        _fix_after_the_freeze(repo)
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
    assert manifest["platform"] == f"{sys.platform}-{platform.machine()}"  # judge §5's coarse composite
    assert manifest["runtime_fingerprint"]
    verdicts = sorted(p.name for p in (repo / "out" / "verdicts").iterdir())
    assert verdicts == sorted(f"{w}-{n}.json" for w in trials.WORLDS for n in COMMAND_ROSTER)
    page = (repo / "out" / "results.html").read_text(encoding="utf-8")
    assert "FIXTURE: fx-brittle" in page


def test_tc_mu6_10_d_a_commit_after_the_freeze_runs_and_the_manifest_and_page_name_the_changed_file(one_run):
    """TC-MU6-10 (d): a clean tree whose one src/ file changed in an ordinary commit after the freeze runs; the
    manifest records the commit that ran and the changed path, and the results page lists the same path."""
    repo = one_run["repo"]
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    manifest = json.loads((repo / "out" / "run-manifest.json").read_text(encoding="utf-8"))
    assert manifest["code_commit"] == head != one_run["sha"]
    assert manifest["changed_since_freeze"] == [CHANGED_AFTER_FREEZE]
    page = (repo / "out" / "results.html").read_text(encoding="utf-8")
    block = page[page.index("<!-- wmj:code-record:begin -->"):page.index("<!-- wmj:code-record:end -->")]
    assert head in block and f"<li><code>{CHANGED_AFTER_FREEZE}</code></li>" in block
    assert page.count("<!-- wmj:code-record:begin -->") == 1 and page.count("<!-- wmj:code-record:end -->") == 1


def test_tc_nf1_11_the_manifest_records_the_environment_and_the_overrides_it_refused(one_run):
    """TC-NF1-11: the manifest keeps the runtime fingerprint (already wired, P6-C01b) and names the override
    variables the run checked were absent (cross-cutting ADR-002 rule 1), the same on every machine."""
    from wmj.harness.fingerprint import runtime_fingerprint

    manifest = json.loads((one_run["repo"] / "out" / "run-manifest.json").read_text(encoding="utf-8"))
    assert manifest["runtime_fingerprint"] == runtime_fingerprint()
    assert manifest["environment_overrides_refused"] == ["NPY_*", "OPENBLAS_* (except OPENBLAS_NUM_THREADS=1)"]


def test_tc_mu5_01_the_manifest_records_every_cell_of_the_two_unrigged_models_really_judged(one_run):
    """TC-MU5-01, the manifest half, on skills the stand-in run really judged: one cell per (world, task, region,
    baseline) of the pair's skill blocks, each with both skills, their difference and `matched`; the page prints
    the same cells inside its own marked block. Whatever the cells say, the run wrote `out/` (exit 0)."""
    repo = one_run["repo"]
    manifest = json.loads((repo / "out" / "run-manifest.json").read_text(encoding="utf-8"))
    cells = manifest["accuracy_match"]
    verdicts = {(p.stem.split("-", 1)[0], json.loads(p.read_text())["model_name"]): json.loads(p.read_text())
                for p in (repo / "out" / "verdicts").iterdir()}
    expected_keys = [(world, entry["task"], entry["region"], baseline) for world in sorted(trials.WORLDS)
                     for entry in sorted(verdicts[(world, "standin")]["verdict"]["skill"]["per_task_region"],
                                         key=lambda e: (e["task"], e["region"]))
                     for baseline in ("persistence", "linear")]
    assert [(c["world"], c["task"], c["region"], c["baseline"]) for c in cells] == expected_keys
    for cell in cells:
        assert (cell["model_a"], cell["model_b"]) == ("standin", "standin-two")
        for model, skill in ((cell["model_a"], cell["skill_a"]), (cell["model_b"], cell["skill_b"])):
            entry = next(e for e in verdicts[(cell["world"], model)]["verdict"]["skill"]["per_task_region"]
                         if (e["task"], e["region"]) == (cell["task"], cell["region"]))
            assert skill == entry[f"vs_{cell['baseline']}"]
        assert cell["difference"] == cell["skill_a"] - cell["skill_b"] and type(cell["matched"]) is bool
    assert one_run["run"][0] == 0
    page = (repo / "out" / "results.html").read_text(encoding="utf-8")
    assert page.count("<!-- wmj:accuracy-match:begin -->") == 1 == page.count("<!-- wmj:accuracy-match:end -->")


def test_wmj_verify_finds_a_fresh_run_identical_to_the_published_copy_and_writes_nothing(one_run):
    code, printed = one_run["verify"]
    assert code == 0
    assert "wmj verify: identical: all 10 verdict files, the run manifest, results.html" in printed
    assert "differ:" not in printed and "described differently" not in printed
    assert one_run["after"] == one_run["before"]  # verify never writes into published/ or out/


def _publish(repo):
    """Publish as P6-C03 will (reporting ADR-R5): verdicts, the manifest, the page, the charts and the captions."""
    (repo / "published").mkdir()
    for folder in ("verdicts", "charts", "captions"):
        shutil.copytree(repo / "out" / folder, repo / "published" / folder)
    for name in ("run-manifest.json", "results.html"):
        shutil.copy(repo / "out" / name, repo / "published" / name)


# ---- refusals before any work --------------------------------------------------------------------------------


def test_tc_mu6_08_without_a_freeze_wmj_run_refuses_before_any_model_is_built(tmp_path, monkeypatch, stand_in, capsys):
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_prereg(repo, recipe=RECIPE, prediction=PREDICTION,
                   thresholds=json.dumps(small_thresholds(), sort_keys=True), at=1_000_000)  # never frozen
    _switch_on_hooks(repo)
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
    repo, _sha = _frozen_repo(tmp_path, recipe=RECIPE.replace("\n" + MODELS_LINE, "\n"))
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
    assert parse_run_seed((root / "prereg" / "recipe.md").read_text(encoding="utf-8")) == REAL_SEED


def test_the_loop_refuses_the_real_roster_without_a_preregistration_check(monkeypatch):
    def never(*_args):
        raise AssertionError("the real roster was reached without a pre-registration check")

    monkeypatch.setattr(trials, "roster", never)  # if the guard ever regressed, fail here instead of training
    with pytest.raises(trials.TrialsError, match="admit"):
        trials.run_trials(_standin.small_config(), dict(_standin.META))


def test_the_recipe_counts_read_from_text_equal_those_read_from_the_file(tmp_path):
    from wmj.harness.training import parse_training_recipe, read_training_recipe

    (tmp_path / "recipe.md").write_text(RECIPE)
    assert parse_training_recipe(RECIPE) == read_training_recipe(tmp_path / "recipe.md")


# ---- verify's comparison, on copies of the one real run ---------------------------------------------------------


def _differences(report):
    """The lines that make a report not identical (the rest say what was set aside, checked or not compared)."""
    return tuple(line for line in report.lines if line.startswith("differ:"))


@pytest.fixture
def two_copies(one_run, tmp_path):
    fresh, published = tmp_path / "fresh", tmp_path / "published"
    shutil.copytree(one_run["repo"] / "out", fresh)
    shutil.copytree(one_run["repo"] / "published", published)
    return fresh, published, one_run["repo"]  # verify's code check reads the repository the run was made in


def test_identical_copies_compare_identical(two_copies):
    report = run.compare_runs(*two_copies)
    assert report.identical and report.lines[0].startswith("identical: all 10 verdict files")


def test_a_verdict_that_differs_by_one_byte_is_named(two_copies):
    fresh, published, repo = two_copies
    victim = min((published / "verdicts").iterdir())
    victim.write_bytes(victim.read_bytes().replace(b'"world"', b'"World"', 1))
    report = run.compare_runs(fresh, published, repo)
    assert not report.identical and _differences(report) == (f"differ: verdicts/{victim.name} is not byte-identical to the published copy",)


def test_a_missing_and_an_extra_verdict_are_both_named(two_copies):
    fresh, published, repo = two_copies
    first = min((published / "verdicts").iterdir())
    first.rename(published / "verdicts" / "zz-extra.json")
    report = run.compare_runs(fresh, published, repo)
    assert not report.identical
    assert f"differ: verdicts/{first.name} was produced but is not published" in report.lines
    assert "differ: verdicts/zz-extra.json is published but this run did not produce it" in report.lines


def test_another_machine_alone_leaves_the_run_identical_and_says_so(two_copies):
    fresh, published, repo = two_copies
    data = json.loads((published / "run-manifest.json").read_text(encoding="utf-8"))
    data["runtime_fingerprint"] = {"machine": "some other computer"}
    (published / "run-manifest.json").write_bytes(canonical_serialize(data))
    report = run.compare_runs(fresh, published, repo)
    assert report.identical and any(line.startswith("note: this machine is described differently") for line in report.lines)


@pytest.mark.parametrize("field", ["seed", "prereg_commit", "platform", "package_versions"])
def test_a_manifest_that_differs_in_anything_else_is_a_mismatch(two_copies, field):
    fresh, published, repo = two_copies
    data = json.loads((published / "run-manifest.json").read_text(encoding="utf-8"))
    data[field] = {"changed": True}
    (published / "run-manifest.json").write_bytes(canonical_serialize(data))
    report = run.compare_runs(fresh, published, repo)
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


# ---- review of P6-C01b, pass 1 ----------------------------------------------------------------------------------


def test_every_preregistered_value_comes_from_the_certified_bytes_not_a_second_read(tmp_path, monkeypatch):
    """Certification hands back bytes that differ from the files on disk; the run must use the certified ones."""
    from types import MappingProxyType

    from wmj.harness.prereg import Certified

    _patch_stand_in(monkeypatch, [])  # the small sizes the recipe's measurement definitions pin
    repo, sha = _frozen_repo(tmp_path)
    altered_recipe = (RECIPE.replace(f"run_seed: {SEED}", "run_seed: 777")
                      .replace("matching_margin: 0.05", "matching_margin: 0.07")
                      .replace("training_trajectories: 40", "training_trajectories: 41"))
    altered_thresholds = {**small_thresholds(), "agreement_threshold": {"lv": 2.5, "pendulum": 2.5}}
    files = {"recipe.md": altered_recipe.encode(), "prediction.md": PREDICTION.encode(),
             "thresholds.json": json.dumps(altered_thresholds).encode(), "FREEZE": b"Frozen.\n"}
    monkeypatch.setattr(run, "certify_prereg", lambda *a, **k: Certified(sha, MappingProxyType(files)))
    seen = {}

    def capture_run(config, meta, **_hooks):
        seen.update(config=config, meta=meta)
        return trials.RunResult([], frozenset())

    monkeypatch.setattr(trials, "run_trials", capture_run)
    monkeypatch.setattr(run, "write_run", lambda envelopes, names, out_dir, margin, fingerprint, provenance, accuracy_match: seen.update(margin=margin))
    run.judged_run(repo, repo / "out")
    assert seen["config"].run_seed == 777 and seen["meta"]["seed"] == 777
    assert seen["config"].recipe.training_trajectories == 41
    assert seen["config"].thresholds == altered_thresholds
    assert seen["margin"] == 0.07
    assert seen["meta"]["prereg_commit"] == sha


def test_a_freeze_dated_after_the_run_is_refused_before_any_model_is_built(tmp_path, monkeypatch, stand_in, capsys):
    import time

    repo, _sha = _frozen_repo(tmp_path, freeze_at=int(time.time()) + 10**7)  # the lock must come first (MU-6)
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    assert "refused" in capsys.readouterr().err and stand_in == []


def test_an_out_folder_already_in_use_is_refused_before_any_model_is_built(tmp_path, monkeypatch, stand_in, capsys):
    repo, _sha = _frozen_repo(tmp_path)
    (repo / "out").mkdir()
    (repo / "out" / "old.txt").write_text("an older run")
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    assert "already holds files" in capsys.readouterr().err and stand_in == []


def test_a_leftover_staging_folder_is_refused_before_any_model_is_built(tmp_path, monkeypatch, stand_in, capsys):
    repo, _sha = _frozen_repo(tmp_path)
    (repo / "out.partial").mkdir()
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    assert "out.partial" in capsys.readouterr().err and stand_in == []


@pytest.mark.parametrize("make", ["subfolder", "dangling-link", "folder-named-json"])
def test_anything_in_the_published_verdicts_that_is_not_a_plain_file_is_a_difference(two_copies, make):
    fresh, published, repo = two_copies
    verdicts = published / "verdicts"
    if make == "subfolder":
        (verdicts / "sub").mkdir()
        (verdicts / "sub" / "x.json").write_text("{}")
    elif make == "dangling-link":
        (verdicts / "dang.json").symlink_to(verdicts / "nowhere.json")
    else:
        (verdicts / "d.json").mkdir()
    report = run.compare_runs(fresh, published, repo)
    assert not report.identical and any("is not a plain file" in line for line in report.lines)


def test_a_hand_edited_manifest_with_the_same_content_is_a_difference(two_copies):
    fresh, published, repo = two_copies
    data = json.loads((published / "run-manifest.json").read_text(encoding="utf-8"))
    (published / "run-manifest.json").write_text(json.dumps(data, indent=4))
    report = run.compare_runs(fresh, published, repo)
    assert not report.identical and any("not in the form the writer writes" in line for line in report.lines)


def test_a_manifest_with_a_repeated_key_is_refused(two_copies):
    fresh, published, repo = two_copies
    raw = (published / "run-manifest.json").read_text(encoding="utf-8")
    (published / "run-manifest.json").write_text('{"seed": 1, ' + raw.lstrip()[1:])
    with pytest.raises(run.RunCommandError, match="twice"):
        run.compare_runs(fresh, published, repo)


@pytest.mark.parametrize(
    "content",
    [b"{not json", b"\xff\xfe", b"[1, 2]", b'{"seed": NaN}', b'{"seed": Infinity}', b'{"seed": 1e999}',
     b"[" * 100_000 + b"]" * 100_000, b'{"a": ' + b"[" * 500 + b"]" * 500 + b"}"],
    ids=["bad-json", "bad-utf8", "not-an-object", "nan", "infinity", "overflow", "deep-nesting", "nesting-500"],
)
def test_a_broken_published_manifest_is_refused_in_words_before_any_model_is_built(published_copy, monkeypatch, stand_in, capsys, content):
    (published_copy / "published" / "run-manifest.json").write_bytes(content)
    monkeypatch.chdir(published_copy)
    assert cli.main(["verify"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("wmj verify: refused") and "run manifest" in err and stand_in == []


@pytest.fixture
def published_copy(one_run, tmp_path):
    """A frozen repository holding a copy of the one real run as its published folder, with the same commit after
    the freeze, so the published `code_commit` is in it (verify checks the code against it)."""
    repo, _sha = _frozen_repo(tmp_path)
    _fix_after_the_freeze(repo)
    assert run.freeze_integrity.code_commit(repo) == json.loads(
        (one_run["repo"] / "published" / "run-manifest.json").read_text(encoding="utf-8"))["code_commit"]
    shutil.copytree(one_run["repo"] / "published", repo / "published")
    return repo


@pytest.fixture
def quick_verify(one_run, monkeypatch):
    """`verify` with its fresh run replaced by a copy of the one real run: the comparison and the CLI are real."""
    made = []
    real_mkdtemp = run.tempfile.mkdtemp

    def recording_mkdtemp(*args, **kwargs):
        made.append(real_mkdtemp(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(run.tempfile, "mkdtemp", recording_mkdtemp)
    monkeypatch.setattr(run, "judged_run", lambda repo, out_dir, **_kwargs: shutil.copytree(one_run["repo"] / "out", out_dir))
    return made


def test_wmj_verify_exits_1_and_prints_every_difference_when_the_published_run_differs(published_copy, quick_verify, monkeypatch, capsys):
    from pathlib import Path

    victim = min((published_copy / "published" / "verdicts").iterdir())
    victim.write_bytes(victim.read_bytes().replace(b'"world"', b'"World"', 1))
    monkeypatch.chdir(published_copy)
    assert cli.main(["verify"]) == 1
    out = capsys.readouterr().out
    assert f"wmj verify: differ: verdicts/{victim.name}" in out and "wmj verify: identical" not in out
    assert quick_verify and not any(Path(p).exists() for p in quick_verify)  # its temporary folder is gone


def test_wmj_verify_cleans_up_after_a_match_and_after_a_failed_run(published_copy, quick_verify, monkeypatch, capsys):
    from pathlib import Path

    monkeypatch.chdir(published_copy)
    assert cli.main(["verify"]) == 0
    assert "identical" in capsys.readouterr().out

    def failing(repo, out_dir, **_kwargs):
        raise run.RunCommandError("stopped part-way")

    monkeypatch.setattr(run, "judged_run", failing)
    assert cli.main(["verify"]) == 1
    assert len(quick_verify) == 2 and not any(Path(p).exists() for p in quick_verify)


def test_a_fault_inside_the_run_is_reported_as_failed_not_refused(tmp_path, monkeypatch, stand_in, capsys):
    repo, _sha = _frozen_repo(tmp_path)

    def broken(config, meta, **_hooks):
        raise trials.TrialsError("a fault inside the loop")

    monkeypatch.setattr(trials, "run_trials", broken)
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    assert capsys.readouterr().err.startswith("wmj run: failed — a fault inside the loop")


def test_the_certified_bytes_cannot_be_changed_after_the_check(tmp_path):
    from wmj.harness.prereg import certify_prereg

    repo, _sha = _frozen_repo(tmp_path)
    certified = certify_prereg(repo, [], run_timestamp=2_000_000_000)
    with pytest.raises(TypeError):
        certified.files["recipe.md"] = b"run_seed: 1\n"


def test_a_produced_verdict_missing_from_published_alone_is_a_difference(two_copies):
    fresh, published, repo = two_copies
    gone = min((published / "verdicts").iterdir())
    gone.unlink()
    report = run.compare_runs(fresh, published, repo)
    assert not report.identical
    assert _differences(report) == (f"differ: verdicts/{gone.name} was produced but is not published",)


def test_a_published_verdict_this_run_did_not_produce_alone_is_a_difference(two_copies):
    fresh, published, repo = two_copies
    (published / "verdicts" / "zz-extra.json").write_bytes(b"{}")
    report = run.compare_runs(fresh, published, repo)
    assert not report.identical
    assert _differences(report) == ("differ: verdicts/zz-extra.json is published but this run did not produce it",)


def test_a_certified_thresholds_file_nested_too_deep_is_refused_in_words(tmp_path, monkeypatch, stand_in, capsys):
    repo, _sha = _frozen_repo(tmp_path, thresholds="[" * 3000 + "]" * 3000)
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    assert "not valid JSON" in capsys.readouterr().err and stand_in == []


# ---- review of P6-C01b, pass 4 ----------------------------------------------------------------------------------


def test_git_never_converts_the_line_endings_of_the_published_run():
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    out = subprocess.run(["git", "-C", str(root), "check-attr", "text", "--", "published/verdicts/lv-direct.json",
                          "published/run-manifest.json"], capture_output=True, text=True, check=True).stdout
    assert out.count("text: unset") == 2, out  # a CRLF checkout would make an untouched file "differ"


def _no_staging_allowed(monkeypatch):
    from pathlib import Path

    real = Path.mkdir

    def mkdir(self, *args, **kwargs):
        if self.name.endswith(".partial"):
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)


def test_a_folder_the_run_cannot_write_into_is_refused_before_any_model_is_built(tmp_path, monkeypatch, stand_in, capsys):
    repo, _sha = _frozen_repo(tmp_path)
    monkeypatch.chdir(repo)
    _no_staging_allowed(monkeypatch)
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("wmj run: refused — cannot write beside") and stand_in == []


def test_a_disk_fault_during_the_run_is_reported_in_words_not_a_traceback(tmp_path, monkeypatch, stand_in, capsys):
    repo, _sha = _frozen_repo(tmp_path)

    def disk_full(config, meta, **_hooks):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(trials, "run_trials", disk_full)
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    assert capsys.readouterr().err.startswith("wmj run: failed — [Errno 28] No space left on device")


def test_an_unreadable_published_verdict_is_refused_before_any_model_is_built(published_copy, monkeypatch, stand_in, capsys):
    from pathlib import Path

    victim = min((published_copy / "published" / "verdicts").iterdir())
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: (_ for _ in ()).throw(PermissionError(13, "Permission denied"))
                        if self.name == victim.name else real(self))
    monkeypatch.chdir(published_copy)
    assert cli.main(["verify"]) == 1
    assert "cannot read" in capsys.readouterr().err and stand_in == []


def test_a_link_to_a_real_file_in_the_published_verdicts_is_a_difference(two_copies):
    fresh, published, repo = two_copies
    verdicts = published / "verdicts"
    target = min(verdicts.iterdir())
    real_copy = published / "elsewhere.json"
    real_copy.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(real_copy)  # same bytes, but a link: not the plain file the writer writes
    report = run.compare_runs(fresh, published, repo)
    assert not report.identical and f"differ: published/verdicts/{target.name} is not a plain file" in report.lines


@pytest.mark.parametrize(
    "text, message",
    [("run_seed: 5\n", None), ("run_seed: 0\n", None), ("run_seed: 5  # a note\n", None),
     ("run_seed: 5\nrun_seed: 5\n", "more than once"), ("no seed here\n", "no 'run_seed:'"),
     ("run_seed: -1\n", "not a plain"), ("run_seed: 05\n", "not a plain"), ("  run_seed: 5\n", "no 'run_seed:'")],
)
def test_parse_run_seed(text, message):
    from wmj.harness.prereg import PreregError, parse_run_seed

    if message is None:
        assert parse_run_seed(text) == int(text.split(":")[1].split("#")[0])
    else:
        with pytest.raises(PreregError, match=message):
            parse_run_seed(text)


def test_a_certified_thresholds_file_that_is_not_one_object_is_refused(tmp_path, monkeypatch, stand_in, capsys):
    repo, _sha = _frozen_repo(tmp_path, thresholds="[1, 2]")
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    assert "must hold one JSON object" in capsys.readouterr().err and stand_in == []


def test_an_admit_that_is_not_a_function_is_refused_before_anything_is_built(monkeypatch):
    monkeypatch.setattr(trials, "roster", lambda: (_ for _ in ()).throw(AssertionError("roster reached")))
    with pytest.raises(trials.TrialsError, match="admit must"):
        trials.run_trials(_standin.small_config(), dict(_standin.META), admit=True)


def test_a_thresholds_file_missing_a_world_is_refused_not_failed(tmp_path, monkeypatch, stand_in, capsys):
    thresholds = small_thresholds()
    del thresholds["agreement_threshold"]["pendulum"]
    repo, _sha = _frozen_repo(tmp_path, thresholds=json.dumps(thresholds))
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("wmj run: refused — prereg/thresholds.json cannot be used") and stand_in == []
