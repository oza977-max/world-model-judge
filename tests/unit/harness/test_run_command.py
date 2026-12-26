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
import platform
import shutil
import subprocess
import sys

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

SEED = 424242  # not the project's usual seed, so a run that ignored the recipe's line would be caught
REAL_SEED = 20260825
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


def _frozen_repo(tmp_path, *, recipe=RECIPE, prediction=PREDICTION, freeze_at=1_100_000):
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_prereg(repo, recipe=recipe, prediction=prediction,
                   thresholds=json.dumps(small_thresholds(), sort_keys=True), at=1_000_000)
    sha = _freeze(repo, at=freeze_at)
    _switch_on_hooks(repo)  # after the commits: the hooks would refuse them, with no term configured
    return repo, sha


def _switch_on_hooks(repo):
    """The one-time setup the startup gates check (NF-4): the hooks present and `core.hooksPath` set."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    shutil.copytree(root / ".githooks", repo / ".githooks")
    subprocess.run(["git", "-C", str(repo), "config", "core.hooksPath", ".githooks"], check=True)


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
    from wmj.harness import confidentiality

    patch.delenv(confidentiality.TERMS_ENV, raising=False)  # the scan's terms: none, whatever this machine has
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
    assert manifest["platform"] == f"{sys.platform}-{platform.machine()}"  # judge §5's coarse composite
    assert manifest["runtime_fingerprint"]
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


# ---- review of P6-C01b, pass 1 ----------------------------------------------------------------------------------


def test_every_preregistered_value_comes_from_the_certified_bytes_not_a_second_read(tmp_path, monkeypatch):
    """Certification hands back bytes that differ from the files on disk; the run must use the certified ones."""
    from types import MappingProxyType

    from wmj.harness.prereg import Certified

    repo, sha = _frozen_repo(tmp_path)
    altered_recipe = (RECIPE.replace(f"run_seed: {SEED}", "run_seed: 777")
                      .replace("matching_margin: 0.05", "matching_margin: 0.07")
                      .replace("training_trajectories: 40", "training_trajectories: 41"))
    altered_thresholds = {**small_thresholds(), "agreement_threshold": {"lv": 2.5, "pendulum": 2.5}}
    files = {"recipe.md": altered_recipe.encode(), "prediction.md": PREDICTION.encode(),
             "thresholds.json": json.dumps(altered_thresholds).encode(), "FREEZE": b"Frozen.\n"}
    monkeypatch.setattr(run, "certify_prereg", lambda *a, **k: Certified(sha, MappingProxyType(files)))
    seen = {}

    def capture_run(config, meta, *, admit):
        seen.update(config=config, meta=meta)
        return trials.RunResult([], frozenset())

    monkeypatch.setattr(trials, "run_trials", capture_run)
    monkeypatch.setattr(run, "write_run", lambda envelopes, names, out_dir, margin, fingerprint: seen.update(margin=margin))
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
    fresh, published = two_copies
    verdicts = published / "verdicts"
    if make == "subfolder":
        (verdicts / "sub").mkdir()
        (verdicts / "sub" / "x.json").write_text("{}")
    elif make == "dangling-link":
        (verdicts / "dang.json").symlink_to(verdicts / "nowhere.json")
    else:
        (verdicts / "d.json").mkdir()
    report = run.compare_runs(fresh, published)
    assert not report.identical and any("is not a plain file" in line for line in report.lines)


def test_a_hand_edited_manifest_with_the_same_content_is_a_difference(two_copies):
    fresh, published = two_copies
    data = json.loads((published / "run-manifest.json").read_text(encoding="utf-8"))
    (published / "run-manifest.json").write_text(json.dumps(data, indent=4))
    report = run.compare_runs(fresh, published)
    assert not report.identical and any("not in the form the writer writes" in line for line in report.lines)


def test_a_manifest_with_a_repeated_key_is_refused(two_copies):
    fresh, published = two_copies
    raw = (published / "run-manifest.json").read_text(encoding="utf-8")
    (published / "run-manifest.json").write_text('{"seed": 1, ' + raw.lstrip()[1:])
    with pytest.raises(run.RunCommandError, match="twice"):
        run.compare_runs(fresh, published)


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
    """A frozen repository holding a copy of the one real run as its published folder."""
    repo, _sha = _frozen_repo(tmp_path)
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
    monkeypatch.setattr(run, "judged_run", lambda repo, out_dir, now=None, gated=False: shutil.copytree(one_run["repo"] / "out", out_dir))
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

    def failing(repo, out_dir, now=None, gated=False):
        raise run.RunCommandError("stopped part-way")

    monkeypatch.setattr(run, "judged_run", failing)
    assert cli.main(["verify"]) == 1
    assert len(quick_verify) == 2 and not any(Path(p).exists() for p in quick_verify)


def test_a_fault_inside_the_run_is_reported_as_failed_not_refused(tmp_path, monkeypatch, capsys):
    repo, _sha = _frozen_repo(tmp_path)

    def broken(config, meta, *, admit):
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
    fresh, published = two_copies
    gone = min((published / "verdicts").iterdir())
    gone.unlink()
    report = run.compare_runs(fresh, published)
    assert not report.identical
    assert report.lines == (f"differ: verdicts/{gone.name} was produced but is not published",)


def test_a_published_verdict_this_run_did_not_produce_alone_is_a_difference(two_copies):
    fresh, published = two_copies
    (published / "verdicts" / "zz-extra.json").write_bytes(b"{}")
    report = run.compare_runs(fresh, published)
    assert not report.identical
    assert report.lines == ("differ: verdicts/zz-extra.json is published but this run did not produce it",)


def test_a_certified_thresholds_file_nested_too_deep_is_refused_in_words(tmp_path, monkeypatch, stand_in, capsys):
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_prereg(repo, recipe=RECIPE, prediction=PREDICTION, thresholds="[" * 3000 + "]" * 3000, at=1_000_000)
    _freeze(repo, at=1_100_000)
    _switch_on_hooks(repo)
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


def test_a_disk_fault_during_the_run_is_reported_in_words_not_a_traceback(tmp_path, monkeypatch, capsys):
    repo, _sha = _frozen_repo(tmp_path)

    def disk_full(config, meta, *, admit):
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
    fresh, published = two_copies
    verdicts = published / "verdicts"
    target = min(verdicts.iterdir())
    real_copy = published / "elsewhere.json"
    real_copy.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(real_copy)  # same bytes, but a link: not the plain file the writer writes
    report = run.compare_runs(fresh, published)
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
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_prereg(repo, recipe=RECIPE, prediction=PREDICTION, thresholds="[1, 2]", at=1_000_000)
    _freeze(repo, at=1_100_000)
    _switch_on_hooks(repo)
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
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_prereg(repo, recipe=RECIPE, prediction=PREDICTION, thresholds=json.dumps(thresholds), at=1_000_000)
    _freeze(repo, at=1_100_000)
    _switch_on_hooks(repo)
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("wmj run: refused — prereg/thresholds.json cannot be used") and stand_in == []
