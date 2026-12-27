"""The run-time checks `wmj run` makes before any model is built (P6-C02d stage A; cross-cutting ADR-003 "Freeze
integrity", ADR-002 rule 1, the NF-4 section).

In plain words: each test builds a small, frozen git repository in a temporary folder (the helpers of
`test_run_command.py`), changes one thing, and runs the real `wmj run` (or `judged_run`) from inside it. It checks
that the run refuses, naming the variable, field, path or key at fault, and that nothing was built. "It proceeds"
is shown by the run reaching its first model build (or, past the roster check, its first rollout), where a stand-in
stops it on purpose: everything before that point has been checked, and nothing slow runs. The checks:
- no maths-library override in the environment (TC-NF1-11);
- the machine is the recipe's reference environment (TC-NF1-11);
- at least one private confidentiality term is loaded (TC-NF4-05); the term used, "zorbaquix", is invented;
- no uncommitted or untracked code under `src/`, `pyproject.toml`, `requirements.lock` (TC-MU6-10);
- the freeze commit is on `origin` (TC-MU6-12);
- every measurement definition and training constant equals the code, and the roster's unrigged models are exactly
  the recipe's `unrigged_models` (TC-MU6-11);
- `prereg/thresholds.json` repeats no key.
- a git call that does not answer in time is a refusal in words, not a bare timeout.
The two real learned models are never built here: the roster is the stand-in one (backlog A42).
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import subprocess

import numpy as np
import pytest

from tests.unit.harness import _standin
from tests.unit.harness.test_prereg import _git
from tests.unit.harness.test_run_command import (
    COMMAND_ROSTER,
    MODELS_LINE,
    PREDICTION,
    RECIPE,
    ROOT,
    TERM,
    _frozen_repo,
    _patch_stand_in,
    push_to_origin,
    real_definitions_section,
    recipe_with,
    this_machine,
)
from wmj.harness import cli, confidentiality, run, trials


class Proceeded(Exception):
    """Raised on purpose where the run would build its first model (or roll out its first forecast)."""


@pytest.fixture
def built(monkeypatch):
    """The stand-in roster at small sizes (one invented private term loaded); the names of the models built."""
    names = []
    _patch_stand_in(monkeypatch, names)
    return names


@pytest.fixture
def stop_at_first_build(monkeypatch, built):
    """Every model's factory stops the run: reaching one means every check before the first build passed."""
    def stop(*_args):
        raise Proceeded("the first model build was reached")

    monkeypatch.setattr(trials, "roster", lambda: {name: stop for name in COMMAND_ROSTER})


@pytest.fixture
def stop_at_first_rollout(monkeypatch, built):
    """Models are built, but the first rollout stops the run: past the roster check, before any forecast."""
    def stop(*_args, **_kwargs):
        raise Proceeded("the first rollout was reached")

    monkeypatch.setattr(trials, "roll_out", stop)


def _refused(repo, monkeypatch, capsys, *, command="run"):
    """Run the real `wmj run` in `repo`; it must refuse. Returns what it printed on stderr."""
    monkeypatch.chdir(repo)
    assert cli.main([command]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"wmj {command}: refused"), err
    assert not (repo / "out").exists()
    return err


def _proceeds(repo):
    with pytest.raises(Proceeded):
        run.judged_run(repo, repo / "out")


def _head(repo):
    return _git(repo, "rev-parse", "HEAD").strip()


# ---- TC-NF1-11 (the `wmj run` half): no override of the maths library's choices --------------------------------


@pytest.mark.parametrize("variable, value", [("OPENBLAS_CORETYPE", "Haswell"), ("NPY_DISABLE_CPU_FEATURES", "AVX512F"),
                                             ("NPY_PROMOTION_STATE", "weak"), ("OPENBLAS_L2_SIZE", "262144")])
def test_tc_nf1_11_a_maths_library_override_is_refused_naming_the_variable(tmp_path, monkeypatch, capsys, built,
                                                                          variable, value):
    repo, _sha = _frozen_repo(tmp_path)
    monkeypatch.setenv(variable, value)
    err = _refused(repo, monkeypatch, capsys)
    assert variable in err and "override" in err and built == []


def test_tc_nf1_11_the_thread_count_the_entry_point_sets_is_not_an_override(tmp_path, monkeypatch, stop_at_first_build):
    repo, _sha = _frozen_repo(tmp_path)
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"  # set before NumPy loaded (tests/conftest.py)
    monkeypatch.delenv("OPENBLAS_CORETYPE", raising=False)
    _proceeds(repo)


def test_tc_nf1_11_a_thread_count_other_than_one_is_refused_as_an_override(monkeypatch):
    from wmj.harness import freeze_integrity

    with pytest.raises(freeze_integrity.FreezeIntegrityError, match="OPENBLAS_NUM_THREADS"):
        freeze_integrity.check_environment_overrides({"OPENBLAS_NUM_THREADS": "4"})
    freeze_integrity.check_environment_overrides({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PATH": "/x"})


def test_the_override_check_is_one_shared_function_that_names_every_variable_found():
    from wmj.harness import freeze_integrity

    with pytest.raises(freeze_integrity.FreezeIntegrityError) as caught:
        freeze_integrity.check_environment_overrides({"npy_lowercase": "1", "OPENBLAS_CORETYPE": "Zen", "NPY_X": "1"})
    assert all(name in str(caught.value) for name in ("npy_lowercase", "OPENBLAS_CORETYPE", "NPY_X"))


# ---- TC-NF1-11: the reference environment --------------------------------------------------------------------


def _machine_with(**fields):
    data = json.loads(this_machine())
    data.update(fields)
    return json.dumps(data, sort_keys=True)


def test_tc_nf1_11_a_reference_environment_that_differs_in_one_field_is_refused_naming_it(tmp_path, monkeypatch,
                                                                                        capsys, built):
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe_with(reference_environment=_machine_with(numpy="0.0.0")))
    err = _refused(repo, monkeypatch, capsys)
    assert "reference_environment" in err and "numpy" in err and built == []
    for other in ("platform", "cpu_features", "python", "blas"):
        assert f"'{other}'" not in err  # only the field that differs is named


def test_tc_nf1_11_every_differing_field_is_named(tmp_path, monkeypatch, capsys, built):
    recipe = recipe_with(reference_environment=_machine_with(python="2.7.0", cpu_features=["SSE"], blas="other 1"))
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe)
    err = _refused(repo, monkeypatch, capsys)
    assert all(f"'{field}'" in err for field in ("python", "cpu_features", "blas")) and "'numpy'" not in err


@pytest.mark.parametrize("value", ['{"platform": "x"}', "not json", '["a"]',
                                   _machine_with(extra="field"), _machine_with(numpy=1)],
                         ids=["one-field", "not-json", "a-list", "an-extra-field", "a-number"])
def test_a_reference_environment_that_is_not_the_five_fields_is_refused(tmp_path, monkeypatch, capsys, built, value):
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe_with(reference_environment=value))
    err = _refused(repo, monkeypatch, capsys)
    assert "reference_environment" in err and built == []


def test_tc_nf1_11_the_real_recipe_names_five_fields_of_the_runtime_fingerprint():
    from wmj.harness import freeze_integrity
    from wmj.harness.fingerprint import runtime_fingerprint

    recorded = freeze_integrity.parse_reference_environment((ROOT / "prereg" / "recipe.md").read_text(encoding="utf-8"))
    assert sorted(recorded) == sorted(freeze_integrity.REFERENCE_FIELDS)
    assert set(recorded) <= set(runtime_fingerprint())  # each is a field the fingerprint really records


# ---- TC-NF4-05: the judged run refuses with no private terms loaded --------------------------------------------


@pytest.mark.parametrize("setting", ["both-absent", "both-empty", "comments-only"])
def test_tc_nf4_05_wmj_run_refuses_with_no_private_term_loaded(tmp_path, monkeypatch, capsys, built, setting):
    repo, _sha = _frozen_repo(tmp_path)
    local = repo / confidentiality.LOCAL_TERMS
    if setting == "both-absent":
        monkeypatch.delenv(confidentiality.TERMS_ENV, raising=False)
    else:
        monkeypatch.setenv(confidentiality.TERMS_ENV, "" if setting == "both-empty" else "# a note only")
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text("" if setting == "both-empty" else "# no term here\n\n")
    err = _refused(repo, monkeypatch, capsys)
    assert "private confidentiality terms" in err and "loaded" in err and built == []


@pytest.mark.parametrize("source", ["environment", "local-file"])
def test_tc_nf4_05_one_invented_term_lets_the_run_past_the_check(tmp_path, monkeypatch, stop_at_first_build, source):
    repo, _sha = _frozen_repo(tmp_path)
    if source == "local-file":  # the private terms file is ignored by git, so the code lock does not count it
        monkeypatch.delenv(confidentiality.TERMS_ENV, raising=False)
        (repo / confidentiality.LOCAL_TERMS).parent.mkdir(parents=True, exist_ok=True)
        (repo / confidentiality.LOCAL_TERMS).write_text(f"{TERM}\n")
    _proceeds(repo)


def _published_stub(repo):
    """The smallest published set `wmj verify` accepts before its run: every part present, nothing in them."""
    for folder in ("verdicts", "charts", "captions"):
        (repo / "published" / folder).mkdir(parents=True)
    (repo / "published" / "run-manifest.json").write_text("{}")
    (repo / "published" / "results.html").write_text("")


def test_tc_nf4_05_wmj_verify_still_runs_with_no_private_term(tmp_path, monkeypatch, stop_at_first_build):
    repo, _sha = _frozen_repo(tmp_path)
    _published_stub(repo)
    monkeypatch.delenv(confidentiality.TERMS_ENV, raising=False)
    with pytest.raises(Proceeded):  # verify got as far as building a model: zero terms did not stop it
        run.verify(repo)


def test_wmj_verify_does_not_refuse_on_the_reference_environment(tmp_path, monkeypatch, stop_at_first_build):
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe_with(reference_environment=_machine_with(numpy="0.0.0")))
    _published_stub(repo)
    with pytest.raises(Proceeded):  # it reports the difference (stage C); it never refuses on it
        run.verify(repo)


def test_wmj_verify_refuses_the_same_overrides(tmp_path, monkeypatch, built):
    repo, _sha = _frozen_repo(tmp_path)
    _published_stub(repo)
    monkeypatch.setenv("OPENBLAS_CORETYPE", "Haswell")
    with pytest.raises(run.RunCommandError, match="OPENBLAS_CORETYPE"):
        run.verify(repo)
    assert built == []


# ---- TC-MU6-10: the code lock ----------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["src/wmj/placeholder.py", "pyproject.toml", "requirements.lock"])
def test_tc_mu6_10_a_c_an_uncommitted_edit_under_the_lock_is_refused_naming_the_path(tmp_path, monkeypatch, capsys,
                                                                                     built, path):
    repo, _sha = _frozen_repo(tmp_path)
    (repo / path).write_text((repo / path).read_text() + "# an edit\n")
    err = _refused(repo, monkeypatch, capsys)
    assert path in err and "code lock" in err and built == []


def test_tc_mu6_10_a_a_staged_but_uncommitted_edit_is_refused(tmp_path, monkeypatch, capsys, built):
    repo, _sha = _frozen_repo(tmp_path)
    (repo / "src" / "wmj" / "placeholder.py").write_text("x = 1\n")
    _git(repo, "add", "src/wmj/placeholder.py")
    assert "src/wmj/placeholder.py" in _refused(repo, monkeypatch, capsys)


def test_tc_mu6_10_b_an_untracked_file_under_src_is_refused_naming_the_path(tmp_path, monkeypatch, capsys, built):
    repo, _sha = _frozen_repo(tmp_path)
    (repo / "src" / "wmj" / "models").mkdir(parents=True)
    (repo / "src" / "wmj" / "models" / "new_model.py").write_text("x = 1\n")
    err = _refused(repo, monkeypatch, capsys)
    assert "src/wmj/models/new_model.py" in err and "untracked" in err and built == []


def test_tc_mu6_10_b_a_deleted_file_under_src_is_refused(tmp_path, monkeypatch, capsys, built):
    repo, _sha = _frozen_repo(tmp_path)
    (repo / "src" / "wmj" / "placeholder.py").unlink()
    assert "src/wmj/placeholder.py" in _refused(repo, monkeypatch, capsys)


def test_tc_mu6_10_b_ignored_caches_build_records_and_the_private_terms_file_are_not_changes(tmp_path, monkeypatch,
                                                                                             stop_at_first_build):
    repo, _sha = _frozen_repo(tmp_path)
    cache = repo / "src" / "wmj" / "__pycache__"
    cache.mkdir()
    (cache / "placeholder.cpython-311.pyc").write_bytes(b"\x00compiled")
    (repo / "src" / "wmj.egg-info").mkdir()
    (repo / "src" / "wmj.egg-info" / "PKG-INFO").write_text("Name: wmj\n")
    (repo / confidentiality.LOCAL_TERMS).parent.mkdir(parents=True, exist_ok=True)
    (repo / confidentiality.LOCAL_TERMS).write_text(f"{TERM}\n")
    assert _git(repo, "status", "--porcelain", "--", "src") == ""  # git itself reports nothing here
    _proceeds(repo)


def test_an_ignored_file_python_could_still_import_is_refused(tmp_path, monkeypatch, capsys, built):
    """Refusing more than the spec's wording (recorded in the stage-A report): `*.pyc` is ignored by .gitignore,
    but a compiled module placed beside the sources is importable, and the model scan would find it."""
    repo, _sha = _frozen_repo(tmp_path)
    (repo / "src" / "wmj" / "sneaky.pyc").write_bytes(b"\x00compiled")
    err = _refused(repo, monkeypatch, capsys)
    assert "src/wmj/sneaky.pyc" in err and "ignored" in err and built == []


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_an_edit_git_status_was_told_to_hide_is_still_refused(tmp_path, monkeypatch, capsys, built, flag):
    repo, _sha = _frozen_repo(tmp_path)
    _git(repo, "update-index", flag, "src/wmj/placeholder.py")
    (repo / "src" / "wmj" / "placeholder.py").write_text("TOLERANCE = 0.11\n")
    assert _git(repo, "status", "--porcelain", "--", "src") == ""  # git status sees nothing
    err = _refused(repo, monkeypatch, capsys)
    assert "src/wmj/placeholder.py" in err and built == []


def test_tc_mu6_10_d_with_no_change_since_the_freeze_the_run_records_an_empty_list(tmp_path, monkeypatch):
    repo, sha = _frozen_repo(tmp_path)
    seen = {}
    monkeypatch.setattr(trials, "run_trials", lambda config, meta, **kw: trials.RunResult([], frozenset()))
    monkeypatch.setattr(run, "write_run", lambda *args, provenance, accuracy_match: seen.update(provenance=provenance))
    _patch_stand_in(monkeypatch, [])
    run.judged_run(repo, repo / "out")
    assert seen["provenance"]["code_commit"] == sha == _head(repo)
    assert seen["provenance"]["changed_since_freeze"] == []


def test_tc_mu6_10_d_the_changed_list_is_sorted_and_covers_the_three_locked_paths_only(tmp_path, monkeypatch):
    repo, sha = _frozen_repo(tmp_path)
    for path in ("src/wmj/zz.py", "src/wmj/aa.py", "requirements.lock", "README.md", "pyproject.toml"):
        (repo / path).write_text("changed after the freeze\n")
    _git(repo, "add", "-A")
    _git(repo, "-c", "core.hooksPath=/dev/null", "commit", "-q", "-m", "after the freeze")
    seen = {}
    monkeypatch.setattr(trials, "run_trials", lambda config, meta, **kw: trials.RunResult([], frozenset()))
    monkeypatch.setattr(run, "write_run", lambda *args, provenance, accuracy_match: seen.update(provenance=provenance))
    _patch_stand_in(monkeypatch, [])
    run.judged_run(repo, repo / "out")
    assert seen["provenance"]["code_commit"] == _head(repo) != sha
    assert seen["provenance"]["changed_since_freeze"] == ["pyproject.toml", "requirements.lock", "src/wmj/aa.py",
                                                          "src/wmj/zz.py"]


# ---- TC-MU6-12: the freeze is witnessed on origin ------------------------------------------------------------


def _behind_origin(repo, how):
    """`origin` holds only the commit before the freeze; the freeze is on a local branch or an unpushed tag."""
    push_to_origin(repo, "HEAD~1")
    if how == "tag":
        _git(repo, "tag", "prereg-freeze", "HEAD")


@pytest.mark.parametrize("how", ["no-origin", "local-branch", "tag", "other-remote"])
def test_tc_mu6_12_a_a_freeze_not_on_origin_is_refused(tmp_path, monkeypatch, capsys, built, how):
    repo, sha = _frozen_repo(tmp_path, witness=False)
    if how in ("local-branch", "tag"):
        _behind_origin(repo, how)
    elif how == "other-remote":  # pushed, but to a remote that is not origin
        other = tmp_path / "other.git"
        subprocess.run(["git", "init", "-q", "--bare", str(other)], check=True)
        _git(repo, "remote", "add", "upstream", str(other))
        _git(repo, "-c", "core.hooksPath=/dev/null", "push", "-q", "upstream", "HEAD:refs/heads/main")
    err = _refused(repo, monkeypatch, capsys)
    assert sha[:10] in err and "origin" in err and "pushed" in err and built == []


def test_tc_mu6_12_the_check_never_fetches(tmp_path, monkeypatch, capsys, built):
    """origin itself holds the freeze, but this clone's record of origin does not: still refused, nothing fetched."""
    repo, _sha = _frozen_repo(tmp_path, witness=False)
    push_to_origin(repo, "HEAD~1")
    _git(repo, "-c", "core.hooksPath=/dev/null", "push", "-q", str(tmp_path / "origin.git"), "HEAD:refs/heads/main")
    _refused(repo, monkeypatch, capsys)
    assert _git(repo, "rev-parse", "refs/remotes/origin/main").strip() == _git(repo, "rev-parse", "HEAD~1").strip()


def test_tc_mu6_12_b_a_pushed_freeze_proceeds(tmp_path, monkeypatch, stop_at_first_build):
    repo, sha = _frozen_repo(tmp_path)
    assert _git(repo, "branch", "-r", "--contains", sha).strip() == "origin/main"
    _proceeds(repo)


def test_tc_mu6_12_b_a_later_commit_on_origin_still_witnesses_the_freeze(tmp_path, monkeypatch, stop_at_first_build):
    repo, _sha = _frozen_repo(tmp_path, witness=False)
    (repo / "README.md").write_text("after the freeze\n")
    _git(repo, "add", "README.md")
    _git(repo, "-c", "core.hooksPath=/dev/null", "commit", "-q", "-m", "later")
    push_to_origin(repo)
    _proceeds(repo)


# ---- TC-MU6-11: the measurement definitions equal the code --------------------------------------------------


def test_tc_mu6_11_a_run_whose_keys_all_match_proceeds_past_the_roster_check(tmp_path, monkeypatch, built,
                                                                            stop_at_first_rollout):
    repo, _sha = _frozen_repo(tmp_path)
    _proceeds(repo)
    assert sorted(built) == sorted(COMMAND_ROSTER)  # every model built, none rolled out


def test_tc_mu6_11_a_key_changed_in_the_code_only_is_refused_naming_the_key_and_both_values(tmp_path, monkeypatch,
                                                                                         capsys, built):
    from wmj.worlds import lv

    repo, _sha = _frozen_repo(tmp_path)
    real_tasks = lv.tasks
    monkeypatch.setattr(lv, "tasks", lambda: tuple(dataclasses.replace(t, tolerance=0.11) if t.kind == "control" else t
                                                   for t in real_tasks()))  # an edit to a task tolerance (Round 11)
    err = _refused(repo, monkeypatch, capsys)
    assert "lv_control_tolerance" in err and "'0.10'" in err and "0.11" in err and built == []


def test_tc_mu6_11_a_key_changed_in_the_recipe_only_is_refused_naming_the_key_and_both_values(tmp_path, monkeypatch,
                                                                                           capsys, built):
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe_with(divergence_starts=5))
    err = _refused(repo, monkeypatch, capsys)
    assert "divergence_starts" in err and "'5'" in err and " 4 " in err and built == []


@pytest.mark.parametrize("module, attribute, key", [
    ("wmj.models.direct", "EPOCHS", "epochs"), ("wmj.models.direct", "BETA_NLL", "beta_nll"),
    ("wmj.models.direct", "LEARNING_RATE", "lr_initial"), ("wmj.models.direct", "LR_FINAL", "lr_final"),
    ("wmj.models.ensemble", "BATCH_SIZE", "batch_size"), ("wmj.models.ensemble", "ENSEMBLE_MEMBERS", "ensemble_members"),
    ("wmj.harness.sufficiency", "SUFFICIENCY_TOLERANCE", "sufficiency_tolerance"),
    ("wmj.harness.sufficiency", "SUFFICIENCY_SEEDS", "sufficiency_seeds"),
])
def test_tc_mu6_11_a_training_constant_that_differs_is_refused_naming_it(tmp_path, monkeypatch, capsys, built,
                                                                       module, attribute, key):
    import importlib

    repo, _sha = _frozen_repo(tmp_path)
    target = importlib.import_module(module)
    monkeypatch.setattr(target, attribute, getattr(target, attribute) * 2)
    err = _refused(repo, monkeypatch, capsys)
    assert f"{key}:" in err and f"{module}.{attribute}" in err and built == []


@pytest.mark.parametrize("line, key", [("ensemble_members: 5", "ensemble_members"), ("epochs: 100", "epochs")],
                         ids=["ensemble_members", "epochs"])
def test_tc_mu6_11_a_training_constant_changed_in_the_recipe_only_is_refused(tmp_path, monkeypatch, capsys, built,
                                                                           line, key):
    changed = line.replace(line.split(": ")[1], str(int(line.split(": ")[1]) + 1))
    repo, _sha = _frozen_repo(tmp_path, recipe=RECIPE.replace(f"\n{line}\n", f"\n{changed}\n"))
    assert f"{key}:" in _refused(repo, monkeypatch, capsys) and built == []


@pytest.mark.parametrize("module, attribute, key", [
    ("wmj.harness.trials", "WARM_START", "warm_start"), ("wmj.harness.trials", "ROLLOUT_RULE", "rollout_rule"),
    ("wmj.harness.trials", "CLIMATOLOGY_TABLES", "climatology_tables"),
    ("wmj.judge.calibration", "GRADED_STEP", "graded_step"), ("wmj.judge.verdict", "GRADED_STEP", "graded_step"),
])
def test_tc_mu6_11_a_rule_changed_in_the_code_only_is_refused(tmp_path, monkeypatch, capsys, built, module, attribute,
                                                             key):
    import importlib

    repo, _sha = _frozen_repo(tmp_path)
    target = importlib.import_module(module)
    monkeypatch.setattr(target, attribute, 2 if attribute == "GRADED_STEP" else "something-else")
    err = _refused(repo, monkeypatch, capsys)
    assert f"{key}:" in err and f"{module}.{attribute}" in err and built == []


def test_tc_mu6_11_a_changed_region_box_changes_the_fingerprint_and_is_refused(tmp_path, monkeypatch, capsys, built):
    from wmj.worlds import pendulum

    repo, _sha = _frozen_repo(tmp_path)
    spec = pendulum.regions()
    box = np.array(spec.training_state_box, dtype=float)
    box[0, 1] += 1e-9  # one number of one box, by a billionth
    monkeypatch.setattr(pendulum, "regions", lambda: dataclasses.replace(spec, training_state_box=box))
    assert "region_boxes_sha256" in _refused(repo, monkeypatch, capsys) and built == []


def test_tc_mu6_11_the_action_response_tolerance_read_is_the_one_the_check_uses():
    """The tolerance compared is the default `check_action_response` really runs with, not a copy of it."""
    import inspect

    from wmj.harness import action_response, freeze_integrity

    used = inspect.signature(action_response.check_action_response).parameters["tolerance"].default
    code = freeze_integrity.code_definitions(_standin.small_config())
    assert [value for value, _where in code["action_response_tolerance"]] == [used] == [1e-9]


@pytest.mark.parametrize("change, key, message", [
    (lambda s: s.replace("graded_step: 1\n", ""), "graded_step", "no 'graded_step:'"),
    (lambda s: s.replace("graded_step: 1\n", "graded_step: 1\ngraded_step: 1\n"), "graded_step", "more than once"),
    (lambda s: s.replace("graded_step: 1\n", "graded_step: 1\ngraded_stepp: 1\n"), "graded_stepp", "not a measurement"),
    (lambda s: s.replace("graded_step: 1\n", "graded_step: one\n"), "graded_step", "whole number"),
    (lambda s: s.replace("action_response_tolerance: 1e-9", "action_response_tolerance: tiny"),
     "action_response_tolerance", "plain decimal"),
    (lambda s: s.replace("## Measurement definitions\n", "## Definitions\n"), "Measurement definitions", "section"),
], ids=["missing", "repeated", "unknown", "not-a-whole-number", "not-a-decimal", "no-section"])
def test_a_missing_repeated_unknown_or_malformed_key_is_refused_naming_it(tmp_path, monkeypatch, capsys, built,
                                                                         change, key, message):
    repo, _sha = _frozen_repo(tmp_path, recipe=change(RECIPE))
    err = _refused(repo, monkeypatch, capsys)
    assert key in err and message in err and built == []


def test_a_measurement_key_written_outside_its_section_is_refused(tmp_path, monkeypatch, capsys, built):
    recipe = RECIPE.replace("graded_step: 1\n", "").replace("\n" + MODELS_LINE, "\n" + MODELS_LINE + "graded_step: 1\n")
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe)
    err = _refused(repo, monkeypatch, capsys)
    assert "graded_step" in err and "section" in err and built == []


def test_tc_mu6_11_the_real_recipe_equals_the_code_at_the_production_sizes():
    """The drift check on the real file: every key of the real recipe equals what the real run would use."""
    from wmj.harness import freeze_integrity
    from wmj.harness.training import parse_training_recipe

    text = (ROOT / "prereg" / "recipe.md").read_text(encoding="utf-8")
    config = trials.RunConfig(run_seed=1, recipe=parse_training_recipe(text), thresholds={})
    freeze_integrity.check_measurement_definitions(text, config)  # raises on any difference
    assert freeze_integrity.parse_unrigged_models(text) == ("direct", "ensemble")


def test_the_real_section_holds_every_key_the_code_defines_and_no_other():
    from wmj.harness import freeze_integrity

    text = real_definitions_section()
    code = freeze_integrity.code_definitions(_standin.small_config())
    section_keys = set(re.findall(r"^([a-z][a-z0-9_]*):", text, re.MULTILINE))
    expected = {k for k in code if k not in freeze_integrity.TRAINING_KEYS} | {"unrigged_models", "reference_environment"}
    assert section_keys == expected


# ---- TC-MU6-11: the roster's unrigged models are exactly unrigged_models ------------------------------------


def test_tc_mu6_11_an_unrigged_model_dropped_from_the_roster_is_refused_before_any_model_is_built(tmp_path,
                                                                                                  monkeypatch, capsys,
                                                                                                  built):
    repo, _sha = _frozen_repo(tmp_path)
    roster = trials.roster()
    monkeypatch.setattr(trials, "roster", lambda: {k: v for k, v in roster.items() if k != "standin"})
    err = _refused(repo, monkeypatch, capsys)
    assert "standin" in err and "unrigged_models" in err and built == []


def test_tc_mu6_11_an_unrigged_model_added_to_the_roster_is_refused_before_any_rollout(tmp_path, monkeypatch, capsys,
                                                                                       built):
    rolled = []
    real_roll_out = trials.roll_out
    monkeypatch.setattr(trials, "roll_out", lambda *a, **k: rolled.append(1) or real_roll_out(*a, **k))
    recipe = RECIPE.replace("\n" + MODELS_LINE, "\nmodels: standin, standin-two, standin-three\n")
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe, prediction=PREDICTION + "And standin-three.\n")
    roster = trials.roster()
    monkeypatch.setattr(trials, "roster", lambda: {**roster, "standin-three": roster["standin"]})
    err = _refused(repo, monkeypatch, capsys)
    assert "standin-three" in err and "unrigged_models" in err
    assert rolled == []  # refused once the models were built, before a single forecast
    assert "standin" in built


def test_a_model_the_recipe_calls_unrigged_but_that_is_built_as_a_fixture_is_refused(tmp_path, monkeypatch, capsys,
                                                                                     built):
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe_with(unrigged_models="fx-brittle, standin"))
    err = _refused(repo, monkeypatch, capsys)
    assert "fx-brittle" in err and "unrigged_models" in err


@pytest.mark.parametrize("flag", ["is_fixture", "is_baseline"])
def test_a_named_unrigged_model_built_as_a_fixture_or_a_baseline_is_refused_by_the_built_roster_check(flag):
    """The check itself, with every model the recipe names built and present: one of them carries a fixture's (or a
    baseline's) flag, so the models built as unrigged are one short. Nothing is added, so only the "named but
    built as" branch can refuse this (review of P6-C02d, pass 1, A-2)."""
    from wmj.harness import freeze_integrity

    plain = {"is_baseline": False, "is_fixture": False}
    flags = {"standin": dict(plain), "standin-two": {**plain, flag: True}, "persistence": {**plain, "is_baseline": True}}
    with pytest.raises(freeze_integrity.FreezeIntegrityError) as caught:
        freeze_integrity.check_built_roster(("standin", "standin-two"), flags)
    assert "['standin-two'] named but built as" in str(caught.value) and "not named" not in str(caught.value)
    flags["standin-two"][flag] = False
    freeze_integrity.check_built_roster(("standin", "standin-two"), flags)  # both built as unrigged: accepted


def test_a_git_timeout_while_reading_the_committed_code_is_refused_in_words(tmp_path, monkeypatch):
    """`git cat-file --batch` that does not answer in time is a refusal in plain words, as for every other git call
    the checks make, never a bare `TimeoutExpired` (review of P6-C02d, pass 1, A-4)."""
    from wmj.harness import freeze_integrity

    repo, _sha = _frozen_repo(tmp_path)
    blob = _git(repo, "rev-parse", "HEAD:src/wmj/placeholder.py").strip()

    def too_slow(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs.get("timeout"))

    monkeypatch.setattr(freeze_integrity.subprocess, "run", too_slow)
    with pytest.raises(freeze_integrity.FreezeIntegrityError, match="did not finish within") as caught:
        freeze_integrity._blobs(repo, [blob])
    assert "committed code" in str(caught.value)


@pytest.mark.parametrize("value", ["", "standin, standin", "stand in", "standin,"],
                         ids=["empty", "repeated", "a-space", "a-trailing-comma"])
def test_an_unrigged_models_line_that_is_not_a_list_of_names_is_refused(tmp_path, monkeypatch, capsys, built, value):
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe_with(unrigged_models=value))
    assert "unrigged_models" in _refused(repo, monkeypatch, capsys) and built == []


# ---- prereg/thresholds.json: a repeated key anywhere is refused ------------------------------------------------


@pytest.mark.parametrize("where", ["top-level", "nested"])
def test_a_repeated_key_in_the_thresholds_file_is_refused_naming_it(tmp_path, monkeypatch, capsys, built, where):
    raw = json.dumps(_standin.small_thresholds(), sort_keys=True)
    if where == "top-level":  # a later copy would silently replace the D21 mark (1.63 -> 99)
        text = raw[:-1] + ', "agreement_threshold": {"lv": 1.0, "pendulum": 99}}'
        key = "agreement_threshold"
    else:
        text = raw.replace('"activity_threshold": {', '"activity_threshold": {"pendulum": 99, ', 1)
        key = "pendulum"
    repo, _sha = _frozen_repo(tmp_path, thresholds=text)
    err = _refused(repo, monkeypatch, capsys)
    assert "prereg/thresholds.json" in err and f"'{key}'" in err and "repeat" in err and built == []


# ---- the order of the checks (pinned decision 1) ----------------------------------------------------------------


def test_the_checks_come_in_their_documented_order(tmp_path, monkeypatch, capsys, built):
    """With every fault present at once, each run names the first one left; fixing it reveals the next."""
    from wmj.harness.fingerprint import runtime_fingerprint as real_fingerprint

    recipe = recipe_with(reference_environment=_machine_with(numpy="0.0.0"), divergence_starts=5)
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe, witness=False)
    (repo / "pyproject.toml").write_text("edited\n")
    monkeypatch.setenv("NPY_DISABLE_CPU_FEATURES", "AVX2")
    monkeypatch.delenv(confidentiality.TERMS_ENV)
    expected = ["NPY_DISABLE_CPU_FEATURES", "reference_environment", "private confidentiality terms",
                "pyproject.toml", "pushed", "divergence_starts"]
    fixes = [lambda: monkeypatch.delenv("NPY_DISABLE_CPU_FEATURES"),
             lambda: monkeypatch.setattr(run, "runtime_fingerprint", lambda: {**real_fingerprint(), "numpy": "0.0.0"}),
             lambda: monkeypatch.setenv(confidentiality.TERMS_ENV, TERM),
             lambda: _git(repo, "checkout", "--", "pyproject.toml"),
             lambda: push_to_origin(repo)]
    for name, fix in zip(expected, fixes + [None]):
        assert name in _refused(repo, monkeypatch, capsys)
        if fix is not None:
            fix()
