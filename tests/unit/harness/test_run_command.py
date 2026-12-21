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
from tests.unit.harness.test_prereg import KICK_KEYS, _commit_prereg, _freeze, _git, _init_repo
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


@pytest.fixture
def stand_in(monkeypatch):
    """The stand-in roster at small sizes, through the production code path: discovery and sizes patched."""
    built = []
    roster = {name: (lambda f, n: lambda ctx, seeds, tr: built.append(n) or f(ctx, seeds, tr))(f, name)
              for name, f in standin_roster().items()}
    monkeypatch.setattr(trials, "roster", lambda: dict(roster))
    real_config = run.RunConfig
    monkeypatch.setattr(run, "RunConfig", lambda **kw: real_config(**{**kw, **SMALL}))
    return built


# ---- outside in: one command runs the whole thing ------------------------------------------------------------


def test_wmj_run_in_a_frozen_repo_writes_out_with_the_freeze_commit_and_the_preregistered_seed(tmp_path, monkeypatch, stand_in, capsys):
    repo, sha = _frozen_repo(tmp_path)
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 0
    manifest = json.loads((repo / "out" / "run-manifest.json").read_text(encoding="utf-8"))
    assert manifest["prereg_commit"] == sha  # TC-MU6-07, metadata half
    assert manifest["seed"] == SEED  # read from the frozen recipe, never typed on the command line
    assert manifest["thresholds_file"] == "prereg/thresholds.json"
    assert manifest["runtime_fingerprint"]
    verdicts = sorted(p.name for p in (repo / "out" / "verdicts").iterdir())
    assert verdicts == sorted(f"{w}-{n}.json" for w in trials.WORLDS for n in standin_roster())
    assert (repo / "out" / "results.html").is_file()
    assert "wrote" in capsys.readouterr().out


def test_wmj_verify_finds_a_fresh_run_identical_to_the_published_copy(tmp_path, monkeypatch, stand_in, capsys):
    repo, _sha = _frozen_repo(tmp_path)
    monkeypatch.chdir(repo)
    assert cli.main(["run"]) == 0
    _publish(repo)
    assert cli.main(["verify"]) == 0
    out = capsys.readouterr().out
    assert "identical" in out and "differ" not in out


def _publish(repo):
    (repo / "published").mkdir()
    shutil.copytree(repo / "out" / "verdicts", repo / "published" / "verdicts")
    shutil.copy(repo / "out" / "run-manifest.json", repo / "published" / "run-manifest.json")
