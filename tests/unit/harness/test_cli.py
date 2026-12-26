"""Outside-in acceptance test for `python -m wmj run --skeleton`.

TDD-1: this is the FIRST deliverable written for P1-C02 (Hard Gate 9's
MVP-1 user-facing slice) — every unit test in this chunk falls out from
this test's failures, not the other way around.

Covers the chunk's own acceptance criterion (build/prompts/P1-C02.md):
a clean run from checkout produces out-skeleton/0.json, and two
consecutive invocations are byte-identical.

In plain words: these tests check the command line: that the right subcommands exist, route to the right code, and refuse unknown ones clearly.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wmj.harness.cli import main


def test_run_skeleton_writes_report_with_required_keys(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    exit_code = main(["run", "--skeleton"])

    assert exit_code == 0
    report_path = tmp_path / "out-skeleton" / "0.json"
    assert report_path.exists()

    report = json.loads(report_path.read_bytes().decode("utf-8"))
    for key in (
        "schema",
        "world",
        "seed",
        "model",
        "baseline",
        "n_trials",
        "crps_model",
        "crps_baseline",
        "skill_vs_linear",
    ):
        assert key in report, f"missing required key: {key}"

    assert report["schema"] == "wmj-skeleton/0"
    assert report["world"] == "lv"
    assert report["model"] == "persistence"
    assert report["baseline"] == "linear"
    assert report["n_trials"] > 0
    assert report["crps_model"] > 0.0
    assert report["crps_baseline"] > 0.0
    assert isinstance(report["skill_vs_linear"], float)


def test_run_skeleton_two_consecutive_runs_are_byte_identical(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report_path = Path("out-skeleton") / "0.json"

    assert main(["run", "--skeleton"]) == 0
    first_bytes = (tmp_path / report_path).read_bytes()

    assert main(["run", "--skeleton"]) == 0
    second_bytes = (tmp_path / report_path).read_bytes()

    assert first_bytes == second_bytes


# --- code-review-001: the two entry-point guards proved, not assumed ---


def test_run_without_a_frozen_repository_refuses_loudly(tmp_path, monkeypatch, capsys):
    """code-review-001 I5 required that plain `wmj run` never silently does nothing. Since P6-C01b it is the
    real run, which certifies the pre-registration first: outside a git repository it refuses with exit 1 and
    a plain message, having built nothing."""
    monkeypatch.chdir(tmp_path)
    assert main(["run"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("wmj run: refused") and "git" in err


def test_adr002_rule1_main_refuses_when_the_thread_guard_is_not_satisfied(monkeypatch):
    """code-review-001 I3: `main()` *asserts* the single-thread guard on
    every entry, so a caller that bypasses `python -m wmj` is checked."""
    import pytest

    from wmj.harness.thread_guard import THREAD_ENV_VARS, ThreadGuardError

    monkeypatch.setenv(THREAD_ENV_VARS[0], "4")
    with pytest.raises(ThreadGuardError):
        main(["run", "--skeleton"])



@pytest.mark.parametrize("command", ["run", "verify"])
def test_run_and_verify_say_the_startup_checks_passed_before_a_later_refusal(command, monkeypatch, capsys):
    """The README tells the reader to look for this line before every push (P6-C02b review)."""
    from wmj.harness import run

    monkeypatch.setattr(run, "startup_gates", lambda repo: ())
    monkeypatch.setattr(run, "scan_coverage", lambda repo: "the confidentiality scan used 2 private term(s)")

    def refuse(*_args, **_kwargs):
        raise run.RunCommandError("nothing to do yet")

    monkeypatch.setattr(run, "judged_run", refuse)
    monkeypatch.setattr(run, "verify", refuse)
    assert main([command]) == 1
    out, err = capsys.readouterr()
    assert out == f"wmj {command}: startup checks passed — the confidentiality scan used 2 private term(s)\n"
    assert err.startswith(f"wmj {command}: refused — nothing to do yet")


@pytest.mark.parametrize("command", ["run", "verify"])
def test_a_startup_failure_is_reported_and_nothing_after_it_runs(command, monkeypatch, capsys):
    from wmj.harness import run

    def fail(repo):
        raise run.RunCommandError("startup checks failed:\n* something")

    monkeypatch.setattr(run, "startup_gates", fail)
    monkeypatch.setattr(run, "judged_run", lambda *a, **k: pytest.fail("ran after a failed startup check"))
    monkeypatch.setattr(run, "verify", lambda *a, **k: pytest.fail("ran after a failed startup check"))
    assert main([command]) == 1
    out, err = capsys.readouterr()
    assert "startup checks passed" not in out and "refused — startup checks failed" in err
