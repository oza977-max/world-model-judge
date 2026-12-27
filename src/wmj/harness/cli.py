"""wmj.harness.cli — the `wmj` command-line entry point.

In plain words: this is what a user actually types.
- `wmj run`: the real run. It checks the pre-registration first and refuses
  without a freeze; then it judges every model on every world and writes
  `out/` (`harness.run`).
- `wmj verify`: the sceptic's command. It runs again and compares the
  verdicts, the manifest, the results page, the captions and the SVG
  charts with the published copies in `published/`, and checks that the
  code is the code that made the published run (`harness.run`). It
  prints one finding per line and exits 1 unless everything matched.
- `wmj list-models`: prints the roster the run would judge.
- `wmj run --skeleton`: the smallest end-to-end slice (P1-C02), written to
  `out-skeleton/`.
- `wmj chart-preview`: internal only (reporting ADR-R5).

A refusal prints one plain sentence on stderr and exits with code 1.

Every command first *verifies* the single-thread guard (cross-cutting
ADR-002 rule 1): `python -m wmj` sets the three BLAS thread variables
before NumPy loads, but anything that reaches `main()` another way —
a test importing it directly, a library caller — would otherwise run
with whatever thread count is ambient and nothing saying so
(code-review-001 I3). The check is on the *command* being given;
byte-identity (TC-NF1-01) remains the empirical backstop.

Concurrent invocations against the same `out/` directory are not
supported: every artefact writer replaces its target atomically, but
two runs writing the same paths would still interleave at the level
of whole files (code-review-001, Panel E).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from wmj.errors import WmjError
from wmj.harness import preview, run, trials
from wmj.harness.prereg import PreregError
from wmj.harness.run import RunCommandError
from wmj.harness.skeleton import write_skeleton_report
from wmj.harness.thread_guard import assert_single_threaded
from wmj.reporting.writer import OutputFolderError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wmj")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="judge every model on every world and write out/")
    run_parser.add_argument(
        "--skeleton",
        action="store_true",
        help="run the smallest end-to-end slice (P1-C02 MVP)",
    )

    subparsers.add_parser("verify", help="run again and compare with the published run (verdicts, manifest, page, captions, SVG charts) and its code")
    subparsers.add_parser("list-models", help="print the roster the run would judge")

    preview_parser = subparsers.add_parser(
        "chart-preview",
        help="internal-only: render the scoped Chart 2 for persistence on LV (P2-C05)",
    )
    preview_parser.add_argument("--n-starts", type=int, default=preview.DEFAULT_N_STARTS,
                                help="divergence benchmark starts per region")
    preview_parser.add_argument("--n-trials", type=int, default=preview.DEFAULT_N_TRIALS,
                                help="evaluation trials per region")
    preview_parser.add_argument("--horizon", type=int, default=preview.DEFAULT_HORIZON,
                                help="rollout horizon in steps")
    preview_parser.add_argument("--seed", type=int, default=preview.DEFAULT_SEED)

    return parser


def _stopped(error: Exception) -> str:
    """"refused" when a check said no before the run (pre-registration, folders, published copies); "failed"
    for anything else, which is a fault in the run itself, not a refusal."""
    return "refused" if isinstance(error, (PreregError, RunCommandError, OutputFolderError)) else "failed"


def main(argv: Sequence[str] | None = None) -> int:
    assert_single_threaded()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run" and args.skeleton:
        write_skeleton_report()
        return 0

    if args.command in ("run", "verify"):
        name = f"wmj {args.command}"
        try:  # the startup checks first, and said out loud when they pass, even if the run then refuses
            run.startup_gates(Path.cwd())
            print(f"{name}: startup checks passed — {run.scan_coverage(Path.cwd())}")
            if args.command == "run":
                run.judged_run(Path.cwd(), Path.cwd() / run.OUT_DIR, gated=True)
            else:
                report = run.verify(Path.cwd(), gated=True)
        except (WmjError, OSError) as error:  # OSError: a disk or permission fault, said in words
            print(f"{name}: {_stopped(error)} — {error}", file=sys.stderr)
            return 1
        if args.command == "run":
            print(f"wmj run: wrote {run.OUT_DIR}/ — open {run.OUT_DIR}/results.html")
            return 0
        for line in report.lines:
            print(f"wmj verify: {line}")
        return 0 if report.identical else 1

    if args.command == "list-models":
        for name in trials.roster():
            print(name)
        return 0

    if args.command == "chart-preview":
        result = preview.run_chart_preview(
            n_starts=args.n_starts, n_trials=args.n_trials, horizon=args.horizon, seed=args.seed
        )
        print(f"chart-preview: wrote {result.png}, {result.svg}, {result.caption}")
        one_step = result.one_step
        print(
            f"chart-preview: one-step CRPS persistence={one_step.crps_persistence:.5f} "
            f"linear={one_step.crps_linear:.5f}; skill of persistence vs linear = "
            f"{one_step.skill:+.3f}"
        )
        return 0

    parser.error("no runnable command selected")
    return 2  # pragma: no cover - argparse.error() exits before this
