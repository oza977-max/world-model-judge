"""wmj.harness.run — `wmj run` and `wmj verify` (reporting §3 and ADR-R5; P6-C01b).

In plain words: `wmj run` is the real run, in four steps:
1. It checks the pre-registration before anything else: the freeze exists, the frozen files are unchanged,
   and the freeze came before this run. If any check fails it stops, and nothing has been trained or
   measured (backlog A42).
2. It takes the recipe, the thresholds, the matching margin and the run seed from the exact bytes that were
   just checked. Nothing in `prereg/` is read twice.
3. It runs every model on every world (`harness.trials`). Each model's own pre-registration entry is checked
   after it is built and before it is run.
4. It hands the envelopes to the writer, which writes `out/`.

`wmj verify` is the sceptic's command. It does the same run into a fresh temporary folder and compares the
verdict files and the run manifest with the published copies in `published/`. The machine description in the
manifest (the runtime fingerprint) is set aside and reported: identical bytes are promised only on the same
CPU family and library build (backlog A29).
"""

from __future__ import annotations

import json
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from wmj.errors import WmjError
from wmj.harness import trials
from wmj.harness.fingerprint import runtime_fingerprint
from wmj.harness.prereg import (
    certify_prereg,
    check_model_entry,
    parse_matching_margin,
    parse_run_seed,
)
from wmj.harness.serialize import canonical_serialize
from wmj.harness.training import parse_training_recipe
from wmj.harness.trials import RunConfig
from wmj.reporting.writer import write_run

OUT_DIR = "out"
PUBLISHED_DIR = "published"
THRESHOLDS_FILE = "prereg/thresholds.json"
MANIFEST = "run-manifest.json"
VERDICTS = "verdicts"
FINGERPRINT_KEY = "runtime_fingerprint"


class RunCommandError(WmjError):
    """`wmj run` or `wmj verify` cannot go ahead; the message says what is missing and what to do."""


@dataclass(frozen=True)
class _Entry:
    """A model as the pre-registration check sees it: its roster name and its two flags."""

    name: str
    is_baseline: bool
    is_fixture: bool


def platform_name() -> str:
    """judge §5: the coarse composite, so two machines of the same kind record the same platform."""
    return f"{sys.platform}-{platform.machine()}"


def judged_run(repo: Path, out_dir: Path, *, now: int | None = None) -> Path:
    """The whole run: certify, run every model, write `out_dir`. Returns `out_dir`."""
    repo = Path(repo)
    certified = certify_prereg(repo, [], run_timestamp=int(time.time()) if now is None else now)
    recipe, prediction = certified.text("recipe.md"), certified.text("prediction.md")
    try:
        thresholds = json.loads(certified.text("thresholds.json"))
    except ValueError as error:
        raise RunCommandError(f"{THRESHOLDS_FILE} is not valid JSON: {error}") from error
    if type(thresholds) is not dict:
        raise RunCommandError(f"{THRESHOLDS_FILE} must hold one JSON object of thresholds")
    seed = parse_run_seed(recipe)
    margin = parse_matching_margin(recipe)
    config = RunConfig(run_seed=seed, recipe=parse_training_recipe(recipe), thresholds=thresholds)
    meta = {"seed": seed, "platform": platform_name(), "prereg_commit": certified.freeze_sha,
            "thresholds_file": THRESHOLDS_FILE}

    def admit(name: str, flags: dict) -> None:  # stage 2: before this model is run, never after
        check_model_entry(recipe, prediction, _Entry(name, flags["is_baseline"], flags["is_fixture"]))

    result = trials.run_trials(config, meta, admit=admit)
    write_run(result.envelopes, result.baseline_names, Path(out_dir), margin, runtime_fingerprint())
    return Path(out_dir)


@dataclass(frozen=True)
class VerifyReport:
    identical: bool  # every verdict file and the manifest (machine description aside) match the published copies
    lines: tuple[str, ...]  # what was found, in plain words, one line each


def _published(repo: Path) -> Path:
    published = repo / PUBLISHED_DIR
    if not (published / VERDICTS).is_dir() or not (published / MANIFEST).is_file():
        raise RunCommandError(
            f"nothing to verify against: {PUBLISHED_DIR}/{VERDICTS}/ and {PUBLISHED_DIR}/{MANIFEST} hold the "
            "published run, and they are committed only after the real run (P6-C03)"
        )
    return published


def _manifest_without_machine(path: Path) -> tuple[bytes, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if type(data) is not dict:
        raise RunCommandError(f"{path} is not a run manifest")
    machine = data.pop(FINGERPRINT_KEY, None)
    return canonical_serialize(data), machine


def compare_runs(fresh: Path, published: Path) -> VerifyReport:
    """Compare a fresh `out/` with the published copies, file by file and byte by byte."""
    lines, same = [], True
    fresh_names = {p.name for p in (fresh / VERDICTS).iterdir() if p.is_file()}
    published_names = {p.name for p in (published / VERDICTS).iterdir() if p.is_file()}
    for name in sorted(published_names - fresh_names):
        same = False
        lines.append(f"differ: {VERDICTS}/{name} is published but this run did not produce it")
    for name in sorted(fresh_names - published_names):
        same = False
        lines.append(f"differ: {VERDICTS}/{name} was produced but is not published")
    for name in sorted(fresh_names & published_names):
        if (fresh / VERDICTS / name).read_bytes() != (published / VERDICTS / name).read_bytes():
            same = False
            lines.append(f"differ: {VERDICTS}/{name} is not byte-identical to the published copy")
    fresh_manifest, fresh_machine = _manifest_without_machine(fresh / MANIFEST)
    published_manifest, published_machine = _manifest_without_machine(published / MANIFEST)
    if fresh_manifest != published_manifest:
        same = False
        lines.append(f"differ: {MANIFEST} (seed, platform, freeze commit, thresholds file or library versions)")
    if fresh_machine != published_machine:
        lines.append(
            "note: this machine is described differently from the one that made the published run (the runtime "
            "fingerprint). Identical bytes are promised only on the same CPU family and library build; "
            "if anything above differs, that may be why."
        )
    if same:
        lines.insert(0, f"identical: all {len(fresh_names)} verdict files and the run manifest match the published copies")
    return VerifyReport(same, tuple(lines))


def verify(repo: Path, *, now: int | None = None) -> VerifyReport:
    """`wmj verify`: run again into a temporary folder and compare with `published/`."""
    repo = Path(repo)
    published = _published(repo)
    scratch = Path(tempfile.mkdtemp(prefix="wmj-verify-"))
    try:
        fresh = judged_run(repo, scratch / OUT_DIR, now=now)
        return compare_runs(fresh, published)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
