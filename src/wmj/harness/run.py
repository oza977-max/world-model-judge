"""wmj.harness.run — `wmj run` and `wmj verify` (reporting §3 and ADR-R5; P6-C01b).

In plain words: `wmj run` is the real run, in five steps:
1. It checks, before anything else, everything the result depends on (`CHECK_ORDER`, below): the
   confidentiality scan; no override of the maths library; the pre-registration (the freeze exists, the frozen
   files are unchanged, the freeze came before this run); the machine is the recipe's reference set-up; the
   private confidentiality terms are loaded; no uncommitted code (the code lock, which runs nothing); the code
   Python loaded is this checkout's own (nothing under `src/wmj/` that git does not track, but a real byte-code
   cache and the private terms file; `wmj` from its `src/wmj/`; no module from anywhere else in it; only the
   modules git tracks are imported to check it); the freeze has been pushed to `origin`;
   every setting the recipe pins equals the code (`harness.freeze_integrity`). If any check fails it stops, naming
   what failed, and nothing has been trained or measured (backlog A42).
2. It takes the recipe, the thresholds, the matching margin and the run seed from the exact bytes that were
   just checked. Nothing in `prereg/` is read twice.
3. It runs every model on every world (`harness.trials`), the models found by importing only the `wmj.models`
   modules git tracks, never by walking the folder. Each model's own pre-registration entry is checked
   after it is built and before it is run, and once every model of a world is built the unrigged ones must be
   exactly the recipe's `unrigged_models`.
4. Once every verdict exists, it measures MU-5's accuracy match (`accuracy_match`): for every world, task,
   region and baseline, how far apart the two unrigged models' one-step skill is. A cell is matched only when
   the difference is strictly less than the recipe's margin. A cell that is not matched stops nothing and changes
   no number: it is published unchanged and marked (models ADR-M3, "publish and mark"); nothing is re-run.
5. It hands the envelopes and that record to the writer, which writes `out/`, with the commit that ran, every code
   file changed since the freeze and every accuracy-match cell recorded in the manifest and printed on the
   results page; each cell that is not matched is also marked in Chart 4.

`wmj verify` is the sceptic's command (reporting ADR-R5). It refuses the same maths-library overrides as `wmj run`,
the same code loaded from anywhere but this checkout and anything under `src/wmj/` that git does not track (but a
real byte-code cache and the private terms file: verify has no code lock). That keeps an untracked file from
running when the judge looks for its models or loads the rest of its own modules; it cannot stop a file shadowing
one of the modules the command line loads at start-up, so a reader verifies in a fresh clone of the published
commit. It does the same run into a fresh temporary folder, and
compares what it made with the published copies in `published/`, byte for byte: every verdict file, the run manifest, `results.html`, every caption and every SVG chart
(PNG charts are not compared: their encoding is not byte-reproducible; the pictures `results.html` shows are these
PNGs, checked for presence only, and their SVG twins are what is compared). A file in one set and not the other is
named. Three manifest fields are set aside and reported with both values: the machine description (identical bytes
are promised only on the same CPU family and library build, backlog A29), and `code_commit` and
`changed_since_freeze` (a reader verifies from the later commit that publishes the results, so this run's commit is
not the published one); so is the page's code-record block, which prints those two, exactly between its markers,
when it is compared with the fresh run's page. Against the published manifest the block is checked: it must be,
byte for byte, what the page prints for that manifest's `code_commit` and `changed_since_freeze`. Instead of
comparing the commit, verify checks the code: what is on disk under `src/`, `pyproject.toml` and
`requirements.lock` must be the code at the published `code_commit`, and the published `changed_since_freeze` must
be what git says changed since the freeze. Any difference there is reported, never ignored. Verify runs on any
machine and reports how it differs from the recipe's `reference_environment`.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from wmj.errors import WmjError
from wmj.harness import confidentiality, freeze_integrity, trials
from wmj.harness.fingerprint import runtime_fingerprint
from wmj.harness.prereg import (
    certify_prereg,
    check_model_entry,
    parse_matching_margin,
    parse_run_seed,
    within_matching_margin,
)
from wmj.harness.serialize import canonical_serialize
from wmj.harness.training import parse_training_recipe
from wmj.harness.trials import RunConfig
from wmj.reporting.page import CODE_RECORD_BEGIN, CODE_RECORD_END, CodeRecord, code_record_block
from wmj.reporting.writer import check_out_dir, write_run

OUT_DIR = "out"
PUBLISHED_DIR = "published"
THRESHOLDS_FILE = "prereg/thresholds.json"
MANIFEST = "run-manifest.json"
VERDICTS = "verdicts"
FINGERPRINT_KEY = "runtime_fingerprint"


class RunCommandError(WmjError):
    """`wmj run` or `wmj verify` cannot go ahead; the message says what is missing and what to do."""


class AccuracyMatchError(WmjError):
    """The verdicts cannot be read as MU-5's pair (a fault in the run, reported as failed, never a refusal): an
    unmatched cell is never this error, it is published and marked."""


@dataclass(frozen=True)
class _Entry:
    """A model as the pre-registration check sees it: its roster name and its two flags."""

    name: str
    is_baseline: bool
    is_fixture: bool


def platform_name() -> str:
    """judge §5: the coarse composite, so two machines of the same kind record the same platform."""
    return f"{sys.platform}-{platform.machine()}"


HOOKS_PATH = ".githooks"
HOOKS = ("pre-commit", "commit-msg", "pre-merge-commit", "pre-push")  # the three hook layers (NF-4)


def startup_gates(repo: Path) -> tuple[str, ...]:
    """The checks `wmj run` and `wmj verify` make before anything else (NF-4; cross-cutting, the second layer).

    They repeat the whole confidentiality scan, whether or not the commit hooks ever ran, and check that the
    hooks are switched on (`git config core.hooksPath .githooks`) and that each of them (`HOOKS`: the commit,
    merge and push hooks) is there and can be run. Every problem is collected and reported
    together. With no terms configured the scan still runs its generic patterns, so a sceptic without the
    owner's private list can run `verify`; the configured terms are what the owner's own runs add. Returns the
    terms used."""
    repo = Path(repo)
    problems: list[str] = []
    terms: tuple[str, ...] = ()
    try:
        terms = confidentiality.load_terms(repo / confidentiality.LOCAL_TERMS)
        matches = confidentiality.scan_repository(repo, terms)
        if matches:
            problems.append("the confidentiality scan found (NF-4):\n" + confidentiality.format_report(matches))
    except confidentiality.ConfidentialityError as error:
        problems.append(f"the confidentiality scan could not run: {error}")
    try:
        configured = confidentiality.git_config(repo, "core.hooksPath")
    except confidentiality.ConfidentialityError as error:
        configured = None
        problems.append(f"cannot read the git settings: {error}")
    else:
        if configured != HOOKS_PATH:
            problems.append(
                f"the commit hooks are not switched on (core.hooksPath is {configured or 'unset'}): run "
                f"`git config core.hooksPath {HOOKS_PATH}` once in this clone"
            )
    missing = [hook for hook in HOOKS if not (repo / HOOKS_PATH / hook).is_file()
               or not os.access(repo / HOOKS_PATH / hook, os.X_OK)]  # git silently skips a hook it cannot run
    if configured == HOOKS_PATH and missing:
        problems.append(f"the commit hooks {missing} are missing from {HOOKS_PATH}/ or cannot be run")
    if problems:  # a git error or a hooks path can hold a configured term: withhold before showing
        shown = [confidentiality.withhold(p, terms) if terms else confidentiality.safe_message(p, repo) for p in problems]
        raise RunCommandError("startup checks failed:\n" + "\n".join(f"* {p}" for p in shown))
    return terms


def scan_coverage(repo: Path) -> str:
    """In words, what the confidentiality scan searched for (printed by the CLI after a run)."""
    try:
        terms = confidentiality.load_terms(Path(repo) / confidentiality.LOCAL_TERMS)
    except confidentiality.ConfidentialityError:
        return "the confidentiality scan's terms could not be read"
    if not terms:
        return "the confidentiality scan used the generic patterns only (no private terms configured)"
    return f"the confidentiality scan used {len(terms)} private term(s) and the generic patterns"


# The order of the checks `judged_run` makes before any model is built (P6-C02d pinned decision 1). Each is a
# refusal that names what failed. "run" marks the checks only `wmj run` makes; `wmj verify` makes the others.
CHECK_ORDER = (
    ("startup gates: the full confidentiality scan and the hooks switched on (NF-4)", "both"),
    ("no maths-library override in the environment (ADR-002 rule 1)", "both"),
    ("the pre-registration certified: the freeze, the four files byte-equal, the order (models ADR-M5)", "both"),
    ("this machine is the recipe's reference_environment (ADR-002 rule 1)", "run"),
    ("at least one private confidentiality term loaded (NF-4)", "run"),
    # the code lock reads git and the files' bytes and runs nothing, so it comes before the loaded-code check, which
    # imports every module git tracks (review of P6-C02d, pass 2, 2A-1)
    ("the code lock: nothing uncommitted or untracked under src/, pyproject.toml, requirements.lock", "run"),
    # before importing anything it refuses every untracked path under src/wmj/ but a real byte-code cache and the
    # private terms file: verify has no code lock (review of P6-C02d, passes 3 and 4)
    ("the code Python loaded is this checkout's: nothing untracked under src/wmj/, wmj from its src/wmj/, no module "
     "from elsewhere in it", "both"),
    ("the freeze commit witnessed on origin", "run"),
    ("the output folder usable", "both"),
    ("prereg/thresholds.json: one JSON object, no key repeated, usable for every world", "both"),
    ("every measurement definition and training constant equals the code (ADR-003 'Freeze integrity')", "both"),
    ("the recipe names exactly two unrigged models, the pair MU-5's accuracy match compares (models ADR-M3)", "both"),
    # the roster: the wmj.models modules git tracks, imported by name, never a folder walk (pass 4, Rule 1)
    ("every model the recipe names as unrigged is in the roster", "both"),
)
# ... and once every model of a world is built, before any rollout: the unrigged models are exactly the recipe's.


class RepeatedKeyError(ValueError):
    """A JSON object names the same key twice: a later copy would silently replace the one that was checked."""

    def __init__(self, keys: list[str]) -> None:
        super().__init__(f"a key appears twice: {keys}")
        self.keys = keys


def judged_run(repo: Path, out_dir: Path, *, now: int | None = None, gated: bool = False,
               command: str = "run", notes: list[str] | None = None) -> Path:
    """The whole run: the checks in `CHECK_ORDER`, then every model, then `out_dir` written. Returns `out_dir`.

    `gated=True` says the caller has just run `startup_gates` (as `verify` does), so they are not repeated.
    `command="verify"` is `wmj verify`'s fresh run: it skips the checks marked "run" in `CHECK_ORDER` (a reader
    has no private terms and may be on another machine; verify compares the code itself, reporting §3). Where
    `wmj run` refuses a machine that is not the recipe's `reference_environment`, the verify run goes on and adds
    to `notes` one line naming each field that differs, with both values (TC-NF1-11)."""
    if command not in ("run", "verify"):
        raise RunCommandError(f"judged_run is for `wmj run` or `wmj verify`, not {command!r}")
    repo = Path(repo)
    if not gated:
        startup_gates(repo)
    try:
        freeze_integrity.check_environment_overrides()
    except freeze_integrity.FreezeIntegrityError as error:
        raise RunCommandError(str(error)) from error
    certified = certify_prereg(repo, [], run_timestamp=int(time.time()) if now is None else now)
    recipe, prediction = certified.text("recipe.md"), certified.text("prediction.md")
    fingerprint = runtime_fingerprint()
    try:
        if command == "verify":
            note = _reference_note(recipe, fingerprint)
            if notes is not None:
                notes.append(note)
        if command == "run":
            freeze_integrity.check_reference_environment(recipe, fingerprint)
            freeze_integrity.check_private_terms(confidentiality.load_terms(repo / confidentiality.LOCAL_TERMS))
        if command == "run":  # first: it runs no code, so a stray file is refused before anything imports it
            freeze_integrity.check_code_lock(repo)
        freeze_integrity.check_loaded_code(repo)  # both commands: the code running is this checkout's
        if command == "run":
            freeze_integrity.check_freeze_witnessed(repo, certified.freeze_sha)
        commit = freeze_integrity.code_commit(repo)
        changed = freeze_integrity.changed_since_freeze(repo, certified.freeze_sha, commit)
    except (freeze_integrity.FreezeIntegrityError, confidentiality.ConfidentialityError) as error:
        raise RunCommandError(confidentiality.safe_message(str(error), repo)) from error
    check_out_dir(out_dir)  # a folder in the way is refused now, not after the whole run
    try:
        thresholds = json.loads(certified.text("thresholds.json"), object_pairs_hook=_no_repeats)
    except RepeatedKeyError as error:
        raise RunCommandError(
            f"{THRESHOLDS_FILE} repeats the key(s) {', '.join(repr(k) for k in error.keys)}: JSON keeps only the last "
            "copy, so a later line would silently replace the value that was checked"
        ) from error
    except (ValueError, RecursionError) as error:
        raise RunCommandError(f"{THRESHOLDS_FILE} is not valid JSON: {error}") from error
    if type(thresholds) is not dict:
        raise RunCommandError(f"{THRESHOLDS_FILE} must hold one JSON object of thresholds")
    for world_name, world in sorted(trials.WORLDS.items()):  # a thresholds file the run cannot use is a refusal
        try:
            trials.judge_thresholds(thresholds, world_name, world.scale)
        except (trials.TrialsError, WmjError) as error:
            raise RunCommandError(f"{THRESHOLDS_FILE} cannot be used: {error}") from error
    seed = parse_run_seed(recipe)
    margin = parse_matching_margin(recipe)
    config = RunConfig(run_seed=seed, recipe=parse_training_recipe(recipe), thresholds=thresholds)
    try:
        freeze_integrity.check_measurement_definitions(recipe, config)
        unrigged = freeze_integrity.parse_unrigged_models(recipe)
        if len(unrigged) != 2:  # MU-5 is a fixed pairwise comparison between the two named models (models ADR-M3)
            raise RunCommandError(
                f"the recipe's {freeze_integrity.UNRIGGED_KEY} names {list(unrigged)}: MU-5's accuracy match "
                "compares exactly two unrigged models, so the recipe must name exactly two (models ADR-M3)"
            )
        # the model modules git tracks, imported by name: finding the models never walks a folder here, so a file
        # nobody committed is never found (review of P6-C02d, pass 4, Rule 1); the run gets this same roster
        roster = trials.roster_of(freeze_integrity.model_modules(repo))
        freeze_integrity.check_roster_names(unrigged, roster)
    except freeze_integrity.FreezeIntegrityError as error:
        raise RunCommandError(str(error)) from error
    meta = {"seed": seed, "platform": platform_name(), "prereg_commit": certified.freeze_sha,
            "thresholds_file": THRESHOLDS_FILE}

    entries = freeze_integrity.without_section(recipe)  # the unrigged_models line is not itself an entry

    def admit(name: str, flags: dict) -> None:  # stage 2: before this model is run, never after
        check_model_entry(entries, prediction, _Entry(name, flags["is_baseline"], flags["is_fixture"]))

    def admit_roster(flags: dict) -> None:  # every model built, nothing rolled out yet
        try:
            freeze_integrity.check_built_roster(unrigged, flags)
        except freeze_integrity.FreezeIntegrityError as error:
            raise RunCommandError(str(error)) from error

    result = trials.run_trials(config, meta, models=roster, admit=admit, admit_roster=admit_roster)
    provenance = {"code_commit": commit, "changed_since_freeze": changed,
                  "environment_overrides_refused": list(freeze_integrity.OVERRIDES_REFUSED)}
    matches = accuracy_match(result.envelopes, unrigged, margin)  # after every verdict exists; never a refusal
    write_run(result.envelopes, result.baseline_names, Path(out_dir), margin, fingerprint, provenance=provenance,
              accuracy_match=matches)
    return Path(out_dir)


def _reference_note(recipe: str, fingerprint: dict) -> str:
    """For `wmj verify`: how this machine compares with the recipe's `reference_environment`, in one line."""
    recorded = freeze_integrity.parse_reference_environment(recipe)
    differing = freeze_integrity.reference_differences(recorded, fingerprint)
    if not differing:
        return (f"checked: this machine is the recipe's {freeze_integrity.REFERENCE_KEY} in all five fields "
                f"({', '.join(freeze_integrity.REFERENCE_FIELDS)})")
    detail = "; ".join(f"'{field}': the recipe has {recorded[field]!r}, this machine {fingerprint.get(field)!r}"
                       for field in differing)
    return (f"note: this machine is not the recipe's {freeze_integrity.REFERENCE_KEY} ({detail}). The published run "
            "was made on the reference set-up and identical bytes are promised only there, so any difference above "
            "may be why; verify never refuses for this (cross-cutting ADR-002 rule 1)")


def accuracy_match(envelopes: list[dict], unrigged: tuple[str, ...], margin: float) -> list[dict]:
    """MU-5's accuracy match, one cell per (world, task, region, baseline) (models ADR-M3; TC-MU5-01, TC-MU5-06).

    In plain words: for each world, each (task, region) entry of the two unrigged models' skill blocks, and each of
    the two baselines the skill block compares against (`persistence`, then `linear`), the cell records both
    models' one-step skill, read unchanged from their verdicts, and the difference between them. The difference is
    **signed**: the first model of the pair minus the second, the pair in the recipe's `unrigged_models` order
    (sorted by name, `freeze_integrity.parse_unrigged_models`). `matched` is the one pre-registered test,
    `harness.prereg.within_matching_margin` (strictly less than the margin, either way round), asked here and
    nowhere else in the harness. Worlds come in sorted order, (task, region) pairs in sorted order within a world,
    and the baselines in the skill block's own order, so the record is the same on every run of the same verdicts.

    A cell that is not matched is recorded like any other: nothing is refused and nothing is re-run. Only a run
    whose verdicts cannot be read as the pair (one missing, a fixture, two models judged on different tasks or
    regions) is an `AccuracyMatchError`: a fault in the run, never a judgment."""
    if len(unrigged) != 2 or len(set(unrigged)) != 2:
        raise AccuracyMatchError(f"MU-5 compares exactly two different unrigged models, got {list(unrigged)}")
    first, second = unrigged
    worlds: dict[str, dict[str, list[dict]]] = {}
    for env in envelopes:
        worlds.setdefault(env["verdict"]["world"], {}).setdefault(env["model_name"], []).append(env)
    cells = []
    for world in sorted(worlds):
        skills = []
        for name in (first, second):
            found = worlds[world].get(name, [])
            if len(found) != 1:
                raise AccuracyMatchError(f"world {world!r}: unrigged model {name!r} has {len(found)} envelopes, not one")
            if found[0]["is_fixture"]:
                raise AccuracyMatchError(f"world {world!r}: {name!r} is a fixture; MU-5 compares the unrigged models")
            skills.append({(e["task"], e["region"]): e for e in found[0]["verdict"]["skill"]["per_task_region"]})
        if set(skills[0]) != set(skills[1]):
            raise AccuracyMatchError(
                f"world {world!r}: {first!r} and {second!r} were judged on different (task, region) pairs, so their "
                "skill cannot be compared cell by cell"
            )
        for task, region in sorted(skills[0]):
            for baseline in trials.BASELINES:
                skill_a = skills[0][(task, region)][f"vs_{baseline}"]
                skill_b = skills[1][(task, region)][f"vs_{baseline}"]
                cells.append({"world": world, "task": task, "region": region, "baseline": baseline,
                              "model_a": first, "skill_a": skill_a, "model_b": second, "skill_b": skill_b,
                              "difference": skill_a - skill_b,
                              "matched": within_matching_margin(skill_a, skill_b, margin=margin)})
    return cells


@dataclass(frozen=True)
class VerifyReport:
    """What `wmj verify` found. `identical` is true only when every compared file matches byte for byte and the
    code at the checkout is the code at the published `code_commit`; `lines` say, in plain words, what differs,
    what was set aside (with both values) and what was not compared."""

    identical: bool
    lines: tuple[str, ...]  # one finding per line; "differ: " lines are what makes a run not identical


CAPTIONS = "captions"
CHARTS = "charts"
PAGE = "results.html"
PNG = ".png"  # chart images: their encoding is not byte-reproducible (reporting §7), so their bytes are not compared
# The manifest fields set aside in the byte comparison, and reported instead (reporting ADR-R5): the machine
# description (identical bytes are promised only on the same CPU family and library build, backlog A29), and the
# commit that ran with the paths changed since the freeze (a reader verifies from the later commit that publishes
# the results; the code itself is checked instead, `freeze_integrity.code_differences`). Nothing else is set aside.
SET_ASIDE = (FINGERPRINT_KEY, "code_commit", "changed_since_freeze")
CODE_BLOCK = (CODE_RECORD_BEGIN.encode("utf-8"), CODE_RECORD_END.encode("utf-8"))


def _published(repo: Path) -> Path:
    """The published folder, checked before the run so a broken or incomplete one is refused before any work.

    It must hold every part `compare_runs` compares (reporting ADR-R5's publication layout): `verdicts/`,
    `run-manifest.json`, `results.html`, `captions/` and `charts/`; the manifest must be one the writer could have
    written, and every file must be readable."""
    published = repo / PUBLISHED_DIR
    if not (published / VERDICTS).is_dir() or not (published / MANIFEST).is_file():
        raise RunCommandError(
            f"nothing to verify against: {PUBLISHED_DIR}/{VERDICTS}/ and {PUBLISHED_DIR}/{MANIFEST} hold the "
            "published run, and they are committed only after the real run (P6-C03)"
        )
    missing = [f"{PUBLISHED_DIR}/{name}/" for name in (CAPTIONS, CHARTS) if not (published / name).is_dir()]
    if (published / PAGE).is_symlink() or not (published / PAGE).is_file():
        missing.insert(0, f"{PUBLISHED_DIR}/{PAGE} (a plain file)")
    if missing:
        raise RunCommandError(
            f"the published run is incomplete: {', '.join(missing)} missing. A published run holds its verdicts, its "
            f"manifest, {PAGE}, {CAPTIONS}/ and {CHARTS}/, all copied from the run's out/ (reporting ADR-R5), and "
            "wmj verify compares every one of them"
        )
    _manifest_parts(published / MANIFEST)  # every check compare_runs will make of the manifest, made now
    _bytes(published / PAGE)
    for name in (VERDICTS, CAPTIONS, CHARTS):  # and every published file can be read, before the run
        for entry in (published / name).iterdir():
            if entry.is_file():
                _bytes(entry)
    return published


def _no_repeats(pairs: list) -> dict:
    """A JSON object hook that refuses a key named twice (`RepeatedKeyError`, a `ValueError`), at any depth."""
    keys = [key for key, _value in pairs]
    if len(set(keys)) != len(keys):
        raise RepeatedKeyError(sorted({k for k in keys if keys.count(k) > 1}))
    return dict(pairs)


def _read_manifest(path: Path) -> tuple[dict, bytes]:
    """A run manifest as data, and its bytes. A file that is not one plain JSON object is refused in words."""
    try:
        data = path.read_bytes()
        parsed = json.loads(data.decode("utf-8"), object_pairs_hook=_no_repeats)
    except (OSError, ValueError, RecursionError) as error:  # bad UTF-8, bad JSON, a repeated key, absurd nesting
        raise RunCommandError(f"{path} is not a readable run manifest: {error}") from error
    if type(parsed) is not dict:
        raise RunCommandError(f"{path} is not a run manifest (one JSON object)")
    return parsed, data


def _manifest_parts(path: Path) -> tuple[bytes, dict, bool]:
    """The manifest without its set-aside fields (`SET_ASIDE`), in canonical form; those fields as recorded (a
    field that is absent is left out); and whether the file's own bytes are already canonical (the writer only ever
    writes canonical bytes)."""
    data, raw = _read_manifest(path)
    try:
        canonical = raw == canonical_serialize(data)
        set_aside = {key: data.pop(key) for key in SET_ASIDE if key in data}
        return canonical_serialize(data), set_aside, canonical
    except (WmjError, RecursionError) as error:  # NaN, Infinity, or nesting too deep to write back
        raise RunCommandError(f"{path} is not a run manifest the writer could have written: {error}") from error


def _bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise RunCommandError(f"cannot read {path}: {error}") from error


def _entries(folder: Path, lines: list) -> dict[str, Path]:
    """The plain files in `folder`. Anything else there (a folder, a link) is named as a difference."""
    files = {}
    for entry in sorted(folder.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            lines.append(f"differ: {folder.parent.name}/{folder.name}/{entry.name} is not a plain file")
        else:
            files[entry.name] = entry
    return files


def _compare_folder(name: str, fresh: Path, published: Path, lines: list) -> tuple[int, int]:
    """One folder of the run, file by file: a file in one set and not the other is named, and every file present
    in both is compared byte for byte, except PNG charts (`PNG`), whose presence alone is compared. Returns how
    many files were compared byte for byte and how many PNGs were not."""
    fresh_files, published_files = _entries(fresh / name, lines), _entries(published / name, lines)
    for missing in sorted(set(published_files) - set(fresh_files)):
        lines.append(f"differ: {name}/{missing} is published but this run did not produce it")
    for extra in sorted(set(fresh_files) - set(published_files)):
        lines.append(f"differ: {name}/{extra} was produced but is not published")
    compared = not_compared = 0
    for file in sorted(set(fresh_files) & set(published_files)):
        if name == CHARTS and file.endswith(PNG):
            not_compared += 1
            continue
        compared += 1
        if _bytes(fresh_files[file]) != _bytes(published_files[file]):
            lines.append(f"differ: {name}/{file} is not byte-identical to the published copy")
    return compared, not_compared


def _split_page(data: bytes) -> tuple[bytes, bytes] | str:
    """The results page with the bytes between its code-record markers taken out (the markers stay), and those
    bytes; or, if the page does not hold exactly one begin marker followed by exactly one end marker, what is wrong.

    Only the code-record block is set aside (reporting ADR-R5): everything outside it, and the two markers
    themselves, are compared. A page whose markers are missing, repeated or out of order is never set aside
    partly: it is a difference."""
    begin, end = CODE_BLOCK
    counts = (data.count(begin), data.count(end))
    if counts != (1, 1):
        return (f"holds {counts[0]} code-record begin marker(s) and {counts[1]} end marker(s), not exactly one of "
                "each")
    start, stop = data.index(begin) + len(begin), data.index(end)
    if stop < start:
        return "has its code-record end marker before its begin marker"
    return data[:start] + data[stop:], data[start:stop]


def _compare_page(fresh: Path, published: Path, lines: list, notes: list, recorded: dict) -> None:
    """`results.html`, byte for byte, with only its code-record block set aside against this run's page, exactly
    by its markers; the published block itself is checked against the published manifest (`_check_code_block`).
    `recorded` is the published manifest's set-aside fields, as `_manifest_parts` returns them."""
    parts = {}
    for label, folder in (("the published", published), ("this run's", fresh)):
        split = _split_page(_bytes(folder / PAGE))
        if isinstance(split, str):
            lines.append(f"differ: {label} {PAGE} {split}, so its code-record block cannot be set aside exactly "
                         f"({CODE_RECORD_BEGIN} ... {CODE_RECORD_END})")
        parts[label] = split
    published_parts, fresh_parts = parts["the published"], parts["this run's"]
    if not isinstance(published_parts, str):
        _check_code_block(published_parts[1], recorded, lines, notes)
    if isinstance(published_parts, str) or isinstance(fresh_parts, str):
        return
    if published_parts[0] != fresh_parts[0]:
        lines.append(f"differ: {PAGE} is not byte-identical to the published copy outside its code-record block")
    notes.append(f"set aside: the code-record block of {PAGE}, between {CODE_RECORD_BEGIN} and {CODE_RECORD_END} "
                 "(it prints code_commit and changed_since_freeze), against this run's page only: "
                 + ("the same in both" if published_parts[1] == fresh_parts[1] else
                    "not the same in both, as expected when verifying from a later commit"))


def _check_code_block(block: bytes, recorded: dict, lines: list, notes: list) -> None:
    """The published page's code-record block must be, byte for byte, what the page prints for the published
    manifest's `code_commit` and `changed_since_freeze` (`page.code_record_block`, the function the page itself
    uses). Set aside against the fresh run, the block is otherwise never taken on trust: an edit there, false text
    or markup that hides or rewrites the page (a `<style>`, a `<script>`), is a difference."""
    commit, changed = recorded.get("code_commit"), recorded.get("changed_since_freeze")
    try:
        if type(changed) is not list:
            raise RunCommandError("changed_since_freeze is not a list of paths")
        expected = code_record_block(CodeRecord(commit, tuple(changed))).encode("utf-8")
    except (WmjError, UnicodeError) as error:  # UnicodeError: text no page could print (a lone surrogate, B2-3)
        lines.append(f"differ: the code-record block of {PAGE} cannot be checked against the published manifest: its "
                     f"code_commit {commit!r} and changed_since_freeze {changed!r} are not a code record the page "
                     f"could print ({error})")
        return
    if block != expected:
        lines.append(f"differ: the code-record block of {PAGE} is not what the published manifest's code_commit and "
                     "changed_since_freeze print, byte for byte: it was changed by hand (its text, or markup such as "
                     "a style or a script); the block is set aside only against this run's page, never against its "
                     "own manifest")
    else:
        notes.append(f"checked: the code-record block of {PAGE} is, byte for byte, what the published manifest's "
                     "code_commit and changed_since_freeze print")


def _check_code(repo: Path, published: dict, lines: list, notes: list) -> None:
    """The code check that replaces the byte comparison of `code_commit` and `changed_since_freeze`.

    The code at the checkout must be the code at the published `code_commit`
    (`freeze_integrity.code_differences`), and the published `changed_since_freeze` must be what git says changed
    under the locked paths between the published freeze commit (`prereg_commit`, itself a full commit id or a
    difference, never handed to git otherwise) and that `code_commit`: set
    aside in the byte comparison, the list is still never taken on trust (an edit could otherwise hide a change
    made after the freeze). Every problem is a difference, never a note."""
    commit = published.get("code_commit")
    problems = freeze_integrity.code_differences(repo, commit)
    for problem in problems:
        lines.append(f"differ: the code at this checkout is not the code that made the published run: {problem}")
    if problems:
        return
    notes.append(f"checked: the code under src/, pyproject.toml and requirements.lock at this checkout is, byte for "
                 f"byte, the code at the published code_commit {commit}")
    freeze = published.get("prereg_commit")
    if type(freeze) is not str or not freeze_integrity._FULL_COMMIT.fullmatch(freeze):
        # read from a file anyone can edit: handed to git only if it is a full commit id, the rule code_commit obeys
        # (`--output=<path>` would be an option to `git diff`; review of P6-C02d, pass 2, B2-2)
        lines.append(f"differ: the published prereg_commit {freeze!r} is not a full commit id, so the published "
                     "changed_since_freeze cannot be checked against git")
        return
    try:
        expected = freeze_integrity.changed_since_freeze(repo, freeze, commit)
    except WmjError as error:
        lines.append(f"differ: the published changed_since_freeze cannot be checked against git: {error}")
        return
    if published.get("changed_since_freeze") != expected:
        lines.append(f"differ: the published changed_since_freeze {published.get('changed_since_freeze')!r} is not "
                     f"what git says changed between the freeze commit and code_commit {commit}: {expected!r}")


def compare_runs(fresh: Path, published: Path, repo: Path, *, notes: tuple[str, ...] | list[str] = ()) -> VerifyReport:
    """Compare a fresh `out/` with the published copies, and the code at `repo` with the published code.

    In plain words, what is compared, byte for byte: every verdict file; the run manifest, all but its three
    set-aside fields (`SET_ASIDE`); `results.html`, all but its code-record block (`_split_page`); every caption
    file; every SVG chart (and any other file in `charts/`). PNG charts are not compared byte for byte, only
    whether each is there. A file in one set and not the other is named. Set aside, and reported with both values:
    the machine description, `code_commit`, `changed_since_freeze` and the page's code-record block. Instead of
    those, the code at `repo` is checked against the published `code_commit` (`_check_code`), and the published
    code-record block against the published manifest (`_check_code_block`). `notes` are added as
    they are (`wmj verify` passes how this machine differs from the recipe's `reference_environment`)."""
    lines: list[str] = []
    reported: list[str] = []
    n_verdicts, _ = _compare_folder(VERDICTS, fresh, published, lines)
    fresh_manifest, fresh_aside, _ = _manifest_parts(fresh / MANIFEST)
    published_manifest, published_aside, canonical = _manifest_parts(published / MANIFEST)
    if not canonical:
        lines.append(f"differ: {MANIFEST} is not in the form the writer writes (its bytes were changed by hand)")
    if fresh_manifest != published_manifest:
        fresh_data, published_data = json.loads(fresh_manifest), json.loads(published_manifest)
        keys = sorted(k for k in set(fresh_data) | set(published_data) if fresh_data.get(k, ...) != published_data.get(k, ...))
        # a key no terminal can print (a lone surrogate) is named escaped (review of P6-C02d, pass 5, 5B-1)
        printable = (key.encode("utf-8", "backslashreplace").decode("utf-8") for key in keys)
        lines.append(f"differ: {MANIFEST} in {', '.join(printable)} (everything but the set-aside fields is compared: "
                     "seed, platform, freeze commit, thresholds file, library versions, the overrides refused and "
                     "accuracy_match)")
    _compare_page(fresh, published, lines, reported, published_aside)
    n_captions, _ = _compare_folder(CAPTIONS, fresh, published, lines)
    n_charts, n_png = _compare_folder(CHARTS, fresh, published, lines)
    for key in ("code_commit", "changed_since_freeze"):
        reported.append(f"set aside: {key} in {MANIFEST}: published {published_aside.get(key, '(absent)')!r}, this run "
                        f"{fresh_aside.get(key, '(absent)')!r}")
    if fresh_aside.get(FINGERPRINT_KEY) != published_aside.get(FINGERPRINT_KEY):
        reported.append(
            "note: this machine is described differently from the one that made the published run (the runtime "
            "fingerprint). Identical bytes are promised only on the same CPU family and library build; "
            "if anything above differs, that may be why."
        )
    else:
        reported.append(f"set aside: the machine description ({FINGERPRINT_KEY}) in {MANIFEST}: the same in both")
    published_data, _raw = _read_manifest(published / MANIFEST)
    _check_code(repo, published_data, lines, reported)
    # review of P6-C02d, pass 3, 3B-1 (owner decision: disclose): the page shows the PNGs, so say so plainly
    reported.append(f"not compared: the {n_png} PNG charts, byte for byte (PNG encoding is not byte-reproducible, "
                    f"reporting §7): the pictures {PAGE} shows are these PNGs, checked for presence only; their SVG "
                    "twins (the same charts, written by the same code) were compared byte for byte")
    same = not lines
    if same:
        lines.insert(0, f"identical: all {n_verdicts} verdict files, the run manifest, {PAGE}, all {n_captions} caption "
                        f"files and all {n_charts} SVG charts match the published copies byte for byte, and the code at "
                        "this checkout is the code that made the published run. Set aside, each reported below: the "
                        "manifest's machine description, code_commit and changed_since_freeze, and the code-record "
                        f"block of {PAGE} against this run (it is checked against the published manifest instead). "
                        f"Not compared: the PNG charts, which are the pictures {PAGE} shows (checked for presence "
                        "only; their SVG twins were compared)")
    return VerifyReport(same, tuple(lines + reported + list(notes)))


def verify(repo: Path, *, now: int | None = None, gated: bool = False) -> VerifyReport:
    """`wmj verify`: run again into a temporary folder and compare with `published/` (`compare_runs`).

    The run refuses the same maths-library overrides as `wmj run` and never refuses on the machine: how this
    machine differs from the recipe's `reference_environment` is reported beside the comparison.
    `gated=True` says the caller has just run `startup_gates` (the CLI does, to report them), so not again."""
    repo = Path(repo)
    if not gated:
        startup_gates(repo)
    published = _published(repo)
    scratch = Path(tempfile.mkdtemp(prefix="wmj-verify-"))
    notes: list[str] = []
    try:
        fresh = judged_run(repo, scratch / OUT_DIR, now=now, gated=True, command="verify", notes=notes)
        return compare_runs(fresh, published, repo, notes=notes)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
