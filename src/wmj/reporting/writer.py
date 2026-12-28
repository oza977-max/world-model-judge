"""wmj.reporting.writer — the one writer of the `out/` folder (reporting ADR-R5; cross-cutting ADR-002 rule 4).

In plain words: `wmj run` hands over every model's envelope for every world, and this module writes the whole
results folder:
- one verdict file per model and world;
- the run manifest;
- every chart and its caption;
- the results page.

Nothing else in the project writes there (design-review-008 C8). It works in three steps:
1. **Check everything first.** Each verdict goes back through the judge's own door, so a record the judge
   would refuse is refused here too (`VerdictSchemaError`, reporting §7). Each envelope must carry exactly
   its six parts (judge §5's five plus `action_response`, MU-3). The run's four `meta` fields must be the same in every envelope.
2. **Write into a fresh staging folder** beside `out/`.
3. **Move it into place**, only once every file is written. If anything fails part-way, the staging folder,
   which this module itself created and filled, is removed. A failed run leaves no `out/` that could be
   mistaken for a result.

The verdict files and the manifest go through the project's one canonical serializer
(`wmj.harness.serialize`; owner decision 2026-10-26: that single module is on reporting's import
allowlist), so `wmj verify` can compare them byte for byte. The manifest adds the exact numpy and
matplotlib versions, read here at write time (reporting §6), and the machine's runtime fingerprint the
harness hands over (backlog A29, A41 item 2).

`wmj run` also hands over MU-5's accuracy match (`accuracy_match`, P6-C02d): one cell per world, task, region and
baseline, with the two unrigged models' one-step skill, the difference and whether it is matched. This module
computes none of it. It checks that the record is exactly what the run's verdicts say (every cell present once,
each skill the verdict's own number, the difference and `matched` consistent with themselves), records it in
the manifest as handed in, prints it on the results page, and passes each world's cells to Chart 4, which marks
the cells that are not matched. An unmatched cell is written like any other: nothing is refused for it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from wmj.errors import WmjError
from wmj.harness.serialize import canonical_serialize
from wmj.judge.errors import VerdictIncompleteError
from wmj.judge.verdict import VERDICT_SCHEMA, Verdict
from wmj.reporting import page
from wmj.reporting.calibration_plot import render_calibration_chart
from wmj.reporting.comparison_table import render_comparison_chart
from wmj.reporting.envelope import ChartPaths, read_envelope
from wmj.reporting.exception_plot import render_exception_charts
from wmj.reporting.horizon_plot import render_horizon_charts

# the harness's envelope (judge §5) plus `action_response`, each model's MU-3 check result (owner decision
# 2026-10-26, code-review-004): it is written into the verdict file and printed on the page
ENVELOPE_KEYS = frozenset({"model_ref", "model_name", "is_fixture", "verdict", "meta", "action_response"})
ACTION_KEYS = frozenset({"action_blind", "n_probes", "n_responding", "largest_change", "tolerance"})
META_KEYS = frozenset({"seed", "platform", "prereg_commit", "thresholds_file"})  # judge §5: exactly four
# what `wmj run` records besides meta and the machine (P6-C02d): the commit that ran, the paths under the code lock
# changed since the freeze (ADR-003 "Freeze integrity" 1), and the environment overrides it refused (ADR-002 rule 1)
PROVENANCE_KEYS = frozenset({"code_commit", "changed_since_freeze", "environment_overrides_refused"})
_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
# MU-5's cells as `harness.run.accuracy_match` makes them (P6-C02d): exactly these fields, one cell per (world, task,
# region, baseline); the baselines are the skill block's two comparators
ACCURACY_KEYS = frozenset({"world", "task", "region", "baseline", "model_a", "skill_a", "model_b", "skill_b",
                           "difference", "matched"})
ACCURACY_BASELINES = ("persistence", "linear")
VERDICT_FIELDS = ("world", "skill", "error_vs_horizon", "calibration", "sharpness", "exceptions", "trials",
                  "climatology", "trust_horizons", "not_tested", "limitations")


class VerdictSchemaError(WmjError):
    """An envelope or its verdict does not match the judge's schema (reporting §7); nothing is written."""


class OutputFolderError(WmjError):
    """The output folder cannot be written as specified (it holds files, or a staging folder is in the way)."""


@dataclass(frozen=True)
class RunPaths:
    out_dir: Path
    verdicts: tuple[Path, ...]
    manifest: Path
    page: Path
    charts: tuple[ChartPaths, ...]


def _plain_data(value: object, path: str) -> None:
    """Only what JSON holds, exactly: no numpy values, tuples or other look-alikes that would print the same
    but are not the judge's plain form (review of P5-C04: a numpy number passed the door and failed later)."""
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float:
        return
    if type(value) is list:
        for i, item in enumerate(value):
            _plain_data(item, f"{path}[{i}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise VerdictSchemaError(f"{path} has a key that is not text: {key!r}")
            _plain_data(item, f"{path}.{key}")
        return
    raise VerdictSchemaError(f"{path} holds a {type(value).__name__}, which is not plain JSON data (judge §5)")


def _check_verdict(index: int, verdict: dict) -> None:
    _plain_data(verdict, f"envelope {index}: verdict")
    fields = dict(verdict)
    schema = fields.pop("schema", None)
    if schema != VERDICT_SCHEMA:
        raise VerdictSchemaError(f"envelope {index}: verdict schema must be {VERDICT_SCHEMA!r}, got {schema!r}")
    if set(fields) != set(VERDICT_FIELDS):
        raise VerdictSchemaError(f"envelope {index}: verdict fields must be exactly {sorted(VERDICT_FIELDS)} (JU-9)")
    try:
        rebuilt = Verdict(**fields).to_dict()
    except VerdictIncompleteError as error:
        raise VerdictSchemaError(f"envelope {index}: the judge's own check refuses this verdict: {error}") from error
    if rebuilt != verdict:
        raise VerdictSchemaError(
            f"envelope {index}: the verdict is not in the judge's plain form (it would not be written back as given)"
        )


def _check_meta(index: int, meta: object) -> dict:
    if type(meta) is not dict or set(meta) != META_KEYS:
        raise VerdictSchemaError(f"envelope {index}: meta must have exactly {sorted(META_KEYS)} (judge §5)")
    if type(meta["seed"]) is not int:
        raise VerdictSchemaError(f"envelope {index}: meta seed must be a whole number, got {meta['seed']!r}")
    for key in ("platform", "prereg_commit", "thresholds_file"):
        if type(meta[key]) is not str or not meta[key].strip():
            raise VerdictSchemaError(f"envelope {index}: meta {key} must be non-empty text, got {meta[key]!r}")
    return meta


def _check_action(index: int, result: object) -> None:
    """The MU-3 result as `harness.action_response.ActionResponseResult` gives it, consistent with itself."""
    if type(result) is not dict or set(result) != ACTION_KEYS:
        raise VerdictSchemaError(f"envelope {index}: action_response must have exactly {sorted(ACTION_KEYS)} (MU-3)")
    blind, n, k, largest, tol = (result[key] for key in ("action_blind", "n_probes", "n_responding", "largest_change", "tolerance"))
    numbers_ok = all(type(v) is float and math.isfinite(v) for v in (largest, tol)) and largest >= 0 and tol > 0
    counts_ok = type(n) is int and type(k) is int and 1 <= n and 0 <= k <= n
    if type(blind) is not bool or not numbers_ok or not counts_ok:
        raise VerdictSchemaError(f"envelope {index}: action_response values are not a valid MU-3 result: {result!r}")
    if blind != (k == 0) or (k == 0) != (largest <= tol):
        raise VerdictSchemaError(f"envelope {index}: action_response contradicts itself (blind, responding count and "
                                 f"largest change must agree): {result!r}")


def check_run(envelopes: object, baseline_names: object) -> dict[str, list[dict]]:
    """Every envelope checked, grouped by world in the order given; refuses anything that would mislead."""
    if not isinstance(envelopes, list) or not envelopes:
        raise VerdictSchemaError("write_run needs the envelope of every model on every world (reporting §5)")
    if not isinstance(baseline_names, (set, frozenset)) or not all(type(n) is str for n in baseline_names):
        raise VerdictSchemaError("baseline_names must be a set of model names")
    worlds: dict[str, list[dict]] = {}
    meta = None
    for index, env in enumerate(envelopes):
        if not isinstance(env, dict) or set(env) != ENVELOPE_KEYS:
            raise VerdictSchemaError(f"envelope {index} must have exactly {sorted(ENVELOPE_KEYS)} (judge §5)")
        if type(env["model_ref"]) is not str or not env["model_ref"].strip():
            raise VerdictSchemaError(f"envelope {index}: model_ref must be non-empty text")
        try:
            read = read_envelope(env)
        except ValueError as error:
            raise VerdictSchemaError(f"envelope {index}: {error}") from error
        _check_verdict(index, env["verdict"])
        _check_action(index, env["action_response"])
        this_meta = _check_meta(index, env["meta"])
        if meta is None:
            meta = this_meta
        elif this_meta != meta:
            raise VerdictSchemaError(f"envelope {index}: meta differs from the first envelope's; one run has one meta")
        worlds.setdefault(read.world, []).append(env)
    stems = [f"{world}-{e['model_name']}" for world, group in worlds.items() for e in group]
    for world, group in worlds.items():
        names = [e["model_name"] for e in group]
        if len(set(names)) != len(names):
            raise VerdictSchemaError(f"world {world!r}: a model appears twice")
        missing = sorted(set(baseline_names) - set(names))
        if missing:
            raise VerdictSchemaError(f"world {world!r}: baseline(s) {missing} have no envelope (Chart 2 draws them)")
    folded = [stem.lower() for stem in stems]  # a case-insensitive file system makes "Direct" and "direct" one file
    if len(set(folded)) != len(folded):  # world "a" + model "b-c" and world "a-b" + model "c" share every file name
        clash = sorted({s for s in stems if folded.count(s.lower()) > 1})
        raise VerdictSchemaError(f"two (world, model) pairs make the same file names {clash}; rename one")
    return worlds


def manifest(envelopes: list[dict], fingerprint: dict, provenance: dict, accuracy_match: list[dict]) -> dict:
    """The run manifest: `meta`'s four fields, the exact numpy and matplotlib versions (reporting §6), the
    machine's runtime fingerprint (backlog A29; owner decision 2026-10-26: here, not in each envelope's meta),
    the provenance record (`code_commit`, `changed_since_freeze`, `environment_overrides_refused`; P6-C02d) and
    MU-5's `accuracy_match`, as handed in (P6-C02d, TC-MU5-01).
    On another CPU family or library build the fingerprint differs, which is what explains different bytes."""
    versions = {"numpy": version("numpy"), "matplotlib": version("matplotlib")}
    return {**envelopes[0]["meta"], "package_versions": versions, "runtime_fingerprint": fingerprint, **provenance,
            "accuracy_match": accuracy_match}


def check_provenance(provenance: object) -> dict:
    """The provenance record, refused unless it is exactly its three fields in their exact forms."""
    if type(provenance) is not dict or set(provenance) != PROVENANCE_KEYS:
        raise VerdictSchemaError(f"the provenance record must be exactly {sorted(PROVENANCE_KEYS)} (P6-C02d)")
    commit, changed, refused = (provenance[k] for k in ("code_commit", "changed_since_freeze",
                                                         "environment_overrides_refused"))
    if type(commit) is not str or not _COMMIT.fullmatch(commit):
        raise VerdictSchemaError(f"code_commit must be a full commit id, got {commit!r}")
    if type(changed) is not list or not all(type(p) is str and p for p in changed) or changed != sorted(set(changed)):
        raise VerdictSchemaError(f"changed_since_freeze must be a sorted list of distinct paths, got {changed!r}")
    if type(refused) is not list or not refused or not all(type(r) is str and r for r in refused):
        raise VerdictSchemaError(f"environment_overrides_refused must name the overrides checked, got {refused!r}")
    return provenance


def _finite_float(value: object) -> bool:
    return type(value) is float and math.isfinite(value)


def check_accuracy_match(accuracy_match: object, worlds: dict[str, list[dict]], margin: float) -> list[dict]:
    """MU-5's record, refused unless it is exactly what the run's verdicts say (P6-C02d; TC-MU5-01, TC-MU5-06).

    It decides nothing: it checks that the two models' skill blocks cover the same (task, region) cells on every
    world (review of P6-C02d, pass 3, A3-2); that every (world, task, region, baseline) of those blocks has exactly
    one cell; that each cell's two skills are the verdicts' own numbers; that its difference is the first skill
    minus the second; and that `matched` agrees with the strict margin it reports (as a MU-3 result must add up,
    `_check_action`). A record that disagrees with itself or with the verdicts is refused, never printed."""
    if type(accuracy_match) is not list or not accuracy_match:
        raise VerdictSchemaError("accuracy_match must be the list of MU-5 cells, one per (world, task, region, "
                                 "baseline) (P6-C02d)")
    pairs, seen = set(), set()
    for i, cell in enumerate(accuracy_match):
        if type(cell) is not dict or set(cell) != ACCURACY_KEYS:
            raise VerdictSchemaError(f"accuracy_match cell {i} must have exactly {sorted(ACCURACY_KEYS)} (P6-C02d)")
        for key in ("world", "task", "region", "model_a", "model_b"):
            if type(cell[key]) is not str or not cell[key].strip():
                raise VerdictSchemaError(f"accuracy_match cell {i}: {key} must be non-empty text, got {cell[key]!r}")
        if cell["baseline"] not in ACCURACY_BASELINES:
            raise VerdictSchemaError(f"accuracy_match cell {i}: baseline must be one of {list(ACCURACY_BASELINES)}, "
                                     f"got {cell['baseline']!r}")
        for key in ("skill_a", "skill_b", "difference"):
            if not _finite_float(cell[key]):
                raise VerdictSchemaError(f"accuracy_match cell {i}: {key} must be a finite number, got {cell[key]!r}")
        if type(cell["matched"]) is not bool:
            raise VerdictSchemaError(f"accuracy_match cell {i}: matched must be true or false, got {cell['matched']!r}")
        key = (cell["world"], cell["task"], cell["region"], cell["baseline"])
        if key in seen:
            raise VerdictSchemaError(f"accuracy_match names the cell {key} twice")
        seen.add(key)
        pairs.add((cell["model_a"], cell["model_b"]))
    if len(pairs) != 1:
        raise VerdictSchemaError(f"accuracy_match must compare one pair of models throughout, got {sorted(pairs)}")
    pair = next(iter(pairs))
    if pair[0] == pair[1]:
        raise VerdictSchemaError(f"accuracy_match must compare two different models, got {list(pair)}")
    expected = {}
    for world, group in worlds.items():
        by_name = {e["model_name"]: e for e in group}
        skills = []
        for name in pair:
            if name not in by_name:
                raise VerdictSchemaError(f"accuracy_match compares {name!r}, which has no envelope on world {world!r}")
            if by_name[name]["is_fixture"]:
                raise VerdictSchemaError(f"accuracy_match compares {name!r}, a fixture; MU-5 is about the unrigged models")
            if name in ACCURACY_BASELINES:
                raise VerdictSchemaError(f"accuracy_match compares {name!r}, a baseline; MU-5 is about the unrigged models")
            skills.append({(e["task"], e["region"]): e for e in by_name[name]["verdict"]["skill"]["per_task_region"]})
        if set(skills[0]) != set(skills[1]):  # the expected cells come from both blocks, never the first alone
            raise VerdictSchemaError(
                f"accuracy_match: on world {world!r}, {pair[0]!r} and {pair[1]!r} were judged on different (task, "
                f"region) cells (only {pair[0]!r}: {sorted(set(skills[0]) - set(skills[1]))}; only {pair[1]!r}: "
                f"{sorted(set(skills[1]) - set(skills[0]))}), so their skill cannot be compared cell by cell"
            )
        for (task, region), entry in skills[0].items():
            for baseline in ACCURACY_BASELINES:
                other = skills[1].get((task, region))
                expected[(world, task, region, baseline)] = (entry[f"vs_{baseline}"],
                                                             None if other is None else other[f"vs_{baseline}"])
    missing, extra = sorted(set(expected) - seen), sorted(seen - set(expected))
    if missing or extra:
        raise VerdictSchemaError(f"accuracy_match does not cover the verdicts' cells: missing {missing}, extra {extra}")
    for cell in accuracy_match:
        key = (cell["world"], cell["task"], cell["region"], cell["baseline"])
        if (cell["skill_a"], cell["skill_b"]) != expected[key]:
            raise VerdictSchemaError(f"accuracy_match cell {key}: the skills are not the numbers in the two verdicts")
        if cell["difference"] != cell["skill_a"] - cell["skill_b"]:
            raise VerdictSchemaError(f"accuracy_match cell {key}: the difference is not skill_a minus skill_b")
        if cell["matched"] != (abs(cell["difference"]) < margin):
            raise VerdictSchemaError(f"accuracy_match cell {key}: matched={cell['matched']} contradicts its difference "
                                     f"{cell['difference']!r} against the strict margin {margin!r}")
    return accuracy_match


def _accuracy_record(accuracy_match: list[dict], margin: float) -> page.AccuracyRecord:
    first = accuracy_match[0]
    cells = tuple(page.AccuracyCell(c["world"], c["task"], c["region"], c["baseline"], c["skill_a"], c["skill_b"],
                                    c["difference"], c["matched"]) for c in accuracy_match)
    return page.AccuracyRecord(first["model_a"], first["model_b"], margin, cells)


def _write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _remove_staging(folder: Path) -> None:
    """Remove the staging folder this module created, deepest entries first."""
    for entry in sorted(folder.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        entry.rmdir() if entry.is_dir() else entry.unlink()
    folder.rmdir()


def _shown(stage: Path, paths: ChartPaths) -> page.Shown:
    return page.Shown(paths.png.relative_to(stage).as_posix(), paths.caption.read_text(encoding="utf-8"))


def _write_all(stage: Path, worlds: dict[str, list[dict]], baseline_names, envelopes, margin: float,
               fingerprint: dict, provenance: dict, accuracy_match: list[dict]) -> tuple[list, list]:
    charts_dir, captions_dir = stage / "charts", stage / "captions"
    charts, verdict_files, sections = [], [], []
    written: set[str] = set()  # case-folded, for case-insensitive file systems

    def claim(*paths: Path) -> None:  # no file may be written twice: a second write would silently replace the first
        for path in paths:
            if str(path).lower() in written:
                raise OutputFolderError(f"{path.name} would be written twice; two names in this run make the same file name")
            written.add(str(path).lower())

    for world, group in worlds.items():
        comparison = render_comparison_chart(group, charts_dir, captions_dir, margin,
                                             accuracy=[c for c in accuracy_match if c["world"] == world])
        claim(comparison.png, comparison.svg, comparison.caption)
        charts.append(comparison)
        baselines = [e for e in group if e["model_name"] in baseline_names]
        models = []
        for env in group:
            name = env["model_name"]
            verdict_path = stage / "verdicts" / f"{world}-{name}.json"
            claim(verdict_path)
            verdict_files.append(_write_bytes(verdict_path, canonical_serialize(env)))
            horizon = render_horizon_charts(env, baselines, charts_dir, captions_dir)
            calibration = render_calibration_chart(env, charts_dir, captions_dir)
            exception_paths = render_exception_charts(env, charts_dir, captions_dir)
            for paths in (horizon, calibration, *exception_paths):
                claim(paths.png, paths.svg, paths.caption)
            entries = env["verdict"]["exceptions"]["per_task"]
            exceptions = []
            for entry, paths in zip(entries, exception_paths, strict=True):
                stem = f"{world}-{name}-exceptions-{entry['task']}-{entry['region']}-h{entry['horizon_step']}"
                if paths.png.stem != stem:  # the page labels each chart by its verdict entry: they must agree
                    raise OutputFolderError(f"Chart 1 {paths.png.name} does not match its verdict entry {stem}")
                exceptions.append((entry["task"], entry["region"], entry["horizon_step"], _shown(stage, paths)))
            charts += [horizon, calibration, *exception_paths]
            result = env["action_response"]
            action = page.action_sentence(result["action_blind"], result["n_probes"], result["n_responding"],
                                          is_fixture=env["is_fixture"], is_baseline=name in baseline_names)
            models.append(page.ModelSection(name, env["is_fixture"], _shown(stage, horizon), _shown(stage, calibration),
                                            tuple(exceptions), action))
        sections.append(page.WorldSection(world, _shown(stage, comparison), tuple(models)))
    verdict = envelopes[0]["verdict"]
    code = page.CodeRecord(provenance["code_commit"], tuple(provenance["changed_since_freeze"]))
    html = page.render_page(code, _accuracy_record(accuracy_match, margin), tuple(verdict["limitations"]),
                            tuple(verdict["not_tested"]), tuple(sections))
    _write_bytes(stage / "results.html", html.encode("utf-8"))
    _write_bytes(stage / "run-manifest.json",
                 canonical_serialize(manifest(envelopes, fingerprint, provenance, accuracy_match)))
    return charts, verdict_files


def check_out_dir(out_dir: Path) -> Path:
    """Refuse an output folder the writer could not use; return it as an absolute path.

    `wmj run` calls this before the run as well as here, so a folder in the way is refused before hours of
    work, not after them (review of P6-C01b). The folder must be absent or empty, not a symlink, with an
    existing parent and no leftover staging folder beside it."""
    if Path(out_dir).name in ("", ".", ".."):  # "." or "sub/.." has no name to stage beside
        raise OutputFolderError(f"{out_dir} must name a folder, not '.' or '..'")
    out_dir = Path(out_dir).absolute()
    if out_dir.is_symlink() or not out_dir.parent.is_dir():
        raise OutputFolderError(f"{out_dir} must be a plain folder whose parent already exists")
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise OutputFolderError(f"{out_dir} already holds files; clear it first (a run never mixes with an older one)")
    stage = out_dir.with_name(out_dir.name + ".partial")
    if stage.exists() or stage.is_symlink():
        raise OutputFolderError(f"{stage} is in the way (a previous run stopped part-way); remove it first")
    try:  # can the staging folder be made here at all? Find out now, not after the run
        stage.mkdir()
        stage.rmdir()
    except OSError as error:
        raise OutputFolderError(f"cannot write beside {out_dir}: {error}") from error
    return out_dir


def write_run(
    envelopes: list[dict], baseline_names: frozenset[str], out_dir: Path, matching_margin: float, fingerprint: dict,
    *, provenance: dict, accuracy_match: list[dict],
) -> RunPaths:
    """Check every envelope, write the whole `out/` folder into a staging folder, then move it into place.

    `matching_margin` is the pre-registered MU-5 margin (`prereg/recipe.md`): Chart 4's caption may call two
    models "equals" only strictly within it. `fingerprint` is `harness.fingerprint.runtime_fingerprint()`,
    recorded in the manifest. `provenance` is the code record and the overrides checked (`check_provenance`),
    recorded in the manifest; the code record is printed on the page too. `accuracy_match` is MU-5's cells as
    `wmj run` computed them (`check_accuracy_match`): recorded in the manifest as handed in, printed on the page,
    and marked in Chart 4 where a cell is not matched."""
    worlds = check_run(envelopes, baseline_names)
    check_provenance(provenance)
    if type(fingerprint) is not dict or not fingerprint:
        raise VerdictSchemaError("the runtime fingerprint must be a non-empty record of the machine (backlog A29)")
    _plain_data(fingerprint, "the runtime fingerprint")
    if type(matching_margin) is not float or not 0.0 < matching_margin < 1.0:
        raise VerdictSchemaError(f"the matching margin must be a number strictly between 0 and 1 (MU-5), got {matching_margin!r}")
    check_accuracy_match(accuracy_match, worlds, matching_margin)
    out_dir = check_out_dir(out_dir)
    stage = out_dir.with_name(out_dir.name + ".partial")
    stage.mkdir()
    try:
        charts, verdict_files = _write_all(stage, worlds, baseline_names, envelopes, matching_margin, fingerprint,
                                            provenance, accuracy_match)
        stage.replace(out_dir)  # one rename: `out/` appears complete or not at all
    except BaseException:
        if stage.exists():  # an interrupt just after the rename leaves nothing to clean, and must not be hidden
            _remove_staging(stage)
        raise
    moved = [Path(out_dir) / p.relative_to(stage) for p in verdict_files]
    charts = [ChartPaths(*(Path(out_dir) / p.relative_to(stage) for p in (c.png, c.svg, c.caption))) for c in charts]
    return RunPaths(out_dir, tuple(moved), out_dir / "run-manifest.json", out_dir / "results.html", tuple(charts))
