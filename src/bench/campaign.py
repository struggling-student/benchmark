"""`bench campaign`: run the cells of a campaign one at a time, resumably (WP-6.1, ADR-039).

One invocation takes a campaign config (`configs/campaigns/<key>.yaml`), plans it with
`bench.estimate` (capacity skips and wall-clock estimates are the planner's, never invented here),
and runs the runnable cells in the planner's order: shortest estimated wall clock first. The
cluster caps the nodes one user holds at once, so short cells first lets more cells finish early
(ADR-039). A cell is run with the same code path as `bench run` (`bench.store.execute_cell`).

Files this module writes, all under `<results root>/<campaign id>/` (docs/results-format.md):

- `campaign.yaml` (§5), once. An existing file whose identity (key, tier, `config`, cell count)
  differs from this invocation's is refused; it is never rewritten.
- `index.csv` rows with `status: skipped` for capacity and placement skips, once per cell. Run rows
  are the store's.
- `idle/` (§6.3, brief §4.5): the idle baseline of the first node; other nodes of the same campaign
  get `idle/nodes/<hostname>/` with the same files (ADR-039).

Resume rules (rule 4: nothing is deleted or overwritten): a cell with a `valid` row in `index.csv`
is not run again; a cell whose latest row is `invalid` runs again only with `--retry-invalid`, under
a new run id, and the old run stays; a run directory without `summary.json` (a killed job, or one
still running) is reported and never reused.

Exit codes of `run()` follow `bench run`: 0 everything valid, 1 a cell is invalid, 2 an error.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import logging
import os
import re
import shutil
import socket
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from . import cli, estimate
from . import topology as topology_module
from .artifacts import ArtifactError
from .checks import campaign_lock
from .config import (
    REPO_ROOT,
    CampaignConfig,
    Cell,
    EngineConfig,
    ModelConfig,
    PlacementConfig,
    Protocol,
    Shape,
    WorkloadSuite,
    load_campaign,
    load_engine,
    load_model,
    load_placement,
    load_workload,
    parse_run_id,
)
from .engines.base import CellPlan, Engine
from .monitor import warning_from_text
from .monitor.rapl import MIN_IDLE_SECONDS, NOTE_HBM
from .placement import PlacementError, resolve
from .sitepaths import redact
from .store import (
    ADHOC_CAMPAIGN,
    IDLE_DIR,
    IDLE_NODES_DIR,
    IDLE_RECORD_FILE,
    IDLE_SUMMARY_FILE,
    INDEX_FILE,
    SCHEMA_VERSION,
    SUMMARY_FILE,
    ManifestInfo,
    Terminated,
    append_index,
    campaign_dir,
    campaign_name_problem,
    execute_cell,
    git_state,
    idle_dir_for,
    idle_node_dir_name,
    reserve_run,
    site_roots,
    warning,
)
from .topology import Topology, discover
from .types import ResolvedPlacement

logger = logging.getLogger("bench.campaign")

CAMPAIGN_FILE = "campaign.yaml"
#: Idle recording length per source (RAPL, and each perf group): the campaign protocol has no idle
#: duration, so the brief's minimum (§4.5: "at least 10 s") is used.
IDLE_SECONDS = MIN_IDLE_SECONDS
TOPOLOGY_FIXTURES = REPO_ROOT / "tests" / "fixtures" / "topology"
EXIT_OK, EXIT_INVALID, EXIT_ERROR = 0, 1, 2
_RUN_SUFFIX = re.compile(r"_[0-9]{8}T[0-9]{6}Z(?:-[0-9]+)?$")


class CampaignError(RuntimeError):
    """A user-facing campaign error: printed as `error: ...`, exit code 2."""


@dataclass(frozen=True, slots=True)
class Options:
    """What `bench campaign` was asked (the parsed command line)."""

    name: str
    campaign_id: str | None = None
    results_root: Path | None = None
    topology: str | None = None
    dry_run: bool = False
    list_cells: bool = False
    pending: bool = False
    record_skips: bool = False
    only: tuple[str, ...] = ()
    no_idle: bool = False
    retry_invalid: bool = False


# --------------------------------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Entry:
    """One cell of the campaign: the planner's verdict, plus the placement verdict on a known
    topology. `skip_reason` is the `index.csv` code; `skip_detail` the full text."""

    planned: estimate.PlannedCell
    skip_reason: str | None = None
    skip_detail: str | None = None

    @property
    def cell(self) -> Cell:
        return self.planned.cell

    @property
    def skipped(self) -> bool:
        return self.skip_reason is not None

    @property
    def seconds(self) -> float | None:
        return None if self.planned.time is None else self.planned.time.total_s


def resolve_topology(spec: str | None) -> Topology | None:
    """`--topology`: a path to a sysfs-like tree, or a fixture name under
    `tests/fixtures/topology/`. `None` when not given."""
    if spec is None:
        return None
    for candidate in (Path(spec).expanduser(), TOPOLOGY_FIXTURES / spec):
        if candidate.is_dir():
            return topology_module.discover(candidate)
    raise CampaignError(
        f"--topology {spec!r} is neither a directory nor a fixture under "
        f"{TOPOLOGY_FIXTURES.relative_to(REPO_ROOT)}"
    )


def build_plan(config: CampaignConfig, topology: Topology | None) -> estimate.CampaignPlan:
    """The planner's view of the campaign (`bench.estimate.plan_campaign`). With a topology its
    memory sizes are the budget (ADR-024: the real machine wins); without one the node profile is
    (planning only, as `bench plan`). The `fake` engine is rejected (ADR-022)."""
    try:
        profile = estimate.load_node_profile(estimate.DEFAULT_NODE_PROFILE)
        budget = (
            estimate.budget_from_topology(topology)
            if topology is not None
            else estimate.budget_from_profile(profile)
        )
        return estimate.plan_campaign(config, profile=profile, budget=budget)
    except estimate.EstimateError as exc:
        raise CampaignError(str(exc)) from exc


def classify(plan: estimate.CampaignPlan, topology: Topology | None) -> list[Entry]:
    """Every cell with its skip verdict, in execution order: runnable cells by estimated seconds
    ascending (unknown estimates last), then the skipped ones, ties in matrix order. Capacity skips
    and engine refusals (`placement:hybrid_unsupported`, ...) are the planner's. With a topology, a
    placement that cannot be resolved on it skips the cell (ADR-022) with the placement error's own
    reason."""
    adapters: dict[str, type[Engine]] = {}
    placements: dict[str, PlacementConfig] = {}
    entries: list[Entry] = []
    for planned in plan.cells:
        cell = planned.cell
        if planned.skipped:
            detail = planned.skip_reason or "capacity"
            entries.append(Entry(planned, planned.skip_code or "capacity", detail))
            continue
        if topology is not None:
            engine_config = load_engine(cell.engine)
            adapter = adapters.get(cell.engine) or adapters.setdefault(
                cell.engine, cli._adapter(engine_config)
            )
            config = placements.get(cell.placement) or placements.setdefault(
                cell.placement, load_placement(cell.placement)
            )
            try:
                resolve(
                    config.tier,
                    config.sockets,
                    config.socket or 0,
                    topology=topology,
                    cores_per_socket=config.cores_per_socket,
                    ranks=getattr(adapter, "rank_mode", "single"),
                    tp_unit=config.tp_unit,
                    domains_per_socket=config.domains_per_socket,
                    snc_per_socket=config.snc_per_socket,
                    reserve_cores_per_domain=config.reserve_cores_per_domain,
                    thp=config.thp,
                    hybrid_policy=config.hybrid_policy,
                )
            except PlacementError as exc:
                entries.append(
                    Entry(planned, f"placement:{exc.reason}", f"{exc.reason}: {exc.message}")
                )
                continue
        entries.append(Entry(planned))
    runnable = [e for e in entries if not e.skipped]
    runnable.sort(key=lambda e: (e.seconds is None, e.seconds or 0.0))
    return runnable + [e for e in entries if e.skipped]


# --------------------------------------------------------------------------------------------------
# The campaign directory: index.csv, campaign.yaml, idle/
# --------------------------------------------------------------------------------------------------


def _read_index(directory: Path) -> list[dict[str, str]]:
    path = directory / INDEX_FILE
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def cell_states(directory: Path) -> dict[str, str]:
    """Latest `index.csv` status per cell id, with `valid` sticky: a cell that was ever valid stays
    `valid`. Absent cells have no entry."""
    states: dict[str, str] = {}
    for row in _read_index(directory):
        cell_id, status = row.get("cell_id", ""), row.get("status", "")
        if cell_id and states.get(cell_id) != "valid":
            states[cell_id] = status
    return states


def incomplete_runs(directory: Path) -> list[Path]:
    """Run directories without `summary.json`: a killed job, or one that is still running. They
    are never reused or removed."""
    if not directory.is_dir():
        return []
    found = []
    for entry in sorted(directory.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        try:
            parse_run_id(entry.name)
        except ValueError:
            continue
        if not (entry / SUMMARY_FILE).is_file():
            found.append(entry)
    return found


def _skipped_row(entry: Entry, campaign: str) -> dict[str, Any]:
    """The `index.csv` row of a skipped cell (results-format §6.1): only what the configs know."""
    cell = entry.cell
    engine = load_engine(cell.engine)
    model = load_model(cell.model)
    suite = load_workload(cell.suite)
    placement = load_placement(cell.placement)
    shape = suite.shape(cell.shape_id)
    try:
        weight_format: str | None = model.artifact(cell.checkpoint, engine.family).weight_format
    except Exception:  # no artifact for this family (fake engine): unknown, left empty
        weight_format = None
    return {
        "schema_version": SCHEMA_VERSION,
        "campaign": campaign,
        "run_id": None,
        "cell_id": cell.cell_id,
        "status": "skipped",
        "skip_reason": entry.skip_reason,
        "engine": engine.key,
        "variant": engine.variant,
        "patched": engine.patched,
        "model": model.key,
        "checkpoint": cell.checkpoint,
        "weight_format": weight_format,
        "kv_dtype": engine.kv_dtype(cell.checkpoint),
        "placement": placement.key,
        "tier": placement.tier,
        "sockets": placement.sockets,
        "suite": suite.key,
        "shape_id": shape.id,
        "tag": shape.tag,
        "input_tokens": cell.input_tokens,
        "output_tokens": cell.output_tokens,
        "context_cap": cell.context_cap,
    }


def record_skips(directory: Path, entries: Sequence[Entry], campaign: str) -> list[Entry]:
    """Append one `skipped` row per skipped entry that has none yet. The check and the append run
    under the campaign lock, so concurrent jobs write a cell's skip once. Returns the entries
    written."""
    written: list[Entry] = []
    wanted = [e for e in entries if e.skipped]
    if not wanted:
        return written
    directory.mkdir(parents=True, exist_ok=True)
    with campaign_lock(directory):
        known = {r["cell_id"] for r in _read_index(directory) if r.get("status") == "skipped"}
        for entry in wanted:
            if entry.cell.cell_id in known:
                continue
            append_index(directory, _skipped_row(entry, campaign))
            written.append(entry)
    return written


def _hostname() -> str:
    return socket.gethostname()


def _utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _anchor() -> dict[str, int]:
    """Back-to-back clock reads (results-format §7.4)."""
    return {"realtime_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()}


def record_idle_sources(out_dir: Path, topology: Topology, duration_s: float) -> tuple[Any, Any]:
    """RAPL then perf, each for `duration_s` with no engine running, into `out_dir`
    (`power.csv.gz`, `perf-<group>.csv.gz`). Without powercap access or perf the sources return
    `None` values and warnings (the laptop case)."""
    from .monitor.perf import probe_perf, record_idle_baseline
    from .monitor.rapl import measure_idle_baseline

    rapl = measure_idle_baseline(out_dir, duration_s=duration_s)
    probe = probe_perf(xeon_max=topology.xeon_max)
    perf = record_idle_baseline(
        out_dir,
        probe=probe,
        sockets=list(topology.sockets) or None,
        duration_s=duration_s,
    )
    return rapl, perf


def idle_summary(node: str, rapl: Any, perf: Any, topology: Topology) -> dict[str, Any]:
    """`idle/summary.json` (results-format §6.3). Mapping from the monitors:

    - `per_socket[i]` = `{socket, package_w, dram_w}` from `IdleBaseline.summary()["idle_w"]`
      (RAPL, `{"<socket>": {"package": W, "dram": W}}`); a socket of the topology without RAPL
      values has `null` watts and a `rapl_unavailable` warning that names the fields.
    - `power` = RAPL's `source`, measured `duration_s` and `notes` (HBM is not in `dram`).
    - `perf` = `record_idle_baseline(...).summary["perf"]` unchanged (availability, groups,
      per-group whole-window values per socket).
    - `warnings` = RAPL strings (`code: message`) and perf's records, as §4.1 objects.
    """
    power = rapl.summary()
    idle_w = power["idle_w"]
    sockets = sorted({int(s) for s in idle_w} | set(topology.sockets))
    per_socket: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for index, socket_id in enumerate(sockets):
        values = idle_w.get(str(socket_id), {})
        row = {
            "socket": socket_id,
            "package_w": values.get("package"),
            "dram_w": values.get("dram"),
        }
        per_socket.append(row)
        fields = [f"per_socket[{index}].{n}" for n in ("package_w", "dram_w") if row[n] is None]
        if fields:
            warnings.append(
                warning(
                    "rapl_unavailable",
                    f"no idle power for socket {socket_id}: see the RAPL warnings of this file",
                    fields,
                )
            )
    if not sockets:
        warnings.append(
            warning("rapl_unavailable", "no socket known: per_socket is empty", ["per_socket"])
        )
    warnings.extend(warning_from_text(text, default_code="rapl_warning") for text in rapl.warnings)
    warnings.extend(dict(item) for item in perf.warnings)
    return {
        "schema_version": SCHEMA_VERSION,
        "node": node,
        "per_socket": per_socket,
        "power": {
            "source": power["source"],
            "duration_s": rapl.duration_s if len(rapl.series) else None,
            "notes": [NOTE_HBM],
        },
        "perf": perf.summary.get("perf"),
        "warnings": warnings,
    }


def _measured_seconds(rapl: Any, perf: Any) -> float | None:
    values: list[float] = []
    if len(rapl.series) and rapl.duration_s:
        values.append(float(rapl.duration_s))
    block = (perf.summary or {}).get("perf") or {}
    if block.get("available") and any(w for w in (block.get("windows") or {}).values()):
        values.append(float(block.get("duration_s") or 0.0))
    return max(values) if values else None


def take_idle_baseline(
    directory: Path,
    topology: Topology,
    *,
    node: str | None = None,
    duration_s: float = IDLE_SECONDS,
    recorder: Callable[[Path, Topology, float], tuple[Any, Any]] | None = None,
) -> Path:
    """Measure the idle baseline of this node and install it; returns its directory.

    The recording goes to a hidden temporary directory of the campaign first. `idle.yaml` is written
    last, so a directory with `idle.yaml` is complete. Installing is atomic under the campaign lock:
    `idle/` when the campaign has none, else `idle/nodes/<hostname>/` (ADR-039). If another job of
    this node installed one meanwhile, the duplicate is dropped (it was never a result)."""
    node = node or _hostname()
    recorder = recorder or record_idle_sources
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f".idle-{idle_node_dir_name(node)}-{os.getpid()}"
    temporary.mkdir()
    started = datetime.now(timezone.utc)
    start = _anchor()
    rapl, perf = recorder(temporary, topology, duration_s)
    end = _anchor()
    summary = idle_summary(node, rapl, perf, topology)
    (temporary / IDLE_SUMMARY_FILE).write_text(
        json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    record = {
        "schema_version": SCHEMA_VERSION,
        "node": node,
        "started_utc": _utc(started),
        "duration_s": _measured_seconds(rapl, perf),
        "requested_s": duration_s,
        "clock": {"clock": "CLOCK_MONOTONIC", "start": start, "end": end},
        "warnings": summary["warnings"],
    }
    (temporary / IDLE_RECORD_FILE).write_text(
        yaml.safe_dump(record, sort_keys=False, default_flow_style=False, width=100),
        encoding="utf-8",
    )
    with campaign_lock(directory):
        existing = idle_dir_for(directory, node)
        if existing is not None:
            shutil.rmtree(temporary)
            logger.info(
                "idle baseline of %s appeared meanwhile at %s; ours dropped", node, existing
            )
            return existing
        top = directory / IDLE_DIR
        if not top.exists():
            target = top
        elif (top / IDLE_RECORD_FILE).is_file():
            (top / IDLE_NODES_DIR).mkdir(exist_ok=True)
            target = top / IDLE_NODES_DIR / idle_node_dir_name(node)
        else:
            raise CampaignError(
                f"{top} exists without {IDLE_RECORD_FILE}: an unfinished baseline. Nothing was "
                f"removed; inspect it, or run with --no-idle. The new recording is {temporary}."
            )
        os.rename(temporary, target)
    logger.info("idle baseline of %s written to %s", node, target)
    return target


# --- campaign.yaml -------------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def config_record(config: CampaignConfig) -> dict[str, Any]:
    """`config` of campaign.yaml: the matrix and protocol as loaded."""
    return {
        "matrix": [
            {
                "engines": list(block.engines),
                "models": list(block.models),
                "checkpoints": list(block.checkpoints),
                "placements": list(block.placements),
                "suites": [
                    {"suite": s.suite, "shapes": None if s.shapes is None else list(s.shapes)}
                    for s in block.suites
                ],
            }
            for block in config.matrix
        ],
        "protocol": config.protocol.to_dict(),
    }


def _topology_sha256(topology: Topology) -> str:
    text = json.dumps(topology.snapshot(), sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _manifest_records(
    cells: Sequence[Cell], warnings: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    from .store import file_sha256
    from .workloads import ManifestUnavailable, WorkloadError
    from .workloads import resolve as resolve_manifest

    records: dict[str, dict[str, Any]] = {}
    seen: set[tuple[str, str]] = set()
    for cell in cells:
        suite = load_workload(cell.suite)
        if (suite.key, cell.model) in seen:
            continue
        seen.add((suite.key, cell.model))
        try:
            path, _ = resolve_manifest(suite.manifest.stream, cell.model)
        except (ManifestUnavailable, WorkloadError) as exc:
            warnings.append(
                warning("manifest_not_built", f"{suite.key}/{cell.model}: {exc}", ["manifests"])
            )
            continue
        key = str(path)
        if key in records:
            continue
        try:
            tokenizer = json.loads(path.read_text(encoding="utf-8")).get("tokenizer") or {}
        except (OSError, ValueError):
            tokenizer = {}
        try:
            shown = str(path.relative_to(REPO_ROOT))
        except ValueError:  # outside the checkout (e.g. the cache): site roots as `${NAME}`
            shown = redact(str(path), site_roots())
        records[key] = {
            "path": shown,
            "sha256": file_sha256(path),
            "tokenizer_json_sha256": tokenizer.get("json_sha256"),
        }
    return list(records.values())


def _engine_and_model_blocks(
    cells: Sequence[Cell], protocol: Protocol, warnings: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Per engine key the `engine` provenance block of run.yaml (§7.1) for its first cell, per model
    key the `model` block. A block that cannot be built is `null` + a warning."""
    from . import store

    engines: dict[str, Any] = {}
    models: dict[str, Any] = {}
    for cell in cells:
        if cell.engine in engines and cell.model in models:
            continue
        try:
            engine_config = load_engine(cell.engine)
            model = load_model(cell.model)
            shape = load_workload(cell.suite).shape(cell.shape_id)
            plan = CellPlan(
                cell=cell,
                run_id=cell.cell_id,
                engine=engine_config,
                model=model,
                shape=shape,
                protocol=protocol,
                manifest_sha256="",
            )
            if cell.engine not in engines:
                engines[cell.engine] = store._engine_block(
                    plan, cli._adapter(engine_config)(engine_config), warnings
                )
            models.setdefault(cell.model, store._model_block(plan))
        except Exception as exc:
            warnings.append(
                warning(
                    "campaign_block_unavailable",
                    f"{cell.cell_id}: {type(exc).__name__}: {exc}",
                    ["engines", "models"],
                )
            )
            engines.setdefault(cell.engine, None)
            models.setdefault(cell.model, None)
    return engines, models


def campaign_record(
    config: CampaignConfig,
    plan: estimate.CampaignPlan,
    campaign: str,
    topology: Topology,
    directory: Path,
    node: str,
) -> dict[str, Any]:
    """The `campaign.yaml` of results-format §5 as this invocation sees it."""
    warnings = [warning_from_text(t, default_code="campaign_config_warning") for t in plan.warnings]
    warnings.extend(
        warning_from_text(t, default_code="campaign_config_warning") for t in config.warnings
    )
    cells = [p.cell for p in plan.cells]
    engines, models = _engine_and_model_blocks(cells, config.protocol, warnings)
    idle_at = idle_dir_for(directory, node)
    idle: dict[str, Any] | None = None
    if idle_at is not None:
        record = yaml.safe_load((idle_at / IDLE_RECORD_FILE).read_text(encoding="utf-8"))
        idle = {
            "path": f"{idle_at.relative_to(directory).as_posix()}/",
            "node": record.get("node"),
            "started_utc": record.get("started_utc"),
            "duration_s": record.get("duration_s"),
        }
    else:
        warnings.append(
            warning(
                "idle_baseline_not_taken",
                "no idle baseline existed when the campaign started (--no-idle or a failed "
                "recording); runs have no idle-subtracted values",
                ["idle_baseline"],
            )
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "campaign": campaign,
        "key": config.key,
        "tier": config.tier,
        "config": config_record(config),
        "cells_planned": len(plan.cells),
        "engines": engines,
        "models": models,
        "manifests": _manifest_records(cells, warnings),
        "nodes": [
            {
                "hostname": node,
                "topology_sha256": _topology_sha256(topology),
                "first_run_utc": _utc(datetime.now(timezone.utc)),
            }
        ],
        "idle_baseline": idle,
        "bench": git_state(),
        "created_utc": _utc(datetime.now(timezone.utc)),
        "notes": [config.notes.strip()] if config.notes else [],
        "warnings": warnings,
    }


_IDENTITY = ("key", "tier", "config", "cells_planned")


def check_campaign_yaml(directory: Path, expected: Mapping[str, Any]) -> bool:
    """Whether `campaign.yaml` exists. If it does, it must describe this campaign (`expected` holds
    the identity fields: key, tier, config, cell count) or `CampaignError` is raised."""
    path = directory / CAMPAIGN_FILE
    if not path.exists():
        return False
    try:
        existing = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise CampaignError(f"{path} is unreadable: {exc}") from exc
    different = [
        name for name in _IDENTITY if _plain(existing.get(name)) != _plain(expected.get(name))
    ]
    if different:
        raise CampaignError(
            f"{path} describes another campaign (differs in: {', '.join(different)}). "
            "It is never rewritten; use another --campaign-id or restore the config."
        )
    return True


def write_campaign_yaml(
    directory: Path, build: Callable[[], dict[str, Any]], expected: Mapping[str, Any]
) -> bool:
    """Write `campaign.yaml` if the campaign has none (atomically, under the campaign lock);
    otherwise check it as `check_campaign_yaml` does. Never rewrites. Returns whether the file was
    written. `build` is called only when a file has to be written."""
    directory.mkdir(parents=True, exist_ok=True)
    with campaign_lock(directory):
        if check_campaign_yaml(directory, expected):
            return False
        temporary = directory / f".{CAMPAIGN_FILE}.{os.getpid()}.tmp"
        temporary.write_text(
            yaml.safe_dump(_plain(build()), sort_keys=False, default_flow_style=False, width=100),
            encoding="utf-8",
        )
        os.replace(temporary, directory / CAMPAIGN_FILE)
    return True


# --------------------------------------------------------------------------------------------------
# One cell
# --------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class Prepared:
    """Everything one cell needs, resolved from the configs (as `bench run` does)."""

    cell: Cell
    engine_config: EngineConfig
    model: ModelConfig
    suite: WorkloadSuite
    placement_config: PlacementConfig
    shape: Shape
    protocol: Protocol
    engine: Engine
    placement: ResolvedPlacement
    manifest: ManifestInfo

    def plan(self, run_id: str) -> CellPlan:
        return CellPlan(
            cell=self.cell,
            run_id=run_id,
            engine=self.engine_config,
            model=self.model,
            shape=self.shape,
            protocol=self.protocol,
            manifest_sha256=self.manifest.prompt_sha256,
        )


def prepare_cell(cell: Cell, protocol: Protocol, topology: Topology) -> Prepared:
    engine_config = load_engine(cell.engine)
    model = load_model(cell.model)
    suite = load_workload(cell.suite)
    placement_config = load_placement(cell.placement)
    shape = suite.shape(cell.shape_id)
    cli._check_context(model, shape)
    adapter = cli._adapter(engine_config)
    if engine_config.family == "vllm" and engine_config.settings.get("mode") == "server":
        # a transport cross-check: no perf groups (ADR-004), as `bench run`
        protocol = dataclasses.replace(protocol, perf_cycle=("none",))
    return Prepared(
        cell=cell,
        engine_config=engine_config,
        model=model,
        suite=suite,
        placement_config=placement_config,
        shape=shape,
        protocol=protocol,
        engine=adapter(engine_config),
        placement=cli._placement(placement_config, topology, adapter),
        manifest=cli._manifest(
            argparse.Namespace(manifest=None), suite, model, shape, engine_config.family
        ),
    )


def dry_run_cell(prepared: Prepared) -> str:
    """The text `bench run --dry-run` prints for one cell (`cli.dry_run_text`): the build program
    and the model artifact are real paths when they exist, placeholders with a note otherwise."""
    run_id = prepared.cell.run_id(datetime.now(timezone.utc))
    return cli.dry_run_text(
        prepared.engine,
        prepared.plan(run_id),
        prepared.placement,
        prepared.placement_config,
        prepared.manifest,
    )


# --------------------------------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------------------------------


def _select(entries: list[Entry], only: Sequence[str]) -> list[Entry]:
    if not only:
        return entries
    by_id = {e.cell.cell_id: e for e in entries}
    unknown = [cell_id for cell_id in only if cell_id not in by_id]
    if unknown:
        raise CampaignError(
            f"--only: not a cell of this campaign: {', '.join(unknown)} "
            "(`bench campaign NAME --list-cells` prints the runnable ones)"
        )
    wanted = set(only)
    return [e for e in entries if e.cell.cell_id in wanted]


def _runnable_state(entry: Entry, states: Mapping[str, str], retry_invalid: bool) -> str | None:
    """`None` when the cell has to run now, else why not: `valid`, or `invalid` (kept)."""
    state = states.get(entry.cell.cell_id)
    if state == "valid":
        return "valid"
    if state == "invalid" and not retry_invalid:
        return "invalid"
    return None


def _list_cells(entries: Sequence[Entry], pending: Mapping[str, str] | None, retry: bool) -> int:
    for entry in entries:
        if entry.skipped:
            continue
        if pending is not None and _runnable_state(entry, pending, retry) is not None:
            continue
        seconds = "?" if entry.seconds is None else f"{entry.seconds:.0f}"
        print(f"{entry.cell.cell_id}\t{seconds}")
    return EXIT_OK


def _idle_plan_text(directory: Path, node: str, no_idle: bool) -> str:
    existing = idle_dir_for(directory, node)
    if no_idle:
        return "idle baseline: skipped (--no-idle)"
    if existing is not None:
        return f"idle baseline: already taken on {node}: {existing}"
    top = directory / IDLE_DIR
    target = top if not top.exists() else top / IDLE_NODES_DIR / idle_node_dir_name(node)
    return (
        f"idle baseline: would record RAPL and perf (mem, compute), {IDLE_SECONDS:g} s each "
        f"(brief §4.5 minimum; the protocol has no idle duration), no engine running, on {node} "
        f"into {target}"
    )


def _dry_run(
    options: Options,
    config: CampaignConfig,
    entries: Sequence[Entry],
    topology: Topology,
    directory: Path,
) -> int:
    states = cell_states(directory)
    node = _hostname()
    runnable = [e for e in entries if not e.skipped]
    print(
        f"# campaign {options.campaign_id or config.key!r} (config {config.key!r}, tier "
        f"{config.tier}): {len(runnable)} runnable cell(s), "
        f"{len(entries) - len(runnable)} skipped; execution order: shortest estimate first"
    )
    print(f"# {_idle_plan_text(directory, node, options.no_idle)}")
    print(f"# {cli.DRY_RUN_PLACEHOLDER_NOTE}")
    status = EXIT_OK
    for entry in entries:
        cell_id = entry.cell.cell_id
        if entry.skipped:
            print(f"# {cell_id}\n# SKIP ({entry.skip_reason}) {entry.skip_detail}")
            continue
        state = _runnable_state(entry, states, options.retry_invalid)
        if state is not None:
            print(f"# {cell_id}\n# already {state} in {directory / INDEX_FILE}: would not run")
            continue
        try:
            print(dry_run_cell(prepare_cell(entry.cell, config.protocol, topology)))
        except (cli.CliError, ArtifactError, ValueError) as exc:
            print(f"# {cell_id}\n# ERROR: {exc}")
            status = EXIT_ERROR
    print("# dry run: nothing was written", file=sys.stderr)
    return status


def run(options: Options, *, planner: Callable[..., estimate.CampaignPlan] | None = None) -> int:
    """Execute one `bench campaign` invocation; returns the exit code. `planner` replaces
    `build_plan` (tests only: the real one rejects the fake engine, ADR-022)."""
    plan_of = planner or build_plan
    if options.topology is not None and not (options.dry_run or options.list_cells):
        raise CampaignError(
            "--topology is for --dry-run and --list-cells; a real run uses this node"
        )
    if options.record_skips and (options.dry_run or options.list_cells):
        raise CampaignError("--record-skips writes rows; it cannot be combined with a dry run")
    config = load_campaign(options.name)
    campaign = options.campaign_id or config.key
    problem = campaign_name_problem(campaign)
    if problem:
        raise CampaignError(f"--campaign-id: {problem}")
    if campaign == ADHOC_CAMPAIGN:
        raise CampaignError(f"{ADHOC_CAMPAIGN!r} is reserved for ad-hoc `bench run` results")
    directory = campaign_dir(options.results_root or cli.DEFAULT_RESULTS_ROOT, campaign)

    explicit = resolve_topology(options.topology)
    if options.list_cells or options.record_skips:
        # Planning mode, as `bench plan`: the node profile's budgets, no placement check. This runs
        # on the login node of a cluster, whose topology is not the compute nodes'.
        entries = _select(classify(plan_of(config, explicit), explicit), options.only)
        if options.list_cells:
            pending = cell_states(directory) if options.pending else None
            return _list_cells(entries, pending, options.retry_invalid)
        for entry in record_skips(directory, entries, campaign):
            print(f"skipped  {entry.cell.cell_id}  {entry.skip_detail}")
        return EXIT_OK

    topology = explicit if explicit is not None else discover()
    plan = plan_of(config, topology)
    entries = _select(classify(plan, topology), options.only)
    if options.dry_run:
        return _dry_run(options, config, entries, topology, directory)
    return _execute(options, config, plan, entries, topology, directory, campaign)


def _execute(
    options: Options,
    config: CampaignConfig,
    plan: estimate.CampaignPlan,
    entries: Sequence[Entry],
    topology: Topology,
    directory: Path,
    campaign: str,
) -> int:
    node = _hostname()
    # campaign.yaml and the idle baseline are about the whole campaign, not this selection
    expected = {
        "key": config.key,
        "tier": config.tier,
        "config": config_record(config),
        "cells_planned": len(plan.cells),
    }
    check_campaign_yaml(directory, expected)  # refuse before spending 30 s on an idle baseline
    directory.mkdir(parents=True, exist_ok=True)
    if not options.no_idle and idle_dir_for(directory, node) is None:
        print(
            f"# recording the idle baseline of {node} ({IDLE_SECONDS:g} s per source) ...",
            flush=True,
        )
        take_idle_baseline(directory, topology, node=node)
    write_campaign_yaml(
        directory,
        lambda: campaign_record(config, plan, campaign, topology, directory, node),
        expected,
    )

    for entry in record_skips(directory, entries, campaign):
        print(f"skipped  {entry.cell.cell_id}  {entry.skip_detail}")
    chosen = {e.cell.cell_id for e in entries}
    for path in incomplete_runs(directory):
        if _RUN_SUFFIX.sub("", path.name) in chosen:
            print(
                f"warning: {path} has no {SUMMARY_FILE}: a killed job, or one still running. "
                "It is left alone; the cell gets a new run id.",
                file=sys.stderr,
            )

    status = EXIT_OK
    for entry in entries:
        if entry.skipped:
            continue
        cell = entry.cell
        state = _runnable_state(entry, cell_states(directory), options.retry_invalid)
        if state == "valid":
            print(f"resume  {cell.cell_id}  already valid in {INDEX_FILE}")
            continue
        if state == "invalid":
            print(f"resume  {cell.cell_id}  latest run is invalid; --retry-invalid runs it again")
            status = max(status, EXIT_INVALID)
            continue
        try:
            prepared = prepare_cell(cell, config.protocol, topology)
            model_path = prepared.engine.model_path(
                prepared.plan(cell.run_id(datetime.now(timezone.utc)))
            )
        except (cli.CliError, ArtifactError) as exc:
            print(f"error  {cell.cell_id}  {exc}", file=sys.stderr)
            status = EXIT_ERROR
            continue
        reservation = reserve_run(directory, cell)
        try:
            result = execute_cell(
                prepared.plan(reservation.run_id),
                prepared.engine,
                placement_config=prepared.placement_config,
                placement=prepared.placement,
                topology=topology,
                suite=prepared.suite,
                manifest=prepared.manifest,
                reservation=reservation,
                campaign=campaign,
                model_path=model_path,
                manifest_path=prepared.manifest.path,
            )
        except Terminated as exc:  # SIGTERM/SIGHUP: the cell is finalized invalid; stop here (F3)
            cli.print_terminated(exc)
            raise
        reasons = ",".join(reason["check"] for reason in result.reasons)
        suffix = f"  [{reasons}]" if reasons else ""
        print(f"{result.status}  {result.run_id}  {result.run_dir}{suffix}")
        if not result.valid and status != EXIT_ERROR:
            status = EXIT_INVALID
    return status


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("name", metavar="NAME", help="campaign config key (configs/campaigns/)")
    parser.add_argument(
        "--campaign-id",
        metavar="ID",
        help="campaign id and result directory name (results-format §2); default: NAME",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print every runnable cell with its placement, manifest and exact command, and the "
        "idle-baseline step; write nothing",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        action="extend",
        default=[],
        metavar="CELL_ID",
        help="run just these cells (same campaign directory and idle baseline)",
    )
    parser.add_argument(
        "--list-cells",
        action="store_true",
        help="print `<cell_id><TAB><estimated_seconds>` per runnable cell, shortest first",
    )
    parser.add_argument(
        "--pending",
        action="store_true",
        help="with --list-cells: leave out cells already valid (and invalid ones without "
        "--retry-invalid), as the results root has them",
    )
    parser.add_argument(
        "--record-skips",
        action="store_true",
        help="write the `skipped` index rows (once) and the campaign files, run nothing",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        metavar="DIR",
        help=f"parent of the campaign directory (default: {cli.DEFAULT_RESULTS_ROOT})",
    )
    parser.add_argument(
        "--topology",
        metavar="FIXTURE_OR_PATH",
        help="plan and dry-run against this topology (a tests/fixtures/topology name or a "
        "sysfs-like directory) instead of this machine",
    )
    parser.add_argument(
        "--no-idle", action="store_true", help="do not take the idle baseline of this node"
    )
    parser.add_argument(
        "--retry-invalid",
        action="store_true",
        help="run a cell again whose latest run is invalid (new run id; the old run stays)",
    )


def options_from_args(args: argparse.Namespace) -> Options:
    return Options(
        name=args.name,
        campaign_id=args.campaign_id,
        results_root=args.results_root,
        topology=args.topology,
        dry_run=args.dry_run,
        list_cells=args.list_cells,
        pending=args.pending,
        record_skips=args.record_skips,
        only=tuple(args.only),
        no_idle=args.no_idle,
        retry_invalid=args.retry_invalid,
    )
