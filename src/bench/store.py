"""The results store: run directories, provenance, the control pipe and the run lifecycle.

Layout and every field: `docs/results-format.md`. This module implements, for one cell:

1. `reserve_run` creates `<campaign dir>/<run id>/` and never reuses a name (`-2`, `-3`, ... on a
   collision, `config.parse_run_id`); `execute_cell` refuses a directory that is not empty.
2. `run.yaml` is written before the driver starts (resolved configs, cell, protocol, provenance,
   topology, resolved placement, command). Only `engine.resolved` is filled in afterwards, from the
   driver's own `engine/driver.json`.
3. The driver runs as a subprocess. With a control pipe the harness answers `ready k` with `go k`
   (`ControlPipe`); this is where a perf group will be switched (WP-4.1).
4. The trace is validated with `bench.trace.validate_trace`. `summary.json` gets `status`, the
   validity checks and the warnings. **No metric is computed here**: metric, perf, power and
   placement-evidence fields are `null` with a warning that names the work package.
5. One row is appended to `<campaign dir>/index.csv`.

A failed, crashed or killed driver, or a harness error, still leaves a run directory with
`status: invalid` and the reason (brief §4.6). Nothing is deleted or overwritten (CLAUDE.md rule 4).
"""

from __future__ import annotations

import csv
import dataclasses
import errno
import hashlib
import io
import json
import logging
import os
import platform
import select
import signal
import socket
import struct
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from . import __version__
from .config import (
    REPO_ROOT,
    Cell,
    PlacementConfig,
    WorkloadSuite,
)
from .engines.base import CellPlan, CollectedTrace, Command, Engine, RunPaths
from .topology import Topology
from .trace import Problem, write_json
from .types import ResolvedPlacement

__all__ = [
    "INDEX_COLUMNS",
    "SCHEMA_VERSION",
    "ControlPipe",
    "ManifestInfo",
    "PipeLog",
    "Reservation",
    "RunResult",
    "StoreError",
    "binary_identity",
    "campaign_dir",
    "environment_info",
    "execute_cell",
    "file_sha256",
    "git_state",
    "load_manifest",
    "prompt_sha256",
    "reserve_run",
]

SCHEMA_VERSION = "1.0"
SIZE_BUDGET_BYTES = 20 * 1024 * 1024
ADHOC_CAMPAIGN = "adhoc"
INDEX_FILE = "index.csv"
RUN_FILE = "run.yaml"
SUMMARY_FILE = "summary.json"
PLACEMENT_FILE = "placement.json"
ENV_PREFIXES = (
    "LLAMA_",
    "GGML_",
    "VLLM_",
    "OMP_",
    "KMP_",
    "MKL_",
    "ONEDNN_",
    "DNNL_",
    "TORCH",
    "HF_HUB_",
    "BENCH_",
    "CPU_VISIBLE_MEMORY_NODES",
)
_SECRET_MARKERS = ("TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "API_KEY", "PRIVATE_KEY")

INDEX_COLUMNS = (
    "schema_version",
    "campaign",
    "run_id",
    "cell_id",
    "status",
    "reasons",
    "skip_reason",
    "engine",
    "variant",
    "patched",
    "model",
    "checkpoint",
    "weight_format",
    "kv_dtype",
    "placement",
    "tier",
    "sockets",
    "suite",
    "shape_id",
    "tag",
    "input_tokens",
    "output_tokens",
    "context_cap",
    "warmup_requests",
    "measured_requests",
    "started_utc",
    "node",
    "ttft_s_median",
    "prefill_tps_median",
    "decode_tps_median",
    "tpot_s_median",
    "e2e_s_median",
    "ttft_s_cv",
    "decode_tps_cv",
    "cv_flag",
    "load_s",
    "peak_rss_bytes",
    "warnings_count",
)

logger = logging.getLogger(__name__)


class StoreError(RuntimeError):
    """The store cannot create or extend a result without breaking its rules."""


# --------------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------------


def _utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _plain(value: Any) -> Any:
    """Plain YAML/JSON data: tuples to lists, paths to strings, mapping keys to strings."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict"):
        return _plain(value.to_dict())
    return value


def _write_yaml(path: Path, record: Mapping[str, Any]) -> None:
    """Write YAML atomically (temporary file in the same directory, then rename)."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        yaml.safe_dump(_plain(record), sort_keys=False, default_flow_style=False, width=100),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def warning(code: str, message: str, fields: Sequence[str] = ()) -> dict[str, Any]:
    """A `docs/results-format.md` §4.1 Warning."""
    return {"code": code, "message": message, "fields": list(fields)}


def file_sha256(path: str | Path) -> str:
    """Hex sha256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binary_identity(path: str | Path | None) -> dict[str, Any] | None:
    """Identity of an executable or library: path, size and sha256; `None` when unreadable."""
    if path is None:
        return None
    try:
        target = Path(path).expanduser().resolve()
        return {
            "path": str(target),
            "size_bytes": target.stat().st_size,
            "sha256": file_sha256(target),
        }
    except OSError:
        return None


def prompt_sha256(ids: Sequence[int], count: int | None = None) -> str:
    """sha256 of the little-endian uint32 bytes of `ids[:count]` (ADR-015)."""
    prompt = list(ids if count is None else ids[:count])
    return hashlib.sha256(struct.pack(f"<{len(prompt)}I", *prompt)).hexdigest()


def load_manifest(path: str | Path) -> tuple[list[int], str]:
    """Read a token-ID manifest (a JSON object with an `ids` list); return the ids and the sha256
    of the file."""
    target = Path(path).expanduser()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StoreError(f"cannot read manifest {target}: {exc}") from exc
    ids = data.get("ids") if isinstance(data, Mapping) else None
    if (
        not isinstance(ids, list)
        or not ids
        or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids)
    ):
        raise StoreError(f"manifest {target}: `ids` must be a non-empty list of integers >= 0")
    return ids, file_sha256(target)


def _git(repository: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repository), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout if completed.returncode == 0 else None


def git_state(repository: Path = REPO_ROOT) -> dict[str, Any]:
    """Commit and dirty flag of this repository (`null` when git or the repository is missing)."""
    commit = _git(repository, "rev-parse", "HEAD")
    status = _git(repository, "status", "--porcelain")
    return {
        "git_commit": commit.strip() if commit else None,
        "git_dirty": bool(status.strip()) if status is not None else None,
        "version": __version__,
    }


def environment_info() -> dict[str, Any]:
    """The `environment` block of run.yaml. Variables that look secret are dropped and only their
    names are listed."""
    variables: dict[str, str] = {}
    redacted: list[str] = []
    for name in sorted(os.environ):
        if not name.startswith(ENV_PREFIXES):
            continue
        if any(marker in name.upper() for marker in _SECRET_MARKERS):
            redacted.append(name)
        else:
            variables[name] = os.environ[name]
    glibc = platform.libc_ver()[1] if platform.libc_ver()[0] == "glibc" else None
    return {
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "kernel": platform.release(),
        "os": platform.platform(),
        "glibc": glibc or None,
        "python": platform.python_version(),
        "variables": variables,
        "redacted": redacted,
    }


def _config_warnings(*groups: Iterable[str]) -> list[dict[str, Any]]:
    """Map the loader's warning strings (`bench.config`) to Warning objects."""
    mapped = []
    for group in groups:
        for message in group:
            lowered = message.lower()
            if "revision" in lowered:
                code = "revision_unresolved"
            elif "manifest" in lowered:
                code = "manifest_not_built"
            elif "not a known" in lowered:
                code = "unknown_setting"
            else:
                code = "config_warning"
            mapped.append(warning(code, message))
    return mapped


# --------------------------------------------------------------------------------------------------
# Run directories
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Reservation:
    """A run id and its freshly created, empty directory."""

    run_id: str
    run_dir: Path
    started: datetime

    @property
    def campaign_dir(self) -> Path:
        return self.run_dir.parent


def campaign_dir(results_root: Path, campaign: str | None) -> Path:
    """`<results root>/<campaign>/`, or `<results root>/adhoc/` for an ad-hoc run."""
    return Path(results_root) / (campaign or ADHOC_CAMPAIGN)


def reserve_run(directory: Path, cell: Cell, started: datetime | None = None) -> Reservation:
    """Create `<directory>/<run id>/`. If the id exists, try `-2`, `-3`, ... (`bench.config`).
    Never reuses or empties a directory."""
    moment = started or datetime.now(timezone.utc)
    base = cell.run_id(moment)
    directory.mkdir(parents=True, exist_ok=True)
    suffix = 1
    while True:
        run_id = base if suffix == 1 else f"{base}-{suffix}"
        target = directory / run_id
        try:
            target.mkdir()
        except FileExistsError:
            suffix += 1
            continue
        logger.debug("reserved run directory %s", target)
        return Reservation(run_id=run_id, run_dir=target, started=moment)


# --------------------------------------------------------------------------------------------------
# Control pipe (harness side; drivers/README.md §3)
# --------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class PipeLog:
    """What the harness saw on the control pipe."""

    ready: list[int] = field(default_factory=list)
    done: int | None = None
    unexpected: list[str] = field(default_factory=list)


class ControlPipe:
    """The directory with the two FIFOs of `drivers/README.md` §3 and the harness side of the
    protocol: answer `ready k` with `go k`, note `done n`.

    FIFOs are opened non-blocking and polled, so a driver that dies before it opens its ends cannot
    hang the harness. The directory lives outside the results tree (FIFOs are never committed).
    """

    def __init__(self, directory: Path | None = None) -> None:
        self._owns = directory is None
        self._writer: int | None = None
        self.directory = Path(directory or tempfile.mkdtemp(prefix="bench-control-"))
        self.to_harness = self.directory / "to-harness"
        self.to_driver = self.directory / "to-driver"
        os.mkfifo(self.to_harness, 0o600)
        os.mkfifo(self.to_driver, 0o600)

    def serve(
        self,
        process: subprocess.Popen[bytes],
        *,
        on_ready: Callable[[int], None] | None = None,
        timeout_s: float | None = None,
    ) -> PipeLog:
        """Serve the driver until it exits. Raises `TimeoutError` after `timeout_s` seconds."""
        log = PipeLog()
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        reader = os.open(self.to_harness, os.O_RDONLY | os.O_NONBLOCK)
        self._writer = None
        pending = b""
        try:
            while True:
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError(f"driver did not finish within {timeout_s} s")
                self._try_open_writer()  # the driver opens `to-driver` before its first `ready`
                exited = process.poll() is not None  # read after this: nothing written is lost
                chunk = b""
                if select.select([reader], [], [], 0.02)[0] or exited:
                    try:
                        chunk = os.read(reader, 4096)
                    except BlockingIOError:
                        chunk = b""  # no writer connected (yet) and nothing buffered
                pending += chunk
                while b"\n" in pending:
                    raw, pending = pending.split(b"\n", 1)
                    self._handle(raw.decode("ascii", "replace"), process, log, on_ready)
                if exited and not chunk:
                    break
                if not chunk:
                    time.sleep(0.002)
        finally:
            os.close(reader)
            if self._writer is not None:
                os.close(self._writer)
                self._writer = None
        return log

    def _try_open_writer(self) -> int | None:
        """Open the write end of `to-driver` once the driver has its read end open (else ENXIO)."""
        if self._writer is None:
            try:
                self._writer = os.open(self.to_driver, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as exc:
                if exc.errno != errno.ENXIO:
                    raise
        return self._writer

    def _handle(
        self,
        line: str,
        process: subprocess.Popen[bytes],
        log: PipeLog,
        on_ready: Callable[[int], None] | None,
    ) -> None:
        parts = line.split()
        if len(parts) == 2 and parts[0] == "ready" and parts[1].isdigit():
            index = int(parts[1])
            log.ready.append(index)
            if on_ready is not None:
                on_ready(index)
            writer = self._try_open_writer()
            if writer is None:  # a driver that wrote `ready` has opened its read end
                log.unexpected.append(f"{line} (no reader on to-driver)")
                return
            os.write(writer, f"go {index}\n".encode("ascii"))
        elif len(parts) == 2 and parts[0] == "done" and parts[1].isdigit():
            log.done = int(parts[1])
        else:
            log.unexpected.append(line)
            logger.warning("unexpected line on the control pipe: %r", line)

    def close(self) -> None:
        for path in (self.to_harness, self.to_driver):
            try:
                path.unlink()
            except OSError:
                pass
        if self._owns:
            try:
                self.directory.rmdir()
            except OSError:
                pass


# --------------------------------------------------------------------------------------------------
# One cell
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ManifestInfo:
    """The prompt source of a cell. `path` is `None` for a synthetic manifest (written by the
    engine into the run directory)."""

    path: Path | None
    file_sha256: str | None
    prompt_sha256: str
    synthetic: bool = False


@dataclass(frozen=True, slots=True)
class RunResult:
    run_id: str
    run_dir: Path
    status: str  # valid | invalid
    reasons: tuple[dict[str, str], ...]
    summary: dict[str, Any]

    @property
    def valid(self) -> bool:
        return self.status == "valid"


def _directory_size(directory: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(directory):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


def _check(result: str, detail: str | None = None, value: Any = None) -> dict[str, Any]:
    return {"result": result, "detail": detail, "value": value}


def _checks(
    plan: CellPlan,
    exit_code: int | None,
    signal_name: str | None,
    collected: CollectedTrace | None,
    size_bytes: int,
    harness_error: str | None,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """The `checks` object of summary.json (docs/results-format.md §9) and the failing reasons."""
    checks: dict[str, Any] = {}
    failures: list[dict[str, str]] = []

    def fail(name: str, message: str, value: Any = None) -> None:
        checks[name] = _check("fail", message, value)
        failures.append({"check": name, "message": message})

    if harness_error is not None:
        fail("harness", harness_error)
    if signal_name is not None:
        fail("driver_exit", f"the driver was killed by {signal_name}", signal_name)
    elif exit_code is None:
        fail("driver_exit", "the driver did not run or its exit status is unknown")
    elif exit_code != 0:
        fail(
            "driver_exit",
            f"the driver exited with code {exit_code} (drivers/README.md §5)",
            exit_code,
        )
    else:
        checks["driver_exit"] = _check("pass", value=0)

    problems: list[Problem] = list(collected.problems) if collected else []
    if collected is None:
        checks["trace_valid"] = _check("skipped", "the trace was not collected")
    elif problems:
        fail("trace_valid", "; ".join(str(p) for p in problems), [p.code for p in problems])
    else:
        checks["trace_valid"] = _check("pass")

    def codes(*names: str) -> list[Problem]:
        return [p for p in problems if p.code in names]

    if collected is not None:
        for name, source_code in (
            ("output_length", "token_count"),
            ("merged_stream_items", "merged_stream_items"),
            ("manifest_hash", "manifest_mismatch"),
            ("request_count", "request_count"),
        ):
            found = codes(source_code)
            if found:
                fail(name, "; ".join(str(p) for p in found))
            else:
                checks[name] = _check("pass")
        wrong = [
            r.get("request_index")
            for r in collected.requests
            if isinstance(r, Mapping) and r.get("prompt_tokens") != plan.cell.input_tokens
        ]
        if wrong:
            fail(
                "prompt_length",
                f"prompt_tokens != {plan.cell.input_tokens} in request(s) {wrong}",
                wrong,
            )
        else:
            checks["prompt_length"] = _check("pass")
        if any(
            isinstance(r, Mapping) and r.get("manifest_sha256") != plan.manifest_sha256
            for r in collected.requests
        ) and "manifest_hash" not in {f["check"] for f in failures}:
            fail("manifest_hash", "a request carries a different manifest_sha256")
    for name, why in (
        ("placement_match", "placement evidence is collected in WP-4.3"),
        ("amx_prefill", "perf is not collected yet (WP-4.1)"),
        ("amx_unexpected", "perf is not collected yet (WP-4.1)"),
        ("no_multiplexing", "perf is not collected yet (WP-4.1)"),
        ("prefix_cache_off", "applies to vLLM only (WP-3.3)"),
        ("cv", "metrics are computed in WP-5.1"),
    ):
        checks[name] = _check("skipped", why)
    if size_bytes > SIZE_BUDGET_BYTES:
        checks["size_budget"] = _check(
            "warn", f"run directory is {size_bytes} bytes (budget {SIZE_BUDGET_BYTES})", size_bytes
        )
    else:
        checks["size_budget"] = _check("pass", value=size_bytes)
    return checks, failures


def _calibration() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    calibration = {
        "ddr_cas_bytes": {"value": 64, "source": "brief §4.5"},
        "hbm_cas_bytes": {"value": 32, "source": "brief §4.5 (not re-verified: V-PERF-2)"},
        "upi_flit_bytes": {"value": 64 / 9, "source": "unverified assumption (V-PERF-3)"},
        "roofline_gbps": {"value": None, "source": None},
        "ref_ghz": {"value": None, "source": None},
    }
    notes = [
        warning(
            "calibration_missing",
            "roofline_gbps and ref_ghz come from measurements on the node (Phase 4/5)",
            ["calibration.roofline_gbps", "calibration.ref_ghz"],
        )
    ]
    return calibration, notes


def _engine_block(plan: CellPlan, engine: Engine) -> dict[str, Any]:
    info = engine.describe()
    source = info["driver"]["source"]
    programs = info["driver"]["programs"]
    source_path = (REPO_ROOT / source) if not Path(source).is_absolute() else Path(source)
    try:
        program_sha = file_sha256(source_path)
    except OSError:
        program_sha = None
    info["driver"] = {
        "source": source,
        "program": programs.get(plan.cell.checkpoint),
        "program_sha256": program_sha,
    }
    info["patches"] = [{"path": name, "sha256": None} for name in info["patches"]]
    info["build"] = None
    info["resolved"] = None  # filled from engine/driver.json after the run
    info["kv_dtype"] = plan.kv_dtype
    return info


def _checkpoint_block(plan: CellPlan) -> dict[str, Any]:
    artifact = plan.artifact
    if artifact is None:  # the fake engine has no model artifact
        return {
            "class": plan.cell.checkpoint,
            "artifact": None,
            "weight_format": None,
            "group_size": None,
            "scale_dtype": None,
            "scale_storage_dtype": None,
            "activation_format": None,
            "lm_head_format": None,
            "embedding_format": None,
            "source_repo": None,
            "source_revision": None,
            "base_revision": None,
            "derived_by": None,
            "files": [],
        }
    block = {"class": plan.cell.checkpoint}
    block.update(artifact.to_dict())
    block.pop("family", None)
    block.pop("notes", None)
    block["files"] = []  # sha256 of every loaded file: recorded by `bench prepare` (WP-3.5)
    return block


def _model_block(plan: CellPlan) -> dict[str, Any]:
    model = plan.model
    return {
        "key": model.key,
        "hf_id": model.hf_id,
        "revision": model.revision,
        "mirror_of": model.mirror_of,
        "tokenizer": {
            "hf_id": model.tokenizer.hf_id,
            "revision": model.tokenizer.revision,
            "tokenizer_json_sha256": None,
        },
        "architecture": {
            name: {"value": fact.value, "source": fact.source}
            for name, fact in model.architecture.items()
        },
    }


@dataclass(slots=True)
class _Context:
    """Everything `execute_cell` needs to describe a run, gathered once."""

    plan: CellPlan
    engine: Engine
    placement_config: PlacementConfig
    placement: ResolvedPlacement
    topology: Topology
    suite: WorkloadSuite
    manifest: ManifestInfo
    reservation: Reservation
    campaign: str | None
    wrapper: list[str]
    run_warnings: list[dict[str, Any]]
    command: Command | None = None
    manifest_path: Path | None = None


def _relative_to(path: Path | None, base: Path) -> str | None:
    """`path` relative to `base` when inside it (synthetic inputs), else as given."""
    if path is None:
        return None
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def _run_record(ctx: _Context) -> dict[str, Any]:
    plan = ctx.plan
    shape = plan.shape
    calibration, calibration_notes = _calibration()
    workload = {
        "suite": ctx.suite.key,
        "shape_id": shape.id,
        "tag": shape.tag,
        "source": shape.source,
        "input_tokens": shape.input_tokens,
        "output_tokens": shape.output_tokens,
        "context_cap": shape.context_cap,
        "depth": shape.depth,
        "manifest": {
            "path": _relative_to(ctx.manifest_path, ctx.reservation.run_dir),
            "file_sha256": ctx.manifest.file_sha256,
            "prompt_sha256": ctx.manifest.prompt_sha256,
            "synthetic": ctx.manifest.synthetic,
        },
    }
    cell = plan.cell.to_dict()
    cell.pop("cell_id")
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": plan.run_id,
        "cell_id": plan.cell.cell_id,
        "campaign": ctx.campaign,
        "created_utc": _utc(ctx.reservation.started),
        "cell": cell,
        "engine": _engine_block(plan, ctx.engine),
        "model": _model_block(plan),
        "checkpoint": _checkpoint_block(plan),
        "workload": workload,
        "placement": {
            "key": ctx.placement_config.key,
            "tier": ctx.placement_config.tier,
            "sockets": ctx.placement_config.sockets,
            "socket": ctx.placement_config.socket,
            "resolved": ctx.placement.to_dict(),
            "wrapper": list(ctx.wrapper),
        },
        "protocol": plan.protocol.to_dict(),
        "amx_expected": plan.cell.amx_expected,
        "calibration": calibration,
        "topology": ctx.topology.snapshot(),
        "environment": environment_info(),
        "bench": git_state(),
        "command": ctx.command.to_dict() if ctx.command else None,
        "warnings": [*ctx.run_warnings, *calibration_notes],
    }


def _placement_record(ctx: _Context) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "requested": {"resolved": ctx.placement.to_dict(), "wrapper": list(ctx.wrapper)},
        "topology": ctx.topology.snapshot(),
        "snapshots": [],
        "measured": {"bytes_by_tier": {"hbm": None, "ddr": None}, "share_on_requested_tier": None},
        "variant_detected": None,
        "engine_reports": [],
        "warnings": [
            warning(
                "placement_report_unavailable",
                "numastat and numa_maps evidence is collected in WP-4.3",
                ["snapshots", "measured.bytes_by_tier", "measured.share_on_requested_tier"],
            ),
            *[w for w in ctx.run_warnings if w["code"] == "topology_not_provable"],
        ],
    }


_NOT_COMPUTED_FIELDS = (
    "metrics",
    "metrics_by_perf_group",
    "phases",
    "parameters",
    "load_s",
    "peak_rss_bytes",
    "rss_by_node_bytes",
)


def _index_row(ctx: _Context, summary: Mapping[str, Any]) -> dict[str, Any]:
    plan = ctx.plan
    artifact = plan.artifact
    protocol = plan.protocol
    row: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "campaign": ctx.campaign,
        "run_id": plan.run_id,
        "cell_id": plan.cell.cell_id,
        "status": summary["status"],
        "reasons": ";".join(reason["check"] for reason in summary["reasons"]) or None,
        "skip_reason": None,
        "engine": plan.engine.key,
        "variant": plan.engine.variant,
        "patched": plan.engine.patched,
        "model": plan.model.key,
        "checkpoint": plan.cell.checkpoint,
        "weight_format": artifact.weight_format if artifact else None,
        "kv_dtype": plan.kv_dtype,
        "placement": ctx.placement_config.key,
        "tier": ctx.placement_config.tier,
        "sockets": ctx.placement_config.sockets,
        "suite": ctx.suite.key,
        "shape_id": plan.shape.id,
        "tag": plan.shape.tag,
        "input_tokens": plan.cell.input_tokens,
        "output_tokens": plan.cell.output_tokens,
        "context_cap": plan.context_cap,
        "warmup_requests": protocol.warmup_requests,
        "measured_requests": protocol.measured_requests,
        "started_utc": _utc(ctx.reservation.started),
        "node": socket.gethostname(),
        "warnings_count": len(summary["warnings"]),
    }
    return row


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def append_index(directory: Path, row: Mapping[str, Any]) -> None:
    """Append one row to `<directory>/index.csv`, writing the header first if the file is new.
    Append-only: an existing file is never rewritten; a different header is an error."""
    path = directory / INDEX_FILE
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        if os.fstat(descriptor).st_size == 0:
            writer.writerow(INDEX_COLUMNS)
        else:
            with open(path, encoding="utf-8", newline="") as existing:
                header = next(csv.reader(existing), None)
            if header != list(INDEX_COLUMNS):
                raise StoreError(
                    f"{path}: header differs from schema {SCHEMA_VERSION}; not appending"
                )
        writer.writerow([_format_cell(row.get(name)) for name in INDEX_COLUMNS])
        os.write(descriptor, buffer.getvalue().encode("utf-8"))
    finally:
        os.close(descriptor)


def _log_ready(plan: CellPlan) -> Callable[[int], None]:
    def on_ready(index: int) -> None:
        group = plan.protocol.perf_group(index)
        logger.info(
            "request %d is ready; perf group %s would start here (perf switching: WP-4.1)",
            index,
            group,
        )

    return on_ready


def execute_cell(
    plan: CellPlan,
    engine: Engine,
    *,
    placement_config: PlacementConfig,
    placement: ResolvedPlacement,
    topology: Topology,
    suite: WorkloadSuite,
    manifest: ManifestInfo,
    reservation: Reservation,
    campaign: str | None = None,
    model_path: Path | None = None,
    manifest_path: Path | None = None,
    use_control_pipe: bool = True,
    timeout_s: float | None = None,
    on_ready: Callable[[int], None] | None = None,
) -> RunResult:
    """Run one cell through the engine lifecycle into `reservation.run_dir`.

    Returns the finished result: `status` `valid` or `invalid` (a driver or harness failure is an
    `invalid` run, never an exception). Raises `StoreError` only when the run directory is not
    empty (it is never reused) and `KeyboardInterrupt` after finalizing the interrupted run.
    `model_path` and `manifest_path` default to the engine's synthetic inputs
    (`write_synthetic_inputs`), which only test engines provide.
    """
    run_dir = reservation.run_dir
    if any(run_dir.iterdir()):
        raise StoreError(f"{run_dir} is not empty: a run directory is never reused")
    log = logger.getChild("run")
    wrapper_hook = getattr(engine, "placement_wrapper", None)
    wrapper = list(wrapper_hook(plan, placement)) if callable(wrapper_hook) else []
    run_warnings = _config_warnings(plan.engine.warnings, plan.model.warnings, suite.warnings)
    if manifest.synthetic:
        run_warnings.append(
            warning(
                "manifest_not_built",
                "the token-ID manifest is synthetic (generated, not a tokenized corpus)",
                ["workload.manifest"],
            )
        )
    run_warnings.append(
        warning(
            "build_not_recorded",
            "engine build facts are recorded by `bench build` (WP-3.6)",
            ["engine.build"],
        )
    )
    run_warnings.extend(warning("topology_not_provable", message) for message in topology.warnings)
    ctx = _Context(
        plan=plan,
        engine=engine,
        placement_config=placement_config,
        placement=placement,
        topology=topology,
        suite=suite,
        manifest=manifest,
        reservation=reservation,
        campaign=campaign,
        wrapper=wrapper,
        run_warnings=run_warnings,
        manifest_path=manifest_path,
    )

    process: subprocess.Popen[bytes] | None = None
    pipe: ControlPipe | None = None
    collected: CollectedTrace | None = None
    exit_code: int | None = None
    signal_name: str | None = None
    harness_error: str | None = None
    pipe_log: PipeLog | None = None
    interrupted = False
    try:
        # Inputs: the engine's own, unless the caller supplied them.
        if model_path is None or manifest_path is None:
            maker = getattr(engine, "write_synthetic_inputs", None)
            if not callable(maker):
                raise RuntimeError(
                    f"{plan.engine.key}: no model path or manifest was given and this engine "
                    "has no synthetic inputs"
                )
            synthetic_model, synthetic_manifest = maker(plan, run_dir)
            model_path = model_path or synthetic_model
            manifest_path = manifest_path or synthetic_manifest
        ctx.manifest_path = manifest_path
        if ctx.manifest.synthetic and ctx.manifest.file_sha256 is None:
            ctx.manifest = dataclasses.replace(ctx.manifest, file_sha256=file_sha256(manifest_path))
        if use_control_pipe:
            pipe = ControlPipe()
        paths = RunPaths(
            run_dir=run_dir,
            model_path=model_path,
            manifest_path=manifest_path,
            control_pipe=pipe.directory if pipe else None,
        )
        engine.prepare_cell(plan, paths)
        ctx.command = engine.command(plan, placement, paths)
        _write_yaml(run_dir / RUN_FILE, _run_record(ctx))  # before launch (results-format §7.1)
        log.info("launching %s: %s", plan.run_id, ctx.command.render())
        process = engine.launch(ctx.command, paths)
        if pipe is not None:
            try:
                pipe_log = pipe.serve(
                    process, on_ready=on_ready or _log_ready(plan), timeout_s=timeout_s
                )
            except TimeoutError as exc:
                harness_error = str(exc)
                process.kill()
        elif timeout_s is not None:
            try:
                process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                harness_error = f"driver did not finish within {timeout_s} s"
                process.kill()
        code = engine.teardown(process, grace_seconds=30.0)
        if code is not None and code < 0:
            signal_name = _signal_name(-code)
        else:
            exit_code = code
        collected = engine.collect(paths, cell=plan)
        if pipe_log is not None and pipe_log.unexpected:
            log.warning("control pipe: %s", pipe_log.unexpected)
    except KeyboardInterrupt:
        interrupted = True
        harness_error = "interrupted by the user"
    except Exception as exc:  # a harness or adapter failure still leaves an invalid run
        log.exception("%s: harness error", plan.run_id)
        harness_error = f"{type(exc).__name__}: {exc}"
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        if pipe is not None:
            pipe.close()

    if collected is None:
        try:
            collected = engine.collect(
                RunPaths(run_dir, model_path or Path("."), manifest_path or Path(".")), cell=plan
            )
        except Exception:  # nothing readable: the failure is reported through the checks
            collected = None
    if (
        process is not None
        and exit_code is None
        and signal_name is None
        and process.returncode is not None
    ):
        if process.returncode < 0:
            signal_name = _signal_name(-process.returncode)
        else:
            exit_code = process.returncode

    result = _finalize(ctx, collected, exit_code, signal_name, harness_error)
    if interrupted:
        raise KeyboardInterrupt
    return result


def _finalize(
    ctx: _Context,
    collected: CollectedTrace | None,
    exit_code: int | None,
    signal_name: str | None,
    harness_error: str | None,
) -> RunResult:
    plan, run_dir = ctx.plan, ctx.reservation.run_dir
    # run.yaml: complete it where the driver told us what it resolved, or write it if the harness
    # failed before it could be written.
    resolved = None
    if collected is not None and isinstance(collected.driver_info, Mapping):
        resolved = collected.driver_info.get("resolved")
    record = _run_record(ctx)
    record["engine"]["resolved"] = resolved
    if resolved is None:
        record["warnings"].append(
            warning(
                "driver_resolved_unavailable",
                "engine/driver.json was not written, so engine.resolved is unknown",
                ["engine.resolved"],
            )
        )
    _write_yaml(run_dir / RUN_FILE, record)
    write_json(run_dir / PLACEMENT_FILE, _placement_record(ctx))

    size_bytes = _directory_size(run_dir)  # excludes summary.json itself, written next
    checks, reasons = _checks(plan, exit_code, signal_name, collected, size_bytes, harness_error)
    warnings = list(record["warnings"])
    warnings.append(
        warning(
            "metrics_not_computed",
            "metrics are computed in WP-5.1",
            list(_NOT_COMPUTED_FIELDS),
        )
    )
    warnings.append(
        warning(
            "perf_unavailable",
            "perf counter collection is implemented in WP-4.1; no perf series were written",
            ["perf", "phases"],
        )
    )
    warnings.append(
        warning(
            "rapl_unavailable",
            "RAPL power collection is implemented in WP-4.2; no power.csv.gz was written",
            ["power"],
        )
    )
    warnings.append(
        warning(
            "placement_report_unavailable",
            "placement evidence is collected in WP-4.3",
            ["rss_by_node_bytes"],
        )
    )
    if size_bytes > SIZE_BUDGET_BYTES:
        warnings.append(
            warning("size_budget", f"run directory is {size_bytes} bytes", ["size_bytes"])
        )
    requests = collected.requests if collected is not None else []
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": plan.run_id,
        "cell_id": plan.cell.cell_id,
        "status": "invalid" if reasons else "valid",
        "reasons": reasons,
        "warnings": warnings,
        "checks": checks,
        "driver_exit_code": exit_code,
        "requests": {
            "warmup": plan.protocol.warmup_requests,
            "measured": plan.protocol.measured_requests,
            "written": len(requests),
        },
        "parameters": None,
        "load_s": None,
        "peak_rss_bytes": None,
        "rss_by_node_bytes": None,
        "metrics": None,
        "metrics_by_perf_group": None,
        "phases": None,
        "perf": {
            "available": False,
            "groups": None,
            "interval_ms": None,
            "alignment": None,
            "min_running_pct": None,
        },
        "power": {"available": False, "source": None, "domains": [], "idle_baseline": None},
        "size_bytes": size_bytes,
    }
    if signal_name is not None:
        summary["driver_signal"] = signal_name
    write_json(run_dir / SUMMARY_FILE, summary)
    try:
        append_index(ctx.reservation.campaign_dir, _index_row(ctx, summary))
    except (OSError, StoreError) as exc:  # the run stays; the index problem is reported loudly
        logger.error("%s: could not append to %s: %s", plan.run_id, INDEX_FILE, exc)
    logger.info("%s: %s %s", plan.run_id, summary["status"], [r["check"] for r in reasons])
    return RunResult(
        run_id=plan.run_id,
        run_dir=run_dir,
        status=summary["status"],
        reasons=tuple(reasons),
        summary=summary,
    )
