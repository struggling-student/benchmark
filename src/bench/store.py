"""The results store: run directories, provenance, the control pipe and the run lifecycle.

Layout and every field: `docs/results-format.md`. This module implements, for one cell:

1. `reserve_run` creates `<campaign dir>/<run id>/` and never reuses a name (`-2`, `-3`, ... on a
   collision, `config.parse_run_id`); `execute_cell` refuses a directory that is not empty.
2. `run.yaml` is written before the driver starts (resolved configs, cell, protocol, provenance,
   topology, resolved placement, command). Only `engine.resolved` is filled in afterwards, from the
   driver's own `engine/driver.json`.
3. The driver runs as a subprocess. With a control pipe the harness answers `ready k` with `go k`
   and `done n` with `bye` (`ControlPipe`, driver contract 1.1).
4. Monitors (Phase 4, ADR-031) observe the run: `start(ctx)` before launch, `on_process(pid)` right
   after it, `on_ready(k, group)` before `go k` (the perf group switch, ADR-016), the optional
   `on_done(n)` at `done n` (ADR-034), and `stop()` after the driver exited, also on failure. The
   perf probe runs before the driver command is built: without perf, `protocol.perf_cycle` is
   `[none]` (results-format §7.1). A monitor that raises is recorded as a `monitor_error` warning
   and never stops the run. The default set is `default_monitors`; `execute_cell(monitors=...)`
   replaces it (tests, stand-ins).
5. Finalize (`_finalize`), after the monitors stopped. `summary.json` gets the monitors' fragments
   (`perf`, `power`, `peak_rss_bytes`, `process_tree`, `rss_by_node_bytes`); `power.idle_baseline`
   points at the campaign's `idle/` baseline when there is one. Then the metrics
   (`bench.metrics.compute_summary_metrics`, WP-5.1): `parameters`, `load_s`, `metrics`,
   `metrics_by_perf_group`, `phases` into `summary.json`, and each request's metrics into its
   `requests.jsonl` line. The driver appends that file while it runs; at finalize the harness
   writes it once more, with `"metrics"` spliced into every line and every other byte kept, as one
   atomic replace (results-format §7.2); it is never touched again. Then the validity checks
   (`bench.checks.evaluate_run`, WP-5.2) on the directory: `checks`, `status`, `reasons`,
   `variant_detected`, `variant_check`, plus the store's own `harness` check (the harness got
   through the run and its finalization). A metrics or checks stage that raises becomes a
   `finalize_error` warning and a failed `harness` check: the run is `invalid`, never lost.
6. One row is appended to `<campaign dir>/index.csv` (status, reasons, medians, CVs, `cv_flag`).
7. A valid campaign run updates `<campaign dir>/agreement.csv` (`bench.checks.write_agreement`,
   idempotent and append-only); ad-hoc runs do not (`_update_agreement`).

A failed, crashed or killed driver, or a harness error, still leaves a run directory with
`status: invalid` and the reason (brief §4.6). So does SIGTERM or SIGHUP to the harness (a Slurm
time limit, `scancel`): the driver tree is killed, the run is finalized with the `harness` reason
`terminated: SIGTERM` and its index row, then `Terminated` is raised (R-2). Only SIGKILL leaves a
run directory without `summary.json`. Nothing is deleted or overwritten (brief §12 rule 6).

`run.yaml` `environment.variables` holds the values of the run-describing variables only; the other
`BENCH_*` variables (private site values from the cluster env file) and secret-looking names are
listed by name in `environment.redacted` (R-2, `RUN_DESCRIBING_BENCH_VARIABLES`).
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
import re
import select
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import yaml

from . import __version__
from .artifacts import ArtifactError
from .calibration import resolve as calibration_resolve
from .checks import CHECK_NAMES, CheckResult, cv_flag, evaluate_run, index_status, write_agreement
from .config import (
    KEY_PATTERN,
    REPO_ROOT,
    Cell,
    PlacementConfig,
    WorkloadSuite,
)
from .engines.base import CellPlan, CollectedTrace, Command, Engine, RunPaths
from .metrics import MetricsResult, compute_summary_metrics, inputs_from_run_yaml
from .monitor import MonitorContext, MonitorResult, warning_from_text
from .placement import harness_cpus
from .sitepaths import collect_roots, redact
from .topology import Topology
from .trace import REQUESTS_FILE, write_json
from .types import ResolvedPlacement

__all__ = [
    "INDEX_COLUMNS",
    "SCHEMA_VERSION",
    "ControlPipe",
    "ManifestInfo",
    "MonitorFactory",
    "MonitorSetup",
    "PipeLog",
    "Reservation",
    "RunResult",
    "StoreError",
    "Terminated",
    "binary_identity",
    "campaign_dir",
    "default_monitors",
    "environment_info",
    "execute_cell",
    "file_sha256",
    "git_state",
    "idle_dir_for",
    "idle_node_dir_name",
    "load_manifest",
    "prompt_sha256",
    "reserve_run",
    "terminate_on_signals",
]

SCHEMA_VERSION = "1.0"
ADHOC_CAMPAIGN = "adhoc"
#: Name prefix of the temporary control-pipe directory (`tempfile.mkdtemp`; `bench.publish`).
CONTROL_DIR_PREFIX = "bench-control-"
INDEX_FILE = "index.csv"
RUN_FILE = "run.yaml"
SUMMARY_FILE = "summary.json"
PLACEMENT_FILE = "placement.json"
IDLE_DIR = "idle"
IDLE_SUMMARY_FILE = "summary.json"
IDLE_RECORD_FILE = "idle.yaml"
#: A later node's idle baseline: `idle/nodes/<hostname>/` (ADR-039; the first node's is `idle/`).
IDLE_NODES_DIR = "nodes"
_SAFE_NODE_NAME = re.compile(r"[^A-Za-z0-9._-]")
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
#: `BENCH_*` variables whose VALUES describe the run itself and are recorded (R-2, F4). Rule: a
#: `BENCH_*` value is kept only when it changes what the engine or harness does in this run and
#: holds no site detail: the log level (`bench.logging`), the vLLM memory nodes the patched worker
#: reads and the in-image worker path override (`bench.engines.vllm_patch`), the cpuset-guard test
#: override (ADR-040) and the fake engine's synthetic behaviour (`bench.engines.fake`). Every other
#: `BENCH_*` variable (the cluster env file's `BENCH_SLURM_*`, `BENCH_CONFIG`, `BENCH_CACHE`,
#: `BENCH_*_ROOT`, `BENCH_VENV`, `BENCH_MODULES`, ...) holds private site values (brief §7,
#: ADR-041): only its name is recorded, in `environment.redacted`.
RUN_DESCRIBING_BENCH_VARIABLES = frozenset(
    {
        "BENCH_LOG_LEVEL",
        "BENCH_VLLM_MEMORY_NODES",
        "BENCH_VLLM_IMAGE_CPU_WORKER",
        "BENCH_TEST_ALLOWED_CPUS",
    }
)
RUN_DESCRIBING_BENCH_PREFIXES = ("BENCH_FAKE_",)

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


def _value_is_private(name: str) -> bool:
    """True when only the name of `name` may be recorded: it looks secret, or it is a `BENCH_*`
    variable outside the run-describing allowlist (`RUN_DESCRIBING_BENCH_VARIABLES`)."""
    if any(marker in name.upper() for marker in _SECRET_MARKERS):
        return True
    if name.startswith("BENCH_"):
        return not (
            name in RUN_DESCRIBING_BENCH_VARIABLES or name.startswith(RUN_DESCRIBING_BENCH_PREFIXES)
        )
    return False


def environment_info() -> dict[str, Any]:
    """The `environment` block of run.yaml. Variables that look secret, and `BENCH_*` variables
    that do not describe the run (private site values, R-2), are dropped and only their names are
    listed in `redacted`."""
    variables: dict[str, str] = {}
    redacted: list[str] = []
    for name in sorted(os.environ):
        if not name.startswith(ENV_PREFIXES):
            continue
        if _value_is_private(name):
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


def campaign_name_problem(campaign: str) -> str | None:
    """Why `campaign` cannot name a campaign directory, or `None`. A name is one path component in
    the config-key alphabet (`config.KEY_PATTERN`): a path such as `/abs/pilot.yaml` or `../x`
    would otherwise put results outside the results root (`Path(root) / "/abs"` is `/abs`)."""
    if not KEY_PATTERN.match(campaign):
        return (
            f"campaign name {campaign!r} must match {KEY_PATTERN.pattern} "
            "(lowercase letters, digits, '.', '-'; no path)"
        )
    return None  # the first character is a letter or digit, so `.` and `..` cannot match


def campaign_dir(results_root: Path, campaign: str | None) -> Path:
    """`<results root>/<campaign>/`, or `<results root>/adhoc/` for an ad-hoc run. Raises
    `ValueError` for a name that is not a plain campaign name (`campaign_name_problem`)."""
    if campaign is not None:
        problem = campaign_name_problem(campaign)
        if problem:
            raise ValueError(problem)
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
    protocol: answer `ready k` with `go k`, answer `done n` with `bye`.

    FIFOs are opened non-blocking and polled, so a driver that dies before it opens its ends cannot
    hang the harness. The directory lives outside the results tree (FIFOs are never committed).
    """

    def __init__(self, directory: Path | None = None) -> None:
        self._owns = directory is None
        self._writer: int | None = None
        self._said_bye = False
        self.directory = Path(directory or tempfile.mkdtemp(prefix=CONTROL_DIR_PREFIX))
        self.to_harness = self.directory / "to-harness"
        self.to_driver = self.directory / "to-driver"
        os.mkfifo(self.to_harness, 0o600)
        os.mkfifo(self.to_driver, 0o600)

    def serve(
        self,
        process: subprocess.Popen[bytes],
        *,
        on_ready: Callable[[int], None] | None = None,
        on_done: Callable[[int], None] | None = None,
        timeout_s: float | None = None,
    ) -> PipeLog:
        """Serve the driver until it exits. Raises `TimeoutError` after `timeout_s` seconds.

        `on_ready(k)` runs before `go k` is written and `on_done(n)` before `bye` is written: the
        driver waits for both, so it is alive while they run (`done n` comes after the last
        request, `bye` lets the driver tear down; ADR-034 amendment). `to-driver` is closed right
        after `bye`, and also when this method raises (a timeout, a failing callback): end of file
        ends the driver's wait for `bye` as well, so the driver never waits for a harness that has
        given up."""
        log = PipeLog()
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        reader = os.open(self.to_harness, os.O_RDONLY | os.O_NONBLOCK)
        self._writer = None
        self._said_bye = False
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
                    self._handle(
                        raw.decode("ascii", "replace"), log, on_ready, on_done, deadline, timeout_s
                    )
                if exited and not chunk:
                    break
                if not chunk:
                    time.sleep(0.002)
        finally:
            os.close(reader)
            self._close_writer()
        return log

    def _try_open_writer(self) -> int | None:
        """Open the write end of `to-driver` once the driver has its read end open (else ENXIO).
        Never again after `bye`: the driver reads end of file from then on."""
        if self._writer is None and not self._said_bye:
            try:
                self._writer = os.open(self.to_driver, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as exc:
                if exc.errno != errno.ENXIO:
                    raise
        return self._writer

    def _close_writer(self) -> None:
        if self._writer is not None:
            os.close(self._writer)
            self._writer = None

    def _handle(
        self,
        line: str,
        log: PipeLog,
        on_ready: Callable[[int], None] | None,
        on_done: Callable[[int], None] | None = None,
        deadline: float | None = None,
        timeout_s: float | None = None,
    ) -> None:
        parts = line.split()
        if len(parts) == 2 and parts[0] == "ready" and parts[1].isdigit() and not self._said_bye:
            index = int(parts[1])
            log.ready.append(index)
            if on_ready is not None:
                on_ready(index)
            writer = self._try_open_writer()
            if writer is None:  # a driver that wrote `ready` has opened its read end
                log.unexpected.append(f"{line} (no reader on to-driver)")
                return
            os.write(writer, f"go {index}\n".encode("ascii"))
        elif len(parts) == 2 and parts[0] == "done" and parts[1].isdigit() and not self._said_bye:
            log.done = int(parts[1])
            if on_done is not None:
                on_done(log.done)  # the driver waits for `bye`: it is alive while this runs
            if deadline is not None and time.monotonic() > deadline:
                # no `bye` from a harness that has given up: serve() closes to-driver (end of file)
                raise TimeoutError(f"driver did not finish within {timeout_s} s")
            self._say_bye(line, log)
        else:
            log.unexpected.append(line)
            logger.warning("unexpected line on the control pipe: %r", line)

    def _say_bye(self, line: str, log: PipeLog) -> None:
        """Write `bye` and close `to-driver` (drivers/README.md §2 step 6)."""
        writer = self._try_open_writer()
        self._said_bye = True
        if writer is None:  # a driver that wrote `done` has its read end open
            log.unexpected.append(f"{line} (no reader on to-driver)")
            return
        try:
            os.write(writer, b"bye\n")
        except BrokenPipeError:  # the driver is gone already: nothing waits for `bye`
            log.unexpected.append(f"{line} (to-driver closed before bye)")
        finally:
            self._close_writer()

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
# Monitors (ADR-031 lifecycle; the monitor modules never touch the store)
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MonitorSetup:
    """What a monitor factory knows when it builds the monitors of one run: the cell (its protocol
    as configured, before a missing perf turns `perf_cycle` into `[none]`), the placement, the
    topology and the `numactl`/`taskset` prefix of the driver command."""

    plan: CellPlan
    placement: ResolvedPlacement
    topology: Topology
    wrapper: tuple[str, ...]


#: Builds the monitors of one run. Each monitor follows `bench.monitor.Monitor` (duck-typed).
MonitorFactory = Callable[[MonitorSetup], Sequence[Any]]

#: Where each known monitor writes, relative to the run directory (results-format §3, ADR-032 to
#: ADR-034): perf under `perf/`; RAPL (`power.csv.gz`), process (`process.csv.gz`) and placement
#: (`placement.json`, `placement/…`) at the top. Any other monitor gets `<run dir>/<name>/`.
MONITOR_OUTPUT_DIRS: Mapping[str, str] = {
    "perf": "perf",
    "rapl": "",
    "process": "",
    "placement": "",
    "sched": "",
}

#: summary.json fields a monitor fills; named in a `monitor_error` warning when it fails.
_MONITOR_FIELDS: Mapping[str, tuple[str, ...]] = {
    "perf": ("perf", "phases"),
    "rapl": ("power",),
    "process": ("peak_rss_bytes",),
    "placement": ("rss_by_node_bytes",),
    "sched": ("sched",),
}

#: summary.json fields that only the store writes; a monitor fragment cannot replace them.
_STORE_FIELDS = frozenset(
    {
        "schema_version",
        "run_id",
        "cell_id",
        "status",
        "reasons",
        "warnings",
        "checks",
        "driver_exit_code",
        "driver_signal",
        "requests",
        "size_bytes",
        "monitors",
        # filled at finalize from bench.metrics (WP-5.1) and bench.checks (WP-5.2)
        "parameters",
        "load_s",
        "metrics",
        "metrics_by_perf_group",
        "phases",
        "variant_detected",
        "variant_check",
        "threads",
    }
)

#: summary.json fields that a monitor of the default set provides (results-format §7.5).
_MONITORED_FIELDS = ("perf", "power", "peak_rss_bytes", "rss_by_node_bytes", "sched")


def default_monitors(setup: MonitorSetup) -> list[Any]:
    """The Phase 4 monitors: perf (probed here, before the driver command exists, ADR-032), RAPL,
    process RSS and placement evidence, after the scheduler evidence of ADR-048, which must read
    first at the end of a request. Without perf, powercap or `/proc` (macOS) each one returns
    `None` fields plus warnings that name the reason."""
    from .engines.vllm import WORKER_COMMS as VLLM_WORKER_COMMS
    from .monitor.perf import PerfMonitor, probe_perf
    from .monitor.placement import PlacementMonitor
    from .monitor.process import ProcessMonitor
    from .monitor.rapl import RaplMonitor
    from .monitor.sched import SchedMonitor

    probe = probe_perf(xeon_max=setup.topology.xeon_max)
    return [
        SchedMonitor(*harness_cpus(setup.topology, setup.placement)),
        PerfMonitor(probe=probe),
        RaplMonitor(),
        ProcessMonitor(),
        PlacementMonitor(
            # TinyLlama.c reports its own page placement (brief §6.2): a missing report warns
            expect_engine_report=setup.plan.engine.family == "tinyllama",
            wrapper_argv=list(setup.wrapper),
            # vLLM's frontend and EngineCore float; its workers are the placed processes (ADR-042)
            worker_comms=VLLM_WORKER_COMMS if setup.plan.engine.family == "vllm" else (),
        ),
    ]


@dataclass(slots=True)
class _Slot:
    monitor: Any
    name: str
    output_dir: Path | None = None
    started: bool = False  # start() was called (it may have raised)
    usable: bool = True  # False once start() raised: no further hooks except stop()
    result: MonitorResult | None = None
    errors: list[str] = field(default_factory=list)


class _Monitors:
    """Drives a set of monitors through the ADR-031 lifecycle. Every call is guarded: a monitor
    that raises gets a `monitor_error` warning naming it and the exception type, the others go on
    and the run is never stopped by it."""

    def __init__(self, monitors: Sequence[Any] = ()) -> None:
        self.slots: list[_Slot] = []
        self.warnings: list[dict[str, Any]] = []
        self._reported: set[tuple[str, str, str]] = set()
        for index, monitor in enumerate(monitors):
            name = getattr(monitor, "name", None)
            if not isinstance(name, str) or not name:
                name = f"{type(monitor).__name__}-{index}"
            self.slots.append(_Slot(monitor, name))

    @classmethod
    def build(
        cls, factory: MonitorFactory | Sequence[Any] | None, setup: MonitorSetup
    ) -> _Monitors:
        if factory is None:
            factory = default_monitors
        if not callable(factory):
            return cls(list(factory))
        try:
            return cls(list(factory(setup)))
        except Exception as exc:  # no monitor: the run still happens, without evidence
            logger.exception("%s: the monitor factory failed", setup.plan.run_id)
            built = cls()
            built.warnings.append(
                warning(
                    "monitor_error",
                    f"the monitor factory raised {type(exc).__name__}: {exc}; "
                    "this run has no monitors",
                    list(_MONITORED_FIELDS),
                )
            )
            return built

    def _guard(self, slot: _Slot, hook: str, call: Callable[[], Any]) -> tuple[bool, Any]:
        try:
            return True, call()
        except Exception as exc:
            message = f"monitor {slot.name} raised {type(exc).__name__} in {hook}: {exc}"
            slot.errors.append(message)
            logger.warning("%s", message, exc_info=True)
            key = (slot.name, hook.split("(")[0], type(exc).__name__)
            if key not in self._reported:  # once per monitor, hook and exception type
                self._reported.add(key)
                fields = list(_MONITOR_FIELDS.get(slot.name, ()))
                self.warnings.append(warning("monitor_error", message, fields))
            return False, None

    def perf_status(self) -> tuple[bool, str]:
        """Whether perf counters will be collected: a monitor named `perf` whose `probe` (a
        `bench.monitor.perf.PerfProbe`, taken before the driver command) is available."""
        for slot in self.slots:
            if slot.name != "perf":
                continue
            probe = getattr(slot.monitor, "probe", None)
            if probe is None:
                return False, "the perf monitor was built without a probe"
            if getattr(probe, "available", False) is True:
                return True, ""
            return False, str(getattr(probe, "reason", None) or "the perf probe failed")
        return False, "no perf monitor in this run's monitor set"

    def start(self, context_for: Callable[[_Slot], MonitorContext]) -> None:
        for slot in self.slots:
            slot.started = True

            def begin(slot: _Slot = slot) -> None:
                ctx = context_for(slot)
                slot.output_dir = ctx.output_dir
                ctx.output_dir.mkdir(parents=True, exist_ok=True)
                slot.monitor.start(ctx)

            slot.usable, _ = self._guard(slot, "start", begin)

    def on_process(self, pid: int) -> None:
        for slot in self.slots:
            if slot.usable:
                self._guard(slot, "on_process", lambda s=slot: s.monitor.on_process(pid))

    def on_ready(self, request_index: int, group: str | None) -> None:
        for slot in self.slots:
            if slot.usable:
                self._guard(
                    slot,
                    f"on_ready({request_index})",
                    lambda s=slot: s.monitor.on_ready(request_index, group),
                )
        for slot in self.slots:  # ADR-048: the last thing before `go`
            hook = getattr(slot.monitor, "on_go", None)
            if slot.usable and callable(hook):
                self._guard(slot, f"on_go({request_index})", lambda h=hook: h(request_index))

    def on_done(self, requests_done: int) -> None:
        for slot in self.slots:
            hook = getattr(slot.monitor, "on_done", None)
            if slot.usable and callable(hook):
                self._guard(slot, f"on_done({requests_done})", lambda h=hook: h(requests_done))

    def stop(self) -> None:
        """Stop every started monitor (also one whose `start` raised: it may hold a thread or a
        perf process). Call only after the driver exited."""
        for slot in self.slots:
            if not slot.started or slot.result is not None:
                continue
            ok, result = self._guard(slot, "stop", slot.monitor.stop)
            if not ok:
                continue
            if not isinstance(result, MonitorResult):
                message = (
                    f"monitor {slot.name}: stop() returned {type(result).__name__}, "
                    "not a MonitorResult; its results are dropped"
                )
                slot.errors.append(message)
                fields = list(_MONITOR_FIELDS.get(slot.name, ()))
                self.warnings.append(warning("monitor_error", message, fields))
                continue
            slot.result = result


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


# --------------------------------------------------------------------------------------------------
# SIGTERM / SIGHUP (R-2, F3): a Slurm time limit or `scancel` finalizes the run instead of losing it
# --------------------------------------------------------------------------------------------------

#: Signals that end a run the way Ctrl-C does: the driver tree and the monitors are torn down, the
#: run is finalized `invalid` with the `harness` reason `terminated: <SIGNAL>`, its index row is
#: appended, then `Terminated` propagates (`bench` exits 128 + the signal number).
TERMINATING_SIGNALS = (signal.SIGTERM, signal.SIGHUP)
#: Harness reason text of a terminated run (results-format §4.2 Reason message).
TERMINATED_REASON = "terminated: {signal}"


class Terminated(KeyboardInterrupt):
    """A terminating signal (`TERMINATING_SIGNALS`) arrived. A subclass of `KeyboardInterrupt`, so
    every path that already cleans up after Ctrl-C cleans up after it too. `result` is the run that
    was finalized because of it (`None` when no run was in flight)."""

    def __init__(self, signal_name: str, signal_number: int) -> None:
        super().__init__(signal_name)
        self.signal_name = signal_name
        self.signal_number = signal_number
        self.result: RunResult | None = None

    @property
    def exit_code(self) -> int:
        return 128 + self.signal_number


@dataclass(slots=True)
class _SignalState:
    depth: int = 0  # nested `terminate_on_signals` installs
    shield: int = 0  # > 0 while a run is being torn down and finalized
    raised: bool = False  # the first signal was raised; later ones are only remembered
    pending: Terminated | None = None  # a signal that arrived while shielded


_SIGNALS = _SignalState()


def _on_terminating_signal(number: int, frame: Any) -> None:
    del frame
    name = _signal_name(number)
    if _SIGNALS.raised or _SIGNALS.shield:
        logger.warning("%s received while a run is being finalized: finishing that first", name)
        if _SIGNALS.pending is None:
            _SIGNALS.pending = Terminated(name, number)
        return
    _SIGNALS.raised = True
    logger.warning("%s received: stopping the run in flight and finalizing it invalid", name)
    raise Terminated(name, number)


@contextmanager
def terminate_on_signals() -> Iterator[None]:
    """Map SIGTERM and SIGHUP to `Terminated` while the block runs (main thread only; elsewhere a
    no-op). Nested uses share one state, reset when the outermost block exits."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {number: signal.getsignal(number) for number in TERMINATING_SIGNALS}
    for number in TERMINATING_SIGNALS:
        signal.signal(number, _on_terminating_signal)
    _SIGNALS.depth += 1
    try:
        yield
    finally:
        _SIGNALS.depth -= 1
        if _SIGNALS.depth == 0:
            _SIGNALS.shield, _SIGNALS.raised, _SIGNALS.pending = 0, False, None
        for number, handler in previous.items():
            signal.signal(number, handler)


def _take_pending_signal() -> Terminated | None:
    pending, _SIGNALS.pending = _SIGNALS.pending, None
    return pending


def _kill_tree(process: subprocess.Popen[bytes] | None) -> None:
    """SIGKILL the driver and every process it started (vLLM workers, container helpers: the driver
    shares the harness's process group, so the tree is found through psutil), then reap the
    driver. Processes already gone are ignored."""
    if process is None or process.poll() is not None:
        return
    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.Error:
        children = []
    process.kill()
    for child in children:
        try:
            child.kill()
        except psutil.Error:
            pass
    process.wait()
    psutil.wait_procs(children, timeout=5.0)


def _check(result: str, detail: str | None = None, value: Any = None) -> dict[str, Any]:
    return {"result": result, "detail": detail, "value": value}


def _fold_engine_problems(
    collected: CollectedTrace | None, checks: dict[str, Any], reasons: list[dict[str, str]]
) -> None:
    """The adapter's own findings from `Engine.collect` (a missing `engine/driver.json`, vLLM
    `kv_dtype_mismatch`, ...) fail `trace_valid`, as they did before I-3. Problems that
    `bench.checks` already reported (same text in its detail) are not repeated."""
    if collected is None or not collected.problems:
        return
    current = checks.get("trace_valid") or {}
    prior = current.get("detail") if current.get("result") == "fail" else None
    extra = [p for p in collected.problems if str(p) not in (prior or "")]
    if not extra:
        return
    detail = "; ".join(str(p) for p in extra)
    value = current.get("value") if isinstance(current.get("value"), list) else []
    checks["trace_valid"] = _check(
        "fail",
        "; ".join(text for text in (prior, detail) if text),
        [*value, *(p.code for p in extra)],
    )
    if not any(reason["check"] == "trace_valid" for reason in reasons):
        reasons.append({"check": "trace_valid", "message": detail})


def _calibration(topology: Topology) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Byte factors from `bench.monitor.markers`' sources, `roofline_gbps` and `ref_ghz` from the
    measured calibration file of this CPU type (`bench.calibration`, ADR-043), null with a
    `calibration_missing` warning where none applies."""
    calibration: dict[str, Any] = {
        "ddr_cas_bytes": {"value": 64, "source": "brief §4.5"},
        "hbm_cas_bytes": {"value": 32, "source": "brief §4.5 (not re-verified: V-PERF-2)"},
        "upi_flit_bytes": {"value": 64 / 9, "source": "unverified assumption (V-PERF-3)"},
    }
    measured, notes = calibration_resolve(topology)
    calibration.update(measured)
    return calibration, notes


def _engine_block(plan: CellPlan, engine: Engine, warnings: list[dict[str, Any]]) -> dict[str, Any]:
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
    records = tuple(getattr(engine, "patch_records", ()) or ())  # set when the command was built
    info["patches"] = (
        [dict(record) for record in records]
        if records
        else [{"path": name, "sha256": None} for name in info["patches"]]
    )
    try:
        info["build"] = engine.build_block(plan)
    except ArtifactError as exc:
        info["build"] = None
        warnings.append(
            warning("build_not_recorded", f"build record unreadable: {exc}", ["engine.build"])
        )
    else:
        if info["build"] is None and plan.engine.family != "fake":
            warnings.append(
                warning(
                    "build_not_recorded",
                    f"no build of {plan.engine.key} recorded: run `bench build {plan.engine.key}`",
                    ["engine.build"],
                )
            )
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
    monitors: _Monitors | None = None
    control_dir: Path | None = None


def _relative_to(path: Path | None, base: Path) -> str | None:
    """`path` relative to `base` when inside it (synthetic inputs), else as given."""
    if path is None:
        return None
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


#: Environment variables whose absolute-path values are site roots besides the private `BENCH_*`
#: ones (`environment_info`): the Hugging Face caches and the temporary directory.
SITE_ROOT_VARIABLES = ("HF_HOME", "HF_HUB_CACHE", "TMPDIR")


def site_roots(named: list[tuple[str, Path | None]] = ()) -> list[Any]:
    """Site roots written as `${NAME}` (`bench.sitepaths`, STATUS follow-up (a)): `named` plus the
    checkout (`REPO`), the home directory (`HOME`), every private `BENCH_*` variable and
    `SITE_ROOT_VARIABLES` whose value is an absolute path."""
    private_bench = [
        name for name in os.environ if name.startswith("BENCH_") and _value_is_private(name)
    ]
    return collect_roots(
        [*named, ("REPO", REPO_ROOT), ("HOME", Path.home())],
        env_names=[*private_bench, *SITE_ROOT_VARIABLES],
    )


def _site_roots(ctx: _Context) -> list[Any]:
    run_dir = ctx.reservation.run_dir
    return site_roots(
        [
            ("RUN_DIR", run_dir),
            ("RESULTS_ROOT", run_dir.parent.parent),
            ("CONTROL_DIR", ctx.control_dir),
        ]
    )


def _write_run_yaml(ctx: _Context, record: dict[str, Any]) -> None:
    """Write `run.yaml` with site roots as `${NAME}` tokens; `environment.path_tokens` lists the
    names used (results-format §7.1)."""
    used: set[str] = set()
    redacted = redact(record, _site_roots(ctx), used)
    redacted["environment"]["path_tokens"] = sorted(used)
    _write_yaml(ctx.reservation.run_dir / RUN_FILE, redacted)


def _run_record(ctx: _Context) -> dict[str, Any]:
    plan = ctx.plan
    shape = plan.shape
    calibration, calibration_notes = _calibration(ctx.topology)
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
        "engine": _engine_block(plan, ctx.engine, ctx.run_warnings),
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
        "amx_expected": ctx.engine.amx_expected(plan),  # adapter-refined (ADR-030)
        "calibration": calibration,
        "topology": ctx.topology.snapshot(),
        "environment": environment_info(),
        "bench": git_state(),
        "command": ctx.command.to_dict() if ctx.command else None,
        "warnings": [*ctx.run_warnings, *calibration_notes],
    }


def _placement_record(ctx: _Context) -> dict[str, Any]:
    """Fallback `placement.json` when no placement monitor wrote one (results-format §7.8)."""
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
                "placement_unavailable",
                "no placement monitor wrote placement.json for this run (not in the monitor set, "
                "not started, or it failed: see summary.json warnings)",
                ["snapshots", "measured.bytes_by_tier", "measured.share_on_requested_tier"],
            ),
            *[w for w in ctx.run_warnings if w["code"] == "topology_not_provable"],
        ],
    }


#: summary.json fields filled by `bench.metrics` (WP-5.1); `null` when that stage failed.
_METRIC_FIELDS = ("parameters", "load_s", "metrics", "metrics_by_perf_group", "phases")
#: `index.csv` median columns and the metric they come from (results-format §6.1).
_INDEX_MEDIANS = ("ttft_s", "prefill_tps", "decode_tps", "tpot_s", "e2e_s")


def _index_row(
    ctx: _Context,
    summary: Mapping[str, Any],
    checked: CheckResult,
    metrics: MetricsResult | None,
) -> dict[str, Any]:
    """One `index.csv` row (results-format §6.1). `checked` carries every reason of the run (the
    store's `harness` check included); `metrics` is `None` when the metrics stage failed."""
    plan = ctx.plan
    artifact = plan.artifact
    protocol = plan.protocol
    status, reasons = index_status(checked)
    row: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "campaign": ctx.campaign,
        "run_id": plan.run_id,
        "cell_id": plan.cell.cell_id,
        "status": status,
        "reasons": reasons,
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
        "cv_flag": cv_flag(checked),
        "load_s": summary.get("load_s"),
        "peak_rss_bytes": summary.get("peak_rss_bytes"),
        "warnings_count": len(summary["warnings"]),
    }
    aggregated = summary.get("metrics") if isinstance(summary.get("metrics"), Mapping) else {}
    for name in _INDEX_MEDIANS:
        value = aggregated.get(name)
        row[f"{name}_median"] = value.get("median") if isinstance(value, Mapping) else None
    cvs = metrics.cv if metrics is not None else {}
    row["ttft_s_cv"] = cvs.get("ttft_s")
    row["decode_tps_cv"] = cvs.get("decode_tps")
    return row


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _create_with_header(path: Path) -> None:
    """Create `path` holding only the `index.csv` header, atomically: the header is written to a
    private temporary file and hard-linked into place, so the file never exists without its header.
    Two Slurm jobs of one campaign creating it at once: one link wins, the other finds the file
    (`FileExistsError`) and goes on to append. A plain "empty, so write the header" check would let
    both write a header, or put a row before it (ADR-039, I-4)."""
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerow(INDEX_COLUMNS)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(buffer.getvalue(), encoding="utf-8")
    try:
        os.link(temporary, path)
    except FileExistsError:
        pass
    finally:
        temporary.unlink(missing_ok=True)


def append_index(directory: Path, row: Mapping[str, Any]) -> None:
    """Append one row to `<directory>/index.csv`, writing the header first if the file is new.
    Append-only: an existing file is never rewritten; a different header is an error."""
    path = directory / INDEX_FILE
    if not path.exists():
        _create_with_header(path)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        if os.fstat(descriptor).st_size == 0:  # an empty file left by an older writer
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


def _monitor_context(ctx: _Context, slot: _Slot) -> MonitorContext:
    plan, run_dir = ctx.plan, ctx.reservation.run_dir
    relative = MONITOR_OUTPUT_DIRS.get(slot.name, slot.name)
    return MonitorContext(
        run_id=plan.run_id,
        run_dir=run_dir,
        output_dir=run_dir / relative if relative else run_dir,
        placement=ctx.placement,
        topology=ctx.topology,
        interval_ms=plan.protocol.perf_interval_ms,
        perf_cycle=tuple(plan.protocol.perf_cycle),
        warmup_requests=plan.protocol.warmup_requests,
        measured_requests=plan.protocol.measured_requests,
    )


def _without_perf(ctx: _Context, monitors: _Monitors) -> None:
    """results-format §7.1: `perf_cycle: [none]` when perf is unavailable. Applied before the
    driver command is built, so the driver labels its requests the same way."""
    available, reason = monitors.perf_status()
    protocol = ctx.plan.protocol
    if available or tuple(protocol.perf_cycle) == ("none",):
        return
    ctx.plan = dataclasses.replace(
        ctx.plan, protocol=dataclasses.replace(protocol, perf_cycle=("none",))
    )
    ctx.run_warnings.append(
        warning(
            "perf_unavailable",
            f"{reason}: perf_cycle {list(protocol.perf_cycle)} was replaced by [none]",
            ["protocol.perf_cycle"],
        )
    )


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
    monitors: MonitorFactory | Sequence[Any] | None = None,
) -> RunResult:
    """Run one cell through the engine lifecycle into `reservation.run_dir`.

    Returns the finished result: `status` `valid` or `invalid` (a driver or harness failure is an
    `invalid` run, never an exception). Raises `StoreError` only when the run directory is not
    empty (it is never reused) and `KeyboardInterrupt` after finalizing the interrupted run.
    `model_path` and `manifest_path` default to the engine's synthetic inputs
    (`write_synthetic_inputs`), which only test engines provide. `monitors` is a factory
    (`MonitorSetup -> monitors`) or a ready list; `None` means `default_monitors`. `on_ready(k)`
    is called after the monitors, before `go k`. The plan's protocol is the one configured: when
    perf is unavailable the run uses `perf_cycle: [none]` instead (results-format §7.1).

    SIGTERM and SIGHUP (a Slurm time limit, `scancel`) take the Ctrl-C path: the driver tree is
    killed, the monitors stop, the run is finalized `invalid` with the `harness` reason
    `terminated: SIGTERM` and its index row; then `Terminated` (carrying the result) is raised. A
    signal that arrives while the run is being finalized is held until finalization is done.
    """
    with terminate_on_signals(), _harness_affinity() as pin_harness:
        return _execute_cell(
            plan,
            engine,
            placement_config=placement_config,
            placement=placement,
            topology=topology,
            suite=suite,
            manifest=manifest,
            reservation=reservation,
            campaign=campaign,
            model_path=model_path,
            manifest_path=manifest_path,
            use_control_pipe=use_control_pipe,
            timeout_s=timeout_s,
            on_ready=on_ready,
            monitors=monitors,
            pin_harness=pin_harness,
        )


@contextmanager
def _harness_affinity() -> Iterator[Callable[[Sequence[int]], None]]:
    """Yields `pin(cpus)`, which binds every thread of this process, and so every thread and child
    it starts afterwards (samplers, `perf stat`), to `cpus` (ADR-048); the previous affinity comes
    back on exit, for the next cell. Without `sched_setaffinity` (macOS) `pin` does nothing."""
    before: dict[int, set[int]] = {}

    def threads() -> list[int]:
        try:
            return [int(name) for name in os.listdir("/proc/self/task")]
        except OSError:
            return []

    def pin(cpus: Sequence[int]) -> None:
        if not cpus or not hasattr(os, "sched_setaffinity"):
            return
        for tid in threads():
            try:
                before.setdefault(tid, os.sched_getaffinity(tid))
                os.sched_setaffinity(tid, cpus)
            except OSError as exc:
                logger.warning("cannot pin harness thread %d to %s: %s", tid, list(cpus), exc)

    try:
        yield pin
    finally:
        for tid in threads() if before else []:
            try:
                os.sched_setaffinity(tid, before.get(tid, before[min(before)]))
            except OSError:
                pass


def _execute_cell(
    plan: CellPlan,
    engine: Engine,
    *,
    placement_config: PlacementConfig,
    placement: ResolvedPlacement,
    topology: Topology,
    suite: WorkloadSuite,
    manifest: ManifestInfo,
    reservation: Reservation,
    campaign: str | None,
    model_path: Path | None,
    manifest_path: Path | None,
    use_control_pipe: bool,
    timeout_s: float | None,
    on_ready: Callable[[int], None] | None,
    monitors: MonitorFactory | Sequence[Any] | None,
    pin_harness: Callable[[Sequence[int]], None],
) -> RunResult:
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
    interrupted: KeyboardInterrupt | None = None

    def ready(index: int) -> None:  # before `go index`: the perf group switch (ADR-016)
        group = ctx.plan.protocol.perf_group(index)
        log.debug("request %d is ready (perf group %s)", index, group)
        if ctx.monitors is not None:
            ctx.monitors.on_ready(index, group)
        if on_ready is not None:
            on_ready(index)

    def done(count: int) -> None:
        log.debug("driver reported done %d", count)
        if ctx.monitors is not None:
            ctx.monitors.on_done(count)

    try:
        # Monitors first: the perf probe decides `perf_cycle` before the command exists.
        setup = MonitorSetup(
            plan=plan, placement=placement, topology=topology, wrapper=tuple(wrapper)
        )
        ctx.monitors = _Monitors.build(monitors, setup)
        _without_perf(ctx, ctx.monitors)
        plan = ctx.plan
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
            ctx.control_dir = pipe.directory
        paths = RunPaths(
            run_dir=run_dir,
            model_path=model_path,
            manifest_path=manifest_path,
            control_pipe=pipe.directory if pipe else None,
        )
        engine.prepare_cell(plan, paths)
        ctx.command = engine.command(plan, placement, paths)
        _write_run_yaml(ctx, _run_record(ctx))  # before launch (results-format §7.1)
        ctx.monitors.start(lambda slot: _monitor_context(ctx, slot))
        log.info("launching %s: %s", plan.run_id, ctx.command.render())
        process = engine.launch(ctx.command, paths)
        # After the launch (the engine keeps the whole node, its wrapper binds it) and before the
        # sampler threads and perf start: they inherit it (ADR-048).
        pin_harness(harness_cpus(topology, placement)[0])
        ctx.monitors.on_process(process.pid)  # right after launch: perf covers the load
        if pipe is not None:
            try:
                pipe_log = pipe.serve(process, on_ready=ready, on_done=done, timeout_s=timeout_s)
            except TimeoutError as exc:
                harness_error = str(exc)
                _kill_tree(process)
        elif timeout_s is not None:
            try:
                process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                harness_error = f"driver did not finish within {timeout_s} s"
                _kill_tree(process)
        code = engine.teardown(process, grace_seconds=30.0)
        if code is not None and code < 0:
            signal_name = _signal_name(-code)
        else:
            exit_code = code
        collected = engine.collect(paths, cell=plan)
        if pipe_log is not None and pipe_log.unexpected:
            log.warning("control pipe: %s", pipe_log.unexpected)
    except KeyboardInterrupt as exc:  # Ctrl-C, or SIGTERM/SIGHUP as `Terminated`
        interrupted = exc
        harness_error = _interrupt_reason(exc)
    except Exception as exc:  # a harness or adapter failure still leaves an invalid run
        log.exception("%s: harness error", plan.run_id)
        harness_error = f"{type(exc).__name__}: {exc}"
    finally:
        # From here to the index row a terminating signal is held, not raised (R-2, F3).
        _SIGNALS.shield += 1
    try:
        _kill_tree(process)
        if pipe is not None:
            pipe.close()
        # The driver has exited, so markers.jsonl and clock.json are as complete as they will get.
        if ctx.monitors is not None:
            try:
                ctx.monitors.stop()
            except KeyboardInterrupt as exc:
                interrupted = interrupted or exc
                harness_error = harness_error or _interrupt_reason(exc)

        if collected is None:
            try:
                collected = engine.collect(
                    RunPaths(run_dir, model_path or Path("."), manifest_path or Path(".")),
                    cell=plan,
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
        pending = _take_pending_signal()
        if pending is not None and interrupted is None:
            # arrived after the driver finished: the run is complete, but the job is ending
            interrupted = pending
        result = _finalize(ctx, collected, exit_code, signal_name, harness_error)
    finally:
        _SIGNALS.shield -= 1
    pending = _take_pending_signal()
    if interrupted is None:
        interrupted = pending
    if isinstance(interrupted, Terminated):
        interrupted.result = result
        raise interrupted
    if interrupted is not None:
        raise KeyboardInterrupt
    return result


def _interrupt_reason(exc: KeyboardInterrupt) -> str:
    if isinstance(exc, Terminated):
        return TERMINATED_REASON.format(signal=exc.signal_name)
    return "interrupted by the user"


def _merge_monitors(ctx: _Context, summary: dict[str, Any], warnings: list[dict[str, Any]]) -> None:
    """Monitor results into summary.json: fragments by key (first monitor wins, store fields are
    never replaced), warnings as §4.1 objects, and per monitor its files and errors (`monitors`).
    Fragments and files that results-format 1.0 does not list are kept as they are."""
    monitors = ctx.monitors
    run_dir = ctx.reservation.run_dir
    if monitors is None:  # the harness failed before the monitors existed
        warnings.append(
            warning(
                "monitor_error",
                "the run ended before its monitors were built",
                list(_MONITORED_FIELDS),
            )
        )
        summary["monitors"] = []
        return
    warnings.extend(monitors.warnings)
    owner: dict[str, str] = {}
    codes_of: dict[str, list[str]] = {}
    records = []
    for slot in monitors.slots:
        result = slot.result
        files: list[str] = []
        if result is not None:
            for key, value in result.summary.items():
                if key in _STORE_FIELDS:
                    warnings.append(
                        warning(
                            "monitor_conflict",
                            f"monitor {slot.name} tried to set summary field {key!r}; ignored",
                        )
                    )
                elif key in owner:
                    warnings.append(
                        warning(
                            "monitor_conflict",
                            f"monitor {slot.name} also set summary field {key!r}; the value of "
                            f"monitor {owner[key]} is kept",
                            [key],
                        )
                    )
                else:
                    owner[key] = slot.name
                    summary[key] = value
            parsed = [warning_from_text(text) for text in result.warnings]
            warnings.extend(parsed)
            codes_of[slot.name] = sorted({w["code"] for w in parsed})
            for path in result.files:
                path = Path(path)
                absolute = path if path.is_absolute() else run_dir / path
                name = _relative_to(absolute, run_dir) or str(path)
                files.append(name)
                if not absolute.exists():
                    warnings.append(
                        warning(
                            "monitor_file_missing",
                            f"monitor {slot.name} listed {name}, which does not exist",
                        )
                    )
                elif Path(name).is_absolute():
                    warnings.append(
                        warning(
                            "monitor_file_outside_run",
                            f"monitor {slot.name} wrote {name} outside the run directory",
                        )
                    )
        elif slot.started and not slot.errors:
            slot.errors.append(f"monitor {slot.name} returned no result")
        elif not slot.started:
            slot.errors.append(
                f"monitor {slot.name} was not started (the run failed before launch)"
            )
        records.append(
            {
                "name": slot.name,
                "output_dir": _relative_to(slot.output_dir, run_dir) if slot.output_dir else None,
                "files": files,
                "errors": list(slot.errors),
            }
        )
    summary["monitors"] = records
    for key in _MONITORED_FIELDS:
        if key not in owner:
            warnings.append(
                warning(
                    "monitor_missing",
                    f"no monitor of this run produced summary field {key!r}",
                    [key],
                )
            )
            continue
        value = summary.get(key)
        empty = value is None or (isinstance(value, Mapping) and value.get("available") is False)
        if empty and not any(key in w.get("fields", ()) for w in warnings):
            # the monitors' text warnings may carry no field paths: name the null field here
            codes = codes_of.get(owner[key], [])
            because = f"; its warnings: {', '.join(codes)}" if codes else ""
            warnings.append(
                warning(
                    "monitor_no_value",
                    f"monitor {owner[key]} measured nothing for {key!r}{because}",
                    [key],
                )
            )


def idle_node_dir_name(node: str) -> str:
    """The directory name of a node under `idle/nodes/` (ADR-039)."""
    return _SAFE_NODE_NAME.sub("_", node) or "node"


def idle_dir_for(campaign: Path, node: str) -> Path | None:
    """The directory of `node`'s idle baseline in a campaign: `idle/` when `idle/idle.yaml` names
    the node, else `idle/nodes/<hostname>/` when its `idle.yaml` does (ADR-039). `None` when the
    node has none. `idle.yaml` is written last, so a directory that has it is complete."""
    for candidate in (
        campaign / IDLE_DIR,
        campaign / IDLE_DIR / IDLE_NODES_DIR / idle_node_dir_name(node),
    ):
        try:
            record = yaml.safe_load((candidate / IDLE_RECORD_FILE).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(record, Mapping) and record.get("node") == node:
            return candidate
    return None


def _idle_baseline(ctx: _Context) -> tuple[str | None, dict[str, Any] | None]:
    """`summary.power.idle_baseline` (results-format §7.5): the path of the campaign's idle
    baseline, `idle/summary.json` relative to the campaign directory (§6.3), when it exists and
    was taken on this node. Never measured here: the baseline is taken once per campaign."""
    fields = ["power.idle_baseline"]
    if ctx.campaign is None:
        return None, warning(
            "idle_baseline_unavailable",
            "ad-hoc run: there is no campaign, so no campaign idle baseline (results-format §6.3)",
            fields,
        )
    campaign_root = ctx.reservation.campaign_dir
    here = socket.gethostname()
    # this node's own baseline (`idle/` or `idle/nodes/<hostname>/`); else `idle/`, whose node the
    # checks below name
    idle_dir = idle_dir_for(campaign_root, here) or campaign_root / IDLE_DIR
    relative = f"{idle_dir.relative_to(campaign_root).as_posix()}/{IDLE_SUMMARY_FILE}"
    try:
        json.loads((idle_dir / IDLE_SUMMARY_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, warning(
            "idle_baseline_unavailable",
            f"campaign {ctx.campaign} has no {relative}: no idle baseline was taken",
            fields,
        )
    except (OSError, ValueError) as exc:
        return None, warning(
            "idle_baseline_unavailable",
            f"campaign {ctx.campaign}: {relative} is unreadable ({type(exc).__name__})",
            fields,
        )
    node = None
    try:
        record = yaml.safe_load((idle_dir / IDLE_RECORD_FILE).read_text(encoding="utf-8"))
        node = record.get("node") if isinstance(record, Mapping) else None
    except (OSError, yaml.YAMLError):
        node = None
    if node is None:
        return relative, warning(
            "idle_baseline_node_unverified",
            f"{IDLE_DIR}/{IDLE_RECORD_FILE} names no node: the baseline may come from another "
            f"node than {here}",
            fields,
        )
    if node != here:
        return None, warning(
            "idle_baseline_unavailable",
            f"the campaign idle baseline was taken on {node}, this run on {here}, and "
            f"{IDLE_DIR}/{IDLE_NODES_DIR}/{idle_node_dir_name(here)}/ has none "
            "(brief §4.5: same node)",
            fields,
        )
    return relative, None


def _attach_request_metrics(
    run_dir: Path, per_request: Mapping[int, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Add `metrics` to every line of the driver's `requests.jsonl` (results-format §7.2: "the
    harness adds `metrics` once, when it finalizes the run; it never changes the other fields").

    The driver appends the lines while it runs; the file becomes a result here, at finalize, and is
    written exactly once: every line is kept byte for byte and `,"metrics":{...}` is spliced in
    before its closing brace, then the whole file replaces the driver's atomically (temporary file
    + rename). A line is keyed like `bench.metrics.requests_metrics` keys it: its `request_index`,
    else its position among the object lines. A line that is not a JSON object, already has
    `metrics`, or shares its key with another line is kept unchanged, with a warning. Returns the
    warnings; nothing is written when no line gets metrics."""
    path = run_dir / REQUESTS_FILE
    if not path.exists():
        return []  # no trace: the metrics and checks already say so
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    keyed: list[tuple[str, dict[str, Any] | None, int | None]] = []
    position = 0
    for line in lines:
        try:
            parsed = json.loads(line) if line.strip() else None
        except ValueError:
            parsed = None
        if not isinstance(parsed, dict):
            keyed.append((line, None, None))
            continue
        index = parsed.get("request_index")
        is_int = isinstance(index, int) and not isinstance(index, bool)
        keyed.append((line, parsed, index if is_int else position))
        position += 1
    counts: dict[int, int] = {}
    for _line, _parsed, key in keyed:
        if key is not None:
            counts[key] = counts.get(key, 0) + 1

    out: list[str] = []
    skipped: dict[str, list[str]] = {}
    changed = False
    for number, (line, parsed, key) in enumerate(keyed, start=1):
        why = None
        if parsed is None:
            if line.strip():
                why = "a line that is not a JSON object"
        elif key is None or counts[key] > 1:
            why = "a request_index that appears on more than one line"
        elif "metrics" in parsed:
            why = "a line that already has metrics (written by the driver)"
        elif key not in per_request:
            why = "a line the metrics stage computed nothing for"
        if why is None and parsed is not None and key is not None:
            body = line.rstrip()
            ending = line[len(body) :]
            payload = json.dumps(
                per_request[key], separators=(",", ":"), ensure_ascii=False, allow_nan=False
            )
            joiner = "," if parsed else ""
            spliced = f'{body[:-1]}{joiner}"metrics":{payload}}}'
            try:
                same = json.loads(spliced) == {**parsed, "metrics": json.loads(payload)}
            except ValueError:
                same = False
            if body.endswith("}") and same:
                out.append(spliced + ending)
                changed = True
                continue
            why = "a line whose text could not be extended safely"
        out.append(line)
        if why is not None:
            label = f"requests.{key}.metrics" if key is not None else f"requests.line{number}"
            skipped.setdefault(why, []).append(label)
    if changed:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text("".join(out), encoding="utf-8")
        os.replace(temporary, path)
    return [
        warning(
            "request_metrics_not_attached",
            f"requests.jsonl: no metrics added to {why}",
            fields,
        )
        for why, fields in skipped.items()
    ]


def _amx_busy_cycles(metrics: MetricsResult | None) -> dict[str, int | float | None] | None:
    """`{prefill, decode}` total `amx_busy_cycles` over the measured requests, for
    `evaluate_run`: the exact sums `bench.metrics` keeps (`None` where nothing was measured)."""
    return None if metrics is None else dict(metrics.amx_busy_cycles)


def _compute_metrics(
    ctx: _Context,
    record: Mapping[str, Any],
    perf: Any,
    records: Sequence[Mapping[str, Any]],
    idle_path: str | None,
) -> MetricsResult:
    """`bench.metrics.compute_summary_metrics` with the inputs of `run.yaml` (as written), the
    monitors' `summary.perf`, the collected trace lines and the campaign's idle baseline (only
    when `_idle_baseline` accepted it for this node)."""
    kw = inputs_from_run_yaml(_plain(record))
    campaign_root = ctx.reservation.campaign_dir
    idle_dir = campaign_root / Path(idle_path).parent if idle_path is not None else None
    return compute_summary_metrics(
        ctx.reservation.run_dir,
        kw["protocol"],
        kw["model_facts"],
        kw["calibration"],
        idle_dir=idle_dir,
        checkpoint=kw["checkpoint"],
        kv_dtype=kw["kv_dtype"],
        placement=kw["placement"],
        sockets=kw["sockets"],
        perf=perf if isinstance(perf, Mapping) else None,
        records=records,
    )


def _update_agreement(ctx: _Context) -> None:
    """results-format §6.2: append the campaign's new cross-engine pairs (`write_agreement` is
    idempotent and append-only). Campaign runs only: ad-hoc runs share `<results>/adhoc/` across
    sessions, manifests and nodes, so their pairs would not be a controlled comparison and
    `agreement.csv` is a campaign file. A `short_fp32_agreement` row is logged as a warning; it
    is campaign evidence, not part of the finished run's summary. A failure here is logged; the
    run (already written) is not touched."""
    run_id = ctx.plan.run_id
    if ctx.campaign is None:
        logger.debug("%s: ad-hoc run, %s is campaign-level: not updated", run_id, "agreement.csv")
        return
    try:
        report = write_agreement(ctx.reservation.campaign_dir)
    except Exception as exc:  # the run is written; reported only
        logger.error("%s: could not update agreement.csv: %s: %s", run_id, type(exc).__name__, exc)
        return
    for row in report.appended:
        message = (
            f"{row['run_id_a']} ({row['engine_a']}) vs {row['run_id_b']} ({row['engine_b']}): "
            f"{row['status']}, first divergence {row['first_divergence']}"
        )
        if row["status"] == "short_fp32_agreement":
            logger.warning("agreement: short_fp32_agreement: %s", message)
        else:
            logger.info("agreement: %s", message)
    for note in report.warnings:
        logger.info("agreement: %s: %s", note["code"], note["message"])


def _finalize(
    ctx: _Context,
    collected: CollectedTrace | None,
    exit_code: int | None,
    signal_name: str | None,
    harness_error: str | None,
) -> RunResult:
    """Complete the run directory: `run.yaml` (with `engine.resolved`), the fallback
    `placement.json`, the monitors' fragments, the metrics (WP-5.1: `summary.json` and each
    `requests.jsonl` line), the validity checks (WP-5.2), `summary.json`, one `index.csv` row and,
    for a valid campaign run, `agreement.csv`. A stage that raises never loses the run: it becomes
    a `finalize_error` warning and a failed `harness` check."""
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
    _write_run_yaml(ctx, record)
    if not (run_dir / PLACEMENT_FILE).exists():  # the placement monitor's file is never replaced
        write_json(run_dir / PLACEMENT_FILE, _placement_record(ctx))

    warnings = list(record["warnings"])
    harness_failures = [harness_error] if harness_error is not None else []
    requests = collected.requests if collected is not None else []
    records = [r for r in requests if isinstance(r, Mapping)]
    request_fields = [
        f"requests.{r['request_index'] if 'request_index' in r else i}.metrics"
        for i, r in enumerate(records)
    ]

    def stage_failed(stage: str, exc: Exception, fields: Sequence[str]) -> None:
        logger.error("%s: the %s stage failed", plan.run_id, stage, exc_info=exc)
        message = f"the {stage} stage raised {type(exc).__name__}: {exc}"
        warnings.append(warning("finalize_error", message, fields))
        harness_failures.append(message)

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": plan.run_id,
        "cell_id": plan.cell.cell_id,
        "status": None,
        "reasons": [],
        "warnings": warnings,
        "checks": {},
        "variant_detected": None,
        "variant_check": None,
        "threads": None,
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
        "size_bytes": None,
    }
    if signal_name is not None:
        summary["driver_signal"] = signal_name
    _merge_monitors(ctx, summary, warnings)
    idle_path, idle_warning = _idle_baseline(ctx)
    if isinstance(summary.get("power"), dict):
        summary["power"]["idle_baseline"] = idle_path
    if idle_warning is not None:
        warnings.append(idle_warning)

    # Metrics (WP-5.1), after the monitors stopped: the series and markers are complete.
    metrics: MetricsResult | None = None
    try:
        metrics = _compute_metrics(ctx, record, summary.get("perf"), records, idle_path)
    except Exception as exc:  # a broken stage must not lose the run
        stage_failed("metrics", exc, [*_METRIC_FIELDS, *request_fields])
    if metrics is not None:
        summary.update(metrics.to_summary())
        warnings.extend(metrics.warnings)
        try:
            warnings.extend(_attach_request_metrics(run_dir, metrics.requests_metrics))
        except Exception as exc:
            stage_failed("requests.jsonl metrics", exc, request_fields)

    # Validity checks (WP-5.2), on the directory as it now is (summary.json not yet written).
    size_bytes = _directory_size(run_dir)  # excludes summary.json itself, written last
    summary["size_bytes"] = size_bytes
    checked: CheckResult | None = None
    try:
        checked = evaluate_run(
            run_dir,
            driver_exit_code=exit_code,
            driver_signal=signal_name,
            perf=summary["perf"] if isinstance(summary.get("perf"), Mapping) else None,
            amx_busy_cycles=_amx_busy_cycles(metrics),
            running_pct_by_event=None,
            cv=(
                {"ttft_s": metrics.cv.get("ttft_s"), "decode_tps": metrics.cv.get("decode_tps")}
                if metrics is not None
                else None
            ),
            cv_threshold=None,
            size_bytes=size_bytes,
            placement_threshold=plan.protocol.placement_threshold,
        )
    except Exception as exc:
        stage_failed(
            "checks",
            exc,
            [
                *(f"checks.{name}" for name in CHECK_NAMES),
                "variant_detected",
                "variant_check",
                "threads",
            ],
        )

    # The store's own check: did the harness itself get through the run and its finalization?
    checks: dict[str, Any] = {}
    reasons: list[dict[str, str]] = []
    if harness_failures:
        detail = "; ".join(harness_failures)
        checks["harness"] = _check("fail", detail)
        reasons.append({"check": "harness", "message": detail})
    else:
        checks["harness"] = _check("pass")
    if checked is not None:
        checks.update(checked.to_summary_fields()["checks"])
        reasons.extend(dict(r) for r in checked.reasons)
        warnings.extend(checked.warnings)
        summary["variant_detected"] = checked.variant_detected
        summary["variant_check"] = checked.variant_check
        summary["threads"] = checked.threads
    else:
        for name in CHECK_NAMES:
            checks[name] = _check("skipped", "the checks stage failed (see the harness check)")
    _fold_engine_problems(collected, checks, reasons)
    combined = CheckResult(
        checks=checks,
        status="invalid" if reasons else "valid",
        reasons=reasons,
        warnings=[],
        variant_detected=summary["variant_detected"],
        variant_check=summary["variant_check"],
    )
    summary.update(combined.to_summary_fields())
    write_json(run_dir / SUMMARY_FILE, summary)
    try:
        append_index(ctx.reservation.campaign_dir, _index_row(ctx, summary, combined, metrics))
    except (OSError, StoreError) as exc:  # the run stays; the index problem is reported loudly
        logger.error("%s: could not append to %s: %s", plan.run_id, INDEX_FILE, exc)
    logger.info("%s: %s %s", plan.run_id, summary["status"], [r["check"] for r in reasons])
    if combined.valid:  # a pair needs two valid runs; the later one adds it
        _update_agreement(ctx)
    return RunResult(
        run_id=plan.run_id,
        run_dir=run_dir,
        status=summary["status"],
        reasons=tuple(reasons),
        summary=summary,
    )
