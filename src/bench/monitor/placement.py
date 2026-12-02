"""Placement evidence: where the engine's resident pages actually are (WP-4.3, ADR-031, ADR-034).

The requested placement (`ResolvedPlacement`) is only a request: `numactl`, the engine's own
binding or a patch can be overridden (stock vLLM migrates its pages to the cores' DDR node,
llama.cpp first-touches its weights onto one socket). This monitor measures the outcome from
`/proc/<pid>/numa_maps` and `numastat -p <pid>` for the driver process and every descendant (vLLM
workers) and stores the raw text plus the aggregates a check needs (brief §4.4, §4.6; format:
`docs/results-format.md` §7.8).

**Which processes are scored.** The totals (`bytes_total`, by node, tier and socket) are over every
process of the tree. The shares (`share_on_requested_nodes`, `share_on_requested_tier` and the bytes
behind them) are over the *scored* processes: the engine's workers. An engine declares the process
names of its workers (`worker_comms`, prefixes of `/proc/<pid>/comm`; vLLM's are `VLLM::Worker...`).
A process that is not a worker (vLLM's frontend and EngineCore float over all CPUs and hold a couple
of GB wherever they happen to run) is listed with `scored: false`. With no declared names every
process is scored (llama.cpp and TinyLlama.c run as one process). When names are declared and none
is found, every process is scored and the warning `placement_workers_not_found` says so (ADR-042).

Moments (see ADR-034):

- `after_load`: the first `on_ready`. The driver writes `ready 0` after load and prewarm
  (`drivers/README.md` §2 and §3), so the weights, the KV cache and the thread stacks are resident.
- `after_run`: `on_done(n)` when the harness calls it (the driver wrote `done n` and has not exited
  yet: the last moment the processes are alive), else the last `on_ready` (before request
  `W+R-1`; the last request is not covered, recorded as `request_index`), else a final attempt in
  `stop()` that normally finds the processes gone.

Everything is read from a `/proc` root that defaults to `/proc`, so tests use recorded trees. The
parsers take text. Where `/proc` or `numastat` is missing (macOS) every field is `None` with a
warning that names the reason. Tiers and sockets come from `ctx.topology`; no node id or socket
count is written here.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import shutil
import subprocess
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..topology import Topology, parse_cpulist
from . import MonitorContext, MonitorResult

logger = logging.getLogger(__name__)

__all__ = [
    "NumaMapsParse",
    "NumastatParse",
    "PlacementMonitor",
    "SCHEMA_VERSION",
    "aggregate_by_socket",
    "aggregate_by_tier",
    "compare_to_request",
    "find_descendants",
    "landing_pattern",
    "parse_numa_maps",
    "parse_numastat",
    "tier_of_node",
]

SCHEMA_VERSION = "1.0"
UNKNOWN = "unknown"
KINDS = ("anon", "file", "heap", "stack")
DEFAULT_ENGINE_REPORTS = ("engine/placement_report.json", "engine/*placement*")
MAX_EMBEDDED_REPORT_BYTES = 256 * 1024

_NODE_TOKEN = re.compile(r"N(\d+)=(\d+)")
_NUMASTAT_HEADER = re.compile(r"Per-node process memory usage \(in (\w+)\) for PID (\d+) \((.*)\)")
_NUMASTAT_NODE = re.compile(r"Node\s+(\d+)")
_NUMASTAT_ROW = re.compile(r"^(\S.*?)\s{2,}(-?\d+(?:\.\d+)?(?:\s+-?\d+(?:\.\d+)?)*)\s*$")


# Warning codes that explain a null `summary.rss_by_node_bytes` (no snapshot gave bytes per node).
_EXPLAINS_NO_RSS = frozenset(
    {
        "numa_maps_unavailable",
        "numa_maps_permission_denied",
        "numa_maps_partial",
        "process_vanished",
        "placement_pid_unknown",
        "placement_unavailable",
    }
)


def _warning_text(warning: Mapping[str, Any], fields: Sequence[str]) -> str:
    """`"code: message"`, plus `" [field, ...]"` for the summary fields the warning explains."""

    text = f"{warning['code']}: {warning['message']}"
    return f"{text} [{', '.join(fields)}]" if fields else text


def _warning(code: str, message: str, fields: Sequence[str] = ()) -> dict[str, Any]:
    """The `Warning` object of `docs/results-format.md` §4.1."""

    return {"code": code, "message": message, "fields": list(fields)}


# --------------------------------------------------------------------------------------------------
# Parsers (text in, numbers out)


@dataclass(slots=True)
class NumaMapsParse:
    """`/proc/<pid>/numa_maps`, summed over mappings."""

    #: node id -> {anon, file, heap, stack, huge, total} bytes. `huge` (hugetlb mappings) is a
    #: subset of the other kinds and is not added to `total` again.
    bytes_by_node: dict[int, dict[str, int]] = field(default_factory=dict)
    #: memory policy name of the mapping (`default`, `bind`, `interleave`, `prefer`, ...) -> bytes
    bytes_by_policy: dict[str, int] = field(default_factory=dict)
    mappings: int = 0
    warnings: list[str] = field(default_factory=list)

    def total_by_node(self) -> dict[int, int]:
        return {node: kinds["total"] for node, kinds in sorted(self.bytes_by_node.items())}

    def total(self) -> int:
        return sum(kinds["total"] for kinds in self.bytes_by_node.values())


def parse_numa_maps(text: str, *, default_page_size: int | None = None) -> NumaMapsParse:
    """Parse the text of `/proc/<pid>/numa_maps`.

    A line is `<address> <policy> [anon=N] [dirty=N] [file=PATH] [heap] [stack] [huge]
    N<node>=<pages> ... kernelpagesize_kB=<k>`. Pages are counted in the mapping's
    `kernelpagesize_kB` (4 for normal and transparent huge pages,
    2048 or 1048576 for hugetlb). The kind of a mapping is `heap`,
    `stack`, `file` (it has `file=` and not only anonymous pages) or `anon` (everything else,
    including unnamed mappings). If `kernelpagesize_kB` is absent (old kernels)
    `default_page_size` (bytes) is used and a warning says so; with no default the mapping is
    skipped and counted in the warning.
    """

    result = NumaMapsParse()
    skipped = 0
    assumed = 0
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) < 2:
            continue
        counts = [
            (int(m.group(1)), int(m.group(2)))
            for t in tokens[2:]
            if (m := _NODE_TOKEN.fullmatch(t))
        ]
        result.mappings += 1
        if not counts:
            continue  # a mapping with no resident page
        page_size = None
        huge = False
        has_file = False
        anon_pages = 0
        kind = "anon"
        for token in tokens[2:]:
            if token.startswith("kernelpagesize_kB="):
                try:
                    page_size = int(token.split("=", 1)[1]) * 1024
                except ValueError:
                    page_size = None
            elif token == "huge":
                huge = True
            elif token == "heap":
                kind = "heap"
            elif token == "stack":
                kind = "stack"
            elif token.startswith("file="):
                has_file = True
            elif token.startswith("anon="):
                try:
                    anon_pages = int(token.split("=", 1)[1])
                except ValueError:
                    anon_pages = 0
        if has_file and kind == "anon" and anon_pages < sum(pages for _, pages in counts):
            kind = "file"  # a file mapping whose pages are all anonymous (hugetlb) stays `anon`
        if page_size is None:
            if default_page_size is None:
                skipped += 1
                continue
            page_size = default_page_size
            assumed += 1
        policy = tokens[1].split(":", 1)[0]
        for node, pages in counts:
            size = pages * page_size
            entry = result.bytes_by_node.setdefault(
                node, {"anon": 0, "file": 0, "heap": 0, "stack": 0, "huge": 0, "total": 0}
            )
            entry[kind] += size
            entry["total"] += size
            if huge:
                entry["huge"] += size
            result.bytes_by_policy[policy] = result.bytes_by_policy.get(policy, 0) + size
    if skipped:
        result.warnings.append(
            f"{skipped} numa_maps mappings had pages but no kernelpagesize_kB and were not counted"
        )
    if assumed:
        result.warnings.append(
            f"{assumed} numa_maps mappings had no kernelpagesize_kB; the system page size was used"
        )
    return result


@dataclass(slots=True)
class NumastatParse:
    """The table of `numastat -p <pid>` (one process)."""

    pid: int | None
    comm: str | None
    nodes: list[int]
    #: row label (`Huge`, `Heap`, `Stack`, `Private`, `Total`) -> node id -> bytes
    rows: dict[str, dict[int, int]]
    #: the `Total` row's last column (all nodes), bytes
    total_bytes: int | None
    warnings: list[str] = field(default_factory=list)

    def total_by_node(self) -> dict[int, int] | None:
        return self.rows.get("Total")


_UNITS = {"MBs": 1024 * 1024, "KBs": 1024, "GBs": 1024**3}


def parse_numastat(text: str) -> NumastatParse | None:
    """Parse the first table of `numastat -p` output; `None` if the text has no table.

    numastat prints mebibytes with two decimals (`in MBs`, 1 MB = 2**20 bytes), so values are
    rounded to the nearest byte of that grid: resolution about 5 KiB, never exact.
    """

    lines = text.splitlines()
    pid = comm = None
    unit = 1024 * 1024
    start = None
    warnings: list[str] = []
    for index, line in enumerate(lines):
        match = _NUMASTAT_HEADER.search(line)
        if match:
            if match.group(1) in _UNITS:
                unit = _UNITS[match.group(1)]
            else:
                warnings.append(f"numastat unit {match.group(1)!r} not recognized; assumed MBs")
            pid, comm = int(match.group(2)), match.group(3)
            start = index + 1
            break
    if start is None:
        # `numastat -p` of a vanished or invalid pid prints no table
        return None
    nodes: list[int] = []
    rows: dict[str, dict[int, int]] = {}
    total_bytes = None
    for line in lines[start:]:
        if not line.strip() or set(line.strip()) <= {"-", " "}:
            continue
        if _NUMASTAT_HEADER.search(line):
            break  # a second process's table
        if not nodes:
            nodes = [int(n) for n in _NUMASTAT_NODE.findall(line)]
            if nodes:
                continue
        row = _NUMASTAT_ROW.match(line)
        if not row or not nodes:
            continue
        values = row.group(2).split()
        if len(values) != len(nodes) + 1:
            warnings.append(
                f"numastat row {row.group(1)!r} has {len(values)} values for {len(nodes)} nodes"
            )
            continue
        label = row.group(1).strip()
        rows[label] = {n: round(float(v) * unit) for n, v in zip(nodes, values, strict=False)}
        if label == "Total":
            total_bytes = round(float(values[-1]) * unit)
    if not nodes or "Total" not in rows:
        warnings.append("numastat output has no node header or no Total row")
    return NumastatParse(
        pid=pid, comm=comm, nodes=nodes, rows=rows, total_bytes=total_bytes, warnings=warnings
    )


# --------------------------------------------------------------------------------------------------
# Tiers, sockets and the comparison with the request (topology in, no literals)


def _topology_usable(topology: Topology | None) -> bool:
    return topology is not None and topology.source == "sysfs" and bool(topology.nodes)


def tier_of_node(topology: Topology | None, node: int) -> str | None:
    """`hbm` for a memory-only node of a Flat-mode machine, `ddr` for a node with cores.

    `None` when the topology is missing or synthetic, the node is unknown or it is an empty node.
    In Cache mode there are no memory-only nodes: the HBM is a cache and no node is `hbm`.
    """

    if not _topology_usable(topology):
        return None
    try:
        kind = topology.node(node).kind  # type: ignore[union-attr]
    except KeyError:
        return None
    if kind == "cpu":
        return "ddr"
    if kind == "memory_only" and topology.hbm_mode == "flat":  # type: ignore[union-attr]
        return "hbm"
    return None


def aggregate_by_tier(
    bytes_by_node: Mapping[int, int], topology: Topology | None
) -> dict[str, int | None]:
    """Bytes per tier: `hbm`, `ddr` (None when the topology cannot tell) and `unknown`.

    With a usable topology `hbm` and `ddr` are integers (0 when nothing is there) unless the
    machine has no HBM nodes (Cache mode): then `hbm` is `None` (not measurable by node).
    """

    if not _topology_usable(topology):
        return {"hbm": None, "ddr": None, UNKNOWN: sum(bytes_by_node.values())}
    has_hbm = bool(topology.memory_only_nodes) and topology.hbm_mode == "flat"  # type: ignore[union-attr]
    out: dict[str, int | None] = {"hbm": 0 if has_hbm else None, "ddr": 0, UNKNOWN: 0}
    for node, size in bytes_by_node.items():
        tier = tier_of_node(topology, node) or UNKNOWN
        out[tier] = (out[tier] or 0) + size
    return out


def aggregate_by_socket(
    bytes_by_node: Mapping[int, int], topology: Topology | None
) -> dict[str, int] | None:
    """Bytes per socket ordinal (string keys, for JSON) plus `unknown`; `None` without topology."""

    if not _topology_usable(topology):
        return None
    out: dict[str, int] = {}
    for node, size in bytes_by_node.items():
        try:
            socket = topology.socket_of_node(node)  # type: ignore[union-attr]
        except KeyError:
            socket = None
        key = UNKNOWN if socket is None else str(socket)
        out[key] = out.get(key, 0) + size
    return dict(sorted(out.items()))


def compare_to_request(
    bytes_by_node: Mapping[int, int],
    requested_nodes: Sequence[int],
    topology: Topology | None,
    *,
    requested_tier: str | None = None,
    cpu_nodes: Sequence[int] = (),
) -> dict[str, Any]:
    """The numbers a placement check needs for one process or a total (no threshold: WP-5.2).

    - `bytes_total`; `bytes_on_requested_nodes` and `share_on_requested_nodes` (None if no bytes);
    - `bytes_on_other_nodes_by_tier`: resident bytes outside the requested nodes, per tier;
    - `bytes_on_requested_tier` and `share_on_requested_tier` (`requested_tier` given, tiers known);
    - `bytes_on_cpu_nodes`: bytes on the nodes of the rank's cores (the stock vLLM landing).
    """

    total = sum(bytes_by_node.values())
    requested = set(requested_nodes)
    on_requested = sum(size for node, size in bytes_by_node.items() if node in requested)
    others = {node: size for node, size in bytes_by_node.items() if node not in requested}
    on_tier = None
    # `hybrid` asks for two tiers at once: there is no single requested tier to score, so the share
    # stays None (the per-tier bytes are still reported); never 0 from matching no node.
    if requested_tier in ("hbm", "ddr") and _topology_usable(topology):
        has_tier = (requested_tier == "ddr") or bool(topology.memory_only_nodes)  # type: ignore[union-attr]
        if has_tier:
            on_tier = sum(
                size
                for node, size in bytes_by_node.items()
                if tier_of_node(topology, node) == requested_tier
            )
    return {
        "bytes_total": total,
        "bytes_on_requested_nodes": on_requested,
        "share_on_requested_nodes": (on_requested / total) if total else None,
        "bytes_on_other_nodes_by_tier": aggregate_by_tier(others, topology),
        "bytes_on_requested_tier": on_tier,
        "share_on_requested_tier": (on_tier / total) if (total and on_tier is not None) else None,
        "bytes_on_cpu_nodes": sum(s for n, s in bytes_by_node.items() if n in set(cpu_nodes)),
    }


def landing_pattern(
    bytes_by_node: Mapping[int, int], topology: Topology | None, cpu_nodes: Sequence[int]
) -> dict[str, Any]:
    """Where the bytes landed, without a threshold: the tier with the most bytes (`None` on a tie
    or without topology), the node with the most bytes, and the share on the cores' own nodes.

    Stock vLLM in Flat mode shows `dominant_tier == "ddr"` and a high `share_on_cpu_nodes`
    (ADR-007); WP-5.2 turns that into `variant_detected`.
    """

    total = sum(bytes_by_node.values())
    tiers = aggregate_by_tier(bytes_by_node, topology)
    ranked = sorted(((tiers.get(t) or 0, t) for t in ("hbm", "ddr")), reverse=True)
    dominant_tier = None
    if _topology_usable(topology) and total and ranked[0][0] > ranked[1][0]:
        dominant_tier = ranked[0][1]
    dominant_node = max(bytes_by_node, key=lambda n: (bytes_by_node[n], -n)) if total else None
    on_cpu = sum(s for n, s in bytes_by_node.items() if n in set(cpu_nodes))
    return {
        "dominant_tier": dominant_tier,
        "dominant_node": dominant_node,
        "share_on_cpu_nodes": (on_cpu / total) if total else None,
    }


# --------------------------------------------------------------------------------------------------
# Process tree


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _stat_parent(proc_root: Path, pid: int) -> int | None:
    text = _read_text(proc_root / str(pid) / "stat")
    if text is None:
        return None
    fields = text.rsplit(")", 1)[-1].split()  # state, ppid, ...
    try:
        return int(fields[1])
    except (IndexError, ValueError):
        return None


def find_descendants(root_pid: int, proc_root: str | Path = "/proc") -> list[int]:
    """Every descendant pid of `root_pid` (children, grandchildren, ...), breadth first, from the
    parent pids in `<proc_root>/<pid>/stat`. The root itself is not included."""

    root = Path(proc_root)
    try:
        entries = [int(p.name) for p in root.iterdir() if p.name.isdigit()]
    except OSError:
        return []
    children: dict[int, list[int]] = {}
    for pid in entries:
        parent = _stat_parent(root, pid)
        if parent is not None:
            children.setdefault(parent, []).append(pid)
    found: list[int] = []
    queue = deque([root_pid])
    seen = {root_pid}
    while queue:
        for child in sorted(children.get(queue.popleft(), ())):
            if child not in seen:
                seen.add(child)
                found.append(child)
                queue.append(child)
    return found


def _allowed_cpus(proc_root: Path, pid: int) -> tuple[int, ...] | None:
    text = _read_text(proc_root / str(pid) / "status")
    if text is None:
        return None
    for line in text.splitlines():
        if line.startswith("Cpus_allowed_list:"):
            try:
                return tuple(parse_cpulist(line.split(":", 1)[1].strip()))
            except ValueError:
                return None
    return None


def _default_numastat(pid: int) -> str | None:
    exe = shutil.which("numastat")
    if exe is None:
        return None
    try:
        done = subprocess.run(
            [exe, "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "LC_ALL": "C"},
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


# --------------------------------------------------------------------------------------------------
# The monitor


@dataclass(slots=True)
class _Moment:
    index: int
    when: str
    source: str
    request_index: int | None
    t_ns: int
    processes: list[dict[str, Any]] = field(default_factory=list)


class PlacementMonitor:
    """Placement evidence monitor (ADR-031 interface plus an optional `on_done`, ADR-034).

    `proc_root`, `numastat` (a `pid -> text | None` function), `clock` and `page_size` are
    injectable so tests need no live process. `engine_report_paths` are paths or globs relative to
    the run directory of the engine's own placement report (TinyLlama.c verifies its page placement,
    brief §6.2); `expect_engine_report=True` makes a missing report a warning. `wrapper_argv` is the
    `numactl`/`taskset` prefix of the run, copied into `placement.json` (`requested`).
    `worker_comms` are prefixes of the `comm` of the engine's worker processes; the shares are taken
    over those processes only (none declared: every process).
    """

    name = "placement"

    def __init__(
        self,
        *,
        proc_root: str | Path = "/proc",
        numastat: Callable[[int], str | None] | None = None,
        clock: Callable[[], int] = time.monotonic_ns,
        page_size: int | None = None,
        engine_report_paths: Sequence[str] = DEFAULT_ENGINE_REPORTS,
        expect_engine_report: bool = False,
        wrapper_argv: Sequence[str] | None = None,
        worker_comms: Sequence[str] = (),
    ) -> None:
        self.proc_root = Path(proc_root)
        self.worker_comms = tuple(worker_comms)
        self._numastat = numastat if numastat is not None else _default_numastat
        self._clock = clock
        self._page_size = page_size
        self.engine_report_paths = tuple(engine_report_paths)
        self.expect_engine_report = expect_engine_report
        self.wrapper_argv = list(wrapper_argv) if wrapper_argv is not None else None
        self._ctx: MonitorContext | None = None
        self._pid: int | None = None
        self._moments: list[_Moment] = []
        self._warnings: list[dict[str, Any]] = []
        self._warned: set[str] = set()
        self._files: list[Path] = []
        self._rank_of_pid: dict[int, int] = {}
        self._first_ready_seen = False
        self._started = False

    # --- interface ------------------------------------------------------------

    def start(self, ctx: MonitorContext) -> None:
        self._ctx = ctx
        self._pid = None
        self._moments = []
        self._warnings = []
        self._warned = set()
        self._files = []
        self._first_ready_seen = False
        self._started = True
        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        if self._page_size is None:
            try:
                self._page_size = int(os.sysconf("SC_PAGE_SIZE"))
            except (ValueError, OSError, AttributeError):
                self._page_size = None
        if not self.proc_root.is_dir():
            self._warn_once(
                "numa_maps_unavailable",
                f"{self.proc_root} does not exist on this machine (not Linux): "
                "no placement evidence",
            )
        if ctx.topology is None:
            self._warn_once(
                "topology_unavailable",
                "no topology: bytes are reported per node but not per tier or socket",
            )
        elif ctx.topology.source != "sysfs":
            self._warn_once(
                "topology_not_provable", "topology is synthetic: tiers and sockets unknown"
            )

    def on_process(self, pid: int) -> None:
        self._pid = pid

    def on_ready(self, request_index: int, group: str | None) -> None:
        ctx = self._require_ctx()
        total = ctx.warmup_requests + ctx.measured_requests
        if not self._first_ready_seen:
            self._first_ready_seen = True
            self._snapshot("after_load", "on_ready_first", request_index)
            return
        if request_index == total - 1:
            self._snapshot("after_run", "on_ready_last", request_index)

    def on_done(self, requests_done: int) -> None:
        """Optional: call when the driver's `done n` arrives, before it is answered or the driver
        exits. It is the only moment that covers the last request; the harness may skip it."""

        self._snapshot("after_run", "on_done", requests_done)

    def assign_rank(self, pid: int, rank: int) -> None:
        """Tell the monitor that `pid` is the worker of rank `rank` (index into `placement.ranks`),
        when the harness or driver knows it (for example from a worker log)."""

        self._rank_of_pid[pid] = rank

    def stop(self) -> MonitorResult:
        ctx = self._require_ctx()
        if not any(m.when == "after_run" for m in self._moments):
            if self._pid is not None and self._readable(self._pid):
                self._snapshot("after_run", "stop", None)
            else:
                self._warn_once(
                    "placement_after_run_missing",
                    "no after_run snapshot: the driver had exited when stop() ran and the harness "
                    "did not call on_done; after_load is the only evidence",
                    ["measured.after_run"],
                )
        reports, parsed = self._collect_engine_reports(ctx)
        document = self._document(ctx, reports, parsed)
        path = ctx.output_dir / "placement.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(document, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        tmp.replace(path)
        self._files.append(path)
        measured = document["measured"]
        chosen = measured.get("after_run") or measured.get("after_load")
        summary = {
            "rss_by_node_bytes": (
                {str(n): b for n, b in chosen["bytes_by_node"].items()} if chosen else None
            )
        }
        # `summary.rss_by_node_bytes` is the only summary field this monitor owns: when it is null,
        # the warnings that explain why name it (ADR-032 text form, `code: message [fields]`).
        summary_fields = ["rss_by_node_bytes"] if summary["rss_by_node_bytes"] is None else []
        warnings = tuple(
            _warning_text(w, summary_fields if w["code"] in _EXPLAINS_NO_RSS else ())
            for w in self._warnings
        )
        files = tuple(self._rel(ctx, f) for f in self._files) + tuple(
            Path(r) for r in reports if (ctx.run_dir / r).exists()
        )
        return MonitorResult(name=self.name, files=files, summary=summary, warnings=warnings)

    # --- snapshots ------------------------------------------------------------

    def _require_ctx(self) -> MonitorContext:
        if self._ctx is None or not self._started:
            raise RuntimeError("PlacementMonitor.start(ctx) was not called")
        return self._ctx

    def _warn_once(self, code: str, message: str, fields: Sequence[str] = ()) -> None:
        key = f"{code}:{message}"
        if key not in self._warned:
            self._warned.add(key)
            self._warnings.append(_warning(code, message, fields))
            logger.warning("placement: %s: %s", code, message)

    def _readable(self, pid: int) -> bool:
        return (self.proc_root / str(pid) / "numa_maps").exists()

    def _rel(self, ctx: MonitorContext, path: Path) -> Path:
        try:
            return path.relative_to(ctx.run_dir)
        except ValueError:
            return path

    def _snapshot(self, when: str, source: str, request_index: int | None) -> None:
        ctx = self._require_ctx()
        moment = _Moment(
            index=len(self._moments),
            when=when,
            source=source,
            request_index=request_index,
            t_ns=self._clock(),
        )
        self._moments.append(moment)
        if self._pid is None:
            self._warn_once(
                "placement_pid_unknown", "on_process was never called: no process to observe", []
            )
            return
        pids = [self._pid, *find_descendants(self._pid, self.proc_root)]
        roles = self._roles(ctx, pids)
        for pid in pids:
            moment.processes.append(self._snapshot_process(ctx, moment, pid, roles[pid]))

    def _roles(self, ctx: MonitorContext, pids: list[int]) -> dict[int, dict[str, Any]]:
        """`main` for the driver pid; `rank-<r>` for a descendant whose allowed CPUs lie inside
        exactly one rank's CPUs (or that `assign_rank` named); else `child` with rank `None`."""

        ranks = ctx.placement.ranks
        out: dict[int, dict[str, Any]] = {}
        unattributed = []
        for pid in pids:
            if pid == self._pid:
                out[pid] = {"role": "main", "rank": None, "role_source": "driver_pid"}
                continue
            if pid in self._rank_of_pid and self._rank_of_pid[pid] < len(ranks):
                rank = self._rank_of_pid[pid]
                out[pid] = {"role": f"rank-{rank}", "rank": rank, "role_source": "assigned"}
                continue
            allowed = _allowed_cpus(self.proc_root, pid)
            matches = (
                [i for i, r in enumerate(ranks) if allowed and set(allowed) <= set(r.cpus)]
                if allowed
                else []
            )
            if len(matches) == 1 and len(ranks) > 1:
                out[pid] = {
                    "role": f"rank-{matches[0]}",
                    "rank": matches[0],
                    "role_source": "cpus_allowed",
                }
            else:
                out[pid] = {"role": "child", "rank": None, "role_source": None}
                unattributed.append(pid)
        if len(ranks) > 1 and unattributed:
            self._warn_once(
                "rank_attribution_unverified",
                "worker pids "
                + ",".join(str(p) for p in unattributed)
                + " could not be tied to a rank (their allowed CPUs do not select one rank): "
                "requested nodes for them are the union over ranks, so a worker on another "
                "rank's node is not detected; use assign_rank when the pids are known",
            )
        return out

    def _requested_nodes(
        self, ctx: MonitorContext, rank: int | None
    ) -> tuple[list[int], list[int]]:
        placement = ctx.placement
        if rank is not None and rank < len(placement.ranks):
            r = placement.ranks[rank]
            return list(r.mem_nodes), list(r.cpu_nodes)
        return list(placement.mem_nodes), list(placement.cpu_nodes)

    def _snapshot_process(
        self, ctx: MonitorContext, moment: _Moment, pid: int, role: dict[str, Any]
    ) -> dict[str, Any]:
        tag = f"{moment.index:02d}-{moment.when}-{pid}"
        entry: dict[str, Any] = {
            "moment": moment.index,
            "when": moment.when,
            "source": moment.source,
            "request_index": moment.request_index,
            "t_ns": moment.t_ns,
            "pid": pid,
            "role": role["role"],
            "rank": role["rank"],
            "role_source": role["role_source"],
            "comm": (_read_text(self.proc_root / str(pid) / "comm") or "").strip() or None,
            "numastat_bytes": None,
            "numastat_rows_bytes": None,
            "numa_maps_bytes": None,
            "policy_bytes": None,
            "raw_files": {"numa_maps": None, "numastat": None},
            "basis": None,
            "error": None,
        }
        maps_text, error = self._read_numa_maps(pid)
        parsed_maps: NumaMapsParse | None = None
        if maps_text is not None:
            parsed_maps = parse_numa_maps(maps_text, default_page_size=self._page_size)
            entry["numa_maps_bytes"] = {
                n: dict(k) for n, k in sorted(parsed_maps.bytes_by_node.items())
            }
            entry["policy_bytes"] = dict(sorted(parsed_maps.bytes_by_policy.items()))
            entry["raw_files"]["numa_maps"] = self._save(
                ctx, f"placement/numa_maps-{tag}.txt.gz", maps_text, gz=True
            )
            for message in parsed_maps.warnings:
                self._warn_once("numa_maps_partial", f"pid {pid}: {message}", ["snapshots"])
        else:
            entry["error"] = error
            self._warn_once(error["code"], error["message"], ["snapshots"])
        stat_text = self._numastat(pid) if self.proc_root.is_dir() else None
        parsed_stat = parse_numastat(stat_text) if stat_text else None
        if parsed_stat is not None and stat_text is not None:
            entry["numastat_bytes"] = {
                n: b for n, b in sorted((parsed_stat.total_by_node() or {}).items())
            } or None
            entry["numastat_rows_bytes"] = {
                label: dict(sorted(values.items())) for label, values in parsed_stat.rows.items()
            }
            entry["raw_files"]["numastat"] = self._save(
                ctx, f"placement/numastat-{tag}.txt", stat_text, gz=False
            )
            for message in parsed_stat.warnings:
                self._warn_once("numastat_partial", f"pid {pid}: {message}", ["snapshots"])
        elif self.proc_root.is_dir():
            self._warn_once(
                "numastat_unavailable",
                "numastat -p gave no table (numastat missing, no permission or process gone); "
                "numa_maps is the only per-node source for those snapshots",
                ["snapshots[].numastat_bytes"],
            )
        # aggregates: numa_maps is the basis; numastat (MiB, 2 decimals) only if it is missing
        by_node: dict[int, int] | None = None
        if parsed_maps is not None:
            by_node, entry["basis"] = parsed_maps.total_by_node(), "numa_maps"
        elif entry["numastat_bytes"] is not None:
            by_node, entry["basis"] = dict(entry["numastat_bytes"]), "numastat"
        requested, cpu_nodes = self._requested_nodes(ctx, role["rank"])
        entry["requested_mem_nodes"] = requested
        entry["bytes_by_node"] = by_node
        if by_node is None:
            entry.update(bytes_by_tier=None, bytes_by_socket=None, comparison=None, landing=None)
        else:
            entry["bytes_by_tier"] = aggregate_by_tier(by_node, ctx.topology)
            entry["bytes_by_socket"] = aggregate_by_socket(by_node, ctx.topology)
            entry["comparison"] = compare_to_request(
                by_node,
                requested,
                ctx.topology,
                requested_tier=ctx.placement.tier,
                cpu_nodes=cpu_nodes,
            )
            entry["landing"] = landing_pattern(by_node, ctx.topology, cpu_nodes)
        return entry

    def _read_numa_maps(self, pid: int) -> tuple[str | None, dict[str, str] | None]:
        if not self.proc_root.is_dir():
            return None, {
                "code": "numa_maps_unavailable",
                "message": f"{self.proc_root} does not exist on this machine (not Linux)",
            }
        path = self.proc_root / str(pid) / "numa_maps"
        try:
            return path.read_text(encoding="utf-8", errors="replace"), None
        except PermissionError:
            return None, {
                "code": "numa_maps_permission_denied",
                "message": f"no permission to read numa_maps of pid {pid} (another user, or "
                "ptrace restrictions in the container)",
            }
        except FileNotFoundError:
            return None, {
                "code": "process_vanished",
                "message": f"pid {pid} was gone when its numa_maps was read",
            }
        except OSError as error:  # ESRCH while the process exits, EIO and similar
            return None, {
                "code": "process_vanished",
                "message": f"pid {pid} gave no numa_maps "
                f"({error.strerror or type(error).__name__})",
            }

    def _save(self, ctx: MonitorContext, rel: str, text: str, *, gz: bool) -> str:
        path = ctx.output_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if gz:
            with gzip.open(path, "wt", encoding="utf-8") as handle:
                handle.write(text)
        else:
            path.write_text(text, encoding="utf-8")
        self._files.append(path)
        return str(self._rel(ctx, path))

    # --- engine report ------------------------------------------------------------

    def _collect_engine_reports(self, ctx: MonitorContext) -> tuple[list[str], dict[str, Any]]:
        found: list[str] = []
        for pattern in self.engine_report_paths:
            if any(ch in pattern for ch in "*?["):
                matches = sorted(ctx.run_dir.glob(pattern))
            else:
                matches = [ctx.run_dir / pattern] if (ctx.run_dir / pattern).is_file() else []
            for match in matches:
                if match.is_file():
                    rel = str(match.relative_to(ctx.run_dir))
                    if rel not in found:
                        found.append(rel)
        parsed: dict[str, Any] = {}
        for rel in found:
            path = ctx.run_dir / rel
            if path.stat().st_size > MAX_EMBEDDED_REPORT_BYTES:
                parsed[rel] = None
                self._warn_once(
                    "placement_report_not_embedded",
                    f"{rel} is larger than {MAX_EMBEDDED_REPORT_BYTES} bytes: kept as a file, "
                    "not embedded",
                )
                continue
            try:
                parsed[rel] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                parsed[rel] = None  # not JSON: the file itself is the evidence
        if not found:
            if self.expect_engine_report:
                self._warn_once(
                    "placement_report_unavailable",
                    "the engine wrote no placement report in the run directory "
                    f"(looked for {', '.join(self.engine_report_paths)})",
                    ["engine_reports"],
                )
        return found, parsed

    # --- document ------------------------------------------------------------

    def _moment_for(self, when: str) -> _Moment | None:
        """The moment used for `measured`: `on_done` over `on_ready_last` over `stop` for
        `after_run`; the only one for `after_load`."""

        order = {"on_ready_first": 0, "on_done": 0, "on_ready_last": 1, "stop": 2}
        candidates = [m for m in self._moments if m.when == when and m.processes]
        if not candidates:
            return None
        return min(candidates, key=lambda m: (order.get(m.source, 9), m.index))

    def _scored(self, readable: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
        """The processes the shares are taken over, and the scope: `all_processes` (no worker names
        declared, or none of them found: then a warning) or `workers`."""
        if not self.worker_comms:
            return readable, "all_processes"
        workers = [p for p in readable if (p["comm"] or "").startswith(self.worker_comms)]
        if workers:
            return workers, "workers"
        self._warn_once(
            "placement_workers_not_found",
            "no process whose name starts with "
            + " or ".join(repr(name) for name in self.worker_comms)
            + ": the shares are over every process, helpers included",
            ["measured"],
        )
        return readable, "all_processes"

    def _measured_block(self, ctx: MonitorContext, moment: _Moment | None) -> dict[str, Any] | None:
        if moment is None:
            return None
        readable = [p for p in moment.processes if p["bytes_by_node"] is not None]
        missing = [p["pid"] for p in moment.processes if p["bytes_by_node"] is None]
        if not readable:
            return None
        by_node: dict[int, int] = {}
        for process in readable:
            for node, size in process["bytes_by_node"].items():
                by_node[node] = by_node.get(node, 0) + size
        total = sum(by_node.values())
        scored, scope = self._scored(readable)
        scored_ids = {id(p) for p in scored}
        scored_total = sum(sum(p["bytes_by_node"].values()) for p in scored)
        # shares vs the request: each scored process against its own rank's nodes (union if unknown)
        on_requested = sum(p["comparison"]["bytes_on_requested_nodes"] for p in scored)
        on_tier_values = [p["comparison"]["bytes_on_requested_tier"] for p in scored]
        on_tier = None if any(v is None for v in on_tier_values) else sum(on_tier_values)
        others: dict[int, int] = {}
        for process in scored:
            requested = set(process["requested_mem_nodes"])
            for node, size in process["bytes_by_node"].items():
                if node not in requested:
                    others[node] = others.get(node, 0) + size
        tiers = aggregate_by_tier(by_node, ctx.topology)
        return {
            "when": moment.when,
            "source": moment.source,
            "request_index": moment.request_index,
            "t_ns": moment.t_ns,
            "basis": sorted({p["basis"] for p in readable}),
            "bytes_total": total,
            "bytes_by_node": dict(sorted(by_node.items())),
            "bytes_by_tier": tiers,
            "bytes_by_socket": aggregate_by_socket(by_node, ctx.topology),
            "requested": {
                "tier": ctx.placement.tier,
                "mem_nodes": list(ctx.placement.mem_nodes),
                "policy": ctx.placement.policy,
            },
            "scope": scope,
            "bytes_scored": scored_total,
            "bytes_on_requested_nodes": on_requested,
            "share_on_requested_nodes": (on_requested / scored_total) if scored_total else None,
            "bytes_on_requested_tier": on_tier,
            "share_on_requested_tier": (on_tier / scored_total)
            if (scored_total and on_tier is not None)
            else None,
            "bytes_on_other_nodes_by_tier": aggregate_by_tier(others, ctx.topology),
            "per_process": [
                {
                    "pid": p["pid"],
                    "role": p["role"],
                    "rank": p["rank"],
                    "comm": p["comm"],
                    "scored": id(p) in scored_ids,
                    "basis": p["basis"],
                    "requested_mem_nodes": p["requested_mem_nodes"],
                    "bytes_by_node": dict(sorted(p["bytes_by_node"].items())),
                    "bytes_by_tier": p["bytes_by_tier"],
                    "bytes_by_socket": p["bytes_by_socket"],
                    **{
                        key: p["comparison"][key]
                        for key in (
                            "bytes_total",
                            "bytes_on_requested_nodes",
                            "share_on_requested_nodes",
                            "bytes_on_other_nodes_by_tier",
                            "bytes_on_requested_tier",
                            "share_on_requested_tier",
                            "bytes_on_cpu_nodes",
                        )
                    },
                    "landing": p["landing"],
                }
                for p in readable
            ],
            "processes_without_evidence": missing,
        }

    def _document(
        self, ctx: MonitorContext, reports: list[str], parsed: dict[str, Any]
    ) -> dict[str, Any]:
        measured = {
            "after_load": self._measured_block(ctx, self._moment_for("after_load")),
            "after_run": self._measured_block(ctx, self._moment_for("after_run")),
        }
        # the derived blocks live in `measured`; the snapshots keep the per-process raw parse
        snapshots = [
            {k: v for k, v in p.items() if k not in ("comparison", "landing")}
            for m in self._moments
            for p in m.processes
        ]
        if measured["after_load"] is None and measured["after_run"] is None:
            self._warn_once(
                "placement_unavailable",
                "no process could be measured: every measured field is null",
                ["measured"],
            )
        return {
            "schema_version": SCHEMA_VERSION,
            "requested": {**ctx.placement.to_dict(), "wrapper_argv": self.wrapper_argv},
            "snapshots": snapshots,
            "measured": measured,
            "variant_detected": None,
            "variant_detected_note": "not decided here: WP-5.2 derives it from "
            "measured.*.per_process[].landing "
            "and the engine variant",
            "engine_reports": reports,
            "engine_reports_parsed": parsed,
            "warnings": list(self._warnings),
        }
