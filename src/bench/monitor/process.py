"""RSS sampling of the driver process and all its descendants (WP-4.2, ADR-031, ADR-033).

vLLM runs worker processes under the driver, so the engine's memory is the sum over the tree.
A sample walks `children(recursive=True)` of the driver (psutil) and reads each process's RSS;
processes that exit between listing and reading are skipped silently, a process that cannot be
read (`AccessDenied`) is recorded once as a warning and counted as missing, never as zero.

Output: `process.csv.gz` (`t_ns, pid, rss_bytes`, CLOCK_MONOTONIC ns, one row per live process per
sample; the total of a sample is the sum of its rows) and, in `summary`:

* `peak_rss_bytes`: the largest *sampled* total over the tree. It can underestimate a spike that
  falls between two samples. RSS counts a shared page once per process that maps it (mmap'd
  weights shared by workers are counted per worker), so the total is an upper bound for shared
  mappings and not the tree's proportional footprint.
* `process_tree`: `interval_ms`, `samples`, and per process `pid`, `name`, `peak_rss_bytes`
  (the larger of the largest sampled RSS and the kernel high-water mark `VmHWM` of
  `/proc/<pid>/status` when readable), `first_seen_ns`, `last_seen_ns`; plus
  `peak_rss_sum_of_process_peaks_bytes`, the upper bound that sums those per-process peaks.

* `huge_pages` (ADR-048): read once per driver process at the first `ready` (weights and KV cache
  are in place, no request is running): `pid`, `name`, `thp_enabled` (`THP_enabled` of
  `/proc/<pid>/status`; false = `PR_SET_THP_DISABLE` is in force), and from
  `/proc/<pid>/smaps_rollup` `rss_bytes`, `anonymous_bytes` and `anon_huge_bytes`
  (`AnonHugePages`). `None` where a file cannot be read.

`rss_by_node_bytes` is NOT produced here: it comes from `/proc/<pid>/numa_maps` in WP-4.3 (the
placement monitor, `placement.json`); results-format §7.5 takes it from there.

Cost (ADR-048). Listing the tree walks every process of the machine (psutil's children walk): 15 to
20 ms of CPU on a 112-core node, and when every core runs a pinned engine thread that time is taken
from one of them. Every such sample stalled the token in flight. So the tree is listed at every
`ready` and by the samples outside a request; during a request a sample reads only the processes
already known (two small /proc files each). A process that starts and ends inside one request is not
seen. The default period is `max(interval_ms, 500)` ms.
"""

from __future__ import annotations

import csv
import gzip
import io
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from . import MonitorContext, MonitorResult

__all__ = ["ProcessMonitor", "ProcessSampler"]

log = logging.getLogger(__name__)

CSV_COLUMNS = ("t_ns", "pid", "rss_bytes")
MIN_PERIOD_MS = 500
_HWM = re.compile(r"^VmHWM:\s+(\d+)\s+kB", re.MULTILINE)


def read_vmhwm(pid: int) -> int | None:
    """Kernel peak RSS of `pid` in bytes (`VmHWM`), or None (not Linux, process gone, no access)."""
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    match = _HWM.search(text)
    return int(match.group(1)) * 1024 if match else None


def _kb_fields(path: Path, names: dict[str, str]) -> dict[str, int | None]:
    """`{key: bytes}` for the `Name:  N kB` lines of a /proc file; None for what is missing."""
    found: dict[str, int | None] = dict.fromkeys(names)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return found
    for line in text.splitlines():
        label, _, rest = line.partition(":")
        for key, name in names.items():
            if label == name and rest.split()[:1] and rest.split()[0].isdigit():
                found[key] = int(rest.split()[0]) * 1024
    return found


def read_huge_pages(pid: int, proc: Path = Path("/proc")) -> dict[str, Any]:
    """The `huge_pages` record of one process, without its name."""
    enabled = None
    try:
        status = (proc / str(pid) / "status").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        status = ""
    match = re.search(r"^THP_enabled:\s+([01])$", status, re.MULTILINE)
    if match:
        enabled = match.group(1) == "1"
    sizes = _kb_fields(
        proc / str(pid) / "smaps_rollup",
        {"rss_bytes": "Rss", "anonymous_bytes": "Anonymous", "anon_huge_bytes": "AnonHugePages"},
    )
    return {"pid": pid, "thp_enabled": enabled, **sizes}


@dataclass(slots=True)
class _Seen:
    name: str
    peak_sampled: int
    hwm: int | None
    first_ns: int
    last_ns: int


class ProcessSampler:
    """Holds the tracked processes; `sample_once` is the unit tests call."""

    def __init__(
        self,
        pid: int,
        *,
        psutil_module: ModuleType | Any | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        hwm_reader: Callable[[int], int | None] = read_vmhwm,
    ) -> None:
        self.pid = pid
        self.warnings: list[str] = []
        self.rows: list[tuple[int, int, int]] = []  # (t_ns, pid, rss_bytes)
        self.totals: list[tuple[int, int]] = []  # (t_ns, summed rss over readable processes)
        self.seen: dict[int, _Seen] = {}
        self._clock_ns = clock_ns
        self._hwm_reader = hwm_reader
        self._warned: set[str] = set()
        self._tracked: dict[int, Any] = {}
        self._members: list[Any] = []  # the tree as last listed
        self._psutil: Any = psutil_module
        if self._psutil is None:
            try:
                import psutil
            except ImportError:
                self._warn("psutil_missing", "process_unavailable: psutil is not installed")
            else:
                self._psutil = psutil

    def _warn(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self.warnings.append(message)
            log.warning("%s", message)

    @property
    def available(self) -> bool:
        return self._psutil is not None

    def _tree(self) -> list[Any]:
        ps = self._psutil
        root = self._tracked.get(self.pid)
        if root is None:
            try:
                root = ps.Process(self.pid)
            except ps.NoSuchProcess:
                return []
            self._tracked[self.pid] = root
        try:
            members = [root, *root.children(recursive=True)]
        except (ps.NoSuchProcess, ps.ZombieProcess):
            return []
        except ps.AccessDenied:
            self._warn(
                "children_denied",
                f"process_unavailable: cannot list the children of pid {self.pid} (access denied)",
            )
            members = [root]
        return members

    def sample_once(self, *, relist: bool = True) -> int | None:
        """One RSS reading of the whole tree, listed again unless `relist` is false (then the
        processes of the last listing). Returns the total in bytes, or None when no process could
        be read (the sample then records nothing)."""
        if not self.available:
            return None
        ps = self._psutil
        stamp = self._clock_ns()
        total = 0
        readable = 0
        if relist or not self._members:
            self._members = self._tree()
        for proc in self._members:
            pid = proc.pid
            try:
                rss = int(proc.memory_info().rss)
                name = self.seen[pid].name if pid in self.seen else proc.name()
            except (ps.NoSuchProcess, ps.ZombieProcess):
                continue  # exited between listing and reading
            except ps.AccessDenied:
                self._warn(
                    f"denied-{pid}",
                    f"process_unavailable: cannot read the memory of pid {pid} (access denied); "
                    "its RSS is missing from the totals",
                )
                continue
            hwm = self._hwm_reader(pid)
            seen = self.seen.get(pid)
            if seen is None:
                seen = self.seen[pid] = _Seen(name, rss, hwm, stamp, stamp)
            else:
                seen.peak_sampled = max(seen.peak_sampled, rss)
                if hwm is not None:
                    seen.hwm = max(seen.hwm or 0, hwm)
                seen.last_ns = stamp
            self.rows.append((stamp, pid, rss))
            total += rss
            readable += 1
        if readable == 0:
            return None
        self.totals.append((stamp, total))
        return total

    # -- results -----------------------------------------------------------------------------

    def to_csv_gz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        writer.writerows(self.rows)
        with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
            stream.write(buffer.getvalue())

    def summary(self, interval_ms: int) -> dict[str, Any]:
        if not self.totals:
            return {"peak_rss_bytes": None}
        processes = []
        for pid in sorted(self.seen):
            seen = self.seen[pid]
            peak = max(seen.peak_sampled, seen.hwm or 0)
            processes.append(
                {
                    "pid": pid,
                    "name": seen.name,
                    "peak_rss_bytes": peak,
                    "first_seen_ns": seen.first_ns,
                    "last_seen_ns": seen.last_ns,
                }
            )
        return {
            "peak_rss_bytes": max(total for _, total in self.totals),
            "process_tree": {
                "interval_ms": interval_ms,
                "samples": len(self.totals),
                "processes": processes,
                "peak_rss_sum_of_process_peaks_bytes": sum(p["peak_rss_bytes"] for p in processes),
            },
        }


class ProcessMonitor:
    """Monitor (ADR-031): RSS of the driver and its descendants, sampled on a daemon thread."""

    name = "process"

    def __init__(
        self,
        *,
        interval_ms: int | None = None,
        psutil_module: ModuleType | Any | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        hwm_reader: Callable[[int], int | None] = read_vmhwm,
    ) -> None:
        self._interval_override = interval_ms
        self._psutil = psutil_module
        self._clock_ns = clock_ns
        self._hwm_reader = hwm_reader
        self._ctx: MonitorContext | None = None
        self._sampler: ProcessSampler | None = None
        self._interval_ms = MIN_PERIOD_MS
        self._stop = threading.Event()
        self._sampling = threading.Lock()  # a listing in progress ends before a request starts
        self._in_request = False
        self._thread: threading.Thread | None = None
        self._early_warnings: list[str] = []
        self._huge_pages: list[dict[str, Any]] | None = None

    def start(self, ctx: MonitorContext) -> None:
        self._ctx = ctx
        self._interval_ms = self._interval_override or max(ctx.interval_ms, MIN_PERIOD_MS)

    def on_process(self, pid: int) -> None:
        sampler = self._sampler = ProcessSampler(
            pid,
            psutil_module=self._psutil,
            clock_ns=self._clock_ns,
            hwm_reader=self._hwm_reader,
        )
        if not sampler.available:
            return
        sampler.sample_once()
        self._thread = threading.Thread(target=self._run, name="process-sampler", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        assert self._sampler is not None
        period = self._interval_ms / 1000
        deadline = time.monotonic() + period
        while not self._stop.wait(max(deadline - time.monotonic(), 0.0)):
            try:
                with self._sampling:
                    self._sampler.sample_once(relist=not self._in_request)
            except Exception:  # a monitor must never kill the run
                log.exception("process sample failed")
            deadline += period
            now = time.monotonic()
            if deadline < now:
                deadline = now + period

    def on_ready(self, request_index: int, group: str | None) -> None:
        del request_index, group
        with self._sampling:
            self._in_request = False
            if self._sampler is not None and self._sampler.available:
                self._sampler.sample_once()
        if self._huge_pages is None and self._sampler is not None:
            self._huge_pages = [
                {**read_huge_pages(pid), "name": seen.name}
                for pid, seen in sorted(self._sampler.seen.items())
            ]

    def on_go(self, request_index: int) -> None:
        del request_index
        with self._sampling:
            self._in_request = True

    def on_done(self, requests_done: int) -> None:
        del requests_done
        self._in_request = False

    def stop(self) -> MonitorResult:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=max(5.0, self._interval_ms / 1000 * 2))
        sampler = self._sampler
        if sampler is None or self._ctx is None:
            return MonitorResult(
                self.name,
                summary={"peak_rss_bytes": None},
                warnings=(
                    "process_unavailable: the driver pid was never reported (on_process)"
                    " [peak_rss_bytes, process_tree]",
                ),
            )
        warnings = list(sampler.warnings)
        summary = sampler.summary(self._interval_ms)
        if "process_tree" in summary:
            summary["process_tree"]["huge_pages"] = self._huge_pages
        if not sampler.totals and sampler.available:
            warnings.append(
                f"process_unavailable: no RSS could be read for pid {sampler.pid} or its children"
            )
        files: tuple[Path, ...] = ()
        if sampler.rows:
            target = self._ctx.output_dir / "process.csv.gz"
            sampler.to_csv_gz(target)
            try:
                files = (target.relative_to(self._ctx.run_dir),)
            except ValueError:
                files = (target,)
        if summary.get("peak_rss_bytes") is None:  # every warning explains the missing tree
            warnings = [f"{text} [peak_rss_bytes, process_tree]" for text in warnings]
        return MonitorResult(self.name, files, summary, tuple(warnings))
