"""Who ran on the engine's cores during each request (ADR-048).

A pinned engine thread that spins at a barrier loses its core when any other thread becomes
runnable there, and the token in flight waits for it. This monitor records the evidence per
request from `/proc`, without privileges and without a sampling thread: one snapshot when the
request starts and one when it ends, both outside the request itself.

- the request starts: `on_go(k)`, after every monitor's `on_ready`, right before the harness
  answers `go k`;
- the request ends: `on_ready(k + 1)` or `on_done(n)`. The monitor is first in the monitor list, so
  it reads before perf restarts and before the placement evidence.

A snapshot reads, per thread: `/proc/<pid>/task/<tid>/schedstat` (run time and run delay, the time
spent runnable but waiting for a CPU, in ns), `status` (voluntary and involuntary context switches,
`Cpus_allowed_list`) and `stat` (the CPU it last ran on). Roles: `engine` (the driver's process
tree), `harness` (this process and its other descendants: samplers, `perf stat`) and `other`
(every other process of the node, its main thread only; kernel threads included).

Output: `sched.csv.gz`, one row per thread that ran or waited during a request, and the summary
field `sched`:

- `harness_cpus`, `harness_cpus_source`: where the harness was pinned (`reserved`,
  `unused_socket`) or `shared`: not pinned, no core was free;
- `requests`: per request `request_index`; `pinned_threads` (engine threads allowed on exactly one
  CPU); `pinned_wait_ms` (sum of their run delay), `pinned_wait_max_ms` (the worst thread),
  `pinned_involuntary` (involuntary switches); `floating_engine_ms` (run time of the engine's other
  threads); `harness_ms`, `other_ms` (run time); and `on_engine_cpus_ms`: the run time of
  `harness`, `other` and floating `engine` threads whose last CPU belongs to a pinned engine thread.

A CPU is the one a thread was last seen on, so the last field is an indication for threads that
migrate; the run delay is exact. `None` where `/proc` has no such file (macOS).
"""

from __future__ import annotations

import csv
import gzip
import io
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import MonitorContext, MonitorResult

__all__ = ["SchedMonitor", "ThreadState", "snapshot"]

log = logging.getLogger(__name__)

CSV_COLUMNS = (
    "request_index",
    "role",
    "pid",
    "tid",
    "comm",
    "cpu",
    "pinned",
    "run_ns",
    "wait_ns",
    "voluntary",
    "involuntary",
)
_STATUS = re.compile(
    r"^(Cpus_allowed_list|voluntary_ctxt_switches|nonvoluntary_ctxt_switches):\s*(\S+)", re.M
)


@dataclass(frozen=True, slots=True)
class ThreadState:
    role: str
    pid: int
    comm: str
    cpu: int
    pinned: bool
    run_ns: int
    wait_ns: int
    voluntary: int
    involuntary: int


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return None


def _stat(text: str) -> tuple[str, int, int]:
    """`(comm, ppid, last CPU)` of a /proc stat line; comm may contain spaces and parentheses."""
    head, _, tail = text.rpartition(")")
    fields = tail.split()
    return head.partition("(")[2], int(fields[1]), int(fields[36])


def _thread(role: str, pid: int, base: str) -> ThreadState | None:
    sched, stat, status = (_read(f"{base}/{name}") for name in ("schedstat", "stat", "status"))
    if sched is None or stat is None or status is None:
        return None  # exited
    run, wait = (int(v) for v in sched.split()[:2])
    comm, _, cpu = _stat(stat)
    found = dict(_STATUS.findall(status))
    allowed = found.get("Cpus_allowed_list", "")
    return ThreadState(
        role=role,
        pid=pid,
        comm=comm,
        cpu=cpu,
        pinned=allowed.isdigit(),
        run_ns=run,
        wait_ns=wait,
        voluntary=int(found.get("voluntary_ctxt_switches", 0)),
        involuntary=int(found.get("nonvoluntary_ctxt_switches", 0)),
    )


def snapshot(engine_pid: int, own_pid: int, proc: str = "/proc") -> dict[int, ThreadState]:
    """Every thread of the engine and harness trees and the main thread of every other process, by
    thread id."""
    parents: dict[int, int] = {}
    for name in os.listdir(proc):
        if name.isdigit():
            text = _read(f"{proc}/{name}/stat")
            if text is not None:
                parents[int(name)] = _stat(text)[1]

    def role(pid: int) -> str:
        seen = set()
        while pid in parents and pid not in seen:
            if pid == engine_pid:
                return "engine"
            if pid == own_pid:
                return "harness"
            seen.add(pid)
            pid = parents[pid]
        return "other"

    states: dict[int, ThreadState] = {}
    for pid in parents:
        kind = role(pid)
        tids = [pid]
        if kind != "other":
            try:
                tids = [int(t) for t in os.listdir(f"{proc}/{pid}/task")]
            except OSError:
                continue
        for tid in tids:
            state = _thread(kind, pid, f"{proc}/{pid}/task/{tid}")
            if state is not None:
                states[tid] = state
    return states


class SchedMonitor:
    """Monitor (ADR-031) of the run delay of the engine's threads and of what ran beside them."""

    name = "sched"

    def __init__(
        self, harness_cpus: Sequence[int] = (), harness_cpus_source: str = "shared"
    ) -> None:
        self._harness = (list(harness_cpus), harness_cpus_source)
        self._ctx: MonitorContext | None = None
        self._pid: int | None = None
        self._open: tuple[int, dict[int, ThreadState]] | None = None
        self._rows: list[tuple[Any, ...]] = []
        self._requests: list[dict[str, Any]] = []
        self._available = os.path.exists("/proc/self/schedstat")

    def start(self, ctx: MonitorContext) -> None:
        self._ctx = ctx

    def on_process(self, pid: int) -> None:
        self._pid = pid

    def on_ready(self, request_index: int, group: str | None) -> None:
        del request_index, group
        self._close()

    def on_go(self, request_index: int) -> None:
        if self._available and self._pid is not None:
            self._open = (request_index, snapshot(self._pid, os.getpid()))

    def on_done(self, requests_done: int) -> None:
        del requests_done
        self._close()

    def _close(self) -> None:
        if self._open is None or self._pid is None:
            return
        index, before = self._open
        self._open = None
        self.add(index, before, snapshot(self._pid, os.getpid()))

    def add(
        self, index: int, before: dict[int, ThreadState], after: dict[int, ThreadState]
    ) -> None:
        """The difference of two snapshots: rows and the request's summary."""
        pinned: list[tuple[int, int]] = []
        engine_cpus = {s.cpu for s in after.values() if s.role == "engine" and s.pinned}
        total = {"floating_engine": 0, "harness": 0, "other": 0}
        beside = 0
        for tid, now in sorted(after.items()):
            old = before.get(tid)
            was = (old.run_ns, old.wait_ns, old.voluntary, old.involuntary) if old else (0,) * 4
            run, wait = now.run_ns - was[0], now.wait_ns - was[1]
            voluntary, involuntary = now.voluntary - was[2], now.involuntary - was[3]
            if now.role == "engine" and now.pinned:
                pinned.append((wait, involuntary))
            else:
                total["floating_engine" if now.role == "engine" else now.role] += run
                if now.cpu in engine_cpus:
                    beside += run
            if run or wait:
                self._rows.append(
                    (index, now.role, now.pid, tid, now.comm, now.cpu, int(now.pinned), run, wait)
                    + (voluntary, involuntary)
                )

        def ms(ns: int) -> float:
            return round(ns / 1e6, 3)

        self._requests.append(
            {
                "request_index": index,
                "pinned_threads": len(pinned),
                "pinned_wait_ms": ms(sum(w for w, _ in pinned)),
                "pinned_wait_max_ms": ms(max((w for w, _ in pinned), default=0)),
                "pinned_involuntary": sum(n for _, n in pinned),
                "floating_engine_ms": ms(total["floating_engine"]),
                "harness_ms": ms(total["harness"]),
                "other_ms": ms(total["other"]),
                "on_engine_cpus_ms": ms(beside),
            }
        )

    def stop(self) -> MonitorResult:
        cpus, source = self._harness
        summary: dict[str, Any] = {
            "harness_cpus": cpus,
            "harness_cpus_source": source,
            "requests": self._requests or None,
        }
        warnings: tuple[str, ...] = ()
        if not self._available:
            warnings = ("sched_unavailable: no /proc/<pid>/schedstat on this machine [sched]",)
        files: tuple[Path, ...] = ()
        if self._rows and self._ctx is not None:
            target = self._ctx.output_dir / "sched.csv.gz"
            buffer = io.StringIO(newline="")
            writer = csv.writer(buffer, lineterminator="\n")
            writer.writerow(CSV_COLUMNS)
            writer.writerows(self._rows)
            with gzip.open(target, "wt", encoding="utf-8", newline="") as stream:
                stream.write(buffer.getvalue())
            files = (target.relative_to(self._ctx.run_dir),)
        return MonitorResult(self.name, files, {"sched": summary}, warnings)
