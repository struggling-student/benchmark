"""Monitors: hardware counters, power, process sampling and placement evidence (Phase 4, ADR-031).

Every monitor is a standalone object that follows `Monitor`. The harness
(`bench.store.execute_cell`) drives all of them through the same lifecycle; the monitor modules
never touch the store:

    start(ctx)            before the driver is launched (after the run directory exists)
    on_process(pid)       once, when the driver's pid is known
    on_ready(k, group)    at every `ready k` of the control pipe, before the harness answers `go k`;
                          `group` is the perf group of request k (`mem`, `compute`, `none`) or None
                          for warm-up requests (ADR-016)
    stop()                after the driver exited (also on failure); returns a MonitorResult

Optional hook (duck-typed, ADR-034): `on_done(n)` when the driver's `done n` arrives on the control
pipe. The harness calls it on every monitor that has it. `on_go(k)` (ADR-048) comes after every
monitor's `on_ready(k)`, right before `go k`.

Rules for every monitor (brief §4.5): missing permissions, files or events give `None` plus a
warning that names the reason, never a zero and never an estimate. Time stamps that must line
up with `markers.jsonl` are CLOCK_MONOTONIC nanoseconds (`time.monotonic_ns()` on Linux), the
clock the drivers use (ADR-003). Files go under `ctx.output_dir` with the names that
`docs/results-format.md` gives.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..topology import Topology
from ..types import ResolvedPlacement

__all__ = ["Monitor", "MonitorContext", "MonitorResult", "warning_from_text"]


@dataclass(frozen=True, slots=True)
class MonitorContext:
    """What a monitor may know about the cell it observes."""

    run_id: str
    run_dir: Path
    output_dir: Path  # where this monitor writes its files (created by the harness)
    placement: ResolvedPlacement
    topology: Topology | None  # None when discovery failed or is not meaningful (e.g. macOS)
    interval_ms: int  # sampling interval from the campaign protocol (perf_interval_ms)
    perf_cycle: tuple[str, ...]  # protocol perf cycle, e.g. ("mem", "compute", "none")
    warmup_requests: int
    measured_requests: int


@dataclass(frozen=True, slots=True)
class MonitorResult:
    """What a monitor hands back: its files (relative to the run directory), the fields it adds
    to `summary.json`, and its warnings."""

    name: str
    files: tuple[Path, ...] = ()
    summary: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


@runtime_checkable
class Monitor(Protocol):
    name: str

    def start(self, ctx: MonitorContext) -> None: ...

    def on_process(self, pid: int) -> None: ...

    def on_ready(self, request_index: int, group: str | None) -> None: ...

    def stop(self) -> MonitorResult: ...


_CODE = re.compile(r"[a-z][a-z0-9_]*")
_FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_.*\[\]-]*")


def warning_from_text(text: str, *, default_code: str = "monitor_warning") -> dict[str, Any]:
    """Turn a `MonitorResult.warnings` string into a `docs/results-format.md` §4.1 Warning.

    The monitors write `"<code>: <message>"`, and perf adds the dotted field paths as a trailing
    `" [<field>, <field>]"` (ADR-032). A string without a `<code>: ` prefix keeps its whole text as
    the message under `default_code`. A trailing bracket counts as fields only when every item looks
    like a dotted path, so a message that ends in a list (`['x', 'y']`) is left intact.
    """
    code, separator, rest = text.partition(": ")
    if not separator or not _CODE.fullmatch(code):
        return {"code": default_code, "message": text, "fields": []}
    message, fields = rest, []
    if rest.endswith("]"):
        head, bracket, tail = rest.rpartition(" [")
        items = tail[:-1].split(", ") if bracket else []
        if head and items and all(_FIELD.fullmatch(item) for item in items):
            message, fields = head, items
    return {"code": code, "message": message, "fields": fields}
