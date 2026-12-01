"""perf counter groups, switched between requests, and the idle baseline (WP-4.1, ADR-032).

Normative: brief §4.5; ADR-012 (AMX per phase), ADR-016 (groups switched between requests through
the control pipe), ADR-031 (monitor interface); `docs/results-format.md` §7.5 (`summary.json`
`perf`), §7.6 (`perf/<group>.csv.gz`, raw files), §6.3 (idle baseline).

**Groups.** MEM and COMPUTE are the prior-art strings
(`TL@6647545:scripts/lib/xengine-common.sh:39-40`, `PRIOR_ART_MEM`, `PRIOR_ART_COMPUTE`) plus three
events the brief asks for (§4.5) that the prior-art xengine groups lack: CAS writes (strings from
the same revision's `concurrent-tiers.sbatch:165`) and LLC misses (`cache-misses`, perf's generic
event; on Intel it is the architectural "LLC Misses" event, event 0x2E umask 0x41, Intel SDM Vol. 3B
"Pre-defined architectural performance events"). Every event is resolved at start against `perf list
--details` (aliases) and the PMUs in `/sys/bus/event_source/devices` (raw `pmu/event=…/` strings),
then the whole group is opened once with `perf stat -a -x, -e <group> -- true`. An event that is
missing or refused is left out of the perf command and its fields are `None` with a warning that
names the reason. It is never dropped silently.

**Switching.** `on_ready(k, group)` (before the harness answers `go k`) stops the previous perf
process and starts `[sudo -n] perf stat -a --per-socket -I <interval_ms> -x, -e <group>` for request
k. It then waits until perf has printed its first interval row, so counting runs before the request
starts. Before stopping a perf process the monitor waits until perf has printed a row that ends
after the call: perf drops the trailing partial interval when interrupted, and this wait keeps the
end of the previous request inside the recorded rows. perf runs without a workload and stops on
SIGINT; `sudo` relays the signal (sudo(8), "Signal handling") only when it comes from another
process group, so the process is started in a new session (verified on CRESCO8, 2026-12-01).
`on_process(pid)` starts `load_group` (default MEM) so the load window is covered too.

**Per socket.** `--per-socket` aggregates core events over the CPUs of a socket. Uncore events (IMC,
HBM, UPI, RAPL) are counted by one CPU per socket (the PMU's cpumask), and perf merges the boxes of
one PMU type (`uncore_imc_0…N`) into a single count per socket: one row per socket per event, summed
over that socket's channels and links. `--no-merge` is not used. Socket ids are perf's `S<n>`, the
physical package id, the same id `bench.topology` reads.

**Clock.** perf's `-I` stamps are seconds since perf started counting. The monitor reads perf's
output through a pipe and timestamps each line on arrival (CLOCK_MONOTONIC, the drivers' clock). The
start of counting `t0` is at least the spawn time and at most `arrival − stamp` for every row. The
estimate is the smallest `arrival − stamp` (method `row_arrival`); `skew_ns = t0 − spawn` is perf's
start-up time. Without arrival times the spawn time is used (method `spawn`).

**Not counted.** A `<not counted>` / `<not supported>` row is a missing value: its `value` is empty
in the series (never 0), its `running_pct` (perf prints 0) is kept as printed but is not a
multiplexing ratio, so `min_running_pct` is taken over counted rows only, and the run gets one
`event_not_counted` warning per event naming it (review F12).

**Missing perf.** No perf binary, no permission (no sudo, `perf_event_paranoid`), or a failed probe
give `available: false` with the reason, and every hardware field is `None`. On macOS this is the
expected result.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import io
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Protocol

from . import MonitorContext, MonitorResult
from .markers import (
    Interval,
    PhaseWindows,
    Window,
    default_calibration,
    derive_window,
    load_phase_windows,
    warning,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AMX_BUSY_EXPECTED",
    "COMPUTE_EVENTS",
    "GROUPS",
    "MEM_EVENTS",
    "PRIOR_ART_COMPUTE",
    "PRIOR_ART_MEM",
    "CommandResult",
    "EventSpec",
    "EventStatus",
    "PerfMonitor",
    "PerfProbe",
    "PerfRow",
    "SubprocessRunner",
    "parse_perf_csv",
    "parse_perf_list",
    "perf_stat_command",
    "probe_perf",
    "record_idle_baseline",
    "rows_to_intervals",
]

# --------------------------------------------------------------------------------------------------
# Event groups
# --------------------------------------------------------------------------------------------------

#: The prior-art group strings, verbatim (`TL@6647545:scripts/lib/xengine-common.sh:39-40`).
PRIOR_ART_MEM = (
    "uncore_imc/event=0x05,umask=0xcf,name=ddr_cas_rd/,"
    "uncore_type_14/event=0x05,umask=0xcf,name=hbm_cas_rd/,"
    "unc_upi_rxl_flits.all_data,unc_upi_txl_flits.all_data,power/energy-pkg/,power/energy-ram/"
)
PRIOR_ART_COMPUTE = (
    "cycles,ref-cycles,instructions,EXE.AMX_BUSY,power/energy-pkg/,power/energy-ram/"
)

_COMMON = "TL@6647545:scripts/lib/xengine-common.sh"
_WRITES = (
    "TL@6647545:scripts/concurrent-tiers.sbatch:165 (also hbm-ddr-research.sbatch:98, "
    "hybrid-campaign.sbatch:269)"
)


@dataclass(frozen=True, slots=True)
class EventSpec:
    """One requested event: its normalized name (results-format §7.6), the string given to perf and
    where that string comes from."""

    name: str
    raw: str
    source: str
    added: bool = False  # True: not in the prior-art xengine group string


_L39 = f"{_COMMON}:39"
MEM_EVENTS = (
    EventSpec("ddr_cas_rd", "uncore_imc/event=0x05,umask=0xcf,name=ddr_cas_rd/", _L39),
    EventSpec("hbm_cas_rd", "uncore_type_14/event=0x05,umask=0xcf,name=hbm_cas_rd/", _L39),
    EventSpec("upi_rx_flits", "unc_upi_rxl_flits.all_data", _L39),
    EventSpec("upi_tx_flits", "unc_upi_txl_flits.all_data", _L39),
    EventSpec("energy_pkg", "power/energy-pkg/", _L39),
    EventSpec("energy_ram", "power/energy-ram/", _L39),
    EventSpec("ddr_cas_wr", "uncore_imc/event=0x05,umask=0xf0,name=ddr_cas_wr/", _WRITES, True),
    EventSpec("hbm_cas_wr", "uncore_type_14/event=0x05,umask=0xf0,name=hbm_cas_wr/", _WRITES, True),
)
COMPUTE_EVENTS = (
    EventSpec("cycles", "cycles", f"{_COMMON}:40"),
    EventSpec("ref_cycles", "ref-cycles", f"{_COMMON}:40"),
    EventSpec("instructions", "instructions", f"{_COMMON}:40"),
    EventSpec("amx_busy", "EXE.AMX_BUSY", f"{_COMMON}:40"),
    EventSpec("energy_pkg", "power/energy-pkg/", f"{_COMMON}:40"),
    EventSpec("energy_ram", "power/energy-ram/", f"{_COMMON}:40"),
    EventSpec(
        "llc_misses",
        "cache-misses",
        "brief §4.5 (not in the prior art); perf generic event, Intel architectural LLC Misses "
        "(event 0x2E, umask 0x41; Intel SDM Vol. 3B)",
        True,
    ),
)
GROUPS: dict[str, tuple[EventSpec, ...]] = {"mem": MEM_EVENTS, "compute": COMPUTE_EVENTS}

#: `EXE.AMX_BUSY` on Sapphire Rapids / Xeon Max: event 0xB7, umask 0x02. Source: earlier cluster
#: calibration on Xeon CPU Max 9480 (2026-09-27, outside this checkout, INVENTORY §5 item 14) and
#: Intel's SPR core event list. Used only (a) to cross-check the encoding `perf list` resolves and
#: (b) as the raw fallback on a Xeon Max whose perf lacks the alias. RE-VERIFY (V-PERF-1).
AMX_BUSY_EXPECTED = {"event": 0xB7, "umask": 0x02}
AMX_BUSY_FALLBACK = "cpu/event=0xb7,umask=0x02,name=amx_busy/"
#: `AMX_OPS_RETIRED.*` are not Sapphire Rapids events (they read 0 on real AMX work): never used.
FORBIDDEN_EVENTS = ("amx_ops_retired",)

#: Brief §4.5: perf interval 100–200 ms.
INTERVAL_RANGE_MS = (100, 200)
#: Idle baseline interval: `TL@6647545:scripts/lib/xengine-common.sh:228` (`-I 1000 … -- sleep 10`).
IDLE_INTERVAL_MS = 1000
IDLE_MIN_SECONDS = 10.0  # brief §4.5

SYSFS_PMUS = Path("/sys/bus/event_source/devices")

# --------------------------------------------------------------------------------------------------
# Command runner (injected; tests never call perf)
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CommandResult:
    returncode: int | None  # None: the command could not be run (see `error`) or timed out
    stdout: str = ""
    stderr: str = ""
    error: str | None = None


class PerfHandle(Protocol):
    """A running perf process whose output lines are timestamped on arrival."""

    def lines(self) -> list[tuple[int | None, str]]: ...  # (arrival ns or None, line) so far

    def poll(self) -> int | None: ...

    def interrupt(self) -> None: ...

    def wait(self, timeout_s: float) -> int | None: ...  # None on timeout

    def kill(self) -> None: ...


class Runner(Protocol):
    def which(self, program: str) -> str | None: ...

    def run(self, argv: Sequence[str], timeout_s: float) -> CommandResult: ...

    def spawn(self, argv: Sequence[str]) -> PerfHandle: ...

    def list_pmus(self) -> list[str] | None: ...


class _ProcessHandle:
    def __init__(self, argv: Sequence[str], clock: Callable[[], int]) -> None:
        self._clock = clock
        self._lines: list[tuple[int | None, str]] = []
        self._lock = threading.Lock()
        self._process = subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # perf stat prints its counts on stderr
            # sudo does not relay a SIGINT that comes from its own process group: perf kept
            # counting, the stop timed out and only sudo was killed, leaving a root perf that
            # shared the core counters with the next request's session (CRESCO8, 2026-12-01)
            start_new_session=True,
        )
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        assert self._process.stdout is not None
        for raw in iter(self._process.stdout.readline, b""):
            stamp = self._clock()
            with self._lock:
                self._lines.append((stamp, raw.decode("utf-8", "replace").rstrip("\r\n")))

    def lines(self) -> list[tuple[int | None, str]]:
        with self._lock:
            return list(self._lines)

    def poll(self) -> int | None:
        return self._process.poll()

    def interrupt(self) -> None:
        if self._process.poll() is None:
            self._process.send_signal(signal.SIGINT)

    def wait(self, timeout_s: float) -> int | None:
        try:
            code = self._process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return None
        self._reader.join(timeout=timeout_s)
        return code

    def kill(self) -> None:
        if self._process.poll() is None:
            self._process.kill()


class SubprocessRunner:
    """The real runner: subprocesses and sysfs."""

    def __init__(self, clock: Callable[[], int] = time.monotonic_ns) -> None:
        self._clock = clock

    def which(self, program: str) -> str | None:
        return shutil.which(program)

    def run(self, argv: Sequence[str], timeout_s: float) -> CommandResult:
        try:
            done = subprocess.run(
                list(argv), capture_output=True, text=True, timeout=timeout_s, check=False
            )
        except subprocess.TimeoutExpired:
            return CommandResult(None, error=f"timed out after {timeout_s} s")
        except OSError as exc:
            return CommandResult(None, error=str(exc))
        return CommandResult(done.returncode, done.stdout, done.stderr)

    def spawn(self, argv: Sequence[str]) -> PerfHandle:
        return _ProcessHandle(argv, self._clock)

    def list_pmus(self) -> list[str] | None:
        try:
            return sorted(os.listdir(SYSFS_PMUS))
        except OSError:
            return None


# --------------------------------------------------------------------------------------------------
# perf output parsing
# --------------------------------------------------------------------------------------------------

_SOCKET = re.compile(r"S(\d+)")
_NOT_COUNTED = ("<not counted>", "<not supported>")


@dataclass(frozen=True, slots=True)
class PerfRow:
    """One CSV line of `perf stat -x,` (interval or not, per socket or not)."""

    stamp_ns: int | None  # -I time stamp (end of the interval, since counting started)
    socket: int | None
    value: float | None
    status: str  # "counted", "not counted", "not supported"
    unit: str
    event: str  # as perf printed it
    run_ns: int | None
    running_pct: float | None
    arrival_ns: int | None = None


def _seconds_to_ns(text: str) -> int | None:
    try:
        return int(Decimal(text.strip()) * 1_000_000_000)
    except (InvalidOperation, ValueError):
        return None


def _float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def parse_perf_line(line: str, arrival_ns: int | None = None) -> PerfRow | None:
    """Parse one CSV line; `None` for comments, blanks and anything that is not a counter row
    (the layouts of `TL@6647545:tools/xengine_summary.py:71-108`)."""
    if not line.strip() or line.lstrip().startswith("#"):
        return None
    f = [part.strip() for part in line.split(",")]
    stamp: int | None = None
    socket: int | None = None
    i = 0
    if _SOCKET.fullmatch(f[0]):  # S0,ncpus,value,...
        socket, i = int(f[0][1:]), 2
    elif len(f) > 1 and _SOCKET.fullmatch(f[1]):  # time,S0,ncpus,value,...
        stamp, socket, i = _seconds_to_ns(f[0]), int(f[1][1:]), 3
        if stamp is None:
            return None
    elif (
        len(f) > 1
        and _float(f[0]) is not None
        and (_float(f[1]) is not None or f[1] in _NOT_COUNTED)
    ):
        stamp, i = _seconds_to_ns(f[0]), 1  # time,value,...
    if len(f) < i + 5:
        return None
    value_text, unit, event, run_text, pct_text = f[i : i + 5]
    if not event:
        return None
    if value_text in _NOT_COUNTED:
        value, status = None, value_text.strip("<>")
    else:
        value, status = _float(value_text), "counted"
        if value is None:
            return None
    run_ns = int(run_text) if run_text.isdigit() else None
    return PerfRow(stamp, socket, value, status, unit, event, run_ns, _float(pct_text), arrival_ns)


def parse_perf_csv(
    lines: Iterable[str | tuple[int | None, str]],
) -> tuple[list[PerfRow], list[str]]:
    """All counter rows, and the other non-empty, non-comment lines (perf or sudo messages)."""
    rows: list[PerfRow] = []
    other: list[str] = []
    for item in lines:
        arrival, text = item if isinstance(item, tuple) else (None, item)
        row = parse_perf_line(text, arrival)
        if row is not None:
            rows.append(row)
        elif text.strip() and not text.lstrip().startswith("#"):
            other.append(text.strip())
    return rows, other


def _event_keys(spec_raw: str) -> set[str]:
    """Spellings perf may print for an event given as `spec_raw`."""
    raw = spec_raw.strip()
    keys = {raw.lower()}
    match = re.search(r"name=([^,/]+)", raw)
    if match:
        keys.add(match.group(1).lower())
    inner = re.fullmatch(r"cpu[^/]*/([^/=,]+)/", raw)
    if inner:
        keys.add(inner.group(1).lower())
    return keys


def _printed_key(event: str) -> str:
    text = re.sub(r":[A-Za-z]+$", "", event.strip()).lower()
    inner = re.fullmatch(r"cpu[^/]*/([^/=,]+)/", text)
    return inner.group(1) if inner else text


def rows_to_intervals(
    rows: Sequence[PerfRow],
    events: Mapping[str, str],
    t0_ns: int,
    *,
    request_index: int | None = None,
) -> tuple[list[Interval], list[str]]:
    """Turn interval rows into `Interval`s on the drivers' clock.

    `events`: raw event string given to perf → normalized name. The interval of a row starts at the
    previous stamp of the same (socket, event), or at 0 (counting start) for the first row. Rows
    without a stamp (not `-I` output) are skipped. Returns the intervals and the printed event names
    that matched no requested event.
    """
    lookup: dict[str, tuple[str, str]] = {}
    for raw, name in events.items():
        for key in _event_keys(raw):
            lookup[key] = (name, raw)
    previous: dict[tuple[int | None, str], int] = {}
    out: list[Interval] = []
    unknown: list[str] = []
    for row in rows:
        if row.stamp_ns is None:
            continue
        match = lookup.get(_printed_key(row.event))
        if match is None:
            if row.event not in unknown:
                unknown.append(row.event)
            continue
        name, raw = match
        key = (row.socket, name)
        start = previous.get(key, 0)
        previous[key] = row.stamp_ns
        if row.stamp_ns <= start:
            continue
        out.append(
            Interval(
                t_start_ns=t0_ns + start,
                t_end_ns=t0_ns + row.stamp_ns,
                socket=row.socket,
                event=name,
                value=row.value,
                running_pct=row.running_pct,
                request_index=request_index,
                raw_event=raw,
                unit=row.unit,
            )
        )
    return out, unknown


def align(rows: Sequence[PerfRow], spawn_ns: int) -> dict[str, Any]:
    """Start of counting on the drivers' clock (see the module docstring, "Clock")."""
    bounds = [
        row.arrival_ns - row.stamp_ns
        for row in rows
        if row.arrival_ns is not None and row.stamp_ns is not None
    ]
    if not bounds:
        return {"method": "spawn", "t0_ns": spawn_ns, "skew_ns": 0, "note": None}
    t0 = min(bounds)
    note = None
    if t0 < spawn_ns:  # cannot happen with one clock; kept visible if it does
        note = f"row arrival bound {t0} is before the spawn time {spawn_ns}; spawn time used"
        t0 = spawn_ns
    return {"method": "row_arrival", "t0_ns": t0, "skew_ns": t0 - spawn_ns, "note": note}


# --------------------------------------------------------------------------------------------------
# perf list and the probe
# --------------------------------------------------------------------------------------------------

_ENCODING_LINE = re.compile(r"^\s*([A-Za-z0-9_]+)/([^/]*\bevent=[^/]*)/\s*$")


def parse_perf_list(text: str) -> tuple[set[str], dict[str, str]]:
    """Event names (lower case) and, where `perf list --details` printed one, each alias's encoding
    line (`cpu/event=0xb7,umask=0x2,…/`)."""
    names: set[str] = set()
    encodings: dict[str, str] = {}
    last: str | None = None
    in_description = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if in_description:  # a description wrapped over several lines
            in_description = "]" not in stripped
            continue
        match = _ENCODING_LINE.match(line)
        if match and last is not None:
            encodings.setdefault(last, f"{match.group(1)}/{match.group(2)}/")
            continue
        if stripped.startswith("["):
            in_description = "]" not in stripped
            continue
        if stripped.endswith(":"):
            continue  # a section header such as "cache:"
        head = stripped.split("[", 1)[0].strip()
        if not head:
            continue
        for part in re.split(r"\s+OR\s+", head):
            token = part.strip().split()[0] if part.strip() else ""
            if token:
                names.add(token.lower())
                last = token.lower()
    return names, encodings


def _encoding_terms(encoding: str) -> dict[str, int]:
    terms: dict[str, int] = {}
    body = encoding.split("/", 1)[1].rstrip("/") if "/" in encoding else encoding
    for term in body.split(","):
        if "=" in term:
            key, value = term.split("=", 1)
            try:
                terms[key.strip()] = int(value.strip(), 0)
            except ValueError:
                continue
    return terms


@dataclass
class EventStatus:
    """What happened to one requested event on this machine."""

    group: str
    name: str
    requested: str  # string from the group definition
    raw: str | None  # string given to perf (None: not given)
    available: bool
    reason: str | None = None
    encoding: str | None = None  # resolved encoding of an alias (perf list --details)
    source: str = ""
    added: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "raw_event": self.raw,
            "available": self.available,
            "reason": self.reason,
            "encoding": self.encoding,
            "source": self.source,
            "added_to_prior_art": self.added,
        }


@dataclass
class PerfProbe:
    """Result of `probe_perf`: whether perf runs, with which prefix, and which events of each
    group."""

    available: bool
    reason: str | None
    perf: str | None  # absolute path of the perf binary
    prefix: tuple[str, ...] = ()  # () or ("sudo", "-n")
    events: dict[str, list[EventStatus]] = field(default_factory=dict)
    version: str | None = None
    warnings: list[dict[str, Any]] = field(default_factory=list)

    def group_events(self, group: str) -> list[EventStatus]:
        return [e for e in self.events.get(group, []) if e.available and e.raw]

    def raw_events(self, group: str) -> list[str]:
        return [e.raw for e in self.group_events(group) if e.raw]

    def unavailable(self, group: str | None = None) -> dict[str, str]:
        """Normalized event → reason, for the events that are not counted (all, when perf is not
        available)."""
        out: dict[str, str] = {}
        groups = [group] if group else list(self.events) or list(GROUPS)
        for name in groups:
            for spec in GROUPS.get(name, ()):
                if not self.available:
                    out[spec.name] = f"perf unavailable: {self.reason}"
            for status in self.events.get(name, []):
                if self.available and not status.available:
                    out[status.name] = status.reason or "not available"
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "reason": self.reason,
            "perf": self.perf,
            "prefix": list(self.prefix),
            "version": self.version,
            "groups": {g: self.raw_events(g) for g in self.events} if self.available else None,
            "events": {g: {e.name: e.to_dict() for e in v} for g, v in self.events.items()},
            "warnings": self.warnings,
        }


def _first_lines(text: str, limit: int = 3) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "; ".join(lines[:limit]) or "no output"


def _pmu_exists(pmu: str, pmus: Sequence[str]) -> bool:
    return any(p == pmu or re.fullmatch(re.escape(pmu) + r"_\d+", p) for p in pmus)


def _resolve(
    spec: EventSpec,
    group: str,
    names: set[str] | None,
    encodings: Mapping[str, str],
    pmus: Sequence[str] | None,
    xeon_max: bool | None,
) -> EventStatus:
    status = EventStatus(
        group, spec.name, spec.raw, None, False, source=spec.source, added=spec.added
    )
    if any(bad in spec.raw.lower() for bad in FORBIDDEN_EVENTS):
        status.reason = "AMX_OPS_RETIRED is not a Sapphire Rapids event; never requested"
        return status
    pmu_form = re.fullmatch(r"([A-Za-z0-9_]+)/(.*)/", spec.raw)
    if pmu_form and "=" in pmu_form.group(2):  # raw encoding on a named PMU
        pmu = pmu_form.group(1)
        if pmus is None:
            status.reason = f"cannot list PMUs ({SYSFS_PMUS}); {pmu} not checked"
        elif _pmu_exists(pmu, pmus):
            status.raw, status.available = spec.raw, True
        else:
            status.reason = f"PMU {pmu} not present on this machine"
        return status
    if names is None:
        status.reason = "perf list failed; event not checked"
        return status
    key = spec.raw.lower()
    if key in names:
        status.raw, status.available = spec.raw, True
        status.encoding = encodings.get(key)
        return status
    if spec.name == "amx_busy" and xeon_max and pmus is not None and _pmu_exists("cpu", pmus):
        status.raw, status.available = AMX_BUSY_FALLBACK, True
        status.encoding = AMX_BUSY_FALLBACK
        status.reason = (
            f"{spec.raw} not in perf list; raw encoding {AMX_BUSY_FALLBACK} used on this Xeon Max "
            "(AMX_BUSY_EXPECTED, not verified: V-PERF-1)"
        )
        return status
    status.reason = f"{spec.raw} is not in `perf list` on this machine"
    return status


def perf_stat_command(
    probe: PerfProbe, events: Sequence[str], interval_ms: int, tail: Sequence[str] = ()
) -> list[str]:
    """`[sudo -n] perf stat -a --per-socket -I <interval_ms> -x, -e <events> [tail]`."""
    assert probe.perf is not None
    return [
        *probe.prefix,
        probe.perf,
        "stat",
        "-a",
        "--per-socket",
        "-I",
        str(interval_ms),
        "-x,",
        "-e",
        ",".join(events),
        *tail,
    ]


def _try_open(
    runner: Runner, prefix: Sequence[str], perf: str, events: Sequence[str], timeout_s: float
) -> CommandResult:
    argv = [*prefix, perf, "stat", "-a", "-x,", "-e", ",".join(events), "--", "true"]
    return runner.run(argv, timeout_s)


def probe_perf(
    runner: Runner | None = None,
    *,
    perf_binary: str = "perf",
    sudo: bool | None = None,
    groups: Iterable[str] = ("mem", "compute"),
    xeon_max: bool | None = None,
    timeout_s: float = 30.0,
) -> PerfProbe:
    """Find perf, resolve every event of `groups`, and open each group once (`-- true`).

    `sudo`: `None` tries plain perf first, then `sudo -n` (prior art: `sudo -n perf`,
    `xengine-common.sh:211`); `True`/`False` forces one. `xeon_max` enables the `EXE.AMX_BUSY` raw
    fallback (`Topology.xeon_max`).
    """
    runner = runner or SubprocessRunner()
    groups = [g for g in groups if g in GROUPS]
    path = runner.which(perf_binary)
    if path is None:
        return PerfProbe(False, f"perf binary {perf_binary!r} not found on PATH", None)
    version = runner.run([path, "--version"], timeout_s)
    if version.returncode != 0:
        detail = version.error or _first_lines(version.stderr or version.stdout)
        return PerfProbe(False, f"{path} --version failed: {detail}", path)
    probe = PerfProbe(True, None, path, version=version.stdout.strip() or None)

    listed = runner.run([path, "list", "--details"], timeout_s)
    names: set[str] | None
    encodings: dict[str, str] = {}
    if listed.returncode == 0:
        names, encodings = parse_perf_list(listed.stdout + "\n" + listed.stderr)
    else:
        names = None
        detail = listed.error or _first_lines(listed.stderr)
        probe.warnings.append(warning("perf_list_failed", f"perf list failed: {detail}"))
    pmus = runner.list_pmus()
    for group in groups:
        probe.events[group] = [
            _resolve(spec, group, names, encodings, pmus, xeon_max) for spec in GROUPS[group]
        ]
    _check_amx_encoding(probe)
    if not any(probe.raw_events(g) for g in probe.events):
        probe.available = False
        probe.reason = "no requested event is available on this machine (see events)"
        return probe

    sudo_prefix = ("sudo", "-n")
    if sudo is None:
        prefixes: list[tuple[str, ...]] = [(), sudo_prefix]
    else:
        prefixes = [sudo_prefix] if sudo else [()]
    failures: list[str] = []
    candidates: list[tuple[int, PerfProbe]] = []
    for prefix in prefixes:
        trial = copy.deepcopy(probe)
        trial.prefix = prefix
        opened, clean = _open_groups(runner, trial, prefix, timeout_s, failures)
        if opened:
            candidates.append((sum(len(trial.group_events(g)) for g in trial.events), trial))
        if clean:
            break  # every event opened: no need to try sudo
    if candidates:  # the prefix that opens the most events; on a tie the first (no sudo)
        return max(candidates, key=lambda item: item[0])[1]
    probe.available = False
    probe.reason = "perf cannot count system-wide here: " + " | ".join(failures)
    return probe


def _check_amx_encoding(probe: PerfProbe) -> None:
    for status in probe.events.get("compute", []):
        if status.name != "amx_busy" or not status.available:
            continue
        if status.encoding is None:
            probe.warnings.append(
                warning(
                    "event_encoding_unresolved",
                    "perf list --details printed no encoding for EXE.AMX_BUSY; "
                    "recorded by alias only",
                    ["perf.events.compute.amx_busy.encoding"],
                )
            )
            continue
        terms = _encoding_terms(status.encoding)
        if any(terms.get(key) != value for key, value in AMX_BUSY_EXPECTED.items()):
            probe.warnings.append(
                warning(
                    "event_encoding_mismatch",
                    f"EXE.AMX_BUSY resolves to {status.encoding}; expected event=0xb7,umask=0x02 "
                    "(AMX_BUSY_EXPECTED, earlier cluster calibration)",
                    ["perf.events.compute.amx_busy.encoding"],
                )
            )


def _open_groups(
    runner: Runner,
    probe: PerfProbe,
    prefix: tuple[str, ...],
    timeout_s: float,
    failures: list[str],
) -> tuple[bool, bool]:
    """Open every group with `prefix`, marking `<not supported>` events and isolating the events
    perf refuses. Returns (something opened, every group opened as a whole)."""
    assert probe.perf is not None
    label = " ".join(prefix) or "no sudo"
    opened = False
    refused: list[str] = []
    for group in probe.events:
        raws = probe.raw_events(group)
        if not raws:
            continue
        result = _try_open(runner, prefix, probe.perf, raws, timeout_s)
        if result.returncode == 0:
            opened = True
            _mark_unsupported(probe, group, result.stderr + "\n" + result.stdout)
        else:
            refused.append(group)
            failures.append(f"{label}: {result.error or _first_lines(result.stderr)}")
    if not refused:
        return opened, opened
    # A group was refused: open its events one by one (one bad event fails the whole command).
    for group in refused:
        for status in probe.group_events(group):
            assert status.raw is not None
            result = _try_open(runner, prefix, probe.perf, [status.raw], timeout_s)
            if result.returncode == 0:
                opened = True
                _mark_unsupported(probe, group, result.stderr + "\n" + result.stdout)
            else:
                status.available = False
                status.reason = f"perf refused it ({label}): " + (
                    result.error or _first_lines(result.stderr)
                )
    if not opened:  # nothing opened: a permission problem, not an event problem; restore
        for group in refused:
            for status in probe.events[group]:
                if status.reason and status.reason.startswith("perf refused it"):
                    status.available, status.reason = True, None
    return opened, False


def _mark_unsupported(probe: PerfProbe, group: str, output: str) -> None:
    rows, _ = parse_perf_csv(output.splitlines())
    for status in probe.group_events(group):
        assert status.raw is not None
        keys = _event_keys(status.raw)
        for row in rows:
            if _printed_key(row.event) in keys and row.status == "not supported":
                status.available = False
                status.reason = "perf stat printed <not supported>"


# --------------------------------------------------------------------------------------------------
# The monitor
# --------------------------------------------------------------------------------------------------


@dataclass
class _Session:
    group: str
    request_index: int | None  # None: the load session
    argv: list[str]
    events: dict[str, str]  # raw → normalized
    spawn_ns: int
    handle: PerfHandle
    stop_ns: int | None = None
    exit_code: int | None = None
    lines: list[tuple[int | None, str]] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)
    intervals: list[Interval] = field(default_factory=list)
    alignment: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return "load" if self.request_index is None else str(self.request_index)

    def last_stamp_ns(self) -> int | None:
        rows, _ = parse_perf_csv(self.handle.lines())
        stamps = [row.stamp_ns for row in rows if row.stamp_ns is not None]
        return max(stamps) if stamps else None


def _gzip_write(path: Path, text: str) -> None:
    """Write gzip text; never overwrite (brief §12 rule 6)."""
    with open(path, "xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as handle:
        handle.write(text.encode("utf-8"))


#: Per-window derived values written by `PerfMonitor.stop` (not in results-format 1.0; ADR-032).
WINDOWS_FILE = "windows.json"

SERIES_COLUMNS = (
    "t_start_ns",
    "t_end_ns",
    "request_index",
    "socket",
    "event",
    "raw_event",
    "value",
    "unit",
    "running_pct",
)


def series_csv(intervals: Iterable[Interval]) -> str:
    """results-format §7.6 CSV text (header row; empty cell = null)."""
    out = io.StringIO()
    out.write(",".join(SERIES_COLUMNS) + "\n")

    def cell(value: Any) -> str:
        if value is None:
            return ""
        text = repr(value) if isinstance(value, float) else str(value)
        return f'"{text}"' if "," in text else text

    for row in intervals:
        values = (
            row.t_start_ns,
            row.t_end_ns,
            row.request_index,
            row.socket,
            row.event,
            row.raw_event,
            row.value,
            row.unit,
            row.running_pct,
        )
        out.write(",".join(cell(v) for v in values) + "\n")
    return out.getvalue()


class PerfMonitor:
    """ADR-031 monitor for perf counter groups. See the module docstring for the behaviour."""

    name = "perf"

    def __init__(
        self,
        runner: Runner | None = None,
        *,
        probe: PerfProbe | None = None,
        perf_binary: str = "perf",
        sudo: bool | None = None,
        load_group: str | None = "mem",
        calibration: Mapping[str, Any] | None = None,
        clock: Callable[[], int] = time.monotonic_ns,
        sleep: Callable[[float], None] = time.sleep,
        poll_s: float = 0.005,
    ) -> None:
        self.runner = runner or SubprocessRunner(clock)
        self.probe = probe
        self.perf_binary = perf_binary
        self.sudo = sudo
        self.load_group = load_group
        self.calibration = calibration
        self.clock = clock
        self.sleep = sleep
        self.poll_s = poll_s
        self.ctx: MonitorContext | None = None
        self.sessions: list[_Session] = []
        self.groups_by_request: dict[int, str | None] = {}
        self.warning_records: list[dict[str, Any]] = []
        self._current: _Session | None = None
        self._pid: int | None = None

    # --- lifecycle ---------------------------------------------------------------------------

    def start(self, ctx: MonitorContext) -> None:
        self.ctx = ctx
        low, high = INTERVAL_RANGE_MS
        if not low <= ctx.interval_ms <= high:
            self._warn(
                "perf_interval",
                f"interval {ctx.interval_ms} ms is outside the brief's {low}–{high} ms",
                ["perf.interval_ms"],
            )
        if self.probe is None:
            xeon_max = ctx.topology.xeon_max if ctx.topology is not None else None
            self.probe = probe_perf(
                self.runner, perf_binary=self.perf_binary, sudo=self.sudo, xeon_max=xeon_max
            )
        self.warning_records.extend(self.probe.warnings)
        if not self.probe.available:
            self._warn("perf_unavailable", str(self.probe.reason), ["perf", "phases"])
            return
        for group, statuses in self.probe.events.items():
            for status in statuses:
                if not status.available:
                    self._warn(
                        "event_unavailable",
                        f"{group}: {status.requested}: {status.reason}",
                        [f"perf.events.{group}.{status.name}"],
                    )
                elif status.reason:  # available through a fallback
                    path = f"perf.events.{group}.{status.name}"
                    self._warn("event_fallback", f"{group}: {status.reason}", [path])

    def on_process(self, pid: int) -> None:
        self._pid = pid
        if self.load_group and self._usable(self.load_group):
            self._begin(self.load_group, None, wait_for_first_row=False)

    def on_ready(self, request_index: int, group: str | None) -> None:
        self.groups_by_request[request_index] = group
        self._finish(cover_until_ns=self.clock())
        if group is None or group == "none":
            return
        if group not in GROUPS:
            self._warn("perf_group_unknown", f"request {request_index}: group {group!r} ignored")
            return
        if self._usable(group):
            self._begin(group, request_index, wait_for_first_row=True)

    def stop(self) -> MonitorResult:
        self._finish(cover_until_ns=self.clock())
        ctx = self.ctx
        if ctx is None:
            return MonitorResult(self.name, warnings=("perf monitor was never started",))
        files: list[Path] = []
        summary = self._summary()
        if self.probe is not None and self.probe.available and self.sessions:
            files.extend(self._write_files(ctx))
        windows = self._windows(ctx)
        summary["perf"]["windows_file"] = None
        if windows is not None:
            ctx.output_dir.mkdir(parents=True, exist_ok=True)
            path = ctx.output_dir / WINDOWS_FILE
            try:
                with open(path, "x", encoding="utf-8") as handle:
                    json.dump(windows, handle, indent=2, allow_nan=False)
                    handle.write("\n")
                files.append(self._relative(ctx, path))
                summary["perf"]["windows_file"] = str(self._relative(ctx, path))
            except FileExistsError:
                self._warn("file_exists", f"{path} exists; not overwritten")
        self._warn_not_counted()
        lowest = self._min_running_pct()
        summary["perf"]["min_running_pct"] = lowest
        if lowest is not None and lowest < 100:
            message = f"an event ran {lowest}% of an interval: counts are scaled estimates"
            self._warn("multiplexed", message, ["perf.min_running_pct"])
        summary["perf"]["warnings"] = list(self.warning_records)
        return MonitorResult(
            self.name,
            files=tuple(files),
            summary=summary,
            warnings=tuple(_as_text(w) for w in self.warning_records),
        )

    # --- sessions ----------------------------------------------------------------------------

    def _usable(self, group: str) -> bool:
        if self.probe is None or not self.probe.available:
            return False
        if not self.probe.raw_events(group):
            self._warn("perf_group_empty", f"no event of group {group} is available")
            return False
        return True

    def _begin(self, group: str, request_index: int | None, *, wait_for_first_row: bool) -> None:
        assert self.probe is not None and self.ctx is not None
        events = {s.raw: s.name for s in self.probe.group_events(group) if s.raw}
        argv = perf_stat_command(self.probe, list(events), self.ctx.interval_ms)
        spawn_ns = self.clock()
        try:
            handle = self.runner.spawn(argv)
        except OSError as exc:
            self._warn("perf_start_failed", f"{group} for request {request_index}: {exc}")
            return
        session = _Session(group, request_index, argv, events, spawn_ns, handle)
        self.sessions.append(session)
        self._current = session
        if not wait_for_first_row:
            return
        deadline = spawn_ns + int(max(2.0, 5 * self.ctx.interval_ms / 1000) * 1e9)
        while self.clock() < deadline:
            if session.last_stamp_ns() is not None:
                return
            if handle.poll() is not None:
                break
            self.sleep(self.poll_s)
        if handle.poll() is not None:
            session.notes.append(
                warning(
                    "perf_start_failed",
                    f"perf for request {session.label} exited before counting: "
                    + _first_lines("\n".join(t for _, t in handle.lines())),
                )
            )
        else:
            session.notes.append(
                warning(
                    "perf_start_unconfirmed",
                    f"perf for request {session.label} printed no row within the start timeout; "
                    "the request may have started before counting",
                )
            )

    def _finish(self, cover_until_ns: int) -> None:
        session, self._current = self._current, None
        if session is None or self.ctx is None:
            return
        deadline = self.clock() + int((2 * self.ctx.interval_ms / 1000 + 1.0) * 1e9)
        covered = False
        while self.clock() < deadline:
            last = session.last_stamp_ns()
            # spawn + stamp is a lower bound of the row's end on the drivers' clock
            if last is not None and session.spawn_ns + last >= cover_until_ns:
                covered = True
                break
            if session.handle.poll() is not None:
                break
            self.sleep(self.poll_s)
        if not covered:
            session.notes.append(
                warning(
                    "perf_tail_uncovered",
                    f"perf for request {session.label} printed no row ending after the stop "
                    "request; the end of that request may be missing from the series",
                )
            )
        session.handle.interrupt()
        code = session.handle.wait(5.0)
        if code is None:
            session.handle.kill()
            code = session.handle.wait(5.0)
            session.notes.append(
                warning(
                    "perf_stop_timeout",
                    f"perf for request {session.label} ignored SIGINT and was killed; with sudo "
                    "a root perf process may be left running",
                )
            )
        session.exit_code = code
        session.stop_ns = self.clock()
        session.lines = session.handle.lines()
        self._parse_session(session)

    # --- outputs -----------------------------------------------------------------------------

    @staticmethod
    def _parse_session(session: _Session) -> None:
        """Rows → intervals on the drivers' clock, once, when the session has stopped."""
        rows, other = parse_perf_csv(session.lines)
        session.alignment = align(rows, session.spawn_ns)
        session.intervals, unknown = rows_to_intervals(
            rows, session.events, session.alignment["t0_ns"], request_index=session.request_index
        )
        if unknown:
            session.notes.append(
                warning("perf_unknown_event", f"perf printed unrequested events: {unknown}")
            )
        if not rows:
            detail = _first_lines("\n".join(other))
            message = f"perf for request {session.label} printed no counter row: {detail}"
            session.notes.append(warning("perf_no_data", message))
        if session.alignment["note"]:
            session.notes.append(warning("perf_alignment", session.alignment["note"]))

    def _all_intervals(self) -> list[Interval]:
        return [row for session in self.sessions for row in session.intervals]

    def _write_files(self, ctx: MonitorContext) -> list[Path]:
        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        files: list[Path] = []
        by_group: dict[str, list[Interval]] = {}
        for session in self.sessions:
            by_group.setdefault(session.group, []).extend(session.intervals)
            raw = ctx.output_dir / f"{session.group}-{session.label}.raw.txt.gz"
            try:
                _gzip_write(raw, "".join(f"{text}\n" for _, text in session.lines))
                files.append(self._relative(ctx, raw))
            except FileExistsError:
                self._warn("file_exists", f"{raw} exists; not overwritten")
        for group, intervals in by_group.items():
            path = ctx.output_dir / f"{group}.csv.gz"
            intervals.sort(key=_row_order)
            try:
                _gzip_write(path, series_csv(intervals))
                files.append(self._relative(ctx, path))
            except FileExistsError:
                self._warn("file_exists", f"{path} exists; not overwritten")
        return files

    def _windows(self, ctx: MonitorContext) -> dict[str, Any] | None:
        if not (ctx.run_dir / "markers.jsonl").exists():
            message = "no markers.jsonl: perf series were not sliced"
            self._warn("markers_unavailable", message, ["perf.windows"])
            return None
        phases: PhaseWindows = load_phase_windows(ctx.run_dir)
        intervals = self._all_intervals() if self.probe and self.probe.available else []
        unavailable = self.probe.unavailable() if self.probe else {}
        sockets = list(ctx.topology.sockets) if ctx.topology is not None else None
        if sockets == []:
            sockets = None
        calibration = self.calibration or default_calibration()
        records = []
        for window in phases.windows:
            if window.request_index is None:
                loaded = any(s.request_index is None for s in self.sessions)
                group = self.load_group if loaded else None
            else:
                group = self.groups_by_request.get(window.request_index)
            records.append(
                derive_window(
                    window,
                    intervals,
                    sockets=sockets,
                    calibration=calibration,
                    unavailable=unavailable,
                    group=group,
                    others=phases.windows,
                )
            )
        return {
            "schema_version": "1.0",
            "clock": "CLOCK_MONOTONIC",
            "calibration": calibration,
            "windows": records,
            "warnings": phases.warnings,
        }

    def _summary(self) -> dict[str, Any]:
        assert self.ctx is not None
        probe = self.probe
        available = bool(probe and probe.available)
        sessions = []
        skews = []
        for session in self.sessions:
            alignment = session.alignment
            skews.append(alignment["skew_ns"])
            sessions.append(
                {
                    "request_index": session.request_index,
                    "group": session.group,
                    "command": session.argv,
                    "spawn_ns": session.spawn_ns,
                    "t0_ns": alignment["t0_ns"],
                    "alignment": alignment["method"],
                    "skew_ns": alignment["skew_ns"],
                    "stop_ns": session.stop_ns,
                    "exit_code": session.exit_code,
                    "raw_file": f"{session.group}-{session.label}.raw.txt.gz",
                }
            )
            for note in session.notes:
                if note not in self.warning_records:
                    self.warning_records.append(note)
        methods = sorted({s["alignment"] for s in sessions})
        return {
            "perf": {
                "available": available,
                "reason": None if available else (probe.reason if probe else "not probed"),
                "groups": (
                    {g: probe.raw_events(g) for g in probe.events} if available and probe else None
                ),
                "interval_ms": self.ctx.interval_ms,
                "alignment": (
                    {"method": "+".join(methods), "skew_ns": max(skews)} if sessions else None
                ),
                "min_running_pct": None,
                "command_prefix": list(probe.prefix) if available and probe else None,
                "events": (
                    {g: {e.name: e.to_dict() for e in v} for g, v in probe.events.items()}
                    if probe
                    else None
                ),
                "sessions": sessions,
            }
        }

    def _min_running_pct(self) -> float | None:
        """Lowest `running_pct` over the counted rows. A `<not counted>` row (perf prints 0) is a
        missing value, not multiplexing (review F12): `_warn_not_counted` names it."""
        values = [
            r.running_pct
            for r in self._all_intervals()
            if r.running_pct is not None and r.value is not None
        ]
        return min(values) if values else None

    def _warn_not_counted(self) -> None:
        """One `event_not_counted` warning per (group, event) with rows perf printed without a
        count, naming the requests; the values stay empty in the series."""
        seen: dict[tuple[str, str], list[str]] = {}
        for session in self.sessions:
            for row in session.intervals:
                if row.value is None:
                    labels = seen.setdefault((session.group, row.event), [])
                    if session.label not in labels:
                        labels.append(session.label)
        for (group, event), labels in seen.items():
            where = ", ".join(labels)
            message = (
                f"{group}: perf printed {event} as <not counted> in request(s) {where}; those "
                "intervals are null in the series and left out of min_running_pct"
            )
            self._warn(
                "event_not_counted",
                message,
                [f"perf.events.{group}.{event}", "perf.min_running_pct"],
            )

    def _warn(self, code: str, message: str, fields: Sequence[str] = ()) -> None:
        record = warning(code, message, fields)
        if record not in self.warning_records:
            self.warning_records.append(record)
        logger.warning("perf: %s: %s", code, message)

    @staticmethod
    def _relative(ctx: MonitorContext, path: Path) -> Path:
        try:
            return path.relative_to(ctx.run_dir)
        except ValueError:
            return path


def _row_order(row: Interval) -> tuple[int, int, str]:
    return (row.t_start_ns, -1 if row.socket is None else row.socket, row.event)


def _as_text(record: Mapping[str, Any]) -> str:
    fields = record.get("fields") or []
    suffix = f" [{', '.join(fields)}]" if fields else ""
    return f"{record['code']}: {record['message']}{suffix}"


# --------------------------------------------------------------------------------------------------
# Idle baseline (brief §4.5: ≥ 10 s, same node, no engine)
# --------------------------------------------------------------------------------------------------


@dataclass
class IdleBaseline:
    files: list[Path]
    summary: dict[str, Any]
    warnings: list[dict[str, Any]]


def record_idle_baseline(
    output_dir: str | Path,
    *,
    runner: Runner | None = None,
    probe: PerfProbe | None = None,
    sockets: Sequence[int] | None = None,
    duration_s: float = IDLE_MIN_SECONDS,
    interval_ms: int = IDLE_INTERVAL_MS,
    groups: Sequence[str] = ("mem", "compute"),
    calibration: Mapping[str, Any] | None = None,
    clock: Callable[[], int] = time.monotonic_ns,
) -> IdleBaseline:
    """Record each group for `duration_s` with no engine running, one group after the other
    (`[sudo -n] perf stat -a --per-socket -I <interval_ms> -x, -e <group> -- sleep <duration_s>`,
    prior art `xengine-common.sh:228` for MEM). Writes `perf-<group>.csv.gz` and
    `perf-<group>.raw.txt.gz` into `output_dir` (results-format §6.3) and returns the whole-window
    values of each group in the same structure as a run's windows (phase `idle`)."""
    if duration_s < IDLE_MIN_SECONDS:
        raise ValueError(f"the idle baseline needs at least {IDLE_MIN_SECONDS} s (brief §4.5)")
    runner = runner or SubprocessRunner(clock)
    probe = probe or probe_perf(runner)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    notes: list[dict[str, Any]] = list(probe.warnings)
    files: list[Path] = []
    results: dict[str, Any] = {}
    calibration = calibration or default_calibration()
    if not probe.available:
        notes.append(warning("perf_unavailable", str(probe.reason), ["idle.perf"]))
        empty = {"available": False, "reason": probe.reason, "groups": None, "windows": None}
        return IdleBaseline(files, {"perf": empty}, notes)
    for group in groups:
        events = {s.raw: s.name for s in probe.group_events(group) if s.raw}
        if not events:
            notes.append(warning("perf_group_empty", f"no event of group {group} is available"))
            results[group] = None
            continue
        seconds = f"{duration_s:g}"
        argv = perf_stat_command(probe, list(events), interval_ms, ("--", "sleep", seconds))
        spawn_ns = clock()
        handle = runner.spawn(argv)
        code = handle.wait(duration_s + 30.0)
        if code is None:
            handle.interrupt()
            code = handle.wait(5.0)
            notes.append(warning("perf_stop_timeout", f"idle {group}: perf did not exit in time"))
        lines = handle.lines()
        rows, other = parse_perf_csv(lines)
        alignment = align(rows, spawn_ns)
        intervals, _ = rows_to_intervals(rows, events, alignment["t0_ns"])
        try:
            _gzip_write(out / f"perf-{group}.raw.txt.gz", "".join(f"{t}\n" for _, t in lines))
            _gzip_write(out / f"perf-{group}.csv.gz", series_csv(intervals))
            files += [out / f"perf-{group}.raw.txt.gz", out / f"perf-{group}.csv.gz"]
        except FileExistsError as exc:
            notes.append(warning("file_exists", f"{exc.filename} exists; not overwritten"))
        if not intervals:
            detail = _first_lines("\n".join(other))
            notes.append(warning("perf_no_data", f"idle {group}: {detail}"))
            results[group] = None
            continue
        start = min(r.t_start_ns for r in intervals)
        window = Window("idle", None, start, max(r.t_end_ns for r in intervals))
        results[group] = {
            "command": argv,
            "exit_code": code,
            "alignment": {"method": alignment["method"], "skew_ns": alignment["skew_ns"]},
            "window": derive_window(
                window,
                intervals,
                sockets=sockets,
                calibration=calibration,
                unavailable=probe.unavailable(group),
                group=group,
            ),
        }
    summary = {
        "perf": {
            "available": True,
            "reason": None,
            "groups": {g: probe.raw_events(g) for g in groups},
            "interval_ms": interval_ms,
            "duration_s": duration_s,
            "windows": results,
        }
    }
    return IdleBaseline(files, summary, notes)


# --------------------------------------------------------------------------------------------------
# Command line (day-one checks, runbook R-02)
# --------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.monitor.perf")
    sub = parser.add_subparsers(dest="command", required=True)
    probe_cmd = sub.add_parser("probe", help="resolve and open the MEM and COMPUTE groups (JSON)")
    idle_cmd = sub.add_parser("idle", help="record the idle baseline (no engine may be running)")
    idle_cmd.add_argument("--out", required=True, type=Path)
    idle_cmd.add_argument("--seconds", type=float, default=IDLE_MIN_SECONDS)
    idle_cmd.add_argument("--interval-ms", type=int, default=IDLE_INTERVAL_MS)
    for cmd in (probe_cmd, idle_cmd):
        cmd.add_argument("--perf", default="perf")
        cmd.add_argument("--sudo", choices=("auto", "yes", "no"), default="auto")
    args = parser.parse_args(argv)
    sudo = {"auto": None, "yes": True, "no": False}[args.sudo]
    from ..topology import discover

    topology = discover()
    probe = probe_perf(perf_binary=args.perf, sudo=sudo, xeon_max=topology.xeon_max)
    if args.command == "probe":
        json.dump(probe.to_dict(), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0 if probe.available else 1
    result = record_idle_baseline(
        args.out,
        probe=probe,
        sockets=list(topology.sockets) or None,
        duration_s=args.seconds,
        interval_ms=args.interval_ms,
    )
    json.dump({"summary": result.summary, "warnings": result.warnings}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if probe.available else 1


if __name__ == "__main__":
    raise SystemExit(main())
