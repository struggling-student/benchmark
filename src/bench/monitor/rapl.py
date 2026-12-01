"""RAPL package and DRAM energy from the Linux powercap tree (WP-4.2, ADR-031, ADR-033).

What is read: `/sys/class/powercap/intel-rapl:<N>` (package domain, `name` = `package-<id>`) and its
sub-domain `intel-rapl:<N>:<M>` whose `name` is `dram`. Domain names are read from the `name`
files, never assumed by index. `<id>` of `package-<id>` is the kernel's physical package id, the
same number as `LogicalCpu.socket` in `bench.topology`. The `intel-rapl-mmio:*` duplicates, `psys`,
`core` and `uncore` domains are ignored.

What RAPL cannot see: on Xeon Max the `dram` domain covers the DDR channels only. HBM energy is
inside the package domain and cannot be separated; it is never estimated (brief §4.5,
docs/hardware.md §7).

Rules (brief §4.5): an unreadable `energy_uj` (usually permissions: since Linux 5.10 the files are
root-only), a missing DRAM domain or a counter that went backwards without a known
`max_energy_range_uj` gives `None` plus a warning naming the file, never a zero or an estimate.

Series: `power.csv.gz` has one row per sampling interval, socket and domain
(`t_start_ns, t_end_ns, socket, domain, energy_j`), CLOCK_MONOTONIC nanoseconds. A counter that
wrapped once between two samples is unwrapped with `max_energy_range_uj`; two wraps in one
interval cannot be detected (the range is ~262 kJ on server parts, about 10 minutes at 400 W, so
this needs a sampling interval of minutes).

Attribution: an interval that also overlaps another phase window splits its joules by time, not by
where they were spent; `PowerSeries.window_attribution` gives that shared part and the longest
interval, so `bench.metrics` can report it (review F6).

Windows: `PowerSeries.window` prorates the intervals that a window only partly covers, assuming
constant power inside an interval. A window that starts before the first or ends after the last
sample, or touches an interval with a `None` value, gives `None` (never a partial sum).

Cost assumption (not verified on the cluster): one sample reads 2 files per domain (a few KiB of
sysfs, microseconds each) per `interval_ms`, on one Python thread that sleeps in between; the
measured local cost of the sampling loop itself is in docs/refactor/VALIDATION.md (V-RAPL-1).
"""

from __future__ import annotations

import csv
import gzip
import io
import logging
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import MonitorContext, MonitorResult

__all__ = [
    "IdleBaseline",
    "PowerInterval",
    "PowerSeries",
    "RaplDomain",
    "RaplMonitor",
    "RaplSampler",
    "WindowPower",
    "discover_domains",
    "measure_idle_baseline",
    "window_powers",
]

log = logging.getLogger(__name__)

DEFAULT_ROOT = Path("/sys/class/powercap")
CSV_COLUMNS = ("t_start_ns", "t_end_ns", "socket", "domain", "energy_j")
MIN_IDLE_SECONDS = 10.0  # brief §4.5
_PACKAGE_NAME = re.compile(r"^package-(\d+)$")
_TOP_DIR = re.compile(r"^intel-rapl:(\d+)$")
_SUB_DIR = re.compile(r"^intel-rapl:(\d+):(\d+)$")
NOTE_HBM = (
    "RAPL dram covers DDR only; HBM energy is inside the package domain and is not separable "
    "(brief §3.3, docs/hardware.md §7)"
)


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None


@dataclass(frozen=True, slots=True)
class RaplDomain:
    socket: int
    domain: str  # "package" or "dram"
    path: Path  # directory of the powercap zone
    max_energy_range_uj: int | None

    @property
    def energy_file(self) -> Path:
        return self.path / "energy_uj"


def discover_domains(root: Path = DEFAULT_ROOT) -> tuple[list[RaplDomain], list[str]]:
    """Find package and DRAM domains under `root`. Returns (domains, warnings).

    A socket with a package domain but no DRAM sub-domain still gets a `dram` entry later, in
    the series (as `None`); here the absence is a warning. Nothing found at all is one
    `rapl_unavailable` warning.
    """
    warnings: list[str] = []
    if not root.is_dir():
        return [], [f"rapl_unavailable: {root} does not exist (no powercap tree on this machine)"]
    top: dict[int, Path] = {}
    subs: dict[int, list[Path]] = {}
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if m := _TOP_DIR.match(entry.name):
            top[int(m.group(1))] = entry
        elif m := _SUB_DIR.match(entry.name):
            subs.setdefault(int(m.group(1)), []).append(entry)
    domains: list[RaplDomain] = []
    seen_sockets: set[int] = set()
    for index in sorted(top):
        directory = top[index]
        name = _read_text(directory / "name")
        if name is None:
            warnings.append(f"rapl_unavailable: cannot read {directory / 'name'}; zone skipped")
            continue
        match = _PACKAGE_NAME.match(name)
        if match is None:
            if not name.startswith("psys"):
                warnings.append(
                    f"rapl_domain_missing: {directory / 'name'} is {name!r}, not package-<id>; "
                    "zone ignored"
                )
            continue
        socket = int(match.group(1))
        if socket in seen_sockets:
            warnings.append(f"rapl_unavailable: second package zone for socket {socket} ignored")
            continue
        seen_sockets.add(socket)
        domains.append(RaplDomain(socket, "package", directory, _max_range(directory, warnings)))
        dram = None
        for sub in subs.get(index, []):
            if _read_text(sub / "name") == "dram":
                dram = sub
                break
        if dram is None:
            warnings.append(
                f"rapl_domain_missing: no dram sub-domain under {directory}; "
                f"socket {socket} dram energy is null"
            )
        else:
            domains.append(RaplDomain(socket, "dram", dram, _max_range(dram, warnings)))
    if not domains:
        warnings.append(f"rapl_unavailable: no package domain found under {root}")
    return domains, warnings


def _max_range(directory: Path, warnings: list[str]) -> int | None:
    path = directory / "max_energy_range_uj"
    text = _read_text(path)
    try:
        value = int(text) if text is not None else None
    except ValueError:
        value = None
    if value is None or value <= 0:
        warnings.append(
            f"rapl_unavailable: cannot read {path}; a counter wrap in {directory.name} "
            "gives null for that interval"
        )
        return None
    return value


@dataclass(frozen=True, slots=True)
class PowerInterval:
    t_start_ns: int
    t_end_ns: int
    socket: int
    domain: str
    energy_j: float | None


@dataclass(frozen=True, slots=True)
class WindowPower:
    """Energy and average power of one socket and domain over a window.

    `None` fields carry their reason in `reason` (raw) or `net_reason` (idle-subtracted).
    """

    socket: int
    domain: str
    duration_s: float
    energy_j: float | None
    avg_w: float | None
    energy_net_j: float | None = None
    avg_net_w: float | None = None
    reason: str | None = None
    net_reason: str | None = None


class PowerSeries:
    """Energy per sampling interval, socket and domain, with window queries and CSV I/O."""

    def __init__(self, intervals: Iterable[PowerInterval] = ()) -> None:
        self.intervals: list[PowerInterval] = list(intervals)

    def __len__(self) -> int:
        return len(self.intervals)

    def sockets(self) -> list[int]:
        return sorted({i.socket for i in self.intervals})

    def domains(self) -> list[str]:
        return sorted({i.domain for i in self.intervals})

    def _keyed(self, socket: int, domain: str) -> list[PowerInterval]:
        rows = [i for i in self.intervals if i.socket == socket and i.domain == domain]
        rows.sort(key=lambda i: i.t_start_ns)
        return rows

    # -- windows -----------------------------------------------------------------------------

    def window_energy(
        self, socket: int, domain: str, t_start_ns: int, t_end_ns: int
    ) -> tuple[float | None, str | None]:
        """Joules in [t_start, t_end) with partial intervals prorated; (None, reason) if unknown."""
        if t_end_ns <= t_start_ns:
            return None, "window has no positive duration"
        rows = self._keyed(socket, domain)
        if not rows:
            return None, f"no {domain} samples for socket {socket}"
        if t_start_ns < rows[0].t_start_ns or t_end_ns > rows[-1].t_end_ns:
            return None, "window is not covered by the power samples"
        total = 0.0
        covered = 0
        for row in rows:
            lo = max(row.t_start_ns, t_start_ns)
            hi = min(row.t_end_ns, t_end_ns)
            if hi <= lo:
                continue
            if row.energy_j is None:
                return None, f"{domain} energy is null in an interval inside the window"
            span = row.t_end_ns - row.t_start_ns
            if span <= 0:
                return None, "zero-length power interval inside the window"
            total += row.energy_j * (hi - lo) / span
            covered += hi - lo
        if covered != t_end_ns - t_start_ns:
            return None, "gap between power samples inside the window"
        return total, None

    def window_attribution(
        self,
        socket: int,
        domain: str,
        t_start_ns: int,
        t_end_ns: int,
        others: Sequence[tuple[int, int]] = (),
    ) -> tuple[float | None, int | None]:
        """Attribution limit of one window (review F6): `(shared_j, longest_ns)`, the joules of
        `window_energy` that come from intervals also overlapping one of `others` (other phase
        windows, `(start_ns, end_ns)`) and the longest interval overlapping the window. Both are
        `None` when `window_energy` is."""
        energy, _ = self.window_energy(socket, domain, t_start_ns, t_end_ns)
        if energy is None:
            return None, None
        shared = 0.0
        longest = 0
        for row in self._keyed(socket, domain):
            lo, hi = max(row.t_start_ns, t_start_ns), min(row.t_end_ns, t_end_ns)
            if hi <= lo or row.energy_j is None:
                continue
            span = row.t_end_ns - row.t_start_ns
            longest = max(longest, span)
            if any(min(b, row.t_end_ns) - max(a, row.t_start_ns) > 0 for a, b in others):
                shared += row.energy_j * (hi - lo) / span
        return shared, longest

    def idle_power_w(self, socket: int, domain: str) -> tuple[float | None, str | None]:
        """Mean power over the whole series (the idle baseline use): total joules / total time."""
        rows = self._keyed(socket, domain)
        if not rows:
            return None, f"no {domain} samples for socket {socket}"
        if any(r.energy_j is None for r in rows):
            return None, f"{domain} energy is null in the baseline"
        duration = sum(r.t_end_ns - r.t_start_ns for r in rows) / 1e9
        if duration <= 0:
            return None, "baseline has no duration"
        return sum(r.energy_j for r in rows if r.energy_j is not None) / duration, None

    def window_power(
        self,
        socket: int,
        domain: str,
        t_start_ns: int,
        t_end_ns: int,
        *,
        idle: PowerSeries | None = None,
    ) -> WindowPower:
        """Joules and average watts of one socket/domain window; idle-subtracted when `idle` is
        given and complete (otherwise `energy_net_j` is None with a `net_reason`; nothing is
        ever subtracted from a missing baseline). A negative net value is reported as is."""
        duration_s = max(t_end_ns - t_start_ns, 0) / 1e9
        energy, reason = self.window_energy(socket, domain, t_start_ns, t_end_ns)
        avg = energy / duration_s if energy is not None and duration_s > 0 else None
        net = avg_net = None
        net_reason = None
        if idle is not None:
            idle_w, idle_reason = idle.idle_power_w(socket, domain)
            if energy is None:
                net_reason = reason
            elif idle_w is None:
                net_reason = f"idle baseline missing: {idle_reason}"
            else:
                net = energy - idle_w * duration_s
                avg_net = net / duration_s
        return WindowPower(
            socket, domain, duration_s, energy, avg, net, avg_net, reason, net_reason
        )

    # -- CSV ---------------------------------------------------------------------------------

    def to_csv_gz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for row in self.intervals:
            writer.writerow(
                (
                    row.t_start_ns,
                    row.t_end_ns,
                    row.socket,
                    row.domain,
                    "" if row.energy_j is None else repr(row.energy_j),
                )
            )
        with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
            stream.write(buffer.getvalue())

    @classmethod
    def from_csv_gz(cls, path: Path) -> PowerSeries:
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = [
                PowerInterval(
                    int(r["t_start_ns"]),
                    int(r["t_end_ns"]),
                    int(r["socket"]),
                    r["domain"],
                    float(r["energy_j"]) if r["energy_j"] != "" else None,
                )
                for r in reader
            ]
        return cls(rows)


def window_powers(
    series: PowerSeries,
    windows: dict[str, tuple[int, int]],
    *,
    idle: PowerSeries | None = None,
) -> dict[str, list[WindowPower]]:
    """For each named window (`{"prefill": (t_start_ns, t_end_ns)}`), one `WindowPower` per socket
    and domain present in `series`, in (socket, domain) order. `idle=None` means no idle
    subtraction was asked for (`net` fields stay None without a reason)."""
    out: dict[str, list[WindowPower]] = {}
    for name, (t0, t1) in windows.items():
        out[name] = [
            series.window_power(socket, domain, t0, t1, idle=idle)
            for socket in series.sockets()
            for domain in ("package", "dram")
            if any(i.socket == socket and i.domain == domain for i in series.intervals)
        ]
    return out


# -- sampling --------------------------------------------------------------------------------


class RaplSampler:
    """Reads the counters of all discovered domains; `sample_once` is the unit tests call."""

    def __init__(
        self,
        root: Path = DEFAULT_ROOT,
        *,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self.root = Path(root)
        self._clock_ns = clock_ns
        self.domains, self.warnings = discover_domains(self.root)
        self._warned: set[Path] = set()
        self._previous: tuple[int, dict[tuple[int, str], int | None]] | None = None
        self.intervals: list[PowerInterval] = []
        # Every socket with a package zone gets a dram entry, null when the zone is missing.
        have = {(d.socket, d.domain) for d in self.domains}
        self._missing_dram = sorted(
            d.socket
            for d in self.domains
            if d.domain == "package" and (d.socket, "dram") not in have
        )

    @property
    def available(self) -> bool:
        return bool(self.domains)

    def _warn_once(self, path: Path, message: str) -> None:
        if path not in self._warned:
            self._warned.add(path)
            self.warnings.append(message)
            log.warning("%s", message)

    def _read(self, domain: RaplDomain) -> int | None:
        path = domain.energy_file
        text = _read_text(path)
        if text is None:
            self._warn_once(
                path,
                f"rapl_unavailable: cannot read {path} (permissions? the file is root-only on "
                f"Linux >= 5.10); socket {domain.socket} {domain.domain} energy is null",
            )
            return None
        try:
            return int(text)
        except ValueError:
            self._warn_once(
                path, f"rapl_unavailable: {path} holds {text!r}, not an integer; energy is null"
            )
            return None

    def sample_once(self) -> int | None:
        """Read all counters now and append the interval since the previous sample. Returns the
        time stamp of this sample (CLOCK_MONOTONIC ns), or None when nothing can be sampled."""
        if not self.domains:
            return None
        values: dict[tuple[int, str], int | None] = {}
        for domain in self.domains:
            values[(domain.socket, domain.domain)] = self._read(domain)
        stamp = self._clock_ns()
        if self._previous is not None:
            t0, before = self._previous
            if stamp > t0:
                for domain in self.domains:
                    key = (domain.socket, domain.domain)
                    self.intervals.append(
                        PowerInterval(
                            t0,
                            stamp,
                            domain.socket,
                            domain.domain,
                            self._delta_j(domain, before.get(key), values[key]),
                        )
                    )
                for socket in self._missing_dram:
                    self.intervals.append(PowerInterval(t0, stamp, socket, "dram", None))
        self._previous = (stamp, values)
        return stamp

    def _delta_j(self, domain: RaplDomain, before: int | None, after: int | None) -> float | None:
        if before is None or after is None:
            return None
        if after >= before:
            return (after - before) / 1e6
        if domain.max_energy_range_uj is None or before > domain.max_energy_range_uj:
            self._warn_once(
                domain.energy_file,
                f"rapl_unavailable: {domain.energy_file} went backwards and "
                "max_energy_range_uj is unknown; those intervals are null",
            )
            return None
        return (after + domain.max_energy_range_uj - before) / 1e6

    def series(self) -> PowerSeries:
        return PowerSeries(self.intervals)


class _Loop:
    """Samples every `interval_s` on a daemon thread; deadlines do not drift."""

    def __init__(self, sampler: RaplSampler, interval_s: float) -> None:
        self.sampler = sampler
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="rapl-sampler", daemon=True)

    def start(self) -> None:
        self.sampler.sample_once()  # first reading before the thread: stamps the series start
        self._thread.start()

    def _run(self) -> None:
        deadline = time.monotonic() + self.interval_s
        while not self._stop.wait(max(deadline - time.monotonic(), 0.0)):
            try:
                self.sampler.sample_once()
            except Exception:  # a monitor must never kill the run
                log.exception("rapl sample failed")
            deadline += self.interval_s
            now = time.monotonic()
            if deadline < now:  # fell behind: skip, do not burst
                deadline = now + self.interval_s

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=max(5.0, self.interval_s * 2))
        self.sampler.sample_once()  # closing sample covers the tail


def _summary(sampler: RaplSampler, series: PowerSeries) -> dict[str, Any]:
    """The `power` object of `summary.json` (results-format §7.5). `idle_baseline` is filled by the
    store, which knows the campaign's idle directory."""
    valid = any(i.energy_j is not None for i in series.intervals)
    return {
        "available": valid,
        "source": "powercap",
        "domains": sorted({d.domain for d in sampler.domains}),
        "sockets": sorted({d.socket for d in sampler.domains}),
        "idle_baseline": None,
        "notes": [NOTE_HBM],
    }


def _explained(warnings: Sequence[str], power: Mapping[str, Any]) -> tuple[str, ...]:
    """Warnings in the text form `code: message [fields]` (ADR-032). When `summary.power` has no
    value (`available` false) every warning explains it and names `power`, and `power.domains` too
    when no domain was found; a run with power keeps the plain text (nothing there is null)."""
    if power.get("available"):
        return tuple(warnings)
    fields = ["power", *(() if power.get("domains") else ("power.domains",))]
    return tuple(f"{text} [{', '.join(fields)}]" for text in warnings)


class RaplMonitor:
    """Monitor (ADR-031): per-socket package and DRAM energy into `power.csv.gz`."""

    name = "rapl"

    def __init__(
        self,
        root: Path = DEFAULT_ROOT,
        *,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        interval_ms: int | None = None,
    ) -> None:
        self._root = Path(root)
        self._clock_ns = clock_ns
        self._interval_override = interval_ms
        self._sampler: RaplSampler | None = None
        self._loop: _Loop | None = None
        self._ctx: MonitorContext | None = None

    def start(self, ctx: MonitorContext) -> None:
        self._ctx = ctx
        sampler = self._sampler = RaplSampler(self._root, clock_ns=self._clock_ns)
        interval_ms = self._interval_override or ctx.interval_ms
        if sampler.available:
            self._loop = _Loop(sampler, max(interval_ms, 1) / 1000)
            self._loop.start()

    def on_process(self, pid: int) -> None:
        del pid

    def on_ready(self, request_index: int, group: str | None) -> None:
        del request_index, group

    def stop(self) -> MonitorResult:
        sampler = self._sampler
        if sampler is None or self._ctx is None:
            return MonitorResult(
                self.name, warnings=("rapl_unavailable: monitor was not started [power]",)
            )
        if self._loop is not None:
            self._loop.stop()
        series = sampler.series()
        summary = {"power": _summary(sampler, series)}
        files: tuple[Path, ...] = ()
        if len(series):
            target = self._ctx.output_dir / "power.csv.gz"
            series.to_csv_gz(target)
            files = (
                (target.relative_to(self._ctx.run_dir),)
                if _inside(target, self._ctx.run_dir)
                else (target,)
            )
        return MonitorResult(
            self.name, files, summary, _explained(sampler.warnings, summary["power"])
        )


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


# -- idle baseline ---------------------------------------------------------------------------


@dataclass(slots=True)
class IdleBaseline:
    series: PowerSeries
    duration_s: float
    warnings: tuple[str, ...]
    idle_w: dict[str, dict[str, float | None]] = field(default_factory=dict)  # socket -> domain

    def summary(self) -> dict[str, Any]:
        """JSON-able: idle watts per socket and domain (None when unknown) and the HBM note."""
        return {
            "source": "powercap",
            "duration_s": self.duration_s,
            "idle_w": self.idle_w,
            "notes": [NOTE_HBM],
        }


def measure_idle_baseline(
    out_dir: Path,
    *,
    duration_s: float = MIN_IDLE_SECONDS,
    interval_ms: int = 1000,
    root: Path = DEFAULT_ROOT,
    clock_ns: Callable[[], int] = time.monotonic_ns,
    sleep: Callable[[float], None] = time.sleep,
) -> IdleBaseline:
    """Sample RAPL for `duration_s` (>= 10 s, brief §4.5) with no engine running; writes
    `<out_dir>/power.csv.gz` (same structure as a run's) when anything was read. The caller
    makes sure nothing else runs on the node; this function cannot check that."""
    if duration_s < MIN_IDLE_SECONDS:
        raise ValueError(f"idle baseline needs at least {MIN_IDLE_SECONDS:g} s, got {duration_s:g}")
    sampler = RaplSampler(root, clock_ns=clock_ns)
    if sampler.available:
        step = max(interval_ms, 1) / 1000
        sampler.sample_once()
        elapsed = 0.0
        while elapsed < duration_s:
            chunk = min(step, duration_s - elapsed)
            sleep(chunk)
            elapsed += chunk
            sampler.sample_once()
    series = sampler.series()
    if len(series):
        series.to_csv_gz(Path(out_dir) / "power.csv.gz")
    idle: dict[str, dict[str, float | None]] = {}
    warnings = list(sampler.warnings)
    for socket in series.sockets():
        idle[str(socket)] = {}
        for domain in ("package", "dram"):
            if any(i.socket == socket and i.domain == domain for i in series.intervals):
                watts, reason = series.idle_power_w(socket, domain)
                idle[str(socket)][domain] = watts
                if reason is not None:
                    warnings.append(f"rapl_unavailable: idle {domain} socket {socket}: {reason}")
    span = (
        (series.intervals[-1].t_end_ns - series.intervals[0].t_start_ns) / 1e9
        if len(series)
        else 0.0
    )
    return IdleBaseline(series, span, tuple(warnings), idle)
