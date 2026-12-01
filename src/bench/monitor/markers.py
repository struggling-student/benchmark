"""Phase windows from the drivers' markers, and slicing of perf interval series by them (WP-4.1).

Design: ADR-032. Normative: brief §4.3 (markers), §4.5 (per-phase hardware),
`docs/results-format.md` §7.3 (markers), §7.4 (clock), §7.6 (series), §8.3 (per-phase fields).

**Windows.** All on the drivers' clock (CLOCK_MONOTONIC ns, ADR-003):

- `load`     `[load_start, load_end]` (process, once)
- `prefill`  `[prefill_start, first_token]` of request k (= `t_submit → t_first_token`)
- `decode`   `[first_token, decode_end]` of request k (= `t_first_token → t_done`)
- `idle`     `[end of the previous request (or prewarm_end), request_start]` of request k: the
  control-pipe wait before request k, when the engine is idle and the harness switches perf groups.
  This is *not* the brief's idle baseline (≥ 10 s with no engine, `perf.record_idle_baseline`).

**Slicing.** perf prints, per interval, the count between the previous time stamp and this one. A
window `[a, b]` gets, from every interval `[s, e]` that overlaps it, `value × overlap / (e − s)`:
partial intervals at both window edges are prorated, assuming a uniform rate inside one interval
(the prior-art rule, `TL@6647545:tools/xengine_summary.py:11-17,111-125`). Nothing is extrapolated
and nothing is estimated (brief §4.5): a window that perf did not cover completely (or covered
partly with `<not counted>` rows) gives `None` for that event, with its `cover` fraction in the
warning (`perf_partial_cover`, `event_not_counted`); a partial sum is never returned (review F13).

**Attribution limit** (review F6). Prorating assumes a uniform rate inside one sampling interval.
An interval that also overlaps another phase window (prefill/decode at `first_token`, idle/prefill,
decode/idle) splits its count by time, not by where the work happened. Each window therefore
reports, per event, `shared_fraction`: the part of its value that comes from such shared
intervals (0: every count comes from intervals in no other window; a value of 0 has fraction 0),
with a `window_shared_interval` warning when it is above 0, and a `window_below_resolution`
warning when the window is shorter than the longest sampling interval overlapping it. No threshold
is applied: the values are kept and the fractions say how much of each is attributed by time only.

**Derived values** (`derive_window`): every derivation is listed in `DERIVATIONS`; a value that
cannot be derived is `None` plus a warning that names the field and the reason (brief §4.5), never
`0`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..trace import (
    CLOCK_FILE,
    MARKER_NAMES,
    MARKERS_FILE,
    PROCESS_MARKERS,
    ClockRecord,
    TraceError,
)

__all__ = [
    "DDR_CAS_BYTES",
    "DERIVATIONS",
    "HBM_CAS_BYTES",
    "PHASES",
    "UPI_FLIT_BYTES",
    "Interval",
    "PhaseWindows",
    "Slice",
    "Window",
    "default_calibration",
    "derive_window",
    "load_phase_windows",
    "other_spans",
    "phase_windows",
    "read_clock",
    "read_markers",
    "slice_intervals",
    "slice_series",
    "warning",
]

PHASES = ("load", "idle", "prefill", "decode")

# --------------------------------------------------------------------------------------------------
# Calibration factors (named constants with sources; results-format §7.1 `calibration`)
# --------------------------------------------------------------------------------------------------

#: Bytes per DDR CAS count (`uncore_imc` event 0x05; umask 0xcf reads, 0xf0 writes): one 64 B line.
DDR_CAS_BYTES = 64
DDR_CAS_BYTES_SOURCE = (
    "brief §4.5; TL@6647545:tools/xengine_summary.py:41; DDR 7.86/7.85 GB per token vs 7.97 GB "
    "nominal (TL@6647545:docs/results/xengine-8b.md:684-685); "
    "re-verify on the pinned engines (V-PERF-2)"
)
#: Bytes per HBM CAS count (`uncore_type_14` event 0x05): 32, calibrated, not 64.
HBM_CAS_BYTES = 32
HBM_CAS_BYTES_SOURCE = (
    "brief §4.5; TL@6647545:tools/xengine_summary.py:42-45 (check job 5892172: 7.84 GB/token "
    "at 32 B vs 7.97 GB nominal; 15.67 at 64 B); TL@6647545:docs/results/xengine-8b.md:282-284; "
    "re-verify on the pinned engines (V-PERF-2)"
)
#: Payload bytes per UPI data flit (a 64 B line as 9 flits). UNVERIFIED ASSUMPTION (PCM convention).
UPI_FLIT_BYTES = 64 / 9
UPI_FLIT_BYTES_SOURCE = (
    "unverified assumption (Intel PCM convention), "
    "TL@6647545:tools/xengine_summary.py:46-49; V-PERF-3"
)


def default_calibration() -> dict[str, dict[str, Any]]:
    """The factors as `{name: {value, source}}` (the shape of `run.yaml` `calibration`). `ref_ghz`
    (nominal reference-cycle rate) is a property of the node and has no default here."""
    return {
        "ddr_cas_bytes": {"value": DDR_CAS_BYTES, "source": DDR_CAS_BYTES_SOURCE},
        "hbm_cas_bytes": {"value": HBM_CAS_BYTES, "source": HBM_CAS_BYTES_SOURCE},
        "upi_flit_bytes": {"value": UPI_FLIT_BYTES, "source": UPI_FLIT_BYTES_SOURCE},
        "ref_ghz": {"value": None, "source": None},
    }


def warning(code: str, message: str, fields: Sequence[str] = ()) -> dict[str, Any]:
    """A results-format §4.1 Warning."""
    return {"code": code, "message": message, "fields": list(fields)}


# --------------------------------------------------------------------------------------------------
# Markers and clock
# --------------------------------------------------------------------------------------------------


def _is_ns(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def read_markers(path: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read `markers.jsonl` tolerantly: every well-formed marker is kept, every malformed line is
    skipped with a warning naming its line number (code `marker_malformed`). A missing file gives no
    markers and a `markers_unavailable` warning."""
    markers: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        return [], [warning("markers_unavailable", f"cannot read {path}: {exc.strerror or exc}")]
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            notes.append(warning("marker_malformed", f"line {number}: invalid JSON ({exc.msg})"))
            continue
        problem = _marker_problem(obj)
        if problem:
            notes.append(warning("marker_malformed", f"line {number}: {problem}"))
            continue
        markers.append(
            {"name": obj["name"], "t_ns": obj["t_ns"], "request_index": obj["request_index"]}
        )
    return markers, notes


def _marker_problem(obj: Any) -> str | None:
    if not isinstance(obj, Mapping):
        return "not a JSON object"
    for name in ("name", "t_ns", "request_index"):
        if name not in obj:
            return f"{name} is missing"
    if obj["name"] not in MARKER_NAMES:
        return f"unknown marker {obj['name']!r}"
    if not _is_ns(obj["t_ns"]):
        return "t_ns must be a non-negative integer"
    index = obj["request_index"]
    if obj["name"] in PROCESS_MARKERS:
        if index is not None:
            return f"{obj['name']} is a process marker; request_index must be null"
    elif not _is_ns(index):
        return f"{obj['name']} needs an integer request_index >= 0"
    return None


def read_clock(path: str | Path) -> tuple[ClockRecord | None, list[dict[str, Any]]]:
    """`clock.json` as a `ClockRecord`, or `None` plus a `clock_unavailable` warning."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return ClockRecord.from_dict(data), []
    except OSError as exc:
        reason = f"cannot read {path}: {exc.strerror or exc}"
    except json.JSONDecodeError as exc:
        reason = f"{path}: invalid JSON ({exc.msg})"
    except TraceError as exc:
        reason = f"{path}: {exc}"
    return None, [warning("clock_unavailable", reason, ["clock"])]


@dataclass(frozen=True, slots=True)
class Window:
    """One phase window on the drivers' clock."""

    phase: str
    request_index: int | None
    start_ns: int
    end_ns: int

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns

    @property
    def duration_s(self) -> float:
        return self.duration_ns / 1e9

    def to_dict(self, clock: ClockRecord | None = None) -> dict[str, Any]:
        record: dict[str, Any] = {
            "phase": self.phase,
            "request_index": self.request_index,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "duration_s": self.duration_s,
        }
        if clock is not None:
            record["start_realtime_ns"] = clock.to_realtime_ns(self.start_ns)
            record["end_realtime_ns"] = clock.to_realtime_ns(self.end_ns)
        return record


@dataclass
class PhaseWindows:
    """The windows of one run, in time order, plus the warnings found while building them."""

    windows: list[Window]
    clock: ClockRecord | None = None
    warnings: list[dict[str, Any]] = field(default_factory=list)

    def of_request(self, request_index: int) -> dict[str, Window]:
        return {w.phase: w for w in self.windows if w.request_index == request_index}

    @property
    def load(self) -> Window | None:
        return next((w for w in self.windows if w.phase == "load"), None)


def phase_windows(
    markers: Sequence[Mapping[str, Any]], clock: ClockRecord | None = None
) -> PhaseWindows:
    """Build the load / idle / prefill / decode windows from parsed markers (`read_markers`).

    A duplicate marker keeps its first value (`marker_duplicate`); a window whose markers are
    missing or out of order is left out with a warning naming the request (`window_missing`,
    `window_order`). Zero-length windows (decode with one output token) are kept.
    """
    notes: list[dict[str, Any]] = []
    seen: dict[tuple[str, int | None], int] = {}
    for marker in markers:
        slot = (marker["name"], marker["request_index"])
        if slot in seen:
            where = "" if slot[1] is None else f" (request {slot[1]})"
            notes.append(warning("marker_duplicate", f"{slot[0]}{where} appears twice; first kept"))
            continue
        seen[slot] = marker["t_ns"]

    windows: list[Window] = []

    def add(phase: str, index: int | None, start: int | None, end: int | None, names: str) -> None:
        where = "" if index is None else f" of request {index}"
        if start is None or end is None:
            notes.append(
                warning("window_missing", f"{phase} window{where}: {names} not both present")
            )
        elif end < start:
            notes.append(warning("window_order", f"{phase} window{where}: {names} out of order"))
        else:
            windows.append(Window(phase, index, start, end))

    if ("load_start", None) in seen or ("load_end", None) in seen:
        load = (seen.get(("load_start", None)), seen.get(("load_end", None)))
        add("load", None, *load, "load_start/load_end")
    else:
        notes.append(warning("window_missing", "load window: no load markers"))

    indexes = sorted({index for (_, index) in seen if index is not None})
    previous_end = seen.get(("prewarm_end", None))
    for index in indexes:
        start = seen.get(("request_start", index))
        prefill_start = seen.get(("prefill_start", index))
        first_token = seen.get(("first_token", index))
        decode_end = seen.get(("decode_end", index))
        add("idle", index, previous_end, start, "previous decode_end (prewarm_end)/request_start")
        add("prefill", index, prefill_start, first_token, "prefill_start/first_token")
        add("decode", index, first_token, decode_end, "first_token/decode_end")
        previous_end = seen.get(("decode_end", index))
    windows.sort(key=lambda w: (w.start_ns, PHASES.index(w.phase)))
    return PhaseWindows(windows=windows, clock=clock, warnings=notes)


def load_phase_windows(run_dir: str | Path) -> PhaseWindows:
    """`markers.jsonl` + `clock.json` of a run directory → its phase windows."""
    root = Path(run_dir)
    markers, notes = read_markers(root / MARKERS_FILE)
    clock, clock_notes = read_clock(root / CLOCK_FILE)
    result = phase_windows(markers, clock)
    result.warnings[:0] = [*notes, *clock_notes]
    return result


# --------------------------------------------------------------------------------------------------
# Interval series and slicing
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Interval:
    """One row of a perf interval series on the drivers' clock (results-format §7.6)."""

    t_start_ns: int
    t_end_ns: int
    socket: int | None
    event: str  # normalized name
    value: float | None  # None = <not counted> / <not supported>
    running_pct: float | None = None
    request_index: int | None = None
    raw_event: str = ""
    unit: str = ""


@dataclass(frozen=True, slots=True)
class Slice:
    """An event's counts inside one window."""

    value: float | None  # prorated sum over the covered part; None: no counted interval overlaps
    covered_ns: int  # window time covered by intervals with a value
    window_ns: int
    intervals: int  # overlapping intervals with a value
    uncounted_ns: int = 0  # window time covered by intervals perf printed without a value
    min_running_pct: float | None = None  # over the counted intervals only (review F12)
    #: Part of `value` from intervals that also overlap one of the `others` windows (F6).
    shared_value: float | None = None
    #: `value` without those intervals, summed directly; None when no such interval has a value.
    exclusive_value: float | None = None
    #: Longest counted interval overlapping the window (the sampling resolution here), ns.
    longest_interval_ns: int | None = None

    @property
    def cover(self) -> float | None:
        return None if self.window_ns <= 0 else self.covered_ns / self.window_ns

    @property
    def complete(self) -> bool:
        """Every ns of the window is covered by counted intervals (integer ns: exact)."""
        return self.value is not None and self.covered_ns >= self.window_ns

    @property
    def shared_fraction(self) -> float | None:
        """`shared_value / value`; 0 for a value of 0 (no part of it is shared); None without a
        value."""
        if self.value is None or self.shared_value is None:
            return None
        return 0.0 if self.value == 0 else self.shared_value / self.value

    @property
    def multiplexed(self) -> bool:
        return self.min_running_pct is not None and self.min_running_pct < 100.0


def _overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return min(a1, b1) - max(a0, b0)


def slice_intervals(
    intervals: Iterable[Interval],
    start_ns: int,
    end_ns: int,
    others: Sequence[tuple[int, int]] = (),
) -> Slice:
    """Prorated sum of one event's intervals over `[start_ns, end_ns]` (module docstring).

    `others`: `(start_ns, end_ns)` of the other phase windows; an interval that overlaps one of
    them by a positive length is *shared*, and its prorated part goes into `shared_value`.
    `running_pct` of a `<not counted>` interval (perf prints 0) is not a multiplexing ratio and is
    left out of `min_running_pct` (review F12)."""
    total = shared = exclusive = 0.0
    covered = uncounted = count = exclusive_count = 0
    longest: int | None = None
    pct: float | None = None
    for row in intervals:
        length = row.t_end_ns - row.t_start_ns
        overlap = _overlap(start_ns, end_ns, row.t_start_ns, row.t_end_ns)
        if length <= 0 or overlap <= 0:
            continue
        if row.value is None:
            uncounted += overlap
            continue
        if row.running_pct is not None:
            pct = row.running_pct if pct is None else min(pct, row.running_pct)
        part = row.value * overlap / length
        total += part
        covered += overlap
        count += 1
        longest = length if longest is None else max(longest, length)
        if any(_overlap(a, b, row.t_start_ns, row.t_end_ns) > 0 for a, b in others):
            shared += part
        else:
            exclusive += part
            exclusive_count += 1
    return Slice(
        value=total if count else None,
        covered_ns=covered,
        window_ns=end_ns - start_ns,
        intervals=count,
        uncounted_ns=uncounted,
        min_running_pct=pct,
        shared_value=shared if count else None,
        exclusive_value=exclusive if exclusive_count else None,
        longest_interval_ns=longest,
    )


def slice_series(
    intervals: Iterable[Interval],
    start_ns: int,
    end_ns: int,
    others: Sequence[tuple[int, int]] = (),
) -> dict[tuple[int | None, str], Slice]:
    """`slice_intervals` per `(socket, event)` key of a mixed series."""
    grouped: dict[tuple[int | None, str], list[Interval]] = {}
    for row in intervals:
        grouped.setdefault((row.socket, row.event), []).append(row)
    return {key: slice_intervals(rows, start_ns, end_ns, others) for key, rows in grouped.items()}


def other_spans(window: Window, windows: Iterable[Window]) -> list[tuple[int, int]]:
    """`(start_ns, end_ns)` of every window in `windows` other than `window` with a positive
    length (a zero-length window shares nothing)."""
    return [
        (w.start_ns, w.end_ns)
        for w in windows
        if w.duration_ns > 0 and (w.phase, w.request_index) != (window.phase, window.request_index)
    ]


# --------------------------------------------------------------------------------------------------
# Derived per-window values
# --------------------------------------------------------------------------------------------------

#: Counted fields: output field → normalized event (results-format §7.6 names).
COUNT_FIELDS = {
    "cycles": "cycles",
    "ref_cycles": "ref_cycles",
    "instructions": "instructions",
    "amx_busy_cycles": "amx_busy",
    "llc_misses": "llc_misses",
    "ddr_cas_rd": "ddr_cas_rd",
    "ddr_cas_wr": "ddr_cas_wr",
    "hbm_cas_rd": "hbm_cas_rd",
    "hbm_cas_wr": "hbm_cas_wr",
    "upi_rx_flits": "upi_rx_flits",
    "upi_tx_flits": "upi_tx_flits",
    "energy_pkg_j": "energy_pkg",
    "energy_dram_j": "energy_ram",
}

#: Every derived field and how it is computed (documented in ADR-032 and the module docstring).
DERIVATIONS = {
    "duration_s": "window end − start, seconds",
    "ipc": "instructions / cycles",
    "ghz_effective": "cycles / ref_cycles × calibration.ref_ghz",
    "amx_busy_share": "amx_busy_cycles / cycles (share of unhalted cycles with AMX busy)",
    "ddr_read_bytes": "ddr_cas_rd × calibration.ddr_cas_bytes, rounded to a byte",
    "ddr_write_bytes": "ddr_cas_wr × calibration.ddr_cas_bytes, rounded to a byte",
    "hbm_read_bytes": "hbm_cas_rd × calibration.hbm_cas_bytes, rounded to a byte",
    "hbm_write_bytes": "hbm_cas_wr × calibration.hbm_cas_bytes, rounded to a byte",
    "ddr_read_gbps": "ddr_read_bytes / duration_s / 1e9",
    "ddr_write_gbps": "ddr_write_bytes / duration_s / 1e9",
    "hbm_read_gbps": "hbm_read_bytes / duration_s / 1e9",
    "hbm_write_gbps": "hbm_write_bytes / duration_s / 1e9",
    "upi_rx_bytes": "upi_rx_flits × calibration.upi_flit_bytes (unverified factor, V-PERF-3)",
    "upi_tx_bytes": "upi_tx_flits × calibration.upi_flit_bytes (unverified factor, V-PERF-3)",
    "power_pkg_w": "energy_pkg_j / duration_s (perf RAPL power/energy-pkg/)",
    "power_dram_w": "energy_dram_j / duration_s (perf RAPL power/energy-ram/)",
    "total": "counts summed over sockets; ratios recomputed from the summed counts",
}

#: Byte fields: output field → (count field, calibration factor).
_BYTE_FIELDS = {
    "ddr_read_bytes": ("ddr_cas_rd", "ddr_cas_bytes"),
    "ddr_write_bytes": ("ddr_cas_wr", "ddr_cas_bytes"),
    "hbm_read_bytes": ("hbm_cas_rd", "hbm_cas_bytes"),
    "hbm_write_bytes": ("hbm_cas_wr", "hbm_cas_bytes"),
    "upi_rx_bytes": ("upi_rx_flits", "upi_flit_bytes"),
    "upi_tx_bytes": ("upi_tx_flits", "upi_flit_bytes"),
}
_RATE_FIELDS = {
    "ddr_read_gbps": "ddr_read_bytes",
    "ddr_write_gbps": "ddr_write_bytes",
    "hbm_read_gbps": "hbm_read_bytes",
    "hbm_write_gbps": "hbm_write_bytes",
}
_POWER_FIELDS = {"power_pkg_w": "energy_pkg_j", "power_dram_w": "energy_dram_j"}


class _Notes:
    """Collects one warning per (code, message) with the list of fields it explains."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], list[str]] = {}

    def add(self, code: str, message: str, field_name: str) -> None:
        fields = self._items.setdefault((code, message), [])
        if field_name not in fields:
            fields.append(field_name)

    def to_list(self) -> list[dict[str, Any]]:
        return [warning(code, message, fields) for (code, message), fields in self._items.items()]


def _factor(calibration: Mapping[str, Any], name: str) -> float | None:
    entry = calibration.get(name)
    if isinstance(entry, Mapping):
        entry = entry.get("value")
    if isinstance(entry, (int, float)) and not isinstance(entry, bool):
        return float(entry)
    return None


def _ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den == 0:
        return None
    return num / den


def _derive_fields(
    counts: Mapping[str, float | None],
    duration_s: float,
    calibration: Mapping[str, Any],
    notes: _Notes,
    where: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {"duration_s": duration_s}
    out.update(counts)
    cycles = counts.get("cycles")
    for name, (num, den) in {
        "ipc": ("instructions", "cycles"),
        "amx_busy_share": ("amx_busy_cycles", "cycles"),
    }.items():
        out[name] = _ratio(counts.get(num), counts.get(den))
        if out[name] is None and counts.get(num) is not None and counts.get(den) == 0:
            notes.add("not_applicable", f"{den} is 0", f"{where}.{name}")
        elif out[name] is None:
            notes.add("derived_missing", f"needs {num} and {den}", f"{where}.{name}")
    ref_ghz = _factor(calibration, "ref_ghz")
    ratio = _ratio(cycles, counts.get("ref_cycles"))
    out["ghz_effective"] = None if ratio is None or ref_ghz is None else ratio * ref_ghz
    if ref_ghz is None:
        notes.add(
            "calibration_missing",
            "calibration.ref_ghz (nominal reference-cycle rate of the node) is not known",
            f"{where}.ghz_effective",
        )
    elif ratio is None:
        notes.add("derived_missing", "needs cycles and ref_cycles", f"{where}.ghz_effective")
    for name, (count_name, factor_name) in _BYTE_FIELDS.items():
        count, factor = counts.get(count_name), _factor(calibration, factor_name)
        if count is None:
            out[name] = None
            notes.add("derived_missing", f"needs {count_name}", f"{where}.{name}")
        elif factor is None:
            out[name] = None
            message = f"calibration.{factor_name} is not known"
            notes.add("calibration_missing", message, f"{where}.{name}")
        else:
            out[name] = round(count * factor)
    for name, source in {**_RATE_FIELDS, **_POWER_FIELDS}.items():
        value = out.get(source)
        divisor = 1e9 if name in _RATE_FIELDS else 1.0
        out[name] = None if value is None or duration_s <= 0 else value / duration_s / divisor
        if out[name] is None:
            message = f"needs {source} and a non-empty window"
            notes.add("derived_missing", message, f"{where}.{name}")
    return out


#: Warning texts of the attribution limit (review F6); stable, so that they merge across requests.
SHARED_MESSAGE = (
    "includes counts prorated by time from sampling intervals that also overlap another phase "
    "window; the part is in shared_fraction (attribution by time only, not measured)"
)
BELOW_RESOLUTION_MESSAGE = (
    "the window is shorter than the sampling interval overlapping it: its value is prorated by "
    "time from intervals that extend past it (attribution by time only, not measured)"
)


def derive_window(
    window: Window,
    intervals: Sequence[Interval],
    *,
    sockets: Sequence[int] | None = None,
    calibration: Mapping[str, Any] | None = None,
    unavailable: Mapping[str, str] | None = None,
    group: str | None = None,
    others: Sequence[Window] = (),
) -> dict[str, Any]:
    """Per-socket and total values of one window (results-format §8.3 field names).

    `sockets`: the node's sockets from the topology (`Topology.sockets`); `None` uses the sockets
    seen in the series. `unavailable`: normalized event → reason it was not counted on this machine
    (`event_unavailable`, or `perf_unavailable` for every event when perf itself is missing).
    `group`: the perf group that ran during this window (`mem`, `compute`, `none` or `None`), for
    the warnings only. `others`: the run's other phase windows (`PhaseWindows.windows`; the window
    itself is ignored there), for `shared_fraction` (module docstring, "Attribution limit").

    A count is `None` unless counted intervals cover the whole window (review F13; the warning
    names the field and the cover fraction).
    """
    calibration = default_calibration() if calibration is None else calibration
    unavailable = unavailable or {}
    notes = _Notes()
    record = window.to_dict()
    record["perf_group"] = group
    slices = slice_series(intervals, window.start_ns, window.end_ns, other_spans(window, others))
    seen_sockets = sorted({s for (s, _) in slices if s is not None})
    socket_list = list(sockets) if sockets is not None else seen_sockets
    for extra in sorted(set(seen_sockets) - set(socket_list)):
        message = f"perf reported socket {extra}, not in the topology"
        notes.add("socket_unexpected", message, "per_socket")
    duration = window.duration_s
    shared: dict[int, dict[str, tuple[float, float] | None]] = {}
    flagged: dict[str, set[str]] = {
        "window_below_resolution": set(),
        "window_shared_interval": set(),
    }

    def count_of(socket: int, field_name: str, event: str) -> float | None:
        where = f"per_socket.{socket}.{field_name}"
        shared.setdefault(socket, {})[field_name] = None
        if window.duration_ns <= 0:
            notes.add("not_applicable", "the window is empty (zero length)", where)
            return None
        if event in unavailable:
            notes.add("event_unavailable", unavailable[event], where)
            return None
        piece = slices.get((socket, event))
        if piece is None:
            others_seen = any(e == event for (_, e) in slices)
            if others_seen:
                message = f"perf reported no {event} rows for socket {socket}"
                notes.add("socket_missing", message, where)
            else:
                notes.add(
                    "not_measured",
                    f"no {event} interval overlaps this window (perf group: {group})",
                    where,
                )
            return None
        if piece.value is None:
            notes.add("event_not_counted", f"perf printed {event} without a count here", where)
            return None
        if not piece.complete:
            cover = f"{piece.cover:.4f}" if piece.cover is not None else "unknown"
            if piece.uncounted_ns:
                notes.add(
                    "event_not_counted",
                    f"perf printed {event} as <not counted> for part of the window (counted "
                    f"cover {cover}); a partial sum is not a value",
                    where,
                )
            else:
                notes.add(
                    "perf_partial_cover",
                    f"perf covered {cover} of the window for {event}; a partial sum is not a value",
                    where,
                )
            return None
        if piece.multiplexed:
            notes.add("multiplexed", f"{event} ran {piece.min_running_pct}% of an interval", where)
        if piece.longest_interval_ns is not None and window.duration_ns < piece.longest_interval_ns:
            notes.add("window_below_resolution", BELOW_RESOLUTION_MESSAGE, where)
            flagged["window_below_resolution"].add(field_name)
        if piece.shared_fraction:
            notes.add("window_shared_interval", SHARED_MESSAGE, where)
            flagged["window_shared_interval"].add(field_name)
        shared[socket][field_name] = (piece.shared_value or 0.0, piece.value)
        return piece.value

    per_socket = []
    sums: dict[str, float | None] = {}
    for socket in socket_list:
        counts = {name: count_of(socket, name, event) for name, event in COUNT_FIELDS.items()}
        for name, value in counts.items():
            if name not in sums:
                sums[name] = value
            elif sums[name] is not None and value is not None:
                sums[name] = sums[name] + value
            else:
                sums[name] = None
        fields = _derive_fields(counts, duration, calibration, notes, f"per_socket.{socket}")
        per_socket.append({"socket": socket, **fields})
    if not socket_list:
        sums = {name: None for name in COUNT_FIELDS}
        message = "no socket to report (no topology and no perf rows)"
        notes.add("perf_no_data", message, "per_socket")
    total = _derive_fields(sums, duration, calibration, notes, "total")
    for code, names in flagged.items():  # a total holds what any of its sockets holds
        for name in (n for n in COUNT_FIELDS if n in names):
            message = (
                SHARED_MESSAGE if code == "window_shared_interval" else BELOW_RESOLUTION_MESSAGE
            )
            notes.add(code, message, f"total.{name}")
    record["per_socket"] = per_socket
    record["total"] = total
    record["shared_fraction"] = _shared_fractions(shared, socket_list)
    record["cover"] = _cover_by_event(slices)
    record["min_running_pct"] = _min_pct(slices)
    record["warnings"] = notes.to_list()
    return record


def _fraction(shared: float, value: float) -> float:
    return 0.0 if value == 0 else shared / value


def _shared_fractions(
    shared: Mapping[int, Mapping[str, tuple[float, float] | None]], sockets: Sequence[int]
) -> dict[str, Any]:
    """`{"per_socket": [{socket, field: fraction}], "total": {field: fraction}}` for the counted
    fields; a fraction is `None` exactly where its value is `None` (the value's warning explains
    both). The total is Σ shared / Σ value over the sockets, `None` if any socket is `None`."""
    per_socket = []
    total: dict[str, float | None] = {}
    for socket in sockets:
        entry: dict[str, Any] = {"socket": socket}
        for name in COUNT_FIELDS:
            pair = shared.get(socket, {}).get(name)
            entry[name] = None if pair is None else _fraction(*pair)
        per_socket.append(entry)
    for name in COUNT_FIELDS:
        pairs = [shared.get(socket, {}).get(name) for socket in sockets]
        known = [pair for pair in pairs if pair is not None]
        if not pairs or len(known) < len(pairs):
            total[name] = None
        else:
            total[name] = _fraction(sum(p[0] for p in known), sum(p[1] for p in known))
    return {"per_socket": per_socket, "total": total}


def _cover_by_event(slices: Mapping[tuple[int | None, str], Slice]) -> dict[str, float | None]:
    """Lowest covered fraction of each event over the sockets."""
    out: dict[str, float | None] = {}
    for (_, event), piece in slices.items():
        cover = piece.cover
        if event not in out:
            out[event] = cover
        elif cover is not None and (out[event] is None or cover < out[event]):
            out[event] = cover
    return dict(sorted(out.items()))


def _min_pct(slices: Mapping[tuple[int | None, str], Slice]) -> float | None:
    values = [p.min_running_pct for p in slices.values() if p.min_running_pct is not None]
    return min(values) if values else None
