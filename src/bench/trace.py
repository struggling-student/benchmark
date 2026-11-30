"""Trace schema 1.0 (ADR-003): what every driver writes, whatever the engine.

Three files per run, all stamped with one `CLOCK_MONOTONIC` clock in integer nanoseconds:

- `requests.jsonl`: one line per request (warm-up and measured), see `RequestTrace`;
- `markers.jsonl`: phase markers written as they happen, see `Marker`;
- `clock.json`: a `CLOCK_REALTIME`/`CLOCK_MONOTONIC` anchor pair at process start and at the end,
  see `ClockRecord`.

Validators never raise: they return a list of `Problem`s, each with a stable `code` that checks and
tests rely on. The field-by-field description is in `docs/results-format.md`; the driver side is in
`drivers/README.md`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TRACE_SCHEMA_VERSION = "1.0"
CLOCK = "CLOCK_MONOTONIC"
REQUEST_KINDS = ("warmup", "measured")
PERF_GROUPS = ("mem", "compute", "none")
PROCESS_MARKERS = ("load_start", "load_end", "prewarm_start", "prewarm_end")
REQUEST_MARKERS = ("request_start", "prefill_start", "first_token", "decode_end")
MARKER_NAMES = PROCESS_MARKERS + REQUEST_MARKERS

REQUEST_FIELDS = (
    "schema_version",
    "run_id",
    "request_index",
    "kind",
    "perf_group",
    "prompt_tokens",
    "output_tokens_requested",
    "manifest_sha256",
    "t_submit_ns",
    "t_first_token_ns",
    "t_token_ns",
    "t_done_ns",
    "token_ids",
    "clock",
)
# `metrics` is added once by the harness when it finalizes a run (Phase 5); drivers never write it.
OPTIONAL_REQUEST_FIELDS = ("engine_timestamps", "notes", "metrics")
MARKER_FIELDS = ("name", "t_ns", "request_index")
# Which request stamp each per-request marker must equal (one clock read serves both).
MARKER_STAMPS = {
    "prefill_start": "t_submit_ns",
    "first_token": "t_first_token_ns",
    "decode_end": "t_done_ns",
}


@dataclass(frozen=True, slots=True)
class Problem:
    """A named validation failure. `code` is stable; `message` is for people."""

    code: str
    message: str
    request_index: int | None = None

    def __str__(self) -> str:
        where = f" (request {self.request_index})" if self.request_index is not None else ""
        return f"{self.code}{where}: {self.message}"


class TraceError(ValueError):
    def __init__(self, problems: Sequence[Problem]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(str(problem) for problem in self.problems))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_ns(value: Any) -> bool:
    return _is_int(value) and value >= 0


def _decreases(values: Sequence[int]) -> bool:
    """True when some value is smaller than the one before it."""
    return any(later < earlier for earlier, later in zip(values, values[1:], strict=False))


# --------------------------------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RequestTrace:
    """One line of `requests.jsonl`."""

    run_id: str
    request_index: int
    kind: str
    perf_group: str | None
    prompt_tokens: int
    output_tokens_requested: int
    manifest_sha256: str
    t_submit_ns: int
    t_first_token_ns: int
    t_token_ns: tuple[int, ...]
    t_done_ns: int
    token_ids: tuple[int, ...]
    clock: str = CLOCK
    engine_timestamps: dict[str, Any] | None = None
    notes: tuple[str, ...] = field(default=())
    schema_version: str = TRACE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "request_index": self.request_index,
            "kind": self.kind,
            "perf_group": self.perf_group,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens_requested": self.output_tokens_requested,
            "manifest_sha256": self.manifest_sha256,
            "t_submit_ns": self.t_submit_ns,
            "t_first_token_ns": self.t_first_token_ns,
            "t_token_ns": list(self.t_token_ns),
            "t_done_ns": self.t_done_ns,
            "token_ids": list(self.token_ids),
            "clock": self.clock,
        }
        if self.engine_timestamps is not None:
            data["engine_timestamps"] = dict(self.engine_timestamps)
        if self.notes:
            data["notes"] = list(self.notes)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RequestTrace:
        """Build from a parsed line; raises `TraceError` with every problem when the line is
        invalid."""
        problems = validate_request(data)
        if problems:
            raise TraceError(problems)
        return cls(
            schema_version=data["schema_version"],
            run_id=data["run_id"],
            request_index=data["request_index"],
            kind=data["kind"],
            perf_group=data["perf_group"],
            prompt_tokens=data["prompt_tokens"],
            output_tokens_requested=data["output_tokens_requested"],
            manifest_sha256=data["manifest_sha256"],
            t_submit_ns=data["t_submit_ns"],
            t_first_token_ns=data["t_first_token_ns"],
            t_token_ns=tuple(data["t_token_ns"]),
            t_done_ns=data["t_done_ns"],
            token_ids=tuple(data["token_ids"]),
            clock=data["clock"],
            engine_timestamps=data.get("engine_timestamps"),
            notes=tuple(data.get("notes") or ()),
        )


def _check_engine_timestamps(value: Any, index: int | None) -> list[Problem]:
    if not isinstance(value, Mapping):
        return [Problem("bad_type", "engine_timestamps must be an object", index)]
    problems = []
    if not isinstance(value.get("clock"), str) or not value["clock"]:
        problems.append(
            Problem("bad_type", "engine_timestamps.clock must name the engine's clock", index)
        )
    for name, item in value.items():
        if name == "clock":
            continue
        if not name.endswith("_ns") or not (item is None or _is_int(item)):
            problems.append(
                Problem(
                    "bad_type",
                    f"engine_timestamps.{name}: keys end in _ns, values int or null",
                    index,
                )
            )
    return problems


def validate_request(obj: Any) -> list[Problem]:
    """Check one `requests.jsonl` line. Returns every problem found (empty list = valid).

    Codes: `not_an_object`, `missing_field`, `unknown_field`, `bad_type`, `bad_value`,
    `schema_version`, `clock`, `perf_group_mismatch`, `token_count`, `merged_stream_items`,
    `first_token_mismatch`, `done_mismatch`, `submit_after_first_token`, `non_monotonic`.
    """
    if not isinstance(obj, Mapping):
        return [Problem("not_an_object", "a request line must be a JSON object")]
    index = obj.get("request_index") if _is_int(obj.get("request_index")) else None
    problems: list[Problem] = []

    def add(code: str, message: str) -> None:
        problems.append(Problem(code, message, index))

    missing = [name for name in REQUEST_FIELDS if name not in obj]
    for name in missing:
        add("missing_field", f"{name} is required")
    for name in obj:
        if name not in REQUEST_FIELDS and name not in OPTIONAL_REQUEST_FIELDS:
            add("unknown_field", f"{name} is not part of trace schema {TRACE_SCHEMA_VERSION}")
    if missing:
        return problems

    if obj["schema_version"] != TRACE_SCHEMA_VERSION:
        add("schema_version", f"must be {TRACE_SCHEMA_VERSION!r}, got {obj['schema_version']!r}")
    if obj["clock"] != CLOCK:
        add("clock", f"must be {CLOCK!r}, got {obj['clock']!r}")
    for name in ("run_id", "manifest_sha256"):
        if not isinstance(obj[name], str) or not obj[name]:
            add("bad_type", f"{name} must be a non-empty string")
    if not _is_int(obj["request_index"]) or obj["request_index"] < 0:
        add("bad_type", "request_index must be an integer >= 0")
    for name in ("prompt_tokens", "output_tokens_requested"):
        if not _is_int(obj[name]) or obj[name] < 1:
            add("bad_type", f"{name} must be an integer >= 1")
    for name in ("t_submit_ns", "t_first_token_ns", "t_done_ns"):
        if not _is_ns(obj[name]):
            add("bad_type", f"{name} must be an integer number of nanoseconds >= 0")
    stamps, tokens = obj["t_token_ns"], obj["token_ids"]
    if not isinstance(stamps, list) or not all(_is_ns(item) for item in stamps):
        add("bad_type", "t_token_ns must be a list of integer nanoseconds >= 0")
        stamps = None
    if not isinstance(tokens, list) or not all(_is_int(item) and item >= 0 for item in tokens):
        add("bad_type", "token_ids must be a list of integers >= 0")
        tokens = None
    if "engine_timestamps" in obj and obj["engine_timestamps"] is not None:
        problems.extend(_check_engine_timestamps(obj["engine_timestamps"], index))
    if "notes" in obj and not (
        isinstance(obj["notes"], list) and all(isinstance(n, str) for n in obj["notes"])
    ):
        add("bad_type", "notes must be a list of strings")

    kind, group = obj["kind"], obj["perf_group"]
    if kind not in REQUEST_KINDS:
        add("bad_value", f"kind must be one of {REQUEST_KINDS}, got {kind!r}")
    if group is not None and group not in PERF_GROUPS:
        add("bad_value", f"perf_group must be one of {PERF_GROUPS} or null, got {group!r}")
    elif (kind == "warmup") != (group is None):
        add(
            "perf_group_mismatch",
            "warm-up requests have perf_group null; measured requests have a group",
        )

    if problems or stamps is None or tokens is None:
        return problems
    requested = obj["output_tokens_requested"]
    if len(tokens) != requested:
        add("token_count", f"{len(tokens)} token ids generated, {requested} requested")
    if len(stamps) != len(tokens):
        add("merged_stream_items", f"{len(stamps)} token stamps for {len(tokens)} token ids")
    if stamps:
        if stamps[0] != obj["t_first_token_ns"]:
            add("first_token_mismatch", "t_token_ns[0] must equal t_first_token_ns")
        if stamps[-1] != obj["t_done_ns"]:
            add("done_mismatch", "t_done_ns must equal t_token_ns[-1]")
        if _decreases(stamps):
            add("non_monotonic", "t_token_ns must be non-decreasing")
    if obj["t_submit_ns"] > obj["t_first_token_ns"]:
        add("submit_after_first_token", "t_submit_ns must be <= t_first_token_ns")
    return problems


# --------------------------------------------------------------------------------------------------
# Markers
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Marker:
    """One line of `markers.jsonl`. `request_index` is null for process markers (load, prewarm)."""

    name: str
    t_ns: int
    request_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "t_ns": self.t_ns, "request_index": self.request_index}


def validate_markers(
    markers: Sequence[Any], requests: Sequence[Mapping[str, Any]] | None = None
) -> list[Problem]:
    """Check `markers.jsonl` (in file order) and, when `requests` are given, its agreement with
    them.

    Codes: `not_an_object`, `missing_field`, `unknown_field`, `bad_type`, `unknown_marker`,
    `marker_index`, `marker_order`, `marker_duplicate`, `marker_missing`, `marker_mismatch`.
    """
    problems: list[Problem] = []
    valid: list[Mapping[str, Any]] = []
    named: set[Any] = (
        set()
    )  # names present at all, valid or not: a malformed marker is not also "missing"
    for position, marker in enumerate(markers):
        if not isinstance(marker, Mapping):
            problems.append(
                Problem("not_an_object", f"marker line {position + 1} must be a JSON object")
            )
            continue
        line = f"marker line {position + 1}"
        bad = False
        for name in MARKER_FIELDS:
            if name not in marker:
                problems.append(Problem("missing_field", f"{line}: {name} is required"))
                bad = True
        for name in marker:
            if name not in MARKER_FIELDS:
                problems.append(Problem("unknown_field", f"{line}: {name} is not a marker field"))
        if bad:
            continue
        name, t_ns, index = marker["name"], marker["t_ns"], marker["request_index"]
        named.add(name)
        if name not in MARKER_NAMES:
            problems.append(
                Problem("unknown_marker", f"{line}: {name!r} is not one of {MARKER_NAMES}")
            )
            continue
        if not _is_ns(t_ns):
            problems.append(
                Problem("bad_type", f"{line}: t_ns must be an integer number of nanoseconds >= 0")
            )
            continue
        if name in PROCESS_MARKERS and index is not None:
            problems.append(
                Problem(
                    "marker_index", f"{line}: {name} is a process marker; request_index is null"
                )
            )
            continue
        if name in REQUEST_MARKERS and not (_is_int(index) and index >= 0):
            problems.append(
                Problem("marker_index", f"{line}: {name} needs an integer request_index >= 0")
            )
            continue
        valid.append(marker)

    for earlier, later in zip(valid, valid[1:], strict=False):
        if later["t_ns"] < earlier["t_ns"]:
            problems.append(
                Problem(
                    "marker_order",
                    f"{later['name']} is earlier than the {earlier['name']} before it",
                )
            )

    seen: dict[tuple[str, int | None], int] = {}
    for marker in valid:
        slot = (marker["name"], marker["request_index"])
        if slot in seen:
            problems.append(
                Problem(
                    "marker_duplicate", f"{marker['name']} appears twice", marker["request_index"]
                )
            )
        seen[slot] = marker["t_ns"]

    for name in PROCESS_MARKERS:
        if (name, None) not in seen and name not in named:
            problems.append(Problem("marker_missing", f"{name} is missing"))
    process_order = [seen[(name, None)] for name in PROCESS_MARKERS if (name, None) in seen]
    if _decreases(process_order):
        problems.append(
            Problem(
                "marker_order", "process markers must follow load_start <= load_end <= prewarm_*"
            )
        )

    marker_indexes = sorted({index for (_, index) in seen if index is not None})
    if requests is not None:
        request_indexes = sorted(
            r["request_index"] for r in requests if _is_int(r.get("request_index"))
        )
        indexes = sorted(set(marker_indexes) | set(request_indexes))
    else:
        indexes = marker_indexes
    last_process = max(process_order, default=None)
    for index in indexes:
        stamps = [seen.get((name, index)) for name in REQUEST_MARKERS]
        for name, stamp in zip(REQUEST_MARKERS, stamps, strict=True):
            if stamp is None:
                problems.append(Problem("marker_missing", f"{name} is missing", index))
        present = [stamp for stamp in stamps if stamp is not None]
        if _decreases(present):
            problems.append(
                Problem(
                    "marker_order",
                    "request markers must follow request_start <= ... <= decode_end",
                    index,
                )
            )
        if present and last_process is not None and present[0] < last_process:
            problems.append(
                Problem("marker_order", "request markers must come after prewarm_end", index)
            )

    if requests is not None:
        for request in requests:
            index = request.get("request_index")
            if not _is_int(index):
                continue
            for name, stamp_field in MARKER_STAMPS.items():
                marker_t = seen.get((name, index))
                if marker_t is not None and request.get(stamp_field) != marker_t:
                    problems.append(
                        Problem("marker_mismatch", f"{name} must equal {stamp_field}", index)
                    )
    return problems


# --------------------------------------------------------------------------------------------------
# Clock anchor
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ClockAnchor:
    """A `CLOCK_REALTIME` and a `CLOCK_MONOTONIC` reading taken back to back."""

    realtime_ns: int
    monotonic_ns: int

    def to_dict(self) -> dict[str, int]:
        return {"realtime_ns": self.realtime_ns, "monotonic_ns": self.monotonic_ns}


@dataclass(frozen=True, slots=True)
class ClockRecord:
    """`clock.json`. `end` is null only while the process is still running."""

    start: ClockAnchor
    end: ClockAnchor | None
    clock: str = CLOCK
    schema_version: str = TRACE_SCHEMA_VERSION

    def to_realtime_ns(self, monotonic_ns: int) -> int:
        """Map a trace stamp to `CLOCK_REALTIME` through the start anchor (for perf/RAPL
        alignment)."""
        return self.start.realtime_ns + (monotonic_ns - self.start.monotonic_ns)

    @property
    def drift_ns(self) -> int | None:
        """Realtime minus monotonic elapsed between the anchors (NTP slew or steps)."""
        if self.end is None:
            return None
        return (self.end.realtime_ns - self.start.realtime_ns) - (
            self.end.monotonic_ns - self.start.monotonic_ns
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "clock": self.clock,
            "start": self.start.to_dict(),
            "end": self.end.to_dict() if self.end else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClockRecord:
        problems = validate_clock(data, require_end=False)
        if problems:
            raise TraceError(problems)
        end = data["end"]
        return cls(
            schema_version=data["schema_version"],
            clock=data["clock"],
            start=ClockAnchor(**data["start"]),
            end=ClockAnchor(**end) if end is not None else None,
        )


def validate_clock(obj: Any, *, require_end: bool = True) -> list[Problem]:
    """Check `clock.json`. Codes: `not_an_object`, `missing_field`, `unknown_field`, `bad_type`,
    `schema_version`, `clock`, `clock_order`."""
    if not isinstance(obj, Mapping):
        return [Problem("not_an_object", "clock.json must be a JSON object")]
    problems: list[Problem] = []
    names = ("schema_version", "clock", "start", "end")
    for name in names:
        if name not in obj:
            problems.append(Problem("missing_field", f"{name} is required"))
    for name in obj:
        if name not in names:
            problems.append(Problem("unknown_field", f"{name} is not a clock.json field"))
    if problems:
        return problems
    if obj["schema_version"] != TRACE_SCHEMA_VERSION:
        problems.append(Problem("schema_version", f"must be {TRACE_SCHEMA_VERSION!r}"))
    if obj["clock"] != CLOCK:
        problems.append(Problem("clock", f"must be {CLOCK!r}, got {obj['clock']!r}"))
    anchors = {}
    for name in ("start", "end"):
        anchor = obj[name]
        if anchor is None and name == "end" and not require_end:
            continue
        if (
            not isinstance(anchor, Mapping)
            or set(anchor) != {"realtime_ns", "monotonic_ns"}
            or not all(_is_ns(anchor[key]) for key in anchor)
        ):
            problems.append(
                Problem(
                    "bad_type", f"{name} must be {{realtime_ns, monotonic_ns}} integer nanoseconds"
                )
            )
            continue
        anchors[name] = anchor
    if len(anchors) == 2 and anchors["end"]["monotonic_ns"] < anchors["start"]["monotonic_ns"]:
        problems.append(Problem("clock_order", "end.monotonic_ns must be >= start.monotonic_ns"))
    return problems


# --------------------------------------------------------------------------------------------------
# A whole trace
# --------------------------------------------------------------------------------------------------


def validate_trace(
    requests: Sequence[Any],
    markers: Sequence[Any],
    clock: Any,
    *,
    warmup_requests: int | None = None,
    measured_requests: int | None = None,
    run_id: str | None = None,
    manifest_sha256: str | None = None,
) -> list[Problem]:
    """Every per-file check plus the cross-file ones.

    Extra codes: `request_order` (indexes not 0..n-1 in file order), `request_kinds` (warm-ups not
    first), `request_count` (not W + R), `run_id_mismatch`, `manifest_mismatch`, `request_overlap`,
    `clock_range` (a stamp outside the clock anchors).
    """
    problems: list[Problem] = []
    for request in requests:
        problems.extend(validate_request(request))
    good = [r for r in requests if isinstance(r, Mapping) and not validate_request(r)]
    problems.extend(validate_markers(markers, good))
    problems.extend(validate_clock(clock))

    objects = [r for r in requests if isinstance(r, Mapping)]
    indexes = [r.get("request_index") for r in objects]
    if indexes != list(range(len(objects))):
        problems.append(
            Problem("request_order", f"request_index must run 0..{len(objects) - 1} in file order")
        )
    kinds = [r.get("kind") for r in objects]
    if kinds != sorted(kinds, key=lambda kind: kind != "warmup"):
        problems.append(
            Problem("request_kinds", "warm-up requests must come before measured requests")
        )
    if warmup_requests is not None and kinds.count("warmup") != warmup_requests:
        problems.append(
            Problem(
                "request_count",
                f"{kinds.count('warmup')} warm-up requests, {warmup_requests} expected",
            )
        )
    if measured_requests is not None and kinds.count("measured") != measured_requests:
        problems.append(
            Problem(
                "request_count",
                f"{kinds.count('measured')} measured requests, {measured_requests} expected",
            )
        )
    run_ids = {r.get("run_id") for r in objects}
    if len(run_ids) > 1 or (run_id is not None and run_ids and run_ids != {run_id}):
        problems.append(
            Problem("run_id_mismatch", f"run ids in requests: {sorted(map(str, run_ids))}")
        )
    hashes = {r.get("manifest_sha256") for r in objects}
    if len(hashes) > 1 or (manifest_sha256 is not None and hashes and hashes != {manifest_sha256}):
        problems.append(
            Problem("manifest_mismatch", "every request must carry the expected manifest_sha256")
        )
    for earlier, later in zip(good, good[1:], strict=False):
        if later["t_submit_ns"] < earlier["t_done_ns"]:
            problems.append(
                Problem(
                    "request_overlap",
                    "a request started before the previous one finished",
                    later["request_index"],
                )
            )

    if not validate_clock(clock):
        low, high = clock["start"]["monotonic_ns"], clock["end"]["monotonic_ns"]
        stamps = [m["t_ns"] for m in markers if isinstance(m, Mapping) and _is_ns(m.get("t_ns"))]
        stamps += [r["t_submit_ns"] for r in good] + [r["t_done_ns"] for r in good]
        if any(stamp < low or stamp > high for stamp in stamps):
            problems.append(
                Problem(
                    "clock_range", "every stamp must lie between the start and end clock anchors"
                )
            )
    return problems


# --------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------

REQUESTS_FILE = "requests.jsonl"
MARKERS_FILE = "markers.jsonl"
CLOCK_FILE = "clock.json"


def _dumps(record: Any) -> str:
    return json.dumps(record, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def read_jsonl(path: str | Path) -> list[Any]:
    """Parse a JSON Lines file; blank lines are skipped. Raises ValueError naming the bad line."""
    records = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
    return records


def write_jsonl(path: str | Path, records: Iterable[Any]) -> None:
    """Write records atomically (temporary file + rename)."""
    target = Path(path)
    temporary = target.with_name(target.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(_dumps(record.to_dict() if hasattr(record, "to_dict") else record) + "\n")
    os.replace(temporary, target)


def append_jsonl(path: str | Path, record: Any) -> None:
    """Append one record and flush it to the OS (drivers call this after each request, never inside
    one)."""
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(_dumps(record.to_dict() if hasattr(record, "to_dict") else record) + "\n")
        handle.flush()


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, record: Any) -> None:
    target = Path(path)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(
            record.to_dict() if hasattr(record, "to_dict") else record, indent=2, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)


@dataclass(frozen=True, slots=True)
class RawTrace:
    """The three trace files of one run directory, parsed but not validated."""

    requests: list[Any]
    markers: list[Any]
    clock: Any


def read_trace(directory: str | Path) -> RawTrace:
    root = Path(directory)
    return RawTrace(
        requests=read_jsonl(root / REQUESTS_FILE),
        markers=read_jsonl(root / MARKERS_FILE),
        clock=read_json(root / CLOCK_FILE),
    )
