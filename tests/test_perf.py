"""WP-4.1: perf groups, switching between requests, idle baseline, markers and slicing.

No test calls perf: a fake runner replays the hand-made CSVs in `tests/fixtures/perf/` (prior-art
layout, `TL@6647545:tools/xengine_summary.py:71-108`) on a fake clock. `perf-list-details.txt` is a
hand-made `perf list --details` excerpt (layout only; the one encoding in it is the `EXE.AMX_BUSY`
fact the WP was given) that deliberately lacks `cache-misses`, the "missing event" case.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import pytest

from bench.monitor import Monitor, MonitorContext
from bench.monitor import markers as mk
from bench.monitor import perf as pf
from bench.placement import resolve
from bench.topology import discover

FIXTURES = Path(__file__).parent / "fixtures" / "perf"
TOPOLOGY = Path(__file__).parent / "fixtures" / "topology"
PERF = "/usr/bin/perf"
SUDO = ["sudo", "-n"]
STARTUP_NS = 30_000_000  # perf start-up time simulated by the fake (spawn → counting start)
MS = 1_000_000
DENIED = "Error:\nAccess to performance monitoring and observability operations is limited."
PMUS = ["cpu", "msr", "power", "uncore_imc_0", "uncore_imc_1", "uncore_type_14_0", "uncore_upi_0"]

WRITES = (
    "uncore_imc/event=0x05,umask=0xf0,name=ddr_cas_wr/,"
    "uncore_type_14/event=0x05,umask=0xf0,name=hbm_cas_wr/"
)
MEM_ARG = f"{pf.PRIOR_ART_MEM},{WRITES}"
COMPUTE_ARG = pf.PRIOR_ART_COMPUTE  # cache-misses is missing from the fixture perf list


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


# --------------------------------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------------------------------


class FakeClock:
    def __init__(self, start_ns: int = 7_000_000_000) -> None:
        self.now = start_ns

    def __call__(self) -> int:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(1, int(seconds * 1e9))

    def advance(self, seconds: float) -> None:
        self.now += round(seconds * 1e9)


class FakeHandle:
    """Replays a perf CSV: a row with stamp s arrives at spawn + STARTUP_NS + s."""

    def __init__(self, clock: FakeClock, text: str, *, exits_by_itself: bool, fails: str | None):
        self.clock = clock
        self.spawn = clock.now
        self.fails = fails
        self.rows: list[tuple[int, str]] = []
        for line in text.splitlines():
            row = pf.parse_perf_line(line)
            offset = row.stamp_ns if row is not None and row.stamp_ns is not None else 0
            self.rows.append((self.spawn + STARTUP_NS + offset, line))
        self.exits_by_itself = exits_by_itself
        self.interrupted_at: int | None = None
        self.killed = False

    def lines(self) -> list[tuple[int | None, str]]:
        if self.fails is not None:
            return [(self.spawn, line) for line in self.fails.splitlines()]
        until = self.clock.now if self.interrupted_at is None else self.interrupted_at
        return [(t, line) for t, line in self.rows if t <= until]

    def poll(self) -> int | None:
        if self.fails is not None:
            return 1
        if self.interrupted_at is not None:
            return 0
        if self.exits_by_itself and self.clock.now >= self.rows[-1][0]:
            return 0
        return None

    def interrupt(self) -> None:
        self.interrupted_at = self.clock.now

    def wait(self, timeout_s: float) -> int | None:
        if self.exits_by_itself and self.interrupted_at is None:
            self.clock.now = max(self.clock.now, self.rows[-1][0])
        return self.poll()

    def kill(self) -> None:
        self.killed = True


def stat_needs_sudo(prefix: tuple[str, ...], events: list[str]) -> tuple[int, str]:
    return (0, "") if prefix == tuple(SUDO) else (255, DENIED)


class FakeRunner:
    def __init__(
        self,
        clock: FakeClock,
        *,
        perf: str | None = PERF,
        perf_list: str | None = None,
        pmus: list[str] | None = PMUS,
        stat=stat_needs_sudo,
        outputs: dict[str, str] | None = None,
        exits_by_itself: bool = False,
        spawn_fails: str | None = None,
    ) -> None:
        self.clock = clock
        self.perf = perf
        self.perf_list = fixture("perf-list-details.txt") if perf_list is None else perf_list
        self.pmus = pmus
        self.stat = stat
        self.outputs = outputs or {
            "mem": fixture("mem-2s.csv"),
            "compute": fixture("compute-2s.csv"),
        }
        self.exits_by_itself = exits_by_itself
        self.spawn_fails = spawn_fails
        self.runs: list[list[str]] = []
        self.spawned: list[list[str]] = []
        self.handles: list[FakeHandle] = []

    def which(self, program: str) -> str | None:
        return self.perf

    def run(self, argv, timeout_s):
        argv = list(argv)
        self.runs.append(argv)
        if argv[-1] == "--version":
            return pf.CommandResult(0, "perf version 6.6.0\n", "")
        if "list" in argv:
            return pf.CommandResult(0, self.perf_list, "")
        if argv[-2:] == ["--", "true"]:
            prefix = tuple(argv[: argv.index(PERF)])
            events = argv[argv.index("-e") + 1].split(",")
            code, err = self.stat(prefix, events)
            return pf.CommandResult(code, "", err)
        raise AssertionError(f"unexpected command {argv}")

    def spawn(self, argv):
        argv = list(argv)
        self.spawned.append(argv)
        events = argv[argv.index("-e") + 1]
        group = "mem" if "ddr_cas_rd" in events else "compute"
        handle = FakeHandle(
            self.clock,
            self.outputs[group],
            exits_by_itself=self.exits_by_itself,
            fails=self.spawn_fails,
        )
        self.handles.append(handle)
        return handle

    def list_pmus(self):
        return self.pmus


def command(group_arg: str, interval_ms: int = 200, prefix: list[str] = SUDO) -> list[str]:
    return [
        *prefix,
        PERF,
        "stat",
        "-a",
        "--per-socket",
        "-I",
        str(interval_ms),
        "-x,",
        "-e",
        group_arg,
    ]


def topology():
    return discover(TOPOLOGY / "quadrant-flat")


def context(tmp_path: Path, topo=None, interval_ms: int = 200) -> MonitorContext:
    topo = topo or topology()
    return MonitorContext(
        run_id="r",
        run_dir=tmp_path,
        output_dir=tmp_path / "perf",
        placement=resolve("ddr", 1, topology=topo),
        topology=topo,
        interval_ms=interval_ms,
        perf_cycle=("mem", "compute", "none"),
        warmup_requests=1,
        measured_requests=3,
    )


def write_markers(run_dir: Path, markers: list[tuple[str, int, int | None]]) -> None:
    lines = [json.dumps({"name": n, "t_ns": t, "request_index": k}) for n, t, k in markers]
    (run_dir / "markers.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    clock = {
        "schema_version": "1.0",
        "clock": "CLOCK_MONOTONIC",
        "start": {"realtime_ns": 1_800_000_000_000_000_000, "monotonic_ns": 1},
        "end": {"realtime_ns": 1_800_000_100_000_000_000, "monotonic_ns": 100_000_000_001},
    }
    (run_dir / "clock.json").write_text(json.dumps(clock), encoding="utf-8")


def request_markers(k: int, t0: int, times: tuple[float, float, float, float]):
    start, prefill, first, end = (t0 + round(x * 1e9) for x in times)
    return [
        ("request_start", start, k),
        ("prefill_start", prefill, k),
        ("first_token", first, k),
        ("decode_end", end, k),
    ]


def gunzip(path: Path) -> str:
    return gzip.decompress(path.read_bytes()).decode("utf-8")


# --------------------------------------------------------------------------------------------------
# Groups
# --------------------------------------------------------------------------------------------------


def test_groups_keep_the_prior_art_strings_exactly() -> None:
    prior_mem = ",".join(e.raw for e in pf.MEM_EVENTS if not e.added)
    prior_compute = ",".join(e.raw for e in pf.COMPUTE_EVENTS if not e.added)
    assert prior_mem == pf.PRIOR_ART_MEM
    assert prior_compute == pf.PRIOR_ART_COMPUTE
    assert ",".join(e.raw for e in pf.MEM_EVENTS if e.added) == WRITES
    assert [e.raw for e in pf.COMPUTE_EVENTS if e.added] == ["cache-misses"]
    every = [e.raw.lower() for g in pf.GROUPS.values() for e in g]
    assert not any("amx_ops_retired" in raw for raw in every)
    names = {e.name for g in pf.GROUPS.values() for e in g}
    assert names == {
        "cycles",
        "ref_cycles",
        "instructions",
        "amx_busy",
        "llc_misses",
        "ddr_cas_rd",
        "ddr_cas_wr",
        "hbm_cas_rd",
        "hbm_cas_wr",
        "upi_rx_flits",
        "upi_tx_flits",
        "energy_pkg",
        "energy_ram",
    }  # results-format §7.6 normalized names
    assert all(e.source for g in pf.GROUPS.values() for e in g)


def test_no_node_or_socket_literals_in_source() -> None:
    for module in ("perf.py", "markers.py"):
        text = (Path(pf.__file__).parent / module).read_text(encoding="utf-8")
        assert not re.findall(r"\b(?:node|nodes|socket|sockets)\s*=\s*\[?\(?[0-9]", text), module


# --------------------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------------------


def test_parses_the_prior_art_layouts() -> None:
    rows, other = pf.parse_perf_csv(fixture("prior-art-lines.csv").splitlines())
    assert other == ["sudo: a password is required"]
    first, power, plain, nostamp, total, missing = rows
    assert (first.stamp_ns, first.socket, first.value, first.event) == (
        200_218_186,
        0,
        5676023.0,
        "ddr_cas_rd",
    )
    assert (power.socket, power.value, power.unit) == (1, 60.53, "Joules")
    assert (plain.stamp_ns, plain.socket, plain.value, plain.event) == (
        400 * MS,
        None,
        100.0,
        "cycles:u",
    )
    assert (nostamp.stamp_ns, nostamp.socket, nostamp.value) == (None, 0, 300.0)
    assert (total.stamp_ns, total.value, total.running_pct) == (None, 13960272868.0, 100.0)
    assert (missing.value, missing.status, missing.running_pct) == (None, "not counted", 0.0)


def test_parse_perf_list_reads_names_and_wrapped_descriptions() -> None:
    names, encodings = pf.parse_perf_list(fixture("perf-list-details.txt"))
    for name in (
        "cycles",
        "cpu-cycles",
        "ref-cycles",
        "instructions",
        "exe.amx_busy",
        "power/energy-pkg/",
        "unc_upi_rxl_flits.all_data",
    ):
        assert name in names
    assert "busy" not in names and "cache-misses" not in names
    assert encodings == {"exe.amx_busy": "cpu/event=0xb7,period=2000003,umask=0x2/"}


def test_rows_become_contiguous_intervals_per_socket_and_event() -> None:
    rows, _ = pf.parse_perf_csv(fixture("compute-2s.csv").splitlines())
    events = {e.raw: e.name for e in pf.COMPUTE_EVENTS}
    intervals, unknown = pf.rows_to_intervals(rows, events, t0_ns=1_000, request_index=2)
    assert unknown == []
    s0 = [r for r in intervals if r.socket == 0 and r.event == "cycles"]
    assert [(r.t_start_ns, r.t_end_ns) for r in s0] == [
        (1_000 + i * 200 * MS, 1_000 + (i + 1) * 200 * MS) for i in range(5)
    ]
    assert {r.request_index for r in intervals} == {2}
    assert {r.raw_event for r in intervals if r.event == "amx_busy"} == {"EXE.AMX_BUSY"}


# --------------------------------------------------------------------------------------------------
# Slicing
# --------------------------------------------------------------------------------------------------


def compute_intervals(t0: int = 0) -> list[mk.Interval]:
    rows, _ = pf.parse_perf_csv(fixture("compute-2s.csv").splitlines())
    return pf.rows_to_intervals(rows, {e.raw: e.name for e in pf.COMPUTE_EVENTS}, t0)[0]


def test_slice_prorates_partial_intervals_at_both_edges() -> None:
    cycles0 = [r for r in compute_intervals() if r.socket == 0 and r.event == "cycles"]
    piece = mk.slice_intervals(cycles0, 300 * MS, 700 * MS)  # [0.2,0.4] half, [0.6,0.8] half
    assert piece.value == pytest.approx(200 * 0.5 + 300 + 400 * 0.5)
    assert piece.cover == 1.0 and piece.intervals == 3 and not piece.multiplexed


def test_slices_add_up_to_the_file_total() -> None:
    intervals = compute_intervals()
    cuts = [0, 130 * MS, 300 * MS, 700 * MS, 950 * MS, 1000 * MS]
    for (socket, event), total in {
        (0, "cycles"): 1500,
        (1, "cycles"): 15000,
        (1, "amx_busy"): 40,
        (0, "energy_pkg"): 100.0,
    }.items():
        rows = [r for r in intervals if r.socket == socket and r.event == event]
        parts = [mk.slice_intervals(rows, a, b).value for a, b in zip(cuts, cuts[1:], strict=False)]
        assert sum(parts) == pytest.approx(total)


def test_window_outside_the_series_is_none_and_partial_cover_is_reported() -> None:
    cycles0 = [r for r in compute_intervals() if r.socket == 0 and r.event == "cycles"]
    assert mk.slice_intervals(cycles0, 2_000 * MS, 3_000 * MS).value is None
    piece = mk.slice_intervals(cycles0, 900 * MS, 1_100 * MS)
    assert piece.value == pytest.approx(250) and piece.cover == pytest.approx(0.5)


def test_multiplexed_interval_is_flagged() -> None:
    amx1 = [r for r in compute_intervals() if r.socket == 1 and r.event == "amx_busy"]
    assert mk.slice_intervals(amx1, 700 * MS, 750 * MS).multiplexed
    assert mk.slice_intervals(amx1, 700 * MS, 750 * MS).min_running_pct == 75.0
    assert not mk.slice_intervals(amx1, 0, 500 * MS).multiplexed


def test_not_counted_interval_is_not_a_zero() -> None:
    rows = [
        mk.Interval(0, 100, 0, "cycles", 10.0, 100.0),
        mk.Interval(100, 200, 0, "cycles", None, 0.0),
    ]
    piece = mk.slice_intervals(rows, 0, 200)
    assert piece.value == 10.0 and piece.cover == 0.5 and piece.uncounted_ns == 100
    assert mk.slice_intervals(rows[1:], 100, 200).value is None


def test_derive_window_values_and_null_reasons() -> None:
    window = mk.Window("prefill", 2, 300 * MS, 700 * MS)
    calibration = mk.default_calibration()
    calibration["ref_ghz"] = {"value": 1.5, "source": "test"}
    record = mk.derive_window(
        window,
        compute_intervals(),
        sockets=[0, 1],
        calibration=calibration,
        unavailable={"llc_misses": "cache-misses is not in `perf list` on this machine"},
        group="compute",
    )
    s0, s1 = record["per_socket"]
    assert (s0["cycles"], s0["ref_cycles"], s0["instructions"]) == pytest.approx((600, 300, 1200))
    assert s0["ipc"] == pytest.approx(2.0) and s1["ipc"] == pytest.approx(1.0)
    assert s0["ghz_effective"] == pytest.approx(3.0)
    assert s0["amx_busy_cycles"] == pytest.approx(20) and s1["amx_busy_cycles"] == pytest.approx(20)
    assert s0["amx_busy_share"] == pytest.approx(20 / 600)
    assert s0["energy_pkg_j"] == pytest.approx(40.0) and s0["power_pkg_w"] == pytest.approx(100.0)
    assert s1["power_dram_w"] == pytest.approx(17.5)
    assert record["total"]["cycles"] == pytest.approx(6600)
    assert record["total"]["ipc"] == pytest.approx(7200 / 6600)
    assert s0["llc_misses"] is None and s0["ddr_read_bytes"] is None
    fields: dict[str, list[str]] = {}
    for item in record["warnings"]:
        fields.setdefault(item["code"], []).extend(item["fields"])
    assert "per_socket.0.llc_misses" in fields["event_unavailable"]
    assert fields["multiplexed"] == ["per_socket.1.amx_busy_cycles"]
    assert "per_socket.0.ddr_cas_rd" in fields["not_measured"]
    assert "total.ddr_read_bytes" in fields["derived_missing"]
    assert record["min_running_pct"] == 75.0
    assert record["cover"]["cycles"] == 1.0


def test_ghz_effective_needs_ref_ghz() -> None:
    record = mk.derive_window(mk.Window("decode", 0, 0, 200 * MS), compute_intervals(), sockets=[0])
    assert record["per_socket"][0]["ghz_effective"] is None
    assert any(
        w["code"] == "calibration_missing" and "per_socket.0.ghz_effective" in w["fields"]
        for w in record["warnings"]
    )


def test_byte_factors_are_the_documented_constants() -> None:
    assert (mk.DDR_CAS_BYTES, mk.HBM_CAS_BYTES, mk.UPI_FLIT_BYTES) == (64, 32, 64 / 9)
    for name in ("ddr_cas_bytes", "hbm_cas_bytes", "upi_flit_bytes"):
        assert mk.default_calibration()[name]["source"]
    assert "unverified" in mk.UPI_FLIT_BYTES_SOURCE
    assert mk.default_calibration()["ref_ghz"]["value"] is None


def test_topology_socket_without_rows_is_none_with_a_warning() -> None:
    rows = [r for r in compute_intervals() if r.socket == 0]
    record = mk.derive_window(mk.Window("decode", 1, 0, 200 * MS), rows, sockets=[0, 1])
    assert record["per_socket"][1]["cycles"] is None and record["total"]["cycles"] is None
    assert any(w["code"] == "socket_missing" for w in record["warnings"])


# --------------------------------------------------------------------------------------------------
# Markers
# --------------------------------------------------------------------------------------------------


def test_markers_build_load_idle_prefill_decode_windows(tmp_path: Path) -> None:
    write_markers(
        tmp_path,
        [
            ("load_start", 100, None),
            ("load_end", 200, None),
            ("prewarm_start", 210, None),
            ("prewarm_end", 300, None),
            *request_markers(0, 0, (350e-9, 360e-9, 400e-9, 450e-9)),
            *request_markers(1, 0, (500e-9, 510e-9, 600e-9, 600e-9)),
        ],
    )
    result = mk.load_phase_windows(tmp_path)
    assert result.warnings == []
    assert result.load == mk.Window("load", None, 100, 200)
    assert result.of_request(0) == {
        "idle": mk.Window("idle", 0, 300, 350),
        "prefill": mk.Window("prefill", 0, 360, 400),
        "decode": mk.Window("decode", 0, 400, 450),
    }
    assert result.of_request(1)["idle"] == mk.Window("idle", 1, 450, 500)
    assert result.of_request(1)["decode"].duration_ns == 0  # one output token: kept, empty
    assert result.clock is not None
    assert result.windows[0].to_dict(result.clock)["start_realtime_ns"] == (
        1_800_000_000_000_000_000 + 99
    )


def test_malformed_marker_lines_are_skipped_with_warnings(tmp_path: Path) -> None:
    good = [
        {"name": "load_start", "t_ns": 1, "request_index": None},
        {"name": "load_end", "t_ns": 2, "request_index": None},
        {"name": "prefill_start", "t_ns": 10, "request_index": 0},
        {"name": "first_token", "t_ns": 20, "request_index": 0},
    ]
    bad = [
        "{not json",
        json.dumps([1, 2]),
        json.dumps({"name": "load_start", "t_ns": 1}),
        json.dumps({"name": "teleport", "t_ns": 1, "request_index": None}),
        json.dumps({"name": "load_end", "t_ns": 5, "request_index": 0}),
        json.dumps({"name": "decode_end", "t_ns": True, "request_index": 0}),
        json.dumps({"name": "decode_end", "t_ns": -3, "request_index": 0}),
        json.dumps({"name": "first_token", "t_ns": 30, "request_index": None}),
    ]
    text = "\n".join([json.dumps(good[0]), *bad, *(json.dumps(m) for m in good[1:])]) + "\n\n"
    (tmp_path / "markers.jsonl").write_text(text, encoding="utf-8")
    markers, notes = mk.read_markers(tmp_path / "markers.jsonl")
    assert markers == good
    assert [n["code"] for n in notes] == ["marker_malformed"] * len(bad)
    assert [n["message"].split(":")[0] for n in notes] == [f"line {i}" for i in range(2, 10)]
    result = mk.load_phase_windows(tmp_path)  # no clock.json here
    assert any(w["code"] == "clock_unavailable" for w in result.warnings)
    assert result.of_request(0) == {"prefill": mk.Window("prefill", 0, 10, 20)}
    missing = [w["message"] for w in result.warnings if w["code"] == "window_missing"]
    assert any("decode window of request 0" in m for m in missing)
    assert any("idle window of request 0" in m for m in missing)


def test_duplicate_and_out_of_order_markers() -> None:
    markers = [
        {"name": "load_start", "t_ns": 50, "request_index": None},
        {"name": "load_end", "t_ns": 40, "request_index": None},
        {"name": "prefill_start", "t_ns": 100, "request_index": 3},
        {"name": "prefill_start", "t_ns": 999, "request_index": 3},
        {"name": "first_token", "t_ns": 150, "request_index": 3},
    ]
    result = mk.phase_windows(markers)
    codes = [w["code"] for w in result.warnings]
    assert "marker_duplicate" in codes and "window_order" in codes
    assert result.load is None
    assert result.of_request(3)["prefill"] == mk.Window("prefill", 3, 100, 150)


def test_missing_markers_file(tmp_path: Path) -> None:
    result = mk.load_phase_windows(tmp_path)
    assert result.windows == []
    assert {w["code"] for w in result.warnings} >= {"markers_unavailable", "clock_unavailable"}


# --------------------------------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------------------------------


def test_probe_resolves_events_and_picks_sudo() -> None:
    runner = FakeRunner(FakeClock())
    probe = pf.probe_perf(runner, xeon_max=True)
    assert probe.available and probe.prefix == ("sudo", "-n") and probe.perf == PERF
    assert ",".join(probe.raw_events("mem")) == MEM_ARG
    assert ",".join(probe.raw_events("compute")) == COMPUTE_ARG
    llc = next(e for e in probe.events["compute"] if e.name == "llc_misses")
    assert not llc.available and "not in `perf list`" in (llc.reason or "")
    amx = next(e for e in probe.events["compute"] if e.name == "amx_busy")
    assert amx.encoding == "cpu/event=0xb7,period=2000003,umask=0x2/"
    assert probe.warnings == []  # the encoding matches AMX_BUSY_EXPECTED
    assert [PERF, "stat", "-a", "-x,", "-e", MEM_ARG, "--", "true"] in runner.runs
    assert [*SUDO, PERF, "stat", "-a", "-x,", "-e", MEM_ARG, "--", "true"] in runner.runs
    assert probe.unavailable() == {"llc_misses": llc.reason}


def test_probe_without_perf_or_permission() -> None:
    missing = pf.probe_perf(FakeRunner(FakeClock(), perf=None))
    assert not missing.available and "not found" in (missing.reason or "")

    def denied(prefix, events):
        return (1, "sudo: a password is required") if prefix else (255, DENIED)

    probe = pf.probe_perf(FakeRunner(FakeClock(), stat=denied))
    assert not probe.available
    assert "password is required" in probe.reason and "Access to performance" in probe.reason
    assert all(e.available for e in probe.events["mem"])  # a permission problem, not an event one
    assert set(probe.unavailable()) == {e.name for g in pf.GROUPS.values() for e in g}


def test_probe_isolates_a_refused_event_and_not_supported() -> None:
    def picky(prefix, events):
        if "unc_upi_txl_flits.all_data" in events:
            return 129, 'event syntax error: "unc_upi_txl_flits.all_data"'
        if "hbm_cas_wr" in ",".join(events):
            return 0, "<not supported>,,hbm_cas_wr,0,100.00,,"
        return 0, ""

    probe = pf.probe_perf(FakeRunner(FakeClock(), stat=picky), sudo=False)
    assert probe.available and probe.prefix == ()
    status = {e.name: e for e in probe.events["mem"]}
    assert not status["upi_tx_flits"].available
    assert "event syntax error" in status["upi_tx_flits"].reason
    assert not status["hbm_cas_wr"].available and "<not supported>" in status["hbm_cas_wr"].reason
    assert status["ddr_cas_rd"].available and status["upi_rx_flits"].available


def test_missing_pmu_and_amx_fallback_only_on_xeon_max() -> None:
    no_amx_list = fixture("perf-list-details.txt").replace("exe.amx_busy", "exe.other")
    pmus = [p for p in PMUS if not p.startswith("uncore_type_14")]
    probe = pf.probe_perf(FakeRunner(FakeClock(), perf_list=no_amx_list, pmus=pmus), xeon_max=True)
    status = {e.name: e for e in probe.events["mem"]}
    assert not status["hbm_cas_rd"].available and "uncore_type_14" in status["hbm_cas_rd"].reason
    amx = next(e for e in probe.events["compute"] if e.name == "amx_busy")
    assert amx.available and amx.raw == pf.AMX_BUSY_FALLBACK and "V-PERF-1" in amx.reason
    other = pf.probe_perf(FakeRunner(FakeClock(), perf_list=no_amx_list), xeon_max=False)
    amx = next(e for e in other.events["compute"] if e.name == "amx_busy")
    assert not amx.available and amx.raw is None


def test_amx_encoding_mismatch_is_warned() -> None:
    odd = fixture("perf-list-details.txt").replace("umask=0x2", "umask=0x4")
    probe = pf.probe_perf(FakeRunner(FakeClock(), perf_list=odd))
    assert [w["code"] for w in probe.warnings] == ["event_encoding_mismatch"]


# --------------------------------------------------------------------------------------------------
# The monitor: group switching, alignment, files, windows
# --------------------------------------------------------------------------------------------------


def test_group_switching_and_sliced_windows(tmp_path: Path) -> None:
    clock = FakeClock()
    runner = FakeRunner(clock)
    monitor = pf.PerfMonitor(runner, clock=clock, sleep=clock.sleep)
    assert isinstance(monitor, Monitor)
    monitor.start(context(tmp_path))

    monitor.on_process(4242)  # load session: MEM, no wait
    load_spawn = clock.now
    clock.advance(0.5)
    monitor.on_ready(0, None)  # warm-up: stop the load session, start nothing
    r0 = clock.now
    clock.advance(0.1)
    monitor.on_ready(1, "mem")
    clock.advance(0.5)
    monitor.on_ready(2, "compute")
    clock.advance(0.75)
    monitor.on_ready(3, "none")
    r3 = clock.now
    clock.advance(0.3)

    assert runner.spawned == [command(MEM_ARG), command(MEM_ARG), command(COMPUTE_ARG)]
    for argv in runner.spawned:
        assert not any(
            a in ("-C", "--cpu") or re.fullmatch(r"S?\d+", a) for a in argv[:-1] if a != "200"
        )  # no node or CPU literal
    load, mem, compute = monitor.sessions
    assert [s.request_index for s in monitor.sessions] == [None, 1, 2]
    assert all(h.interrupted_at is not None for h in runner.handles)
    # Each session stopped only after a row ending after the stop request had arrived.
    assert load.handle.interrupted_at >= load.spawn_ns + STARTUP_NS + 600 * MS
    t_load = load_spawn + STARTUP_NS
    t_mem, t_compute = mem.spawn_ns + STARTUP_NS, compute.spawn_ns + STARTUP_NS

    write_markers(
        tmp_path,
        [
            ("load_start", t_load + 20 * MS, None),
            ("load_end", t_load + 370 * MS, None),
            ("prewarm_start", t_load + 380 * MS, None),
            ("prewarm_end", t_load + 390 * MS, None),
            *request_markers(0, r0, (0.001, 0.002, 0.003, 0.004)),
            *request_markers(1, t_mem, (0.25, 0.3, 0.5, 0.7)),
            *request_markers(2, t_compute, (0.25, 0.3, 0.7, 0.95)),
            *request_markers(3, r3, (0.001, 0.002, 0.1, 0.2)),
        ],
    )
    result = monitor.stop()

    perf = result.summary["perf"]
    assert perf["available"] is True
    assert ",".join(perf["groups"]["mem"]) == MEM_ARG
    assert ",".join(perf["groups"]["compute"]) == COMPUTE_ARG
    assert perf["alignment"] == {"method": "row_arrival", "skew_ns": STARTUP_NS}
    assert [s["t0_ns"] for s in perf["sessions"]] == [t_load, t_mem, t_compute]
    assert perf["min_running_pct"] == 75.0
    assert perf["command_prefix"] == SUDO
    assert perf["windows_file"] == "perf/windows.json"
    codes = {w["code"] for w in perf["warnings"]}
    assert {"multiplexed", "event_unavailable"} <= codes
    assert "perf_tail_uncovered" not in codes and "perf_start_unconfirmed" not in codes
    assert any(t.startswith("event_unavailable: compute: cache-misses") for t in result.warnings)

    assert sorted(str(p) for p in result.files) == [
        "perf/compute-2.raw.txt.gz",
        "perf/compute.csv.gz",
        "perf/mem-1.raw.txt.gz",
        "perf/mem-load.raw.txt.gz",
        "perf/mem.csv.gz",
        "perf/windows.json",
    ]
    raw = gunzip(tmp_path / "perf" / "compute-2.raw.txt.gz")
    assert raw == fixture("compute-2s.csv")  # unmodified perf output, every row
    series = gunzip(tmp_path / "perf" / "compute.csv.gz").splitlines()
    assert series[0] == ",".join(pf.SERIES_COLUMNS)
    assert series[1] == f"{t_compute},{t_compute + 200 * MS},2,0,amx_busy,EXE.AMX_BUSY,0.0,,100.0"
    mem_series = gunzip(tmp_path / "perf" / "mem.csv.gz").splitlines()
    assert {line.split(",")[2] for line in mem_series[1:]} == {"", "1"}  # load rows: no request

    windows = json.loads((tmp_path / "perf" / "windows.json").read_text())
    by = {(w["phase"], w["request_index"]): w for w in windows["windows"]}
    assert windows["calibration"]["hbm_cas_bytes"]["value"] == 32

    prefill = by[("prefill", 2)]
    s0, s1 = prefill["per_socket"]
    assert prefill["perf_group"] == "compute"
    assert (s0["socket"], s1["socket"]) == (0, 1)
    assert (s0["cycles"], s1["cycles"]) == pytest.approx((600, 6000))
    assert (s0["amx_busy_cycles"], s1["amx_busy_cycles"]) == pytest.approx((20, 20))
    assert s0["llc_misses"] is None and s0["ddr_read_bytes"] is None
    decode = by[("decode", 2)]
    assert [s["cycles"] for s in decode["per_socket"]] == pytest.approx([575, 5750])
    assert decode["total"]["amx_busy_cycles"] == pytest.approx(30)

    mem_prefill = by[("prefill", 1)]["per_socket"][0]
    assert mem_prefill["ddr_cas_rd"] == pytest.approx(2500)
    assert mem_prefill["ddr_read_bytes"] == 2500 * 64
    assert mem_prefill["hbm_read_bytes"] == 4000 * 32
    assert mem_prefill["ddr_read_gbps"] == pytest.approx(2500 * 64 / 0.2 / 1e9)
    assert mem_prefill["upi_rx_bytes"] == round(900 * 64 / 9)
    assert mem_prefill["cycles"] is None
    assert by[("decode", 1)]["per_socket"][0]["ddr_cas_rd"] == pytest.approx(3500)

    load_window = by[("load", None)]
    assert load_window["perf_group"] == "mem"
    assert load_window["per_socket"][0]["ddr_cas_rd"] == pytest.approx(1000 * 0.9 + 2000 * 0.85)
    assert load_window["cover"]["ddr_cas_rd"] == 1.0

    none_request = by[("prefill", 3)]
    assert none_request["perf_group"] == "none"
    assert all(s["cycles"] is None and s["ddr_cas_rd"] is None for s in none_request["per_socket"])
    assert by[("prefill", 0)]["perf_group"] is None


def test_permission_denied_gives_none_fields_with_the_reason(tmp_path: Path) -> None:
    clock = FakeClock()

    def denied(prefix, events):
        return (1, "sudo: a password is required") if prefix else (255, DENIED)

    runner = FakeRunner(clock, stat=denied)
    monitor = pf.PerfMonitor(runner, clock=clock, sleep=clock.sleep)
    monitor.start(context(tmp_path))
    monitor.on_process(1)
    for k, group in enumerate((None, "mem", "compute", "none")):
        monitor.on_ready(k, group)
    write_markers(
        tmp_path,
        [
            ("load_start", 10, None),
            ("load_end", 20, None),
            ("prewarm_start", 30, None),
            ("prewarm_end", 40, None),
            *request_markers(0, 0, (50e-9, 60e-9, 70e-9, 80e-9)),
        ],
    )
    result = monitor.stop()
    assert runner.spawned == []
    perf = result.summary["perf"]
    assert perf["available"] is False and perf["groups"] is None
    assert "password is required" in perf["reason"]
    assert perf["alignment"] is None and perf["min_running_pct"] is None
    assert result.warnings[0].startswith("perf_unavailable: perf cannot count system-wide")
    assert [str(p) for p in result.files] == ["perf/windows.json"]
    windows = json.loads((tmp_path / "perf" / "windows.json").read_text())["windows"]
    for window in windows:
        for socket in window["per_socket"]:
            assert all(socket[f] is None for f in ("cycles", "ddr_read_bytes", "amx_busy_cycles"))
        reasons = [w for w in window["warnings"] if w["code"] == "event_unavailable"]
        assert reasons and reasons[0]["message"].startswith("perf unavailable: ")


def test_this_machine_without_perf_reports_a_reason(tmp_path: Path) -> None:
    """The real runner: on macOS (no perf) the probe is unavailable with a reason; on Linux it
    depends on the machine, so only the shape is checked."""
    probe = pf.probe_perf(pf.SubprocessRunner(), timeout_s=10)
    assert isinstance(probe, pf.PerfProbe)
    assert probe.available or probe.reason


def test_perf_exiting_at_start_is_warned(tmp_path: Path) -> None:
    clock = FakeClock()
    runner = FakeRunner(clock, spawn_fails="sudo: a password is required")
    monitor = pf.PerfMonitor(runner, clock=clock, sleep=clock.sleep, load_group=None)
    monitor.start(context(tmp_path))
    monitor.on_ready(0, "compute")
    result = monitor.stop()
    codes = [w["code"] for w in result.summary["perf"]["warnings"]]
    assert "perf_start_failed" in codes and "perf_no_data" in codes
    assert "markers_unavailable" in codes  # no markers.jsonl in this run directory


def test_tail_not_covered_is_warned(tmp_path: Path) -> None:
    clock = FakeClock()
    runner = FakeRunner(clock)
    monitor = pf.PerfMonitor(runner, clock=clock, sleep=clock.sleep, load_group=None)
    monitor.start(context(tmp_path))
    monitor.on_ready(1, "mem")
    clock.advance(5.0)  # longer than the 1 s of rows the fake has
    monitor.on_ready(2, "none")
    assert any(n["code"] == "perf_tail_uncovered" for n in monitor.sessions[0].notes)


def test_interval_outside_the_brief_range_is_warned(tmp_path: Path) -> None:
    clock = FakeClock()
    monitor = pf.PerfMonitor(FakeRunner(clock), clock=clock, sleep=clock.sleep)
    monitor.start(context(tmp_path, interval_ms=50))
    assert any(w["code"] == "perf_interval" for w in monitor.warning_records)


# --------------------------------------------------------------------------------------------------
# Idle baseline
# --------------------------------------------------------------------------------------------------


def test_idle_baseline_records_each_group(tmp_path: Path) -> None:
    clock = FakeClock()
    runner = FakeRunner(clock, exits_by_itself=True)
    probe = pf.probe_perf(runner)
    result = pf.record_idle_baseline(
        tmp_path / "idle", runner=runner, probe=probe, sockets=topology().sockets, clock=clock
    )
    tail = ["--", "sleep", "10"]
    assert runner.spawned == [command(MEM_ARG, 1000) + tail, command(COMPUTE_ARG, 1000) + tail]
    names = sorted(p.name for p in result.files)
    assert names == [
        "perf-compute.csv.gz",
        "perf-compute.raw.txt.gz",
        "perf-mem.csv.gz",
        "perf-mem.raw.txt.gz",
    ]
    windows = result.summary["perf"]["windows"]
    mem = windows["mem"]["window"]
    assert mem["phase"] == "idle" and mem["duration_s"] == pytest.approx(1.0)
    assert mem["per_socket"][0]["power_pkg_w"] == pytest.approx(100.0)
    assert mem["per_socket"][1]["power_dram_w"] == pytest.approx(17.5)
    assert windows["compute"]["window"]["per_socket"][0]["cycles"] == pytest.approx(1500)
    assert windows["compute"]["alignment"]["skew_ns"] == STARTUP_NS
    with pytest.raises(ValueError):
        pf.record_idle_baseline(tmp_path / "short", runner=runner, probe=probe, duration_s=5)


def test_idle_baseline_without_perf(tmp_path: Path) -> None:
    result = pf.record_idle_baseline(tmp_path, runner=FakeRunner(FakeClock(), perf=None))
    assert result.summary["perf"]["available"] is False and result.files == []
    assert result.warnings[0]["code"] == "perf_unavailable"


FAKE_PERF = """
import signal, sys, time
stop = False
def interrupted(*_):
    global stop
    stop = True
signal.signal(signal.SIGINT, interrupted)
start, i = time.monotonic(), 0
while not stop:
    i += 1
    while time.monotonic() < start + i * 0.05 and not stop:
        time.sleep(0.002)
    if stop:
        break
    stamp = time.monotonic() - start
    for socket in (0, 1):
        print(f"{stamp:.9f},S{socket},56,{100 * i},,cycles,50000000,100.00,,", file=sys.stderr,
              flush=True)
"""


def test_real_subprocess_runner_reads_rows_and_stops_on_sigint(tmp_path: Path) -> None:
    """The real runner end to end, with a stand-in for perf (a Python script printing perf rows
    every 50 ms on stderr until SIGINT): pipe reader, arrival stamps, alignment, stop."""
    import sys
    import time

    script = tmp_path / "fake_perf.py"
    script.write_text(FAKE_PERF, encoding="utf-8")
    cycles = pf.EventStatus("compute", "cycles", "cycles", "cycles", True)
    probe = pf.PerfProbe(True, None, str(script), (sys.executable, "-I"), {"compute": [cycles]})
    monitor = pf.PerfMonitor(probe=probe, load_group=None)
    monitor.start(context(tmp_path, interval_ms=100))
    monitor.on_ready(0, "compute")  # returns once the first row arrived
    time.sleep(0.2)
    monitor.on_ready(1, None)
    result = monitor.stop()
    (session,) = monitor.sessions
    assert session.argv[:3] == [sys.executable, "-I", str(script)]
    assert session.exit_code == 0 and session.stop_ns is not None
    assert session.alignment["method"] == "row_arrival"
    assert 0 <= session.alignment["skew_ns"] < 5_000_000_000
    rows = [r for r in session.intervals if r.socket == 0]
    assert len(rows) >= 4
    assert all(a.t_end_ns == b.t_start_ns for a, b in zip(rows, rows[1:], strict=False))
    assert result.summary["perf"]["sessions"][0]["exit_code"] == 0


# --------------------------------------------------------------------------------------------------
# Review fixes R-3: not-counted rows (F12), partial cover (F13), shared intervals (F6)
# --------------------------------------------------------------------------------------------------


def test_not_counted_rows_are_missing_values_not_multiplexing(tmp_path: Path) -> None:
    """F12: `compute-not-counted.csv` has one `<not counted>` row (S0 instructions, 0.2-0.4 s,
    perf prints 0.00 %) and no multiplexed row."""
    clock = FakeClock()
    outputs = {"mem": fixture("mem-2s.csv"), "compute": fixture("compute-not-counted.csv")}
    runner = FakeRunner(clock, outputs=outputs)
    monitor = pf.PerfMonitor(runner, clock=clock, sleep=clock.sleep)
    monitor.start(context(tmp_path))
    monitor.on_ready(0, "compute")
    clock.advance(0.5)
    monitor.on_ready(1, "none")
    (session,) = monitor.sessions
    t0 = session.spawn_ns + STARTUP_NS
    write_markers(tmp_path, request_markers(0, t0, (0.1, 0.25, 0.3, 0.45)))
    result = monitor.stop()

    perf = result.summary["perf"]
    assert perf["min_running_pct"] == 100.0  # the 0.00 of the not-counted row is not a ratio
    records = [w for w in perf["warnings"] if w["code"] == "event_not_counted"]
    assert len(records) == 1 and "instructions" in records[0]["message"]
    assert records[0]["fields"] == ["perf.events.compute.instructions", "perf.min_running_pct"]
    assert "multiplexed" not in {w["code"] for w in perf["warnings"]}
    series = gunzip(tmp_path / "perf" / "compute.csv.gz").splitlines()
    row = f"{t0 + 200 * MS},{t0 + 400 * MS},0,0,instructions,instructions,,,0.0"
    assert row in series  # value empty (never 0); running_pct as perf printed it

    windows = json.loads((tmp_path / "perf" / "windows.json").read_text())["windows"]
    by = {(w["phase"], w["request_index"]): w for w in windows}
    prefill, decode = by[("prefill", 0)], by[("decode", 0)]
    assert prefill["per_socket"][0]["instructions"] is None  # inside the not-counted interval
    assert decode["per_socket"][0]["instructions"] is None  # partly inside: no partial sum
    assert prefill["per_socket"][1]["instructions"] == pytest.approx(2000 * 0.25)
    assert prefill["min_running_pct"] == 100.0
    texts = {w["code"]: w for w in decode["warnings"]}
    assert "per_socket.0.instructions" in texts["event_not_counted"]["fields"]
    assert "part of the window" in texts["event_not_counted"]["message"]


def test_partly_covered_window_is_null_with_the_cover_fraction() -> None:
    """F13: a window that perf covered only partly gives no value (it used to keep the partial
    sum and divide it by the full window length)."""
    window = mk.Window("decode", 2, 900 * MS, 1_100 * MS)  # the series ends at 1.0 s
    record = mk.derive_window(window, compute_intervals(), sockets=[0, 1], group="compute")
    s0 = record["per_socket"][0]
    assert s0["cycles"] is None and s0["ipc"] is None and s0["power_pkg_w"] is None
    assert record["total"]["cycles"] is None
    assert record["cover"]["cycles"] == pytest.approx(0.5)
    partial = [w for w in record["warnings"] if w["code"] == "perf_partial_cover"]
    assert partial and "0.5000" in partial[0]["message"]
    assert "per_socket.0.cycles" in partial[0]["fields"]
    assert any("per_socket.1.amx_busy_cycles" in w["fields"] for w in partial)
    assert record["shared_fraction"]["per_socket"][0]["cycles"] is None


def test_shared_intervals_and_windows_below_resolution_are_reported() -> None:
    """F6: prefill [0.3, 0.35] s lies inside the 200 ms interval [0.2, 0.4] that decode
    [0.35, 0.7] also overlaps. Values are kept; the fractions and warnings say what is shared."""
    prefill = mk.Window("prefill", 2, 300 * MS, 350 * MS)
    decode = mk.Window("decode", 2, 350 * MS, 700 * MS)
    rows = compute_intervals()
    pre = mk.derive_window(prefill, rows, sockets=[0, 1], others=[prefill, decode])
    dec = mk.derive_window(decode, rows, sockets=[0, 1], others=[prefill, decode])
    # socket 0 cycles per interval: 100, 200, 300, 400, 500 ([0, 0.2], [0.2, 0.4], ...)
    assert pre["per_socket"][0]["cycles"] == pytest.approx(200 * 0.25)
    assert pre["shared_fraction"]["per_socket"][0]["cycles"] == 1.0
    assert dec["per_socket"][0]["cycles"] == pytest.approx(200 * 0.25 + 300 + 400 * 0.5)
    assert dec["shared_fraction"]["per_socket"][0]["cycles"] == pytest.approx(50 / 550)
    # socket 1 cycles: 1000, 2000, 3000, ...; total = Σ shared / Σ value
    assert dec["shared_fraction"]["total"]["cycles"] == pytest.approx((50 + 500) / (550 + 5500))
    # a value of 0 has fraction 0: socket 0 AMX is 0 in [0.2, 0.4]
    assert pre["per_socket"][0]["amx_busy_cycles"] == 0
    assert pre["shared_fraction"]["per_socket"][0]["amx_busy_cycles"] == 0.0
    codes = {w["code"]: w["fields"] for w in pre["warnings"]}
    assert "total.cycles" in codes["window_below_resolution"]
    assert "per_socket.0.cycles" in codes["window_shared_interval"]
    assert "per_socket.0.amx_busy_cycles" not in codes["window_shared_interval"]
    assert "window_below_resolution" not in {w["code"] for w in dec["warnings"]}
    alone = mk.derive_window(decode, rows, sockets=[0, 1])  # no other window: nothing shared
    assert alone["shared_fraction"]["total"]["cycles"] == 0.0
    assert "window_shared_interval" not in {w["code"] for w in alone["warnings"]}


def test_slice_keeps_exclusive_and_shared_parts_apart() -> None:
    cycles0 = [r for r in compute_intervals() if r.socket == 0 and r.event == "cycles"]
    piece = mk.slice_intervals(cycles0, 300 * MS, 700 * MS, [(100 * MS, 350 * MS)])
    assert piece.value == pytest.approx(100 + 300 + 200)
    assert piece.shared_value == pytest.approx(100)  # [0.2, 0.4] overlaps the other window
    assert piece.exclusive_value == pytest.approx(500) and piece.longest_interval_ns == 200 * MS
    inside = mk.slice_intervals(cycles0, 300 * MS, 350 * MS, [(100 * MS, 300 * MS)])
    assert inside.exclusive_value is None and inside.shared_fraction == 1.0


def test_perf_process_starts_in_its_own_session(monkeypatch) -> None:
    """`sudo` ignores a SIGINT sent from its own process group, so the perf child (sudo ... perf)
    must not share the harness's group: otherwise the stop times out and a root perf is left
    counting (CRESCO8, 2026-12-01)."""
    seen: dict[str, object] = {}

    class _Stub:
        stdout = None

        def __init__(self, argv, **kwargs) -> None:
            seen.update(kwargs)

        def poll(self):
            return 0

    monkeypatch.setattr(pf.subprocess, "Popen", _Stub)
    # _read() iterates stdout; give it nothing to read
    monkeypatch.setattr(pf._ProcessHandle, "_read", lambda self: None)
    pf._ProcessHandle(["sudo", "-n", "perf", "stat"], lambda: 0)
    assert seen.get("start_new_session") is True

