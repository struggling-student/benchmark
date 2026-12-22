"""I-2: the Phase 4 monitors wired into `execute_cell` (ADR-031 lifecycle, ADR-032 to ADR-034).

Every run here goes through the real store, control pipe and fake driver. Stand-in monitors record
the calls; the last tests run the real default set, which on macOS has no perf, no powercap and no
/proc and must degrade to `null` plus warnings.
"""

from __future__ import annotations

import gzip
import json
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from helpers import read_summary, run_fake

from bench.engines.fake import FakeEngine
from bench.monitor import MonitorContext, MonitorResult, warning_from_text
from bench.monitor.perf import PerfMonitor, PerfProbe
from bench.monitor.placement import PlacementMonitor
from bench.monitor.process import ProcessMonitor
from bench.monitor.rapl import RaplMonitor
from bench.monitor.sched import SchedMonitor
from bench.placement import resolve
from bench.store import MonitorSetup, default_monitors
from bench.topology import virtual
from bench.trace import read_trace

CYCLE = ("mem", "compute", "none")
GROUPS = [None, "mem", "compute", "none", "mem", "compute", "none"]  # W=1, R=6


class Recorder:
    """Records every lifecycle call into a shared list, with what the run directory holds at
    `stop()`."""

    def __init__(self, name: str, events: list[tuple[Any, ...]], *, perf: bool | None = None):
        self.name = name
        self.events = events
        self.ctx: MonitorContext | None = None
        self.ready_ns: dict[int, int] = {}
        self.at_stop: dict[str, Any] = {}
        if perf is not None:
            self.probe = SimpleNamespace(available=perf, reason=None if perf else "stand-in")

    def start(self, ctx: MonitorContext) -> None:
        self.ctx = ctx
        self.events.append((self.name, "start"))

    def on_process(self, pid: int) -> None:
        self.events.append((self.name, "on_process", pid))

    def on_ready(self, request_index: int, group: str | None) -> None:
        self.ready_ns[request_index] = time.monotonic_ns()
        self.events.append((self.name, "on_ready", request_index, group))

    def stop(self) -> MonitorResult:
        assert self.ctx is not None
        clock = self.ctx.run_dir / "clock.json"
        markers = self.ctx.run_dir / "markers.jsonl"
        self.at_stop = {
            "clock_end": json.loads(clock.read_text())["end"] if clock.exists() else None,
            "decode_ends": markers.read_text().count('"decode_end"') if markers.exists() else 0,
        }
        self.events.append((self.name, "stop"))
        return MonitorResult(self.name)


class DoneRecorder(Recorder):
    """A recorder with the optional `on_done` hook (ADR-034)."""

    def on_done(self, requests_done: int) -> None:
        self.events.append((self.name, "on_done", requests_done))


def _calls(events: list[tuple[Any, ...]], name: str) -> list[tuple[Any, ...]]:
    return [event[1:] for event in events if event[0] == name]


def _codes(summary: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for item in summary["warnings"]:
        out.setdefault(item["code"], []).append(item)
    return out


def _assert_structured(warnings: list[Any]) -> None:
    for item in warnings:
        assert isinstance(item, dict) and set(item) == {"code", "message", "fields"}, item
        assert isinstance(item["code"], str) and isinstance(item["message"], str)
        assert isinstance(item["fields"], list) and all(isinstance(f, str) for f in item["fields"])


# --- lifecycle ------------------------------------------------------------------------------------


def test_lifecycle_order_through_the_real_driver(tmp_path: Path) -> None:
    events: list[tuple[Any, ...]] = []
    perf = DoneRecorder("perf", events, perf=True)
    other = Recorder("other", events)  # no on_done: must not be called, must not fail
    result = run_fake(tmp_path, perf_cycle=CYCLE, monitors=[perf, other])
    assert result.status == "valid", result.reasons

    calls = _calls(events, "perf")
    assert calls[0] == ("start",)
    assert calls[1][0] == "on_process" and calls[1][1] > 0
    ready = [c for c in calls if c[0] == "on_ready"]
    assert [(c[1], c[2]) for c in ready] == list(enumerate(GROUPS))  # warm-up: group None
    assert calls[2 : 2 + len(ready)] == ready
    assert calls[-2:] == [("on_done", 7), ("stop",)]
    assert [c[0] for c in _calls(events, "other")] == (
        ["start", "on_process"] + ["on_ready"] * 7 + ["stop"]
    )
    # every start before the launch, every stop after the driver exited with complete files
    assert events.index(("perf", "start")) < events.index(("other", "start"))
    assert max(i for i, e in enumerate(events) if e[1] == "start") < min(
        i for i, e in enumerate(events) if e[1] == "on_process"
    )
    assert perf.at_stop == {"clock_end": perf.at_stop["clock_end"], "decode_ends": 7}
    assert perf.at_stop["clock_end"] is not None

    # on_ready k ran before `go k`: before the driver's request_start of k (same clock)
    starts = {
        m["request_index"]: m["t_ns"]
        for m in read_trace(result.run_dir).markers
        if m["name"] == "request_start"
    }
    assert all(perf.ready_ns[k] < starts[k] for k in range(7))

    # the context: output dirs as results-format lays them out, protocol of the run
    assert perf.ctx is not None and other.ctx is not None
    assert perf.ctx.output_dir == result.run_dir / "perf" and perf.ctx.output_dir.is_dir()
    assert other.ctx.output_dir == result.run_dir / "other"
    assert perf.ctx.perf_cycle == CYCLE and perf.ctx.interval_ms == 200
    assert (perf.ctx.warmup_requests, perf.ctx.measured_requests) == (1, 6)
    assert perf.ctx.run_id == result.run_id and perf.ctx.placement.tier == "ddr"

    record = yaml.safe_load((result.run_dir / "run.yaml").read_text())
    assert record["protocol"]["perf_cycle"] == list(CYCLE)  # perf "available": kept
    assert [r["perf_group"] for r in read_trace(result.run_dir).requests] == GROUPS


def test_without_a_control_pipe_there_is_no_ready_or_done(tmp_path: Path) -> None:
    events: list[tuple[Any, ...]] = []
    result = run_fake(tmp_path, use_control_pipe=False, monitors=[DoneRecorder("x", events)])
    assert result.status == "valid", result.reasons
    assert [c[0] for c in _calls(events, "x")] == ["start", "on_process", "stop"]


@pytest.mark.parametrize("mode", ["crash", "error"])
def test_stop_runs_after_a_driver_failure(tmp_path: Path, mode: str) -> None:
    events: list[tuple[Any, ...]] = []
    recorder = DoneRecorder("perf", events, perf=True)
    result = run_fake(
        tmp_path,
        perf_cycle=CYCLE,
        options={"BENCH_FAKE_FAIL": mode, "BENCH_FAKE_FAIL_REQUEST": "3"},
        monitors=[recorder],
    )
    assert result.status == "invalid"
    names = [c[0] for c in _calls(events, "perf")]
    assert names[:2] == ["start", "on_process"] and names[-1] == "stop"
    assert names.count("stop") == 1 and "on_done" not in names
    assert recorder.at_stop["decode_ends"] == 3  # what the driver wrote before it failed


def test_stop_runs_after_a_harness_timeout(tmp_path: Path) -> None:
    events: list[tuple[Any, ...]] = []
    result = run_fake(
        tmp_path, prewarm_seconds=30, measured=1, timeout_s=0.5, monitors=[Recorder("x", events)]
    )
    assert result.status == "invalid" and "harness" in {r["check"] for r in result.reasons}
    assert [c[0] for c in _calls(events, "x")][-1] == "stop"


def test_no_monitor_is_started_when_the_run_fails_before_launch(tmp_path: Path) -> None:
    events: list[tuple[Any, ...]] = []

    class FailingPrepare(FakeEngine):
        def prepare_cell(self, plan: Any, paths: Any) -> None:
            raise RuntimeError("prepare failed")

    result = run_fake(tmp_path, engine_class=FailingPrepare, monitors=[Recorder("x", events)])
    assert result.status == "invalid"
    assert events == []
    summary = read_summary(result)
    (record,) = summary["monitors"]
    assert record["files"] == [] and "not started" in record["errors"][0]


# --- failing monitors -----------------------------------------------------------------------------


class Raising(Recorder):
    def __init__(self, name: str, events: list[tuple[Any, ...]], hook: str):
        super().__init__(name, events)
        self.hook = hook

    def _maybe(self, hook: str) -> None:
        if hook == self.hook:
            raise ValueError(f"{self.name} broke in {hook}")

    def start(self, ctx: MonitorContext) -> None:
        super().start(ctx)
        self._maybe("start")

    def on_process(self, pid: int) -> None:
        super().on_process(pid)
        self._maybe("on_process")

    def on_ready(self, request_index: int, group: str | None) -> None:
        super().on_ready(request_index, group)
        self._maybe("on_ready")

    def on_done(self, requests_done: int) -> None:
        self.events.append((self.name, "on_done", requests_done))
        self._maybe("on_done")

    def stop(self) -> MonitorResult:
        result = super().stop()
        self._maybe("stop")
        return result


def test_a_raising_monitor_does_not_kill_the_run(tmp_path: Path) -> None:
    events: list[tuple[Any, ...]] = []
    hooks = ("start", "on_process", "on_ready", "on_done", "stop")
    raisers = [Raising(f"r-{hook}", events, hook) for hook in hooks]
    healthy = DoneRecorder("healthy", events)
    result = run_fake(tmp_path, monitors=[*raisers, healthy])
    assert result.status == "valid", result.reasons

    # the healthy monitor saw the whole lifecycle
    healthy_calls = [c[0] for c in _calls(events, "healthy")]
    assert healthy_calls == ["start", "on_process"] + ["on_ready"] * 7 + ["on_done", "stop"]
    # a monitor whose start raised gets no further hook, but is still stopped
    assert [c[0] for c in _calls(events, "r-start")] == ["start", "stop"]
    # one that raises in on_ready keeps being called (each request), and is stopped
    assert [c[0] for c in _calls(events, "r-on_ready")].count("on_ready") == 7

    summary = read_summary(result)
    errors = _codes(summary)["monitor_error"]
    for hook in hooks:
        mine = [w for w in errors if w["message"].startswith(f"monitor r-{hook} raised")]
        assert len(mine) == 1, (hook, mine)  # reported once per monitor, hook and type
        assert "ValueError" in mine[0]["message"] and hook in mine[0]["message"]
    records = {r["name"]: r for r in summary["monitors"]}
    assert len(records["r-on_ready"]["errors"]) == 7  # every failure is kept per monitor
    assert records["healthy"]["errors"] == []
    _assert_structured(summary["warnings"])


def test_a_raising_factory_leaves_a_run_without_monitors(tmp_path: Path) -> None:
    def factory(setup: MonitorSetup) -> list[Any]:
        raise OSError("no monitors today")

    result = run_fake(tmp_path, perf_cycle=CYCLE, monitors=factory)
    assert result.status == "valid", result.reasons
    summary = read_summary(result)
    (error,) = _codes(summary)["monitor_error"]
    assert "OSError" in error["message"] and "perf" in error["fields"]
    record = yaml.safe_load((result.run_dir / "run.yaml").read_text())
    assert record["protocol"]["perf_cycle"] == ["none"]  # no perf monitor: no perf groups


def test_stop_returning_garbage_is_a_warning(tmp_path: Path) -> None:
    class Garbage(Recorder):
        def stop(self) -> Any:  # type: ignore[override]
            super().stop()
            return {"peak_rss_bytes": 1}

    result = run_fake(tmp_path, monitors=[Garbage("process", [])])
    summary = read_summary(result)
    assert result.status == "valid" and summary["peak_rss_bytes"] is None
    (error,) = _codes(summary)["monitor_error"]
    assert "not a MonitorResult" in error["message"] and error["fields"] == ["peak_rss_bytes"]


# --- perf availability decides perf_cycle (results-format §7.1) ----------------------------------


def test_perf_unavailable_gives_perf_cycle_none(tmp_path: Path) -> None:
    probe = PerfProbe(False, "stand-in: perf is not installed", None)
    result = run_fake(tmp_path, perf_cycle=CYCLE, monitors=[PerfMonitor(probe=probe)])
    assert result.status == "valid", result.reasons
    record = yaml.safe_load((result.run_dir / "run.yaml").read_text())
    assert record["protocol"]["perf_cycle"] == ["none"]
    assert "--perf-cycle" in record["command"]["argv"]
    assert record["command"]["argv"][record["command"]["argv"].index("--perf-cycle") + 1] == "none"
    (why,) = [w for w in record["warnings"] if w["fields"] == ["protocol.perf_cycle"]]
    assert why["code"] == "perf_unavailable" and "perf is not installed" in why["message"]
    requests = read_trace(result.run_dir).requests
    assert [r["perf_group"] for r in requests] == [None] + ["none"] * 6
    summary = read_summary(result)
    assert summary["perf"]["available"] is False
    assert summary["perf"]["reason"] == "stand-in: perf is not installed"


def test_no_perf_monitor_also_gives_perf_cycle_none(tmp_path: Path) -> None:
    result = run_fake(tmp_path, perf_cycle=CYCLE, monitors=[Recorder("other", [])])
    record = yaml.safe_load((result.run_dir / "run.yaml").read_text())
    assert record["protocol"]["perf_cycle"] == ["none"]
    (why,) = [w for w in record["warnings"] if w["fields"] == ["protocol.perf_cycle"]]
    assert "no perf monitor" in why["message"]


def test_a_cycle_that_is_already_none_gets_no_warning(tmp_path: Path) -> None:
    result = run_fake(tmp_path, monitors=())
    record = yaml.safe_load((result.run_dir / "run.yaml").read_text())
    assert not [w for w in record["warnings"] if w["fields"] == ["protocol.perf_cycle"]]


# --- results: warnings, summary fragments, files ------------------------------------------------


class Fragment(Recorder):
    """Writes a file and returns summary fragments and text warnings like the real monitors."""

    def __init__(self, name: str, summary: dict[str, Any], warnings: tuple[str, ...] = ()):
        super().__init__(name, [])
        self.summary = summary
        self.warnings = warnings
        self.files: tuple[Path, ...] = ()

    def stop(self) -> MonitorResult:
        super().stop()
        assert self.ctx is not None
        target = self.ctx.output_dir / f"{self.name}.csv.gz"
        with gzip.open(target, "wt") as handle:
            handle.write("t_ns\n")
        files = (target.relative_to(self.ctx.run_dir), *self.files)
        return MonitorResult(self.name, files, self.summary, self.warnings)


def test_warnings_are_structured(tmp_path: Path) -> None:
    monitor = Fragment(
        "rapl",
        {"power": {"available": False, "source": "powercap", "domains": []}},
        (
            "perf_unavailable: no perf here [perf, phases.decode.total]",
            "rapl_unavailable: /sys/class/powercap does not exist",
            "just text from a monitor",
            "perf_unknown_event: perf printed unrequested events: ['x', 'y']",
        ),
    )
    result = run_fake(tmp_path, monitors=[monitor])
    summary = read_summary(result)
    _assert_structured(summary["warnings"])
    codes = _codes(summary)
    assert codes["perf_unavailable"][0]["fields"] == ["perf", "phases.decode.total"]
    assert codes["perf_unavailable"][0]["message"] == "no perf here"
    assert codes["rapl_unavailable"][0] == {
        "code": "rapl_unavailable",
        "message": "/sys/class/powercap does not exist",
        "fields": [],
    }
    assert codes["monitor_warning"][0]["message"] == "just text from a monitor"
    assert codes["perf_unknown_event"][0]["fields"] == []  # a list in the message is not fields
    # power is null and no warning named it: the store names the field and the monitor's codes
    (null,) = codes["monitor_no_value"]
    assert null["fields"] == ["power"] and "rapl_unavailable" in null["message"]


def test_warning_from_text() -> None:
    assert warning_from_text("multiplexed: ran 50% [perf.min_running_pct]") == {
        "code": "multiplexed",
        "message": "ran 50%",
        "fields": ["perf.min_running_pct"],
    }
    assert warning_from_text("x: y [snapshots[].numastat_bytes, measured]")["fields"] == [
        "snapshots[].numastat_bytes",
        "measured",
    ]
    assert warning_from_text("Not A Code: text")["code"] == "monitor_warning"
    assert warning_from_text("code_only:")["code"] == "monitor_warning"
    assert warning_from_text("a: [x]") == {"code": "a", "message": "[x]", "fields": []}


def test_summary_fragments_are_merged(tmp_path: Path) -> None:
    perf = Fragment(
        "perf",
        {
            "perf": {
                "available": True,
                "groups": {"mem": ["ddr_cas_rd"]},
                "interval_ms": 200,
                "alignment": {"method": "row_arrival", "skew_ns": 5},
                "min_running_pct": 100.0,
                "sessions": [],  # an addition to results-format 1.0: kept
            }
        },
    )
    perf.probe = SimpleNamespace(available=True, reason=None)  # type: ignore[attr-defined]
    rapl = Fragment(
        "rapl",
        {
            "power": {
                "available": True,
                "source": "powercap",
                "domains": ["dram", "package"],
                "sockets": [0],
                "idle_baseline": "set by the monitor, replaced by the store",
                "notes": ["kept"],
            }
        },
    )
    process = Fragment(
        "process",
        {"peak_rss_bytes": 123, "process_tree": {"samples": 2, "processes": []}},
    )
    process.files = (Path("missing.txt"),)
    placement = Fragment("placement", {"rss_by_node_bytes": {"0": 4096}})
    sched = Fragment("sched", {"sched": {"requests": None}})
    rogue = Fragment("rogue", {"peak_rss_bytes": 999, "status": "valid", "extra": [1]})
    result = run_fake(
        tmp_path, perf_cycle=CYCLE, monitors=[sched, perf, rapl, process, placement, rogue]
    )
    assert result.status == "valid", result.reasons
    summary = read_summary(result)
    assert summary["perf"]["available"] is True and summary["perf"]["sessions"] == []
    assert summary["power"]["domains"] == ["dram", "package"]
    assert summary["power"]["notes"] == ["kept"] and summary["power"]["sockets"] == [0]
    assert summary["power"]["idle_baseline"] is None  # ad-hoc run: the store decides
    assert summary["peak_rss_bytes"] == 123  # the first monitor wins
    assert summary["process_tree"] == {"samples": 2, "processes": []}
    assert summary["rss_by_node_bytes"] == {"0": 4096}
    assert summary["extra"] == [1] and summary["status"] == "valid"
    codes = _codes(summary)
    conflicts = [w["message"] for w in codes["monitor_conflict"]]
    assert any("'peak_rss_bytes'" in m and "process" in m for m in conflicts)
    assert any("'status'" in m for m in conflicts)
    (missing,) = codes["monitor_file_missing"]
    assert "missing.txt" in missing["message"]
    assert "monitor_missing" not in codes and "monitor_no_value" not in codes
    files = {r["name"]: r["files"] for r in summary["monitors"]}
    assert files["perf"] == ["perf/perf.csv.gz"] and files["rapl"] == ["rapl.csv.gz"]
    assert files["process"] == ["process.csv.gz", "missing.txt"]
    assert (result.run_dir / "perf" / "perf.csv.gz").exists()
    assert (result.run_dir / "rogue" / "rogue.csv.gz").exists()  # unknown monitors: own dir
    row = (result.run_dir.parent / "index.csv").read_text().splitlines()[1]
    assert ",123," in row  # index.csv peak_rss_bytes
    # monitor files count towards size_bytes (written before summary.json)
    assert summary["size_bytes"] > 0


def test_the_placement_monitors_file_is_never_replaced(tmp_path: Path) -> None:
    class Placement(Recorder):
        def stop(self) -> MonitorResult:
            super().stop()
            assert self.ctx is not None
            path = self.ctx.output_dir / "placement.json"
            path.write_text(json.dumps({"schema_version": "1.0", "from": "monitor"}))
            return MonitorResult(self.name, (Path("placement.json"),), {"rss_by_node_bytes": None})

    result = run_fake(tmp_path, monitors=[Placement("placement", [])])
    placement = json.loads((result.run_dir / "placement.json").read_text())
    assert placement == {"schema_version": "1.0", "from": "monitor"}
    summary = read_summary(result)
    (null,) = _codes(summary)["monitor_no_value"]
    assert null["fields"] == ["rss_by_node_bytes"]


# --- idle baseline --------------------------------------------------------------------------------


def _idle(campaign_dir: Path, node: str | None) -> None:
    idle = campaign_dir / "idle"
    idle.mkdir(parents=True)
    (idle / "summary.json").write_text(json.dumps({"schema_version": "1.0", "per_socket": []}))
    if node is not None:
        (idle / "idle.yaml").write_text(yaml.safe_dump({"schema_version": "1.0", "node": node}))


def _idle_warnings(summary: dict[str, Any]) -> list[dict[str, Any]]:
    return [w for w in summary["warnings"] if w["fields"] == ["power.idle_baseline"]]


def test_idle_baseline_of_the_campaign_on_this_node(tmp_path: Path) -> None:
    _idle(tmp_path / "pilot", socket.gethostname())
    summary = read_summary(run_fake(tmp_path, campaign="pilot", monitors=()))
    assert summary["power"]["idle_baseline"] == "idle/summary.json"
    assert _idle_warnings(summary) == []


def test_idle_baseline_from_another_node_is_not_used(tmp_path: Path) -> None:
    _idle(tmp_path / "pilot", "some-other-node")
    summary = read_summary(run_fake(tmp_path, campaign="pilot", monitors=()))
    assert summary["power"]["idle_baseline"] is None
    (why,) = _idle_warnings(summary)
    assert why["code"] == "idle_baseline_unavailable" and "some-other-node" in why["message"]


def test_idle_baseline_without_a_node_is_used_with_a_warning(tmp_path: Path) -> None:
    _idle(tmp_path / "pilot", None)
    summary = read_summary(run_fake(tmp_path, campaign="pilot", monitors=()))
    assert summary["power"]["idle_baseline"] == "idle/summary.json"
    (why,) = _idle_warnings(summary)
    assert why["code"] == "idle_baseline_node_unverified"


def test_idle_baseline_of_a_later_node_is_found_under_nodes(tmp_path: Path) -> None:
    """ADR-039: the first node's baseline is `idle/`, a later node's `idle/nodes/<hostname>/`."""
    from bench.store import idle_node_dir_name

    _idle(tmp_path / "pilot", "the-first-node")
    own = tmp_path / "pilot" / "idle" / "nodes" / idle_node_dir_name(socket.gethostname())
    own.mkdir(parents=True)
    (own / "summary.json").write_text(json.dumps({"schema_version": "1.0", "per_socket": []}))
    (own / "idle.yaml").write_text(
        yaml.safe_dump({"schema_version": "1.0", "node": socket.gethostname()})
    )
    summary = read_summary(run_fake(tmp_path, campaign="pilot", monitors=()))
    expected = f"idle/nodes/{idle_node_dir_name(socket.gethostname())}/summary.json"
    assert summary["power"]["idle_baseline"] == expected
    assert _idle_warnings(summary) == []


def test_another_node_without_its_own_baseline_is_told_where_it_looked(tmp_path: Path) -> None:
    _idle(tmp_path / "pilot", "the-first-node")
    summary = read_summary(run_fake(tmp_path, campaign="pilot", monitors=()))
    (why,) = _idle_warnings(summary)
    assert why["code"] == "idle_baseline_unavailable"
    assert "the-first-node" in why["message"] and "idle/nodes/" in why["message"]


@pytest.mark.parametrize("campaign", [None, "pilot"])
def test_missing_idle_baseline_is_null_with_a_reason(tmp_path: Path, campaign: str | None) -> None:
    summary = read_summary(run_fake(tmp_path, campaign=campaign, monitors=()))
    assert summary["power"]["idle_baseline"] is None
    (why,) = _idle_warnings(summary)
    assert why["code"] == "idle_baseline_unavailable"
    assert ("ad-hoc" in why["message"]) == (campaign is None)
    assert not (tmp_path / (campaign or "adhoc") / "idle").exists()  # never measured here


# --- the default set ------------------------------------------------------------------------------


def _setup(family: str, wrapper: tuple[str, ...]) -> MonitorSetup:
    plan = SimpleNamespace(engine=SimpleNamespace(family=family))
    return MonitorSetup(
        plan=plan,  # type: ignore[arg-type]
        placement=resolve("ddr", 1, topology=virtual(1, 4)),
        topology=virtual(1, 4),
        wrapper=wrapper,
    )


def test_default_set_and_the_tinyllama_placement_report() -> None:
    wrapper = ("numactl", "--membind=0", "--physcpubind=0-3")
    sched, perf, rapl, process, placement = default_monitors(_setup("tinyllama", wrapper))
    assert isinstance(sched, SchedMonitor)  # first: it closes a request before perf restarts
    assert isinstance(perf, PerfMonitor) and perf.probe is not None  # probed before the command
    assert isinstance(rapl, RaplMonitor) and isinstance(process, ProcessMonitor)
    assert isinstance(placement, PlacementMonitor)
    assert placement.expect_engine_report is True
    assert placement.wrapper_argv == list(wrapper)
    *_, fake_placement = default_monitors(_setup("fake", ()))
    assert fake_placement.expect_engine_report is False and fake_placement.wrapper_argv == []


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS: no perf, no powercap, no /proc")
def test_real_monitors_on_macos_degrade_to_null_and_warnings(tmp_path: Path) -> None:
    result = run_fake(tmp_path, perf_cycle=CYCLE)  # the default monitor set
    assert result.status == "valid", result.reasons
    run_dir = result.run_dir
    record = yaml.safe_load((run_dir / "run.yaml").read_text())
    assert record["protocol"]["perf_cycle"] == ["none"]
    summary = read_summary(result)
    _assert_structured(summary["warnings"])
    codes = _codes(summary)

    assert summary["perf"]["available"] is False and "not found" in summary["perf"]["reason"]
    assert summary["perf"]["groups"] is None and summary["perf"]["sessions"] == []
    assert summary["power"]["available"] is False and summary["power"]["domains"] == []
    assert summary["power"]["idle_baseline"] is None
    assert summary["rss_by_node_bytes"] is None
    # psutil works on macOS: peak RSS is measured (function, not performance)
    assert isinstance(summary["peak_rss_bytes"], int) and summary["peak_rss_bytes"] > 0
    assert summary["process_tree"]["samples"] >= 1

    assert {"perf_unavailable", "rapl_unavailable", "numa_maps_unavailable"} <= set(codes)
    named = {f for w in summary["warnings"] for f in w["fields"]}
    assert {"perf", "power", "rss_by_node_bytes", "power.idle_baseline"} <= named
    assert "monitor_error" not in codes and "monitor_missing" not in codes

    placement = json.loads((run_dir / "placement.json").read_text())
    assert placement["measured"] == {"after_load": None, "after_run": None}
    assert placement["requested"]["wrapper_argv"] == []
    assert {s["when"] for s in placement["snapshots"]} == {"after_load", "after_run"}
    assert all(s["bytes_by_node"] is None for s in placement["snapshots"])
    assert any(s["source"] == "on_done" for s in placement["snapshots"])  # done n reached it

    assert (run_dir / "perf" / "windows.json").exists() and (run_dir / "process.csv.gz").exists()
    assert not (run_dir / "power.csv.gz").exists()
    files = {r["name"]: r for r in summary["monitors"]}
    assert set(files) == {"sched", "perf", "rapl", "process", "placement"}
    assert all(r["errors"] == [] for r in files.values())
    assert files["placement"]["files"] == ["placement.json"]
