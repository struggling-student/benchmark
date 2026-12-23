from __future__ import annotations

import gzip
import os
import time
from pathlib import Path
from typing import Any

import pytest

from bench.monitor import Monitor, MonitorContext
from bench.monitor.process import ProcessMonitor, ProcessSampler


class NoSuchProcess(Exception):
    pass


class ZombieProcess(NoSuchProcess):
    pass


class AccessDenied(Exception):
    pass


class FakeProc:
    def __init__(self, world: FakePsutil, pid: int, name: str) -> None:
        self.world = world
        self.pid = pid
        self._name = name

    def name(self) -> str:
        return self._name

    def children(self, recursive: bool = False) -> list[FakeProc]:
        if self.pid not in self.world.rss:
            raise NoSuchProcess(self.pid)
        return [self.world.procs[p] for p in sorted(self.world.rss) if p != self.pid]

    def memory_info(self) -> Any:
        if self.pid in self.world.denied:
            raise AccessDenied(self.pid)
        if self.pid not in self.world.rss:
            raise NoSuchProcess(self.pid)
        return type("MI", (), {"rss": self.world.rss[self.pid]})()


class FakePsutil:
    """Just what ProcessSampler uses of psutil: Process and the exception classes."""

    NoSuchProcess = NoSuchProcess
    ZombieProcess = ZombieProcess
    AccessDenied = AccessDenied

    def __init__(self) -> None:
        self.rss: dict[int, int] = {}
        self.procs: dict[int, FakeProc] = {}
        self.denied: set[int] = set()

    def spawn(self, pid: int, rss: int, name: str = "p") -> None:
        self.rss[pid] = rss
        self.procs[pid] = FakeProc(self, pid, name)

    def Process(self, pid: int) -> FakeProc:  # noqa: N802
        if pid not in self.rss:
            raise NoSuchProcess(pid)
        return self.procs[pid]


class Clock:
    def __init__(self) -> None:
        self.t = 1000

    def __call__(self) -> int:
        self.t += 1000
        return self.t


def _sampler(world: FakePsutil, pid: int = 10, hwm=lambda pid: None) -> ProcessSampler:
    return ProcessSampler(pid, psutil_module=world, clock_ns=Clock(), hwm_reader=hwm)


def test_child_appears_grows_and_exits() -> None:
    world = FakePsutil()
    world.spawn(10, 100, "driver")
    sampler = _sampler(world)
    assert sampler.sample_once() == 100
    world.spawn(11, 400, "vllm-worker")
    world.spawn(12, 50, "vllm-worker")
    assert sampler.sample_once() == 550
    world.rss[11] = 700
    assert sampler.sample_once() == 850
    del world.rss[11]  # worker exits
    assert sampler.sample_once() == 150
    assert [t for _, t in sampler.totals] == [100, 550, 850, 150]
    summary = sampler.summary(500)
    assert summary["peak_rss_bytes"] == 850  # peak of the sum, not sum of peaks
    tree = summary["process_tree"]
    peaks = {p["pid"]: p["peak_rss_bytes"] for p in tree["processes"]}
    assert peaks == {10: 100, 11: 700, 12: 50}
    assert tree["peak_rss_sum_of_process_peaks_bytes"] == 850
    first = {p["pid"]: p["first_seen_ns"] for p in tree["processes"]}
    last = {p["pid"]: p["last_seen_ns"] for p in tree["processes"]}
    assert first[11] > first[10] and last[11] < last[10]
    assert tree["processes"][1]["name"] == "vllm-worker"
    assert sampler.warnings == []


def test_process_vanishing_mid_sample_is_skipped() -> None:
    world = FakePsutil()
    world.spawn(10, 100)
    world.spawn(11, 200)
    sampler = _sampler(world)
    victim = world.procs[11]
    original = victim.memory_info

    def vanish() -> Any:
        world.rss.pop(11, None)  # listed by children(), gone when its memory is read
        return original()

    victim.memory_info = vanish  # type: ignore[method-assign]
    assert sampler.sample_once() == 100
    assert sampler.warnings == []


def test_driver_gone_gives_none_and_no_rows() -> None:
    world = FakePsutil()
    sampler = _sampler(world, pid=99)
    assert sampler.sample_once() is None
    assert sampler.summary(500) == {"peak_rss_bytes": None}
    assert sampler.rows == []


def test_access_denied_is_a_warning_not_a_zero() -> None:
    world = FakePsutil()
    world.spawn(10, 100)
    world.spawn(11, 300)
    world.denied.add(11)
    sampler = _sampler(world)
    assert sampler.sample_once() == 100
    sampler.sample_once()
    denied = [w for w in sampler.warnings if "pid 11" in w]
    assert len(denied) == 1 and denied[0].startswith("process_unavailable")
    assert all(pid != 11 for _, pid, _ in sampler.rows)


def test_vmhwm_raises_the_per_process_peak_between_samples() -> None:
    world = FakePsutil()
    world.spawn(10, 100)
    sampler = _sampler(world, hwm=lambda pid: 900)
    sampler.sample_once()
    summary = sampler.summary(500)
    assert summary["peak_rss_bytes"] == 100  # sampled
    assert summary["process_tree"]["processes"][0]["peak_rss_bytes"] == 900
    assert summary["process_tree"]["peak_rss_sum_of_process_peaks_bytes"] == 900


def test_missing_psutil_is_none_with_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "psutil":
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    sampler = ProcessSampler(1)
    assert not sampler.available and sampler.sample_once() is None
    assert sampler.warnings and sampler.warnings[0].startswith("process_unavailable")


def _ctx(tmp_path: Path) -> MonitorContext:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return MonitorContext(
        run_id="r",
        run_dir=run_dir,
        output_dir=run_dir,
        placement=None,  # type: ignore[arg-type]
        topology=None,
        interval_ms=100,
        perf_cycle=("mem",),
        warmup_requests=0,
        measured_requests=1,
    )


def test_monitor_thread_round_trip_and_csv(tmp_path: Path) -> None:
    world = FakePsutil()
    world.spawn(10, 100, "driver")
    monitor = ProcessMonitor(
        interval_ms=20, psutil_module=world, clock_ns=Clock(), hwm_reader=lambda pid: None
    )
    assert isinstance(monitor, Monitor)
    monitor.start(_ctx(tmp_path))
    monitor.on_process(10)
    time.sleep(0.05)
    world.spawn(11, 500, "worker")
    time.sleep(0.1)
    result = monitor.stop()
    assert result.files == (Path("process.csv.gz"),)
    assert result.summary["peak_rss_bytes"] == 600
    assert "rss_by_node_bytes" not in result.summary  # WP-4.3 (numa_maps)
    lines = gzip.open(tmp_path / "run" / "process.csv.gz", "rt").read().splitlines()
    assert lines[0] == "t_ns,pid,rss_bytes"
    pids = {int(line.split(",")[1]) for line in lines[1:]}
    assert pids == {10, 11}
    stamps = [int(line.split(",")[0]) for line in lines[1:]]
    assert stamps == sorted(stamps)


def test_the_tree_is_not_listed_during_a_request(tmp_path: Path) -> None:
    """Listing walks every process of the node; ADR-048 keeps it out of the request."""
    world = FakePsutil()
    world.spawn(10, 100, "driver")
    listings: list[int] = []
    listed = world.procs[10].children
    world.procs[10].children = lambda recursive=False: (listings.append(1), listed(recursive))[1]
    monitor = ProcessMonitor(
        interval_ms=5, psutil_module=world, clock_ns=Clock(), hwm_reader=lambda pid: None
    )
    monitor.start(_ctx(tmp_path))
    monitor.on_process(10)
    world.spawn(11, 500, "worker")
    monitor.on_ready(0, None)  # lists: the worker is known from here on
    monitor.on_go(0)
    before, samples = len(listings), len(monitor._sampler.totals)
    time.sleep(0.1)
    assert len(listings) == before and len(monitor._sampler.totals) > samples + 2
    assert monitor._sampler.totals[-1][1] == 600
    monitor.on_done(1)
    time.sleep(0.05)
    assert len(listings) > before
    monitor.stop()


def test_monitor_without_on_process_reports_none(tmp_path: Path) -> None:
    monitor = ProcessMonitor()
    monitor.start(_ctx(tmp_path))
    result = monitor.stop()
    assert result.summary == {"peak_rss_bytes": None}
    assert result.warnings and result.files == ()


def test_real_psutil_sees_this_process_and_a_child(tmp_path: Path) -> None:
    pytest.importorskip("psutil")
    import subprocess
    import sys

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        sampler = ProcessSampler(os.getpid())
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            sampler.sample_once()
            if child.pid in sampler.seen:
                break
            time.sleep(0.05)
        assert child.pid in sampler.seen and os.getpid() in sampler.seen
        assert sampler.summary(500)["peak_rss_bytes"] > 0
    finally:
        child.kill()
        child.wait()


def test_monitor_without_a_tree_names_the_null_fields(tmp_path: Path) -> None:
    from bench.monitor import warning_from_text

    monitor = ProcessMonitor()
    monitor.start(_ctx(tmp_path))
    (text,) = monitor.stop().warnings
    parsed = warning_from_text(text)
    assert parsed["code"] == "process_unavailable"
    assert parsed["message"] == "the driver pid was never reported (on_process)"
    assert parsed["fields"] == ["peak_rss_bytes", "process_tree"]


def _run_monitor(tmp_path: Path, world: FakePsutil) -> Any:
    monitor = ProcessMonitor(
        interval_ms=20, psutil_module=world, clock_ns=Clock(), hwm_reader=lambda pid: None
    )
    monitor.start(_ctx(tmp_path))
    monitor.on_process(10)
    return monitor.stop()


def test_unreadable_tree_names_the_null_fields_but_a_partial_one_does_not(tmp_path: Path) -> None:
    from bench.monitor import warning_from_text

    nothing = FakePsutil()
    nothing.spawn(10, 100)
    nothing.denied.add(10)  # no process readable: peak_rss_bytes is null
    result = _run_monitor(tmp_path, nothing)
    assert result.summary == {"peak_rss_bytes": None}
    parsed = [warning_from_text(w) for w in result.warnings]
    assert {w["code"] for w in parsed} == {"process_unavailable"}
    assert all(w["fields"] == ["peak_rss_bytes", "process_tree"] for w in parsed)

    partial = FakePsutil()
    partial.spawn(10, 100)
    partial.spawn(11, 300)
    partial.denied.add(11)  # a value exists: the warning explains no null field
    (tmp_path / "second").mkdir()
    result = _run_monitor(tmp_path / "second", partial)
    assert result.summary["peak_rss_bytes"] == 100
    assert result.warnings and all(warning_from_text(w)["fields"] == [] for w in result.warnings)
