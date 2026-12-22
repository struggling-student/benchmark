"""The scheduler evidence monitor (ADR-048) on a synthetic /proc and on hand-made snapshots."""

from __future__ import annotations

import csv
import gzip
import sys
from pathlib import Path

import pytest

from bench.monitor import MonitorContext
from bench.monitor.process import read_huge_pages
from bench.monitor.sched import CSV_COLUMNS, SchedMonitor, ThreadState, snapshot


def _write_thread(root: Path, pid: int, tid: int, ppid: int, comm: str, cpu: int, allowed: str):
    fields = ["S", str(ppid), *["0"] * 34, str(cpu), "0"]
    for base in {root / str(pid), root / str(pid) / "task" / str(tid)}:
        base.mkdir(parents=True, exist_ok=True)
        (base / "stat").write_text(f"{tid} ({comm}) {' '.join(fields)}\n")
        (base / "schedstat").write_text(f"{1000 * tid} {10 * tid} 3\n")
        (base / "status").write_text(
            f"Name:\t{comm}\nCpus_allowed_list:\t{allowed}\n"
            "voluntary_ctxt_switches:\t5\nnonvoluntary_ctxt_switches:\t7\n"
        )


def test_snapshot_roles_and_fields(tmp_path: Path) -> None:
    _write_thread(tmp_path, 1, 1, 0, "init", 0, "0-7")
    _write_thread(tmp_path, 10, 10, 1, "bench", 7, "7")  # this harness
    _write_thread(tmp_path, 11, 11, 10, "perf (x) y", 7, "7")
    _write_thread(tmp_path, 20, 21, 10, "driver", 2, "2")  # the engine, one worker thread
    _write_thread(tmp_path, 20, 20, 10, "driver", 1, "1")
    states = snapshot(20, 10, proc=str(tmp_path))
    assert {t: s.role for t, s in states.items()} == {
        1: "other", 10: "harness", 11: "harness", 20: "engine", 21: "engine",
    }  # fmt: skip
    assert states[11].comm == "perf (x) y"
    worker = states[21]
    assert (worker.cpu, worker.pinned, worker.run_ns, worker.wait_ns) == (2, True, 21000, 210)
    assert (worker.voluntary, worker.involuntary) == (5, 7)
    assert not states[1].pinned


def _state(role: str, cpu: int, pinned: bool, run: int, wait: int = 0, inv: int = 0):
    return ThreadState(role, 1, role, cpu, pinned, run, wait, 0, inv)


def test_a_request_names_the_wait_and_what_ran_beside_the_workers(tmp_path: Path) -> None:
    ctx = MonitorContext(
        run_id="r", run_dir=tmp_path, output_dir=tmp_path, placement=None, topology=None,
        interval_ms=200, perf_cycle=("none",), warmup_requests=0, measured_requests=1,
    )  # fmt: skip
    monitor = SchedMonitor((9,), "reserved")
    monitor.start(ctx)
    ms = 1_000_000
    before = {1: _state("engine", 0, True, 0), 2: _state("engine", 1, True, 5 * ms, 1 * ms, 2)}
    after = {
        1: _state("engine", 0, True, 100 * ms, 15 * ms, 1),
        2: _state("engine", 1, True, 105 * ms, 3 * ms, 4),
        3: _state("engine", 9, False, 4 * ms),  # a floating engine thread, on a free core
        4: _state("harness", 0, False, 15 * ms),  # on a worker's core
        5: _state("other", 9, False, 1 * ms),
        6: _state("other", 9, False, 0),  # did nothing: no row
    }
    monitor.add(3, before, after)
    result = monitor.stop()
    request = result.summary["sched"]["requests"][0]
    assert request == {
        "request_index": 3, "pinned_threads": 2, "pinned_wait_ms": 17.0,
        "pinned_wait_max_ms": 15.0, "pinned_involuntary": 3, "floating_engine_ms": 4.0,
        "harness_ms": 15.0, "other_ms": 1.0, "on_engine_cpus_ms": 15.0,
    }  # fmt: skip
    assert result.summary["sched"]["harness_cpus"] == [9]
    with gzip.open(tmp_path / result.files[0], "rt", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert tuple(rows[0]) == CSV_COLUMNS and [r[3] for r in rows[1:]] == ["1", "2", "3", "4", "5"]


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="Linux has /proc/<pid>/schedstat")
def test_without_proc_the_field_is_empty_and_says_why(tmp_path: Path) -> None:
    result = SchedMonitor().stop()
    assert result.summary["sched"]["requests"] is None
    assert result.warnings[0].startswith("sched_unavailable:")


def test_huge_pages_of_a_process(tmp_path: Path) -> None:
    base = tmp_path / "5"
    base.mkdir()
    (base / "status").write_text("Name:\tx\nTHP_enabled:\t0\n")
    (base / "smaps_rollup").write_text(
        "0-1 ---p 0 00:00 0 [rollup]\nRss:  10 kB\nAnonymous:  8 kB\nAnonHugePages:  0 kB\n"
    )
    assert read_huge_pages(5, tmp_path) == {
        "pid": 5, "thp_enabled": False, "rss_bytes": 10240, "anonymous_bytes": 8192,
        "anon_huge_bytes": 0,
    }  # fmt: skip
    assert read_huge_pages(6, tmp_path)["thp_enabled"] is None
