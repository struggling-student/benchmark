"""The fake engine end to end: a real driver subprocess, the control pipe, failure injection."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from helpers import StandInPerf, read_summary, run_fake

from bench import config as c
from bench.engines import fake_driver
from bench.engines.base import CellPlan, RunPaths
from bench.engines.fake import SRC_ROOT, FakeEngine, synthetic_ids
from bench.placement import resolve
from bench.store import ControlPipe, prompt_sha256
from bench.topology import virtual
from bench.trace import read_trace, validate_trace

EXPECTED_FILES = {
    "run.yaml",
    "requests.jsonl",
    "markers.jsonl",
    "clock.json",
    "summary.json",
    "placement.json",
    "engine",
}


def test_valid_run_has_exactly_the_files_of_the_results_format(tmp_path: Path) -> None:
    # No monitor: the files of the engine and the store only (monitor files: test_store_monitors)
    result = run_fake(tmp_path, monitors=())
    assert result.status == "valid", result.reasons
    assert {p.name for p in result.run_dir.iterdir()} == EXPECTED_FILES  # no perf/ or power.csv.gz
    engine_files = {p.name for p in (result.run_dir / "engine").iterdir()}
    assert {"driver.json", "stdout.log", "stderr.log"} <= engine_files
    trace = read_trace(result.run_dir)
    assert (
        validate_trace(
            trace.requests,
            trace.markers,
            trace.clock,
            warmup_requests=1,
            measured_requests=6,
            run_id=result.run_id,
            manifest_sha256=prompt_sha256(synthetic_ids(128256, 32)),
        )
        == []
    )
    assert [r["kind"] for r in trace.requests] == ["warmup"] + ["measured"] * 6


def test_token_ids_are_deterministic_and_inside_the_vocabulary(tmp_path: Path) -> None:
    first = read_trace(run_fake(tmp_path).run_dir)
    second = read_trace(run_fake(tmp_path).run_dir)
    assert first.requests[0]["token_ids"] == second.requests[3]["token_ids"]
    assert all(0 <= t < 128256 for r in first.requests for t in r["token_ids"])
    assert len(first.requests[0]["token_ids"]) == 8


def test_timestamps_come_from_the_real_monotonic_clock(tmp_path: Path) -> None:
    before = time.monotonic_ns()
    trace = read_trace(run_fake(tmp_path).run_dir)
    after = time.monotonic_ns()
    stamps = [m["t_ns"] for m in trace.markers]
    assert before < min(stamps) <= max(stamps) < after
    assert trace.clock["start"]["monotonic_ns"] < trace.clock["end"]["monotonic_ns"]


def test_decode_sleep_and_prefill_cost_set_the_timing(tmp_path: Path) -> None:
    result = run_fake(
        tmp_path,
        options={"BENCH_FAKE_DECODE_MS": "5", "BENCH_FAKE_JITTER": "0"},
        measured=2,
    )
    request = read_trace(result.run_dir).requests[1]
    gaps = [b - a for a, b in zip(request["t_token_ns"], request["t_token_ns"][1:], strict=False)]
    assert all(gap >= 5_000_000 for gap in gaps)


def test_prewarm_lasts_at_least_the_requested_time(tmp_path: Path) -> None:
    result = run_fake(tmp_path, prewarm_seconds=0.2, measured=1)
    marks = {
        m["name"]: m["t_ns"]
        for m in read_trace(result.run_dir).markers
        if m["request_index"] is None
    }
    assert marks["prewarm_end"] - marks["prewarm_start"] >= 200_000_000


def test_zero_prewarm_still_writes_both_markers(tmp_path: Path) -> None:
    names = [m["name"] for m in read_trace(run_fake(tmp_path, measured=1).run_dir).markers]
    assert names[:4] == ["load_start", "load_end", "prewarm_start", "prewarm_end"]


# --- control pipe ---------------------------------------------------------------------------------


def test_control_pipe_handshake_runs_every_request_and_cycles_perf_groups(tmp_path: Path) -> None:
    seen: list[int] = []
    result = run_fake(
        tmp_path,
        perf_cycle=("mem", "compute", "none"),
        on_ready=seen.append,
        monitors=[StandInPerf()],  # perf "available": the store keeps the configured cycle
    )
    assert result.status == "valid", result.reasons
    assert seen == list(range(7))  # one `ready k` per request, answered with `go k`
    requests = read_trace(result.run_dir).requests
    assert [r["perf_group"] for r in requests] == [
        None,
        "mem",
        "compute",
        "none",
        "mem",
        "compute",
        "none",
    ]
    command = (result.run_dir / "run.yaml").read_text(encoding="utf-8")
    assert "--control-pipe" in command and "mem,compute,none" in command


def test_driver_waits_for_go_between_requests(tmp_path: Path) -> None:
    """The gap between two requests contains the harness round trip: a slow `on_ready` delays the
    next `request_start`, never the timed window of the previous request."""

    def slow(index: int) -> None:
        if index == 3:
            time.sleep(0.3)

    result = run_fake(tmp_path, on_ready=slow, options={"BENCH_FAKE_JITTER": "0"})
    trace = read_trace(result.run_dir)
    starts = {m["request_index"]: m["t_ns"] for m in trace.markers if m["name"] == "request_start"}
    ends = {m["request_index"]: m["t_ns"] for m in trace.markers if m["name"] == "decode_end"}
    assert starts[3] - ends[2] >= 250_000_000
    assert starts[2] - ends[1] < 250_000_000


def test_run_without_control_pipe_is_still_valid(tmp_path: Path) -> None:
    result = run_fake(tmp_path, use_control_pipe=False)
    assert result.status == "valid"
    assert "--control-pipe" not in (result.run_dir / "run.yaml").read_text(encoding="utf-8")


def _driver_args(
    tmp_path: Path, *, pipe: Path | None, sha: str | None = None, **over: str
) -> list[str]:
    ids = synthetic_ids(1000, 8)
    (tmp_path / "manifest.json").write_text(json.dumps({"ids": ids}), encoding="utf-8")
    (tmp_path / "model.json").write_text(json.dumps({"vocab_size": 1000}), encoding="utf-8")
    values = {
        "--run-id": "r",
        "--model": str(tmp_path / "model.json"),
        "--manifest": str(tmp_path / "manifest.json"),
        "--manifest-sha256": sha or prompt_sha256(ids),
        "--input-tokens": "8",
        "--output-tokens": "4",
        "--context-cap": "128",
        "--warmup-requests": "1",
        "--measured-requests": "2",
        "--prewarm-seconds": "0",
        "--perf-cycle": "none",
        "--threads": "1",
        "--output-dir": str(tmp_path / "out"),
    }
    values.update(over)
    argv = [sys.executable, "-m", "bench.engines.fake_driver"]
    for name, value in values.items():
        argv += [name, value]
    if pipe is not None:
        argv += ["--control-pipe", str(pipe)]
    return argv


def _spawn(argv: list[str]) -> subprocess.Popen[bytes]:
    env = {**os.environ, "PYTHONPATH": str(SRC_ROOT)}
    return subprocess.Popen(argv, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _connect(pipe: ControlPipe, process: subprocess.Popen[bytes]) -> tuple[int, int]:
    reader = os.open(pipe.to_harness, os.O_RDONLY | os.O_NONBLOCK)
    deadline = time.monotonic() + 10
    while True:
        try:
            return reader, os.open(pipe.to_driver, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno != errno.ENXIO or time.monotonic() > deadline:
                raise
            time.sleep(0.005)


def _read_line(reader: int) -> bytes:
    deadline = time.monotonic() + 10
    data = b""
    while b"\n" not in data:
        try:
            data += os.read(reader, 100)
        except BlockingIOError:
            pass
        assert time.monotonic() < deadline, "no line from the driver"
        time.sleep(0.002)
    return data


@pytest.mark.parametrize("answer", [b"nonsense\n", b"go 7\n", None])
def test_driver_exits_5_on_a_wrong_line_or_end_of_file(
    tmp_path: Path, answer: bytes | None
) -> None:
    pipe = ControlPipe()
    try:
        process = _spawn(_driver_args(tmp_path, pipe=pipe.directory))
        reader, writer = _connect(pipe, process)
        assert _read_line(reader) == b"ready 0\n"
        if answer is None:
            os.close(writer)  # the harness closed its end
        else:
            os.write(writer, answer)
        assert process.wait(timeout=10) == fake_driver.EXIT_PIPE
        os.close(reader)
        if answer is not None:
            os.close(writer)
    finally:
        pipe.close()
    # what the driver had was written, and the clock record is complete
    assert json.loads((tmp_path / "out" / "clock.json").read_text())["end"] is not None


def test_driver_answers_the_whole_protocol_by_hand(tmp_path: Path) -> None:
    pipe = ControlPipe()
    try:
        process = _spawn(_driver_args(tmp_path, pipe=pipe.directory))
        reader, writer = _connect(pipe, process)
        for index in range(3):
            assert _read_line(reader) == f"ready {index}\n".encode()
            os.write(writer, f"go {index}\n".encode())
        assert _read_line(reader) == b"done 3\n"
        # contract 1.1: the driver waits for `bye` after `done n`
        time.sleep(0.2)
        assert process.poll() is None
        os.write(writer, b"bye\n")
        assert process.wait(timeout=10) == 0
        os.close(reader)
        os.close(writer)
    finally:
        pipe.close()
    assert (tmp_path / "out" / "requests.jsonl").read_text().count("\n") == 3
    driver = json.loads((tmp_path / "out" / "engine" / "driver.json").read_text())
    assert driver["driver"]["contract"] == fake_driver.CONTRACT_VERSION == "1.1"
    assert not any("instead of 'bye'" in note for note in driver["notes"])


# --- driver exit codes ----------------------------------------------------------------------------


def test_driver_usage_error_exits_2(tmp_path: Path) -> None:
    process = _spawn(_driver_args(tmp_path, pipe=None, **{"--context-cap": "10"}))
    process.communicate(timeout=20)
    assert process.returncode == fake_driver.EXIT_USAGE


def test_driver_manifest_hash_mismatch_exits_3_and_keeps_its_files(tmp_path: Path) -> None:
    process = _spawn(_driver_args(tmp_path, pipe=None, sha="0" * 64))
    process.communicate(timeout=20)
    assert process.returncode == fake_driver.EXIT_INPUT
    assert (tmp_path / "out" / "clock.json").exists()
    assert not (tmp_path / "out" / "requests.jsonl").exists()


# --- failure injection ----------------------------------------------------------------------------


def _reasons(result) -> set[str]:
    return {reason["check"] for reason in result.reasons}


def test_wrong_token_count_makes_the_run_invalid_and_is_kept(tmp_path: Path) -> None:
    result = run_fake(tmp_path, options={"BENCH_FAKE_FAIL": "token_count"})
    assert result.status == "invalid"
    assert {"output_length", "driver_exit", "trace_valid"} <= _reasons(result)
    summary = read_summary(result)
    assert summary["driver_exit_code"] == fake_driver.EXIT_COUNT  # every line was still written
    assert summary["requests"]["written"] == 7
    assert result.run_dir.is_dir()


def test_merged_stream_item_is_detected_by_the_validator(tmp_path: Path) -> None:
    result = run_fake(tmp_path, options={"BENCH_FAKE_FAIL": "merged_item"})
    assert result.status == "invalid"
    assert "merged_stream_items" in _reasons(result)
    assert read_summary(result)["driver_exit_code"] == 0  # the driver cannot tell: the trace does


def test_non_monotonic_stamp_is_detected_by_the_validator(tmp_path: Path) -> None:
    result = run_fake(tmp_path, options={"BENCH_FAKE_FAIL": "non_monotonic"})
    assert result.status == "invalid"
    reasons = {r["check"]: r["message"] for r in result.reasons}
    assert "non_monotonic" in reasons["trace_valid"]
    assert "driver_exit" not in reasons


def test_crash_mid_run_leaves_an_invalid_run_with_the_signal(tmp_path: Path) -> None:
    result = run_fake(
        tmp_path, options={"BENCH_FAKE_FAIL": "crash", "BENCH_FAKE_FAIL_REQUEST": "3"}
    )
    assert result.status == "invalid"
    summary = read_summary(result)
    assert summary["driver_exit_code"] is None and summary["driver_signal"] == "SIGKILL"
    assert {"driver_exit", "trace_valid", "request_count"} <= _reasons(result)
    assert summary["requests"]["written"] == 3  # what was written before the crash is kept
    assert (result.run_dir / "run.yaml").exists() and (result.run_dir / "placement.json").exists()


def test_engine_error_exit_4_is_reported(tmp_path: Path) -> None:
    result = run_fake(
        tmp_path, options={"BENCH_FAKE_FAIL": "error", "BENCH_FAKE_FAIL_REQUEST": "2"}
    )
    assert result.status == "invalid"
    assert read_summary(result)["driver_exit_code"] == fake_driver.EXIT_ENGINE


# --- adapter --------------------------------------------------------------------------------------


def test_options_become_driver_arguments_and_unknown_ones_are_refused() -> None:
    config = c.load_engine("fake")
    engine = FakeEngine(config, options={"BENCH_FAKE_SEED": "7", "BENCH_FAKE_FAIL": "none"})
    model = c.load_model("llama-3.2-1b")
    suite = c.load_workload("smoke")
    shape = suite.shape("32x8")
    cell = c.Cell("fake", model.key, "q8", "ddr-1s", "smoke", "32x8", 32, 8)
    plan = CellPlan(
        cell, "rid", config, model, shape, c.Protocol(), prompt_sha256(synthetic_ids(1000, 32))
    )
    placement = resolve("ddr", 1, 0, topology=virtual(1, 4), ranks="single")
    command = engine.dry_run(plan, placement)
    assert command.argv[1:3] == ("-m", "bench.engines.fake_driver")
    assert command.argv[command.argv.index("--fake-seed") + 1] == "7"
    assert command.argv[command.argv.index("--threads") + 1] == "4"
    assert "PYTHONPATH" in command.env
    assert RunPaths.placeholder("rid").control_pipe is None
    with pytest.raises(Exception, match="unknown fake engine option"):
        FakeEngine(config, options={"BENCH_FAKE_NOPE": "1"})


def test_synthetic_ids_are_prefix_nested_and_bounded() -> None:
    long, short = synthetic_ids(500, 64), synthetic_ids(500, 16)
    assert long[:16] == short
    assert max(long) < 500
    assert prompt_sha256(long, 16) == prompt_sha256(short)
