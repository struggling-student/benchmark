"""Contract 1.1: after `done n` the driver waits for `bye` (or end of file) before tearing down.

`ControlPipe.serve` writes `bye` only after `on_done(n)` returned, so a monitor that reads the
process at `done n` (the placement snapshot, ADR-034) finds the driver alive. The harness closes
`to-driver` after `bye`, and also when it fails or times out: end of file ends the driver's wait,
so a driver never waits for a harness that has given up. Without a control pipe nothing changes.

The fake driver runs for real here; the vLLM driver's wait is tested at unit level (its pipe class
against in-memory files) and end to end in `tests/test_vllm_engine.py`; the native drivers share
one implementation in `drivers/common/bench.c`, tested through `tests/drivers/`.
"""

from __future__ import annotations

import errno
import importlib.util
import io
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from helpers import run_fake

from bench.engines import fake_driver
from bench.engines.fake import synthetic_ids
from bench.monitor import MonitorContext, MonitorResult
from bench.store import ControlPipe, prompt_sha256
from bench.trace import read_trace, validate_trace

REPO = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO / "src"
VLLM_DRIVER = REPO / "drivers" / "vllm_driver.py"
EOF_NOTE = "instead of 'bye'"


def _running(pid: int) -> bool:
    """True while the child `pid` has not exited, without reaping it (`/proc`-free; a zombie
    still answers `kill(pid, 0)`, so that check alone is not enough)."""
    os.kill(pid, 0)  # raises if the pid is gone altogether
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None


class DoneProbe:
    """A stand-in for the placement monitor: at `on_done(n)` it checks that the driver is alive
    and has not torn down yet, then holds the harness for a moment before `bye` may go out."""

    name = "done-probe"

    def __init__(self, hold_s: float = 0.3) -> None:
        self.hold_s = hold_s
        self.pid: int | None = None
        self.ctx: MonitorContext | None = None
        self.events: list[str] = []
        self.alive_at_done: list[bool] = []
        self.clock_end_at_done: list[Any] = []
        self.returned_ns: int | None = None

    def start(self, ctx: MonitorContext) -> None:
        self.ctx = ctx
        self.events.append("start")

    def on_process(self, pid: int) -> None:
        self.pid = pid
        self.events.append("on_process")

    def on_ready(self, request_index: int, group: str | None) -> None:
        del group
        self.events.append(f"on_ready {request_index}")

    def on_done(self, requests_done: int) -> None:
        assert self.pid is not None and self.ctx is not None
        self.events.append(f"on_done {requests_done}")
        self.alive_at_done.append(_running(self.pid))
        clock = json.loads((self.ctx.run_dir / "clock.json").read_text(encoding="utf-8"))
        self.clock_end_at_done.append(clock["end"])
        time.sleep(self.hold_s)  # the driver must still be waiting at the end of this
        self.alive_at_done.append(_running(self.pid))
        self.returned_ns = time.monotonic_ns()

    def stop(self) -> MonitorResult:
        self.events.append("stop")
        return MonitorResult(self.name)


# --- through execute_cell and the real fake driver ------------------------------------------------


def test_bye_follows_on_done_and_the_driver_is_alive_during_it(tmp_path: Path) -> None:
    probe = DoneProbe()
    result = run_fake(tmp_path, warmup=1, measured=3, monitors=[probe])
    assert result.status == "valid", result.reasons
    assert probe.events == ["start", "on_process"] + [f"on_ready {k}" for k in range(4)] + [
        "on_done 4",
        "stop",
    ]
    # alive when on_done starts and still alive (waiting for `bye`) when it returns
    assert probe.alive_at_done == [True, True]
    assert probe.clock_end_at_done == [None]  # no teardown before `bye`
    # the driver's end anchor comes after on_done returned, i.e. after `bye` (both clocks are
    # Python's time.monotonic_ns() on this host)
    clock = json.loads((result.run_dir / "clock.json").read_text(encoding="utf-8"))
    assert probe.returned_ns is not None and clock["end"]["monotonic_ns"] > probe.returned_ns
    driver = json.loads((result.run_dir / "engine" / "driver.json").read_text(encoding="utf-8"))
    assert driver["driver"]["contract"] == "1.2"
    assert not any(EOF_NOTE in note for note in driver["notes"])
    # the wait lies after t_done of the last request: no timed window contains it
    requests = read_trace(result.run_dir).requests
    assert max(r["t_done_ns"] for r in requests) < probe.returned_ns


def test_without_a_control_pipe_there_is_no_wait(tmp_path: Path) -> None:
    probe = DoneProbe()
    result = run_fake(tmp_path, use_control_pipe=False, monitors=[probe])
    assert result.status == "valid", result.reasons
    assert probe.events == ["start", "on_process", "stop"]
    driver = json.loads((result.run_dir / "engine" / "driver.json").read_text(encoding="utf-8"))
    assert not any(EOF_NOTE in note for note in driver["notes"])


# --- ControlPipe.serve with the fake driver -------------------------------------------------------


def _driver_args(tmp_path: Path, pipe: Path) -> list[str]:
    ids = synthetic_ids(1000, 8)
    (tmp_path / "manifest.json").write_text(json.dumps({"ids": ids}), encoding="utf-8")
    (tmp_path / "model.json").write_text(json.dumps({"vocab_size": 1000}), encoding="utf-8")
    values = {
        "--run-id": "r",
        "--model": str(tmp_path / "model.json"),
        "--manifest": str(tmp_path / "manifest.json"),
        "--manifest-sha256": prompt_sha256(ids),
        "--input-tokens": "8",
        "--output-tokens": "4",
        "--context-cap": "128",
        "--warmup-requests": "1",
        "--measured-requests": "2",
        "--prewarm-seconds": "0",
        "--perf-cycle": "none",
        "--threads": "1",
        "--output-dir": str(tmp_path / "out"),
        "--control-pipe": str(pipe),
    }
    argv = [sys.executable, "-m", "bench.engines.fake_driver"]
    for name, value in values.items():
        argv += [name, value]
    return argv


def _spawn(argv: list[str]) -> subprocess.Popen[bytes]:
    env = {**os.environ, "PYTHONPATH": str(SRC_ROOT)}
    return subprocess.Popen(argv, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _notes(tmp_path: Path) -> list[str]:
    driver = json.loads((tmp_path / "out" / "engine" / "driver.json").read_text(encoding="utf-8"))
    return driver["notes"]


def _assert_complete_valid_trace(tmp_path: Path) -> None:
    trace = read_trace(tmp_path / "out")
    assert trace.clock["end"] is not None
    problems = validate_trace(
        trace.requests,
        trace.markers,
        trace.clock,
        warmup_requests=1,
        measured_requests=2,
        run_id="r",
        manifest_sha256=prompt_sha256(synthetic_ids(1000, 8)),
    )
    assert problems == []


def test_serve_writes_bye_only_after_on_done_returned(tmp_path: Path) -> None:
    pipe = ControlPipe()
    seen: list[tuple[str, bool]] = []
    try:
        process = _spawn(_driver_args(tmp_path, pipe.directory))

        def on_done(count: int) -> None:
            seen.append((f"on_done {count}", _running(process.pid)))
            time.sleep(0.3)
            seen.append(("returning", _running(process.pid)))

        log = pipe.serve(process, on_done=on_done, timeout_s=60)
        assert process.wait(timeout=10) == fake_driver.EXIT_OK, process.stderr.read().decode()
    finally:
        pipe.close()
    assert seen == [("on_done 3", True), ("returning", True)]
    assert log.ready == [0, 1, 2] and log.done == 3 and not log.unexpected
    assert not any(EOF_NOTE in note for note in _notes(tmp_path))
    _assert_complete_valid_trace(tmp_path)


def test_a_failing_harness_closes_the_pipe_and_the_driver_ends_normally(tmp_path: Path) -> None:
    pipe = ControlPipe()
    try:
        process = _spawn(_driver_args(tmp_path, pipe.directory))

        def on_done(count: int) -> None:
            raise RuntimeError(f"harness failure at done {count}")

        with pytest.raises(RuntimeError, match="harness failure at done 3"):
            pipe.serve(process, on_done=on_done, timeout_s=60)
        # serve() closed to-driver on the way out: end of file, not a hang
        assert process.wait(timeout=10) == fake_driver.EXIT_OK
    finally:
        pipe.close()
    assert any(EOF_NOTE in note and "'done 3'" in note for note in _notes(tmp_path))
    _assert_complete_valid_trace(tmp_path)


def test_a_harness_timeout_closes_the_pipe_and_the_driver_does_not_hang(tmp_path: Path) -> None:
    """`timeout_s` is the existing whole-run budget of `serve`; here it is spent inside `on_done`,
    so no `bye` goes out. 3 s leaves the fake driver ample time to reach `done 3`."""
    timeout_s = 3.0
    pipe = ControlPipe()
    try:
        process = _spawn(_driver_args(tmp_path, pipe.directory))
        started = time.monotonic()

        def on_done(count: int) -> None:
            del count
            while time.monotonic() <= started + timeout_s + 0.05:
                time.sleep(0.01)

        with pytest.raises(TimeoutError):
            pipe.serve(process, on_done=on_done, timeout_s=timeout_s)
        assert process.wait(timeout=10) == fake_driver.EXIT_OK
    finally:
        pipe.close()
    assert any(EOF_NOTE in note for note in _notes(tmp_path))
    _assert_complete_valid_trace(tmp_path)


# --- the fake driver against a hand-written harness -----------------------------------------------


def _connect(pipe: ControlPipe) -> tuple[int, int]:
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


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        (b"bye\n", fake_driver.EXIT_OK),
        (None, fake_driver.EXIT_OK),  # end of file: the harness closed its end
        (b"nonsense\n", fake_driver.EXIT_PIPE),
        (b"go 3\n", fake_driver.EXIT_PIPE),
        (b"bye 3\n", fake_driver.EXIT_PIPE),
    ],
    ids=["bye", "eof", "wrong-line", "go", "bye-with-index"],
)
def test_fake_driver_answer_after_done(tmp_path: Path, answer: bytes | None, code: int) -> None:
    pipe = ControlPipe()
    try:
        process = _spawn(_driver_args(tmp_path, pipe.directory))
        reader, writer = _connect(pipe)
        for index in range(3):
            assert _read_line(reader) == f"ready {index}\n".encode()
            os.write(writer, f"go {index}\n".encode())
        assert _read_line(reader) == b"done 3\n"
        time.sleep(0.2)
        assert process.poll() is None  # waiting for `bye`
        if answer is None:
            os.close(writer)
        else:
            os.write(writer, answer)
        assert process.wait(timeout=10) == code
        os.close(reader)
        if answer is not None:
            os.close(writer)
    finally:
        pipe.close()
    notes = _notes(tmp_path)
    assert any(EOF_NOTE in note for note in notes) == (answer is None)
    if code == fake_driver.EXIT_PIPE:
        assert any("expected 'bye'" in note for note in notes)
    # every request was written before `done`, whatever the answer
    _assert_complete_valid_trace(tmp_path)


# --- ControlPipe.serve against a minimal stand-in driver ------------------------------------------


STAND_IN = textwrap.dedent(
    """
    import sys
    from pathlib import Path

    directory = Path(sys.argv[1])
    out = open(directory / "to-harness", "w", encoding="ascii")
    inp = open(directory / "to-driver", encoding="ascii")
    out.write("ready 0\\n"); out.flush()
    assert inp.readline() == "go 0\\n"
    out.write("done 1\\n"); out.flush()
    first, second = inp.readline(), inp.readline()
    out.write("ready 1\\n"); out.flush()  # a protocol error after `bye`
    print(repr(first), repr(second))
    """
)


def test_serve_closes_to_driver_after_bye_and_never_reopens_it(tmp_path: Path) -> None:
    script = tmp_path / "stand_in.py"
    script.write_text(STAND_IN, encoding="utf-8")
    pipe = ControlPipe()
    try:
        process = subprocess.Popen(
            [sys.executable, str(script), str(pipe.directory)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        log = pipe.serve(process, timeout_s=60)
        stdout, stderr = process.communicate(timeout=10)
    finally:
        pipe.close()
    assert process.returncode == 0, stderr.decode()
    assert stdout.decode().split() == ["'bye\\n'", "''"]  # `bye`, then end of file
    assert log.ready == [0] and log.done == 1
    assert log.unexpected == ["ready 1"]  # no `go` after `bye`


# --- the vLLM driver's wait, without vLLM ---------------------------------------------------------


def _vllm_driver() -> ModuleType:
    spec = importlib.util.spec_from_file_location("vllm_driver_bye", VLLM_DRIVER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)  # imports no vLLM module at load time
    return module


def _pipes() -> list[tuple[str, Any, Any]]:
    vllm = _vllm_driver()
    return [
        ("fake", fake_driver._Pipe, fake_driver.DriverExit),
        ("vllm", vllm.Pipe, vllm.DriverExit),
    ]


@pytest.mark.parametrize("which", ["fake", "vllm"])
@pytest.mark.parametrize(
    ("incoming", "outcome"),
    [
        ("bye\n", None),
        ("", "eof"),
        ("nonsense\n", "exit"),
        ("byebye\n", "exit"),
    ],
    ids=["bye", "eof", "wrong-line", "prefix"],
)
def test_python_driver_pipe_finish(which: str, incoming: str, outcome: str | None) -> None:
    pipe_class, driver_exit = next((p, e) for name, p, e in _pipes() if name == which)
    pipe = pipe_class(Path("/nonexistent"))
    pipe._out, pipe._in = io.StringIO(), io.StringIO(incoming)
    if outcome == "exit":
        with pytest.raises(driver_exit) as caught:
            pipe.finish(4)
        assert caught.value.code == 5 and "expected 'bye'" in caught.value.message
    else:
        note = pipe.finish(4)
        assert (note is not None and EOF_NOTE in note and "'done 4'" in note) == (outcome == "eof")
        assert (note is None) == (outcome is None)
    assert pipe._out.getvalue() == "done 4\n"  # `done` goes out before the wait
