"""The run path fixes of WP R-2 (review findings F2, F3, F4) at the store level.

- F2: the campaign protocol's `placement_threshold` reaches the checks (`invalid` on a low share),
  and null keeps `placement_match` `skipped`.
- F3: SIGTERM/SIGHUP finalize the run in flight `invalid` (harness reason `terminated: SIGTERM`),
  append its index row, kill the driver and leave no control-pipe directory; `bench run` and
  `bench campaign` exit 128 + the signal number and run nothing else.
- F4: `run.yaml` records only the names of the private `BENCH_*` variables.

Fake engine only: this proves function, never performance (brief §12 rule 2).
"""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import psutil
import pytest
import yaml
from helpers import read_summary

from bench import config as c
from bench import store
from bench.engines.base import CellPlan
from bench.engines.fake import FakeEngine, synthetic_ids
from bench.monitor import MonitorContext, MonitorResult
from bench.placement import resolve
from bench.store import (
    ManifestInfo,
    RunResult,
    Terminated,
    environment_info,
    execute_cell,
    prompt_sha256,
    reserve_run,
)
from bench.topology import virtual

REPO = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
PYTHON = sys.executable
FIXTURES = TESTS / "fixtures"


def _placement_low() -> dict[str, Any]:
    return json.loads((FIXTURES / "checks" / "placement_low.json").read_text(encoding="utf-8"))


class PlacementStandIn:
    """A monitor named `placement` that writes a fixture `placement.json` (after_run share 0.40)
    and records the driver pid."""

    name = "placement"

    def __init__(self, on_stop: Any = None) -> None:
        self.ctx: MonitorContext | None = None
        self.pid: int | None = None
        self.on_stop = on_stop

    def start(self, ctx: MonitorContext) -> None:
        self.ctx = ctx

    def on_process(self, pid: int) -> None:
        self.pid = pid

    def on_ready(self, request_index: int, group: str | None) -> None:
        del request_index, group

    def stop(self) -> MonitorResult:
        assert self.ctx is not None
        (self.ctx.output_dir / "placement.json").write_text(json.dumps(_placement_low()))
        if self.on_stop is not None:
            self.on_stop()
        return MonitorResult(self.name, (Path("placement.json"),), {})


def run_cell(
    results: Path,
    *,
    placement_threshold: float | None = None,
    monitors: Any = (),
    on_ready: Any = None,
    options: dict[str, str] | None = None,
    campaign: str | None = "camp",
) -> RunResult:
    engine_config = c.load_engine("fake")
    model = c.load_model("llama-3.2-1b")
    suite = c.load_workload("smoke")
    shape = suite.shape("32x8")
    placement_config = c.load_placement("ddr-1s")
    topology = virtual(1, 4)
    placement = resolve("ddr", 1, 0, topology=topology, ranks="single")
    cell = c.Cell(
        engine="fake",
        model=model.key,
        checkpoint="fp32",
        placement=placement_config.key,
        suite=suite.key,
        shape_id=shape.id,
        input_tokens=shape.input_tokens,
        output_tokens=shape.output_tokens,
    )
    ids = synthetic_ids(model.fact("vocab"), shape.input_tokens)
    manifest = ManifestInfo(None, None, prompt_sha256(ids), synthetic=True)
    reservation = reserve_run(results / (campaign or "adhoc"), cell)
    plan = CellPlan(
        cell=cell,
        run_id=reservation.run_id,
        engine=engine_config,
        model=model,
        shape=shape,
        protocol=c.Protocol(
            warmup_requests=1,
            measured_requests=2,
            prewarm_seconds=0,
            perf_cycle=("none",),
            placement_threshold=placement_threshold,
        ),
        manifest_sha256=manifest.prompt_sha256,
    )
    return execute_cell(
        plan,
        FakeEngine(engine_config, options=options or {}),
        placement_config=placement_config,
        placement=placement,
        topology=topology,
        suite=suite,
        manifest=manifest,
        reservation=reservation,
        campaign=campaign,
        monitors=monitors,
        on_ready=on_ready,
    )


def index_rows(directory: Path) -> list[dict[str, str]]:
    with open(directory / "index.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(autouse=True)
def _no_inherited_fake_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("BENCH_FAKE_"):
            monkeypatch.delenv(name)


# --- F2: placement_threshold ----------------------------------------------------------------------


def test_a_low_share_with_a_threshold_makes_the_run_invalid(tmp_path: Path) -> None:
    result = run_cell(tmp_path, placement_threshold=0.9, monitors=[PlacementStandIn()])
    summary = read_summary(result)
    assert summary["status"] == "invalid"
    assert summary["checks"]["placement_match"]["result"] == "fail"
    assert [r["check"] for r in summary["reasons"]] == ["placement_match"]
    record = yaml.safe_load((result.run_dir / "run.yaml").read_text())
    assert record["protocol"]["placement_threshold"] == 0.9
    (row,) = index_rows(result.run_dir.parent)
    assert (row["status"], row["reasons"]) == ("invalid", "placement_match")


def test_a_null_threshold_keeps_placement_match_skipped(tmp_path: Path) -> None:
    result = run_cell(tmp_path, monitors=[PlacementStandIn()])
    summary = read_summary(result)
    assert summary["status"] == "valid"
    assert summary["checks"]["placement_match"]["result"] == "skipped"
    assert "placement_threshold_unset" in {w["code"] for w in summary["warnings"]}
    record = yaml.safe_load((result.run_dir / "run.yaml").read_text())
    assert record["protocol"]["placement_threshold"] is None


# --- F3: terminating signals, in process ----------------------------------------------------------


def _alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP])
def test_a_terminating_signal_finalizes_the_run_invalid_and_raises(
    tmp_path: Path, number: signal.Signals
) -> None:
    monitor = PlacementStandIn()
    with pytest.raises(Terminated) as caught:
        run_cell(
            tmp_path,
            monitors=[monitor],
            on_ready=lambda index: os.kill(os.getpid(), number) if index == 1 else None,
        )
    name = signal.Signals(number).name
    assert caught.value.signal_name == name and caught.value.exit_code == 128 + number
    result = caught.value.result
    assert result is not None and result.status == "invalid"
    summary = read_summary(result)
    assert summary["reasons"][0] == {"check": "harness", "message": f"terminated: {name}"}
    (row,) = index_rows(result.run_dir.parent)
    assert row["status"] == "invalid" and row["reasons"].startswith("harness")
    assert not _alive(monitor.pid)
    # the handlers are restored after the run
    assert signal.getsignal(signal.SIGTERM) is not store._on_terminating_signal


def test_a_signal_during_finalization_is_held_until_the_run_is_written(tmp_path: Path) -> None:
    monitor = PlacementStandIn(on_stop=lambda: os.kill(os.getpid(), signal.SIGTERM))
    with pytest.raises(Terminated) as caught:
        run_cell(tmp_path, monitors=[monitor])
    result = caught.value.result
    assert result is not None
    summary = read_summary(result)  # the driver had finished: the run itself is complete
    assert summary["status"] == "valid" and summary["checks"]["harness"]["result"] == "pass"
    assert len(index_rows(result.run_dir.parent)) == 1


# --- F3: terminating signals, `bench run` / `bench campaign` subprocesses -------------------------


def _wait_for(predicate: Any, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def _requests_started(directory: Path) -> bool:
    return any(directory.glob("*/requests.jsonl")) if directory.is_dir() else False


def _terminate(process: subprocess.Popen[bytes], results: Path, number: int) -> list[int]:
    """Wait until a request is running, note the driver tree, send `number`, wait for exit."""
    _wait_for(lambda: _requests_started(results))
    children = [p.pid for p in psutil.Process(process.pid).children(recursive=True)]
    assert children, "the driver should be running"
    process.send_signal(number)
    process.wait(timeout=60)
    return children


def _environment(tmp_path: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("BENCH_FAKE_")}
    env["BENCH_FAKE_DECODE_MS"] = "200"  # 7 requests x 8 tokens: about 11 s if not stopped
    env["TMPDIR"] = str(tmp_path / "tmp")  # the control-pipe directory lands here
    (tmp_path / "tmp").mkdir()
    return env


def _check_terminated_run(directory: Path, tmp_path: Path, drivers: list[int], name: str) -> None:
    (run_dir,) = [p for p in directory.iterdir() if p.is_dir() and not p.name.startswith(".")]
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["status"] == "invalid"
    assert summary["reasons"][0] == {"check": "harness", "message": f"terminated: {name}"}
    (row,) = index_rows(directory)
    assert row["status"] == "invalid" and row["run_id"] == run_dir.name
    assert not [pid for pid in drivers if _alive(pid)], "a driver process survived"
    assert not list((tmp_path / "tmp").glob("bench-control-*")), "control pipe left behind"


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP])
def test_bench_run_finalizes_and_exits_on_a_terminating_signal(
    tmp_path: Path, number: signal.Signals
) -> None:
    results = tmp_path / "results"
    command = [
        PYTHON,
        "-m",
        "bench.cli",
        "run",
        "--engine",
        "fake",
        "--model",
        "llama-3.2-1b",
        "--checkpoint",
        "fp32",
        "--placement",
        "ddr-1s",
        "--workload",
        "smoke",
        "--results-root",
        str(results),
    ]  # two shapes: the second must not run
    process = subprocess.Popen(
        command, cwd=REPO, env=_environment(tmp_path), stdout=subprocess.PIPE
    )
    drivers = _terminate(process, results / "adhoc", number)
    assert process.returncode == 128 + number
    _check_terminated_run(results / "adhoc", tmp_path, drivers, signal.Signals(number).name)
    assert process.stdout is not None and process.stdout.read().decode().startswith("invalid")


CAMPAIGN_SCRIPT = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {tests!r})
    from test_campaign import FakeRecorder, make_planner
    from bench import campaign, cli
    from bench.topology import virtual

    campaign.build_plan = make_planner()
    campaign.discover = lambda root="/": virtual(1, 4)
    campaign.record_idle_sources = FakeRecorder()
    sys.exit(cli.main(sys.argv[1:]))
    """
)


def test_bench_campaign_stops_after_the_terminated_cell(tmp_path: Path) -> None:
    results = tmp_path / "results"
    script = tmp_path / "campaign_entry.py"
    script.write_text(CAMPAIGN_SCRIPT.format(tests=str(TESTS)))
    command = [
        PYTHON,
        str(script),
        "campaign",
        str(FIXTURES / "campaign" / "fake.yaml"),
        "--no-idle",
        "--results-root",
        str(results),
    ]
    process = subprocess.Popen(
        command, cwd=REPO, env=_environment(tmp_path), stdout=subprocess.PIPE
    )
    drivers = _terminate(process, results / "fake", signal.SIGTERM)
    assert process.returncode == 128 + signal.SIGTERM
    _check_terminated_run(results / "fake", tmp_path, drivers, "SIGTERM")  # one cell, one row


# --- F4: private BENCH_* values -------------------------------------------------------------------

PRIVATE = (
    "BENCH_CONFIG",
    "BENCH_CACHE",
    "BENCH_BUILD_ROOT",
    "BENCH_MODEL_ROOT",
    "BENCH_RESULTS_ROOT",
    "BENCH_REPO_ROOT",
    "BENCH_VENV",
    "BENCH_MODULES",
    "BENCH_SLURM_PARTITION",
    "BENCH_SLURM_ACCOUNT",
    "BENCH_SLURM_TIME_LIMIT",
    "BENCH_SLURM_CPUS_PER_TASK",
    "BENCH_SLURM_LOG_DIR",
    "BENCH_SLURM_QOS",
    "BENCH_SLURM_NODELIST",
    "BENCH_SLURM_MAX_CONCURRENT",
    "BENCH_SLURM_SIGNAL_GRACE",
    "BENCH_SOMETHING_NEW",
)


def test_environment_info_records_only_the_names_of_private_bench_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in PRIVATE:
        monkeypatch.setenv(name, f"private-value-of-{name}")
    monkeypatch.setenv("BENCH_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("BENCH_VLLM_MEMORY_NODES", "2")
    monkeypatch.setenv("BENCH_FAKE_JITTER", "0")
    info = environment_info()
    for name in PRIVATE:
        assert name not in info["variables"] and name in info["redacted"]
    assert info["variables"]["BENCH_LOG_LEVEL"] == "DEBUG"
    assert info["variables"]["BENCH_VLLM_MEMORY_NODES"] == "2"
    assert info["variables"]["BENCH_FAKE_JITTER"] == "0"


def test_run_yaml_has_no_private_bench_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in PRIVATE:
        monkeypatch.setenv(name, f"private-value-of-{name}")
    result = run_cell(tmp_path)
    text = (result.run_dir / "run.yaml").read_text()
    assert "private-value-of-" not in text
    environment = yaml.safe_load(text)["environment"]
    assert set(PRIVATE) <= set(environment["redacted"])
