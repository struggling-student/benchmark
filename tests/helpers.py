"""Shared test helpers: run one fake-engine cell through the real store and driver."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench import config as c
from bench.engines.base import CellPlan
from bench.engines.fake import FakeEngine, synthetic_ids
from bench.monitor import MonitorContext, MonitorResult
from bench.placement import resolve
from bench.store import ManifestInfo, RunResult, execute_cell, prompt_sha256, reserve_run
from bench.topology import virtual

STARTED = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)


class _ProbeAvailable:
    available = True
    reason = None


class StandInPerf:
    """A monitor named `perf` whose probe says perf is available, so the store keeps the
    configured `perf_cycle`; it measures nothing and writes nothing."""

    name = "perf"
    probe = _ProbeAvailable()

    def start(self, ctx: MonitorContext) -> None:
        del ctx

    def on_process(self, pid: int) -> None:
        del pid

    def on_ready(self, request_index: int, group: str | None) -> None:
        del request_index, group

    def stop(self) -> MonitorResult:
        return MonitorResult(self.name)


def run_fake(
    results: Path,
    *,
    options: Mapping[str, str] | None = None,
    warmup: int = 1,
    measured: int = 6,
    prewarm_seconds: float = 0.0,
    perf_cycle: tuple[str, ...] = ("none",),
    shape_id: str = "32x8",
    checkpoint: str = "fp32",
    campaign: str | None = None,
    started: datetime | None = None,
    use_control_pipe: bool = True,
    timeout_s: float | None = None,
    on_ready: Callable[[int], None] | None = None,
    engine_class: type[FakeEngine] = FakeEngine,
    monitors: Any = None,
) -> RunResult:
    """Run one cell of the `smoke` suite with the fake engine into `<results>/<campaign|adhoc>/`.
    `monitors` goes to `execute_cell` (`None`: the real default set; `()`: no monitor)."""
    engine_config = c.load_engine("fake")
    model = c.load_model("llama-3.2-1b")
    suite = c.load_workload("smoke")
    shape = suite.shape(shape_id)
    placement_config = c.load_placement("ddr-1s")
    topology = virtual(1, 4)
    placement = resolve("ddr", 1, 0, topology=topology, ranks="single")
    cell = c.Cell(
        engine="fake",
        model=model.key,
        checkpoint=checkpoint,
        placement=placement_config.key,
        suite=suite.key,
        shape_id=shape.id,
        input_tokens=shape.input_tokens,
        output_tokens=shape.output_tokens,
    )
    ids = synthetic_ids(model.fact("vocab"), shape.input_tokens)
    manifest = ManifestInfo(None, None, prompt_sha256(ids), synthetic=True)
    reservation = reserve_run(results / (campaign or "adhoc"), cell, started)
    plan = CellPlan(
        cell=cell,
        run_id=reservation.run_id,
        engine=engine_config,
        model=model,
        shape=shape,
        protocol=c.Protocol(
            warmup_requests=warmup,
            measured_requests=measured,
            prewarm_seconds=prewarm_seconds,
            perf_cycle=perf_cycle,
        ),
        manifest_sha256=manifest.prompt_sha256,
    )
    return execute_cell(
        plan,
        engine_class(engine_config, options=options or {}),
        placement_config=placement_config,
        placement=placement,
        topology=topology,
        suite=suite,
        manifest=manifest,
        reservation=reservation,
        campaign=campaign,
        use_control_pipe=use_control_pipe,
        timeout_s=timeout_s,
        on_ready=on_ready,
        monitors=monitors,
    )


def read_summary(result: RunResult) -> dict[str, Any]:
    return json.loads((result.run_dir / "summary.json").read_text(encoding="utf-8"))
