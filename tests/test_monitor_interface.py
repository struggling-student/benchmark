"""ADR-031: the monitor interface every Phase 4 monitor follows."""

from __future__ import annotations

from pathlib import Path

from bench.monitor import Monitor, MonitorContext, MonitorResult


class _Null:
    name = "null"

    def start(self, ctx: MonitorContext) -> None:
        self.ctx = ctx

    def on_process(self, pid: int) -> None:
        self.pid = pid

    def on_ready(self, request_index: int, group: str | None) -> None:
        self.last = (request_index, group)

    def stop(self) -> MonitorResult:
        return MonitorResult(self.name, warnings=("nothing measured",))


def test_a_minimal_monitor_satisfies_the_protocol() -> None:
    monitor = _Null()
    assert isinstance(monitor, Monitor)
    result = monitor.stop()
    assert result.files == () and result.summary == {} and result.warnings == ("nothing measured",)


def test_context_is_plain_data(tmp_path: Path) -> None:
    from bench.placement import resolve
    from bench.topology import virtual

    topo = virtual(1, 4)
    ctx = MonitorContext(
        run_id="r",
        run_dir=tmp_path,
        output_dir=tmp_path / "monitor",
        placement=resolve("ddr", 1, topology=topo),
        topology=topo,
        interval_ms=200,
        perf_cycle=("mem", "compute", "none"),
        warmup_requests=1,
        measured_requests=6,
    )
    assert ctx.output_dir.name == "monitor"
