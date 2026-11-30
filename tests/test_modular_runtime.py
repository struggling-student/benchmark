from __future__ import annotations

import pytest

from bench.telemetry import (
    DockerTelemetryCollector,
    NvidiaTelemetryCollector,
    ProcessTelemetryCollector,
    RaplTelemetryCollector,
)


def test_telemetry_collectors_keep_process_docker_gpu_and_rapl_scopes_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "bench.telemetry._process_sample", lambda pid, tracked=None: (pid / 10, 12.0)
    )
    monkeypatch.setattr("bench.telemetry._docker_sample", lambda name: (3.0, len(name)))
    monkeypatch.setattr("bench.telemetry._gpu_sample", lambda: (4.0, 5.0, 6.0))
    energies = iter((10.0, 12.0))
    monkeypatch.setattr("bench.telemetry._rapl_energy", lambda: next(energies))

    assert ProcessTelemetryCollector(20).sample(1.0)["cpu_utilization_percent"] == 2.0
    assert DockerTelemetryCollector("container").sample(1.0)["rss_mib"] == 9
    assert NvidiaTelemetryCollector().sample(1.0)["power_draw_watts"] == 6.0
    rapl = RaplTelemetryCollector()
    assert rapl.sample(1.0)["package_power_watts"] is None
    assert rapl.sample(2.0)["package_power_watts"] == 2.0
