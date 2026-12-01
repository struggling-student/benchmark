from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from bench.monitor import Monitor, MonitorContext
from bench.monitor.rapl import (
    PowerInterval,
    PowerSeries,
    RaplMonitor,
    RaplSampler,
    discover_domains,
    measure_idle_baseline,
    window_powers,
)

FIXTURE = Path(__file__).parent / "fixtures" / "powercap" / "two-sockets"
RANGE = 1_000_000  # uJ, small so that wraps are easy to build
S = 1_000_000_000  # ns per second


class FakeTree:
    """A writable powercap tree; `set` changes the counters between samples."""

    def __init__(self, root: Path, *, sockets=(0, 1), dram=(0, 1)) -> None:
        self.root = root
        for i, socket in enumerate(sockets):
            self._zone(f"intel-rapl:{i}", f"package-{socket}", 0)
            if socket in dram:
                self._zone(f"intel-rapl:{i}:0", "dram", 0)
        # noise that must be ignored
        self._zone("intel-rapl:9", "psys", 5)
        self._zone("intel-rapl-mmio:0", "package-0", 5)

    def _zone(self, rel: str, name: str, energy: int) -> None:
        d = self.root / rel
        d.mkdir(parents=True, exist_ok=True)
        (d / "name").write_text(name + "\n")
        (d / "energy_uj").write_text(f"{energy}\n")
        (d / "max_energy_range_uj").write_text(f"{RANGE}\n")

    def set(self, rel: str, energy: int) -> None:
        (self.root / rel / "energy_uj").write_text(f"{energy}\n")


class Clock:
    def __init__(self) -> None:
        self.t = 0

    def __call__(self) -> int:
        return self.t


def test_discovery_reads_names_not_indices() -> None:
    domains, warnings = discover_domains(FIXTURE)
    got = {(d.socket, d.domain): d.path.name for d in domains}
    assert got == {
        (0, "package"): "intel-rapl:0",
        (0, "dram"): "intel-rapl:0:1",  # dram is the second sub-zone: found by name
        (1, "package"): "intel-rapl:1",
        (1, "dram"): "intel-rapl:1:1",
    }
    assert all(d.max_energy_range_uj == 262143328850 for d in domains)
    assert warnings == []


def test_discovery_with_package_ids_not_starting_at_zero(tmp_path: Path) -> None:
    FakeTree(tmp_path, sockets=(2, 5))
    domains, _ = discover_domains(tmp_path)
    assert {d.socket for d in domains} == {2, 5}


def test_missing_tree_is_none_with_a_warning(tmp_path: Path) -> None:
    domains, warnings = discover_domains(tmp_path / "nope")
    assert domains == []
    assert len(warnings) == 1 and warnings[0].startswith("rapl_unavailable")


def test_missing_dram_domain_gives_null_series_and_warning(tmp_path: Path) -> None:
    tree = FakeTree(tmp_path, dram=(0,))
    clock = Clock()
    sampler = RaplSampler(tmp_path, clock_ns=clock)
    assert any(
        w.startswith("rapl_domain_missing") and "intel-rapl:1" in w for w in sampler.warnings
    )
    sampler.sample_once()
    clock.t += S
    tree.set("intel-rapl:0", 2_000)
    tree.set("intel-rapl:0:0", 500)
    tree.set("intel-rapl:1", 3_000)
    sampler.sample_once()
    by_key = {(i.socket, i.domain): i.energy_j for i in sampler.intervals}
    assert by_key[(0, "package")] == pytest.approx(0.002)
    assert by_key[(0, "dram")] == pytest.approx(0.0005)
    assert by_key[(1, "package")] == pytest.approx(0.003)
    assert by_key[(1, "dram")] is None  # null, not zero


def test_counter_wrap_between_samples(tmp_path: Path) -> None:
    tree = FakeTree(tmp_path)
    clock = Clock()
    tree.set("intel-rapl:0", RANGE - 100)
    sampler = RaplSampler(tmp_path, clock_ns=clock)
    sampler.sample_once()
    clock.t += S
    tree.set("intel-rapl:0", 250)  # wrapped: 100 + 250 uJ
    sampler.sample_once()
    pkg0 = next(i for i in sampler.intervals if (i.socket, i.domain) == (0, "package"))
    assert pkg0.energy_j == pytest.approx(350e-6)


def test_backwards_counter_without_range_is_null(tmp_path: Path) -> None:
    tree = FakeTree(tmp_path)
    (tmp_path / "intel-rapl:0" / "max_energy_range_uj").unlink()
    clock = Clock()
    tree.set("intel-rapl:0", 900)
    sampler = RaplSampler(tmp_path, clock_ns=clock)
    assert any("max_energy_range_uj" in w for w in sampler.warnings)
    sampler.sample_once()
    clock.t += S
    tree.set("intel-rapl:0", 100)
    sampler.sample_once()
    pkg0 = next(i for i in sampler.intervals if (i.socket, i.domain) == (0, "package"))
    assert pkg0.energy_j is None
    assert any("went backwards" in w for w in sampler.warnings)


def test_unreadable_energy_file_is_null_and_named_once(tmp_path: Path) -> None:
    tree = FakeTree(tmp_path)
    clock = Clock()
    sampler = RaplSampler(tmp_path, clock_ns=clock)
    bad = tmp_path / "intel-rapl:1" / "energy_uj"
    bad.unlink()
    bad.mkdir()  # reading a directory raises OSError, like a permission error
    for _ in range(3):
        clock.t += S
        sampler.sample_once()
    by = [i for i in sampler.intervals if (i.socket, i.domain) == (1, "package")]
    assert by and all(i.energy_j is None for i in by)
    named = [w for w in sampler.warnings if str(bad) in w]
    assert len(named) == 1 and named[0].startswith("rapl_unavailable")
    # the readable domains are unaffected
    tree.set("intel-rapl:0", 10)
    clock.t += S
    sampler.sample_once()
    assert (
        next(i for i in sampler.intervals if (i.socket, i.domain) == (0, "package")).energy_j
        is not None
    )


def _series(power_w: dict[tuple[int, str], float], seconds: int) -> PowerSeries:
    rows = []
    for t in range(seconds):
        for (socket, domain), watts in power_w.items():
            rows.append(PowerInterval(t * S, (t + 1) * S, socket, domain, float(watts)))
    return PowerSeries(rows)


def test_window_energy_prorates_partial_intervals() -> None:
    rows = [
        PowerInterval(0, S, 0, "package", 100.0),
        PowerInterval(S, 2 * S, 0, "package", 200.0),
        PowerInterval(2 * S, 3 * S, 0, "package", 300.0),
    ]
    series = PowerSeries(rows)
    # [0.5 s, 2.25 s): half of 100 + all of 200 + a quarter of 300
    w = series.window_power(0, "package", S // 2, 2 * S + S // 4)
    assert w.energy_j == pytest.approx(50 + 200 + 75)
    assert w.avg_w == pytest.approx(325 / 1.75)
    assert w.reason is None and w.energy_net_j is None and w.net_reason is None


def test_window_attribution_names_the_shared_joules_and_the_resolution() -> None:
    """Review F6: [0.5, 1.5] s shares [0, 1] with a window [0.2, 0.5] and [1, 2] with none."""
    series = PowerSeries(
        [
            PowerInterval(0, S, 0, "package", 100.0),
            PowerInterval(S, 2 * S, 0, "package", 200.0),
        ]
    )
    others = [(S // 5, S // 2)]
    shared, longest = series.window_attribution(0, "package", S // 2, 3 * S // 2, others)
    assert shared == pytest.approx(50.0) and longest == S  # 50 J of the window's 150 J
    assert series.window_attribution(0, "package", S // 2, 3 * S // 2) == (0.0, S)
    assert series.window_attribution(0, "package", S, 3 * S) == (None, None)  # not covered


def test_window_outside_coverage_or_with_null_interval_is_null() -> None:
    rows = [
        PowerInterval(0, S, 0, "package", 100.0),
        PowerInterval(S, 2 * S, 0, "package", None),
    ]
    series = PowerSeries(rows)
    assert series.window_power(0, "package", 0, S // 2).energy_j == pytest.approx(50)
    assert series.window_power(0, "package", S // 2, S + 1).energy_j is None
    out = series.window_power(0, "package", 0, 3 * S)
    assert out.energy_j is None and "not covered" in (out.reason or "")
    assert series.window_power(0, "package", S, S).energy_j is None
    assert series.window_power(1, "package", 0, S).energy_j is None


def test_idle_subtraction_present_and_absent() -> None:
    run = _series({(0, "package"): 300.0, (0, "dram"): 40.0}, 10)
    idle = _series({(0, "package"): 140.0, (0, "dram"): 20.0}, 10)
    windows = {"prefill": (2 * S, 4 * S)}
    raw = window_powers(run, windows)["prefill"]
    assert [(w.domain, w.energy_j) for w in raw] == [("package", 600.0), ("dram", 80.0)]
    assert all(w.energy_net_j is None and w.net_reason is None for w in raw)  # not asked for
    net = window_powers(run, windows, idle=idle)["prefill"]
    pkg, dram = net
    assert pkg.energy_j == pytest.approx(600.0) and pkg.energy_net_j == pytest.approx(320.0)
    assert pkg.avg_net_w == pytest.approx(160.0)
    assert dram.energy_net_j == pytest.approx(40.0)


def test_idle_baseline_missing_for_a_socket_never_subtracts() -> None:
    run = _series({(0, "package"): 300.0, (1, "package"): 310.0}, 5)
    idle = _series({(0, "package"): 140.0}, 10)  # nothing for socket 1
    s0 = run.window_power(0, "package", 0, 2 * S, idle=idle)
    s1 = run.window_power(1, "package", 0, 2 * S, idle=idle)
    assert s0.energy_net_j == pytest.approx(320.0)
    assert s1.energy_j == pytest.approx(620.0)  # raw is still reported
    assert s1.energy_net_j is None and "idle baseline missing" in (s1.net_reason or "")
    # an idle series with a null interval is as good as missing
    holey = PowerSeries([PowerInterval(0, S, 1, "package", None)])
    assert run.window_power(1, "package", 0, S, idle=holey).energy_net_j is None


def test_csv_round_trip_with_nulls(tmp_path: Path) -> None:
    series = PowerSeries(
        [
            PowerInterval(10, 20, 0, "package", 1.5),
            PowerInterval(10, 20, 0, "dram", None),
            PowerInterval(20, 30, 1, "package", 0.1 + 0.2),
        ]
    )
    path = tmp_path / "x" / "power.csv.gz"
    series.to_csv_gz(path)
    text = gzip.open(path, "rt").read().splitlines()
    assert text[0] == "t_start_ns,t_end_ns,socket,domain,energy_j"
    assert text[2] == "10,20,0,dram,"
    assert PowerSeries.from_csv_gz(path).intervals == series.intervals


def _ctx(tmp_path: Path, interval_ms: int = 20) -> MonitorContext:
    run_dir = tmp_path / "run"
    out = run_dir
    out.mkdir(parents=True)
    return MonitorContext(
        run_id="r",
        run_dir=run_dir,
        output_dir=out,
        placement=None,  # type: ignore[arg-type]  (unused by this monitor)
        topology=None,
        interval_ms=interval_ms,
        perf_cycle=("mem", "compute", "none"),
        warmup_requests=1,
        measured_requests=1,
    )


def test_monitor_thread_end_to_end_writes_power_csv(tmp_path: Path) -> None:
    import time

    tree = FakeTree(tmp_path / "tree")
    monitor = RaplMonitor(tmp_path / "tree")
    assert isinstance(monitor, Monitor)
    monitor.start(_ctx(tmp_path, interval_ms=20))
    monitor.on_process(1)
    monitor.on_ready(0, None)
    time.sleep(0.15)
    tree.set("intel-rapl:0", 123_456)
    time.sleep(0.1)
    result = monitor.stop()
    assert result.name == "rapl"
    assert result.files == (Path("power.csv.gz"),)
    series = PowerSeries.from_csv_gz(tmp_path / "run" / "power.csv.gz")
    assert series.sockets() == [0, 1] and series.domains() == ["dram", "package"]
    total = sum(i.energy_j or 0 for i in series.intervals if (i.socket, i.domain) == (0, "package"))
    assert total == pytest.approx(0.123456)
    power = result.summary["power"]
    assert power["available"] is True and power["source"] == "powercap"
    assert power["domains"] == ["dram", "package"] and power["idle_baseline"] is None
    assert any("HBM" in n for n in power["notes"])


def test_monitor_without_powercap_gives_none_and_a_warning(tmp_path: Path) -> None:
    monitor = RaplMonitor(tmp_path / "absent")
    monitor.start(_ctx(tmp_path))
    monitor.on_process(1)
    result = monitor.stop()
    assert result.files == ()
    assert result.summary["power"]["available"] is False
    assert result.warnings and result.warnings[0].startswith("rapl_unavailable")


def test_idle_baseline_needs_ten_seconds_and_reports_watts(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        measure_idle_baseline(tmp_path, duration_s=5, root=FIXTURE)

    tree = FakeTree(tmp_path / "tree")
    clock = Clock()
    counters = {"intel-rapl:0": 0, "intel-rapl:0:0": 0, "intel-rapl:1": 0, "intel-rapl:1:0": 0}
    watts = {"intel-rapl:0": 140, "intel-rapl:0:0": 22, "intel-rapl:1": 133, "intel-rapl:1:0": 20}

    def fake_sleep(seconds: float) -> None:
        clock.t += int(seconds * S)
        for rel in counters:
            counters[rel] += int(watts[rel] * seconds * 1e6)
            tree.set(rel, counters[rel] % RANGE)  # RANGE is tiny: wraps every few ms of energy

    # keep each step below one wrap (RANGE uJ = 1 J): sample every 5 ms
    out = tmp_path / "idle"
    base = measure_idle_baseline(
        out,
        duration_s=10,
        interval_ms=5,
        root=tmp_path / "tree",
        clock_ns=clock,
        sleep=fake_sleep,
    )
    assert base.idle_w["0"]["package"] == pytest.approx(140, rel=1e-3)
    assert base.idle_w["1"]["dram"] == pytest.approx(20, rel=1e-3)
    assert base.duration_s == pytest.approx(10)
    assert (out / "power.csv.gz").exists()
    assert any("HBM" in n for n in base.summary()["notes"])


def test_monitor_without_powercap_names_the_null_fields(tmp_path: Path) -> None:
    from bench.monitor import warning_from_text

    monitor = RaplMonitor(tmp_path / "absent")
    monitor.start(_ctx(tmp_path))
    result = monitor.stop()
    (parsed,) = (warning_from_text(w) for w in result.warnings)
    assert parsed["code"] == "rapl_unavailable" and "does not exist" in parsed["message"]
    assert parsed["fields"] == ["power", "power.domains"]
    stopped = RaplMonitor(tmp_path / "absent").stop()  # never started
    assert warning_from_text(stopped.warnings[0])["fields"] == ["power"]


def test_monitor_with_power_keeps_plain_warning_text(tmp_path: Path) -> None:
    from bench.monitor import warning_from_text

    monitor = RaplMonitor(FIXTURE, clock_ns=iter(range(0, 10**12, 10**9)).__next__)
    monitor.start(_ctx(tmp_path))
    monitor._sampler.sample_once()  # type: ignore[union-attr]
    monitor._sampler.sample_once()  # type: ignore[union-attr]
    result = monitor.stop()
    assert result.summary["power"]["available"] is True
    assert all(warning_from_text(w)["fields"] == [] for w in result.warnings)
