"""`cores_per_socket` placements, the thread facts of `summary.json`, the `thread_count` check and
the `q8-threads` campaign files."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from test_checks import Run, evaluate, result_of

from bench.cli import main
from bench.config import ConfigError, expand_campaign, load_campaign, load_placement
from bench.placement import PlacementError, helper_cpu, resolve
from bench.topology import discover

sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "topology"))
import make_fixtures  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "topology"
CORES = 56
TRIMMED = {
    "hbm-1s-c14": ("hbm", 1, 14),
    "hbm-1s-c28": ("hbm", 1, 28),
    "hbm-1s-c42": ("hbm", 1, 42),
    "ddr-1s-c14": ("ddr", 1, 14),
    "ddr-1s-c28": ("ddr", 1, 28),
    "ddr-1s-c42": ("ddr", 1, 42),
    "hbm-2s-c28": ("hbm", 2, 28),
    "hbm-2s-c42": ("hbm", 2, 42),
    "hbm-2s-c55": ("hbm", 2, 55),
    "hybrid-2s-c28": ("hybrid", 2, 28),
}


@pytest.fixture(scope="module")
def big_flat(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A synthetic flat 2-socket node with 56 cores per socket (the fixtures' own have 4)."""
    gib = 1024 * 1024
    spec = make_fixtures.Spec(
        model=make_fixtures.XEON_MAX,
        flags=make_fixtures.XEON_FLAGS,
        node_cpus={0: list(range(CORES)), 1: list(range(CORES, 2 * CORES)), 2: [], 3: []},
        node_mem_kib={0: 256 * gib, 1: 256 * gib, 2: 64 * gib, 3: 64 * gib},
        cpu_topology=make_fixtures._no_smt(
            {0: list(range(CORES)), 1: list(range(CORES, 2 * CORES))}
        ),
        distance=make_fixtures.specs()["quadrant-flat"].distance,
    )
    root = tmp_path_factory.mktemp("big-flat")
    make_fixtures.write(spec, root)
    return root


# --- placement ----------------------------------------------------------------------------------


def test_cores_per_socket_keeps_the_first_cores_of_each_socket(big_flat: Path) -> None:
    topo = discover(big_flat)
    one = resolve("hbm", 1, 1, topology=topo, cores_per_socket=14)
    assert one.ranks[0].cpus == tuple(range(CORES, CORES + 14))
    two = resolve("hbm", 2, topology=topo, cores_per_socket=42)
    assert [r.cpus for r in two.ranks] == [tuple(range(42)), tuple(range(CORES, CORES + 42))]
    assert resolve("hbm", 2, topology=topo).ranks[0].cpus == tuple(range(CORES))  # absent: all


def test_cores_per_socket_keeps_the_lowest_sibling_of_each_core() -> None:
    topo = discover(FIXTURES / "quadrant-flat-smt")
    resolved = resolve("ddr", 2, topology=topo, cores_per_socket=2)
    assert [r.cpus for r in resolved.ranks] == [(0, 1), (4, 5)]


def test_cores_per_socket_leaves_the_trimmed_cores_as_the_helper_reserve() -> None:
    topo = discover(FIXTURES / "quadrant-flat")
    resolved = resolve("hbm", 2, topology=topo, cores_per_socket=3)
    assert helper_cpu(topo, resolved) == 3


@pytest.mark.parametrize("value", [5, 0, -1])
def test_cores_per_socket_beyond_the_socket_or_not_positive_is_refused(value: int) -> None:
    topo = discover(FIXTURES / "quadrant-flat")
    with pytest.raises(PlacementError) as error:
        resolve("hbm", 1, topology=topo, cores_per_socket=value)
    assert error.value.reason in ("cores_per_socket_too_large", "invalid_cores_per_socket")
    if value == 5:
        assert "exceeds the 4 cores" in error.value.message


@pytest.mark.parametrize(("key", "expected"), sorted(TRIMMED.items()))
def test_shipped_trimmed_placements_match_their_base(
    key: str, expected: tuple[str, int, int]
) -> None:
    config = load_placement(key)
    tier, sockets, cores = expected
    base = load_placement(key.rsplit("-c", 1)[0])
    assert (config.tier, config.sockets, config.socket, config.cores_per_socket) == (
        tier,
        sockets,
        base.socket,
        cores,
    )
    assert base.cores_per_socket is None


def test_cores_per_socket_must_be_a_positive_integer(tmp_path: Path) -> None:
    for bad in ("0", "2.5", "true"):
        path = tmp_path / "bad.yaml"
        path.write_text(
            'schema_version: "1.0"\nkind: placement\nkey: bad\ntier: ddr\nsockets: 1\n'
            f"cores_per_socket: {bad}\n"
        )
        with pytest.raises(ConfigError):
            load_placement(path)


def test_the_thread_count_is_part_of_the_cell_id() -> None:
    cells = expand_campaign(load_campaign("q8-threads"))
    ids = {cell.cell_id for cell in cells}
    assert len(ids) == len(cells) == 15  # 11 decode (ddr-1s-c42 dropped, hbm-2s-c55 added), 2 depth, 2 70B
    assert "tinyllama_llama-3.1-8b_q8_hbm-1s-c14_decode-128x512" in ids
    assert "tinyllama_llama-3.1-8b_q8_hbm-1s_decode-128x512" in ids


# --- campaign files -----------------------------------------------------------------------------


def test_campaign_files_load_with_the_protocol() -> None:
    for key in ("q8-threads", "q8-threads-drift"):
        config = load_campaign(key)
        protocol = config.protocol
        assert (protocol.warmup_requests, protocol.measured_requests) == (1, 5)
        assert (protocol.prewarm_seconds, protocol.perf_interval_ms) == (30, 200)
        assert protocol.perf_cycle == ("mem", "compute")
        assert (protocol.cv_threshold, protocol.placement_threshold) == (0.05, 0.70)
    drift = expand_campaign(load_campaign("q8-threads-drift"))
    assert [c.cell_id for c in drift] == ["tinyllama_llama-3.1-8b_q8_hbm-1s_decode-128x512"]


def test_plan_lists_the_trimmed_cells(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", "q8-threads"]) == 0
    out = capsys.readouterr().out
    assert "15 cells in campaign 'q8-threads'" in out
    assert "placement=hybrid-2s-c28" in out


def test_dry_run_shows_the_trimmed_threads_and_cpus(
    big_flat: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["campaign", "q8-threads", "--topology", str(big_flat), "--results-root", str(tmp_path)]
    assert main([*args, "--dry-run"]) == 0
    out = capsys.readouterr().out
    blocks = {b.splitlines()[0]: b for b in out.split("# tinyllama_")[1:]}
    c14 = next(b for k, b in blocks.items() if "_hbm-1s-c14_decode" in k)
    assert "--threads 14 " in c14 + " " and "--physcpubind=0-13" in c14
    c42 = next(b for k, b in blocks.items() if "_hbm-2s-c42_decode" in k)
    assert "--threads 42 " in c42 + " " and "--physcpubind=0-41,56-97" in c42
    full = next(b for k, b in blocks.items() if "_hbm-1s_decode" in k)
    assert "--threads 56 " in full + " " and "--physcpubind=0-55" in full
    c55 = next(b for k, b in blocks.items() if "_hbm-2s-c55_decode" in k)
    assert "--threads 55 " in c55 + " " and "--physcpubind=0-54,56-110" in c55


# --- summary.json thread facts and the thread_count check ---------------------------------------


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run(tmp_path / "run")


def _as_tinyllama(run: Run, requested: int, started: Any) -> None:
    def mutate(data: dict[str, Any]) -> None:
        data["engine"]["family"] = "tinyllama"
        data["cell"]["engine"] = "tinyllama"
        data["placement"]["resolved"]["ranks"] = [
            {"socket": s, "cpus": list(range(requested)), "cpu_nodes": [s], "mem_nodes": [s]}
            for s in (0, 1)
        ]

    run.yaml(mutate)
    run.json(
        "engine/driver.json", {"resolved": {"threads": started} if started is not None else {}}
    )


def test_thread_count_passes_and_records_the_facts(run: Run) -> None:
    _as_tinyllama(run, 14, 14)
    outcome = evaluate(run)
    assert result_of(outcome, "thread_count") == "pass"
    assert outcome.threads == {
        "requested_per_rank": 14,
        "started_per_rank": 14,
        "ranks": 2,
        "requested_total": 28,
        "started_total": 28,
    }


def test_thread_count_fails_when_the_engine_started_another_team_size(run: Run) -> None:
    _as_tinyllama(run, 14, 28)
    outcome = evaluate(run)
    assert result_of(outcome, "thread_count") == "fail" and outcome.status == "invalid"
    assert "thread_count" in [r["check"] for r in outcome.reasons]


def test_thread_count_fails_when_the_started_size_is_unknown(run: Run) -> None:
    _as_tinyllama(run, 14, None)  # also what the driver writes when the teams differ in size
    outcome = evaluate(run)
    assert result_of(outcome, "thread_count") == "fail"
    assert outcome.threads is not None and outcome.threads["started_per_rank"] is None


def test_thread_count_is_skipped_for_other_engines(run: Run) -> None:
    outcome = evaluate(run)
    assert result_of(outcome, "thread_count") == "skipped" and outcome.threads is None
    assert "not_applicable" in [w["code"] for w in outcome.warnings]
