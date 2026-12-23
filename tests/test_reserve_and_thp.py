"""ADR-048 placements: a spare core per memory domain, where the harness runs, and `thp: never`."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from bench import cli, launch, store
from bench import config as c
from bench.engines import llamacpp, tinyllama, vllm
from bench.engines.base import CellPlan
from bench.placement import PlacementError, harness_cpus, resolve
from bench.topology import Topology, discover
from bench.types import ResolvedPlacement

sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "topology"))
import make_fixtures  # noqa: E402

STARTED = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
ADAPTERS = {
    "tinyllama": tinyllama.ENGINE,
    "tinyllama-snc4": tinyllama.ENGINE,
    "llamacpp": llamacpp.ENGINE,
    "vllm-hbm": vllm.ENGINE,
}


@pytest.fixture(autouse=True)
def empty_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BENCH_BUILD_ROOT", str(tmp_path / "builds"))
    monkeypatch.setenv("BENCH_MODEL_ROOT", str(tmp_path / "models"))


@pytest.fixture(scope="module")
def snc4(tmp_path_factory: pytest.TempPathFactory) -> Topology:
    root = tmp_path_factory.mktemp("snc4-full")
    make_fixtures.write(make_fixtures.full_size_snc4(), root)
    return discover(root)


@pytest.fixture(scope="module")
def quadrant(tmp_path_factory: pytest.TempPathFactory) -> Topology:
    root = tmp_path_factory.mktemp("quadrant-full")
    make_fixtures.write(make_fixtures.full_size_quadrant(), root)
    return discover(root)


def _placement(engine: str, key: str, topology: Topology) -> ResolvedPlacement:
    return cli._placement(c.load_placement(key), topology, ADAPTERS[engine])


def _argv(engine: str, key: str, topology: Topology) -> tuple[str, ...]:
    config = c.load_engine(engine)
    model, suite = c.load_model("llama-3.1-8b"), c.load_workload("decode")
    shape = suite.shape("128x128")
    cell = c.Cell(engine, model.key, "q8", key, suite.key, shape.id, 128, 128)
    plan = CellPlan(
        cell=cell,
        run_id=cell.run_id(STARTED),
        engine=config,
        model=model,
        shape=shape,
        protocol=c.Protocol(),
        manifest_sha256="ab" * 32,
    )
    adapter = ADAPTERS[engine](config)
    return tuple(adapter.dry_run(plan, _placement(engine, key, topology)).argv)


# --- the spare cores ----------------------------------------------------------------------------


def test_a_spare_core_per_domain_keeps_every_rank_equal(snc4: Topology) -> None:
    dom = _placement("tinyllama-snc4", "snc4-hbm-2s-dom-r1d", snc4)
    assert [len(r.cpus) for r in dom.ranks] == [13] * 8
    assert dom.ranks[1].cpus == tuple(range(14, 27))
    sockets = _placement("vllm-hbm", "hbm-2s-r1d", snc4)
    assert [len(r.cpus) for r in sockets.ranks] == [52, 52]
    assert set(sockets.cpus) == set(dom.cpus)  # the same cores for every engine
    argv = _argv("tinyllama-snc4", "snc4-hbm-2s-dom-r1d", snc4)
    assert argv[argv.index("--threads") + 1] == "13"


def test_on_quadrant_a_domain_is_the_socket(quadrant: Topology) -> None:
    for sockets in (1, 2):
        assert (
            _placement("vllm-hbm", f"hbm-{sockets}s-r1d", quadrant).ranks
            == _placement("vllm-hbm", f"hbm-{sockets}s-c55", quadrant).ranks
        )


def test_reserve_combinations_are_refused(snc4: Topology) -> None:
    for request in (
        {"reserve_cores_per_domain": -1},
        {"reserve_cores_per_domain": 1, "reserve_cores_per_socket": 1},
        {"reserve_cores_per_domain": 1, "cores_per_socket": 40},
    ):
        with pytest.raises(PlacementError, match="invalid_reserve"):
            resolve("hbm", 1, topology=snc4, **request)
    with pytest.raises(PlacementError, match="reserve_exhausts_cores"):
        resolve("hbm", 1, topology=snc4, reserve_cores_per_domain=14)


def test_where_the_harness_runs(snc4: Topology) -> None:
    spare = [13, 27, 41, 55, 69, 83, 97, 111]
    reserved = _placement("vllm-hbm", "hbm-2s-r1d", snc4)
    assert harness_cpus(snc4, reserved) == (spare, "reserved")
    assert harness_cpus(snc4, reserved.union()) == (spare, "reserved")
    one = _placement("tinyllama-snc4", "snc4-hbm-1s-dom", snc4)
    assert harness_cpus(snc4, one) == (list(range(56, 112)), "unused_socket")
    assert harness_cpus(snc4, _placement("vllm-hbm", "hbm-2s", snc4)) == ([], "shared")


def test_the_harness_is_pinned_and_released(monkeypatch: pytest.MonkeyPatch) -> None:
    affinity = {1: {0, 1, 2, 3}}
    monkeypatch.setattr(store.os, "listdir", lambda path: [str(t) for t in affinity])
    monkeypatch.setattr(store.os, "sched_getaffinity", lambda t: affinity[t], raising=False)
    monkeypatch.setattr(
        store.os, "sched_setaffinity", lambda t, c: affinity.update({t: set(c)}), raising=False
    )
    with store._harness_affinity() as pin:
        pin([])  # a full node: nothing to pin to
        assert affinity == {1: {0, 1, 2, 3}}
        pin([3])
        affinity[2] = {3}  # a sampler thread started since inherits the pin
        assert affinity[1] == {3}
    assert affinity == {1: {0, 1, 2, 3}, 2: {0, 1, 2, 3}}


# --- thp: never ---------------------------------------------------------------------------------


@pytest.mark.parametrize("engine", sorted(ADAPTERS))
def test_every_engine_gets_the_same_outermost_wrapper(engine: str, snc4: Topology) -> None:
    base = "snc4-hbm-2s-dom" if engine == "tinyllama-snc4" else "hbm-2s"
    if engine == "tinyllama":
        base = "hbm-1s"
    plain, wrapped = _argv(engine, base, snc4), _argv(engine, f"{base}-nothp", snc4)
    assert wrapped[:3] == (sys.executable, "-I", str(Path(launch.__file__).with_name("nothp.py")))
    assert wrapped[3:] == tuple(a.replace(base, f"{base}-nothp") for a in plain)


def test_thp_is_recorded_only_when_asked_for(snc4: Topology) -> None:
    never = _placement("vllm-hbm", "hbm-2s-nothp", snc4)
    assert never.thp == never.union().thp == never.to_dict()["thp"] == "never"
    assert ResolvedPlacement.from_dict(never.to_dict()) == never
    assert "thp" not in _placement("vllm-hbm", "hbm-2s", snc4).to_dict()


def test_the_wrapper_disables_thp_for_the_command_or_does_not_run_it() -> None:
    script = Path(launch.__file__).with_name("nothp.py")
    read = "import sys; print(sys.argv[1:], [l for l in open('/proc/self/status') if 'THP' in l])"
    done = subprocess.run(
        [sys.executable, "-I", str(script), sys.executable, "-c", read, "a b"],
        capture_output=True,
        text=True,
        check=False,
    )
    if sys.platform.startswith("linux"):
        assert done.returncode == 0 and "'a b'" in done.stdout and "\\t0\\n" in done.stdout
    else:
        assert done.returncode == 125 and "not running" in done.stderr
