from __future__ import annotations

from pathlib import Path

import pytest

from bench.placement import (
    PlacementError,
    RankPlacement,
    ResolvedPlacement,
    helper_cpu,
    memory_nodes_per_rank,
    numactl_args,
    reserved_cpus,
    resolve,
    vllm_threads_bind,
)
from bench.topology import Topology, discover, fallback, virtual

FIXTURES = Path(__file__).parent / "fixtures" / "topology"


def _topo(name: str) -> Topology:
    return discover(FIXTURES / name)


def _ranks(resolved: ResolvedPlacement) -> list[tuple[int, list[int], list[int], list[int]]]:
    return [(r.socket, list(r.cpus), list(r.cpu_nodes), list(r.mem_nodes)) for r in resolved.ranks]


# (fixture, tier, sockets, socket) -> (policy, [(socket, cpus, cpu_nodes, mem_nodes), ...])
# or the PlacementError reason
CASES: dict[tuple[str, str, int, int], tuple[str, list] | str] = {
    ("quadrant-flat", "hbm", 1, 0): ("membind", [(0, [0, 1, 2, 3], [0], [2])]),
    ("quadrant-flat", "hbm", 1, 1): ("membind", [(1, [4, 5, 6, 7], [1], [3])]),
    ("quadrant-flat", "ddr", 1, 0): ("membind", [(0, [0, 1, 2, 3], [0], [0])]),
    ("quadrant-flat", "hbm", 2, 0): (
        "membind",
        [(0, [0, 1, 2, 3], [0], [2]), (1, [4, 5, 6, 7], [1], [3])],
    ),
    ("quadrant-flat", "ddr", 2, 0): (
        "membind",
        [(0, [0, 1, 2, 3], [0], [0]), (1, [4, 5, 6, 7], [1], [1])],
    ),
    ("quadrant-flat-interleaved", "hbm", 1, 0): ("membind", [(0, [0, 2, 4, 6], [0], [3])]),
    ("quadrant-flat-interleaved", "hbm", 1, 1): ("membind", [(1, [1, 3, 5, 7], [2], [1])]),
    ("quadrant-flat-interleaved", "ddr", 1, 1): ("membind", [(1, [1, 3, 5, 7], [2], [2])]),
    ("quadrant-flat-interleaved", "hbm", 2, 0): (
        "membind",
        [(0, [0, 2, 4, 6], [0], [3]), (1, [1, 3, 5, 7], [2], [1])],
    ),
    ("quadrant-flat-interleaved", "ddr", 2, 0): (
        "membind",
        [(0, [0, 2, 4, 6], [0], [0]), (1, [1, 3, 5, 7], [2], [2])],
    ),
    ("snc4-flat", "hbm", 1, 0): ("interleave", [(0, list(range(8)), [0, 1, 2, 3], [8, 9, 10, 11])]),
    ("snc4-flat", "ddr", 1, 1): (
        "interleave",
        [(1, list(range(8, 16)), [4, 5, 6, 7], [4, 5, 6, 7])],
    ),
    ("snc4-flat", "hbm", 2, 0): (
        "interleave",
        [
            (0, list(range(8)), [0, 1, 2, 3], [8, 9, 10, 11]),
            (1, list(range(8, 16)), [4, 5, 6, 7], [12, 13, 14, 15]),
        ],
    ),
    ("snc4-flat", "ddr", 2, 0): (
        "interleave",
        [
            (0, list(range(8)), [0, 1, 2, 3], [0, 1, 2, 3]),
            (1, list(range(8, 16)), [4, 5, 6, 7], [4, 5, 6, 7]),
        ],
    ),
    ("quadrant-flat", "hybrid", 1, 0): ("engine", [(0, [0, 1, 2, 3], [0], [0, 2])]),
    ("quadrant-flat", "hybrid", 2, 0): (
        "engine",
        [(0, [0, 1, 2, 3], [0], [0, 2]), (1, [4, 5, 6, 7], [1], [1, 3])],
    ),
    ("snc4-flat", "hybrid", 1, 0): (
        "engine",
        [(0, list(range(8)), [0, 1, 2, 3], [0, 1, 2, 3, 8, 9, 10, 11])],
    ),
    ("cache", "hybrid", 1, 0): "no_hbm_nodes",
    ("cache", "hybrid", 2, 0): "no_hbm_nodes",
    ("cache", "hbm", 1, 0): "no_hbm_nodes",
    ("cache", "hbm", 2, 0): "no_hbm_nodes",
    ("cache", "ddr", 1, 0): ("membind", [(0, [0, 1, 2, 3], [0], [0])]),
    ("cache", "ddr", 2, 0): ("membind", [(0, [0, 1, 2, 3], [0], [0]), (1, [4, 5, 6, 7], [1], [1])]),
    ("quadrant-flat-smt", "hbm", 1, 0): ("membind", [(0, [0, 1, 2, 3], [0], [2])]),
    ("quadrant-flat-smt", "ddr", 1, 1): ("membind", [(1, [4, 5, 6, 7], [1], [1])]),
    ("quadrant-flat-smt", "hbm", 2, 0): (
        "membind",
        [(0, [0, 1, 2, 3], [0], [2]), (1, [4, 5, 6, 7], [1], [3])],
    ),
    ("quadrant-flat-smt", "ddr", 2, 0): (
        "membind",
        [(0, [0, 1, 2, 3], [0], [0]), (1, [4, 5, 6, 7], [1], [1])],
    ),
    ("laptop", "ddr", 1, 0): ("membind", [(0, [0, 1, 2, 3], [0], [0])]),
    ("laptop", "hbm", 1, 0): "no_hbm_nodes",
    ("laptop", "ddr", 2, 0): "not_enough_sockets",
    ("laptop", "hbm", 2, 0): "not_enough_sockets",
}


def test_every_fixture_and_treatment_is_covered() -> None:
    fixtures = {p.name for p in FIXTURES.iterdir() if p.is_dir()}
    for name in fixtures:
        for tier in ("hbm", "ddr"):
            for sockets in (1, 2):
                assert any(k[:3] == (name, tier, sockets) for k in CASES), (name, tier, sockets)


@pytest.mark.parametrize("case", sorted(CASES), ids=lambda c: f"{c[0]}-{c[1]}-{c[2]}s-socket{c[3]}")
def test_treatment(case: tuple[str, str, int, int]) -> None:
    name, tier, sockets, socket = case
    expected = CASES[case]
    topo = _topo(name)

    if isinstance(expected, str):
        with pytest.raises(PlacementError) as error:
            resolve(tier, sockets, socket, topology=topo)
        assert error.value.reason == expected
        return
    policy, ranks = expected
    resolved = resolve(tier, sockets, socket, topology=topo)
    assert (resolved.tier, resolved.sockets, resolved.policy) == (tier, sockets, policy)
    assert _ranks(resolved) == ranks


def test_union_of_two_sockets_interleaves() -> None:
    resolved = resolve("hbm", 2, topology=_topo("quadrant-flat-interleaved"))
    union = resolved.union()

    assert union.policy == "interleave"
    assert _ranks(union) == [(0, [0, 1, 2, 3, 4, 5, 6, 7], [0, 2], [1, 3])]
    assert union.sockets == 2
    assert resolve("hbm", 2, topology=_topo("quadrant-flat-interleaved"), ranks="single") == union


def test_hybrid_leaves_memory_to_the_engine() -> None:
    """hybrid: both tiers' nodes of the sockets, policy `engine` kept by the union, a note that says
    so, and no numactl memory policy (only the CPU binding)."""
    from bench.placement import HYBRID_NOTE, physcpubind_arg

    union = resolve("hybrid", 2, topology=_topo("quadrant-flat"), ranks="single")
    assert (union.policy, union.notes) == ("engine", (HYBRID_NOTE,))
    assert _ranks(union) == [(0, list(range(8)), [0, 1], [0, 1, 2, 3])]
    assert physcpubind_arg(union) == "--physcpubind=0-7"
    with pytest.raises(PlacementError) as error:
        numactl_args(union)
    assert error.value.reason == "engine_memory_policy"
    assert ResolvedPlacement.from_dict(union.to_dict()) == union


def test_union_of_one_rank_is_itself() -> None:
    resolved = resolve("ddr", 1, topology=_topo("quadrant-flat"))
    assert resolved.union() is resolved


def test_reserved_cores_and_helper_cpu() -> None:
    topo = _topo("quadrant-flat")
    resolved = resolve("hbm", 2, topology=topo, reserve_cores_per_socket=1)

    assert _ranks(resolved) == [(0, [0, 1, 2], [0], [2]), (1, [4, 5, 6], [1], [3])]
    assert reserved_cpus(topo, resolved) == [3, 7]
    assert helper_cpu(topo, resolved) == 3
    assert helper_cpu(topo, resolved.union()) == 3

    one = resolve("ddr", 1, 1, topology=topo, reserve_cores_per_socket=2)
    assert one.ranks[0].cpus == (4, 5)
    assert helper_cpu(topo, one) == 6


def test_reserved_cores_follow_socket_numbering_not_cpu_numbering() -> None:
    topo = _topo("quadrant-flat-interleaved")
    resolved = resolve("hbm", 2, topology=topo, reserve_cores_per_socket=1)

    assert [r.cpus for r in resolved.ranks] == [(0, 2, 4), (1, 3, 5)]
    assert helper_cpu(topo, resolved) == 6


def test_reserved_cores_with_smt_use_first_siblings() -> None:
    topo = _topo("quadrant-flat-smt")
    resolved = resolve("ddr", 1, topology=topo, reserve_cores_per_socket=1)

    assert resolved.ranks[0].cpus == (0, 1, 2)
    assert helper_cpu(topo, resolved) == 3


def test_no_reserve_means_no_helper_cpu() -> None:
    topo = _topo("quadrant-flat")
    assert helper_cpu(topo, resolve("hbm", 1, topology=topo)) is None


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"tier": "cxl", "sockets": 1}, "unknown_tier"),
        ({"tier": "hbm", "sockets": 0}, "invalid_sockets"),
        ({"tier": "hbm", "sockets": 3}, "not_enough_sockets"),
        ({"tier": "hbm", "sockets": 1, "socket": 5}, "no_such_socket"),
        ({"tier": "hbm", "sockets": 1, "reserve_cores_per_socket": 4}, "reserve_exhausts_cores"),
        ({"tier": "hbm", "sockets": 1, "reserve_cores_per_socket": -1}, "invalid_reserve"),
        ({"tier": "hbm", "sockets": 1, "ranks": "per-rank"}, "invalid_ranks"),
    ],
)
def test_named_errors(kwargs: dict, reason: str) -> None:
    with pytest.raises(PlacementError) as error:
        resolve(topology=_topo("quadrant-flat"), **kwargs)
    assert error.value.reason == reason
    assert reason in str(error.value)


def test_cpuset_outside_allocation_is_an_error(tmp_path: Path) -> None:
    import shutil

    root = tmp_path / "node"
    shutil.copytree(FIXTURES / "quadrant-flat", root)
    (root / "proc/self").mkdir(parents=True)
    (root / "proc/self/status").write_text(
        "Cpus_allowed_list:\t0\nMems_allowed_list:\t0-3\n", encoding="utf-8"
    )
    topo = discover(root)

    with pytest.raises(PlacementError) as error:
        resolve("hbm", 1, topology=topo)
    assert error.value.reason == "cpus_not_allowed"

    (root / "proc/self/status").write_text(
        "Cpus_allowed_list:\t0-7\nMems_allowed_list:\t0-1\n", encoding="utf-8"
    )
    with pytest.raises(PlacementError) as error:
        resolve("hbm", 1, topology=discover(root))
    assert error.value.reason == "mems_not_allowed"
    assert resolve("ddr", 1, topology=discover(root)).ranks[0].mem_nodes == (0,)


def test_hbm_without_distances_is_a_named_error(tmp_path: Path) -> None:
    import shutil

    root = tmp_path / "node"
    shutil.copytree(FIXTURES / "quadrant-flat", root)
    for path in (root / "sys/devices/system/node").glob("node*/distance"):
        path.unlink()

    with pytest.raises(PlacementError) as error:
        resolve("hbm", 1, topology=discover(root))
    assert error.value.reason == "hbm_pairing_unknown"


def test_laptop_fallback_and_virtual_topologies() -> None:
    local = fallback("/nonexistent-root", cpu_count=4)
    assert _ranks(resolve("ddr", 1, topology=local)) == [(0, [0, 1, 2, 3], [0], [0])]
    with pytest.raises(PlacementError) as error:
        resolve("hbm", 1, topology=local)
    assert error.value.reason == "no_hbm_nodes"

    two = virtual(2, 2)
    assert vllm_threads_bind(resolve("ddr", 2, topology=two)) == "0-1|2-3"
    with pytest.raises(PlacementError):
        resolve("hbm", 2, topology=two)


# --- renderers ------------------------------------------------------------


def test_numactl_args_one_socket() -> None:
    assert numactl_args(resolve("hbm", 1, topology=_topo("quadrant-flat"))) == [
        "--physcpubind=0-3",
        "--membind=2",
    ]
    assert numactl_args(resolve("hbm", 1, 1, topology=_topo("quadrant-flat-interleaved"))) == [
        "--physcpubind=1,3,5,7",
        "--membind=1",
    ]
    assert numactl_args(resolve("hbm", 1, topology=_topo("snc4-flat"))) == [
        "--physcpubind=0-7",
        "--interleave=8,9,10,11",
    ]
    assert numactl_args(
        resolve("ddr", 1, topology=_topo("quadrant-flat-smt"), reserve_cores_per_socket=1)
    ) == [
        "--physcpubind=0-2",
        "--membind=0",
    ]


def test_numactl_args_two_sockets_needs_the_union() -> None:
    resolved = resolve("hbm", 2, topology=_topo("quadrant-flat"))

    with pytest.raises(PlacementError) as error:
        numactl_args(resolved)
    assert error.value.reason == "multi_rank_numactl"
    assert numactl_args(resolved.union()) == ["--physcpubind=0-7", "--interleave=2,3"]
    assert numactl_args(resolved.ranks[1]) == ["--physcpubind=4-7", "--membind=3"]
    assert numactl_args(resolve("ddr", 2, topology=_topo("snc4-flat"), ranks="single")) == [
        "--physcpubind=0-15",
        "--interleave=0,1,2,3,4,5,6,7",
    ]


def test_numactl_args_for_a_bare_rank() -> None:
    rank = RankPlacement(socket=0, cpus=[0, 1], cpu_nodes=[0], mem_nodes=[2, 3])
    assert numactl_args(rank) == ["--physcpubind=0-1", "--interleave=2,3"]


def test_vllm_threads_bind() -> None:
    assert (
        vllm_threads_bind(
            resolve("hbm", 2, topology=_topo("quadrant-flat"), reserve_cores_per_socket=1)
        )
        == "0-2|4-6"
    )
    assert vllm_threads_bind(resolve("hbm", 1, topology=_topo("quadrant-flat"))) == "0-3"
    assert (
        vllm_threads_bind(resolve("hbm", 2, topology=_topo("quadrant-flat-interleaved")))
        == "0,2,4,6|1,3,5,7"
    )


def test_memory_nodes_per_rank() -> None:
    assert memory_nodes_per_rank(resolve("hbm", 2, topology=_topo("quadrant-flat"))) == "2|3"
    assert (
        memory_nodes_per_rank(resolve("hbm", 2, topology=_topo("quadrant-flat-interleaved")))
        == "3|1"
    )
    assert (
        memory_nodes_per_rank(resolve("hbm", 2, topology=_topo("snc4-flat")))
        == "8,9,10,11|12,13,14,15"
    )
    assert memory_nodes_per_rank(resolve("ddr", 1, 1, topology=_topo("snc4-flat"))) == "4,5,6,7"
