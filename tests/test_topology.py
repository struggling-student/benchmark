from __future__ import annotations

import filecmp
import importlib.util
import io
import json
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from bench import topology as topology_module
from bench.topology import discover, fallback, format_cpulist, parse_cpulist, virtual

FIXTURES = Path(__file__).parent / "fixtures" / "topology"
SRC = Path(__file__).resolve().parents[1] / "src" / "bench"


def _make_fixtures():
    spec = importlib.util.spec_from_file_location(
        "make_topology_fixtures", FIXTURES / "make_fixtures.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


make_fixtures = _make_fixtures()


def _fixture(name: str):
    return discover(FIXTURES / name)


# name: (cpu nodes, memory-only nodes, sockets, hbm_mode, snc_per_socket, smt, xeon_max, amx_tile)
EXPECTED = {
    "quadrant-flat": ([0, 1], [2, 3], [0, 1], "flat", 1, False, True, True),
    "quadrant-flat-interleaved": ([0, 2], [1, 3], [0, 1], "flat", 1, False, True, True),
    "snc4-flat": (list(range(8)), list(range(8, 16)), [0, 1], "flat", 4, False, True, True),
    "cache": ([0, 1], [], [0, 1], "cache", 1, False, True, True),
    "quadrant-flat-smt": ([0, 1], [2, 3], [0, 1], "flat", 1, True, True, True),
    "laptop": ([0], [], [0], None, 1, False, False, False),
}


def test_every_fixture_has_an_expectation() -> None:
    on_disk = sorted(p.name for p in FIXTURES.iterdir() if p.is_dir())
    assert on_disk == sorted(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_discovery_on_fixture(name: str) -> None:
    cpu_nodes, memory_only, sockets, mode, snc, smt, xeon_max, amx = EXPECTED[name]
    topo = _fixture(name)

    assert topo.source == "sysfs"
    assert [n.id for n in topo.cpu_nodes] == cpu_nodes
    assert [n.id for n in topo.memory_only_nodes] == memory_only
    assert list(topo.sockets) == sockets
    assert topo.hbm_mode == mode
    assert topo.snc_per_socket == snc
    assert topo.smt is smt
    assert topo.xeon_max is xeon_max
    assert topo.isa is not None and topo.isa["amx_tile"] is amx
    assert topo.isa_source == "proc_cpuinfo"
    assert topo.warnings == ()
    assert all(n.mem_total_kib and n.mem_total_kib > 0 for n in topo.nodes)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_snapshot_is_json_and_records_the_distance_matrix(name: str) -> None:
    topo = _fixture(name)
    snapshot = json.loads(json.dumps(topo.snapshot()))

    assert snapshot["schema"] == "bench.topology/1"
    matrix = snapshot["distance_matrix"]
    assert matrix["nodes"] == [n.id for n in topo.nodes]
    assert len(matrix["rows"]) == len(topo.nodes)
    for row in matrix["rows"]:
        assert len(row) == len(topo.nodes) and None not in row
    assert all(p["verified"] is False for p in snapshot["pairing"])


def test_pairing_follows_distance_not_numbering() -> None:
    topo = _fixture("quadrant-flat-interleaved")

    pairs = {p.memory_node: (p.cpu_node, p.socket) for p in topo.pairings}
    # HBM node 3 is nearest CPU node 0 (socket 0), HBM node 1 nearest CPU node 2 (socket 1).
    assert pairs == {1: (2, 1), 3: (0, 0)}
    assert topo.memory_nodes_of_socket(0) == (3,)
    assert topo.memory_nodes_of_socket(1) == (1,)
    assert topo.socket_of_node(1) == 1
    assert topo.physical_cores_of_socket(0) == (0, 2, 4, 6)
    assert topo.physical_cores_of_socket(1) == (1, 3, 5, 7)


def test_quadrant_pairing() -> None:
    topo = _fixture("quadrant-flat")

    assert {p.memory_node: p.cpu_node for p in topo.pairings} == {2: 0, 3: 1}
    assert topo.memory_nodes_of_socket(0) == (2,)
    assert topo.memory_nodes_of_socket(1) == (3,)


def test_snc4_pairs_each_hbm_node_with_its_sub_node() -> None:
    topo = _fixture("snc4-flat")

    assert {p.memory_node: p.cpu_node for p in topo.pairings} == {8 + i: i for i in range(8)}
    assert topo.cpu_nodes_of_socket(0) == (0, 1, 2, 3)
    assert topo.cpu_nodes_of_socket(1) == (4, 5, 6, 7)
    assert topo.memory_nodes_of_socket(0) == (8, 9, 10, 11)
    assert topo.memory_nodes_of_socket(1) == (12, 13, 14, 15)
    assert topo.memory_nodes_of_cpu_node(5) == (13,)
    assert all(p.tied_with == () for p in topo.pairings)


def test_smt_first_sibling_only() -> None:
    topo = _fixture("quadrant-flat-smt")

    assert topo.physical_cores_of_socket(0) == (0, 1, 2, 3)
    assert topo.logical_cpus_of_socket(0) == (0, 1, 2, 3, 8, 9, 10, 11)
    assert topo.cpu(9).siblings == (1, 9)
    assert not topo.cpu(9).is_primary


def test_memtotal_per_node() -> None:
    topo = _fixture("quadrant-flat")

    assert topo.node(0).mem_total_kib == 16 * 1024 * 1024
    assert topo.node(2).mem_total_kib == 4 * 1024 * 1024


def test_committed_fixtures_match_the_generator(tmp_path: Path) -> None:
    make_fixtures.generate(tmp_path)
    for name in EXPECTED:
        comparison = filecmp.dircmp(tmp_path / name, FIXTURES / name)
        stack = [comparison]
        while stack:
            current = stack.pop()
            assert not current.left_only and not current.right_only, current.left
            _, mismatch, errors = filecmp.cmpfiles(
                current.left, current.right, current.common_files, shallow=False
            )
            assert not mismatch and not errors, (current.left, mismatch, errors)
            stack.extend(current.subdirs.values())


def _write_variant(tmp_path: Path, base: str, **changes) -> Path:
    spec = make_fixtures.specs()[base]
    for key, value in changes.items():
        setattr(spec, key, value)
    make_fixtures.write(spec, tmp_path)
    return tmp_path


def test_tied_distance_is_broken_by_lowest_id_and_warned(tmp_path: Path) -> None:
    root = _write_variant(
        tmp_path,
        "quadrant-flat",
        distance={
            0: [10, 21, 13, 23],
            1: [21, 10, 13, 13],
            2: [13, 13, 10, 23],
            3: [23, 13, 23, 10],
        },
    )
    topo = discover(root)
    node2 = next(p for p in topo.pairings if p.memory_node == 2)

    assert (node2.cpu_node, node2.socket, node2.tied_with) == (0, 0, (1,))
    assert any("equally near" in w and "different sockets" in w for w in topo.warnings)


def test_missing_distance_leaves_memory_nodes_unpaired(tmp_path: Path) -> None:
    root = _write_variant(tmp_path, "quadrant-flat")
    for path in (root / "sys/devices/system/node").glob("node*/distance"):
        path.unlink()
    topo = discover(root)

    assert all(p.socket is None for p in topo.pairings)
    assert topo.snapshot()["distance_matrix"] is None
    assert any("no NUMA distance table" in w for w in topo.warnings)


def test_allowed_cpus_and_mems_from_proc_self_status(tmp_path: Path) -> None:
    root = _write_variant(tmp_path, "quadrant-flat")
    (root / "proc/self").mkdir(parents=True)
    (root / "proc/self/status").write_text(
        "Name:\tpython\nCpus_allowed_list:\t0-3\nMems_allowed_list:\t0,2\n", encoding="utf-8"
    )
    topo = discover(root)

    assert topo.allowed_cpus == (0, 1, 2, 3)
    assert topo.allowed_mems == (0, 2)
    assert topo.snapshot()["allowed_cpus"] == "0-3"


def test_non_xeon_max_memory_only_nodes_are_flagged(tmp_path: Path) -> None:
    root = _write_variant(tmp_path, "quadrant-flat", model="Some Other CPU")
    topo = discover(root)

    assert topo.hbm_mode == "flat"
    assert any("not a Xeon Max" in w for w in topo.warnings)


def test_missing_sysfs_falls_back_to_one_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(topology_module.os, "cpu_count", lambda: 6)
    topo = discover(tmp_path)

    assert topo.source == "fallback"
    assert len(topo.nodes) == 1 and len(topo.cpus) == 6
    assert topo.smt is None
    assert topo.hbm_mode is None
    assert topo.isa is None
    assert any("not provable" in w for w in topo.warnings)
    # the clustering is unknown here: null with a warning, never a guessed 1 (review F19)
    assert topo.snc_per_socket is None
    assert topo.snapshot()["snc_per_socket"] is None
    assert any("snc_per_socket is unknown" in w for w in topo.warnings)
    assert not any("different CPU node counts" in w for w in topo.warnings)
    json.dumps(topo.snapshot())


def test_macos_fallback_reads_sysctl_and_never_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(topology_module.platform, "system", lambda: "Darwin")
    values = {
        "machdep.cpu.brand_string": "Synthetic Intel Mac CPU",
        "machdep.cpu.features": "FPU SSE2 AVX1.0",
        "machdep.cpu.leaf7_features": "AVX2 AVX512F",
    }
    monkeypatch.setattr(topology_module, "_sysctl", values.get)
    topo = fallback("/", cpu_count=4)

    assert topo.cpu_model == "Synthetic Intel Mac CPU"
    assert topo.isa == {"avx512f": True, "amx_tile": False, "amx_int8": False, "amx_bf16": False}
    assert topo.isa_source == "sysctl"

    monkeypatch.setattr(topology_module, "_sysctl", lambda name: None)
    topo = fallback("/", cpu_count=4)
    assert topo.isa is None and topo.cpu_model is None


def test_live_discovery_never_fails() -> None:
    topo = discover()
    json.dumps(topo.snapshot())
    assert topo.cpus


def test_virtual_topology() -> None:
    topo = virtual(2, 3)

    assert topo.source == "virtual"
    assert list(topo.sockets) == [0, 1]
    assert topo.physical_cores_of_socket(1) == (3, 4, 5)
    assert topo.memory_only_nodes == ()
    with pytest.raises(ValueError):
        virtual(0, 4)


def test_cli_prints_snapshot() -> None:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        assert topology_module.main(["--root", str(FIXTURES / "snc4-flat")]) == 0
    snapshot = json.loads(buffer.getvalue())

    assert snapshot["snc_per_socket"] == 4
    assert [s["memory_only_nodes"] for s in snapshot["sockets"]] == [
        [8, 9, 10, 11],
        [12, 13, 14, 15],
    ]


@pytest.mark.parametrize(
    ("text", "ids"),
    [
        ("0-3,8-11", [0, 1, 2, 3, 8, 9, 10, 11]),
        ("5", [5]),
        ("", []),
        ("\n", []),
        ("1,3,5", [1, 3, 5]),
    ],
)
def test_cpulist_round_trip(text: str, ids: list[int]) -> None:
    assert parse_cpulist(text) == ids
    assert parse_cpulist(format_cpulist(ids)) == ids


def test_format_cpulist() -> None:
    assert format_cpulist([3, 0, 1, 2, 8]) == "0-3,8"
    assert format_cpulist([1, 3, 5, 7]) == "1,3,5,7"
    assert format_cpulist([4, 5]) == "4-5"


_REPO = SRC.parents[1]

# Patterns of the earlier narrow guards (topology.py/placement.py and perf.py/markers.py),
# now applied to every module of the package and to slurm/*.py (review F20).
_LITERAL_PATTERNS = (
    r"node[s]?\s*=\s*\[?[0-9]",
    r"\b(?:node|nodes)\b.*=.*\b[0-9]+\b",
    r"\b(?:node|nodes|socket|sockets)\s*=\s*\[?\(?[0-9]",
    r"\b(?:cores|cores_per_socket|physical_cores|cpu_count|n_cores|num_cores)\s*=\s*[0-9]{2,}",
)

# (file relative to the repository, stripped source line) -> why it is not a hard-coded
# node id or core count.
_LITERAL_ALLOWLIST = {
    (
        "src/bench/config.py",
        "socket = 0",
    ): "default socket ordinal of a one-socket placement config, not a NUMA node id",
    (
        "src/bench/engines/vllm_patch.py",
        "per_rank[rank][node] = per_rank[rank].get(node, 0) + size",
    ): "byte accumulator: 0 is the initial sum, `node` is a measured key",
    (
        "src/bench/monitor/placement.py",
        "by_node[node] = by_node.get(node, 0) + size",
    ): "byte accumulator: 0 is the initial sum, `node` is a measured key",
    (
        "src/bench/monitor/placement.py",
        "others[node] = others.get(node, 0) + size",
    ): "byte accumulator: 0 is the initial sum, `node` is a measured key",
}


def test_no_node_literals_in_source() -> None:
    files = sorted((_REPO / "src" / "bench").rglob("*.py")) + sorted((_REPO / "slurm").glob("*.py"))
    assert len(files) > 15
    found = []
    for path in files:
        relative = path.relative_to(_REPO).as_posix()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if any(re.search(p, line) for p in _LITERAL_PATTERNS):
                if (relative, line.strip()) not in _LITERAL_ALLOWLIST:
                    found.append(f"{relative}:{number}: {line.strip()}")
    assert not found, found
