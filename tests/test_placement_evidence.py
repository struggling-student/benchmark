"""Placement evidence monitor (WP-4.3, ADR-034): parsers, tiers, snapshots, graceful degradation.

Everything runs on recorded text under `tests/fixtures/numa/` (hand-made, shaped like Linux 5.x/6.x
output on a Quadrant-flat node) and on the sysfs topology fixtures of `tests/fixtures/topology/`.
No live process is read.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import os
import re
import shutil
from pathlib import Path

import pytest

from bench.monitor import MonitorContext
from bench.monitor.placement import (
    PlacementMonitor,
    aggregate_by_socket,
    aggregate_by_tier,
    compare_to_request,
    find_descendants,
    landing_pattern,
    parse_numa_maps,
    parse_numastat,
    tier_of_node,
)
from bench.placement import resolve
from bench.topology import Topology, discover, fallback

HERE = Path(__file__).parent
NUMA = HERE / "fixtures" / "numa"
TOPO = HERE / "fixtures" / "topology"
SRC = HERE.parent / "src" / "bench"

PAGE = 4096
MIB = 1024 * 1024


def topo(name: str = "quadrant-flat") -> Topology:
    return discover(TOPO / name)


def maps_text(case: str, pid: int) -> str:
    return (NUMA / case / "proc" / str(pid) / "numa_maps").read_text()


def numastat_for(case: str):
    def read(pid: int) -> str | None:
        path = NUMA / case / "numastat" / f"{pid}.txt"
        return path.read_text() if path.exists() else None

    return read


def context(
    tmp_path: Path,
    *,
    tier: str = "hbm",
    sockets: int = 1,
    socket: int = 0,
    topology: Topology | None = None,
    warmup: int = 1,
    measured: int = 2,
    layout: str = "quadrant-flat",
) -> MonitorContext:
    topology = topology if topology is not None else topo(layout)
    placement = (
        resolve(tier, sockets, socket, topology=topology)
        if sockets == 1
        else resolve(tier, sockets, topology=topology)
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    return MonitorContext(
        run_id="r1",
        run_dir=run_dir,
        output_dir=run_dir,
        placement=placement,
        topology=topology,
        interval_ms=100,
        perf_cycle=("mem", "compute", "none"),
        warmup_requests=warmup,
        measured_requests=measured,
    )


def monitor(case: str, **kwargs) -> PlacementMonitor:
    return PlacementMonitor(
        proc_root=NUMA / case / "proc",
        numastat=numastat_for(case),
        page_size=PAGE,
        **kwargs,
    )


def run_lifecycle(mon: PlacementMonitor, ctx: MonitorContext, pid: int, *, done: bool = False):
    mon.start(ctx)
    mon.on_process(pid)
    total = ctx.warmup_requests + ctx.measured_requests
    for k in range(total):
        mon.on_ready(k, None if k < ctx.warmup_requests else "mem")
    if done:
        mon.on_done(total)
    return mon.stop()


def document(ctx: MonitorContext) -> dict:
    return json.loads((ctx.output_dir / "placement.json").read_text())


# --------------------------------------------------------------------------------------------------
# numa_maps parser

HBM_NODE0 = {
    "file": (50 + 400) * PAGE,
    "heap": 1200 * PAGE,
    "stack": 12 * PAGE,
    "anon": 3000 * PAGE,
}


def test_parse_numa_maps_bound_to_hbm() -> None:
    parsed = parse_numa_maps(maps_text("hbm_bound", 1000))

    assert sorted(parsed.bytes_by_node) == [0, 2]
    node0 = parsed.bytes_by_node[0]
    assert {k: node0[k] for k in HBM_NODE0} == HBM_NODE0
    assert node0["total"] == sum(HBM_NODE0.values()) == 19_095_552
    assert node0["huge"] == 0
    assert parsed.bytes_by_node[2]["anon"] == (2228224 + 1000) * PAGE
    assert parsed.bytes_by_node[2]["total"] == 9_130_901_504
    assert parsed.total() == 19_095_552 + 9_130_901_504
    assert parsed.bytes_by_policy == {"default": 19_095_552, "bind": 9_130_901_504}
    assert parsed.mappings == 7
    assert parsed.warnings == []


def test_parse_numa_maps_huge_pages_use_the_kernel_page_size() -> None:
    parsed = parse_numa_maps(maps_text("hugepages", 3000))

    node2, node3 = parsed.bytes_by_node[2], parsed.bytes_by_node[3]
    assert node2["huge"] == 2048 * 2 * MIB  # hugetlb 2 MiB pages
    assert node3["huge"] == 4 * 1024 * MIB  # hugetlb 1 GiB pages
    # an anonymous hugetlb mapping has a `file=/anon_hugepage` name but only anonymous pages
    assert node2["file"] == 0
    assert node2["anon"] == 2048 * 2 * MIB + 262144 * PAGE
    assert node3["total"] == node3["anon"] == 4 * 1024 * MIB
    # `huge` is a subset of the kinds, never added to the total twice
    assert node2["total"] == node2["anon"]


def test_parse_numa_maps_interleave_policy_and_split_counts() -> None:
    parsed = parse_numa_maps(maps_text("interleaved", 4000))
    assert parsed.bytes_by_node[2]["anon"] == parsed.bytes_by_node[3]["anon"] == 500000 * PAGE
    assert parsed.bytes_by_policy["interleave"] == 1_000_000 * PAGE


def test_parse_numa_maps_without_page_size() -> None:
    text = "7f00 default anon=10 N1=10\n7f01 default anon=2 N1=2 kernelpagesize_kB=4\n"

    assumed = parse_numa_maps(text, default_page_size=65536)
    assert assumed.bytes_by_node[1]["total"] == 10 * 65536 + 2 * 4096
    assert "system page size" in assumed.warnings[0]

    skipped = parse_numa_maps(text)  # no default: nothing is invented
    assert skipped.bytes_by_node[1]["total"] == 2 * 4096
    assert "not counted" in skipped.warnings[0]


def test_parse_numa_maps_empty_and_unmapped_lines() -> None:
    assert parse_numa_maps("").bytes_by_node == {}
    # a mapping with no resident page has no N<node>= token
    parsed = parse_numa_maps("7f00 default file=/lib/x mapped=0\n")
    assert parsed.bytes_by_node == {} and parsed.mappings == 1


# --------------------------------------------------------------------------------------------------
# numastat parser


def test_parse_numastat_matches_numa_maps_within_its_resolution() -> None:
    parsed = parse_numastat((NUMA / "hbm_bound" / "numastat" / "1000.txt").read_text())
    assert parsed is not None
    assert (parsed.pid, parsed.comm, parsed.nodes) == (1000, "llamacpp_driver", [0, 1, 2, 3])
    from_maps = parse_numa_maps(maps_text("hbm_bound", 1000)).total_by_node()
    total = parsed.total_by_node()
    assert total is not None
    for node, size in from_maps.items():
        assert abs(total[node] - size) <= MIB * 0.005 + 1  # two decimals of a MiB
    assert total[1] == total[3] == 0
    assert set(parsed.rows) == {"Huge", "Heap", "Stack", "Private", "Total"}
    assert parsed.rows["Heap"][0] == round(4.69 * MIB)
    assert parsed.total_bytes == round(8726.12 * MIB)


def test_parse_numastat_no_table() -> None:
    assert parse_numastat("") is None
    assert parse_numastat("numastat: no such process\n") is None


def test_parse_numastat_inline_sample() -> None:
    text = (
        "\nPer-node process memory usage (in MBs) for PID 77 (python3)\n"
        "                           Node 0          Node 1           Total\n"
        "                  --------------- --------------- ---------------\n"
        "Huge                         0.00            0.00            0.00\n"
        "Private                      1.50            2.25            3.75\n"
        "----------------  --------------- --------------- ---------------\n"
        "Total                        1.50            2.25            3.75\n"
    )
    parsed = parse_numastat(text)
    assert parsed is not None
    assert parsed.rows["Total"] == {0: round(1.5 * MIB), 1: round(2.25 * MIB)}


# --------------------------------------------------------------------------------------------------
# tiers and sockets come from the topology


def test_tier_of_node_from_topology() -> None:
    quadrant = topo("quadrant-flat")
    memory_only = {n.id for n in quadrant.memory_only_nodes}
    cpu = {n.id for n in quadrant.cpu_nodes}
    assert memory_only and cpu
    assert {tier_of_node(quadrant, n) for n in memory_only} == {"hbm"}
    assert {tier_of_node(quadrant, n) for n in cpu} == {"ddr"}
    assert tier_of_node(quadrant, 99) is None


def test_aggregate_by_tier_and_socket_quadrant_flat() -> None:
    topology = topo("quadrant-flat")
    # a distinct byte count per node: 1, 2, 4, 8 for nodes 0..3
    by_node = {0: 1, 1: 2, 2: 4, 3: 8}
    assert aggregate_by_tier(by_node, topology) == {"hbm": 12, "ddr": 3, "unknown": 0}
    # each HBM node belongs to the socket of its paired CPU node (ADR-018)
    expected = {0: 0, 1: 1, 2: 0, 3: 1}
    assert aggregate_by_socket(by_node, topology) == {
        "0": by_node[0] + by_node[2],
        "1": by_node[1] + by_node[3],
    }
    assert {n: topology.socket_of_node(n) for n in by_node} == expected


def test_aggregate_with_interleaved_numbering() -> None:
    topology = topo("quadrant-flat-interleaved")
    by_node = {n.id: 10**n.id for n in topology.nodes}
    tiers = aggregate_by_tier(by_node, topology)
    assert tiers["hbm"] == sum(by_node[n.id] for n in topology.memory_only_nodes)
    assert tiers["ddr"] == sum(by_node[n.id] for n in topology.cpu_nodes)
    sockets = aggregate_by_socket(by_node, topology)
    assert sockets is not None
    for socket in topology.sockets:
        owned = [n.id for n in topology.nodes if topology.socket_of_node(n.id) == socket]
        assert sockets[str(socket)] == sum(by_node[n] for n in owned)


def test_aggregate_snc4() -> None:
    topology = topo("snc4-flat")
    by_node = {n.id: 1 for n in topology.nodes}
    assert aggregate_by_tier(by_node, topology) == {
        "hbm": len(topology.memory_only_nodes),
        "ddr": len(topology.cpu_nodes),
        "unknown": 0,
    }
    sockets = aggregate_by_socket(by_node, topology)
    assert sockets is not None and sum(sockets.values()) == len(topology.nodes)
    assert set(sockets) == {str(s) for s in topology.sockets}


def test_cache_mode_has_no_hbm_nodes() -> None:
    topology = topo("cache")
    by_node = {n.id: 5 for n in topology.nodes}
    tiers = aggregate_by_tier(by_node, topology)
    assert tiers["hbm"] is None  # HBM is a cache here: not visible per node
    assert tiers["ddr"] == 5 * len(topology.nodes)


def test_unknown_node_and_missing_topology() -> None:
    topology = topo("quadrant-flat")
    assert aggregate_by_tier({77: 3}, topology)["unknown"] == 3
    assert aggregate_by_socket({77: 3}, topology) == {"unknown": 3}
    assert aggregate_by_tier({0: 3}, None) == {"hbm": None, "ddr": None, "unknown": 3}
    assert aggregate_by_socket({0: 3}, None) is None
    synthetic = fallback(TOPO / "laptop")
    assert tier_of_node(synthetic, 0) is None  # synthetic topology: tiers are not provable


# --------------------------------------------------------------------------------------------------
# requested vs measured


def test_compare_to_request_bound_and_landed() -> None:
    topology = topo("quadrant-flat")
    placement = resolve("hbm", 1, 0, topology=topology)
    rank = placement.ranks[0]
    bound = parse_numa_maps(maps_text("hbm_bound", 1000)).total_by_node()
    landed = parse_numa_maps(maps_text("ddr_landed", 1100)).total_by_node()

    good = compare_to_request(
        bound, rank.mem_nodes, topology, requested_tier="hbm", cpu_nodes=rank.cpu_nodes
    )
    assert good["bytes_total"] == 19_095_552 + 9_130_901_504
    assert good["bytes_on_requested_nodes"] == 9_130_901_504
    assert good["share_on_requested_nodes"] == pytest.approx(0.99791, abs=1e-5)
    assert good["share_on_requested_tier"] == good["share_on_requested_nodes"]
    assert good["bytes_on_other_nodes_by_tier"] == {"hbm": 0, "ddr": 19_095_552, "unknown": 0}
    assert good["bytes_on_cpu_nodes"] == 19_095_552

    bad = compare_to_request(
        landed, rank.mem_nodes, topology, requested_tier="hbm", cpu_nodes=rank.cpu_nodes
    )
    assert bad["bytes_on_requested_nodes"] == 24 * PAGE
    assert bad["share_on_requested_nodes"] < 0.0001
    assert bad["bytes_on_other_nodes_by_tier"]["ddr"] == bad["bytes_total"] - 24 * PAGE
    assert bad["bytes_on_cpu_nodes"] == bad["bytes_on_other_nodes_by_tier"]["ddr"]

    pattern = landing_pattern(landed, topology, rank.cpu_nodes)
    assert pattern["dominant_tier"] == "ddr"
    assert pattern["dominant_node"] == rank.cpu_nodes[0]
    assert pattern["share_on_cpu_nodes"] > 0.999
    assert landing_pattern(bound, topology, rank.cpu_nodes)["dominant_tier"] == "hbm"


def test_compare_to_request_for_hybrid_has_no_tier_share() -> None:
    """hybrid requests both tiers: the share on "the" tier is None (not 0), nodes are scored."""
    topology = topo("quadrant-flat")
    rank = resolve("hybrid", 1, 0, topology=topology).ranks[0]
    split = {rank.cpu_nodes[0]: 3 * PAGE, rank.mem_nodes[-1]: PAGE}
    out = compare_to_request(split, rank.mem_nodes, topology, requested_tier="hybrid")
    assert out["share_on_requested_tier"] is None and out["bytes_on_requested_tier"] is None
    assert out["share_on_requested_nodes"] == 1.0


def test_compare_to_request_without_bytes_or_topology() -> None:
    empty = compare_to_request({}, [2], topo(), requested_tier="hbm")
    assert empty["share_on_requested_nodes"] is None and empty["share_on_requested_tier"] is None
    no_topology = compare_to_request({0: 4, 2: 4}, [2], None, requested_tier="hbm")
    assert no_topology["share_on_requested_nodes"] == 0.5  # node ids need no topology
    assert no_topology["share_on_requested_tier"] is None  # the tier does
    assert landing_pattern({0: 4}, None, [0])["dominant_tier"] is None
    tie = landing_pattern({0: 4, 2: 4}, topo(), [0])
    assert tie["dominant_tier"] is None


# --------------------------------------------------------------------------------------------------
# process tree


def test_find_descendants() -> None:
    root = NUMA / "vllm_two_workers" / "proc"
    assert find_descendants(2000, root) == [2001, 2002, 2003]
    assert find_descendants(2001, root) == [2003]
    assert find_descendants(2003, root) == []
    assert find_descendants(31337, root) == []
    assert find_descendants(1, NUMA / "no-such-root") == []


# --------------------------------------------------------------------------------------------------
# monitor, end to end on recorded trees


def test_monitor_process_bound_to_hbm(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    result = run_lifecycle(monitor("hbm_bound"), ctx, 1000)
    doc = document(ctx)

    assert result.name == "placement"
    assert Path("placement.json") in result.files
    assert result.warnings == ()
    assert doc["schema_version"] == "1.0"
    assert doc["requested"]["tier"] == "hbm" and doc["requested"]["wrapper_argv"] is None

    moments = [(s["when"], s["source"], s["request_index"]) for s in doc["snapshots"]]
    assert moments == [
        ("after_load", "on_ready_first", 0),
        ("after_run", "on_ready_last", 2),
    ]
    snap = doc["snapshots"][0]
    assert (snap["pid"], snap["role"], snap["rank"], snap["comm"]) == (
        1000,
        "main",
        None,
        "llamacpp_driver",
    )
    assert snap["numa_maps_bytes"]["2"]["anon"] == 9_130_901_504
    assert snap["numastat_bytes"]["2"] == round(8707.91 * MIB)
    assert snap["policy_bytes"] == {"bind": 9_130_901_504, "default": 19_095_552}

    for when in ("after_load", "after_run"):
        block = doc["measured"][when]
        assert block["bytes_by_tier"] == {"hbm": 9_130_901_504, "ddr": 19_095_552, "unknown": 0}
        assert block["bytes_by_socket"] == {"0": 9_130_901_504 + 19_095_552}
        assert block["share_on_requested_tier"] == pytest.approx(0.99791, abs=1e-5)
        assert block["requested"]["mem_nodes"] == list(ctx.placement.mem_nodes)
        assert (
            block["per_process"][0]["share_on_requested_nodes"] == block["share_on_requested_nodes"]
        )
        assert block["processes_without_evidence"] == []
    assert result.summary["rss_by_node_bytes"] == {"0": 19_095_552, "2": 9_130_901_504}

    # raw text is kept, byte for byte
    raw = doc["snapshots"][0]["raw_files"]
    with gzip.open(ctx.run_dir / raw["numa_maps"], "rt") as handle:
        assert handle.read() == maps_text("hbm_bound", 1000)
    assert (ctx.run_dir / raw["numastat"]).read_text().startswith("Per-node process memory usage")
    for file in result.files:
        assert (ctx.run_dir / file).exists()


def test_monitor_process_that_landed_on_ddr(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    run_lifecycle(monitor("ddr_landed"), ctx, 1100)
    block = document(ctx)["measured"]["after_load"]

    assert block["share_on_requested_tier"] < 0.0001
    assert block["bytes_by_tier"]["ddr"] > 100 * block["bytes_by_tier"]["hbm"]
    process = block["per_process"][0]
    assert process["landing"]["dominant_tier"] == "ddr"
    assert process["landing"]["share_on_cpu_nodes"] > 0.999
    assert process["bytes_on_cpu_nodes"] == block["bytes_on_other_nodes_by_tier"]["ddr"]
    assert document(ctx)["variant_detected"] is None  # decided by WP-5.2, not here


def test_monitor_vllm_parent_and_two_workers(tmp_path: Path) -> None:
    ctx = context(tmp_path, sockets=2)
    run_lifecycle(monitor("vllm_two_workers"), ctx, 2000)
    doc = document(ctx)
    block = doc["measured"]["after_load"]

    pids = [p["pid"] for p in block["per_process"]]
    assert pids == [2000, 2001, 2002, 2003]  # the unrelated pid 2999 is not a descendant
    roles = {p["pid"]: p["role"] for p in block["per_process"]}
    assert roles == {2000: "main", 2001: "rank-0", 2002: "rank-1", 2003: "rank-0"}
    nodes = {p["pid"]: p["requested_mem_nodes"] for p in block["per_process"]}
    assert nodes[2001] == list(ctx.placement.ranks[0].mem_nodes)
    assert nodes[2002] == list(ctx.placement.ranks[1].mem_nodes)
    assert nodes[2000] == list(ctx.placement.mem_nodes)  # the frontend has no rank
    workers = {p["pid"]: p for p in block["per_process"]}
    assert workers[2001]["share_on_requested_nodes"] > 0.99
    assert workers[2002]["share_on_requested_nodes"] > 0.99
    assert block["bytes_by_socket"]["0"] > 0 and block["bytes_by_socket"]["1"] > 0
    assert block["bytes_by_tier"]["hbm"] == 2 * 1114112 * PAGE
    assert block["share_on_requested_tier"] > 0.99
    assert block["bytes_total"] == sum(p["bytes_total"] for p in block["per_process"])


def _proc(
    root: Path, pid: int, ppid: int, comm: str, cpus: str, node_pages: dict[int, int]
) -> None:
    """One process of a hand-made /proc tree: `node_pages` is pages per NUMA node (4 KiB)."""
    directory = root / str(pid)
    directory.mkdir(parents=True)
    (directory / "comm").write_text(comm + "\n")
    (directory / "stat").write_text(
        f"{pid} ({comm}) S {ppid} {pid} {pid} 0 -1 4194560 1000 0 0 0 10 5 0 0 20 0 8 0 100 "
        "1000000 1000 18446744073709551615\n"
    )
    (directory / "status").write_text(
        f"Name:\t{comm}\nState:\tS (sleeping)\nPid:\t{pid}\nPPid:\t{ppid}\n"
        f"Cpus_allowed_list:\t{cpus}\n"
    )
    counts = " ".join(f"N{n}={pages}" for n, pages in sorted(node_pages.items()))
    total = sum(node_pages.values())
    (directory / "numa_maps").write_text(
        f"7f2a14000000 default anon={total} dirty={total} {counts} kernelpagesize_kB=4\n"
    )


def _vllm_like_tree(root: Path) -> None:
    """The failing 1B q8 run, scaled: a placed worker with 95% of its memory on the requested HBM
    node, and two helpers that float over every CPU and hold memory on another socket's DDR."""
    _proc(root, 10, 1, "python3", "0-7", {1: 250_000})  # the driver / frontend (DDR of socket 1)
    _proc(root, 11, 10, "VLLM::Worker_TP0", "0", {0: 15_000, 1: 50_000, 2: 1_200_000})
    _proc(root, 12, 10, "VLLM::EngineCor", "0-7", {1: 200_000})  # comm is cut at 15 characters


def test_shares_are_over_the_worker_processes_not_the_helpers(tmp_path: Path) -> None:
    """vLLM's frontend and EngineCore hold memory wherever they happen to float; counting them
    made a worker that was 95% on HBM look like 0.665 and fail `placement_match` (ADR-042)."""
    tree = tmp_path / "proc"
    _vllm_like_tree(tree)
    ctx = context(tmp_path)
    mon = PlacementMonitor(
        proc_root=tree, numastat=lambda pid: None, page_size=PAGE, worker_comms=("VLLM::Worker",)
    )
    run_lifecycle(mon, ctx, 10)
    block = document(ctx)["measured"]["after_load"]

    assert block["scope"] == "workers"
    scored = {p["pid"]: p["scored"] for p in block["per_process"]}
    assert scored == {10: False, 11: True, 12: False}
    worker_bytes = (15_000 + 50_000 + 1_200_000) * PAGE
    assert block["bytes_scored"] == worker_bytes
    assert block["share_on_requested_tier"] == pytest.approx(1_200_000 / 1_265_000)
    assert block["share_on_requested_nodes"] == pytest.approx(1_200_000 / 1_265_000)
    # the totals still describe the whole tree
    assert block["bytes_total"] == (250_000 + 1_265_000 + 200_000) * PAGE
    assert block["bytes_by_node"]["1"] == (250_000 + 50_000 + 200_000) * PAGE

    # the same tree with no worker names (every process scored) shows the dilution
    other = tmp_path / "all"
    other.mkdir()
    ctx_all = context(other)
    plain = PlacementMonitor(proc_root=tree, numastat=lambda pid: None, page_size=PAGE)
    run_lifecycle(plain, ctx_all, 10)
    diluted = document(ctx_all)["measured"]["after_load"]
    assert diluted["scope"] == "all_processes"
    assert diluted["share_on_requested_tier"] == pytest.approx(1_200_000 / 1_715_000)
    assert diluted["share_on_requested_tier"] < 0.70 < block["share_on_requested_tier"]
    assert {p["scored"] for p in diluted["per_process"]} == {True}


def test_worker_names_that_match_nothing_score_every_process_and_warn(tmp_path: Path) -> None:
    tree = tmp_path / "proc"
    _vllm_like_tree(tree)
    ctx = context(tmp_path)
    mon = PlacementMonitor(
        proc_root=tree, numastat=lambda pid: None, page_size=PAGE, worker_comms=("NoSuchWorker",)
    )
    result = run_lifecycle(mon, ctx, 10)
    block = document(ctx)["measured"]["after_load"]
    assert block["scope"] == "all_processes"
    assert all(p["scored"] for p in block["per_process"])
    assert any("placement_workers_not_found" in w for w in result.warnings)


def test_monitor_requested_nodes_are_per_rank(tmp_path: Path) -> None:
    """A worker on another rank's HBM node is on the right tier but not on its requested node."""

    ctx = context(tmp_path, sockets=2)
    mon = monitor("vllm_two_workers")
    mon.start(ctx)
    mon.on_process(2000)
    mon.assign_rank(2001, 1)  # claim worker 2001 is rank 1: its bytes sit on rank 0's node
    mon.assign_rank(2002, 0)
    mon.on_ready(0, None)
    mon.stop()
    block = document(ctx)["measured"]["after_load"]
    workers = {p["pid"]: p for p in block["per_process"]}

    assert workers[2001]["role"] == "rank-1"
    assert workers[2001]["share_on_requested_nodes"] < 0.01
    assert workers[2001]["share_on_requested_tier"] > 0.99
    assert block["share_on_requested_nodes"] < 0.5
    assert block["share_on_requested_tier"] > 0.99


def test_monitor_unattributed_workers_warn_for_multi_rank(tmp_path: Path) -> None:
    base = tmp_path / "tree"
    shutil.copytree(NUMA / "vllm_two_workers" / "proc", base)
    for pid in (2001, 2002, 2003):  # workers whose allowed CPUs do not select a rank
        status = base / str(pid) / "status"
        status.write_text(
            status.read_text()
            .replace("Cpus_allowed_list:\t0-3", "Cpus_allowed_list:\t0-7")
            .replace("Cpus_allowed_list:\t4-7", "Cpus_allowed_list:\t0-7")
        )
    ctx = context(tmp_path, sockets=2)
    mon = PlacementMonitor(proc_root=base, numastat=lambda pid: None, page_size=PAGE)
    mon.start(ctx)
    mon.on_process(2000)
    mon.on_ready(0, None)
    result = mon.stop()

    roles = {p["pid"]: p["role"] for p in document(ctx)["measured"]["after_load"]["per_process"]}
    assert roles == {2000: "main", 2001: "child", 2002: "child", 2003: "child"}
    assert any(w.startswith("rank_attribution_unverified") for w in result.warnings)
    assert any(w.startswith("numastat_unavailable") for w in result.warnings)


def test_monitor_on_done_is_preferred_for_after_run(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    result = run_lifecycle(monitor("hbm_bound"), ctx, 1000, done=True)
    doc = document(ctx)

    assert [s["source"] for s in doc["snapshots"]] == [
        "on_ready_first",
        "on_ready_last",
        "on_done",
    ]
    after_run = doc["measured"]["after_run"]
    assert after_run["source"] == "on_done"
    assert after_run["request_index"] == 3  # the harness passes the number of requests done
    assert result.summary["rss_by_node_bytes"] is not None


def test_monitor_single_request_has_no_distinct_ready_for_after_run(tmp_path: Path) -> None:
    ctx = context(tmp_path, warmup=0, measured=1)
    run_lifecycle(monitor("hbm_bound"), ctx, 1000)
    doc = document(ctx)
    # only one `ready`: after_load only, then the final attempt in stop() (process still readable)
    assert [(s["when"], s["source"]) for s in doc["snapshots"]] == [
        ("after_load", "on_ready_first"),
        ("after_run", "stop"),
    ]


def test_monitor_process_gone_before_stop_and_no_on_done(tmp_path: Path) -> None:
    ctx = context(tmp_path, warmup=0, measured=1)
    mon = PlacementMonitor(
        proc_root=NUMA / "hbm_bound" / "proc", numastat=lambda pid: None, page_size=PAGE
    )
    mon.start(ctx)
    mon.on_process(1000)
    mon.on_ready(0, "mem")
    mon._pid = 424242  # the driver has exited by the time stop() runs
    result = mon.stop()
    doc = document(ctx)
    assert doc["measured"]["after_load"] is not None
    assert doc["measured"]["after_run"] is None
    assert any(w.startswith("placement_after_run_missing") for w in result.warnings)


def test_monitor_vanished_pid(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    result = run_lifecycle(monitor("hbm_bound"), ctx, 4242)
    doc = document(ctx)

    assert doc["measured"] == {"after_load": None, "after_run": None}
    snap = doc["snapshots"][0]
    assert snap["numa_maps_bytes"] is None and snap["numastat_bytes"] is None
    assert snap["error"]["code"] == "process_vanished"
    assert result.summary == {"rss_by_node_bytes": None}
    codes = {w.split(":")[0] for w in result.warnings}
    assert {"process_vanished", "placement_unavailable"} <= codes
    assert (ctx.run_dir / "placement.json").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_monitor_numa_maps_permission_denied(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    shutil.copytree(NUMA / "hbm_bound" / "proc", tree)
    (tree / "1000" / "numa_maps").chmod(0)
    ctx = context(tmp_path)
    mon = PlacementMonitor(proc_root=tree, numastat=numastat_for("hbm_bound"), page_size=PAGE)
    result = run_lifecycle(mon, ctx, 1000)

    snap = document(ctx)["snapshots"][0]
    assert snap["error"]["code"] == "numa_maps_permission_denied"
    assert snap["numa_maps_bytes"] is None
    # numastat still gives per-node bytes: the aggregates fall back to it and say so
    assert snap["basis"] == "numastat"
    assert document(ctx)["measured"]["after_load"]["basis"] == ["numastat"]
    assert any(w.startswith("numa_maps_permission_denied") for w in result.warnings)


def test_monitor_without_proc_is_all_none(tmp_path: Path) -> None:
    """macOS: there is no /proc. Every field is None with the reason; nothing raises."""

    ctx = context(tmp_path, tier="ddr", topology=fallback(TOPO / "laptop"))
    mon = PlacementMonitor(proc_root=tmp_path / "no-proc", numastat=lambda pid: "never read")
    result = run_lifecycle(mon, ctx, 1234)
    doc = document(ctx)

    assert doc["measured"] == {"after_load": None, "after_run": None}
    for snap in doc["snapshots"]:
        assert snap["numa_maps_bytes"] is None
        assert snap["numastat_bytes"] is None
        assert snap["raw_files"] == {"numa_maps": None, "numastat": None}
        assert snap["error"]["code"] == "numa_maps_unavailable"
    assert result.summary == {"rss_by_node_bytes": None}
    codes = {w.split(":")[0] for w in result.warnings}
    assert {"numa_maps_unavailable", "topology_not_provable", "placement_unavailable"} <= codes


def test_monitor_without_topology_still_reports_nodes(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    ctx = dataclasses.replace(ctx, topology=None)
    run_lifecycle(monitor("hbm_bound"), ctx, 1000)
    block = document(ctx)["measured"]["after_load"]
    assert block["bytes_by_node"] == {"0": 19_095_552, "2": 9_130_901_504}
    assert block["bytes_by_tier"] == {
        "hbm": None,
        "ddr": None,
        "unknown": 19_095_552 + 9_130_901_504,
    }
    assert block["bytes_by_socket"] is None
    assert block["share_on_requested_tier"] is None
    assert block["share_on_requested_nodes"] == pytest.approx(0.99791, abs=1e-5)


def test_monitor_requires_start() -> None:
    mon = PlacementMonitor(proc_root="/nonexistent")
    with pytest.raises(RuntimeError):
        mon.on_ready(0, None)


# --------------------------------------------------------------------------------------------------
# engine report (TinyLlama.c verifies its own placement)


def test_engine_report_is_stored_and_parsed(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    (ctx.run_dir / "engine").mkdir()
    report = {"regions": [{"name": "weights", "node": 2, "pages_ok": 1.0}]}
    (ctx.run_dir / "engine" / "placement_report.json").write_text(json.dumps(report))
    result = run_lifecycle(monitor("hbm_bound", expect_engine_report=True), ctx, 1000)
    doc = document(ctx)

    assert doc["engine_reports"] == ["engine/placement_report.json"]
    assert doc["engine_reports_parsed"] == {"engine/placement_report.json": report}
    assert Path("engine/placement_report.json") in result.files
    assert not any(w.startswith("placement_report_unavailable") for w in result.warnings)


def test_engine_report_that_is_not_json_is_kept_by_path(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    (ctx.run_dir / "engine").mkdir()
    (ctx.run_dir / "engine" / "tl-placement.txt").write_text("region weights: 100% on node 2\n")
    run_lifecycle(monitor("hbm_bound", expect_engine_report=True), ctx, 1000)
    doc = document(ctx)
    assert doc["engine_reports"] == ["engine/tl-placement.txt"]
    assert doc["engine_reports_parsed"] == {"engine/tl-placement.txt": None}


def test_engine_report_path_is_a_parameter(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    (ctx.run_dir / "engine").mkdir()
    (ctx.run_dir / "engine" / "custom.json").write_text("{}")
    mon = monitor("hbm_bound", engine_report_paths=("engine/custom.json",))
    run_lifecycle(mon, ctx, 1000)
    assert document(ctx)["engine_reports"] == ["engine/custom.json"]


def test_missing_engine_report_warns_only_when_expected(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    expected = run_lifecycle(monitor("hbm_bound", expect_engine_report=True), ctx, 1000)
    assert document(ctx)["engine_reports"] == []
    assert any(w.startswith("placement_report_unavailable") for w in expected.warnings)

    ctx2 = context(tmp_path / "two")
    other = run_lifecycle(monitor("hbm_bound"), ctx2, 1000)
    assert not any("placement_report" in w for w in other.warnings)


# --------------------------------------------------------------------------------------------------
# source hygiene (brief §12 rule 5)


def test_no_node_or_socket_literals_in_source() -> None:
    text = (SRC / "monitor" / "placement.py").read_text(encoding="utf-8")
    assert not re.findall(r"node[s]?\s*=\s*\[?[0-9]", text)
    assert not re.findall(r"\bnodes?\b\s*(?:==|=|in)\s*[\[(]?[0-9]", text)
    assert not re.findall(r"\bsockets?\s*(?:==|!=|<=|>=|<|>)\s*[0-9]", text)
    assert not re.findall(r"\b[Nn]ode\s*\(?\s*[0-9]\b", text.replace("Node\\s+", ""))


def test_monitor_without_proc_names_the_null_summary_field(tmp_path: Path) -> None:
    """Warnings that explain a null `rss_by_node_bytes` carry it as `[fields]` (ADR-032 form)."""
    from bench.monitor import warning_from_text

    ctx = context(tmp_path, tier="ddr", topology=fallback(TOPO / "laptop"))
    mon = PlacementMonitor(proc_root=tmp_path / "no-proc", numastat=lambda pid: "never read")
    result = run_lifecycle(mon, ctx, 1234)
    assert result.summary == {"rss_by_node_bytes": None}
    parsed = {w["code"]: w for w in map(warning_from_text, result.warnings)}
    for code in ("numa_maps_unavailable", "placement_unavailable"):
        assert parsed[code]["fields"] == ["rss_by_node_bytes"]
    assert parsed["topology_not_provable"]["fields"] == []  # does not explain a null field
    assert not any(w["message"].endswith("]") for w in parsed.values())


def test_monitor_warnings_carry_no_fields_when_the_summary_has_a_value(tmp_path: Path) -> None:
    from bench.monitor import warning_from_text

    ctx = context(tmp_path)
    result = run_lifecycle(monitor("hbm_bound"), ctx, 1000)
    assert result.summary["rss_by_node_bytes"] is not None
    assert all(warning_from_text(w)["fields"] == [] for w in result.warnings)
