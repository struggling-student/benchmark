"""The vLLM HBM patch (WP-3.4): vendored file, strict applier, node lists, worker logic, mount, and
the variant check. No vLLM, no image, no cluster.

The patched `cpu_worker.py` is executed against a small fake of the vLLM modules it imports
(`_FakeVllm`): enough to construct `CPUWorker` and call `determine_available_memory`, recording
what reaches `torch.ops._C.init_cpu_memory_env` and `get_memory_node_info`. The stock vendored file
runs against the same fake, so "unset = stock" is checked call for call. Node ids and core counts
come from the topology fixtures through `bench.topology` / `bench.placement` (brief §12 rule 5).
Nothing here proves anything about real NUMA behaviour (rule 2).
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import types
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from bench import config as c
from bench.artifacts import BUILD_SCHEMA, build_dir
from bench.engines import vllm as vllm_adapter
from bench.engines import vllm_patch as vp
from bench.engines.base import CellPlan, RunPaths
from bench.engines.vllm import ENGINE, PatchMount
from bench.placement import memory_nodes_per_rank, resolve
from bench.topology import Topology, discover
from bench.types import ResolvedPlacement

REPO = Path(__file__).resolve().parents[1]
TOPOLOGIES = REPO / "tests" / "fixtures" / "topology"
CASES = json.loads((REPO / "tests" / "fixtures" / "vllm" / "memory_nodes_cases.json").read_text())
VENDORED = REPO / vp.VENDORED_RELATIVE
PATCH = REPO / vp.PATCH_RELATIVE
README = REPO / "patches" / "README.md"
FLAT_FIXTURES = ("quadrant-flat", "snc4-flat")
PLACEMENTS = ("hbm-1s", "hbm-2s", "ddr-1s", "ddr-2s")
# git blob id of vllm/v1/worker/cpu_worker.py in the tree of v0.34.0 (62d4bc3c), read with
# `git ls-tree 62d4bc3c vllm/v1/worker/cpu_worker.py` in a blobless clone (patches/README.md).
UPSTREAM_BLOB = "f1985c44eab940d0b093eb5b5dc4965b105d3b2e"
MANIFEST_SHA = "b4366dcc6a65c1201bc6499f3cf4ab71f2d6cf063e78bd139e4ec7e9a72033a5"


def _topology(fixture: str) -> Topology:
    return discover(TOPOLOGIES / fixture)


def _placement(fixture: str, key: str) -> ResolvedPlacement:
    config = c.load_placement(key)
    return resolve(config.tier, config.sockets, config.socket or 0, topology=_topology(fixture))


# --------------------------------------------------------------------------------------------------
# Vendored file, patch, applier
# --------------------------------------------------------------------------------------------------


def test_vendored_file_is_the_pinned_upstream_file() -> None:
    data = VENDORED.read_bytes()
    assert hashlib.sha256(data).hexdigest() == vp.VENDORED_SHA256
    blob = hashlib.sha1(
        b"blob %d\0" % len(data) + data
    ).hexdigest()  # what `git hash-object` prints
    assert blob == UPSTREAM_BLOB
    assert data.startswith(b"# SPDX-License-Identifier: Apache-2.0\n")
    licence = (REPO / "patches" / "vendor" / "v0.34.0" / "LICENSE").read_text()
    assert licence.lstrip().startswith("Apache License") and "Version 2.0" in licence
    assert vp.UPSTREAM_COMMIT == c.load_engine("vllm-hbm").pin.commit


def test_patch_applies_and_the_result_is_stable() -> None:
    first, record = vp.patched_source()
    second, again = vp.patched_source()
    assert first == second and record == again
    assert hashlib.sha256(first).hexdigest() == vp.PATCHED_SHA256 == record["applied_file_sha256"]
    assert record == {
        "path": vp.PATCH_RELATIVE,
        "sha256": hashlib.sha256(PATCH.read_bytes()).hexdigest(),
        "applied_file_sha256": vp.PATCHED_SHA256,
    }
    ast.parse(first.decode())  # the patched worker is valid Python
    assert first.startswith(b"# SPDX-License-Identifier: Apache-2.0\n")  # upstream notice kept


def test_readme_records_the_hashes() -> None:
    text = README.read_text()
    for value in (
        vp.UPSTREAM_COMMIT,
        vp.VENDORED_SHA256,
        vp.PATCHED_SHA256,
        hashlib.sha256(PATCH.read_bytes()).hexdigest(),
        UPSTREAM_BLOB,
    ):
        assert value in text


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_git_apply_gives_the_same_bytes(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    target = tree / vp.UPSTREAM_FILE
    target.parent.mkdir(parents=True)
    shutil.copyfile(VENDORED, target)
    subprocess.run(["git", "init", "-q"], cwd=tree, check=True)
    subprocess.run(["git", "apply", "--check", str(PATCH)], cwd=tree, check=True)
    subprocess.run(["git", "apply", str(PATCH)], cwd=tree, check=True)
    assert target.read_bytes() == vp.patched_source()[0]


def _copy_inputs(root: Path) -> None:
    for relative in (vp.VENDORED_RELATIVE, vp.PATCH_RELATIVE):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / relative, root / relative)


def test_tampered_vendored_file_is_refused(tmp_path: Path) -> None:
    _copy_inputs(tmp_path)
    vendored = tmp_path / vp.VENDORED_RELATIVE
    vendored.write_bytes(vendored.read_bytes().replace(b"memory_node", b"memory_nodX", 1))
    with pytest.raises(vp.PatchError, match="refusing to apply"):
        vp.patched_source(tmp_path)


def test_a_changed_patch_without_a_new_recorded_hash_is_refused(tmp_path: Path) -> None:
    _copy_inputs(tmp_path)
    patch = tmp_path / vp.PATCH_RELATIVE
    text = patch.read_text()
    assert "+# Benchmark patch" in text
    patch.write_text(text.replace("+# Benchmark patch", "+# benchmark patch", 1))
    with pytest.raises(vp.PatchError, match="changed; regenerate"):
        vp.patched_source(tmp_path)


def test_missing_inputs_are_refused(tmp_path: Path) -> None:
    with pytest.raises(vp.PatchError, match="cannot read"):
        vp.patched_source(tmp_path)


SMALL = "one\ntwo\nthree\nfour\nfive\n"


def _diff(body: str, name: str = "f.py") -> str:
    return f"# header text is ignored\n--- a/{name}\n+++ b/{name}\n{body}"


def test_applier_replaces_inserts_and_deletes() -> None:
    diff = _diff("@@ -1,3 +1,3 @@\n one\n-two\n+TWO\n three\n@@ -5 +5,2 @@\n five\n+six\n")
    assert vp.apply_unified_diff(SMALL, diff, "f.py") == "one\nTWO\nthree\nfour\nfive\nsix\n"
    deletion = _diff("@@ -2,2 +1,0 @@\n-two\n-three\n")
    assert vp.apply_unified_diff(SMALL, deletion, "f.py") == "one\nfour\nfive\n"
    insertion = _diff("@@ -2,0 +3 @@\n+two-and-a-half\n")
    assert vp.apply_unified_diff(SMALL, insertion, "f.py") == (
        "one\ntwo\ntwo-and-a-half\nthree\nfour\nfive\n"
    )


def test_applier_handles_a_missing_final_newline() -> None:
    diff = _diff("@@ -5 +5 @@\n-five\n+five\n\\ No newline at end of file\n")
    assert vp.apply_unified_diff(SMALL, diff, "f.py") == "one\ntwo\nthree\nfour\nfive"


@pytest.mark.parametrize(
    ("body", "name", "message"),
    [
        ("@@ -2,2 +2,2 @@\n one\n-two\n+TWO\n", "f.py", "does not match"),  # offset by one line
        ("@@ -1,2 +1,2 @@\n one\n-TWO\n+two\n", "f.py", "does not match"),  # wrong content
        ("@@ -1,2 +1,2 @@\n one\n-two\n+TWO\n", "g.py", "expected a/f.py"),
        ("@@ -1,3 +1,3 @@\n one\n-two\n", "f.py", "ends inside a hunk"),
        ("@@ -1 +1 @@\n one\n@@ -1 +1 @@\n one\n", "f.py", "overlaps"),
        ("@@ -1 +1 @@\n one\n--- a/x\n+++ b/x\n", "f.py", "more than one file"),
        ("not a hunk\n", "f.py", "expected a hunk header"),
        ("", "f.py", "no hunk"),
        ("@@ -1 +1 @@\n*one\n", "f.py", "unexpected hunk line"),
    ],
)
def test_applier_is_strict(body: str, name: str, message: str) -> None:
    with pytest.raises(vp.PatchError, match=message):
        vp.apply_unified_diff(SMALL, _diff(body, name), "f.py")


def test_applier_needs_a_file_header() -> None:
    with pytest.raises(vp.PatchError, match="no file header"):
        vp.apply_unified_diff(SMALL, "@@ -1 +1 @@\n-one\n+ONE\n", "f.py")


def test_the_module_has_no_numeric_node_literals() -> None:
    """Rule 3: no node id or core count in the module; only 0 and 1 appear as integers."""

    tree = ast.parse((REPO / "src" / "bench" / "engines" / "vllm_patch.py").read_text())
    integers = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    }
    assert integers <= {0, 1}


# --------------------------------------------------------------------------------------------------
# BENCH_VLLM_MEMORY_NODES: one table for bench and for the patched worker's own functions
# --------------------------------------------------------------------------------------------------


def _patched_functions() -> dict[str, Any]:
    """`BENCH_MEMORY_NODES_ENV` and the pure `_bench_*` parsing functions of the patched file,
    executed on their own (they use only builtins)."""

    tree = ast.parse(vp.patched_source()[0].decode())
    wanted = {"_bench_parse_memory_nodes", "_bench_select_memory_nodes"}
    body = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted)
        or (
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", None) == "BENCH_MEMORY_NODES_ENV" for t in node.targets)
        )
    ]
    assert len(body) == len(wanted) + 1
    namespace: dict[str, Any] = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), "patched", "exec"), namespace)
    assert namespace["BENCH_MEMORY_NODES_ENV"] == vp.MEMORY_NODES_ENV
    return namespace


PATCHED_FUNCTIONS = _patched_functions()


@pytest.mark.parametrize("case", CASES["cases"], ids=[case["id"] for case in CASES["cases"]])
def test_memory_node_cases_in_bench_and_in_the_patched_worker(case: dict[str, Any]) -> None:
    def bench() -> Any:
        return vp.memory_nodes_for_rank(
            case["value"],
            case["local_rank"],
            case["local_world_size"],
            data_parallel_size=case.get("data_parallel_size", 1),
            visible_nodes=case["visible"],
        )

    def worker() -> Any:
        return PATCHED_FUNCTIONS["_bench_select_memory_nodes"](
            case["value"],
            case["local_rank"],
            case["local_world_size"],
            case.get("data_parallel_size", 1),
            case["visible"],
        )

    if "error" in case:
        for call in (bench, worker):
            with pytest.raises(ValueError, match=re.escape(case["error"])):
                call()
    else:
        assert list(bench()) == case["expect"]
        assert worker() == case["expect"]


def test_unset_variable_selects_nothing() -> None:
    assert vp.memory_nodes_for_rank(None, 0, 1) is None


def test_parse_returns_one_tuple_per_rank() -> None:
    assert vp.parse_memory_nodes("4,5|6") == ((4, 5), (6,))
    assert PATCHED_FUNCTIONS["_bench_parse_memory_nodes"]("4,5|6") == [[4, 5], [6]]


@pytest.mark.parametrize("fixture", FLAT_FIXTURES)
@pytest.mark.parametrize("key", PLACEMENTS)
def test_node_list_per_rank_on_the_flat_fixtures(fixture: str, key: str) -> None:
    """The string the adapter sets, read back per rank, is the placement's node set of that rank,
    in bench and in the patched worker; HBM ranks get memory-only nodes of their own socket."""

    topology = _topology(fixture)
    placement = _placement(fixture, key)
    value = memory_nodes_per_rank(placement)
    visible = [node.id for node in topology.nodes]
    ranks = len(placement.ranks)
    for index, rank in enumerate(placement.ranks):
        expected = list(rank.mem_nodes)
        assert (
            list(vp.memory_nodes_for_rank(value, index, ranks, visible_nodes=visible)) == expected
        )
        select = PATCHED_FUNCTIONS["_bench_select_memory_nodes"]
        assert select(value, index, ranks, 1, visible) == expected
        if placement.tier == "hbm":
            assert set(expected) == set(topology.memory_nodes_of_socket(rank.socket))
            assert all(topology.node(n).kind == "memory_only" for n in expected)
            assert not set(expected) & set(rank.cpu_nodes)
        else:
            assert set(expected) == set(rank.cpu_nodes)
    with pytest.raises(ValueError, match="rank list"):
        vp.memory_nodes_for_rank(value, 0, ranks + 1, visible_nodes=visible)


def test_snc4_hbm_ranks_interleave_and_quadrant_ranks_membind() -> None:
    snc4 = _placement("snc4-flat", "hbm-2s")
    quadrant = _placement("quadrant-flat", "hbm-2s")
    assert all(len(rank.mem_nodes) > 1 for rank in snc4.ranks)
    assert all(len(rank.mem_nodes) == 1 for rank in quadrant.ranks)
    assert _topology("snc4-flat").snc_per_socket == len(snc4.ranks[0].mem_nodes)


# --------------------------------------------------------------------------------------------------
# The patched worker against a fake vLLM
# --------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class _FakeVllm:
    """The world the worker sees: visible memory nodes, the process's allowed CPUs, per-node memory,
    the cgroup limit, and what the worker called."""

    topology: Topology
    allowed_cpus: list[int]
    visible_nodes: list[int]
    cgroup_limit: int | None = None
    cgroup_usage: int | None = None
    rss: int = 0
    memory_env_calls: list[list[int]] = dataclasses.field(default_factory=list)
    node_info_calls: list[int] = dataclasses.field(default_factory=list)
    log: list[str] = dataclasses.field(default_factory=list)

    def node_memory(self, node: int) -> tuple[int, int]:
        """(total, available) bytes of a node: its fixture MemTotal, half of it available."""
        kib = self.topology.node(node).mem_total_kib or 0
        return kib * 1024, kib * 512


@dataclasses.dataclass
class _Info:
    total_memory: int = -1
    available_memory: int = -1


def _install_fake_vllm(monkeypatch: pytest.MonkeyPatch, world: _FakeVllm) -> None:
    def module(name: str, **attrs: Any) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    class Logger:
        def _record(self, level: str, msg: str, *args: Any) -> None:
            world.log.append(f"{level}: {msg % args if args else msg}")

        def info(self, msg: str, *args: Any) -> None:
            self._record("info", msg, *args)

        def warning(self, msg: str, *args: Any) -> None:
            self._record("warning", msg, *args)

    class Cpu:
        def __init__(self, cpu_id: int) -> None:
            self.id = cpu_id
            self.numa_node = world.topology.cpu(cpu_id).node

    def get_memory_node_info(node_id: int = 0) -> _Info:
        world.node_info_calls.append(node_id)
        total, available = world.node_memory(node_id)
        if world.cgroup_limit is not None and world.cgroup_limit < total:  # as upstream
            total = world.cgroup_limit
            available = max(0, min(available, world.cgroup_limit - (world.cgroup_usage or 0)))
        return _Info(total, available)

    class Worker:
        def __init__(self, vllm_config, local_rank, rank, distributed_init_method, **kwargs):
            self.vllm_config = vllm_config
            self.cache_config = vllm_config.cache_config
            self.compilation_config = vllm_config.compilation_config
            self.parallel_config = vllm_config.parallel_config
            self.local_rank = local_rank

    class Ops:
        class _C:
            @staticmethod
            def init_cpu_memory_env(nodes: list[int]) -> None:
                world.memory_env_calls.append(list(nodes))

    vllm = module("vllm")
    envs = module("vllm.envs", VLLM_CPU_CI_ENV=True)
    vllm.envs = envs
    module("vllm.config", CompilationMode=types.SimpleNamespace(NONE="none"), VllmConfig=object)
    module("vllm.logger", init_logger=lambda name: Logger())
    module("vllm.platforms", CpuArchEnum=types.SimpleNamespace(X86="x86"), current_platform=None)
    module("vllm.utils")
    module(
        "vllm.utils.cpu_resource_utils",
        MemoryNodeInfo=_Info,
        get_allowed_cpu_list=lambda: [Cpu(i) for i in world.allowed_cpus],
        get_cgroup_memory_limit=lambda: world.cgroup_limit,
        get_cgroup_memory_usage=lambda: world.cgroup_usage,
        get_memory_node_info=get_memory_node_info,
        get_visible_memory_node=lambda assigned=None: list(world.visible_nodes),
    )
    module("vllm.utils.mem_utils", format_gib=lambda b: f"{b / 2**30:.2f}")
    module("vllm.utils.torch_utils", set_random_seed=lambda *a: None)
    for name in ("vllm.v1", "vllm.v1.worker", "vllm.v1.worker.cpu", "vllm.v1.worker.cpu.shm"):
        module(name)
    module("vllm.v1.worker.cpu.model_runner", CPUModelRunner=object)
    module(
        "vllm.v1.worker.gpu_worker",
        Worker=Worker,
        init_worker_distributed_environment=lambda *a: None,
    )
    module("vllm.v1.worker.worker_base", CompilationTimes=object)
    module("torch", ops=Ops, device=lambda name: name, set_num_threads=lambda n: None)
    rss = types.SimpleNamespace(rss=world.rss)
    module("psutil", Process=lambda pid: types.SimpleNamespace(memory_info=lambda: rss))


def _load(path: Path, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def patched_file(tmp_path: Path) -> Path:
    path = tmp_path / "patched_cpu_worker.py"
    path.write_bytes(vp.patched_source()[0])
    return path


def _config(world_size: int, kv_bytes: int | None, data_parallel_size: int = 1) -> Any:
    return types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            assigned_physical_gpu_ids=None,
            local_world_size=world_size,
            data_parallel_size=data_parallel_size,
        ),
        cache_config=types.SimpleNamespace(
            resolved_gpu_memory_utilization=0.5, kv_cache_memory_bytes=kv_bytes
        ),
        compilation_config=types.SimpleNamespace(mode="none"),
    )


def _run_worker(
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
    world: _FakeVllm,
    *,
    local_rank: int,
    world_size: int,
    kv_bytes: int | None,
    data_parallel_size: int = 1,
) -> dict[str, Any]:
    _install_fake_vllm(monkeypatch, world)
    mod = _load(path, f"_worker_{path.stem}")
    config = _config(world_size, kv_bytes, data_parallel_size)
    worker = mod.CPUWorker(config, local_rank, local_rank, "tcp://127.0.0.1:1")
    outcome: dict[str, Any] = {"requested_cpu_memory": worker.requested_cpu_memory}
    try:
        outcome["kv"] = worker.determine_available_memory()
    except ValueError as exc:
        outcome["kv_error"] = str(exc)
    outcome.update(
        memory_env_calls=world.memory_env_calls,
        node_info_calls=world.node_info_calls,
        log=world.log,
    )
    return outcome


def _world(fixture: str, placement: ResolvedPlacement, rank: int, **kwargs: Any) -> _FakeVllm:
    topology = _topology(fixture)
    return _FakeVllm(
        topology=topology,
        allowed_cpus=list(placement.ranks[rank].cpus),
        visible_nodes=[node.id for node in topology.nodes],
        **kwargs,
    )


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(vp.MEMORY_NODES_ENV, raising=False)
    yield


@pytest.mark.parametrize("fixture", FLAT_FIXTURES)
@pytest.mark.parametrize("key", ("hbm-1s", "hbm-2s"))
@pytest.mark.parametrize("kv", ("explicit", "auto", "too-large"))
def test_unset_variable_is_stock_call_for_call(
    monkeypatch: pytest.MonkeyPatch,
    patched_file: Path,
    clean_env: None,
    fixture: str,
    key: str,
    kv: str,
) -> None:
    placement = _placement(fixture, key)
    for rank in range(len(placement.ranks)):
        first_cpu_node = _topology(fixture).cpu(placement.ranks[rank].cpus[0]).node
        total = _world(fixture, placement, rank).node_memory(first_cpu_node)[0]
        kv_bytes = {"explicit": total // 8, "auto": None, "too-large": total * 4}[kv]
        outcomes = [
            _run_worker(
                monkeypatch,
                path,
                _world(fixture, placement, rank, rss=total // 16),
                local_rank=rank,
                world_size=len(placement.ranks),
                kv_bytes=kv_bytes,
            )
            for path in (VENDORED, patched_file)
        ]
        assert outcomes[0] == outcomes[1]
        assert outcomes[0]["memory_env_calls"] == [[first_cpu_node]]  # stock: the first core's node


@pytest.mark.parametrize("fixture", FLAT_FIXTURES)
@pytest.mark.parametrize("key", PLACEMENTS)
def test_set_variable_binds_each_rank_to_its_node_set(
    monkeypatch: pytest.MonkeyPatch, patched_file: Path, fixture: str, key: str
) -> None:
    placement = _placement(fixture, key)
    value = memory_nodes_per_rank(placement)
    monkeypatch.setenv(vp.MEMORY_NODES_ENV, value)
    for rank, wanted in enumerate(placement.ranks):
        world = _world(fixture, placement, rank)
        nodes = list(wanted.mem_nodes)
        totals = [world.node_memory(n) for n in nodes]
        explicit = sum(t for t, _ in totals) // 8
        outcome = _run_worker(
            monkeypatch,
            patched_file,
            world,
            local_rank=rank,
            world_size=len(placement.ranks),
            kv_bytes=explicit,
        )
        assert outcome["memory_env_calls"] == [nodes]  # several nodes = interleave (utils.cpp)
        assert outcome["kv"] == explicit
        label = ",".join(str(n) for n in nodes)
        assert any(f"for KV cache on node {label}." in line for line in outcome["log"])
        assert any("Benchmark patch" in line and value in line for line in outcome["log"])
        # determine_available_memory reads the same node set, not the cores' node
        assert outcome["node_info_calls"][-len(nodes) :] == nodes
        assert outcome["requested_cpu_memory"] == -(-sum(t for t, _ in totals) // 2)


def test_multi_node_memory_is_summed_then_clamped_once(
    monkeypatch: pytest.MonkeyPatch, patched_file: Path
) -> None:
    placement = _placement("snc4-flat", "hbm-1s")
    nodes = list(placement.ranks[0].mem_nodes)
    probe = _world("snc4-flat", placement, 0)
    available = sum(probe.node_memory(n)[1] for n in nodes)
    one_node_total = probe.node_memory(nodes[0])[0]
    limit = one_node_total + one_node_total // 2  # above one node, below the sum
    usage = one_node_total // 4
    monkeypatch.setenv(vp.MEMORY_NODES_ENV, memory_nodes_per_rank(placement))
    fits = min(available, limit - usage)
    ok = _run_worker(
        monkeypatch,
        patched_file,
        _world("snc4-flat", placement, 0, cgroup_limit=limit, cgroup_usage=usage),
        local_rank=0,
        world_size=1,
        kv_bytes=fits,
    )
    assert ok["kv"] == fits
    refused = _run_worker(
        monkeypatch,
        patched_file,
        _world("snc4-flat", placement, 0, cgroup_limit=limit, cgroup_usage=usage),
        local_rank=0,
        world_size=1,
        kv_bytes=fits + 1,
    )
    label = ",".join(str(n) for n in nodes)
    assert f"Available memory on node {label}" in refused["kv_error"]


@pytest.mark.parametrize(
    ("make_value", "world_size", "dp", "visible", "message"),
    [
        (lambda p: "", 1, 1, "all", "set but empty"),
        (lambda p: memory_nodes_per_rank(p) + ",", 1, 1, "all", "not a comma list"),
        (lambda p: memory_nodes_per_rank(p).replace(",", " "), 1, 1, "all", "not a comma list"),
        (lambda p: memory_nodes_per_rank(p), 2, 1, "all", "rank list"),  # rank 1 has no list
        (lambda p: memory_nodes_per_rank(p), 1, 2, "all", "data_parallel_size 1 only"),
        (lambda p: memory_nodes_per_rank(p), 1, 1, "cpu-only", "not visible memory nodes"),
    ],
    ids=["empty", "trailing-comma", "spaces", "missing-rank", "data-parallel", "not-visible"],
)
def test_bad_values_raise_before_any_binding(
    monkeypatch: pytest.MonkeyPatch,
    patched_file: Path,
    make_value: Any,
    world_size: int,
    dp: int,
    visible: str,
    message: str,
) -> None:
    placement = _placement("snc4-flat", "hbm-1s")
    world = _world("snc4-flat", placement, 0)
    if visible == "cpu-only":
        world.visible_nodes = [n.id for n in world.topology.cpu_nodes]
    monkeypatch.setenv(vp.MEMORY_NODES_ENV, make_value(placement))
    with pytest.raises(ValueError, match=message):
        _run_worker(
            monkeypatch,
            patched_file,
            world,
            local_rank=0,
            world_size=world_size,
            kv_bytes=None,
            data_parallel_size=dp,
        )
    assert world.memory_env_calls == []  # never a silent fallback to the stock node


# --------------------------------------------------------------------------------------------------
# build_mount and the adapter
# --------------------------------------------------------------------------------------------------


def test_build_mount_returns_the_patchmount_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(vp.IMAGE_CPU_WORKER_ENV, raising=False)
    config = c.load_engine("vllm-hbm")
    mount = vp.build_mount(config, tmp_path)
    assert isinstance(mount, PatchMount)
    (bind,) = mount.binds
    assert bind.read_only is True
    assert bind.destination == Path(vp.IMAGE_CPU_WORKER)
    assert bind.source == tmp_path / "vllm-hbm-patch" / vp.PATCHED_FILE_NAME
    assert hashlib.sha256(bind.source.read_bytes()).hexdigest() == vp.PATCHED_SHA256
    assert mount.records == (vp.patched_source()[1],)
    assert set(mount.records[0]) == {"path", "sha256", "applied_file_sha256"}
    assert mount.records[0]["path"] == config.patches[0]
    assert vp.build_mount(config, tmp_path) == mount  # same bytes: accepted, not rewritten


def test_build_mount_never_overwrites_other_content(tmp_path: Path) -> None:
    target = tmp_path / "vllm-hbm-patch" / vp.PATCHED_FILE_NAME
    target.parent.mkdir()
    target.write_text("# something else\n")
    with pytest.raises(vp.PatchError, match="refusing to overwrite"):
        vp.build_mount(c.load_engine("vllm-hbm"), tmp_path)
    assert target.read_text() == "# something else\n"


def test_build_mount_refuses_configs_it_does_not_patch(tmp_path: Path) -> None:
    hbm = c.load_engine("vllm-hbm")
    with pytest.raises(vp.PatchError, match="only a patched vllm variant"):
        vp.build_mount(c.load_engine("vllm"), tmp_path)
    with pytest.raises(vp.PatchError, match="the only patch"):
        vp.build_mount(dataclasses.replace(hbm, patches=("patches/other.patch",)), tmp_path)
    other_pin = dataclasses.replace(hbm.pin, commit="0" * 40)
    with pytest.raises(vp.PatchError, match="pin commit"):
        vp.build_mount(dataclasses.replace(hbm, pin=other_pin), tmp_path)
    assert not (tmp_path / "vllm-hbm-patch").exists()


def test_image_path_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    override = "/usr/local/lib/python3.11/site-packages/vllm/v1/worker/cpu_worker.py"
    monkeypatch.setenv(vp.IMAGE_CPU_WORKER_ENV, override)
    mount = vp.build_mount(c.load_engine("vllm-hbm"), tmp_path)
    assert mount.binds[0].destination == Path(override)
    for bad in (
        "relative/vllm/v1/worker/cpu_worker.py",
        "/opt/../vllm/v1/worker/cpu_worker.py",
        "/opt/venv/cpu_worker.py",
    ):
        with pytest.raises(vp.PatchError, match="absolute in-image path"):
            vp.image_cpu_worker({vp.IMAGE_CPU_WORKER_ENV: bad})
    assert vp.image_cpu_worker({}) == vp.IMAGE_CPU_WORKER


def _plan(engine_key: str, placement: str) -> CellPlan:
    engine = c.load_engine(engine_key)
    model = c.load_model("llama-3.1-8b")
    workload = c.load_workload("depth")
    shape = workload.shape("2048x128")
    cell = c.Cell(
        engine_key, "llama-3.1-8b", "q8", placement, "depth", "2048x128", shape.input_tokens,
        shape.output_tokens,
    )  # fmt: skip
    return CellPlan(
        cell=cell,
        run_id=cell.run_id(datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)),
        engine=engine,
        model=model,
        shape=shape,
        protocol=c.Protocol(perf_cycle=("none",)),
        manifest_sha256=MANIFEST_SHA,
    )


@pytest.fixture
def stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("BENCH_BUILD_ROOT", str(tmp_path / "builds"))
    monkeypatch.setenv("BENCH_MODEL_ROOT", str(tmp_path / "models"))
    monkeypatch.delenv(vp.IMAGE_CPU_WORKER_ENV, raising=False)
    return tmp_path


@pytest.mark.parametrize("fixture", FLAT_FIXTURES)
@pytest.mark.parametrize("key", ("hbm-1s", "hbm-2s"))
def test_adapter_real_launch_mounts_the_patched_file(
    stores: Path, monkeypatch: pytest.MonkeyPatch, fixture: str, key: str
) -> None:
    plan = _plan("vllm-hbm", key)
    directory = build_dir(plan.engine)
    directory.mkdir(parents=True)
    (directory / "vllm.sif").write_bytes(b"not a real image")
    (directory / "build.json").write_text(
        json.dumps(
            {
                "schema": BUILD_SCHEMA,
                "engine": plan.engine.key,
                "programs": {"image": {"path": "vllm.sif", "sha256": "0" * 64}},
            }
        )
    )
    stub = stores / "bin" / "apptainer"
    stub.parent.mkdir()
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub.parent}{os.pathsep}{os.environ['PATH']}")
    model = stores / "snapshot"
    model.mkdir()
    manifest = stores / "manifest.json"
    manifest.write_text("{}")
    paths = RunPaths(stores / "run", model, manifest, stores / "pipe")
    placement = _placement(fixture, key)
    engine = ENGINE(plan.engine)
    engine.prepare_cell(plan, paths)
    command = engine.command(plan, placement, paths)
    source = paths.engine_dir / "vllm-hbm-patch" / vp.PATCHED_FILE_NAME
    assert f"{source}:{vp.IMAGE_CPU_WORKER}:ro" in command.argv
    assert command.env[vp.MEMORY_NODES_ENV] == memory_nodes_per_rank(placement)
    assert engine.patch_records == (vp.patched_source()[1],)
    expect = f"{vllm_adapter.PATCHED_MODULE}={vp.PATCHED_SHA256}"
    assert command.argv[command.argv.index(expect) - 1] == "--expect-module-sha256"


def test_adapter_dry_run_still_shows_the_placeholder_mount(stores: Path) -> None:
    del stores
    plan = _plan("vllm-hbm", "hbm-2s")
    command = ENGINE(plan.engine).dry_run(plan, _placement("snc4-flat", "hbm-2s"))
    mount = f"{vllm_adapter.PATCH_SOURCE_PLACEHOLDER}:{vllm_adapter.PATCH_TARGET_PLACEHOLDER}:ro"
    assert mount in command.argv


# --------------------------------------------------------------------------------------------------
# Which variant ran
# --------------------------------------------------------------------------------------------------


def _process(pid: int, role: str, rank: int | None, by_node: dict[int, int]) -> dict[str, Any]:
    """A `placement.json` `measured.*.per_process[]` entry (WP-4.3 shape; JSON keys as strings)."""
    return {
        "pid": pid,
        "role": role,
        "rank": rank,
        "comm": "python3",
        "bytes_by_node": {str(node): size for node, size in by_node.items()},
    }


GIB = 1 << 30


def _landing(placement: ResolvedPlacement, where: str) -> list[dict[str, Any]]:
    """Synthetic worker processes: every rank's bytes on `where` (`mem`: the requested nodes,
    spread evenly; `cpu`: the node of the rank's first core, as stock binds), and a main process
    on the first rank's first CPU node."""

    procs = []
    for index, rank in enumerate(placement.ranks):
        side = list(rank.mem_nodes) if where == "mem" else [rank.cpu_nodes[0]]
        by_node = {node: GIB for node in side}
        rank_field = index if len(placement.ranks) > 1 else None
        procs.append(_process(1000 + index, "child" if rank_field is None else f"rank-{index}",
                              rank_field, by_node))  # fmt: skip
    first = placement.ranks[0].cpu_nodes[0]
    procs.append(_process(999, "main", None, {first: 8 * GIB}))  # never decides
    return procs


@pytest.mark.parametrize("fixture", FLAT_FIXTURES)
@pytest.mark.parametrize("key", ("hbm-1s", "hbm-2s"))
def test_variant_signatures_on_hbm_placements(fixture: str, key: str) -> None:
    placement = _placement(fixture, key)
    patched = vp.detect_variant(placement, _landing(placement, "mem"), min_share=0.9)
    assert patched.variant == vp.VARIANT_HBM
    assert all(rank["share_on_mem_nodes"] == 1.0 for rank in patched.to_dict()["ranks"])
    stock = vp.detect_variant(placement, _landing(placement, "cpu"), min_share=0.9)
    assert stock.variant == vp.VARIANT_STOCK
    assert any("main (driver) process" in reason for reason in stock.reasons)
    # the same with the dict form of placement.json `requested.ranks`
    ranks = placement.to_dict()["ranks"]
    assert vp.detect_variant(ranks, _landing(placement, "mem"), min_share=0.9) == patched


def test_variant_mixed_memory_is_undetermined_and_the_threshold_is_the_callers() -> None:
    placement = _placement("quadrant-flat", "hbm-1s")
    rank = placement.ranks[0]
    procs = [_process(1, "child", None, {rank.mem_nodes[0]: 6 * GIB, rank.cpu_nodes[0]: 4 * GIB})]
    assert vp.detect_variant(placement, procs, min_share=0.9).variant == vp.VARIANT_UNDETERMINED
    assert vp.detect_variant(placement, procs, min_share=0.6).variant == vp.VARIANT_HBM
    for bad in (0.5, 0.2, 1.5, True, "0.9"):
        with pytest.raises(ValueError, match="min_share"):
            vp.detect_variant(placement, procs, min_share=bad)
    with pytest.raises(TypeError):
        vp.detect_variant(placement, procs)  # type: ignore[call-arg]  # no default threshold


def test_variant_leaves_out_helpers_the_monitor_did_not_score() -> None:
    """A helper (vLLM's frontend or EngineCore) with `scored: false` is not a worker: its memory
    on the other socket's DDR must not turn a patched worker into `undetermined` (ADR-042)."""
    placement = _placement("quadrant-flat", "hbm-1s")
    rank = placement.ranks[0]
    on_tiers = {rank.mem_nodes[0]: 95 * GIB // 10, rank.cpu_nodes[0]: GIB // 2}
    worker = {**_process(1, "child", None, on_tiers), "scored": True}
    helper = {**_process(2, "child", None, {rank.cpu_nodes[0]: 4 * GIB}), "scored": False}
    assert vp.detect_variant(placement, [worker], min_share=0.9).variant == vp.VARIANT_HBM
    mixed = vp.detect_variant(placement, [worker, helper], min_share=0.9)
    assert mixed.variant == vp.VARIANT_HBM
    assert any("pid 2" in reason and "not scored" in reason for reason in mixed.reasons)
    # without the flag (older placement.json) the helper still counts, as before
    legacy = {k: v for k, v in helper.items() if k != "scored"}
    undecided = vp.detect_variant(placement, [worker, legacy], min_share=0.9)
    assert undecided.variant == vp.VARIANT_UNDETERMINED


def test_variant_ddr_placement_cannot_tell_the_variants_apart() -> None:
    placement = _placement("snc4-flat", "ddr-2s")
    check = vp.detect_variant(placement, _landing(placement, "mem"), min_share=0.9)
    assert check.variant == vp.VARIANT_UNDETERMINED
    assert any("same signature" in reason for reason in check.reasons)


def test_variant_ranks_that_disagree_are_undetermined() -> None:
    placement = _placement("snc4-flat", "hbm-2s")
    first, second = placement.ranks
    procs = [
        _process(1, "rank-0", 0, {node: GIB for node in first.mem_nodes}),
        _process(2, "rank-1", 1, {second.cpu_nodes[0]: GIB}),
    ]
    check = vp.detect_variant(placement, procs, min_share=0.9)
    assert check.variant == vp.VARIANT_UNDETERMINED
    assert [rank["signature"] for rank in check.ranks] == [vp.VARIANT_HBM, vp.VARIANT_STOCK]
    assert any("disagree" in reason for reason in check.reasons)


def test_variant_unattributed_or_missing_evidence_is_undetermined() -> None:
    placement = _placement("quadrant-flat", "hbm-2s")
    first = placement.ranks[0]
    procs = [
        _process(1, "child", None, {node: GIB for node in first.mem_nodes}),  # two ranks: no rank
        {"pid": 2, "role": "rank-0", "rank": 0, "bytes_by_node": None},
        _process(3, "rank-9", 9, {first.mem_nodes[0]: GIB}),
    ]
    check = vp.detect_variant(placement, procs, min_share=0.9)
    assert check.variant == vp.VARIANT_UNDETERMINED
    text = " ".join(check.reasons)
    assert (
        "not attributed" in text and "no bytes by node" in text and "not a requested rank" in text
    )
    assert "no measured bytes" in text
    assert vp.detect_variant(placement, [], min_share=0.9).variant == vp.VARIANT_UNDETERMINED
