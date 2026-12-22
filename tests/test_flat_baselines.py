"""llama.cpp and vLLM on Flat nodes (ADR-050): one vLLM rank per SNC4 memory domain, and HBM and DDR
used together by page interleave (`hybrid_policy: interleave`, the `mixed-*` keys)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
from test_checks import Run, evaluate, result_of
from test_snc4 import _plan, empty_stores, quadrant_root, snc4_root  # noqa: F401 (fixtures)

from bench import config as c
from bench.engines import llamacpp, tinyllama, vllm
from bench.engines.base import EngineError
from bench.placement import PlacementError, resolve
from bench.topology import discover
from bench.types import ResolvedPlacement

ADAPTERS = {"llamacpp": llamacpp.ENGINE, "vllm": vllm.ENGINE, "vllm-hbm": vllm.ENGINE}
MIXED = sorted(p.stem for p in (c.REPO_ROOT / "configs" / "placements").glob("*mixed-*.yaml"))


def _resolve(key: str, root: Path, mode: str) -> ResolvedPlacement:
    config = c.load_placement(key)
    resolved = resolve(
        config.tier,
        config.sockets,
        config.socket or 0,
        topology=discover(root),
        ranks=mode,
        tp_unit=config.tp_unit,
        domains_per_socket=config.domains_per_socket,
        snc_per_socket=config.snc_per_socket,
        reserve_cores_per_domain=config.reserve_cores_per_domain,
        hybrid_policy=config.hybrid_policy,
    )
    return dataclasses.replace(resolved, treatment=key)


def _dry(engine_key: str, key: str, root: Path, checkpoint: str = "q8"):
    config = c.load_engine(engine_key)
    engine = ADAPTERS[engine_key](config)
    placement = _resolve(key, root, engine.rank_mode)
    return engine.dry_run(_plan(config, key, checkpoint), placement)


def _option(argv: tuple[str, ...], name: str) -> str:
    return argv[argv.index(name) + 1]


# --- vLLM: one rank per memory domain -----------------------------------------------------------


@pytest.mark.parametrize("checkpoint", ["fp32", "q8"])
def test_vllm_runs_one_rank_per_domain_on_its_own_hbm(snc4_root: Path, checkpoint: str) -> None:  # noqa: F811
    command = _dry("vllm-hbm", "snc4-hbm-2s-dom-r1d", snc4_root, checkpoint)
    assert _option(command.argv, "--tensor-parallel-size") == "8"
    assert _option(command.argv, "--threads") == "13"
    assert command.env["VLLM_CPU_OMP_THREADS_BIND"].split("|")[:2] == ["0-12", "14-26"]
    assert command.env["BENCH_VLLM_MEMORY_NODES"] == "8|9|10|11|12|13|14|15"


def test_vllm_socket_ranks_interleave_over_the_sockets_domains(snc4_root: Path) -> None:  # noqa: F811
    command = _dry("vllm-hbm", "snc4-hbm-2s-sock-r1d", snc4_root)
    assert _option(command.argv, "--tensor-parallel-size") == "2"
    assert command.env["VLLM_CPU_OMP_THREADS_BIND"].split("|")[0] == "0-12,14-26,28-40,42-54"
    assert command.env["BENCH_VLLM_MEMORY_NODES"] == "8,9,10,11|12,13,14,15"


def test_vllm_refuses_a_rank_count_that_does_not_match_the_unit(snc4_root: Path) -> None:  # noqa: F811
    engine = vllm.ENGINE(c.load_engine("vllm-hbm"))
    placement = _resolve("snc4-hbm-2s-dom", snc4_root, "per-socket")
    broken = dataclasses.replace(placement, ranks=placement.ranks[:4])
    with pytest.raises(EngineError, match="4 rank"):
        engine.dry_run(_plan(engine.config, "snc4-hbm-2s-dom"), broken)


def test_llamacpp_runs_socket_placements_and_refuses_domain_ranks(snc4_root: Path) -> None:  # noqa: F811
    argv = _dry("llamacpp", "snc4-hbm-2s-sock", snc4_root).argv
    assert argv[:3] == ("numactl", "--physcpubind=0-111", "--interleave=8,9,10,11,12,13,14,15")
    with pytest.raises(EngineError, match="domain_ranks_unsupported"):
        _dry("llamacpp", "snc4-hbm-2s-dom", snc4_root)


# --- both tiers ---------------------------------------------------------------------------------


@pytest.mark.parametrize("key", MIXED)
def test_mixed_placements_interleave_over_both_tiers(
    key: str,
    snc4_root: Path,  # noqa: F811
    quadrant_root: Path,  # noqa: F811
) -> None:
    root = snc4_root if key.startswith("snc4") else quadrant_root
    topo = discover(root)
    placement = _resolve(key, root, "per-socket")
    assert (placement.tier, placement.policy) == ("hybrid", "interleave")
    assert placement.union().policy == "interleave"
    hbm = {n for s in topo.sockets for n in topo.memory_nodes_of_socket(s)}
    for rank in placement.ranks:
        assert set(rank.mem_nodes) == set(rank.cpu_nodes) | (set(rank.mem_nodes) & hbm)
        assert len(rank.mem_nodes) == 2 * len(rank.cpu_nodes)


def test_mixed_commands(snc4_root: Path, quadrant_root: Path) -> None:  # noqa: F811
    argv = _dry("llamacpp", "mixed-2s", quadrant_root).argv
    assert argv[:3] == ("numactl", "--physcpubind=0-111", "--interleave=0,1,2,3")
    env = _dry("vllm-hbm", "mixed-2s", quadrant_root).env
    assert env["BENCH_VLLM_MEMORY_NODES"] == "0,2|1,3"
    env = _dry("vllm-hbm", "snc4-mixed-1s-dom", snc4_root).env
    assert env["BENCH_VLLM_MEMORY_NODES"] == "0,8|1,9|2,10|3,11"


def test_who_refuses_mixed(quadrant_root: Path) -> None:  # noqa: F811
    with pytest.raises(EngineError, match="hybrid_needs_patch"):
        _dry("vllm", "mixed-1s", quadrant_root)
    refused = tinyllama.ENGINE.refusal(
        c.load_engine("tinyllama"), "hybrid", "q8", hybrid_policy="interleave"
    )
    assert refused is not None and refused[0] == "placement:hybrid_is_engine_planned"
    for key in ("llamacpp", "vllm-hbm"):  # an engine-planned hybrid stays refused
        with pytest.raises(EngineError, match="hybrid_unsupported"):
            _dry(key, "hybrid-1s", quadrant_root)


def test_hybrid_policy_needs_the_hybrid_tier(quadrant_root: Path, tmp_path: Path) -> None:  # noqa: F811
    with pytest.raises(PlacementError, match="invalid_hybrid_policy"):
        resolve("hbm", 1, topology=discover(quadrant_root), hybrid_policy="interleave")
    path = tmp_path / "bad.yaml"
    path.write_text(
        'schema_version: "1.0"\nkind: placement\nkey: bad\ntier: hbm\nsockets: 1\n'
        "hybrid_policy: interleave\n"
    )
    with pytest.raises(c.ConfigError, match="hybrid_policy"):
        c.load_placement(path)


# --- the evidence -------------------------------------------------------------------------------


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run(tmp_path / "run")


@pytest.mark.parametrize(
    ("hbm", "ddr", "on_nodes", "expected"),
    [
        (50, 50, 0.95, "pass"),
        (22, 78, 0.95, "pass"),  # HBM full: the rest went to DDR
        (2, 98, 0.95, "fail"),
        (98, 2, 0.95, "fail"),
        (50, 50, 0.40, "fail"),  # half of it on another socket
    ],
)
def test_mixed_needs_bytes_on_both_tiers(
    run: Run, hbm: int, ddr: int, on_nodes: float, expected: str
) -> None:
    def mutate(data: dict[str, Any]) -> None:
        data["placement"].update(key="mixed-1s", tier="hybrid", sockets=1)
        data["placement"]["resolved"]["policy"] = "interleave"

    run.yaml(mutate)
    worker = {"bytes_by_node": {"0": ddr, "2": hbm}, "bytes_by_tier": {"hbm": hbm, "ddr": ddr}}
    helper = {"bytes_by_node": {"1": 900}, "bytes_by_tier": {"hbm": 0, "ddr": 900}, "scored": False}
    measured = {"per_process": [worker, helper], "share_on_requested_nodes": on_nodes}
    run.json("placement.json", {"requested": {"tier": "hybrid"}, "measured": measured})
    assert result_of(evaluate(run, placement_threshold=0.7), "placement_match") == expected
