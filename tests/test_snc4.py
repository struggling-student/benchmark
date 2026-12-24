"""SNC4 placements (ADR-046): the rank unit (`tp_unit`, `domains_per_socket`), the clustering
assertion (`snc_per_socket`) and the shipped `snc4-*` keys, on the small `snc4-flat` fixture
(2 cores per CPU node) and on a full-size synthetic SNC4 node (14 cores per CPU node)."""

from __future__ import annotations

import dataclasses
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from test_checks import Run, evaluate, result_of

from bench import campaign
from bench import config as c
from bench.cli import main
from bench.config import ConfigError, load_placement
from bench.engines import tinyllama
from bench.engines.base import CellPlan, EngineError
from bench.placement import PlacementError, resolve
from bench.topology import Topology, discover
from bench.types import ResolvedPlacement

sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "topology"))
import make_fixtures  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "topology"
#: key -> (tier, sockets, tp_unit, domains_per_socket)
SNC4_KEYS = {
    f"snc4-{tier}-{s}s-{arm}": (tier, s, *(("socket", None) if arm == "sock" else ("domain", 4)))
    for tier in ("hbm", "ddr", "hybrid")
    for s in (1, 2)
    for arm in ("sock", "dom")
} | {"snc4-hbm-1s-dom-d2": ("hbm", 1, "domain", 2)}


@pytest.fixture(scope="module")
def snc4_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("snc4-full")
    make_fixtures.write(make_fixtures.full_size_snc4(), root)
    return root


@pytest.fixture(scope="module")
def quadrant_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("quadrant-full")
    make_fixtures.write(make_fixtures.full_size_quadrant(), root)
    return root


def _resolve_key(key: str, topology: Topology, ranks: str = "per-socket") -> ResolvedPlacement:
    config = load_placement(key)
    return resolve(
        config.tier,
        config.sockets,
        config.socket or 0,
        topology=topology,
        cores_per_socket=config.cores_per_socket,
        ranks=ranks,
        tp_unit=config.tp_unit,
        domains_per_socket=config.domains_per_socket,
        snc_per_socket=config.snc_per_socket,
    )


def _cpus(start: int, count: int) -> tuple[int, ...]:
    return tuple(range(start, start + count))


# --- configs ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("key", "expected"), sorted(SNC4_KEYS.items()))
def test_shipped_snc4_placements(key: str, expected: tuple) -> None:
    config = load_placement(key)
    tier, sockets, unit, domains = expected
    assert (config.tier, config.sockets, config.tp_unit, config.domains_per_socket) == expected
    assert config.snc_per_socket == 4 and config.cores_per_socket is None
    assert config.socket == (0 if sockets == 1 else None)
    del tier, unit, domains


def test_quadrant_placements_set_none_of_the_new_fields() -> None:
    for key in ("hbm-1s", "hbm-2s", "ddr-1s", "ddr-2s", "hybrid-1s", "hybrid-2s", "hbm-1s-c14"):
        config = load_placement(key)
        assert (config.tp_unit, config.domains_per_socket, config.snc_per_socket) == (None,) * 3


@pytest.mark.parametrize(
    ("extra", "path"),
    [
        ("tp_unit: domain\n", "domains_per_socket"),
        ("domains_per_socket: 2\n", "domains_per_socket"),
        ("tp_unit: socket\ndomains_per_socket: 2\n", "domains_per_socket"),
        ("tp_unit: domain\ndomains_per_socket: 2\ncores_per_socket: 14\n", "cores_per_socket"),
        ("tp_unit: domain\ndomains_per_socket: 4\nsnc_per_socket: 2\n", "domains_per_socket"),
        ("tp_unit: rank\n", "tp_unit"),
        ("snc_per_socket: 0\n", "snc_per_socket"),
    ],
)
def test_invalid_rank_unit_fields_are_refused(tmp_path: Path, extra: str, path: str) -> None:
    file = tmp_path / "bad.yaml"
    file.write_text(
        'schema_version: "1.0"\nkind: placement\nkey: bad\ntier: hbm\nsockets: 1\n' + extra
    )
    with pytest.raises(ConfigError) as error:
        load_placement(file)
    assert error.value.path == path


# --- resolution ---------------------------------------------------------------------------------


def test_domain_ranks_on_the_small_fixture() -> None:
    topo = discover(FIXTURES / "snc4-flat")
    one = resolve("hbm", 1, topology=topo, tp_unit="domain", domains_per_socket=4)
    assert [r.cpus for r in one.ranks] == [(0, 1), (2, 3), (4, 5), (6, 7)]
    assert [r.cpu_nodes for r in one.ranks] == [(0,), (1,), (2,), (3,)]
    assert [r.mem_nodes for r in one.ranks] == [(8,), (9,), (10,), (11,)]
    assert (one.tp_unit, one.domains_per_socket, one.policy) == ("domain", 4, "membind")
    two = resolve("ddr", 2, topology=topo, tp_unit="domain", domains_per_socket=2)
    assert [r.cpu_nodes for r in two.ranks] == [(0,), (1,), (4,), (5,)]
    assert [r.mem_nodes for r in two.ranks] == [(0,), (1,), (4,), (5,)]
    assert [r.socket for r in two.ranks] == [0, 0, 1, 1]
    hybrid = resolve("hybrid", 1, 1, topology=topo, tp_unit="domain", domains_per_socket=1)
    assert [r.mem_nodes for r in hybrid.ranks] == [(4, 12)] and hybrid.policy == "engine"


@pytest.mark.parametrize(
    ("key", "ranks", "cpus_per_rank", "mem_nodes"),
    [
        ("snc4-hbm-1s-sock", 1, 56, [(8, 9, 10, 11)]),
        ("snc4-hbm-1s-dom", 4, 14, [(8,), (9,), (10,), (11,)]),
        ("snc4-hbm-2s-sock", 2, 56, [(8, 9, 10, 11), (12, 13, 14, 15)]),
        ("snc4-hbm-2s-dom", 8, 14, [(n,) for n in range(8, 16)]),
        ("snc4-hbm-1s-dom-d2", 2, 14, [(8,), (9,)]),
        ("snc4-ddr-1s-dom", 4, 14, [(0,), (1,), (2,), (3,)]),
        ("snc4-ddr-2s-sock", 2, 56, [(0, 1, 2, 3), (4, 5, 6, 7)]),
        ("snc4-hybrid-1s-dom", 4, 14, [(n, n + 8) for n in range(4)]),
        ("snc4-hybrid-2s-sock", 2, 56, [(0, 1, 2, 3, 8, 9, 10, 11), (4, 5, 6, 7, 12, 13, 14, 15)]),
    ],
)
def test_full_size_snc4_layouts(
    snc4_root: Path, key: str, ranks: int, cpus_per_rank: int, mem_nodes: list
) -> None:
    resolved = _resolve_key(key, discover(snc4_root))
    assert len(resolved.ranks) == ranks
    assert all(len(r.cpus) == cpus_per_rank for r in resolved.ranks)
    assert [r.mem_nodes for r in resolved.ranks] == mem_nodes
    assert resolved.cpus == _cpus(0, ranks * cpus_per_rank)  # rank order = ascending CPU blocks
    if resolved.tp_unit == "domain":
        assert [r.cpu_nodes for r in resolved.ranks] == [(n,) for n in range(ranks)]
        assert all(r.cpus == _cpus(14 * i, 14) for i, r in enumerate(resolved.ranks))
    union = resolved.union()
    assert len(union.ranks) == 1 and union.tp_unit == resolved.tp_unit
    assert union.domains_per_socket == resolved.domains_per_socket


def test_the_resolved_record_carries_the_rank_unit_only_when_set(snc4_root: Path) -> None:
    topo = discover(snc4_root)
    dom = _resolve_key("snc4-hbm-1s-dom", topo)
    record = dom.to_dict()
    assert (record["tp_unit"], record["domains_per_socket"]) == ("domain", 4)
    assert ResolvedPlacement.from_dict(record) == dom
    sock = _resolve_key("snc4-hbm-1s-sock", topo).to_dict()
    assert (sock["tp_unit"], sock["domains_per_socket"]) == ("socket", None)
    plain = resolve("hbm", 1, topology=topo).to_dict()
    assert "tp_unit" not in plain and "domains_per_socket" not in plain


@pytest.mark.parametrize("key", sorted(SNC4_KEYS))
def test_snc4_keys_are_refused_on_a_quadrant_node(quadrant_root: Path, key: str) -> None:
    with pytest.raises(PlacementError) as error:
        _resolve_key(key, discover(quadrant_root))
    assert error.value.reason == "clustering_mismatch"


def test_quadrant_keys_still_resolve_on_snc4_unchanged(snc4_root: Path) -> None:
    topo = discover(snc4_root)
    plain = resolve("hbm", 1, topology=topo)
    assert plain.ranks[0].mem_nodes == (8, 9, 10, 11) and plain.tp_unit is None
    assert _resolve_key("hbm-1s", topo) == plain


def test_more_domains_than_the_socket_has_are_refused() -> None:
    topo = discover(FIXTURES / "snc4-flat")
    with pytest.raises(PlacementError) as error:
        resolve("hbm", 1, topology=topo, tp_unit="domain", domains_per_socket=8)
    assert error.value.reason == "not_enough_domains"
    quadrant = discover(FIXTURES / "quadrant-flat")
    with pytest.raises(PlacementError) as error:
        resolve("hbm", 1, topology=quadrant, tp_unit="domain", domains_per_socket=2)
    assert error.value.reason == "not_enough_domains"


def test_a_domain_rank_needs_one_untied_hbm_pairing(tmp_path: Path) -> None:
    spec = make_fixtures.specs()["snc4-flat"]
    # HBM node 9 equally near CPU nodes 0 and 1: pairing 9 -> 0 is a tie, CPU node 1 has none
    for a, b in ((9, 0), (9, 1)):
        spec.distance[a][b] = spec.distance[b][a] = 13
    make_fixtures.write(spec, tmp_path / "tied")
    topo = discover(tmp_path / "tied")
    with pytest.raises(PlacementError) as error:
        resolve("hbm", 1, topology=topo, tp_unit="domain", domains_per_socket=4)
    assert error.value.reason == "hbm_pairing_ambiguous"
    with pytest.raises(PlacementError) as error:  # socket ranks refuse the tie too
        resolve("hbm", 1, topology=topo, tp_unit="socket")
    assert error.value.reason == "hbm_pairing_ambiguous"
    ddr = resolve("ddr", 1, topology=topo, tp_unit="domain", domains_per_socket=4)
    assert [r.mem_nodes for r in ddr.ranks] == [(0,), (1,), (2,), (3,)]  # no HBM, no pairing
    assert resolve("hbm", 1, topology=topo).ranks[0].mem_nodes == (8, 9, 10, 11)  # as before


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"tp_unit": "rank"}, "invalid_tp_unit"),
        ({"tp_unit": "domain"}, "invalid_domains_per_socket"),
        ({"tp_unit": "socket", "domains_per_socket": 2}, "invalid_domains_per_socket"),
        ({"tp_unit": "domain", "domains_per_socket": 0}, "invalid_domains_per_socket"),
        (
            {"tp_unit": "domain", "domains_per_socket": 2, "cores_per_socket": 2},
            "tp_unit_with_core_subset",
        ),
        ({"tp_unit": "socket", "reserve_cores_per_socket": 1}, "tp_unit_with_core_subset"),
        ({"snc_per_socket": 1}, "clustering_mismatch"),
    ],
)
def test_invalid_rank_unit_requests_are_refused(kwargs: dict, reason: str) -> None:
    with pytest.raises(PlacementError) as error:
        resolve("hbm", 1, topology=discover(FIXTURES / "snc4-flat"), **kwargs)
    assert error.value.reason == reason


def test_the_clustering_assertion_on_quadrant_is_met() -> None:
    topo = discover(FIXTURES / "quadrant-flat")
    assert resolve("ddr", 2, topology=topo, snc_per_socket=1) == resolve("ddr", 2, topology=topo)


# --- the TinyLlama.c adapter --------------------------------------------------------------------

STARTED = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def empty_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BENCH_BUILD_ROOT", str(tmp_path / "builds"))
    monkeypatch.setenv("BENCH_MODEL_ROOT", str(tmp_path / "models"))


def _plan(engine: c.EngineConfig, placement_key: str, checkpoint: str = "q8") -> CellPlan:
    model = c.load_model("llama-3.1-8b")
    suite = c.load_workload("decode")
    shape = suite.shape("128x512")
    cell = c.Cell(engine.key, model.key, checkpoint, placement_key, suite.key, shape.id, 128, 512)
    return CellPlan(
        cell=cell,
        run_id=cell.run_id(STARTED),
        engine=engine,
        model=model,
        shape=shape,
        protocol=c.Protocol(),
        manifest_sha256="ab" * 32,
    )


def _command(engine_key: str, placement_key: str, topology: Topology):
    config = c.load_engine(engine_key)
    # the Q8 settings of ADR-049 off, whatever the shipped config sets
    off = {"kv_dtype": {"fp32": "f32", "q8": "f32"}, "q8_decode": None, "hybrid_packed": None}
    config = dataclasses.replace(config, settings={**config.settings, **off})
    engine = tinyllama.ENGINE(config)
    placement = dataclasses.replace(
        _resolve_key(placement_key, topology, engine.rank_mode), treatment=placement_key
    )
    return engine, placement, engine.dry_run(_plan(config, placement_key), placement)


DOM4 = {"LLAMA_TP_UNIT": "domain", "LLAMA_DOMAINS_PER_SOCKET": "4"}
DOM2 = {"LLAMA_TP_UNIT": "domain", "LLAMA_DOMAINS_PER_SOCKET": "2"}


def _option(argv: tuple[str, ...], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_snc4_engine_keys_differ_from_tinyllama_only_in_the_rank_unit_knobs() -> None:
    stock, rows = c.load_engine("tinyllama-snc4"), c.load_engine("tinyllama-snc4-rows")
    assert stock.settings["tp_unit_knobs"] is rows.settings["tp_unit_knobs"] is True
    assert (stock.variant, rows.variant) == ("stock", "hybrid-rows")
    assert rows.env == {"LLAMA_HYBRID_SPLIT": "rows"} and stock.env == {}
    for old_key, new in (("tinyllama", stock), ("tinyllama-rows", rows)):
        old = c.load_engine(old_key)
        assert old.pin == new.pin  # one TinyLlama.c pin (ADR-047)
        assert "tp_unit_knobs" not in old.settings
        assert {k: v for k, v in new.settings.items() if k != "tp_unit_knobs"} == old.settings
        assert (new.driver, new.env, new.family) == (old.driver, old.env, old.family)


@pytest.mark.parametrize(
    ("key", "cpus", "threads", "extra"),
    [
        ("snc4-hbm-1s-sock", "0-55", 56, {"LLAMA_TP_UNIT": "socket"}),
        ("snc4-hbm-1s-dom", "0-55", 14, DOM4),
        ("snc4-hbm-2s-sock", "0-111", 56, {"LLAMA_TP_UNIT": "socket"}),
        ("snc4-hbm-2s-dom", "0-111", 14, DOM4),
        ("snc4-hbm-1s-dom-d2", "0-27", 14, DOM2),
    ],
)
def test_arm_commands(snc4_root: Path, key: str, cpus: str, threads: int, extra: dict) -> None:
    _, placement, command = _command("tinyllama-snc4", key, discover(snc4_root))
    assert command.argv[:2] == ("numactl", f"--physcpubind={cpus}")
    assert command.argv[2] == "<build:tinyllama-snc4/tinyllama_driver_q8>"
    assert _option(command.argv, "--threads") == str(threads)
    assert command.env == {
        "LLAMA_KERNELS": "auto",
        "LLAMA_PLACEMENT": "hbm-only",
        "LLAMA_PLACEMENT_STRICT": "1",
        "LLAMA_SOCKETS": str(placement.sockets),
        "LLAMA_THREADS": str(threads),
        **extra,
    }


def test_ddr_and_hybrid_arms_name_their_placement(snc4_root: Path) -> None:
    topo = discover(snc4_root)
    for key, value in (("snc4-ddr-2s-dom", "ddr"), ("snc4-hybrid-1s-sock", "hybrid")):
        _, _, command = _command("tinyllama-snc4", key, topo)
        assert command.env["LLAMA_PLACEMENT"] == value
    _, _, rows = _command("tinyllama-snc4-rows", "snc4-hybrid-2s-dom", topo)
    assert rows.env["LLAMA_HYBRID_SPLIT"] == "rows" and rows.env["LLAMA_TP_UNIT"] == "domain"
    with pytest.raises(EngineError, match="rows_needs_hybrid"):
        _command("tinyllama-snc4-rows", "snc4-hbm-1s-dom", topo)


def test_an_engine_without_the_knobs_refuses_a_rank_unit(snc4_root: Path) -> None:
    for key in ("tinyllama", "tinyllama-rows"):
        placement = "snc4-hybrid-1s-dom" if key.endswith("rows") else "snc4-hbm-1s-sock"
        with pytest.raises(EngineError, match="engine:tp_unit_unsupported"):
            _command(key, placement, discover(snc4_root))


SWAP = {"tinyllama_llama": "tinyllama-snc4_llama", "<build:tinyllama/": "<build:tinyllama-snc4/"}


def _renamed(arg: str) -> str:
    for old, new in SWAP.items():
        arg = arg.replace(old, new)
    return arg


def test_the_snc4_engine_on_a_quadrant_key_is_the_tinyllama_command(quadrant_root: Path) -> None:
    topo = discover(quadrant_root)
    for key in ("hbm-1s", "hbm-2s", "ddr-2s", "hybrid-2s"):
        _, _, old = _command("tinyllama", key, topo)
        _, _, new = _command("tinyllama-snc4", key, topo)
        assert new.env == old.env and "LLAMA_TP_UNIT" not in new.env
        assert new.argv == tuple(_renamed(a) for a in old.argv)


def test_engine_config_env_may_not_set_the_rank_unit() -> None:
    for name in ("LLAMA_TP_UNIT", "LLAMA_DOMAINS_PER_SOCKET"):
        config = dataclasses.replace(c.load_engine("tinyllama-snc4"), env={name: "socket"})
        with pytest.raises(EngineError, match=name):
            tinyllama.ENGINE(config)


def test_domain_ranks_need_the_per_rank_placement(snc4_root: Path) -> None:
    engine, placement, _ = _command("tinyllama-snc4", "snc4-hbm-2s-dom", discover(snc4_root))
    assert engine.threads_per_rank(placement) == 14
    with pytest.raises(EngineError, match="8 are expected"):
        engine.threads_per_rank(placement.union())


def test_notes_name_the_rank_unit(snc4_root: Path) -> None:
    topo = discover(snc4_root)
    engine, placement, _ = _command("tinyllama-snc4", "snc4-hbm-1s-dom", topo)
    notes = engine.placement_notes(placement)
    assert any("rank unit domain" in n and "4 rank(s)" in n for n in notes)
    assert not any("not verified" in n for n in notes)
    plain = engine.placement_notes(_resolve_key("hbm-1s", topo, engine.rank_mode))
    assert any("engine's defaults apply" in n for n in plain)


# --- the started layout (thread_count) ----------------------------------------------------------


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run(tmp_path / "run")


def _requested_dom(sockets: int = 1, per_socket: int = 4) -> list[dict[str, Any]]:
    return [
        {
            "socket": s,
            "cpus": list(range(14 * (4 * s + d), 14 * (4 * s + d) + 14)),
            "cpu_nodes": [4 * s + d],
            "mem_nodes": [8 + 4 * s + d],
        }
        for s in range(sockets)
        for d in range(per_socket)
    ]


def _started(requested: list[dict[str, Any]], unit: str) -> list[dict[str, Any]]:
    return [
        {
            "rank": i,
            "socket": r["socket"],
            "domain": i if unit == "domain" else None,
            "threads": len(r["cpus"]),
            "cpus": list(r["cpus"]),
            "bound_nodes": list(r["mem_nodes"]),
        }
        for i, r in enumerate(requested)
    ]


def _layout_run(
    run: Run,
    requested: list[dict[str, Any]],
    unit: str | None,
    report: Any,
    teams: int | None = None,
    threads: int | None = None,
) -> None:
    def mutate(data: dict[str, Any]) -> None:
        data["engine"]["family"] = "tinyllama"
        data["cell"]["engine"] = "tinyllama-snc4"
        data["placement"]["resolved"]["ranks"] = requested
        if unit is not None:
            data["placement"]["resolved"]["tp_unit"] = unit
            data["placement"]["resolved"]["domains_per_socket"] = 4 if unit == "domain" else None

    run.yaml(mutate)
    size = threads if threads is not None else len(requested[0]["cpus"])
    count = teams if teams is not None else len(requested)
    run.json(
        "engine/driver.json",
        {
            "resolved": {
                "threads": size,
                "teams": [{"index": i, "threads": size} for i in range(count)],
            }
        },
    )
    if report is not None:
        run.json("engine/placement_report.json", report)


def test_the_requested_domain_layout_passes(run: Run) -> None:
    requested = _requested_dom()
    _layout_run(run, requested, "domain", {"ranks": _started(requested, "domain")})
    outcome = evaluate(run)
    assert result_of(outcome, "thread_count") == "pass"
    facts = outcome.threads
    assert facts is not None
    assert (facts["ranks"], facts["started_ranks"], facts["driver_teams"]) == (4, 4, 4)
    assert facts["tp_unit"] == "domain" and facts["layout_problems"] == []
    assert facts["rank_layout"][1] == {
        "rank": 1,
        "domain": 1,
        "threads": 14,
        "cpus": "14-27",
        "bound_nodes": [9],
    }


def test_the_socket_layout_passes(run: Run) -> None:
    requested = [
        {
            "socket": 0,
            "cpus": list(range(56)),
            "cpu_nodes": [0, 1, 2, 3],
            "mem_nodes": [8, 9, 10, 11],
        }
    ]
    started = _started(requested, "socket")
    started[0]["bound_nodes"] = [8, 9, 10, 11]
    _layout_run(run, requested, "socket", {"ranks": started})
    assert result_of(evaluate(run), "thread_count") == "pass"


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda ranks: ranks[:1], "the engine started 1 rank(s), 4 requested"),
        (
            lambda ranks: [{**r, "cpus": list(range(56))} for r in ranks],
            "rank 0: CPUs 0-55 started",
        ),
        (lambda ranks: [{**r, "threads": 56} for r in ranks], "rank 0: 56 threads started"),
        (lambda ranks: [{**r, "domain": None} for r in ranks], "for a 'domain' rank"),
        (lambda ranks: [{**r, "bound_nodes": [0]} for r in ranks], "rank 0: bound nodes [0]"),
        (lambda ranks: [{**r, "bound_nodes": []} for r in ranks], "rank 0: bound nodes []"),
    ],
)
def test_a_wrong_started_layout_fails(run: Run, change: Any, expected: str) -> None:
    requested = _requested_dom()
    _layout_run(run, requested, "domain", {"ranks": change(_started(requested, "domain"))})
    outcome = evaluate(run)
    assert result_of(outcome, "thread_count") == "fail" and outcome.status == "invalid"
    assert expected in outcome.checks["thread_count"]["detail"]


def test_one_rank_of_14_where_four_were_asked_fails(run: Run) -> None:
    """The case the thread count alone cannot see: every team has the requested size."""
    requested = _requested_dom()
    _layout_run(run, requested, "domain", {"ranks": _started(requested, "domain")[:1]}, teams=1)
    outcome = evaluate(run)
    assert result_of(outcome, "thread_count") == "fail"
    detail = outcome.checks["thread_count"]["detail"]
    assert "1 rank(s), 4 requested" in detail and "1 team(s), 4 ranks requested" in detail


def test_a_missing_engine_report_fails_a_rank_unit_cell(run: Run) -> None:
    requested = _requested_dom()
    _layout_run(run, requested, "domain", None)
    outcome = evaluate(run)
    assert result_of(outcome, "thread_count") == "fail"
    assert "placement_report.json does not exist" in outcome.checks["thread_count"]["detail"]
    _layout_run(run, requested, "domain", {"ranks": None})
    assert "has no ranks records" in evaluate(run).checks["thread_count"]["detail"]


def test_a_placement_without_a_rank_unit_keeps_the_previous_facts(run: Run) -> None:
    requested = [
        {
            "socket": s,
            "cpus": list(range(56 * s, 56 * s + 56)),
            "cpu_nodes": [s],
            "mem_nodes": [2 + s],
        }
        for s in (0, 1)
    ]
    _layout_run(run, requested, None, {"ranks": []})  # a report the check must not read
    outcome = evaluate(run)
    assert result_of(outcome, "thread_count") == "pass"
    assert outcome.threads == {
        "requested_per_rank": 56,
        "started_per_rank": 56,
        "ranks": 2,
        "requested_total": 112,
        "started_total": 112,
    }
    assert outcome.checks["thread_count"]["detail"] == "56 threads per rank, as requested"


# --- the campaign files -------------------------------------------------------------------------

#: SNC4 campaign -> the reference campaign whose protocol and shapes it reuses
CAMPAIGNS = {"2026-12-snc4-quadrant": "explore-q8", "2026-12-snc4-quadrant-r5": "q8-threads"}


def _quadrant_counterpart(cell: c.Cell) -> str:
    """The reference cell id: engine tinyllama, the Quadrant placement of the same tier and
    sockets (hbm-1s-c28 for the two-domain scaling arm), the same suite and shape."""
    placement = cell.placement.removeprefix("snc4-")
    placement = "hbm-1s-c28" if placement.endswith("-d2") else placement.rsplit("-", 1)[0]
    engine = cell.engine.replace("tinyllama-snc4", "tinyllama")
    return dataclasses.replace(cell, engine=engine, placement=placement).cell_id


@pytest.mark.parametrize(("key", "reference"), sorted(CAMPAIGNS.items()))
def test_every_snc4_cell_has_its_reference_cell(key: str, reference: str) -> None:
    config, ref = c.load_campaign(key), c.load_campaign(reference)
    assert config.protocol == ref.protocol
    ref_cells = {cell.cell_id: cell for cell in c.expand_campaign(ref)}
    for cell in c.expand_campaign(config):
        assert cell.engine == "tinyllama-snc4" and cell.checkpoint == "q8"
        twin = ref_cells[_quadrant_counterpart(cell)]
        assert (twin.suite, twin.shape_id, twin.context_cap) == (
            cell.suite,
            cell.shape_id,
            cell.context_cap,
        )


def test_the_matrix_has_both_arms_of_every_row() -> None:
    cells = c.expand_campaign(c.load_campaign("2026-12-snc4-quadrant"))
    r5 = c.expand_campaign(c.load_campaign("2026-12-snc4-quadrant-r5"))
    assert (len(cells), len(r5)) == (46, 7)
    ids = {cell.cell_id for cell in cells + r5}
    for cell_id in ids:
        if "-sock_" in cell_id:
            assert cell_id.replace("-sock_", "-dom_") in ids
        elif "-dom-d2_" not in cell_id:
            assert cell_id.replace("-dom_", "-sock_") in ids
    assert {cell.shape_id for cell in r5} == {"128x512"}
    assert all(cell.model == "llama-3.1-8b" for cell in r5)
    assert not any(cell.shape_id == "128x512" for cell in cells)
    assert not any(cell.model == "llama-3.1-8b" and "hybrid" in cell.placement for cell in cells)


def test_plan_prints_the_cells_and_the_estimate(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", "2026-12-snc4-quadrant-r5"]) == 0
    out = capsys.readouterr().out
    assert "7 cells in campaign '2026-12-snc4-quadrant-r5'" in out
    assert "placement=snc4-hbm-1s-dom-d2" in out and "estimate" in out


def test_on_a_quadrant_node_every_snc4_cell_is_skipped(
    quadrant_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["campaign", "2026-12-snc4-quadrant-r5", "--topology", str(quadrant_root)]
    assert main([*args, "--results-root", str(tmp_path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.count("# SKIP (placement:clustering_mismatch)") == 7


def test_dry_run_on_snc4_renders_both_arms(
    snc4_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["campaign", "2026-12-snc4-quadrant-r5", "--topology", str(snc4_root)]
    assert main([*args, "--results-root", str(tmp_path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    blocks = {b.splitlines()[0]: b for b in out.split("# tinyllama-snc4_")[1:]}
    assert len(blocks) == 7 and "SKIP" not in out and "ERROR" not in out
    dom = next(b for k, b in blocks.items() if "_snc4-hbm-2s-dom_" in k)
    assert "LLAMA_DOMAINS_PER_SOCKET=4" in dom and "LLAMA_TP_UNIT=domain" in dom
    assert "LLAMA_THREADS=14" in dom and "--threads 14 " in dom
    assert "--physcpubind=0-111" in dom
    sock = next(b for k, b in blocks.items() if "_snc4-hbm-1s-sock_" in k)
    assert "LLAMA_TP_UNIT=socket" in sock and "LLAMA_DOMAINS_PER_SOCKET" not in sock
    assert "LLAMA_THREADS=56" in sock and "--physcpubind=0-55" in sock
    d2 = next(b for k, b in blocks.items() if "_snc4-hbm-1s-dom-d2_" in k)
    assert "LLAMA_DOMAINS_PER_SOCKET=2" in d2 and "--physcpubind=0-27" in d2


# --- the full campaign on an SNC4 node (ADR-051) --------------------------------------------------


def _full_counterpart(cell: c.Cell) -> tuple[str, ...]:
    """The cell of `full` that a cell of `full-snc4` stands for. One spare core per domain is part
    of vLLM's form on HBM; `full` has it only on `mixed-1s-r1d`."""
    placement = cell.placement.removeprefix("snc4-").replace("-sock", "").replace("-dom", "")
    if not placement.startswith("mixed"):
        placement = placement.removesuffix("-r1d")
    engine = cell.engine.replace("tinyllama-snc4", "tinyllama")
    return (engine, cell.model, cell.checkpoint, placement, cell.suite, cell.shape_id)


def test_full_snc4_has_the_cells_and_the_protocol_of_full() -> None:
    full, snc4 = c.load_campaign("full"), c.load_campaign("full-snc4")
    assert snc4.protocol == full.protocol and snc4.tier == full.tier
    wanted = [
        (x.engine, x.model, x.checkpoint, x.placement, x.suite, x.shape_id)
        for x in c.expand_campaign(full)
    ]
    got = [_full_counterpart(x) for x in c.expand_campaign(snc4)]
    assert sorted(got) == sorted(wanted) and len(set(got)) == len(got)


def test_full_snc4_runs_on_snc4_only_and_every_command_builds(
    snc4_root: Path, quadrant_root: Path
) -> None:
    config = c.load_campaign("full-snc4")
    plan = campaign.build_plan(config, None)
    snc4, quadrant = discover(snc4_root), discover(quadrant_root)
    entries = campaign.classify(plan, snc4)
    assert {e.skip_reason for e in entries if e.skipped} == {"capacity"}
    refused = {e.skip_reason for e in campaign.classify(plan, quadrant)}
    assert refused == {"capacity", "placement:clustering_mismatch"}
    seen = set()
    for entry in entries:
        cell = entry.cell
        form = (cell.engine, cell.model, cell.checkpoint, cell.placement)
        if entry.skipped or form in seen:
            continue
        seen.add(form)
        prepared = campaign.prepare_cell(cell, config.protocol, snc4)
        command = prepared.engine.dry_run(
            prepared.plan(cell.run_id(datetime(2026, 12, 24, tzinfo=timezone.utc))),
            prepared.placement,
        )
        assert command.argv
        if cell.engine == "tinyllama-snc4":
            assert command.env["LLAMA_DOMAINS_PER_SOCKET"] == "4"
            hybrid = cell.placement.startswith("snc4-hybrid")
            assert command.env.get("LLAMA_HYBRID_PACKED") == ("split" if hybrid else None)
    assert len(seen) == 48 + 15  # 1B and 8B, 70B
