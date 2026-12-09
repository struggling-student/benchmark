"""SNC4 placements (ADR-046): the rank unit (`tp_unit`, `domains_per_socket`), the clustering
assertion (`snc_per_socket`) and the shipped `snc4-*` keys, on the small `snc4-flat` fixture
(2 cores per CPU node) and on a full-size synthetic SNC4 node (14 cores per CPU node)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from bench.config import ConfigError, load_placement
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
