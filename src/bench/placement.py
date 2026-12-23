"""Resolve a placement treatment (``tier`` × ``sockets``) to CPUs and memory nodes per engine rank.

A treatment is ``tier`` in ``{"hbm", "ddr", "hybrid"}`` and ``sockets`` in ``{1, 2}`` (plus
``socket`` for 1-socket treatments). :func:`resolve` turns it into a
:class:`~bench.types.ResolvedPlacement` (defined in ``bench.types``) using only a discovered
:class:`~bench.topology.Topology`:

- ``ddr``: memory = the CPU node(s) of each chosen socket (all SNC sub-nodes on SNC4);
- ``hbm``: memory = the memory-only node(s) paired with each chosen socket by NUMA distance;
- ``hybrid``: memory = both, the CPU node(s) and the paired HBM node(s) of each chosen socket, with
  policy ``engine``: the engine (TinyLlama.c only) plans which arena goes to which tier and binds
  it itself, so no ``numactl`` memory policy is rendered (:func:`numactl_args` refuses it). A node
  without HBM refuses ``hybrid`` exactly as it refuses ``hbm``;
- one rank per socket (vLLM tensor parallelism); :meth:`ResolvedPlacement.union` gives the
  single-process view (llama.cpp, TinyLlama.c);
- ``cpus`` = the first hardware thread of every physical core of the socket, minus the
  ``reserve_cores_per_socket`` highest-numbered cores (kept free for helpers such as the client or
  monitors);
- ``policy`` = ``membind`` when a rank has one memory node, ``interleave`` when it has several
  (SNC4, unions); ``engine`` for ``hybrid``.

ADR-046 adds two optional requests, made only by the placements that name them:

- ``tp_unit="domain"`` with ``domains_per_socket=D``: D ranks per socket, one per memory domain
  (the first D CPU nodes of the socket in node order). A domain rank has the physical cores of its
  CPU node, that node as its DDR and the one HBM node paired with it by NUMA distance; a missing,
  shared or tied pairing is refused (``hbm_pairing_ambiguous``), never guessed.
  ``tp_unit="socket"`` keeps the socket ranks above. Both are recorded in the resolved placement.
- ``reserve_cores_per_domain=N`` (ADR-048) leaves the N highest-numbered cores of every CPU node
  of a used socket free, so the ranks stay equal whatever their unit: on SNC4 a domain rank of 14
  cores becomes 13 and a socket rank 52; on Quadrant (one CPU node per socket) it is the same as
  ``reserve_cores_per_socket=N``.
- ``thp="never"`` (ADR-048) is recorded for the launcher; it changes no CPU and no memory node.
- ``snc_per_socket=N``: the node must have N CPU nodes per socket (``clustering_mismatch``
  otherwise), so an SNC4 placement never resolves on a Quadrant node, or the reverse.

ADR-050: ``hybrid_policy="interleave"`` (``hybrid`` only) is the engine-independent way to use both
tiers: pages go round-robin over the HBM and DDR nodes of each rank (policy ``interleave``), so an
engine that cannot plan two tiers (llama.cpp, vLLM) still reads from both.

An impossible treatment raises :class:`PlacementError` with a short machine-readable ``reason``.

The renderers turn a placement into what each engine consumes: ``numactl`` arguments, vLLM's
``VLLM_CPU_OMP_THREADS_BIND``, and the per-rank memory-node string of the patched vLLM variant
(ADR-007).

``numactl_args`` uses ``--physcpubind=<explicit CPU list>`` and never ``--cpunodebind``: the
explicit list is the only form that honours reserved cores and first-sibling-only selection on SMT
nodes, it is the same CPU set that the other engines receive (thread bind string, strict cpumask),
and adding ``--cpunodebind`` on top of it would change nothing. On a node without SMT and with no
reserved cores the two forms select the same CPUs.
"""

from __future__ import annotations

from typing import Literal

from .topology import Topology, discover, format_cpulist
from .types import HYBRID_POLICIES, RankPlacement, ResolvedPlacement

__all__ = [
    "PlacementError",
    "RankPlacement",
    "ResolvedPlacement",
    "harness_cpus",
    "helper_cpu",
    "memory_nodes_per_rank",
    "numactl_args",
    "physcpubind_arg",
    "reserved_cpus",
    "resolve",
    "vllm_threads_bind",
]

Tier = Literal["hbm", "ddr", "hybrid"]
Policy = Literal["membind", "interleave", "engine"]
RankMode = Literal["per-socket", "single"]

TIERS: tuple[str, ...] = ("hbm", "ddr", "hybrid")
#: The note a `hybrid` placement carries: memory is the engine's to place.
HYBRID_NOTE = (
    "hybrid: mem_nodes are the DDR and HBM nodes of the sockets; the engine plans and binds its "
    "own memory over both tiers (policy engine, no numactl memory policy)"
)

#: The note of a `hybrid` placement with `hybrid_policy: interleave` (ADR-050).
INTERLEAVED_NOTE = (
    "hybrid, interleave: pages go round-robin over the DDR and HBM nodes of each rank, whatever "
    "they hold; when one tier is full the kernel takes pages from the other"
)


class PlacementError(ValueError):
    """A treatment that cannot be placed on this node. ``reason`` is a short stable code."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(f"{reason}: {message}")
        self.reason = reason
        self.message = message


def _policy_for(mem_nodes: list[int]) -> Policy:
    return "membind" if len(mem_nodes) == 1 else "interleave"


def _pick_sockets(topology: Topology, sockets: int, socket: int) -> list[int]:
    available = list(topology.sockets)
    if not available:
        raise PlacementError("no_sockets", "the topology has no CPU with a known socket")
    if sockets < 1:
        raise PlacementError("invalid_sockets", f"sockets must be at least 1, got {sockets}")
    if sockets == 1:
        if socket not in available:
            raise PlacementError(
                "no_such_socket", f"socket {socket} not in discovered sockets {available}"
            )
        return [socket]
    if sockets > len(available):
        raise PlacementError(
            "not_enough_sockets",
            f"{sockets} sockets requested, {len(available)} discovered ({available})",
        )
    if sockets < len(available):
        raise PlacementError(
            "partial_multi_socket",
            f"{sockets} of {len(available)} sockets: only 1 socket or all sockets are supported",
        )
    return available


def _without_domain_reserve(topology: Topology, node: int, reserve: int) -> list[int]:
    """The physical cores of a CPU node minus its ``reserve`` highest-numbered ones."""
    cores = list(topology.physical_cores_of_node(node))
    if reserve and reserve >= len(cores):
        raise PlacementError(
            "reserve_exhausts_cores",
            f"reserving {reserve} cores per domain leaves none of the {len(cores)} cores of CPU "
            f"node {node}",
        )
    return cores[: len(cores) - reserve]


def _socket_rank(
    topology: Topology,
    tier: str,
    socket: int,
    reserve: int,
    keep: int | None = None,
    domain_reserve: int = 0,
) -> RankPlacement:
    cpu_nodes = list(topology.cpu_nodes_of_socket(socket))
    if not cpu_nodes:
        raise PlacementError("no_cpu_nodes", f"socket {socket} has no CPU node")
    if tier == "ddr":
        mem_nodes = list(cpu_nodes)
    else:  # hbm, hybrid: the socket's HBM node(s) are required
        mem_nodes = list(topology.memory_nodes_of_socket(socket))
        if not mem_nodes:
            unpaired = [p.memory_node for p in topology.pairings if p.socket is None]
            if unpaired:
                raise PlacementError(
                    "hbm_pairing_unknown",
                    f"memory-only nodes {unpaired} could not be paired with a socket "
                    "(no NUMA distances)",
                )
            mode = topology.hbm_mode or "no HBM mode detected"
            raise PlacementError(
                "no_hbm_nodes",
                f"socket {socket} has no memory-only (HBM) node "
                f"(hbm_mode: {mode}, source: {topology.source})",
            )
    if tier == "hybrid":
        mem_nodes = [*cpu_nodes, *mem_nodes]
    cores = list(topology.physical_cores_of_socket(socket))
    if reserve >= len(cores):
        raise PlacementError(
            "reserve_exhausts_cores",
            f"reserving {reserve} cores leaves none of the {len(cores)} cores of socket {socket}",
        )
    cpus = cores[: len(cores) - reserve]
    if domain_reserve:
        kept = {c for n in cpu_nodes for c in _without_domain_reserve(topology, n, domain_reserve)}
        cpus = [c for c in cpus if c in kept]
    if keep is not None:
        if keep > len(cpus):
            raise PlacementError(
                "cores_per_socket_too_large",
                f"cores_per_socket {keep} exceeds the {len(cpus)} cores of socket {socket}",
            )
        cpus = cpus[:keep]  # the first `keep` physical cores in ascending CPU id
    return RankPlacement(socket=socket, cpus=cpus, cpu_nodes=cpu_nodes, mem_nodes=mem_nodes)


def _domain_ranks(
    topology: Topology, tier: str, socket: int, domains: int, reserve: int = 0
) -> list[RankPlacement]:
    """One rank per memory domain: the first ``domains`` CPU nodes of ``socket`` in node order
    (TinyLlama.c's "first N allowed domains in node order"). Each rank's HBM node is the one
    memory-only node paired with its CPU node; anything else is refused."""
    cpu_nodes = sorted(topology.cpu_nodes_of_socket(socket))
    if len(cpu_nodes) < domains:
        raise PlacementError(
            "not_enough_domains",
            f"{domains} memory domains per socket requested, socket {socket} has "
            f"{len(cpu_nodes)} CPU node(s) {cpu_nodes}",
        )
    ranks = []
    for node in cpu_nodes[:domains]:
        mem_nodes: list[int] = [node]
        if tier != "ddr":
            hbm = [p for p in topology.pairings if p.cpu_node == node]
            if len(hbm) != 1 or hbm[0].tied_with:
                found = [(p.memory_node, list(p.tied_with)) for p in hbm]
                raise PlacementError(
                    "hbm_pairing_ambiguous",
                    f"CPU node {node} needs exactly one memory-only (HBM) node paired with it by "
                    f"NUMA distance and no tie; found (node, tied CPU nodes) {found}",
                )
            mem_nodes = [hbm[0].memory_node] if tier == "hbm" else [node, hbm[0].memory_node]
        cpus = _without_domain_reserve(topology, node, reserve)
        if not cpus:
            raise PlacementError("no_cpu_nodes", f"CPU node {node} has no physical core")
        ranks.append(RankPlacement(socket=socket, cpus=cpus, cpu_nodes=[node], mem_nodes=mem_nodes))
    return ranks


def _check_pairings_untied(topology: Topology, ranks: list[RankPlacement]) -> None:
    """A placement that names its rank unit uses no memory-only node whose pairing was a tie."""
    used = {n for r in ranks for n in r.mem_nodes}
    tied = [p for p in topology.pairings if p.memory_node in used and p.tied_with]
    if tied:
        raise PlacementError(
            "hbm_pairing_ambiguous",
            "memory-only node(s) "
            + ", ".join(f"{p.memory_node} (CPU nodes {[p.cpu_node, *p.tied_with]})" for p in tied)
            + " are equally near several CPU nodes",
        )


def _check_allowed(topology: Topology, ranks: list[RankPlacement]) -> None:
    if topology.allowed_cpus is not None:
        allowed = set(topology.allowed_cpus)
        outside = sorted({c for r in ranks for c in r.cpus} - allowed)
        if outside:
            raise PlacementError(
                "cpus_not_allowed",
                f"CPUs {format_cpulist(outside)} are outside this process's cpuset "
                f"(Cpus_allowed_list {format_cpulist(list(allowed))}); "
                "is the job allocation exclusive?",
            )
    if topology.allowed_mems is not None:
        allowed_mems = set(topology.allowed_mems)
        outside_mems = sorted({n for r in ranks for n in r.mem_nodes} - allowed_mems)
        if outside_mems:
            raise PlacementError(
                "mems_not_allowed",
                f"memory nodes {outside_mems} are outside this process's cpuset "
                f"(Mems_allowed_list {format_cpulist(list(allowed_mems))})",
            )


def resolve(
    tier: str,
    sockets: int,
    socket: int = 0,
    *,
    topology: Topology | None = None,
    reserve_cores_per_socket: int = 0,
    reserve_cores_per_domain: int = 0,
    cores_per_socket: int | None = None,
    ranks: RankMode = "per-socket",
    tp_unit: str | None = None,
    domains_per_socket: int | None = None,
    snc_per_socket: int | None = None,
    thp: str | None = None,
    hybrid_policy: str | None = None,
) -> ResolvedPlacement:
    """Resolve a treatment on ``topology`` (discovered from ``/`` when ``None``).

    ``cores_per_socket`` keeps only the first N physical cores of each socket (ascending CPU id,
    lowest SMT sibling); ``None`` keeps all. The cores left out are reserved cores, so
    ``helper_cpu`` returns the first of them.

    ``socket`` selects the socket of a 1-socket treatment and is ignored otherwise.
    ``ranks="single"`` returns the union directly (single-process engines).

    ``tp_unit``, ``domains_per_socket`` and ``snc_per_socket`` are the ADR-046 requests (module
    docstring); all three ``None`` resolve exactly as before.
    """

    if tier not in TIERS:
        raise PlacementError("unknown_tier", f"tier must be one of {list(TIERS)}, got {tier!r}")
    if hybrid_policy is not None and (tier != "hybrid" or hybrid_policy not in HYBRID_POLICIES):
        raise PlacementError(
            "invalid_hybrid_policy",
            f"hybrid_policy must be one of {list(HYBRID_POLICIES)} and needs tier 'hybrid', got "
            f"{hybrid_policy!r} with tier {tier!r}",
        )
    if ranks not in ("per-socket", "single"):
        raise PlacementError(
            "invalid_ranks", f"ranks must be 'per-socket' or 'single', got {ranks!r}"
        )
    for name, reserve in (
        ("reserve_cores_per_socket", reserve_cores_per_socket),
        ("reserve_cores_per_domain", reserve_cores_per_domain),
    ):
        if reserve < 0:
            raise PlacementError("invalid_reserve", f"{name} must be >= 0, got {reserve}")
    if reserve_cores_per_domain and (reserve_cores_per_socket or cores_per_socket is not None):
        raise PlacementError(
            "invalid_reserve",
            "reserve_cores_per_domain excludes reserve_cores_per_socket and cores_per_socket",
        )
    if cores_per_socket is not None and cores_per_socket < 1:
        raise PlacementError(
            "invalid_cores_per_socket", f"cores_per_socket must be >= 1, got {cores_per_socket}"
        )
    if tp_unit not in (None, "socket", "domain"):
        raise PlacementError(
            "invalid_tp_unit", f"tp_unit must be 'socket', 'domain' or None, got {tp_unit!r}"
        )
    if (tp_unit == "domain") != (domains_per_socket is not None):
        raise PlacementError(
            "invalid_domains_per_socket",
            "domains_per_socket is required with tp_unit 'domain' and valid only with it",
        )
    if domains_per_socket is not None and domains_per_socket < 1:
        raise PlacementError(
            "invalid_domains_per_socket",
            f"domains_per_socket must be >= 1, got {domains_per_socket}",
        )
    if tp_unit is not None and (cores_per_socket is not None or reserve_cores_per_socket):
        raise PlacementError(
            "tp_unit_with_core_subset",
            "a placement with a rank unit keeps its ranks equal: reserve cores with "
            "reserve_cores_per_domain (no cores_per_socket, no reserve_cores_per_socket)",
        )
    topo = topology if topology is not None else discover()
    if snc_per_socket is not None and topo.snc_per_socket != snc_per_socket:
        raise PlacementError(
            "clustering_mismatch",
            f"the placement needs {snc_per_socket} CPU node(s) per socket, this node has "
            f"{topo.snc_per_socket} ({topo.cpu_nodes_per_socket}; hbm_mode {topo.hbm_mode})",
        )
    chosen = _pick_sockets(topo, sockets, socket)
    if tp_unit == "domain":
        assert domains_per_socket is not None
        rank_list = [
            r
            for s in chosen
            for r in _domain_ranks(topo, tier, s, domains_per_socket, reserve_cores_per_domain)
        ]
    else:
        rank_list = [
            _socket_rank(
                topo,
                tier,
                s,
                reserve_cores_per_socket,
                cores_per_socket,
                reserve_cores_per_domain,
            )
            for s in chosen
        ]
    if tp_unit is not None:
        _check_pairings_untied(topo, rank_list)
    _check_allowed(topo, rank_list)
    policy: Policy = "interleave" if any(len(r.mem_nodes) > 1 for r in rank_list) else "membind"
    notes: tuple[str, ...] = ()
    if tier == "hybrid":
        if hybrid_policy is None:
            policy, notes = "engine", (HYBRID_NOTE,)
        else:  # every rank has at least one node of each tier, so the policy is `interleave`
            notes = (INTERLEAVED_NOTE,)
    resolved = ResolvedPlacement(
        tier=tier,
        sockets=sockets,
        policy=policy,
        ranks=rank_list,
        notes=notes,
        tp_unit=tp_unit,
        domains_per_socket=domains_per_socket,
        thp=thp,
    )
    return resolved.union() if ranks == "single" else resolved


def reserved_cpus(topology: Topology, resolved: ResolvedPlacement) -> list[int]:
    """First-sibling CPUs of the used sockets that no rank uses (the reserved cores), ascending."""

    used = {c for r in resolved.ranks for c in r.cpus}
    sockets = sorted({r.socket for r in resolved.ranks} | _union_sockets(topology, resolved))
    return sorted(c for s in sockets for c in topology.physical_cores_of_socket(s) if c not in used)


def _union_sockets(topology: Topology, resolved: ResolvedPlacement) -> set[int]:
    found: set[int] = set()
    for rank in resolved.ranks:
        for node in rank.cpu_nodes:
            socket = topology.socket_of_node(node)
            if socket is not None:
                found.add(socket)
    return found


def helper_cpu(topology: Topology, resolved: ResolvedPlacement) -> int | None:
    """A reserved CPU for helpers (client, monitors), or ``None`` when no core was reserved.

    It is the lowest reserved first-sibling CPU of the lowest socket in use, so a 1-socket treatment
    keeps its helper on the same socket.
    """

    spare = reserved_cpus(topology, resolved)
    if not spare:
        return None
    first_socket = min(_union_sockets(topology, resolved) or {r.socket for r in resolved.ranks})
    on_first = [c for c in spare if topology.cpu(c).socket == first_socket]
    return (on_first or spare)[0]


def harness_cpus(topology: Topology, resolved: ResolvedPlacement) -> tuple[list[int], str]:
    """Where the harness's own threads and children run during a cell (ADR-048), and why:

    - ``reserved``: the cores of the used sockets that no rank uses;
    - ``unused_socket``: the physical cores of the sockets the placement does not use;
    - ``shared``: ``[]``, every core of the node belongs to a rank and the harness is not pinned.

    Only CPUs this process may use count (``allowed_cpus``)."""
    allowed = None if topology.allowed_cpus is None else set(topology.allowed_cpus)

    def usable(cpus: list[int]) -> list[int]:
        return [c for c in cpus if allowed is None or c in allowed]

    spare = usable(reserved_cpus(topology, resolved))
    if spare:
        return spare, "reserved"
    used = {c for r in resolved.ranks for c in r.cpus}
    other = usable(
        [
            c
            for s in topology.sockets
            if not used & set(topology.physical_cores_of_socket(s))
            for c in topology.physical_cores_of_socket(s)
        ]
    )
    return (other, "unused_socket") if other else ([], "shared")


# --------------------------------------------------------------------------------------------------
# Renderers


def _single_rank(placement: ResolvedPlacement | RankPlacement) -> tuple[RankPlacement, Policy]:
    if isinstance(placement, RankPlacement):
        return placement, _policy_for(placement.mem_nodes)
    if len(placement.ranks) != 1:
        raise PlacementError(
            "multi_rank_numactl",
            f"numactl wraps one process; this placement has {len(placement.ranks)} ranks "
            "(use .union() or a rank)",
        )
    return placement.ranks[0], placement.policy


def physcpubind_arg(placement: ResolvedPlacement | RankPlacement) -> str:
    """``--physcpubind=<explicit CPU list>`` of one process, without a memory policy (engines that
    bind their own memory: TinyLlama.c)."""

    rank, _ = _single_rank(placement)
    return f"--physcpubind={format_cpulist(rank.cpus)}"


def numactl_args(placement: ResolvedPlacement | RankPlacement) -> list[str]:
    """``numactl`` arguments for one process: CPU binding, then membind or interleave. A
    placement with policy ``engine`` (``hybrid``) is refused: its memory is the engine's to bind."""

    if isinstance(placement, ResolvedPlacement) and placement.policy == "engine":
        raise PlacementError(
            "engine_memory_policy",
            f"tier {placement.tier!r} leaves memory placement to the engine; there is no numactl "
            "memory policy for it",
        )
    rank, policy = _single_rank(placement)
    nodes = ",".join(str(n) for n in rank.mem_nodes)
    return [physcpubind_arg(rank), f"--{policy}={nodes}"]


def vllm_threads_bind(resolved: ResolvedPlacement) -> str:
    """``VLLM_CPU_OMP_THREADS_BIND``: one CPU list per rank, ranks separated by ``|``."""

    return "|".join(format_cpulist(rank.cpus) for rank in resolved.ranks)


def memory_nodes_per_rank(resolved: ResolvedPlacement) -> str:
    """Per-rank memory nodes for the patched vLLM variant (ADR-007): ``"a,b|c,d"``."""

    return "|".join(",".join(str(n) for n in rank.mem_nodes) for rank in resolved.ranks)
