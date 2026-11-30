"""Resolve a placement treatment (``tier`` × ``sockets``) to CPUs and memory nodes per engine rank.

A treatment is ``tier`` in ``{"hbm", "ddr"}`` and ``sockets`` in ``{1, 2}`` (plus ``socket`` for
1-socket treatments). :func:`resolve` turns it into a :class:`ResolvedPlacement` using only a
discovered :class:`~bench.topology.Topology`:

- ``ddr``: memory = the CPU node(s) of each chosen socket (all SNC sub-nodes on SNC4);
- ``hbm``: memory = the memory-only node(s) paired with each chosen socket by NUMA distance;
- one rank per socket (vLLM tensor parallelism); :meth:`ResolvedPlacement.union` gives the
  single-process view (llama.cpp, TinyLlama.c);
- ``cpus`` = the first hardware thread of every physical core of the socket, minus the
  ``reserve_cores_per_socket`` highest-numbered cores (kept free for helpers such as the client or
  monitors);
- ``policy`` = ``membind`` when a rank has one memory node, ``interleave`` when it has several
  (SNC4, unions).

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

from dataclasses import dataclass, field
from typing import Literal

from .topology import Topology, discover, format_cpulist

Tier = Literal["hbm", "ddr"]
Policy = Literal["membind", "interleave"]
RankMode = Literal["per-socket", "single"]

TIERS: tuple[str, ...] = ("hbm", "ddr")


class PlacementError(ValueError):
    """A treatment that cannot be placed on this node. ``reason`` is a short stable code."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(f"{reason}: {message}")
        self.reason = reason
        self.message = message


@dataclass(frozen=True)
class RankPlacement:
    socket: int
    cpus: list[int]
    cpu_nodes: list[int]
    mem_nodes: list[int]


@dataclass(frozen=True)
class ResolvedPlacement:
    tier: str
    sockets: int
    policy: Policy
    ranks: list[RankPlacement] = field(default_factory=list)

    def union(self) -> ResolvedPlacement:
        """One combined rank over every socket, for single-process engines.

        The combined rank's ``socket`` is the lowest socket of the union; ``sockets`` keeps the
        count. With more than one memory node the policy is ``interleave``.
        """

        if len(self.ranks) == 1:
            return self
        cpus = sorted({c for r in self.ranks for c in r.cpus})
        cpu_nodes = sorted({n for r in self.ranks for n in r.cpu_nodes})
        mem_nodes = sorted({n for r in self.ranks for n in r.mem_nodes})
        combined = RankPlacement(
            socket=min(r.socket for r in self.ranks),
            cpus=cpus,
            cpu_nodes=cpu_nodes,
            mem_nodes=mem_nodes,
        )
        return ResolvedPlacement(
            tier=self.tier,
            sockets=self.sockets,
            policy=_policy_for(mem_nodes),
            ranks=[combined],
        )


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


def _socket_rank(topology: Topology, tier: str, socket: int, reserve: int) -> RankPlacement:
    cpu_nodes = list(topology.cpu_nodes_of_socket(socket))
    if not cpu_nodes:
        raise PlacementError("no_cpu_nodes", f"socket {socket} has no CPU node")
    if tier == "ddr":
        mem_nodes = list(cpu_nodes)
    else:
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
    cores = list(topology.physical_cores_of_socket(socket))
    if reserve >= len(cores):
        raise PlacementError(
            "reserve_exhausts_cores",
            f"reserving {reserve} cores leaves none of the {len(cores)} cores of socket {socket}",
        )
    cpus = cores[: len(cores) - reserve]
    return RankPlacement(socket=socket, cpus=cpus, cpu_nodes=cpu_nodes, mem_nodes=mem_nodes)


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
    ranks: RankMode = "per-socket",
) -> ResolvedPlacement:
    """Resolve a treatment on ``topology`` (discovered from ``/`` when ``None``).

    ``socket`` selects the socket of a 1-socket treatment and is ignored otherwise.
    ``ranks="single"`` returns the union directly (single-process engines).
    """

    if tier not in TIERS:
        raise PlacementError("unknown_tier", f"tier must be one of {list(TIERS)}, got {tier!r}")
    if ranks not in ("per-socket", "single"):
        raise PlacementError(
            "invalid_ranks", f"ranks must be 'per-socket' or 'single', got {ranks!r}"
        )
    if reserve_cores_per_socket < 0:
        raise PlacementError(
            "invalid_reserve",
            f"reserve_cores_per_socket must be >= 0, got {reserve_cores_per_socket}",
        )
    topo = topology if topology is not None else discover()
    chosen = _pick_sockets(topo, sockets, socket)
    rank_list = [_socket_rank(topo, tier, s, reserve_cores_per_socket) for s in chosen]
    _check_allowed(topo, rank_list)
    policy: Policy = "interleave" if any(len(r.mem_nodes) > 1 for r in rank_list) else "membind"
    resolved = ResolvedPlacement(tier=tier, sockets=sockets, policy=policy, ranks=rank_list)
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


def numactl_args(placement: ResolvedPlacement | RankPlacement) -> list[str]:
    """``numactl`` arguments for one process: CPU binding, then membind or interleave."""

    rank, policy = _single_rank(placement)
    nodes = ",".join(str(n) for n in rank.mem_nodes)
    return [f"--physcpubind={format_cpulist(rank.cpus)}", f"--{policy}={nodes}"]


def vllm_threads_bind(resolved: ResolvedPlacement) -> str:
    """``VLLM_CPU_OMP_THREADS_BIND``: one CPU list per rank, ranks separated by ``|``."""

    return "|".join(format_cpulist(rank.cpus) for rank in resolved.ranks)


def memory_nodes_per_rank(resolved: ResolvedPlacement) -> str:
    """Per-rank memory nodes for the patched vLLM variant (ADR-007): ``"a,b|c,d"``."""

    return "|".join(",".join(str(n) for n in rank.mem_nodes) for rank in resolved.ranks)
