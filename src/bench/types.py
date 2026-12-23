"""Small value types shared across packages.

`ResolvedPlacement` is the contract between placement resolution (`bench.placement`, WP-1.3) and the
engine adapters (`bench.engines`). Placement resolution turns a placement treatment
(`configs/placements/<key>.yaml`) plus the discovered topology into this object; adapters only read
it. It never contains literals chosen by hand: every CPU and node id comes from topology discovery
(brief §12 rule 5).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

TIERS = ("hbm", "ddr", "hybrid")
#: `engine`: no harness memory policy; the engine plans and binds its own memory (the `hybrid` tier,
#: TinyLlama.c only), so no `numactl --membind/--interleave` is rendered.
MEMORY_POLICIES = ("membind", "interleave", "engine")
#: What one engine rank is when a placement says so (ADR-046): a whole socket, or one memory domain
#: (a CPU-bearing NUMA node with its paired HBM node; four per socket on SNC4).
TP_UNITS = ("socket", "domain")
#: How a `hybrid` placement spreads memory when the engine does not plan it (ADR-050):
#: `interleave` = pages round-robin over the HBM and DDR nodes of each rank. Unset = the engine
#: plans (policy `engine`, TinyLlama.c).
HYBRID_POLICIES = ("interleave",)
#: Transparent-huge-page treatments of a placement (ADR-048).
THP_MODES = ("never",)


def _ids(name: str, values: Iterable[int], *, allow_empty: bool = False) -> tuple[int, ...]:
    items = tuple(values)
    if not items and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{name} must contain integers >= 0, got {item!r}")
    if len(set(items)) != len(items):
        raise ValueError(f"{name} must not contain duplicates")
    return items


@dataclass(frozen=True, slots=True)
class RankPlacement:
    """Where one engine rank (process or tensor-parallel worker) runs and allocates.

    `cpus` are logical CPU ids; `cpu_nodes` are the NUMA nodes those CPUs belong to; `mem_nodes` are
    the NUMA nodes the rank's memory must come from (HBM nodes for `tier: hbm`, the DDR nodes with
    cores for `tier: ddr`, both for `tier: hybrid`, where the engine decides what goes where).
    """

    cpus: tuple[int, ...]
    cpu_nodes: tuple[int, ...]
    mem_nodes: tuple[int, ...]
    socket: int | None = None

    def __post_init__(self) -> None:
        if self.socket is not None and (
            isinstance(self.socket, bool) or not isinstance(self.socket, int) or self.socket < 0
        ):
            raise ValueError(f"socket must be an integer >= 0 or None, got {self.socket!r}")
        object.__setattr__(self, "cpus", _ids("cpus", self.cpus))
        object.__setattr__(self, "cpu_nodes", _ids("cpu_nodes", self.cpu_nodes))
        object.__setattr__(self, "mem_nodes", _ids("mem_nodes", self.mem_nodes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "socket": self.socket,
            "cpus": list(self.cpus),
            "cpu_nodes": list(self.cpu_nodes),
            "mem_nodes": list(self.mem_nodes),
        }


@dataclass(frozen=True, slots=True)
class ResolvedPlacement:
    """A placement treatment resolved against one node's topology for one engine.

    - `tier`, `sockets`: copied from the treatment.
    - `ranks`: one entry per engine rank. llama.cpp and TinyLlama.c run one process (one rank,
      possibly spanning two sockets); vLLM runs one tensor-parallel rank per socket.
    - `policy`: `membind` (allocate only on `mem_nodes`), `interleave` (round-robin pages over
      `mem_nodes`; on `hybrid` with `hybrid_policy: interleave` those are HBM and DDR nodes) or
      `engine` (`hybrid`: the engine binds its own memory over `mem_nodes`).
    - `treatment`: the placement key (`hbm-1s` ...), for provenance.
    - `tp_unit`, `domains_per_socket`: the rank structure a placement asks for explicitly (ADR-046:
      `socket`, or `domain` with N domains per socket, each rank one domain). `None` for every
      placement that does not set them; then `to_dict()` leaves them out.
    - `thp`: `never` starts the engine with transparent huge pages disabled for its whole process
      tree (ADR-048); `None` = the node's setting, and `to_dict()` leaves it out.
    """

    tier: str
    sockets: int
    ranks: tuple[RankPlacement, ...]
    policy: str
    treatment: str | None = None
    notes: tuple[str, ...] = field(default=())
    tp_unit: str | None = None
    domains_per_socket: int | None = None
    thp: str | None = None

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}, got {self.tier!r}")
        if self.sockets not in (1, 2) or isinstance(self.sockets, bool):
            raise ValueError(f"sockets must be 1 or 2, got {self.sockets!r}")
        if self.policy not in MEMORY_POLICIES:
            raise ValueError(f"policy must be one of {MEMORY_POLICIES}, got {self.policy!r}")
        if self.tp_unit is not None and self.tp_unit not in TP_UNITS:
            raise ValueError(f"tp_unit must be one of {TP_UNITS} or None, got {self.tp_unit!r}")
        if self.domains_per_socket is not None and (
            self.tp_unit != "domain"
            or isinstance(self.domains_per_socket, bool)
            or not isinstance(self.domains_per_socket, int)
            or self.domains_per_socket < 1
        ):
            raise ValueError(
                "domains_per_socket is an integer >= 1 and only valid with tp_unit 'domain', got "
                f"{self.domains_per_socket!r} with tp_unit {self.tp_unit!r}"
            )
        if self.thp not in (None, *THP_MODES):
            raise ValueError(f"thp must be one of {THP_MODES} or None, got {self.thp!r}")
        ranks = tuple(self.ranks)
        if not ranks or not all(isinstance(rank, RankPlacement) for rank in ranks):
            raise ValueError("ranks must be a non-empty sequence of RankPlacement")
        object.__setattr__(self, "ranks", ranks)
        object.__setattr__(self, "notes", tuple(self.notes))

    @property
    def cpus(self) -> tuple[int, ...]:
        """All CPUs of all ranks, in rank order."""
        return tuple(cpu for rank in self.ranks for cpu in rank.cpus)

    @property
    def cpu_nodes(self) -> tuple[int, ...]:
        return _union(rank.cpu_nodes for rank in self.ranks)

    @property
    def mem_nodes(self) -> tuple[int, ...]:
        return _union(rank.mem_nodes for rank in self.ranks)

    def union(self) -> ResolvedPlacement:
        """One combined rank over every rank, for single-process engines (llama.cpp, TinyLlama.c).

        The combined rank's ``socket`` is the lowest socket of the ranks; ``sockets`` keeps the
        count. With more than one memory node the policy is ``interleave``; ``engine`` stays.
        """

        if len(self.ranks) == 1:
            return self
        mem_nodes = tuple(sorted({n for r in self.ranks for n in r.mem_nodes}))
        sockets_seen = [r.socket for r in self.ranks if r.socket is not None]
        combined = RankPlacement(
            cpus=tuple(sorted({c for r in self.ranks for c in r.cpus})),
            cpu_nodes=tuple(sorted({n for r in self.ranks for n in r.cpu_nodes})),
            mem_nodes=mem_nodes,
            socket=min(sockets_seen) if sockets_seen else None,
        )
        return ResolvedPlacement(
            tier=self.tier,
            sockets=self.sockets,
            ranks=(combined,),
            policy="engine"
            if self.policy == "engine"
            else ("membind" if len(mem_nodes) == 1 else "interleave"),
            treatment=self.treatment,
            notes=self.notes,
            tp_unit=self.tp_unit,
            domains_per_socket=self.domains_per_socket,
            thp=self.thp,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "treatment": self.treatment,
            "tier": self.tier,
            "sockets": self.sockets,
            "policy": self.policy,
            "ranks": [rank.to_dict() for rank in self.ranks],
            "notes": list(self.notes),
        }
        if self.tp_unit is not None:  # only placements that ask for a rank unit (ADR-046)
            out["tp_unit"] = self.tp_unit
            out["domains_per_socket"] = self.domains_per_socket
        if self.thp is not None:  # ADR-048
            out["thp"] = self.thp
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ResolvedPlacement:
        return cls(
            tier=data["tier"],
            sockets=data["sockets"],
            policy=data["policy"],
            treatment=data.get("treatment"),
            ranks=tuple(
                RankPlacement(
                    cpus=rank["cpus"],
                    cpu_nodes=rank["cpu_nodes"],
                    mem_nodes=rank["mem_nodes"],
                    socket=rank.get("socket"),
                )
                for rank in data["ranks"]
            ),
            notes=tuple(data.get("notes", ())),
            tp_unit=data.get("tp_unit"),
            domains_per_socket=data.get("domains_per_socket"),
            thp=data.get("thp"),
        )


def _union(groups: Iterable[tuple[int, ...]]) -> tuple[int, ...]:
    seen: list[int] = []
    for group in groups:
        for item in group:
            if item not in seen:
                seen.append(item)
    return tuple(seen)
