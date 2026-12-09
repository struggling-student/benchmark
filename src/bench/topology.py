"""Run-time NUMA topology discovery from sysfs (ADR-018).

Everything is read from a sysfs/procfs root that defaults to ``/`` and can point at a fixture tree
in tests:

- NUMA nodes: ``sys/devices/system/node/node*/{cpulist,meminfo,distance}``;
- the socket of every CPU: ``sys/devices/system/cpu/cpu*/topology/physical_package_id``;
- physical cores vs SMT siblings: ``core_cpus_list`` (or the older ``thread_siblings_list``);
- the CPU model and ISA flags: ``proc/cpuinfo`` (``sysctl`` on macOS);
- the CPUs and memory nodes this process may use: ``proc/self/status`` (``Cpus_allowed_list``,
  ``Mems_allowed_list``).

Memory-only (CPU-less) nodes are paired with the CPU node nearest to them by NUMA distance; the
socket of a memory-only node is the socket of that CPU node. This pairing is an inference from the
firmware's distance table and has to be checked on the cluster (VALIDATION V-TOPO-1); the snapshot
records the full distance matrix so it can be.

No node id or core count is assumed anywhere in this module: every number comes from the tree being
read.

Run ``python -m bench.topology [--root PATH]`` to print the snapshot that goes into ``run.yaml``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SNAPSHOT_SCHEMA = "bench.topology/1"

#: ISA flags recorded in the snapshot (Linux ``/proc/cpuinfo`` spelling).
ISA_FLAGS: tuple[str, ...] = ("avx512f", "amx_tile", "amx_int8", "amx_bf16")

_XEON_MAX = re.compile(r"Xeon(?:\(R\))?.*CPU Max", re.IGNORECASE)
_NODE_DIR = re.compile(r"node([0-9]+)")
_CPU_DIR = re.compile(r"cpu([0-9]+)")
_MEMTOTAL = re.compile(r"^Node\s+[0-9]+\s+MemTotal:\s+([0-9]+)\s+kB\s*$", re.MULTILINE)

#: Id of the single synthetic node and socket of a topology built without sysfs (macOS,
#: ``virtual``). Linux numbers its first NUMA node and package 0; this is not a cluster node id.
SYNTHETIC_FIRST_ID = 0

NOT_PROVABLE = "placement is not provable on this machine: no NUMA sysfs, topology is synthetic"


# --------------------------------------------------------------------------------------------------
# CPU list helpers (Linux cpulist / numactl syntax)


def parse_cpulist(text: str) -> list[int]:
    """Parse a Linux cpulist (``"0-3,8,10-11"``) into sorted unique ids. Empty text gives ``[]``."""

    ids: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, high = part.split("-", 1)
            start, end = int(low), int(high)
            if end < start:
                raise ValueError(f"descending range in cpulist: {part!r}")
            ids.update(range(start, end + 1))
        else:
            ids.add(int(part))
    return sorted(ids)


def format_cpulist(ids: list[int] | tuple[int, ...]) -> str:
    """Format ids as a compact cpulist (``[0, 1, 2, 3, 8]`` → ``"0-3,8"``)."""

    ordered = sorted(set(ids))
    if not ordered:
        return ""
    parts: list[str] = []
    start = prev = ordered[0]
    for value in ordered[1:]:
        if value == prev + 1:
            prev = value
            continue
        parts.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = value
    parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(parts)


# --------------------------------------------------------------------------------------------------
# Model


@dataclass(frozen=True, slots=True)
class NumaNode:
    id: int
    cpus: tuple[int, ...]
    mem_total_kib: int | None

    @property
    def has_cpus(self) -> bool:
        return bool(self.cpus)

    @property
    def kind(self) -> str:
        """``cpu`` (cores + memory), ``memory_only`` (CPU-less, has memory) or ``empty``."""

        if self.cpus:
            return "cpu"
        if self.mem_total_kib == 0:
            return "empty"
        return "memory_only"


@dataclass(frozen=True, slots=True)
class LogicalCpu:
    id: int
    socket: int | None
    node: int | None
    #: All hardware threads of this CPU's physical core (itself included), restricted to CPUs that
    #: are online in a node. ``None`` when the sibling list could not be read.
    siblings: tuple[int, ...] | None

    @property
    def is_primary(self) -> bool:
        """True for the lowest-numbered hardware thread of its core, or if siblings are unknown."""

        return self.siblings is None or self.id == min(self.siblings)


@dataclass(frozen=True, slots=True)
class MemoryPairing:
    """A memory-only node and the CPU node nearest to it by NUMA distance."""

    memory_node: int
    cpu_node: int | None
    socket: int | None
    distance: int | None
    #: Other CPU nodes at the same smallest distance (a tie broken by lowest node id).
    tied_with: tuple[int, ...]


@dataclass(frozen=True)
class Topology:
    source: str  # "sysfs" | "fallback" | "virtual"
    root: str
    nodes: tuple[NumaNode, ...]
    cpus: tuple[LogicalCpu, ...]
    #: distances[a][b] from ``nodeA/distance``; ``None`` when no distance file was readable.
    distances: dict[int, dict[int, int]] | None
    pairings: tuple[MemoryPairing, ...]
    cpu_model: str | None
    #: The ``ISA_FLAGS`` found, or ``None`` when the flags could not be read.
    isa: dict[str, bool] | None
    isa_source: str | None
    allowed_cpus: tuple[int, ...] | None
    allowed_mems: tuple[int, ...] | None
    warnings: tuple[str, ...]

    # --- nodes ------------------------------------------------------------

    def node(self, node_id: int) -> NumaNode:
        for candidate in self.nodes:
            if candidate.id == node_id:
                return candidate
        raise KeyError(f"no NUMA node {node_id}")

    @property
    def cpu_nodes(self) -> tuple[NumaNode, ...]:
        return tuple(n for n in self.nodes if n.kind == "cpu")

    @property
    def memory_only_nodes(self) -> tuple[NumaNode, ...]:
        return tuple(n for n in self.nodes if n.kind == "memory_only")

    # --- sockets ------------------------------------------------------------

    @property
    def sockets(self) -> tuple[int, ...]:
        return tuple(sorted({c.socket for c in self.cpus if c.socket is not None}))

    def cpu(self, cpu_id: int) -> LogicalCpu:
        for candidate in self.cpus:
            if candidate.id == cpu_id:
                return candidate
        raise KeyError(f"no CPU {cpu_id}")

    def socket_of_node(self, node_id: int) -> int | None:
        """Socket of a CPU node (from its CPUs) or of a memory-only node (from its pairing)."""

        target = self.node(node_id)
        if target.kind == "cpu":
            found = {self.cpu(c).socket for c in target.cpus}
            return found.pop() if len(found) == 1 and None not in found else None
        for pairing in self.pairings:
            if pairing.memory_node == node_id:
                return pairing.socket
        return None

    def cpu_nodes_of_socket(self, socket: int) -> tuple[int, ...]:
        return tuple(n.id for n in self.cpu_nodes if self.socket_of_node(n.id) == socket)

    def memory_nodes_of_socket(self, socket: int) -> tuple[int, ...]:
        """Memory-only nodes paired with a CPU node of ``socket``."""

        return tuple(sorted(p.memory_node for p in self.pairings if p.socket == socket))

    def memory_nodes_of_cpu_node(self, cpu_node: int) -> tuple[int, ...]:
        return tuple(sorted(p.memory_node for p in self.pairings if p.cpu_node == cpu_node))

    def physical_cores_of_socket(self, socket: int) -> tuple[int, ...]:
        """One logical CPU per physical core of ``socket`` (the first sibling), ascending."""

        return tuple(sorted(c.id for c in self.cpus if c.socket == socket and c.is_primary))

    def physical_cores_of_node(self, node_id: int) -> tuple[int, ...]:
        """One logical CPU per physical core of CPU node ``node_id`` (first sibling), ascending."""

        cpus = set(self.node(node_id).cpus)
        return tuple(sorted(c.id for c in self.cpus if c.id in cpus and c.is_primary))

    def logical_cpus_of_socket(self, socket: int) -> tuple[int, ...]:
        return tuple(sorted(c.id for c in self.cpus if c.socket == socket))

    # --- modes ------------------------------------------------------------

    @property
    def xeon_max(self) -> bool:
        return bool(self.cpu_model and _XEON_MAX.search(self.cpu_model))

    @property
    def hbm_mode(self) -> str | None:
        """``flat`` with memory-only nodes, ``cache`` on a Xeon Max without them, else ``None``."""

        if self.memory_only_nodes:
            return "flat"
        if self.xeon_max:
            return "cache"
        return None

    @property
    def cpu_nodes_per_socket(self) -> dict[int, int]:
        return {s: len(self.cpu_nodes_of_socket(s)) for s in self.sockets}

    @property
    def snc_per_socket(self) -> int | None:
        """CPU nodes per socket (one on Quadrant, four on SNC4); ``None`` if they differ, and
        ``None`` on the fallback topology, where the one node is synthetic and the real
        clustering is unknown."""

        if self.source == "fallback":
            return None
        counts = set(self.cpu_nodes_per_socket.values())
        return counts.pop() if len(counts) == 1 else None

    @property
    def smt(self) -> bool | None:
        if not self.cpus or any(c.siblings is None for c in self.cpus):
            return None
        return any(len(c.siblings or ()) > 1 for c in self.cpus)

    # --- provenance ------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """JSON-serializable description for ``run.yaml`` provenance."""

        node_ids = [n.id for n in self.nodes]
        matrix: dict[str, Any] | None = None
        if self.distances is not None:
            matrix = {
                "nodes": node_ids,
                "rows": [[self.distances.get(a, {}).get(b) for b in node_ids] for a in node_ids],
            }
        return {
            "schema": SNAPSHOT_SCHEMA,
            "source": self.source,
            "root": self.root,
            "cpu_model": self.cpu_model,
            "xeon_max": self.xeon_max,
            "isa": dict(self.isa) if self.isa is not None else None,
            "isa_source": self.isa_source,
            "hbm_mode": self.hbm_mode,
            "snc_per_socket": self.snc_per_socket,
            "smt": self.smt,
            "sockets": [
                {
                    "socket": s,
                    "cpu_nodes": list(self.cpu_nodes_of_socket(s)),
                    "memory_only_nodes": list(self.memory_nodes_of_socket(s)),
                    "physical_cores": len(self.physical_cores_of_socket(s)),
                    "logical_cpus": len(self.logical_cpus_of_socket(s)),
                    "first_sibling_cpus": format_cpulist(self.physical_cores_of_socket(s)),
                }
                for s in self.sockets
            ],
            "nodes": [
                {
                    "node": n.id,
                    "kind": n.kind,
                    "cpus": format_cpulist(n.cpus),
                    "socket": self.socket_of_node(n.id),
                    "mem_total_kib": n.mem_total_kib,
                }
                for n in self.nodes
            ],
            "pairing": [
                {
                    "memory_node": p.memory_node,
                    "cpu_node": p.cpu_node,
                    "socket": p.socket,
                    "distance": p.distance,
                    "tied_with": list(p.tied_with),
                    "method": "nearest_cpu_node_by_numa_distance",
                    "verified": False,
                }
                for p in self.pairings
            ],
            "distance_matrix": matrix,
            "allowed_cpus": format_cpulist(self.allowed_cpus)
            if self.allowed_cpus is not None
            else None,
            "allowed_mems": format_cpulist(self.allowed_mems)
            if self.allowed_mems is not None
            else None,
            "warnings": list(self.warnings),
        }


# --------------------------------------------------------------------------------------------------
# Readers


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _read_cpuinfo(root: Path) -> tuple[str | None, set[str] | None]:
    text = _read(root / "proc" / "cpuinfo")
    if text is None:
        return None, None
    model: str | None = None
    flags: set[str] | None = None
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        if model is None and key == "model name":
            model = value or None
        elif flags is None and key in {"flags", "Features"}:
            flags = set(value.split())
        if model is not None and flags is not None:
            break
    return model, flags


def _sysctl(name: str) -> str | None:
    try:
        done = subprocess.run(
            ("sysctl", "-n", name), check=False, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    return done.stdout.strip() or None


def _macos_cpu() -> tuple[str | None, set[str] | None]:
    model = _sysctl("machdep.cpu.brand_string")
    tokens: list[str] = []
    for key in ("machdep.cpu.features", "machdep.cpu.leaf7_features"):
        value = _sysctl(key)
        if value:
            tokens.extend(value.split())
    flags = {t.lower().replace(".", "_") for t in tokens} if tokens else None
    return model, flags


def _isa(flags: set[str] | None) -> dict[str, bool] | None:
    if flags is None:
        return None
    return {flag: flag in flags for flag in ISA_FLAGS}


def _read_allowed(root: Path) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    text = _read(root / "proc" / "self" / "status")
    if text is None:
        return None, None
    cpus: tuple[int, ...] | None = None
    mems: tuple[int, ...] | None = None
    for line in text.splitlines():
        if line.startswith("Cpus_allowed_list:"):
            cpus = tuple(parse_cpulist(line.split(":", 1)[1]))
        elif line.startswith("Mems_allowed_list:"):
            mems = tuple(parse_cpulist(line.split(":", 1)[1]))
    return cpus, mems


def _pair(
    nodes: tuple[NumaNode, ...],
    distances: dict[int, dict[int, int]] | None,
    socket_of_cpu_node: dict[int, int | None],
    warnings: list[str],
) -> tuple[MemoryPairing, ...]:
    pairings: list[MemoryPairing] = []
    cpu_node_ids = [n.id for n in nodes if n.kind == "cpu"]
    for memory in (n for n in nodes if n.kind == "memory_only"):
        candidates: list[tuple[int, int]] = []
        if distances is not None:
            for cpu_node in cpu_node_ids:
                value = distances.get(cpu_node, {}).get(memory.id)
                if value is not None:
                    candidates.append((value, cpu_node))
        if not candidates:
            warnings.append(
                f"memory-only node {memory.id}: no distance from any CPU node; "
                "it is not paired with a socket"
            )
            pairings.append(MemoryPairing(memory.id, None, None, None, ()))
            continue
        best = min(value for value, _ in candidates)
        nearest = sorted(cpu_node for value, cpu_node in candidates if value == best)
        chosen = nearest[0]
        socket = socket_of_cpu_node.get(chosen)
        if len(nearest) > 1:
            tied_sockets = {socket_of_cpu_node.get(n) for n in nearest}
            scope = "different sockets" if len(tied_sockets) > 1 else "the same socket"
            warnings.append(
                f"memory-only node {memory.id}: CPU nodes {nearest} are equally near "
                f"(distance {best}, "
                f"{scope}); paired with the lowest id, {chosen}"
            )
        pairings.append(MemoryPairing(memory.id, chosen, socket, best, tuple(nearest[1:])))
    return tuple(pairings)


def _assemble(
    *,
    source: str,
    root: str,
    nodes: tuple[NumaNode, ...],
    cpus: tuple[LogicalCpu, ...],
    distances: dict[int, dict[int, int]] | None,
    cpu_model: str | None,
    flags: set[str] | None,
    isa_source: str | None,
    allowed_cpus: tuple[int, ...] | None,
    allowed_mems: tuple[int, ...] | None,
    warnings: list[str],
) -> Topology:
    socket_of_cpu: dict[int, int | None] = {c.id: c.socket for c in cpus}
    socket_of_cpu_node: dict[int, int | None] = {}
    for node in nodes:
        if node.kind != "cpu":
            continue
        found = {socket_of_cpu.get(c) for c in node.cpus}
        if len(found) == 1 and None not in found:
            socket_of_cpu_node[node.id] = found.pop()
        else:
            socket_of_cpu_node[node.id] = None
            warnings.append(
                f"CPU node {node.id}: socket unknown or mixed ({sorted(map(str, found))})"
            )
    pairings = _pair(nodes, distances, socket_of_cpu_node, warnings)
    if flags is None:
        warnings.append("ISA flags unavailable (no /proc/cpuinfo flags and no sysctl features)")
    topology = Topology(
        source=source,
        root=root,
        nodes=nodes,
        cpus=cpus,
        distances=distances,
        pairings=pairings,
        cpu_model=cpu_model,
        isa=_isa(flags),
        isa_source=isa_source if flags is not None else None,
        allowed_cpus=allowed_cpus,
        allowed_mems=allowed_mems,
        warnings=(),
    )
    if topology.memory_only_nodes and not topology.xeon_max:
        warnings.append(
            "memory-only NUMA nodes on a CPU that is not a Xeon Max: they are treated as the HBM "
            "tier but may be "
            "another memory type (CXL, PMEM)"
        )
    if topology.sockets and topology.source != "fallback" and topology.snc_per_socket is None:
        warnings.append(f"sockets have different CPU node counts: {topology.cpu_nodes_per_socket}")
    for message in warnings:
        logger.warning("topology: %s", message)
    return Topology(**{**_fields(topology), "warnings": tuple(warnings)})


def _fields(topology: Topology) -> dict[str, Any]:
    return {name: getattr(topology, name) for name in Topology.__dataclass_fields__}


# --------------------------------------------------------------------------------------------------
# Entry points


def discover(root: str | Path = "/") -> Topology:
    """Discover the topology under ``root`` (``/`` on a real machine, a fixture tree in tests).

    Without ``sys/devices/system/node`` (macOS) this returns the one-node fallback of
    :func:`fallback`.
    """

    base = Path(root)
    node_base = base / "sys" / "devices" / "system" / "node"
    if not node_base.is_dir():
        return fallback(base)

    warnings: list[str] = []
    nodes: list[NumaNode] = []
    raw_distance: dict[int, list[int]] = {}
    for path in node_base.iterdir():
        match = _NODE_DIR.fullmatch(path.name)
        if match is None:
            continue
        node_id = int(match.group(1))
        cpulist = _read(path / "cpulist")
        if cpulist is None:
            warnings.append(f"node {node_id}: cpulist unreadable; treated as CPU-less")
        meminfo = _read(path / "meminfo")
        found = _MEMTOTAL.search(meminfo) if meminfo is not None else None
        if found is None:
            warnings.append(f"node {node_id}: MemTotal unreadable")
        nodes.append(
            NumaNode(
                id=node_id,
                cpus=tuple(parse_cpulist(cpulist or "")),
                mem_total_kib=int(found.group(1)) if found else None,
            )
        )
        distance_text = _read(path / "distance")
        if distance_text is not None and distance_text.split():
            raw_distance[node_id] = [int(v) for v in distance_text.split()]
    nodes.sort(key=lambda n: n.id)
    ordered_ids = [n.id for n in nodes]

    distances: dict[int, dict[int, int]] | None = None
    if raw_distance:
        distances = {}
        for node_id, row in sorted(raw_distance.items()):
            if len(row) != len(ordered_ids):
                warnings.append(
                    f"node {node_id}: distance row has {len(row)} entries "
                    f"for {len(ordered_ids)} nodes; ignored"
                )
                continue
            distances[node_id] = dict(zip(ordered_ids, row, strict=True))
    else:
        warnings.append("no NUMA distance table; memory-only nodes cannot be paired with sockets")

    node_of_cpu = {cpu: n.id for n in nodes for cpu in n.cpus}
    online = set(node_of_cpu)
    cpu_base = base / "sys" / "devices" / "system" / "cpu"
    cpus: list[LogicalCpu] = []
    missing_socket: list[int] = []
    missing_siblings: list[int] = []
    for cpu_id in sorted(online):
        topo_dir = cpu_base / f"cpu{cpu_id}" / "topology"
        package = _read(topo_dir / "physical_package_id")
        socket = int(package.strip()) if package and package.strip().lstrip("-").isdigit() else None
        if socket is not None and socket < 0:
            socket = None
        if socket is None:
            missing_socket.append(cpu_id)
        sibling_text = _read(topo_dir / "core_cpus_list")
        if sibling_text is None:
            sibling_text = _read(topo_dir / "thread_siblings_list")
        siblings: tuple[int, ...] | None
        if sibling_text is None:
            siblings = None
            missing_siblings.append(cpu_id)
        else:
            siblings = tuple(s for s in parse_cpulist(sibling_text) if s in online) or (cpu_id,)
        cpus.append(
            LogicalCpu(id=cpu_id, socket=socket, node=node_of_cpu[cpu_id], siblings=siblings)
        )
    if missing_socket:
        warnings.append(f"CPUs without physical_package_id: {format_cpulist(missing_socket)}")
    if missing_siblings:
        warnings.append(
            f"CPUs without a sibling list (SMT unknown): {format_cpulist(missing_siblings)}"
        )

    model, flags = _read_cpuinfo(base)
    isa_source: str | None = "proc_cpuinfo"
    if flags is None and base == Path("/") and platform.system() == "Darwin":
        model, flags = _macos_cpu()
        isa_source = "sysctl"
    allowed_cpus, allowed_mems = _read_allowed(base)

    return _assemble(
        source="sysfs",
        root=str(base),
        nodes=tuple(nodes),
        cpus=tuple(cpus),
        distances=distances,
        cpu_model=model,
        flags=flags,
        isa_source=isa_source,
        allowed_cpus=allowed_cpus,
        allowed_mems=allowed_mems,
        warnings=warnings,
    )


def fallback(root: str | Path = "/", cpu_count: int | None = None) -> Topology:
    """One-node, one-socket topology for machines without NUMA sysfs (macOS laptop).

    Each logical CPU is treated as a core (SMT unknown). Placement on it is not provable.
    """

    base = Path(root)
    count = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    mem_kib: int | None
    try:
        mem_kib = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 1024
    except (ValueError, OSError, AttributeError):
        mem_kib = None
    model: str | None = None
    flags: set[str] | None = None
    isa_source: str | None = None
    if base == Path("/") and platform.system() == "Darwin":
        model, flags = _macos_cpu()
        isa_source = "sysctl"
    else:
        model, flags = _read_cpuinfo(base)
        isa_source = "proc_cpuinfo"
    cpu_ids = tuple(range(count))
    node = NumaNode(id=SYNTHETIC_FIRST_ID, cpus=cpu_ids, mem_total_kib=mem_kib)
    cpus = tuple(
        LogicalCpu(id=c, socket=SYNTHETIC_FIRST_ID, node=SYNTHETIC_FIRST_ID, siblings=None)
        for c in cpu_ids
    )
    return _assemble(
        source="fallback",
        root=str(base),
        nodes=(node,),
        cpus=cpus,
        distances=None,
        cpu_model=model,
        flags=flags,
        isa_source=isa_source,
        allowed_cpus=None,
        allowed_mems=None,
        warnings=[
            f"{NOT_PROVABLE} (one node from os.cpu_count() = {count})",
            "snc_per_socket is unknown: the single node is synthetic, not read from NUMA sysfs",
        ],
    )


def virtual(sockets: int, cores_per_socket: int) -> Topology:
    """A synthetic ``sockets`` × ``cores_per_socket`` topology: a CPU node per socket, no HBM/SMT.

    Mirrors TinyLlama.c's ``LLAMA_TOPOLOGY=virtual:SxT`` for local function tests; never for
    performance.
    """

    if sockets < 1 or cores_per_socket < 1:
        raise ValueError("virtual topology needs at least one socket and one core per socket")
    nodes: list[NumaNode] = []
    cpus: list[LogicalCpu] = []
    for index in range(sockets):
        ident = SYNTHETIC_FIRST_ID + index
        ids = tuple(range(index * cores_per_socket, (index + 1) * cores_per_socket))
        nodes.append(NumaNode(id=ident, cpus=ids, mem_total_kib=None))
        cpus.extend(LogicalCpu(id=c, socket=ident, node=ident, siblings=(c,)) for c in ids)
    return _assemble(
        source="virtual",
        root="virtual",
        nodes=tuple(nodes),
        cpus=tuple(cpus),
        distances=None,
        cpu_model=None,
        flags=None,
        isa_source=None,
        allowed_cpus=None,
        allowed_mems=None,
        warnings=[f"{NOT_PROVABLE} (virtual:{sockets}x{cores_per_socket})"],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m bench.topology", description="Print the discovered NUMA topology as JSON."
    )
    parser.add_argument("--root", default="/", help="sysfs/procfs root to read (default: /)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)
    snapshot = discover(args.root).snapshot()
    json.dump(snapshot, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
