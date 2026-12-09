"""Generate the sysfs/procfs fixture trees for tests/test_topology.py and test_placement.py.

Run from the repository root:

    python tests/fixtures/topology/make_fixtures.py

Every value in these trees is SYNTHETIC test data:

- core counts are deliberately small (4 cores per socket, 2 per SNC sub-node) and are not the
  cluster's;
- NUMA distance tables are invented so that the "nearest CPU node" rule has a unique, known answer;
  they are NOT the CRESCO8 tables (those are captured on the cluster, VALIDATION V-TOPO-1);
- MemTotal values are small round numbers, not real capacities;
- the Xeon Max model string is used only so that model-name detection has something to match.

Fixtures:

- quadrant-flat:             2 sockets, CPU nodes 0,1, memory-only (HBM) nodes 2,3.
- quadrant-flat-interleaved: 2 sockets, CPU nodes 0,2, HBM nodes 3 (socket 0) and 1 (socket 1), and
  CPUs numbered alternately across sockets. No fixed node offset can pass on this tree.
- snc4-flat:                 2 sockets x 4 SNC sub-nodes: CPU nodes 0-7, HBM nodes 8-15 (node 8+i
  nearest CPU node i).
- cache:                     2 sockets, CPU nodes 0,1, no memory-only nodes, Xeon Max model name.
- quadrant-flat-smt:         as quadrant-flat with 2 hardware threads per core (Linux-style
  numbering: siblings of cores 0-7 are CPUs 8-15).
- laptop:                    1 node, 4 CPUs, no AVX-512/AMX, not a Xeon Max.

`full_size_quadrant()` and `full_size_snc4()` return specs shaped like the target node (56 cores
per socket; on SNC4 14 per CPU node) for tests that render full-size commands; those tests write
them to a temporary directory, so they are not trees in this directory.
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent

XEON_MAX = "Intel(R) Xeon(R) CPU Max 9480"
XEON_FLAGS = (
    "fpu sse2 avx avx2 fma avx512f avx512bw avx512_vnni avx512_bf16 amx_bf16 amx_tile amx_int8"
)
LAPTOP_MODEL = "Synthetic Laptop CPU"
LAPTOP_FLAGS = "fpu sse2 avx avx2 fma"

KIB_PER_GIB = 1024 * 1024


@dataclass
class Spec:
    """One fixture: nodes, CPUs, distances and /proc/cpuinfo content."""

    model: str
    flags: str
    # node id -> logical CPU ids (empty for memory-only nodes)
    node_cpus: dict[int, list[int]]
    # node id -> MemTotal in kB
    node_mem_kib: dict[int, int]
    # cpu id -> (socket, sibling cpu ids including itself)
    cpu_topology: dict[int, tuple[int, list[int]]]
    # node id -> distance row, in ascending node-id order
    distance: dict[int, list[int]]
    extra: dict[str, str] = field(default_factory=dict)


def _ranges(ids: list[int]) -> str:
    ids = sorted(ids)
    if not ids:
        return ""
    parts: list[str] = []
    start = prev = ids[0]
    for value in ids[1:]:
        if value == prev + 1:
            prev = value
            continue
        parts.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = value
    parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(parts)


def snc_distance(a: int, b: int) -> int:
    """Synthetic SNC4 Flat distance between nodes ``a`` and ``b`` (CPU nodes 0-7, HBM node 8+i
    nearest CPU node i): CPU->CPU 10 self / 12 same socket / 21 remote; CPU->HBM 13 own sub-node /
    14 same socket / 23 remote; HBM->HBM 10 self / 14 same socket / 23 remote."""

    if a == b:
        return 10
    a_hbm, b_hbm = a >= 8, b >= 8
    same_socket = (a % 8) // 4 == (b % 8) // 4
    if a_hbm != b_hbm:
        if a % 8 == b % 8:
            return 13
        return 14 if same_socket else 23
    if a_hbm:
        return 14 if same_socket else 23
    return 12 if same_socket else 21


def _no_smt(socket_cpus: dict[int, list[int]]) -> dict[int, tuple[int, list[int]]]:
    return {cpu: (socket, [cpu]) for socket, cpus in socket_cpus.items() for cpu in cpus}


def specs() -> dict[str, Spec]:
    ddr = 16 * KIB_PER_GIB
    hbm = 4 * KIB_PER_GIB
    out: dict[str, Spec] = {}

    # Quadrant Flat: synthetic distances 10 local, 21 remote CPU node, 13 local HBM, 23 remote HBM.
    out["quadrant-flat"] = Spec(
        model=XEON_MAX,
        flags=XEON_FLAGS,
        node_cpus={0: [0, 1, 2, 3], 1: [4, 5, 6, 7], 2: [], 3: []},
        node_mem_kib={0: ddr, 1: ddr, 2: hbm, 3: hbm},
        cpu_topology=_no_smt({0: [0, 1, 2, 3], 1: [4, 5, 6, 7]}),
        distance={
            0: [10, 21, 13, 23],
            1: [21, 10, 23, 13],
            2: [13, 23, 10, 23],
            3: [23, 13, 23, 10],
        },
    )

    # Interleaved numbering: CPU nodes 0 (socket 0) and 2 (socket 1); HBM node 1 belongs to socket 1
    # and HBM node 3 to socket 0. CPUs alternate sockets (even -> socket 0, odd -> socket 1).
    out["quadrant-flat-interleaved"] = Spec(
        model=XEON_MAX,
        flags=XEON_FLAGS,
        node_cpus={0: [0, 2, 4, 6], 1: [], 2: [1, 3, 5, 7], 3: []},
        node_mem_kib={0: ddr, 1: hbm, 2: ddr, 3: hbm},
        cpu_topology=_no_smt({0: [0, 2, 4, 6], 1: [1, 3, 5, 7]}),
        distance={
            0: [10, 23, 21, 13],
            1: [23, 10, 13, 23],
            2: [21, 13, 10, 23],
            3: [13, 23, 23, 10],
        },
    )

    # SNC4 Flat: CPU nodes 0-3 on socket 0, 4-7 on socket 1, two cores each. HBM node 8+i is nearest
    # CPU node i. Synthetic distances: CPU->CPU 10 self / 12 same socket / 21 remote; CPU->HBM 13
    # own sub-node / 14 same socket / 23 remote; HBM->HBM 10 self / 14 same socket / 23 remote.
    snc_cpus = {n: [2 * n, 2 * n + 1] for n in range(8)}
    node_cpus = {**snc_cpus, **{8 + n: [] for n in range(8)}}

    out["snc4-flat"] = Spec(
        model=XEON_MAX,
        flags=XEON_FLAGS,
        node_cpus=node_cpus,
        node_mem_kib={n: (ddr if n < 8 else hbm) for n in range(16)},
        cpu_topology=_no_smt({0: list(range(0, 8)), 1: list(range(8, 16))}),
        distance={a: [snc_distance(a, b) for b in range(16)] for a in range(16)},
    )

    out["cache"] = Spec(
        model=XEON_MAX,
        flags=XEON_FLAGS,
        node_cpus={0: [0, 1, 2, 3], 1: [4, 5, 6, 7]},
        node_mem_kib={0: ddr, 1: ddr},
        cpu_topology=_no_smt({0: [0, 1, 2, 3], 1: [4, 5, 6, 7]}),
        distance={0: [10, 21], 1: [21, 10]},
    )

    # SMT on: physical cores 0-3 (socket 0) and 4-7 (socket 1); CPU c+8 is the sibling of CPU c.
    smt_topology: dict[int, tuple[int, list[int]]] = {}
    for core in range(8):
        socket = core // 4
        smt_topology[core] = (socket, [core, core + 8])
        smt_topology[core + 8] = (socket, [core, core + 8])
    out["quadrant-flat-smt"] = Spec(
        model=XEON_MAX,
        flags=XEON_FLAGS,
        node_cpus={0: [0, 1, 2, 3, 8, 9, 10, 11], 1: [4, 5, 6, 7, 12, 13, 14, 15], 2: [], 3: []},
        node_mem_kib={0: ddr, 1: ddr, 2: hbm, 3: hbm},
        cpu_topology=smt_topology,
        distance=out["quadrant-flat"].distance,
    )

    out["laptop"] = Spec(
        model=LAPTOP_MODEL,
        flags=LAPTOP_FLAGS,
        node_cpus={0: [0, 1, 2, 3]},
        node_mem_kib={0: 8 * KIB_PER_GIB},
        cpu_topology=_no_smt({0: [0, 1, 2, 3]}),
        distance={0: [10]},
    )
    return out


def full_size_quadrant(cores: int = 56) -> Spec:
    """A Flat/Quadrant node shaped like the target (2 sockets of ``cores`` cores, no SMT), for tests
    that render full-size commands. It is written to a temporary directory by the test that needs
    it, never committed. Memory sizes are round numbers and the distances are those of
    ``quadrant-flat``: synthetic, not the cluster's."""

    gib = KIB_PER_GIB
    sockets = {0: list(range(cores)), 1: list(range(cores, 2 * cores))}
    return Spec(
        model=XEON_MAX,
        flags=XEON_FLAGS,
        node_cpus={0: sockets[0], 1: sockets[1], 2: [], 3: []},
        node_mem_kib={0: 256 * gib, 1: 256 * gib, 2: 64 * gib, 3: 64 * gib},
        cpu_topology=_no_smt(sockets),
        distance=specs()["quadrant-flat"].distance,
    )


def full_size_snc4(cores_per_node: int = 14) -> Spec:
    """A Flat/SNC4 node shaped like the target: 2 sockets x 4 CPU nodes of ``cores_per_node``
    cores (nodes 0-7, node k = CPUs k*N .. k*N+N-1), HBM nodes 8-15 with node 8+k nearest CPU node
    k. Written to a temporary directory by the tests that need it, never committed. Memory sizes
    are round numbers and the distances are ``snc_distance``: synthetic, not the cluster's."""

    gib = KIB_PER_GIB
    node_cpus = {n: list(range(n * cores_per_node, (n + 1) * cores_per_node)) for n in range(8)}
    sockets = {s: [c for n in range(4 * s, 4 * s + 4) for c in node_cpus[n]] for s in (0, 1)}
    return Spec(
        model=XEON_MAX,
        flags=XEON_FLAGS,
        node_cpus={**node_cpus, **{8 + n: [] for n in range(8)}},
        node_mem_kib={n: (64 * gib if n < 8 else 16 * gib) for n in range(16)},
        cpu_topology=_no_smt(sockets),
        distance={a: [snc_distance(a, b) for b in range(16)] for a in range(16)},
    )


def write(spec: Spec, root: Path) -> None:
    """Write one fixture tree under ``root`` (``root/sys/...`` and ``root/proc/cpuinfo``)."""

    node_base = root / "sys" / "devices" / "system" / "node"
    cpu_base = root / "sys" / "devices" / "system" / "cpu"
    for node in sorted(spec.node_cpus):
        directory = node_base / f"node{node}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "cpulist").write_text(_ranges(spec.node_cpus[node]) + "\n", encoding="utf-8")
        (directory / "meminfo").write_text(
            f"Node {node} MemTotal:       {spec.node_mem_kib[node]} kB\n"
            f"Node {node} MemFree:        {spec.node_mem_kib[node] // 2} kB\n",
            encoding="utf-8",
        )
        (directory / "distance").write_text(
            " ".join(str(value) for value in spec.distance[node]) + "\n", encoding="utf-8"
        )
    for cpu, (socket, siblings) in sorted(spec.cpu_topology.items()):
        directory = cpu_base / f"cpu{cpu}" / "topology"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "physical_package_id").write_text(f"{socket}\n", encoding="utf-8")
        (directory / "core_cpus_list").write_text(_ranges(siblings) + "\n", encoding="utf-8")
        (directory / "thread_siblings_list").write_text(_ranges(siblings) + "\n", encoding="utf-8")
    proc = root / "proc"
    proc.mkdir(parents=True, exist_ok=True)
    blocks = [
        f"processor\t: {cpu}\nmodel name\t: {spec.model}\n"
        f"physical id\t: {socket}\nflags\t\t: {spec.flags}\n"
        for cpu, (socket, _) in sorted(spec.cpu_topology.items())
    ]
    (proc / "cpuinfo").write_text("\n".join(blocks) + "\n", encoding="utf-8")


def generate(destination: Path = HERE) -> list[str]:
    names: list[str] = []
    for name, spec in specs().items():
        target = destination / name
        if target.exists():
            shutil.rmtree(target)
        write(spec, target)
        names.append(name)
    return names


if __name__ == "__main__":
    for written in generate(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE):
        print(written)
