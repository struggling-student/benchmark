# Hardware, topology and placement

First version (WP-1.3). It describes what `src/bench/topology.py` discovers, how `src/bench/placement.py` turns a
placement treatment into CPUs and memory nodes, and how each engine is meant to apply it. **Nothing here is
validated on the cluster yet** (CRESCO8 is down, see `docs/refactor/VALIDATION.md` V-TOPO-1, V-TOPO-2, V-PLACE-1).
Local tests prove function on synthetic sysfs trees, never cluster behaviour.

Short names used for sources: **brief** = `docs/refactor/BRIEF.md`; **ADR-n** = `docs/refactor/DECISIONS.md`;
**hw-bench** = `struggling-student/hw-bench` at commit `3865c21`; **TL** = TinyLlama.c; **X8**/**X70** =
`TL@6647545:docs/results/xengine-{8b,70b}.md`.

## 1. The cluster nodes (from the brief, not re-measured)

| Item | Value | Source |
| --- | --- | --- |
| CPU | 2 × Intel Xeon CPU Max 9480, 56 cores each, SMT off (an SMT-on node may come) | brief §2.4 |
| Memory | 64 GB HBM2e per socket, ≈ 1 TiB DDR5 per node | brief §2.4 |
| Mode today | Flat, Quadrant | brief §2.4 |
| Usable HBM budget | 56 GiB per socket until the HBM nodes' `MemTotal` is measured (V-CAP-1) | ADR-017, X70:143 |

The code never uses these numbers: core counts, node ids and capacities all come from discovery at run time
(brief §12 rule 5). They are here so that a reader can check the discovered snapshot against them.

## 2. Memory layouts in words

- **Flat + Quadrant** (today). Each socket shows two NUMA nodes: one with the cores and the DDR5, and one with no
  CPUs that holds the socket's HBM. The brief describes the numbering as NUMA 0/1 = DDR + cores (socket 0/1) and
  NUMA 2/3 = CPU-less HBM (socket 0/1) (brief §2.4). The code does not rely on that numbering.
- **Flat + SNC4** (may become available). Each socket is split into four sub-NUMA clusters: 8 nodes with cores and
  DDR, and 8 CPU-less HBM nodes, one per sub-cluster (brief §2.4). Numbering not verified.
- **Cache.** HBM is a memory-side cache in front of DDR and is not visible as a NUMA node: only the nodes with cores
  exist. A previous Cache node also lacked privileged uncore counters (brief §3.3).
- The old code also had an `hbm_only` mode, decided by comparing total memory with a capacity constant
  (`src/bench/hardware.py`, `detect_xeon_max_hbm_mode`). The new module drops it: it needs a capacity literal and the
  brief does not name such a node.

## 3. What `topology.py` discovers, and how

Everything is read from a sysfs/procfs root (`/` by default, a fixture tree in tests). No `numactl`, no `lscpu`.

| Fact | Read from |
| --- | --- |
| NUMA nodes, their CPUs, `MemTotal` | `sys/devices/system/node/node*/{cpulist,meminfo}` |
| NUMA distance matrix | `sys/devices/system/node/node*/distance` (row order = ascending node id) |
| Socket of every CPU | `sys/devices/system/cpu/cpu*/topology/physical_package_id` |
| Physical cores vs SMT siblings | `…/topology/core_cpus_list`, else `thread_siblings_list` |
| CPU model, ISA flags (`avx512f`, `amx_tile`, `amx_int8`, `amx_bf16`) | `proc/cpuinfo`; on macOS `sysctl machdep.cpu.*` |
| CPUs and memory nodes this process may use | `proc/self/status` (`Cpus_allowed_list`, `Mems_allowed_list`) |

Derived facts:

- **Node kind.** `cpu` (has CPUs), `memory_only` (no CPUs, has memory), `empty` (neither).
- **`hbm_mode`.** `flat` if memory-only nodes exist; `cache` on a Xeon Max (model name matches `Xeon … CPU Max`)
  without them; otherwise `null`. Memory-only nodes on a CPU that is not a Xeon Max are still treated as the HBM tier
  and produce a warning (they could be CXL or PMEM).
- **`snc_per_socket`.** Number of CPU nodes per socket: 1 on Quadrant, 4 on SNC4; `null` with a warning if the
  sockets disagree.
- **`smt`.** True if any core has more than one online hardware thread; `null` if sibling lists are missing.
- **Physical cores.** One logical CPU per core: the lowest-numbered online sibling.

`python -m bench.topology [--root PATH]` prints the JSON snapshot (`schema: bench.topology/1`) that goes into
`run.yaml`. It contains the per-socket summary, every node with its kind, socket and `MemTotal`, the pairing table,
the full distance matrix, the allowed CPU and memory sets, and all warnings.

**macOS / no sysfs.** A one-node, one-socket topology built from `os.cpu_count()`, with SMT unknown, ISA flags from
`sysctl` if available (`null` otherwise; discovery never fails), and the warning "placement is not provable on this
machine". `virtual(sockets, cores_per_socket)` builds the same kind of synthetic model with several sockets, as
TL's `LLAMA_TOPOLOGY=virtual:SxT` does (brief §6.2), for local function tests only.

## 4. Pairing HBM nodes with sockets (an inference, not verified)

For each memory-only node *m*, the code reads the distance from every CPU node *c* to *m* (row *c* of the matrix)
and pairs *m* with the CPU node at the smallest distance. A tie is broken by the lowest CPU node id, recorded in
`tied_with`, and warned about (the warning says whether the tied nodes are on the same or on different sockets).
The socket of *m* is the socket of that CPU node. On SNC4 this also pairs each HBM sub-node with its own
sub-cluster.

This follows ADR-018. It assumes that the firmware's distance table makes each HBM node nearest to the cores of its
own socket (and sub-cluster). That is plausible but **not verified on CRESCO8**: the fixtures use synthetic
distances. The snapshot records the full matrix and every pairing with `verified: false` so the first cluster
session can check it against `numactl --hardware` (V-TOPO-1). No offset rule ("HBM = CPU node + 2") exists anywhere:
one fixture numbers HBM nodes out of order to make sure of that.

If the distance table is missing, memory-only nodes stay unpaired and every `hbm` treatment fails with
`hbm_pairing_unknown`.

## 5. Placement treatments

A treatment is a tier (`hbm` or `ddr`) and a socket count (1 or 2; for 1 socket, `socket` picks which, default 0).
`placement.resolve()` returns a `ResolvedPlacement` with `tier`, `sockets`, `policy` and one `RankPlacement` per
socket (`socket`, `cpus`, `cpu_nodes`, `mem_nodes`).

| Treatment | CPU nodes per rank | Memory nodes per rank | Policy |
| --- | --- | --- | --- |
| `ddr-1s` | CPU node(s) of the socket | the same CPU node(s) | `membind` if one node, `interleave` on SNC4 |
| `hbm-1s` | CPU node(s) of the socket | the memory-only node(s) paired with the socket | `membind` if one node, `interleave` on SNC4 |
| `ddr-2s` | one rank per socket, as `ddr-1s` | as `ddr-1s` | as above per rank |
| `hbm-2s` | one rank per socket, as `hbm-1s` | as `hbm-1s` | as above per rank |

- **CPUs.** The first hardware thread of every physical core of the socket, minus `reserve_cores_per_socket`
  highest-numbered cores. The prior art kept one core per socket spare (cores 55 and 111 in the 70B runs; the vLLM
  client pinned to core 55) (`phase0/tinyllama-prior-art.md` B.2–B.4). `helper_cpu(topology, resolved)` returns a
  reserved CPU on the lowest socket in use, or `None` when nothing was reserved.
- **Single-process engines.** `ResolvedPlacement.union()` merges the ranks into one: all CPUs, all CPU nodes, all
  memory nodes, policy `interleave` when there is more than one memory node.
- **Allocation check.** If `proc/self/status` is readable, the resolved CPUs and memory nodes must be inside the
  process's cpuset, otherwise `cpus_not_allowed` / `mems_not_allowed`. On CRESCO8 a Slurm task gets one CPU unless
  `--cpus-per-task` is given, and `--exclusive` does not change that (`develop@e7e38fe:scripts/submit_cresco8.sh`
  comment, inventory `INVENTORY.md` row for lines 23–26).
- **Named errors** (`PlacementError.reason`): `unknown_tier`, `invalid_sockets`, `no_such_socket`,
  `not_enough_sockets`, `partial_multi_socket`, `no_sockets`, `no_cpu_nodes`, `no_hbm_nodes` (Cache mode, laptop),
  `hbm_pairing_unknown`, `invalid_reserve`, `reserve_exhausts_cores`, `invalid_ranks`, `cpus_not_allowed`,
  `mems_not_allowed`, `multi_rank_numactl`.
- `hybrid` (HBM + DDR) exists only in TL and is not in the first matrix (brief §2.4); it is rejected as
  `unknown_tier` for now.
- **On a Cache node** `ddr-*` resolves to the CPU nodes, whose memory sits behind the HBM cache. Such a run is a
  Cache-mode run; `hbm_mode` in the snapshot labels it.

### Renderers

| Function | Output (Quadrant fixture, `hbm`) | Consumer |
| --- | --- | --- |
| `numactl_args(resolved_1s)` | `["--physcpubind=0-3", "--membind=2"]` | llama.cpp, TL launch wrapper |
| `numactl_args(resolved_2s.union())` | `["--physcpubind=0-7", "--interleave=2,3"]` | llama.cpp 2 sockets |
| `vllm_threads_bind(resolved_2s)` | `"0-3\|4-7"` | `VLLM_CPU_OMP_THREADS_BIND` |
| `memory_nodes_per_rank(resolved_2s)` | `"2\|3"` (SNC4: `"8,9,10,11\|12,13,14,15"`) | `BENCH_VLLM_MEMORY_NODES` (patched vLLM, ADR-007) |

The node ids above are the fixture's, not the cluster's.

**`--physcpubind`, not `--cpunodebind`.** ADR-011 and brief §6.1 write the llama.cpp binding as
`--cpunodebind=<cores' node(s)>`. The renderer emits the explicit CPU list instead, because it is the only form that
honours reserved cores and first-sibling-only selection on an SMT node, and it is the same CPU set that vLLM's
thread bind string and llama.cpp's strict cpumask receive. Adding `--cpunodebind` on top would change nothing. On a
node without SMT and with no reserved cores both forms select the same CPUs. This is a deviation in form from
ADR-011 for the manager to confirm.

## 6. How each engine applies a placement (plans, not yet implemented)

- **llama.cpp** (ADR-011, brief §6.1). No `--numa` (it spreads threads over CPU-less nodes too and leaves them
  unpinned; DECISIONS C9). `-lm none`. 1 socket: `numactl` with the socket's CPUs and `--membind` to the target
  node(s); 2 sockets: the union, `--interleave` across both sockets' target nodes. Threads = CPUs used, strict
  cpumask. On two sockets about half of all reads cross UPI; that is its real behaviour and gets reported (brief
  §3.3). Stability of this binding is unmeasured in this repository (V-LC-2).
- **vLLM CPU** (ADR-007, brief §6.3). Explicit `VLLM_CPU_OMP_THREADS_BIND` from `vllm_threads_bind`, one range per
  TP rank, one rank per socket; never `auto` and never `OMP_PROC_BIND`/`OMP_PLACES`. Stock vLLM rebinds each
  worker's memory to the NUMA node of its first core, which is DDR in Flat mode, overriding `numactl` (brief §3.3;
  ADR-007); that is the `vllm` (stock) result. The `vllm-hbm` (patched) variant reads `BENCH_VLLM_MEMORY_NODES` from
  `memory_nodes_per_rank` (a list per rank, so SNC4 interleaves over four HBM sub-nodes, DECISIONS C8). vLLM reads
  `Mems_allowed_list` (the cpuset, not the mempolicy) to find visible memory nodes
  (`phase0/engine-facts.md`, `vllm/utils/cpu_resource_utils.py:172-181`). Whether a comma-separated CPU list per
  rank (needed on SMT or interleaved CPU numbering) is accepted by the pinned vLLM parser is **not verified**; the
  prior art only used plain ranges (`0-54|56-110`, B.4).
- **TinyLlama.c** (brief §6.2). It reads the topology and places its own memory through `LLAMA_SOCKETS`,
  `LLAMA_PLACEMENT`, `LLAMA_TOPOLOGY` and related variables, and verifies its pages. The prior art bound 1-socket
  runs with `numactl --cpunodebind` only and let the engine bind memory (B.2). Rendering `LLAMA_TOPOLOGY` from the
  discovered topology is left to the TL adapter (Phase 3).

Placement is proven, not assumed: per-process per-node memory (`numastat -p`, `/proc/<pid>/numa_maps`) after load
and after the run, and per-tier CAS bandwidth from uncore counters (brief §2.4). That check is a later work package.

## 7. Power: what RAPL can and cannot see

HBM power is not visible in the RAPL DRAM domain (brief §3.3). Per-socket package and DRAM energy are recorded;
HBM energy is not separable and is reported as such, never estimated (brief §4.5). Cluster check: V-RAPL-1.

## 8. Measured bandwidth rooflines

These are the reference ceilings for "achieved bandwidth as a fraction of roofline" (brief §4.5). They come from
hw-bench, not from this repository, and were measured with that repository's kernels.

| Ceiling | Value | Source |
| --- | --- | --- |
| Local HBM read, per socket | ≈ 552 GB/s | brief §2.4; hw-bench `docs/STREAMGAP.md:111` (read kernel 538–552 GB/s, Triad 553–559 GB/s) |
| HBM read, 28 → 56 cores | 387 → 542 GB/s | hw-bench `docs/SCIENTIFIC_CLAIMS.md:8` |
| Local DDR read, per socket | ≈ 262–268 GB/s | brief §2.4; hw-bench `docs/SCIENTIFIC_CLAIMS.md:8` (268 → 262 GB/s from 28 → 56 cores) |
| Remote HBM read | ≈ 50 GB/s | brief §2.4; hw-bench `docs/SCIENTIFIC_CLAIMS.md:13` (46.5 GB/s vs 539 GB/s local, 56 threads) |

Caveats from the same source: the remote-HBM figure rested on one campaign with a CV of 11–15% when first reviewed
(hw-bench `docs/archive/REVIEW_2026-10-12.md:63`); the HBM ceiling is a 56-core sustainable rate at reduced
clocks, about 62% of the firmware-advertised 869 GB/s, not the device's capability (same file, line 62). The
capacity and cost estimates use 552 GB/s (HBM) and 262 GB/s (DDR) per socket
(`phase0/workloads-capacity-cost.md:150`).

## 9. Checking it on the cluster

Run on a compute node inside a Slurm allocation that requests all cores (`--cpus-per-task` set), never on the login
node. Partition and node names live in the git-ignored `configs/cluster/*.env`.

```
PYTHONPATH=src python -m bench.topology > topology.json
numactl --hardware
cat /sys/devices/system/node/node*/distance
lscpu -e=CPU,NODE,SOCKET,CORE
grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
```

Pass criteria (V-TOPO-1, V-TOPO-2, V-PLACE-1): the CPU nodes, memory-only nodes, sockets and `MemTotal` in
`topology.json` match `numactl --hardware`; each memory-only node's `pairing.socket` is the socket whose cores
are nearest to it in the `numactl --hardware` distance table, with no tie warnings; `snc_per_socket` is 1 on
Quadrant and 4 on SNC4; `allowed_cpus` covers every core. Then resolve all four treatments on that node and compare
`numactl_args` with the node ids from `numactl --hardware`.
