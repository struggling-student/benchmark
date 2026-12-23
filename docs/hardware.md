# Hardware, topology and placement

What the benchmark knows about the machine: the Xeon Max node it targets, what `src/bench/topology.py` discovers, how
`src/bench/placement.py` turns a placement treatment into CPUs and memory nodes, how each engine applies it, and what
power measurement can and cannot see.

**Status.** Implemented and tested on synthetic sysfs trees. **Nothing here is validated on the cluster** (CRESCO8 is
down; `docs/refactor/VALIDATION.md`: V-TOPO-1, V-TOPO-2, V-PLACE-1, V-PLACE-2, V-CAP-1, V-RAPL-1). Local tests prove
function, never cluster behaviour.

Short names: **brief** = `docs/refactor/BRIEF.md`; **ADR-n** = `docs/refactor/DECISIONS.md`; **hw-bench** =
`struggling-student/hw-bench` at commit `3865c21`; **TL** = TinyLlama.c; **X8** and **X70** =
`TL@6647545:docs/results/xengine-{8b,70b}.md`.

## 1. The target node (from the brief, not re-measured)

| Item | Value | Source |
| --- | --- | --- |
| CPU | 2 × Intel Xeon CPU Max 9480, 56 cores each, SMT off (an SMT-on node may come) | brief §2.4 |
| Memory | 64 GB HBM2e per socket, about 1 TiB DDR5 per node | brief §2.4 |
| Mode today | Flat, Quadrant | brief §2.4 |
| Usable HBM budget | 56 GiB per socket, a budget until the HBM nodes' `MemTotal` is read (V-CAP-1) | ADR-017, X70:143 |

The code never uses these numbers: core counts, node ids and capacities come from discovery at run time (brief §12
rule 5). The one place that holds planning numbers for the target node is
`configs/nodes/xeon-max-9480-2s.yaml` (ADR-024); every value in it has a source and a label (`brief`, `measured`,
`derived`, `assumption`). It is read only by `bench plan` and the estimator when the machine that runs them is not the
target; at run time the real topology wins. It holds no host names or connection details.

## 2. Memory layouts

| Layout | What the OS shows |
| --- | --- |
| **Flat + Quadrant** (today) | each socket has two NUMA nodes: one with the cores and the DDR5, one with no CPUs that holds the socket's HBM. The brief describes the numbering as NUMA 0 and 1 = DDR + cores of socket 0 and 1, NUMA 2 and 3 = CPU-less HBM of socket 0 and 1 (brief §2.4). The code does not rely on that numbering |
| **Flat + SNC4** (may become available) | each socket is split into four sub-NUMA clusters: 8 nodes with cores and DDR, and 8 CPU-less HBM nodes, one per sub-cluster (brief §2.4). Numbering not verified |
| **Cache** | HBM is a memory-side cache in front of DDR and is not a NUMA node: only the nodes with cores exist. A previous Cache node also lacked privileged uncore counters (brief §3.3), so such cells are timing-first |

Consequences for a benchmark: in **Flat** mode memory is placed on HBM or DDR by binding to the right node, and a
placement can be proven from per-node page counts. In **Cache** mode there is no node to bind to: an `hbm-*` treatment
is refused (`no_hbm_nodes`), and a `ddr-*` treatment is a Cache-mode run (`hbm_mode: cache` in the snapshot labels it).
The old code also had an `hbm_only` mode decided by a capacity constant; it is gone (it needed a literal and the brief
names no such node).

## 3. What `topology.py` discovers, and how

Everything is read from a sysfs and procfs root (`/` by default, a fixture tree in tests). No `numactl`, no `lscpu`.

| Fact | Read from |
| --- | --- |
| NUMA nodes, their CPUs, `MemTotal` | `sys/devices/system/node/node*/{cpulist,meminfo}` |
| NUMA distance matrix | `sys/devices/system/node/node*/distance` (row order = ascending node id) |
| Socket of every CPU | `sys/devices/system/cpu/cpu*/topology/physical_package_id` |
| Physical cores and SMT siblings | `…/topology/core_cpus_list`, else `thread_siblings_list` |
| CPU model, ISA flags (`avx512f`, `amx_tile`, `amx_int8`, `amx_bf16`) | `proc/cpuinfo`; on macOS `sysctl machdep.cpu.*` |
| CPUs and memory nodes this process may use | `proc/self/status` (`Cpus_allowed_list`, `Mems_allowed_list`) |

Derived facts:

- **Node kind.** `cpu` (has CPUs), `memory_only` (no CPUs, has memory), `empty` (neither).
- **`hbm_mode`.** `flat` if memory-only nodes exist; `cache` on a Xeon Max (model name matches `Xeon … CPU Max`) without
  them; otherwise `null`. Memory-only nodes on a CPU that is not a Xeon Max are still treated as the HBM tier and produce
  a warning (they could be CXL or PMEM).
- **`snc_per_socket`.** The number of CPU nodes per socket: 1 on Quadrant, 4 on SNC4; `null` with a warning if the sockets
  disagree, and `null` with a warning on the laptop fallback topology (`source: fallback`), where the one node is synthetic
  and the clustering is unknown.
- **`smt`.** True if any core has more than one online hardware thread; `null` if sibling lists are missing.
- **Physical cores.** One logical CPU per core: the lowest-numbered online sibling.

`bench check --topology` prints the JSON snapshot (`schema: bench.topology/1`) that goes into `run.yaml`; `python -m
bench.topology [--root PATH]` does the same for a sysfs tree. It holds the per-socket summary, every node with its kind,
socket and `MemTotal`, the pairing table, the full distance matrix, the allowed CPU and memory sets, and all warnings.

**macOS or no sysfs.** A one-node, one-socket topology built from `os.cpu_count()`, SMT unknown, ISA flags from `sysctl`
if available (`null` otherwise; discovery never fails), and the warning "placement is not provable on this machine".
`virtual(sockets, cores_per_socket)` builds a synthetic model with several sockets, as TL's `LLAMA_TOPOLOGY=virtual:SxT`
does (brief §6.2), for local function tests only.

Test fixtures (`tests/fixtures/topology/`): `quadrant-flat`, `quadrant-flat-interleaved` (HBM nodes numbered out of
order, to rule out any offset rule), `quadrant-flat-smt`, `snc4-flat`, `cache`, `laptop`. `bench campaign … --topology
quadrant-flat --dry-run` plans against one of them.

## 4. Pairing HBM nodes with sockets (an inference, not verified)

For each memory-only node *m*, the code reads the distance from every CPU node *c* to *m* and pairs *m* with the CPU node
at the smallest distance. A tie goes to the lowest CPU node id, is recorded in `tied_with` and warned about (the warning
says whether the tied nodes are on the same or on different sockets). The socket of *m* is the socket of that CPU node;
on SNC4 this also pairs each HBM sub-node with its own sub-cluster (ADR-018).

This assumes that the firmware's distance table makes each HBM node nearest to the cores of its own socket and
sub-cluster. That is plausible but **not verified on CRESCO8**: the fixtures use synthetic distances. The snapshot records
the whole matrix and every pairing with `verified: false`, so the first cluster session can compare it with `numactl
--hardware` (V-TOPO-1, R-03). No offset rule ("HBM = CPU node + 2") exists anywhere. If the distance table is missing,
memory-only nodes stay unpaired and every `hbm` treatment fails with `hbm_pairing_unknown`.

## 5. Placement treatments

A treatment is a tier (`hbm`, `ddr` or `hybrid`) and a socket count (1 or 2; for 1 socket, `socket` picks which, default
0): the six files of `configs/placements/` (`hbm-1s`, `hbm-2s`, `ddr-1s`, `ddr-2s`, `hybrid-1s`, `hybrid-2s`). They hold no node ids. `placement.resolve()`
returns a `ResolvedPlacement` with `tier`, `sockets`, `policy` and one `RankPlacement` per socket (`socket`, `cpus`,
`cpu_nodes`, `mem_nodes`).

| Treatment | CPU nodes per rank | Memory nodes per rank | Policy |
| --- | --- | --- | --- |
| `ddr-1s` | the CPU node(s) of the socket | the same CPU node(s) | `membind` for one node, `interleave` on SNC4 |
| `hbm-1s` | the CPU node(s) of the socket | the memory-only node(s) paired with the socket | `membind` for one node, `interleave` on SNC4 |
| `ddr-2s` | one rank per socket, as `ddr-1s` | as `ddr-1s` | as above, per rank |
| `hbm-2s` | one rank per socket, as `hbm-1s` | as `hbm-1s` | as above, per rank |
| `hybrid-1s`, `hybrid-2s` | as `hbm-*` | the CPU node(s) and the paired HBM node(s) of each socket | `engine`: no `numactl` memory policy (TinyLlama.c plans and binds its own memory over both tiers) |
| `mixed-1s`, `mixed-2s` | as `hbm-*` | as `hybrid-*` | `interleave`: pages go round-robin over the DDR and HBM nodes of each rank (llama.cpp, `vllm-hbm`; ADR-050) |

What the renderers give on three fixtures (node ids and core counts are the fixtures', not the cluster's; computed with
this checkout):

| Fixture | Treatment | `numactl_args` of the single-process view | `vllm_threads_bind` | `memory_nodes_per_rank` |
| --- | --- | --- | --- | --- |
| `quadrant-flat` | `hbm-1s` | `--physcpubind=0-3 --membind=2` | `0-3` | `2` |
| `quadrant-flat` | `hbm-2s` | `--physcpubind=0-7 --interleave=2,3` | `0-3\|4-7` | `2\|3` |
| `quadrant-flat` | `ddr-2s` | `--physcpubind=0-7 --interleave=0,1` | `0-3\|4-7` | `0\|1` |
| `snc4-flat` | `hbm-1s` | `--physcpubind=0-7 --interleave=8,9,10,11` | `0-7` | `8,9,10,11` |
| `snc4-flat` | `hbm-2s` | `--physcpubind=0-15 --interleave=8,9,10,11,12,13,14,15` | `0-7\|8-15` | `8,9,10,11\|12,13,14,15` |
| `cache` | `hbm-1s` | refused: `no_hbm_nodes` | | |
| `cache` | `ddr-1s` | `--physcpubind=0-3 --membind=0` | `0-3` | `0` |

- **CPUs.** The first hardware thread of every physical core of the socket, minus `reserve_cores_per_socket` of the
  highest-numbered ones. That argument is a parameter of `placement.resolve()` only: no placement config sets it. It
  exists because the prior art kept one core per socket spare (cores 55 and 111 in the 70B runs, the vLLM client
  pinned to core 55; `docs/refactor/phase0/tinyllama-prior-art.md` B.2 to B.4). `helper_cpu()` returns a reserved CPU on the
  lowest socket in use, or `None` when nothing was reserved.
- **Spare cores and the harness (ADR-048).** The placement field `reserve_cores_per_domain: N` leaves the N
  highest-numbered cores of every CPU node free: 55 of 56 cores per socket on Quadrant, 13 of 14 per memory domain (52 per
  socket) on SNC4, the same set for socket ranks and domain ranks. The `-r1d` keys set it to 1. It cannot be combined with
  `reserve_cores_per_socket` or `cores_per_socket` (`invalid_reserve`). During a cell the harness (samplers, `perf stat`)
  is pinned to the reserved cores, else to the CPUs of the unused socket, else not at all (`harness_cpus()`).
- **Huge pages (ADR-048).** The placement field `thp: never` starts the engine under `src/bench/nothp.py`, which sets
  `PR_SET_THP_DISABLE` for the command and everything it starts. Absent = the node's setting. The `-nothp` keys set it.
- **Cores per socket.** An optional placement field `cores_per_socket` (a positive integer, at most the socket's physical
  cores; `resolve(cores_per_socket=N)`) keeps the first N physical cores of each socket in ascending CPU id (the lowest
  SMT sibling, as above), so TinyLlama.c's `--threads` (the CPUs of one socket) and `--physcpubind` both shrink. A larger
  value is refused (`cores_per_socket_too_large`). Absent = every core, as before. The cores left out count as reserved
  for `helper_cpu()` (it returns the first of them). The shipped `-cN` files (`hbm-1s-c14`, `-c28`, `-c42`, `ddr-1s-c14`,
  `-c28`, `-c42`, `hbm-2s-c28`, `-c42`, `hybrid-2s-c28`) are their base placement plus the field; the placement key, so
  the cell id, carries the thread count. The planner and the estimator accept the field and scale nothing: the estimates
  are those of the base placement.
- **Rank units (ADR-046).** Optional fields `tp_unit` (`socket` or `domain`), `domains_per_socket` (with `domain` only,
  required there) and `snc_per_socket`. `domain` gives `domains_per_socket` ranks per socket, one per memory domain: the
  first N CPU nodes of the socket in node order, each rank with that node's physical cores, that node as its DDR and the
  one memory-only node paired with it (13 against 14 in the synthetic `snc4-flat` distances); a missing, shared or tied
  pairing is refused (`hbm_pairing_ambiguous`). `socket` keeps the socket ranks above. `snc_per_socket` refuses a node
  with another CPU node count (`clustering_mismatch`), so the `snc4-*` keys (`snc4-{hbm,ddr,hybrid}-{1s,2s}-{sock,dom}`
  and `snc4-hbm-1s-dom-d2`, all with `snc_per_socket: 4`) never resolve on a Quadrant node. Placements without the
  fields resolve exactly as before, also on an SNC4 node. TinyLlama.c runs them at a pin that knows the knobs
  (`tinyllama-snc4`, [engines/tinyllama.md](engines/tinyllama.md)), vLLM runs both units, and llama.cpp, one process
  without CPU tensor parallelism, only `socket` (`placement:domain_ranks_unsupported`; ADR-050).
- **Single-process engines.** `ResolvedPlacement.union()` merges the ranks into one: all CPUs, all CPU nodes, all memory
  nodes, policy `interleave` when there is more than one memory node (the `hbm-2s` row above).
- **Threads.** The adapters take `--threads` from the resolved CPUs (`thread_policy` of the engine config: `all-cores` or
  `all-cores-but-one`), never from a literal.
- **The allowed cpuset.** If `proc/self/status` is readable, the resolved CPUs and memory nodes must lie inside the
  process's `Cpus_allowed_list` and `Mems_allowed_list`, otherwise `cpus_not_allowed` or `mems_not_allowed` ends the
  resolution before any run directory exists. On CRESCO8 a Slurm task got one CPU unless `--cpus-per-task` was given and
  `--exclusive` did not change that (observed 2026-09 by the previous harness; not verified again). So the Slurm scripts
  ask for the CPUs explicitly and `slurm/cpuset_guard.py` refuses a job at its start when `Cpus_allowed_list` does not cover
  every physical core of the placement's sockets (ADR-040). The guard is the early, logged refusal; the resolver is the
  second line.
- **Named errors** (`PlacementError.reason`): `unknown_tier`, `invalid_sockets`, `no_such_socket`, `not_enough_sockets`,
  `partial_multi_socket` (only 1 socket or all sockets), `no_sockets`, `no_cpu_nodes`, `no_hbm_nodes`,
  `hbm_pairing_unknown`, `invalid_reserve`, `reserve_exhausts_cores`, `invalid_ranks`, `cpus_not_allowed`,
  `mems_not_allowed`, `multi_rank_numactl`, `engine_memory_policy` (`numactl_args` of a `hybrid` placement). In a campaign a placement that cannot be resolved on the machine skips the cell
  with `skip_reason: placement:<reason>` (ADR-039).
- `hybrid` (HBM + DDR of the same sockets at once), planned by the engine, exists only in TinyLlama.c (brief §2.4). It resolves like `hbm` (a node without HBM refuses it with `no_hbm_nodes`), lists both tiers' nodes in
  `mem_nodes`, and has policy `engine`. llama.cpp and vLLM refuse it in the planner (`placement:hybrid_unsupported`).
  With `hybrid_policy: interleave` (the `mixed-*` and `snc4-mixed-*` keys, ADR-050) the kernel spreads the pages 1:1 over
  both tiers instead, whatever they hold: llama.cpp and `vllm-hbm` run it, stock vLLM (`placement:hybrid_needs_patch`)
  and TinyLlama.c (`placement:hybrid_is_engine_planned`) do not. When one tier is full the pages go to the other.
  The capacity budget is HBM + DDR per socket; the time estimate uses the DDR rates (no measured hybrid rate). See
  [engines/tinyllama.md](engines/tinyllama.md#9-hybrid-placement).

**`--physcpubind`, not `--cpunodebind`.** ADR-011 and brief §6.1 write the llama.cpp binding as `--cpunodebind=<cores'
node(s)>`. The amendment of ADR-011 (WP-1.3) renders the explicit CPU list instead: it is the only form that honours
reserved cores and first-sibling-only selection on an SMT node, and it is the same CPU set that vLLM's thread bind
string and llama.cpp's strict cpumask receive. On a node without SMT and with no reserved cores both forms select the
same CPUs.

## 6. How each engine applies a placement

One process per cell. Where the memory policy comes from differs by engine, and what the engine does when asked is itself a
result (brief §2.4): the evidence is the placement monitor's `placement.json` (`numa_maps` and `numastat -p` after load and
after the run, ADR-034), not the command line.

| Engine | CPUs | Memory | Notes |
| --- | --- | --- | --- |
| llama.cpp | `numactl --physcpubind=<list>` and a strict thread pool over the same CPUs | `--membind` (one node) or `--interleave` (several), `-lm none`, no `--numa` | on two sockets one process spans both: no CPU tensor parallelism, about half of all reads cross UPI (brief §3.3). [engines/llamacpp.md](engines/llamacpp.md) |
| vLLM | `VLLM_CPU_OMP_THREADS_BIND` from `vllm_threads_bind`, one rank per socket, or per memory domain on `snc4-*-dom`; never `auto`, never `OMP_PROC_BIND` or `OMP_PLACES` | stock: the engine binds each worker to the node of its first core, which is DDR in Flat mode and overrides `numactl`. Patched `vllm-hbm`: `BENCH_VLLM_MEMORY_NODES` from `memory_nodes_per_rank` | no `numactl` wrapper. [engines/vllm.md](engines/vllm.md) |
| TinyLlama.c | `numactl --physcpubind=<list>` only | the engine binds and verifies its own pages (`LLAMA_PLACEMENT`, `LLAMA_SOCKETS`, `LLAMA_PLACEMENT_STRICT`) | SNC4 ranks per socket or per memory domain with `tinyllama-snc4` and the `snc4-*` placements (ADR-046). [engines/tinyllama.md](engines/tinyllama.md) |

vLLM reads `Mems_allowed_list` (the cpuset, not the memory policy) to find the visible memory nodes
(`docs/refactor/phase0/engine-facts.md`). Whether a comma-separated CPU list per rank (needed on SMT or interleaved CPU
numbering) is accepted by the pinned vLLM parser is **not verified** (V-VLLM-5); the prior art used plain ranges.

## 7. Power: what RAPL can and cannot see

- Per-socket **package** and **DRAM** energy are read from the Linux powercap tree (`intel-rapl:<N>` named `package-<id>`
  and its `dram` sub-zone; `psys`, `core`, `uncore` and the `intel-rapl-mmio:*` duplicates are ignored; ADR-033). The
  socket id is the kernel's physical package id, the one `topology.py` uses.
- **HBM power is not visible in the RAPL DRAM domain** (brief §3.3). HBM energy is not separable and is reported as such,
  never estimated (brief §4.5); `summary.power.notes` says so.
- A counter that wraps is unwrapped with `max_energy_range_uj`; without that file the interval is `null` with a warning. Two
  wraps within one interval cannot be detected. A window that is not fully covered by samples, or that touches a `null`
  interval, is `null` with a reason; a partial sum is never returned.
- Without readable powercap files (macOS, an unprivileged job) every power field is `null` with a warning. The job-start
  diagnostics of the Slurm scripts log how many `energy_uj` files are readable. perf's RAPL events are not used for energy
  (ADR-033, manager decision).
- The campaign's idle baseline (at least 10 s per source, no engine running) is taken per node and subtracted only where a
  metric says so (ADR-039).
- Cluster check: V-RAPL-1, R-02.

## 8. Bandwidth rooflines (hw-bench measurements, applied through `configs/calibration/`)

These are the reference ceilings for "achieved bandwidth as a fraction of roofline" (brief §4.5). They come from hw-bench,
**not from this repository**, and were measured with that repository's kernels. The two **counted** values (HBM 552.99 and
DDR 261.38 GB/s, campaign `flat-usweep-20261020T210357Z`) are the ones applied: `configs/calibration/xeon-max-9480.yaml`
holds them with their source and `bench.calibration` writes them to `run.yaml` `calibration.roofline_gbps` on Flat nodes
(ADR-043). They are not validated by this repository's own kernels.

| Ceiling | Value | Source |
| --- | --- | --- |
| Local HBM read, per socket | about 552 GB/s | brief §2.4; `hw-bench/docs/STREAMGAP.md:111` (read kernel 538 to 552 GB/s, Triad 553 to 559 GB/s) |
| HBM read, 28 → 56 cores | 387 → 542 GB/s | `hw-bench/docs/SCIENTIFIC_CLAIMS.md:8` |
| Local DDR read, per socket | about 262 to 268 GB/s | brief §2.4; `hw-bench/docs/SCIENTIFIC_CLAIMS.md:8` (268 → 262 GB/s from 28 → 56 cores) |
| Remote HBM read | about 50 GB/s | brief §2.4; `hw-bench/docs/SCIENTIFIC_CLAIMS.md:13` (46.5 GB/s vs 539 GB/s local, 56 threads) |

Caveats from the same source: the remote-HBM figure rested on one campaign with a CV of 11 to 15% when first reviewed
(`hw-bench/docs/archive/REVIEW_2026-10-12.md:63`); the HBM ceiling is a 56-core sustainable rate at reduced clocks, about
62% of the firmware-advertised 869 GB/s, not the device's capability (same file, line 62). The estimator uses 552 GB/s
(HBM) and 262 GB/s (DDR) per socket (`configs/nodes/xeon-max-9480-2s.yaml`). The roofline fraction in a result's metrics
comes from `calibration.roofline_gbps` of the run, `null` when it does not apply to the node (ADR-037, ADR-043). The estimator
profile keeps its own copy of the two numbers for planning; the two are separate on purpose, and a changed ceiling must be
changed in both.

## 9. Checking it on the cluster

Run on a compute node inside a Slurm allocation that requests all cores (`--cpus-per-task` set), never on the login node.
Partition and node names live in the git-ignored env file (`docs/setup.md` section 3).

```bash
bench check --topology > topology.json
numactl --hardware
cat /sys/devices/system/node/node*/distance
lscpu -e=CPU,NODE,SOCKET,CORE
grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
```

Pass criteria (V-TOPO-1, V-TOPO-2, V-PLACE-1; runbook R-03): the CPU nodes, memory-only nodes, sockets and `MemTotal` in
`topology.json` match `numactl --hardware`; each memory-only node's `pairing.socket` is the socket whose cores are nearest
to it in the `numactl --hardware` distance table, with no tie warnings; `snc_per_socket` is 1 on Quadrant and 4 on SNC4;
`allowed_cpus` covers every core. Then resolve all four treatments on that node and compare `numactl_args` with the node
ids from `numactl --hardware`.

## 10. Run locally

```bash
bench check --topology                                              # this machine: one synthetic node on a laptop
python -m bench.topology --root tests/fixtures/topology/quadrant-flat    # a fixture tree
bench campaign pilot --dry-run --topology quadrant-flat --only <cell id>   # plan and print the commands on a fixture
```

Nothing is written by these (`--dry-run`). Ids in the output are the fixture's.
