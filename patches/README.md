# patches/

Changes this benchmark makes to an engine, kept outside the engine's own repository (brief §1.2, brief §12 rule 7).
Today there is one: the vLLM CPU-worker patch of the labelled variant `vllm-hbm` (`variant: hbm-patched`, ADR-007,
ADR-035). A patched result is never presented as stock.

**Status: applied and tested locally only (WP-3.4).** Local tests prove that the patch applies and that its logic
does what it says against a fake of the vLLM modules it imports. Nothing about the real image or real NUMA behaviour
is verified (`docs/refactor/VALIDATION.md` V-VLLM-2, V-VLLM-8, V-VLLM-9).

## Files

| Path | What it is |
| --- | --- |
| `vllm-cpu-worker-hbm.patch` | Unified diff against `vllm/v1/worker/cpu_worker.py` of vLLM `v0.34.0`. **The source of truth** for the patched worker. Paths are `a/vllm/...` / `b/vllm/...`, so it also applies with `git apply` or `patch -p1` at the root of a vLLM tree or of `site-packages`. The `#` lines at its top are a comment that `git apply` and `patch` skip. |
| `vendor/v0.34.0/vllm/v1/worker/cpu_worker.py` | The stock file, byte for byte, from upstream. The patch is applied to this copy, never to an installed vLLM. |
| `vendor/v0.34.0/LICENSE` | vLLM's licence (Apache License 2.0), copied from the same commit. Upstream has no `NOTICE` file at that commit. The vendored file keeps its own `SPDX-License-Identifier: Apache-2.0` header, and so does the patched file. |

Code that uses them: `src/bench/engines/vllm_patch.py` (apply, hash, mount, variant check). Tests:
`tests/test_vllm_patch.py`, fixtures in `tests/fixtures/vllm/`.

## Upstream and hashes

| Item | Value |
| --- | --- |
| Repository | `https://github.com/vllm-project/vllm` (public source; nothing built, installed or run) |
| Tag / commit | `v0.34.0` → `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` (`git ls-remote`: `refs/tags/v0.34.0^{}`); the engine pin of ADR-002 |
| Upstream file | `vllm/v1/worker/cpu_worker.py`, git blob `f1985c44eab940d0b093eb5b5dc4965b105d3b2e` in that commit's tree |
| Vendored file sha256 | `be7dbdefd462412a9017871c4b47dee4de825f3618ba6547eae024e218744213` (`VENDORED_SHA256`) |
| `LICENSE` sha256 | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` (git blob `261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64`) |
| Patch file sha256 | `c932ae32adb670ea97bab6d14db773d288aaf707147279ca503b097da4e3b1b9` (recorded per run as `engine.patches[].sha256`) |
| Patched file sha256 | `af8951026c7d97f912f486e977ef353b4546ec208fc7afb04f99675c4a8d17cc` (`PATCHED_SHA256`; recorded per run as `engine.patches[].applied_file_sha256`) |

How the vendored copy was obtained (2026-11-30, in a scratch directory outside the repository):

```
git init vllm-src && cd vllm-src
git remote add origin https://github.com/vllm-project/vllm
git fetch --filter=blob:none --depth=1 origin 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
git rev-parse FETCH_HEAD                                # 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
git ls-tree FETCH_HEAD vllm/v1/worker/cpu_worker.py     # blob f1985c44eab9...
git show FETCH_HEAD:vllm/v1/worker/cpu_worker.py > cpu_worker.py
git show FETCH_HEAD:LICENSE > LICENSE
git hash-object cpu_worker.py                           # f1985c44eab9... = the blob in the tree
```

`tests/test_vllm_patch.py` re-checks the vendored file's sha256 and its git blob id.

## What the patch changes

Stock `CPUWorker.__init__` (`cpu_worker.py:44-74` at the pin) takes the NUMA node of the first CPU in the worker's
affinity mask and calls `torch.ops._C.init_cpu_memory_env([node])`, which migrates the process's pages there and sets a
strict membind (`csrc/cpu/utils.cpp:18-87`; with several nodes it sets an interleave mask). On a Xeon Max in Flat mode
that node is DDR. `determine_available_memory` (`cpu_worker.py:185-257`) checks the KV size against the free memory of
the same first-core node (line 192).

The patch (4 places in one file):

1. Imports `MemoryNodeInfo`, `get_cgroup_memory_limit`, `get_cgroup_memory_usage` from `vllm.utils.cpu_resource_utils`
   (all three exist at the pin, `vllm/utils/cpu_resource_utils.py:53,70,97`).
2. Adds three module functions: `_bench_parse_memory_nodes`, `_bench_select_memory_nodes`, `_bench_memory_node_info`.
3. In `__init__`: when `BENCH_VLLM_MEMORY_NODES` is set, the local rank's node list replaces `[memory_node]` in
   `init_cpu_memory_env` (several nodes → interleave, which is what SNC4 needs) and in the auto-KV sizing
   (`requested_cpu_memory`). It logs one line, `Benchmark patch: BENCH_VLLM_MEMORY_NODES=..., local rank N binds memory
   to node(s) [...]`, at INFO.
4. In `determine_available_memory`: the same node set replaces the first core's node; the node named in its messages
   is that set (`on node 12,13,14,15`).

`BENCH_VLLM_MEMORY_NODES` = one comma list of NUMA node ids per rank, ranks separated by `|` (the layout of
`VLLM_CPU_OMP_THREADS_BIND`), e.g. `2|3` on a Quadrant-Flat fixture or `8,9,10,11|12,13,14,15` on the SNC4-Flat fixture.
The adapter computes it from topology discovery (`bench.placement.memory_nodes_per_rank`); no node id is written by
hand. Rules (both in the patched worker and in `bench.engines.vllm_patch.memory_nodes_for_rank`, one test table
`tests/fixtures/vllm/memory_nodes_cases.json`):

- **Unset → stock**, call for call (`init_cpu_memory_env([first-core node])`, the same `get_memory_node_info` calls,
  the same messages). Tested by running the vendored and the patched file against the same fake.
- Set → it must be a non-empty `|`-separated list of non-empty comma lists of ASCII decimal ids; no spaces, signs,
  ranges or empty items; no node twice within one rank. Anything else raises `ValueError` in the worker.
- The number of rank lists must equal `parallel_config.local_world_size` (as vLLM's own check of
  `VLLM_CPU_OMP_THREADS_BIND`, `vllm/utils/ompmultiprocessing.py:164`); the list is picked by `local_rank`, the index
  vLLM uses for the thread list (`ompmultiprocessing.py:78`). `data_parallel_size` must be 1.
- Every node of the rank must be in the worker's visible memory nodes (`get_visible_memory_node`, the cpuset's
  `Mems_allowed_list`); otherwise it raises instead of letting `numa_set_membind` warn and fall back.
- Several nodes: the available memory is the sum over the nodes, then clamped **once** by the cgroup limit, the way
  `get_memory_node_info` clamps one node. One node: exactly the stock call.

What the patch does not change: `init_cpu_memory_env` itself (C++); a failing `numa_migrate_pages` or
`numa_set_membind` there only warns (`TORCH_WARN`). That is why the placement evidence and the variant check below
decide which variant ran, not the configuration.

## How it is applied

`bench.engines.vllm_patch.build_mount(config, work_dir)` (called by the adapter for `vllm-hbm`, ADR-028):

1. refuses anything but the patched `vllm` variant whose only patch is `patches/vllm-cpu-worker-hbm.patch` and whose pin
   is `62d4bc3c…`;
2. checks the vendored file's sha256 against `VENDORED_SHA256` and refuses to apply otherwise;
3. applies the diff with a strict pure-Python applier (exact context at the exact line of each hunk: no fuzz, no
   offset; no `git`/`patch` binary needed on compute nodes) and checks the result against `PATCHED_SHA256`;
4. writes `<work_dir>/vllm-hbm-patch/cpu_worker.py` (an existing file is accepted only if identical: never overwritten);
5. returns a read-only bind of that file over the image's `cpu_worker.py` and the record
   `{path, sha256, applied_file_sha256}` for `run.yaml` `engine.patches`.

The in-image destination is `IMAGE_CPU_WORKER` = `/opt/venv/lib/python3.12/site-packages/vllm/v1/worker/cpu_worker.py`.
**Not verified**: it is derived from the pin's `docker/Dockerfile.cpu` (`ARG PYTHON_VERSION=3.12` line 87,
`VIRTUAL_ENV="/opt/venv"` line 125, `uv venv` line 127, the `vllm-openai` release stage installs the wheel into that venv,
lines 472-479); whether the published image was built with those defaults is unknown. `BENCH_VLLM_IMAGE_CPU_WORKER`
overrides it without a code change (absolute path ending in `/vllm/v1/worker/cpu_worker.py`). V-VLLM-8 is the check.

The tests also apply the patch with `git apply` (when git is installed) and compare the bytes.

## Regenerating the patch

The patch is edited as a diff of the whole file, never by hand inside hunks:

```
mkdir -p /tmp/p/a/vllm/v1/worker /tmp/p/b/vllm/v1/worker
cp patches/vendor/v0.34.0/vllm/v1/worker/cpu_worker.py /tmp/p/a/vllm/v1/worker/
cp patches/vendor/v0.34.0/vllm/v1/worker/cpu_worker.py /tmp/p/b/vllm/v1/worker/
git -C /tmp/p init -q && git -C /tmp/p apply "$PWD/patches/vllm-cpu-worker-hbm.patch" --directory=b   # start from the current patch
$EDITOR /tmp/p/b/vllm/v1/worker/cpu_worker.py
(cd /tmp/p && diff -u a/vllm/v1/worker/cpu_worker.py b/vllm/v1/worker/cpu_worker.py) \
  | sed -e '1s|^--- .*|--- a/vllm/v1/worker/cpu_worker.py|' -e '2s|^+++ .*|+++ b/vllm/v1/worker/cpu_worker.py|' > /tmp/p/body
# keep the five `#` comment lines at the top of the patch file, then append /tmp/p/body
shasum -a 256 patches/vllm-cpu-worker-hbm.patch /tmp/p/b/vllm/v1/worker/cpu_worker.py
```

Then update `PATCHED_SHA256` in `src/bench/engines/vllm_patch.py` and the two hashes in the table above;
`tests/test_vllm_patch.py` fails until all three agree. A new vLLM pin means a new `vendor/<tag>/` directory, a new
`VENDORED_SHA256`, and a patch re-made against it (never applied with an offset).

## Which variant ran

`bench.engines.vllm_patch.detect_variant(requested, per_process, *, min_share)` reads per-process bytes by NUMA node
(the shape of `placement.json` `measured.<moment>.per_process[]`, WP-4.3) and returns `stock` (each rank's bytes on its
cores' own nodes), `hbm-patched` (on the rank's requested memory nodes) or `undetermined`, with reasons. The driver
(`main`) process is left out: vLLM's worker code does not run there. `min_share` has **no default**: no share has been
measured yet (V-VLLM-9). On a `ddr` placement both variants leave the same signature, so the answer is `undetermined`.
Wiring it into `placement.json` `variant_detected` belongs to WP-5.2.

## Verified locally vs. not verified

| Item | State |
| --- | --- |
| Vendored file = upstream at the pin (sha256 + git blob id); licence kept | verified (test) |
| The patch applies to the vendored file; same bytes with `git apply`; result hash stable | verified (test) |
| Tampered vendored file or changed patch is refused | verified (test) |
| Node-list parsing and selection, identical in bench and in the patched worker; Quadrant-Flat and SNC4-Flat fixtures | verified (test) |
| Unset variable = stock calls and messages; set variable = the rank's node set in `init_cpu_memory_env` and in `determine_available_memory`; bad values raise before any binding | verified against a **fake** of the vLLM modules (test); never run inside vLLM |
| The patched file imports and runs in the real image (Python version, the three added imports) | **not verified** (V-VLLM-8) |
| The in-image path `IMAGE_CPU_WORKER`; that the bind mount is what vLLM imports | **not verified** (V-VLLM-8) |
| Pages land on the requested HBM node(s); SNC4 interleave; stock lands on DDR | **not verified** (V-VLLM-2, V-VLLM-9) |
| A `min_share` for `detect_variant` | **not chosen**; needs R-09 data (V-VLLM-9) |
