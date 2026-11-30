# llama.cpp

First version (WP-3.6). It describes how the benchmark runs llama.cpp: settings, placement, AMX, KV dtype, quirks and
what is verified. **Nothing here is cluster-validated** (CRESCO8 is down; `docs/refactor/VALIDATION.md`, V-LC-1 to
V-LC-4). Local tests prove that the command is built as described, never how fast anything runs.

Sources: **brief** = `docs/refactor/BRIEF.md`; **ADR-n**, **C-n** = `docs/refactor/DECISIONS.md` (decisions,
corrections); **facts §n** = `docs/refactor/phase0/engine-facts.md`; **investigation** =
`docs/history/investigations/llamacpp-placement-instability.md`; **driver** = `drivers/README.md` (contract) and
`drivers/llamacpp_driver.cpp` (WP-3.2, not written yet).

## 1. What runs

| Item | Value | Source |
| --- | --- | --- |
| Engine | llama.cpp `b12864` = `2924a0e26b10f75e3f970443d5fca204cea4cae1`, stock, unpatched | ADR-002, `configs/engines/llamacpp.yaml` |
| Why that pin | `llama-bench -ctk/-ctv f32` is rejected before `b12854` (cross-check only; the driver does not use `llama-bench`) | facts §2 |
| Program | `llamacpp_driver`, one program for FP32 and Q8 cells, found through `bench.artifacts.load_build("llamacpp")` | ADR-005, ADR-026 |
| Model | the GGUF of `bench.artifacts.load_model_artifact(model, checkpoint, "llamacpp")`, file name `gguf` | ADR-026 |
| Adapter | `src/bench/engines/llamacpp.py` (`bench.engines.llamacpp.ENGINE`) | WP-3.6 |
| Processes | one process per cell; on two sockets the process spans both (no CPU tensor parallelism in llama.cpp) | ADR-021, facts §6 |

Build (by `scripts/build-llamacpp.sh`, WP-3.2, recorded by `bench build llamacpp`): `GGML_NATIVE=ON` on a compute node,
`GGML_BACKEND_DL=OFF`, `GGML_CPU_ALL_VARIANTS=OFF`, `GGML_OPENMP=OFF`, gcc 14 or newer (gcc-toolset-13 `-O3` builds
crashed in the AMX kernel in the prior art). Sources: facts §1c, ADR-002 consequences. The compiler, flags and ISA are
whatever `build-facts.json` says; `bench build` records them and never infers them.

## 2. The command

```
numactl --physcpubind=<cpu list> --membind=<node> | --interleave=<nodes> \
    <build>/llamacpp_driver  <common driver arguments>  <engine options>
```

Common arguments are built once for every engine (`Engine.driver_arguments`, `drivers/README.md` §1). Engine options
follow them, always in this order:

| Option | Value | From |
| --- | --- | --- |
| `--flash-attn` | `on`, `off` or `auto` | `settings.flash_attention` (default `on`, ADR-011) |
| `--cache-type-k`, `--cache-type-v` | `f32` or `f16`, the same for K and V | `settings.kv_dtype[checkpoint]` (ADR-009) |
| `--load-mode` | `none` | `settings.load_mode` (ADR-011, C3) |
| `--repack` | `1` or `0` | `settings.repack` (the AMX extra buffer type is on by default, facts §1d) |
| `--prefill-ubatch` | integer | `settings.prefill_ubatch`, only when set |

`--prefill-batch` (the common argument) is passed only when `settings.prefill_batch` is set; `null` means the engine
default (`n_batch` 2048 and `n_ubatch` 512 in libllama, facts §4), and the driver records what it used in
`engine/driver.json` `resolved`.

**The option names are fixed here and are a request to WP-3.2.** They follow llama.cpp's own short options (`-fa`,
`-ctk`, `-ctv`, `-lm`, `--repack`, `-ub`, facts §3), spelled long. The driver must accept exactly these and echo the
values it used (`flash_attention`, `kv_type_k`/`kv_type_v` or the `kv_dtype` field of `drivers/README.md` §4,
`load_mode`, `repack`, `prefill_ubatch`, `prefill_batch`, `threads`). If the driver needs other names, change the
adapter and its golden files together.

Environment: the engine config's `env` (empty). There is no `OMP_*`, `GGML_*` or `LLAMA_*` variable: the build has
`GGML_OPENMP=OFF` (C21), and llama.cpp reads no placement variable.

Every dry run is printed by `bench run --dry-run`. The golden dumps for every placement × topology fixture × checkpoint
are in `tests/fixtures/engines/llamacpp/`; regenerate them after an intended change with
`BENCH_UPDATE_GOLDEN=1 .venv/bin/python -m pytest tests/test_native_engines.py -q` and review the diff.

## 3. Placement (ADR-011 and its amendment)

- **No `--numa`.** `--numa distribute` spreads threads over every node including the CPU-less HBM nodes, whose threads
  stay unpinned, and cost 148 s of wall time per launch against 12 s in the investigation (C9; investigation §6).
- **`numactl` from the resolved placement** (`bench.placement.numactl_args` applied to the union of the ranks):
  `--physcpubind=<explicit list>`, then `--membind=<node>` when the memory set is one node and
  `--interleave=<nodes>` when it is several (two sockets, SNC4). Node ids and CPU lists come from the topology
  discovered at run time; the code holds no literal (`test_no_node_or_core_literals_in_source`).
- **`--physcpubind`, not `--cpunodebind`** (ADR-011 amendment): the explicit list is the one-thread-per-physical-core set
  (SMT siblings excluded, reserved cores left free), the same set vLLM and the driver's strict cpumask receive.
- **Threads = cores used** (`--threads` = the number of CPUs in the list, or one fewer with `thread_policy:
  all-cores-but-one`). The driver sets a strict threadpool cpumask over those CPUs (ADR-005).
- **`-lm none`** (anonymous memory read once). The investigation found two independent causes of a 20x run-to-run spread
  on CRESCO8: first-touch NUMA placement of the AMX repack buffer (the whole model on one socket, a different socket every
  launch) and mmap of the GGUF from Lustre (page faults against a network filesystem during compute). `numactl` addresses
  the first, `-lm none` the second; `interleave + -lm none + OMP pinning` brought the between-launch CV to 1.9-3.6% on
  prefill and decode (investigation §6, §8). Repacked Q8_0 weights are heap copies whatever the load mode, so their placement follows the
  `numactl` policy (facts §1d).
- **What is and is not measured.** The investigation measured `--interleave` over all HBM nodes at 112 threads in Cache
  mode. The 1-socket `--physcpubind` + `--membind` form used here is what the TinyLlama.c prior art used (C21) but has
  never been measured in this harness: it is V-LC-2. `--membind` is strict (numactl's documented behaviour: the allocation fails instead of
  spilling to another node), which is intended (a placement that does not fit is a result, ADR-017).
- `hbm-*` placements need a Flat-mode node; on a Cache node they are refused before any run directory exists (ADR-022,
  `no_hbm_nodes`).

`numactl` must be on the `PATH`: `prepare_cell` refuses to start without it.

## 4. AMX (ADR-012, C1, C2)

- AMX covers Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS through the repacked extra buffer type, for `MUL_MAT` with at
  least 2 rows. F32 and BF16 are rejected; F16 is accepted but runs AVX-512 only (facts §1a). So **FP32 cells run
  AVX-512, Q8_0 cells use AMX in prefill only**: decode is 1 row and runs a VNNI kernel.
- `amx_expected` per phase is therefore `{prefill: true for q8, decode: false}`; the adapter's `amx_expected(cell)`
  returns `prefill: false` when `settings.repack` is false, because without the extra buffer there is no AMX path.
  `bench.store` currently takes `amx_expected` from `Cell.amx_expected` and does not call the adapter; the check run
  (`EXE.AMX_BUSY`, V-AMX-1) is not wired yet.
- Whether the tied `token_embd` of the 1B model, used as the LM head, runs its output matmul through the AMX buffer is
  **not verified** (facts §5).

## 5. KV dtype (ADR-009)

FP32 cells: `f32` K and V, matching the other engines (the 70B prior art did the same). Q8 cells: the native `f16`.
A quantized V cache would need flash attention (facts §2); `f32` and `f16` do not. Optional matched `f32` runs of Q8 cells
for the `depth` suite are not wired: they need a second `kv_dtype` policy in the config.

## 6. Flash attention, batch sizes

Flash attention defaults to `on` and is recorded. On a CPU-only build `auto` should resolve to on, but that is an
inference from the probe logic, not an observation (facts §2): the driver echoes the resolved value. Prefill batch
sizes (`prefill_batch`, `prefill_ubatch`) are `null` (engine defaults, recorded). Setting a common prefill batch across
engines is a campaign decision (the 70B prior art limited it to 256, `xengine-70b.md:16`); it is not made here.

## 7. Quirks and fairness notes

- The API of the pin differs from the prior driver (`llama_batch_ext_*`, `llama_process`, `load_mode`, enum flash
  attention; C4, facts §4). `llama-bench` is a cross-check only: it times with `high_resolution_clock` and is not the
  measurement path.
- Prewarm (ADR-013) is the driver's: `--prewarm-seconds` forwards the first `min(prompt, 1024)` tokens repeatedly with no
  logits. The adapter sets no engine-side prewarm.
- Tokens are fed by id from the manifest; no tokenizer is involved at run time; decoding is greedy with the shared argmax
  (first maximum), EOS ignored.
- Same-node comparison, same ids, same cap `ceil128(input+output)` as every engine (ADR-015). Format differences are
  recorded, not hidden: Q8_0 gs32 with FP16 scales and Q8_0 `lm_head` and embedding (facts §5).

## 8. Verified and not verified

| Statement | State |
| --- | --- |
| The command line for every placement × fixture × checkpoint is what the golden files show; hbm on a Cache node is refused | local test (`tests/test_native_engines.py`) |
| `numactl` + `--physcpubind` + membind/interleave remove the placement instability at 1 and 2 sockets | not verified (V-LC-2) |
| `llamacpp_driver` accepts the engine options above and writes the `resolved` echo | not verified (WP-3.2, V-LC-3) |
| AMX tiles are used in Q8 prefill and not in decode or FP32 | not verified (V-AMX-1) |
| `-lm none` plus `numactl` is stable on Flat-mode nodes | not verified (the investigation ran in Cache mode) |
| The pinned build works with gcc 14 and AMX | not verified (V-LC-1) |
