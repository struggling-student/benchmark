# llama.cpp

How the benchmark runs llama.cpp: settings, placement, AMX, KV dtype, quirks, fairness notes and what is verified. The
build and the model files are in [setup.md](../setup.md); the driver contract (version 1.1, including `bye` after `done n`)
is `drivers/README.md`. **Nothing here is cluster-validated** (see `docs/refactor/VALIDATION.md`, V-LC-1 to
V-LC-4). Local tests prove that the command is built as described, never how fast anything runs.

Sources: **brief** = `docs/refactor/BRIEF.md`; **ADR-n**, **C-n** = `docs/refactor/DECISIONS.md` (decisions,
corrections); **facts §n** = `docs/refactor/phase0/engine-facts.md`; **investigation** =
`docs/history/investigations/llamacpp-placement-instability.md`; **driver** = `drivers/README.md` (contract) and
`drivers/llamacpp_driver.cpp` (WP-3.2, §9); **build** = `scripts/build-llamacpp.sh` (WP-3.2, §10); citations
`llama.cpp@2924a0e:<path>:<line>` are to the pinned tree.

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
whatever `build-facts.json` says; `bench build` records them and never infers them. Details in §10.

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

The option names follow llama.cpp's own short options (`-fa`, `-ctk`, `-ctv`, `-lm`, `--repack`, `-ub`, facts §3), spelled
long. The driver accepts exactly these and echoes the values it used in `engine/driver.json` `resolved`
(`drivers/README.md` §8). If the names change, change the adapter and its golden files together.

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
- **SNC4.** llama.cpp is one process without CPU tensor parallelism, so it runs the `snc4-*-sock` placements
  (interleave over all domains of its sockets) and refuses `snc4-*-dom` (`placement:domain_ranks_unsupported`). Most of
  its reads therefore leave the core's own domain. Nothing is patched: this is what the stock engine can do (ADR-050).
  Measured on 8B Q8, one socket: decode is 26 % slower than on Quadrant ([results](../explore/FLAT_BASELINES.md)).
- **HBM and DDR together** (`mixed-*`, ADR-050): `numactl --interleave` over the nodes of both tiers, stock.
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
  `bench.store` writes the adapter's value into `run.yaml` `amx_expected`, and `bench.checks` requires `EXE.AMX_BUSY > 0`
  in the prefill window only where it is true (ADR-038). Not cluster-validated (V-AMX-1).
- Whether the tied `token_embd` of the 1B model, used as the LM head, runs its output matmul through the AMX buffer is
  **not verified** (facts §5).

## 5. KV dtype (ADR-009)

FP32 cells: `f32` K and V, matching the other engines (the 70B prior art did the same). Q8 cells: the native `f16`.
A quantized V cache would need flash attention (facts §2); `f32` and `f16` do not. Optional matched `f32` runs of Q8 cells
for the `depth` suite are not wired: they need a second `kv_dtype` policy in the config.

## 6. Flash attention, batch sizes

Flash attention defaults to `on` and is recorded. On a CPU-only build `auto` should resolve to on, but that is an
inference from the probe logic, not a cluster observation (facts §2): the driver echoes the resolved value. On the local
macOS CPU-only build `auto` resolved to on (test `test_engine_options_are_echoed_in_driver_json[libllama-defaults]`;
function only). Prefill batch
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
| `llamacpp_driver` accepts the engine options above and writes the `resolved` echo | local test (`tests/drivers/test_llamacpp_driver.py`, V-LC-4); not cluster-validated |
| `llamacpp_driver` output passes `validate_trace` with exact counts; greedy tokens equal across requests and equal to `llama-simple` on the same ids (F32 and Q8_0) | local test on a synthetic 2-layer GGUF (V-LC-3); not cluster-validated, never on a real model |
| The strict threadpool cpumask equals the process's allowed CPUs (`numactl --physcpubind`) | not verified: `sched_getaffinity` is Linux only; on macOS the driver records no cpumask |
| AMX tiles are used in Q8 prefill and not in decode or FP32 | not verified (V-AMX-1) |
| `-lm none` plus `numactl` is stable on Flat-mode nodes | not verified (the investigation ran in Cache mode) |
| The pinned build works with gcc 14 and AMX | not verified (V-LC-1); the script, its facts and its refusals are local tests (macOS, Apple clang, no AMX) |

## 9. The driver (WP-3.2)

`drivers/llamacpp_driver.cpp` is the engine part of the contract (`drivers/README.md`); prompt hashing, request loop,
greedy argmax, clocks, control pipe, prewarm and output files are the shared core (`drivers/common`). One program serves
FP32 and Q8 cells. Engine options: `drivers/README.md` §8. Decisions: ADR-036 (accepted).

| Step | What the driver does | Source |
| --- | --- | --- |
| Load | `llama_backend_init` (no `llama_numa_init`), `llama_model_load_from_file` with `n_gpu_layers = 0`, `load_mode`, `use_extra_bufts`; `llama_init_from_model` with `n_ctx = --context-cap`, `n_seq_max = 1`, `n_threads = n_threads_batch = --threads`, flash attention and KV types from the options; `n_batch` only when `--prefill-batch` is given | `llama.cpp/include/llama.h:540, 564` |
| Threads | `ggml_threadpool_params_default(threads)`; on Linux `cpumask` = the process's allowed CPUs (`sched_getaffinity`), `strict_cpu = true` (ggml then pins thread *i* to the *i*-th CPU of the mask, `llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c:2875-2895`); one pool attached for both single-token and batch work with `llama_attach_threadpool(ctx, pool, NULL)`. More threads than allowed CPUs exits 2 | `llama.cpp/include/llama.h:519`, `llama.cpp/src/llama-context.cpp:1381` |
| Context | llama.cpp rounds `n_ctx` up to a multiple of 256 (`llama.cpp/src/llama-context.cpp:425`). The driver reports `context = --context-cap` to the core when the allocated `n_ctx` is the cap or exactly the cap rounded up to 256, and records `n_ctx_allocated` and `n_ctx_padded`; no position beyond the cap is used. Any other value exits 4 | ADR-036 |
| Batches | Prompt batches are built once at load with `llama_batch_ext_*` (chunks of `n_batch`, logits on the last row of the last chunk); the decode batch is reused. `n_batch` is `min(n_ctx before padding, requested)`, `n_ubatch` is `min(n_batch, requested)` | `llama.cpp/src/llama-context.cpp:349-351` |
| Forward | `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)`, `llama_synchronize`, `llama_get_logits_ith(ctx, -1)`. `llama_decode` is deprecated at the pin (C4) | `llama.cpp/include/llama.h:969-1017, 1031-1113, 1157` |
| KV reset | `llama_memory_clear(memory, false)` before each request; also before each prewarm pass, outside every timed window | `llama.cpp/include/llama.h:782` |
| Log | `llama_log_set` sends llama.cpp's log to a buffer allocated before load (8 MiB; overflow counted in `engine.log_bytes_dropped`) and, during load only, also to stderr (INFO and above). Written to `engine/llama.log` after the last request | `llama.cpp/src/llama-impl.cpp:54` |

`engine/driver.json` `engine`: `name`, `commit` (the commit the build script passed, `null` when unknown), `compiler`, `system_info`
(`llama_print_system_info`), `devices`, `model` (`desc`, `size_bytes`, `n_params`, `n_ctx_train`, `n_layer`, `n_vocab`),
`files`. `resolved` adds to the core's fields: `requested` (each ADR-030 option with `value` and `source`),
`flash_attention`, `kv_type_k`, `kv_type_v`, `kv_cache_log`, `load_mode`, `load_mode_effective`, `repack`,
`use_extra_bufts`, `prefill_ubatch`, `prefill_ubatch_requested`, `n_ctx_allocated`, `n_ctx_padded`, `n_seq_max`,
`n_threads`, `n_threads_batch`, `n_gpu_layers`, `numa`, `threadpool` (`threads`, `strict_cpu`, `poll`, `prio`,
`cpumask_source`, `allowed_cpus`, `cpumask`), `model_buffers_mib`, `kv_buffers_mib`, `compute_buffers_mib`,
`output_buffers_mib` (parsed from llama.cpp's buffer lines; `[]` when absent), `batch_api`, `prompt_batches_prebuilt`,
`kv_reset`, `perf_timings`. The resolved flash attention and load mode are read from llama.cpp's log lines
(`llama.cpp/src/llama-context.cpp:707-726`, `llama.cpp/src/llama-model.cpp:1869-1874`); if a line is missing the field is `null` and a note
says so. Other engine files: `engine/llama.log`, `engine/llama_buffers.txt`, `engine/system_info.txt`.

Exit codes beyond the core's: 4 when the model or context cannot be created, for example a quantized V cache with flash
attention off (`llama.cpp/src/llama-context.cpp:4535-4544`); 2 for the option errors of `drivers/README.md` §8.

**Allocation inside the timed window.** The driver's own code does no I/O and no allocation between `t_submit` and
`t_done`. libllama allocates inside `llama_process` (its batch allocator, `llama.cpp/src/llama-batch.cpp:28`) and in
`llama_batch_ext_add_token` (one set per entry, `llama.cpp/src/llama-batch.h:127`); that is engine cost and is measured.

**Cross-checks.** The build also produces `llama-bench` (ADR-005: `-o jsonl`, never the measurement path) and
`llama-simple` (greedy generation; the tests compare its tokens with the driver's). A real-model agreement check needs a
byte-level prompt and is part of R-07.

## 10. Build (`scripts/build-llamacpp.sh`, WP-3.2)

```
scripts/build-llamacpp.sh --source DIR --out DIR [--commit HEX] [--build-dir DIR]
                          [--mode auto|cluster|local] [--require-amx] [--skip-compiler-check]
```

- **Source.** A tree at the pin, read only: `bench build llamacpp` exports it with `git archive`; the tests use
  `$BENCH_LLAMACPP_SOURCE`, `$BENCH_CACHE/src/llamacpp-2924a0e26b10` or `git archive` from `$BENCH_LLAMACPP_REPO`.
  `drivers/CMakeLists.txt` adds the tree with `add_subdirectory` into the build directory; nothing is written into the
  tree (the tests compare a snapshot before and after).
- **Options, both modes.** Static libraries (`BUILD_SHARED_LIBS=OFF`), `GGML_NATIVE=ON`, `GGML_OPENMP=OFF`,
  `GGML_BACKEND_DL=OFF`, `GGML_CPU_ALL_VARIANTS=OFF`, `GGML_CCACHE=OFF`, Release with `-O3 -DNDEBUG`. Every other option
  keeps llama.cpp's default and is recorded (`options.cmake_resolved`).
- **`--mode cluster`** (default on Linux): the C and C++ compilers must both be GCC 14 or newer, otherwise exit 1. This is
  a benchmark policy, not a llama.cpp requirement: ADR-002 (gcc-toolset-13 `-O3` crashed in the AMX kernel in the prior
  art), PLAN WP-3.2, V-LC-1. `--skip-compiler-check` builds anyway and records the warning `compiler_policy_skipped`.
- **`--mode local`** (default on macOS): CPU only, `GGML_METAL=OFF`, `GGML_BLAS=OFF`, `GGML_ACCELERATE=OFF`. Function only.
- **ISA.** The script asks the compiler for the macros of the CPU backend's own compile command (`-dM -E`) and records
  them (`options.isa_macros`). The AMX kernels are compiled only with `__AMX_INT8__` and `__AVX512VNNI__`
  (`llama.cpp/ggml/src/ggml-cpu/amx/amx.cpp:19`): `options.amx_compiled`. Without them: warning `amx_not_compiled`, or exit 3 with
  `--require-amx`. With them, `options.amx_instructions_in_driver` counts AMX instructions in the binary (objdump).
  `options.build_host_cpu_amx` reads `amx_int8` from `/proc/cpuinfo` (`null` elsewhere).
- **`build-facts.json`**: `commit`, `compiler`, `compiler_version`, `flags` (the CPU backend's compile flags),
  `isa`, `openmp`, `options`, `warnings` (`{code, message, fields}`), `programs` (`llamacpp_driver`, `llama-bench`,
  `llama-simple`).
- **Exit codes**: 0 built; 1 build failed or compiler policy refused; 2 usage (not a llama.cpp tree, bad `--mode` or
  `--commit`, `--skip-compiler-check` outside cluster mode); 3 `--require-amx` not met.
