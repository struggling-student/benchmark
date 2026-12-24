# Decision log (ADRs)

Each ADR: context, options, decision, consequences, date. State is one of:

- **accepted**: decided by the manager under brief §11.6 ("decide, record an ADR, move on"); Lucian may still
  overturn it.
- **accepted by Lucian 2026-11-30 (defaults)**: expensive to undo or genuinely his (structure, schema contracts, which variants count
  as "the" result). Work that depends on it waits for his answer at the Phase 0 checkpoint.

All ADRs that needed Lucian were accepted with their proposed defaults on 2026-11-30 ("go with defaults").

Phase 0 evidence lives in `docs/refactor/phase0/` (four discovery notes; "engines note" = `engine-facts.md`,
"workloads note" = `workloads-capacity-cost.md`). Citations use `repo@commit:path:line`. Short names: **TL** = TinyLlama.c, **X8** =
`TL@6647545:docs/results/xengine-8b.md`, **X70** = `TL@6647545:docs/results/xengine-70b.md`, **LC** = llama.cpp at
the proposed pin `b12864` (`2924a0e2`; code read at `b12867` = `0f72a869`, three commits later, none touching the
cited files), **VL** = `vllm@v0.34.0` (`62d4bc3c`).

---

## Part A: corrections to the brief

The brief stays the source of truth. Where Phase 0 found it wrong or incomplete, the correction is recorded here and
the linked ADR is followed.

| # | Brief | What is true | Evidence | Follow |
| --- | --- | --- | --- | --- |
| C1 | §2.3 llama.cpp AMX covers "Q8_0 (and Q4_0/Q4_1)" | AMX types are Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS; F16 is accepted into the buffer but runs AVX-512 only; F32/BF16 are rejected; MUL_MAT only | `LC:ggml/src/ggml-cpu/amx/common.h:106-115` | ADR-012 |
| C2 | §2.3 "`EXE.AMX_BUSY` is non-zero in Q8 prefill windows" | True, and it is **zero in decode by design**: llama.cpp uses AMX only for matmuls with ≥ 2 rows (decode = 1 row runs a VNNI kernel); vLLM's int8 kernel uses AMX only when M > 4. `amx_expected` must be per phase | engines note §1b, §8 | ADR-012 |
| C3 | §6.1 `--no-mmap` | The flag is now `-lm/--load-mode` (`none` = anonymous memory). Q8_0 weights in the AMX buffer are heap copies whatever the load mode | `LC:common/arg.cpp:2678` | ADR-011 |
| C4 | §4.3 llama.cpp driver "following `native_cpp.cpp`" | `llama_decode`/`llama_batch_get_one` are deprecated in favour of `llama_batch_ext_*` + `llama_process`; `llama_kv_self_*` is gone (use `llama_memory_clear`); `use_mmap` became `load_mode`; `flash_attn_type` is an enum | `LC:include/llama.h:972-1017,1031,1110` | ADR-005 |
| C5 | §2.2 KV dtypes "FP32 TinyLlama.c, F16 llama.cpp, BF16 vLLM" | vLLM's KV dtype follows the model dtype (`auto`): an FP32 model gets FP32 KV, a BF16/W8A8 model gets BF16. The 70B prior art ran FP32 KV in all three engines (llama.cpp `type_k=type_v=F32`) | `VL:vllm/config/cache.py:245`, `VL:vllm/utils/torch_utils.py:539-545`; X70:15,19 | ADR-009 |
| C6 | §2.2 "every engine uses artifacts derived from that same revision" | Cannot hold for vLLM's Q8 cell if published W8A8 checkpoints are used: no RedHatAI model card names its base revision. The NousResearch 70B mirror's files also differ by hash from Meta's current `main` | engines note §8; HF model cards | ADR-008 |
| C7 | §6.3 env vars | `VLLM_CPU_SGL_KERNEL` does not exist at the pin; AMX kernels are in every x86 build and chosen at run time (no build flag); `init_cpu_threads_env` is gone (threads are bound by OMP env vars per rank) | `VL:vllm/envs.py`, `VL:vllm/utils/ompmultiprocessing.py:71-120` | ADR-007 |
| C8 | §6.3 patch "one line, fixed offset → topology" | It is 4 added + 1 removed lines; it still applies (`git apply --check` passes on v0.34.0). A correct generalization must pass a **list** of HBM nodes per rank (SNC4 has 4 per socket) and also fix `determine_available_memory`, which still reads the cores' node | `VL:vllm/v1/worker/cpu_worker.py:41-72,186-197`; `VL:csrc/cpu/utils.cpp:18-87` | ADR-007 |
| C9 | §3.3 "`--numa distribute` puts threads on CPU-less HBM nodes" | It spreads threads round-robin over all nodes; on CPU-less nodes they are left unpinned. The rule "do not use it" stands | engines note §6 | — |
| C10 | §3.3 / §6.2 "TinyLlama.c has `LLAMA_BENCH_PREWARM_SECONDS`" | Only for `run`/`runq --benchmark`: it is parsed in `app.c:169-175` and implemented as a static function (`app.c:469-488`). An in-process driver cannot reach it | `TL@c5c73e3:src/app/app.c` | ADR-013 |
| C11 | §3.3 stall "about 1.5 s on 8B, up to 14 s on 70B … 46%" | 6–14 s on 70B with spans seen up to ≈ 21–23 s after the first forward; ≈ 1.5 s at 8B; the 46% loss is from a synthetic-KV run. The old xengine numbers predate the stall's discovery (2026-11-26) and are **not stall-controlled**: use them as indicative only | `TL@c5c73e3:docs/results/hbm-ddr-70b.md:168-187`, `hybrid-memory.md:218` | ADR-013 |
| C12 | §5.2 TensorRT-LLM grid "128/2048, 2048/128, 5000/500, 20000/2000" | The current TensorRT-LLM perf-overview lists 1000/1000, 1024/1024, 1024/8192, 1024/32768, 8192/1024, 32768/1024; the other four are not in it (older versions not verified). InferenceMAX and Splitwise shapes verified | workloads note §3 | ADR-015 |
| C13 | §5.2 `depth` "128 output tokens after a context of D" | A separate untimed context cannot be built in vLLM with prefix caching off and an empty KV per request | VL prefix caching / §4.1 | ADR-014 |
| C14 | §4.2 R = 5 with §4.5 group split | R = 5 leaves one clean-timing request per cell | workloads note §5 | ADR-016 |
| C15 | §2.4/§5.4 "64 GB HBM per socket"; "70B at 32K context in HBM" as the limiting case | Prior art budgets 56 GiB usable per socket. Weights, not KV, are the limit: no 70B cell fits `hbm-1s`; 70B TL Q8 does not fit `hbm-2s` (its AMX packed copy); a 32K context adds only 10–20 GiB | X70:143; `TL@c5c73e3:docs/configuration.md:98` | ADR-017 |
| C16 | §6.2 TL "built from a path … Release preset" | TL has no library target or public header; the old drivers were CMake targets inside the TL tree. FP32 vs Q8 is chosen at link time | `TL@c5c73e3:CMakeLists.txt:157-170,206,216-217` | ADR-006 |
| C17 | §2.2 Q8 prior art | TL can also import a W8A8 checkpoint (`export.py --hf-w8a8`), but that route is recorded as **failed** (-128 values on the VNNI decode path) | `TL@c5c73e3:docs/results/prefill-gap.md:236` | ADR-010 |
| C18 | §3.1 "this repository already has … a shared streaming API client" | It sends text, runs concurrent requests, timestamps SSE chunks with `perf_counter` only. Not reusable for the measurement path | `src/llm_bench/api_client.py:56-141` | INVENTORY |
| C19 | §3.1 symbolic `hbm`/`ddr` binding | It resolves to **all** CPU-less nodes of both sockets; no HBM↔socket pairing, no SNC4, no `--cpunodebind` | `src/llm_bench/hardware.py:228-254` | ADR-018 |
| C20 | §8 tree | No module for `prepare`/`build`/campaign/trace; `.gitignore` would silently ignore `cresco8.example.env` and blocks committing `results/` | `.gitignore:13-14,29-30` | ADR-001 |
| C21 | §6.1 placement vs the repo's own investigation | The investigation's measured fix was `numactl --interleave` over all HBM nodes + `OMP_PROC_BIND/PLACES` + `-lm none`, at 112 threads. The brief's 1-socket `--cpunodebind --membind` was used by the TL prior art (X8) but never measured in this repo; OMP variables are no-ops with `GGML_OPENMP=OFF` | `docs/investigations/llamacpp-placement-instability.md:197-224`; `TL@6647545:scripts/lib/xengine-common.sh:608-615` | ADR-011 |
| C22 | §4.1 vLLM prefix caching "off" | Default is **on** in v0.34.0 for every platform; must be turned off explicitly. Chunked prefill is on; the chunk is 4096 × TP in-process and 2048 × TP in the server | `VL:vllm/config/cache.py:267`, `VL:vllm/engine/arg_utils.py:3066-3075` | ADR-007 |

---

## Part B: ADRs

### ADR-001 — Target tree amendments — **accepted by Lucian 2026-11-30 (defaults)**

*Context.* Brief §8 is the default tree. Phase 0 found concepts with no home (C20).
*Decision (proposed).* Keep §8 and add only:

| Added path | Why |
| --- | --- |
| `src/bench/prepare.py` | model preparation (HF snapshot, GGUF conversion, TL export + Q8 repack orchestration, provenance) — ~550 lines of reusable logic from `preparation.py` |
| `src/bench/build.py` | `bench build`: records commit/compiler/flags/ISA of each engine build (scripts do the building) |
| `src/bench/campaign.py` | resumable campaign runner (Phase 6) |
| `src/bench/trace.py` | the common trace schema and its validation (shared by drivers, metrics and tests) |
| `src/bench/estimate.py` | capacity and wall-clock estimates (§5.4); kept apart from `workloads.py` so Phase 2 WPs own separate files |
| `src/bench/placement.py` | placement resolution: treatment (`hbm-1s` …) + topology → cpu/mem node sets per engine |
| `configs/workloads/manifests/` | committed token-ID manifests (ADR-015) |
| `tools/repack_q8.py` | GGUF Q8_0 → TL repack (Python, not a driver) |
| `drivers/CMakeLists.txt` | builds both native drivers against pinned engine checkouts |

`.gitignore`: `!configs/cluster/*.example.env`; `results/_local/` instead of `results/*`; driver build dirs.
Package `bench`, CLI `bench`, logger namespace `bench`, env prefix `BENCH_` (renames `llm_bench`, `llm-bench`,
`LLM_BENCH_LOG_LEVEL`).
*Consequences.* Phase 1 builds this tree. 2026-11-30.

### ADR-002 — Engine pins — **accepted**

| Engine | Pin | Notes |
| --- | --- | --- |
| llama.cpp | `b12864` = `2924a0e26b10f75e3f970443d5fca204cea4cae1` (published pre-release) | Must be ≥ `b12854`: older `llama-bench` rejects `-ctk/-ctv f32`. That rules out stable `v1.1.0` (`17152752`) and the prior art's `v1.0.0` (`b1b770d9`). `ggml-cpu/amx/` is byte-identical between v1.0.0 and the pin. Rejected `b12867` (unpublished tag of the day). |
| vLLM | `v0.34.0` = `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` | Same version as the prior art. Run the official CPU image through Apptainer, pinned by digest: `docker.io/vllm/vllm-openai-cpu:v0.34.0-x86_64@sha256:b14c3a46a4b08852b32528643e070d57f3731cccb0fa33ef86d4f3b3f8ac36c4`. The CPU wheel needs glibc ≥ 2.39 (CRESCO8 glibc not checked), so the image is the default. |
| TinyLlama.c | `develop` at `c5c73e36f074addc08d705da7635101cda19c785` | Engine sources identical to `6647545` (`git diff 6647545 develop -- src` is empty). |

*Consequences.* Changing a pin is a new ADR. The llama.cpp build needs gcc ≥ 14 on the cluster: prior art found
gcc-toolset-13 `-O3` builds crash in the AMX kernel (X8:584). 2026-11-30.

### ADR-003 — Trace and timing boundaries — **accepted**

*Context.* §4.3 needs one trace schema for all engines; the old `bench.h` loop had TTFT and total decode only.
*Decision.*
- Every driver writes one JSON line per request to `requests.jsonl`, with ns integers from `CLOCK_MONOTONIC`
  (`time.monotonic_ns()` in Python), plus one `CLOCK_REALTIME` anchor pair `(realtime_ns, monotonic_ns)` taken
  back-to-back at process start and again at the end (drift check).
- `t_submit`: immediately before the first prefill call (native) / before `add_request` (vLLM).
- `t_token[0] = t_first_token`: after the argmax of the first token (native) / when the first streamed item is
  received (vLLM). Argmax time is inside the trace, as in the prior art (`bench.h`).
- `t_token[i]`: after the argmax of token i. `t_done = t_token[output_tokens-1]`.
- Phase markers (`load_start`, `load_end`, `prewarm_start`, `prewarm_end`, `request_start[k]`, `prefill_start`,
  `first_token`, `decode_end`) written by the driver as they happen, to `markers.jsonl`, same clock.
- Engine self-reports are stored under `engine/` and never replace the trace.
*Consequences.* WP-1.1 writes the schema (`src/bench/trace.py`, `docs/results-format.md`); every driver is tested
against it. 2026-11-30.
*Amendment (2026-12-01, manager; review F11, F17, R-1).* Two new engine errors end a run with exit 4, after the
request that hit them is written as observed: native drivers take no token when any logit is NaN or infinite
(`bench_argmax` returns -1; the request keeps the tokens before the bad logits), and the vLLM driver stops on a request
that reports `num_cached_tokens > 0` (brief §4.1: every request starts from an empty KV cache). The output files do not
change, so `TRACE_SCHEMA_VERSION` stays `1.0`; the contract version goes to 1.2 (`drivers/README.md` §7) so that a run
from a 1.1 driver, which let both cases through, can be told apart in `engine/driver.json` `driver.contract`.

### ADR-004 — vLLM driver: in-process `AsyncLLM` — **accepted** (cluster check pending)

*Context.* §4.3 leaves in-process vs server to an ADR. At the pin V1 is the only engine; on CPU the EngineCore
always runs in a separate process (ZMQ), and the OMP binding manager only runs with the multiprocess executor.
Engine timestamps exist only for the first and last token (`first_token_ts`, `last_token_ts`, engine-process
`time.monotonic()`); `arrival_time` is wall clock; `LLM(...)` disables stats; DELTA outputs are merged when the
consumer lags (`VL:vllm/v1/engine/output_processor.py:58-80`).
*Options.* (a) `LLM.generate`: no per-token stream. (b) `AsyncLLM` in-process with DELTA streaming. (c) OpenAI
server + streaming client (prior art, ≈ 7 ms TTFT transport).
*Decision.* (b): `AsyncLLM` with `disable_log_stats=False`, `RequestOutputKind.DELTA`, `detokenize=False`,
`TokensPrompt`, `SamplingParams(temperature=0, ignore_eos=True, max_tokens=N, min_tokens=N)`,
`enable_prefix_caching=False`, `max_num_seqs=1`. `t_token[i]` = `time.monotonic_ns()` per streamed item in the
frontend. Every item must carry exactly one token; a merged item marks the request `invalid` (reason
`merged_stream_items`). Engine-core `first_token_ts`/`last_token_ts` are stored as secondary evidence; the
difference to the frontend clock is the measured IPC overhead, reported per request. (c) stays implemented as
`--vllm-mode server` for a cross-check on day one, not as a result.
*Consequences.* VALIDATION V-VLLM-3 measures the IPC overhead and merge rate on the cluster. 2026-11-30.
*Driver rules (from earlier, unpublished cluster sessions with vLLM 0.30; consistent with the v0.34.0 code read in
Phase 0, not re-run):* keep `VLLM_ENABLE_V1_MULTIPROCESSING=1` (with 0, `VLLM_CPU_OMP_THREADS_BIND` is ignored and
threads spread over both sockets); guard the driver with `if __name__ == "__main__":` (the engine spawns processes);
never set `OMP_PROC_BIND`/`OMP_PLACES` (they pin the master thread before vLLM reads `os.sched_getaffinity(0)`, so
rank 0 gets one core and rank 1 none); record and check the per-rank `core ids=` line of the worker log; code meant to
run inside the engine processes (e.g. instrumentation) must be injected through `sitecustomize`, not the driver.

### ADR-005 — llama.cpp driver API — **accepted**

*Decision.* The C++ driver uses the API of the pin: `llama_model_load_from_file`, `load_mode = none`,
`llama_batch_ext_*` + `llama_process(DECODE)`, `llama_memory_clear` before each request, explicit
`flash_attn_type`, `type_k/type_v`, `n_ctx = cap`, `n_batch`/`n_ubatch` recorded, `n_threads = cores used`, a strict
threadpool cpumask (as `TL@6647545:tools/xengine70/native_cpp.cpp:50-60`), greedy by own argmax over logits (same code
as the TL driver). `llama-bench` (`-p/-n/-d/-fa/-ctk/-ctv/-lm none -o jsonl`) is kept as a cross-check only.
2026-11-30.

### ADR-006 — TinyLlama.c driver build without touching the engine — **accepted**

*Context.* C16. The engine must not be edited (rule 7).
*Decision.* `drivers/CMakeLists.txt` compiles `drivers/tinyllama_driver.c` + `drivers/common/` against the source
files of a pinned TL checkout given by path (two targets: FP32 and Q8, matching TL's link-time `engine_q8`). The
exact source list is read from the pinned `CMakeLists.txt` at build time and recorded. A written request in
`docs/requests/tinyllama.md` asks for an installable library + public header (J.1), a prewarm API (J.2), a
JSON placement report callable from a driver (J.3), and `--prompt-ids` + exact-length output for the CLI cross-check
(J.4).
*Consequences.* The driver build may break when TL changes internals; the pin protects campaigns. 2026-11-30.

### ADR-007 — vLLM in Flat mode: stock and patched variants — **accepted** (cluster check pending)

*Context.* C7, C8, C22. Stock v0.34.0 migrates the process's pages and membinds strictly to the first core's NUMA
node (`init_cpu_memory_env`), overriding `numactl`.
*Decision.*
- Two engine variants: `vllm` (stock) and `vllm-hbm` (patched). `variant` and `patched: true|false` are in every
  `run.yaml` and in the run id; a patched result is never labelled stock.
- `patches/vllm-cpu-worker-hbm.patch` replaces the fixed offset with `BENCH_VLLM_MEMORY_NODES` = one comma list per
  rank separated by `|` (mirroring `VLLM_CPU_OMP_THREADS_BIND`), computed by `bench` from topology discovery. A list
  of several nodes makes `init_cpu_memory_env` interleave (SNC4). The same node set is used in
  `determine_available_memory`.
- Application: a patched copy of `cpu_worker.py` is bind-mounted read-only over the image's file (the prior-art
  method); the patch file is the source of truth and `bench build` regenerates the copy and records its sha256.
- Placement check: per-worker `numa_maps` after load must show ≥ the documented share on the requested tier; the
  check names the variant that actually ran.
- A patch-free candidate exists for TP=1 (`CPU_VISIBLE_MEMORY_NODES=<hbm node>` triggers the fallback branch,
  `cpu_worker.py:63-70`); it is tested on day one and, if it works, becomes a third labelled variant only by a new
  ADR.
- Always set: explicit `VLLM_CPU_OMP_THREADS_BIND` (never `auto`; it misplaces ranks on SNC4), explicit KV bytes,
  `--no-enable-prefix-caching`, recorded `max_num_batched_tokens`. Never set `OMP_PROC_BIND`/`OMP_PLACES`.
2026-11-30.

### ADR-008 — vLLM's Q8 cell and model revisions — **accepted by Lucian 2026-11-30 (defaults)**

*Context.* C6. GGUF is not supported on the vLLM CPU backend at the pin (out-of-tree plugin, CUDA/ROCm only).
Published W8A8 checkpoints (per-channel int8 weights, dynamic per-token int8 activations, lm_head not quantized,
BF16 embeddings): `RedHatAI/Llama-3.2-1B-Instruct-quantized.w8a8@9c406c48`,
`RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8@024e24cb` (prior art), `RedHatAI/Meta-Llama-3.1-70B-Instruct-quantized.w8a8@17eefeb1`.
*Options.* (a) use the published checkpoints, label `base_revision: unstated`; (b) make our own with llm-compressor
from the pinned base (same base guaranteed; cost: calibration of 70B on CPU, recipe choices become ours).
*Proposed.* (a) for v1, labelled `weight_format: int8-w8a8-per-channel`, `base_revision: unstated`; (b) as a later
option. Model bases: 70B = `NousResearch/Meta-Llama-3.1-70B-Instruct@d50656ee28e2c2906d317cbbb6fcb55eb4055a84` (prior
art, keeps comparability); 8B and 1B = the official `meta-llama/*` repos, revision resolved and pinned at the first
`bench prepare` with `HF_TOKEN`.

### ADR-009 — KV-cache dtype policy — **accepted by Lucian 2026-11-30 (defaults)**

*Context.* C5. TL is FP32-only; llama.cpp defaults to F16 and supports F32 on CPU without flash-attention constraints
(only a quantized V cache needs FA); vLLM follows the model dtype.
*Proposed.* **FP32 cells: matched F32 KV in all three engines** (llama.cpp `-ctk f32 -ctv f32`, vLLM `dtype=float32`
→ F32 KV, TL native). This is what the 70B prior art did. **Q8 cells: native** (TL F32, llama.cpp F16, vLLM BF16),
with optional matched runs (llama.cpp F32) for the `depth` suite only. `kv_dtype` recorded in every run either way.

### ADR-010 — TinyLlama.c Q8 treatment — **accepted by Lucian 2026-11-30 (defaults)**

*Options.* (a) gs32 repack of the llama.cpp Q8_0 GGUF blocks (numerically identical weights to llama.cpp;
`repack_q8.py` must be generalized: it is 70B-only and breaks on the tied 1B model); (b) TL's own gs64 export;
(c) W8A8 import (recorded as failed, C17).
*Proposed.* (a) is the only TL Q8 treatment in the first matrix (`weight_format: q8_0`, `group_size: 32`,
`scale_dtype: f16` stored as TL's FP32 scales — recorded as such). (b) is not run by default (it doubles TL's Q8
cells); it can be added later as a labelled second treatment by ADR. (c) is not used.

### ADR-011 — llama.cpp placement and settings — **accepted** (cluster check pending)

*Decision.* No `--numa`. `-lm none` (anonymous memory, replaces `--no-mmap`). `GGML_OPENMP=OFF` (prior art), so no
`OMP_*` variables. 1 socket: `numactl --cpunodebind=<cores' node(s) of socket s> --membind=<target node(s) of socket
s>`; 2 sockets: `--cpunodebind` both sockets, `--interleave` across the two sockets' target nodes. Node sets come
from topology (ADR-018), never literals. Threads = cores used, strict cpumask. Flash attention: on (recorded).
Rationale: the repo's investigation shows unpinned threads and mmap-from-Lustre cause the 20× instability; the brief's
explicit binding plus `-lm none` addresses both causes, and the 1-socket membind is what the TL prior art used (X8,
`xengine-common.sh:608-615`). It is not yet measured in this repository's harness → VALIDATION V-LC-2.
*Amendment (WP-1.3, 2026-11-30):* CPU binding is rendered as `numactl --physcpubind=<explicit list>` instead of
`--cpunodebind`. The list is one logical CPU per physical core minus reserved cores, the same set vLLM
(`VLLM_CPU_OMP_THREADS_BIND`) and the llama.cpp strict cpumask receive. Without SMT and with no reserved cores both
forms select the same CPUs; with SMT or reserved cores only the explicit list is correct. Memory binding is unchanged
(`--membind` for one node, `--interleave` for several, e.g. SNC4 or 2 sockets).

### ADR-012 — AMX expectation is per phase — **accepted**

*Decision.* `amx_expected` is set per (cell, phase): **prefill** `true` for Q8 cells in all three engines (llama.cpp
Q8_0 ≥ 2-row matmuls, vLLM W8A8 M > 4, TL AMX-INT8 prefill); **decode** `false` everywhere (llama.cpp and vLLM
use VNNI for 1-row matmuls; TL decodes with AVX-512); **all FP32 phases** `false` (no FP32 tiles; vLLM's oneDNN runs
FP32 in strict mode unless `ONEDNN_DEFAULT_FPMATH_MODE` is set, which we do not set). The validity check requires
`EXE.AMX_BUSY > 0` only where expected and reports, never fails, a non-zero value where not expected. The raw
encoding of `EXE.AMX_BUSY` is resolved at run time from `perf list` and recorded (it is not in the prior art).
2026-11-30.

### ADR-013 — Prewarm for every engine — **accepted**

*Decision.* Per process, after load and before warm-up requests: ≥ 30 s of untimed compute (configurable, default
30). Native drivers re-implement TL's recipe for both engines: repeated forwards of the first `min(prompt, 1024)`
tokens from position 0 with no logits, until the time is reached. vLLM: repeated requests with the same prompt
prefix and `max_tokens=1` until the time is reached. Then W warm-up requests of the measured shape. Prewarm start/end
are markers.

### ADR-014 — `depth` = prompt length — **accepted**

*Context.* C13.
*Decision.* A depth cell is `(input = D, output = 128)`. Decode-at-depth comes from the trace (`decode_tps`,
`decode_tps_by_depth`); TTFT at D comes free. `llama-bench -d` and TL `--warm-context` remain cross-checks.
Depth cells overlap the prefill-sweep; the planner may skip `D/1` sweep points when the `D/128` cell is in the same
campaign (recorded in the plan output). 2026-11-30.
*Amendment (manager, 2026-11-30, Phase 7).* The optional skip is not implemented: `bench.estimate` plans every
`D/1` sweep point, and `configs/campaigns/core.yaml` plans both `8192x1` and `8192x128`. The overlap costs node time,
not correctness; implementing the skip is a follow-up (STATUS).

### ADR-015 — Workload suites and token-ID manifests — **accepted** (corpus pending Q-06)

*Decision.*
- Context cap per shape = `ceil128(input + output)`, identical in all engines; it sets llama.cpp `n_ctx`, vLLM
  `max_model_len`, TL `--context-length`.
- Suites: `smoke` 32/8, 128/16 · `prefill-sweep` {128 … 32768}/1 · `decode` 128/{128, 512, 2048} · `depth`
  {2048, 8192, 32768}/128 (D=0 is `decode 128/128`) · `shapes` 1024/1024, 1024/8192, 8192/1024 (InferenceMAX,
  verified), 1500/13 and 1020/129 (Splitwise medians, verified), 2048/128, 128/2048, 5000/500 (cited "not verified")
  · `long-prompt` 16384, 32768, 65536 / 128 (+ optional `xl` 130944/128). 20000/2000 dropped.
- Manifests: natural text from a fixed redistributable corpus, tokenized once with the pinned tokenizer, special-token
  parsing off, exactly one BOS (128000) at index 0 counted in `input_tokens`, no chat template. Prefix-nested: one
  stream per distinct `tokenizer.json` sha256; prompt of length n = `ids[:n]`. JSON, with a sha256 per length over the
  little-endian uint32 bytes of `ids[:n]`. Stored in `configs/workloads/manifests/`. Random IDs rejected (they defeat
  the greedy-agreement check). The old `fixed_*` workloads and `docs/06_LITERATURE_RESULTS.md` go to `docs/history/`.

### ADR-016 — Repeats: R = 6 — **accepted**

*Decision.* Default W = 1, R = 6: requests cycle MEM group, COMPUTE group, no perf (2 of each), within one process.
The harness switches perf groups between requests at driver-signalled boundaries (the driver waits on a control
pipe after each request). Locally, without perf, all 6 are clean. Configurable. Deviation from brief §4.2 (R = 5).

### ADR-017 — Capacity rules — **accepted**

*Decision.* Usable HBM = 56 GiB per socket until the HBM nodes' `MemTotal` is measured on day one; DDR per socket
from topology. Resident bytes per engine: weights (TL Q8 + its AMX packed copy; llama.cpp Q8_0 × 1.118 for the AMX
buffer, from X8:233) + KV at the cap in the engine's KV dtype + workspace `max(2 GiB, 8% of weights)` (calibrated on
X70 RSS). Cells that do not fit are `skip: capacity` in the plan and in `index.csv`, never attempted.

### ADR-018 — Topology model — **accepted**

*Decision.* `topology.py` discovers, from sysfs only: nodes with CPUs (DDR+cores) and memory-only nodes; the socket
of each CPU (`physical_package_id`); the HBM node(s) local to each socket or SNC sub-node, paired by NUMA distance
(`/sys/devices/system/node/node*/distance`, smallest distance from the CPU node); Flat/Cache/SNC mode; SMT. A
placement treatment (`hbm-1s` …) resolves to `{cpus, cpu_nodes, mem_nodes}` per engine rank. Fixtures: Quadrant
(4 nodes), SNC4 (16 nodes), laptop (1 node), Cache (2 nodes). Pairing by distance is an inference to be checked on
the cluster (V-TOPO-1).

### ADR-019 — Results storage — **accepted** (schema itself needs Lucian, see ADR-020)

*Decision.* Results committed under `results/<campaign>/` as in brief §7; series gzip-compressed; per-run budget warn
above 20 MB; **no Git LFS** in v1 (the cluster's git-lfs availability is unknown and the budget should keep runs
small); `results/_local/` git-ignored.

*Amendment (2026-12-01, manager; STATUS follow-ups (a) and (b) after the WP-7.3 review).* Committed campaigns must
not carry site paths (ADR-041), but `run.yaml` must stay an exact record. So the harness writes every site
root in `run.yaml` as a `${NAME}` token and lists the names used in `environment.path_tokens` (`bench.sitepaths`):
`RUN_DIR`, `RESULTS_ROOT`, `CONTROL_DIR`, `REPO`, `HOME`, every private `BENCH_*` variable whose value is an absolute
path (by its own name, e.g. `${BENCH_CACHE}`), `HF_HOME`, `HF_HUB_CACHE` and `TMPDIR`; the longest root wins, only
at path-component boundaries. A reader expands the tokens with its own roots (`bench.sitepaths.expand`); no code of
the harness reads a path back from `run.yaml`. `campaign.yaml` already records manifests relative to the checkout,
and uses the same tokens for one outside it. *Not covered, on purpose:* driver-written files
(`engine/driver.json` `argv`, the engine's own logs) and raw kernel evidence (`placement/numa_maps-*`, which lists
every mapped file, the model included) are kept byte-exact, because rewriting them would make them evidence of
something the driver or the kernel did not write; they still hold site paths in the results root. Lucian
(2026-12-01): "Scrub them". A result is never rewritten (rule 4), so the scrub happens on the way into git:
`bench publish` copies a campaign to `results/<id>/` with every text file's site roots written as tokens (also inside
`.gz`; `CONTROL_DIR` by pattern, since a past run's temporary name is not known), copies binary files as they are, and
records each scrubbed file's sha256 before and after in `publish.json`, so the copy can be checked against the
cluster original. An absolute path left outside the system directories (`publish.SYSTEM_TOP`) stops the copy
(stderr only; `--root NAME=PATH` adds a root, `--allow-leftovers` overrides). *Why a copy and not in place.* The
results root stays the evidence, untouched; the commit is a derived, labelled view of it. *Why the leftover check.*
A root unknown to the publishing environment (a project directory, a different mount) would otherwise pass silently. Campaign directory names must match the config-key
pattern: `bench run --protocol-from PATH` files the run under the loaded campaign's key, and `--campaign-id` is
checked, so no argument can place results outside the results root.

### ADR-020 — Results schema v1 — **accepted by Lucian 2026-11-30 (defaults); the schema text is reviewed by him before Phase 3 merges**

*Decision (proposed).* Brief §7 layout as written, plus `markers.jsonl` and `trace` fields per ADR-003,
`schema_version: "1.0"` in every file. WP-1.1 writes `docs/results-format.md` field by field; it is shown to Lucian
before any engine work merges (schema contract, brief §11.6).

### ADR-021 — Process per cell — **accepted**

*Decision.* One process per cell as brief §4.2 says. A per-suite process mode (saves ≈ 20% of campaign time, one
prewarm per process) is a possible later option by ADR; not implemented in v1.

### ADR-022 — Small Phase 1 rules — **accepted**

*Decision (WP-1.2 review, 2026-11-30).*
- The `fake` engine family exists for tests and local checks only; campaign configs must reject it (enforced in
  WP-2.2/WP-6.1). Its pin is a placeholder and says so.
- Real engines refuse a workload whose token-ID manifest is `null` (until WP-2.1 builds them); only `fake` may use a
  synthetic manifest, recorded `synthetic: true` with its sha256.
- An impossible placement (e.g. `hbm-*` on a node without HBM) exits before any run directory exists in `bench run`;
  inside a campaign the runner records the cell in `index.csv` as `skipped` with the placement error reason (WP-6.1).
- Ad-hoc runs (`bench run` without a campaign) have an empty `campaign` column in `index.csv` (`campaign: null`).
- `bench run --engine fake` defaults to 0 s prewarm when no protocol is given; every real engine uses the protocol's
  `prewarm_seconds` (default 30, ADR-013).

### ADR-023 — Manifest streams, index and corpus pins — **accepted** (manager design for WP-2.1)

*Context.* ADR-015 fixes the manifest content; it leaves open where a suite finds the manifest of a model whose
tokenizer is gated, and how the corpus (Q-06) and the tokenizers are pinned. The model configs belong to WP-3.5.
*Decision.*
- A workload suite names a **stream**, not a file: `manifest: {stream: natural-v1}` (strict: only `stream`; `null`
  or an unbuilt stream gives a warning, never an error). `long-prompt` names `long-prompt-v1`, built by WP-2.3.
- Everything for a stream lives in `configs/workloads/manifests/<stream>/`: `sources.json` (hand-maintained pins: the
  corpus URL, ebook number, sha256 and size of the raw file; per model key the tokenizer repo, revision, sha256 of
  `tokenizer.json`, official/mirror flag, BOS id and vocabulary size), one manifest `<tokenizer_json_sha256>.json`
  per distinct hash, and `index.json` (model key → tokenizer record, manifest file name or `null` + warnings).
  A run finds its manifest as `index[model key]`; the model configs are not changed. `bench prepare` (WP-3.5) must
  compare the `tokenizer.json` sha256 of the pinned snapshot with the index and refuse a mismatch.
- Corpus (Q-06 default): one Project Gutenberg book, kept outside the repository in `${BENCH_CACHE:-~/.cache/bench}/corpus/`,
  fetched by `scripts/fetch-corpus.sh`, which fails on a sha256/size mismatch. The text is the part strictly between
  the `*** START OF` and `*** END OF` marker lines, with the whitespace normalisation written in `docs/workloads.md`.
  An unpinned corpus is `null` + warning; nothing is built from it.
- Tokenizers: gated official repos are used only if `HF_TOKEN` is already set (never printed or stored); otherwise
  ungated mirrors at a pinned revision, flagged `official: false` with "byte identity with the gated repo not
  verified". Only `tokenizer.json` is fetched. Hashes are computed, never assumed equal.
- The stream has 131072 ids (= `max_position_embeddings`, covers the optional `xl` 130944 shape); `lengths` has a
  hash for every input length of every suite plus the stream length. Text is encoded with `add_special_tokens=False`;
  because the tokenizer library can still parse special-token literals in text, a text containing `<|` or producing an id
  ≥ BOS is refused. Manifest bytes are canonical (sorted keys, one top-level key per line, trailing newline).

*Amendment (Lucian chose Hugging Face, 2026-11-30): corpus source.* `www.gutenberg.org` and `gutenberg.pglaf.org`
resolve to 127.0.0.1 on the development machine. The corpus is therefore *The Last Man* (Mary Shelley, 1826), Project
Gutenberg ebook 18247, extracted from the Hugging Face dataset `stas/gutenberg-100` at revision `23209fe8…`
(`books-100.csv`, sha256 `2e164629…`, 34618890 bytes). `sources.json` `corpus.container` pins that file (repo, revision,
path, sha256, size, row column/value, text column); the book's own `raw_sha256`/`size_bytes` stay the authority, and
`bench.workloads.fetch_corpus` verifies both. The CSV keeps each ebook's original bytes as a Python bytes literal,
decoded with `ast.literal_eval` only. Moby Dick (ebook 2701, the WP-2.1 candidate) is not in that dataset. 239458
text tokens after cleaning; manifests built and verified (docs/workloads.md).

### ADR-024 — Planning node profile — **accepted** (manager decision, WP-2.2)

*Context.* `bench plan` runs on the development machine, which is not the target node, and ADR-017's budgets must
come from somewhere there.
*Decision.* `configs/nodes/<key>.yaml` (`kind: node-profile`; shipped: `xeon-max-9480-2s`) holds the planning facts of
the target node type: sockets, cores per socket, nominal and usable HBM per socket (56 GiB, ADR-017), usable DDR per
socket, and the HBM and DDR bandwidth per socket used by the wall-clock model. Every value has a `source` and a
`label` (`brief`, `measured`, `derived`, `assumption`); the DDR capacity (512 GiB nominal, 481 GiB usable per socket)
is labelled `assumption` as in the Phase 0 capacity note §4. A value without a source is ignored with a warning.
`bench.estimate` reads the profile itself (it is not a `bench.config` kind and `bench check --configs` does not load
it). The profile is used **only for planning** when the machine that runs `bench plan` is not the target node. At run
time capacity uses the real topology (`bench.topology`, ADR-018) where it is available: `bench plan --topology` and
`estimate.budget_from_topology` take the per-socket `MemTotal` of the paired HBM nodes and of the CPU nodes, and the
topology wins over the profile. The profile never contains hostnames, users, gateways or other connection details
(ADR-041). 2026-11-30.

### ADR-025 — Long-prompt suite: RULER single-needle NIAH, noise haystack, per-length prompts — **accepted** (WP-2.3 design, to be confirmed by the manager)

*Context.* Q-02 (RULER by default). RULER's NIAH is a prompt generator (`scripts/data/synthetic/niah.py` at the pinned
commit), not a dataset, and its default `essay` haystack needs Paul Graham essays downloaded from the web (terms not
verified), so those cannot be committed as ids. The `noise` haystack (task `niah_single_1` in `scripts/synthetic.yaml`)
is five sentences inside `niah.py` itself, under Apache-2.0.
*Decision.*
- Task `niah_single_1` (noise haystack, one key, one 7-digit value, one query, base template, no chat template),
  re-implemented from RULER at commit `db43f92f…`; RULER code is parsed, never executed. One fixed needle
  (key `amber-lantern`, value from seed 42), needle at 50 % depth on a unit boundary, in every length.
- The length is exact: the filler is cut to the token count that makes the whole prompt (BOS included, ADR-015) equal
  `input_tokens`; head, needle, separator and question are fixed token pieces. Rule in `tools/long_prompt/build.py`.
- **Prompts are not prefix-nested.** A `long-prompt-v1` manifest holds one materialised prompt per length under
  `prompts` (`{n: {ids, sha256, needle_index, filler_tokens}}`) and the reconstruction pieces under `parts`;
  `prompt_layout: "per-length"`. Its top-level `ids` is the **shortest** prompt (16384), and `lengths` holds only that
  prompt's hash, so the existing verifier (`bench.workloads.verify_manifest`) and `resolve` accept the file, the 16384
  shape is exact, and every longer shape fails loudly in `bench.cli._manifest` ("manifest has 16384 ids") instead of
  silently running a prefix. Selecting `prompts[n]` is a change to `src/bench/workloads.py` and `src/bench/cli.py`
  that this work package does not own (VALIDATION V-WL-4).
- One manifest per distinct `tokenizer.json` sha256 as in ADR-023; tokenizer pins are those of `natural-v1`.
- Deviations from RULER (all recorded in `sources.json`): fixed key (RULER draws from wonderwords lists that are not
  in its repository), value from `random.Random(42)`, fixed 50 % depth (RULER draws the position), exact length
  (RULER fills to at most the target by a binary search over the number of units), pieces tokenized separately.
2026-11-30.

*Amendment (manager, at merge, 2026-11-30): per-length selection.* `bench.workloads.prompt_file(manifest, n)` returns
the file a driver reads and the prompt ids. A prefix-nested manifest is returned as it is (the driver takes
`ids[:n]`). For `prompt_layout: "per-length"` it verifies `prompts[n]` (exact length, one BOS, no special id, sha256)
and writes the exact prompt once to `${BENCH_CACHE:-~/.cache/bench}/prompts/<prompt_sha256>.json`
(content-addressed, re-verified on reuse, rewritten if tampered); that file is passed as `--manifest`. The driver
contract (`drivers/README.md`: read `ids`, take `ids[:input_tokens]`) is unchanged for all engines. `run.yaml`
`workload.manifest.path` is then the cache file; `prompt_sha256` equals `prompts[n].sha256` of the committed manifest
and is the identity of the prompt. `bench.cli._manifest` uses `prompt_file`; `--manifest PATH` keeps its old meaning.
The top-level `ids`/`lengths` of a per-length file are no longer used for selection.

### ADR-026 — Build and model stores — **accepted** (manager decision, before Phase 3)

*Context.* Phase 3 runs four work packages at once. `bench build` (WP-3.6), `bench prepare` (WP-3.5), the build scripts
(WP-3.1, WP-3.2, WP-3.3) and the adapters (WP-3.3, WP-3.6) must agree on where binaries and model files live and how
they are described. `docs/results-format.md` §7.1 fixes the *content* (`engine.build`, `checkpoint.files`), not the
location.

*Decision.* `src/bench/artifacts.py` (manager-owned) is the only place that resolves the two stores; both are outside
the repository (brief §12.4), under `${BENCH_CACHE:-~/.cache/bench}` unless overridden:

- **Builds:** `${BENCH_BUILD_ROOT:-$BENCH_CACHE/builds}/<engine key>/<build key>/build.json`. The build key is the first
  12 hex characters of the image digest when the engine runs from an image, else of the pinned commit.
  `build.json`: `schema: "bench.build/1"`, `engine` (key), `family`, `pin` (copied), the §7.1 `build` block (`commit`,
  `compiler`, `compiler_version`, `flags`, `isa`, `openmp`, `built_utc`), `programs: {name: {path, sha256}}` with
  `path` relative to the build directory (every name in the engine config's `driver.programs`; an image engine adds
  `image`), `source` (`repo`, `commit`, how the tree was obtained) and `warnings`. A rebuild moves the previous
  directory aside to `<build key>.<UTC stamp>`; builds are never deleted by the tooling.
- **Build scripts** (`scripts/build-<family>.sh`, WP-3.1/3.2/3.3): `--source DIR --out DIR`; they build the programs into
  `--out` and write `--out/build-facts.json` (`commit`, `compiler`, `compiler_version`, `flags`, `isa`, `openmp`,
  `options`, `warnings`; unknown → `null` + warning). `bench build <engine key>` (WP-3.6) prepares the source tree at
  the pinned commit without modifying any engine repository (`git archive` from a local clone given with
  `--source-repo`, or a clone of the pin's URL into the cache), runs the script, hashes the programs and writes
  `build.json`.
- **Models:** `${BENCH_MODEL_ROOT:-$BENCH_CACHE/models}/<model key>/<checkpoint class>/<engine family>/artifact.json`.
  `artifact.json`: `schema: "bench.artifact/1"`, `model`, `class`, `family`, the §7.1 `checkpoint` fields, `files:
  {name: {path, bytes, sha256}}` (path relative to that directory), `model_revision`, `tokenizer_json_sha256`,
  `prepared_utc`, `warnings`. File names the adapters look up: llama.cpp `gguf`; TinyLlama.c `checkpoint` (the v3
  export, or the gs32 repack for Q8); vLLM one entry per snapshot file keyed by its relative path, plus
  `snapshot_dir` (relative directory passed to vLLM) as a top-level field.
- Readers use `bench.artifacts.load_build` / `load_model_artifact`; a missing record raises `ArtifactMissing` naming the
  command that creates it.

*Consequences.* Builds and models are found the same way on the laptop and on the cluster (`configs/cluster/*.env` sets
the roots, WP-6.2). Two parallel WPs never invent their own paths.

### ADR-027 — TinyLlama.c driver and the native timing core — **accepted** (WP-3.1 design; confirmed by the manager)

*Context.* ADR-006 compiles the TinyLlama.c driver against the pinned tree because TinyLlama.c has no library
(`docs/requests/tinyllama.md` R-1). Several details are not fixed by `drivers/README.md` or ADR-006: how the driver
gets placement evidence, what happens when the engine ends the process, when the vocabulary is checked, and how the
`LLAMA_*` environment and the driver's options interact. WP-3.2 reuses `drivers/common/` from C++.

*Decision.*

- **One engine-neutral core.** `drivers/common/bench.{h,c}` (C11 + POSIX, `extern "C"`, static library
  `bench_common`) owns everything the contract fixes: option parsing, the manifest reader and SHA-256, the clock
  anchor, markers, prewarm, the control pipe, the W/R loop with its own argmax and exactly `output_tokens` tokens,
  `requests.jsonl`, `driver.json` and the exit codes. An engine supplies a `BenchEngine` table of callbacks
  (`configure`, `load`, `prefill` returning the last row's logits, `decode`, `reset`, `after_requests`,
  `describe_engine`, `describe_resolved`, `finish`, `failure`). Nothing between `t_submit` and `t_done` writes or
  allocates in the core; records and markers are written after `t_done`.
- **Engine failures.** TinyLlama.c's `fail()` calls `exit()` (R-5). The core registers an `atexit` handler before
  `load`; if the process ends before the core's normal end, the handler appends the pending markers, lets the engine
  write its report (`finish`), completes `clock.json` and `driver.json` (with the engine's failure message as a note)
  and calls `_exit(4)` (`_exit(7)` if those writes fail).
- **Vocabulary check after load.** A native engine knows its vocabulary only after load (R-6). The core checks
  `ids < vocab` after `load_end` and before `prewarm_start` (still exit 3, still before any request); the input
  sha256 and length checks stay before load.
- **Placement evidence.** The driver compiles TinyLlama.c's own `src/app/report.c` unchanged and writes its schema-v2
  report to `<output-dir>/engine/placement_report.json` at the end of the run or after an engine failure (R-3). After
  the last request it calls `engine_kv_stats` with page verification (unless `LLAMA_KV_VERIFY=0`, as the app) and
  records the result in `driver.json` `engine.kv`. The KV evidence is therefore taken once per run, outside every
  timed window.
- **Environment.** `--threads` sets `LLAMA_THREADS` and `--prefill-batch` sets `LLAMA_PREFILL_BATCH`; a different
  value already in the environment is refused with exit 2. `LLAMA_PROFILE` other than `0` is refused with exit 2,
  because it times inside the measured windows (R-8). App-only variables (`LLAMA_BENCH_PREWARM_SECONDS`,
  `LLAMA_TOKENS_OUT`) are ignored with a note. Every `LLAMA_*` value is recorded in `driver.json`
  `resolved.llama_env`, with the ones the driver set listed in `resolved.llama_env_set_by_driver`.
- **Prefill and prewarm.** Prefill uses `engine_forward_batch` in chunks of `engine_max_batch` (logits of the last
  row only, `LOGITS_ALL` storage when `LLAMA_PREFILL_LOGITS=all`, as the app's `run_sequence`); decode uses
  `engine_forward`. The prewarm repeats the same chunks over the first `min(input_tokens, 1024)` tokens without
  logits, as the app's `bench_prewarm` (R-2).
- **Empty KV cache.** There is no reset call; each request restarts at position 0, which rewrites the cache (the
  guarantee stated in TinyLlama.c's `src/app/app.c:477-480`, R-7).
- **Build.** `drivers/CMakeLists.txt` sets TinyLlama.c's Release flags (`-O3`, asserts on) as a cache entry before
  `project()` and adds the pinned tree with `add_subdirectory`. The two programs link the same OBJECT libraries as
  `run`/`runq`. `scripts/build-tinyllama.sh` records AMX as "compiled" (`options.amx_compiled`, the condition of
  `src/kernels/gemm.c:212-213`) and the build host's `amx_tile` flag separately, because TinyLlama.c dispatches AMX
  at run time. `--require-amx` makes a build without AMX kernels fail (exit 3).

*Consequences.* A run whose engine fails still leaves a complete `clock.json`/`driver.json` and the engine report.
The order "vocabulary after load" differs from `drivers/README.md` §2 step 2 (reported as a contract gap). The driver
must follow TinyLlama.c's CMake target names and `report.c` globals at every new pin; the configure step fails with
a message if a target is missing. WP-3.2 links `bench_common` and implements `BenchEngine` for llama.cpp.
*Amendment (R-1, review F1 and F17, 2026-12-01).* **Threads per socket.** At the pin `LLAMA_THREADS` is the team
size of each socket (`TinyLlama.c@c5c73e3:docs/configuration.md:92`) and a planned placement fails when it exceeds one
socket's allowed CPUs (`src/kernels/kernels_simd.c:295-332`); the adapter passed the CPUs of all sockets, so every
2-socket cell would have failed. The TinyLlama.c adapter now resolves its placement with one rank per socket
(`rank_mode = "per-socket"`), passes `--threads` = the CPUs of one socket (contract §1: "per rank") and refuses a
placement whose sockets have unequal CPU counts (one `LLAMA_THREADS` serves every socket). The process and its
`numactl --physcpubind` list are unchanged (the union); `run.yaml` `placement.resolved` now lists one rank per socket.
llama.cpp keeps the union: one ggml threadpool over the allowed CPUs (ADR-036). **Non-finite logits.** The core's
argmax returns -1 when a logit is NaN or infinite (strict `>` let NaN pass silently); the core then writes that request
as observed, notes how many logits were not finite and exits 4 (engine error) without running further requests.

### ADR-028 — vLLM adapter and driver details — **accepted** (WP-3.3; manager, 2026-11-30)

*Context.* ADR-004, ADR-007, ADR-009 and ADR-026 fix the engine API, the variants, the KV dtype and where builds live. Writing the
adapter and the driver needed a few more choices; none changes a contract (`drivers/README.md`, `docs/results-format.md`).
*Decision.*
- **KV bytes.** `VLLM_CPU_KVCACHE_SPACE` (integer GiB per rank) = `max(1, ceil(1.10 × 2 × layers × kv_heads/ranks × head_dim ×
  kv_dtype_bytes × context_cap / 2^30))`, or `settings.kv_cache_bytes` rounded up when set. The 10% headroom is this work
  package's choice (block rounding is not modelled; the CPU attention block size is a multiple of 32,
  `VL:vllm/v1/attention/backends/cpu_attn.py:64-65`, and `context_cap` is a multiple of 128). Unknown architecture facts refuse
  the real run. Check: V-VLLM-6.
- **No host wrapper.** No `numactl` for vLLM; `placement_wrapper` is `[]`. Stock vLLM's `init_cpu_memory_env` overrides it
  (engine-facts §11) and a wrapper cannot express two ranks.
- **The driver verifies its environment.** The harness passes every variable it sets also as `--expect-env NAME=VALUE`; the driver
  exits 2 if its own environment differs, if `OMP_PROC_BIND`/`OMP_PLACES` exist, or if the thread-bind string does not have one
  list of `--threads` CPUs per rank. Reason: the container runtime (`--cleanenv`, `--env`) is not verified to pass comma values
  intact (V-VLLM-5), and a silent fallback to `auto` binding would measure the wrong placement. The driver also exits 4 when the
  engine's executor is not `mp` or prefix caching is on.
- **Offline, no telemetry, no generation config.** `HF_HUB_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1`, `VLLM_DO_NOT_TRACK=1`,
  `generation_config="vllm"`; `HF_TOKEN` is never passed (rule 5).
- **Driver source.** The container runs the repository's `drivers/vllm_driver.py` (bound read-only, sha256 in `run.yaml`), not a
  copy in the build store. The build store holds the SIF (`build.json` program `image`) and `build-facts.json`.
  `driver.programs` names `vllm_driver.py`: `bench build vllm` (WP-3.6) must not require a built program of that name.
- **Timing details.** `t_submit` is read immediately before the first `__anext__` of `AsyncLLM.generate` (= before `add_request`);
  the garbage collector is off during a request; items without tokens get no stamp; a merged item gets one stamp and is counted
  per request and in total (never spread). Engine-core stamps and the frontend-minus-engine differences go to
  `engine_timestamps` (integer ns, `clock` labelled; same-host clock identity not verified).
- **KV dtype check.** `collect()` adds the problem `kv_dtype_mismatch` when `driver.json` `resolved.kv_dtype` (read from the
  engine's config after load) differs from the cell's `kv_dtype`; `null` is never a problem (ADR-009).
- **Patch hook for WP-3.4.** A patched variant calls `bench.engines.vllm_patch.build_mount(config: EngineConfig, work_dir: Path)
  -> bench.engines.vllm.PatchMount(binds, records)` for its mount and `run.yaml` `engine.patches` records. Until that module
  exists a real launch raises "patch not available yet (WP-3.4)". The adapter sets `BENCH_VLLM_MEMORY_NODES` itself.
- **Server mode** is kept small: `vllm serve` subprocess or `--server-url`, SSE parsing, an idle `/health` round-trip probe as the
  only transport figure.
*Consequences.* 2026-11-30. Nothing here is cluster-validated; V-VLLM-1, -3, -5, -6 are the checks.
*Amendment (R-1, review F11, 2026-12-01).* Brief §4.1 asks for an empty KV cache per request, and a prefix-cache hit
was only a note. A request whose output reports `num_cached_tokens > 0` is now written as observed (its
`prefix_cache_hit` note makes `prefix_cache_off` fail) and then ends the run with exit 4, the code this ADR already
gives to "prefix caching is on"; no new exit code, no contract change. An `enable_prefix_caching` the driver cannot read
from the engine config is a structured warning `prefix_caching_unverified` in `engine/driver.json` `resolved.warnings`
(a list of `{code, message, fields}`, empty when nothing was found) instead of a bare note; the run goes on.

### ADR-029 — `bench prepare`: revisions, snapshots, artifacts — **accepted** (WP-3.5 design; confirmed by the manager at review, 2026-11-30)

*Context.* ADR-008/Q-07 pin the model bases, ADR-010 fixes the TinyLlama.c Q8 treatment and ADR-026 fixes where
artifacts live and what `artifact.json` holds. They leave open how a null revision becomes a pin, what "complete
snapshot" means, what happens to an existing artifact, how the TinyLlama.c Q8 header is produced and where the
snapshot of the vLLM artifact lives.

*Decision.*
1. **Revision.** A non-null `revision` in `configs/models/<key>.yaml` is used as is. A null one (8B, 1B: gated) makes
   `bench prepare` resolve `main`, print it and **fail**, unless `--record-revision` is given: then it writes the commit
   into the YAML (`revision`, `tokenizer.revision`, and every `source_revision: null` of an artifact whose
   `source_repo` is the model's own repository; the RedHatAI pins and all comments stay) and continues. The edit is a
   line-level text change, re-validated by loading the result, applied only after the tokenizer check passed, and left
   uncommitted for review (rule 7: prepare never commits). A refused tokenizer therefore never pins a revision.
2. **Credentials.** `HF_TOKEN` comes from the environment only. Repositories under `meta-llama/` are treated as gated
   (an assumption; every other repository in the configs is public): without a token `prepare` stops before any
   network call or directory creation with "needs HF_TOKEN". The token is passed to `huggingface_hub` only; conversion
   subprocesses run without it and with `HF_HUB_OFFLINE=1`; it is not logged and not written anywhere.
3. **Snapshot.** One download per `(repo, revision)` into the Hugging Face cache layout under `$BENCH_CACHE/hf`
   (`models--<org>--<name>/snapshots/<sha>`; TinyLlama.c's exporter derives the model name in the header from that
   path, `tools/export.py:553`). The listing of the pinned commit (`files_metadata`) is the reference: every file
   except `original/*` (Meta's consolidated `.pth` copy, which neither the converters nor vLLM read) must exist with the
   listed size, else `prepare` refuses naming the files. For vLLM entries the sha256 of each LFS file is also compared
   with the Hub's LFS id.
4. **Tokenizer.** Before the weights, `tokenizer.json` alone is fetched and its sha256 compared with
   `configs/workloads/manifests/*/index.json[model].tokenizer.json_sha256` for every stream that lists the model.
   A mismatch is refused (`TokenizerMismatch`) with both hashes; the message says that an official-vs-mirror
   difference is a finding to report and that the manifests are rebuilt by `bench.workloads`, not edited. A model
   absent from every index is a warning (`tokenizer_unverified`), not a refusal. The recorded
   `tokenizer_json_sha256` is the base model's; for the W8A8 snapshot a different own `tokenizer.json` is a warning
   (`tokenizer_differs`), since the benchmark feeds token ids.
5. **GGUF.** `convert_hf_to_gguf.py <snapshot> --outfile F --outtype f32|q8_0` from a llama.cpp tree given with
   `--llamacpp-source`, never through an F16/BF16 file and never `llama-quantize`. The tree's git HEAD must equal the pin
   of `configs/engines/llamacpp.yaml`; a tree without git metadata (a `git archive`) is accepted with a recorded
   `source_commit_unverified` warning. The output is opened with `gguf` when installed: FP32 must hold F32 tensors
   only, Q8 only F32 and Q8_0.
6. **TinyLlama.c.** FP32 = `tools/export.py <out> --hf <snapshot> --version 3` of a tree at the pin. Q8 =
   `tools/repack_q8.py <llama.cpp Q8_0 GGUF> <TinyLlama.c fp32 v3 file> <out>` (ADR-010). The repack takes the 256-byte
   header from the **TinyLlama.c FP32 export of the same snapshot** and changes exactly two fields (precision 0 → 1,
   group size 0 → 32), so RoPE scaling, epsilon, special-token ids and the name come from TinyLlama.c's own code, not from
   a second implementation. Consequence: `tinyllama q8` needs the `tinyllama fp32` and `llamacpp q8` artifacts (same
   `model_revision`) to exist first; `prepare` checks that before any network call. `artifact.json` records the sha256
   of both inputs (`derived_from`). Tied and untied embeddings are told apart by the header's shared-classifier flag and
   the presence of `output.weight` in the GGUF; a disagreement is an error.
7. **vLLM.** The artifact directory holds a real copy of the snapshot files (hard links to the cache blobs when on one
   filesystem, else copies; symlinks would break under a container bind mount) in `snapshot/`; `files` has one entry per
   file keyed by its relative path, `snapshot_dir` is `snapshot`. FP32 = the model's pinned snapshot; Q8 = the
   `source_repo@source_revision` of the model config (RedHatAI W8A8), with `base_revision: unstated` as configured. The
   base model's revision is still resolved and pinned for Q8 (results-format §7.1: `model.revision` is never null).
8. **Existing artifacts.** Never overwritten (rule 4). If `artifact.json` exists, every listed file is re-hashed and the
   checkpoint fields and `model_revision` compared with what would be prepared: identical → `up-to-date`, nothing runs;
   otherwise (or a directory without `artifact.json`) → refuse, listing the differences; `--move-aside` renames the
   directory to `<family>.<UTC stamp>` (never deleted) and prepares a new one.
9. **No partial artifacts.** Everything is built in `<checkpoint>/.<family>.partial-<stamp>/` and renamed to
   `<family>/` once `artifact.json` is written; on any failure that staging directory (ours, never a result) is removed.
   The conversion log `prepare.log` stays in the artifact directory, not listed in `files`.
10. **`artifact.json` beyond ADR-026.** Top level: the §7.1 checkpoint fields (`artifact`, `weight_format`, `group_size`,
    `scale_dtype`, `scale_storage_dtype`, `activation_format`, `lm_head_format`, `embedding_format`, `source_repo`,
    `source_revision`, `base_revision`, `derived_by`, `notes`) copied from the model config, `hf_id`, `tools` (script
    sha256, commit, pin, outtype), `warnings` (objects `{code, message, fields}` as in results-format §4.1), and per family
    `gguf_tensor_types` (llamacpp) / `derived_from` (tinyllama q8) / `snapshot_dir` (vllm). Readers that follow ADR-026
    ignore the extra fields.
11. **Optional dependencies.** `pip install -e '.[prepare]'` (`gguf`, `numpy`), included in `dev`. The converters need
    `torch` and `transformers` in the interpreter given with `--python`; they are not dependencies of this package.

*Not verified.* The `meta-llama/*` repositories were not downloaded (no `HF_TOKEN` here): the official `tokenizer.json`
hash against the mirror hash, the real converters on real weights and the Q/K row-order match between
`tools/export.py` and the GGUF converter (argued from `export.py:563-571,588-591` and `conversion/llama.py:35`, not run) are
VALIDATION V-PREP-2 and V-TL-2 (R-13, R-07). `meta-llama/` being the only gated namespace is an assumption.

*Consequences.* One command per model and checkpoint class; the YAML diff of a first preparation is the single place
where an official revision enters the repository; a re-run is cheap to reason about (skip, refuse or move aside).

### ADR-030 — Native adapters and `bench build` details — **accepted** (WP-3.6; confirmed by the manager at review, 2026-11-30)

*Context.* ADR-005, ADR-006, ADR-011 and ADR-026 leave open how the harness addresses the two native drivers and what
exactly `bench build` hands the build scripts and expects back.

*Decision.*
1. **llama.cpp driver options.** After the common arguments the adapter always passes `--flash-attn on|off|auto`,
   `--cache-type-k T`, `--cache-type-v T` (same dtype, ADR-009), `--load-mode M`, `--repack 0|1`, and
   `--prefill-ubatch N` when set. The names are llama.cpp's short options spelled long; WP-3.2 implements them.
   The process is wrapped in `numactl --physcpubind=<list> --membind|--interleave=<nodes>` from `placement.py`; no
   `OMP_*` or other environment.
2. **TinyLlama.c is wrapped in `numactl --physcpubind=<list>` only.** The engine takes the socket and its worker CPUs
   from the process's allowed CPUs and binds and verifies its own memory (`TinyLlama.c@c5c73e3:docs/architecture.md:64,
   158-162,191`, `docs/configuration.md:92,138-141`), so no memory policy is added. The adapter derives `LLAMA_SOCKETS`
   (placement), `LLAMA_PLACEMENT` (`hbm` tier → `hbm-only`, `ddr` tier → `ddr`), `LLAMA_PLACEMENT_STRICT`
   (`placement_strict`; `hbm-only` refuses `0`), `LLAMA_KERNELS` and, when set, `LLAMA_PREFILL_BATCH`. It does not set
   `LLAMA_BENCH_PREWARM_SECONDS` (CLI `--benchmark` only, C10) or `LLAMA_THREADS` (the driver receives `--threads`).
   An engine config `env` may not set the derived five.
3. **`bench build` calls** `bash scripts/build-<family>.sh --source DIR --out DIR` (image engines: `--image REF@DIGEST
   --out DIR`; the digest must be the pin's). Programs are looked up as `<out>/<name>`, `<out>/bin/<name>`, or the
   relative path in the optional `programs` object of `build-facts.json`; image engines add `image` (`image` or
   `image.sif`). A Python driver that is its own source (`driver.source` has the program's name) is copied from the
   repository when the script leaves none (`origin: repo-driver-source`). `build.json` nests the §7.1 block as `build`
   (without `binary_sha256`, which depends on the cell's program); the adapter's `build_block(cell)` adds it. Source:
   `git archive <commit>` of `--source-repo`, or of the cache clone made by the explicit `--clone` (the only network
   access). Staging lives in `.staging-*` under the build root; a failed build keeps it and installs nothing; a success
   removes it and moves a previous build of the same key to `<key>.<UTC stamp>` (`-2`, `-3` on a clash).

*Consequences.* WP-3.1, WP-3.2 and WP-3.3 scripts are checked against item 3; WP-3.2 against item 1. `store.py` still
writes `engine.build: null` and the `build_not_recorded` warning; wiring `Engine.describe()["build"]` and
`Engine.build_block()` into `run.yaml` is a small store change for the manager or WP-5.x. 2026-11-30.

### ADR-031 — Monitor interface — **accepted** (manager decision, before Phase 4)

*Context.* Lucian asked for Phase 4 in parallel with Phase 3 and lifted the parallel-WP cap from 4 to 7 for it
(2026-11-30). WP-4.1, WP-4.2 and WP-4.3 all need the same lifecycle hooks in the harness; three agents editing
`bench.store.execute_cell` at once would conflict.

*Decision.* `src/bench/monitor/__init__.py` (manager-owned) defines `Monitor` (`start(ctx)`, `on_process(pid)`,
`on_ready(k, group)` before `go k`, `stop() -> MonitorResult`), `MonitorContext` and `MonitorResult`. Each Phase 4 WP
delivers standalone monitors that follow it and never edits `store.py`; the manager wires them into `execute_cell` after
the three merge (one integration change, logged). Time stamps that are sliced by markers use CLOCK_MONOTONIC ns, the
drivers' clock (ADR-003). Missing permissions, files or events give `None` plus a warning (brief §4.5). ADR numbers
027–030 are reserved for the Phase 3 WPs and 032–034 for WP-4.1–4.3.

### ADR-032 — perf groups, switching and slicing — **accepted** (WP-4.1 design, to be confirmed by the manager)

*Context.* Brief §4.5 and ADR-016 need per-request perf groups switched at the control-pipe boundary, no
multiplexing, an idle baseline and per-phase slicing. The prior art (`TL@6647545:scripts/lib/xengine-common.sh`,
`tools/xengine_summary.py`, `tools/xengine_cell.py`) ran one perf process per engine process, wrote it with `-o`, and
lined the clock up at process exit with ≈ 0.1 s uncertainty. Code: `src/bench/monitor/perf.py`,
`src/bench/monitor/markers.py`.

*Decision.*
- **Groups.** MEM and COMPUTE keep the prior-art strings verbatim (`xengine-common.sh:39-40`; asserted by a test) and
  add the brief's missing events: CAS writes (`umask=0xf0`, same revision, `concurrent-tiers.sbatch:165`) to MEM and
  `cache-misses` (LLC misses: perf's generic event, Intel architectural "LLC Misses" 0x2E/0x41) to COMPUTE. The RAPL
  events stay in both groups as in the prior art. They are a cross-check of WP-4.2's powercap series; which one fills
  `phases.*.energy_*` is the manager's call (`power.source`). `AMX_OPS_RETIRED.*` is never requested.
- **Resolution at start.** Aliases are checked against `perf list --details`, raw `pmu/event=…/` strings against
  `/sys/bus/event_source/devices` (`uncore_imc` matches `uncore_imc_<n>`). Each group is then opened once with
  `perf stat -a -x, -e <group> -- true`. A refused group is retried event by event, and `<not supported>` marks an
  event unavailable. The prefix is plain `perf` first, then `sudo -n`; if both work, the one that opens more events
  wins. A missing event is left out of the command, and its fields are `null` with `event_unavailable` and the reason.
  The `EXE.AMX_BUSY` encoding from `perf list --details` is recorded and compared with event 0xB7, umask 0x02 (the
  earlier cluster calibration; a mismatch warns). The raw fallback `cpu/event=0xb7,umask=0x02,name=amx_busy/` is
  used only on a Xeon Max whose perf lacks the alias, and it is labelled `event_fallback`.
- **One perf process per request.** `on_process(pid)` starts `load_group` (MEM) for the load window. `on_ready(k, g)`
  stops the running process, then starts `[sudo -n] perf stat -a --per-socket -I <interval_ms> -x, -e <g>` (no
  workload, stopped by SIGINT that sudo relays). It returns only after perf's first interval row has arrived, so
  counting runs before `go k` (`perf_start_unconfirmed` / `perf_start_failed` otherwise). Before a stop it waits
  until a row whose end is provably after the call has arrived, because perf drops the trailing partial interval on
  SIGINT (`perf_tail_uncovered` otherwise). Cost: up to about two intervals of harness wait per measured request,
  outside every timed window. A process that ignores SIGINT is killed with `perf_stop_timeout`; with sudo a root
  perf may survive, and the warning says so.
- **Clock.** perf's CSV is read from its stderr pipe and each line is stamped on arrival with CLOCK_MONOTONIC.
  Counting start `t0` = min over rows of (arrival − stamp). That is an upper bound tight to the reader latency, and
  at least the spawn time. `skew_ns = t0 − spawn` is recorded per session. `summary.perf.alignment` gives the method
  (`row_arrival`, or `spawn` without arrival times) and the largest skew.
- **Per socket.** `--per-socket` for every event. perf merges the boxes of one uncore PMU per socket (no
  `--no-merge`), so each socket gets one row per event. `S<n>` is the physical package id, the topology's socket id.
  Sockets come from `Topology.sockets`. A topology socket without rows gets `null` and `socket_missing`. Totals are
  sums over sockets and `null` if any socket is `null`.
- **Windows and slicing** (`markers.py`): `load [load_start, load_end]`, and per request `idle [previous decode_end
  or prewarm_end, request_start]` (the control-pipe wait; not the campaign idle baseline), `prefill [prefill_start,
  first_token]`, `decode [first_token, decode_end]`. Intervals are prorated by overlap at both edges (prior-art
  rule). Nothing is extrapolated: a partly covered window keeps the covered sum plus `cover` and
  `perf_partial_cover`. `<not counted>` is never a zero. Byte factors are named constants with sources
  (`DDR_CAS_BYTES` 64, `HBM_CAS_BYTES` 32, `UPI_FLIT_BYTES` 64/9 unverified), overridable by the run's
  `calibration`. `ghz_effective` needs `calibration.ref_ghz` and is `null` without it. Bytes are rounded to whole
  bytes after prorating. Malformed marker lines are skipped with `marker_malformed` and their line number.
- **Files** under the monitor's `output_dir` (= `run_dir/perf`): `<group>.csv.gz` (results-format §7.6),
  `<group>-<k>.raw.txt.gz` (unmodified perf output), `mem-load.raw.txt.gz` for the load session, and
  **`windows.json`** (per-window derived values with warnings). `windows.json` is not in results-format 1.0. Load-session
  rows have an empty `request_index`, and so do idle-baseline rows; §7.6 types the column `int`. Both points need a
  results-format note (manager). Files are opened exclusively and never overwritten.
- **Idle baseline.** `record_idle_baseline` runs each group in turn, `-I 1000 -- sleep 10` (prior art `:228`, here
  for both groups). It writes `perf-<group>.csv.gz` and `perf-<group>.raw.txt.gz` (§6.3) and returns whole-window
  values per socket. `python -m bench.monitor.perf probe|idle` is the day-one entry point (R-02) until `bench check`
  wires it.
- **Warnings.** `MonitorResult.warnings` is `tuple[str]` (ADR-031), so each is `"<code>: <message> [fields]"`. The
  structured §4.1 objects are in `summary["perf"]["warnings"]` and `PerfMonitor.warning_records`.

*Consequences.* The store must create `run_dir/perf` as `output_dir`, call `on_process` right after launch, and run
the probe (`probe_perf`) before it builds the driver command so that `perf_cycle` can be `[none]` when perf is
unavailable (results-format §7.1). WP-5.1 aggregates `windows.json` (or re-slices the CSVs with `markers.py`) into
`phases` Stats. WP-5.2 reads `amx_busy_cycles` per window and `min_running_pct`. Unverified on the cluster: V-PERF-1
to V-PERF-8, V-AMX-1. 2026-11-30.

*Amendment (R-3, review F6, F12, F13, 2026-12-01).* (1) A partly covered window is `null` for that event, no longer
the covered sum: the warning (`perf_partial_cover`, or `event_not_counted` when part of the window is `<not counted>`)
names the field and the cover fraction (F13, brief §4.5 "never an estimate"); the 0.999 tolerance is gone (stamps are
integer ns, the arithmetic is exact). (2) A `<not counted>` row keeps its printed `running_pct` in the series but is
left out of `min_running_pct` (per window and in `summary.perf`), and `PerfMonitor` adds one `event_not_counted`
warning per group and event naming the requests (F12). (3) `derive_window(..., others=windows)` reports per event a
`shared_fraction` (part of the value from intervals that also overlap another phase window; per socket and total) and
the warnings `window_shared_interval` and `window_below_resolution` (window shorter than the longest overlapping
interval); `Slice` gains `shared_value`, `exclusive_value`, `longest_interval_ns` (F6). No threshold: values are kept.

### ADR-033 — RAPL and process monitors — **accepted** (WP-4.2)

*Context.* ADR-031 fixes the monitor lifecycle; brief §4.4/§4.5 and results-format §7.5/§7.7 fix the outputs. Open points were
sampling, wrap handling, window arithmetic, the idle baseline and what the process monitor may claim.

*Decision.*
- **RAPL domains** come from the powercap tree by reading each `name` file: `intel-rapl:<N>` named `package-<id>` is socket `<id>`
  (the kernel physical package id, the number `bench.topology` uses as `socket`); its sub-zone named `dram` is that socket's DRAM.
  `psys`, `core`, `uncore` and the `intel-rapl-mmio:*` duplicates are ignored. A socket without a DRAM zone still gets `dram`
  rows with empty `energy_j` plus a `rapl_domain_missing` warning. HBM is not in `dram` (recorded in `summary.power.notes`).
- **Series** `power.csv.gz`: one row per interval, socket and domain, columns exactly as results-format §7.7, CLOCK_MONOTONIC ns.
  A decrease of `energy_uj` is one wrap, unwrapped with `max_energy_range_uj`; without that file it is `null` plus a warning;
  two wraps within one interval are undetectable (needs minutes at server power) and are documented, not guarded against.
  A file that cannot be read gives `null` for the intervals that touch it and one warning naming the file.
- **Windows** (phase windows from `markers.jsonl`): linear proration of partially covered intervals (constant power inside an
  interval). A window that is not fully covered by samples, or touches a `null` interval, is `null` with a reason; a partial
  sum is never returned. Average watts = joules / window length.
- **Idle baseline**: `measure_idle_baseline` needs >= 10 s (raises below), writes the same `power.csv.gz` structure and returns
  mean watts per socket and domain (total joules / total time). Idle-subtracted values are `energy - idle_w x duration`
  and are `None` with `net_reason` when the baseline is missing or has a null interval for that socket and domain. Negative net
  values are reported as they are, not clamped.
- **Process monitor**: psutil walk of the driver's descendants; sampling period `max(interval_ms, 500)` ms to keep the cost low
  next to the engine; `peak_rss_bytes` is the largest *sampled* sum over the tree (shared pages counted per process);
  per-process peaks also use `VmHWM` when readable, and their sum is reported separately as an upper bound.
  Extra file `process.csv.gz` (`t_ns, pid, rss_bytes`) is not in results-format and needs a row there. `rss_by_node_bytes`
  is produced by the placement monitor (WP-4.3), not here.
- Both monitors sample on a daemon thread with drift-free deadlines, take one sample at start and one at stop, and never let
  an exception in the loop kill the run.

*Consequences.* Local macOS runs give `power.available = false` and no `power.csv.gz`. The store sets
`summary.power.idle_baseline`; `summary.peak_rss_bytes` comes from `ProcessMonitor`'s `summary`; phase fields
(`energy_pkg_j`, `power_pkg_w`, `j_per_*_token[_net]`, results-format §8.3) are computed by WP-5.x from `PowerSeries`.

*Amendment (R-3, review F6, F7, 2026-12-01).* `PowerSeries.window_attribution` gives the joules of a window that come
from intervals shared with another phase window, and the longest interval, for `shared_fraction` and
`window_below_resolution`. `PowerSeries` also carries perf's RAPL rows when `bench.metrics` falls back to them
(ADR-037 amendment); the window arithmetic (full cover or `null`) is the same for both sources.

### ADR-034 — Placement evidence monitor (WP-4.3) — **accepted** (local tests only; cluster check pending)

*Context.* Brief §4.4/§4.6: the requested placement must match the measured one. `stop()` runs after the driver exited,
when `/proc/<pid>/numa_maps` is gone, so the end-of-run snapshot must be taken while the process is alive. ADR-031's
hooks give `on_ready(k)` only.

*Decision.* `bench.monitor.placement.PlacementMonitor` (`name = "placement"`), a standalone ADR-031 monitor.
- **Processes.** The driver pid (`on_process`) and every descendant, re-discovered at each snapshot from the parent pids in
  `/proc/*/stat`. Role: `main` for the driver pid; `rank-<r>` for a descendant whose `Cpus_allowed_list` lies inside
  exactly one rank's CPUs (multi-rank placements only) or that the harness named with `assign_rank(pid, r)`; otherwise
  `child`. A `child` is compared with the union of all ranks' memory nodes, so with several ranks a worker on another
  rank's node is only detected if its rank is known: warning `rank_attribution_unverified` says so. With a single rank
  (llama.cpp, TinyLlama.c, vLLM TP=1) every process is compared with that rank's nodes.
- **Moments.** `after_load` = the first `on_ready` (drivers/README.md §2-3: `ready 0` comes after load and prewarm, so
  weights, KV cache and stacks are resident). `after_run`, in order of preference: `on_done(n)` (optional extra hook,
  not in the ADR-031 protocol: the harness calls it when `done n` arrives and the driver has not exited; the only moment
  that covers the last request), else the last `on_ready` (`k = W+R-1`, before the last request; the gap is the last
  request's KV pages, recorded in `request_index`), else one attempt in `stop()`. If none succeeds, `measured.after_run` is
  `null` with the warning `placement_after_run_missing`. A snapshot reads `numa_maps` and `numastat -p` of each process
  (numa_maps of a 100 GB process can take seconds; both moments lie outside every timed window).
- **Numbers.** Bytes per node come from `numa_maps` (pages x `kernelpagesize_kB`; per kind anon/file/heap/stack, hugetlb
  in `huge`, a subset); `numastat -p` (MiB with two decimals, so about 5 KiB resolution) is stored and is the fallback
  basis only when numa_maps is unreadable (`basis` says which). Per-policy bytes (`bind`, `interleave`, `default`) are
  kept as evidence. Tier: a node with cores is `ddr`; a memory-only node of a Flat-mode machine is `hbm` (ADR-018); no
  `hbm` in Cache mode; unknown topology gives `null`. Socket: `Topology.socket_of_node`.
- **Check inputs, no threshold.** Per process and total: `bytes_total`, `bytes_on_requested_nodes`,
  `share_on_requested_nodes`, `bytes_on_requested_tier`, `share_on_requested_tier`, `bytes_on_other_nodes_by_tier`,
  `bytes_on_cpu_nodes` and `landing` (dominant tier and node, share on the cores' own nodes: the stock-vLLM signature of
  ADR-007). Each process is compared with its own rank's nodes; the total is the sum of those. `variant_detected` is
  `null`: WP-5.2 derives it from `landing` and the engine variant.
- **Engine report.** Files matching `engine_report_paths` (default `engine/placement_report.json`,
  `engine/*placement*`; a parameter, the TinyLlama.c file name is not yet documented by WP-3.1) are listed in
  `engine_reports`; JSON up to 256 KiB is also embedded in `engine_reports_parsed`. `expect_engine_report=True` (the store
  sets it for TinyLlama.c) turns a missing report into `placement_report_unavailable`.
- **No /proc (macOS):** every field `null`, warnings `numa_maps_unavailable`, `topology_not_provable`,
  `placement_unavailable`. Vanished pid: `process_vanished`; unreadable: `numa_maps_permission_denied`.
- Raw text is kept in `placement/numa_maps-<moment>-<when>-<pid>.txt.gz` and `placement/numastat-<moment>-<when>-<pid>.txt`;
  `placement.json` follows results-format §7.8 plus additive fields.
*Why not a sampler thread.* It would catch the process alive at the end, but adds a thread that reads large `numa_maps`
files while requests run, which can disturb timing; the `on_done` hook gives the same moment outside the timed window.

*Amendment (2026-11-30): `bye` after `done n` (driver contract 1.1).* With contract 1.0 a driver wrote `done n` and
exited at once, so on Linux the `on_done` snapshot could lose the race with the exit (`numa_maps` of a large process
takes seconds) and `after_run` fell back to the last `on_ready` with `process_vanished` (STATUS, follow-up (a) of
I-2). Now, after `done n`, the driver blocks until it reads one line from the harness: `bye` or end of file lets it go
on (end of file is noted in `engine/driver.json` `notes`), any other line exits 5. `ControlPipe.serve` writes `bye`
only after the `on_done` callback (every monitor's `on_done`) has returned, then closes `to-driver`; when it raises (a
failing callback, or the existing whole-run `timeout_s` running out, checked again before `bye`) its `finally` closes
`to-driver`, which is end of file for the driver. So the wait never outlasts the harness and needs no timeout of its
own: no new timeout or number was introduced. Order in the driver: `done n` → wait → end anchor → `clock.json` →
`engine/driver.json` → exit; the end anchor stays the driver's real end, the engine stays loaded during the wait
(vLLM: `backend.close()` comes after it, so the worker processes are still there), and the wait lies after `t_done`
of the last request, outside every timed window. Without a control pipe nothing changes. Implemented once for both
native drivers in `drivers/common/bench.c` (`pipe_finish`), and in `drivers/vllm_driver.py` and
`src/bench/engines/fake_driver.py` (`Pipe.finish`). The trace files do not change, so `TRACE_SCHEMA_VERSION` stays
`1.0` and old runs stay valid; the contract version goes to 1.1 (`drivers/README.md` §7), recorded in
`engine/driver.json` `driver.contract` by every driver. A 1.1 driver with a 1.0 harness would wait until the harness
timeout: harness and drivers ship together. *Why not a driver-side timeout.* A driver cannot know how long a snapshot
takes; end of file already bounds the wait by the harness's own budget, as for `go k`. Cluster check: V-CTRL-1 (R-07).

### ADR-035 — vLLM HBM patch: file, applier, mount target, variant check — **accepted** (WP-3.4; cluster check pending)

*Context.* ADR-007 fixes the variants, `BENCH_VLLM_MEMORY_NODES` and the bind-mount method; ADR-028 fixes the hook
`bench.engines.vllm_patch.build_mount(config, work_dir) -> PatchMount`. Implementing it needed these choices
(`patches/README.md` has the details and hashes).
*Decision.*
- **One file.** Only `vllm/v1/worker/cpu_worker.py` of `v0.34.0` (`62d4bc3c`) is vendored (`patches/vendor/v0.34.0/`,
  with upstream's `LICENSE`; upstream has no `NOTICE`) and patched. `init_cpu_memory_env` (C++) is not touched: it already
  interleaves over a node list.
- **Rank index and checks.** The rank's list is picked by `local_rank`, the index vLLM uses for `VLLM_CPU_OMP_THREADS_BIND`
  (`VL:vllm/utils/ompmultiprocessing.py:78`); the number of lists must equal `parallel_config.local_world_size` (vLLM's
  own check of the thread list, `:164`); `data_parallel_size` must be 1; every node must be a visible memory node. Any
  violation or malformed value raises in the worker: `numa_set_membind` would only warn (`VL:csrc/cpu/utils.cpp:63-75`).
  Unset = stock, call for call.
- **Memory of a node set.** `determine_available_memory` and the auto-KV reservation use the sum over the rank's nodes,
  clamped once by the cgroup limit as `get_memory_node_info` clamps one node; one node = the stock call. The node named
  in its messages is the set.
- **Applier.** A strict pure-Python unified-diff applier (exact context at the header's line, no fuzz, no offset, one
  file) instead of `git apply`/`patch`: no binary needed on compute nodes and no silent offset. The vendored file's
  sha256 is checked before, the patched file's sha256 (`PATCHED_SHA256`) after; tests cross-check with `git apply`.
- **Mount target.** `IMAGE_CPU_WORKER = /opt/venv/lib/python3.12/site-packages/vllm/v1/worker/cpu_worker.py`, derived
  from the pin's `docker/Dockerfile.cpu:87,125,127,472-479`, **not verified** on the image (V-VLLM-8);
  `BENCH_VLLM_IMAGE_CPU_WORKER` overrides it without a code change. The patched file is written to
  `<engine_dir>/vllm-hbm-patch/cpu_worker.py` (never overwritten) and mounted read-only.
- **Variant check.** `detect_variant(requested ranks, per_process, *, min_share)` names `stock` (bytes on each rank's
  cores' nodes), `hbm-patched` (on its requested nodes) or `undetermined`, leaving out the `main` (driver) process.
  `min_share` has no default and must be in (0.5, 1] (above 0.5 the two disjoint signatures cannot both match); its value
  is chosen from R-09 data (V-VLLM-9). A `ddr` placement is always `undetermined` (same signature). WP-5.2 writes it to
  `placement.json` `variant_detected`.
*Consequences.* 2026-11-30. `tests/test_vllm_engine.py::test_real_launch_of_the_patched_variant_fails_until_wp_3_4`
no longer holds once the module exists and is replaced by the manager (WP-3.4 report). Nothing here is cluster-validated:
V-VLLM-2, V-VLLM-8, V-VLLM-9.
*Amendment (manager, 2026-11-30).* The adapter passes `--expect-module-sha256 vllm.v1.worker.cpu_worker=<applied_file_sha256>`; before loading, the driver hashes the file Python imports for that module and exits 2 on a mismatch (WP-3.4 open question 1). A wrong bind target can no longer run stock code under the patched label; `detect_variant` stays the memory-side check.


### ADR-036 — llama.cpp driver and build (WP-3.2) — **accepted** (manager, 2026-11-30) (local tests only; cluster check pending, V-LC-1, V-LC-3, V-LC-4)

*Context.* ADR-005 fixes a native llama.cpp driver on the extended batch API; ADR-030 fixes its engine options;
ADR-011 fixes placement; the core (`drivers/common`, ADR-027) asks the engine for `context == --context-cap` and calls
`prefill(pos = 0)` repeatedly during prewarm without `reset`. Some of the pin's behaviour does not fit these as written.
Citations are `llama.cpp@2924a0e:<path>:<line>`.

*Decision.*
- **Context padding.** llama.cpp rounds `n_ctx` up to a multiple of 256 (`src/llama-context.cpp:425`), so a cap of 128
  allocates 256 cells. The driver reports `context = --context-cap` to the core when the allocated `n_ctx` is the cap or
  exactly the cap rounded up to 256, and records `n_ctx_allocated`, `n_ctx_padded` and a note; any other value exits 4.
  No position beyond the cap is used. The KV memory of a padded cell is larger than the cap needs (recorded, not hidden;
  ADR-017 capacity estimates use the cap). `n_batch` is clamped by llama.cpp to the unpadded `n_ctx`
  (`src/llama-context.cpp:349`).
- **Batch API.** `llama_batch_ext_*` + `llama_process(LLAMA_PROCESS_TYPE_DECODE)` (ADR-005, C4), not the deprecated
  `llama_decode` (`include/llama.h:969-1017`). Prompt batches are built once at load from the manifest (chunks of
  `n_batch`, last-row logits on the last chunk) and reused; the decode batch is refilled in place. A prompt with an id
  outside the vocabulary is not prebuilt, so the core's own check gives exit 3.
- **KV reset and prewarm.** `llama_memory_clear(memory, false)` before each request, and before a prewarm pass that starts
  again at position 0 (positions must be consecutive per sequence); both are outside every timed window.
- **Engine options absent.** libllama's defaults (`src/llama-context.cpp:4410-4450`, `src/llama-model.cpp:3631-3649`):
  flash attention `auto`, KV `f16`/`f16`, load mode `auto`, extra buffer types on, `n_batch` 2048, `n_ubatch` 512. Each
  `resolved.requested` entry says whether the value came from an option or the default. The adapter always passes the
  first four, so the defaults matter only for hand-run drivers.
- **Resolved values from the log.** The API does not return the effective flash attention or load mode; the driver reads
  them from llama.cpp's log lines (`src/llama-context.cpp:707-726`, `src/llama-model.cpp:1869-1874`) and records `null`
  plus a note if a line is missing. The log goes to a buffer allocated before load (echoed to stderr during load only)
  and is written to `engine/llama.log` after the last request; buffer sizes are parsed from it.
- **Threads.** One ggml threadpool for single-token and batch work, `strict_cpu = true` with the process's allowed CPUs
  (`sched_getaffinity`) as the mask, so the placement chosen by the harness's `numactl` is the one ggml pins to. No
  `llama_numa_init`. More threads than allowed CPUs exits 2. Not on macOS (no cpumask, recorded).
- **Build.** `scripts/build-llamacpp.sh` builds the driver, `llama-bench` (ADR-005 cross-check) and `llama-simple` (the
  tests' greedy agreement check) with static libraries, `GGML_NATIVE=ON`, `GGML_OPENMP=OFF`, `GGML_BACKEND_DL=OFF`,
  `GGML_CPU_ALL_VARIANTS=OFF`. Cluster mode (default on Linux) refuses a compiler that is not GCC ≥ 14: a benchmark
  policy from ADR-002's consequences and V-LC-1, not a llama.cpp requirement; `--skip-compiler-check` overrides it with a
  warning. Local mode (default on macOS) is CPU only (Metal, BLAS, Accelerate off). AMX is detected from the CPU
  backend's own compile macros (`ggml/src/ggml-cpu/amx/amx.cpp:19`), not inferred from the host; `--require-amx` exits
  3 without them. TinyLlama.c and llama.cpp are never configured in one build tree (their Release flags differ).

*Consequences.* The driver's `context` equals the cap in every trace; the padded allocation is visible in
`driver.json`. llama-bench is built but never used for results. A real-model greedy check against llama.cpp's own tools
is not automated (it needs a byte-level prompt) and is part of R-07.
*Manager review (2026-11-30).* The core stays strict (`context == --context-cap`); the driver-side rule is accepted because the padding is llama.cpp's own (`src/llama-context.cpp:425`) and `n_ctx_allocated`/`n_ctx_padded` are recorded. The extra KV cells (cap rounded up to 256) are not in the ADR-017 capacity estimate; at most 255 cells, so it is noted, not modelled. `llama_batch_ext` + `llama_process` replaces the deprecated `llama_decode` per ADR-005.

### ADR-037 — Metric definitions the results format leaves open — **accepted** (manager, 2026-11-30) (WP-5.1)

*Context.* results-format §8 defines the metrics (brief §4.4, §4.5) but leaves some choices open: the percentile method,
the first-k default, how depth buckets and missing stamps are treated, what "nominal bytes" counts, the shape of
`calibration.roofline_gbps`, and which perf rows feed a window. Code: `src/bench/metrics.py`; hand-computed golden
fixtures: `tests/golden/`.
*Decision (proposed).*
- **Percentiles** (`itl_p50/p90/p99_s`): linear interpolation between closest ranks, Hyndman & Fan (1996) type 7
  (numpy's default `linear`). `itl_stdev_s` is the sample standard deviation (n − 1), like Stat (§4.3).
- **`itl_first_k` = 8.** No source gives a value (brief, format, ADRs, prior art searched). It is a **choice**: the
  steady part then exists for every ADR-015 decode shape with more than 9 output tokens. First-k needs at least k gaps,
  steady more than k; otherwise `null` + `not_applicable`. To be revisited with cluster data (V-MET-2).
- **`depth_bucket_tokens` = 256**, brief §4.4 ("for example every 256 positions"). Buckets are aligned to absolute
  context positions, `[b·256, (b+1)·256)`, `position_end` exclusive; the bucket of the prompt end holds prompt
  positions too, and `tokens` counts only decode tokens (`i ≥ 1`; token 0 comes from prefill). `tps` = tokens / sum
  of their gaps.
- **Output count.** `N = len(token_ids)` (what was generated). A different count from `output_tokens_requested` makes
  the run invalid (WP-5.2), not the metric undefined.
- **Missing and merged stamps.** A gap with a `null` stamp is left out of the `itl_*` family (`stamp_missing` says how
  many); a depth bucket with such a gap has `tps: null`. With fewer stamps than tokens (merged stream items, ADR-004)
  no gap is known: every gap metric and `decode_tps_by_depth` is `null` (`merged_stream_items`), while `ttft_s`,
  `decode_tps`, `e2e_s` keep their definitions (they use `t_first_token`, `t_done` and N only). Nothing is interpolated.
- **CV flag**: "above" is strictly greater than `cv_threshold`; a `null` CV is never above. `bench.metrics.cv_values`
  is the input of WP-5.2's `cv` check; WP-5.1 implements no check.
- **`nominal_bytes_per_token`** (decode only; prefill: `null` + `not_applicable`; per socket: `null`, the nominal is a
  whole-model quantity). Weights: the seven layer matrices (q, k, v, o from `heads·head_dim`, `kv_heads·head_dim`;
  gate, up, down from `intermediate`) in `weight_format`, plus `vocab × hidden` in `lm_head_format` (`embedding_format`
  when tied). Bytes per element: f32 4, f16/bf16 2 (format definitions); `q8_0` = `(group_size + bytes(scale))/group_size`
  with the artifact's `group_size` and `scale_storage_dtype` (else `scale_dtype`): 34/32 for llama.cpp
  (`LC:ggml/src/ggml-common.h:251-255`), 36/32 for TinyLlama.c's f32 scales (ADR-010). Any other format, e.g.
  `int8-w8a8-per-channel` whose scale dtype is not verified, gives `null` + `nominal_unknown`. Norm vectors are **not
  counted** (their storage dtype is not recorded per artifact): for 8B Q8_0 the result is the prior-art 7 974 764 544 B
  (X8:207) minus the f32 norms, 1 064 960 B (0.013%); a test pins it. KV: `2·layers·kv_heads·head_dim·bytes(kv_dtype)`
  × `(prompt_tokens + output_tokens/2)`, the mean context length over the decode steps. Planning estimates
  (`bench.estimate`, with assumed W8A8 scales and an empirical llama.cpp factor) are never used here.
- **`roofline_fraction`**: `calibration.roofline_gbps.value` is `{tier: GB/s per socket}` (results-format §7.1 says "per
  tier per socket" without a shape). Per socket: read GB/s of the placement's tier on that socket / roofline; total:
  total read GB/s of the tier / (roofline × `placement.sockets`). Unknown → `null` + `calibration_missing`.
- **Per-token phase fields**: prefill divides by `prompt_tokens`, decode by `N − 1` (§8.3); `load` has no per-token
  fields. `j_per_*_net` subtracts the idle power (campaign `idle/power.csv.gz`, mean W per socket and domain) × window
  (ADR-033); both package and DRAM must be known, per socket and in total (a total needs every socket).
- **Which rows feed a window.** A request window is sliced from that request's own perf rows (`request_index = k`),
  the load window from the rows without `request_index` (the load session), so a late row of the previous session can
  never leak in. Slicing and derivation are `markers.derive_window` (ADR-032). Memory fields are Stats over `mem`
  requests, compute fields over `compute` requests, `duration_s`, power and `nominal_bytes_per_token` over all
  measured requests. Energy is powercap only; perf's RAPL events are not used (manager decision, STATUS I-2).
- **Warnings** (§4.1): one per (code, reason), listing every field path and the request indexes. Field paths:
  `requests.<request_index>.metrics.<name>`, `metrics.<name>`, `phases.<phase>.total.<name>`,
  `phases.<phase>.per_socket.<socket id>.<name>`. New codes: `stamp_missing`, `trace_invalid`, `zero_duration`,
  `merged_stream_items` (already a check name), `no_values`, `not_measured`, `nominal_unknown`, `derived_missing`,
  `calibration_missing`, `idle_baseline_unavailable`, `perf_series_unreadable`, plus those of `derive_window`.
*Consequences.* Each choice is local to `bench.metrics` and tested on hand-computed fixtures. The format text
(results-format §8, §7.1 `roofline_gbps`) should state the choices once Lucian reviews it (Q-10); until then this ADR is
the reference. V-MET-1 … V-MET-3. 2026-11-30.
*Manager review (2026-11-30).* `itl_first_k = 8` is a recorded choice, not a sourced fact: it is written in `summary.parameters` of every run and is to be revisited against real ITL curves (V-MET-2). The 256-position depth bucket follows brief §4.4. Leaving the norm vectors out of `nominal_bytes_per_token` (0.013 % of 8B Q8) and the null nominal for W8A8 (scale dtype not verified) are accepted.


*Amendment (R-3, review F6, F7, 2026-12-01).* **Energy source.** "Energy is powercap only" (STATUS I-2) is replaced by
a fallback: per phase, powercap when it gives package and DRAM of every socket for every window; else perf's RAPL rows
(`energy_pkg`, `energy_ram`, unit `Joules` only) when they do so for every request that ran perf; else whichever gives
any value, powercap first. `phases.<phase>.energy_source` (`powercap` | `perf` | `null`) names it; `energy_source_perf`
says why; nothing mixes sources. Idle subtraction uses the same source (`idle/perf-<group>.csv.gz` for perf; missing →
`null` `_net` with `idle_baseline_unavailable`). **Attribution.** `phases.<phase>.shared_fraction` (field → Stat;
`load`: field → value) for the counted and energy fields; `MetricsResult.amx_busy_cycles` adds
`decode_outside_prefill` whenever decode was measured. New codes: `window_shared_interval`,
`window_below_resolution`, `energy_source_perf`, `perf_energy_unit`. Not cluster-validated.

### ADR-038 — Validity checks and cross-engine agreement (WP-5.2) — **accepted** (manager, 2026-11-30) (local tests only; cluster check pending)

*Context.* Brief §4.6 and results-format §9 list the checks; three of them need numbers no source gives yet (the
placement threshold, "short" FP32 agreement, how exact "no multiplexing" is). Code: `src/bench/checks.py`.
*Decision.*
- **Pure functions.** `evaluate_run(run_dir, ...) -> CheckResult(checks, status, reasons, warnings)` reads `run.yaml`,
  `requests.jsonl`, `markers.jsonl`, `clock.json`, `placement.json`, `engine/driver.json` and takes what the store or
  WP-5.1 already holds as arguments (driver exit, `summary.perf`, per-phase `amx_busy_cycles`, the CVs, the size). It
  writes nothing. `index_status(result)` gives the `status` and `reasons` columns.
- **Unknown is skipped, with a warning.** A check that cannot be decided is `skipped` and adds a Warning that names
  it (`perf_unavailable`, `event_unavailable`, `placement_threshold_unset`, `placement_report_unavailable`,
  `trace_unavailable`, `run_yaml_unavailable`, `metrics_not_computed`, `cv_threshold_unset`, `not_applicable`). A
  missing `requests.jsonl`, `markers.jsonl`, `clock.json` or `run.yaml` is a `trace_valid` failure instead (a run
  without its trace or its resolved configuration is no evidence); an unknown driver exit is a `driver_exit` failure,
  as in the store.
- **Placement threshold.** `placement_threshold` is a parameter, unset by default: the check is then `skipped`
  (`placement_threshold_unset`) and the measured shares are the check's `value`. With a threshold it fails when any
  moment (`after_load`, `after_run`) is below it. It is chosen from R-09/R-08 data and recorded in an ADR.
- **Variant (vLLM).** `detect_variant` is reused with the same value as `min_share` (needs (0.5, 1]); without one,
  `variant_detection_unavailable`. A detected variant that differs from the label is a warning `variant_mismatch`
  (`variant_undetermined` when neither signature matches), not a failure. `CheckResult.variant_detected` carries it;
  writing it into `placement.json` would rewrite a file the monitor wrote, so the store decides where it goes.
- **AMX.** `amx_prefill` requires `amx_busy_cycles.prefill > 0` only where `run.yaml` `amx_expected.prefill` is true;
  `amx_unexpected` warns for any phase where it is false and the cycles are above 0. Both are `skipped` when perf or the
  event is unavailable.
- **Multiplexing.** Fails when `perf.min_running_pct < allowed_running_pct` (100, the spec's wording); the exactness
  is V-CHK-3.
- **Agreement.** `write_agreement` pairs every two `valid` runs (by `summary.json`) of different engine keys with the
  same model, checkpoint class, suite and shape, on the first measured request of each. A pair is identified by its
  two run ids in either order; existing pairs are never rewritten or duplicated; the header is written once; a file with
  another header is refused. FP32 divergence is `short_fp32_agreement` unless `short_fp32_before` is given (then only
  a divergence before that index); Q8 divergence is `diverged`.
*Consequences.* 2026-11-30. Not wired into the store: the manager calls it (WP-5.2 report). Nothing here is
cluster-validated: V-CHK-1 to V-CHK-4.
*Manager review (2026-11-30).* `run.yaml` `amx_expected` must be the adapter's refined value (`engine.amx_expected(plan)`, ADR-030), fixed in I-1. `variant_detected`/`variant_check` go into `summary.json` (I-3); `placement.json` stays as the monitor wrote it (rule 4). `variant_mismatch` stays a warning: in the harmful case (labelled patched, stock memory) `placement_match` already fails on the HBM share. Agreement keeps every cross-engine pair, including `vllm` vs `vllm-hbm`, whose tokens should be identical. The store keeps adding its `harness` check.
*Amendment (R-1, review F14, 2026-12-01).* Nothing on the run path enforced an AMX build (`bench build --require-amx` is
off by default) and without perf `amx_prefill` is `skipped`, so a Q8 cell on a non-AMX build was `valid`. New check
`amx_build`, registered after `amx_unexpected`: where `run.yaml` `amx_expected` is true for any phase it fails when the
recorded build facts in `run.yaml` `engine.build` say AMX was not compiled in (an `amx_compiled` fact at
`engine.build.amx_compiled` or `engine.build.options.amx_compiled` when present, else the `isa` sentence of
`scripts/build-tinyllama.sh`/`build-llamacpp.sh`, matched on fixed phrases that a test keeps in step with the
scripts); `skipped` with `build_amx_unknown` (vLLM image: `isa: null`) or `build_not_recorded`, and with
`not_applicable` for the fake engine; `pass` where no phase expects AMX. `engine.build` does not carry `amx_compiled`
today (`bench.build.build_block` copies only the §7.1 block); copying `options.amx_compiled` there would make the
structured fact the source instead of the sentence.

*Amendment (R-3, review F6, 2026-12-01).* `amx_unexpected` judges decode on `amx_busy_cycles.decode_outside_prefill`
when the caller gives it (bench.metrics does whenever decode was measured): only decode intervals that do not overlap
the request's prefill window count, and the detail says so with the value that includes the shared interval. Without
the key the old value is used and the detail says it includes intervals shared with prefill. A key that is `null`
while decode was measured means no such interval exists: the check is skipped (or notes it) with
`window_below_resolution`. `amx_prefill` is unchanged.

*Amendment (R-2, review F2 and F5, 2026-12-01).* `placement_threshold` is now an optional field of the campaign
protocol (`bench.config.Protocol`, null by default, (0, 1] when set), recorded in `run.yaml` `protocol` and passed by
the store to `evaluate_run`, which also falls back to `run.yaml` `protocol.placement_threshold`. Until ADR-042 (0.70, 2026-12-01) no shipped
campaign set it, and `placement_match` and the variant check stayed `skipped` with `placement_threshold_unset`; they still do
in a run without a campaign. `index.csv` has no column that
names skipped checks (only `warnings_count`), so the skip is visible there only as a warning count. New check
`prewarm` (after `request_count` in `CHECK_NAMES`): for real engines it fails when `prewarm_end - prewarm_start` in
`markers.jsonl` is below `run.yaml` `protocol.prewarm_seconds` (value: the measured seconds); `skipped` with
`not_applicable` for the fake engine and `trace_unavailable` when the two markers are not both present once. The brief's
30 s minimum stays the config-load warning. Local tests only (V-RUN-2, V-RUN-4).

### ADR-039 — Campaign runner (WP-6.1) — **accepted** (manager, 2026-11-30) (local tests only; cluster check pending)

*Context.* WP-6.2 writes the Slurm scripts against `bench campaign`; brief §4.2, §4.5, §5.4, results-format §5 and
§6.3 and ADR-017, ADR-022, ADR-024, ADR-032, ADR-033, ADR-038 fix what a campaign writes. Code:
`src/bench/campaign.py`, the lock in `src/bench/checks.py`.

*Decision.*
- **Interface.** `bench campaign NAME [--dry-run] [--only CELL_ID ...] [--list-cells] [--results-root DIR]
  [--topology FIXTURE_OR_PATH] [--no-idle] [--retry-invalid]`, as WP-6.2 was told, plus three additive options:
  `--campaign-id ID` (the campaign id and directory name of results-format §2, e.g. `2026-12-<cluster>-pilot`;
  default NAME, which is what `bench run --protocol-from` already uses; `adhoc` is refused), `--pending` (with
  `--list-cells`: leave out cells whose latest result makes a run unnecessary) and `--record-skips` (write the
  `skipped` rows and nothing else). `--only` takes several ids and is repeatable. Exit codes as `bench run`: 0 every
  selected cell valid, 1 a selected cell is invalid (run now, or kept invalid without `--retry-invalid`), 2 an error
  (a cell that could not start, a refused `campaign.yaml`, bad arguments).
- **Order.** Runnable cells ascend by the estimator's `total_s` (ties in matrix order, unknown estimates last); skipped
  cells follow. This is a scheduling choice: the cluster's QOS caps the nodes one user holds at once, so running short
  cells first lets more cells finish early. `--list-cells` prints `<cell_id>\t<seconds>` (whole seconds, or `?` when the
  estimate is unknown) in that order and nothing else; skipped cells are not listed. It is an estimate (±35%, ADR-024),
  not a measurement.
- **Two planning modes.** `--list-cells` and `--record-skips` plan like `bench plan`: budgets from the node profile
  (ADR-024), no placement check, because they run on a login node whose topology is not the compute nodes'; an explicit
  `--topology` switches to that topology's budgets and placement check. `--dry-run` and a real run use the topology of
  the machine (a real run refuses `--topology`; ADR-024: the real machine wins). A cell can therefore be listed and then
  skipped by the job that runs it; that job records the skip.
- **Skips.** Capacity skips are the planner's verdict (ADR-017), never decided here. A placement that cannot be
  resolved on the topology (ADR-022) skips the cell with the placement error's own reason. `index.csv` gets one
  `status: skipped` row per skipped cell, once, written under the campaign lock; `skip_reason` is `capacity` or
  `placement:<error reason>` (the full text is printed). The planner message stays in the console output only (§6.1 has
  one column). The cell gets no run directory.
- **Resume (rule 4).** State comes from `index.csv`. A cell with a `valid` row is not run again; a cell whose latest
  row is `invalid` runs again only with `--retry-invalid`, under a new run id (the old run directory and row stay); a
  `skipped` row does not block a cell the current machine can run. A run directory with a run id name but no
  `summary.json` (a killed job, or one still running on another node) is reported on stderr and never reused or removed.
  The runner starts no second process for a cell it believes is running: it cannot know.
- **`campaign.yaml` (§5).** Written once, atomically, under the campaign lock, by the first invocation that runs
  (not by `--dry-run`, `--list-cells`, `--record-skips`). Its identity is `key`, `tier`, `config` (matrix and protocol),
  `cells_planned`; an existing file that differs is refused with the differing fields, and is never rewritten (the
  check runs before the idle baseline, so a refusal costs no node time). Because it is written once, §5's "later
  updates append to notes and warnings" is not used, and `nodes` lists only the node that created it: every other node
  is recorded in each run's `run.yaml` and in its own idle baseline. `engines` holds the `run.yaml` engine block of the
  first cell of each engine key (build recorded there or `null` + `build_not_recorded`); `models` the model block;
  `manifests` the verified manifests of the (suite, model) pairs with their `tokenizer.json` hash. If the idle
  baseline of the creating node was not taken (`--no-idle`), `idle_baseline` is `null` with `idle_baseline_not_taken`.
- **Idle baseline (brief §4.5).** Before the first cell on a node, unless `--no-idle` or this node already has one:
  RAPL (`measure_idle_baseline`) then perf (`record_idle_baseline`, groups mem and compute), each for 10 s, no engine
  running. The duration is the brief's minimum (§4.5, `MIN_IDLE_SECONDS`) because the campaign protocol has no idle
  duration field. Files: `idle.yaml` (`schema_version`, `node`, `started_utc`, `duration_s`, `clock`, `warnings`, and
  additively `requested_s`), `summary.json`, `power.csv.gz`, `perf-<group>.csv.gz`, plus perf's `.raw.txt.gz`.
  `idle.yaml` is written last, so its presence means the recording is complete. `duration_s` is what was measured
  (the longer of the RAPL span and a perf window), `null` when nothing was; `clock` has the §7.4 anchors `start` and
  `end` taken around the whole recording. Mapping into `summary.json`: `per_socket[i]` = `{socket, package_w, dram_w}`
  from `IdleBaseline.summary()["idle_w"]` (sockets are those of RAPL plus the topology's; a socket without a value has
  `null` and a `rapl_unavailable` warning that names the fields); `power` = `{source, duration_s, notes}` from the RAPL
  summary; `perf` = `record_idle_baseline(...).summary["perf"]` unchanged (additive, not in §6.3); `warnings` = the
  RAPL strings and perf records as §4.1 objects. Without powercap or perf (the laptop) every value is `null` and the
  warnings say why.
- **Several nodes.** The first node's baseline is `idle/` (exactly §6.3, and what `store._idle_baseline` reads); a
  later node's is `idle/nodes/<hostname>/` with the same files. The recording is made in a hidden directory of the
  campaign and moved into place under the campaign lock, so two nodes starting together cannot interleave; if a baseline
  for the node appeared meanwhile the duplicate recording (never a result) is dropped. An `idle/` without `idle.yaml`
  is never touched: the runner stops and names `--no-idle`. **The store does not look in `idle/nodes/<hostname>/` yet:**
  a run on a second node gets `idle_baseline_unavailable` (it names the first node) until `_idle_baseline` tries that
  directory first (manager change, see the WP-6.1 report).
- **Agreement lock.** `write_agreement` holds an exclusive `flock` on the campaign directory around its whole
  read-then-append (`checks.campaign_lock`), so Slurm jobs finishing the same pair together append it once. The directory
  is the lock: no lock file appears in the results. `campaign.yaml`, idle installation and skip rows use the same lock;
  no code path holds it while a cell runs. A file system without `flock` support is logged and the call goes on
  unlocked. Whether the cluster's shared file system honours `flock` between nodes is not verified (V-CAMP-4).
- **Fake engine.** Rejected by the planner (ADR-022); the tests inject a plan through `campaign.run(planner=...)`.

*Consequences.* 2026-11-30. Local tests only (`tests/test_campaign.py`); V-CAMP-1 to V-CAMP-4 are cluster checks.

*Manager review (2026-11-30, I-4).* No path holds the campaign lock while a cell runs, so the store's own
`write_agreement` lock cannot deadlock against the runner (`flock` taken twice in one process blocks). The store now
owns the idle layout: `store.idle_dir_for` / `idle_node_dir_name` (moved from `campaign.py`), `_idle_baseline` uses
this node's directory (`idle/` or `idle/nodes/<hostname>/`) and the metrics read the same directory (V-CAMP-3). The
`index.csv` header race is closed without the lock (the runner's skip rows already append under it, and a second
`flock` from the store would block them): a new `index.csv` is created complete with its header by hard-linking a
temporary file into place; `FileExistsError` means another job won. A barrier test with 8 processes wrote 4 headers
before the fix and 1 after. Hard links on the cluster's shared file system are not verified (V-CAMP-4 covers it).
Open for Lucian with Q-10: `skip_reason` carries only `capacity`/`placement:<reason>` (no detail column in §6.1);
`idle/summary.json` adds `power` and `perf`, `idle.yaml` adds `requested_s`; `campaign.yaml` `nodes` lists only the
creating node.

*Amendment (R-2, review F3, F5, F16, 2026-12-01).* SIGTERM and SIGHUP take the `KeyboardInterrupt` path
(`store.Terminated`, a `KeyboardInterrupt` subclass; handlers installed by `bench` and by `execute_cell` in the main
thread): the driver and every descendant are killed (psutil; the driver shares the harness's process group, so there is
no group to signal), the monitors stop, the run is finalized `invalid` with the `harness` reason
`terminated: <SIGNAL>`, its index row is appended, the control-pipe directory is removed, and `bench` exits 128 + the
signal number. A signal that arrives during teardown or finalization is held and raised after the index row, so a run
whose driver had already finished keeps its own status. `bench campaign` stops after the terminated cell (`bench run`
after the terminated shape). A run directory without `summary.json` now means a SIGKILL (or a job still running).
`bench run --protocol-from` refuses `--warmup`, `--measured` and `--prewarm-seconds` (exit 2): such a run would count
as the campaign's cell. Dry runs (`bench run`, `bench campaign`) resolve the model artifact through the adapter's
`model_path` and the build program through the adapter's build lookup when the stores hold them; otherwise the
placeholder stays with a `# note:` line; `<results>` and `<control-pipe>` stay placeholders and say so once.
Local tests only (V-RUN-1, V-RUN-4, V-CAMP-5).

### ADR-040 — Slurm job shape, cluster env file and submission order (WP-6.2) — **accepted** (manager, 2026-11-30) (local tests only; cluster check pending)

*Context.* Cluster values (partition, account, QOS, paths, modules) must never enter the repository (rule 5), and two
lessons from 2026-09 (prior observations, not verified now) shape the scripts: `--exclusive` alone gave the task a
cgroup of one CPU, and the user's QOS capped how many nodes ran at once, so submission order decided what ran.

*Decision.*
- **One env file, loaded by `scripts/_env.sh`** (path only from `BENCH_CONFIG`, never guessed). The file is scanned
  as text before it is executed: a non-comment line with a `<placeholder>` or an `HF_TOKEN` assignment is refused, and
  only line numbers are printed. Slurm settings are `BENCH_SLURM_*` (partition, account, time limit, cpus-per-task, log
  dir required; QOS, node list, max concurrent optional) because `SLURM_*` names are Slurm's own inside a job. Modules
  are `BENCH_MODULES`, a space-separated list loaded with `module load` after name validation (replaces `eval`).
- **Resources only on the sbatch command line**, built by `slurm/submit-campaign.sh` from the env file; the `.sbatch`
  files carry only the shape (`--nodes=1 --ntasks=1 --exclusive`). `--cpus-per-task` is always explicit.
- **cpuset guard at job start** (`slurm/cpuset_guard.py`): the placement's `sockets` (placement config, via `bench plan
  --json`) times the physical cores per socket from topology discovery (`bench check --topology`) must be covered by
  `Cpus_allowed_list`; otherwise exit 2 before any run. No core count or NUMA id is written in the scripts.
- **Order and concurrency:** one job per cell in `--list-cells` order (shortest first). `--max-concurrent N` (or
  `BENCH_SLURM_MAX_CONCURRENT`) uses `--dependency=afterany:<job of cell K-N>` rather than a job array, so one cell is
  one script call, the order is kept, and a failed cell does not block the others.
- **Memory mode** is logged from discovery; refusing a Flat placement on a Cache node is `bench`'s job (placement
  resolution), not the script's.
- The old ISA-masking and attestation blocks of `benchmark.sbatch` are not carried over (INVENTORY).

*Consequences.* 2026-11-30. Local tests use a stub `bench` and a stub `sbatch`; nothing is cluster-validated
(V-SLURM-1..5, R-12). `BENCH_TEST_ALLOWED_CPUS` exists only to test the guard and is logged loudly. If `sbatch`
rejects a combination of options on the cluster, only `submit-campaign.sh` changes.

*Manager review (2026-11-30, I-4).* Run end to end with the real `bench campaign` (WP-6.1) on the example env filled
with test values and the `quadrant-flat` fixture: 8 runnable cells, one `sbatch` line each, shortest first, campaign id
forwarded, nothing written to the results root. Added at integration: `--list-cells --pending` (resubmitting continues
a campaign), `--record-skips` once before the first job (skipped cells never get a job), and `--campaign-id`
forwarded to every `bench` call and as an optional last argument of both `.sbatch` scripts. The cpuset guard asks for
every physical core of the placement's sockets; the resolver (`placement.py`) uses those cores minus the placement's
`reserve`, so the guard is stricter when `reserve` > 0. It is an early, logged refusal: the resolver itself refuses
CPUs outside `Cpus_allowed_list` (`cpus_not_allowed`), so a narrow cgroup cannot slip through either way.

*Amendment (R-2, review F3, F15, 2026-12-01).* Each job is named `bench-<campaign id>-<cell id>`; `submit-campaign.sh`
skips a cell whose name `squeue --me -h -t PENDING,CONFIGURING,RUNNING -o %j` lists (a real submission stops when
`squeue` is missing or fails; `--dry-run` prints which cells it would skip), so re-running it while jobs are queued or
running submits only the rest; `bench campaign --pending` is unchanged (index.csv only). The dependency chain of
`--max-concurrent` links submitted jobs only. A warning (never a failure) names each cell whose estimate × 1.35
(ADR-024) exceeds `BENCH_SLURM_TIME_LIMIT`, parsed in sbatch's forms `MM`, `MM:SS`, `HH:MM:SS`, `D-HH`, `D-HH:MM`,
`D-HH:MM:SS` (other values: one warning, no comparison). The optional `BENCH_SLURM_SIGNAL_GRACE` (seconds, no default;
a useful value depends on the site's KillWait, not verified) adds `--signal=B:TERM@<grace>`; the batch shell is `bench`
(run-cell.sbatch execs it), so it finalizes the cell in flight. Not verified: `--me` support, that `%j` prints names of
up to 6 + campaign id + 56 characters untruncated, that sbatch accepts `--signal=B:TERM@S` (V-SLURM-6).

### ADR-041 — Repository rules after `CLAUDE.md` — **accepted** (manager, 2026-12-01; Lucian: "remove the claude.md file since it's not needed anymore")

*Context.* `CLAUDE.md` held the standing rules for the refactor's agent sessions (brief §8, created in Phase 1). The
refactor is merged and Lucian removed the file. Code and docs cited its numbered rules; six of them have the same rule
in brief §12, one (site values) has no other home.
*Decision.* Citations point to brief §12: CLAUDE.md rule 1 → brief §12 rule 1 (never invent; unknown → `null` +
warning), 2 → rule 2 (local runs prove function), 3 → rule 5 (no hard-coded NUMA ids or core counts), 4 → rule 6
(never delete or overwrite a result), 6 → rule 7 (engines are not modified in their own repositories; patches in
`patches/`, requests in `docs/requests/`), and the secrets half of rule 5 → rule 4. The rest of rule 5 is this ADR's
rule: **no cluster connection details or site values in the repository** — hostnames, users, gateways, partitions,
accounts, paths of a site — in files, logs or committed results; cluster values live in the git-ignored
`configs/cluster/*.env` (ADR-040), `HF_TOKEN` comes only from the environment, `run.yaml` writes site roots as
`${NAME}` tokens and campaigns reach git only through `bench publish` (ADR-019 amendments). Rules 7 (work-package
paths) and 9 (commit conventions, never push) were rules for the refactor's sessions and end with it.
*Consequences.* The citations were repointed in one commit; no rule changed meaning. BRIEF and PLAN keep their text
(they record the plan, which created `CLAUDE.md`). Removal listed in `INVENTORY.md` §6.

### ADR-042 — `placement_threshold` = 0.70 — **accepted** (Lucian, 2026-12-01: "Yes, use 0.70")

*Context.* `placement_match` (brief §4.6) and the vLLM variant check (`detect_variant`, ADR-035) need one share: the
fraction of a run's resident memory that must lie on the requested tier. ADR-038 and its R-2 amendment left it
unset on purpose ("never invented") until cluster data existed. The first cluster day (V-CHK-2, V-VLLM-2, V-VLLM-9;
1B, fp32, `hbm-1s`, one rank, Quadrant-flat) gave: llama.cpp 0.999, TinyLlama.c 0.999, patched vLLM 0.797 (stock vLLM
0.0, all on DDR), and 1.0 for the DDR cells. `detect_variant` run on the real `placement.json` names the patched
variant for `min_share` up to 0.75 and stock up to 0.8; both only for values in (0.5, 0.75]. The patched vLLM's share is
diluted by the non-worker child processes (about 2 GB of 11.5 GB on the other socket's DDR); its worker alone is 97%.
*Decision.* `protocol.placement_threshold: 0.70` in `pilot`, `core` and `full`. It is both the share below which
`placement_match` fails and the `min_share` of `detect_variant`. At the time of the decision it sat 0.1 under the
lowest share seen (patched vLLM fp32, 0.797) and far under the 0.999 of the other engines, so a run whose memory really
missed the tier (stock vLLM in an HBM cell, 0.0) fails; the amendment below shows that the margin did not hold for the q8 cell. A run with no
campaign (`bench run` without `--protocol-from`) keeps `null`: the key stays optional and nothing is invented for
ad-hoc runs.
*Consequences.* `placement_match` is now `pass` or `fail` in campaign runs, and `placement_threshold_unset` and
`variant_detection_unavailable` disappear from them. A stock-vLLM cell on an HBM placement fails by design; the campaigns
use `vllm-hbm` there. The value rests on one data point (1B, one rank, no SNC4): recheck it with the 8B (R-08), a
two-rank placement and an SNC4 node, and amend this ADR when a value below 0.70 is measured on a healthy run. Whether
the auxiliary processes should be left out of the share (they hold about 2 GB on socket 1, R-21) is not decided.

*Amendment (first re-measurement under 0.70, 2026-12-01, same day).* Two pilot cells ran through Slurm on a flat node
with the threshold set. llama.cpp 1B q8 `hbm-1s`: `placement_match` pass (0.998). Patched vLLM 1B q8 `hbm-1s`:
**`placement_match` fail, share 0.665 (after load and after run), the run `invalid`, variant `undetermined`**. The
share is taken over every process of the tree: the worker holds 4.74 of its 5.01 GB on HBM (95%), and two auxiliary
child processes (1.12 and 0.88 GB) sit on the other socket's DDR, which is a large part of a 7.1 GB tree when the model
is small (W8A8 1B). The fp32 cell (11.5 GB tree) gave 0.797 and passes. So 0.70 is below what the 1B vLLM q8 cell
measures for reasons that are not a placement failure of the worker, and every 1B vLLM q8 pilot cell would be
`invalid` until the value or the way the share is taken changes. Options: (a) a lower value (0.60 passes both cells with
a margin of 0.065 on the lowest); (b) keep 0.70 and take the share over the worker processes only (the ranks'
processes; the auxiliary processes are what R-21 asks about), which needs the monitor or the check to tell the worker
from the helpers; (c) keep both and accept the 1B vLLM cells as `invalid`. Not decided; 0.70 stays in the campaigns until
Lucian decides. The 8B and 70B trees are dominated by the weights, so the dilution should shrink there (not measured).

*Amendment 2 (Lucian: "Fix measurement", 2026-12-01): option (b), the share is taken over the workers.* The
placement monitor keeps the totals over every process but computes the shares (`share_on_requested_tier`,
`share_on_requested_nodes`) over the **scored** processes: the engine's workers. An engine declares the `comm` prefixes of its
workers (`PlacementMonitor(worker_comms=...)`; the store passes `VLLM::Worker` for the vLLM family, from
`bench.engines.vllm.WORKER_COMMS`); every other process is listed with `scored: false`. With no names declared (llama.cpp,
TinyLlama.c, one process each) every process is scored; if names are declared and none is found, every process is scored and
the warning `placement_workers_not_found` says so. `placement.json` gains `scope`, `bytes_scored` and a per-process `scored`
(additive, pending Q-10). `detect_variant` leaves out a process with `scored: false`, so the variant check and
`placement_match` use the same processes. The value stays 0.70. Why names and not CPU affinity: on a two-socket placement the
free-floating helpers' allowed CPUs (all of them) equal the placement's, and llama.cpp's single process spans both sockets;
only the engine knows which processes are workers. Measured on a flat node during the same session: the vLLM worker is pinned
to one CPU while the frontend and `VLLM::EngineCore` are allowed on all 112, and the all-process share of the same cell was
nondeterministic (it failed at 0.665 and, minutes later, passed), because the helpers' memory lands on whichever socket they
float to. *Verified on hardware, same day (three pilot cells through `bench campaign`, 0.70, one flat node, 1B, `hbm-1s`):* patched vLLM
q8 `placement_match` **pass at 0.946** (it failed at 0.665 over all processes; workers 4.97 of 7.07 GB, helpers 1.12 and 0.88 GB
unscored), patched vLLM fp32 **pass at 0.971** (9.46 of 11.56 GB; was 0.797), llama.cpp q8 pass at 0.998 (`scope: all_processes`,
unchanged). Both vLLM cells report `variant_detected: hbm-patched` and no `variant_detection_unavailable`. Not verified: two-rank
and SNC4 placements; the 8B and 70B; vLLM versions that rename their workers (the warning would fire).


### ADR-043 — Measured roofline and reference clock come from a calibration file — **accepted** (Lucian: "Roofline calibration", 2026-12-02)

*Context.* `roofline_fraction` (memory bandwidth utilization, the standard efficiency metric of memory-bound decode) and
`ghz_effective` were `null` in every run since ADR-037, because `calibration.roofline_gbps` and `calibration.ref_ghz` had no
value: the only candidates were prior art from another repository (`docs/hardware.md` §8). hw-bench's own Flat campaigns
measure exactly the quantity this benchmark counts, the controller-counted read rate of one socket.
*Decision.* (1) A new file type `configs/calibration/<cpu type>.yaml` (`kind: node-calibration`) holds measured factors, each
with a source and a `requires` condition. `bench.calibration.resolve` picks the file by `match.cpu_model` against
`Topology.cpu_model`, applies a factor only where its conditions hold, and leaves the rest `null` with one
`calibration_missing` warning that names the reason. It does not touch the planning profile (`configs/nodes/`), which keeps
its estimator numbers (ADR-024). (2) `roofline_gbps` = `{hbm: 552.99, ddr: 261.38}` GB/s per socket: hw-bench
`flat-usweep-20261020T210357Z`, read kernel, socket 0, local memory, 56 threads, 8 GiB, `ctrl_bandwidth_gbs`
(controller bytes), median of 5 launches. **Counted, not useful, bytes**: the achieved rate in `roofline_fraction` is a CAS
count times the byte factors, so the ceiling must be the same quantity; the useful-byte ceilings (543.4 and 261.9) are
about 2% lower for HBM. It applies only in Flat mode (`hbm_mode: flat`): in Cache mode there is no HBM tier and the
ceiling depends on the working set. (3) `ref_ghz` = 1.9, read on a Flat node of the target type as the kernel's TSC rate
(`tsc: Detected 1900.000 MHz processor`); perf's `ref-cycles` counts at that rate.
*Consequences.* New runs on a Flat Xeon Max 9480 node carry `calibration.roofline_gbps` and `ref_ghz`; their phase fields
`roofline_fraction` and `ghz_effective` are non-null. Runs already written keep their `null`s (the calibration is recorded
in `run.yaml`, and `bench` does not rewrite finished runs). The ceiling is a full-socket (56-thread) figure, so a run on
fewer cores reads below 1 by construction. The kernels are hw-bench's: re-measure if the power limit, firmware or uncore
policy changes (hw-bench STREAMGAP E6 ties the HBM plateau to a power-limited uncore clock). Amended by ADR-046: the
roofline factor now requires `snc_per_socket: 1`. SNC is out of scope (Lucian,
2026-12-02): no node with SNC enabled is available, the ceilings are Quadrant (SNC1) values, and the file has no SNC
condition; add one and measure SNC4 ceilings if such a node appears. Not yet checked: two-socket runs of engines that span sockets (the
formula multiplies the per-socket ceiling by the placement's sockets; hw-bench's dual-socket rate was 0.984 to 1.017 times
the sum of the sockets alone on independent workers). First sanity check against the smoke campaign (16-token runs, not
results): decode of 8B q8 on `hbm-1s` reads 0.45 to 0.64 of the HBM ceiling across the three engines.

### ADR-044 — The `hybrid` placement tier (TinyLlama.c only) — **proposed** (work package A2, 2026-12-02; exploratory)

*Context.* TinyLlama.c can place one model over a socket's HBM and DDR at once (`LLAMA_PLACEMENT=hybrid`, split by layers
or, with `LLAMA_HYBRID_SPLIT=rows`, by matrix rows read concurrently; TL-config:143-168). No other engine can.
*Decision.* (1) Tier `hybrid` (`hybrid-1s`, `hybrid-2s`): CPUs as for every tier, `mem_nodes` = the DDR and paired HBM
nodes of the sockets, policy `engine` (no `numactl` memory policy); a node without HBM refuses it (`no_hbm_nodes`).
(2) An adapter refuses what its engine cannot run (`Engine.refusal`); the planner turns that into a skipped cell
(`placement:hybrid_unsupported` for llama.cpp and vLLM; `placement:rows_needs_hybrid`, `engine:rows_needs_q8` for the
labelled tuned variant `tinyllama-rows`). An unpatched engine config may carry a non-`stock` variant label (tuned
setting), a patched one never `stock` (ADR-007 unchanged). (3) `placement_match` is `skipped` with
`placement_match_hybrid` (no single requested tier; `share_on_requested_tier` is `null`, `bytes_by_tier` kept): the guard
is the engine's strict page verification. `roofline_fraction` is `null` with `roofline_hybrid`. (4) Capacity = HBM + DDR
per socket; the time estimate uses the DDR rates of the same family and socket count (no measured hybrid rate).
*Consequences.* Hybrid cells are planned and labelled; their placement is not cross-checked against the engine's planned
per-tier bytes by the harness (not done: it would need the engine report's `placement_plan` parsed per tier). Nothing is
cluster-validated.

### ADR-045 — A thread count per placement: `cores_per_socket` — **proposed** (work package q8-threads, 2026-12-03; exploratory)

*Context.* TinyLlama.c's team size is the CPU count of one socket of the resolved placement, and the resolver always kept
every physical core, so no campaign could vary it.
*Decision.* (1) An optional placement field `cores_per_socket` keeps the first N physical cores (lowest SMT sibling,
ascending CPU id) of each socket; more than the socket has is refused (`cores_per_socket_too_large`). The thread count
is part of the placement key, hence of the cell id (`hbm-1s-c14`). (2) The cores left out are reserved cores, so
`helper_cpu()` returns the first of them. (3) `summary.json` gains `threads` (requested and started per rank, totals)
and the check `thread_count` fails a TinyLlama.c cell whose started team differs from the requested one or whose size is
unknown. (4) The planner and estimator accept the field and scale nothing.
*Consequences.* A trimmed run is not a full-socket run: the roofline fraction (a full-socket ceiling) reads below 1 by
construction. Nothing is cluster-validated.

### ADR-046 — SNC4 rank units, the SNC4 pin and clustering-keyed calibration — **proposed** (SNC4 vs Quadrant campaign, 2026-12-09; exploratory)

*Context.* TinyLlama.c `feat/snc4-domains` runs one tensor-parallel rank per memory domain on a Flat/SNC4 node
(`LLAMA_TP_UNIT=domain`, `LLAMA_DOMAINS_PER_SOCKET`; 4 domains of 14 cores per socket) or keeps the whole-socket rank
(`LLAMA_TP_UNIT=socket`). The harness resolved one rank per socket only, so `--threads` (= `LLAMA_THREADS`, the team size
of a rank) was 56 where a domain rank allows 14, and `thread_count` could not tell one rank of 14 from four. The roofline
ceilings were Quadrant values with no SNC condition (ADR-043), and nothing in `bench` refused an SNC4 cell on a Quadrant
node or the reverse.
*Decision.* (1) Engine keys `tinyllama-snc4` and `tinyllama-snc4-rows` (as `tinyllama-rows`) pin
`feat/snc4-domains` `3391d465eeaaf4a6e2e912513365e138cdd0135b` (the head when the campaign was set up; not on origin then,
built from a bundle; it differs from `6848ca6`, first chosen, only in `tests/tools/test_tools.py`) with
`settings.tp_unit_knobs: true`. `tinyllama` and `tinyllama-rows` keep `b227bf5`; the driver builds unchanged at both pins.
(2) Placement fields `tp_unit` (`socket` | `domain`), `domains_per_socket` (required with `domain`, invalid otherwise) and
`snc_per_socket` (the CPU node count per socket the node must have, else `clustering_mismatch`); `tp_unit` excludes
`cores_per_socket` and reserved cores. A domain rank is one CPU node (the first D of the socket in node order, as the
engine takes them) with its physical cores, that node as DDR and the one HBM node paired with it by NUMA distance; a
missing, shared or tied pairing is refused (`hbm_pairing_ambiguous`), also for socket ranks of a placement with a rank
unit. The resolved record (`run.yaml` `placement.resolved`, `placement.json`) carries `tp_unit` and `domains_per_socket`
only when set. Thirteen `snc4-*` keys: `{hbm,ddr,hybrid}-{1s,2s}-{sock,dom}` (`dom` = 4 domains per socket, set
explicitly also on two sockets, where it is the engine's default) and the scaling arm `snc4-hbm-1s-dom-d2`. (3) For a
placement with a rank unit the TinyLlama.c adapter sets `LLAMA_TP_UNIT`, `LLAMA_DOMAINS_PER_SOCKET` (domain) and
`LLAMA_THREADS` (equal to `--threads`, which the driver accepts), expects `sockets x domains_per_socket` ranks, and refuses
an engine config without `tp_unit_knobs` (`engine:tp_unit_unsupported`, at command time: the planner's `refusal` does not
see the placement). Without a rank unit nothing changes: the Quadrant commands are pinned byte for byte by
`tests/test_quadrant_reference.py`, whose golden file was rendered before this change. (4) For those cells
`thread_count` also compares the engine's report (`engine/placement_report.json` `ranks`: count, per-rank `threads`,
`cpus`, `domain`, `bound_nodes` ⊆ the requested memory nodes and non-empty) and the driver's team count with the request,
and fails on any difference or a missing report; `summary.json` `threads` gains `tp_unit`, `started_ranks`,
`driver_teams`, `rank_layout`, `layout_problems` for them only. (5) A calibration `requires` may name `snc_per_socket`;
the Xeon Max `roofline_gbps` requires 1, so SNC4 runs get `null` with `calibration_missing` until SNC4 ceilings are
measured. (6) Campaigns `2026-12-snc4-quadrant` (46 cells, explore-q8's protocol and shapes) and
`2026-12-snc4-quadrant-r5` (the seven 8B decode 128x512 cells, q8-threads' protocol): one protocol per campaign file.
*Consequences.* SNC4 cells have their own cell ids (engine and placement keys) and must run under campaign ids of their
own (the idle baseline is per campaign id and node). The planner budgets and estimates per socket from the Quadrant node
profile and knows no per-domain HBM budget (16 GiB nodes): a cell it plans can still be refused by the engine. The harness
pairs HBM by SLIT, the engine from its own topology discovery; a disagreement fails `thread_count` (bound nodes), it is
not hidden. The perf uncore counts per socket are unchanged and unverified under the SNC4 BIOS. Nothing is
cluster-validated.

### ADR-047 — One TinyLlama.c pin — **proposed** (engine-pin pilot, 2026-12-22)

*Context.* The four `tinyllama*` configs carried two pins (`b227bf5`, `3391d46`), and a third (`a5e11a6`) existed on an
exploration branch, so two keys did not name one engine.
*Decision.* An engine config may say `pin: {same_as: <engine key>}` and takes that config's pin (same family, no
chains; refused otherwise). Every `tinyllama*` config refers to `tinyllama.yaml`, which pins
`4339eb0830af60ae7ca084a001534ba0aa900588` (`develop`; `3f0b606` until 2026-12-24, `8220edb` until 2026-12-23) until the engine freeze
names the final commit. `run.yaml` records the
resolved pin, never the reference. The keys stay, for the cell ids.
*Consequences.* Results of earlier campaigns used the earlier pins; their `run.yaml` says so. The build store holds one
build per key and commit, so a new pin needs a new `bench build` per key.

### ADR-048 — Spare cores, where the harness runs, and huge pages — **proposed** (engine-pin pilot, 2026-12-22)

*Context.* With every core of both sockets running an engine thread, decode had slow tokens in all three engines, and
the harness was suspected. Separately, TinyLlama.c socket ranks on SNC4 decoded 30-36 % faster with 4 KiB pages on a node
whose transparent huge pages are `[always]`; the other two engines interleave there as well.
*Decision.* (1) Placement field `reserve_cores_per_domain: N` leaves the N highest-numbered cores of every CPU node
free, so ranks stay equal for every engine and rank unit (Quadrant: 55 of 56 per socket; SNC4: 13 of 14 per domain, 52
per socket). The `-r1d` keys use it. (2) Placement field `thp: never` (the `-nothp` keys) starts the engine under
`src/bench/nothp.py` (`PR_SET_THP_DISABLE`, inherited over fork and exec), the outermost wrapper and the same one for
every engine. (3) The `sched` monitor records per request the run delay of the pinned engine threads and what ran beside
them; the process monitor records `AnonHugePages` and `THP_enabled` of the engine's processes (`huge_pages`).
(4) During a cell the harness pins its own threads and children (samplers, `perf stat`) to the reserved cores, else to
the socket the placement does not use, else nowhere (`harness_cpus`; recorded in `summary.json` `sched`). (5) The RSS
sampler no longer lists the node's processes during a request.
*Measured* (2026-12-23, TinyLlama.c `3f0b606`, 8B Q8 on HBM, one Quadrant and one SNC4 node, 63 runs each, R = 3, all valid; TinyLlama.c
as one rank per socket on Quadrant and one per memory domain on SNC4, the other two engines as one rank per socket).
Decode tok/s, medians, all cores / one spare core per CPU node:

| Node | Engine | 2S 128x128 | 1S 128x128 | 2S 8192x128 | 1S 8192x128 |
|---|---|---|---|---|---|
| Quadrant | TinyLlama.c | 96.41 / 94.16 | 53.29 / 52.58 | 85.41 / 83.65 | 47.54 / 47.04 |
| Quadrant | llama.cpp | 20.08 / 19.11 | 40.60 / 39.43 | 17.97 / 17.22 | 27.29 / 29.47 (ranges overlap) |
| SNC4 | TinyLlama.c | 116.04 / 114.21 | 66.16 / 64.37 | 102.80 / 101.26 | 58.57 / 56.58 |
| SNC4 | llama.cpp | 19.40 / 18.70 | 30.00 / 29.50 | 17.08 / 16.88 | 22.10 / 21.71 (ranges overlap) |

*Core rule (proposed).* TinyLlama.c and llama.cpp use every core (the plain placement keys); vLLM keeps one spare core per CPU node (the
`-r1d` keys), on both node modes and for one and two sockets. A spare core costs the first two decode speed in 15 of 16 cells (1.1 to 4.8 %);
the 16th has overlapping ranges. With every core of both sockets in use, vLLM's scheduler process shares a CPU with a worker: 37.9 against 61.4 tok/s
on Quadrant and 28.7 against 45.6 on SNC4 (n = 1, the 2026-12-22 smoke runs; not repeated here).
*Slow tokens.* The harness caused them. With the earlier process listing during a request, TinyLlama.c 2S 128x128 loses 4.4 % (Quadrant) and 4.7 %
(SNC4) of its decode time to 5 slow tokens per request, and all 45 samples fall on one; without it the median is 0 to 1 slow
tokens, and decode is 4.7 % faster on both nodes. Earlier two-socket TinyLlama.c results carry that cost.
*Limits.* The vLLM runs on SNC4 are one rank per socket, slower in decode than one per memory domain (`feat/flat-baselines`): not a baseline.
*Consequences.* A spare core is part of the placement key, hence of the cell id. The planner scales nothing for it.

### ADR-049 — TinyLlama.c Q8 settings, checked against the engine's report — **proposed** (engine-pin pilot, 2026-12-22)

*Context.* The engine is gaining a BF16-only K/V cache (`LLAMA_KV_DTYPE=bf16`) and a decode kernel on the packed weights
(`LLAMA_Q8_DECODE=packed`). Both concern W8A8 only: an FP32 engine refuses the first. The packed decode falls back to the
row-major weights with a log line, and the driver wrote `kv_dtype: f32` as a constant, so a run could be labelled with
settings it did not use.
*Decision.* (1) Typed settings instead of `env`: `kv_dtype.q8` accepts `bf16`; `q8_decode`, `hybrid_packed` and
`hybrid_weights_hbm_layers` are optional; the `-rows` keys leave them out. The adapter sets the variables for Q8 cells only,
the hybrid ones on the `hybrid` tier only. (2) The driver reports the K/V type and the decode weights the engine names
after load. CMake looks for the two functions in the engine's `kernels.h`, so the driver still builds from older pins;
there it reports `f32` (or null when the variable is set) and a null `q8_decode`. (3) `collect` compares them with what the
cell asked for: `kv_dtype_mismatch` and `q8_decode_mismatch` fail `trace_valid`. (4) ADR-009's "native" Q8 KV type of
TinyLlama.c becomes the setting's value, ADR-012's decode phase expects AMX when it is `bf16`.
*Consequences.* The K/V bytes of the decode read model (results-format §8.3) follow `kv_dtype`. With `bf16` TinyLlama.c and
vLLM use the same K/V type in Q8 cells; llama.cpp stays F16, the same size. Changing the settings needs a pin that has them.

### ADR-050 — llama.cpp and vLLM on Flat nodes: domain ranks and both tiers — **proposed** (flat baselines, 2026-12-22)

*Context.* HBM-only worked on Quadrant for both engines. On SNC4 they ran one rank per socket interleaved over its four
domains, the only form the adapters accepted, and no placement let them use HBM and DDR together: `hybrid` means a plan
made by the engine, which only TinyLlama.c has. Lucian asked for both, without large changes to the engines.
*Decision.* (1) The vLLM adapter accepts `tp_unit: domain` (ADR-046): one tensor-parallel rank per memory domain, bound to
that domain's HBM node by the existing patch. (2) llama.cpp stays stock and socket-wide; domain ranks are refused. (3) A
placement field `hybrid_policy: interleave` (`tier: hybrid` only) spreads pages 1:1 over the HBM and DDR nodes of each rank;
the `mixed-*` keys use it. It needs `numactl --interleave` for llama.cpp and a longer node list for the vLLM patch: no
engine code changes. (4) `placement_match` then asks for at least 10 % of the engine's bytes on each tier and the usual
share on the requested nodes. (5) New keys: `mixed-{1s,2s}`, `snc4-mixed-{1s,2s}-{sock,dom}`, each also `-r1d`, and
`snc4-hbm-{1s,2s}-sock-r1d`.
*Alternatives.* `numactl --preferred-many` (HBM first, then DDR) fills one HBM node before the next, because the loading
thread touches the pages: on two sockets or on SNC4 the weights would sit on a few nodes, the cause of the 20x spread of
the instability investigation. Placing arenas by tier would mean patching the allocators of both engines: not done.
*Consequences.* A 1:1 split reads half of the bytes from DDR, so DDR limits it; `mixed-*` is for models that do not fit in HBM
and to show what the engines can do, not a tuned hybrid. The key names differ from `hybrid-*` on purpose: the two are not
the same treatment. Refusals now see `hybrid_policy` and `tp_unit`, so the planner skips these cells with a reason.
*Measured (2026-12-23).* Both engines run in all of these forms: `docs/explore/FLAT_BASELINES.md`.

### ADR-051 — 70B on one socket: packed weights split over HBM and DDR, and an SNC4 full campaign — **proposed** (2026-12-24)

*Context.* With the settings of ADR-049 TinyLlama.c refused 70B Q8 on one socket in both node modes: `hybrid_packed: hbm` needs the
whole packed copy (71.8 GiB) in 56 GiB of HBM. The planner added HBM and DDR together and planned the cell to run. The engine
gained `LLAMA_HYBRID_PACKED=split` (`TinyLlama.c@4339eb0:docs/results/packed-split.md`). `full` had no cell on both tiers and no SNC4 cell.
*Decision.* (1) Pin `4339eb0`; `hybrid_packed: split` in `tinyllama` and `tinyllama-snc4`. One setting serves both socket
counts: when everything fits, the engine puts nothing in DDR and the plan is that of `hbm`. `split` without packed decode is refused
(`engine:split_needs_packed_decode`), as the engine does. (2) The capacity rule of ADR-017 also asks that what TinyLlama.c must
keep in HBM fits there (docs/workloads.md). It is a lower bound, so it never skips a cell the engine would run. (3) `full` gets the
70B Q8 cells on both tiers: TinyLlama.c on `hybrid-1s` and `hybrid-2s`, llama.cpp on `mixed-1s`, vLLM on `mixed-1s-r1d` (on two sockets
these two fit HBM). (4) `full-snc4` holds the same cells for an SNC4 node, in the forms of `docs/explore/FLAT_BASELINES.md` §5.
(5) In both files `vllm-hbm` keeps one spare core per CPU node (the core rule of ADR-048; `hbm-1s-r1d`, `hbm-2s-r1d` in `full`), so the
two node modes compare the same form. Stock vLLM on DDR uses every core in both: no DDR key with a spare core exists.
*Alternatives.* SNC4 cells inside `full`: a plain key does not refuse an SNC4 node, so a job there would run Quadrant cells under
Quadrant names. The row split (`tinyllama-rows`) for one socket: slower than the packed split in five of six cases measured, and its
core count must be set by hand.
*Checked.* The rule gives the engine's verdict on 168 plans (`--plan-only` at the pin: 1B, 8B, 70B; Quadrant and SNC4; one and two sockets;
`hbm` and `split`; seven contexts from 256 to 131072). Every form of `full-snc4` builds its command on a synthetic SNC4 node.
*Limits.* The engine picks the DDR core count of `split` by a rule fitted to 70B gs32 on one socket. No cell of `full-snc4` has run from this
harness; stock vLLM with domain ranks on DDR has not run at all. `core`, `pilot` and `smoke` still run vLLM on HBM with every core.
