# Phase 0, P0-engines: engine facts verified against upstream

Date: 2026-11-30. Work package P0-engines. Source of truth: `docs/refactor/BRIEF.md`.

The code was read in blobless clones in a local scratch directory (not committed). Nothing was built, run or installed.

- **llama.cpp**: `ggml-org/llama.cpp`, checked out at tag **`b12867`** = `0f72a8695adfe759481a4e2f46b440e71fd255f2` (2026-11-30). Citations use the form `llama.cpp@0f72a86:path:line`.
- **vLLM**: `vllm-project/vllm`, checked out at tag **`v0.34.0`** = `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`. That is the latest stable release, published 2026-11-16 per `gh release list`. Citations use the form `vllm@62d4bc3:path:line`.
- **Hugging Face facts** come from the public HF API (`/api/models/<id>`, `/tree/<rev>`) and from `resolve/main/config.json` and `README.md`. Copies were kept in a local scratch directory (not committed). No token was used. The gated Meta repositories were only queried for metadata.
- **Prior art** was read only:
  - `TinyLlama.c@6647545` (local clone `llama3.x.c`).
  - An earlier, unpublished cluster session note. Its "built from master" llama.cpp commit is `9655061` = `96550613656e7f024df65f91cf8b2d80a83cf09e` = `b11090+1` (2026-09-21).
  - The prior cross-engine work, `TinyLlama.c@6647545:docs/results/xengine-8b.md:13-15,45` and `xengine-70b.md:14`. It used llama.cpp `b1b770d90`, which is tag **`v1.0.0`** = `b12359`, and vLLM `0.34.0+cpu`.

---

## llama.cpp

### 1. AMX extra buffer type: accepted types, ops, prefill-only behaviour, build flags, mmap/repack

**VERIFIED, with refinements.**

- **Q4_0, Q4_1 and Q8_0 are in the AMX buffer, and so are Q4_K, Q5_K, Q6_K and IQ4_XS.** F32 and BF16 are excluded. F16 is accepted but runs AVX-512 code only.
- **MUL_MAT is the only op.**
- **The threshold is M ≥ 2 rows.** M is the number of tokens in the ubatch. A single-row matmul (decode at batch 1) takes a VNNI kernel and never uses tiles. That is why decode shows `EXE.AMX_BUSY` = 0.
- **The AMX buffer is on by default.** It is controlled by `--repack/-nr`, not by mmap.
- **`--no-mmap` no longer exists.** See §1d.

#### 1a. Types and ops

- **Which tensors get repacked.** `qtype_has_amx_kernels()` returns true only for `Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS` (`llama.cpp@0f72a86:ggml/src/ggml-cpu/amx/common.h:106-115`). Only these tensors are repacked into the VNNI/tile layout on upload (`ggml/src/ggml-cpu/amx/amx.cpp:67-77`).
- **Op support.** `extra_buffer_type::supports_op` is defined in `amx.cpp:147-193`.
  - It returns false unless `op->op == GGML_OP_MUL_MAT` (line 149).
  - It requires `op->ne[0] % 32 == 0` (line 164; `TILE_N` = 16 in `common.h:17`).
  - It accepts `src0` types `Q4_0/Q4_1/Q8_0` (K-alignment `TILE_K` = 32), `Q4_K/Q5_K/Q6_K/IQ4_XS` (K-alignment 256) and `F16` (line 180).
  - Every other type, including **F32 and BF16**, hits `default: return false` (line 183).
  - `src1` must be F32 (line 189).
- **F16 never uses tiles.** `mmq.cpp:2348-2350` says "f16 only has avx512 kernels for now, amx kernels will be added once 6th gen xeon is released". The F16 branch (`mmq.cpp:2360-2397`) launches `LAUNCH_TINYGEMM_KERNEL_AVX` only.
- **Why decode shows 0 AMX.** `ggml_backend_amx_mul_mat` (`mmq.cpp:2342`) branches on `M = dst->ne[1]`:
  - `if (M == 1)` (`mmq.cpp:2435`) runs `LAUNCH_TINYGEMM_KERNEL_VNNI` (AVX-512 VNNI, no tiles).
  - Otherwise `tinygemm_kernel_amx` with `ggml_tile_config_init()` (`mmq.cpp:2471-2500`) runs AMX tiles.
  - So batch-1 decode never uses tiles. Any ubatch with ≥ 2 tokens does, including prefill, a 2-token batch and llama-bench `pp`.
  - This matches an earlier unpublished cluster session, which measured `EXE.AMX_BUSY` = 0 on `tg128`, with the AMX-buffer VNNI path about 10% slower than the plain CPU path. Both measurements are from that session; they were not re-measured here.
- **Only one CPU device.** The CPU backend registers exactly one device (`ggml-cpu.cpp:529-530`). This matters for §6.

#### 1b. When the AMX buffer type exists

- **Compile-time gate.** The AMX code is compiled only `#if defined(__AMX_INT8__) && defined(__AVX512VNNI__)` (`amx.cpp:19`, `ggml-cpu.cpp:46`).
- **Runtime gate.** `ggml_amx_init()` must succeed: `arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)` (`amx.cpp:217-231`, used at 247-249).
- **Ordering.** If it is present, it is the first extra buffer type, ahead of the generic repack type (`ggml-cpu.cpp:42-74`).
- **Attestation.** The system-info feature list prints `AMX_INT8 = 1` when the CPU supports AMX-INT8 (`ggml-cpu.cpp:591-592`). Do not take that line as proof that the AMX buffer was compiled in. Use the load log line "AMX model buffer size" (memory note) and `EXE.AMX_BUSY`.

#### 1c. Build flags at the pin

| Flag | Default | Where | Effect |
| --- | --- | --- | --- |
| `GGML_NATIVE` | ON, unless cross-compiling or `SOURCE_DATE_EPOCH` is set | `ggml/CMakeLists.txt:104-109,123` | x86/GCC: `-march=native` (`ggml/src/ggml-cpu/CMakeLists.txt:346-347`). On an SPR/Xeon Max compute node GCC then defines `__AMX_INT8__` and `__AVX512VNNI__` (compiler behaviour, not checked here; check with objdump for `tileloadd`/`tdpbssd`, as in the memory note). |
| `GGML_AMX_TILE`, `GGML_AMX_INT8`, `GGML_AMX_BF16` | OFF | `ggml/CMakeLists.txt:168-170` | Only read when `GGML_NATIVE=OFF`. They add `-mamx-tile/-mamx-int8/-mamx-bf16` (`ggml-cpu/CMakeLists.txt:397-407`). `GGML_AMX_BF16` has no consumer in `amx/` (the kernels are INT8). |
| `GGML_CPU_ALL_VARIANTS` | OFF | `ggml/CMakeLists.txt:183` | Requires `GGML_BACKEND_DL`. The `sapphirerapids` variant has `AMX_TILE AMX_INT8` (`ggml/CMakeLists.txt:489-519`). |
| `GGML_BACKEND_DL` | OFF | `ggml/CMakeLists.txt:86` | `GGML_NATIVE` together with `GGML_BACKEND_DL` is a FATAL_ERROR (`ggml-cpu/CMakeLists.txt:413-415`). |
| `GGML_OPENMP` | ON | `ggml/CMakeLists.txt:249` | With OpenMP on, a threadpool cpumask is still applied per OpenMP thread (`ggml-cpu.c:3576-3594`). The prior 70B run used `GGML_OPENMP=OFF` (`xengine-70b.md:14`). |

Recommended build for the pin: `-DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF`, built on a compute node. `GGML_OPENMP` is a recorded choice.

#### 1d. Runtime switches (mmap, repack)

- **The AMX buffer is on by default.** `llama_model_params.use_extra_bufts` defaults to `true` (`src/llama-model.cpp:3675`; field at `include/llama.h:364`). Extra buffer types are added to the CPU buffer-type list only when it is true (`src/llama-model.cpp:1365-1381`).
- **CLI switch.** `--repack` / `-nr, --no-repack` sets `no_extra_bufts` (`common/arg.cpp:2417-2424`, env `LLAMA_ARG_REPACK`).
- **llama-bench switch.** llama-bench uses `--repack <0|1>`, default `use_extra_bufts` (`tools/llama-bench/llama-bench.cpp:413,488,883-889,1226`). There is no `-nr` in llama-bench.
- **`--no-mmap` and `--mmap` are gone.** They became `-lm, --load-mode <auto|none|mmap|mlock|mmap+mlock|dio>`.
  - The refactor was `e6dd0e29a`. The old flags were deprecated in `14a9d09f7` (b10875) and are absent at the pin (`common/arg.cpp:2677-2695`).
  - The default is `auto` = mmap unless a device does not support it (`include/llama.h:207-215`; `llama_model_default_params().load_mode = LLAMA_LOAD_MODE_AUTO`, `src/llama-model.cpp:3665`).
  - llama-bench takes `-lm` too (`llama-bench.cpp:749-770`; default AUTO, line 402).
  - Earlier cluster runs already used `-lm none`, and the prior driver set `mp.load_mode = LLAMA_LOAD_MODE_NONE` (`TinyLlama.c@6647545:tools/xengine70/native_cpp.cpp:38`).
- **mmap does not decide where AMX-buffer weights live.** The AMX buffer allocates with `ggml_aligned_malloc` (`amx.cpp:130-137`) and copies or repacks every tensor into it. Repacked Q8_0 weights are therefore anonymous memory placed by the loading thread's policy (`numactl --membind` or first touch), whatever the load mode. Only the tensors left in the plain CPU buffer (norms, `token_embd` for GET_ROWS, every F32 weight in the FP32 class) follow `-lm`.

### 2. KV-cache types

**VERIFIED, with one tooling gap.**

- **libllama.** The defaults are `type_k = type_v = GGML_TYPE_F16` (`src/llama-context.cpp:4404-4405`).
  - The `-ctk/-ctv` list includes `f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1` (`common/arg.cpp:281-292`).
  - **F32 K/V works on CPU with flash attention.** The CPU FA kernel asserts `(v->type == GGML_TYPE_F32 || v_to_float)` and that K has a `vec_dot` (`ggml/src/ggml-cpu/ops.cpp:9054-9055`).
  - The prior driver already set `type_k = type_v = GGML_TYPE_F32` (`native_cpp.cpp:46`).
- **A quantized V cache requires FA.**
  - If FA is `auto`, it is turned on with "enabling flash_attn since it is required for quantized V cache". If FA is `disabled`, context creation fails (`src/llama-context.cpp:4505-4512`). Construction then throws "quantized V cache was requested, but this requires Flash Attention" if FA ends up off (`llama-context.cpp:601-604`).
  - **An F32 or F16 V cache does not require FA.** `ggml_is_quantized(F32)` is false.
- **FA default.** `flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO` (`llama-context.cpp:4394`). Auto is resolved by a graph probe. FA is disabled only if the FA op lands on a different device from its layer (`llama-context.cpp:643-695`). **On a CPU-only build, auto resolves to FA on.** That is an inference from the probe logic, not observed. The driver must log the resolved value.
- **Gap: `llama-bench -ctk f32` was rejected until b12854.**
  - Up to v1.1.0, llama-bench had its own `ggml_type_from_name` without `"f32"`. That covers `v1.1.0` (`171527522`) and the earlier native build `9655061`.
  - Commit `9fcc40d3d` "common : share the kv arg parser with llama-bench" (2026-11-30, first in **b12854**) switched llama-bench to `common_parse_kv_cache_type`. That parser accepts f32 (`llama-bench.cpp:606-645` at the pin).
  - This is a reason to pin ≥ b12854 rather than v1.1.0.

### 3. `llama-bench` flags

**VERIFIED; `-mmp` does not exist** (it is `-lm`).

Defaults are in `tools/llama-bench/llama-bench.cpp:381-424`. Usage text is at 427-493.

| Flag | Syntax and default |
| --- | --- |
| `-p` | `-p/--n-prompt` (default 512) |
| `-n` | `-n/--n-gen` (default 128) |
| `-pg` | `-pg pp,tg` |
| `-d` | `-d/--n-depth` (default 0) |
| `-b` | `-b` (2048) |
| `-ub` | `-ub` (512) |
| `-ctk`, `-ctv` | `-ctk/-ctv` (f16) |
| `-t` | `-t` (default `common_cpu_get_num_math()`) |
| `-C/--cpu-mask`, `--cpu-strict`, `--poll` | listed in the usage text |
| `-fa` | `-fa/--flash-attn <on\|off\|auto>` (default auto; 836-861) |
| `-lm` | `-lm/--load-mode` (default auto) |
| `--repack` | `--repack <0\|1>` |
| `--numa` | `--numa <distribute\|isolate\|numactl>` (default disabled; 820-835) |
| `-r` | `-r` (5) |
| `--no-warmup` | listed in the usage text |
| `-o`, `-oe` | `-o/--output` and `-oe/--output-err` `<csv\|json\|jsonl\|md\|sql>` (219-250; default md) |

- **Depth semantics** (`llama-bench.cpp:2431-2500`). Each repetition clears memory, then fills `n_depth` tokens untimed. The fill is cached with `llama_state_seq_get/set_data` after the first repetition. The timer starts after the fill and covers `pp` then `tg` (`t_start` at line 2471).
- **Clock.** llama-bench times with `std::chrono::high_resolution_clock` (lines 40-43), not with an explicit monotonic clock. That is acceptable for a cross-check only.

### 4. libllama API for a native driver

**VERIFIED. The API has changed relative to the prior driver.**

The prior driver is `TinyLlama.c@6647545:tools/xengine70/native_cpp.cpp`. Compared with that driver:

**Still current, not deprecated, at the pin:**

| Purpose | Call | Location in `include/llama.h` |
| --- | --- | --- |
| Load | `llama_model_load_from_file` | 540 |
| Context | `llama_init_from_model` | 564 |
| Memory handle | `llama_get_memory` | 593 |
| Clear KV | `llama_memory_clear(mem, bool data)` | 782-784 |
| Logits | `llama_get_logits_ith` | 1157 |
| Greedy sampler | `llama_sampler_init_greedy` | 1509 |
| Sampling | `llama_sampler_sample` | 1675 |
| Threads | `llama_set_n_threads` | 1118 |
| Threadpool | `llama_attach_threadpool` | 519 |
| Sync | `llama_synchronize` | 1143 |
| NUMA | `llama_numa_init` | 516 |
| Vocabulary | `llama_vocab_n_tokens` | 621 |
| Perf counters | `llama_perf_context` / `llama_perf_context_reset` | 1729-1731 |

- There is **no `llama_kv_self_*`** symbol left in `llama.h` (`grep -c` = 0).
- `llama_load_model_from_file`, `llama_new_context_with_model`, `llama_n_vocab` and similar were **removed** by `8ca5a8008` "llama : prune" (2026-11-12, b12347).

**Deprecated since `a06044b93` (2026-11-16, first in b12447), still compiling with warnings:**

- `llama_batch_get_one`, `llama_batch_init` and `llama_decode` (`include/llama.h:969-1016`). The prior driver used all three.
- The replacements:
  - `llama_batch_ext_init(ctx)`
  - `llama_batch_ext_clear`
  - `llama_batch_ext_add_token(batch, seq, tok)`
  - `llama_batch_ext_set_pos`
  - `llama_batch_ext_set_output_logits`
  - `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)`

  All are in `llama.h:1023-1113`. Reference usage is `examples/simple/simple.cpp:9-17,158-215`. The new driver should use the new API. The old calls still work at b12867.

**Model parameters.**

- `use_mmap`, `use_mlock` and `use_direct_io` are replaced by `load_mode` (`llama.h:338`).
- New fields: `lazy_mode` (default AUTO, applies only to marked tensors over 4 GiB and requires mmap; `llama.h:220-224`), `use_extra_bufts` and `no_host`.

**Context parameters** (`llama.h:377-449`; defaults in `src/llama-context.cpp:4379-4420`):

| Field | Default |
| --- | --- |
| `n_ctx` | 512 |
| `n_batch` | 2048 |
| `n_ubatch` | 512 |
| `n_threads`, `n_threads_batch` | `GGML_DEFAULT_N_THREADS` |
| `flash_attn_type` | `LLAMA_FLASH_ATTN_TYPE_AUTO`. This is an enum: AUTO=-1, DISABLED=0, ENABLED=1 (`llama.h:194-196`). It is not a bool. |
| `type_k`, `type_v` | F16 |
| `no_perf` | **true**, so perf timings are off by default |
| `kv_unified` | false |

New fields to leave at their defaults: `n_rs_seq`, `n_outputs_max`, `ctx_type`, `moe_cache_size` and others.

### 5. F32 GGUF, Q8_0 blocks, embedding and lm_head types

**VERIFIED.**

- **Conversion.** `convert_hf_to_gguf.py --outtype` accepts `f32, f16, bf16, q8_0, tq1_0, tq2_0, auto`. `f32` maps to `LlamaFileType.ALL_F32` (`convert_hf_to_gguf.py:60,226`).
- **Q8_0 block.** `#define QK8_0 32` with `ggml_half d; int8_t qs[32]` (`ggml/src/ggml-common.h:251-255`). That is 32-element blocks with one FP16 scale, 34 bytes per block.
- **What `llama-quantize ... Q8_0` quantizes.**
  - Only tensors with 2 or more dimensions whose names end in `weight`, excluding `*_norm.weight` (`src/llama-quant.cpp:286-302`). Norms stay F32.
  - `output.weight` is quantized because `quantize_output_tensor` defaults to true (`llama-quant.cpp:3778`).
  - The default type for the ftype is Q8_0 (`llama-quant.cpp:3156`).
  - In the output and tied-embedding branch, `new_type` stays Q8_0, because the Q6_K fallback applies only `if (new_type != GGML_TYPE_Q8_0)` (`llama-quant.cpp:570-590`).
  - `token_embd.weight` keeps the default Q8_0 for ftype Q8_0. The overrides in lines 600-617 apply only to IQ, TQ and Q2 ftypes or to `--token-embedding-type`.
- **Result.** For Llama 3.1 8B and 70B, `output.weight` (the LM head) **and** `token_embd.weight` are Q8_0. Llama 3.2 1B has `tie_word_embeddings: true` (RedHatAI config fetched, `(local scratch, not committed) Llama-3.2-1B-Instruct-quantized.w8a8.config.json`). Its single `token_embd` is Q8_0 and serves as the LM head.
  - Whether the tied tensor runs its output matmul through the AMX buffer is **not verified**. Its buffer type is chosen for GET_ROWS, which AMX does not support.
- **Overrides.** `--leave-output-tensor`, `--output-tensor-type` and `--token-embedding-type` exist (`tools/quantize/quantize.cpp:124-145,627-638`). Use them only if an ADR says so. Record `lm_head_format: q8_0` for llama.cpp Q8 cells.

### 6. `--numa` and multi-socket

**VERIFIED; the brief needs one wording fix.**

- **Options.** `--numa distribute|isolate|numactl` (`common/arg.cpp:2709-2722`; llama-bench `820-835`).
- **What `distribute` does.**
  - It pins thread `n` to node `n % n_nodes` (`ggml/src/ggml-cpu/ggml-cpu.c:2345-2348`).
  - `n_nodes` counts **every** `/sys/devices/system/node/nodeN` directory, CPU-less HBM nodes included (`ggml-cpu.c:666-670`).
  - For a CPU-less node the cpuset is empty, so `pthread_setaffinity_np` fails with a warning and the thread keeps its inherited mask (`ggml-cpu.c:2364-2375`). There is no `n_cpus == 0` check.
  - So in Flat mode, about half the threads (2 of 4 nodes on Quadrant) are not pinned at all, rather than literally "put on HBM nodes".
- **Other effects of a numa strategy.** Any strategy other than DISABLED sets `prefetch = 0` for mmap (`src/llama-mmap.cpp:708-712`). `numactl` reuses the numactl cpuset (`ggml-cpu.c:2353-2359`).
- **No CPU tensor parallelism.** The CPU backend exposes 1 device (`ggml-cpu.cpp:529-530`). The backend-agnostic tensor parallelism added in `d6f303004` (2026-04-09, "experimental", `LLAMA_SPLIT_MODE_TENSOR`) therefore cannot split across sockets with the CPU backend alone. `git log --since=2026-06-01 --grep=numa` shows no CPU multi-NUMA feature.

---

## vLLM CPU (v0.34.0)

### 7. FP32 on the CPU backend

**VERIFIED.**

- **dtype is accepted.** `CpuPlatform.supported_dtypes` returns `[bfloat16, float16, float32]` on x86 (`vllm@62d4bc3:vllm/platforms/cpu.py:117-137`). `--dtype float32` is accepted.
- **Cast.** Upcasting from the config dtype (bf16) logs only `INFO "Upcasting bfloat16 to float32."` (`vllm/config/model.py:2551-2554`). There is no forced cast on x86; the forced bf16 is POWERPC-only (`model.py:2534-2538`). With `--dtype auto`, the model would run bf16.
- **Attention.**
  - `CPU_ATTN` declares `supported_dtypes = [float16, bfloat16, float32]` (`vllm/v1/attention/backends/cpu_attn.py:51-55`). The x86 dispatch includes `at::ScalarType::Float` (`csrc/cpu/cpu_types_x86.hpp:25-28`).
  - The ISA is `"amx"` **only for bf16** (`cpu_attn.py:555-556`). FP32 gets `"vec"` (AVX-512; `cpu_attn.py:557-569`).
- **Linear layers.**
  - FP32 linears go to oneDNN `onednn_mm` (`vllm/model_executor/layers/utils.py:819-833`). The SGL AMX GEMM is gated to bf16/fp16/int8 (`utils.py:678-697`).
  - vLLM sets no oneDNN fpmath mode (no `fpmath` in `csrc/cpu/dnnl_helper.cpp`). oneDNN's default is `strict`, meaning no implicit down-conversion (https://uxlfoundation.github.io/oneDNN/dev_guide_attributes_fpmath_mode.html). So FP32 matmuls do not use AMX-BF16.
  - **Caveat:** that changes if `ONEDNN_DEFAULT_FPMATH_MODE=BF16` (or similar) is present in the environment. Record it in `run.yaml` and fail the `amx_expected: false` check if it is set.

### 8. INT8 W8A8 compressed-tensors on CPU, kernel, AMX, checkpoints

**VERIFIED for support and kernels. NOT VERIFIED: the base revision of the published checkpoints.**

- **Support.** The x86 CPU column marks "llm-compressor INT8 (W8A8)" as supported (`docs/features/quantization/README.md:91`).
- **Kernel.** `CPUInt8ScaledMMLinearKernel` is defined in `vllm/model_executor/kernels/linear/scaled_mm/cpu.py:33-229`.
  - **SGL path.** It is chosen when the CPU is x86, `input_symmetric` is true and `check_cpu_sgl_kernel(N, K, int8)` passes (`cpu.py:51-57`). For int8 that check only needs AMX tile support, `K % 32 == 0` and `N % 16 == 0`, with no size cap (`layers/utils.py:678-697`). It calls `torch.ops._C.int8_scaled_mm_with_quant`, which quantizes activations per row (`cpu.py:212-229`).
    - It uses `at::native::cpublas::brgemm` (oneDNN ukernel; AMX on SPR) when `can_use_brgemm<int8_t>(M)`, i.e. `M > 4` (`csrc/cpu/sgl-kernels/gemm.h:48-50`; `gemm_int8.cpp:234,307`).
    - Otherwise it uses an AVX-512 VNNI micro-kernel (`_mm512_dpbusd_epi32`, `gemm_int8.cpp:149`).
    - **So batch-1 decode (M = 1) uses VNNI, not AMX, as in llama.cpp.** Prefill uses AMX. This matches the prior art (`xengine-8b.md:45`, "SGL AMX kernel for M > 4 (AMX) / VNNI (M <= 4)").
  - **oneDNN fallback.** Asymmetric input or failed shape checks use `onednn_scaled_mm` (`cpu.py:59-60,136-143`).
- **Build.** Every x86 build compiles `_C` with `-mamx-bf16 -mamx-tile -mavx512bf16 -mavx512vnni` and `-DCPU_CAPABILITY_AMXBF16` (`cmake/cpu_extension.cmake:152-157,636-648`). `_C` is loaded when the CPU has AVX512-BF16 (`vllm/platforms/cpu.py:671-678`). AMX kernels are gated at run time on `torch.cpu._is_amx_tile_supported()`. There is **no build flag** such as `VLLM_CPU_AMXBF16` at the pin. **No env toggle** exists for SGL either: `VLLM_CPU_SGL_KERNEL` is absent from `vllm/envs.py`.
- **Checkpoints.** All three are public (`gated: false`). Each `config.json` at `main` has `quant_method: compressed-tensors` and `format: int-quantized`. The single `group_0` has `targets: ["Linear"]`, weights `{num_bits: 8, type: int, strategy: channel, symmetric: true, dynamic: false}` and input activations `{num_bits: 8, type: int, strategy: token, symmetric: true, dynamic: true}`. All have `ignore: ["lm_head"]` and `torch_dtype: bfloat16`.

| Model | HF repo (sha at `main`, 2026-11-30) | Method (model card) | Base named in card | tie |
| --- | --- | --- | --- | --- |
| 8B | [`RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8`](https://huggingface.co/RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8) `024e24cbe4153670f747383ea3265d0fb197c727` (the revision the prior art used) | GPTQ, 1% damping | `meta-llama/Meta-Llama-3.1-8B-Instruct`, **no revision** | false |
| 70B | [`RedHatAI/Meta-Llama-3.1-70B-Instruct-quantized.w8a8`](https://huggingface.co/RedHatAI/Meta-Llama-3.1-70B-Instruct-quantized.w8a8) `17eefeb14e604293718630e3622875e255864d68` | GPTQ, 10% damping | `meta-llama/Meta-Llama-3.1-70B-Instruct`, **no revision** | false |
| 1B | [`RedHatAI/Llama-3.2-1B-Instruct-quantized.w8a8`](https://huggingface.co/RedHatAI/Llama-3.2-1B-Instruct-quantized.w8a8) `9c406c48910469db92b4d14df533b242717c7061` | SmoothQuant + GPTQ | `meta-llama/Llama-3.2-1B-Instruct`, **no revision** | **true** |

The `neuralmagic/...` names return redirects. Note the naming difference: the 3.1 repos keep the `Meta-` prefix, the 3.2 repo does not.

- **What is quantized.** `lm_head` is ignored, and `embed_tokens` is an `nn.Embedding`, not a `Linear`. Both stay in the model dtype, bf16 by default. Record `lm_head_format: bf16` and `embedding_format: bf16` for vLLM Q8 cells. On the 1B model the tied embedding is the LM head (bf16).
- **Base revision.** No model card names a base revision. Whether they come "from the same base revision" as the pinned snapshot cannot be verified.
  - For 70B, the brief's NousResearch mirror at `d50656ee…` has 30 safetensors files. **None** has the same LFS sha256 as the files in `meta-llama/Llama-3.1-70B-Instruct@main` (`1605565b…`; compared via `/api/models/<id>/tree/<rev>`).
  - Numeric identity of the weights (as opposed to file bytes) is not verified.
  - To get a provable same-revision W8A8, it must be made with llm-compressor from the pinned snapshot. That needs compute for GPTQ, especially on 70B, and it is not checked here whether that can run on CPU nodes.

### 9. GGUF on the vLLM CPU backend

**VERIFIED: not supported on the pin.**

- The x86 CPU column marks GGUF ❌ (`docs/features/quantization/README.md:96`).
- In-tree GGUF was removed in `6635279d8` "[Migration] Migrate GGUF quantization support to plugin" (2026-06-12, before v0.23.1). `docs/features/quantization/gguf.md:6-13` now requires the out-of-tree `vllm-gguf-plugin`.
- The plugin's README lists "CUDA toolkit or ROCm toolkit". Its `csrc/gguf/` holds only `.cu/.cuh` kernels (`gh api repos/vllm-project/vllm-gguf-plugin`, default branch `main`, pushed 2026-11-11).
- So the brief's expectation holds. The vLLM Q8 cell is W8A8.

### 10. Per-token timing API

**VERIFIED, with caveats that need an ADR.**

- **Engines.** Only V1 exists. `vllm.engine.llm_engine.LLMEngine` and `vllm.engine.async_llm_engine.AsyncLLMEngine` are aliases of `vllm.v1.engine.*` (`vllm/engine/llm_engine.py:4-7`, `vllm/engine/async_llm_engine.py:4-7`).
- **Process layout on CPU.**
  - `VLLM_ENABLE_V1_MULTIPROCESSING` defaults to 1 (`vllm/envs.py:169,1527-1528`).
  - `AsyncLLM` always uses `make_async_mp_client`, so EngineCore runs in a separate process over ZMQ (`vllm/v1/engine/async_llm.py:194`).
  - `LLMEngine.from_engine_args` uses `multiprocess_mode=VLLM_ENABLE_V1_MULTIPROCESSING` (`vllm/v1/engine/llm_engine.py:170`).
  - On CPU with that variable at 1, the platform forces the `mp` executor even for TP=1 (`vllm/platforms/cpu.py:349-357`). The comment there says OMP binding needs the MP executor. That gives three processes: frontend → EngineCore → worker(s).
  - Setting `VLLM_ENABLE_V1_MULTIPROCESSING=0` gives InprocClient and a `uni` executor. The OMP binding manager then never runs: it is used only in `multiproc_executor.py:227-231`. That is not a clean option.
- **Streaming.**
  - `RequestOutputKind.DELTA` exists (`vllm/sampling_params.py:208-214`).
  - `stream_interval` defaults to 1 (`vllm/config/scheduler.py:251`).
  - In `AsyncLLM`, if the consumer falls behind, DELTA outputs are **merged** in `RequestOutputCollector.put` (`vllm/v1/engine/output_processor.py:58-80`). One streamed item can then carry more than one token. The trace must check `len(new_token_ids) == 1` per item, or flag merged items.
  - The synchronous `LLMEngine.add_request` + `step()` loop (`llm_engine.py:229,319`) returns per-step outputs. `LLM.generate` returns only final outputs.
- **Engine timestamps.** `RequestOutput.metrics` is a `RequestStateStats` (`vllm/outputs.py:177,202`; `output_processor.py:475`). Its fields are listed below (`vllm/v1/metrics/stats.py:259-272`).

| Field | Clock |
| --- | --- |
| `arrival_time` | `time.time()`, wall clock (`stats.py:265-266`; `input_processor.py:392,403`) |
| `queued_ts`, `scheduled_ts`, `first_token_ts`, `last_token_ts` | engine-core `time.monotonic()` (`stats.py:268-272`) |
| `first_token_latency` | iteration `time.time()` − `arrival_time` (`stats.py:478,525`) |

  - `first_token_ts` and `last_token_ts` are set from `EngineCoreOutputs.timestamp`. That value is `time.monotonic()` taken in the **EngineCore process** when the output batch is built (`vllm/v1/engine/__init__.py:346,361-363`; `stats.py:555-562`).
  - The code comment says these timestamps "should not be compared with timestamps from other processes" (`__init__.py:246-251`). On Linux, Python's `time.monotonic()` reads `CLOCK_MONOTONIC`, which is system-wide, so same-host comparison is possible in practice. That is an OS fact; it was not measured here.
  - There is **no per-token timestamp list**. Only first and last are stored. A per-token engine-side series can be built by reading `metrics.last_token_ts` on every non-merged DELTA item.
- **`disable_log_stats`.**
  - `metrics` is `None` unless `log_stats` is on: `RequestStateStats` is created only `if log_stats` (`output_processor.py:239`).
  - `LLM(...)` forces `disable_log_stats=True` unless it is passed (`vllm/entrypoints/llm.py:235-236`).
  - `EngineArgs.disable_log_stats` defaults to False (`arg_utils.py:631`).
- **Inputs and sampling.**
  - `TokensPrompt(prompt_token_ids=[...])` is defined in `vllm/inputs/llm.py:111-116`.
  - `SamplingParams` has `temperature` (`sampling_params.py:308`), `ignore_eos` (334), `max_tokens` (337) and `min_tokens` (339). With `temperature < 1e-5`, sampling is greedy: `top_p=1`, `top_k=0`, `SamplingType.GREEDY` (`sampling_params.py:619-624,872-873`).
  - `detokenize=False` is available (382).
- **OpenAI server (`/v1/completions`).**
  - `prompt` accepts `list[int]` or `list[list[int]]` (`vllm/entrypoints/openai/completion/protocol.py:53-59`).
  - It has `ignore_eos` and `min_tokens` (85-86), `stream_options` (70) with `include_usage` and `continuous_usage_stats` (`vllm/entrypoints/generate/base/protocol.py:293-295`), and `return_token_ids`, which streams delta token IDs (`completion/protocol.py:172-178`).
- **Proposed default for the ADR.** Run the in-process `AsyncLLM` (or `LLMEngine.step()`) driver with `disable_log_stats=False`, DELTA output and detokenize off.
  - Record a client-side `time.monotonic_ns()` per streamed item as `t_token[i]`. It includes frontend IPC, documented as such.
  - Store engine-core `first_token_ts`/`last_token_ts` as secondary evidence.
  - Check that the item count equals `output_tokens`.
  - The cost of the IPC hops is not measured here. The earlier ≈ 7 ms TTFT overhead was for the HTTP server path.

### 11. Memory binding in the CPU worker

**VERIFIED: stock v0.34.0 still binds each worker's memory to the NUMA node of its first CPU and overrides `numactl --membind`.**

**The code** (`vllm@62d4bc3:vllm/v1/worker/cpu_worker.py:41-72`):

```python
allowed_memory_nodes = get_visible_memory_node(vllm_config.parallel_config.assigned_physical_gpu_ids)
allowed_cpu_list = get_allowed_cpu_list()          # os.sched_getaffinity(0)
cpu_core = allowed_cpu_list[0]
...
if cpu_core.numa_node in allowed_memory_nodes:     # line 61
    memory_node = cpu_core.numa_node
else:                                              # "s390x" fallback, lines 63-70
    memory_node = allowed_memory_nodes[0]
torch.ops._C.init_cpu_memory_env([memory_node])    # line 72
```

**What the code does.**

- `get_visible_memory_node` reads `Mems_allowed_list` from `/proc/self/status` (`vllm/utils/cpu_resource_utils.py:172-181,262-289`). That is the cpuset, not the mempolicy, so `numactl --membind=<HBM>` does not narrow it.
- `init_cpu_memory_env` (`csrc/cpu/utils.cpp:18-87`) does three things:
  - It migrates all of the process's pages to the target node with `numa_migrate_pages` (line 39).
  - It then calls `numa_set_membind(mask)` for one node (line 63), or `numa_set_interleave_mask` for several (line 49), followed by `numa_set_strict(1)` (line 77).
  - That replaces any inherited `numactl --membind/--interleave` policy. On Flat nodes the cores' node is DDR.
- Thread binding has also moved. `init_cpu_threads_env` no longer exists. Threads are bound by OMP environment variables that `OMPProcessManager.configure_omp_envs` sets per rank (`vllm/utils/ompmultiprocessing.py:71-120`):
  - `KMP_AFFINITY=granularity=fine,explicit,proclist=[…]` with iomp (the image preloads `libiomp5`, `docker/Dockerfile.cpu:174`);
  - `GOMP_CPU_AFFINITY` with libgomp (the platform preloads torch's libgomp if no OMP library is preloaded, `vllm/platforms/cpu.py:462-505`);
  - otherwise `OMP_PLACES`/`OMP_PROC_BIND`.

  The relevant history is `abebd9323` "[CPU] Replace OMP initialization" (2026-04-03) and `d02421a7d` "[CPU] Refactor CPU affinity and memory management" (2026-04-17). The worker's `cpu_core` is the first CPU of the affinity mask at worker init.

**Comparison with the prior-art patch** (`TinyLlama.c@6647545:scripts/vllm/numa-hbm.patch`).

- It targets exactly these lines: the `if cpu_core.numa_node in allowed_memory_nodes:` block after the s390x comment.
- **`git apply --check` succeeds on v0.34.0** (run in the scratch clone). This is consistent with the prior art having run "stock 0.34.0+cpu" (`xengine-70b.md:14`).
- The patch adds `VLLM_HBM_NODE_OFFSET` and sets `memory_node = cpu_core.numa_node + offset`.

**Where a generalized patch should go, and what it must also cover.**

1. In `CPUWorker.__init__`, replace the `memory_node` choice with "the HBM node(s) local to the rank's cores, from topology discovery". Pass a **list** to `init_cpu_memory_env`. With more than one node it interleaves (`utils.cpp:46-60`), which is what SNC4 needs: four HBM sub-nodes per socket.
2. `determine_available_memory` still checks `get_memory_node_info(cpu_core.numa_node)`, i.e. DDR (`cpu_worker.py:186-197`).
   - With an explicit KV size, the check compares against free DDR memory. That is wrong for HBM but harmless on these nodes.
   - With auto sizing, `requested_cpu_memory` already uses `memory_node` (line 74). It is then compared with DDR availability.
   - The patch should use the same node set in both places.
3. `CpuPlatform.get_current_memory_usage` also uses visible memory nodes (`vllm/platforms/cpu.py:758-761`).

**Unpatched lever: a candidate, not verified at run time.**

- The fallback branch (lines 63-70) uses `allowed_memory_nodes[0]` when the core's node is not visible. With `CPU_VISIBLE_MEMORY_NODES=<hbm node>` and an explicit `VLLM_CPU_OMP_THREADS_BIND`, a **TP=1** worker should therefore membind to HBM without a patch. The warning "CPU group key … is not a valid memory node" would be the signature.
- With TP=2, both ranks see the same list and both pick element 0. So rank 1 lands on the remote socket's HBM, and the patch is still needed.
- Do not use this with `auto` binding. Auto selects CPUs from `allowed_numa_nodes[local_rank]` (`ompmultiprocessing.py:232`), and a CPU-less node would yield no CPUs.
- The docs say the variable only takes effect with `auto` (`docs/getting_started/installation/cpu.md:154`). The code reads it unconditionally in the worker (`cpu_worker.py:44-46` → `cpu_resource_utils.py:280-286`).
- This needs one cluster check.

**SNC4 risk (inference from code).**

- With one rank spanning a whole socket (4 SNC sub-nodes), stock vLLM membinds **all** of that rank's memory to the single sub-node of its first core. That is 1/4 of the socket's DDR channels.
- `auto` binding puts rank N on the N-th visible node. With TP=2 on SNC4, both ranks would land on socket 0. Use explicit binding there.

**Environment variables** (`vllm/envs.py:53-59,944-974`; docs `cpu.md:151-154,257-296`):

- `VLLM_CPU_OMP_THREADS_BIND` (default `auto`)
  - Takes CPU-id lists such as `0-31`, `0,1,2`, `0-31,33`, with `|` between ranks (`ompmultiprocessing.py:155-169`; with DP the list is sliced per DP rank).
  - `auto` binds one CPU per physical core of the rank's NUMA node and reserves `local_world_size` cores on x86, taken from the last rank first (`ompmultiprocessing.py:41-52,272-299`). This explains the 56/55 split seen in earlier runs.
  - `nobind` skips binding and uses the standard OMP variables.
- `VLLM_CPU_NUM_OF_RESERVED_CPU`: only with `auto`.
- `VLLM_CPU_KVCACHE_SPACE`: GiB, "legacy". It sets `cache_config.kv_cache_memory_bytes` (`cpu.py:340-343`). If unset, the KV size is derived from `gpu_memory_utilization` × the node's total memory (`cpu_worker.py:74-78,203-240`). The `envs.py` comment "will be set as 4 GB" is stale. `--kv-cache-memory-bytes` is the modern equivalent.
- `VLLM_CPU_SGL_KERNEL`: **does not exist** at the pin.
- `VLLM_CPU_ATTN_SPLIT_KV` (default 1) and `VLLM_CPU_INT4_W4A8` exist.
- **SNC and HBM.** The CPU docs say nothing about SNC, HBM or Flat mode. The only related note is "each NUMA node is treated as a TP/PP rank" (`cpu.md:292`). The GPU NUMA-binding feature (`--numa-bind*`, `vllm/config/parallel.py:347-392`) does not configure the CPU backend.
- **Prior finding.** `OMP_PROC_BIND`/`OMP_PLACES` set by the user would still pin the parent's master thread before `sched_getaffinity` is read. The planner reads `os.sched_getaffinity(0)` (`cpu_resource_utils.py:254-259`), and that path is unchanged. Keep the rule: never set them for vLLM.

### 12. KV dtype, prefix caching and chunked prefill on CPU

**VERIFIED.**

- **KV dtype.**
  - `cache_dtype` defaults to `"auto"` (`vllm/config/cache.py:245`). `auto` resolves to `model_config.dtype` (`vllm/utils/torch_utils.py:539-545`). **An FP32 model therefore gets an FP32 KV cache, a bf16 model gets bf16.** The "BF16 vLLM" KV in the earlier comparison came from a bf16 model dtype, not from a CPU rule.
  - `CPU_ATTN` accepts `auto`, `bfloat16`, `float16` and FP8 (`fp8`, `fp8_e4m3`, `fp8_e5m2`; the latter only with AVX-512 or AMX) (`cpu_attn.py:56-74`).
  - `kv_cache_dtype=fp8` gives FP8, not FP32. There is no explicit `float32` cache-dtype string in the accepted list. To get FP32 KV, use `auto` with `dtype=float32`.
  - **W8A8 cells (bf16 activations) get bf16 KV with the AMX attention ISA.**
- **Prefix caching.**
  - It defaults to **on**: `enable_prefix_caching: bool = True` in `cache.py:267`, and `EngineArgs` falls back to `model_config.is_prefix_caching_supported` (`arg_utils.py:3112-3119`).
  - There is no CPU override except for MLA models and RISC-V (`cpu.py:532-546`, `arg_utils.py:3132-3146`).
  - Turn it off with `enable_prefix_caching=False` / `--no-enable-prefix-caching`.
- **Chunked prefill.** It defaults to on for decoder models (`arg_utils.py:3084-3092`).
- **`max_num_batched_tokens`.** The CPU defaults are `4096 × world_size` for `LLM`/offline (UsageContext `LLM_CLASS`) and `2048 × world_size` for the API server, with `max_num_seqs` 256× and 128× (`arg_utils.py:3066-3075`). This is the prefill chunk size, so record it per run. A 32k prompt on TP=1 is prefilled in 8 chunks of 4096 (offline) or 16 of 2048 (server).

### 13. Tensor parallelism on CPU across 2 sockets

**VERIFIED.**

- **Mechanism.** `dist_backend = "gloo"` (`cpu.py:113`). The device communicator is `CpuCommunicator` (`cpu.py:635-637`). TP and PP groups use the shared-memory all-reduce `_CPUSHMDistributed` (`csrc/cpu/shm.cpp`) when every rank agrees on one SHM group name, which means same host. Otherwise they fall back to `torch.distributed` (gloo) (`vllm/distributed/device_communicators/cpu_communicator.py:34-51`).
- **Constraints.**
  - `auto` binding needs at least `local_world_size` visible NUMA nodes and uses one per rank (`ompmultiprocessing.py:217-224`).
  - The docs say "TP=6 not supported" and recommend TP = number of NUMA nodes (`cpu.md:203,292`).
  - With `VLLM_CPU_OMP_THREADS_BIND`, give exactly one list per rank, separated by `|` (`ompmultiprocessing.py:162-166`).
  - `LOCAL_WORLD_SIZE` is set to the TP size (`cpu.py:528-529`).
  - Each rank membinds to its own first core's node (§11), so 2-socket TP stock = DDR0 + DDR1.

---

## Proposed pins

| Engine | Pin | Notes |
| --- | --- | --- |
| **llama.cpp** | tag **`b12867`** = `0f72a8695adfe759481a4e2f46b440e71fd255f2` (2026-11-30, on `master`) | Latest b-tag. Its GitHub release object was not yet published when checked; the latest published pre-release is `b12864` = `2924a0e26b10f75e3f970443d5fca204cea4cae1`. Source builds only need the tag. |
| | Alternatives | Latest *stable* semver release `v1.1.0` = `171527522610996f5f0acf12334e185156ca8f44` (2026-11-26). The prior art used `v1.0.0` = `b12359` = `b1b770d90`. The earlier native build "from master" = `9655061` (b11090+1). **Prefer ≥ b12854:** before it, `llama-bench -ctk/-ctv f32` is rejected. `ggml-cpu/amx/` is byte-identical between v1.0.0 and b12867 (`git diff --stat` empty). Build on a compute node: `-DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF`, `GGML_OPENMP` recorded. |
| **vLLM** | **`v0.34.0`** = `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` | Latest stable (released 2026-11-16; `v0.34.1rc0` exists). Same version as the prior art (`0.34.0+cpu`). |
| | Image | `docker.io/vllm/vllm-openai-cpu:v0.34.0-x86_64`, digest `sha256:b14c3a46a4b08852b32528643e070d57f3731cccb0fa33ef86d4f3b3f8ac36c4` (Docker Hub API, pushed 2026-11-16). Use it through Apptainer and pin by digest. The earlier session's note's earlier source, `public.ecr.aws/q9t5s3a7/vllm-cpu-release-repo`, was **not checked** for v0.34.0. |
| | Wheel | GitHub release asset `vllm-0.34.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl`. **manylinux_2_39** needs glibc ≥ 2.39 on the host; the docs' example still says `2_34` (`cpu.x86.inc.md:27`). The CRESCO8 glibc version is not checked. |
| | AMX | AMX is built into every x86 `_C`. Nothing needs to be set at build time; it is selected at run time (§8). |
| **W8A8 checkpoints** | 8B `024e24cb…`, 70B `17eefeb1…`, 1B `9c406c48…` | See §8. |

## Corrections to the brief

1. **§6.1, `--no-mmap`.** The flag no longer exists at the pin; it was deprecated in b10875 and later removed. Use `-lm none` (CLI and llama-bench) or `load_mode = LLAMA_LOAD_MODE_NONE` (API). Also, Q8_0 weights in the AMX buffer are always heap copies, so the load mode only affects tensors left in the plain CPU buffer (§1d).
2. **§2.3, AMX coverage.** "Q8_0 (and Q4_0/Q4_1)" is incomplete. The AMX buffer also takes Q4_K, Q5_K, Q6_K and IQ4_XS, and it accepts F16 with AVX-512-only kernels. Add that **AMX runs only when a matmul has ≥ 2 rows**. Batch-1 decode in Q8 cells is VNNI in **both** llama.cpp (`M == 1`) and vLLM W8A8 (SGL `M ≤ 4`). `amx_expected` should therefore be phase-scoped: true for Q8 prefill windows, false for Q8 decode windows. Otherwise the §4.6 check "AMX busy > 0 where `amx_expected`" will fail every decode window.
3. **§2.2, KV dtype.** vLLM's KV dtype is not "BF16" by nature. `auto` follows the model dtype, so vLLM FP32 cells get FP32 KV and W8A8 cells (bf16 activations) get bf16 KV. In llama.cpp FP32 cells, `-ctk/-ctv f32` needs llama-bench ≥ b12854. libllama accepts it at any recent version, and a non-quantized V cache does not require FA.
4. **§2.2, "same base revision" for vLLM Q8.** The RedHatAI W8A8 cards name `meta-llama/Meta-Llama-3.1-{8B,70B}-Instruct` and `meta-llama/Llama-3.2-1B-Instruct` with **no revision**. The 70B NousResearch mirror at `d50656ee…` has no safetensors file with the same LFS hash as `meta-llama/Llama-3.1-70B-Instruct@main`. Same-revision provenance for vLLM Q8 cannot be claimed with the published checkpoints. The choice is an ADR: use the published checkpoint and label the base as "unstated", or make one with llm-compressor from the pinned snapshot.
5. **§3.3, `--numa distribute`.** It does not put threads on HBM nodes. It assigns threads round-robin over *all* nodes, CPU-less ones included. For those threads `pthread_setaffinity_np` fails with a warning and they stay unpinned. The conclusion is unchanged: do not use it.
6. **§6.3, vLLM env.** There is no `VLLM_CPU_SGL_KERNEL` and no `VLLM_CPU_AMXBF16`-style flag at v0.34.0. `init_cpu_threads_env` is gone; threads are bound through `KMP_AFFINITY`/`GOMP_CPU_AFFINITY`/`OMP_PLACES` set per rank. Memory binding is `init_cpu_memory_env` in `csrc/cpu/utils.cpp`, called from `cpu_worker.py:72`.
7. **§6.3, patch generalization.** Three additions:
   - Pass a list of HBM nodes per rank, so SNC4 interleaves over the 4 HBM sub-nodes.
   - Also fix `determine_available_memory` (`cpu_worker.py:192`), which checks the DDR node.
   - Note the stock SNC4 risk: one rank's memory is bound to a single sub-node.

   A possibly patch-free TP=1 HBM route (`CPU_VISIBLE_MEMORY_NODES` + explicit thread binding) exists in the code and needs one cluster check (§11).
8. **§4.3, vLLM trace.**
   - `LLM.generate` cannot be used: no streaming, and `disable_log_stats=True` makes `metrics` `None`.
   - Use `AsyncLLM`/`LLMEngine` with `disable_log_stats=False` and DELTA.
   - The engine core always runs in a separate process on CPU (the `mp` executor is forced). Engine timestamps are `time.monotonic()` taken in that process: only first and last token, with no per-token list. `arrival_time` is `time.time()`.
   - DELTA items can be merged under back-pressure.
9. **§4.1 / §4.3, prefill chunk.** vLLM's default prefill chunk differs between the in-process engine (4096 × TP) and the server (2048 × TP). Prefix caching is on by default on CPU and must be turned off explicitly.
10. **§4.3, prior driver API.** It used `llama_batch_get_one` and `llama_decode`, both deprecated since b12447. Port the new driver to `llama_batch_ext_*` + `llama_process`. `llama_memory_clear(llama_get_memory(ctx), false)` is still current. `flash_attn_type` is an enum (AUTO by default, which resolves to on for CPU-only), and `no_perf` defaults to true.
