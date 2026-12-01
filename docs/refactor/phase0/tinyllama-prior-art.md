# Phase 0 / P0-priorart: what TinyLlama.c@6647545 solved, and what `develop` (c5c73e3) exposes today

Source clone: `/Users/lucian/University/llama3.x.c` (read-only; `git show` / `ls-tree` / `grep` only).
Citation form: `<rev>:<path>:<line>`. `6647545` = old cross-engine tree (2026-11-29). `develop` = `c5c73e3` (2026-11-30).
Line numbers are those of the file at that revision. "not found" means I looked and the sources do not say.

---

## A. Summary

1. **The engine runtime API is byte-identical between 6647545 and develop.** `git diff 6647545 develop -- src` is empty (only `CMakeLists.txt` differs: it dropped the two `xengine70-*` targets, `develop:CMakeLists.txt` vs `6647545`). `src/core/runtime.h` is identical (`diff` returned no output). `engine_forward_batch` and `engine_forward` exist with the same signatures (see section I.1).
2. **There is no library and no public header.** Both old native drivers were CMake targets *inside* the TinyLlama.c tree, linking OBJECT libraries with `-Isrc` (`6647545:CMakeLists.txt` `tl_binary(xengine70-fp32 SET native MAIN tools/xengine70/native_c.c PARTS fp32 engine common)`, removed in `develop:CMakeLists.txt:251-253`). The FP32 vs Q8 choice is link-time (`runtime.h:103-105`, `engine_q8`). An out-of-tree driver needs either a tree-internal target or a build trick (J.1).
3. **The old timing loop is small and portable** (`bench.h`, 78 lines): `CLOCK_MONOTONIC` ns, one `Bench{forward,reset,vocab,batch,capacity}` struct, prefill in microbatches of `batch`, own argmax over logits, 1 warm-up request + 3 measured, JSON line per request. It records **TTFT and total decode time only, no per-token timestamps, no markers, no prewarm**. The brief's trace schema (§4.3) therefore needs three additions: per-token `t_token[i]`, phase markers, and an untimed prewarm.
4. **`LLAMA_BENCH_PREWARM_SECONDS` is not reachable from a custom driver.** It is parsed in `src/app/app.c:169-175` (fails unless `--benchmark`) and implemented as a *static* function `bench_prewarm`/`forward_until` in `app.c:469-488`. A driver must re-implement it (forward the first `min(prompt,1024)` tokens from position 0, repeatedly, until S seconds).
5. **The old xengine results were not stall-controlled.** Neither xengine doc mentions the kernel-mode stall or any prewarm (grep for stall/prewarm/kernel-mode in both docs: no match). The stall was characterised on 2026-11-26, after the 8B (2026-11-21) and 70B runs (`develop:docs/results/hbm-ddr-70b.md:168-185`, `develop:docs/configuration.md:110`). The old 70B drivers had no prewarm (one warm-up request, then 3 measured; `bench.h:48-52`).
6. **Perf group design is directly reusable** (MEM group and COMPUTE group, split across repeats, `-a --per-socket -I 200 -x,`, 10 s idle baseline, markers cut from epoch-ns anchors, perf clock aligned at the end). All event strings are copied exactly in section F. `hbm_cas_rd` counts **32-byte** units; DDR 64; UPI flit factor 64/9 is an *unverified* assumption (`6647545:tools/xengine_summary.py:41-49`).
7. **The vLLM patch is 4 added lines in `vllm/v1/worker/cpu_worker.py` (vLLM 0.34.0+cpu)**, env `VLLM_HBM_NODE_OFFSET` (=2 on Quadrant), applied by bind-mounting a patched copy of the whole file read-only over the container's file (`xengine-common.sh:785-786`). Full text in G.
8. **The Q8 repacker is hard-coded for 70B** (header tuple check, 80 layers, d=8192) and always emits an `output.weight`, so it breaks for the tied 1B model; it also needs a reference gs64 v3 file for the 256-byte header (`repack_q8.py:18-22,34,43`). Needs generalisation (H).
9. **TinyLlama.c can import the RedHatAI W8A8 per-channel checkpoint** (`tools/export.py --hf-w8a8`, v4 files, `develop:docs/building-and-testing.md:119`, `develop:docs/architecture.md:435-437`). That makes a numerically-matched Q8 treatment vs vLLM possible (an ADR candidate; not in the brief).

---

## B. Fairness rules and settings (as used in the old campaigns)

### B.1 Fairness rules (8B plan, `6647545:docs/results/xengine-8b.md:67-79`)

| Rule | How applied | Source line |
| --- | --- | --- |
| Best documented config per engine | llama.cpp threads/no-mmap/batch/FA/KV type; vLLM TP, thread binding, KV space, chunk size; every setting in manifest | 8b:71 |
| Small tuning pass only | llama.cpp 1S decode thread sweep (2-3 points) | 8b:72 |
| Threads | TinyLlama.c its default per socket; llama.cpp swept (1S) / all cores of the cpuset (2S, later tuned to 64); vLLM 55 cores per rank | 8b:73 |
| Prefix caching | off in vLLM and proven off (`vllm:prefix_cache_hits_total == 0`) | 8b:74, `xengine-common.sh:923`, `xengine_cell.py:360-371` |
| AMX proven | `EXE.AMX_BUSY` (and `AMX_OPS_RETIRED.INT8`) in each prefill window | 8b:75 |
| Placement proven | `numastat -p` + `/proc/PID/numa_maps` per run + HBM/DDR CAS split | 8b:76 |
| Format differences recorded | Q8_0 gs32 vs per-channel W8A8 + bf16 LM head; KV FP32 / F16 / BF16 | 8b:77 |
| Same-node comparisons | engines compared on one node only | 8b:78 |
| Failed cells | recorded, job continues | 8b:79 |
| 70B request rules | same ids, 128 greedy tokens, ignore EOS, context 8192, prefill batch limit 256, prefix caching off, each native request starts with an empty logical cache, 1 warm-up + 3 measured | `xengine-70b.md:16` |
| 70B timing | TTFT = submission with ids -> first greedy token; decode = 127 / (first->last token); native drivers use the same in-process timer; vLLM via local streaming HTTP (includes transport) | `xengine-70b.md:17` |
| Decisions | D1 Cache baseline both Flat-DDR and Cache; D2 Cache node timing-first (no privileged counters); D4 llama.cpp times random tokens (dense cost depends on length only); D5 vLLM HBM = patched variant, labelled; D6 thread counts | 8b:63-65, 8b:73, 8b:551, 8b:728 |

### B.2 TinyLlama.c settings

| Item | 8B campaign (`runq`, `--benchmark`) | 70B campaign (in-process driver) |
| --- | --- | --- |
| Binary / checkpoint | `runq`, `int8-v3.bin` (gs64 export), tokenizer-v2.bin (`xengine-common.sh:555`) | `xengine70-fp32` / `xengine70-q8` driver (`xengine70.sbatch:125-126,146`); `fp32-v3.bin`, `q8-gguf-v3.bin` (gs32 repacked) (`xengine70.sbatch:119-123`) |
| Env | `LLAMA_BACKEND=teams LLAMA_THREADS=56` + (Flat) `LLAMA_TOPOLOGY=explicit:0/2/0,1/3/1 LLAMA_PLACEMENT=<hbm\|ddr> LLAMA_SOCKETS=<1\|2>`; Cache: `LLAMA_SOCKETS=<s>` and for 2S `LLAMA_PLACEMENT=ddr` (`xengine-common.sh:492,544-552`) | `LLAMA_SOCKETS=2 LLAMA_THREADS=55 LLAMA_PREFILL_BATCH=256 LLAMA_PLACEMENT=ddr` (`hbm-only` for `*-hbm`) `LLAMA_PLACEMENT_STRICT=1 LLAMA_VERIFY_SAMPLES=16384`; all other `LLAMA_*` unset (engine defaults) (`xengine70.sbatch:127-146`) |
| Optional knobs | - | `TOPOLOGY KERNELS ATTN ATTN_DECODE KV_LAYOUT THP Q8_ACTIVATIONS` -> same-named `LLAMA_*`; `LEGACY=1` = `KERNELS=avx512 ATTN=tiled ATTN_DECODE=group KV_LAYOUT=head THP=off Q8_ACTIVATIONS=int8` (`xengine70.sbatch:15-21,128-143`); hybrid: `LLAMA_PLACEMENT=hybrid LLAMA_HYBRID_WEIGHTS_HBM_LAYERS=80 LLAMA_HYBRID_KV_HBM_LAYERS=80 LLAMA_HYBRID_PACKED=ddr` for the 70B HBM rows (`xengine70.sbatch:19-21`, `xengine-70b.md:59`) |
| Binding | 1S: `numactl --cpunodebind=0` (otherwise the engine takes all 112 CPUs as one team) (`xengine-common.sh:535,554`); engine binds its own memory (no `--membind`) | `taskset -c 0-54,56-110` (core 55 and 111 spare) (`xengine70.sbatch:146`) |
| CLI | `--context-length <ctx> --benchmark --prompt-file P -t 0 --seed 42 -n 0 --generation-length G --no-text --log-level info --json report.json` (no `--chat-template`) (`xengine-common.sh:555-557`) | `driver MODEL short.ids.txt long.ids.txt 8192 256` (`xengine70.sbatch:110`) |
| KV dtype | FP32 (`xengine-8b.md:77,199`) | FP32 (`xengine-70b.md:15,19`) |
| Prefill kernel | AMX-INT8 for Q8 W8A8, AVX-512 decode (`xengine-8b.md:43`) | FP32 run = AVX-512; Q8 AMX-INT8 gs32 on current tree (`xengine-70b.md:19,55`) |
| Verification | engine's own region check; `xengine_cell.py check-c` asserts weights region on the expected node, `verified == full`, 0 mismatched/missing pages, embedding on DDR node 0 (`xengine_cell.py:245-284`); 70B driver calls `engine_kv_stats(&model, position, 1, &kv)` and fails on wrong/missing pages (`native_c.c:24-27`) | same |

### B.3 llama.cpp settings

| Item | 8B (`llama-bench`) | 70B (in-process `native_cpp.cpp`) |
| --- | --- | --- |
| Pin | v1.0.0, build 12359, commit `b1b770d90`, gcc-toolset-14 (14.2.1; **gcc-toolset-13 -O3 builds a binary that crashes in the AMX kernel**), `GGML_NATIVE=ON`, OpenMP off (`xengine-8b.md:584`); full hash `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`, `GGML_OPENMP=OFF GGML_BLAS=OFF` Release (`xengine-70b.md:14`) | same |
| Model | Q8_0 GGUF 8 540 776 128 B from HF rev `0e9e39f`, converted by its own tools (`xengine-8b.md:584`) | `convert_hf_to_gguf.py ... --outtype q8_0` / `f32` (`xengine-70b.md:75-76`) |
| Flags | `-fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -lm none --repack 1 --cpu-strict 1 -C <mask> -t <T> -p N -n G -d D -r 3 -o json` (`xengine-common.sh:702-703`); depth via `-d` (untimed), llama-bench uses random tokens (`xengine-common.sh:571`) | `p.n_ctx=capacity; n_batch=n_ubatch=256; n_threads=n_threads_batch=110; type_k=type_v=GGML_TYPE_F32; mp.n_gpu_layers=0; mp.load_mode=LLAMA_LOAD_MODE_NONE` (`native_cpp.cpp:36-46`); flash attention not set (default) |
| Threads | 1S: 56, mask `0x00ffffffffffffff`; 2S: 64 (32 per socket) best of 8 layouts (jobs 5892194, 5892206: 112 thr 20.8, 96 thr 22.1, 64 thr 25.9 tok/s HBM) | 110 threads, strict cpumask from `sched_getaffinity` (must equal `threads`), `ggml_threadpool_new` + `llama_attach_threadpool` (`native_cpp.cpp:50-60`) |
| Placement | 1S: `numactl --cpunodebind=0 --membind=<2 hbm\|0 ddr>`; 2S: `--cpunodebind=0,1 --interleave=<2,3\|0,1>`; Cache: `--cpunodebind=0` only (`xengine-common.sh:608-615`). **No `--numa`** | `taskset -c 0-54,56-110 numactl --interleave=<0,1\|2,3>` (`xengine70.sbatch:155`); driver calls `llama_numa_init(GGML_NUMA_STRATEGY_NUMACTL)` (`native_cpp.cpp:35`) |
| AMX check | per configuration one `llama-completion -v` run: grep `AMX_INT8 = 1` in system_info and an `AMX` buffer line; FAIL otherwise (`xengine-common.sh:680-690`) | not found |
| Reps | `-r 3` inside each invocation after 1 warm-up; one invocation per (workload, repeat) so perf covers one invocation (`xengine-common.sh:567-570`, `8b:589`) | 1 warm-up request + 3 measured, same process |

### B.4 vLLM settings

| Item | 8B | 70B FP32 |
| --- | --- | --- |
| Pin | `0.34.0+cpu` Apptainer image (sha256 `3f5c8a7e...1f1b2`, torch 2.14.0+cpu), RedHatAI Meta-Llama-3.1-8B-Instruct-quantized.w8a8 rev `024e24cb`; kernel `CPUInt8ScaledMMLinearKernel` (SGL AMX kernel for M>4), bf16 LM head (`8b:585`) | stock `0.34.0+cpu`, NousResearch snapshot `d50656ee28e2c2906d317cbbb6fcb55eb4055a84`, `--dtype float32` (`70b:13-14`; `xengine70.sbatch:69`) |
| Server | `apptainer exec --cleanenv --no-home ... vllm serve /model --dtype bfloat16 --tensor-parallel-size S --max-model-len 8704 --max-num-seqs 1 --max-num-batched-tokens 8192 --no-enable-prefix-caching --seed 0 --generation-config vllm --kv-cache-memory-bytes 4G` (`xengine-common.sh:788-794`) | `--dtype float32 --tensor-parallel-size 2 --max-model-len 8192 --max-num-seqs 1 --max-num-batched-tokens 256 --enable-chunked-prefill --no-enable-prefix-caching --seed 1 --generation-config vllm --kv-cache-memory-bytes 4G` (`xengine70.sbatch:69-72`) |
| Env | `VLLM_CPU_OMP_THREADS_BIND` = `0-54` (1S) or `0-54\|56-110` (2S); `VLLM_CACHE_ROOT TORCHINDUCTOR_CACHE_DIR HF_HOME HF_HUB_OFFLINE=1 VLLM_LOGGING_LEVEL=INFO TOKENIZERS_PARALLELISM=false CXX=g++ HOME TRITON_CACHE_DIR XDG_CACHE_HOME` (`xengine-common.sh:775-794`); compiled mode (default); client pinned to spare core 55 | same bind `0-54\|56-110`, same env set (`xengine70.sbatch:65-68`) |
| Memory | 1S/2S HBM: patched variant only (`hbm:patched`, `VLLM_HBM_NODE_OFFSET=2`); `hbm:stock-membind` control (`numactl --cpunodebind=0 --membind=2`), D only; DDR/Cache stock (`xengine-common.sh:736-738,784-787`) | DDR stock |
| Lifecycle | one server per configuration, `/health` poll, 1 discarded warm-up request per workload, `numastat -p` + numa_maps summary of every worker, `/metrics` before/after (`xengine-common.sh:880-929`); startup about 190 s compiled | `/health` poll (deadline 1800 s), client `--warmups 1 --repeats 3`, `/metrics`, `numastat` per pid (`xengine70.sbatch:78-106`) |
| KV dtype | BF16 (`8b:77`) | FP32 (`70b:15`) |

---

## C. Results and lessons

### C.1 Key numbers (all medians of 3 repeats; "8b" = `6647545:docs/results/xengine-8b.md`, "70b" = `xengine-70b.md`)

Decode tok/s (D = 86-token prompt, 128 generated) / TTFT s (2048-token prompt), Flat HBM / Flat DDR (`8b:131-138`):

| Engine | S | Flat HBM | Flat DDR | Cache | Source |
| --- | --- | --- | --- | --- | --- |
| TinyLlama.c (runq gs64) | 1 | 51.9 / 2.258 | 29.8 / 2.526 | 46.3 / 2.523 | 8b:133 |
| TinyLlama.c | 2 | 99.1 / 1.366 | 55.9 / 1.494 | 79.2 / 1.590 | 8b:134 |
| llama.cpp (Q8_0) | 1 | 40.6 / 4.562 | 24.9 / 4.599 | 32.8 / 4.632 | 8b:135 |
| llama.cpp | 2 | 23.9 / 3.814 | 29.7 / 3.189 | 19.3 / 5.707 (untuned 112 thr) | 8b:136 |
| vLLM (HBM = patched) | 1 | 40.5 / 0.618 | 24.9 / 0.740 | 34.1 / 0.668 | 8b:137 |
| vLLM (HBM = patched) | 2 | 61.2 / 0.369 | 41.2 / 0.456 | 50.2 / 0.399 | 8b:138 |

Other 8B numbers:

| Quantity | Value | Source |
| --- | --- | --- |
| Prefill tok/s 2048, 1S HBM: TinyLlama.c / llama.cpp / vLLM | 932 / 449 / 3315 | 8b:149,152,155 |
| Prefill tok/s 8192, 1S HBM | 562 / 275 / 3004 | 8b:149,152,155 |
| 2S HBM prefill tok/s 2048 | 1564 / 537 / 5557 | 8b:158,161,164 |
| Long-context decode (L = 128 tokens at depth 8192) 1S HBM tok/s and L/D | TinyLlama.c 37.2 (0.72), llama.cpp 29.1 (0.72), vLLM 35.3 (0.87) | 8b:178,181,185 |
| Decode retention at depth 8192 vs KV dtype | 0.67-0.74 (FP32 KV), 0.72-0.84 (F16), 0.85-0.89 (BF16); "consistent with KV element size, not isolated" | 8b:199 |
| Bytes/token D, 1S HBM: TinyLlama.c / llama.cpp / vLLM patched | 7.72 / 8.72 / 7.87 GB (nominal 7.97, 7.97, 8.03) | 8b:214,216,219, 8b:207-208 |
| Bandwidth % of roofline D, 1S HBM / 1S DDR (TinyLlama.c) | 73% (400 GB/s) / 89% (232 GB/s) | 8b:214-215 |
| HBM over DDR decode speedup 1S: TinyLlama.c / llama.cpp / vLLM | 1.74 / 1.63 / 1.63 | 8b:434-436 |
| HBM over DDR prefill speedup 1S | 1.08-1.12 / 1.00-1.01 / 1.15-1.20 | 8b:434-436 |
| 2S/1S decode HBM: TinyLlama.c / llama.cpp / vLLM | 1.91 / 0.59 / 1.51 | 8b:296-298 |
| UPI GB per token (2S, D): TinyLlama.c / llama.cpp / vLLM (HBM) | 0.015 / 4.442 / 0.008 | 8b:296-298 |
| llama.cpp 2S remote traffic | 106 GB/s of UPI data, about twice the remote-HBM roofline (~50 GB/s); 4.44 of 8.82 GB/token (50.3%) | 8b:313-315 |
| Stock vLLM + `numactl --membind` HBM, 1S, D | 24.7 tok/s, 99.9% DDR reads (196.8 GB/s DDR vs 0.2 HBM); patched 40.5 tok/s, 99.9% HBM | 8b:184,257-258,275-279 |
| `--numa distribute` llama.cpp | 13.0 tok/s (worse than interleave 25.9) | 8b:544 |
| AMX_BUSY share of core cycles, prefill 2048 1S HBM | TinyLlama.c 5.1%, llama.cpp 4.6%, vLLM 20.8% | 8b:336,339,343 |
| AMX-busy cycles/token (ideal 6.82 M) | TinyLlama.c 6.59 M (0.97x), llama.cpp 13.32 M (1.95x), vLLM 7.19 M (1.05x) | 8b:362,364,366 |
| Decode AMX_BUSY | 0.0-0.1% of cycles in all engines (VNNI/AVX-512 decode) | 8b:375 |
| Package power per active socket | 339-366 W for every engine/tier; idle 140.1/133.5 W (pkg) 22.1/20.5 W (DRAM), node A | 8b:394,414-415 |
| HBM power in RAPL | not in DRAM domain (22.8 W vs 22.1 W idle while streaming 400 GB/s HBM); "either inside package or not measured" | 8b:419-424 |
| J/token decode 1S HBM / DDR (TinyLlama.c, pkg+DRAM both sockets) | 10.96 / 21.03 | 8b:400-401 |
| Perf overhead (repeat with perf / repeat without) | medians 0.994-1.001 on Flat nodes (extremes 0.935-1.042) | 8b:490-497 |
| Node-to-node anchor (TinyLlama.c 1S HBM D, node A vs B) | 1.004 decode, 0.997 prefill | 8b:441,505-506 |
| Spread of repeats | at most 3.4% for every Flat cell except TinyLlama.c 2S HBM P (6.2%) and 3 llama.cpp DDR cells (4.8-6.9%); Cache node up to 16% | 8b:199-200 |
| 70B FP32 DDR 2S, 547 / 2113 tokens, TTFT s and decode tok/s: TinyLlama.c | 13.625 / 1.766; 52.996 / 1.757 | 70b:29,32 |
| same, vLLM | 10.018 / 1.680; 37.782 / 1.671 | 70b:30,33 |
| same, llama.cpp | 22.704 / 1.027; 88.630 / 1.032 | 70b:31,34 |
| 70B Q8_0 gs32 DDR (current tree 70eb8b8) TinyLlama.c vs llama.cpp | TTFT 2.689 vs 5.928 s (547), 10.222 vs 23.716 s (2113); decode 5.928 vs 3.100, 5.755 vs 3.037 tok/s | 70b:46-49 |
| 70B Q8 HBM: TinyLlama.c hybrid 80/80 vs llama.cpp interleaved | decode 10.966 / 10.120 vs 2.704 / 2.639 tok/s; llama.cpp HBM is 12.8-13.1% slower than its DDR | 70b:50-53,61 |
| vLLM client TTFT vs server metric | +7.4 ms average (8 requests) | 70b:38 |
| 70B TinyLlama.c hbm-only | does not fit with the AMX packed copy: 83.0 GB (gs32) / 78.6 GB (gs64) per socket vs 56 GiB budget | 70b:59,143 |
| 70B FP32 greedy agreement | the entire 128-token continuation agreed across all three engines, every repeat, both shapes | 70b:36 |
| 70B Q8 TinyLlama.c vs llama.cpp agreement | all 128 tokens match on the long prompt; short continuations share the first 3 IDs; gs64 vs gs32 diverge at 4th ID of short | 70b:63 |
| 8B output sanity | no token-level cross-engine comparison ("texts need not agree token for token"); 6 llama.cpp 32-token greedy runs byte-identical | 8b:534-538 |

### C.2 Validation records (what was checked)

`8b:597-611`: cell status ok (63+63+60), per-cell `check.txt` PASS (366/378/336 lines), generated tokens == G (EOS not hit), prompt tokens exact, llama.cpp test shape/threads/reps/strict mask/no-mmap, prefix-cache hits == 0 for 7 configurations, **no multiplexing** (min enabled/running 100.00% over 64 706 / 69 072 / 8 205 intervals), placement proof tables (`8b:617-641`), memory mode (`flat-mode.json`, `cache-mode.json`), AMX_BUSY > 0 in all 34 Flat prefill windows (17+17) and 16 user-mode Cache windows, anchor ratio, independent verifier (max deviation 0.17%, `8b:707-713`). 70B: `70b:106-164` (jobs, prompt SHA-256, re-run on `70eb8b8`).

### C.3 Lessons learned (and where they are written down)

| Lesson | Evidence | Source |
| --- | --- | --- |
| Stock vLLM CPU rebinds each worker's memory to the NUMA node of its cores (DDR in Flat) and overrides `numactl --membind`; need patch | control cell: 99.9% DDR; worker log confirms rebinding | 8b:129,275-279,709 |
| llama.cpp `--numa distribute` puts threads on CPU-less HBM nodes in Flat mode; not used | 13.0 tok/s | 8b:57,544 |
| llama.cpp has no CPU tensor parallelism; 2S in one process with interleave = about half of reads over UPI; slower than 1S in HBM (0.59x) | table 8b:296-298, text 8b:311-317 | |
| UPI: flit-to-byte 64/9 is a PCM convention, **not verified**; consistent with llama.cpp's 50% remote share | 8b:323-325, `xengine_summary.py:46-49` | |
| `hbm_cas_rd` counts 32-byte units (calibrated: 15.4-15.6 GB/token at 64 B vs nominal 7.97 GB; 7.71-7.81 at 32 B; DDR 64 B ok). Older repository text using 64 B for HBM is 2x too high | job 5892172; `--calibrate` | 8b:282-287, 8b:684-686, `xengine_summary.py:41-45` |
| `AMX_OPS_RETIRED.INT8` reads 0 even where AMX runs; `EXE.AMX_BUSY` is the evidence (8.3e10 cycles over a llama-bench with AMX repack, 0 with `--repack 0`) | | 8b:330-331,610 |
| HBM power is not in the RAPL DRAM domain | | 8b:419-424 |
| Cache node has no privileged uncore/RAPL counters: timing-first, user-space `perf -p` counters only | | 8b:99,396,735 |
| llama.cpp AMX gap: its AMX kernel is busy for 1.95x the ideal tile cycles (cause not investigated); its AMX model buffer 8498 MiB = 8.91 GB for 7.97 GB per-token weights (interpretation, not profiled) | | 8b:232-233,378 |
| TinyLlama.c prefill is non-AMX-bound: 128 M core cycles per token vs 34 M (vLLM); AMX unit busy 5% vs 21% | Q8_0 group epilogue + attention suspected, not profiled | 8b:381-387 |
| vLLM 2S scaling 1.51x despite negligible UPI traffic; fixed per-step cost about 4 ms inferred, not profiled | | 8b:318-321 |
| Perf overhead is below noise on Flat nodes; first-run effect on Cache node | | 8b:485-499 |
| Kernel-mode stall, once per process, 6-14 s, starts about 8.6-9 s after the first forward; 1.5 s on 8B, up to 14 s on 70B; a decode window that overlaps it loses up to 46%; cause unknown, no `/proc/vmstat` counter moves | job 5950121 | `develop:docs/configuration.md:110-111`, `develop:docs/results/hbm-ddr-70b.md:168-185`, `develop:docs/results/hybrid-memory.md:19-20,218` |
| Prewarmed vs cold TTFT (70B 2S 2048 tokens, hybrid 80/80): 5.149 s vs 6.438 s median (cold range 5.44-14.37) | prewarm S = 30 s | `develop:docs/results/hybrid-memory.md:201,218`, `develop:docs/history/decisions.md:334-341` |
| vLLM first request in a configuration and the first process request are slow; one discarded warm-up request per workload used | | `xengine-common.sh:908-912` |
| The 86-token D prefill (0.06-0.17 s) is dominated by thread-team start-up, not used for any headline | | 8b:552-553 |
| Cache mode recovers most of HBM's decode gain (TinyLlama.c 75% of the way on 1S) and nothing in prefill | | 8b:478-479 |
| Process hygiene: `gcc-toolset-14` env must not be sourced in the shell that starts `sudo perf` (the sudo perf call fails); source it in the child bash and `exec` (pid stays the engine's) | | `xengine-common.sh:572-574,630-633` |
| Helper processes (sampler) pinned to the last CPU so they do not steal a worker core on 1S runs | `taskset -cp $XE_HELPER_CPU` | `xengine-common.sh:134-136,323` |

---

## D. Native timing loop design (6647545:tools/xengine70/)

### D.1 Shared loop `bench.h` (78 lines)

```c
typedef struct {
  void *ctx;
  const float *(*forward)(void *ctx, int *ids, int count, int pos, int logits);
  void (*reset)(void *ctx);          /* may be NULL */
  int vocab, batch, capacity;
} Bench;                                                       /* bench.h:8-13 */
static uint64_t now_ns(clockid_t clock);                       /* bench.h:15 clock_gettime, exit(2) on failure */
static int greedy(const float *logits, int vocab);             /* bench.h:22 first index of max (strict >), exit(2) on NULL */
static int requests(Bench *bench, const char *name, const char *ids_file); /* bench.h:32 returns count + generation - 1 */
```

Behaviour of `requests` (`bench.h:32-78`):

- Reads whitespace-delimited ids from a text file (`fscanf %d`); refuses `count + 128 > capacity`, ids outside `[0, vocab)`, empty file (`bench.h:40-46`). Generation length is a compile-time `enum { generation = 128 }` (`bench.h:33`).
- 4 requests per workload: `repeat 0` is the warm-up (`"warmup": repeat ? false : true`, `bench.h:68-69`), then 3 measured.
- Per request: `reset(ctx)` if non-NULL (`bench.h:49-50`); `start_wall = now_ns(CLOCK_REALTIME)`; `start = now_ns(CLOCK_MONOTONIC)` (`bench.h:53-54`, wall anchor first, then monotonic).
- **Prefill**: loop `pos` in steps of `rows = min(count-pos, batch)`; `logits = forward(ctx, ids+pos, rows, pos, pos+rows==count)`; logits requested only for the last microbatch (`bench.h:55-59`).
- `output[0] = greedy(logits, vocab)`; `first = now_ns(MONOTONIC)` taken **after** the first argmax (so TTFT includes sampling) (`bench.h:60-61`).
- **Decode**: for `i = 1..127`: `logits = forward(ctx, &output[i-1], 1, count + i - 1, 1); output[i] = greedy(...)`; `end = now_ns` after the last argmax (`bench.h:62-66`). The argmax over the vocab (CPU loop, 128 256 floats) is inside the timed decode.
- Output: one JSON line per request on stdout, flushed: `{"workload","repeat","warmup","prompt_tokens","generated_tokens","ttft_s","decode_s","start_epoch_ns","token_ids":[...]}` (`bench.h:67-74`). `ttft_s = (first-start)/1e9`, `decode_s = (end-first)/1e9`.
- **Not present**: per-token timestamps, markers, prewarm, EOS handling (it simply never looks at EOS, so "EOS ignored" is implicit), cross-check of output, any perf hook. Markers for the 70B runs did not exist at all (the 70B shell only samples `numastat -p` once the first JSON line appears, `xengine70.sbatch:162-166`).
- The summarizer defines decode_tps as `(128-1)/decode_s`, drops the warm-up, and requires exactly one warm-up + 3 measured with exact prompt lengths 547 and 2113 (`6647545:tools/xengine70/summarize.py:10-11,24-44`).

### D.2 TinyLlama.c driver `native_c.c` (32 lines) - API calls used

```c
#include "core/runtime.h"
static const float *forward(void *ctx, int *ids, int count, int pos, int logits) {
  Model *model = ctx;
  if (count == 1 && logits)
    return engine_forward(model, ids[0], pos);
  return engine_forward_batch(model, ids, count, pos, logits ? LOGITS_LAST : LOGITS_NONE);
}                                                              /* native_c.c:4-9 */
Model model = {0};
engine_load_context(&model, argv[1], capacity);               /* native_c.c:18 */
if (model.config.seq_len != capacity || engine_max_batch(&model) != batch) fail(...);  /* :19 */
Bench bench = {&model, forward, NULL /* no reset */, model.config.vocab_size, batch, capacity};
requests(&bench, "short", argv[2]); int position = requests(&bench, "long", argv[3]);
KvStats kv = {0}; engine_kv_stats(&model, position, 1, &kv);   /* :24-25 */
if (!kv.verified || kv.pages_wrong_node || kv.pages_missing) fail("Active KV page verification failed");
engine_free(&model);
```

- argv: `MODEL SHORT_IDS LONG_IDS CAPACITY BATCH` (5 args, `native_c.c:12-17`); everything else comes from `LLAMA_*` env.
- **KV reset between requests: none.** `reset == NULL`; each request restarts at `pos = 0` and overwrites. This is legal by the API contract ("the caller must have populated the prefix [0,pos0)", `runtime.h:109-110`). The BF16 K/V copy of `LLAMA_ATTN=amx` is invalidated from the position written (`develop:src/app/app.c:477-480` comment).
- Context is set by `engine_load_context(model, path, context)`; the driver asserts `config.seq_len == capacity` and `engine_max_batch == batch` (so `LLAMA_PREFILL_BATCH` must equal the requested batch).
- Load timing is not measured by the driver (`engine_load_context` is not wrapped); the app path records `timing_seconds.checkpoint_load`, `runtime_init`.
- Greedy: the driver's own `greedy()` over `float *` logits (not `sample_argmax`).
- Build: CMake target `xengine70-fp32` / `xengine70-q8` (`6647545:CMakeLists.txt`), `CC=gcc cmake -S $root -B $out/bin -DCMAKE_BUILD_TYPE=Release` then `--target xengine70-<precision>` (`xengine70.sbatch:125-126`). A later profiled variant `tools/xengine70/native_profile.c` (history only: `ec79a01`, removed in `134084b`) includes `profile.h` + `runtime.h` and uses `engine_forward_batch(model, ids+pos, rows, pos, last ? LOGITS_LAST : LOGITS_NONE)` and `engine_set_profiling` (`ec79a01:tools/xengine70/native_profile.c`).

### D.3 llama.cpp driver `native_cpp.cpp` (69 lines) - API calls used

```cpp
static const float *forward(void *ctx, int *ids, int count, int, int want_logits) {
  auto *context = static_cast<llama_context *>(ctx);
  static int8_t logits[256] = {};
  if (count > int(sizeof(logits))) exit(2);
  auto batch = llama_batch_get_one(ids, count);
  logits[count - 1] = want_logits;
  batch.logits = logits;
  int status = llama_decode(context, batch);
  logits[count - 1] = 0;
  if (status) exit(2);
  llama_synchronize(context);
  return want_logits ? llama_get_logits_ith(context, -1) : nullptr;
}                                                              /* native_cpp.cpp:7-21 */
static void reset(void *ctx) { llama_memory_clear(llama_get_memory(static_cast<llama_context *>(ctx)), false); }  /* :23-25 */
```

Setup (`native_cpp.cpp:33-61`): `ggml_backend_load_all(); llama_backend_init(); llama_numa_init(GGML_NUMA_STRATEGY_NUMACTL);` model params `n_gpu_layers = 0; load_mode = LLAMA_LOAD_MODE_NONE` (the **v1.0.0-era field**; no-mmap equivalent; check the pinned commit still has it); `llama_model_load_from_file`; context params `n_ctx = capacity; n_batch = n_ubatch = batch; n_threads = n_threads_batch = threads; type_k = type_v = GGML_TYPE_F32`; `llama_init_from_model`; verifies `llama_n_ctx == capacity` and `llama_n_batch == batch`; strict thread pool (`ggml_threadpool_params_default(threads)`, `cpumask` from `sched_getaffinity` requiring `CPU_COUNT == threads`, `strict_cpu = true`, `ggml_threadpool_new`, `llama_attach_threadpool(ctx, pool, nullptr)`); vocab from `llama_vocab_n_tokens(llama_model_get_vocab(model))`. Teardown: `llama_detach_threadpool; ggml_threadpool_free; llama_free; llama_model_free; llama_backend_free`. argv: `MODEL SHORT_IDS LONG_IDS CAPACITY BATCH THREADS` (6 args). Compiled by hand with `g++ -O3 -std=c++17` against `libllama.so.1.0.0 libggml.so.1.0.0 libggml-base.so.1.0.0 libggml-cpu.so.1.0.0` of `$cpp/build-g14/bin`, `-Wl,-rpath` (`xengine70.sbatch:148-152`).

- KV reset between requests: `llama_memory_clear(mem, false)` at the start of **every** request (`bench.h:49-50` calls `reset` also for the warm-up).
- Logits: only the last position's output flag is set (`batch.logits` array of int8, max batch 256, hence `batch > 256` is refused, `native_cpp.cpp:31`); positions are implicit (`llama_batch_get_one` continues the memory's position), the driver ignores the `pos` argument (`native_cpp.cpp:7`: unnamed `int`).
- `llama_synchronize` is called before reading logits.
- The same `bench.h` and the same `greedy()` serve both engines, so argmax cost and tie-break are identical.

### D.4 What the 8B campaign used instead

The 8B comparison did **not** use this in-process loop. It used each engine's own timer: TinyLlama.c `--benchmark --json` (`timing_seconds.time_to_first_token`, `throughput_tokens_per_second.*`), llama.cpp `llama-bench` JSON (`samples_ns`, `avg_ts`, `n_depth`; random tokens), vLLM the HTTP streaming client (`xengine-common.sh:537-565,699-713,931-943`; readers `xengine_summary.py:147-190`). The 70B drivers are the only place where one loop timed two engines.

---

## E. vLLM client `tools/xengine_vllm_client.py` (162 lines, stdlib + `tokenizers`)

- **Endpoint**: `POST /v1/completions` over a single `http.client.HTTPConnection` per request (`client:58-60`). Body: `{"model","prompt": <list of token ids>,"max_tokens": G,"min_tokens": G,"temperature":0,"stream":true,"ignore_eos":true,"return_token_ids":true,"stream_options":{"include_usage":true}}` (`client:53-56`).
- **Token ids**: `--ids-file` = JSON array, "used as is; length = prompt tokens" (`client:119,132-133,143`); without it the client builds ids from a base text (`BOS + tokens`, truncated/repeated) with `tokenizers`/`transformers` (`client:30-49`). The vLLM `prompt` field takes the id list directly, so no engine tokenizes the measured prompt.
- **Clock**: `time.perf_counter()`. `t_send` is taken immediately before `conn.request(...)` (`client:59-60`); because `HTTPConnection` connects lazily inside `request`, TCP connect is inside the TTFT window. `first = now - t_send` at the first SSE `data:` line carrying text or token_ids; each arrival `now = perf_counter()` taken right after `resp.readline()` (`client:70-93`). `t_end = perf_counter() - t_send` after the stream ends (`client:94`). `wall_time = time.time()` after the request returns (`client:149`).
- **Per-token arrivals**: `arrivals.extend([now - t_send] * n_new)` with `n_new = max(len(token_ids), 1 if text else 0)` (`client:88-89`). **If one SSE chunk carries several tokens they all get the same timestamp**; ITL from this client is only valid where chunk size is 1 (not checked in the old code; the 70B check asserts `len(token_ids) == len(token_arrivals) == gen_requested`, `xengine70.sbatch:97`).
- **Output per request** (JSONL): `t_send (0.0), http_status, t_first_token, token_arrivals[], t_end, n_chunk_tokens, usage_prompt_tokens, usage_completion_tokens, text, token_ids[], workload, prompt_tokens_sent, gen_requested, repeat, warmup, tag, wall_time, tpot_mean_s, decode_tok_per_s, ok` (`client:96-157`). `ok = (status == 200) and usage_prompt_tokens == n_in and usage_completion_tokens == gen` (`client:154-156`). Warm-ups are flagged `"warmup": true` (`--warmups`, default 1; `--repeats`, default 3).
- **Transport overhead**: no in-client measurement. It was measured by comparing the client TTFT with vLLM's server-side metric: **+7.4 ms on average over 8 requests** (`70b:38`). Also: client pinned to a spare core (`taskset -c 55`, `xengine70.sbatch:87`, `xengine-common.sh:824`).
- The server's prefix-cache counter is checked after each configuration (`xengine_cell.py:360-371`).
- Marker derivation for vLLM: `prefill_start = wall_time - t_end`, `first_token = send + t_first_token`, `decode_end = send + arrivals[-1]` (`xengine_cell.py:142-155`).
- In-process vLLM (the brief's preferred option) is **not found** in the prior art; every vLLM number was HTTP-streamed.

---

## F. perf, RAPL and markers (exact strings)

### F.1 Event groups (`6647545:scripts/lib/xengine-common.sh`)

```
XE_MEM_EVENTS='uncore_imc/event=0x05,umask=0xcf,name=ddr_cas_rd/,uncore_type_14/event=0x05,umask=0xcf,name=hbm_cas_rd/,unc_upi_rxl_flits.all_data,unc_upi_txl_flits.all_data,power/energy-pkg/,power/energy-ram/'
                                                                                           # line 39
XE_COMPUTE_EVENTS='cycles,ref-cycles,instructions,EXE.AMX_BUSY,power/energy-pkg/,power/energy-ram/'   # line 40
XE_USER_EVENTS='cycles,instructions,EXE.AMX_BUSY'          # line 42, Cache node, user-space per-process
XE_PERF_INTERVAL_MS=200                                    # line 43
# XE_AMX_OPS=1 (default) replaces COMPUTE with (line 132):
'cycles,ref-cycles,instructions,AMX_OPS_RETIRED.INT8,EXE.AMX_BUSY,power/energy-pkg/,power/energy-ram/'
```

Write-side CAS events (other scripts at the same revision): `uncore_imc/event=0x05,umask=0xf0,name=ddr_cas_wr/,uncore_type_14/event=0x05,umask=0xf0,name=hbm_cas_wr/` (`6647545:scripts/hbm-ddr.sbatch`-family: `concurrent-tiers.sbatch:165`, `hbm-ddr-research.sbatch:98`, `hybrid-campaign.sbatch:269`); read events with identical strings at `hbm-ddr-research.sbatch:97`, `hybrid-campaign.sbatch:268`, `cresco8-common.sh:105`. A profiling driver used `perf stat -a --per-socket -I 50 -x,` (`6647545:docs/results/ttft-70b-diagnosis.md:159`).

PMU names: DDR CAS = `uncore_imc` (event 0x05, umask 0xcf = CAS_COUNT.RD; note in `xengine_summary.py:41`); HBM CAS = `uncore_type_14` (same encoding, `8b:670`); UPI = `unc_upi_rxl_flits.all_data` / `unc_upi_txl_flits.all_data` (perf alias names, not raw); RAPL = `power/energy-pkg/`, `power/energy-ram/`; `EXE.AMX_BUSY` is used **by perf alias name only**. **Raw encoding of `EXE.AMX_BUSY`: not found in either revision** (no `r02b7`/`0x02b7` string in `git grep` over 6647545 or develop).

Capture command (Flat nodes; `xengine-common.sh:271-272,390-394`):

```
sudo -n /usr/bin/perf stat -a --per-socket -I 200 -x, -e <GROUP> -o <cell>/perf.csv -- tail -s 0.1 --pid=<engine pid> -f /dev/null
```
(perf is attached to the engine's lifetime by `tail --pid`; it is started right after the engine, `perf_start_ns` recorded). Cache node (no privileged counters): `uperf stat -I 200 -x, -e <USER> -o perf.csv -- <command>` (wrapper) or `-p <worker pids>` attach for vLLM (`xengine-common.sh:273-278,385,396-401`). Availability probe: `sudo -n perf stat -a -x , -e "$XE_MEM_EVENTS" -- true` (`xengine-common.sh:211`).

### F.2 Split across repeats, idle baseline

- Repeat 1 = MEM, repeat 2 = COMPUTE, repeat 3 = none (timing only); Cache node: repeat 1 = USER, rest none (`xengine-common.sh:232-241`).
- No multiplexing verified by enabled/running % of every interval: minimum 100.00% (`8b:606`). `min_pct_running` is a column of `runs.csv` (`xengine_summary.py:14-18`).
- Idle baseline: `sudo -n perf stat -a --per-socket -I 1000 -x, -e "$XE_MEM_EVENTS" -o OUT/idle-baseline.perf.csv -- sleep 10`, once per job, before any engine, Flat nodes only (`xengine-common.sh:218-230`); idle power = total joules / duration per socket (`xengine_summary.py:128-143`), subtracted for `joules_per_token_net`. Idle numbers: 140.1/133.5 W pkg, 22.1/20.5 W DRAM (node A) (`8b:394`).

### F.3 Byte calibration

| Counter | Bytes per count | Where verified |
| --- | --- | --- |
| `ddr_cas_rd` | 64 | DDR 7.86-7.85 GB/token vs nominal 7.97 GB (`8b:684-685`) |
| `hbm_cas_rd` | **32** | job 5892172 and this campaign's `--calibrate`: HBM 15.418/15.609 GB per token at 64 B (x1.935/1.959), 7.709/7.805 at 32 B (0.968/0.980), 1S, D, TinyLlama.c (`8b:282-284,684-685`); cross-engine HBM/DDR GB-per-token ratio 0.982/0.995/0.991 (`8b:238`) |
| UPI data flit | 64/9 B (`UPI_DATA_FLIT_BYTES`) | **assumption** (PCM convention), consistency check only (`xengine_summary.py:46-49`, `8b:323-325`) |
| core clock | `NOMINAL_GHZ = 1.9` (ref-cycles rate) | `xengine_summary.py:50` |
| per-token nominal | 7.97 GB (`NOMINAL_GB_PER_TOKEN = 7.97`, 8B Q8_0 gs32: 7 974 764 544 B) | `xengine_summary.py:51`, `8b:673` |

Re-verification is needed for any other model (nominal bytes) and ideally for UPI flit bytes.

### F.4 Markers and window cutting (`6647545:tools/xengine_cell.py:29-70`)

- The job writes `anchors` (key=value, epoch ns from `date +%s%N`): `launch_ns` (just before the engine is backgrounded), `end_ns` (right after `wait` returns), `perf_start_ns`, `perf_mode` (`sys|wrap|attach|none`), `load_end_seen_ns` (first time a 20 ms poller sees the engine's end-of-load string on stderr: `CELL_LOAD_PATTERN='placement='` for TinyLlama.c), plus engine-specific anchors (`xengine-common.sh:408-413`).
- `markers.json` per engine (`derive_markers_*`, `xengine_cell.py:116-177`):
  - TinyLlama.c: from its report `timing_seconds` placed on `load_end_seen_ns`: `tokenize_start = load_end_seen`, `prefill_start = + prompt_tokenization`, `first_token = + time_to_first_token`, `decode_end = first_token + (total_inference - ttft)`; fallback placed backwards from `end_ns`. (Today the report carries `phase_epoch_ns` prefill/decode start/end directly: `develop:docs/configuration.md:187-189,217`.)
  - vLLM: from client `wall_time`, `t_end`, `t_first_token`, `token_arrivals[-1]`.
  - llama.cpp (llama-bench has no hooks): only the **last** repetition is placed, backwards from process exit minus an assumed 0.05 s teardown.
  - Uncertainty of any window edge: about 0.1 s (`xengine_cell.py:69-70`).
- Perf clock alignment: `perf -I` stamps are seconds since counting started; align at the end: `perf_t0_ns = end_ns - last_perf_stamp + 0.05 s` (half the `tail -s 0.1` poll); the launch-based estimate is stored too (`perf_t0_launch_ns`) and the difference reported as `perf_clock_skew_s` (range -0.25..-0.10 s on Flat nodes; up to +0.71 s in Cache wrapper mode) (`xengine_cell.py:66-70,180-196`, `8b:647-654`).
- Window summation: for every interval overlapping [a,b], value x overlap / interval length (partial intervals prorated); `window_cover`, `min_pct_running` reported (`xengine_summary.py:11-18,111-125`).
- Placement sampling helper (`xengine_sampler`, `xengine-common.sh:321-355`): after load end, `numa_maps` summary (`xengine_cell.py:382-426`: pages-to-bytes per NUMA node split by `file|heap|stack|anon`, top 8 mappings), then `numastat -p PID` about `XE_MIDRUN_S=1.0` s later; runs on the last CPU.
- Cell directory layout (`xengine-common.sh:10-12`): `stdout stderr report.json perf.csv perf.err perf.cmd anchors markers.json numa_maps.json numastat.txt check.txt cmd.txt cell.json`.
- Counter-derived columns: GB/s per tier per socket, GB per token, UPI GB, RAPL watts, J/token (raw and `_net`), `amx_busy_cycles`, `ghz_eff = cycles/ref-cycles x 1.9`, `ipc`, `amx_busy_share` (`xengine_summary.py:19-28`).

---

## G. vLLM HBM patch `6647545:scripts/vllm/numa-hbm.patch` (full text, 14 lines)

```diff
--- a/vllm/v1/worker/cpu_worker.py
+++ b/vllm/v1/worker/cpu_worker.py
@@ -58,7 +58,10 @@
 
         # On s390x, numa_node may be a synthetic book ID that doesn't
         # correspond to a real memory node. Fall back to first visible node.
-        if cpu_core.numa_node in allowed_memory_nodes:
+        _hbm_off = int(os.environ.get("VLLM_HBM_NODE_OFFSET", "0"))
+        if _hbm_off and cpu_core.numa_node + _hbm_off in allowed_memory_nodes:
+            memory_node = cpu_core.numa_node + _hbm_off  # HBM node of this socket
+        elif cpu_core.numa_node in allowed_memory_nodes:
             memory_node = cpu_core.numa_node
         else:
             logger.warning(
```

- **Target**: vLLM `0.34.0+cpu` (`xengine-common.sh:743`), file `vllm/v1/worker/cpu_worker.py`, the block that picks `memory_node` from `cpu_core.numa_node` (line ~58-65 of that release; the hunk is unified-diff `@@ -58,7 +58,10 @@`, context lines are the s390x comment). The enclosing function name is **not in the patch text** (not found). Whether the pinned release for the new work still has this block: unknown, must be re-checked.
- **Fixed offset**: `VLLM_HBM_NODE_OFFSET=2`: on the Quadrant node DDR node s -> HBM node s+2 (`xengine-common.sh:492,786`). The patch only adds a constant to the core's NUMA node, with no topology lookup: wrong on SNC4. `os` must already be imported by that module (assumed, not checked here).
- **How it was applied**: not with `patch`; a patched copy of the whole file (`VLLM_PATCHED_WORKER`) is bind-mounted read-only over `/opt/venv/lib/python3.12/site-packages/vllm/v1/worker/cpu_worker.py` inside the Apptainer image (`xengine-common.sh:785-786`); `vllm_environment` records the patch sha256 (`:855-857`, `42efd365...66a6a`, `8b:585`). The process using the patch must have the HBM nodes in its allowed memory set.
- **Evidence it works**: patched 1S: 18.13 GiB on node 2; 2S: 11.32 GiB node 2 + 11.35 GiB node 3; 99.9% of reads from HBM; the stock control: 15.59 GiB on node 0, 0.25 on node 2 (`8b:617-626`, `8b:275-279`).
- How `numactl --membind` gets overridden is evidenced only by the control run and the server log ("the control cell's server log confirms vLLM re-binds to its CPUs' node", `8b:709`); the log text is not reproduced in the repo.

---

## H. Q8 repack `6647545:tools/xengine70/repack_q8.py` (58 lines)

- **Usage**: `repack_q8.py GGUF REFERENCE OUTPUT` (`:13-16`), run as `PYTHONPATH="$CPP/gguf-py" python3 ... q8_0.gguf int8-v3.bin q8-gguf-v3.bin` (`xengine-70b.md:77-78`). Needs `gguf` (llama.cpp's gguf-py) and numpy.
- **Reads**: the GGUF via `GGUFReader`; the 256-byte header of a *reference* v3 gs64 Q8 file (`:18-19`).
- **Header check** (hard-coded 70B): `struct.unpack_from("<12I", header) == (0x616B3432, 3, 8192, 28672, 80, 64, 8, 128256, 131072, 1, 0, 64)` i.e. magic, version 3, dim, hidden, layers, heads, kv heads, vocab, max ctx, precision=1, shared=0, group size 64 (`:20-22`; layout matches `develop:docs/architecture.md:417-419`). It then overwrites byte offset 44 (group size) with **32** (`:23`).
- **Output order** (`:25-34,36-54`): 256-byte header; FP32 norms: `blk.{i}.attn_norm.weight` for all layers, then `blk.{i}.ffn_norm.weight` for all layers, then `output_norm.weight` (each checked `F32`, shape `(d,)`, `:40-42`); then weights in order `token_embd.weight`, then kind-major over layers `attn_q, attn_k, attn_v, attn_output, ffn_gate (=W1), ffn_down (=W2), ffn_up (=W3)`, then `output.weight`. Matches the v2/v3 Q8 payload order (`develop:docs/architecture.md:430-431`). Shapes: q (d,d), k and v (kv=1024, d), o (d,d), gate/up (hidden, d), down (d, hidden), vocab (vocab, d); GGUF `tensor.shape == (columns, rows)` (`:45`).
- **Block mapping**: GGUF Q8_0 blocks are viewed as a numpy dtype `[("scale","<f2"),("q","i1",(32,))]` (34-byte records: FP16 scale + 32 int8) (`:25,47`). For each tensor it writes **all int8 values first** (`records["q"]`, `:48-51`) **then the scales widened to `<f4`** (`:52`). No requantisation: values bit-exact, scales exact (fp16 -> fp32 is lossless). It refuses `-128` (outside the engine's [-127,127]) (`:49-50`).
- **Embeddings / lm_head**: `token_embd.weight` and `output.weight` are both written as Q8_0 matrices (both required to be `Q8_0`, `:45`); **`output.weight` is always read**, so a tied-embedding model (Llama 3.2 1B; no `output.weight` in its GGUF) fails with a KeyError, and the header's `shared` field is never updated (stays whatever the reference file had).
- **Norms**: F32 only (`:40`). RoPE ordering: the doc claims the repacker "preserves the RoPE ordering used by both engines" (`xengine-70b.md:19`); the repacker itself does no permutation. TinyLlama.c states that HF Q/K rows are unpermuted separately and adjacent pairs are rotated (`develop:docs/architecture.md:378-381`), llama.cpp's converter permutes HF Q/K, so the match is a property of the converter + engine, not of this script. Not independently verified here.
- **Generalisation needed for 1B/8B**: derive header from GGUF metadata instead of a gs64 reference; support tied embeddings; parametrize layers/dims. `tools/export.py` has no group-size CLI flag (`--int8` always writes gs64 with a halving backoff, `develop:tools/export.py:213,227-229`, `develop:docs/building-and-testing.md:118-119`), so gs32 has to come from this repack route.
- **Engine support for gs32**: AMX-INT8 batched prefill takes "group size a multiple of 64, or 32 when dim and hidden_dim are multiples of 128" (`develop:docs/architecture.md:67`); results `docs/results/gs32-amx.md` on develop (8B decode 24.6 to 48.0 tok/s 1S per `70b:149`).
- **Alternative Q8 route found**: `export.py --int8 --per-channel` (v4) and `--hf-w8a8` (compressed-tensors W8A8 import: int8 values and per-output-channel scales kept exactly; -128 clamped to -127 and counted; embedding/norms/ignored lm_head FP32) (`develop:tools/export.py:461-464`; `develop:docs/building-and-testing.md:119`). This is the same RedHatAI checkpoint family vLLM used (8b:585).

---

## I. Current TinyLlama.c (develop c5c73e3)

### I.1 Runtime API (`develop:src/core/runtime.h`, identical to 6647545)

```c
extern const int engine_q8;                                                                  /* :105  0 in run, 1 in runq, fixed per executable */
void engine_load_context(Model *model, const char *path, int context);                      /* :106 */
void engine_plan_context(Model *model, const char *path, int context);                      /* :107 */
float *engine_forward(Model *model, int token, int position);                                /* :108 */
float *engine_forward_batch(Model *model, const int *tokens, int count, int pos0, LogitsWanted want); /* :114 */
int engine_max_batch(const Model *model);                                                    /* :115 */
void engine_set_profiling(Model *model, int enabled);                                        /* :117 */
void engine_kv_stats(Model *model, int position, int verify, KvStats *out);                  /* :125 */
void engine_free(Model *model);                                                              /* :126 */
const char *engine_precision(void);                                                          /* :127 */
int engine_group_size(void);                                                                 /* :128 */
#ifdef LLAMA_ENABLE_SYNTHETIC_KV
void engine_synthetic_kv(Model *model, int positions);                                       /* :121 */
#endif
typedef enum { LOGITS_NONE, LOGITS_LAST, LOGITS_ALL } LogitsWanted;                          /* :76 */
```

Contract (`runtime.h:109-113`): "Append count tokens at pos0; the caller must have populated the prefix [0,pos0). count must be 1..engine_max_batch(), and the complete range must fit the context. LAST returns vocab floats, ALL returns count*vocab floats in row order, NONE returns NULL. Storage belongs to the model and is invalidated by the next forward." `architecture.md:251-267` (section 7.1) restates it; all input tokens and the range are validated before any KV write.

- **`engine_forward_batch` still exists with the same signature as 6647545: yes.** Unchanged `native_c.c` would compile against `develop` (it uses only `core/runtime.h`, `Model`, `engine_load_context`, `engine_max_batch`, `engine_forward`, `engine_forward_batch`, `LOGITS_*`, `KvStats`, `engine_kv_stats`, `engine_free`, `fail`) when built inside the tree with `-Isrc`.
- **Reset KV / position**: no function; positions are caller-controlled and restarting at 0 overwrites (`runtime.h:109`).
- **Logits**: `engine_forward` returns `float*` (vocab_size floats); `engine_forward_batch` per `LogitsWanted`. Vocab = `model.config.vocab_size` (`Config`, `runtime.h:9-16`).
- **Model load**: `engine_load_context(model, path, context)`; `engine_plan_context` = plan-only without weights (`--plan-only`). The tokenizer is separate (`build_tokenizer`, `runtime.h:147`), unnecessary for a token-ID driver.
- **Placement query**: `engine_kv_stats(model, position, verify, &KvStats)` (KV reserved/active/resident bytes, node, `verified`, `pages_wrong_node`, `pages_missing`, BF16 copy bytes) (`runtime.h:78-90`); `Metrics.sockets`, `Metrics.placement_owned`, `kv_prompt/kv_final` exist as globals (`runtime.h:174-199`). The full placement/region/topology/team report is built inside `src/app/report.c:153-260` from internal accessors (`numa_topology_try`, `region_history_count/at`, `pool_summary`, `tp_placement_report`) declared in `src/system/numa.h:55,58,143-144`, not in `runtime.h`.
- **Metrics**: `Metrics metrics` global with `prefill_start_ns/prefill_end_ns/decode_start_ns/decode_end_ns` "epoch markers for generate mode" (`runtime.h:180`), but `configuration.md:217` says they are "on the monotonic clock": wording differs (check which clock `epoch_ns()` uses before relying on them).
- `Model.max_batch`, `prefill_logits`, `prefill_gemm`, `prefill_kernel` (string of the kernel in use), `prefill_bf16` give the resolved prefill settings (`runtime.h:92-102`).

### I.2 Environment variables (`develop:docs/configuration.md`; values "default first")

| Variable | Values / meaning | Line |
| --- | --- | --- |
| `LLAMA_SOCKETS` | `2` on a dual-socket HBM node, else `1`; tensor parallelism over two sockets. Unset: 2 only on a discovered topology whose two sockets each have an allowed HBM node, with auto topology and `LLAMA_PLACEMENT` unset or `hbm`. Job bound to one socket (`numactl --cpunodebind`) keeps 1 | 94, architecture.md:64 |
| `LLAMA_PLACEMENT` | `file` (default 1 socket) \| `hbm` (default 2 sockets on an HBM node) \| `ddr` \| `hbm-only` \| `hybrid`. `ddr`/`hbm-only`/`hybrid` use the owned loader + startup planner; `file` and `hbm` keep legacy behaviour | 96, 138-141 |
| `LLAMA_PLACEMENT_STRICT` | `1` = explicit tier placement, require page-placement verification; else `0`. `hbm-only` and `hybrid` require strict. `ddr` with strict `0` = legacy fallback | 97, 141 |
| `LLAMA_KERNELS` | `auto` (AVX-512 where available; AMX for batched prefill where it can run: AMX-INT8 for `runq` W8A8, AMX-BF16 with `LLAMA_PRECISION=bf16`, never for plain FP32), `scalar`, `avx512`, `amx` (AVX-512 for all but prefill GEMMs) | 57 |
| `LLAMA_PRECISION` (`run` only) | `fp32`, `bf16` (BF16-packed prefill; decode stays FP32) | 58 |
| `LLAMA_Q8_ACTIVATIONS` (`runq`) | `int8` (W8A8, default), `fp32` (W8A32, never batched GEMM) | 59 |
| `LLAMA_PREFILL_BATCH` | M tokens per forward pass, capped at the context. Default: 128 FP32 1S, 64 FP32 2S, 1024 W8A8 on AMX-INT8, 256 other W8A8 kernels and BF16; 1 on scalar kernels / `LLAMA_PREFILL_GEMM=off` / W8A32 | 73, architecture.md:66 |
| `LLAMA_PREFILL_GEMM` | `auto`, `on`, `off` | 74 |
| `LLAMA_PREFILL_LOGITS` | `last`, `all` (diagnostic; planned placement needs `all` to admit ALL storage) | 75, 183 |
| `LLAMA_ATTN` | `tiled`, `split`, `amx` (default `amx` for `runq`, `tiled` otherwise; AMX flash attention keeps a persistent BF16 copy of K/V; decode still reads the FP32 cache) | 65 |
| `LLAMA_ATTN_DECODE` | `split`, `group` | 66 |
| `LLAMA_KV_LAYOUT` | `head` (default), `rows` | 67 |
| `LLAMA_BACKEND` | `teams` (only value) | 91 |
| `LLAMA_THREADS` | N team size (default: every allowed CPU for one team; each socket's allowed physical cores with two sockets) | 92 |
| `LLAMA_TOPOLOGY` | `auto`, `virtual:SxT` (S fake unpinned sockets of T threads, tests; reports carry `simulated: true`), `explicit:C0/H0/D0,C1/H1/D1` (package/HBM/DDR nodes) | 93, 184-185 |
| `LLAMA_TEAM_FANOUT` | `8`, `0`, N <= 64 | 95 |
| `LLAMA_HBM_BUDGET_GIB` | `56` per socket; `LLAMA_DDR_BUDGET_GIB` optional lower DDR ceiling | 98, 167 |
| `LLAMA_THP` | `off`, `on`, `never` | 99 |
| `LLAMA_VERIFY_SAMPLES` | `0` (every page) or N sampled pages per region | 100 |
| `LLAMA_KV_VERIFY` | `1`, `0` | 101 |
| `LLAMA_HYBRID_WEIGHTS_HBM_LAYERS`, `LLAMA_HYBRID_KV_HBM_LAYERS` | `auto` or exact count of initial layers in HBM | 144-147 |
| `LLAMA_HYBRID_CLASSIFIER` | `auto\|hbm\|ddr` | 149 |
| `LLAMA_HYBRID_PACKED` | `hbm\|ddr` (packed prefill weights) | 150 |
| `LLAMA_HYBRID_SPLIT`, `LLAMA_HYBRID_DDR_FRACTION`, `LLAMA_HYBRID_DDR_CORES` | `layers\|rows` (rows: Q8 only, concurrent tiers), fraction `auto\|x (<=0.9)`, DDR cores `1 <= n < threads` | 153-165 |
| `LLAMA_BENCH_PREWARM_SECONDS` | `0` (off). Only with `--benchmark`; 0..3600. Untimed forward passes of the first `min(prompt,1024)` tokens from position 0 until S seconds of compute; "S = 30 is a margin over the longest stall seen"; report fields `parameters.bench_prewarm_seconds`, `timing_seconds.bench_prewarm` | 110, `app.c:169-175,469-488` |
| `LLAMA_PROFILE`, `LLAMA_TP_CHECK`, `LLAMA_TOKENS_OUT=FILE` | diagnostics; `LLAMA_TOKENS_OUT` writes prompt and generated ids as JSON (generate mode) | 107-109 |
| `LLAMA_SYNTHETIC_KV*` | only in `-DTINYLLAMA_SYNTHETIC_KV=ON` builds | 111 |
| test-only | `LLAMA_LOADER_CHUNK`, `LLAMA_LOADER_MAX_READ`, `LLAMA_SYSFS_ROOT`, `LLAMA_NUMA_FAULT` | 112-113 |
| Retired (setting them is an error) | `LLAMA_FP32_LAYOUT`, `LLAMA_TP_FUSED/REDUCE/TEAM_JOIN`, `LLAMA_TP_TRACE`, `LLAMA_BF16_DROP_FP32`, non-`teams` `LLAMA_BACKEND`, `LLAMA_GEMV_SCHED`, `LLAMA_ATTN_ROW_BLOCK/...`, `LLAMA_ATTN_WORKSPACE_MIB`, `LLAMA_GEMM_KC`, `LLAMA_TOPOLOGY_ALLOW_FAR_HBM`, `LLAMA_TP_BATCH_REDUCE=wo`, `LLAMA_GEMV_STAGGER=0`, `LLAMA_Q8_KB_ORDER=chunks`, `LLAMA_Q8_GEMM=pipelined` | 115-134 |
| Other Q8 knobs | `LLAMA_SWIGLU_EXP`, `LLAMA_Q8_GEMM` (`skewed`\|`chunk`), `LLAMA_Q8_KB_ORDER`, `LLAMA_GEMV_STAGGER`, `LLAMA_TP_BATCH_REDUCE` (`interleaved`\|`barrier`) | 60-64 |

**KV dtype**: no knob found. `git grep` for kv dtype/bf16/f16 in `configuration.md` and `architecture.md` finds only the BF16 *copy* for `LLAMA_ATTN=amx` (`configuration.md:175-178`); the KV cache is FP32 (consistent with `8b:199,209`). So "matched KV" cells can only match to FP32 (llama.cpp `-ctk f32 -ctv f32`, vLLM `--dtype float32`).

**Placement report format** (`--json`, schema_version 2; `configuration.md:191-220`): sections `status/error/stop_reason`, `model`, `system`, `build` (compiler, mode, flags, kernels, attention, kv_layout, ..., `amx_permission`), `parameters`, `tokens`, `timing_seconds`, `throughput_tokens_per_second`, `profile_seconds`, `runtime` (backend, sockets, placement, thp, precision_mode, prefill_batch, prefill_logits, kernels_prefill), `topology` (per socket: package, cpus, ddr_node, hbm_node, ddr_allowed, hbm_allowed, classification; mems_allowed), `teams`, `regions` (role, socket, node, bytes, THP, `verified` full/sampled/unverified, pages_queried/mismatched/missing), `kv`, `placement_plan` (null for legacy modes), `phase_epoch_ns` (prefill_start/end, decode_start/end), `prefill`, `memory_bytes`. `python3 tools/check_placement.py REPORT --planned` checks it (`:171`). `--plan-only` prints the plan as JSON without loading weights (`:168-170`).

### I.3 Executables, flags, report

- `run CHECKPOINT [options]` (FP32) and `runq CHECKPOINT [options]` (Q8_0); `-h` lists. Options (`configuration.md:12-22`): `-z PATH` tokenizer; `-m generate|chat`; `-i|--prompt TEXT`; `--prompt-file PATH`; `-y TEXT`; `--chat-template`; `-t FLOAT` temperature (0 = greedy); `-p FLOAT`; `-s|--seed INT`; `--context-length INT` (default `min(model context, 4096)`); `-n INT` (max forward passes including prompt); `--generation-length INT`; `--benchmark`; `--no-text`; `--json PATH`; `--warm-context INT`; `--plan-only`; `--log-level LEVEL`.
- `--benchmark`: non-interactive, default prompt "Once upon a time", seed 1, 128 output tokens unless overridden, **preserves EOS/EOT stopping and never pads** (so exact output length is not forced; the old `check_c` verified `generated_output == G` and `stop_reason == generation_limit`, `xengine_cell.py:254-258`) (`configuration.md:29-33`).
- **No token-ID prompt input** in the CLI: prompts come from text/tokenizer (`app.c` flag list, lines 78-139; grep for token ids input: only `LLAMA_TOKENS_OUT` output). So `--benchmark --json` cannot be fed the exact ID manifest as a cross-check without a text round trip.
- `--warm-context N` (generate mode): N untimed forward passes of the prompt tokens repeated (BOS only at position 0) in microbatches of `LLAMA_PREFILL_BATCH`, no logits, outside prefill/TTFT/inference time; N must be < context (`configuration.md:40-44`, `app.c:436-465,494-518`). Report: `parameters.warm_context`, `timing_seconds.warm_context`, `kv.after_prompt`.
- `timing_seconds` boundaries (`configuration.md:226-240`): `checkpoint_load`, `tokenizer_init`, `runtime_init`, `prompt_tokenization`, `prefill`, `decode`, `total_inference`, `end_to_end`, `time_to_first_token` (tokenization start -> first non-stop token, before printing; includes tokenisation and first sample), `average_decode_step`, `bench_prewarm`, `warm_context`, `weight_pack`, `placement_populate`, `placement_verify`. All `CLOCK_MONOTONIC`. `throughput_tokens_per_second.decode = decode_steps / decode` (127 for 128 tokens).
- No per-token timestamps in the report (`LLAMA_PROFILE` gives per-phase sums).

### I.4 Checkpoint formats and export

- v3 header, 256 bytes: magic 0x616b3432 + version 3 at 0/4; dim, FFN dim, layers, query heads, KV heads, vocab, max context at 8..32; precision (0 FP32 / 1 Q8_0), shared classifier (0/1), group size (0 for FP32) at 36/40/44; eps/theta/rope type 48/52/56; factor/low/high/original context 60..72; max context repeated 76; head dim 80; BOS/EOS/EOT/EOM 84..96; name 100..227 (`develop:docs/architecture.md:410-425`).
- FP32 payload order: embedding; attn norms; Wq,Wk,Wv,Wo (kind/layer); FFN norms; W1,W2,W3; final norm; optional classifier. Q8_0 payload: norms (FP32) first, then embedding, Wq/Wk/Wv/Wo/W1/W2/W3 by kind/layer, optional classifier; each matrix = int8 bytes then FP32 per-group scales, no padding (`architecture.md:427-431`).
- Export: `python tools/export.py OUT --hf SNAPSHOT --version 3` (FP32), `... --int8` (Q8_0 **groups of 64**), `--int8 --per-channel` (v4), `--hf-w8a8 DIR` (import compressed-tensors W8A8); `tools/tokenizer.py --hf SNAPSHOT -o tokenizer.bin` (`building-and-testing.md:107-123`, `README.md:86-97`). Other tools on develop: `tools/validate.py` (HF gate), `tools/compare_engines.py` (probe vs probe, `--logits-a`), `tools/compare_generation.py`, `tools/hf_logits.py`, `tools/check_placement.py`, `tools/make_prompts.py` (Dickens-paragraph prompts of 512/2048/8192/32768 tokens via the repo tokenizer), `tools/perf_counters.py`.
- **gs32**: only via the GGUF repack route (H); no `--group-size` option on the export CLI.

### I.5 Build

- CMake >= 3.25, single-config generator, C11, `pkg-config` + `libpcre2-8` (or `-DTINYLLAMA_PCRE2=OFF`: no regex pre-tokenizer, versioned tokenizers rejected); in-source build refused (`building-and-testing.md:11-21`; `CMakeLists.txt:5-8`).
- Presets `release|debug|profile|sanitize|tsan` -> `build/<preset>/`; `release` = `Release`, `-O3` with asserts on; every build adds `-std=c11 -Wall -Wextra -Wpedantic -pthread` (`building-and-testing.md:23-39`; `CMakePresets.json:15-24`; `CMakeLists.txt:13`). `cmake --preset release && cmake --build --preset release -j8` produces `build/release/run` and `runq`. `CFLAGS`/`LDFLAGS` are read at first configure; `CC` selects the compiler.
- Options: `TINYLLAMA_NATIVE` (OFF; `-march=native`, not needed: AVX-512/AMX dispatched at run time), `TINYLLAMA_PCRE2` (ON), `TINYLLAMA_SYNTHETIC_KV` (OFF), `TINYLLAMA_BUILD_TESTS` (ON) (`building-and-testing.md:43-49`). Flags recorded in `build/<preset>/config` and in every `--json` report.
- **AMX**: "compiled only on x86-64 with a compiler that has the AMX intrinsics (GCC 11 or later); elsewhere the build runs the same code on a software tile model in the tests" (`building-and-testing.md:18-19`). The old campaign built with gcc 11.4.1 -O3 (`8b:583`). No explicit AMX CMake option; `amx_permission` is in the report.
- **macOS arm64**: "builds and passes its tests on macOS (arm64, scalar kernels and emulated AVX-512/AMX) and on Linux x86-64" (`develop:docs/architecture.md:13-15`); README caution: other CPUs "build elsewhere, for development only" and are not validated (`README.md:15-20`). Local runs then use `LLAMA_TOPOLOGY=virtual:SxT` + `LLAMA_KERNELS=scalar` (the old driver test did exactly this: `LLAMA_THREADS=3 LLAMA_PREFILL_BATCH=4 LLAMA_KERNELS=scalar LLAMA_SOCKETS=<s> LLAMA_TOPOLOGY=virtual:<s>x3`, `6647545:tests/tools/test_xengine70.py:109-111`). The old test expected the page-verification step of the driver to fail on a virtual topology ("A virtual topology cannot query where pages live: the final check may refuse, after every request ran", `test_xengine70.py:123-124`).
- Two executables share all sources but the format unit: `run` (fp32) and `runq` (int8) differ in `engine_q8` (`building-and-testing.md:56-58`; `CMakeLists.txt:216-217`).
- Test fixtures: `tests/support/fixtures.py` builds synthetic v3 models (`create(root, shared=False, config=TP_CONFIG, gs=4, seq_len=512)` used by the old driver test).

---

## J. Gaps: candidate items for `docs/requests/tinyllama.md`

| # | What the benchmark needs | What exists | Proposed request / workaround |
| --- | --- | --- | --- |
| J.1 | Build the native driver outside the TinyLlama.c tree against a pinned commit | No library target; engine = OBJECT libs `tl_<part>_<set>` (EXCLUDE_FROM_ALL) linked into executables; `core/runtime.h` is an internal header under `-Isrc`; fp32/int8 chosen at link time (`CMakeLists.txt:157-170,206,216-217`) | Request: `libtinyllama_fp32.a` / `libtinyllama_q8.a` (or one lib with a runtime format switch) + installed public header (`engine_*` subset) + `install()` rules. Workaround to evaluate on first run: out-of-tree CMake project that `add_subdirectory(<tinyllama>)` with `TINYLLAMA_BUILD_TESTS=OFF` and uses `$<TARGET_OBJECTS:tl_engine_native>` etc. (names in `CMakeLists.txt:206`); not tested |
| J.2 | Same prewarm as `--benchmark` from a driver | `bench_prewarm` is static in `app.c:481-488` | Request `engine_prewarm(Model*, const int *tokens, int n, double seconds)` or document the recipe; else the driver re-implements it (forward first `min(n,1024)` tokens, `LOGITS_NONE`, loop until S seconds) |
| J.3 | Placement/topology/regions evidence from a driver | Only `engine_kv_stats`; the report writer is in `app` (`report.c`) | Request `engine_report_json(FILE*)` (or string) exposing the `runtime/topology/teams/regions/kv/placement_plan` sections of `--json` for a driver that is not the app. Workaround: run `runq --plan-only --json` and `--benchmark --json` as separate evidence runs, plus `numastat`/`numa_maps` |
| J.4 | Exact token-ID prompt in the engine's own `--benchmark --json` cross-check | no input path for ids (app flags `app.c:78-139`) | Request `--prompt-ids FILE` (whitespace or JSON) and an option to ignore EOS / force exactly G tokens |
| J.5 | Per-token timestamps from the engine's own report | none (only phase sums) | Not needed: the driver timestamps each `engine_forward` call. Optional request: monotonic ns per decode step in `--json` |
| J.6 | Q8_0 gs32 from the same blocks as GGUF | `export.py --int8` = gs64 only; repack script was 70B-specific | Request `export.py --group-size 32` is **not** equivalent (re-quantises); keep repack from GGUF (H). Optional: first-class `tools/gguf_repack.py` in TinyLlama.c supporting tied embeddings and any Llama 3 size |
| J.7 | KV dtype matching | FP32 only, no knob | Record `kv_dtype=fp32` always; matching is done on the other engines (llama.cpp `-ctk/-ctv f32`, vLLM dtype float32). Optional request for BF16/F16 KV is out of scope |
| J.8 | Resolved configuration echo for provenance (kernel, attention, batch, sockets, placement) | `Model.prefill_kernel`, `engine_precision()`, `engine_group_size()`, `engine_max_batch()`, `Metrics.sockets` | Sufficient for a driver; request one `engine_describe_json()` would make recording uniform |
| J.9 | Clock for `phase_epoch_ns` | doc says monotonic (`configuration.md:217`), header says epoch (`runtime.h:180`) | Ask which; the driver uses its own `CLOCK_MONOTONIC` + `CLOCK_REALTIME` anchor anyway |
| J.10 | llama.cpp driver API names | `LLAMA_LOAD_MODE_NONE` (v1.0.0-era name) | verify on the pinned commit; not a TinyLlama.c item |

Lessons for the driver that need no engine change: `LLAMA_PREFILL_BATCH` must equal the driver batch (the old driver fails if `engine_max_batch != batch`, `native_c.c:19`); the 2S binding must keep spare cores (`taskset -c 0-54,56-110`) and LLAMA_THREADS = per-socket threads (55); virtual topology cannot verify page placement.

---

## K. Contradictions and deltas relative to the brief

1. **Per-token trace (brief 4.3).** The old loop has no per-token timestamps or markers (`bench.h:55-75`); brief requires `t_token[i]`, `t_first_token`, `t_done`, markers. New code, not a port. Keep the old order of clock reads (CLOCK_REALTIME then MONOTONIC at start) and the rule that first-token time is after the first argmax.
2. **Prewarm (brief 3.3, 4.2, 6.2).** The brief says "TinyLlama.c has `LLAMA_BENCH_PREWARM_SECONDS`". True for `run`/`runq --benchmark` only; it cannot be reached by an in-process driver (`app.c:169-175` fails unless `--benchmark`). The old drivers had none. The brief's >= 30 s untimed prewarm is new for the native drivers.
3. **Old results are not stall-controlled** (brief 3.3 lesson vs xengine docs): the xengine documents never mention the stall; its numbers (8B 2026-11-21, 70B 2026-11-24/25) pre-date its characterisation (2026-11-26). Treat old tok/s and TTFT as indicative, not as expected values for validation of the new harness. Decode at 8B fits the stall window only for runs longer than about 9 s of compute (`hybrid-memory.md:136`: 8B prefill 1-2 s is outside it).
4. **BOS and chat template (brief 4.1, 5.1).** `short.ids.json` (547 ids) starts with BOS 128000, then `<|start_header_id|>user<|end_header_id|>\n\n` (128006, 882, 128007, 271) and contains **two** BOS tokens (count of 128000 = 2: it is the concatenation of a 512-position warm-up prompt and a 35-token prompt, `xengine-70b.md:16`); `long.ids.json` (2113 ids) has one BOS, the same chat header, and ends `78191, 128007, 271` (assistant header). So the old prompts are chat-templated and violate "one BOS, no chat template for synthetic workloads". Max id 128009, min 11/13, all < 128256. SHA-256 of the JSON files: `48667d28324cb4927d4d2a6b5411d4c3a717b8a028c48e19645e6ec6748b3d24` (547), `412858a5ba9116f557bdafd6289c47cff874f4d0f400edce5724e6fe2c9a092d` (2113) (`70b:97`, `test_xengine70.py:22-23`). Generated by hand from the "hybrid pilot" / "AMX campaign prompt" (`70b:16`); **no generator script in the tree** for them (`tools/make_prompts.py` generates the 8B text prompts 512/2048/8192/32768 from a Dickens paragraph via the engine tokenizer). Reuse only as regression fixtures.
5. **8B prompts were not shared token IDs** (brief 4.1): TinyLlama.c tokenised `short-86.txt`, `prompt-2048.txt`, `prompt-8192.txt` itself (`--prompt-file`), vLLM used `*.ids.json` copies, llama.cpp timed **random tokens** (decision D4, `8b:571,551`). The `PROMPTS_DIR` files are not in the repository tree (ls-tree at 6647545 shows only `tools/xengine70/prompts/*.ids.json`). The 70B campaign is the only one with identical ids across engines.
6. **Repeat counts (brief 4.2: W=1, R=5).** Old: 70B 1 warm-up + 3 measured in one process; 8B 3 repeats, each a **separate process** with llama-bench `-r 3` after its own warm-up, vLLM server shared across cells with 1 discarded warm-up request. Old 8B used repeats to rotate perf groups (MEM, COMPUTE, none), so per-cell counters came from 1 repeat only (`8b:736`).
7. **Context cap (brief 4.1: same for all engines).** 8B: TinyLlama.c `--context-length` 278/2112/8448, vLLM `--max-model-len 8704`, llama.cpp `-d`/default; 70B: 8192 for all. Reconcile in the new workloads.
8. **Exact-length output (brief 4.1).** `runq --benchmark` preserves EOS/EOT stopping and never pads (`configuration.md:29-33`); only the in-process driver (which never checks EOS) guarantees G tokens. The CLI cross-check can fail on EOS; the old harness checked `stop_reason == generation_limit` (`xengine_cell.py:254-258`).
9. **`--no-mmap` (brief 6.1).** Old llama.cpp used `-lm none` (llama-bench) / `LLAMA_LOAD_MODE_NONE` (driver), which is the v1.0.0 spelling; confirm names on the pinned commit.
10. **vLLM patch (brief 6.3).** The patch uses a fixed offset (`VLLM_HBM_NODE_OFFSET=2`); the brief wants topology discovery. It was applied by replacing the whole file in the container, not by `patch -p1`, and the hunk is anchored at line 58 of vLLM 0.34.0 (`numa-hbm.patch:3`); the pinned release must be re-checked. Brief says "one-line"; it is 4 added lines plus 1 removed (`numa-hbm.patch:7-11`).
11. **TinyLlama.c Q8 treatment (brief 2.2).** Brief proposes gs32 repack from the GGUF blocks; develop's own export is gs64, and develop can also import the **RedHatAI W8A8** per-channel checkpoint (v4). The latter would give numerically identical weights to vLLM; the brief does not list it as an option. Decide by ADR.
12. **Counters.** Brief 4.5 "interval 100-200 ms": old used 200 ms (`XE_PERF_INTERVAL_MS`, `xengine-common.sh:43`), idle baseline sampled at 1 s intervals for 10 s (`:228`). Brief "AMX_OPS_RETIRED.INT8 read 0": consistent (`8b:330-331`). Raw event encodings requested by the brief for `EXE.AMX_BUSY` are not in the sources. UPI byte factor is an unverified assumption. Brief 4.5 mentions "LLC misses, dTLB, top-down": none of those events appear in the prior art (not found).
13. **llama.cpp AMX scope (brief 2.3: "AMX covers Q8_0 (and Q4_0/Q4_1)").** The prior art only evidences Q8_0 (`AMX_INT8 = 1` in system_info plus an `AMX` buffer line, `xengine-common.sh:686`) and an extra-buffer repack (`--repack 1`); Q4 claims are not in the sources. Also `gcc-toolset-13` -O3 crashes in the AMX kernel (`8b:584`): the compiler requirement (gcc 14 there) belongs in the build script.
14. **FP32 cells and AMX (brief 2.3).** Consistent: TinyLlama.c FP32 `run` never uses AMX unless `LLAMA_PRECISION=bf16` is chosen (`configuration.md:57-58`, `architecture.md:67`); `amx_expected: false` is correct for plain FP32.
15. **Greedy agreement (brief 4.6).** Prior art: 70B FP32 all 128 tokens agree across three engines; Q8 TinyLlama.c vs llama.cpp (same blocks): long prompt all 128 agree, short diverges after 3 tokens (`70b:36,63`). No FP32 agreement data for 8B or 1B. Divergence index is not computed by any old tool; `develop:tools/compare_generation.py` records top-2 margins at divergence (building-and-testing.md:164-165).
