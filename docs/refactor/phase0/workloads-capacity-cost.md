# P0-workloads: workload refinement, capacity and cost (Phase 0)

Author: Phase 0 subagent P0-workloads. Read-only on all repositories. Date: 2026-11-30.
Everything computed below comes from the helper `workloads_calc.py` in this folder (run `python3 workloads_calc.py 1 2 3 4 5 6`; raw output in `calc_all.txt`).
Citation shorthand (blob = file inside `git -C /Users/lucian/University/llama3.x.c show 6647545:<path>`; line numbers are lines of that blob):
- **X8** = `docs/results/xengine-8b.md`; **X70** = `docs/results/xengine-70b.md`; **H70** = `docs/results/hbm-ddr-70b.md`; **CAP** = `docs/research/hbm-capacity-study.md`; **CFG** = `docs/configuration.md`.
- **BRIEF** = `/Users/lucian/University/benchmark/docs/refactor/BRIEF.md`.
- Local copies: `x8.md`, `x70.md`, `hbm70.md` in this folder have the same line numbering as the blobs.

Labels: **measured** (prior-art job), **derived** (arithmetic from sourced inputs), **assumption**, **estimate**, **not verified**.

---

## 1. Model facts

Source of architecture: public `config.json` of ungated mirrors (fetched 2026-11-30):
- 1B: https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/raw/main/config.json (full JSON seen: 16 layers, hidden 2048, 32 heads, 8 kv heads, `head_dim` 64, intermediate 8192, vocab 128256, `tie_word_embeddings: true`, `max_position_embeddings` 131072).
- 8B: https://huggingface.co/NousResearch/Meta-Llama-3.1-8B-Instruct/raw/main/config.json (32 layers, hidden 4096, intermediate 14336, 32 heads, 8 kv heads, untied, max_pos 131072, vocab 128256).
- 70B: https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/d50656ee28e2c2906d317cbbb6fcb55eb4055a84/config.json (the revision pinned in BRIEF §2.1: 80 layers, hidden 8192, intermediate 28672, 64 heads, 8 kv heads, untied, max_pos 131072, vocab 128256).
- `head_dim` for 8B/70B is not written in those configs as seen; it is `hidden / n_heads` = 128 (derived). The unsloth 1B config writes 64 (= 2048/32). The mirrors are not the gated `meta-llama/*` repos: before pinning, the 1B/8B revisions must be recorded and their `config.json` sha256 compared with the gated repo (not verified, no token).

| model | layers | hidden | heads | kv heads | head_dim | intermediate | vocab | embeddings | max_pos | params (derived) |
|---|---|---|---|---|---|---|---|---|---|---|
| llama-3.2-1b | 16 | 2048 | 32 | 8 | 64 | 8192 | 128256 | tied | 131072 | 1,235,814,400 |
| llama-3.1-8b | 32 | 4096 | 32 | 8 | 128 | 14336 | 128256 | untied | 131072 | 8,030,261,248 |
| llama-3.1-70b | 80 | 8192 | 64 | 8 | 128 | 28672 | 128256 | untied | 131072 | 70,553,706,496 |

Parameter derivation (script `facts()`): per layer `q=h²`, `k=v=h·(n_kv·hd)`, `o=h²`, `gate=up=down=h·i`; plus `(2L+1)·h` norm weights, embedding `v·h`, and a separate lm_head `v·h` when untied. 8B and 70B reproduce the known totals 8,030,261,248 and 70,553,706,496 exactly (the 8B total also matches the 7,974,764,544 B streamed-per-token of X8:207, see below). Layer-linear params: 1B 973,078,528; 8B 6,979,321,856; 70B 68,451,041,280. Embedding (= lm_head) elements `v·h`: 262,668,288 / 525,336,576 / 1,050,673,152.

### Weight bytes per checkpoint (derived)

| model | FP32 bytes | GiB | Q8_0 bytes | GiB | W8A8 bytes | GiB |
|---|---|---|---|---|---|---|
| 1B | 4,943,257,600 | 4.60 | 1,313,251,328 | 1.22 | 1,500,192,768 | 1.40 |
| 8B | 32,121,044,992 | 29.92 | 8,532,934,656 | 7.95 | 9,087,238,144 | 8.46 |
| 70B | 282,214,825,984 | 262.83 | 74,967,187,456 | 69.82 | 72,685,879,296 | 67.69 |

Rules used:
- **FP32** = `4 · params`.
- **Q8_0** = `34/32 = 1.0625 B` per element for every 2-D tensor, norms F32. **Assumption (verify with `gguf-dump` on the pinned llama.cpp):** `convert_hf_to_gguf.py --outtype q8_0` quantizes token embedding and output to Q8_0 too. Evidence for the lm_head part: X8:207 gives the Q8_0 streamed bytes of 8B as 7,974,764,544 B = "32 layers 7.416 GB plus the LM head 0.558 GB"; my formula gives exactly 7,974,764,544 (0.558 GB = `128256·4096·34/32`). X8:15 reports the 8B Q8_0 GGUF as 8.54 GB; my file size is 8.53 GB (metadata explains the rest). For 70B BRIEF says "Q8_0 ≈ 70 GiB": 69.82 GiB confirmed. The input embedding table (untied) is in the file but is not streamed per token; for 1B tied there is one table.
- **W8A8 per-channel** = int8 layer linears + one FP32 scale per output channel (`4·Σ out_channels·L`, negligible) + embedding and lm_head in BF16 (2 B), norms F32. **Assumption (verify on the actual compressed-tensors checkpoint):** prior art shows exactly this for 8B: "6.98 GB of int8 layers plus the 1.05 GB bf16 LM head" (X8:208); mine 6.98 GB + scales + 1.05 GB = 8.04 GB streamed (X8 says 8.03).

Streamed bytes per decoded token (everything except the input embedding table): FP32 1B 4.94 GB, 8B 30.02 GB, 70B 278.0 GB; Q8_0 1.31 / 7.97 / 73.85 GB; W8A8 1.50 / 8.04 / 70.58 GB.

## 2. KV bytes per token and per context

`KV/token = 2 · n_layers · n_kv_heads · head_dim · bytes` (K and V). Checked against X8:209: 8192·32·2·1024·4 B = 2.147 GB, which X8 measured as 2.17 GB extra read per token at depth 8192 (X8:235).

| model | f32 B/token | f16 or bf16 B/token |
|---|---|---|
| 1B | 65,536 (64 KiB) | 32,768 (32 KiB) |
| 8B | 262,144 (256 KiB) | 131,072 (128 KiB) |
| 70B | 655,360 (640 KiB) | 327,680 (320 KiB) |

KV GiB at the context caps used by the suites (f32 / f16-bf16):

| ctx | 1B | 8B | 70B |
|---|---|---|---|
| 160 | 0.01 / 0.00 | 0.04 / 0.02 | 0.10 / 0.05 |
| 256 | 0.02 / 0.01 | 0.06 / 0.03 | 0.16 / 0.08 |
| 2176 | 0.13 / 0.07 | 0.53 / 0.27 | 1.33 / 0.66 |
| 9216 | 0.56 / 0.28 | 2.25 / 1.12 | 5.62 / 2.81 |
| 32896 | 2.01 / 1.00 | 8.03 / 4.02 | 20.08 / 10.04 |
| 65664 | 4.01 / 2.00 | 16.03 / 8.02 | 40.08 / 20.04 |
| 131072 | 8.00 / 4.00 | 32.00 / 16.00 | 80.00 / 40.00 |

(The 8B 128k f32 value 32 GiB agrees with `hbm-roofline.md:255` "At 128K, the 8B FP32 KV is 32 GiB".) 33024 and 8320 from the kick-off prompt are 32768+256 and 8192+128; with my rounding rule (next §3) the caps are 32896 and 8320.

## 3. Refined suites

**Cap rule (stated):** `ctx_cap = ceil128(input + output)` where for the `depth` suite `input = depth` (see ADR-W1). The cap is per workload shape, identical for all engines and sets `-c` (llama.cpp), `max_model_len` (vLLM), `--ctx`/max seq (TinyLlama.c). It includes BOS. Rounding to 128 keeps buffers aligned and is wasteful by <128 tokens only. (If process-per-suite is adopted, ADR-W2, the cap is the suite maximum.)

| suite | shape in/out | tag | cap | source |
|---|---|---|---|---|
| smoke | 32/8 | balanced | 128 | BRIEF §5.2 (local check; 1B only) |
| smoke | 128/16 | balanced | 256 | BRIEF §5.2 |
| prefill-sweep | 128, 512, 1024, 2048, 4096, 8192, 16384, 32768 / 1 | prefill-heavy | 256, 640, 1152, 2176, 4224, 8320, 16512, 32896 | BRIEF §5.2; prior art prefill points 2048/8192 (X8:142-165) |
| decode | 128/128, 128/512, 128/2048 | decode-heavy | 256, 640, 2176 | BRIEF §5.2; prior art decode "D" 86 in/128 out (X8:168) |
| depth | D=2048, 8192, 32768, each with 128 output (D=0 is `decode 128/128`) | depth | 2176, 8320, 32896 | BRIEF §5.2; prior art L = 8192 depth (X8:168) |
| shapes | 1024/1024 | balanced (chat) | 2048 | InferenceMAX 1k/1k |
| shapes | 1024/8192 | decode-heavy (long generation) | 9216 | InferenceMAX 1k/8k |
| shapes | 8192/1024 | prefill-heavy (summarization) | 9216 | InferenceMAX 8k/1k |
| shapes | 2048/128, 128/2048 | prefill-heavy / decode-heavy | 2176 | BRIEF; TensorRT-LLM grid (older versions: not verified, see below) |
| shapes | 5000/500 | balanced | 5504 | BRIEF; TensorRT-LLM grid (not verified) |
| shapes | 1500/13 | prefill-heavy | 1536 | Splitwise coding trace median (verified) |
| shapes | 1020/129 | balanced | 1152 | Splitwise conversation trace median (verified) |
| long-prompt | 16384, 32768, 65536 in / 128 out | long-prompt | 16512, 32896, 65664 | BRIEF §5.3 |
| long-prompt (optional `xl`) | 130944/128 | long-prompt | 131072 | = model max_position_embeddings |

Source verification (2026-11-30):
- **Splitwise (verified):** https://arxiv.org/html/2311.18677v2 §III-A: coding median prompt 1500 tokens, median output 13; conversation median prompt 1020, median output 129.
- **InferenceMAX 1k/1k, 1k/8k, 8k/1k (verified via secondary sources):** NVIDIA's blog "NVIDIA Blackwell leads on new SemiAnalysis InferenceMAX benchmarks" (https://developer.nvidia.com/blog/nvidia-blackwell-leads-on-new-semianalysis-inferencemax-benchmarks) and the SemiAnalysis glossary https://inferencex.semianalysis.com/glossary/input-output-sequence-length (8K/1K = ~8192 in, 1024 out). The upstream repo `InferenceMAX/InferenceMAX` now redirects to `SemiAnalysisAI/InferenceX` (its README did not list the shapes). Whether "1k" is 1000 or 1024 is not stated in what I read: I use 1024. Note: InferenceMAX uses variable lengths (80-100% of ISL/OSL, per the NVIDIA blog); our fixed lengths are the upper values.
- **TensorRT-LLM perf-overview (partly not verified):** the current document (https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/main/docs/source/developer-guide/perf-overview.md) lists six pairs: 1000/1000, 1024/1024, 1024/8192, 1024/32768, 8192/1024, 32768/1024. **128/2048, 2048/128, 5000/500 and 20000/2000 did not appear there**; they are from older releases of that document as far as I recall, which I could not verify. Keep 2048/128, 128/2048, 5000/500 as "industry-style shapes, source not verified in current docs"; drop 20000/2000.

Long-context validity: Llama 3.1/3.2 have max_position_embeddings 131072 (§1). Every shape above is ≤ 131072; the longest default shape (32896) is 25% of the window, `xl` 100%. No shape exceeds a model's context. Note both `32768 prefill` and `depth 32768` are inside 131072; but a **prefill of 32768 on top of a depth of 32768** (65536 positions) is not sensible: it only exists if depth is realised as a separate untimed context (Option A below), costs 2× the 32k prefill, and needs KV for 65536 positions (70B f32: 40 GiB) for no extra information. Under the recommended Option B, depth and prompt are the same thing and the question disappears. 128k prefill is feasible only for 1B/8B and takes minutes to hours (estimate in §5: 8B Q8 TinyLlama.c ≈ 2066 s, llama.cpp ≈ 4180 s, vLLM ≈ 126 s for 131072 tokens, extrapolated and uncertain).

### ADR-W1 (candidate): how `depth` is realised identically in all three engines

Facts: prior art realised depth differently per engine: TinyLlama.c and vLLM used an 8192-token prompt and cut the decode window with markers; llama.cpp used `-d 8192` (untimed depth prefill) (X8:168, X8:729). vLLM with prefix caching off cannot keep an untimed context and then append a new timed prompt, because each request starts with an empty KV cache (BRIEF §4.1). The synthetic-KV shortcut of TinyLlama.c is not available in the default build and fails without a ≥30 s compute minimum (H70:168-187).

| Option | Description | Pros | Cons |
|---|---|---|---|
| **A** | untimed prefill of D tokens, then a timed prompt of P tokens + O decode | matches `llama-bench -d`, `--warm-context`; separates TTFT-at-depth from depth cost | vLLM cannot do it with prefix caching off and fresh KV per request; breaks "token IDs in, one request" for vLLM; a second prompt manifest |
| **B (recommended)** | depth = prompt length: request = D prompt tokens + 128 output, measure decode from `t_first_token` (`decode_tps`, `decode_tps_by_depth`) | identical in all three engines; one request, one manifest; same cell also gives TTFT/prefill rate at D; this is what X8 did for TinyLlama.c and vLLM | the D-token prefill is inside the cell (costly at 32k); decode-at-depth for 128 tokens starts at exactly D (fine, that is the definition) |
| C | synthetic KV fill | cheap | not in the default engine builds, invalid unless ≥30 s primer (H70:168-187); labelled non-real |

Recommendation: **B**. Consequence: the `depth` suite = {(2048,128), (8192,128), (32768,128)} and `decode 128/128` is depth 0. The prefill-sweep points 2048/8192/32768 (output 1) overlap with the depth cells in prefill cost; the planner may dedupe (run only the output-128 cell and read TTFT from it) and save 6.9 h of the core campaign estimate (§5); the choice affects R-per-phase statistics only. A `depth` key in the shape tuple is kept as metadata (`depth = input` for tag `depth`).

### ADR-W2 (candidate): process per cell versus per suite

BRIEF §4.2 defines one process per run: load + 30 s prewarm + W + R requests. Loading dominates small cells (e.g. 8B Q8 `128/128`: load ≈ 44 s + prewarm 30 s + 6 requests ≈ 16 s). Process-per-(engine, model, ckpt, placement) running all shapes of a suite (each shape W + R requests) saves ≈15-20% of campaign time (§5: core 39.4 h → 30.6 h) and exposes one prewarm only. Cost: cap = suite maximum, one run directory covers several workloads, results contract (§7) must allow multiple shapes per run; perf groups cycle per request anyway. Recommendation: **adopt process-per-suite as an option (`--share-process`), default per cell for `pilot`, per suite for `core` and `full`**; needs ADR because it changes §7.

## 4. Capacity table

### Rules (stated)

- **Usable HBM = 56 GiB per socket** (112 GiB for two sockets). Source: TinyLlama.c default `LLAMA_HBM_BUDGET_GIB=56` "per-socket HBM budget" (CFG:98); CAP:34 "56 GiB per socket by default, nominal 64"; X70:143 "56 GiB (60.13 GB) per-socket budget". BRIEF §2.4 says "64 GB HBM2e per socket" and the task text says decimal GB: 64 GB = 59.6 GiB, so 56 GiB is 94% of that. Prior art treats nominal as 64 GiB (CAP:34); that ambiguity is open (CAP open question 7, CAP:211): not verified, measure `MemTotal` of the HBM NUMA node on day one.
- **Usable DDR** ≈ 1 TiB node, assume 512 GiB per socket (**assumption**) × 0.94 (same usable fraction as HBM) = 481 GiB per socket, 962 GiB for two (**assumption**).
- **Workspace** = `max(2 GiB, 8% of resident weights)` (**assumption**, calibrated on prior art: llama.cpp 70B Q8 RSS 85,109 MiB vs derived weights×1.12 + f32 KV(8192) = 83.2 GiB; C engine 70B Q8 RSS 78,475 MiB; vLLM 70B FP32 2 workers 291,576 MiB = 284.8 GiB vs weights 262.8 GiB + bf16 KV(8192) 2.5 GiB, so ≈19.4 GiB overhead = 7.4%; X70:29, X70:30). The RSS figures are X70:38 (FP32: C 271,904 MiB, vLLM 291,576 MiB, llama.cpp 274,465 MiB) and X70:65 (Q8 DDR: C 78,475 MiB, llama.cpp 85,109 MiB).
- Resident weights per engine: FP32 = 4 B/param; llama.cpp Q8_0 = file × 8.91/7.97 = ×1.118 (the AMX repack buffer is 8498 MiB = 8.91 GB for 7.97 GB of streamed weights, X8:233, interpretation); **TinyLlama.c Q8 = file + AMX packed copy ≈ 1.06 × layer weights** (X70:143: strict HBM needs 83.0 GB per socket at 70B vs 43.25 GB when the packed copy lives in DDR, 39.75 GB per socket in DDR, X70:143); vLLM W8A8 = checkpoint (**assumption:** no extra oneDNN/AMX repack copy; not verified).
- KV dtype = engine native: TinyLlama.c f32, llama.cpp f16, vLLM bf16 (BRIEF §2.2, X8:209). ADR-W3 below covers "matched" KV; matched f32 in llama.cpp FP32 cells doubles its KV (table: add `kv_matched`) and moves no cell from fit to skip except 8B FP32 hbm-1s at 128k.
- TP across two sockets and llama.cpp interleave both give per-socket = total/2, so `*-2s` capacity is the total vs 2×usable.

### Maximum context that fits (positions; ">=131072" = all suites fit) — `workloads_calc.py 4`

| model | ckpt:format | engine | resident GiB | KV | hbm-1s | hbm-2s | ddr-1s | ddr-2s |
|---|---|---|---|---|---|---|---|---|
| 1B | fp32 | all three | 4.6 | f32 or bf16/f16 | ≥131072 | ≥131072 | ≥131072 | ≥131072 |
| 1B | q8 / w8a8 | tinyllama / llamacpp / vllm | 2.2 / 1.4 / 1.4 | | ≥131072 | ≥131072 | ≥131072 | ≥131072 |
| 8B | fp32 | tinyllama (KV f32) | 29.9 | 4 B | **97024** | ≥131072 | ≥131072 | ≥131072 |
| 8B | fp32 | llamacpp, vllm (KV 2 B) | 29.9 | 2 B | ≥131072 | ≥131072 | ≥131072 | ≥131072 |
| 8B | q8 | tinyllama / llamacpp / vllm | 15.3 / 8.9 / 8.5 | | ≥131072 | ≥131072 | ≥131072 | ≥131072 |
| 70B | fp32 | all three | 262.8 | | **skip:capacity** | **skip:capacity** | ≥131072 | ≥131072 |
| 70B | q8 | tinyllama | 141.6 (with AMX copy) | f32 | **skip:capacity** | **skip:capacity** | ≥131072 | ≥131072 |
| 70B | q8 | llamacpp | 78.1 | f16 | **skip:capacity** | **90752** | ≥131072 | ≥131072 |
| 70B | w8a8 | vllm | 67.7 | bf16 | **skip:capacity** | **127360** | ≥131072 | ≥131072 |

Suite verdicts (cell fits if max context ≥ suite cap; caps: smoke 256, decode 2176, shapes 9216, sweep/depth 32896, long-prompt 65664, xl 131072):
- **Skip:capacity (every suite):** all 70B FP32 cells in `hbm-1s`/`hbm-2s` (262.8 GiB ≫ 112 GiB); all 70B cells in `hbm-1s` (smallest, vLLM W8A8, is 67.7 GiB > 56 GiB); 70B Q8 TinyLlama.c in `hbm-2s` (141.6 GiB > 112 GiB; measured plan 83.0 GB per socket vs 60.13 GB budget, X70:143; fits only with the packed copy in DDR, a hybrid placement that is not in the first matrix).
- **Fit but with limits:** 70B Q8 llama.cpp `hbm-2s` fits sweep/depth/long-prompt (≤ 65664) but not `xl` (max 90752 < 131072); 70B W8A8 vLLM `hbm-2s` fits up to 127360 (`xl` skip:capacity); 8B FP32 TinyLlama.c `hbm-1s` fits up to 97024 (`xl` skip:capacity; the long-prompt 65664 fits).
- **Fit with weights but not sensible by cost:** 70B FP32 `ddr-1s` (263 GiB < 481 GiB fits; ≈ 0.8 tok/s decode, §5).
- 70B decode at long context in HBM: the brief's example "70B at a 32K context in HBM" is not limiting (llama.cpp/vLLM fit 32896 comfortably); weights are the limit (§Corrections).
- Prior-art cross-check for the 70B Q8 case: X70:143 states strict `hbm-only` needs 83.0 GB per socket (gs32) for TinyLlama.c; 2 × 83.0 = 166 GB = 154.6 GiB (including its KV of 8192 positions); my table gives 141.6 GiB + KV 5.4 GiB + workspace 11.3 GiB = 158 GiB: consistent within 3%.

## 5. Wall-clock estimator

### Model (labelled **estimate**; code `cell_s()` in `workloads_calc.py`)

`cell_s = load + 30 s prewarm + (W + R) × (prefill_s + (output − 1) / decode_rate)` with W = 1, R = 5 (6 requests).
- **Decode rate** = `eff × roofline × sockets / (streamed_weight_bytes + KV_bytes_per_token × (input + output/2))`. Roofline 552 GB/s per socket HBM and 262 GB/s per socket DDR (BRIEF §2.4; hw-bench `docs/STREAMGAP.md:111` "538-552 GB/s" HBM triad 553-559; the remote-HBM 50 GB/s figure rests on one campaign with CV 11-15% per `docs/archive/REVIEW_2026-10-12.md:63`; 262 is the value X8:206 normalises against). Efficiency (fraction of roofline, measured 8B Q8 decode, X8 §2 table, lines 212-226): TinyLlama.c 0.73 HBM-1S / 0.64 HBM-2S / 0.89 DDR-1S / 0.81 DDR-2S; llama.cpp 0.64 / 0.19 / 0.84 / 0.49; vLLM (HBM = patched `vllm-hbm`, DDR = stock) 0.58 / 0.42 / 0.76 / 0.61. llama.cpp Q8 reads 1.094× nominal bytes (8.72/7.97, X8 table). Stock `vllm` asked for HBM behaves like its DDR cell (24.7 tok/s, X8:184), so it is not estimated separately.
- **Prefill time** = `a·n + b·n²` fitted per (engine, tier, sockets) to the measured 8B TTFT at 2048 and 8192 tokens (X8:147-165), scaled to other models by layer-parameter ratio for `a` and by `L·hidden` for `b` (attention FLOPs). FP32 cells divide `a` by the measured FP32/Q8 prefill-rate ratio from 70B DDR-2S 547-token requests (X70:29-34 FP32 TTFT; X70:46-47 Q8 TTFT): TinyLlama.c 0.20, llama.cpp 0.26, vLLM 0.107 (vLLM Q8-class 70B rate derived from the 8B vLLM rate ÷ parameter ratio, since vLLM was not measured on 70B Q8). **No FP32 8B/1B prefill or decode was ever measured; W8A8 for 1B and 70B was not measured.**
- **Load** = `3 s/GiB × checkpoint GiB + 20 s` (vLLM `+60 s`). **Assumption:** upper bound from X70:138 (Q8 70B job 5929406 total 6 min 1 s including 8 requests and a failed cell). No load time was recorded in X8/X70. Model download/convert/repack is `bench prepare`, not in the cell.
- Prewarm 30 s (BRIEF §3, CFG:110; the longest stall ended ≈ 21-23 s after first forward, H70:187).

Validation of the estimator on the prior-art 70B DDR-2S rows (`workloads_calc.py 5`; not used for fitting):

| engine/ckpt | TTFT est 547/2113 | measured | decode est | measured |
|---|---|---|---|---|
| TinyLlama.c Q8 | 3.38 / 13.99 s | 2.689 / 10.222 | 5.72 | 5.928 |
| llama.cpp Q8 | 7.38 / 30.21 | 5.928 / 23.716 | 3.17 | 3.100 |
| TinyLlama.c FP32 | 16.79 / 65.79 | 13.625 / 52.996 | 1.52 | 1.766 |
| llama.cpp FP32 | 27.83 / 109.20 | 22.704 / 88.630 | 0.92 | 1.027 |
| vLLM FP32 | 9.23 / 35.64 | 10.018 / 37.782 | 1.15 | 1.680 |

Decode error −32% to +8%; prefill error up to +27% (pessimistic). 8B Q8 1S HBM decode: estimate 50.3 / 40.4 / 39.7 vs measured 51.9 / 40.6 / 40.5 tok/s. Long-prefill is probably pessimistic: the measured 70B Q8 warm-up of 32,768 positions took 163-169 s (H70:178-179 table rows `real 1/2`, two sockets, hybrid 80/80) while the estimator gives 499 s for TinyLlama.c 70B Q8 `ddr-2s`. Treat every total below as an **upper-ish estimate, ±35%**; replacing the quadratic term by a linear fit changes core by only 1.5% (61.3 vs 62.2 h) because decode dominates.

### Perf-group repeats (BRIEF §4.5)

Prior art ran **3 measured requests per process**, the first with the MEM perf group, the second COMPUTE, the third without perf, and measured the perf overhead as 0.994-1.001 median ratio (extremes 0.935-1.042; X8:483-497). So perf groups are cycled per request in the same process, not by separate processes. **R = 5 does not cover** "MEM, COMPUTE, clean, plus ≥2 samples per group" cleanly: with 5 requests the split is 2 MEM + 2 COMPUTE + 1 clean (clean = overhead check only, no CV). **Proposal:** R = 6 = 2 MEM + 2 COMPUTE + 2 clean (cost +14% of request time; core 39.4 → 44.4 h), and compute CV/flags from the pooled 6 timing records (perf overhead proven ≈ 0). Alternative: keep R = 5 and require ≥ 3 requests whose perf status is "none or known-negligible". Needs Lucian/manager decision (ADR-W4). All totals below use R = 5, with R = 6 in brackets.

### Campaign proposals and totals (single node, sequential, includes loads and prewarm; hours of node time)

Per-cell examples (`workloads_calc.py 6`): 8B Q8 TinyLlama.c hbm-1s `128/128`: load 44 s, prefill 0.1 s, decode 50.2 tok/s, cell 90 s. 8B FP32 TinyLlama.c ddr-1s `128/128`: load 110 s, decode 7.75 tok/s, cell 242 s. 8B Q8 TinyLlama.c hbm-1s prefill 32768: 150 s, cell 977 s; llama.cpp hbm-2s same: 185 s prefill, cell 1183 s; vLLM hbm-1s same: 15 s, cell 206 s. 70B FP32 TinyLlama.c ddr-2s `128/128`: load 808 s, decode 1.53 tok/s, cell 1361 s.

| campaign | content | cells | skipped:capacity | processes | per-cell-process | per-suite-process |
|---|---|---|---|---|---|---|
| **pilot** | 1B × {FP32, Q8-class} × 3 engines × hbm-1s × smoke (2 shapes) = 12 cells; 8B Q8-class × 3 engines × {hbm-1s, ddr-1s} × {128/128, 2048/1} = 12 cells | 24 | 0 | 24 | **0.6 h** | n/a (use per-cell) |
| **core** | 8B only, FP32 + Q8-class, 3 engines, 4 placements, shapes: sweep {128, 512, 2048, 8192, 32768}/1; decode {128/128, 128/2048}; depth {2048, 8192, 32768}; shapes {1024/1024, 8192/1024} | 288 | 0 | 24 | **39.4 h** (R=6: 44.4 h) | **30.6 h** (R=6: 35.5 h) |
| core + 1k/8k | adds `1024/8192` (22.0 h of cell time on its own) | 312 | 0 | 24 | 62.2 h | 52.5 h |
| **full** = core ∪ everything | 1B all suites × 4 placements: 648 cells, 30.9 h (18.4 h); 8B all suites incl. smoke, full sweep, long-prompt 16k/32k/64k, all shapes: 648 cells, 118.3 h (97.4 h); 70B reduced set (decode 128/128, 128/512; sweep 128-8192; depth 2048, 8192; shapes 1024/1024): 126 cells, 90 skipped, 59.3 h (43.1 h) | 1422 | 90 on the reduced 70B set | 62 | **208.5 h** | **158.9 h** |
| 70B with all suites (not recommended) | 350 cells fit, 250 skip:capacity | 350 | 250 | 14 | 499.5 h | 450.9 h |

Breakdown of core (per-suite-process, hours of cell time, no loads): `1024/8192` 22.0; `D32768/128` 7.3; `32768/1` 6.9; `128/2048` 5.3; `8192/1024` 3.9; `1024/1024` 2.8; `D8192/128` 1.4; `8192/1` 1.0; rest < 1. By engine: llama.cpp 24.1 h, TinyLlama.c 14.7 h, vLLM 12.9 h; by checkpoint/placement: FP32 hbm-1s 9.1, hbm-2s 7.8, ddr-1s 12.9, ddr-2s 8.4; Q8 hbm-1s 3.5, hbm-2s 2.7, ddr-1s 4.5, ddr-2s 2.8. Hence `1024/8192` is the single most expensive shape (≈ 42% of core cell time) and is moved to `full`; 70B decode cells are the dominant cost of `full` (with all suites, per-group totals: llama.cpp FP32 ddr-1s 84 h, TinyLlama.c FP32 ddr-1s 68 h, llama.cpp FP32 ddr-2s 64 h, vLLM FP32 ddr-1s 57 h, TinyLlama.c FP32 ddr-2s 41 h; see `calc_out45.txt`). Recommendation: **70B FP32 only on `ddr-2s`, decode 128/128 and 128/512 only, plus one 2048 prefill**; 70B Q8-class on `hbm-2s` (llama.cpp, vLLM) and `ddr-2s`.

Estimator uses assumptions that no prior art backs: FP32 8B/1B rates, W8A8 for 1B/70B, load seconds. These are **estimates only**, to be replaced by the pilot's measured load/rates.
Slurm QOS note from earlier sessions (not in any source in a repository): only 5 nodes at once; not used here.

## 6. Long-prompt shortlist (performance only, v1)

Verification: pages fetched 2026-11-30.

| | RULER | LongBench / v2 | InfiniteBench | HELMET |
|---|---|---|---|---|
| URL | https://github.com/NVIDIA/RULER | https://huggingface.co/datasets/THUDM/LongBench (v1); v2 not fetched | https://huggingface.co/datasets/xinrongzhang2022/InfiniteBench | https://huggingface.co/datasets/princeton-nlp/HELMET |
| License | Apache-2.0 (repo); third-party text it downloads (Paul Graham essays, SQuAD, HotpotQA) has its own terms: **not verified** | HF card states **no license** (viewer fails: legacy loading script `LongBench.py`) | **Apache-2.0** per card | card states **no license**; ~20.1 GB |
| Lengths | generated: any `max_seq_length`; the README table covers 4K-128K | v1: 4,750 items/21 tasks, avg 2,113 (MultiNews) to 22,337 (LSHT) *words/characters*, not tokens; v2 8K-2M words (BRIEF §5.3) | avg "surpassing 100K tokens" (paper abstract); 12 tasks incl. passkey/number_string which are length-controlled | 8k-128k (`validation_8192` ... `validation_131072` files seen) |
| Fixed target lengths | by construction (generator takes tokenizer, length, seed); exactness: ends ≤ target, so pad/truncate rule needed | none; truncate to token budget | truncate prefix of a book / passkey generator | fixed per file, but 8 task families |
| Redistribution of derived token-ID manifests | RULER's own generator output (NIAH with repeated-noise haystack, no downloaded text) is ours to commit (**not verified** whether the default haystack is the downloaded essays: check `scripts/data/synthetic/niah.py`); data from downloaded corpora: terms not verified | unclear without license; do not commit | Apache-2.0 permits redistributing derived IDs (keep notice) | unclear; do not commit |
| Revision pinning | git commit of RULER + seed + tokenizer revision; downloaded corpora hashed | HF dataset revision possible, but loader script is legacy (needs raw files) | HF commit pin; JSONL files | HF commit pin; `data.tar.gz` pinned in card |
| Integration effort | medium: install deps, run generator once offline, write adapter that tokenizes and trims | medium-high (loader, word-count lengths, templates) | low-medium (download jsonl, tokenize, truncate) | high (20 GB, 7 task categories, custom scoring) |

**Recommendation: RULER** (single-needle NIAH-style task, one task type, lengths 16k/32k/64k/(128k)) for the committed performance manifests, because lengths are controllable and reproducible from `(tokenizer, length, seed)` and no accuracy scoring is needed; **fallback InfiniteBench** (Apache-2.0, natural book text, take a fixed prefix of the same document at each length) if RULER's haystack licence turns out unclear. LongBench and HELMET are rejected for v1: unclear licence, awkward loaders or size, and lengths in words. The benchmark is performance-only, so task answers are irrelevant; what matters is a fixed natural-text-like token stream of exact length. Note for TinyLlama's prior-art prompts (§8) a natural text prefix was already used. If Lucian names a benchmark, this section is overridden.

## 7. Old `fixed_*` workloads

Shapes (`configs/workloads/*.yaml`, all `benchmark_type: offline`, `number_of_prompts: 128` except one): 32/32, 128/32, 256/32, 512/8, 512/32, 512/128, 128/128, 1024/32, 1024/128 (128 prompts each; throughput shapes from Shen et al., Na et al., FlexGen, Kurt, THInfer, see `docs/06_LITERATURE_RESULTS.md:17-26`), and `fixed_30000_10000` (`number_of_prompts: 1`, Fang et al.; `docs/06_LITERATURE_RESULTS.md:26`: "HBM-placement headroom, not absolute throughput"). Prompts there were built by `workloads.py:44-77` from random token IDs through a decode/encode round trip with a ≥100-iteration length correction; that approach cannot produce the BOS-first, ID-exact manifests of BRIEF §4.1.
- Single-request subset: the 128-prompt cells mean batch throughput and are out of scope (BRIEF §1.1). Their single-request shapes 128/128 and 512/128 are covered by `decode 128/128` and `prefill-sweep 512`; the 30000/10000 shape is already a single request. **Recommendation:** move all `fixed_*` configs and `docs/06_LITERATURE_RESULTS.md` to `docs/history/` as BRIEF §5.2 says; keep `30000/10000` as one **optional** `shapes` entry (`long-gen`, cap 40064; 8B Q8 decode of 10,000 tokens ≈ 4-5 min per request at ~36 tok/s ⇒ ≈ 30 min per cell with R+W = 6; KV f32 8B 9.8 GiB). Not in v1 suites; ADR candidate.

## 8. Token-ID manifest design (proposal)

Prior art: `tools/xengine70/prompts/short.ids.json` (547 ids) and `long.ids.json` (2113 ids) are JSON arrays of ints. I read them: `short` begins `[128000, 128006, 882, 128007, 271, 9171, ...]`, i.e. BOS + `<|start_header_id|>` + `user` + `<|end_header_id|>` + `\n\n` + natural English; max id 128009 (`<|eot_id|>`), min 11; they are chat-templated natural text. JSON file SHA-256: short `48667d28...8b3d24` (547 ids, 3,241 bytes), long `412858a5...c092d` (2113 ids, 11,859 bytes), matching X70:Reproduction. Bytes per id in JSON ≈ 5.6-5.9.

| decision | proposal |
|---|---|
| Format | **JSON** (one file per stream; human-diffable; the native drivers need only a one-time conversion to whitespace-delimited text as prior art did, X70:Reproduction). `.npy` and `.u32` rejected for git diffability; both are 4 B/id. |
| Fields | `schema_version`, `manifest_id`, `tokenizer.repo`, `tokenizer.revision`, `tokenizer.json_sha256`, `bos_id` (128000), `vocab_size` (128256), `stream_source` (corpus id, version, sha256 of the raw text), `generation_rule` (text), `lengths: {n: sha256}`, `ids` (the longest stream) |
| Prefix-nesting | One stream per tokenizer; the prompt of length `n` is `ids[:n]` (= BOS + `n−1` text tokens). One file serves every length ≤ its size; each length has its own hash in `lengths`. Cap length at 131072 (xl) or 65536 (default). |
| SHA-256 over | the **little-endian uint32 byte string of the prompt ids** `ids[:n]` (not the JSON text; formatting-independent). Also record sha256 of the JSON file itself for tamper detection. Prior art hashed the JSON file bytes; note the difference. |
| BOS rule | exactly one BOS (128000) at index 0, counted in `input_tokens`; the stream contains no other special id (≥128000), i.e. text is tokenized with special-token parsing off. Engines receive IDs and must not add BOS (vLLM `prompt_token_ids`, llama.cpp `llama_decode` on given tokens, TinyLlama.c driver). |
| Generation rule | **natural text from a fixed, redistributable corpus** (proposal: a public-domain English book from Project Gutenberg, not verified which; a rule needs an ADR) tokenized once with the pinned tokenizer; no chat template for synthetic workloads (BRIEF §4.1). The prior art's chat template header (5 ids) is therefore dropped. Alternative: random IDs in [0, 128000) with a fixed seed. |
| Risk: random IDs | flat logits so engines' greedy outputs diverge early even in FP32, defeating the §4.6 agreement check; atypical activation statistics and attention patterns; prior art chose natural text (547/2113 ids from real prose); the existing `workloads.py:44-77` used random ids and had to patch lengths after a text round trip. |
| Natural-text risk | decode sees real repetition behaviour; with EOS ignored and exact output length it does not matter for speed. Greedy agreement across engines is more meaningful than with random ids. |
| Where stored | `configs/workloads/manifests/<tokenizer-key>/stream-<n>.json`, committed (small), **not** under `results/`. Long-prompt manifests from RULER/InfiniteBench in the same dir (`long-prompt-<n>.json`), with data downloads outside git (BRIEF §5.3). |
| Tokenizer identity | all three models say vocab 128256 and share the Llama 3 tokenizer per BRIEF §2.1; byte-identity of `tokenizer.json` across the 1B, 8B and 70B repos is **not verified**: record `tokenizer.json_sha256` per model and emit one manifest per distinct hash. |
| Size | 32768 ids ≈ 32768 × 5.7 B ≈ **187 KB** JSON (131 KB as uint32); 65536 ids ≈ 0.37 MB; 131072 ids ≈ 0.75 MB. Because of prefix-nesting the whole workload set is one ≈ 0.75 MB file per tokenizer hash. Hashes for each length live inside. |

## ADR candidates (options and recommendation)

| id | question | options | recommendation |
|---|---|---|---|
| ADR-W1 | `depth` realisation | A untimed depth prefill; B depth = prompt length with decode-only metrics; C synthetic KV fill | **B** (§3). |
| ADR-W2 | process per cell or per suite | per cell (BRIEF §4.2); per (engine, model, ckpt, placement) with all shapes | per cell for pilot; per-suite option for core/full (saves ≈ 22% of core time), cap = suite max. |
| ADR-W3 | KV dtype: native or matched | native (f32 / f16 / bf16); matched f32 where the engine allows (llama.cpp `-ctk/-ctv f32`, vLLM `kv_cache_dtype`?) | **native by default**, plus matched-f32 re-runs of `depth` (D=32768) only; matched f32 exists only for engines that allow it, vLLM's CPU KV dtype options not verified. Record `kv_dtype` always (BRIEF §2.2). Prior art attributes depth slowdown to KV size but "was not isolated" (X8:199). |
| ADR-W4 | R and perf-group repeats | R=5 (2 MEM + 2 COMPUTE + 1 clean); R=6 (2/2/2); separate processes per group | **R=6**, perf cycled per request in one process (prior art did this with R=3: X8:483-497). |
| ADR-W5 | synthetic prompt corpus | natural text prefix (Gutenberg); random ids; RULER-style filler | natural text prefix, prefix-nested, no chat template. |
| ADR-W6 | usable HBM budget | 56 GiB per socket (prior art); decimal 64 GB × 0.94; measured | 56 GiB per socket, replaced by measured `MemTotal` of the HBM nodes on day one (VALIDATION item). |
| ADR-W7 | 70B scope | all suites; reduced set | reduced set (§5): 70B FP32 only on `ddr-2s`, short shapes. |
| ADR-W8 | long-prompt source | RULER; InfiniteBench; others | RULER (fallback InfiniteBench); ask Lucian if he names one. |

## Corrections to the brief

1. **§2.4 / §5.4 HBM capacity.** "64 GB HBM2e per socket" is used as 64 GB decimal here; prior art treats nominal capacity as 64 GiB and budgets **56 GiB per socket** (CFG:98, CAP:34, X70:143); use 56 GiB as the usable limit until `MemTotal` of the HBM node is measured.
2. **§5.4 example "70B at a 32K context in HBM" is not the limiting condition.** Weights are: 70B in `hbm-1s` never fits (even W8A8 67.7 GiB > 56 GiB); 70B FP32 never fits HBM; 70B Q8 TinyLlama.c does not fit `hbm-2s` because of the AMX packed copy (141.6 GiB resident vs 112 GiB; X70:143 measures 83.0 GB per socket); llama.cpp and vLLM 70B Q8-class fit `hbm-2s` up to ctx 90752 and 127360. A 32K context adds only 10 GiB (f16) to 20 GiB (f32).
3. **§5.2 TensorRT-LLM grid.** The current TensorRT-LLM perf-overview lists 1000/1000, 1024/1024, 1024/8192, 1024/32768, 8192/1024, 32768/1024; **128/2048, 2048/128, 5000/500, 20000/2000 are not in it** (not verified in older versions). 5000/500 and 2048/128 and 128/2048 should be cited as "not verified", and 20000/2000 dropped. InferenceMAX shapes and Splitwise medians (1500/13, 1020/129) were verified; InferenceMAX repo moved to `SemiAnalysisAI/InferenceX`.
4. **§5.2 `depth` suite.** `depth` as a separate `(input, output, depth)` axis is not realisable in vLLM with prefix caching off; under ADR-W1 option B depth = prompt length, and the depth cells overlap the prefill-sweep (dedupe possible).
5. **§4.5 R = 5 vs perf groups.** Prior art cycled MEM, COMPUTE and no-perf within one process at R = 3; with R = 5 the clean group has one sample; use R = 6 (2/2/2).
6. **§3 stall figures.** "≈ 6-14 s ... about 1.5 s on 8B, up to 14 s on 70B ... 46%": prior art: 6-14 s on 70B, spans seen up to ≈ 21-23 s after first forward (H70:187), ≈ 1.5 s at 17 GB resident (8B, H70:172); the 46% is a synthetic-KV run (3.87 vs 7.2 tok/s, H70:168). 30 s prewarm is already ≈ 1.3× the longest seen, but is not a guarantee for larger nodes.
7. **§2.2/§4.1 chat template.** Prior art's prompts (547/2113 ids, X70) include a Llama-3 chat header; the brief says no chat template for synthetic workloads. The old prompts therefore cannot be reused as is; if reused (to keep comparability with X70), tag them `chat-templated`.
8. **§5.2 shapes: lengths 1k vs 1000.** InferenceMAX/TRT-LLM mix 1000 and 1024; the suites use 1024.
9. **Existing `src/llm_bench/workloads.py`** builds prompts as decoded random token ids (`workloads.py:44-77`); it cannot produce exact BOS-first ID manifests and has no natural-text option; rewrite, do not adapt.
10. **vLLM W8A8 checkpoints.** The prior art uses RedHatAI W8A8 revision `024e24cb` for 8B (X8:15); availability of equivalent 1B/70B checkpoints is **not verified**; otherwise llm-compressor must produce them (BRIEF §2.2 already allows this).
