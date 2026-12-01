# Brief: turn `benchmark` into a three-engine CPU inference benchmark

**Audience:** the manager agent (Claude Opus 5.5) and every subagent it starts.
**Owner:** Lucian. Repository: `github.com/struggling-student/benchmark`, branch `develop`.
**Location of this file:** `docs/refactor/BRIEF.md`. It is the source of truth for the refactor. Re-read it after every
context compaction and before every phase. If reality contradicts it, record the contradiction in
`docs/refactor/DECISIONS.md` and follow the decision. Never ignore the contradiction silently.

---

## 1. Mission

Turn this repository into **one benchmark harness that runs three CPU inference engines the same way** and stores all
the data of every run:

| Engine | What it is | Where it comes from |
| --- | --- | --- |
| **llama.cpp** | ggml CPU backend, AMX build | upstream, pinned commit |
| **vLLM** | CPU backend, AMX build | upstream, pinned release (stock) + an optional, clearly labelled patched variant (§6.3) |
| **TinyLlama.c** | Lucian's own C11 engine (`run` = FP32, `runq` = Q8_0) | `github.com/LucianCrainic/TinyLlama.c`, branch `develop`, pinned commit |

"The same way" means: the same token IDs in, the same number of tokens out, the same decoding rule, the same context
cap, the same warm-up policy, the same timing boundaries, the same counters and power sampling, and the same result
format. Differences that cannot be removed (numeric formats, KV dtype, threading model) are **recorded and labelled**,
never hidden.

### 1.1 In scope

- The engine × model × checkpoint matrix of §2.
- Single-request inference only: one request in flight, batch 1. **No concurrency, no serving-load tests.**
- Synthetic fixed-length workloads that separate prefill-heavy and decode-heavy behaviour, decode at depth, and a
  long-prompt workload (§5).
- Detailed per-request and per-token latency metrics, hardware counters (`perf`), power and energy (RAPL), memory
  placement evidence (§4).
- Storing raw and normalized run data in the repository in a stable, documented format (§7).
- Documentation of everything in `docs/` (§10).

### 1.2 Out of scope

- Analysis, statistics across runs, plots, tables for papers. A **separate repository** will do that later. This
  repository only has to produce data in a format that repository can consume without reverse engineering.
- Model-quality evaluation (accuracy scores). A greedy-output agreement check across engines is in scope as a sanity
  check (§4.6), not as a quality metric.
- GPUs, Docker, dashboards, MLPerf compliance.
- Changing TinyLlama.c, llama.cpp or vLLM source in their own repositories. Changes this benchmark needs go in
  `patches/` with a document (vLLM), or as a written request in `docs/requests/` (TinyLlama.c).

### 1.3 The situation right now

The cluster (CRESCO8) is **down**. All work now is local. Everything that needs the cluster is still implemented,
tested as far as possible locally (mocks, fakes, the 1B model on a laptop CPU, dry runs), marked as
**not cluster-validated**, and listed in `docs/refactor/VALIDATION.md` with the exact check to run on the first day
back on the cluster. Writing code that may not work yet is fine. Claiming it works is not.

---

## 2. The fixed matrix

### 2.1 Models

| Key | Hugging Face ID | Notes |
| --- | --- | --- |
| `llama-3.2-1b` | `meta-llama/Llama-3.2-1B-Instruct` | local development and smoke tests |
| `llama-3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | main research model |
| `llama-3.1-70b` | `meta-llama/Llama-3.1-70B-Instruct` | FP32 ≈ 263 GiB, Q8_0 ≈ 70 GiB; capacity rules apply (§5.4) |

All three share the Llama 3 tokenizer (vocabulary 128256). One revision per model is pinned and recorded; every engine
uses artifacts derived from that same revision. The earlier 70B comparison used the NousResearch mirror at revision
`d50656ee28e2c2906d317cbbb6fcb55eb4055a84`; reuse it or record why not. Gated models need `HF_TOKEN` from the
environment. Never write it to a file, a log or a result.

### 2.2 Checkpoints: two classes, one honest mapping

| Class | llama.cpp | TinyLlama.c | vLLM CPU |
| --- | --- | --- | --- |
| **FP32** | F32 GGUF converted from the pinned snapshot | v3 export, `run` | HF snapshot loaded with `dtype=float32` |
| **Q8** | Q8_0 GGUF (32-element blocks, FP16 scales) | `runq` on **the same Q8_0 blocks**, repacked from the GGUF (prior art: `TinyLlama.c@6647545:tools/xengine70/repack_q8.py`) so both engines read numerically identical weights | Q8_0 GGUF is not expected to work on the CPU backend (**verify on the pinned release**). Nearest equivalent: an INT8 W8A8 compressed-tensors checkpoint (per-channel int8 weights, dynamic per-token int8 activations) from the same base revision, published (RedHatAI) or made with llm-compressor |

Rules:

- Results carry the real format, not the class name: `weight_format`, `group_size`, `scale_dtype`,
  `activation_format`, `kv_dtype`, `lm_head_format`. vLLM's Q8 cell is labelled `int8-w8a8-per-channel`, never
  `Q8_0`.
- Whether TinyLlama.c also runs its own gs64 export as a second Q8 treatment is a recorded decision (ADR), not a
  default.
- The KV-cache dtype differs between engines by default (in the earlier comparison: FP32 TinyLlama.c, F16 llama.cpp,
  BF16 vLLM) and it changes decode at depth. Decide in an ADR whether the default is "native" or "matched where the
  engine allows" (for example llama.cpp `-ctk/-ctv f32` in FP32 cells). Record it in every run either way.

### 2.3 Builds: AMX

- llama.cpp and vLLM are **built with AMX support** and run with it. In llama.cpp the AMX kernels cover Q8_0 (and
  Q4_0/Q4_1) through the AMX extra buffer type. **Confirm on the pinned commit** (`ggml/src/ggml-cpu/amx/`).
- **AMX has no FP32 tiles.** FP32 cells therefore run AVX-512 in every engine even though the builds are AMX
  builds. That is expected and must be stated in the results (`amx_expected: false` for FP32 cells), not treated as a
  failure.
- Prove AMX use, do not assume it: the `EXE.AMX_BUSY` counter (used before on these nodes) is non-zero in Q8 prefill
  windows. `AMX_OPS_RETIRED.INT8` read 0 on this CPU, so do not rely on it.
- Every build records its commit, compiler and version, flags, and the ISA it was built for. Builds happen on compute
  nodes, never on login nodes.

### 2.4 Hardware and placement (cluster)

| Item | Value |
| --- | --- |
| CPU | 2 × Intel Xeon CPU Max 9480, 56 cores each, SMT off (an SMT-on node may come) |
| Memory | 64 GB HBM2e per socket, ≈1 TiB DDR5 per node |
| Mode | **Flat**, Quadrant today: NUMA 0/1 = DDR + cores (socket 0/1), NUMA 2/3 = CPU-less HBM (socket 0/1). A **Flat + SNC4** node may become available: 8 DDR nodes with cores and 8 HBM nodes. |
| Measured rooflines (from `struggling-student/hw-bench`) | local HBM read ≈ 552 GB/s per socket, local DDR ≈ 262–268 GB/s per socket, remote HBM ≈ 50 GB/s |

- **Never hard-code NUMA node numbers.** Discover the topology at run time: which nodes have cores, which are
  memory-only (HBM), and which HBM node belongs to which DDR node or socket. Everything must keep working on
  Quadrant and on SNC4.
- Placement treatments: `hbm` and `ddr` × 1 socket and 2 sockets. A `hybrid` (HBM+DDR) treatment exists only in
  TinyLlama.c. Keep the placement model open for it, but it is not part of the first matrix.
- Placement is **proven, not assumed**: per-process per-node memory (`numastat -p`, `/proc/<pid>/numa_maps`) after
  load and after the run, and per-tier CAS-read bandwidth from uncore counters during the run.
- Each engine places memory differently (§6). Whatever an engine does when asked is itself a reported result.

---

## 3. Prior art: reuse it, do not rediscover it

1. **This repository** already has: model preparation into GGUF with provenance, ISA checks against CPU flags, Xeon
   Max Flat/Cache detection, symbolic `hbm`/`ddr` binding resolved after allocation, telemetry (psutil, RAPL),
   provenance records, a shared streaming API client, Slurm and campaign scripts, and the investigation
   `docs/investigations/llamacpp-placement-instability.md`. Inventory it first (§9, Phase 0). Keep what fits and
   delete the rest with a reason.
2. **TinyLlama.c's cross-engine comparison**, removed from that repository in commit `205524f` and still present at
   **`TinyLlama.c@6647545`**. It solved most of the hard parts of this task:
   - `docs/results/xengine-8b.md` and `docs/results/xengine-70b.md`: plan, fairness rules, engine settings, results,
     validation records.
   - `tools/xengine70/bench.h`, `native_c.c`, `native_cpp.cpp`: **one in-process timing loop shared by TinyLlama.c
     and llama.cpp** (token IDs in, greedy over logits, the same clock for both engines). This is the model for the
     native drivers.
   - `tools/xengine_vllm_client.py`: the vLLM streaming client.
   - `scripts/lib/xengine-common.sh`: perf event groups (calibrated DDR/HBM CAS, UPI flits, RAPL, `EXE.AMX_BUSY`),
     no-multiplexing counter groups split across repeats, idle baseline, marker files that cut load, prefill and
     decode windows.
   - `scripts/vllm/numa-hbm.patch`: the one-line vLLM CPU-worker patch that makes HBM reachable in Flat mode.
   - `tools/xengine70/repack_q8.py`: exact Q8_0 GGUF → TinyLlama.c repack.
   Read it with `git show 6647545:<path>` in a clone of TinyLlama.c. Port the ideas and code into this repository's
   structure. Cite the source commit in the docs.
3. Lessons already learned on these nodes. These are rules:
   - A node-wide **kernel-mode stall** of about 6–14 s lands early in the first compute of every process (about 1.5 s
     on 8B, up to 14 s on 70B) and can take up to 46% off a decode window that overlaps it. Every engine process gets
     an **untimed compute prewarm of at least 30 s** before measured requests. TinyLlama.c has
     `LLAMA_BENCH_PREWARM_SECONDS` for this; the other engines get the equivalent through warm-up requests.
   - Stock vLLM CPU rebinds each worker's memory to the NUMA node of its cores, which is **DDR in Flat mode**, and
     overrides `numactl --membind`. In the earlier test, 99.9% of decode reads came from DDR.
   - llama.cpp `--numa distribute` puts threads on CPU-less HBM nodes in Flat mode. Do not use it. llama.cpp has no
     CPU tensor parallelism: on two sockets, one process reading interleaved pages sends about half of all reads
     across UPI. That is its real behaviour, and it gets reported.
   - HBM power is not visible in the RAPL DRAM domain. Report what RAPL can and cannot see.
   - Privileged uncore counters may be missing on some nodes (the Cache node in the earlier work). Those cells are
     timing-first and say so.

---

## 4. Measurement protocol (normative)

This section defines what "identical" means. Implementations follow it. A deviation needs an ADR.

### 4.1 The request

- **Input is token IDs**, generated once per (workload, tokenizer, length) and stored with a SHA-256. No engine
  tokenizes the measured prompt itself. BOS handling is identical: one BOS, included in the prompt length.
- No chat template for synthetic workloads. Long-prompt workloads may use one; if so, it is applied once when the
  token IDs are built, never by the engine.
- Greedy decoding (argmax), EOS ignored, **exactly** `output_tokens` generated. A run that produces a different count
  fails.
- A fixed context cap per workload, the same for all engines. Prefix caching off. Each request starts with an empty
  KV cache.
- One request in flight, batch 1. Prefill chunk/batch size is a recorded engine setting. Do not force it equal across
  engines if that would cripple one of them. Record the native default and any override.

### 4.2 Process lifecycle per run

```
start process → load model (timed: load_seconds) → prewarm ≥ 30 s compute (untimed)
→ W warm-up requests of the measured shape (untimed) → R measured requests → teardown
```

The defaults W = 1 and R = 5 are configurable. Every measured request is a full record. No repeat is ever dropped
silently.

### 4.3 Clock and trace

Every measured request produces a trace in one common schema, whatever the engine:

- `t_submit`, `t_first_token`, `t_token[i]` for every generated token, `t_done`, from **one monotonic clock** with
  nanosecond resolution, plus a `CLOCK_REALTIME` anchor so traces can be aligned with perf/RAPL interval data.
- Phase markers (`load_start`, `load_end`, `prefill_start`, `first_token`, `decode_end`) written as they happen, for
  slicing counter time series.
- The generated token IDs.

How each engine produces this trace (preferred design, confirm in Phase 0):

| Engine | Driver |
| --- | --- |
| TinyLlama.c | Small native C driver against the engine's runtime API (`engine_forward_batch`, `engine_forward`), following `xengine70/native_c.c` + `bench.h`. The engine's own `--benchmark --json` report is kept as a cross-check. It has no per-token timestamps. |
| llama.cpp | Small native C++ driver against `libllama`, following `xengine70/native_cpp.cpp`, sharing the timing loop with the C driver. `llama-bench` (pp/tg, `-d` depth) is kept as a cross-check. |
| vLLM | In-process engine with per-token streaming timestamps if the pinned release allows it cleanly. Otherwise the local OpenAI-compatible server with a streaming client and the measured transport overhead recorded (it was ≈ 7 ms TTFT before). Decide by ADR. |

The engine's own self-reported numbers are stored next to the trace as secondary evidence and never replace it.

### 4.4 Metrics computed from the trace (primary)

Per request, then aggregated over R repeats (median, min, max, mean, stdev, CV):

| Metric | Definition |
| --- | --- |
| `ttft_s` | `t_first_token − t_submit` |
| `prefill_tps` | `prompt_tokens / ttft_s` (includes the first sample; documented as such) |
| `decode_tps` | `(output_tokens − 1) / (t_done − t_first_token)` |
| `tpot_s` | inverse of `decode_tps` |
| `itl_*` | inter-token gaps: p50, p90, p99, max, stdev, CV; first-k vs steady-state split |
| `decode_tps_by_depth` | decode rate in fixed context-position buckets (for example every 256 positions), so decode slowdown with KV growth is visible inside one long generation |
| `e2e_s` | `t_done − t_submit` |
| `load_s` | model load time (per process, not per request) |
| `peak_rss_bytes`, `rss_by_node` | from process sampling and `numastat` |

Flag any cell with a decode or TTFT CV above 5%.

### 4.5 Hardware and power (per phase: load, prefill, decode, idle)

Collected as interval time series, then sliced by the phase markers:

- **perf, system-wide, per socket, interval 100–200 ms:** core cycles, reference cycles, instructions (IPC, effective
  frequency), `EXE.AMX_BUSY`, LLC misses, DDR CAS reads/writes and HBM CAS reads/writes from the uncore (bytes =
  `ddr_cas × 64`, `hbm_cas × 32` as calibrated earlier; re-verify), UPI data flits both directions, and optionally
  dTLB misses and top-down stall slots if they fit without multiplexing.
- **Counter groups must not multiplex.** Split groups across repeats (repeat k = MEM group, repeat k+1 = COMPUTE group,
  one repeat with no perf at all for clean timing) and record the enabled/running ratio of every event.
- **RAPL:** package and DRAM energy per socket. **Idle baseline** (≥ 10 s, same node, no engine) is recorded per
  campaign and subtracted where the metric says so.
- **Derived:** GB/s per tier per socket; bytes read per decoded token compared with nominal model bytes (+ KV bytes);
  achieved bandwidth as a fraction of the measured roofline; UPI bytes per token; joules per prompt token (prefill
  window) and per output token (decode window), raw and idle-subtracted; average watts per socket.
- Missing permissions or events → `null` plus a warning that names the reason. **Never a zero, never an estimate.**
  Local runs without privileged perf are expected to produce mostly `null` hardware fields.

### 4.6 Validity checks run on every result

- Output length exact, prompt-manifest hash matches, the requested placement matches the measured placement
  (thresholds documented), AMX busy > 0 where `amx_expected`, no counter multiplexing.
- **Cross-engine greedy agreement:** the index of the first generated token where two engines diverge. FP32 cells are
  expected to agree for a long stretch (the earlier 70B FP32 run agreed on all 128 tokens). A short FP32 agreement is
  a warning to investigate. In Q8 cells divergence is expected (different numerics) and is only reported.
- Any failed check makes the run `status: invalid` with the reason. It stays in the results and is never deleted.

---

## 5. Workloads

### 5.1 Principles

- Synthetic fixed lengths, defined by `(input_tokens, output_tokens[, depth])`, exact, single request.
- The focus is the **memory system**, so the suites favour decode, but prefill is measured carefully too: TinyLlama.c
  is currently weak in prefill and TTFT, and that is under active work.
- Every shape is tagged `prefill-heavy`, `decode-heavy`, `balanced`, `depth` or `long-prompt` and cites its source.

### 5.2 Suites (starting proposal; refine in Phase 0, record changes in an ADR)

| Suite | Shapes | Why |
| --- | --- | --- |
| `smoke` | 32/8, 128/16 | local and CI checks with the 1B model; seconds per cell |
| `prefill-sweep` | input ∈ {128, 512, 1024, 2048, 4096, 8192, 16384, 32768}, output 1 | TTFT and prefill rate vs length; this is where the AMX prefill path is visible |
| `decode` | input 128, output ∈ {128, 512, 2048} | decode-dominated, memory-bandwidth-bound |
| `depth` | 128 output tokens after a context of {0, 2048, 8192, 32768} | decode cost as KV grows: KV traffic per token on HBM vs DDR (llama.cpp `-d`, TinyLlama.c `--warm-context`, and the equivalent for vLLM) |
| `shapes` | 1k/1k (chat), 1k/8k (long generation), 8k/1k (summarization), 2048/128, 128/2048, 5000/500 | ISL/OSL pairs used across the industry: InferenceMAX uses 1k/1k, 1k/8k, 8k/1k; TensorRT-LLM's performance tables use a grid that includes 128/2048, 2048/128, 5000/500 and 20000/2000. Real-trace anchors from Splitwise (Azure): coding ≈ 1500 in / 13 out (median), conversation ≈ 1020 in / 129 out |
| `long-prompt` | from the long-context benchmark Lucian names in the kick-off prompt (§5.3) | realistic long inputs; used **for performance only** (single request, fixed output length); no accuracy scoring in v1 |

The old `fixed_*` workloads (literature batch-throughput shapes with 128 prompts) do not fit single-request
measurement. Move them and `docs/06_LITERATURE_RESULTS.md` to `docs/history/` with a note, unless Phase 0 finds a
single-request use for a subset.

### 5.3 Long-prompt workload

If Lucian has not named the benchmark yet, prepare a shortlist and ask. Candidates:

- **RULER** (synthetic, lengths controllable from 4K to 128K): the best fit for fixed-length performance work.
- **LongBench / LongBench v2** (realistic tasks; v1 averages about 8K tokens, v2 ranges from 8K to 2M words, so v2
  needs truncation to the model's 128K window).
- **InfiniteBench** (about 200K tokens on average; needs truncation).
- **HELMET** (controllable lengths up to 128K).

For any of them: select samples, apply one fixed template, tokenize once into token-ID manifests at fixed target
lengths (truncate or pad by a documented rule), and record the dataset revision and sample IDs. Data files that
cannot be redistributed stay outside git, fetched by a script.

### 5.4 Capacity and cost rules

- Before a campaign, compute for every cell: weights + KV bytes (per engine KV dtype) + workspace, per socket and per
  tier. Cells that cannot fit (for example 70B FP32 in HBM, or 70B at a 32K context in HBM) are **skipped with
  reason `capacity`**, never attempted blindly.
- Provide a **wall-clock estimator** per campaign from rough rates (70B FP32 on DDR decoded at about 1.7 tok/s in the
  earlier run, so 1k/8k on 70B is many hours per cell). Campaigns are tiered: `pilot` → `core` → `full`. The manager
  presents the estimate before proposing a cluster campaign.

---

## 6. Engine-specific requirements

### 6.1 llama.cpp

- AMX build, pinned commit, `GGML_NATIVE` on the compute node; record OpenMP on or off (the earlier work used
  `GGML_OPENMP=OFF`).
- Placement: no `--numa`. 1 socket: `numactl --cpunodebind=<socket DDR node> --membind=<target node>`. 2 sockets:
  bind CPUs to both sockets and interleave across the two target nodes. `--no-mmap`. A thread count equal to the
  cores used. Flash attention on or off is a recorded setting.
- Read `docs/investigations/llamacpp-placement-instability.md` before changing placement code.

### 6.2 TinyLlama.c

- Built from a path given in the cluster config at a pinned commit, Release preset, AMX available. Its own
  environment variables (`LLAMA_SOCKETS`, `LLAMA_PLACEMENT`, `LLAMA_PLACEMENT_STRICT`, `LLAMA_KERNELS`,
  `LLAMA_PREFILL_BATCH`, `LLAMA_BENCH_PREWARM_SECONDS`, …) are the placement and execution controls. Read its
  `docs/configuration.md`. Every value used is recorded.
- It reads the topology itself and verifies its page placement. Store its placement report as evidence.
- On a non-Xeon-Max development machine it runs only with `LLAMA_TOPOLOGY=virtual:SxT` and scalar or AVX-512
  kernels. Local results are for function, never for performance.
- If the driver needs something the engine does not expose, write `docs/requests/tinyllama.md` (what, why, the
  proposed API). Do not edit the engine.

### 6.3 vLLM CPU and Flat mode

- AMX build (or the pinned CPU image), pinned release, `VLLM_CPU_OMP_THREADS_BIND` explicit (one range per TP rank,
  one rank per socket for 2 sockets), `VLLM_CPU_KVCACHE_SPACE` sized per cell, prefix caching off.
- **Flat-mode HBM:** check whether the pinned release still rebinds memory to the cores' node. If it does, the
  benchmark supports two labelled variants:
  - `vllm` (stock): run as shipped. On Flat nodes its memory lands on DDR whatever `numactl` says. That is a finding.
  - `vllm-hbm` (patched): `patches/vllm-cpu-worker-hbm.patch`, ported from `TinyLlama.c@6647545:scripts/vllm/numa-hbm.patch`
    and generalized so that the HBM node of each rank comes **from topology discovery** (correct on Quadrant and on
    SNC4), not from a fixed offset.
  - Whether the patch is applied at build time or at runtime on the cluster is an open question for the first
    cluster session. Implement the patch, a function that applies it, and a placement check that detects which
    variant actually ran.
- A patched result is never presented as stock, in data or in docs.

---

## 7. Results: storage format (the contract with the future analysis repository)

Results are **committed to this repository**. Design for that:

```
results/
  <campaign>/                       e.g. 2026-12-cresco8-core
    campaign.yaml                   matrix, engine pins, node(s), idle baseline reference, notes
    index.csv                       one row per run: keys + headline metrics + status (append-only)
    idle/                           idle-baseline perf + RAPL
    <run_id>/                       <engine>_<model>_<ckpt>_<placement>_<workload>_<UTC timestamp>
      run.yaml                      fully resolved config + provenance (commits, hashes, builds, env, topology)
      requests.jsonl                one line per request: trace, token IDs, per-request metrics
      summary.json                  aggregated metrics + validity checks + warnings
      perf/<group>.csv.gz           interval counter series
      power.csv.gz                  RAPL series
      placement.json                numastat / numa_maps snapshots, engine placement reports
      engine/                       raw engine logs and self-reports
```

- Every file is described field by field, with units, in `docs/results-format.md`, with a `schema_version`. Changing
  the schema means bumping the version and adding a migration note.
- Size discipline: compress series, set a per-run size budget (proposed: warn above 20 MB), and decide in an ADR
  whether large raw files use Git LFS.
- Local and test runs go to `results/_local/` (git-ignored). Only cluster campaigns are committed.

---

## 8. Target repository structure

Simple, flat, obvious names. One concept per folder. This is the default. Deviate only through an ADR approved by
Lucian at the Phase 0 checkpoint.

```
benchmark/
├── README.md                   what this is, quick start, links to docs
├── CLAUDE.md                   standing rules for every agent session (created in Phase 1, short)
├── pyproject.toml
├── configs/
│   ├── engines/                llamacpp.yaml · vllm.yaml · vllm-hbm.yaml · tinyllama.yaml
│   ├── models/                 llama-3.2-1b.yaml · llama-3.1-8b.yaml · llama-3.1-70b.yaml
│   ├── workloads/              smoke.yaml · prefill-sweep.yaml · decode.yaml · depth.yaml · shapes.yaml · long-prompt.yaml
│   ├── placements/             hbm-1s.yaml · hbm-2s.yaml · ddr-1s.yaml · ddr-2s.yaml
│   ├── campaigns/              pilot.yaml · core.yaml · full.yaml
│   └── cluster/                cresco8.example.env   (real *.env files are git-ignored)
├── src/bench/
│   ├── cli.py                  prepare · build · plan · run · campaign · check
│   ├── config.py
│   ├── topology.py             CPU flags, NUMA/HBM discovery, Flat/Cache/SNC detection
│   ├── workloads.py            token-ID manifests, capacity and cost estimates
│   ├── engines/                base.py · llamacpp.py · vllm.py · tinyllama.py · fake.py (for tests)
│   ├── monitor/                perf.py · rapl.py · placement.py · process.py · markers.py
│   ├── metrics.py              trace → metrics (§4.4, §4.5)
│   ├── checks.py               validity checks (§4.6)
│   └── store.py                results layout (§7)
├── drivers/                    native timing drivers: common/bench.h · tinyllama_driver.c · llamacpp_driver.cpp · vllm_driver.py
├── patches/                    vllm-cpu-worker-hbm.patch (+ README)
├── scripts/                    setup-venv.sh · build-llamacpp.sh · build-vllm.sh · build-tinyllama.sh · prepare-models.sh
├── slurm/                      run-cell.sbatch · run-campaign.sbatch
├── tests/                      unit tests with the fake engine and fixture traces; no cluster needed
├── docs/                       see §10
└── results/                    see §7
```

Remove what no longer has a user: GPU and CUDA profiles, Docker paths (keep Apptainer only if the vLLM image needs
it), shared-API batch workloads, old campaign scripts, and the banner and badges if they no longer describe the
project. Each removal is listed in `docs/refactor/INVENTORY.md` with its reason.

---

## 9. Phases

Each phase ends with: everything merged into the integration branch, tests green, the docs updated, `STATUS.md`
updated, and a short report to Lucian.

| Phase | Content | Main output |
| --- | --- | --- |
| **0. Discovery and plan** | Inventory of the current repository (keep / adapt / delete with reason); study of `TinyLlama.c@6647545` and its result docs; verification of the engine facts this brief flags as "verify" (llama.cpp AMX types on the pin, vLLM CPU FP32, W8A8, GGUF on CPU, per-token timing API, memory-binding code on the pin); workload refinement; capacity and cost table; ADRs; work-package list. **No code changes, only `docs/refactor/`.** | `docs/refactor/{PLAN,INVENTORY,DECISIONS,OPEN_QUESTIONS,STATUS,VALIDATION}.md` |
| **⏸ Checkpoint** | **Stop.** Present the plan, the target tree, the ADRs and the open questions to Lucian. Wait for his go-ahead. | |
| **1. Skeleton** | New layout, config schema, `CLAUDE.md`, CLI skeleton, `fake` engine, results schema and store, deletion of dead paths; existing useful code moved and adapted. Tests green. | runnable `bench plan` / `bench run --engine fake` |
| **2. Workloads** | Token-ID manifest builder, suites, capacity and cost estimator, long-prompt importer. | `bench plan <campaign>` prints cells, skips with reasons, and an estimate |
| **3. Engines** (parallel) | Three adapters + native drivers + build and prepare scripts (AMX builds, F32/Q8_0 GGUF, TinyLlama.c exports + exact Q8 repack, vLLM FP32 + W8A8), vLLM HBM patch | local 1B smoke run per engine where the laptop allows; otherwise fakes and a dry-run command dump |
| **4. Monitoring** (parallel with 3) | perf groups and slicing, RAPL, idle baseline, placement evidence, process sampling, markers; graceful `null` without privileges | fixture-based tests with recorded perf CSVs from the earlier work, if any are available |
| **5. Metrics and checks** | trace → metrics, aggregation, validity checks, cross-engine agreement, `index.csv` | golden-file tests |
| **6. Campaign and Slurm** | campaign runner (resumable, one cell at a time, never overwrites), Slurm scripts, cluster config example | `bench campaign pilot --dry-run` prints the exact commands |
| **7. Docs and hand-off** | the full `docs/` (§10), the "first day back on the cluster" runbook in `VALIDATION.md`, README; **final review by a fresh Opus agent** that has not seen the work, with the brief and the repository as its only inputs | review report + fixes merged |

---

## 10. Documentation the team writes

```
docs/
├── README.md                index and reading order
├── overview.md              purpose, matrix, what is and is not measured
├── setup.md                 environment, AMX builds of each engine, model preparation, cluster config
├── running.md               one cell, a suite, a campaign, locally and on Slurm
├── workloads.md             every suite and shape, its tag, its source, the long-prompt dataset
├── metrics.md               normative definitions (§4), units, phase windows, perf events and calibration
├── results-format.md        the storage contract (§7)
├── hardware.md              Xeon Max topology, Flat/Quadrant/SNC4, placement, rooflines, RAPL limits
├── engines/
│   ├── llamacpp.md          settings, placement, AMX, quirks, fairness notes
│   ├── vllm.md              settings, W8A8, Flat-mode problem, stock vs patched
│   └── tinyllama.md         settings, driver, Q8 repack, requests to the engine
├── requests/tinyllama.md    what the benchmark needs from the engine (if anything)
├── history/                 old docs kept for the record (literature baselines, investigations, old README)
└── refactor/
    ├── BRIEF.md             this file
    ├── PLAN.md              phases → work packages, dependencies
    ├── STATUS.md            live board: WP, model, branch, worktree, state, last update
    ├── DECISIONS.md         ADR log: context, options, decision, consequences, date
    ├── INVENTORY.md         old path → new path / deleted (reason)
    ├── VALIDATION.md        per feature: implemented / locally tested / cluster-validated, + first-day cluster runbook
    ├── OPEN_QUESTIONS.md    questions for Lucian, with a proposed default for each
    └── LOG.md               one line per merge: date, WP, branch, summary, tests
```

Writing style: plain, precise, short sentences; commands as examples; no invented paths, partitions or numbers;
every number has a source (a job, a file, or a citation).

---

## 11. How the team works

### 11.1 Roles

- **Manager (you, Opus 5.5, the main session).** You plan, split the work, start subagents, review, merge, keep
  `STATUS.md`, `PLAN.md`, `LOG.md` and `DECISIONS.md` current, and talk to Lucian. You write code yourself only for
  small integration fixes during a merge. You own cross-cutting interfaces (config schema, trace schema, engine base
  class, results schema). Those land first and other packages build on them.
- **Subagents.** Pick the model by difficulty:

| Model | Use for |
| --- | --- |
| **Opus** | measurement protocol and trace schema, native C/C++ drivers, perf/uncore design and slicing, topology and SNC4 handling, the vLLM patch, metric definitions, the final independent review, any work package that failed review twice |
| **Sonnet** | most implementation: config, CLI, engine adapters, workloads, results store, checks, scripts, Slurm, tests, most docs |
| **Haiku** | mechanical work: moves and renames, deletions from the inventory, link and reference checks, lint and format fixes, searches and inventories, consistency passes over docs |

### 11.2 Work packages

Every task you hand out is a work package (WP) with:

- `WP-<n>` id, title, model, dependencies;
- **owned paths** (files and folders it may change; two parallel WPs never own the same path);
- inputs to read (sections of this brief, files, prior-art paths);
- concrete deliverables and **acceptance criteria**, including the test command;
- what must be documented and where.

### 11.3 Worktrees and branches

- Integration branch: `refactor/three-engine`, created from `develop` at the start.
- Each WP: branch `refactor/wp-<n>-<slug>` in its own worktree under `../benchmark-wt/wp-<n>` (or the Agent tool's
  `isolation: worktree`), branched from the current integration branch.
- At most **4 WPs in parallel**. Start a new one as soon as one is merged and its dependencies are met.
- Merge with `--no-ff` into the integration branch after review, then remove the worktree and delete the branch.
- Conventional commits (`feat(engines): …`, `fix(monitor): …`, `docs(refactor): …`, `refactor: …`, `test: …`).
  Commits use the repository's configured git identity (Lucian's). **No AI co-author trailers, no tool names in
  commit messages or branch names** (consistent with the existing history).
- Never force-push, never rewrite `develop`, **never push to `origin` unless Lucian says so**. Merging the
  integration branch into `develop` happens at the end, with his approval.

### 11.4 The subagent's report (required format)

```
WP-<n> report
Summary: <2–4 lines>
Changed: <paths>
Tests: <commands run> → <result>
Not tested / needs cluster: <what, why, the exact check to run later>
Deviations from the brief: <none | what and why>
Open questions: <none | list>
Docs updated: <paths>
```

### 11.5 Review gate (manager)

For every report:

1. Read the diff, not just the report. Check it against the acceptance criteria and §4 and §7.
2. Run the tests yourself in the worktree.
3. Check that docs, `VALIDATION.md` entries and `null`-with-warning behaviour are present.
4. Decide:
   - **Accept** → merge, clean up, log in `LOG.md`, update `STATUS.md`.
   - **Rework** → send a specific fix list to the same agent (continue it, so it keeps its context). After two failed
     rounds, reassign to a stronger model with the history.
   - **Split** → if the WP turned out larger than planned, merge what is sound and create follow-up WPs.

### 11.6 Talking to Lucian

- Stop and ask (with `AskUserQuestion` when available) only for decisions that are expensive to undo or genuinely his:
  the target structure, schema contracts, which variants count as "the" result, git pushes, anything that touches
  his other repositories. Everything else: decide, record an ADR, move on.
- After each phase, send a short report: what was merged, what is untested and why, the open questions, the next
  phase.

---

## 12. Non-negotiable rules

1. Never invent a number, a path, a partition, a node name or an engine capability. Unknown → `null` + warning in
   data, "not verified" in docs.
2. Never claim cluster behaviour without cluster evidence. Local tests prove function, not performance.
3. Patched or tuned engine variants are always labelled as such.
4. No secrets, tokens or credentials in files, logs or results. No model weights, GGUFs or containers in git.
5. Never hard-code NUMA node IDs or core counts. Derive them from the topology at run time.
6. Never delete or overwrite a result. Re-runs get new run IDs.
7. Do not modify TinyLlama.c, llama.cpp or vLLM in their own repositories.
8. Keep the old tests passing until the code they cover is intentionally removed (removal listed in `INVENTORY.md`).
9. Keep `docs/refactor/STATUS.md` true at all times. It is how Lucian sees the state when he comes back.
