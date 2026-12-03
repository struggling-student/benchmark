# Q8 decode bandwidth vs thread count (TinyLlama.c)

Status: **pre-registered** (2026-12-03). Written before any cell of `q8-threads` ran, and revised once after an
independent design review (the review's findings and their disposition are in the LOG). The results section is added
after the run and does not edit §1–§6. Everything here is exploratory: R = 5, one node.

## 1. Question

In `2026-12-explore-q8`, TinyLlama.c (pin `b227bf5`) decodes Llama 3.1 8B Q8 at 0.65–0.76 of the HBM read ceiling on
one socket and 0.58–0.65 on two. On DDR the same decode reaches 0.87–0.91 and 0.76–0.80. 70B gets closer on every
comparable placement: `ddr-1s` 0.957, `ddr-2s` 0.892, and `hybrid-2s` at 798 GB/s, which is 0.72 of the two-socket HBM
ceiling.

Where do the missing milliseconds per token go? The goal is a **gap account** for each cell: ms per token per cause,
plus a residual. It is not a single winner.

## 2. Facts established before the run (Phase 0)

1. **How the metric counts bytes.** `roofline_fraction` is the read GB/s measured by the memory-controller counters in
   the decode window, divided by the ceiling per socket times the number of sockets (`src/bench/metrics.py`).
   - HBM bytes are CAS × 32 B and DDR bytes are CAS × 64 B. Writes are excluded.
   - Because the bytes come from the controllers, **KV-cache reads are counted**.
   - TinyLlama.c keeps the KV cache in FP32: 256 KiB per position on 8B.
   - At 32768×128 the measured traffic is 16.9–17.0 GB/token, which equals the weights (8.44 GB) plus the whole FP32 KV.
   - The fall with context (0.758 at 128×2048 → 0.653 at 32768×128, `hbm-1s`) is therefore **not** an artifact of the
     metric. The long-context bytes are moved less efficiently.
2. **The 70B reference is HBM traffic.** In `hybrid-2s` all 80 layers sit in HBM; only the packed prefill copy is in DDR.
   - Decode reads 796.6 GB/s from HBM and 1.3 GB/s from DDR.
   - So HBM alone delivers ≈ 800 GB/s to this engine on two sockets.
   - `hybrid-2s` is therefore the like-for-like large-matrix reference, and no `hbm-2s` 70B variant is added.
3. **The denominator.** The ceiling is one fixed value per tier: HBM 552.99 and DDR 261.38 GB/s per socket.
   - It comes from an AVX-512 read kernel on socket 0: 56 threads, 8 GiB, median of 5. It does not change with thread
     count.
   - Read curves of the same kernel on one socket:

     | Threads | 14 | 28 | 56 |
     |---|---|---|---|
     | HBM (GB/s) | 224 | 396 | 562 |
     | DDR (GB/s) | 214 | 268 | 262 |

   - Two sockets at 112 threads: HBM ≈ 1100, DDR ≈ 524.
   - Every cell here gets two fractions:
     - **frac_s**, against the full-socket ceiling (the headline);
     - **frac_n**, against the **n-thread ceiling** measured in the same job with the same CPU list (the diagnostic).
4. **Prior lead against a clock-bound kernel at 56 threads.**
   - The 8B decode executes ≈ 0.243 instructions per byte read on both tiers: HBM IPC 1.06 at 1.71 GHz, DDR IPC 0.49 at
     2.10 GHz.
   - On `hbm-1s`, a 12 % difference in core clock between two explore-q8 cells moved tok/s by less than 2 %.

## 3. Engine facts used by the predictions (read from the code at `b227bf5`)

- **Decode kernels.** Decode is AVX-512 VNNI GEMV; it does not use AMX. Each socket has a persistent pinned team.
  `LLAMA_THREADS` is the number of workers per socket, pinned to the first N allowed CPUs.
- **Checkpoints.** Both models' benchmark checkpoints are Q8 with group size 32: int8 weights plus one FP32 scale per 32
  weights, so 4608 B per 4096-column row.
- **One socket, per token.** Each layer runs 5 team jobs: QKV, attention, Wo+residual, W1/W3+SwiGLU, W2+residual. The
  classifier adds one more. That is 5L + 1 dispatch/join pairs, plus 1 barrier inside each attention job. Waits spin
  2048 `pause` then `sched_yield`; there is no futex.

  | | Team jobs | Barriers | Sync points per token |
  |---|---|---|---|
  | 8B (L = 32) | 161 | 32 | **193** |
  | 70B (L = 80) | 401 | 80 | **481** |

- **Two sockets, per token.** Each socket runs the same jobs and barriers as above. On top of that there are 2
  flag-based cross-socket reductions per layer (Wo, W2) and one cross-socket fork/join:

  | | Cross-socket reductions | Cross-socket fork/join | Sync points per token |
  |---|---|---|---|
  | 8B | 64 | 1 | **258** |
  | 70B | 160 | 1 | **642** |

- **Serial work on the leader thread.** RMSNorm, activation quantization (129 calls per token on 8B), RoPE, the KV
  store and sampling.
- **Static partition.** Each matrix is split by rows as `r0 = d·w/W`, so granularity is one row.
  - Bytes-weighted max/mean work per thread is ≤ 1.008 at every thread count used. It is ≤ 1.031 if a partial 4-row
    block costs as much as a full block. 32 and 64 threads split exactly evenly.
  - **Static partition imbalance cannot explain a 24–42 % gap**, so no even-partition cells are added.
  - Per-thread slices at 56 threads on 8B:

    | Matrix | wk, wv | wq, wo | W2 | W1/W3 |
    |---|---|---|---|---|
    | Slice per thread | 86 KiB | 333 KiB | 1.1 MiB | 2.3 MiB |

## 4. Hypotheses, signatures and pre-registered predictions

**Units and normalization.**
- Per-core rates are reported in GB/s **and** in bytes per core-cycle, using each cell's measured clock: cycles ÷
  ref-cycles × 1.9 GHz from the `compute` group, and turbostat Bzy/Unc MHz for the whole job.
- All pre-registered numbers below come from explore-q8 and hw-bench. Before the decode data is opened, they are
  recomputed with the **same formulas** from the in-job `readbw` ceilings and clocks.

**Baseline** (8B, explore-q8 128×2048, 56 threads):
- `hbm-1s` runs at 20.74 ms/token for 8.70 GB/token.
- The ceiling time is 15.7 ms, so the **gap is 5.0 ms/token** (3.5 ms on `ddr-1s`).
- The per-core rate is 7.49 GB/s at 1.71 GHz, which is 4.38 B/cycle.
- Spread over the 193 sync points, the gap would need **≈ 26 µs per sync point** if H1 alone explained it.
- The same reasoning on 70B `hybrid-2s` (642 points) gives ≈ 42 µs.

**Signatures of the one-socket sweep** (14 / 28 / 42 / 56 on HBM, 14 / 28 / 56 on DDR), using frac_n:

| Shape of frac_n as threads drop | Points to |
|---|---|
| **Rises** | A fixed cost per token or per op (H1, H7) |
| **Falls** | A per-core limit: kernel compute (H8) or miss-level parallelism and prefetch (H3) |
| **Flat** | A loss proportional to bytes at every n (access-pattern inefficiency) |

H8 and H3 are separated not by the sweep but by the three tool contrasts in the H8 row.

| # | Hypothesis | Prediction (8B) | Evidence that confirms / refutes |
|---|---|---|---|
| H1 | Fixed per-op cost: dispatch, join, barrier, stream ramp-up, slowest thread | With a constant 5.0 ms, frac_n on HBM ≈ 0.89 / 0.81 / 0.78 / 0.76 at 14 / 28 / 42 / 56 (more if c(n) falls with n). DDR ≈ 0.90–0.92, flat. | **Sharp test:** c(n) × 193 vs the gap at each n. c(n) comes from three sources: the `syncbench` empty job, the stream-fit intercept on k ≤ 1024 KiB with a CI, and the `gemvskel --split k` slope. **Refuted as the main cause** if c(56) × 193 < 1 ms (gap 5.0 ms). |
| H2 | Dynamic load imbalance (stragglers) | No n-shape of its own. Visible as `readbw --fixed` < deadline mode, and as per-thread rate spread. | (fixed − deadline) ceiling difference; per-thread busy share in `perf record`; two-socket `x_straggler` from the engine profile |
| H3 | Miss-level parallelism / prefetch (Little's law, as in the brief) | frac_n **falls** at low n. The per-core rate is ~independent of core clock. | `readbw --pattern gemv` (same addresses, no math) ≈ `gemvskel onejob` → access pattern / MLP; high `L1D_PEND_MISS.FB_FULL` and pending-miss occupancy per byte at 14 |
| H4 | NUMA / socket placement | — (one socket) | See the two-socket model below |
| H5 | Attention / KV | Negligible at 128×512. At 8192×128 the **frac_n of the extra KV bytes** is the same at 14 and 56 threads if attention is bandwidth-bound. The extra 2.16 GB/token then costs ≈ 9.6 ms at 14 and ≈ 3.9 ms at 56. Lower frac_n at 14 means attention is per-core-bound. | attention excess = profile `attention` ms − KV bytes ÷ BW_read(n), at 14 and 56 threads |
| H6 | Frequency | Clock rises as threads drop. That confounds H1 and H8, so it is measured, not predicted. | turbostat Bzy/Unc MHz through the job; cycles ÷ ref-cycles per cell and per tool |
| H7 | Serial sections (Amdahl) | Fixed ms/token independent of n, scaling with 1/clock | profile: quantize + rmsnorm + rope + kv_store + embedding + sampling |
| H8 | Per-core kernel throughput (GEMV compute-bound) | frac_n **falls** at low n. The per-core rate in **B/cycle** is constant (≈ 4.38): with the 14-thread clock f₁₄, frac_n(14) ≈ 14 × 4.38 × f₁₄ / BW(14). At 1.71 GHz that is 0.47; at 2.6 GHz, 0.71. DDR at 14 ≈ 14 × 4.38 × f₁₄ / 214, and ≈ 0.78 at 28 if the clock stays at 1.71 GHz. | **H8 is supported** if `gemvskel onejob --hot` (L2-resident, compute only) gives a per-core rate ≤ 1.2× the decode per-core rate at 14, and decode B/cycle stays constant across n. **Refuted** if the hot rate is ≥ 2× the decode rate. |

**Two sockets** (`hbm-2s-c28`, `-c42`, `-c55`, `hbm-2s` against `hbm-1s-c28`, `-c42`, `hbm-1s` at the same cores per
socket):
- penalty(n) = t_2s(n) − t_1s(n)/2, in ms/token.
- **H1/H7** (fixed syncs, and serial work that does not halve) predict a **constant** penalty in n. Its size is ≈ 64 ×
  the exchange cost measured by `syncbench exchange` plus the share of the serial work.
- **H2** (straggler across sockets) predicts a penalty that **grows ∝ t_1s(n)** as n drops.
- **H4** predicts UPI bytes/token ≫ the ≈ 2 MiB/token the exchanges need, or remote pages in `numastat -p`.
- `hbm-2s-c55` against `hbm-2s` measures preemption of spinning engine threads by the harness's helpers. These are the
  only cells with no idle core.

**70B vs 8B** (`hybrid-2s-c28` and `hybrid-2s` against `hbm-2s-c28` and `hbm-2s`):
- At each n per socket, solve t = b/BW_k(n) + N_sync·c(n) for the two models: N_sync = 258 (8B), 642 (70B).
- That gives the streaming rate BW_k(n) and c(n) without the tools. They must agree with `gemvskel` 70B `onejob`
  (40 layers ≈ one socket's share) and with `syncbench` to count as consistent.
- H1 predicts that c(n) carries the whole 8B excess over 70B.

**Decision rule.**
- Medians of R = 5 with min–max.
- A difference counts only when the ranges do not overlap **and** it exceeds the minimum effect: max(2 × |Δ| between
  the baseline repeats at start, middle and end of the job, 1 %).
- frac_n carries the interval [min decode ÷ max ceiling, max decode ÷ min ceiling].
- GB/s for all 5 requests is computed as tok/s × median bytes/token. Bytes per token are deterministic; the 3 `mem`
  requests give it.
- Each cell is checked for a trend over request index.

## 5. Gap account (method)

For each cell, with:
- t: measured ms/token;
- b: counter GB/token;
- b_w: weight bytes;
- BW_read(n): n-thread ceiling, deadline mode;
- BW_fixed(n): fixed-work mode;
- BW_pat(n): GEMV address pattern;
- BW_onejob(n): one big GEMV job.

```
gap           = t − b / BW_read(n)
dispersion    = b_w / BW_fixed(n)  − b_w / BW_read(n)       slowest-core cost of a static split (H2, tiles)
pattern       = b_w / BW_pat(n)    − b_w / BW_fixed(n)      access pattern / MLP (H3)
kernel        = b_w / BW_onejob(n) − b_w / BW_pat(n)        compute in the kernel (H8)
per_op        = t_layers(extra 0) − P_QUANT − b_w / BW_onejob(n)     per-op cost and shape effects (H1), from gemvskel
serial        = profile quantize + rmsnorm + rope + kv_store + embedding + sampling (H7)
attn_excess   = profile attention − KV bytes / BW_read(n)   (H5; the ideal KV time is already in b / BW_read)
residual      = gap − dispersion − pattern − kernel − per_op − serial − attn_excess
```

Cross-checks:
- per_op vs c(n) × 193: `syncbench`, and the `--split k` slope.
- The engine profile's per-op times regressed on op bytes (t_op = c + bytes/BW).
- On two sockets, the penalty model above.

The profiles run at 14, 28 and 56 threads (HBM). 42 is interpolated, and the interpolation is stated as such.

**Measurement caveats, controlled where possible:**
- **Tiles.** "First N cores" also changes how many die tiles are used. A 14-core spread control (`readbw`, `gemvskel
  onejob`, `syncbench`) tests this.
- **Byte counting.** `readbw` and `onejob` also run under the same controller counters as the decode, so numerator and
  denominator count bytes the same way, and the 32 B-per-CAS HBM factor is checked.
- **Clock.** Tools are warmed for ≥ 15 s so their clock matches the decode's steady state. turbostat runs for the whole
  job.

## 6. Profiling plan (separate from the timed cells; no engine changes)

**Why the engine CLI.** The benchmark driver refuses `LLAMA_PROFILE` on purpose, because it would time inside the
measured windows. Profiled runs therefore use the engine's own CLI from the same pinned build:

```
runq … --benchmark --prompt-file P --generation-length N --no-text --json R
```

They use the same `LLAMA_*` placement variables and `numactl --physcpubind` list the harness would use. Each run
starts with an untimed warm-up generation of ≥ 15 s so the clock state matches the prewarmed timed cells.

| Id | Model | Placement | Threads | Shape | Passes |
|---|---|---|---|---|---|
| P1 | 8B | hbm-1s | 14 | 128×512 | A, B |
| P2 | 8B | hbm-1s | 28 | 128×512 | A |
| P3 | 8B | hbm-1s | 56 | 128×512 | A, B |
| P4 | 8B | ddr-1s | 14 | 128×512 | A |
| P5 | 8B | ddr-1s | 56 | 128×512 | A |
| P6 | 8B | hbm-2s | 112 | 128×512 | A, B |
| P7 | 70B | hybrid-2s | 112 | 128×128 | A+B combined (one load) |
| P8 | 8B | hbm-1s | 14 | 8192×128 | A |
| P9 | 8B | hbm-1s | 56 | 8192×128 | A |

- **Pass A (timers and counters).**
  - `LLAMA_PROFILE=1` gives per-op wall time per stage: qkv, attention, wo, w1_w3, w2, classifier, rmsnorm, quantize,
    rope, kv_store, embedding. On two sockets it adds the exchange split `x_straggler/peer/add`.
  - `numastat -p` and `numa_maps` once in mid-decode.
  - A plain `perf stat` (user mode, own process) attached during decode only. Events: cycles, ref-cycles, instructions,
    L2 and LLC misses, `OCR.READS_TO_CORE.DRAM`, `L1D_PEND_MISS.{PENDING,PENDING_CYCLES,FB_FULL}`,
    `OFFCORE_REQUESTS_OUTSTANDING.{DATA_RD,CYCLES_WITH_DATA_RD}`.
- **Pass B (where time goes per thread).**
  - A plain `perf record -e cycles:u -F 499`, attached during decode only and reported with `--sort tid,sym`. It shows
    each thread's share of samples in the spin/yield waits, the GEMV kernels, attention and serial code.
  - Kernel samples are not available (`perf_event_paranoid` 2; sudo allows only `perf stat`).
  - Fallback if `perf record` is refused: `perf stat --per-thread -e cycles:u,instructions:u`.
- **Isolating decode.**
  - Attach (`-p PID`) a fixed delay after the engine's load-complete log line, for a fixed window that ends before
    generation stops. The window start and end are logged next to the engine's `phase_epoch_ns`.
  - For P8/P9 the delay also covers the 8192-token prefill.
- **Microbenchmarks.** They run in the same job, before and after the timed cells. All are built outside both
  repositories from an archive of the pinned engine commit, compiling the engine's own `workers.c` and GEMV code.
  - `readbw` in deadline, fixed and GEMV-pattern modes, with per-thread rates.
  - `syncbench`: empty job, barrier, stream fit, and the cross-socket exchange.
  - `gemvskel`: `onejob`, `onejob --hot`, `layers` with 0/1/2/4 extra jobs and `--split 1,2,4`; 70B at 40 layers.

## 7. Results

(Not yet run.)
