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

Added 2026-12-04 after the run; §1–§6 are unchanged. Exploratory: R = 5, one flat node, one Slurm job. Tables, scripts
and per-cell notes are outside the repository in `../bench-analysis/out-2026-12-03-q8-threads/` (regenerated by
`../bench-analysis/refresh-q8-threads.sh`). A separate reviewer recomputed the headline numbers from the raw files
(see the LOG row of this date).

### 7.1 What ran

- One job, 1 h 09 min: microbenchmarks (pass 1), the 15 timed cells plus the baseline at start, middle and end, the
  profiles P1–P9, and a pass-2 `readbw` check of the ceilings. Nothing was skipped.
- **All 17 timed runs are `valid`.** Each has R = 5 (3 `mem` and 2 `compute` requests), and the new `thread_count`
  check passes everywhere: the started threads per rank equal the requested threads.
- **Drift is small.** The baseline (8B `hbm-1s` 128×512) decodes at 49.17 / 49.22 / 49.26 tok/s at the start, middle
  and end. The largest difference is 0.2 %, so the minimum effect is the 1 % floor. No cell shows a monotone trend
  over its requests.
- **Data problems:**
  - P8 and P9 (8192×128) have no decode. The engine CLI stopped at its default 4096 forward passes during the
    prefill. Serial and attention terms at 8192 are therefore missing.
  - In pass 2, `readbw` fixed mode is bimodal at 42 threads. Deadline mode agrees between the passes within 1.5 %,
    so frac_n uses pass-1 deadline mode.
  - The decode exchange split of the two-socket profile (`x_straggler` and the rest) reads 0 in this engine version;
    only the prefill exchange is timed.

### 7.2 Key numbers (8B 128×512 unless stated)

| placement | n per socket | tok/s median [min–max] | ms/token | GB/token | GB/s | frac_s | frac_n | gap ms |
|---|---|---|---|---|---|---|---|---|
| `hbm-1s-c14` | 14 | 19.80 [19.80–19.81] | 50.51 | 8.46 | 168 | 0.303 | 0.753 | 12.45 |
| `hbm-1s-c28` | 28 | 33.95 [33.82–34.01] | 29.46 | 8.47 | 287 | 0.520 | 0.741 | 7.64 |
| `hbm-1s-c42` | 42 | 43.67 [43.65–43.68] | 22.90 | 8.48 | 370 | 0.670 | 0.762 | 5.46 |
| `hbm-1s` | 56 | 49.17 [49.08–49.18] | 20.34 | 8.45 | 415 | 0.751 | 0.752 | 5.03 |
| `ddr-1s-c14` | 14 | 19.57 [19.57–19.59] | 51.09 | 8.47 | 166 | 0.634 | 0.787 | 10.87 |
| `ddr-1s-c28` | 28 | 27.89 [27.86–27.91] | 35.86 | 8.47 | 236 | 0.903 | 0.888 | 4.02 |
| `ddr-1s` | 56 | 27.57 [27.52–27.60] | 36.27 | 8.49 | 234 | 0.895 | 0.901 | 3.59 |
| `hbm-2s-c28` | 28 | 66.41 [66.33–66.43] | 15.06 | 8.36 | 555 | 0.502 | 0.714 | 4.30 |
| `hbm-2s-c42` | 42 | 80.61 [80.57–80.71] | 12.40 | 8.32 | 671 | 0.606 | 0.686 | 3.89 |
| `hbm-2s-c55` | 55 | 87.57 [86.88–87.68] | 11.42 | 8.29 | 726 | 0.656 | [0.654, 0.743] | — |
| `hbm-2s` | 56 | 83.99 [83.89–84.19] | 11.91 | 8.31 | 698 | 0.631 | 0.629 | 4.42 |
| `hbm-1s-c14` 8192×128 | 14 | 14.71 [14.70–14.72] | 67.98 | 10.50 | 154 | 0.279 | 0.694 | 20.79 |
| `hbm-1s` 8192×128 | 56 | 36.80 [36.74–36.92] | 27.17 | 10.37 | 382 | 0.690 | 0.691 | 8.39 |
| 70B `hybrid-2s-c28` 128×128 | 28 | 7.74 [7.73–7.74] | 129.22 | 77.98 | 603 | 0.546 | 0.776 | 28.91 |
| 70B `hybrid-2s` 128×128 | 56 | 10.21 [10.04–10.23] | 97.92 | 78.24 | 799 | 0.722 | 0.720 | 27.40 |

- frac_s is against the full-socket ceilings of §2 (552.99 HBM, 261.38 DDR GB/s per socket).
- frac_n and the gap are against the in-job `readbw` deadline ceiling at the same placement and thread count:
  - HBM one socket: 222 / 388 / 486 / 552 GB/s at 14 / 28 / 42 / 56 threads.
  - DDR one socket: 211 / 266 / 260 GB/s at 14 / 28 / 56.
  - HBM two sockets: 777 / 977 / 1110 GB/s at 28 / 42 / 56 per socket.
- `hbm-2s-c55` has no ceiling at 55 threads. Its frac_n is bounded by the ceilings at 56 and 42.

**The sweep signature.** As threads drop from 56 to 14, frac_n on HBM is **flat**: 0.752 → 0.753, with 0.741 and
0.762 between. On DDR it **falls**, from 0.901 to 0.787. By §4 that rules out a fixed cost per token as the main
cause on HBM. The loss scales with bytes at every n. The DDR fall at 14 threads is a per-core limit that DDR's lower
ceiling hides from 28 threads up.

### 7.3 Gap account (ms/token, §5)

| cell | gap | dispersion | pattern | kernel | per_op | serial | attn_excess | residual |
|---|---|---|---|---|---|---|---|---|
| `hbm-1s-c14` | 12.45 | 0.26 | 4.86 | 5.07 | −0.21 | 0.77 | 1.04 | 0.67 |
| `hbm-1s-c28` | 7.64 | −0.59 | 1.98 | 4.13 | 0.20 | 0.88 | 0.88 | 0.15 |
| `hbm-1s-c42` | 5.46 | −0.67 | 0.94 | 3.27 | 0.26 | 0.96 (interp.) | 0.88 (interp.) | −0.18 |
| `hbm-1s` | 5.03 | −0.33 | −0.03 | 3.01 | 0.67 | 1.03 | 0.86 | −0.18 |
| `ddr-1s-c14` | 10.87 | 0.14 | 5.37 | 3.21 | −0.62 | 0.80 | 1.05 | 0.93 |
| `ddr-1s` | 3.59 | 0.11 | 0.94 | −0.13 | 0.15 | 0.95 | 0.66 | 0.91 |
| `hbm-2s` | 4.42 | −0.42 | — | — | — | 0.69 | 0.71 | — |

The account closes on HBM: the residual is within ±0.7 ms at every n, and within ±0.2 ms from 42 threads up. At the
full socket (`hbm-1s`, 56 threads) the 5.0 ms gap is:

1. **Kernel, 3.0 ms (60 %).** The GEMV kernel streams its weights at 0.83 of the rate a read of the same addresses
   reaches without the arithmetic (`gemvskel onejob` 470 GB/s vs `readbw` GEMV pattern 564).
   - It is not compute. The same kernel on L2-resident data runs at 35 GB/s per core at 56 threads and 44 at 14:
     3.7× the decode rate at 14 threads, with IPC 3.7 against 1.1.
   - It is the number of misses in flight. At 14 threads, at the same clock and the same latency (146 vs 142 ns), the
     kernel keeps 0.93 of the pattern's outstanding line reads and gets 0.90 of its rate (Little's law). The fill
     buffers are not full (FB_FULL 0.49 vs 0.72 of cycles). The core issues the next loads late because the
     dot-product work sits between them.
   - At 56 threads, part of the term is clock. The kernel ran at 1.62 GHz core and 1.4 GHz uncore against 2.08 and
     1.7 for the plain read, with a higher latency (213 vs 189 ns). The rate ratio 0.83 ≈ 0.94 (fewer misses in
     flight) × 0.89 (latency).
2. **Serial, 1.0 ms (21 %).** quantize, rmsnorm, rope, kv_store and embedding on the leader thread. It is a constant
   ≈ 1.9–2.0 Mcycles per token at every n and on both tiers (0.77 ms at 2.48 GHz to 1.03 ms at 1.85 GHz). Quantize is
   0.70 ms of it.
3. **Attention excess, 0.86 ms (17 %).** Profile attention (1.05 ms) minus the KV bytes at the ceiling rate. At 14
   threads it is 1.04 ms.
4. **per_op, 0.67 ms (13 %).** The cost of running the GEMV as five team jobs per layer instead of one, from
   `gemvskel layers`.
5. **pattern −0.03 and dispersion −0.33 ms.** At 56 threads the GEMV address pattern costs nothing. At 14 threads it
   costs 4.9 ms: `readbw` GEMV pattern 194 GB/s vs linear 221. The fixed-work read is *faster* than deadline mode on
   HBM from 28 threads up (see 7.6).

### 7.4 Hypotheses

| # | Verdict | Data |
|---|---|---|
| H1 fixed per-op cost | **refuted** as the main cause | Sharp test at 56 threads: 161 empty jobs + 32 barriers from `syncbench` = 0.39 ms (0.97 ms if all 193 cost a full barrier), 0.78 ms (`--split` slope), 0.60 ms (extra-job slope), stream-fit CI upper bound 1.14 ms; all < 1 ms against a 5.03 ms gap. frac_n is flat, not rising (H1 predicted 0.887 at 14, observed 0.753). |
| H2 dynamic imbalance | **refuted** for the read kernel | Fixed-work ceiling ≥ deadline from 28 threads (dispersion ≤ 0), per-thread `readbw` rate cv 1.0–1.5 %. The two-socket penalty grows with n, not with t_1s(n) (7.5). The engine's own straggler split is not recorded. |
| H3 miss-level parallelism | **mechanism supported, n-signature not seen** | The kernel term is a miss-in-flight deficit (7.3, item 1). The predicted fall of frac_n at low n appears on DDR only. |
| H4 NUMA | **signature supported, cost not attached** | Two-socket decode moves 26–30 MB/token over UPI (both directions), 12.5–14.4× the 2 MiB (both directions) the exchanges need (one socket: 0.7–1.5 MB). `numastat` shows the weights on the local HBM nodes. |
| H5 attention / KV | **refuted as stated** | Not negligible at 128×512 (0.86–1.04 ms excess). At 8192 the extra 1.9–2.0 GB/token of KV moves at 0.51–0.52 of the n-thread ceiling at both 14 and 56 threads. So it is bandwidth-shaped, not per-core-bound, but at half the rate, costing 17.5 / 6.8 ms against an ideal 9.1 / 3.5 ms. |
| H6 frequency | measured | HBM core 2.48 / 2.26 / 1.86 / 1.84 GHz and uncore 2.50 / 2.12 / 1.86 / 1.57 GHz at 14 / 28 / 42 / 56 threads; DDR 2.48 / 2.49 / 2.26 core. |
| H7 serial | **supported** | 1.91–2.00 Mcycles/token at 14 / 28 / 56 threads on HBM, 1.97 on DDR 14. |
| H8 kernel compute | **refuted** | Hot rate 3.66× the decode per-core rate at 14 threads (threshold 2×). Decode B/cycle varies 4.0–4.8, not constant. |

### 7.5 Two sockets

| n per socket | t_2s ms | t_1s ms | penalty = t_2s − t_1s/2 | penalty / t_1s | 64 × `syncbench` exchange | UPI MB/token |
|---|---|---|---|---|---|---|
| 28 | 15.06 | 29.46 | 0.33 [0.27, 0.37] | 0.011 | 0.21 | 26.2 |
| 42 | 12.40 | 22.90 | 0.95 [0.94, 0.96] | 0.042 | 0.18 | 27.8 |
| 56 | 11.91 | 20.34 | 1.74 [1.69, 1.75] | 0.085 | 0.24 | 30.3 |

- **The penalty grows with threads per socket.** That is neither the constant of H1/H7 nor the ∝ t_1s(n) of H2.
- 64 exchanges at the `syncbench` cost explain only 0.2 ms of it.
- The serial work does not halve on two sockets: 0.69 ms at 56 against 1.03 on one socket.
- In the two-socket profile, the time inside Wo and W2 that is not the local matmul is 0.71 ms/token on socket 0 and
  0.98 on socket 1.
- Spin and yield take 22 % of the perf samples on two sockets, against 13 % on one socket at 56 threads.
- **Preemption (`hbm-2s-c55` vs `hbm-2s`).** 55 cores per socket decode 4.3 % faster than 56 (87.57 vs 83.99 tok/s,
  non-overlapping ranges) at the same clocks.
  - ITL p50 is equal (11.31 vs 11.29 ms), but p99 is 12.8 vs 26.1 ms. At 56 per socket some tokens take twice as long.
  - That is the signature of a spinning engine thread descheduled by the harness's helpers.
  - The engine CLI at 56 + 56 threads without those helpers (P6) decodes at 86.6 tok/s, close to c55.
  - So `hbm-2s` understates the engine by about 4 % under the harness, and about 0.5 ms of the 1.74 ms penalty at 56 is
    preemption.
- **70B vs 8B solve.** The solved streaming rate agrees with `gemvskel` 70B (623 vs 627 GB/s at 28, 843 vs 893 at 56).
  The solved c(n) is 6.4 / 8.0 µs per sync point, 2.7–3.5× `syncbench`. The 8B excess over 70B is therefore not a
  sync cost of the kind `syncbench` measures; it is the kernel, serial and attention terms above, which weigh more on
  the shorter 8B token.

### 7.6 Points that changed the method's reading

- **Negative dispersion on HBM.** From 28 threads up, the median of short fixed-work reads is 1–6 % above the 1 s
  deadline mean on HBM; DDR agrees within 0.3 %. HBM bandwidth varies within a second, and the deadline mean averages
  over the slow periods.
  - The deadline ceiling on HBM is therefore a sustained average, not an upper bound for a millisecond job.
  - frac_n on HBM is 2–6 % optimistic: 0.736 against the fixed-mode ceiling at 56 threads instead of 0.752.
  - The gap is 0.3–0.7 ms/token larger than shown.
- **Tiles.** The 14-core spread control matches the first-14-cores placement for `readbw` (223 vs 222 GB/s) and
  `gemvskel onejob` (48.2 vs 48.1 ms). Which tiles are used does not matter at 14 threads.
- **Byte counting.** `readbw` deadline mode under the controller counters agrees with the tool's own count at 32 B per
  HBM CAS (0.97–0.99).

### 7.7 Caveats

- R = 5 on one node in one job. The minimum effect is 1 %. Medians are reported with min–max.
- The kernel, pattern and per_op terms come from microbenchmarks that run the engine's GEMV code outside the engine.
  At 56 threads the `onejob` tool ran at a lower clock than the decode (1.62 vs 1.85 GHz), so part of its kernel term
  may be the tool's clock state.
- Two-socket pattern, kernel and per_op terms are not computable: the GEMV tools ran on one socket only.
- No serial or attention term at 8192×128 (P8/P9), at `hbm-2s-c28`/`-c42`, or at `ddr-1s-c28`.
- Perf counter groups multiplex (49–77 % running). The MLP ratios mix time slices.
- The 70B cells are 128×128, so 8–15 % of their bytes come from intervals shared with prefill (§2).

### 7.8 What it means for the engine

The decode loss on HBM is mostly inside the GEMV kernel and next to it, not between ops:

- **Kernel (≈ 3 ms of 5 on one socket at 56 threads).** It keeps too few line reads in flight. Software prefetch
  distance, more independent rows per block, or fewer instructions between loads are the levers, measured by `onejob`
  against the GEMV-pattern read.
- **Serial (≈ 1 ms).** The leader thread does quantize, rmsnorm and the rest alone.
- **Attention (≈ 0.9 ms at 512 positions).** It grows with context, where the FP32 KV moves at half the read ceiling.
- **Two sockets.** The cross-socket traffic and the penalty that grows with threads point to the exchange and its
  flag polling. Leaving one core per socket to the harness is worth 4 % now.

Engine changes are a separate decision (Checkpoint 2), and none were made here.

## 8. Phase 3: two engine fixes, both dropped (2026-12-04)

Two of the §7.8 levers were tried on the pin `b227bf5`, one commit each, on a TinyLlama.c branch
(`perf/q8-decode`, deleted after the measurement). They were measured next to the unchanged pin in one job on one flat node, each cell's three engines
back to back in a rotating order, R = 5, baseline drift +0.3 %. The engine configs and the campaign that ran them were on
the benchmark branch `explore/q8-fixes`, deleted with it; neither was merged.

- **Fix 1 (`2efd11b`).** The W8A8 GEMV also prefetches each weight row 2048 bytes ahead into L2, plus the row's scales
  (§7.8, kernel term).
- **Fix 2 (`6af97e7`, on top of fix 1).** The W2 input and the attention output are quantized inside the jobs that
  produce them instead of on the leader (§7.8, serial term).

Greedy token ids were identical for the pin and both fixes in every request of every cell, 70B `hybrid-2s` included.

| cell (decode tok/s unless stated) | pin | fix 1 | fix 1 + 2 | fix 2 over fix 1 |
|---|---|---|---|---|
| 8B `hbm-1s-c14` 128×512 | 19.67 [19.66–19.69] | **+15.2 %** | +15.8 % | +0.5 % ~ |
| 8B `hbm-1s` 128×512 | 49.08 [48.78–49.20] | −0.1 % ~ | −2.1 % | **−2.0 %** |
| 8B `ddr-1s` 128×512 | 27.79 [27.77–27.80] | **−1.5 %** | −2.1 % | −0.7 % ~ |
| 8B `hbm-2s` 128×512 | 84.26 [84.07–84.57] | +0.3 % ~ | −3.1 % | **−3.4 %** |
| 8B `hbm-2s-c55` 128×512 | 87.59 [87.38–87.86] | +0.8 % ~ | −3.4 % | **−4.1 %** |
| 8B `hbm-1s` 8192×128 | 36.91 [36.81–37.13] | **+2.0 %** | −1.2 % ~ | **−3.1 %** |
| 70B `hybrid-2s` 128×128 | 10.18 [8.98–10.19] | −1.3 % ~ | −2.4 % ~ | −1.2 % |
| 8B `hbm-1s` 2048×1, TTFT s | 1.773 [1.761–1.784] | +0.6 % ~ | +0.6 % ~ | 0.0 % ~ |

Δ is the change in the median. "~" means the ranges overlap or |Δ| < 1 %.

Both fail the keep rule (the gain beats the spread and nothing regresses by more than the spread). Fix 1 regresses
`ddr-1s`. Fix 2 is slower than fix 1 wherever the cores are many, by ≈ 0.4–0.5 ms per token instead of the expected
≈ 0.5 ms saving; why was not profiled. Nothing was merged; both branches were deleted.

### 8.1 Full-socket decode runs at the package power limit

The reason fix 1 gains at 14 threads and not at 56 is power. RAPL package power of the socket that runs the decode
(decode window, median of R = 5; the other socket idles at 0.8 GHz):

| cell | threads | pin W | fix 1 W | pin GHz | fix 1 GHz | pin GB/s | fix 1 GB/s |
|---|---|---|---|---|---|---|---|
| `hbm-1s-c14` | 14 | 335.5 | 349.7 | 2.47 | 2.48 | 167 | 192 |
| `hbm-1s` | 56 | 348.9 | 349.0 | 1.85 | 1.75 | 414 | 417 |
| `hbm-1s` 8192×128 | 56 | 348.9 | 349.3 | 1.76 | 1.64 | — | — |
| `ddr-1s` | 56 | 349.2 | 349.2 | 2.24 | 2.15 | 236 | 233 |
| `hbm-2s` (per socket) | 56 + 56 | 349.0 | 349.1 | 2.04 / 2.12 | 1.97 / 2.02 | 351 | 352 |

- **Every full-socket decode run sits at 349 W**, the Xeon Max 9480's 350 W TDP, for the pin and for both fixes, on HBM
  and DDR, on one socket and on two. The clock is what gives.
- **At 14 threads the pin has headroom** (335 W at 2.47 GHz). Fix 1 spends it: the same clock, 14 W more, 15 % more
  bytes. At 56 threads there is no headroom. The extra reads in flight cost the same power, the clock falls 3–7 %, and
  the bytes per second stay where they were.
- On HBM the stacks are inside the package, so HBM traffic itself draws from the same 350 W budget as the cores
  (`docs/hardware.md` §7). DDR lost clock too, so the core and uncore activity of the prefetches is enough on its own.

So the clock share of the 56-thread kernel term (§7.3 item 1: the kernel tool at 1.62 GHz and the decode at 1.85, against 2.08 for the plain read) is the
package power limit. More misses in flight per core cannot raise full-socket decode bandwidth unless they cost less
power per byte; on this node the remaining levers there are fewer instructions per byte, or work that moves fewer bytes.
