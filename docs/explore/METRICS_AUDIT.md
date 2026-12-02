# Metrics audit against single-stream benchmarks

Scope: single stream, batch 1, one request at a time, on a two-socket Xeon CPU Max node (HBM and DDR), engines llama.cpp,
vLLM CPU and TinyLlama.c. The rule: a metric that can be computed later from the files a run already stores belongs in
analysis, not in the harness. Only raw data that a run does not store must be added before the run.

Sources compared: MLPerf Inference LLM (TTFT, TPOT, single-stream latency percentile), the vLLM benchmark scripts (TTFT,
TPOT, ITL, E2E and percentiles), `llama-bench` (pp and tg tokens/s with a standard deviation), NVIDIA GenAI-Perf, LLMPerf,
Hugging Face optimum-benchmark and the LLM-Perf leaderboard (energy, peak memory), and the MBU/MFU/roofline literature. These
were **from memory, not re-checked** on the web in this audit. Ours: [metrics.md](../metrics.md) and
[results-format.md](../results-format.md); the names below are the ones there.

## Table

Files: `requests.jsonl` (trace), `summary.json`, `run.yaml`, `perf/*.csv.gz`, `power.csv.gz`, `placement.json`,
`process.csv.gz`, `engine/*`, `idle/`. Model dimensions are in `configs/models/*.yaml` (`architecture`).

| metric | who uses it | our field (or "none") | status | action |
| --- | --- | --- | --- | --- |
| TTFT | MLPerf, vLLM, GenAI-Perf, LLMPerf | `metrics.ttft_s` (Stat) | present | none |
| Prefill tokens/s | `llama-bench` pp, vLLM prompt throughput | `metrics.prefill_tps` (`P / ttft_s`, includes first sample) | present | none |
| Decode tokens/s | `llama-bench` tg, vLLM, GenAI-Perf | `metrics.decode_tps` (`(N-1)/(t_done - t_first)`) | present | none |
| TPOT | MLPerf, vLLM | `metrics.tpot_s` (`1/decode_tps`) | present | none |
| E2E latency | MLPerf, vLLM, GenAI-Perf | `metrics.e2e_s` | present | none |
| ITL mean, p50, p90, p99, max | vLLM, GenAI-Perf | `metrics.itl_mean_s`, `itl_p50_s`, `itl_p90_s`, `itl_p99_s`, `itl_max_s` | present | none |
| ITL stdev, CV (token-level jitter) | `llama-bench` (stdev), papers | `metrics.itl_stdev_s`, `itl_cv` | present | none |
| ITL early vs steady | warm-up and graph-capture studies | `metrics.itl_first_k_mean_s`, `itl_steady_mean_s` (k = 8) | present | none |
| Decode rate by context depth | long-context papers, `llama-bench` depth runs | `metrics.decode_tps_by_depth` (256-position buckets, per request; `requests.jsonl` `metrics`) | present | none |
| Model load time | cold-start studies | `load_s` (and `phases.load.duration_s`) | present | none |
| Peak RSS | optimum-benchmark (peak memory) | `peak_rss_bytes`, `process_tree` | present | none |
| Spread over repeats | `llama-bench` (stdev) | Stat fields `median`, `min`, `max`, `mean`, `stdev`, `cv` | present | none |
| Run-to-run stability flag | `llama-bench` practice | `checks.cv`, `cv_flag` | present | none |
| Percentiles across requests (p90, p99 of TTFT or TPOT) | MLPerf (latency percentile), vLLM, GenAI-Perf | none; Stat gives median, min, max | out of scope | With R = 3 to 6 a p90 or p99 is the maximum or a near copy of it. We report median, min and max over R and ITL percentiles within a request (many gaps). No protocol change. |
| Memory bandwidth utilization, measured bytes | MBU papers, roofline work | `phases.decode.total.roofline_fraction` (read GB/s of the tier over `calibration.roofline_gbps`) | present | none (null for a hybrid placement, see below) |
| MBU, nominal-bytes definition (model bytes per token times tok/s over peak) | MBU papers | none | derivable | `nominal_bytes_per_token * decode_tps / (roofline_gbps * 1e9 * sockets)` from `summary.json` `phases.decode` and `run.yaml` `calibration`; differs from `roofline_fraction` by `bytes_ratio` |
| Bytes per token | MBU papers | `phases.decode.*.bytes_read_per_token`, `nominal_bytes_per_token`, `bytes_ratio` | present | none |
| Prefill MFU, achieved TOPS | compute-bound prefill studies | none | derivable | Needs a peak value (next row): `achieved_tops = prefill_flops(P) / ttft_s / 1e12`, `MFU = achieved_tops / peak_tops` (formula below) |
| Peak compute (AMX-INT8, AMX-BF16, FP32 FMA TOPS) | MFU denominator | none: `configs/calibration/xeon-max-9480.yaml` has only `ref_ghz` and `roofline_gbps` | needs capture (calibration, not run data) | Measure once on the node and add as a factor in the calibration file. Not needed to start a run; no run file depends on it. |
| Energy per token (J per token) | optimum-benchmark, LLM-Perf | `phases.decode.total.j_per_output_token` and `_net`, `phases.prefill.total.j_per_prompt_token` and `_net` | present | none. Package + DRAM only; **HBM energy is not visible in RAPL** (hardware limit, [hardware.md](../hardware.md) §7), never estimated |
| Tokens per joule | efficiency tables | none | derivable | `1 / j_per_output_token` (decode), `1 / j_per_prompt_token` (prefill), same summary fields |
| Average power per phase | optimum-benchmark | `phases.<p>.total.power_pkg_w`, `power_dram_w` | present | none |
| Output tokens/s including TTFT | vLLM output throughput, GenAI-Perf | none | derivable | `output_tokens / e2e_s` per request from `requests.jsonl` (`t_done_ns - t_submit_ns`) |
| Hybrid: HBM share of decode bytes | this campaign | `phases.decode.total.hbm_read_bytes`, `ddr_read_bytes` (per-tier CAS bytes) | derivable | `hbm_read_bytes / (hbm_read_bytes + ddr_read_bytes)` from `summary.json`, or the CAS rows of `perf/mem.csv.gz` |
| Hybrid: combined bandwidth against a combined ceiling | this campaign | `hbm_read_gbps`, `ddr_read_gbps`; `roofline_fraction` assumes one tier and is null for `hybrid` | derivable | `(hbm_read_gbps + ddr_read_gbps) / ((roofline_gbps.hbm + roofline_gbps.ddr) * sockets)`, ceilings from `run.yaml` `calibration`; the hybrid work package adds the field |
| Peak memory per tier | optimum-benchmark | `placement.json` `measured.after_load` and `after_run` `bytes_by_tier`; `peak_rss_bytes` | derivable | Resident bytes per tier at two moments, not a continuous peak. Weights are fixed after load and KV grows by a known size, so `after_run` bounds the peak. No capture needed. |
| Warm-up and cold-start TTFT | cold-start studies | warm-up line of `requests.jsonl` (`kind: warmup`) has `metrics`; `load_s` | derivable | An untimed prewarm precedes the warm-up request, so first-touch TTFT is not measured. That is a protocol choice (steady state), not lost data. Report warm-up TTFT beside measured TTFT. |
| Goodput (requests meeting an SLO per second) | MLPerf-style SLO, GenAI-Perf, LLMPerf | none | out of scope | Needs a request stream. At batch 1 it would be a count of requests under a threshold, computable from `requests.jsonl` if ever wanted. |
| Request throughput, concurrency, queueing delay, request rate | vLLM serving benchmark, GenAI-Perf, LLMPerf | none | out of scope | One request at a time: no concurrency, queue or arrival process. |
| Prefill and decode time split | profiling papers | `phases.prefill.duration_s`, `phases.decode.duration_s` | present | none |
| IPC, effective GHz, AMX busy share, LLC misses, UPI bytes per token | CPU-inference papers | `ipc`, `ghz_effective`, `amx_busy_share`, `llc_misses`, `upi_bytes_per_token` in `phases.<p>` | present | none |

## Prefill MFU

For a prompt of `P` tokens, `L` layers, hidden `d`, `h` heads, `kv` KV heads, head dim `hd = d / h`, MLP width `m`:

- Layer linears: `2 * P * L * (d*h*hd + 2*d*kv*hd + h*hd*d + 3*d*m)` FLOPs.
- LM head: `2 * d * vocab` once, if the engine computes logits for the last prompt token only. If it computes all positions,
  add `2 * (P - 1) * d * vocab`. Check per engine before quoting a number.
- Causal attention (scores and values): `2 * L * d * P * (P + 1)`. This equals `4 * L * d * context` per token averaged over a
  context of `P/2`, so that per-token form is right only with the average context.
- `prefill_flops(P)` is the sum. Achieved rate is `prefill_flops(P) / ttft_s`, or over the prefill window `duration_s`.
- `MFU = achieved / peak`, with the peak of the numeric path in use (AMX-INT8 for Q8 prefill, AMX-BF16, or AVX-512 FP32
  FMA: `cores * GHz * FLOPs per cycle`). `ghz_effective` of `phases.prefill` gives the real clock.
- Stored: `P` (`prompt_tokens`), `ttft_s`, the dimensions. Missing: the peak value in the calibration file.

## Needs capture for this run

None beyond hybrid support, which another work package implements (the per-tier placement request and the combined ceiling).
Every metric above that is not `present` is computable from stored files. The peak-compute value for MFU is a one-off node
calibration, filed in `configs/calibration/` and applied later; no run file depends on it.

No raw data is lost by starting a run today: per-token stamps (`t_token_ns`) and token ids are stored for every request,
per-tier CAS counts in `perf/mem.csv.gz`, RAPL joules in `power.csv.gz`, RSS in `process.csv.gz`.

## Later (analysis)

- Prefill MFU and achieved TOPS, once a peak-compute factor exists in the calibration file.
- Nominal-byte MBU, tokens per joule, output tokens/s including TTFT, hybrid HBM share and combined-ceiling fraction.
- Warm-up TTFT beside measured TTFT; peak memory per tier from `placement.json`.
- Optional SLO attainment counts over R requests (not percentiles).
- Caveats for any table: shared-interval attribution between prefill and decode ([metrics.md](../metrics.md) §5), HBM energy
  invisible to RAPL, and `roofline_fraction` below 1 on fewer cores by construction.
