# Metrics

The normative definitions of everything the benchmark computes: per-request metrics, aggregation, phase windows,
counters, energy, calibration, validity checks and agreement. Field names, types and file layouts are in
[results-format.md](results-format.md); this document does not repeat the schema. It says what the numbers mean and how
they are made.

Sources: [BRIEF §4](refactor/BRIEF.md); results-format §4.1, §4.3, §7.5, §8 and §9; ADR-003, ADR-012, ADR-016, ADR-032,
ADR-033, ADR-037, ADR-038. Code: `src/bench/metrics.py`, `src/bench/checks.py`, `src/bench/monitor/`. Where this
document and the code disagree, the code is right and this document is fixed.

Nothing here is cluster-validated. The rows that matter are V-MET-*, V-PERF-*, V-RAPL-1, V-AMX-1 and V-CHK-* in
[refactor/VALIDATION.md](refactor/VALIDATION.md).

## 1. Conventions

- **Units.** Stamps are integer nanoseconds of `CLOCK_MONOTONIC` (`*_ns`). Durations and latencies are seconds (`*_s`).
  Rates are tokens per second (`*_tps`). Bytes are bytes. Bandwidth is GB/s with 1 GB = 10⁹ bytes (`*_gbps`). Energy is
  joules, power is watts, frequency is GHz.
- **One clock.** All trace stamps come from one monotonic clock per run. A `CLOCK_REALTIME` anchor pair
  (`realtime_ns`, `monotonic_ns`) is taken back-to-back at process start and at the end, so traces can be aligned with
  counter series and checked for drift (ADR-003, results-format §7.4).
- **Null rule.** A value that cannot be measured or derived is `null`, never `0` and never an estimate. The run's
  `warnings` name the field and the reason (results-format §4.1). Local runs without privileged perf have mostly null
  hardware fields.
- **Which requests count.** Warm-ups are never in an aggregate. Measured requests are always all included.

## 2. The trace

Every driver writes the same trace (ADR-003):

| Stamp | Taken |
| --- | --- |
| `t_submit` | immediately before the first prefill call (native drivers) or before `add_request` (vLLM) |
| `t_token[0]` = `t_first_token` | after the argmax of the first token (native) or when the first streamed item arrives (vLLM) |
| `t_token[i]` | after the argmax of token `i` |
| `t_done` | `t_token[output_tokens − 1]` |

Phase markers (`load_start`, `load_end`, `prewarm_start`, `prewarm_end`, `request_start[k]`, `prefill_start`,
`first_token`, `decode_end`) are written as they happen to `markers.jsonl` on the same clock. They slice the counter
series (section 5). The engine's own self-reported numbers are kept under `engine/` and never replace the trace.

The prompt is token IDs with exactly one BOS counted in the prompt length. Decoding is greedy and EOS is ignored. The
number of generated tokens must equal `output_tokens` exactly, or the run is invalid (check `output_length`).

## 3. Per-request metrics

Let `P` be the prompt tokens and `N = len(token_ids)` the generated tokens. Gaps are `g_i = t_token[i] − t_token[i−1]`
for `i = 1 … N−1`.

| Metric | Unit | Definition |
| --- | --- | --- |
| `ttft_s` | s | `t_first_token − t_submit` |
| `prefill_tps` | tokens/s | `P / ttft_s`. It includes the first sample, and is documented as such. |
| `decode_tps` | tokens/s | `(N − 1) / (t_done − t_first_token)`. `null` with `not_applicable` when `N = 1`. |
| `tpot_s` | s | `1 / decode_tps` |
| `e2e_s` | s | `t_done − t_submit` |
| `itl_p50_s`, `itl_p90_s`, `itl_p99_s` | s | percentiles of the gaps, linear interpolation between closest ranks (Hyndman and Fan type 7, numpy's default) |
| `itl_max_s`, `itl_mean_s` | s | maximum and mean of the gaps |
| `itl_stdev_s`, `itl_cv` | s, 1 | sample standard deviation (n − 1) of the gaps, and `itl_stdev_s / itl_mean_s` |
| `itl_first_k_mean_s`, `itl_steady_mean_s` | s | mean of the first `k` gaps, and of the rest. `k = itl_first_k = 8`. |
| `decode_tps_by_depth` | list | decode rate per bucket of context positions (below) |

Choices the brief leaves open (ADR-037):

- `itl_first_k = 8` is a recorded choice. No source gives a value. It is written in `summary.json` `parameters` of every
  run and is to be revisited with real inter-token curves (V-MET-2). The first-k mean needs at least `k` gaps, and the
  steady mean needs more than `k`; otherwise the value is `null` with `not_applicable`.
- `decode_tps_by_depth`: the token `t_token[i]` sits at context position `P + i`. Buckets are aligned to absolute
  positions, `[b·B, (b+1)·B)` with `B = depth_bucket_tokens = 256` (brief §4.4, "for example every 256 positions"), and
  `position_end` is exclusive. `tokens` counts decode tokens only (`i ≥ 1`, since token 0 comes from prefill). `tps` is
  `tokens` divided by the sum of their gaps.
- A gap with a `null` stamp is left out of the `itl_*` family, with a `stamp_missing` warning. A depth bucket that
  holds such a gap has `tps: null`.
- If the trace has fewer stamps than tokens (merged stream items, ADR-004), no gap can be attributed to a token. Every
  gap metric and `decode_tps_by_depth` is `null` with `merged_stream_items`, and the run is invalid. `ttft_s`,
  `decode_tps` and `e2e_s` keep their definitions.
- Nothing is ever interpolated.

## 4. Aggregation over repeats

Each scalar metric becomes a Stat over the measured requests: `n`, `median`, `min`, `max`, `mean`, `stdev` (sample,
n − 1) and `cv = stdev / mean` (results-format §4.3). `summary.json` `metrics` pools all perf groups.
`metrics_by_perf_group` repeats the aggregation per group, so the cost of running perf shows up as a difference between
the groups.

The default protocol is W = 1 warm-up and R = 6 measured requests, cycling through the groups `mem`, `compute`, `none`
(ADR-016). That gives two samples per group, and two with no perf at all for clean timing.

**CV flag.** A cell is flagged when the CV of `ttft_s` or of `decode_tps` is **strictly greater** than the protocol's
`cv_threshold`, 0.05 in all three campaigns (brief §4.4). A `null` CV is never above. The flag is a warning
(`cv_above_threshold`) and the `cv_flag` column of `index.csv`. It never makes a run invalid.

## 5. Phase windows and slicing

Counter series and power series are sliced into windows by the markers (`bench.monitor.markers`, ADR-032):

| Window | Interval |
| --- | --- |
| `load` | `[load_start, load_end]`, one per process |
| `prefill` | `[prefill_start, first_token]`, per request |
| `decode` | `[first_token, decode_end]`, per request |
| `idle` (per request) | from the previous `decode_end` (or `prewarm_end`) to `request_start`. This is the wait on the control pipe, not the campaign idle baseline. |

Rules:

- An interval that straddles a window edge is prorated by overlap, at both edges.
- Nothing is extrapolated and nothing is estimated. A window that perf covered only partly gives `null` for that
  event, with `perf_partial_cover` (or `event_not_counted` when perf printed `<not counted>` for part of it); the
  warning names the field and the cover fraction, and `cover` is kept in `perf/windows.json`. A partial sum is never
  reported (review F13). Energy windows follow the same rule (section 7).
- A request's window is sliced only from that request's own rows (`request_index = k`). The load window is sliced from
  the rows that have no `request_index` (the load session). A late row of the previous session cannot leak in.
- Memory fields (DDR, HBM, UPI) come from requests in the `mem` group, and compute fields (cycles, instructions, AMX,
  LLC) from the `compute` group. `duration_s`, power and `nominal_bytes_per_token` come from every measured request.
  The per-phase fields are Stats over those requests (`load` has single values).

**The attribution limit (review F6).** Prorating assumes a constant rate inside one sampling interval (200 ms by
default for perf, `perf_interval_ms`). An interval that straddles two windows is split between them by time, not by
where the work happened. Decode starts at `first_token`, inside the interval that holds the end of prefill, so a
part of prefill's counts and joules is reported as decode and the other way round; the same holds at the idle/prefill
and decode/idle edges. A prefill shorter than one interval lies entirely inside intervals it shares. The
benchmark does not correct this (there is no measured way to) and applies no threshold. It reports the size of the
effect instead:

- `phases.<phase>.shared_fraction.<field>`: for every counted field (`cycles`, `ref_cycles`, `instructions`,
  `amx_busy_cycles`, `llc_misses`, the DDR/HBM/UPI byte fields) and for `energy_pkg_j`, `energy_dram_j`, the part of
  the value (total over sockets) that comes from intervals that also overlap another phase window. 0 means every
  count comes from intervals inside no other window; a value of 0 has fraction 0. A Stat over the requests (`load`: one
  value); `null` exactly where the value is `null`. Per socket it is in `perf/windows.json`.
- `window_shared_interval` names every field whose shared fraction is above 0, and `window_below_resolution` every
  field of a window that is shorter than the longest sampling interval overlapping it.
- The decode AMX check counts only decode intervals that do not overlap prefill (section 8).

Derived fields (`ipc`, `*_gbps`, per-token values) inherit the limit of the counts they come from.

## 6. Hardware counters (perf)

### 6.1 Groups and events

Two perf groups, each opened so that it does not multiplex (ADR-032):

| Group | Events (normalized name: perf string) |
| --- | --- |
| `mem` | `ddr_cas_rd`, `ddr_cas_wr`: `uncore_imc` event 0x05, umask 0xcf (read) and 0xf0 (write). `hbm_cas_rd`, `hbm_cas_wr`: `uncore_type_14`, same encodings. `upi_rx_flits`, `upi_tx_flits`: `unc_upi_rxl_flits.all_data`, `unc_upi_txl_flits.all_data`. `energy_pkg`, `energy_ram`: RAPL events. |
| `compute` | `cycles`, `ref_cycles`, `instructions`, `amx_busy` (`EXE.AMX_BUSY`), `llc_misses` (perf's `cache-misses`, Intel's architectural LLC-misses event 0x2E/0x41), `energy_pkg`, `energy_ram` |

The group strings, except the CAS writes and `cache-misses`, are the strings of the earlier cross-engine comparison
(`TinyLlama.c@6647545:scripts/lib/xengine-common.sh:39-40`). The CAS writes and `cache-misses` are additions of this
repository. `AMX_OPS_RETIRED.*` is never requested (ADR-032): it read 0 on this CPU in earlier work (brief §2.3).

At the start of each run the harness resolves the events against `perf list --details` and `/sys/bus/event_source/devices`,
opens each group once, and isolates refused events one by one. It tries plain `perf` first, then `sudo -n`. A missing
event is left out of the command and its fields are `null` with `event_unavailable` and the reason. The raw encoding of
`EXE.AMX_BUSY` is recorded and compared with event 0xB7, umask 0x02 (an earlier calibration on these nodes); a mismatch
warns.

### 6.2 How perf is run

- One `perf stat -a --per-socket -I <interval_ms>` process per measured request, started at the control-pipe handshake
  (`ready k` then `go k`) and stopped after the request. The interval is `perf_interval_ms`, 200 ms by default. perf's
  first row has arrived before `go k`, so counting is on before the request starts.
- A separate perf session covers the load window (`mem` group).
- One row per socket per event. `S<n>` is the physical package id, the same socket id as `bench.topology`. A topology
  socket without rows gets `null` and `socket_missing`. A total over sockets is `null` if any socket is.
- Clock alignment: each perf row is stamped on arrival with `CLOCK_MONOTONIC`. The start of counting is the minimum over
  rows of (arrival − stamp). `skew_ns` is that minus the process spawn time, recorded per session. The method is
  `row_arrival`.
- **No multiplexing.** The enabled/running ratio of every event is recorded as `running_pct` (100 = counted the whole
  interval). Groups are split across requests instead of sharing the PMU.
- **Not counted.** A row perf prints as `<not counted>` or `<not supported>` is a missing value: empty `value` in the
  series (never 0), its printed `running_pct` (0.00) kept but not used, `perf.min_running_pct` taken over counted rows
  only, and one `event_not_counted` warning per group and event naming the requests (review F12). A window that
  touches such a row is `null` for that event (section 5).

### 6.3 Byte factors

| Factor | Value | Source |
| --- | --- | --- |
| `ddr_cas_bytes` | 64 B per CAS count | brief §4.5, the earlier calibration. Re-verification is V-PERF-2. |
| `hbm_cas_bytes` | 32 B per CAS count | same. Re-verification is V-PERF-2 and R-10. |
| `upi_flit_bytes` | 64/9 B per flit | **an unverified assumption** (V-PERF-3). Raw flit counts are kept as `upi_rx_flits`, `upi_tx_flits`. |

They are named constants in `bench.monitor.markers` and are overridden by the run's `calibration` block. Bytes are
rounded to whole bytes after prorating.

### 6.4 Per-phase derived fields

Names are in results-format §8.3. The definitions:

- `ipc = instructions / cycles`. `amx_busy_share = amx_busy_cycles / cycles`.
- `ddr_read_bytes`, `hbm_read_bytes` and the write bytes are CAS counts times the byte factors. The `*_gbps` fields are
  bytes over `duration_s` over 10⁹.
- `bytes_read_per_token`: decode, `(ddr_read_bytes + hbm_read_bytes) / (N − 1)`. Prefill, per prompt token. `load` has
  no per-token fields.
- `upi_bytes_per_token = (upi_rx_bytes + upi_tx_bytes) / tokens`.
- `nominal_bytes_per_token`: decode only (prefill is `null` with `not_applicable`, and a per-socket value is `null`
  because the nominal is a whole-model quantity). It is the weight bytes streamed per token plus the KV bytes at the mean
  decode position:
  - Weights: the seven layer matrices (q, k, v, o, gate, up, down) in `weight_format`, plus `vocab × hidden` in
    `lm_head_format` (`embedding_format` when embeddings are tied). Bytes per element: f32 4, f16 and bf16 2, and
    `q8_0` is `(group_size + scale bytes) / group_size`, which is 34/32 for llama.cpp and 36/32 for TinyLlama.c's F32
    scales (ADR-010). Any other format, for example `int8-w8a8-per-channel` whose scale dtype is not verified, gives
    `null` with `nominal_unknown`. Norm vectors are not counted: their storage dtype is not recorded per artifact. For 8B
    Q8_0 that omission is 1 064 960 B of 7 974 764 544 B (0.013%).
  - KV: `2 · layers · kv_heads · head_dim · bytes(kv_dtype) × (P + N/2)`, the mean context length over the decode steps.
- `bytes_ratio = bytes_read_per_token / nominal_bytes_per_token`. For orientation only: the earlier work saw 0.968 to
  0.987 for TinyLlama.c and about 1.09 for llama.cpp on 8B Q8, one socket (V-MET-3). These are prior art, not results of
  this repository.
- `roofline_fraction`: the achieved read GB/s of the placement's tier over `calibration.roofline_gbps` of that tier.
  Per socket it uses the socket's read GB/s and the per-socket roofline. The total uses the total read GB/s over
  (roofline × the placement's sockets). With no roofline the value is `null` with `calibration_missing`. On a
  `hybrid` placement (HBM and DDR read at once) it is `null` with `roofline_hybrid`: no single tier's ceiling applies, and
  the per-tier read bytes and GB/s are still reported.
- `ghz_effective = cycles / ref_cycles × ref_ghz`. With no `ref_ghz` the value is `null` with `calibration_missing`.

## 7. Energy

Energy comes from the Linux powercap tree (`bench.monitor.rapl`, ADR-033). Since Linux 5.10 `energy_uj` is readable by
root only, so a run can have no powercap energy while perf, run under `sudo -n`, still counts the RAPL events
`power/energy-pkg/` and `power/energy-ram/` (both perf groups carry them). perf's RAPL rows are then the fallback
(review F7):

- **One source per phase.** A phase (`load`, `prefill`, `decode`) uses powercap when powercap gives package and DRAM of
  every socket for every window of the phase. Otherwise it uses perf when perf's RAPL rows give them for every request
  that ran a perf group. Otherwise it uses the source that gives any value, powercap first. The choice is
  `phases.<phase>.energy_source` (`powercap`, `perf`, or `null` with `rapl_unavailable`); a perf choice also adds
  `energy_source_perf` with powercap's reason. No value, total or Stat mixes the two sources.
- **perf windows** use the same arithmetic as powercap (`PowerSeries`: full cover or `null`, intervals prorated at the
  edges), on each request's own perf rows (the load window: the load session's rows). Only rows with perf's unit
  `Joules` are used; any other unit is a `null` interval with `perf_energy_unit`. A request that ran no perf group
  (`none`) has no energy when its phase's source is perf (`not_measured`), so those Stats have fewer values.
- `summary.power` stays the powercap monitor's object (`source: powercap`); the source of the phase values is
  `phases.<phase>.energy_source`.

- **Domains.** `intel-rapl:<N>` named `package-<id>` is socket `<id>` (the topology's socket id). Its sub-zone named
  `dram` is that socket's DRAM. `psys`, `core`, `uncore` and the `intel-rapl-mmio:*` duplicates are ignored. A socket
  with no DRAM zone has empty `dram` rows and a `rapl_domain_missing` warning.
- **HBM is not visible.** RAPL's DRAM domain does not include HBM on the Xeon Max. HBM energy is not separable, is
  recorded as not visible in `summary.power.notes`, and is never estimated ([hardware.md](hardware.md) §7).
- **Series.** `power.csv.gz`: one row per interval, socket and domain, in joules. A decrease of the counter is one wrap,
  unwrapped with `max_energy_range_uj`. Without that file the interval is `null` with a warning. Two wraps within one
  interval cannot be detected and are documented, not guarded against.
- **Windows.** Partly covered intervals are prorated linearly (constant power inside an interval). A window that is not
  fully covered, or that touches a `null` interval, is `null` with a reason. A partial sum is never returned. Average
  watts are joules over window length.
- **Per token.** `j_per_prompt_token` is prefill energy (package plus DRAM) over `P`. `j_per_output_token` is decode
  energy over `N − 1`.
- **Idle baseline (brief §4.5).** At least 10 s on the same node with no engine running, once per node of a campaign
  (`bench campaign` takes it before the first cell, unless `--no-idle`). RAPL and perf, groups `mem` and `compute`, 10 s
  each. The mean idle watts per socket and domain are total joules over total time. The `*_net` fields are
  `energy − idle_w × duration_s`. They are `null` with a reason if the baseline is missing or has a `null` interval for
  that socket and domain, and a total needs every socket. A negative net value is reported as it is, never clamped.
  The baseline has the phase's source: `idle/power.csv.gz` for powercap, the RAPL rows of `idle/perf-<group>.csv.gz`
  for perf. A baseline without that source gives `null` `_net` values with `idle_baseline_unavailable`.
  The files are in results-format §6.3. The idle phase of the brief is this baseline.
- On a laptop with no powercap and no perf, every idle value is `null` and the warnings say why.

## 8. AMX attestation

AMX use is proved, not assumed (brief §2.3, ADR-012).

- **The counter.** `EXE.AMX_BUSY`, resolved from `perf list --details` and recorded with its raw encoding (expected
  event 0xB7, umask 0x02). `AMX_OPS_RETIRED.INT8` read 0 on this CPU in earlier work and is not used.
- **The expectation is per cell and phase** and is written to `run.yaml` `amx_expected` by the adapter:

  | Phase | Expected AMX |
  | --- | --- |
  | prefill, Q8 cells | yes, in all three engines |
  | decode, every cell | no (llama.cpp and vLLM use VNNI for one-row products, TinyLlama.c uses AVX-512) |
  | any phase, FP32 cells | no: AMX has no FP32 tiles, so FP32 cells run AVX-512 even in AMX builds |

  ADR-030 refines the per-adapter value. The code, not this table, decides: read `amx_expected` in `run.yaml`.
- **The checks.** `amx_prefill` fails when prefill AMX is expected and `amx_busy_cycles` in prefill is 0. It is skipped
  with a warning when perf or the event is unavailable. `amx_unexpected` never fails: it warns when AMX cycles are above
  0 in a phase where AMX is not expected. For decode it counts only the perf intervals that do not overlap the
  request's prefill window (`decode_outside_prefill`, section 5): the interval that holds `first_token` splits
  prefill's AMX by time and would otherwise make the check warn on a decode that did no AMX work. The check's detail
  says so and gives the value with the shared interval. A decode that lies entirely inside intervals shared with
  prefill cannot be judged: the check is skipped (or notes it) with `window_below_resolution`.
- Whether `EXE.AMX_BUSY` is above 0 in Q8 prefill and 0 elsewhere on the real engines is a cluster check (V-AMX-1, R-07).

## 9. Calibration

`run.yaml` `calibration` carries the factors used for derived values, each as `{value, source}`:

- `ddr_cas_bytes` 64 and `hbm_cas_bytes` 32, both with a source (section 6.3).
- `upi_flit_bytes` 64/9, labelled an unverified assumption.
- `roofline_gbps` and `ref_ghz` come from `configs/calibration/<cpu type>.yaml` (`bench.calibration`, ADR-043). The file is
  chosen by the CPU model, and each factor carries a `requires` condition that the node must meet. `ref_ghz` is 1.9, the TSC
  rate the kernel reports on the target node (`tsc: Detected 1900.000 MHz`). `roofline_gbps` is 552.99 GB/s (HBM) and
  261.38 GB/s (DDR) of read per socket: the controller-counted read rate of one socket at 56 threads, median of 5 launches
  of hw-bench campaign `flat-usweep-20261020T210357Z` ([hardware.md](hardware.md) §8). It is counted bytes on purpose, since
  the achieved rate in `roofline_fraction` is also counted (CAS × byte factor). The kernels are hw-bench's, not this
  repository's; the value is prior art with a pinned source, not a measurement on the pinned engines.
- `roofline_gbps` applies only in Flat mode (`requires: hbm_mode: flat`). In Cache mode there is no HBM tier, and its
  ceilings (517 GB/s read at 16 GiB, 175 GB/s Triad at 96 GiB in hw-bench) depend on the working set, so the roofline stays
  `null` there with `calibration_missing`. A node of another CPU type gets neither factor.
- `roofline_gbps` also requires Quadrant clustering (`requires: snc_per_socket: 1`, ADR-046): the ceilings were measured
  with one CPU node per socket, and no SNC4 ceiling is measured yet, so an SNC4 run has `roofline_fraction: null` with
  `calibration_missing` (its `ref_ghz` stays).
- **How to read `roofline_fraction`** (memory bandwidth utilization, MBU). It is a fraction of the *full-socket* ceiling, so a
  run on fewer cores is below 1 by construction (HBM reads 387 GB/s at 28 cores against 542 at 56, `flat-bandwidth2`).
  Decode of a dense model reads every weight once per token, so a value near 1 means the engine streams at the hardware
  limit. The prior-art engines reached about 0.5 to 0.65 in the 16-token smoke runs (not results).

## 10. Validity checks

Every run gets a `checks` object in `summary.json` (results-format §9, `bench.checks.evaluate_run`, ADR-038). Each check
is `pass`, `fail`, `warn` or `skipped`.

- A `fail` makes the run `status: invalid`, adds a Reason, and the run stays in the results. Nothing is ever deleted.
- A `warn` only adds a warning.
- A check that cannot be decided is `skipped`, and a warning names why. It never passes silently. A missing
  `requests.jsonl`, `markers.jsonl`, `clock.json` or `run.yaml` is a `trace_valid` failure, not a skip, because a run
  without its trace is no evidence. An unknown driver exit is a `driver_exit` failure.

| Check | Fails (or warns) when |
| --- | --- |
| `driver_exit` | the driver exited non-zero, was killed by a signal, or did not run |
| `trace_valid` | `bench.trace.validate_trace` reports any problem, or a trace file is missing |
| `output_length` | any request has `len(token_ids) ≠ output_tokens` |
| `merged_stream_items` | any request has fewer stamps than tokens |
| `prompt_length` | `prompt_tokens ≠ input_tokens` in any request |
| `manifest_hash` | a request's `manifest_sha256` differs from `workload.manifest.prompt_sha256` |
| `request_count` | the run does not have exactly W warm-up and R measured requests |
| `placement_match` | the measured share on the requested tier is below the placement threshold |
| `amx_prefill` | AMX is expected in prefill and `amx_busy_cycles` there is 0 |
| `amx_unexpected` | **warns** when AMX cycles are above 0 in a phase where AMX is not expected (decode: intervals that do not overlap prefill) |
| `no_multiplexing` | `perf.min_running_pct` (counted rows only) is below 100 |
| `prefix_cache_off` | vLLM reports a prefix-cache hit or an enabled prefix cache. Skipped for other engines. |
| `cv` | **warns** when the CV of `ttft_s` or `decode_tps` is above `cv_threshold` |
| `size_budget` | **warns** when the run directory is above 20 MiB (`SIZE_BUDGET_BYTES`, ADR-019) |

The store also writes its own `harness` check: it fails when the harness itself failed (for example the driver did not
finish within the timeout, or a finalize stage raised), so that such a run is `invalid` and never lost. It is not in results-format §9.

Three checks depend on numbers that have no source yet:

- **`placement_match` needs a threshold.** `placement_threshold` is a campaign protocol parameter: 0.70 in `pilot`, `core`
  and `full` (ADR-042, from the first cluster shares). With it the check fails when any moment (`after_load`,
  `after_run`) is below it, and the same value is the `min_share` of the vLLM variant check (V-CHK-2). The share is
  taken over the engine's **worker processes** (`placement.json` `scope: workers`; for vLLM the `VLLM::Worker`
  processes, not the frontend or EngineCore, which float and hold memory on whichever socket they run). Taken over the
  whole tree, patched vLLM 1B q8 measured 0.665 although its worker was 95% on HBM (ADR-042 amendment). Without it (a run
  with no campaign) the check is `skipped` with the warning `placement_threshold_unset`, and the measured shares are
  still stored as the check's `value`.
- **`no_multiplexing`** uses 100 exactly, as the spec says. Whether perf prints a rounded 99.x on a healthy run is not
  known (V-CHK-3, R-02).
- **Variant check (vLLM).** The memory evidence is compared with the engine variant label. A mismatch is the warning
  `variant_mismatch` (or `variant_undetermined`), not a failure. In the harmful case, a run labelled patched whose memory
  sits on DDR, `placement_match` fails once a threshold exists.

## 11. Cross-engine agreement

Agreement is the greedy-output sanity check of brief §4.6. It is a property of a pair of runs, so it is written at
campaign level to `agreement.csv` (results-format §6.2), not per run.

- A pair is two `valid` runs of different engine keys with the same model, checkpoint class, suite and shape. The
  comparison uses the first measured request of each. Every cross-engine pair is kept, including `vllm` against
  `vllm-hbm`, whose tokens should be identical.
- `first_divergence` is the 0-based index of the first generated token where the two differ. Empty means identical over
  `compared_tokens`.
- `status` is `agree`, `diverged`, or `short_fp32_agreement`. In FP32 cells a long agreement is expected (the earlier
  70B FP32 run agreed on all 128 tokens), so a divergence there is a warning to investigate. "Short" has no sourced
  length, so by default **every** FP32 divergence is `short_fp32_agreement`. In Q8 cells divergence is expected, because
  the numerics differ, and is only reported (V-CHK-4).
- Pairs are never rewritten or duplicated. The file is appended under a lock on the campaign directory, so two jobs that
  finish a pair together write it once (V-CAMP-4).

## 12. Not verified

- Every cluster-side number: byte factors, the `EXE.AMX_BUSY` encoding on the real node, perf's `running_pct` on a
  healthy group, the effect of the 30 s prewarm, `perf` and `sudo -n` availability on compute nodes.
- The choices `itl_first_k = 8`, the 256-token depth bucket, the placement threshold, the length that counts as a short
  FP32 agreement.
- UPI bytes per flit.
- How large the shared fractions are on real runs (prefill of a short prompt may be shorter than one 200 ms interval),
  whether powercap is readable and perf's RAPL events count on the compute nodes (review F7), and that perf prints
  `Joules` for them there.
- The calibration values are hw-bench measurements on the same node type, not re-measured with this repository. Re-measure them
  if the node firmware, the power limit or the uncore clock policy changes (the HBM ceiling sits under a power-limited uncore
  clock, hw-bench STREAMGAP E6).
