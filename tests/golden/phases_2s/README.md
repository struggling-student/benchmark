# `phases_2s`: per-phase hardware and power on two sockets

All stamps are 100 s + the times below (seconds). Shape: `P = 1000` prompt tokens, `N = 5` output
tokens (4 decode tokens). Placement used by the test: tier `hbm`, 1 socket. Calibration used by the
test (synthetic, labelled `test`): `ddr_cas_bytes` 64, `hbm_cas_bytes` 32, `upi_flit_bytes` 64/9,
`ref_ghz` 2.0, `roofline_gbps` `{hbm: 1.28e-4, ddr: 1e-4}` GB/s per socket.

## Markers (`markers.jsonl`)

| request | group | request_start | prefill `[prefill_start, first_token]` | decode `[first_token, decode_end]` |
| --- | --- | --- | --- | --- |
| load | – | – | load `[0, 10]` | |
| 0 (warm-up) | – | 12 | [13, 14] | [14, 16] |
| 1 | mem | 20 | [21, 22] | [22, 26] |
| 2 | compute | 30 | [31, 32] | [32, 36] |
| 3 | none | 40 | [41, 42] | [42, 46] |

## perf series (1 s intervals, `running_pct` 100)

`perf/mem.csv`: the load session (empty `request_index`, intervals [0, 1] … [11, 12]) and request 1
(intervals [19.5, 20.5] … [26.5, 27.5]). Counts per interval, socket 0 / socket 1: `ddr_cas_rd`
1000 / 500, `ddr_cas_wr` 100 / 50, `hbm_cas_rd` 2000 / 1000, `hbm_cas_wr` 200 / 100, `upi_rx_flits`
90 / 45, `upi_tx_flits` 180 / 90, perf RAPL `energy_pkg` 999, `energy_ram` 99 (a cross-check only:
must not appear in `phases`). Exception, request 1, socket 0, `ddr_cas_rd` per interval starting at
19.5 … 26.5: 1000, 1000, **3000**, **4000, 4000, 4000**, **2000**, 2000.

`perf/compute.csv`: request 2 (intervals [29.5, 30.5] … [36.5, 37.5]). Per interval, socket 0 /
socket 1: `cycles` 1.8e9 / 0.9e9, `ref_cycles` 2.0e9 / 2.0e9, `instructions` 3.6e9 / 0.9e9,
`amx_busy` 0.9e9 / 0, `llc_misses` 1e6 / 2e6.

### Request 1, prefill [21, 22] (edge prorating)

Socket 0 `ddr_cas_rd`: half of [20.5, 21.5] (1000/2 = 500) + half of [21.5, 22.5] (3000/2 = 1500)
= 2000 → × 64 = 128 000 B. Constant-rate events give rate × 1 s.

| field | socket 0 | socket 1 | total |
| --- | --- | --- | --- |
| ddr_read_bytes | 2000·64 = 128 000 | 500·64 = 32 000 | 160 000 |
| hbm_read_bytes | 2000·32 = 64 000 | 1000·32 = 32 000 | 96 000 |
| ddr_write_bytes / hbm_write_bytes | 6 400 / 6 400 | 3 200 / 3 200 | 9 600 / 9 600 |
| upi_rx_bytes / upi_tx_bytes | 90·64/9 = 640 / 1 280 | 320 / 640 | 960 / 1 920 |
| bytes_read_per_token (/1000) | 192 | 64 | 256 |
| upi_bytes_per_token | 1.92 | 0.96 | 2.88 |
| hbm_read_gbps | 6.4e-5 | 3.2e-5 | 9.6e-5 |
| roofline_fraction (hbm) | 6.4e-5 / 1.28e-4 = 0.5 | 0.25 | 9.6e-5 / (1.28e-4 · 1 socket) = 0.75 |

### Request 1, decode [22, 26] (4 tokens)

Socket 0 `ddr_cas_rd`: half of [21.5, 22.5] (1500) + 3 × 4000 + half of [25.5, 26.5] (1000) = 14 500
→ 928 000 B. Socket 1: 4 × 500 = 2000 → 128 000 B. HBM: 4·2000·32 = 256 000 and 4·1000·32 =
128 000. UPI: socket 0 4·90·64/9 = 2 560 rx, 5 120 tx; socket 1 1 280 / 2 560.

| field | socket 0 | socket 1 | total |
| --- | --- | --- | --- |
| ddr_read_bytes | 928 000 | 128 000 | 1 056 000 |
| hbm_read_bytes | 256 000 | 128 000 | 384 000 |
| bytes_read_per_token (/4) | 296 000 | 64 000 | 360 000 |
| upi_bytes_per_token | (2560 + 5120)/4 = 1 920 | 960 | 2 880 |
| roofline_fraction | 64 000 B/s → 0.5 | 0.25 | 96 000 B/s → 0.75 |

`nominal_bytes_per_token` (test model: layers 2, hidden 64, heads 4, kv_heads 2, head_dim 16,
intermediate 128, vocab 100, untied; `weight_format` and `lm_head_format` f32, `kv_dtype` f32):
per layer q 64·64 + k 64·32 + v 64·32 + o 64·64 + 3·64·128 = 36 864 elements; 2 layers = 73 728 × 4 B
= 294 912; LM head 100·64·4 = 25 600; weights 320 512 B. KV per position 2·2·2·16·4 = 512 B; mean
decode position 1000 + 5/2 = 1002.5 → 513 280 B. Nominal = 833 792 B.
`bytes_ratio` = 360 000 / 833 792 = 0.43176.

### Request 2 (compute), prefill [31, 32] and decode [32, 36]

Prefill (1 s): socket 0 cycles 1.8e9, ref 2e9, instructions 3.6e9 → ipc 2.0, ghz 1.8/2.0·2.0 = 1.8,
amx share 0.9e9/1.8e9 = 0.5, llc 1e6. Socket 1: ipc 1.0, ghz 0.9, amx share 0, llc 2e6. Total:
cycles 2.7e9, ref 4e9, instructions 4.5e9 → ipc 1.6667, ghz 2.7/4·2.0 = 1.35, amx share 1/3,
llc 3e6. Decode (4 s): counts × 4 (total cycles 1.08e10), ratios unchanged.

## Power (`power.csv`, intervals [k − 0.5, k + 0.5], k = 0 … 47)

Joules per interval: socket 0 package 200 (but **300** in [21.5, 22.5]), dram 20; socket 1 package
100, dram 10. Idle baseline (`idle/power.csv`, 10 × 1 s): socket 0 package 50 W, dram 5 W; socket 1
package 40 W, dram 4 W.

| window | s0 pkg | s0 dram | s1 pkg | s1 dram | total J | J per token | net J (− idle W × s) | net per token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| load [0, 10] | 2000 | 200 | 1000 | 100 | 3300 | – | – | – |
| r1 prefill [21, 22] | 100 + 150 = 250 | 20 | 100 | 10 | 380 | 0.38 | 200 + 15 + 60 + 6 = 281 | 0.281 |
| r1 decode [22, 26] | 150 + 600 + 100 = 850 | 80 | 400 | 40 | 1370 | 342.5 | 650 + 60 + 240 + 24 = 974 | 243.5 |
| r2, r3 prefill | 200 | 20 | 100 | 10 | 330 | 0.33 | 150 + 15 + 60 + 6 = 231 | 0.231 |
| r2, r3 decode | 800 | 80 | 400 | 40 | 1320 | 330 | 600 + 60 + 240 + 24 = 924 | 231 |

Per socket, r1 prefill: socket 0 (250 + 20)/1000 = 0.27, net (200 + 15)/1000 = 0.215; socket 1 0.11,
net 0.066. `power_pkg_w` socket 0 r1 prefill = 250 W.

Stats over requests 1–3 (power is measured in every request):
`j_per_prompt_token` total [.38, .33, .33]: median .33, mean .346667, stdev √((.033333² + 2·.016667²)/2)
= .0288675, cv .0832717. `j_per_output_token` total [342.5, 330, 330]: median 330, mean 334.1667,
stdev 7.216878, cv .0215969. `j_per_output_token_net` [243.5, 231, 231]: median 231, mean 235.1667.

Memory fields are Stats over request 1 only (n = 1), compute fields over request 2 only (n = 1),
`duration_s` over all three (prefill 1 s, decode 4 s). `load` holds single values: `duration_s` 10,
socket 0 `ddr_read_bytes` 10·1000·64 = 640 000, total `hbm_read_bytes` 10·3000·32 = 960 000, total
`roofline_fraction` 9.6e-5 / 1.28e-4 = 0.75, total energy 3000 J package, `power_pkg_w` 300; its
compute fields are `null` (`not_measured`: the load session runs the mem group). `load_s` = 10.

## Variants asserted by the tests

- Calibration without `ref_ghz` and `roofline_gbps`: `ghz_effective` and `roofline_fraction` are
  `null` with `calibration_missing`; every other value above is unchanged.
- `perf = {"available": false, "reason": "perf_event_paranoid=2 and no sudo"}` and no `perf/`: every
  hardware field is a Stat with `n = 0` and a `perf_unavailable` warning names it; durations and
  power are unchanged.
- No idle directory: `j_per_*_net` are `n = 0` with `idle_baseline_unavailable`; raw energy unchanged.
