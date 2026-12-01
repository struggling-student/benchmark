# `amx_prefill_only`: AMX in prefill only, inside an interval that decode shares (review F6)

All stamps are 100 s + the times below (ms). One socket (0), one measured request (index 0,
`compute` group), `P = 100` prompt tokens, `N = 5` output tokens (4 decode tokens). Written by
`make_fixtures.py` (`amx_prefill_only`).

## Markers

| marker | ms |
| --- | --- |
| `load_start`, `load_end` | 0, 500 |
| `prewarm_start`, `prewarm_end` | 500, 900 |
| `request_start`, `prefill_start`, `first_token`, `decode_end` | 1050, 1100, 1160, 1950 |

Windows: load `[0, 500]`, idle `[900, 1050]`, prefill `[1100, 1160]` (60 ms), decode `[1160, 1950]`
(790 ms).

## Series

`perf/compute.csv`, request 0, 200 ms intervals `[1000, 1200)` … `[1800, 2000)`, per interval:
`cycles` 2e8, `ref_cycles` 2e8, `instructions` 4e8, `llc_misses` 1000, `energy_pkg` 40 J,
`energy_ram` 4 J, `amx_busy` **300 000 in `[1000, 1200)`** and 0 elsewhere: every AMX cycle of the
run was spent in prefill (the story: `[1120, 1150)`; perf cannot see where inside the interval).

`power.csv`: 200 ms intervals `[0, 200)` … `[1800, 2000)`, package 40 J, DRAM 4 J each.

## Hand computation

`[1000, 1200)` overlaps idle (50 ms), the gap `request_start → prefill_start` (50 ms, in no
window), prefill (60 ms) and decode (40 ms). Prorating by time:

| field | prefill `[1100, 1160]` | decode `[1160, 1950]` |
| --- | --- | --- |
| `amx_busy_cycles` | 300 000 · 60/200 = **90 000** | 300 000 · 40/200 = **60 000** (a time share of prefill's work) |
| `cycles` | 2e8 · 0.3 = 6e7 | 2e8 · (0.2 + 3 + 0.75) = 7.9e8 |
| `energy_pkg_j` | 40 · 0.3 = 12 | 40 · 3.95 = 158 |
| `energy_dram_j` | 1.2 | 15.8 |
| `j_per_*_token` | (12 + 1.2) / 100 = 0.132 | (158 + 15.8) / 4 = 43.45 |

- `shared_fraction` prefill: **1.0** for every field (its only interval also overlaps idle and
  decode). Prefill is 60 ms, shorter than the 200 ms intervals: `window_below_resolution` on every
  prefill field.
- `shared_fraction` decode: `amx_busy_cycles` 60 000 / 60 000 = **1.0**; `cycles` 4e7 / 7.9e8 =
  0.0506329 (`[1800, 2000)` overlaps no other window: no request follows); `energy_pkg_j` 8 / 158,
  the same fraction. Decode is not below resolution (790 ms > 200 ms).
- `amx_busy_cycles` given to the checks: `{prefill: 90 000, decode: 60 000,
  decode_outside_prefill: 0}`. `decode_outside_prefill` drops `[1000, 1200)`, the interval that
  overlaps prefill; the four decode intervals left count 0.

## Check (`amx_expected` prefill true, decode false)

- `amx_prefill`: pass (90 000 > 0).
- `amx_unexpected` before review F6 used decode = 60 000 and **warned** although decode did no AMX
  work. Now it counts only decode intervals that do not overlap prefill: 0 → **pass**, value
  `{decode: 0.0}`, and the detail says so and gives the 60 000 of the shared interval.
