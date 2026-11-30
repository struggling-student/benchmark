# `requests_r5`: per-request metrics and aggregation

Prompt `P = 10` tokens, `N = 5` output tokens. Parameters used by the test: `itl_first_k = 2`,
`depth_bucket_tokens = 4` (small, so the buckets are easy to follow). Times in ms.

| index | kind | group | submit | first | stamps | note |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | warmup | – | 0 | 300 | 300 400 500 600 700 | must never enter a Stat |
| 1 | measured | mem | 1000 | 1100 | 1100 1110 1130 1160 1200 | gaps 10 20 30 40 |
| 2 | measured | compute | 2000 | 2100 | 2100 2125 2150 2175 2200 | gaps 25 25 25 25 |
| 3 | measured | none | 3000 | 3100 | 3100 3140 3170 3190 3200 | gaps 40 30 20 10 |
| 4 | measured | mem | 4000 | 4100 | 4100 4150 4200 | 3 stamps for 5 tokens (merged items) |
| 5 | measured | compute | 5000 | 5200 | 5200 5210 null 5260 5300 | token 2 has a null stamp |

## Request 1

- `ttft_s` = 1100 − 1000 = 100 ms = 0.1; `prefill_tps` = 10 / 0.1 = 100; `e2e_s` = 0.2.
- `decode_tps` = (5 − 1) / (1200 − 1100 ms) = 4 / 0.1 = 40; `tpot_s` = 1 / 40 = 0.025.
- gaps 10, 20, 30, 40 ms, sorted the same. n = 4, `h = 3p`:
  p50: h = 1.5 → 20 + 0.5·10 = 25 ms; p90: h = 2.7 → 30 + 0.7·10 = 37 ms; p99: h = 2.97 → 39.7 ms;
  max 40 ms; mean 25 ms; stdev = √((15² + 5² + 5² + 15²)/3) = √(500/3) = 12.90994 ms;
  cv = 12.90994 / 25 = 0.5163978.
- first-k (k = 2): gaps 1, 2 → (10 + 20)/2 = 15 ms; steady: gaps 3, 4 → (30 + 40)/2 = 35 ms.
- depth (B = 4): token i at position 10 + i, decode tokens i = 1…4 at 11…14.
  Bucket [8, 12): token 1 (position 11; positions 8, 9 are prompt, 10 is token 0) → 1 token,
  10 ms → 100 tok/s. Bucket [12, 16): tokens 2, 3, 4 → 3 tokens, 20 + 30 + 40 = 90 ms → 33.333 tok/s.

## Request 3

Gaps 40, 30, 20, 10: same sorted set as request 1, so the same percentiles, max, mean, stdev, cv.
first-k = (40 + 30)/2 = 35 ms; steady = (20 + 10)/2 = 15 ms. Buckets: [8, 12) 1 token / 40 ms = 25;
[12, 16) 3 tokens / 60 ms = 50.

## Request 4 (merged stream items)

`ttft_s` 0.1, `prefill_tps` 100, `e2e_s` 0.2, `decode_tps` 4 / (4200 − 4100 ms) = 40 (these use
`t_first_token`, `t_done` and the token count only). 3 stamps cannot be attributed to 5 tokens, so
every gap metric and `decode_tps_by_depth` is `null` with `merged_stream_items`. No stamp is invented.

## Request 5 (null stamp)

`ttft_s` 0.2, `prefill_tps` 10 / 0.2 = 50, `e2e_s` 0.3, `decode_tps` 4 / 0.1 = 40.
Gaps: g1 = 10, g2 and g3 touch the null stamp (left out), g4 = 40. Over [10, 40] (n = 2, h = p):
p50 = 25 ms, p90 = 10 + 0.9·30 = 37 ms, p99 = 39.7 ms, max 40, mean 25, stdev = √(15² + 15²) =
21.21320 ms, cv = 0.8485281. first-k (gaps 1, 2): only g1 measured → 10 ms; steady (gaps 3, 4): only
g4 → 40 ms. Warning `stamp_missing` ("2 of 4 inter-token gaps"). Buckets: [8, 12) token 1 → 100;
[12, 16) holds g2, g3 (null) → `tps` null, `tokens` 3.

## Aggregation over requests 1–5 (warm-up 0 excluded)

| metric | values | n | median | mean | min | max | stdev | cv |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ttft_s | .1 .1 .1 .1 .2 | 5 | .1 | .12 | .1 | .2 | √(4·.02² + .08²)/2 = √.002 = .04472136 | .3726780 |
| prefill_tps | 100 100 100 100 50 | 5 | 100 | 90 | 50 | 100 | √((4·10² + 40²)/4) = √500 = 22.36068 | .2484520 |
| decode_tps | 40 ×5 | 5 | 40 | 40 | 40 | 40 | 0 | 0 |
| e2e_s | .2 .2 .2 .2 .3 | 5 | .2 | .22 | .2 | .3 | .04472136 | .2032789 |
| itl_max_s | .04 .025 .04 .04 (r4 null) | 4 | .04 | .03625 | .025 | .04 | √((3·.00375² + .01125²)/3) = .0075 | .2068966 |
| itl_first_k_mean_s | .015 .025 .035 .010 | 4 | .02 | .02125 | .01 | .035 | √((.00625² + .00375² + .01375² + .01125²)/3) = .01108678 | .5217308 |

The warm-up would have raised `ttft_s` max to 0.3: it is not there.

Per group: `mem` (1, 4): ttft .1 .1 → median .1, stdev 0, cv 0; `itl_max_s` only request 1 → n = 1,
stdev and cv null. `compute` (2, 5): ttft .1 .2 → median .15, mean .15, stdev √(2·.05²) = .07071068,
cv .4714045. `none` (3): n = 1.

CV flag: with `cv_threshold` 0.05, cv(ttft_s) = .3727 > .05 → `cv_above_threshold` naming
`metrics.ttft_s.cv`; cv(decode_tps) = 0 → not flagged. With `cv_threshold` 0.5 nothing is flagged.
