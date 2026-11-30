# `special`: one output token; depth buckets across the prompt boundary

Default parameters (`itl_first_k = 8`, `depth_bucket_tokens = 256`). Times in ms.

## Request 0: `output_tokens = 1`

`P = 10`, submit 0, first token 50, one stamp (50), `t_done` 50.
`ttft_s` = 0.05, `prefill_tps` = 10 / 0.05 = 200, `e2e_s` = 0.05. `decode_tps`, `tpot_s`, every
`itl_*`, `decode_tps_by_depth`: `null` with `not_applicable` (no decode step).

## Request 1: buckets crossing the prompt boundary

`P = 254`, `N = 6`, submit 0, stamps 1000 1010 1020 1040 1060 1080.

- `ttft_s` = 1.0, `prefill_tps` = 254, `e2e_s` = 1.08, `decode_tps` = 5 / 0.08 = 62.5, `tpot_s` = 0.016.
- gaps 10, 10, 20, 20, 20 ms (sorted the same; n = 5, h = 4p): p50 h = 2 → 20 ms; p90 h = 3.6 → 20;
  p99 → 20; max 20; mean 16; stdev = √((6² + 6² + 4² + 4² + 4²)/4) = √30 = 5.477226 ms;
  cv = 0.3423266.
- first-k: 5 gaps < k = 8 → `itl_first_k_mean_s` and `itl_steady_mean_s` `null`, `not_applicable`.
- depth: token i at position 254 + i. Token 0 at 254 (prefill), token 1 at 255, tokens 2–5 at
  256–259. Bucket [0, 256): token 1 only (the bucket also holds the prompt positions 0–253) → 1 token
  / 10 ms = 100 tok/s. Bucket [256, 512): tokens 2–5 → 4 tokens / (10 + 20 + 20 + 20) ms = 57.142857.
