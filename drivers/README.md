# Driver contract (version 1.1)

A **driver** is the small program that loads one engine, runs the requests of one cell and writes the trace. There is
one driver per engine: `tinyllama_driver` (C, WP-3.1), `llamacpp_driver` (C++, WP-3.2), `vllm_driver.py` (Python,
WP-3.3), and the fake engine used in tests (WP-1.2). Every driver implements this contract exactly, whatever its
language. The harness (`bench`) builds the command line in one place (`bench.engines.base.Engine.driver_arguments`).

Normative sources: brief §4 (measurement protocol), ADR-003 (trace and timing boundaries), ADR-004 (vLLM), ADR-005
(llama.cpp), ADR-006 (TinyLlama.c), ADR-013 (prewarm), ADR-015 (manifests and caps), ADR-016 (perf groups and the
control pipe), ADR-034 and its amendment of 2026-11-30 (`bye` after `done n`). Output formats:
`docs/results-format.md`. Validator: `bench.trace.validate_trace`.

Status: implemented by the TinyLlama.c, llama.cpp and vLLM drivers and the fake driver; tested locally only, nothing
here is cluster-validated (`docs/refactor/VALIDATION.md`).

## 1. Command line

```
<driver> --run-id ID --model PATH --manifest PATH --manifest-sha256 HEX
         --input-tokens N --output-tokens N --context-cap N
         --warmup-requests W --measured-requests R --prewarm-seconds S
         --perf-cycle LIST --threads N --output-dir DIR
         [--prefill-batch N] [--control-pipe DIR] [engine options]
```

| Option | Value | Required | Meaning |
| --- | --- | --- | --- |
| `--run-id` | string | yes | Copied into every request line. Format: `docs/results-format.md` §2. |
| `--model` | path | yes | The engine's artifact: a GGUF file (llama.cpp), a TinyLlama.c v3 file, or a Hugging Face snapshot directory (vLLM). |
| `--manifest` | path | yes | Token-ID manifest (ADR-015): a JSON object whose `ids` field is the full prefix-nested id list. |
| `--manifest-sha256` | 64 hex chars | yes | Expected sha256 of the little-endian uint32 bytes of `ids[:input_tokens]`. The driver verifies it before loading the model and copies it into every request line. |
| `--input-tokens` | integer ≥ 1 | yes | Prompt length. The prompt is `ids[:input_tokens]`, BOS included. |
| `--output-tokens` | integer ≥ 1 | yes | Exactly this many tokens are generated per request. |
| `--context-cap` | integer | yes | Context size given to the engine (`n_ctx`, `max_model_len`, `--context-length`). Computed by the harness as `ceil128(input + output)` (ADR-015). |
| `--warmup-requests` | integer ≥ 0 | yes | W: untimed warm-up requests of the measured shape. They are still written to `requests.jsonl` with `kind: warmup`. |
| `--measured-requests` | integer ≥ 1 | yes | R: measured requests. |
| `--prewarm-seconds` | integer ≥ 0 (a driver may also accept a decimal) | yes | Untimed compute after load and before the first request (ADR-013; default 30). |
| `--perf-cycle` | comma list of `mem`, `compute`, `none` | yes | Label of measured request `j` (0-based among measured requests) is `cycle[j mod len(cycle)]`. Warm-ups get `null`. Without perf the harness passes `none`. |
| `--threads` | integer ≥ 1 | yes | Compute threads **per rank**. Computed by the harness from the resolved placement; never a literal. |
| `--output-dir` | path | yes | Run directory. The driver creates `engine/` inside it if missing and writes the files of §4. |
| `--prefill-batch` | integer ≥ 1 | no | Tokens per prefill forward pass (llama.cpp `n_batch`, TinyLlama.c `LLAMA_PREFILL_BATCH`, vLLM `max_num_batched_tokens`). Absent: the engine default. The value actually used is recorded in `engine/driver.json`. |
| `--control-pipe` | path | no | Directory with the two FIFOs of §3. Absent: no waiting between requests. |

Engine options (for example llama.cpp flash attention or KV type, vLLM mode) may follow the common options. Each
driver documents them in `docs/engines/<engine>.md` and echoes its full argv into `engine/driver.json`. §8 lists them
per driver.

Placement (CPU and memory binding) is applied **outside** the driver by the harness (`numactl`, `taskset`) or through
the engine's own documented mechanism (TinyLlama.c `LLAMA_*` variables, vLLM `VLLM_CPU_OMP_THREADS_BIND`). A driver
never changes its own CPU or memory policy otherwise.

## 2. Behaviour

Clock: every stamp is an integer number of nanoseconds of `CLOCK_MONOTONIC` (`clock_gettime`, or
`time.monotonic_ns()` in Python).

1. **Start.** Read a `CLOCK_REALTIME` and a `CLOCK_MONOTONIC` value back to back (the start anchor) and write
   `clock.json` with `end: null`.
2. **Inputs.** Read the manifest, take `ids[:input_tokens]`, verify the sha256 and that every id is below the
   model's vocabulary size. Refuse `input_tokens + output_tokens > context_cap`. An engine that knows its vocabulary
   only after loading (TinyLlama.c, ADR-027) checks the ids after `load_end` and before prewarm; the exit code is
   still 3 and no request has run.
3. **Load.** Marker `load_start`; load the model with the context cap; marker `load_end`.
4. **Prewarm** (ADR-013). Marker `prewarm_start`; repeated untimed forwards of the first `min(input_tokens, 1024)`
   prompt tokens from position 0, without logits, until at least `prewarm-seconds` of compute have passed (vLLM:
   repeated requests with that prefix and one output token); marker `prewarm_end`. With `--prewarm-seconds 0` both
   markers are still written.
5. **Requests** `k = 0 … W+R−1`, warm-ups first:
   1. With a control pipe: write `ready k`, block until `go k` (§3).
   2. Marker `request_start` (index `k`). Start from an empty KV cache (llama.cpp `llama_memory_clear`; vLLM:
      prefix caching off and a new request; TinyLlama.c: restart at position 0).
   3. `t_submit` immediately before the first prefill call (vLLM: before `add_request`). The `prefill_start` marker
      carries the **same** value (one clock read).
   4. Prefill all prompt tokens; greedy argmax over the last position's logits; then read `t_token[0]`. This is also
      `t_first_token` and the `first_token` marker. Argmax time is inside the trace (as in the prior art).
   5. Decode: for each further token `i`, one forward of the previous token, argmax, then read `t_token[i]`.
   6. `t_done = t_token[output_tokens − 1]`; the `decode_end` marker carries the same value.
   7. **No file I/O between `t_submit` and `t_done`.** Markers of the request are buffered in memory. After `t_done`:
      append the request line to `requests.jsonl`, append the buffered markers to `markers.jsonl`, flush both.
6. **End.** With a control pipe: write `done n` (n = W + R), then block until one line arrives (§3): `bye` or end of
   file lets the driver go on, any other line exits 5. The engine stays loaded during the wait (the harness reads the
   live process then, ADR-034). The wait lies after `t_done` of the last request and before the end anchor, outside
   every timed window. Without a control pipe there is no wait. Then take the end anchor, rewrite `clock.json`
   atomically (temporary file + rename), write `engine/driver.json`, exit.

Decoding rule: greedy, EOS and EOT ignored, exactly `output_tokens` tokens. Native drivers use one shared argmax: the
first index of the maximum logit (strict `>`), as in `TinyLlama.c@6647545:tools/xengine70/bench.h`. If any logit is
NaN or infinite no token is taken: the request is written as observed (the tokens before the bad logits) and the
driver exits with code 4 without running further requests. vLLM uses `temperature=0`; its tie-break is the
engine's and is recorded in `docs/engines/vllm.md`. A vLLM request that reports `num_cached_tokens > 0` (a prefix-cache
hit, so the KV cache was not empty) is written as observed with a `prefix_cache_hit` note and the driver then exits
with code 4.

Streaming engines (vLLM): one stamp per received stream item, taken when the item arrives. If an item carries more
than one token, all its tokens go to `token_ids` but only **one** stamp goes to `t_token_ns`. Never duplicate,
interpolate or invent a stamp: the length difference is how `merged_stream_items` is detected (ADR-004).

Exact counts: a request that ends with a different number of tokens than requested is still written as observed;
the driver finishes the remaining requests and exits with code 6. Nothing is ever corrected or dropped.

## 3. Control pipe (ADR-016)

`--control-pipe DIR` names a directory created by the harness that holds two FIFOs:

| FIFO | Direction | Lines |
| --- | --- | --- |
| `DIR/to-harness` | driver → harness | `ready <k>` before request `k`; `done <n>` after the last request |
| `DIR/to-driver` | harness → driver | `go <k>` after `ready <k>`; `bye` after `done <n>` (since 1.1) |

- Lines are ASCII, one per message, terminated by `\n`; `<k>` and `<n>` are decimal.
- Open order (avoids a deadlock): the driver opens `to-harness` for writing, then `to-driver` for reading; the
  harness opens `to-harness` for reading, then `to-driver` for writing. The driver opens both after `prewarm_end`
  and before `ready 0`.
- After writing `ready k` the driver blocks until it reads a line. `go k` starts request `k`. Any other line, or
  end of file (the harness closed its end), makes the driver exit with code 5 after writing what it has.
- The wait lies between `decode_end` of request `k−1` and `request_start` of request `k`, outside every timed
  window. The harness uses it to start and stop the perf group of request `k`.
- After writing `done n` the driver blocks until it reads a line (since 1.1). `bye` ends the wait. End of file (the
  harness closed its end: it failed or gave up) also ends the wait and is not an error: the driver adds a note to
  `engine/driver.json` `notes` (`control pipe: end of file instead of 'bye' after 'done n' …`) and exits as it would
  have. Any other line makes the driver exit with code 5; every request line is already written.
- The harness writes `bye` only after it has read what it needs from the live process at `done n` (the after-run
  placement snapshot, ADR-034), then closes `to-driver`. It also closes `to-driver` when it fails or its time budget
  runs out, so a driver can never wait longer than the harness serves it.

## 4. Outputs

All in `--output-dir`. Field-by-field definitions: `docs/results-format.md`.

| File | Written | Content |
| --- | --- | --- |
| `requests.jsonl` | one line appended after each request | the request trace (`docs/results-format.md` §7.2) |
| `markers.jsonl` | after load, after prewarm, after each request | phase markers in time order (§7.3) |
| `clock.json` | at start (`end: null`) and at exit | clock anchors (§7.4) |
| `engine/driver.json` | at exit | driver self-description (below) |
| `engine/*` | any time | raw engine self-reports: TinyLlama.c placement report at `engine/placement_report.json` (read by the placement monitor, ADR-034), llama.cpp system info and buffer lines, vLLM worker log lines. Never secrets. |

The harness redirects the driver's stdout and stderr to `engine/stdout.log` and `engine/stderr.log`.

`engine/driver.json`:

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `"1.0"` |
| `driver` | object | `name`, `version` (string), `source` (path in this repository), `contract` (the version of this contract the driver implements, `"1.2"`) |
| `engine` | object or null | what the engine reports about itself: version or commit, build info, ISA flags; `null` + a note if nothing |
| `argv` | list of strings | the full command line as received, `argv[0]` (the program) included |
| `resolved` | object | every setting with the value actually used, including defaults the engine chose: `threads`, `prefill_batch`, `context_cap`, `kv_dtype`, and engine-specific ones (`flash_attention`, `prefill_ubatch`, `load_mode`, `max_num_batched_tokens`, `tensor_parallel_size`, TinyLlama.c `q8_decode`: `rows`, `packed` or `null`, …) |
| `notes` | list of strings | anything the reader must know (for example "flash attention auto resolved to on") |

## 5. Exit codes

| Code | Meaning |
| --- | --- |
| 0 | every request completed with exactly `output_tokens` tokens |
| 1 | internal error |
| 2 | usage error (missing or malformed option, `input + output > context_cap`) |
| 3 | input error: model or manifest unreadable, manifest sha256 mismatch, prompt longer than the manifest, token id outside the vocabulary |
| 4 | engine error: load or forward failed, NaN or infinite logits (native drivers), a prefix-cache hit (vLLM) |
| 5 | control pipe error: a line other than `go k` (after `ready k`) or `bye` (after `done n`), or end of file while waiting for `go k` |
| 6 | at least one request produced a different number of tokens than requested (all lines written) |
| 7 | an output file could not be written |

A driver killed by a signal leaves whatever it wrote; the harness records the signal and marks the run invalid. In
every non-zero case the files already written are kept (brief §12 rule 6).

## 6. Conformance

- The output of every exit-0 run passes `bench.trace.validate_trace(..., warmup_requests=W, measured_requests=R,
  run_id=..., manifest_sha256=...)` with no problem.
- `tests/fixtures/trace/valid/` is a reference output (W = 1, R = 6, `smoke` 32x8).
- Each driver WP adds a test that runs its driver locally (or a recorded output, where the engine cannot run locally)
  through that validator.

## 7. Changing this contract

The contract is versioned together with the trace schema (`bench.trace.TRACE_SCHEMA_VERSION`). A change bumps the
version, adds a note to `docs/results-format.md` §11, and needs an ADR (PLAN.md: interfaces fixed in WP-1.1 change only
by a manager decision). A change that leaves every output file of §4 as it is (the control pipe, the command line)
bumps only the contract version and is recorded in the table below, not in `docs/results-format.md` §11: the trace
schema, and so the validator, stays where it is, and old runs stay valid.
The contract version is recorded in `engine/driver.json` `driver.contract` (native drivers:
`BENCH_CONTRACT_VERSION` in `drivers/common/bench.h`; `CONTRACT_VERSION` in `drivers/vllm_driver.py` and
`src/bench/engines/fake_driver.py`).

| Contract | Trace schema | Date | ADR | Change |
| --- | --- | --- | --- | --- |
| 1.0 | 1.0 | 2026-11-30 | ADR-003, ADR-016 | first version |
| 1.1 | 1.0 | 2026-11-30 | ADR-034 amendment | after `done n` the driver waits for `bye` or end of file (§2 step 6, §3); `driver.contract` in `engine/driver.json` for every driver. A 1.1 driver needs a 1.1 harness (`bench.store.ControlPipe`): a 1.0 harness never writes `bye` and keeps `to-driver` open until the driver exits, so the run ends only at the harness timeout (with no timeout, never) |
| 1.2 | 1.0 | 2026-12-01 | ADR-003 amendment | exit 4 also for NaN or infinite logits (native drivers) and for a prefix-cache hit (vLLM), after the request is written as observed (§2, §5). Outputs unchanged; harness unchanged |

## 8. Engine-specific options

Accepted after the common options of §1. A value outside the listed set, an option given twice, a missing value or an
unknown option exits 2. An option that is absent keeps the engine's default; the driver records the requested value
and its source (`option` or the engine default) and the value actually used in `engine/driver.json` `resolved`.

### `llamacpp_driver` (ADR-030 item 1, WP-3.2)

| Option | Value | llama.cpp field (llama.cpp@2924a0e) | Absent | Echo in `resolved` |
| --- | --- | --- | --- | --- |
| `--flash-attn` | `on`, `off`, `auto` | `llama_context_params.flash_attn_type` (`include/llama.h:392`) | `auto` | `requested.flash_attn`; `flash_attention` = the value used (`auto` resolved from llama.cpp's log; `null` if the log line is missing) |
| `--cache-type-k`, `--cache-type-v` | `f32`, `f16`, `bf16`, `f8_e4m3`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1` (the KV types of `common/arg.cpp:281-292`, named by `ggml_type_name`) | `type_k`, `type_v` (`include/llama.h:406-407`) | `f16` | `kv_type_k`, `kv_type_v`, `kv_dtype` (`null` when K and V differ), `kv_cache_log` (llama.cpp's KV line) |
| `--load-mode` | `auto`, `none`, `mmap`, `mlock`, `mmap+mlock`, `dio` (as `-lm`, `common/arg.cpp:2678-2693`) | `llama_model_params.load_mode` (`include/llama.h:340`) | `auto` | `load_mode`; `load_mode_effective` from llama.cpp's log |
| `--repack` | `0`, `1` | `llama_model_params.use_extra_bufts` (`include/llama.h:364`; the CLI's `--repack`/`-nr`) | `1` | `repack`, `use_extra_bufts` |
| `--prefill-ubatch` | integer ≥ 1 | `n_ubatch` (`include/llama.h:380`) | `512`, capped at `n_batch` | `prefill_ubatch` (used), `prefill_ubatch_requested` |

The driver accepts no other engine option. Placement is not an option (no `--numa`, ADR-011). Details, the context
padding of llama.cpp and the build: `docs/engines/llamacpp.md` §9-§10 and ADR-036.
