# Requests to TinyLlama.c

These are requests from the benchmark to TinyLlama.c (Q-11). Nothing here has been changed in the TinyLlama.c
repository (brief §12 rule 7). Each item says what is missing, why the benchmark needs it, the API we propose and
what the driver does until then.

The source references are to the pinned commit `c5c73e36f074addc08d705da7635101cda19c785`
(`configs/engines/tinyllama.yaml`). The benchmark's driver for that commit is `drivers/tinyllama_driver.c` (WP-3.1,
ADR-006, ADR-027). Items R-1 to R-4 are the gaps J.1 to J.4 of `docs/refactor/phase0/tinyllama-prior-art.md`. The
other items came up while writing the driver.

| Id | Need | Priority | Workaround in the benchmark |
|---|---|---|---|
| R-1 | Installable library and public header | high | out-of-tree CMake build against the pinned tree's OBJECT libraries |
| R-2 | `engine_prewarm` | medium | re-implemented in `drivers/common/bench.c` |
| R-3 | Driver-callable JSON report | high | the driver compiles `src/app/report.c` and defines the app globals it reads |
| R-4 | `--prompt-ids` and an exact output length in `run`/`runq` | medium | tests use byte-token text on a synthetic model; no cross-check on real models |
| R-5 | Errors that return instead of exiting the process | high | an `atexit` handler in the driver maps the exit to the contract's exit 4 |
| R-6 | Model header (vocabulary, context) before load | low | the vocabulary check runs after load |
| R-7 | A documented empty-KV-cache guarantee or a reset call | medium | each request restarts at position 0 (relies on the guarantee) |
| R-8 | Per-request stage profile readable outside the timed windows | low | `LLAMA_PROFILE` is refused by the driver |
| R-9 | Which clock `prefill_start_ns` … `decode_end_ns` use | low | the driver keeps its own clock |
| R-10 | One resolved-configuration call | low | the driver assembles it from several calls |

## R-1 Installable library and public header (J.1)

**What.** The engine is only built as CMake OBJECT libraries (`tl_common_native`, `tl_engine_native`,
`tl_fp32_native`, `tl_int8_native`) linked into the `run` and `runq` executables. `src/core/runtime.h` is an internal
header reached through `-Isrc`, and the FP32/Q8 choice is made at link time (`extern const int engine_q8`,
`src/core/runtime.h:103-105`).

**Why.** The benchmark drives TinyLlama.c from its own program (`drivers/tinyllama_driver.c`) so that all engines are
timed by the same code (ADR-006). Today that program has to be compiled inside a build of the TinyLlama.c tree.

**Proposed API.**

- Two static libraries, `libtinyllama_fp32.a` and `libtinyllama_q8.a`, or one library with a run-time format switch.
- An installed public header with the `engine_*` subset a driver needs: `engine_load_context`, `engine_forward`,
  `engine_forward_batch`, `engine_max_batch`, `engine_kv_stats`, `engine_free`, `engine_precision`,
  `engine_group_size`, the `Model`/`KvStats` types, `metrics` and `failure_message`.
- `install()` rules and a CMake package config (`find_package(TinyLlama)`).

**Until then.** `drivers/CMakeLists.txt` adds the pinned tree with `add_subdirectory` (tests off) and links
`$<TARGET_OBJECTS:tl_<part>_native>` exactly as TinyLlama.c's `tl_binary(run …)`/`tl_binary(runq …)` do. It fails
the configure step with a message if one of these targets disappears. It must follow any change to the
CMakeLists.txt at a new pin.

## R-2 `engine_prewarm` (J.2)

**What.** The untimed prewarm of `--benchmark` (`LLAMA_BENCH_PREWARM_SECONDS`) is `static bench_prewarm()` in
`src/app/app.c:477-488`.

**Why.** ADR-013 requires the same prewarm for every engine before the first request, and the driver cannot call the
app's static function.

**Proposed API.** `double engine_prewarm(Model *model, const int *tokens, int n, double seconds);` with the semantics
of `bench_prewarm`: forward the first `min(n, 1024)` tokens in prefill batches with no logits, at least once, until
`seconds` have passed; return the seconds spent.

**Until then.** `drivers/common/bench.c` does the same loop through the driver's prefill callback: chunks of
`engine_max_batch` over `min(input_tokens, 1024)` tokens, at least one pass when `--prewarm-seconds` > 0. It records
`passes`, `tokens_per_pass` and `seconds_spent` in `driver.json`. Like `bench_prewarm`, it asks for no logits
(`LOGITS_NONE`, or `LOGITS_ALL` storage when `LLAMA_PREFILL_LOGITS=all`, as the app's `run_sequence`).

## R-3 Driver-callable JSON report (J.3)

**What.** The schema-v2 placement report (runtime, topology, teams, regions, KV, placement plan) is written by
`write_report()` in `src/app/report.c`. That function reads the app's globals `Options options` and `Model model`
(defined in `src/app/app.c`) and ends the process with `_Exit(EXIT_FAILURE)` when the report path aliases an input or
cannot be created (`src/app/report.c:277-284`).

**Why.** Placement evidence (where threads and memory actually went) is required for every run (BRIEF §6.2), and a
driver has no other way to get the `topology`, `teams` and `regions` sections.

**Proposed API.** `int engine_report_json(const Model *model, const EngineReportContext *context, FILE *out);` that
returns non-zero on a write error instead of exiting. `EngineReportContext` carries what the app now takes from
`Options` (checkpoint path, mode, and the generation settings, which may be absent).

**Until then.** The driver compiles `src/app/report.c` unchanged, defines `Options options; Model model;` itself and
fills the fields `report.c` reads (mode `bench-driver`, temperature 0, no tokenizer, no prompt file). It writes the
report to `<output-dir>/engine/placement_report.json` at the end of the run, or after an engine failure. Before load
it checks that the file can be created, so that `_Exit` cannot be reached in a normal run. The schema-v2 timing
fields of that report describe the driver's calls, not a `--benchmark` run; `driver.json` says so in a note.

## R-4 `--prompt-ids` and an exact output length in `run`/`runq` (J.4)

**What.** `run` and `runq` read a prompt only as text (`--prompt-file`, `src/app/app.c:125-129`). Generation stops at
EOS/EOT/EOM (`src/app/app.c:303-305`); `--generation-length` is a cap, not a length.

**Why.** The benchmark feeds token ids from a manifest and generates exactly `output_tokens` tokens (driver contract
§2). Checking the driver's greedy tokens against TinyLlama.c's own program needs the same ids in and the same count
out. On a real tokenizer, text does not round-trip to an arbitrary id sequence.

**Proposed API.** `--prompt-ids FILE` (whitespace-separated ids or a JSON array) and `--ignore-eos` (or
`--exact-length`), so that `--generation-length G` yields exactly G tokens.

**Until then.** `tests/drivers/test_tinyllama_driver.py` uses the synthetic tokenizer of `tests/support/fixtures.py`,
where the piece of id `b + 3` is the byte `b`. A text prompt then gives exactly the planned ids, and the CLI's tokens
(`LLAMA_TOKENS_OUT`) are compared with a prefix of the driver's. On the real 1B export this cross-check is not
possible.

## R-5 Errors that return instead of exiting the process

**What.** Every engine error goes through `fail()`, which stops the workers, stores `failure_message` and calls
`exit(EXIT_FAILURE)` (`src/core/runtime.c:49-62`). `engine_load_context` and the forwards have no error return.

**Why.** The driver contract maps engine errors to exit code 4 and requires `clock.json` and `driver.json` to be
complete after a failure. A plain exit gives exit code 1 ("internal error") and leaves the files unfinished.

**Proposed API.** Either `void engine_set_failure_handler(void (*handler)(const char *message))`, called before the
exit, or error-returning variants (`int engine_try_load_context(...)`, ...) that leave the model freeable.

**Until then.** `drivers/common/bench.c` registers an `atexit` handler before load. If the process ends inside the
engine, the handler writes the remaining markers, the engine report (`finish` callback) and the end of
`clock.json`/`driver.json` with `failure_message` as a note, then calls `_exit(4)`. This relies on `fail()` calling
`exit()` and not `_Exit()`, and on the handler running after TinyLlama.c's own `atexit(region_release_all)`
(`src/system/numa.c:885`), which is registered later and therefore runs first.

## R-6 Model header before load

**What.** The vocabulary size and the checkpoint's context are only known after `engine_load_context`.

**Why.** The driver contract (§2) checks the prompt ids against the vocabulary before the model is loaded, so a bad
manifest fails fast and before any timing starts.

**Proposed API.** `int engine_read_header(const char *path, Config *out);` that reads only the header.

**Until then.** The driver checks the ids after `load_end` and before prewarm (still exit 3, still before any
request). This is reported to the contract owner as a gap in `drivers/README.md`.

## R-7 Empty KV cache per request

**What.** There is no call that resets the KV cache. The app's prewarm comment (`src/app/app.c:477-480`) says that a
run restarting at position 0 rewrites the caches and that `kv_store` invalidates the BF16 copy from the position it
writes.

**Why.** Every request must start from an empty KV cache (driver contract §2). The driver restarts each request at
position 0, which is only correct as long as the guarantee in that comment holds.

**Proposed API.** Make the guarantee part of the `engine_forward`/`engine_forward_batch` contract in `runtime.h`, or
add `void engine_kv_reset(Model *model);`.

**Until then.** The driver restarts at position 0 and records that in `driver.json`
(`resolved.kv_reset`). `tests/drivers/` checks that every request of a run produces the same greedy tokens.

## R-8 Per-request stage profile outside the timed windows

**What.** `LLAMA_PROFILE=1` times the stages inside the forward pass (`src/core/profile.h`), and there is no API that
returns the per-request totals.

**Why.** Stage attribution would explain differences between engines, but timing inside the measured window
changes it.

**Proposed API.** `void engine_profile_take(Model *model, EngineProfile *out);` that copies and clears the
accumulated stage times, called by the driver after `t_done`.

**Until then.** The driver refuses `LLAMA_PROFILE` other than `0` with exit 2.

## R-9 Clock of the phase markers (J.9)

**What.** `docs/configuration.md:217` says `phase_epoch_ns` uses the monotonic clock. The `Metrics` field comment in
`src/core/runtime.h` calls `prefill_start_ns` … `decode_end_ns` "epoch markers".

**Why.** The benchmark aligns counters with request windows on `CLOCK_MONOTONIC` plus a `CLOCK_REALTIME` anchor
(`clock.json`).

**Proposed API.** None; a one-line clarification in the header.

**Until then.** The driver does not use these fields. It takes its own `CLOCK_MONOTONIC` stamps around every call.

## R-10 One resolved-configuration call (J.8, optional)

**What.** The resolved settings come from several places: `engine_precision()`, `engine_group_size()`,
`engine_max_batch()`, `Model.prefill_kernel`, `metrics.sockets` and the worker pool summary.

**Proposed API.** `int engine_describe_json(const Model *model, FILE *out);`.

**Until then.** The driver assembles `driver.json` `resolved` from these calls and records every `LLAMA_*`
environment value.
