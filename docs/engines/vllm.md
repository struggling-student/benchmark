# vLLM CPU engine

Build (image by digest) and model files (FP32 snapshot, W8A8 snapshot): [setup.md](../setup.md). Status: **implemented and tested locally with a fake `vllm` package and golden command dumps. Nothing here is
cluster-validated** (`docs/refactor/VALIDATION.md`: V-VLLM-1 … V-VLLM-5). Local tests prove function, never
performance (brief §12 rule 2).

Code: `drivers/vllm_driver.py` (the driver, runs inside the image), `src/bench/engines/vllm.py` (the adapter),
`scripts/build-vllm.sh` (image pull), `configs/engines/vllm.yaml` and `configs/engines/vllm-hbm.yaml`.
Decisions: ADR-002 (pin), ADR-003 (trace), ADR-004 (in-process driver), ADR-007 (Flat mode, variants), ADR-009 (KV dtype),
ADR-013 (prewarm), ADR-026 (build store), ADR-028 (what this work package decided).

Citations below are `VL:<path>:<line>` at tag `v0.34.0` = `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, read on GitHub
on 2026-11-30 (not built, not run).

## 1. The two variants and the labelling rule

| Engine key | Variant | `patched` | What it is |
| --- | --- | --- | --- |
| `vllm` | `stock` | `false` | The pinned image as shipped. |
| `vllm-hbm` | `hbm-patched` | `true` | The same image with a patched `cpu_worker.py` bind-mounted over the image's file (ADR-007, ADR-035; `patches/README.md`). |

Both appear in the cell id, the run id, `run.yaml` `engine.variant` / `engine.patched`, and `index.csv`. A patched
result is never labelled stock.

### The patched variant (WP-3.4)

- **Files.** `patches/vllm-cpu-worker-hbm.patch` (the source of truth) against the vendored stock
  `patches/vendor/v0.34.0/vllm/v1/worker/cpu_worker.py` (Apache-2.0, upstream `LICENSE` kept). Hashes, the change line by
  line, and how to regenerate it: `patches/README.md`.
- **What it does.** With `BENCH_VLLM_MEMORY_NODES` set (one comma list of node ids per rank, `|` between ranks, computed
  by the adapter from `placement.memory_nodes_per_rank`), each worker passes its rank's list (by `local_rank`) to
  `init_cpu_memory_env` instead of its first core's node: one node = membind (Quadrant), several = interleave (SNC4).
  `determine_available_memory` and the auto-KV reservation use the same node set. Unset = stock. A malformed value, a
  rank count other than the local world size, `data_parallel_size` > 1 or a node that is not a visible memory node raises
  in the worker (no silent fallback). The worker logs `Benchmark patch: BENCH_VLLM_MEMORY_NODES=…` once per rank.
- **Mount.** For a real launch the adapter calls `bench.engines.vllm_patch.build_mount(config, engine_dir)`: it checks the
  vendored file's sha256, applies the diff with a strict applier (no fuzz, no offset), checks the result's sha256, writes
  `<engine_dir>/vllm-hbm-patch/cpu_worker.py` and binds it read-only over `IMAGE_CPU_WORKER` =
  `/opt/venv/lib/python3.12/site-packages/vllm/v1/worker/cpu_worker.py`. That path is derived from the pin's
  `docker/Dockerfile.cpu` and **not verified** on the image (V-VLLM-8); `BENCH_VLLM_IMAGE_CPU_WORKER` overrides it.
  `run.yaml` `engine.patches` gets `{path, sha256, applied_file_sha256}`. A dry run still shows the placeholder mount
  (`<patched cpu_worker.py>:<image site-packages>/vllm/v1/worker/cpu_worker.py:ro`).
- **Which variant ran.** `bench.engines.vllm_patch.detect_variant(requested ranks, per_process, min_share=…)` reads
  `placement.json` `measured.*.per_process[]` (WP-4.3) and names `stock`, `hbm-patched` or `undetermined`, with reasons.
  `min_share` has no default (V-VLLM-9); a `ddr` placement is always `undetermined`. `summary.json` carries `variant_detected` and `variant_check` (ADR-038, I-3).

## 2. The Flat-mode problem (why there are two variants)

Stock v0.34.0 binds each worker's memory to the NUMA node of its first core and overrides `numactl`:
`CPUWorker.__init__` takes `cpu_core = allowed_cpu_list[0]` (`VL:vllm/v1/worker/cpu_worker.py:41-72`) and calls
`torch.ops._C.init_cpu_memory_env([memory_node])` (`cpu_worker.py:72`), which migrates the process's pages and calls
`numa_set_membind` / `numa_set_interleave_mask` (`VL:csrc/cpu/utils.cpp:18-87`, as read in
`docs/refactor/phase0/engine-facts.md` section 11). On Flat nodes the first core's node is DDR. Consequences:

- **Stock `vllm` on an `hbm-*` placement lands on DDR.** That is a finding, not a bug of this repository. The adapter
  still resolves the placement (CPUs per rank from `placement.vllm_threads_bind`), records it, and says in
  `run.yaml` `engine.notes` that the placement's `mem_nodes` are not applied. The check that proves where memory went
  is `placement.json` (placement monitor, ADR-034, and `bench.checks`, ADR-038), not this adapter.
- **No `numactl` wrapper** for vLLM: it would be overridden, and a wrapper cannot express two ranks. `placement_wrapper`
  returns `[]` and `run.yaml` `placement.wrapper` is empty.
- SNC4 risk (inference from code, not run): with one rank per socket spanning four sub-NUMA nodes, stock vLLM binds
  all of a rank's memory to the single sub-node of its first core.
- **SNC4, patched variant, measured** ([results](../explore/FLAT_BASELINES.md)): one rank per domain decodes 8B Q8 at 1.2x the
  Quadrant speed, one rank per socket at 0.76x. With 8 ranks a 2048-token prefill takes about twice as long as with 2.
- **HBM and DDR together** (`mixed-*`, ADR-050): the patched variant gets both nodes in the rank's list and interleaves
  its pages over them. No further patch. Stock vLLM cannot do it and is refused (`placement:hybrid_needs_patch`).
- The patch-free candidate `CPU_VISIBLE_MEMORY_NODES=<hbm node>` at TP=1 (ADR-007, V-VLLM-4) is **not implemented**:
  it becomes a third labelled variant only through a new ADR after its cluster check.

## 3. What the adapter builds

```
apptainer exec --cleanenv --env NAME=VALUE ... --bind SRC:DST:ro|rw ... <vllm.sif>
    python3 <repo>/drivers/vllm_driver.py <common driver options> --vllm-mode in-process
        --tensor-parallel-size <ranks> --dtype <dtype> --max-num-seqs 1 --expect-env NAME=VALUE ...
```

- **Image.** `artifacts.load_build("vllm")` → program `image` (`vllm.sif` written by `scripts/build-vllm.sh` from
  `docker.io/vllm/vllm-openai-cpu:v0.34.0-x86_64@sha256:b14c3a46…ac36c4`, ADR-002). The command is built with
  `launch.apptainer_command` (`--cleanenv`, explicit `--env`, `--bind`). The interpreter name `python3` inside the image
  is **not verified** (R-06).
- **Driver.** Always the repository's `drivers/vllm_driver.py` (its sha256 is recorded in `run.yaml`
  `engine.driver.program_sha256`); its directory is bind-mounted read-only. The build store does not hold a copy.
- **Model.** `paths.model_path` as given by the harness. `VllmEngine.resolve_model_path(plan)` returns the right value:
  `artifacts.load_model_artifact(model, checkpoint, "vllm")` → `directory / record["snapshot_dir"]` (ADR-026). In a dry
  run the same lookup is tried and the placeholder `<model-artifact>` is kept when no record exists.
- **Binds** (same path inside and outside): driver directory `ro`, snapshot `ro`, manifest directory `ro`, run directory
  `rw`, control-pipe directory `rw`, and for the patched variant the patch mount.
- **Ranks.** One tensor-parallel rank per socket (`rank_mode = "per-socket"`), or one per memory domain on a placement
  with `tp_unit: domain` (`snc4-*-dom`: 4 ranks on one socket, 8 on two; ADR-050). `--tensor-parallel-size` = number of
  ranks of the resolved placement; any other rank count is refused. One rank per NUMA node is what vLLM's CPU guide
  recommends, and 8 is the most its shared-memory transport takes (`MAX_SHM_RANK_NUM`, `VL:csrc/cpu/shm.cpp:13`).
  `--threads` is the CPU count of one rank (`thread_policy: all-cores`).

### Environment (all recorded verbatim in `run.yaml` `command.env`, all re-checked by the driver)

| Variable | Value | Why |
| --- | --- | --- |
| `VLLM_ENABLE_V1_MULTIPROCESSING` | `1` (engine config) | with `0` the OMP binding manager never runs and `VLLM_CPU_OMP_THREADS_BIND` is ignored (ADR-004; `VL:vllm/platforms/cpu.py:349-357`) |
| `VLLM_CPU_OMP_THREADS_BIND` | `placement.vllm_threads_bind`: one CPU list per rank, `\|` between ranks | explicit binding, never `auto` (`VL:vllm/envs.py:953`; format `VL:vllm/utils/ompmultiprocessing.py:155-169`). Needs V-VLLM-5 if a list contains commas |
| `VLLM_CPU_KVCACHE_SPACE` | integer GiB **per rank**, sized per cell (below) | sets `cache_config.kv_cache_memory_bytes` (`VL:vllm/platforms/cpu.py:340-343`; "Size of KV Cache per GPU", `VL:vllm/config/cache.py:386`) |
| `BENCH_VLLM_MEMORY_NODES` | `placement.memory_nodes_per_rank`, **patched variant only** | read by the patched `cpu_worker.py` (ADR-007, ADR-035; §1) |
| `HF_HUB_OFFLINE=1` | | weights and tokenizer come from the local snapshot only; no token is ever passed |
| `VLLM_NO_USAGE_STATS=1`, `VLLM_DO_NOT_TRACK=1` | | no telemetry (`VL:vllm/envs.py:892-895`) |

**Never set:** `OMP_PROC_BIND`, `OMP_PLACES` (they pin the master thread before vLLM reads `os.sched_getaffinity(0)`: rank 0
gets one core and rank 1 none; ADR-004). Three layers refuse them: the config loader, the adapter (golden and hygiene
tests) and the driver (exit 2 if either is present in its own environment). Also never set:
`ONEDNN_DEFAULT_FPMATH_MODE` (ADR-012).

**Why `--expect-env`.** `apptainer --cleanenv --env` is the only channel `launch.py` offers. Whether Apptainer's `--env`
splits a value at commas is **not verified** (V-VLLM-5 / R-06 checks it with `apptainer exec --cleanenv --env X=0,1,2 <sif>
printenv X`). The driver therefore compares its real environment with what the harness set and exits 2 on any
difference, so a dropped or split variable fails the run instead of measuring the wrong placement. It also checks that
the thread-bind string has one list per rank and `--threads` CPUs in each.

### KV cache size (`VLLM_CPU_KVCACHE_SPACE`)

`engine.settings.kv_cache_bytes` (if not null) wins, rounded up to whole GiB. Otherwise (ADR-028):

```
bytes_per_rank = 2 * layers * (kv_heads / ranks) * head_dim * kv_dtype_bytes * context_cap
GiB            = max(1, ceil(bytes_per_rank * (1 + KV_HEADROOM) / 2^30)),   KV_HEADROOM = 0.10
```

`KV_HEADROOM` is this work package's choice, not an upstream number. The result is an integer because the variable is an
integer (`VL:vllm/envs.py:946-951`). With an architecture fact that is `null`, a dry run shows `<unsized: …>` and a real
run refuses (never a guess). Example (checked by a test): 70B FP32, 32768x128, TP=2 → 327,680 B per token per rank ×
32,896 tokens = 10.04 GiB → ×1.10 → 12 GiB. **Check on the cluster:** the engine log must show room for at least
`context_cap` tokens and the run must not be refused (V-VLLM-1).

## 4. Settings recorded for every cell

| Setting | Value | Source / reason |
| --- | --- | --- |
| Engine API | in-process `AsyncLLM` (`mode: in-process`) | ADR-004; `--vllm-mode server` only as a cross-check |
| `dtype` | `float32` (FP32 cells), `auto` (Q8 cells) | the W8A8 checkpoints declare `torch_dtype: bfloat16` (engine-facts §8); CPU supports `float32` (`VL:vllm/platforms/cpu.py:117-137`) |
| KV cache dtype | **not passed**: `cache_dtype=auto` follows the model dtype → FP32 cell: `f32`, Q8 cell: `bf16` | ADR-009; `VL:vllm/utils/torch_utils.py:539-545`; `CPU_ATTN` accepts `float32` models (`VL:vllm/v1/attention/backends/cpu_attn.py:51-55`) and has no explicit float32 cache string (`:56-61`), so `auto` is the only route to FP32 KV |
| `max_model_len` | `context_cap` (`ceil128(in+out)`) | ADR-015 |
| `enable_prefix_caching` | `False` | default is on (`VL:vllm/config/cache.py:267`); the driver refuses a run whose engine config still says on |
| `max_num_seqs` | `1` | one request in flight (brief 4.1) |
| `max_num_batched_tokens` | engine default unless `settings.prefill_batch`; the **value used is read back** and written to `driver.json` `resolved.prefill_batch` | default on CPU is 4096 × TP (offline `LLM_CLASS`) vs 2048 × TP (server) (`VL:vllm/engine/arg_utils.py:3066-3075`); chunked prefill is left at its default (on) |
| `disable_log_stats` | `False` | otherwise `metrics` is `None` (`VL:vllm/v1/engine/output_processor.py:239`) |
| `generation_config` | `"vllm"` | do not read the model's `generation_config.json` (`VL:vllm/config/model.py:372-378`); sampling is explicit anyway |
| Sampling | `temperature=0.0`, `max_tokens = min_tokens = output_tokens`, `ignore_eos=True`, `detokenize=False`, `output_kind=DELTA` | `VL:vllm/sampling_params.py:334-339,382,390`; temperature below `1e-5` is greedy (`:619-624,872-873`). The tie-break between equal logits is the engine's and is **not verified** |
| Prompt | `TokensPrompt(prompt_token_ids=ids[:input_tokens])` | `VL:vllm/inputs/llm.py:111-116`; the engine never tokenizes the measured prompt |
| Executor | must be `mp` | `VL:vllm/platforms/cpu.py:349-357`; the driver reads `parallel_config.distributed_executor_backend` after load and exits 4 otherwise |

## 5. The driver (`drivers/vllm_driver.py`)

Implements `drivers/README.md` (contract 1.1): arguments, `driver.json`, `requests.jsonl`, `markers.jsonl`,
`clock.json`, control pipe, prewarm, W/R loop and exit codes 0–7. After `done n` it waits for `bye` or end of file (ADR-034
amendment) and closes the engine only afterwards, so the worker processes are still alive for the harness's after-run
placement snapshot. Standard library and `vllm` only (imported lazily); it
does not import `bench`. **Python version inside the image: not verified** (vLLM v0.34.0 requires ≥ 3.11,
`VL:pyproject.toml:34`); the driver uses nothing newer than 3.10 syntax.

Engine options: `--vllm-mode {in-process,server}`, `--tensor-parallel-size`, `--dtype`, `--max-num-seqs` (must be 1),
`--expect-env NAME=VALUE` (repeatable), `--expect-module-sha256 MODULE=SHA256` (repeatable; patched variant: the
driver hashes the file Python imports for `vllm.v1.worker.cpu_worker` and exits 2 if it is not the mounted patched file,
so a wrong bind target can never run stock vLLM under the `vllm-hbm` label, ADR-035), and for server mode `--server-url`, `--server-start-timeout`,
`--server-probe-count`.

### Timing

- `t_submit` is read immediately before the first `__anext__` of `engine.generate(...)`, which is where `add_request`
  runs (`VL:vllm/v1/engine/async_llm.py:740-790`, `add_request` at `:411`). Building the `TokensPrompt` and
  `SamplingParams` is outside the window; input processing inside `add_request` is inside it (part of what a vLLM
  request costs).
- `t_token_ns[i]` is `time.monotonic_ns()` read when the i-th stream item arrives in the driver. `t_first_token_ns` is the
  first stamp, `t_done_ns` the last. It therefore includes the IPC from the engine core to the frontend (documented, not
  subtracted).
- No file I/O between `t_submit` and `t_done`: markers and the request line are written after `t_done`. The garbage
  collector is run before each request and disabled during it (`engine/driver.json` `resolved.gc_during_timed_window`).
- Engine-core evidence, when `RequestOutput.metrics` exists (`disable_log_stats=False`): `first_token_ts` and
  `last_token_ts` are engine-process `time.monotonic()` seconds (`VL:vllm/v1/metrics/stats.py:268-272,555-562`). They go to
  `engine_timestamps` as integer ns together with `frontend_minus_engine_first_token_ns` / `…_last_token_ns` (the IPC
  overhead V-VLLM-3 measures). The metrics object is shared and mutated in place (`output_processor.py:475`), so the
  value read at item arrival belongs to that item only when the item carries one token (a lagging consumer produces a
  merged item). That the engine process and the frontend share `CLOCK_MONOTONIC` on one Linux host is **not verified**
  (label in `engine_timestamps.clock`). Where `metrics` is `None`, the fields are `null` and the request has a note.

### Merged stream items

`RequestOutputCollector.put` merges DELTA outputs when the consumer falls behind (`VL:vllm/v1/engine/output_processor.py:58-80`),
so one item can carry several tokens. The driver gives such an item **one** stamp (never spread, duplicated or
interpolated), appends all its token ids, and:

- adds a request note `merged_stream_items: <m> of <n> stream items carried more than one token (…)`;
- prints a `WARNING` line to stderr;
- sums the counts in `engine/driver.json` `resolved.stream` (`merged_items`, `requests_with_merged_items`,
  `merged_extra_tokens`) and in `notes`.

The trace then has fewer stamps than tokens; `bench.trace.validate_trace` reports `merged_stream_items` and the
run is `invalid` (results-format §9). Exit code stays 0 because the token count is right. Items with no token (for
example a last item that only carries `finish_reason`) get no stamp and are counted in a note.

**Empty KV cache (brief §4.1, review F11).** A request whose output reports `num_cached_tokens > 0` is a prefix-cache
hit: it is written as observed with a `prefix_cache_hit` note (the `prefix_cache_off` check fails the run on it), then
the driver stops and exits 4, the code it already uses for prefix caching on after load (ADR-028 amendment). When
`enable_prefix_caching` cannot be read from the engine config, the driver goes on, records `null`, and writes a
structured warning `{code: prefix_caching_unverified, message, fields: [resolved.enable_prefix_caching]}` to
`engine/driver.json` `resolved.warnings` (also a note and a line on stderr); the per-request hit check still runs.

### Prewarm, requests, exit codes

Prewarm (ADR-013): repeated requests with the first `min(input_tokens, 1024)` prompt tokens and `max_tokens=1`, until
`--prewarm-seconds` have passed (prefix caching is off, so each recomputes). Prewarm requests are not trace lines. Each
request starts with a new request id and an empty KV cache. The control pipe is opened after `prewarm_end` and before
`ready 0` (`drivers/README.md` §3). Exit 6 (wrong token count, all lines written), 3 (manifest hash, token id outside
`vocab_size` of the snapshot's `config.json`), 4 (engine load failure, executor not `mp`, prefix caching on, a prefix-cache hit), 2 (usage,
`OMP_PROC_BIND`/`OMP_PLACES` present, environment mismatch), 5 (pipe), 7 (write).

### Server mode (`--vllm-mode server`, cross-check only)

Starts `python -m vllm.entrypoints.cli.main serve <snapshot> …` (`VL:vllm/entrypoints/cli/main.py:39,122`;
`vllm.entrypoints.openai.api_server` is deprecated at the pin, `api_server.py:44-58`) or attaches to `--server-url`,
waits for `/health`, and streams `POST /v1/completions` with `prompt` as a list of token ids, `min_tokens = max_tokens`,
`ignore_eos`, `temperature: 0` and `return_token_ids` (`VL:vllm/entrypoints/openai/completion/protocol.py:53-59,172-178`).
One stamp per SSE data line; there are no engine-core timestamps. The recorded transport figure is
`resolved.server_probe_rtt_ns` (min/median/max of idle HTTP round trips to `/health`): a lower bound of the transport
cost, **not** the streaming overhead. The server's `max_num_batched_tokens` default (2048 × TP) is not read back
(`null` unless `--prefill-batch`). The command-line flags of `vllm serve` are not verified beyond the names used in
`EngineArgs`. This mode is never a result (ADR-004) and refuses perf groups.

## 6. Checkpoints

| Cell | Artifact (`bench prepare`, WP-3.5) | `dtype` | KV |
| --- | --- | --- | --- |
| `fp32` | the pinned Hugging Face snapshot, loaded as FP32 | `float32` | `f32` |
| `q8` | published RedHatAI **W8A8** compressed-tensors checkpoint, `int8-w8a8-per-channel`, `base_revision: unstated` (ADR-008, correction C6), `lm_head` and embeddings bf16 | `auto` (→ bf16) | `bf16` |

Facts from `docs/refactor/phase0/engine-facts.md` §7–§8: FP32 matmuls run through oneDNN in strict mode and do not use
AMX-BF16 unless `ONEDNN_DEFAULT_FPMATH_MODE` is set (never set here); the int8 kernel uses AMX only when M > 4 (prefill) and
VNNI for batch-1 decode; GGUF is not supported on the vLLM CPU backend. Same-revision provenance of the W8A8 checkpoints
cannot be claimed. The adapter checks that the config's `kv_dtype` follows from its `dtype`
(`float32` → `f32`), and after the run `collect()` adds a `kv_dtype_mismatch` problem if `driver.json`
`resolved.kv_dtype` (read from the engine's own config) differs from the cell's. A `null` is never a problem and never
guessed (ADR-009).

## 7. Build (`scripts/build-vllm.sh`)

`scripts/build-vllm.sh --image REF@sha256:DIGEST --out DIR` refuses an image that is not the engine config's pin (digest
and reference), refuses a non-empty target (never overwrites), runs `apptainer pull DIR/vllm.sif docker://NAME@DIGEST` (the pinned reference without its tag: Apptainer 1.4.0 refuses tag and digest together, seen on the cluster 2026-12-01; the facts still record the full `REF@DIGEST` as `image_ref`), and
writes `DIR/build-facts.json`: `commit` (the pin's source commit; that the image was built from it is the publisher's
claim), `compiler`, `compiler_version`, `flags`, `isa`, `openmp` = `null` with the warning "prebuilt image", and `options`
(`image_ref`, `image_digest`, `sif`, `sif_sha256`, `apptainer_version`, `pulled_utc`). Tested only with a stub
`apptainer`; no image was ever pulled. `bench build vllm` (WP-3.6) turns this into `build.json` with program `image` →
`vllm.sif`.

## 8. What is verified and what is not

| Item | State |
| --- | --- |
| Adapter command and environment for every placement on the Quadrant-flat and SNC4 fixtures (golden files `tests/fixtures/engines/vllm/`) | locally tested; Command shape only |
| Driver contract, exact counts, merged-item handling, prompt-hash refusal, control pipe, trace validity | locally tested against a **fake** `vllm` package (`tests/test_vllm_engine.py`); the real `AsyncLLM` was never run |
| v0.34.0 API names and signatures used | read from source with the citations above; not executed |
| Apptainer `--env` with comma values; `python3` in the image; image site-packages path; `LD_PRELOAD`/iomp under `--cleanenv` | **not verified** (R-06, V-VLLM-1, V-VLLM-5) |
| Where vLLM writes its caches | **verified on CRESCO8, 2026-12-01 (a flat node, v0.34.0 image)**: under `--cleanenv` the container's `HOME` is the user's real home, and the first real run failed on `~/.cache/vllm` and `~/.triton/cache` (dangling links in an AFS home). The adapter now starts the container with `--home <fresh node-local temp directory>` per run and removes it at teardown (not the run directory: caches exceed the 20 MB budget, ADR-019) |
| IPC overhead, merged-item rate = 0, shared monotonic clock | **not verified** (V-VLLM-3) |
| Patch applies to the vendored v0.34.0 worker (same bytes as `git apply`); node lists on Quadrant/SNC4 fixtures; unset = stock call for call; the rank's node set reaches `init_cpu_memory_env` and `determine_available_memory`; `detect_variant` | locally tested (`tests/test_vllm_patch.py`) against a **fake** of the vLLM modules; never run inside vLLM |
| In-image path of `cpu_worker.py` (`IMAGE_CPU_WORKER`), that the mounted file is what vLLM imports | **not verified** (V-VLLM-8) |
| Stock lands on DDR in Flat mode, patched lands on HBM (membind on Quadrant, interleave on SNC4); a `min_share` for `detect_variant` | **not verified** (V-VLLM-2, V-VLLM-9) |
| `KV_HEADROOM` sufficiency, per-rank KV semantics of `VLLM_CPU_KVCACHE_SPACE` | **not verified** (V-VLLM-1) |
| Per-rank `core ids=` line of the worker log (ADR-004 asks to record and check it) | **not implemented**: the line's format was not read; the worker logs go to `engine/stderr.log`; the check belongs with the placement evidence (WP-4.3 / WP-5.2) |
| Server mode | locally tested against a fake HTTP server only |

## 9. Which variant a campaign uses, and fairness notes

- The shipped campaigns run the patched `vllm-hbm` on `hbm-*` placements and stock `vllm` on `ddr-*` placements
  (`configs/campaigns/*.yaml`), so each cell asks for memory where the variant can put it. Stock vLLM asked for HBM is a
  separate finding, checked on day one (VALIDATION R-09). The two variants are separate build records (`bench build vllm`
  and `bench build vllm-hbm`, `docs/setup.md` section 5.4).
- The patched variant is checked twice: the driver refuses to run unless Python imports the mounted file
  (`--expect-module-sha256`), and the placement evidence names the variant whose memory signature it sees. Neither is
  cluster-validated (V-VLLM-8, V-VLLM-9).
- Format differences are recorded, not hidden: the Q8 cell is W8A8 (`int8-w8a8-per-channel`, BF16 KV) while llama.cpp and
  TinyLlama.c read Q8_0 gs32; the FP32 cell has F32 KV in all three engines (ADR-009). vLLM runs with
  `max_num_seqs = 1`, so there is no batching in these results.
