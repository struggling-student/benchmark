# Validation status and first-day cluster runbook

Nothing in this repository is cluster-validated yet: CRESCO8 is down. Local tests prove function, never performance
(brief §12.2). Every WP adds or updates rows here.

States: **—** not implemented · **impl** implemented · **local** tested locally (command named) · **cluster**
validated on the cluster (job id named).

## 1. Feature status

| ID | Feature | Impl | Local test | Cluster | Day-one check |
| --- | --- | --- | --- | --- | --- |
| V-TOPO-1 | Topology discovery, HBM↔socket pairing by NUMA distance (ADR-018) | impl (WP-1.3) | `pytest tests/test_topology.py` (fixtures quadrant-flat, quadrant-flat-interleaved, cache, quadrant-flat-smt, laptop; tie and no-distance cases) | — | R-03 |
| V-TOPO-2 | SNC4 handling | impl (WP-1.3) | `pytest tests/test_topology.py -k snc4` (synthetic fixture) | — | R-03 (SNC4 node, if one is available) |
| V-PLACE-1 | Placement treatments `hbm/ddr × 1s/2s` resolve without node literals; allowed-cpuset check | impl (WP-1.3) | `pytest tests/test_placement.py`; `test_no_node_literals_in_source` | — | R-03 |
| V-LC-1 | llama.cpp `b12864` AMX build (gcc ≥ 14, `GGML_NATIVE`, `GGML_OPENMP=OFF`) | — | — | — | R-04 |
| V-LC-2 | llama.cpp 1-socket `--cpunodebind/--membind` + `-lm none` placement is stable (ADR-011) | — | — | — | R-08 |
| V-LC-3 | llama.cpp native driver: exact counts, trace valid | — | — | — | R-07 |
| V-TL-1 | TinyLlama.c out-of-tree driver build at `c5c73e3` (ADR-006, ADR-027): `scripts/build-tinyllama.sh` builds `tinyllama_driver_fp32`/`_q8` from the pinned tree without writing into it; `build-facts.json` per ADR-026; AMX compiled iff x86-64 + `<amxtileintrin.h>`/`<amxintrin.h>` (recorded as `options.amx_compiled`) | impl (WP-3.1) | `pytest tests/drivers -k build` (macOS arm64, Apple clang: scalar kernels only, `amx_not_compiled` warning, `-Wall -Wextra` clean, source tree unchanged) | — | R-05 |
| V-TL-2 | TL gs32 repack: blocks identical to the GGUF | — | — | — | R-07 (agreement) |
| V-TL-3 | TinyLlama.c driver (WP-3.1): contract 1.0 run (exact counts, prewarm, markers, exit codes 2/3/4/5), greedy tokens equal TinyLlama.c's own `run`/`runq` on the same ids, empty KV per request by restart at position 0 (docs/requests/tinyllama.md R-7) | impl (WP-3.1) | `pytest tests/drivers` on a synthetic v3 model (`fixtures.py`, gs 4), `LLAMA_TOPOLOGY=virtual:1x4` and `virtual:2x2`, `LLAMA_KERNELS=scalar`: FP32 and Q8 tokens equal the CLI's in all 12 positions, also with `LLAMA_PREFILL_GEMM=on` batch 8 | — | R-07 (1B FP32 and Q8 smoke with the real export: valid trace; agreement only by the R-4 workaround, which needs a byte-level prompt) |
| V-TL-4 | TinyLlama.c driver placement evidence: `engine/placement_report.json` (TinyLlama.c's `report.c`), `engine_kv_stats` with page verification after the last request, every `LLAMA_*` value in `driver.json` | impl (WP-3.1) | `pytest tests/drivers -k control_pipe` (virtual topology: `kv.verified=false`, recorded as a note) | — | R-07: on a real node with `--membind`, `engine.kv.verified` is `true` and the report's `regions`/`teams` match `placement.json` |
| V-VLLM-1 | vLLM `v0.34.0` image by digest runs under Apptainer; glibc/AVX-512/AMX seen | — | — | — | R-06 |
| V-VLLM-2 | Stock vLLM lands on DDR in Flat mode (finding); patched `vllm-hbm` lands on HBM; check names the variant | — | — | — | R-09 |
| V-VLLM-3 | In-process `AsyncLLM` driver: IPC overhead (frontend vs engine-core `first_token_ts`), merged-item rate = 0 | — | — | — | R-07 |
| V-VLLM-4 | Patch-free route `CPU_VISIBLE_MEMORY_NODES=<hbm>` at TP=1 (candidate, ADR-007) | — | — | — | R-09 |
| V-PERF-1 | perf groups available without multiplexing; `EXE.AMX_BUSY` encoding resolved | — | — | — | R-02 |
| V-PERF-2 | `hbm_cas_rd` = 32 B/count, `ddr_cas_rd` = 64 B/count re-verified on the pinned engines | — | — | — | R-10 |
| V-PERF-3 | UPI flit bytes (64/9 is an unverified assumption) | — | — | — | R-10 |
| V-AMX-1 | `EXE.AMX_BUSY > 0` in Q8 prefill, 0 in decode, 0 in FP32 (ADR-012) | — | — | — | R-07 |
| V-RAPL-1 | Per-socket package + DRAM energy readable; HBM not in DRAM domain (documented) | — | — | — | R-02 |
| V-STALL-1 | 30 s prewarm removes the kernel-mode stall from measured windows (ADR-013) | — | — | — | R-11 |
| V-VLLM-5 | `VLLM_CPU_OMP_THREADS_BIND` accepts comma-separated CPU lists per rank (needed with SMT or non-contiguous numbering; prior art used plain ranges) | — | — | — | R-06 |
| V-TRACE-1 | Driver output conforms to the trace schema (`bench.trace.validate_trace`) per engine | impl (validator, WP-1.1); TinyLlama.c driver (WP-3.1) | `pytest tests/test_trace.py` (one valid + 18 invalid fixtures); TL: `pytest tests/drivers -k "validates or markers or greedy"` (FP32, Q8) | — | R-07 |
| V-CTRL-1 | Control-pipe handshake (`ready k`/`go k`) switches perf groups between requests | impl: handshake (WP-1.2 `store.ControlPipe` + `fake_driver`; TinyLlama.c driver through `drivers/common`, WP-3.1); perf switching not yet (WP-4.1) | `pytest tests/test_fake_engine.py -k "control or driver"` (macOS, fake driver); `pytest tests/drivers -k "control_pipe"` (TL driver: `ready 0..3`, `done 4`; wrong index, wrong line and EOF → exit 5) | — | R-02, R-07 (FIFOs on Lustre/Slurm tmp, real drivers) |
| V-PY-2 | New modules run on Python 3.10 (local runs are 3.14) | — | — | — | R-01: `python3.10 -m pytest -q tests/test_config.py tests/test_trace.py tests/test_engine_base.py` |
| V-CAP-1 | Usable HBM per socket (`MemTotal` of HBM nodes) vs the 56 GiB budget (ADR-017) | — | — | — | R-03 |
| V-PY-1 | Cluster Python version and venv build (`scripts/setup-venv.sh`) | impl (WP-1.2) | ran once locally (Python 3.14.2); `.venv/bin/python -m pytest -q` | — | R-01 |
| V-CLI-1 | `bench plan`, `bench run --engine fake`, `bench check` (prepare/build/campaign exit 2 with their WP) | impl (WP-1.2) | `pytest tests/test_cli.py` | — | R-01 (`bench check --topology --configs` on the node) |
| V-EST-1 | Capacity per cell (ADR-017): resident weights per engine and checkpoint, KV at the context cap in the ADR-009 dtype, workspace `max(2 GiB, 8%)`, per-socket split, `skip: capacity` with numbers; max-context table = Phase 0 §4 | impl (WP-2.2) | `pytest tests/test_estimate.py` (Phase 0 table, 70B FP32 `hbm-*`, 70B TL Q8 `hbm-2s`, 8B FP32 TL `hbm-1s` = 97024) | — | R-03 (usable HBM from `MemTotal`, V-CAP-1), R-07 (resident set of the first real runs vs the estimate) |
| V-EST-2 | Wall-clock estimate per cell and campaign (Phase 0 §5 model, ±35%); rates and load time are prior art or assumption | impl (WP-2.2) | `pytest tests/test_estimate.py` (Phase 0 examples, validation rows, pilot/core/full totals) | — | R-07 and the pilot: replace the load constants and rates with measured values; compare the pilot's measured hours with `bench plan pilot` |
| V-EST-3 | `bench plan pilot/core/full`: cells, skips with reasons, totals, `--json`; `fake` engine rejected (ADR-022); `--topology` budget | impl (WP-2.2) | `pytest tests/test_cli.py -k plan` | — | R-03 (`bench plan core --topology` on a compute node: budgets from the real `MemTotal`) |
| V-STORE-1 | Run directory, run.yaml, summary.json (status, checks, null-with-warning metrics), placement.json, index.csv per `docs/results-format.md`; invalid runs kept | impl (WP-1.2) | `pytest tests/test_store.py tests/test_fake_engine.py` | — | R-07 (first real run: layout and `status` by eye) |
| V-WL-1 | Token-ID manifests: prefix-nested stream per distinct `tokenizer.json` sha256, byte-identical rebuild, per-length sha256 (`bench.store.prompt_sha256`), one BOS, no special id after index 0 (ADR-015, ADR-023) | impl (WP-2.1); `natural-v1` built 2026-11-30 from ebook 18247 via `stas/gutenberg-100` (ADR-023 amendment) | `python -m bench.workloads verify` (3 models ok, 131072 ids); `pytest tests/test_workloads.py` (committed manifests verify; corpus fetch from a CSV container, offline); second build byte-identical | — | R-01 (`scripts/fetch-corpus.sh && python -m bench.workloads fetch-tokenizers build` on the cluster reproduces the committed manifests byte for byte) |
| V-WL-2 | Tokenizer hashes of the 1B/8B/70B models recorded (mirrors, byte identity with the gated repos not verified); `bench prepare` (WP-3.5) must compare the pinned snapshot's `tokenizer.json` sha256 with `manifests/natural-v1/index.json` | impl (WP-2.1: hashes computed 2026-11-30); prepare check: — (WP-3.5) | `pytest tests/test_workloads.py -k tokenizer_hashes` | — | R-01 (first `bench prepare` with `HF_TOKEN`: official vs mirror hash) |
| V-WL-3 | Long-prompt manifests (RULER niah_single_1, noise haystack): exact length 16384/32768/65536/130944 counting the single BOS, one BOS, no id >= 128000 after index 0, needle ids at the recorded index, per-length sha256, byte-identical rebuild; RULER files at the pinned commit verified by sha256 and parsed against the recorded strings (ADR-025) | impl (WP-2.3); built 2026-11-30 from the pinned RULER files and the two pinned tokenizers | `pytest tests/test_long_prompt.py`; `PYTHONPATH=src:tools python -m long_prompt verify` | — | R-01 (rebuild on the cluster side is not needed: manifests are committed) |
| V-WL-4 | Per-length prompt selection (ADR-025 amendment): `bench.workloads.prompt_file` reads `prompts[n]` of a per-length manifest and hands the driver a content-addressed exact-length prompt file; driver contract unchanged | impl (manager, WP-2.3 merge) | `pytest tests/test_workloads.py -k prompt_file`; `bench run --engine fake --workload long-prompt --shape 32768x128` → `status: valid`, prompt sha256 `a1795fc4…` | — | R-07 (first real long-prompt cell: the driver's `manifest_sha256` equals `prompts[n].sha256`) |
| V-WL-5 | Model behaviour on the NIAH prompt (does the needle get retrieved, prompt repetition effect on prefix caching or decode) is not measured; the suite is performance-only | not verified | — | — | optional, R-07 pilot logs |

## 2. First day back on the cluster (runbook draft)

All commands run on a compute node in a Slurm allocation, never on the login node. Exact commands are filled in by
the WP that implements each step; until then the step says what to check.

| Step | Check | Pass criterion |
| --- | --- | --- |
| R-01 | Python, venv, `bench check` | `bench check` runs; Python version recorded |
| R-02 | `bench check --perf`: `sudo -n perf` available; MEM and COMPUTE groups open without multiplexing; RAPL pkg/ram per socket | every event enabled/running = 100%, or a named `null` reason |
| R-03 | With all cores allocated: `PYTHONPATH=src python -m bench.topology > topology.json; numactl --hardware; cat /sys/devices/system/node/node*/distance; lscpu -e=CPU,NODE,SOCKET,CORE`; then print `numactl_args`, `vllm_threads_bind`, `memory_nodes_per_rank` for hbm/ddr × 1/2 sockets (`bench check --topology` once WP-1.2 wires it). Repeat on an SNC4 node if available | CPU/HBM nodes, sockets and `MemTotal` match `numactl --hardware`; each `pairing[].socket` is the socket of the nearest cores, no tie warnings; `allowed_cpus` covers every core; SNC4: `snc_per_socket` = 4 with 4 paired HBM nodes per socket; Cache node: `hbm-*` raises `no_hbm_nodes` |
| R-04 | `scripts/build-llamacpp.sh` at `b12864` | build log shows AMX enabled; provenance recorded |
| R-05 | `git -C <TinyLlama.c clone> archive c5c73e36f074addc08d705da7635101cda19c785 \| tar -x -C "$BENCH_CACHE/src/tinyllama-c5c73e36f074"`; `scripts/build-tinyllama.sh --source "$BENCH_CACHE/src/tinyllama-c5c73e36f074" --out <dir> --commit c5c73e36f074addc08d705da7635101cda19c785 --require-amx --with-engine-cli`; then `.venv/bin/python -m pytest -q tests/drivers` | FP32 and Q8 driver targets build with AMX available: exit 0, `build-facts.json` `options.amx_compiled` and `options.build_host_cpu_amx` are `true`, no `compiler_warnings`; compiler and version recorded; `tests/drivers` pass |
| R-06 | Pull the vLLM image by digest; run `bench check --engine vllm` | the image starts; AMX ISA detected by vLLM |
| R-07 | Pilot cell set (`bench campaign pilot`), 1B smoke on all engines | all runs `status: valid`; FP32 greedy agreement across engines; AMX per phase as ADR-012 |
| R-08 | llama.cpp 8B Q8 `hbm-1s` × 5 launches | decode CV ≤ 5%, placement ≥ threshold on HBM |
| R-09 | vLLM 8B W8A8 `hbm-1s`: stock, patched, and the `CPU_VISIBLE_MEMORY_NODES` route | stock → DDR (finding), patched → HBM, route → recorded result |
| R-10 | Byte calibration: TL 8B Q8 decode on `hbm-1s` and `ddr-1s` | bytes per token within 5% of nominal with 32 B (HBM) / 64 B (DDR) |
| R-11 | One cell with prewarm 0 and one with 30 s | the stall shows in the 0 s run's first window and not in the measured windows of the 30 s run |
