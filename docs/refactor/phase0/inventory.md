# Phase 0 inventory: P0-inventory

Repository: `/Users/lucian/University/benchmark`, branch `refactor/three-engine`, HEAD `400544f`.
Scope: all 73 files from `git ls-files`. Read-only. Every claim cites `file:line`; `src/` means `src/llm_bench/`.
Paths in section 1 are relative to the repo root.

## 0. Summary

- The repo is the old two-backend (vLLM + llama.cpp), GPU-and-CPU harness: package `llm_bench`, distribution `sapienza-llm-bench` (`pyproject.toml:6`), CLI `llm-bench` (`pyproject.toml:26`), about 5.9k lines of Python in `src/` and 2.2k in `tests/`.
- Its measurement model is **batch/offline**: `vllm bench throughput` and `llama-bench -pg` run natively, or a concurrent text-prompt OpenAI client. This conflicts with the brief's single-request, token-ID-in, per-token-trace protocol (§4). The measurement layer (`api_client.py`, `runner.py`, `results.py`, `measurements.py`) is not reusable. It is replaced.
- Reusable assets, to be adapted:
  - model preparation and provenance (`preparation.py`);
  - CPU-flag ISA verification and Flat/Cache detection (`hardware.py`);
  - symbolic `hbm`/`ddr` resolution (`hardware.py:228`, `providers.py:91`);
  - Apptainer wrapping and llama.cpp ISA masking via bind-mounted empty `.so` (`providers.py`, `slurm/benchmark.sbatch`);
  - the process/RAPL sampling skeleton (`telemetry.py`);
  - the placement investigation.
- Not present anywhere in the repo, so it has to be written new:
  - perf/uncore counters;
  - `numastat` or `numa_maps` evidence;
  - SNC4 handling and HBM-to-DDR/socket pairing;
  - 1-socket placement (`--cpunodebind`);
  - a per-token trace;
  - a `CLOCK_REALTIME` anchor;
  - a TinyLlama.c engine;
  - a 70B manifest;
  - a pinned model revision (both manifests use `model_revision: null`).
- Tests: **84 passed** in 0.42 s. Exact command in finding 9 below.
- Verdict counts over the 73 files: see the end of §1.

## 1. File table

Verdicts: **keep** = move as is. **adapt** = new path plus changes. **delete** = reason given. **history** = `docs/history/`.
"New path" uses the brief §8 tree.

| old path | role | verdict | new path | notes |
|---|---|---|---|---|
| `.gitignore` | ignore rules | adapt | `.gitignore` | `configs/cluster/*.env` (line 13) also swallows `cresco8.example.env`, so add `!configs/cluster/*.example.env`; replace `!configs/cluster/sapienza.example.env` (line 14). `results/*` (line 29) contradicts §7, so keep only `results/_local/` ignored. Drop `models/` ignore ambiguity. Add `*.csv.gz` handling only if LFS is chosen. |
| `README.md` | badge/banner README for the old GPU+CPU project | history | `docs/history/old-README.md`; new `README.md` written in Phase 7 | Describes GPU, Docker, `sapienza.env`, `llm-bench`, "10 literature workloads". All obsolete. |
| `assets/banner.svg` | 1200x320 README banner "LLM Inference Benchmark" | delete | none | Describes the old project; only referenced by README line 3. |
| `configs/cluster/sapienza.example.env` | sourced-shell cluster env template (72 lines) | adapt | `configs/cluster/cresco8.example.env` | Wrong cluster name. Contains GPU/CUDA, Docker image, `SLURM_GPU_REQUEST` vars. Lacks `BF16_FLAT_*` vars that scripts need (`scripts/run_cresco8_bf16_flat_campaign.sh:19-23`). See §8, §12. |
| `configs/models/llama32_1b.yaml` | model manifest, 1B | adapt | `configs/models/llama-3.2-1b.yaml` | `model_revision: null` (line 5); variants `bf16`, `f16`, `q8_0`, `q4_k_m`. Needs pinned revision, f32/q8_0 per §2.2, key rename. |
| `configs/models/llama31_8b.yaml` | model manifest, 8B | adapt | `configs/models/llama-3.1-8b.yaml` | Same; has no `bf16` llamacpp GGUF entry (lines 10-14, vLLM only). |
| (missing) | none | new | `configs/models/llama-3.1-70b.yaml` | No 70B manifest exists. |
| `configs/profiles/llamacpp_cpu_amx_hbm_flat.yaml` | llama.cpp AMX, flat HBM, 112 threads, interleave, `load_mode: none` | adapt | `configs/engines/llamacpp.yaml` + `configs/placements/{hbm,ddr}-{1s,2s}.yaml` | Split engine settings from placement. Hard-coded `thread_count: 112` (lines 17-18), `parallel_slots: 8`, `port: 8080`. |
| `configs/profiles/vllm_cpu_amx_hbm_flat.yaml` | vLLM CPU AMX flat HBM, TP=2, `memory_binding: hbm` | adapt | `configs/engines/vllm.yaml` (+ `vllm-hbm.yaml`) | `tensor_parallel_size: 2` (line 14), `vllm_cpu_kvcache_space_gib: 8` (16), `vllm_cpu_omp_threads_bind: auto` (17), `num_reserved_cpu: 1` (18). `omp_threads_bind: auto` conflicts with brief §6.3 (explicit binding). |
| `configs/profiles/llamacpp_cpu_avx512_hbm_flat.yaml` | same, AVX-512 pinned | delete | none | The brief has no ISA-pinning treatment (§2.3). The mechanism is documented in §7 below. |
| `configs/profiles/llamacpp_cpu_amx_hbm_cache.yaml`, `llamacpp_cpu_avx512_hbm_cache.yaml` | cache-mode llama.cpp | delete | none | Cache mode is outside the matrix (§2.4). The measurement comments (lines 22-32) are duplicated in the investigation doc. |
| `configs/profiles/vllm_cpu_amx_hbm_cache.yaml`, `vllm_cpu_avx512_hbm_cache.yaml`, `vllm_cpu_avx512_hbm_flat.yaml` | vLLM CPU variants | delete | none | Same reason (cache mode, ISA pinning). |
| `configs/profiles/llamacpp_cpu.yaml`, `llamacpp_cpu_avx2.yaml`, `llamacpp_cpu_avx512.yaml` | generic 16-thread CPU baselines | delete | none | `thread_count: 16`, `cpu_mask: "0xffff"`, `numa_policy: isolate` (lines 11-14), `system_memory`; AVX2 is not in the matrix. |
| `configs/profiles/llamacpp_cuda.yaml`, `vllm_gpu.yaml` | GPU profiles | delete | none | GPU is out of scope (§1.2). |
| `configs/workloads/fixed_{32_32,128_32,256_32,512_32,1024_32,128_128,512_8,512_128,1024_128}.yaml` (9 files) | literature batch shapes, `number_of_prompts: 128`, 3 reps, 1 warm-up | history | `docs/history/fixed-workloads/` | Brief §5.2. Batch of 128 prompts, not single-request. The token shapes themselves can be re-expressed as batch-1 shapes in the new suites (e.g. 128/128, 512/128 are not in the new suites). |
| `configs/workloads/fixed_30000_10000.yaml` | the only single-prompt fixed workload (`number_of_prompts: 1`) | history | `docs/history/fixed-workloads/` | It is already single-request (30000 in / 10000 out). It is not in the new suites. Candidate single-request use for a decision. |
| `docs/01_CLUSTER_PREREQUISITES.md` | Slurm/GPU/CUDA/modules discovery guide (217 lines) | history | `docs/history/01_cluster_prerequisites.md` | Written for "an empty Sapienza cluster account" (line 3), GPU-oriented. Step 3a (lines 112-130) has valid CPU/NUMA discovery advice, to be folded into `docs/hardware.md`. |
| `docs/02_ENVIRONMENT_AND_MODEL_SETUP.md` | venv, providers, HF access, GGUF prep (176 lines) | adapt | `docs/setup.md` | Provider/Docker sections go. The "Prepare GGUF variants" part (118-151) is a good base. |
| `docs/03_RUNNING_THE_BENCHMARKS.md` | composition, profiles, result dir (241 lines) | adapt | `docs/running.md` (the rest to `docs/history/`) | Mostly describes the old layout. Valid: flat binding contract (44-58), result dir (207-228) as history. |
| `docs/04_METRICS_AND_RESULTS.md` | schema 2.0 metrics (93 lines) | history | `docs/history/04_metrics_and_results.md` | Replaced by `docs/metrics.md` and `docs/results-format.md`. |
| `docs/05_CPU_HBM_ROADMAP.md` | CPU-HBM roadmap (96 lines) | history | `docs/history/05_cpu_hbm_roadmap.md` | Platform notes (lines 69-76) feed `docs/hardware.md`. |
| `docs/06_LITERATURE_RESULTS.md` | published baselines per fixed workload (292 lines) | history | `docs/history/06_literature_results.md` | Brief §5.2 explicit. `tests/test_config.py:71-76` reads it, so it needs a test change. |
| `docs/README.md` | docs index | adapt | `docs/README.md` | Rewrite per brief §10. |
| `docs/investigations/llamacpp-placement-instability.md` | placement investigation (249 lines) | history | `docs/history/investigations/llamacpp-placement-instability.md` | Conclusions fold into `docs/engines/llamacpp.md`. §10 below. Brief §6.1 says read before changing placement. |
| `docs/refactor/BRIEF.md` | the brief | keep | `docs/refactor/BRIEF.md` | |
| `pyproject.toml` | packaging | adapt | `pyproject.toml` | §11. |
| `results/.gitkeep` | keeps `results/` dir | keep | `results/.gitkeep` | `.gitignore` must change (see above). |
| `scripts/_common.sh` | sources cluster env, `die/warn/require_value`, activates venv | adapt | `scripts/_env.sh` (sourced by the new scripts) | `eval "${MODULE_COMMANDS}"` (line 54) and the `set -a` source (36-38) are fine for a private env file. `BENCH_RESULTS_ROOT` override (45-47). `<...>` placeholder check (19). |
| `scripts/create_venv.sh` | creates venv, prints nvidia-smi/nvcc, installs `-e` | adapt | `scripts/setup-venv.sh` | Drop NVIDIA/CUDA probes (33-44). |
| `scripts/preflight_check.sh` | wraps `llm_bench.cli preflight` | delete | none (replaced by `bench check`) | |
| `scripts/run_benchmark.sh` | wraps `llm_bench.cli run` | delete | none (replaced by `bench run`) | |
| `scripts/submit_cresco8.sh` | sbatch wrapper with hard-coded repo, logs, partition, node | delete | none (replaced by `slurm/run-cell.sbatch` + env file) | Environment-variable lessons (lines 56-98) move to `docs/engines/*.md`. §8. |
| `scripts/submit_cresco8_bf16_campaign.sh` | 10 workloads x 4 profiles sbatch loop | delete | none (replaced by `bench campaign`) | Old campaign script (brief §8 removal list). Submission-order lesson (lines 38-41) to docs. |
| `scripts/run_cresco8_bf16_flat_campaign.sh` | resumable serial campaign on one node via tmux+ssh (260 lines) | delete | none (idea: resumable skip-completed = `completed_cell`, lines 69-83) | Old campaign script. The ISA attestation block (122-162) is worth re-implementing in `bench check`. |
| `slurm/benchmark.sbatch` | job script with ISA masking + attestation, then `run_benchmark.sh` | adapt | `slurm/run-cell.sbatch` | Hard-coded `<redacted: cluster value; see the git-ignored env file>` paths (32, 59); `awk` parse of YAML (33-34). §8. |
| `src/llm_bench/__init__.py` | `__version__` from `sapienza-llm-bench` | adapt | `src/bench/__init__.py` | Distribution name change. |
| `src/llm_bench/api_client.py` | async OpenAI streaming text client | adapt (heavily) | `drivers/vllm_driver.py` (+ `src/bench/engines/vllm.py`) | Not token-ID, not per-token, not batch 1. §5. |
| `src/llm_bench/backends.py` | `VllmAdapter`, `LlamaCppAdapter` command builders + validators | adapt | `src/bench/engines/{base,vllm,llamacpp}.py` | §7. |
| `src/llm_bench/cli.py` | `validate`, `prepare-model`, `preflight`, `run`, `compare` | adapt | `src/bench/cli.py` | New subcommands: `prepare, build, plan, run, campaign, check`. `compare` goes (analysis is out of scope). Logger-name gotcha at lines 25-29. |
| `src/llm_bench/config.py` | config dataclasses + YAML loaders (schema "2.0") | adapt | `src/bench/config.py` | 776 lines, GPU/Docker/serving fields; rewrite for the engines/models/workloads/placements/campaigns split. Strict field checking (`_strict`, 191) is worth keeping. |
| `src/llm_bench/hardware.py` | lscpu flags, NUMA sysfs, Flat/Cache detection, symbolic binding | adapt | `src/bench/topology.py` | §2, §3. |
| `src/llm_bench/logging_config.py` | global logging, `LLM_BENCH_LOG_LEVEL` | adapt | `src/bench/logging.py` (name `bench`) | Logger namespace `llm_bench` (line 27) and env var name rename. |
| `src/llm_bench/measurements.py` | per-repetition `measurements.json` (schema 1.0) | delete | none (superseded by `requests.jsonl`) | Built on `results.NUMERIC_METRICS`. |
| `src/llm_bench/metadata.py` | run provenance (`metadata.json` schema 1.0): git, host, lscpu, binary/container identity, GPUs | adapt | `src/bench/store.py` (run.yaml) + `src/bench/topology.py` | GPU code (lines 93-165) and Docker go. §4. |
| `src/llm_bench/preparation.py` | HF snapshot + GGUF conversion + `artifact-manifest.json` | adapt | `src/bench/prepare.py` (not in the brief tree) + `scripts/prepare-models.sh` | §1. |
| `src/llm_bench/providers.py` | native/docker/apptainer command wrappers, numactl, env | adapt | `src/bench/engines/*.py` (+ small `src/bench/launch.py`) | Docker goes (lines 250-307). §3, §7. |
| `src/llm_bench/results.py` | schema 2.0 summary, parsers, normalization, two-run compare (1507 lines) | delete | none | Replaced by `store.py`, `metrics.py`, `checks.py`. Parts to port: `_percentile` idea (`api_client.py:15`), finite-JSON writer. |
| `src/llm_bench/runner.py` | lifecycle: offline and API runners, cleanup | adapt (small parts) | `src/bench/engines/base.py` (`_stop_process`, `_wait_ready`), `src/bench/campaign.py` | Process-group kill (88-101) and health wait (298-320) are reusable. The rest is replaced. |
| `src/llm_bench/telemetry.py` | psutil process, Docker, nvidia-smi, RAPL CSV sampler | adapt | `src/bench/monitor/process.py`, `monitor/rapl.py` | Drop Docker/NVIDIA (54-112, 146-168). §4. |
| `src/llm_bench/workloads.py` | deterministic text prompts by decode/encode fixpoint | adapt | `src/bench/workloads.py` | Produces text, not token IDs. The brief needs token-ID manifests with SHA-256. |
| `tests/test_cli.py` | 4 tests, logging flag | adapt | `tests/test_cli.py` | |
| `tests/test_config.py` | 16 tests | adapt (partly delete) | `tests/test_config.py` | Counts/doc-coupled tests (lines 20-76) removed with the profiles/workloads/docs: list them in INVENTORY (rule 8). |
| `tests/test_hardware.py` | 5 tests | adapt | `tests/test_topology.py` | Keep (rename imports). Add SNC4 fixture. |
| `tests/test_logging_config.py` | 11 tests | adapt | `tests/test_logging.py` | |
| `tests/test_measurements.py` | 3 tests | delete | none | Code intentionally removed. |
| `tests/test_modular_runtime.py` | 23 tests | adapt (split) | `tests/test_prepare.py`, `tests/test_engines.py`, `tests/test_monitor.py` | Keep preparation (469-650), provider/numactl (190-300), telemetry (451-466); drop API-client, Docker, parser tests. |
| `tests/test_results.py` | 19 tests | delete | none | Code (`results.py`) intentionally removed. |
| `tests/fixtures/raw_llamacpp_bench.json`, `raw_shared_harness.json`, `raw_vllm_throughput.json` | raw output fixtures | delete | none (fixtures for the new `requests.jsonl` are written new) | `raw_llamacpp_bench.json` can be kept as a `llama-bench` cross-check fixture. |

### Counts over the 73 tracked files

The "(missing)" row in the table is not a file and is not counted.

| verdict | n | files |
|---|---|---|
| keep | 2 | BRIEF.md, results/.gitkeep |
| history | 16 | README.md; 10 workloads; docs 01, 04, 05, 06; investigation |
| delete | 24 | banner; 11 profiles; 5 scripts; measurements.py, results.py; test_measurements.py, test_results.py; 3 fixtures |
| adapt | 31 | .gitignore; env example; 2 models; 2 profiles; docs 02, 03, README; pyproject; scripts `_common.sh`, `create_venv.sh`; `slurm/benchmark.sbatch`; 13 src files; 5 tests |
| total | 73 | 2 + 16 + 24 + 31 = 73 |

## 2. Findings (numbered as in the task, items 1-12; packaging and risks follow)

### 1. Model preparation into GGUF with provenance (`src/preparation.py`)

**Entry point.** `prepare_model(model, provider_name, variants, artifact_root, cache_root, local_files_only)` at `preparation.py:265`. CLI `prepare-model` at `cli.py:75`.

**Steps.**
1. Validate that the provider is in `{native, docker, apptainer}` (283-284), that variants are non-empty and known, and that the roots are absolute (293-296).
2. `_snapshot()` (39-72): `huggingface_hub.snapshot_download(repo_id, revision, cache_dir, local_files_only, token=os.environ.get("HF_TOKEN"), ignore_patterns=["original/*"])`.
   - The `ignore_patterns` comment (57-62) explains Meta's second consolidated checkpoint under `original/`. It makes a cached snapshot look incomplete since huggingface_hub 1.31.
   - Errors are logged and re-raised as `ConfigurationError` carrying only the exception type name (66-69). The token is never logged.
3. **Snapshot validation** (`_resolved_revision`, 75-78): the snapshot path must be `.../snapshots/<name>` with `len(name) >= 40`. Otherwise `ConfigurationError("...did not resolve to an immutable commit directory")` (302-305). That is the only check. There is no per-file hash of safetensors and no tokenizer hash.
4. If no GGUF variant is requested, a "snapshot only" manifest is written (309-333) with `tool_provenance: {"operation": "huggingface_snapshot_only"}` (vLLM variants).
5. GGUF conversion paths (86-100, 335-499):
   - F32/F16/BF16: `convert_hf_to_gguf.py <snapshot> --outfile ... --outtype f32|f16|bf16` straight from the snapshot (`_CONVERTER_OUTTYPE`, 86-90; `_conversion_command`, 121-134). BF16 is deliberately not derived from F16 (comment 81-85, test `tests/test_modular_runtime.py:560`).
   - **Q8_0, Q4_K_M and any quantization** (456-469): `llama-quantize <f16.gguf> <out> <TYPE>` from the **F16 base GGUF** (the `needs_f16_base` logic, 336-347). So Q8_0 is produced from F16, not directly from the BF16 snapshot. This differs from the brief's wording (§2.2: Q8_0 "from the pinned snapshot" is only stated for F32). A BF16 to F16 to Q8_0 route adds F16 rounding before quantization. Decision for an ADR.
   - **There is no F32 variant in any manifest** (`configs/models/*.yaml` define `bf16`, `f16`, `q8_0`, `q4_k_m` only), although `_CONVERTER_OUTTYPE` supports `float32`.
6. Atomic output: written to a `TemporaryDirectory` in `model_root` and then `Path.replace()` (387-489).
7. Reuse and safety:
   - `_reusable_record` (232-254) reuses an artifact only if `model_id` and `resolved_revision` match and the file SHA-256 equals the manifest.
   - `_assert_no_unproven_artifact` (257-262) refuses to overwrite an unproven file.
   - Records of untouched artifacts are carried forward (508-522).

**Provenance written**: `<artifact_root>/<model_key>/artifact-manifest.json`, `schema_version "1.0"` (525), fields:
- `created_at` (UTC, seconds);
- `model_key`, `model_id`, `requested_revision`, `resolved_revision`, `tokenizer_id`, `snapshot_path`;
- `provider`, `provider_image`;
- `tool_provenance`: `provider`, `image`, `image_digest` (from `@sha256:` or the file SHA-256), `converter {path, version = git rev-parse HEAD of the converter's directory, sha256}`, `quantizer {path, version = first line of "--version"}`. For container providers these are `{path, version: image string}` (368-385).
- `artifacts.<variant>`: `path`, `format`, `precision`, `quantization`, `size_bytes`, `sha256`, `reused`, `arguments` (list; the snapshot path is replaced by the literal `SOURCE_SNAPSHOT`).

**Not recorded**: converter and `gguf-py` versions inside containers (only the image string), python version, timings, per-file HF hashes, and the `llama-quantize` build commit (it records `--version` only).

**Consumers**:
- `backends.py:153-165` refuses a GGUF without a manifest record and checks the SHA-256, `model_id` and `resolved_revision`. It hashes the full GGUF at every `validate`, which is slow for 70B.
- `config.py:627-647` checks that the manifest revision equals the pinned `model_revision`.
- `runner.py:61-76` copies the manifest into each run as `model_artifact_provenance.json`.

**Gaps vs brief**:
- both shipped manifests have `model_revision: null` and `revision_policy: resolve-and-record` (`llama32_1b.yaml:5-6`, `llama31_8b.yaml:5-6`). The brief wants a pinned revision;
- no TinyLlama export or Q8_0 repack;
- no W8A8 checkpoint;
- no 70B.

### 2. ISA checks, Flat/Cache detection, NUMA/HBM discovery (`src/hardware.py`)

- **ISA check.**
  - `lscpu_values()` (97-119): `lscpu --json`, with a plain-text fallback. `cpu_flags()` (122-123) reads the `Flags` or `Features` field.
  - `CPU_ISA_REQUIREMENTS` (24-29): `avx2` requires `{avx, avx2}`, `avx512` requires `{avx512f}`, `amx` requires `{amx_tile}`.
  - `inspect_hardware()` (257-292) unions these with the profile's `cpu_features_required` and reports `cpu_features_{required,detected,missing}` and `cpu_isa_verified`. `validate_hardware()` (295-388) raises on a missing feature (306-322).
  - The check only proves that the CPU has the flag. It does not prove that the engine used AMX. The brief wants `EXE.AMX_BUSY`. No PMU code exists in the repo (`git grep -i perf_event|uncore|AMX_BUSY` finds nothing).
  - ISA-attested execution is done outside Python, in `slurm/benchmark.sbatch:54-85` (§7).
- **Flat/Cache detection** (`detect_xeon_max_hbm_mode`, 173-204):
  - requires the model name to match `Xeon(R)?.*CPU Max` (187-190);
  - any NUMA node with memory but no CPUs gives `"flat"` (194);
  - otherwise, if total memory <= `sockets * 96 GiB`, `"hbm_only"` (200). Constants: 64 GiB per socket in the comment (183, 197) and 96 GiB in the code (200);
  - otherwise `"cache"`.
  - `socket_count or 1` (196).
- **NUMA discovery** (`numa_nodes`, 143-163): reads `/sys/devices/system/node/node*/{cpulist,meminfo}`, with no `numactl`. The report puts the memory-only nodes in `hbm_numa_nodes` (only if mode is flat) and nodes that have CPUs in `ddr_numa_nodes` (290-291).
- **Hard-coded node ids / core counts (rule 5).** None of the Python code hard-codes node ids. The list below is exhaustive for the tracked tree.

| location | what |
|---|---|
| `src/hardware.py:183,197,200` | 64 GiB HBM/socket (comment) and 96 GiB/socket ceiling to classify `hbm_only` (capacity constants) |
| `src/hardware.py:360` | error-message example `'2,3' or '8-15'` (text only) |
| `configs/profiles/llamacpp_cpu_{amx,avx512}_hbm_{cache,flat}.yaml:17-18` | `thread_count: 112`, `thread_count_batch: 112` (4 files) |
| `configs/profiles/llamacpp_cpu{,_avx2,_avx512}.yaml:11-13` | `thread_count: 16`, `cpu_mask: "0xffff"` (3 files) |
| `configs/profiles/vllm_cpu_*.yaml:14-18` | `tensor_parallel_size: 2` (= 2 sockets), `vllm_cpu_kvcache_space_gib: 8`, `vllm_cpu_num_reserved_cpu: 1` (4 files) |
| `configs/profiles/llamacpp_*.yaml` | `parallel_slots: 8`, `port: 8080` (llama.cpp), `port: 8000` (vLLM) |
| `scripts/submit_cresco8.sh:26-27` | `CPUS_PER_TASK=112`, comment "112 cores and no SMT" |
| `docs/05_CPU_HBM_ROADMAP.md:69-70`, `docs/03_RUNNING_THE_BENCHMARKS.md:56` | 112 cores in prose |
| `tests/test_hardware.py:30-47,82-88`, `tests/test_modular_runtime.py:206,249` | test data: nodes 0-55, 56-111, HBM nodes 2,3 (acceptable fixtures) |

- **Does it handle SNC4? No, not explicitly.**
  - It only classifies a node as HBM if it has memory and no CPUs, and as DDR if it has CPUs. With SNC4 (8 DDR nodes with cores plus 8 CPU-less HBM nodes) both lists would be populated correctly.
  - But there is no **HBM-to-DDR-node or HBM-to-socket pairing** anywhere. `hbm_numa_nodes` is a flat list over all sockets. There is no `distance` read from `/sys/devices/system/node/node*/distance` and no socket id (`physical_package_id`) lookup.
  - SNC4 is not detected as a distinct mode. Only `lscpu "NUMA node(s)"` is recorded as a count (`metadata.py:404`).
  - Quadrant versus SNC4 therefore cannot be told apart, and per-rank (vLLM) or per-socket (1-socket placement) HBM selection cannot be derived.
- `_parse_node_spec` (207-225) parses numactl-style lists (`2,3`, `8-15`).
- **Not handled.** An HBM node on a Flat+SNC4 box that has memory but a core-less node that is not HBM (e.g. CXL or PMEM) would be misclassified as HBM. The brief does not require handling this.

### 3. Symbolic `hbm`/`ddr` binding resolved after allocation

- **Declaration.** Profile field `memory_binding` accepts `hbm`, `ddr` or an explicit node list (`config.py:98`, `docs/03:60-80`). Validation (`config.py:568-587`): CPU profiles need `memory_type` and `memory_mode`; flat mode with a single tier needs `memory_binding`.
- **Resolution** (`hardware.py:228-254`, `resolve_memory_binding(config, report=None)`):
  - tier not in `{hbm, ddr}`: returned verbatim;
  - `memory_mode != "flat"`: `ConfigurationError` (239-242);
  - with `report=None` it reads the live `numa_nodes()`: HBM means nodes **without** CPUs, DDR means nodes **with** CPUs (244-249). With a report it uses `report["hbm_numa_nodes"|"ddr_numa_nodes"]` (251);
  - returns the sorted comma-joined ids, e.g. `"2,3"`; empty gives an error (252-254).
- **When resolved: lazily, at command build time, on the execution node.**
  - `providers._memory_prefix()` (91-112) calls `resolve_memory_binding(config)` and builds `numactl --membind <nodes>` (bind) or `numactl --interleave <nodes|all>`. `memory_policy: interleave` applies. `bind` is the default when only a binding is set (98-99).
  - `DockerProvider.wrap` uses `--cpuset-mems <nodes>` (282-283).
  - `ApptainerProvider.wrap` puts the numactl prefix **outside** `apptainer exec` (363). `NativeProvider.wrap` also prefixes (246).
  - `validate_hardware()` (349-386) re-resolves, validates the explicit/resolved list against detected nodes, and for pure-HBM or pure-DDR `memory_type` rejects bindings not within the detected tier (373-384). `metadata.py:247` records `memory_binding_resolved`.
- **Limits** (relevant for brief §2.4/§6):
  - `hbm` resolves to **all** CPU-less nodes, i.e. both sockets' HBM. Combined with `numactl --membind` and no `--cpunodebind`, a "1 socket" treatment cannot be expressed. The profiles use interleave over both (2-socket by construction).
  - No post-load check that pages landed where requested. `docs/05_CPU_HBM_ROADMAP.md:60-64` states the placement is not proven.
  - For vLLM CPU, `numactl --membind` is outside the container and is overridden by vLLM's own rebinding (brief §3.3; in this repo's comments only `scripts/submit_cresco8.sh:75-95` discusses vLLM binding, and only OMP).

### 4. Telemetry and provenance records

**Telemetry** (`src/telemetry.py`; sampled in a daemon thread, one CSV per measured repetition):

| CSV column | source | unit | notes |
|---|---|---|---|
| `timestamp` | `datetime.now(timezone.utc).isoformat()` (260) | ISO-8601 UTC, wall clock | not monotonic; no CLOCK_REALTIME/monotonic pair |
| `cpu_utilization_percent` | psutil `cpu_percent(interval=None)` summed over the process and its children (45) | percent (can exceed 100) | `Process` objects kept between samples (24-52) after the bug in `docs/investigations/...:211-215`: all older CSVs have 0.0 |
| `rss_mib` | psutil `memory_info().rss` summed (46) | MiB | |
| `package_power_watts` | RAPL: sum of all `/sys/class/powercap/intel-rapl:*/energy_uj` / 1e6 -> J, differenced over elapsed monotonic time (115-122, 171-191) | W | **package domain only** (glob matches top-level `intel-rapl:N`, not `:N:M` sub-domains, so no DRAM). Both sockets are **summed into one number**. The first sample is `None`. A counter wrap gives `None` (187). No `max_energy_range_uj` handling. |
| `gpu_utilization_percent`, `memory_used_mib`, `power_draw_watts` | nvidia-smi | percent, MiB, W | to be deleted |

- Interval default `telemetry_interval_ms: 1000` from the workload (`config.py:408-410`; `fixed_*.yaml`). Docker stats variant at 54-74, 146-155 (delete).
- `telemetry_capabilities()` (269-285) reports flags for psutil, nvidia-smi, RAPL, docker, pcm/likwid. `memory_bandwidth_collection` is hard-coded `False` (284).
- A missing sensor gives `None` and an empty CSV cell. Aligns with the brief's "null + warning" rule, but no warning is emitted.
- **No perf/uncore, no per-node RSS, no phase markers, no idle baseline.**

**Provenance** (`src/metadata.py:236-458`, `metadata.json` schema "1.0"):
- identity: `run_id`, `timestamp`, `experiment_name`, `model_key`, `workload_key`, `benchmark_type`, `backend`, `backend_version`, `backend_profile`;
- execution: `execution_provider`, `container_image`, `container_image_digest` (`@sha256` or file sha256), `container_id`, `native_binary_version/path`, `runtime_environment_variable`;
- model: `model_id`, `model_revision`, `resolved_model_revision` (from the HF cache refs, 216-233), `tokenizer_id`, `resolved_tokenizer_revision`;
- software: `git_commit`, `git_dirty`, `slurm_job_id`, `hostname`, `software_versions {python, llm_bench, vllm, llamacpp, torch, pyyaml, nvidia_driver, cuda_runtime}`;
- hardware: `cpu_model`, `socket_count`, `numa_node_count`, `memory_capacity_gib`, the `numa_nodes/hbm_numa_nodes/ddr_numa_nodes` lists, `cpu_isa`, `cpu_features_*`, `cpu_isa_verified`, `memory_mode_{requested,detected,detection_method,verified}`, `memory_binding[_resolved]`, `memory_policy`, `load_mode`, `thread_count`, `cpu_mask`, `numa_policy`, `thread_affinity`, `process_count`, `batch_size`, `ubatch_size`, `parallel_slots`, vLLM CPU env fields;
- scope labels: `telemetry_scope`, `energy_scope`, `instrumentation_boundary`, `power_instrument` (`linux_rapl`, `nvidia_smi`), `power_scope`;
- `configuration_hashes` (SHA-256 of the model/workload/profile YAML), `warnings`.
- Missing from the brief's §7 `run.yaml`: compiler/flags/commit of the engine builds, environment variables actually passed (only the profile subset), the kernel and microcode, `numastat`, all perf data.

### 5. The streaming API client (`src/api_client.py`)

- `run_api_benchmark(config, workload_manifest, base_url, ...)` (36-203), `httpx.AsyncClient`, POST `/v1/completions` with `stream: true`, `stream_options.include_usage`, `ignore_eos`, `temperature`, `top_p`, `seed + index`, `max_tokens = output_length` (72-82). Auth header `Bearer llm-bench-local`.
- **Input is text** (`prompt["text"]`, line 74), so the server tokenizes. Not token IDs; violates brief §4.1.
- **Concurrency**: `asyncio.Semaphore(maximum_concurrency or 1)` and `request_rate` scheduling (53-65). All prompts via `asyncio.gather` (143). Brief says batch 1, no concurrency.
- **What it measures, per request** (111-141):
  - `ttft_ms` = first SSE event with non-empty `choices[0].text` minus request start (104-106, 122). An event with empty text (e.g. a split UTF-8 character) is not counted.
  - `content_times` are timestamps of **text chunks**, not tokens. `itl_ms` is only emitted when `len(content_times) == usage.completion_tokens` and tokens > 1 (117-121); otherwise `None`.
  - `tpot_ms = (finished - first_content) / (output_tokens - 1)`; `e2e_latency_ms`.
  - Token counts from the final `usage` event; `actual_*_tokens` can be `None`.
- **Clock**: `time.perf_counter()` only (56, 65, 104, 110). No `CLOCK_REALTIME` anchor, no ns resolution contract, no phase markers. Per-token timestamps are never stored in the output (only the intervals, in ms).
- Aggregates: mean/median/p95/p99 of TTFT/TPOT/ITL (`_summary`, 27-33), throughputs over the campaign duration, warnings if counts differ (190-202).
- Verdict: reuse the idea of SSE parsing and usage verification only. A new vLLM driver is required (brief §4.3 table, row vLLM). Whether the pinned release lets per-token timestamps be read in-process is for Phase 0 engine verification (not in this repo).

### 6. Results schema as written today

Per run directory `<RESULTS_ROOT>/<YYYY-MM-DD>/<YYYYmmddTHHMMSSZ>-<experiment_name>-<SLURM_JOB_ID|local>-<pid>/` (`runner.py:79-85`). `experiment_name` is `<model_key>-<workload_key>-<profile_name>-<variant>` (`config.py:659-661`). Files:

| file | writer | schema |
|---|---|---|
| `resolved_experiment.yaml` | `runner.py:557` | resolved `ExperimentConfig` + `configuration_hashes` |
| `metadata.json` | `metadata.py` | "1.0" (see §4) |
| `model_artifact_provenance.json` | `runner.py:574` | copy of `artifact-manifest.json` |
| `workload_manifest.json` | `workloads.py` | "1.0": `model_id`, `model_revision`, `tokenizer_id`, `workload_key`, `seed`, `input_length`, `output_length`, `prompts[] {index, text, token_count, token_ids_sha256}`, `sha256`. Offline: `kind: backend_native_shape` (116-133) |
| `raw_backend_output[.repetition-NNN].json` (+ `.log`, `.telemetry.csv`) | offline runner | llama-bench JSON on stdout, or vLLM `--output-json` |
| `raw_harness_output[.repetition-NNN].json`, `resource_telemetry[.repetition-NNN].csv`, `server.log`, `warmup/` | API runner | client JSON (`api_client.py:162-189`) |
| `measurements.json` | `measurements.py` | "1.0": `records[] {repetition, status, raw_output_file, telemetry_file, metrics{...}, warnings}` |
| `summary.json` | `results.py` | **"2.0"** (`results.py:20`); `SUMMARY_FIELDS` (24-196): identity and hardware copies of the metadata, `status`, `error`, `warnings`, and aggregates (mean over repetitions, max for peak memory, sum for counts). `NUMERIC_METRICS` (199-232): `duration_seconds`, `model_load_time_seconds`, throughput (`request_`, `input_`, `output_`, `total_`, `prefill_`, `decode_`), `{mean,median,p95,p99}_{ttft,tpot,itl}_ms`, `mean/p95_e2e_latency_ms`, `peak_{gpu,cpu}_memory_mib`, `average_{gpu,cpu}_utilization_percent`, `average_{gpu,cpu}_power_watts`, `energy_joules`, `energy_per_{request,output_token}_joules`, `measured_memory_bandwidth_gbps`, `memory_bandwidth_utilization_percent` |

- Version strings today: config "2.0" (`config.py:27`), summary "2.0", metadata "1.0", measurements "1.0", workload manifest "1.0", artifact manifest "1.0", raw harness "1.0".
- **`schema 3.0` mentioned in the project memory does not exist in this tree** (`git grep "3\.0"` finds no schema; see §13).
- Offline llama.cpp metrics are parsed from `avg_ns/samples_ns` as one aggregated timing for `-pg`, so prefill and decode are **not separable** (`results.py:686-732`). `successful_requests` for llama-bench is a sample count (`results.py:735-757`).
- Repetitions are aggregated by arithmetic mean (`results.py:957+`), with no median/min/max/CV, unlike brief §4.4.
- No `index.csv`, no `requests.jsonl`, no per-token traces, no `perf/`, no `power.csv.gz`, no `placement.json`.
- Run status is `completed|failed` only. No `invalid` and no validity checks (`checks.py`). A comparison tool (`compare_summaries`, `check_compatibility`, `results.py:1256+`, ~250 lines) is the analysis the brief puts out of scope.

### 7. Engines/backends abstraction and launch code

**Abstraction.** `BackendAdapter` Protocol (`backends.py:13-22`): `validate`, `offline_command`, `server_command`, `health_url`. Registry `BACKEND_REGISTRY` (246-249): `vllm`, `llamacpp`. Provider Protocol `CommandProvider` (`providers.py:48-60`) with `native`, `docker`, `apptainer` (`PROVIDER_REGISTRY`, 399-403). `SourceBuildProvider` is a reserved stub (366-384). Runners: `smoke|serving` map to `ApiBenchmarkRunner`, `offline` to `OfflineBenchmarkRunner` (`runner.py:444-448`).

**vLLM command lines**
- offline `vllm bench throughput --model --tokenizer --dataset-name random --num-prompts N --random-input-len --random-output-len --dtype --tensor-parallel-size --seed --output-json [--revision] [--gpu-memory-utilization] [--max-model-len]` (`backends.py:68-100`);
- server `vllm serve <model_id> --served-model-name --host --port --dtype --tensor-parallel-size --generation-config vllm [...]` (102-127);
- validations: quantization must be `None`; the CPU AMX path requires `dtype bfloat16` (31-38); snapshot must exist locally (`local_files_only=True`, 44-65);
- profile env injected for CPU: `VLLM_CPU_KVCACHE_SPACE`, `VLLM_CPU_OMP_THREADS_BIND`, `VLLM_CPU_NUM_OF_RESERVED_CPU` (`providers.py:74-82`), through `env` for native (241-245) or `--env` for containers.

**llama.cpp command lines**
- offline `llama-bench -m <gguf> -t N [-lm mode] [--cpu-mask] [--numa] [-ngl] [-b] [-ub] -p 0 -n 0 -r 1 -o json -pg IN,OUT` (`backends.py:191-212`, comment 193-196: `-p`/`-n` zeroed because llama-bench keeps built-in pp512/tg128 otherwise);
- server `llama-server --model --ctx-size <max_model_len> -t -tb -lm ... --host --port --alias --metrics --ignore-eos [--parallel]` (214-234). `--ctx-size 131072` is shared by the `--parallel 8` slots;
- `-lm`/`--load-mode` is emitted at `backends.py:176-177`. Whether the pinned build supports it was observed only through the investigation (build `b-df03399b`); not verified against upstream here.
- `number_of_prompts` is **not** used by the llama.cpp offline command. The text at `docs/03:176-179` ("becomes the native llama-bench repetition count") is stale.

**Containers**
- Apptainer: `apptainer|singularity exec --cleanenv [--nv] [--env LD_LIBRARY_PATH=/app for llama.cpp] --env K=V --bind src:dst:ro|rw <image> <cmd>`; numactl prefix **outside** (`providers.py:337-363`).
- Image refs: `docker://...@sha256:<64 hex>` required to be digest-pinned, or an existing `.sif` path (319-330).
- llama.cpp executables are remapped to `/app/<tool>` (147-155).
- Mounts: run directory rw, artifact root and HF cache ro (`_mounts`, 391-396).
- Docker: `docker run --rm --name --cpuset-mems --gpus --env --mount ... --entrypoint` (`providers.py:250-307`, delete).
- Environment allowlist (`_ENVIRONMENT_ALLOWLIST`, 19-29): `CUDA_VISIBLE_DEVICES`, `HF_HOME`, `HF_HUB_CACHE`, `NCCL_DEBUG`, `NCCL_SOCKET_IFNAME`, `OMP_NUM_THREADS`, `OMP_PLACES`, `OMP_PROC_BIND`, `TRANSFORMERS_CACHE`.
- Runtime variable naming (`providers.py:115-144`): llama.cpp `LLAMA_CPP_{AVX2|AVX512|AMX}_{BIN_DIR|DOCKER_IMAGE|APPTAINER_IMAGE}` (or generic `LLAMA_CPP_*` for `auto`); vLLM `VLLM_CPU_{BIN|DOCKER_IMAGE|APPTAINER_IMAGE}` and `VLLM_{...}` for GPU. `LLAMA_CPP_CONVERT_SCRIPT`, `LLAMA_CPP_QUANTIZE_BIN`, `MODEL_CACHE_DIR`, `MODEL_ARTIFACT_ROOT`, `RESULTS_ROOT`, `LLM_BENCH_{HOST,PORT,STARTUP_TIMEOUT_SECONDS,LOG_LEVEL}` (`configs/cluster/sapienza.example.env`).

**Environment set by the wrappers (all outside Python)**
- `APPTAINERENV_HF_HUB_OFFLINE=1` (`submit_cresco8.sh:72`; reason in 59-61);
- llama.cpp only: `OMP_PROC_BIND=close`, `OMP_PLACES=cores` (97);
- vLLM: **never** set `OMP_PROC_BIND/OMP_PLACES` (74-95: collapses the process mask to 1 CPU; measured `[1,0]` cores per rank vs `[56,56]`), and `APPTAINERENV_VLLM_USE_V2_MODEL_RUNNER=0` (95; reason 90-94: Triton CPU ABI mismatch in the "v0.29.0 vLLM CPU image");
- ISA masking (see below).

**ISA masking mechanism**
- `slurm/benchmark.sbatch:36-52`: for `cpu_isa: avx512` (read with `awk` from the profile YAML),
  - llama.cpp: `APPTAINER_BIND=<shim>/empty.so:/app/libggml-cpu-sapphirerapids.so,<shim>/empty.so:/app/libggml-cpu-zen4.so`. This leaves the `cooperlake` variant, with AVX-512 and BF16 but no AMX;
  - vLLM: `APPTAINER_BIND=<shim>:/opt/isa-shim`, `APPTAINERENV_PYTHONPATH=/opt/isa-shim` (a `sitecustomize` shim reports AMX absent) and `APPTAINERENV_ONEDNN_MAX_CPU_ISA=AVX512_CORE_BF16`.
- The shim files are not tracked in this repo (they live at `<redacted: cluster value; see the git-ignored env file>`).
- Attestation (54-85): runs `llama-bench -h | grep -m1 load_backend`, or a vLLM python probe printing `torch.cpu._is_amx_tile_supported()`, `_is_avx512_bf16_supported()` and `check_cpu_sgl_kernel(...)`, plus oneDNN verbose lines. Output goes to `ISA attestation` log.
- Whether the brief wants this is open: §2.3 asks AMX builds, with AMX proven by `EXE.AMX_BUSY`.

**Lifecycle** (`runner.py`): `_stop_process` kills the process group (`os.killpg`, SIGTERM then SIGKILL, 88-101). `_wait_ready` polls `/health` up to `LLM_BENCH_STARTUP_TIMEOUT_SECONDS` (default 600, 298-320). `_check_model_identity` queries `/v1/models` (322-338). `model_load_time_seconds` = server-ready time (365). No prewarm.

### 8. Slurm and campaign scripts: every cluster-specific value (must move to a git-ignored env file)

| file:line | value |
|---|---|
| `scripts/submit_cresco8.sh:12` | `REPO=<redacted: cluster value; see the git-ignored env file>` |
| `scripts/submit_cresco8.sh:13` | `CONFIG=${REPO}/configs/cluster/cresco8.env` |
| `scripts/submit_cresco8.sh:14` | `LOGS=<redacted: cluster value; see the git-ignored env file>` |
| `scripts/submit_cresco8.sh:20` | `PARTITION=<redacted: cluster value; see the git-ignored env file>` |
| `scripts/submit_cresco8.sh:21` | `NODELIST=<redacted: cluster value; see the git-ignored env file>` |
| `scripts/submit_cresco8.sh:22` | `TIME_LIMIT=01:00:00` |
| `scripts/submit_cresco8.sh:27` | `CPUS_PER_TASK=112` |
| `scripts/submit_cresco8.sh:114` | `--account=<redacted: cluster value; see the git-ignored env file>` |
| `scripts/submit_cresco8.sh:115-116` | `--nodelist`, `--nodes=1 --ntasks=1 --cpus-per-task --exclusive` |
| `scripts/submit_cresco8.sh:9-10` (comment) | partitions: `<redacted: cluster value; see the git-ignored env file>` holds `<redacted: cluster value; see the git-ignored env file>` (1 h); `<redacted: cluster value; see the git-ignored env file>` holds `<redacted: cluster value; see the git-ignored env file>` (1 day) |
| `scripts/submit_cresco8.sh:23-26` (comment) | Slurm gives 1 CPU unless `--cpus-per-task`; `--exclusive` does not change it |
| `scripts/submit_cresco8_bf16_campaign.sh:11-16` | `REPO` (same AFS path), `CAMPAIGN=<redacted: cluster value; see the git-ignored env file>`, `PARTITION=<redacted: cluster value; see the git-ignored env file>`, `NODELIST="<redacted: cluster value; see the git-ignored env file>"`; comment "<redacted: cluster value; see the git-ignored env file> has been DOWN since 2026-09-10; <redacted: cluster value; see the git-ignored env file> are the one-hour debug pair" |
| `scripts/submit_cresco8_bf16_campaign.sh:38-53` | QOS caps this user at 5 nodes; walltimes 06:00:00 to 23:00:00 per workload; shortest-first order |
| `scripts/run_cresco8_bf16_flat_campaign.sh:10` | `configs/cluster/cresco8.env` |
| `scripts/run_cresco8_bf16_flat_campaign.sh:19-23` | required env: `BF16_FLAT_STAGE_REPO`, `BF16_FLAT_CAMPAIGN`, `BF16_FLAT_LOG_ROOT`, `BF16_FLAT_NODE`, `BF16_FLAT_ISA_SHIM` |
| `scripts/run_cresco8_bf16_flat_campaign.sh:31,235-256` | tmux session `llm-bf16-flat`; `ssh <node>`; rsync staging; comment "x001 -> <redacted: cluster value; see the git-ignored env file>", AFS-token reliance (252-254) |
| `slurm/benchmark.sbatch:32` | `ISA_SHIM=<redacted: cluster value; see the git-ignored env file>` |
| `slurm/benchmark.sbatch:59` | `ATTEST=${LLM_BENCH_ISA_ATTESTATION:-<redacted: cluster value; see the git-ignored env file>}` |
| `slurm/benchmark.sbatch:17-22` | env inputs `BENCH_CONFIG`, `MODEL_CONFIG`, `WORKLOAD_CONFIG`, `PROFILE_CONFIG`, `BENCH_PROVIDER`, `MODEL_VARIANT`, `BENCH_REPO_ROOT` |
| `configs/profiles/llamacpp_cpu_*_hbm_cache.yaml:22` (comment) | "Measured on <redacted: cluster value; see the git-ignored env file>" |
| `docs/investigations/llamacpp-placement-instability.md:46-47,242-249` | `<redacted: cluster value; see the git-ignored env file>`, container `<redacted: cluster value; see the git-ignored env file>`, jobs 5026480/5026483/5026753-5026776, node `<redacted: cluster value; see the git-ignored env file>` |
| `docs/03:44-48,73`, `docs/05:69-71` | `<redacted: cluster value; see the git-ignored env file>` (cache), `<redacted: cluster value; see the git-ignored env file>` (flat), `BF16_FLAT_*` |

Generic `slurm/benchmark.sbatch` has **no** `#SBATCH` directives (the sbatch options are passed by the submit scripts, and `sapienza.example.env` says "Slurm values are deliberately blank", lines 53-58). `SLURM_PARTITION/ACCOUNT/QOS/GPU_REQUEST/TIME_LIMIT` in the env example are never read by any script (`git grep SLURM_PARTITION` finds only the example and docs).

### 9. Tests

- **Interpreter.** No `.venv` exists in this checkout (`ls -d .venv` fails). `python` (pyenv shim) and `python3` (Homebrew 3.14.2) lack pytest. `/Users/lucian/.pyenv/versions/3.10.13/envs/.env` lacks pytest. A usable interpreter with pytest, PyYAML, httpx and psutil is `/Users/lucian/University/hw-bench/.venv/bin/python` (Python 3.14.2). `huggingface_hub` and `transformers` are **not** installed there, and the tests pass without them because those imports are lazy and mocked.
- **Exact command** (run from the repo root; bytecode and the pytest cache were disabled so nothing is written to the repo):

```
cd /Users/lucian/University/benchmark && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /Users/lucian/University/hw-bench/.venv/bin/python -m pytest -q -p no:cacheprovider
```

- **Result: `84 passed in 0.42s`** (81 test functions; a few parametrized). `git status` afterwards showed only untracked `docs/refactor/{LOG,STATUS}.md` created by the manager, nothing from the test run.
- **Coverage by file**

| file | tests | covers |
|---|---|---|
| `tests/test_cli.py` | 4 | `--log-level` parsing/position/validation, `llm_bench.cli` logger hierarchy |
| `tests/test_config.py` | 16 | shipped manifests x workloads x profiles compose (asserts 2/10/13 counts, line 41), literature shapes (49-68), docs/06 mentions every workload (71-76), CPU/ISA/HBM profile fields, vLLM profile validation, flat single-tier requires binding, DDR tier selection, quantized variants llama.cpp-only, legacy YAML rejected, strict unknown field, serving workload rate, GPU-offload on CPU rejected, `max_model_len` fit |
| `tests/test_hardware.py` | 5 | Xeon Max flat (memory-only nodes) and cache detection, requested-vs-detected evidence, symbolic hbm to "2,3" from a report, HBM-mode mismatch rejection |
| `tests/test_logging_config.py` | 11 | log level resolution/env/idempotence/formatters |
| `tests/test_measurements.py` | 3 | repetition aggregation, missing repetition, generic raw output |
| `tests/test_modular_runtime.py` | 23 | command builders, `-lm` reaches both entry points, native/Apptainer/Docker wrapping, numactl membind/interleave, image digest pinning, deterministic text workload manifest, shared client SSE normalization and malformed SSE, llama-bench parser, telemetry collectors, **preparation provenance/BF16/untouched artifact retention** (469-650), dry-run, mocked end-to-end runner writing schema 2.0 |
| `tests/test_results.py` | 19 | summary serialization, aggregation, status rules, comparison compatibility |
| `tests/fixtures/*.json` | (3) | raw llama-bench, vLLM throughput, shared harness |

- **Helpers**: none in this tree. There is no `tests/helpers.py`, no `fake_vllm_server.py` and no `conftest.py`. (`git ls-files tests`.) The earlier session's notes describe a different branch.
- **Rule 8 impact**: deleting `profiles/`, `workloads/`, `docs/06` and `results.py` removes the premises of `test_config.py:20-76`, `test_results.py`, `test_measurements.py` and parts of `test_modular_runtime.py`. They must be listed in `INVENTORY.md` when removed. The keep-worthy tests are hardware (5), preparation (4), numactl/provider (about 6), logging (11+4), telemetry (1).

### 10. Docs

| doc | summary | still valid for the three-engine CPU benchmark? |
|---|---|---|
| `docs/README.md` | index of 01-06 and writing style ("never invent partition names, module names...", lines 23-26) | style rule valid; index obsolete |
| `01_CLUSTER_PREREQUISITES.md` | discover Slurm/GPU/modules/Python/CUDA/quota/network on "an empty Sapienza account"; Step 3a CPU/NUMA/HBM (112-130) | only Step 3a (`lscpu`, `numactl --hardware`, "NUMA numbers depend on firmware and SNC, never copy them") |
| `02_ENVIRONMENT_AND_MODEL_SETUP.md` | venv, native/Docker/Apptainer provider variables, HF gated access, GGUF preparation, preflight | llama.cpp build variables, ISA-specific builds ("the AVX-512 build must have AMX disabled", 40-49), GGUF manifest description (143-151); Docker/GPU obsolete |
| `03_RUNNING_THE_BENCHMARKS.md` | composition model, profiles list, flat binding contract, logging, fixed workloads table, Slurm submission, result dir, comparison rules | flat-binding contract (44-58), logging (104-121); the rest obsolete; stale statement on `number_of_prompts` (176-179, see §7) |
| `04_METRICS_AND_RESULTS.md` | schema 2.0, shared API versus backend-native, telemetry scope, provenance list, comparison validity | superseded by brief §4/§7; telemetry-scope wording and "null with warning" principle carry over |
| `05_CPU_HBM_ROADMAP.md` | what is implemented, CPU-DDR then CPU-HBM campaign plan, platform facts (112 cores, flags, <redacted: cluster value; see the git-ignored env file> flat / <redacted: cluster value; see the git-ignored env file> cache) | platform facts (69-76) and "placement is part of the experiment" paragraph; plan obsolete; it admits no page-residency or bandwidth proof (60-64) |
| `06_LITERATURE_RESULTS.md` | published per-shape numbers (Shen, Na, FlexGen, Kurt, THInfer, Fang) with caveats | history (brief §5.2). The shape sources may feed `docs/workloads.md` citations |
| `investigations/llamacpp-placement-instability.md` | see below | placement conclusions valid for llama.cpp, with the OpenMP caveat below |
| `refactor/BRIEF.md` | the brief | normative |

**`llamacpp-placement-instability.md`, summary** (read in full, 249 lines)
- **Problem.** On CRESCO8 Xeon Max HBM nodes, same llama.cpp config/model/node/container/threads gave 20x launch-to-launch variation (AVX-512 11.9 to 244.3 tok/s, CV 125 %) (lines 12-20).
- **Correction** (22-38): repetitions were already separate launches. A job stuck in the pathological mode was precise but wrong.
- **Cause 1: first-touch NUMA placement.** The AMX path repacks weights into a fresh AMX buffer, done mostly by one thread. The whole model lands on one socket, a different one each launch (node-0 share 0.02 to 0.99, lines 60-81). Unpinned libgomp threads migrate across sockets.
- **Cause 2: mmap of the GGUF from Lustre.** Compute threads page-fault against a network filesystem. Allocated pages predict decode (54.5 to 1.7 tok/s as pages allocated 1.2 to 3.3 M, lines 83-102). `-lm none` collapses the spread: AVX-512 decode 16.7 tok/s at CV 119 % to 57.8 at CV 2.0 %.
- **Treatment matrix** (104-139): 358 launches, 112 threads, 1B F16, first launch of each treatment dropped. `--numa distribute` costs 148 s wall per launch versus 12 s and was rejected. `-lm dio` is a viable alternative to `-lm none` with 8x fewer pages.
- **The three settings adopted (both in `memory_policy`/`load_mode` of the profiles and in `submit_cresco8.sh`, lines 197-215 of the doc):**
  1. `numactl --interleave` across the nodes (profile `memory_policy: interleave`; `providers.py:104-107`);
  2. OpenMP pinning `OMP_PROC_BIND=close`, `OMP_PLACES=cores` (llama.cpp only);
  3. `-lm none` (`load_mode: none`, read weights into anonymous memory).
- **Result.** CV across 10 launches: AMX pp512 3.4 %, tg32 3.6 %, harness-shape 3.3 %. AVX-512 1.9 %, 2.2 %, 2.6 %. Throughput up 1.6 to 3.5x. Command rendered at lines 217-224.
- **Consequence** (141-166): the AMX versus AVX-512 ISA ordering **inverts** once placement is controlled. AVX-512 prefill 1980.5 versus AMX 1083.2 tok/s (non-AMX 1.83x faster on F16); decode AMX 81.8 versus 63.9. The 7.0x AMX-prefill figure "must not be published". The mechanism hypothesis (AMX keeps two copies of the weights) is stated as a hypothesis.
- **Open items** (180-195): thread sweep not re-run; ISA inversion unconfirmed on quantized/larger models; flat mode blocked (`<redacted: cluster value; see the git-ignored env file>` down); serving path unverified; `numa_policy: null` makes `check_compatibility` report `partial`.
- **Doc defects.**
  - It cites `runner.py:232` (line 29), while the offline `run` is at `runner.py:235` today.
  - It says the telemetry CSVs historically contain `cpu_utilization_percent = 0.0` (211-215).
  - Its lesson 1 (interleave) is **in tension with brief §6.1** (`numactl --cpunodebind=... --membind=...` for 1 socket, interleave across the two targets for 2 sockets). Membind-to-one-node was not one of the measured treatments, so the brief's 1-socket design is new and unmeasured.
  - Lesson 2 (`OMP_*`) only matters if llama.cpp is built with OpenMP. The brief notes the earlier TinyLlama.c-side work used `GGML_OPENMP=OFF` (§6.1). The environment vars would then be no-ops, so this needs a decision.

### 11. Items for deletion (GPU/CUDA, Docker, shared-API batch, banner/badges)

| item | location | reason |
|---|---|---|
| GPU/CUDA profiles | `configs/profiles/llamacpp_cuda.yaml`, `vllm_gpu.yaml` | GPU out of scope (brief §1.2) |
| GPU code | `config.py` fields `gpu_memory_utilization`, `gpu_layers`, `hardware_type in {gpu,hybrid}` (lines 85-90,102,459,555-566,597-598); `metadata.py:93-165,249-262,351`; `telemetry.py:77-112,158-168,240-241`; `providers.py:284-291,350-351`; `backends.py:96-97,123-124,182-184`; `results.py` GPU fields; `scripts/create_venv.sh:33-44`; env example CUDA/GPU vars (lines 8,26,57) | no GPU |
| Docker | `providers.py:250-307` (`DockerProvider`), `runner.py:104-136` (`_remove_container`, `_container_id`), `telemetry.py:54-74,146-155`, `metadata.py:310-317`, `config.py:17 PROVIDERS`, env example `*_DOCKER_IMAGE`, `docs/02:60-78`, README badge | brief §8: keep Apptainer only |
| Shared-API batch workloads | `config.py:15 BENCHMARK_TYPES = (smoke, offline, serving)`, `request_rate`, `maximum_concurrency`; `api_client.py` semaphore/rate scheduling; `runner.py:294-441` serving path; `workloads.py` text prompts | brief: no concurrency, token IDs |
| `fixed_*` workloads | 10 YAMLs, docs/06 | brief §5.2 -> history |
| Old campaign scripts | `scripts/submit_cresco8_bf16_campaign.sh`, `run_cresco8_bf16_flat_campaign.sh`, `submit_cresco8.sh` | brief §8 |
| Banner and badges | `assets/banner.svg`, README lines 1-21 (python/vLLM/llama.cpp/Slurm/Docker/Apptainer badges, "status active", "license proprietary", "contributions welcome") | do not describe the new project |
| Cache-mode profiles and ISA-pinned variants | 7 profile YAMLs | not in the brief matrix |
| Comparison engine | `results.py:1215-1507` (`check_compatibility`, `compare_*`), CLI `compare` | analysis is a separate repo (brief §1.2) |
| Dead env vars | `SLURM_PARTITION/ACCOUNT/QOS/GPU_REQUEST/TIME_LIMIT` (never read) | unused |

### 12. `.gitignore` and `configs/cluster/` staleness

- `.gitignore:13-14`: `configs/cluster/*.env` plus `!configs/cluster/sapienza.example.env`. After the rename to `cresco8.example.env`, the file would be ignored by `*.env`. **A negation `!configs/cluster/*.example.env` is required.**
- `.gitignore:29-30`: `results/*` + `!results/.gitkeep` blocks committing results (brief §7). It must become `results/_local/`.
- `.gitignore:20-23`: `models/` plus `!configs/models/` + `!configs/models/*.yaml`. Not wrong, but the bare `models/` rule matches any directory named `models`.
- `.gitignore:5`: `build/` ignores directories only, so `scripts/build-*.sh` are unaffected.
- `.gitignore`: add `results/_local/`, perhaps `*.csv.gz` if LFS is rejected (ADR), `/drivers/**/build/` for the C builds.
- Stale or wrong-cluster references in tracked files: `configs/cluster/sapienza.example.env` (name, lines 1-2), `README.md:57-69,111-130`, `docs/01:3,193`, `docs/02:11-13`, `docs/03:118,185,199`, `.gitignore:14`, `pyproject.toml:6` and `src/__init__.py:6` (`sapienza-llm-bench`). The real cluster is CRESCO8 and the private file is `configs/cluster/cresco8.env`. Nothing tracked names `cresco8.example.env`. The scripts require `cresco8.env` and its `BF16_FLAT_*` variables, which no tracked template documents.
- The env example holds GPU/CUDA paths, Docker image variables, `LLAMA_CPP_{AVX2,AVX512,AMX}_*`, and Slurm placeholders that nothing consumes.
- The AFS note: `scripts/run_cresco8_bf16_flat_campaign.sh:252-254` says the cluster Python install needs an AFS token. Cluster notes (gateway menu, AFS) live in the user's private memory, not in the repo, and must not be added to the repo.

## 3. Current packaging and what must change (pyproject)

- Today (`pyproject.toml`): setuptools >= 68; name `sapienza-llm-bench` 0.1.0; description "Composable vLLM and llama.cpp inference benchmarks for GPU and CPU studies" (line 8); `requires-python >= 3.10` (10); dependencies `PyYAML>=6.0`, `httpx>=0.27`, `huggingface-hub>=0.27`, `psutil>=5.9`, `transformers>=4.45` (11-17); extras `dev = [pytest, ruff]`; entry point `llm-bench = "llm_bench.cli:main"` (26); `packages.find where=["src"]`; pytest `testpaths=["tests"]`; ruff line length 100, target py310, select `E,F,I,UP,B`.
- To become `src/bench` with a `bench` CLI:
  1. `name = "bench"` (or `three-engine-bench`; an ADR on the dist name), description "Single-request CPU inference benchmark: llama.cpp, vLLM, TinyLlama.c".
  2. `[project.scripts] bench = "bench.cli:main"`. Subcommands `prepare · build · plan · run · campaign · check`.
  3. Move `src/llm_bench` to `src/bench` (setuptools `where=["src"]` already finds it). Update `src/__init__.py:6` `version("...")`. Rename logger namespace `llm_bench` to `bench` (`logging_config.py:27`, `cli.py:29`) and env var `LLM_BENCH_LOG_LEVEL` to `BENCH_LOG_LEVEL`.
  4. Dependencies: drop `httpx` unless the vLLM server fallback is chosen (ADR); keep `PyYAML`, `psutil`, `huggingface-hub`; `transformers` only if tokenization is done in Python (brief wants token-ID manifests, so likely needs `tokenizers` or `transformers`). The vLLM/llama.cpp engines are not pip dependencies. Python version: tests ran on 3.14.2; cluster Python is unknown to this inventory (see `PYTHON_EXECUTABLE` placeholder).
  5. `tool.ruff` section: unchanged. Add `tool.pytest.ini_options.pythonpath = ["src"]` so `PYTHONPATH=src` is not needed (the tree has no editable install in the local interpreter; current tests need `PYTHONPATH=src`).
  6. Add package data for `drivers/`? (C/C++ are built by scripts; no Python packaging needed.)

## 4. Risks and contradictions with the brief

1. **§3.1 "shared streaming API client".** It exists but is a concurrent, text-prompt, chunk-timestamp client with `perf_counter` only (§5). It cannot give token-ID input, per-token timestamps, an ns monotonic clock, or a `CLOCK_REALTIME` anchor. Treat it as not reusable for the measurement path; only the SSE parsing and the usage cross-check are reusable.
2. **§3.1 "Xeon Max Flat/Cache detection ... symbolic hbm/ddr binding".** Present and tested, but:
   - the symbolic tier returns **all** HBM nodes over both sockets, so there are no 1-socket treatments (`hbm-1s`, `ddr-1s`);
   - no HBM-to-DDR-node or socket pairing, and SNC4 is not detected (§2, §3);
   - no `--cpunodebind`;
   - no placement proof (`numastat`/`numa_maps`).
   `topology.py` is mostly new work on top of the existing sysfs reader.
3. **§6.1 versus the repo's investigation.** The measured fix was `numactl --interleave` + `OMP_PROC_BIND/PLACES` + `-lm none`, over all HBM nodes with 112 threads. The brief prescribes `--cpunodebind` + `--membind` (1 socket) and `--no-mmap`. Not measured here. `-lm none` and `--no-mmap` are the same intent (anonymous memory), but the flag spelling was only exercised through the pinned container build.
4. **§2.2 Q8_0.** The repo makes Q8_0 by `llama-quantize` from the **F16** GGUF (`preparation.py:456-469`), not by `convert_hf_to_gguf.py --outtype q8_0` from the snapshot. The TinyLlama.c repack must read the GGUF actually produced, so this choice matters for numerical identity across engines. Record in an ADR. There is also **no F32 variant** in the manifests.
5. **§2.1 pinned revisions.** Both manifests have `model_revision: null` (`resolve-and-record`). No 70B. The NousResearch mirror revision `d50656ee...` in the brief is not in this repo (`git grep d50656ee` is empty; only the brief names it).
6. **§3.1 "provenance records" and §7 schema.** They exist in schema "2.0"/"1.0" shapes unrelated to §7 (no `requests.jsonl`, `run.yaml`, `index.csv`, `perf/`, `power.csv.gz`, `placement.json`). Schema 2.0 loses per-repetition and per-token detail; llama-bench aggregation hides the prefill/decode split.
7. **§3.1 "Slurm and campaign scripts".** They are specific to CRESCO8 and the user's AFS/Lustre paths, with the hard-coded values in §8. They are not reusable as is; the reusable ideas are resumable skip-if-completed (`run_cresco8_bf16_flat_campaign.sh:69-83`), shortest-first submission under the 5-node QOS cap, and ISA attestation.
8. **§2.3/§4.5 "AMX proven".** The only attestation in the repo is a CPU flag check plus the loader/oneDNN probe (`slurm/benchmark.sbatch:54-85`). No PMU code at all. `EXE.AMX_BUSY`, RAPL DRAM domain, uncore CAS and UPI counters all need new code (`monitor/perf.py`).
9. **RAPL.** The existing sampler sums both sockets into one package power and drops the DRAM subdomain (§4). The brief needs package + DRAM energy per socket with wrap handling.
10. **§8 target tree has no module for `prepare` and `build`.** `cli.py` lists `prepare · build` but the tree has no `prepare.py`/`build.py`; only `scripts/*.sh`. The preparation logic here (~550 lines) deserves `src/bench/prepare.py`. ADR/tree amendment needed.
11. **§8 `configs/cluster/cresco8.example.env`.** The `.gitignore` negation must change or the file is silently ignored (§12).
12. **§5.2 and `fixed_30000_10000`.** It is the only fixed workload that is already single-request. It is a candidate (30000/10000) for a `long-prompt` or `depth` use if wanted. Also docs/03 claims `number_of_prompts` becomes the llama-bench repetition count (`docs/03:176-179`), but `backends.py:191-212` ignores it; for vLLM it is `--num-prompts` (so batched).
13. **vLLM version facts embedded in comments.** "vLLM 0.29.0", "V2 CPU model runner incompatible with the bundled Triton CPU backend", "OMP_PROC_BIND collapses vLLM to one core" (`slurm/benchmark.sbatch:44`, `scripts/submit_cresco8.sh:74-95`). These are claims about the previous pinned image, not verified here. Mark "not verified" for the new pin. Brief §6.3 asks for explicit `VLLM_CPU_OMP_THREADS_BIND`; the existing profiles use `auto`.
14. **Earlier sessions describe work not in this checkout.** They mention "schema 3.0", a vLLM-centric refactor branch, PMU attestation, `tests/helpers.py`, a project `.venv`, and 99 tests. None of these exist here: this branch is the pre-refactor `develop` line (`git branch -a`: only `develop`, `refactor/three-engine`, `origin/develop`, `origin/main`), the suite has 84 tests, and no `.venv` exists. A `.venv/bin/python` test setup described earlier does not exist on this checkout. If the vLLM-centric branch holds reusable perf/PMU code, it is outside this checkout and the inventory above does not cover it. Worth asking Lucian whether it should be consulted.
15. **Telemetry caveat.** Historical `cpu_utilization_percent` values are all 0.0 (investigation §10). Do not use old CSVs as fixtures for the new monitor tests.
16. **Secrets.** `HF_TOKEN` is read from the environment in `preparation.py:56` and `backends.py:51` only. No tracked file stores it. The env example forbids it (line 3). Matches rule 4.
17. **Logging `__main__` gotcha.** `cli.py:25-29` pins the logger name `llm_bench.cli` because `python -m llm_bench.cli` runs as `__main__`. This breaks if the package is renamed without updating the name.
