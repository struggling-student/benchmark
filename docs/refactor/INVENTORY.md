# Inventory: old path → new path / deleted (reason)

Phase 0 inventory of every tracked file on `develop` at `0ed09ae` (73 files). Source: a read-only pass over the tree
on 2026-11-30, with `file:line` citations; `src/` means `src/llm_bench/`. Paths in "new path" follow the brief §8
tree plus the amendments in `DECISIONS.md` (ADR-002: `src/bench/prepare.py`).

Verdicts: **keep** = move as is. **adapt** = new path plus changes. **delete** = reason given. **history** = move to
`docs/history/`. Nothing here has been moved yet: moves happen in Phase 1 (WP-1.x) and each one updates the row's
"done" state in this file.

Test baseline before the refactor (2026-11-30, local):

```
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src <python with pytest, PyYAML, httpx, psutil> -m pytest -q -p no:cacheprovider
→ 84 passed in 0.42s
```

The checkout has no `.venv`; the run used the interpreter of a sibling project's venv. Phase 1 creates a proper venv
(`scripts/setup-venv.sh`).

## 1. Summary

- The repository is the old two-backend (vLLM + llama.cpp) GPU-and-CPU harness: package `llm_bench`, distribution
  `sapienza-llm-bench`, CLI `llm-bench`; about 5.9k lines of Python in `src/` and 2.2k in `tests/`.
- Its measurement model is batch/offline (`vllm bench throughput`, `llama-bench -pg`, or a concurrent text-prompt
  OpenAI client). It cannot produce token-ID input, per-token timestamps, an ns monotonic clock or a `CLOCK_REALTIME`
  anchor (`api_client.py:56-141`). The measurement layer (`api_client.py`, `runner.py`, `results.py`,
  `measurements.py`) is replaced, not adapted.
- Reusable, to be adapted: model preparation and provenance (`preparation.py`); CPU-flag ISA check and Flat/Cache
  detection (`hardware.py`); the sysfs NUMA reader; Apptainer wrapping and the llama.cpp ISA mask (`providers.py`,
  `slurm/benchmark.sbatch`); the process/RAPL sampling skeleton (`telemetry.py`); strict config field checking
  (`config.py:191`); process-group kill and health wait (`runner.py:88-101,298-320`).
- Not present, written new: perf/uncore counters, `numastat`/`numa_maps` evidence, SNC4 handling, HBM↔DDR↔socket
  pairing, 1-socket placement (`--cpunodebind`), per-token traces, a TinyLlama.c engine, a 70B manifest, pinned model
  revisions (both manifests have `model_revision: null`), per-socket RAPL with the DRAM domain and wrap handling.
- No Python code hard-codes a NUMA node id. Hard-coded **core counts** exist in YAML profiles (112, 16, mask
  `0xffff`, TP=2) and in `scripts/submit_cresco8.sh:27`. They go with the files.

## 2. File table

Verdicts: **keep** = move as is. **adapt** = new path plus changes. **delete** = reason given. **history** = `docs/history/`.
"New path" uses the brief §8 tree.

| old path | role | verdict | new path | notes |
|---|---|---|---|---|
| `.gitignore` | ignore rules | adapt | `.gitignore` | `configs/cluster/*.env` (line 13) also swallows `cresco8.example.env`, so add `!configs/cluster/*.example.env`; replace `!configs/cluster/sapienza.example.env` (line 14). `results/*` (line 29) contradicts §7, so keep only `results/_local/` ignored. Drop `models/` ignore ambiguity. Add `*.csv.gz` handling only if LFS is chosen. — done (WP-1.0) |
| `README.md` | badge/banner README for the old GPU+CPU project | history | `docs/history/old-README.md`; new `README.md` written in Phase 7 (done, WP-7.1a) | Describes GPU, Docker, `sapienza.env`, `llm-bench`, "10 literature workloads". All obsolete. — done (WP-1.0) |
| `assets/banner.svg` | 1200x320 README banner "LLM Inference Benchmark" | delete | none | Describes the old project; only referenced by README line 3. — done (WP-1.0) |
| `configs/cluster/sapienza.example.env` | sourced-shell cluster env template (72 lines) | adapt | `configs/cluster/cresco8.example.env` | Wrong cluster name. Contains GPU/CUDA, Docker image, `SLURM_GPU_REQUEST` vars. Lacks `BF16_FLAT_*` vars that scripts need (`scripts/run_cresco8_bf16_flat_campaign.sh:19-23`). See §8, §12. — done (WP-6.2: replaced by `configs/cluster/cresco8.example.env`; the old file removed; GPU, Docker and `SLURM_GPU_REQUEST` variables dropped, Slurm values renamed `BENCH_SLURM_*` so they cannot collide with Slurm's own `SLURM_*` job variables) |
| `configs/models/llama32_1b.yaml` | model manifest, 1B | adapt | `configs/models/llama-3.2-1b.yaml` | `model_revision: null` (line 5); variants `bf16`, `f16`, `q8_0`, `q4_k_m`. Needs pinned revision, f32/q8_0 per §2.2, key rename. — removed (WP-3.5): replaced by `llama-3.2-1b.yaml`; revision recorded by `bench prepare --record-revision` |
| `configs/models/llama31_8b.yaml` | model manifest, 8B | adapt | `configs/models/llama-3.1-8b.yaml` | Same; has no `bf16` llamacpp GGUF entry (lines 10-14, vLLM only). — removed (WP-3.5): replaced by `llama-3.1-8b.yaml` |
| (missing) | none | new | `configs/models/llama-3.1-70b.yaml` | No 70B manifest exists. |
| `configs/profiles/llamacpp_cpu_amx_hbm_flat.yaml` | llama.cpp AMX, flat HBM, 112 threads, interleave, `load_mode: none` | adapt | `configs/engines/llamacpp.yaml` + `configs/placements/{hbm,ddr}-{1s,2s}.yaml` | Split engine settings from placement. Hard-coded `thread_count: 112` (lines 17-18), `parallel_slots: 8`, `port: 8080`. — removed (WP-3.5): the engine and placement configs replaced it |
| `configs/profiles/vllm_cpu_amx_hbm_flat.yaml` | vLLM CPU AMX flat HBM, TP=2, `memory_binding: hbm` | adapt | `configs/engines/vllm.yaml` (+ `vllm-hbm.yaml`) | `tensor_parallel_size: 2` (line 14), `vllm_cpu_kvcache_space_gib: 8` (16), `vllm_cpu_omp_threads_bind: auto` (17), `num_reserved_cpu: 1` (18). `omp_threads_bind: auto` conflicts with brief §6.3 (explicit binding). — removed (WP-3.5): the engine and placement configs replaced it; done (WP-3.3: `configs/engines/vllm.yaml`, `vllm-hbm.yaml`, explicit binding from `placement.py`, KV sized per cell) |
| `configs/profiles/llamacpp_cpu_avx512_hbm_flat.yaml` | same, AVX-512 pinned | delete | none | The brief has no ISA-pinning treatment (§2.3). The mechanism is documented in §7 below. — done (WP-1.0) |
| `configs/profiles/llamacpp_cpu_amx_hbm_cache.yaml`, `llamacpp_cpu_avx512_hbm_cache.yaml` | cache-mode llama.cpp | delete | none | Cache mode is outside the matrix (§2.4). The measurement comments (lines 22-32) are duplicated in the investigation doc. — done (WP-1.0) |
| `configs/profiles/vllm_cpu_amx_hbm_cache.yaml`, `vllm_cpu_avx512_hbm_cache.yaml`, `vllm_cpu_avx512_hbm_flat.yaml` | vLLM CPU variants | delete | none | Same reason (cache mode, ISA pinning). — done (WP-1.0) |
| `configs/profiles/llamacpp_cpu.yaml`, `llamacpp_cpu_avx2.yaml`, `llamacpp_cpu_avx512.yaml` | generic 16-thread CPU baselines | delete | none | `thread_count: 16`, `cpu_mask: "0xffff"`, `numa_policy: isolate` (lines 11-14), `system_memory`; AVX2 is not in the matrix. — done (WP-1.0) |
| `configs/profiles/llamacpp_cuda.yaml`, `vllm_gpu.yaml` | GPU profiles | delete | none | GPU is out of scope (§1.2). — done (WP-1.0) |
| `configs/workloads/fixed_{32_32,128_32,256_32,512_32,1024_32,128_128,512_8,512_128,1024_128}.yaml` (9 files) | literature batch shapes, `number_of_prompts: 128`, 3 reps, 1 warm-up | history | `docs/history/fixed-workloads/` | Brief §5.2. Batch of 128 prompts, not single-request. The token shapes themselves can be re-expressed as batch-1 shapes in the new suites (e.g. 128/128, 512/128 are not in the new suites). — done (WP-1.0) |
| `configs/workloads/fixed_30000_10000.yaml` | the only single-prompt fixed workload (`number_of_prompts: 1`) | history | `docs/history/fixed-workloads/` | It is already single-request (30000 in / 10000 out). It is not in the new suites. Candidate single-request use for a decision. — done (WP-1.0) |
| `docs/01_CLUSTER_PREREQUISITES.md` | Slurm/GPU/CUDA/modules discovery guide (217 lines) | history | `docs/history/01_cluster_prerequisites.md` | Written for "an empty Sapienza cluster account" (line 3), GPU-oriented. Step 3a (lines 112-130) has valid CPU/NUMA discovery advice, to be folded into `docs/hardware.md`. — done (WP-1.0; file name kept upper-case) |
| `docs/02_ENVIRONMENT_AND_MODEL_SETUP.md` | venv, providers, HF access, GGUF prep (176 lines) | adapt | `docs/setup.md` | Provider/Docker sections go. The "Prepare GGUF variants" part (118-151) is a good base. — done (WP-7.1b): valid parts absorbed into `docs/setup.md`, the file moved to `docs/history/` |
| `docs/03_RUNNING_THE_BENCHMARKS.md` | composition, profiles, result dir (241 lines) | adapt | `docs/running.md` (the rest to `docs/history/`) | Mostly describes the old layout. Valid: flat binding contract (44-58), result dir (207-228) as history. — done (WP-7.1b): the flat-binding idea is in `docs/hardware.md`, the run and Slurm parts are `docs/running.md` (WP-7.1a), the file moved whole to `docs/history/` |
| `docs/04_METRICS_AND_RESULTS.md` | schema 2.0 metrics (93 lines) | history | `docs/history/04_metrics_and_results.md` | Replaced by `docs/metrics.md` and `docs/results-format.md`. — done (WP-1.0; file name kept upper-case) |
| `docs/05_CPU_HBM_ROADMAP.md` | CPU-HBM roadmap (96 lines) | history | `docs/history/05_cpu_hbm_roadmap.md` | Platform notes (lines 69-76) feed `docs/hardware.md`. — done (WP-1.0; file name kept upper-case) |
| `docs/06_LITERATURE_RESULTS.md` | published baselines per fixed workload (292 lines) | history | `docs/history/06_literature_results.md` | Brief §5.2 explicit. `tests/test_config.py:71-76` reads it, so it needs a test change. — done (WP-1.0; file name kept upper-case) |
| `docs/README.md` | docs index | adapt | `docs/README.md` | Rewrite per brief §10. — done (WP-7.1a) |
| `docs/investigations/llamacpp-placement-instability.md` | placement investigation (249 lines) | history | `docs/history/investigations/llamacpp-placement-instability.md` | Conclusions fold into `docs/engines/llamacpp.md`. §10 below. Brief §6.1 says read before changing placement. — done (WP-1.0) |
| `docs/refactor/BRIEF.md` | the brief | keep | `docs/refactor/BRIEF.md` | |
| `pyproject.toml` | packaging | adapt | `pyproject.toml` | §11. — done (WP-1.2: distribution `bench`, deps trimmed) |
| `results/.gitkeep` | keeps `results/` dir | keep | `results/.gitkeep` | `.gitignore` must change (see above). |
| `scripts/_common.sh` | sources cluster env, `die/warn/require_value`, activates venv | adapt | `scripts/_env.sh` (sourced by the new scripts) | `eval "${MODULE_COMMANDS}"` (line 54) and the `set -a` source (36-38) are fine for a private env file. `BENCH_RESULTS_ROOT` override (45-47). `<...>` placeholder check (19). — done (WP-6.2: replaced by `scripts/_env.sh`; `_common.sh` removed, no script sourced it; `eval` replaced by an explicit, validated `module load`) |
| `scripts/create_venv.sh` | creates venv, prints nvidia-smi/nvcc, installs `-e` | adapt | `scripts/setup-venv.sh` | Drop NVIDIA/CUDA probes (33-44). — done (WP-1.2: replaced by `scripts/setup-venv.sh`) |
| `scripts/preflight_check.sh` | wraps `llm_bench.cli preflight` | delete | none (replaced by `bench check`) | — done (WP-1.2: removed) |
| `scripts/run_benchmark.sh` | wraps `llm_bench.cli run` | delete | none (replaced by `bench run`) | — done (WP-1.2: removed (`slurm/benchmark.sbatch` still calls it: WP-6.2)) |
| `scripts/submit_cresco8.sh` | sbatch wrapper with hard-coded repo, logs, partition, node | delete | none (replaced by `slurm/run-cell.sbatch` + env file) | Environment-variable lessons (lines 56-98) move to `docs/engines/*.md`. §8. — done (WP-1.0) |
| `scripts/submit_cresco8_bf16_campaign.sh` | 10 workloads x 4 profiles sbatch loop | delete | none (replaced by `bench campaign`) | Old campaign script (brief §8 removal list). Submission-order lesson (lines 38-41) to docs. — done (WP-1.0) |
| `scripts/run_cresco8_bf16_flat_campaign.sh` | resumable serial campaign on one node via tmux+ssh (260 lines) | delete | none (idea: resumable skip-completed = `completed_cell`, lines 69-83) | Old campaign script. The ISA attestation block (122-162) is worth re-implementing in `bench check`. — done (WP-1.0) |
| `slurm/benchmark.sbatch` | job script with ISA masking + attestation, then `run_benchmark.sh` | adapt | `slurm/run-cell.sbatch` | Hard-coded `<redacted: cluster value; see the git-ignored env file>` paths (32, 59); `awk` parse of YAML (33-34). §8. — done (WP-6.2: replaced by `slurm/run-cell.sbatch`; removed. The ISA masking and attestation blocks are not carried over: ISA control and its proof belong to the builds and the PMU attestation (brief §2.3, §4.5), not to the job script) |
| `src/llm_bench/__init__.py` | `__version__` from `sapienza-llm-bench` | adapt | `src/bench/__init__.py` | Distribution name change. — renamed to src/bench (WP-1.0) — done (WP-1.2: distribution name `bench`) |
| `src/llm_bench/api_client.py` | async OpenAI streaming text client | adapt (heavily) | `drivers/vllm_driver.py` (+ `src/bench/engines/vllm.py`) | Not token-ID, not per-token, not batch 1. §5. — renamed to src/bench (WP-1.0) — done (WP-1.2: removed) — replacement done (WP-3.3: `drivers/vllm_driver.py`, token-id prompts, one stamp per stream item, `--vllm-mode server` cross-check) |
| `src/llm_bench/backends.py` | `VllmAdapter`, `LlamaCppAdapter` command builders + validators | adapt | `src/bench/engines/{base,vllm,llamacpp}.py` | §7. — renamed to src/bench (WP-1.0) — done (WP-1.2: removed) — vLLM part done (WP-3.3: `src/bench/engines/vllm.py`) |
| `src/llm_bench/cli.py` | `validate`, `prepare-model`, `preflight`, `run`, `compare` | adapt | `src/bench/cli.py` | New subcommands: `prepare, build, plan, run, campaign, check`. `compare` goes (analysis is out of scope). Logger-name gotcha at lines 25-29. — renamed to src/bench (WP-1.0) — done (WP-1.2: rewritten: prepare/build/plan/run/campaign/check) |
| `src/llm_bench/config.py` | config dataclasses + YAML loaders (schema "2.0") | adapt | `src/bench/config.py` | 776 lines, GPU/Docker/serving fields; rewrite for the engines/models/workloads/placements/campaigns split. Strict field checking (`_strict`, 191) is worth keeping. — renamed to src/bench (WP-1.0) |
| `src/llm_bench/hardware.py` | lscpu flags, NUMA sysfs, Flat/Cache detection, symbolic binding | adapt | `src/bench/topology.py` | §2, §3. — renamed to src/bench (WP-1.0) — done (WP-1.2: removed; superseded by `topology.py`) |
| `src/llm_bench/logging_config.py` | global logging, `LLM_BENCH_LOG_LEVEL` | adapt | `src/bench/logging.py` (name `bench`) | Logger namespace `llm_bench` (line 27) and env var name rename. — renamed to src/bench (WP-1.0) — done (WP-1.2: renamed to `logging.py`) |
| `src/llm_bench/measurements.py` | per-repetition `measurements.json` (schema 1.0) | delete | none (superseded by `requests.jsonl`) | Built on `results.NUMERIC_METRICS`. — renamed to src/bench (WP-1.0) — done (WP-1.2: removed) |
| `src/llm_bench/metadata.py` | run provenance (`metadata.json` schema 1.0): git, host, lscpu, binary/container identity, GPUs | adapt | `src/bench/store.py` (run.yaml) + `src/bench/topology.py` | GPU code (lines 93-165) and Docker go. §4. — renamed to src/bench (WP-1.0) — done (WP-1.2: removed; git/host/binary-identity helpers moved to `store.py`) |
| `src/llm_bench/preparation.py` | HF snapshot + GGUF conversion + `artifact-manifest.json` | adapt | `src/bench/prepare.py` (not in the brief tree) + `scripts/prepare-models.sh` | §1. — renamed to src/bench (WP-1.0) — replaced by `src/bench/prepare.py` and removed (WP-3.5) |
| `src/llm_bench/providers.py` | native/docker/apptainer command wrappers, numactl, env | adapt | `src/bench/engines/*.py` (+ small `src/bench/launch.py`) | Docker goes (lines 250-307). §3, §7. — renamed to src/bench (WP-1.0) — done (WP-1.2: reduced to `launch.py` (Apptainer + numactl prefix)) |
| `src/llm_bench/results.py` | schema 2.0 summary, parsers, normalization, two-run compare (1507 lines) | delete | none | Replaced by `store.py`, `metrics.py`, `checks.py`. Parts to port: `_percentile` idea (`api_client.py:15`), finite-JSON writer. — renamed to src/bench (WP-1.0) — done (WP-1.2: removed) |
| `src/llm_bench/runner.py` | lifecycle: offline and API runners, cleanup | adapt (small parts) | `src/bench/engines/base.py` (`_stop_process`, `_wait_ready`), `src/bench/campaign.py` | Process-group kill (88-101) and health wait (298-320) are reusable. The rest is replaced. — renamed to src/bench (WP-1.0) — done (WP-1.2: removed) |
| `src/llm_bench/telemetry.py` | psutil process, Docker, nvidia-smi, RAPL CSV sampler | adapt | `src/bench/monitor/process.py`, `monitor/rapl.py` | Drop Docker/NVIDIA (54-112, 146-168). §4. — renamed to src/bench (WP-1.0) — done (WP-4.2: replaced by `monitor/process.py`, `monitor/rapl.py`; `telemetry.py` removed) |
| `src/llm_bench/workloads.py` | deterministic text prompts by decode/encode fixpoint | adapt | `src/bench/workloads.py` | Produces text, not token IDs. The brief needs token-ID manifests with SHA-256. — renamed to src/bench (WP-1.0); rewritten in WP-2.1 (done: token-ID manifests, ADR-023) |
| `tests/test_cli.py` | 4 tests, logging flag | adapt | `tests/test_cli.py` | — done (WP-1.2: rewritten, 22 tests) |
| `tests/test_config.py` | 16 tests | adapt (partly delete) | `tests/test_config.py` | Counts/doc-coupled tests (lines 20-76) removed with the profiles/workloads/docs: list them in INVENTORY (rule 8). — partly done (WP-1.0; see section 4) |
| `tests/test_hardware.py` | 5 tests | adapt | `tests/test_topology.py` | Keep (rename imports). Add SNC4 fixture. — done (WP-1.2: removed with `hardware.py`; topology tests are in `tests/test_topology.py`) |
| `tests/test_logging_config.py` | 11 tests | adapt | `tests/test_logging.py` | — done (WP-1.2: renamed to `tests/test_logging.py`) |
| `tests/test_measurements.py` | 3 tests | delete | none | Code intentionally removed. — done (WP-1.2: removed) |
| `tests/test_modular_runtime.py` | 23 tests | adapt (split) | `tests/test_prepare.py`, `tests/test_engines.py`, `tests/test_monitor.py` | Keep preparation (469-650), provider/numactl (190-300), telemetry (451-466); drop API-client, Docker, parser tests. — done (WP-1.2: split: 19 test items removed (list below), 6 kept) |
| `tests/test_results.py` | 19 tests | delete | none | Code (`results.py`) intentionally removed. — done (WP-1.2: removed) |
| `tests/fixtures/raw_llamacpp_bench.json`, `raw_shared_harness.json`, `raw_vllm_throughput.json` | raw output fixtures | delete | none (fixtures for the new `requests.jsonl` are written new) | `raw_llamacpp_bench.json` can be kept as a `llama-bench` cross-check fixture. — done (WP-1.2: two removed, `raw_llamacpp_bench.json` kept) |

### Counts over the 73 tracked files

The "(missing)" row in the table is not a file and is not counted.

| verdict | n | files |
|---|---|---|
| keep | 2 | BRIEF.md, results/.gitkeep |
| history | 16 | README.md; 10 workloads; docs 01, 04, 05, 06; investigation |
| delete | 24 | banner; 11 profiles; 5 scripts; measurements.py, results.py; test_measurements.py, test_results.py; 3 fixtures |
| adapt | 31 | .gitignore; env example; 2 models; 2 profiles; docs 02, 03, README; pyproject; scripts `_common.sh`, `create_venv.sh`; `slurm/benchmark.sbatch`; 13 src files; 5 tests |
| total | 73 | 2 + 16 + 24 + 31 = 73 |


## 3. Cluster-specific values found in tracked files

They must not be re-invented later. In the new tree they live only in the git-ignored `configs/cluster/cresco8.env`
(template: `configs/cluster/cresco8.example.env` with placeholders) or in `docs/history/`.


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


## 4. Tests affected by removals (brief rule 8)

| test file | tests | fate | reason |
| --- | --- | --- | --- |
| `tests/test_cli.py` | 4 | adapt → `tests/test_cli.py` | logger rename `llm_bench` → `bench` — done (WP-1.2: rewritten, 22 tests) |
| `tests/test_config.py` | 16 | partly delete | lines 20-76 assert the counts of shipped profiles/workloads (2/10/13) and that `docs/06` mentions every workload; their premises are removed with the profiles, the `fixed_*` workloads and docs/06. The strict-field and legacy-rejection tests are re-written against the new schema |
| `tests/test_hardware.py` | 5 | adapt → `tests/test_topology.py` | keep the Flat/Cache fixtures; add SNC4 and per-socket pairing fixtures — done (WP-1.2: removed with `hardware.py`; topology tests are in `tests/test_topology.py`) |
| `tests/test_logging_config.py` | 11 | adapt → `tests/test_logging.py` | rename only — done (WP-1.2: renamed to `tests/test_logging.py`) |
| `tests/test_measurements.py` | 3 | delete | `measurements.py` is removed (superseded by `requests.jsonl`) — done (WP-1.2: removed) |
| `tests/test_modular_runtime.py` | 23 | split | keep preparation provenance (469-650), numactl/provider (190-300) and telemetry (451-466); drop API-client, Docker and parser tests with their code — done (WP-1.2: split: 19 test items removed (list below), 6 kept) |
| `tests/test_results.py` | 19 | delete | `results.py` is removed (replaced by `store.py`, `metrics.py`, `checks.py`) — done (WP-1.2: removed) |
| `tests/fixtures/raw_*.json` | 3 | delete (one optional keep) | `raw_llamacpp_bench.json` may stay as a `llama-bench` cross-check parser fixture — done (WP-1.2: two removed, `raw_llamacpp_bench.json` kept) |

Each deletion is executed by the WP that removes the code, in the same commit, and noted here.

### Removed or repointed in WP-1.0

Baseline 84 passed; after WP-1.0 73 passed (11 test items removed, 2 repointed). Command:
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider` (interpreter: the sibling venv used for the baseline).

Removed (rule 8):
- `tests/test_config.py::test_shipped_manifests_compose_complete_f16_matrix`: counts shipped profiles and workloads (2/10/13); the counts no longer hold.
- `tests/test_config.py::test_literature_matched_workloads_preserve_reported_token_shapes`: reads the `fixed_*` workloads, now in `docs/history/fixed-workloads/`.
- `tests/test_config.py::test_literature_results_document_covers_every_shipped_workload`: reads `docs/06_LITERATURE_RESULTS.md`, now in `docs/history/`.
- `tests/test_config.py::test_cpu_isa_and_hbm_mode_are_part_of_resolved_profile`: loads the deleted `llamacpp_cpu_amx_hbm_cache.yaml` and a `fixed_*` workload; asserts cache mode.
- `tests/test_config.py::test_vllm_cpu_amx_profile_resolves_bf16_runtime_controls`: loads the deleted `vllm_cpu_amx_hbm_cache.yaml` and a `fixed_*` workload.
- `tests/test_config.py::test_vllm_cpu_flat_profile_binds_a_single_memory_tier[amx]` and `[avx512]`: the avx512 profile is deleted; the amx case loads a `fixed_*` workload and no kept workload exists in `configs/workloads/` yet.
- `tests/test_config.py::test_vllm_gpu_profile_still_rejects_memory_binding`: loads the deleted `vllm_gpu.yaml`.
- `tests/test_config.py::test_quantized_variants_are_llamacpp_only`: loads the deleted `llamacpp_cpu.yaml` and `vllm_gpu.yaml` and a `fixed_*` workload.
- `tests/test_config.py::test_model_context_must_fit_workload`: loads the deleted `vllm_gpu.yaml` and a `fixed_*` workload.
- `tests/test_modular_runtime.py::test_model_preparation_records_revision_hashes_and_quantization`: repointed (manager fix during merge): its preparation assertions (revision, artifact hashes, reuse) are kept; only the trailing block that composed an experiment from the deleted `vllm_gpu.yaml` and the moved `fixed_32_32.yaml` was removed.

Repointed (same test, same assertions, kept file):
- `tests/test_config.py::test_flat_profile_can_select_discovered_ddr_tier`: `llamacpp_cpu_avx512_hbm_flat.yaml` to `llamacpp_cpu_amx_hbm_flat.yaml`.
- `tests/test_config.py::test_profile_rejects_cpu_gpu_offload`: `llamacpp_cpu.yaml` to `llamacpp_cpu_amx_hbm_flat.yaml` (the `gpu_layers: 0` line it edits is present there).

Unused imports dropped from the two edited test files (`load_composed_experiment`, `load_model_manifest`, `resolve_experiment` in `test_config.py`; `load_composed_experiment` in `test_modular_runtime.py`).

Other WP-1.0 facts:
- `pyproject.toml` `[project.scripts]` changed: `llm-bench = "llm_bench.cli:main"` to `bench = "bench.cli:main"`. The distribution name `sapienza-llm-bench` is unchanged (later WP).
- The rename also covers the `llm_bench` string keys in `src/bench/metadata.py` (`software_versions`) and `src/bench/results.py`, and the `BENCH_LOG_LEVEL` variable in `configs/cluster/sapienza.example.env` and `docs/03`.
- Not renamed in WP-1.0 (outside its scope): the `LLM_BENCH_*` variables `LLM_BENCH_HOST`, `LLM_BENCH_PORT`, `LLM_BENCH_STARTUP_TIMEOUT_SECONDS` (code and `configs/cluster/sapienza.example.env`) and `LLM_BENCH_ISA_ATTESTATION` (`slurm/benchmark.sbatch`); the CLI `prog` name `llm-bench` in `src/bench/cli.py`; the distribution name `sapienza-llm-bench`.

### Removed or moved in WP-1.2

Baseline 222 passed; after WP-1.2 242 passed (new tests: `test_cli` 22, `test_fake_engine` 22, `test_store` 18,
`test_launch` 8; removed 5 + 3 + 19 + 19 + 4 old items). Commands:
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src <python> -m pytest -q -p no:cacheprovider` and `.venv/bin/python -m pytest -q`.

Removed with their code (rule 8):
- `tests/test_results.py` (19) with `results.py`; `tests/test_measurements.py` (3) with `measurements.py`;
  `tests/test_hardware.py` (5) with `hardware.py` (the Flat/Cache and ISA facts are tested in `tests/test_topology.py`).
- `tests/test_cli.py` (4 old tests: `llm-bench` parser and `compare`): replaced by 22 tests of the new CLI.
- `tests/test_modular_runtime.py` (19 of 25 items): `test_backend_command_builders_keep_backend_specific_controls`,
  `test_llamacpp_load_mode_reaches_both_entry_points` (`backends.py`); `test_native_provider_uses_configured_binary_directory`,
  `test_native_provider_selects_isa_specific_binary_directory`, `test_native_vllm_cpu_runtime_uses_dedicated_binary_and_profile_environment`,
  `test_native_vllm_cpu_flat_runtime_binds_requested_memory_nodes`, `test_interleave_memory_policy_stripes_pages_across_nodes`,
  `test_interleave_memory_policy_respects_an_explicit_binding`, `test_docker_vllm_cpu_flat_runtime_binds_requested_memory_nodes`,
  `test_container_providers_pin_images_and_build_safe_argv`, `test_docker_uses_container_memory_node_binding` (native/Docker
  providers; the Apptainer and numactl parts are re-tested in `tests/test_launch.py`);
  `test_shared_api_client_normalizes_streaming_evidence`, `test_shared_api_client_records_malformed_sse_as_request_failures`
  (`api_client.py`); `test_llamacpp_native_parser_uses_combined_prompt_generation_row` and the three cases of
  `test_registered_metric_parsers_use_explicit_raw_fixtures` (`results.py` parsers); `test_dry_run_contains_provider_wrapped_server_argv`,
  `test_mocked_end_to_end_runner_writes_schema_two_evidence` (`runner.py`).
- Fixtures `tests/fixtures/raw_vllm_throughput.json`, `raw_shared_harness.json`; `raw_llamacpp_bench.json` stays (now unused; a
  `llama-bench` cross-check parser fixture for a later WP).

### Removed in WP-4.2

Baseline 399 passed (STATUS) / 399 on `refactor/three-engine`; after WP-4.2 422 passed (new: `test_rapl` 15, `test_process` 9; removed 1).
- `tests/test_modular_runtime.py::test_telemetry_collectors_keep_process_docker_gpu_and_rapl_scopes_separate`: tested `bench.telemetry`
  (process, Docker, NVIDIA, RAPL collectors), removed with the module; process and RAPL are covered by `tests/test_process.py` and
  `tests/test_rapl.py`, Docker and NVIDIA are dropped by design (CPU-only benchmark). Edit outside the owned list: the import block of that file.
- Manager (merge with WP-3.5): with WP-3.5's four removals and this one, `tests/test_modular_runtime.py` had no tests left and was
  deleted.

Kept (later WPs own them; `legacy_config.py` and `preparation.py` were removed by WP-3.5 in parallel): `workloads.py` and their tests, `slurm/benchmark.sbatch`,
`scripts/_common.sh`. Smallest changes to keep them working: `preparation.py` now imports `launch.apptainer_command` instead of
`providers.get_provider` (the Docker provider is refused: `native` and `apptainer` remain).

Edits outside the owned list: `tests/test_config.py` (the shipped-engine-keys assertion now includes `fake`), `docs/refactor/VALIDATION.md`
(rows V-CTRL-1, V-PY-1, V-CLI-1, V-STORE-1). Contract edits: see the WP-1.2 report (`ARTIFACT_FAMILIES`/`fake` family in `config.py`,
`CellPlan.artifact` may be `None` in `engines/base.py`).

### Removed or changed in WP-2.1

`src/bench/workloads.py` is rewritten (done): the random-id, text round-trip and `transformers` code
(`build_workload_manifest`, `build_native_workload_manifest`, `_prompt`, `_load_tokenizer`) is removed; its only test was
`tests/test_modular_runtime.py::test_workload_manifest_is_deterministic_and_exact_length` (and its `_Tokenizer` helper),
removed on purpose (rule 8) and replaced by `tests/test_workloads.py`. `tests/test_config.py::test_workload_manifest_null_is_warned`
is replaced by `test_workload_manifest_names_a_stream` and `test_workload_manifest_is_strict` (the `manifest` field is now
`{stream: ...}`). Baseline 242 passed; after WP-2.1 287 passed, 1 skipped (new: `test_workloads` 45 + 1 skipped until a manifest
is committed, `test_config` +1; removed 1). Edits outside the owned list: `tests/test_modular_runtime.py` (the removal above;
needed because it imported the removed functions).

### Removed or changed in WP-3.6

`tests/test_cli.py`: the parametrized case `("build", "WP-3.6")` of `test_unimplemented_subcommands_exit_2_and_name_the_work_package`
is removed (`bench build` is implemented; `tests/test_build.py` covers it), and `test_run_rejects_an_engine_without_an_adapter_yet`
no longer relies on `llamacpp` having no adapter: it hides the module with `sys.modules` and still checks the clean error.
Edits outside the owned list: `tests/test_cli.py` (the two changes above; needed because the premises were removed on purpose).
New: `tests/test_build.py` (21), `tests/test_native_engines.py` (35 including 12 golden-file cases).

### Removed or changed in WP-3.5

`bench prepare` (`src/bench/prepare.py`, `tools/repack_q8.py`, `scripts/prepare-models.sh`) replaces the legacy
preparation. Baseline 397 tests (WP-2.x state, counted with `bench prepare` still a stub); after WP-3.5 434 passed
(new: `test_prepare` 37, `test_repack_q8` 13; removed 13: 7 + 4 + 1 + 1, listed below). Commands:
`.venv/bin/python -m pytest -q`, `.venv/bin/ruff check src tests tools`.

Removed on purpose (rule 8), with their code:
- `src/bench/preparation.py`, `src/bench/legacy_config.py` (nothing else imported them: `git grep` finds only comments
  and strings in `cli.py`, `config.py` and `tests/test_config.py`'s docstring, left as they are).
- `tests/test_legacy_config.py` (7): `test_vllm_profile_still_rejects_llamacpp_controls`,
  `test_flat_single_tier_profile_requires_memory_binding`, `test_flat_profile_can_select_discovered_ddr_tier`,
  `test_legacy_monolithic_experiment_is_rejected`, `test_unknown_workload_field_is_rejected`,
  `test_serving_workload_requires_rate`, `test_profile_rejects_cpu_gpu_offload` (the v2 loader and its profiles).
- `tests/test_modular_runtime.py` (4 of 5 items; the telemetry test stays, and so does the file): 
  `test_model_preparation_records_revision_hashes_and_quantization`, `test_vllm_bf16_preparation_only_caches_the_source_snapshot`,
  `test_bf16_gguf_is_converted_from_the_snapshot_not_from_the_f16_base`,
  `test_preparing_one_variant_keeps_the_other_artifacts_provenance`, and the `_config` helper (legacy loader). Their
  premises carry over to `tests/test_prepare.py`: revision hash and reuse (`test_second_run_verifies_and_skips`,
  `test_tokenizer_*`, `test_artifact_json_carries_the_checkpoint_fields_of_the_model_config`), "converted from the
  snapshot, never via the f16 base" (`test_gguf_is_converted_straight_from_the_snapshot`), untouched artifacts keep
  their provenance (`test_a_modified_artifact_is_refused_and_untouched`, `test_move_aside_keeps_the_old_artifact...`),
  an unproven artifact is refused (`test_a_directory_without_artifact_json_is_unproven_and_refused`).
- `tests/test_config.py::test_legacy_model_files_are_skipped_not_loaded` (1): its premise, the v2 model files, is gone.
- `tests/test_cli.py`: the `prepare` case of `test_unimplemented_subcommands_exit_2_and_name_the_work_package` (1; `prepare`
  is implemented) and the `skipped (legacy v2` assertion of `test_check_configs_passes_on_the_shipped_configs`
  (now: `0 legacy v2 files skipped`).
- `configs/models/llama31_8b.yaml`, `llama32_1b.yaml`, `configs/profiles/*.yaml` (the last two profiles).

Left as they are (not owned): the `_check_configs` legacy branch of `bench check` in `cli.py` and the comments naming
`bench.legacy_config` (dead but harmless; WP-1.2/manager), `docs/02_ENVIRONMENT_AND_MODEL_SETUP.md` (still describes
`llm-bench prepare-model`; superseded by `docs/setup.md` "Model preparation").
Edits outside the owned list: `tests/test_cli.py`, `tests/test_config.py`, `tests/test_modular_runtime.py` (above).

## 5. Findings that shape the design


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
14. **Earlier work not in this checkout.** Earlier sessions described a schema 3.0, a vLLM-centric refactor branch, PMU attestation code, `tests/helpers.py` and 99 tests. None of these exist here: the only branches are `develop`, `refactor/three-engine`, `origin/develop` and `origin/main`; the suite has 84 tests; config schema is 2.0. If that work exists elsewhere it is not covered by this inventory (see `OPEN_QUESTIONS.md` Q-01).
15. **Telemetry caveat.** Historical `cpu_utilization_percent` values are all 0.0 (investigation §10). Do not use old CSVs as fixtures for the new monitor tests.
16. **Secrets.** `HF_TOKEN` is read from the environment in `preparation.py:56` and `backends.py:51` only. No tracked file stores it. The env example forbids it (line 3). Matches rule 4.
17. **Logging `__main__` gotcha.** `cli.py:25-29` pins the logger name `llm_bench.cli` because `python -m llm_bench.cli` runs as `__main__`. This breaks if the package is renamed without updating the name.

## 6. Renames and additions after WP-1.0

| When | Old path | New path | Why |
| --- | --- | --- | --- |
| WP-1.1 | `src/bench/config.py` (schema 2.0 loader) | `src/bench/legacy_config.py` | the new schema 1.0 loader takes `config.py`; the legacy loader is deleted with the old runner in WP-1.2 |
| WP-1.1 | `tests/test_config.py` (old) | `tests/test_legacy_config.py` | same |
| WP-3.5 | `src/bench/legacy_config.py`, `tests/test_legacy_config.py`, `src/bench/preparation.py` | removed | replaced by `src/bench/prepare.py`; see §4 |
| WP-3.5 | — | `src/bench/prepare.py`, `tools/repack_q8.py`, `scripts/prepare-models.sh`, `tests/test_prepare.py`, `tests/test_repack_q8.py` | `bench prepare`, the generalized gs32 repack (ADR-029) |
| WP-1.1 | — | `src/bench/types.py` | shared `RankPlacement`/`ResolvedPlacement` (also used by `placement.py` since the WP-1.1 merge) |
| WP-2.2 | — | `src/bench/estimate.py`, `tests/test_estimate.py` | capacity and cost estimator (tree amendment, Q-03) |
| WP-2.2 | — | `configs/nodes/xeon-max-9480-2s.yaml` | planning node profile (ADR-024) |
| WP-2.2 | — | `configs/campaigns/core.yaml`, `configs/campaigns/full.yaml` | campaigns of Q-08; `pilot.yaml` header recomputed |
| WP-2.3 | — | `tools/long_prompt/`, `scripts/fetch-long-prompt.sh`, `tests/test_long_prompt.py` | RULER single-needle importer, fetch script, tests (tree amendment) |
| WP-2.3 | — | `configs/workloads/manifests/long-prompt-v1/` | `sources.json`, `index.json` and two manifests (one per distinct `tokenizer.json` sha256), ADR-025 |
| WP-4.2 | — | `src/bench/monitor/rapl.py`, `src/bench/monitor/process.py`, `tests/test_rapl.py`, `tests/test_process.py`, `tests/fixtures/powercap/` | RAPL and process monitors (ADR-031, ADR-033); replace `telemetry.py` |
| WP-4.2 | `src/bench/telemetry.py` | — | removed: only `tests/test_modular_runtime.py` imported it; Docker, NVIDIA and the one-CSV session are dropped by design |
| WP-4.3 | — | `src/bench/monitor/placement.py`, `tests/test_placement_evidence.py`, `tests/fixtures/numa/` | placement evidence monitor (ADR-034); fixtures are hand-made `numa_maps`/`numastat -p` text and `proc` trees, not recordings from the cluster |
| WP-3.1 | — | `drivers/common/` (`bench.h`, `bench.c`, `bench_selftest.c`, `CMakeLists.txt`) | engine-neutral native timing core of the driver contract (static library `bench_common`, also for WP-3.2); `bench_selftest` probes SHA-256, the manifest reader and the JSON writer for the tests (ADR-027) |
| WP-3.1 | — | `drivers/tinyllama_driver.c`, `drivers/CMakeLists.txt` | TinyLlama.c driver programs `tinyllama_driver_fp32`/`_q8`, built against the pinned tree (ADR-006, ADR-027) |
| WP-3.1 | — | `scripts/build-tinyllama.sh` | build script and `build-facts.json` (ADR-026) |
| WP-3.1 | — | `tests/drivers/test_tinyllama_driver.py` | driver tests on a synthetic TinyLlama.c model; skipped without cmake, a C compiler or a TinyLlama.c tree |
| WP-3.1 | — | `docs/requests/tinyllama.md` | requests to TinyLlama.c (Q-11), R-1 to R-10 |
| WP-4.1 | — | `src/bench/monitor/perf.py`, `src/bench/monitor/markers.py`, `tests/test_perf.py`, `tests/fixtures/perf/` | perf groups switched per request, idle baseline, phase windows and slicing (ADR-032); new code, the old tree had no PMU code (§5 item 8) |
| WP-3.4 | — | `patches/vllm-cpu-worker-hbm.patch`, `patches/README.md`, `patches/vendor/v0.34.0/` (`vllm/v1/worker/cpu_worker.py`, `LICENSE`) | the vLLM HBM patch against the vendored stock worker of v0.34.0, Apache-2.0 (ADR-007, ADR-035) |
| WP-3.4 | — | `src/bench/engines/vllm_patch.py`, `tests/test_vllm_patch.py`, `tests/fixtures/vllm/memory_nodes_cases.json` | apply-and-hash, mount, node-list rules, variant check; tests against a fake of the vLLM modules |
| WP-5.2 | — | `src/bench/checks.py`, `tests/test_checks.py`, `tests/fixtures/checks/` | validity checks, cross-engine agreement (ADR-038) |
| WP-3.2 | — | `drivers/llamacpp_driver.cpp`, llama.cpp section of `drivers/CMakeLists.txt` | llama.cpp driver program `llamacpp_driver` on `drivers/common`, built against the pinned tree with `add_subdirectory` (ADR-005, ADR-030, ADR-036) |
| WP-3.2 | — | `scripts/build-llamacpp.sh` | build script (cluster/local modes, GCC ≥ 14 policy, ISA probe) and `build-facts.json`; also builds `llama-bench` and `llama-simple` (ADR-026, ADR-036) |
| WP-3.2 | — | `tests/drivers/test_llamacpp_driver.py` | driver and build tests on synthetic GGUFs; skipped without cmake, a C++ compiler, `gguf`/`numpy` or a llama.cpp tree |
| WP-5.1 | — | `src/bench/metrics.py`, `tests/test_metrics.py`, `tests/golden/` (`make_fixtures.py`, `README.md`, `requests_r5/`, `special/`, `phases_2s/`) | metrics from the trace and the sliced series (§8; ADR-037); fixtures are hand-made, expected values computed by hand in the READMEs |
| ADR-034 amendment | — | `tests/test_control_pipe_bye.py` | driver contract 1.1: `bye` after `done n` (`ControlPipe`, `drivers/common/bench.c`, `drivers/vllm_driver.py`, `src/bench/engines/fake_driver.py`); no file removed |
| R-4 | `tests/test_topology.py::test_no_node_literals_in_source` (parametrized over `topology.py`, `placement.py`) | same test, no parameter | widened to every `src/bench/**/*.py` and `slurm/*.py`, with an explicit allowlist (review F20) |
| F-1 | `store._by_group_null_notes`, mean × n derivation in `store._amx_busy_cycles` | removed / replaced | `bench.metrics` names empty `metrics_by_perf_group` Stats and exposes `MetricsResult.amx_busy_cycles` (exact sums); placement/RAPL/process text warnings carry `[fields]` |
| WP-6.1 | — | `src/bench/campaign.py`, `tests/test_campaign.py`, `tests/fixtures/campaign/fake.yaml` | `bench campaign`: ordered, resumable campaign runner, idle baseline per node, `campaign.yaml`, skipped rows (ADR-039) |
| WP-7.2 | — | `tools/check_docs.py`, `tests/test_docs.py`, `tests/fixtures/docs/` | docs link, path, CLI and reference checker (PLAN Phase 7); the fixtures are a small repository for its tests, not documentation |
| R-2 | `bench run --protocol-from` with `--warmup`/`--measured`/`--prewarm-seconds`; `tests/test_cli.py::test_run_takes_the_protocol_from_a_campaign_and_files_under_it` (used those overrides) | refused (exit 2); the test now takes the fake campaign's protocol under the key `pilot`, plus `test_protocol_overrides_are_refused_with_protocol_from` | review F5; added `tests/test_store_run_path.py` (F2, F3, F4); nothing else removed |

| WP-7.1b | `docs/02_ENVIRONMENT_AND_MODEL_SETUP.md`, `docs/03_RUNNING_THE_BENCHMARKS.md` | `docs/history/` (same names, `git mv`, banner added, `history/` link prefixes dropped) | superseded by `docs/setup.md` and `docs/running.md`; `docs/history/README.md` lists them |
| I-4 | `campaign.idle_dir_for`, `campaign._node_dir_name` | moved to `store.idle_dir_for` / `store.idle_node_dir_name` | the store owns the results layout; `_idle_baseline` uses this node's baseline; `index.csv` created atomically with its header; Slurm scripts use `--pending`, `--record-skips`, `--campaign-id` |
| WP-7.1a | — | `README.md` (rewritten), `docs/README.md` (rewritten), `docs/overview.md`, `docs/running.md`, `docs/metrics.md`; `docs/refactor/VALIDATION.md` §2 | guides and the first-day runbook; legacy `docs/03_RUNNING_THE_BENCHMARKS.md` content absorbed (flat binding contract in `running.md` §4.4; its result directory belongs to the old layout), the file is retired by WP-7.1b |
| R-1 | `tests/fixtures/engines/tinyllama/*.txt` (2-socket cells: one combined rank, `--threads` = both sockets) | same files: one rank per socket, `--threads` = one socket's CPUs; new check `amx_build` in `src/bench/checks.py`; `driver.json` `resolved.warnings` in `drivers/vllm_driver.py` | review F1, F14, F11 (ADR-027, ADR-028, ADR-038 amendments); no file removed, no test removed |
| R-3 | `markers.FULL_COVER` (0.999 cover tolerance) | removed | review F13: a partly covered window is `null`; new `tests/golden/amx_prefill_only/` and `tests/fixtures/perf/compute-not-counted.csv` (review F6, F12; ADR-032/033/037/038 amendments); no test removed |
| manager, 2026-12-01 | `CLAUDE.md` (standing rules of the refactor's agent sessions) | removed | Lucian: not needed after the merge; its citations point to brief §12 and the new ADR-041 (site values); no test depended on it |
### Removed in I-3 (manager integration)

- `store._checks` (the stub checks, with `trace_valid` built from `Engine.collect` problems), the `metrics_not_computed`
  warning, the store's own `size_budget` warning and `SIZE_BUDGET_BYTES`: replaced by `bench.checks.evaluate_run`
  (WP-5.2) and `bench.metrics` (WP-5.1) at finalize. The adapter's `Engine.collect` problems still fail `trace_valid`
  (`store._fold_engine_problems`, manager fix at review). Tests changed, not removed: `tests/test_store.py` two
  assertions renamed and updated (metrics now computed).

### Changed in WP-6.1

- `src/bench/cli.py`: the `campaign` subparser and `_cmd_campaign`; `NOT_IMPLEMENTED` is empty (the stub mechanism stays).
- `tests/test_cli.py`: `test_unimplemented_subcommands_exit_2_and_name_the_work_package` replaced by
  `test_no_subcommand_is_a_stub_any_more` (the only stub, `campaign`, is implemented). Nothing else removed.
- `src/bench/checks.py`: `write_agreement` holds `campaign_lock` (flock on the campaign directory) around its
  read-then-append; behaviour and signature otherwise unchanged (ADR-039).
