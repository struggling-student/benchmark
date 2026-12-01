# Setup

How to get from a clean checkout to a node that can run a cell: the Python environment, the cluster env file, the
two artifact stores, the AMX builds of the three engines and the prepared model files. Running cells, suites and
campaigns is in [running.md](running.md). What the engines do with these files is in `docs/engines/`.

**Status.** Everything here is implemented and tested on a laptop (macOS, no AMX, no HBM, no cluster). The scripts
run, their refusals are tested, and the commands below were checked as stated in section 8.
**Nothing is cluster-validated** (see `docs/refactor/VALIDATION.md`: V-LC-1, V-TL-1, V-VLLM-1, V-PREP-2,
R-04 to R-06, R-13). Local runs prove function, never performance.

Sources: **brief** = `docs/refactor/BRIEF.md`; **ADR-n** = `docs/refactor/DECISIONS.md`; **V-** and **R-** rows =
`docs/refactor/VALIDATION.md`.

## 1. Where things live

Four locations stay apart. Nothing in the last three is ever committed (brief §12 rule 4, ADR-041; `.gitignore` already
excludes `*.gguf`, `*.bin`, `*.safetensors`, `*.sif`, `results/_local/` and `configs/cluster/*.env`).

| Location | Holds | Set by |
| --- | --- | --- |
| the checkout | code, configs, token-ID manifests, patches, docs | `git clone` |
| `$BENCH_CACHE` (default `~/.cache/bench`) | sources, Hugging Face snapshots, corpora, prompt files, and (unless overridden) the two stores below | `BENCH_CACHE` |
| `$BENCH_BUILD_ROOT` (default `$BENCH_CACHE/builds`) | engine builds (ADR-026) | `BENCH_BUILD_ROOT` |
| `$BENCH_MODEL_ROOT` (default `$BENCH_CACHE/models`) | prepared model files (ADR-026) | `BENCH_MODEL_ROOT` |
| the results root | campaign results; ad-hoc local runs go to `results/_local/` in the checkout (git-ignored) | `--results-root` (the Slurm scripts pass `BENCH_RESULTS_ROOT`) |

`src/bench/artifacts.py` is the only code that resolves the two stores. Put them on a file system with enough quota:
the 70B listing is about 282 GB with Meta's `original/` copy and about 141 GB without it (Hub listing of 2026-11-30;
disk and memory for the converted 70B files are not measured).

## 2. The Python environment

```bash
scripts/setup-venv.sh                  # creates .venv and installs the package with the dev extras
.venv/bin/python -m pytest -q          # the test suite
.venv/bin/bench check --configs        # loads every config and expands the campaigns
.venv/bin/bench check --topology       # prints the topology snapshot (JSON) of this machine
```

`scripts/setup-venv.sh` picks the first `python3.x` of 3.10 or newer on `PATH` (override with `PYTHON=/path/to/python`),
refuses to touch an existing `.venv` (set `VENV_PATH` for another one) and probes no GPU: this benchmark is CPU only.
In a git worktree run it inside the worktree; each worktree has its own `.venv`. The CLI is `bench` (also
`python -m bench.cli`); `bench --log-level DEBUG <command>` or `BENCH_LOG_LEVEL` sets the log level (logs go to
stderr).

Optional extras, both part of `dev`:

| Extra | Needed by |
| --- | --- |
| `prepare` (`gguf`, `numpy`) | `bench prepare` (GGUF inspection, `tools/repack_q8.py`) |
| `tokenizers` | only `python -m bench.workloads build` (rebuilding manifests; not needed to run) |

Python 3.10 compatibility of the new modules is not verified (local runs are 3.14; V-PY-2, R-01). The Python version of
the cluster is not known to this repository.

## 3. The cluster env file

Cluster values never enter the repository. They live in one file per cluster, `configs/cluster/<name>.env`, which is
git-ignored. The tracked template is `configs/cluster/cresco8.example.env`: every value is a `<placeholder>` that you
fill from your own `sinfo`, `sacctmgr`, `module avail` and storage policy.

```bash
cp configs/cluster/cresco8.example.env configs/cluster/cresco8.env     # then edit; the copy is git-ignored
export BENCH_CONFIG="$PWD/configs/cluster/cresco8.env"
source scripts/_env.sh                                               # loads it and activates the venv
```

`scripts/_env.sh` is the one loader (ADR-040). It takes the path **only** from `BENCH_CONFIG` and never guesses. Before
it executes the file it scans it as text and refuses (exit status 2, printing line numbers only, never values) when:

- `BENCH_CONFIG` is unset or not a readable file;
- a non-comment line still contains a `<placeholder>`;
- the file assigns `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`. Secrets come from your shell only.

Then it sources the file, requires `BENCH_CACHE` and `BENCH_RESULTS_ROOT`, exports `BENCH_BUILD_ROOT` and
`BENCH_MODEL_ROOT` when set, loads `BENCH_MODULES` (space-separated names, validated, loaded with `module load`, no shell
evaluation) and activates `$BENCH_VENV` (default `<checkout>/.venv`).

| Setting | Meaning | Needed |
| --- | --- | --- |
| `BENCH_CACHE` | cache root | yes |
| `BENCH_BUILD_ROOT`, `BENCH_MODEL_ROOT` | override the two stores | no |
| `BENCH_RESULTS_ROOT` | where the Slurm scripts tell `bench campaign` to write results | yes |
| `BENCH_VENV` | another virtual environment | no |
| `BENCH_MODULES` | environment modules to load | no |
| `BENCH_SLURM_PARTITION`, `_ACCOUNT`, `_TIME_LIMIT`, `_CPUS_PER_TASK`, `BENCH_SLURM_LOG_DIR` | Slurm job shape | for Slurm |
| `BENCH_SLURM_QOS`, `_NODELIST`, `_MAX_CONCURRENT` | optional Slurm limits | no |
| `BENCH_LOG_LEVEL` | `DEBUG` to `CRITICAL` (default `INFO`) | no |

The `BENCH_SLURM_*` settings and how a campaign is submitted belong to [running.md](running.md); the reason for the names
(`SLURM_*` is Slurm's own inside a job) is in ADR-040. Run `source scripts/_env.sh` in every shell that builds, prepares
or runs; `slurm/run-cell.sbatch` does it itself. This repository knows no module name: the build scripts use the compiler
named by `CC` and `CXX`, or CMake's choice, and the modules your env file loads decide what that is.

## 4. Artifact stores (ADR-026)

```
$BENCH_BUILD_ROOT/<engine key>/<build key>/build.json                        # engine key: llamacpp, tinyllama, vllm, vllm-hbm
$BENCH_MODEL_ROOT/<model key>/<checkpoint class>/<family>/artifact.json      # class: fp32, q8; family: llamacpp, tinyllama, vllm
```

- The **build key** is the first 12 hex characters of the image digest for image engines, else of the pinned commit.
  `build.json` (`schema: bench.build/1`) holds the pin, the results-format §7.1 `build` block (commit, compiler, compiler
  version, flags, ISA, OpenMP, UTC time), every program with its path and sha256, the source, the script's sha256 and the
  warnings. Its `options` field copies `options` of the script's `build-facts.json`.
- `artifact.json` (`schema: bench.artifact/1`) holds the checkpoint fields, every file with `path`, `bytes` and `sha256`,
  the model revision, the tokenizer hash, the tool provenance and the warnings.
- Nothing is overwritten and nothing is deleted by the tooling: a rebuild moves the old directory to
  `<build key>.<UTC stamp>`; `bench prepare --move-aside` does the same for a model artifact.
- A run reads them with `bench.artifacts.load_build` and `load_model_artifact`. A missing record stops the run and names
  the command that creates it. The build block is copied into `run.yaml` (a record that cannot be read gives the warning
  `build_not_recorded`), so every result says which build produced it.

## 5. Engine builds

The engines are built **with AMX support** where they are built at all, and the build is recorded. Builds happen on a
compute node, never on a login node (brief §2.3). AMX has no FP32 tiles, so FP32 cells run AVX-512 whatever the build
(ADR-012); whether AMX actually ran is proven by `EXE.AMX_BUSY` in the run, not by the build.

| Engine key | Pin (ADR-002, `configs/engines/*.yaml`) | Built how | Programs in the store |
| --- | --- | --- | --- |
| `llamacpp` | `b12864` = `2924a0e26b10f75e3f970443d5fca204cea4cae1` | `scripts/build-llamacpp.sh`: CMake, `GGML_NATIVE`, no OpenMP | `llamacpp_driver` (plus `llama-bench` and `llama-simple`, cross-checks only) |
| `tinyllama` | `develop` at `c5c73e36f074addc08d705da7635101cda19c785` | `scripts/build-tinyllama.sh`: CMake against the pinned tree | `tinyllama_driver_fp32`, `tinyllama_driver_q8` |
| `vllm`, `vllm-hbm` | `v0.34.0` = `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; image `docker.io/vllm/vllm-openai-cpu:v0.34.0-x86_64@sha256:b14c3a46a4b08852b32528643e070d57f3731cccb0fa33ef86d4f3b3f8ac36c4` | `scripts/build-vllm.sh`: an Apptainer pull of the image by digest, nothing is compiled | `image` (`vllm.sif`), `vllm_driver.py` (the repository's copy) |

`bench build ENGINE` is the front end of the three scripts (ADR-026, ADR-030 item 3; `bench build --help`). It never
modifies an engine repository:

1. it takes the source tree at the pinned commit with `git archive` from a local clone (`--source-repo PATH`, read only)
   or from a clone it makes in the cache (`--clone`, the only network access of the command, never implicit);
2. it runs `bash scripts/build-<family>.sh --source DIR --out DIR` (image engines: `--image REF@DIGEST --out DIR`);
3. it reads `build-facts.json`, hashes every program, writes `build.json`, validates it and installs the directory in
   the build store, moving a previous build of the same key aside.

A failed build keeps its `.staging-*` directory and installs nothing. If the script reports no commit, `bench build`
records the pin's and adds the warning `build_commit_from_pin`; if the script reports another commit than the pin, the
build fails. A key of the wrong type in `build-facts.json` fails the build; a missing one is `null` with a warning.

```bash
bench build llamacpp --source-repo /path/to/llama.cpp-clone         # likewise: bench build tinyllama --source-repo ...
bench build vllm                                                    # pulls the pinned image
bench build vllm-hbm                                                # the same image under the patched engine key
bench build llamacpp --dry-run --source-repo /path/to/llama.cpp-clone   # print the plan and the script command, write nothing
```

`bench build ENGINE --require-amx` passes `--require-amx` to a source build's script, which exits 3 when AMX kernels
are not compiled in; use it for cluster builds. `--mode auto|cluster|local` is passed to llama.cpp's script only. Both
are kept in `build.json` under `script.options`.

`--require-amx` is off by default, so the run path checks the build too: the validity check `amx_build`
(`bench.checks`, review F14) runs on every result. For a cell whose `run.yaml` `amx_expected` is `true` in any phase
(Q8 prefill, ADR-012) it **fails**, and the run is `invalid`, when the build facts recorded in `run.yaml`
`engine.build` say AMX was not compiled in: an `amx_compiled` fact when one is recorded, otherwise the `isa` sentence
the build script wrote (section 5.1: "no AMX" or "no AVX-512 or AMX" in it). It does not need perf, so it also decides
runs without counters. It is `skipped` with a warning when the facts do not say (`build_amx_unknown`, for example the
vLLM image's `isa: null`) or no build is recorded (`build_not_recorded`), and it passes where no phase expects AMX
(FP32 cells, `LLAMA_KERNELS=avx512`, llama.cpp `repack: false`). The fake engine has no build: `skipped`, still
`valid`. Whether AMX actually ran is a separate check (`amx_prefill`, `EXE.AMX_BUSY`). `bench build` does not pass `--commit`; the scripts can also be called
directly (examples below).

### 5.1 What each script records (`build-facts.json`)

Every script leaves `build-facts.json` next to its programs. Unknown values are `null` with a warning, never a guess.

| Field | llama.cpp | TinyLlama.c | vLLM image |
| --- | --- | --- | --- |
| `commit` | `--commit`, or `git rev-parse HEAD` of a git work tree, else `null` | same | the pin's commit; that the image was built from it is the publisher's claim, not verified |
| `compiler`, `compiler_version` | the C and C++ compiler CMake picked (or `CC` and `CXX`) | CMake's compiler (or `CC`) | `null` (prebuilt image) |
| `flags` | compile flags of `llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c` | compile flags | `null` |
| `isa` | from the compile macros of the CPU backend | text: AVX-512 and AMX kernels compiled, AVX-512 only, or scalar only | `null`; the kernels are chosen at run time inside the image |
| `openmp` | `false` | `false` (the engine has its own worker teams) | `null` |
| `options` | CMake options as resolved, `isa_macros`, `amx_compiled`, `amx_instructions_in_driver` (AMX instructions counted in the driver binary), `build_host_cpu_amx`, `compiler_policy`, `require_amx`, `cmake_version`, the compile commands | `target`, `avx512_compiled`, `amx_compiled`, `build_host_cpu_amx`, `require_amx`, the driver compile commands, `tinyllama_sources`, `cmake_version` | `image_ref`, `image_digest`, `sif`, `sif_sha256`, `apptainer_version`, `pulled_utc` |

`amx_compiled` and `build_host_cpu_amx` are two facts: the first says the build contains AMX code, the second says the
CPU of the build host has `amx_tile` (`null` where there is no `/proc/cpuinfo`). A build on a machine without AMX can
still compile the kernels, and a run on a node without the flag does not use them.

### 5.2 llama.cpp

```bash
mkdir -p "$BENCH_CACHE/src/llamacpp-2924a0e26b10"
git -C /path/to/llama.cpp archive 2924a0e26b10f75e3f970443d5fca204cea4cae1 | tar -x -C "$BENCH_CACHE/src/llamacpp-2924a0e26b10"
CC=gcc CXX=g++ scripts/build-llamacpp.sh --source "$BENCH_CACHE/src/llamacpp-2924a0e26b10" --out DIR \
    --commit 2924a0e26b10f75e3f970443d5fca204cea4cae1 --mode cluster --require-amx
```

`CC=gcc CXX=g++` stands for whatever GCC 14 or newer your modules provide. The directory under `$BENCH_CACHE/src` is an
example: the tree can be anywhere and is only read.

- **Options, both modes.** Static libraries, `GGML_NATIVE=ON` (so `-march=native` of the node that builds), `GGML_OPENMP=OFF`
  (no `OMP_*` variable has any effect on a run, ADR-011), `GGML_BACKEND_DL=OFF`, `GGML_CPU_ALL_VARIANTS=OFF`, Release
  `-O3 -DNDEBUG`. Every other option keeps llama.cpp's default and is recorded.
- **GCC policy (ADR-036).** `--mode cluster` (the default on Linux) requires **both** the C and the C++ compiler to be
  GCC 14 or newer and exits 1 otherwise. It is a benchmark policy, not a llama.cpp requirement: the prior art found that
  gcc-toolset-13 `-O3` builds crashed in the AMX kernel (ADR-002 consequences, X8:584). `--skip-compiler-check` builds
  anyway and records the warning `compiler_policy_skipped`. Whether GCC 14 builds the pin and runs AMX on the cluster is
  not verified (V-LC-1, R-04).
- **AMX.** The AMX buffer type is compiled only when the CPU backend sees `__AMX_INT8__` and `__AVX512VNNI__`
  (`llama.cpp/ggml/src/ggml-cpu/amx/amx.cpp:19` at the pin). `--require-amx` exits 3 without them. It serves Q8_0 (and Q4_0, Q4_1 and
  some K-quant) matmuls with at least 2 rows; F32 and BF16 never use it and F16 runs AVX-512 (ADR-012, correction C1).
- **`--mode local`** (the default on macOS) builds CPU only with Metal, BLAS and Accelerate off. It proves function only.
- Exit codes: 0 built; 1 build failed or compiler policy refused; 2 usage; 3 `--require-amx` not met.

TinyLlama.c and llama.cpp are never configured in one build tree (their Release flags differ).

### 5.3 TinyLlama.c

```bash
mkdir -p "$BENCH_CACHE/src/tinyllama-c5c73e36f074"
git -C /path/to/TinyLlama.c archive c5c73e36f074addc08d705da7635101cda19c785 | tar -x -C "$BENCH_CACHE/src/tinyllama-c5c73e36f074"
scripts/build-tinyllama.sh --source "$BENCH_CACHE/src/tinyllama-c5c73e36f074" --out DIR \
    --commit c5c73e36f074addc08d705da7635101cda19c785 --require-amx --with-engine-cli
```

The engine has no library and no public header (`docs/requests/tinyllama.md` R-1), so `drivers/CMakeLists.txt` compiles
`drivers/tinyllama_driver.c` and `drivers/common/` against the sources of the pinned tree (ADR-006, ADR-027). Nothing is
written into that tree. The two programs differ only in the format chosen at link time (FP32 or Q8). It is a Release
build (`-O3`, asserts on) **without** `-march=native`: TinyLlama.c selects AVX-512 and AMX kernels at run time
(`LLAMA_KERNELS`). `--require-amx` exits 3 unless the compiler builds the AMX kernels (x86-64 and `<amxtileintrin.h>` or
`<amxintrin.h>`). `--with-engine-cli` also builds the engine's own `run` and `runq`, for the `--benchmark --json`
cross-check. There is no compiler-version policy for this engine.

### 5.4 vLLM

```bash
scripts/build-vllm.sh --image docker.io/vllm/vllm-openai-cpu:v0.34.0-x86_64@sha256:b14c3a46a4b08852b32528643e070d57f3731cccb0fa33ef86d4f3b3f8ac36c4 --out DIR
```

vLLM runs from the official CPU image, pinned **by digest** (ADR-002, ADR-028), through Apptainer. The script refuses an
image that is not the engine config's pin, refuses a non-empty `--out` (never overwrites), pulls `DIR/vllm.sif` and writes
`build-facts.json`. A tag alone is never accepted: another digest is another engine. The pull needs network access; run it
where the cluster's transfer policy allows it. Why an image and not the CPU wheel: the wheel needs glibc 2.39 or newer,
and the cluster's glibc was not checked (ADR-002).

- `vllm` (stock) and `vllm-hbm` (patched, ADR-007, ADR-035) are two engine keys and so two build directories, although
  they pin the same image. Run `bench build` for each one you will use. The patched worker is not built: at run time the
  adapter applies `patches/vllm-cpu-worker-hbm.patch` to the vendored `cpu_worker.py`, writes the result into the engine
  directory and bind-mounts it read-only over the image's file. The driver is started with `--expect-module-sha256`, so a
  wrong mount target cannot run stock code under the patched label. Details: `patches/README.md`,
  [engines/vllm.md](engines/vllm.md).
- The `vllm_driver.py` in the build record is the repository's copy. The container runs the file from the checkout, bound
  read-only, and its sha256 is recorded in `run.yaml` (ADR-028).
- Not verified: that the image starts, its Python and glibc, and AMX detection inside it (V-VLLM-1, R-06); the in-image path
  of `cpu_worker.py` (V-VLLM-8).

## 6. Model preparation (`bench prepare`)

`bench prepare` turns a pinned Hugging Face snapshot into the files each engine loads, in the model store (ADR-026,
ADR-029). Preparation is outside every timed window. The real converters on real weights were never run here (no
`HF_TOKEN`, no weights): V-PREP-2, V-TL-2, R-13.

### 6.1 What is made

One directory per `<model key>/<checkpoint class>/<engine family>/`, each with an `artifact.json`.

| Class | Family | File | `files` key | Made by |
| --- | --- | --- | --- | --- |
| `fp32` | `llamacpp` | `<model>-f32.gguf` | `gguf` | llama.cpp `convert_hf_to_gguf.py --outtype f32` from the snapshot |
| `q8` | `llamacpp` | `<model>-q8_0.gguf` | `gguf` | `convert_hf_to_gguf.py --outtype q8_0` from the snapshot. Never through an F16 or BF16 file, never `llama-quantize` |
| `fp32` | `tinyllama` | `<model>-fp32-v3.bin` | `checkpoint` | TinyLlama.c `TinyLlama.c/tools/export.py --version 3 --hf <snapshot>` |
| `q8` | `tinyllama` | `<model>-q8-gs32-v3.bin` | `checkpoint` | `tools/repack_q8.py`: the Q8_0 blocks of the llama.cpp GGUF repacked to group size 32 (ADR-010) |
| `fp32` | `vllm` | `snapshot/` | one per snapshot file, keyed by relative path; top-level `snapshot_dir` | the pinned snapshot, loaded by vLLM with `dtype=float32` |
| `q8` | `vllm` | `snapshot/` | as above | the published RedHatAI **W8A8** snapshot at the revision in the model config (ADR-008) |

Why the Q8 cells are not the same thing in every engine:

- llama.cpp and TinyLlama.c read **numerically identical** weights: the gs32 file is a lossless repack of the GGUF's Q8_0
  blocks (int8 values unchanged, the FP16 scales stored exactly as TinyLlama.c's FP32 scales). The repack takes the
  256-byte header from the TinyLlama.c FP32 export of the same snapshot and changes exactly two fields (precision and
  group size), so RoPE scaling, epsilon, special-token ids and the model name come from TinyLlama.c's own code. Tied and
  untied embeddings are told apart by the header flag and the presence of `output.weight` in the GGUF. TinyLlama.c's own
  gs64 export and its W8A8 import are not used (ADR-010; the W8A8 import is recorded as failed in the prior art,
  correction C17).
- vLLM has no GGUF support on the CPU backend at the pin, so its Q8 cell is an INT8 W8A8 checkpoint (per-channel int8
  weights, dynamic per-token int8 activations, `lm_head` and embeddings in BF16). It is labelled
  `weight_format: int8-w8a8-per-channel`, never `Q8_0`, and carries `base_revision: unstated`: the model cards name no
  base revision, so "derived from the same revision" cannot be claimed (ADR-008, correction C6).
- FP32 cells are the same snapshot in all three engines.

Every `files` entry has `path` (relative), `bytes` and `sha256`. `artifact.json` also holds the checkpoint fields of the
model config (`weight_format`, `group_size`, `scale_dtype`, `activation_format`, `lm_head_format`, and so on),
`model_revision`, `tokenizer_json_sha256`, `prepared_utc`, `tools` (script sha256, commit, pin), `warnings` and, per
family, `gguf_tensor_types`, `derived_from` (tinyllama q8: the sha256 of both inputs) or `snapshot_dir`.

### 6.2 Requirements

- The venv of section 2 (the `prepare` extra is part of `dev`).
- A **llama.cpp source tree at the pinned commit** (`--llamacpp-source`) and a **TinyLlama.c tree at its pin**
  (`--tinyllama-source`), for example from `git archive` as in sections 5.2 and 5.3. `bench prepare` only reads them. If a
  tree is a git checkout its HEAD must be the pin; a tree without `.git` is accepted with the recorded warning
  `source_commit_unverified`.
- An interpreter with `torch` and `transformers` for the two conversion tools (`--python EXE`; default: the one running
  `bench`). Their other requirements are the tools' own; they are not dependencies of this package.
- **`HF_TOKEN` in the environment** for repositories under `meta-llama/` (the 1B and the 8B). It is read from the
  environment only, never printed, logged or written, never put in the env file (`scripts/_env.sh` refuses it) and not
  passed to the conversion tools, which run with `HF_HUB_OFFLINE=1`. The 70B (NousResearch mirror) and the RedHatAI
  repositories are public. Without a token for a gated repository the command stops before any network call and creates
  nothing ("needs HF_TOKEN"). That `meta-llama/` is the only gated namespace is an assumption (ADR-029).

### 6.3 Commands

```bash
export HF_TOKEN=...      # in an interactive shell only; never in a file
scripts/prepare-models.sh llama-3.2-1b --checkpoint fp32 --record-revision \
    --llamacpp-source DIR --tinyllama-source DIR       # all three families, llama.cpp first
scripts/prepare-models.sh llama-3.2-1b --checkpoint q8 \
    --llamacpp-source DIR --tinyllama-source DIR       # needs the tinyllama fp32 artifact from the line above
git diff configs/models/llama-3.2-1b.yaml              # review and commit the recorded revision
unset HF_TOKEN
```

`scripts/prepare-models.sh` is a thin wrapper of `bench prepare` (`bench prepare --help`); `--engine
llamacpp|tinyllama|vllm` limits a call to one family. TinyLlama.c Q8 needs the `llamacpp q8` and `tinyllama fp32`
artifacts of the same revision first; the command checks this before it touches the network. Exit status 0 means
prepared or already up to date; 2 means refused.

### 6.4 Revisions and refusals

- **Revisions.** The 70B (`NousResearch/Meta-Llama-3.1-70B-Instruct@d50656ee28e2c2906d317cbbb6fcb55eb4055a84`, the prior
  art's mirror, kept for comparability) and every RedHatAI snapshot are pinned in `configs/models/*.yaml`. The 8B and 1B
  are gated and their `revision` is `null` until the first preparation with a token. A null revision makes `bench prepare`
  print what `main` currently is and fail; `--record-revision` writes it into the YAML (the model, its tokenizer and the
  artifacts derived from its repository) and continues. The change stays in the working tree for you to review and
  commit: `prepare` never commits. A run needs a pinned revision.
- **Tokenizer.** `tokenizer.json` alone is fetched first; its sha256 must equal the hash recorded for the model in
  `configs/workloads/manifests/*/index.json`. The recorded values are those of ungated mirrors. If the official
  repository differs, `prepare` refuses (`TokenizerMismatch`) and prints both hashes: that is a finding to report, and the
  manifests are rebuilt with `bench.workloads`, not edited. A model absent from every index is a warning, not a refusal.
- **Complete snapshot.** Every file of the Hub listing at the pinned commit, except `original/*`, must be present with its
  listed size; vLLM files are also compared with the Hub's LFS sha256.
- **Existing artifacts are never overwritten (rule 4).** An intact artifact made from the same inputs prints `up-to-date`
  and nothing runs (its files are re-hashed). A different one, or a directory without `artifact.json`, is refused with the
  differences; `--move-aside` renames it to `<family>.<UTC stamp>` and prepares a new one.
- **No partial artifacts.** Work happens in `.<family>.partial-<stamp>/` next to the target and is renamed when
  `artifact.json` is written; a failure removes that staging directory only.

## 7. Order of work on a new node

1. `scripts/setup-venv.sh`; write the env file; `source scripts/_env.sh`; `bench check --topology --configs`.
2. `bench build llamacpp`, `tinyllama`, `vllm`, `vllm-hbm` on a compute node (section 5); read `options.amx_compiled` in
   each record.
3. `scripts/prepare-models.sh` for the model (section 6).
4. The token-ID manifests are in the repository; their corpus and tokenizer pins are in [workloads.md](workloads.md).
5. A cell or a campaign: [running.md](running.md). `bench plan <campaign>` shows the cells, the skips and the estimate first.

## 8. What was run locally for this page

On macOS (Apple M4: no NUMA, no AMX), 2026-11-30, at the commit that introduced this page:

| Command | Result |
| --- | --- |
| `scripts/setup-venv.sh`, then `.venv/bin/python -m pytest -q` | environment created; 1146 passed, 6 skipped |
| `bench check --configs` | 21 schema-1.0 files, 0 errors, 2 warnings (the null 8B and 1B revisions) |
| `bench check --topology` | one synthetic node and the warning "placement is not provable on this machine" |
| `bench build --help`, `bench prepare --help` | the options named above |
| `bench build vllm --dry-run`, `bench build vllm-hbm --dry-run` | the plan: pinned image, `build-vllm.sh --image … --out <staging>`, programs `vllm_driver.py` and `image`, two separate build directories |
| `bench build tinyllama --dry-run --source-repo <clone>` | `git archive` of the pinned commit, commit present, programs `tinyllama_driver_fp32` and `tinyllama_driver_q8` |
| `bench build llamacpp --dry-run` without `--source-repo` | refused, naming `--source-repo` and `--clone` |
| `BENCH_CONFIG=configs/cluster/cresco8.example.env bash -c 'source scripts/_env.sh'` | refused with status 2: placeholders on seven lines (the unedited template) |
| `source scripts/_env.sh` with `BENCH_CONFIG` unset | refused with status 2 |

`build-llamacpp.sh`, `build-tinyllama.sh` and the real `bench prepare` were not run for this page; their local tests are
named in V-LC-1, V-TL-1, V-BUILD-1 and V-PREP-1.

## 9. Not verified

- Any build on the cluster: GCC 14 and the pin, AMX compiled and usable, the TinyLlama.c driver build at `c5c73e3`, the
  vLLM image pull and start (V-LC-1, V-TL-1, V-VLLM-1; R-04 to R-06).
- The real converters on real weights, the official `tokenizer.json` hashes, and the Q/K row order of TinyLlama.c's export
  against the GGUF converter's (V-PREP-2, V-TL-2, R-13).
- Disk and memory needed by the 70B artifacts.

## 10. Absorbed from the old setup guide

`docs/history/02_ENVIRONMENT_AND_MODEL_SETUP.md` described the old harness: native, Docker and Apptainer providers, `llm-bench
prepare-model`, GGUF F16 and Q4_K_M variants made with `llama-quantize`, `sapienza.env`. What is still valid is here:
separate locations for repository, caches, artifacts and results; interactive-only access to gated models with the token
never in a file; preparation outside timed runs; artifacts reused only when their provenance matches; one record of source
commit, converter and checksums per artifact. The rest went with its code (`docs/refactor/INVENTORY.md`), and the file is
now `docs/history/02_ENVIRONMENT_AND_MODEL_SETUP.md`.
