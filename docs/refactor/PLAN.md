# Plan: phases → work packages

Source of truth: `BRIEF.md`. Decisions: `DECISIONS.md`. Questions: `OPEN_QUESTIONS.md`. State: `STATUS.md`.
Nothing in Phase 1 starts before Lucian's go at the Phase 0 checkpoint.

## Conventions for every WP

- Branch `refactor/wp-<n>-<slug>` from the current `refactor/three-engine`, worktree under `../benchmark-wt/wp-<n>`.
- Owned paths are exclusive while the WP runs. Anything else is read-only for it; a needed change outside its paths is
  reported, not made.
- Test command (until WP-1.2 lands a venv): `PYTHONPATH=src <python> -m pytest -q`. After WP-1.2:
  `.venv/bin/python -m pytest -q` (pyproject sets `pythonpath = ["src"]`).
- Every WP: tests green, docs for what it built, `VALIDATION.md` rows for every feature it touched (implemented /
  locally tested / needs cluster + the exact check), `null`-with-warning wherever data can be missing, report in the
  brief §11.4 format. Conventional commits, repository identity, no tool names or co-author trailers.
- At most 4 WPs in parallel. The manager reviews each diff, runs the tests in the worktree, merges `--no-ff`, logs in
  `LOG.md`.

Note (after WP-1.1): WP-1.1 created first versions of `configs/engines/*`, `configs/models/llama-3.*.yaml`,
`configs/workloads/*.yaml` and `configs/campaigns/pilot.yaml`. The later WPs that own those paths (WP-2.1, WP-2.2,
WP-3.3, WP-3.5, WP-3.6) edit these files instead of creating them; the schema itself stays WP-1.1's contract.

## Dependency graph

```
WP-1.0 ─┬─ WP-1.1 ─┬─ WP-1.2 ─┬─ WP-2.1 ── WP-2.2 ── WP-2.3 (needs Q-02)
        │          │          │
        └─ WP-1.3 ─┘          ├─ WP-3.1 ── WP-3.2
                              ├─ WP-3.3 ── WP-3.4
                              ├─ WP-3.5
                              ├─ WP-3.6 (after 3.1 driver CLI is fixed by WP-1.1)
                              └─ WP-4.1, WP-4.2, WP-4.3
WP-3.x + WP-4.x ── WP-5.1 ── WP-5.2 ── WP-6.1 ── WP-6.2 ── WP-7.1 ── WP-7.2 ── WP-7.3
```

Interfaces fixed in WP-1.1 (config schema, trace schema, engine base class, driver CLI contract, results layout) are
what lets Phases 2–4 run in parallel. Changing them later is a manager decision with an ADR.

---

## Phase 1: skeleton

### WP-1.0 — Tree moves and dead-path removal (Haiku)
- **Depends on:** Lucian's go; Q-03 answered (or default).
- **Owns:** every path listed in `INVENTORY.md` with verdict `history` or `delete` **except** Python modules imported by
  live code; `src/llm_bench/ → src/bench/` (rename only); `docs/history/`; `assets/`; `configs/profiles/`;
  `configs/workloads/fixed_*`; old `scripts/*cresco8*`; `.gitignore` (per ADR-001).
- **Does:** `git mv` the package to `src/bench` and fix imports/logger name (`bench`); move history docs and
  `fixed_*` workloads to `docs/history/`; delete the banner, GPU/CUDA profiles, cache/ISA-pinned profiles, old campaign
  scripts; remove `test_config.py:20-76` premises together with the files they count (rule 8); mark each row of
  `INVENTORY.md` "done (WP-1.0, <commit>)".
- **Acceptance:** the remaining old tests pass (count reported; the drop from 84 equals the tests listed as removed in
  `INVENTORY.md` §4); `git grep -n llm_bench` is empty outside `docs/history/`; no logic changed (diff review).
- **Docs:** `INVENTORY.md` rows; `docs/history/README.md` (what is there and why).

### WP-1.1 — Core contracts (Opus)
- **Depends on:** WP-1.0.
- **Owns:** `src/bench/config.py`, `src/bench/trace.py`, `src/bench/engines/base.py`, `configs/{engines,models,
  workloads,placements,campaigns}/` schema examples (one file each, more come later), `docs/results-format.md`,
  `tests/test_config.py`, `tests/test_trace.py`.
- **Does:** the config schema (engine / model / workload / placement / campaign, strict fields, `schema_version`);
  the trace schema of ADR-003 (requests.jsonl line, markers.jsonl line, clock anchor) with a validator; the `Engine`
  base class (prepare → command/env for a cell → launch → collect trace → teardown) and the **driver CLI contract**
  (arguments: model path, manifest path, lengths, cap, W, R, prewarm seconds, control pipe, output dir; outputs:
  `requests.jsonl`, `markers.jsonl`, `engine/`); the run-id rule; the results layout of brief §7 + ADR-020 written
  field by field with units in `docs/results-format.md` (`schema_version: "1.0"`).
- **Acceptance:** schema round-trip and rejection tests; a hand-written fixture trace validates and a corrupted one
  fails with a named reason; `docs/results-format.md` covers every file of §7. **Shown to Lucian (Q-10) before any
  Phase 3 merge.**

### WP-1.2 — CLI, fake engine, store (Sonnet)
- **Depends on:** WP-1.1.
- **Owns:** `src/bench/cli.py`, `src/bench/store.py`, `src/bench/engines/fake.py`, `src/bench/logging.py`,
  `src/bench/__init__.py`, `pyproject.toml`, `scripts/setup-venv.sh`, removal of `api_client.py`, `runner.py`,
  `results.py`, `measurements.py`, `backends.py`, `providers.py` (logic worth keeping is copied into the target files
  listed in `INVENTORY.md` first), `tests/test_cli.py`, `tests/test_store.py`, `tests/test_fake_engine.py`, removal of
  `tests/test_results.py`, `tests/test_measurements.py`, the obsolete parts of `tests/test_modular_runtime.py`.
- **Does:** `bench prepare|build|plan|run|campaign|check` (subcommands not yet implemented exit with a clear "not
  implemented (WP-x.y)" message); `bench run --engine fake` produces a complete run directory under
  `results/_local/` that matches `docs/results-format.md`; the fake engine emits deterministic traces with
  configurable jitter and can simulate failures (wrong token count, merged stream item, crash); store never overwrites
  (rule 6).
- **Acceptance:** `scripts/setup-venv.sh` creates `.venv`; `.venv/bin/python -m pytest -q` green;
  `.venv/bin/bench run --engine fake --model llama-3.2-1b --checkpoint fp32 --placement ddr-1s --workload smoke` writes
  a valid run; running it twice gives two run ids.

### WP-1.3 — Topology and placement (Opus)
- **Depends on:** WP-1.0 (parallel with 1.1/1.2).
- **Owns:** `src/bench/topology.py`, `src/bench/placement.py`, `tests/test_topology.py`, `tests/test_placement.py`,
  `tests/fixtures/topology/`, `docs/hardware.md` (first version).
- **Does:** ADR-018 discovery from a sysfs root (injectable for tests): CPU nodes, memory-only nodes, socket per CPU,
  HBM↔CPU-node pairing by NUMA distance, Flat/Cache/SNC detection, SMT, `MemTotal` per node; ISA flags (from
  `hardware.py`). `placement.py` resolves `hbm-1s|hbm-2s|ddr-1s|ddr-2s` to per-rank `{cpus, cpu_nodes, mem_nodes}`
  and raises a named error when a treatment is impossible on the node (e.g. `hbm-*` on a laptop). Fixtures: Xeon Max
  Flat Quadrant (4 nodes), Flat SNC4 (16 nodes), Cache (2 nodes), SMT-on variant, a 1-node laptop, and a `virtual`
  topology for TL local runs.
- **Acceptance:** tests on every fixture; `git grep -nE "node[s]?\s*=\s*\[?[0-9]"` finds no node literals in
  `src/`; `bench check --topology` prints the discovered model on the laptop.

Manager, in Phase 1: `CLAUDE.md` (short standing rules), `.gitignore` per ADR-001, `STATUS.md`/`LOG.md`.

---

## Phase 2: workloads

### WP-2.1 — Token-ID manifests and suites (Sonnet)
- **Depends on:** WP-1.2; Q-06.
- **Owns:** `src/bench/workloads.py`, `configs/workloads/*.yaml`, `configs/workloads/manifests/`,
  `scripts/fetch-corpus.sh`, `tests/test_workloads.py`, `docs/workloads.md` (first version).
- **Does:** ADR-015: fetch and pin the corpus; tokenize once per distinct `tokenizer.json` sha256 (special tokens
  off, one BOS); write the prefix-nested manifest with per-length sha256 over uint32-LE ids; suite YAMLs with tags,
  caps (`ceil128(in+out)`), and a source citation per shape.
- **Acceptance:** rebuilding a manifest is byte-identical; every length's hash verifies; one BOS, no id ≥ 128000
  after index 0; a test that the 1B, 8B, 70B tokenizers' hashes are recorded (computed locally where a tokenizer is
  available, `null` + warning otherwise).

### WP-2.2 — Capacity and cost estimator, `bench plan` (Sonnet)
- **Depends on:** WP-2.1, WP-1.3.
- **Owns:** `src/bench/estimate.py` (tree amendment, see note), `configs/campaigns/{pilot,core,full}.yaml`,
  `tests/test_estimate.py`, the `plan` subcommand body in `cli.py` (single function, coordinated with the manager).
- **Does:** ADR-017 capacity per cell, `skip: capacity` with the numbers; wall-clock estimate per cell and campaign
  using the formula and the sourced rates in `phase0/workloads-capacity-cost.md` §5, every rate labelled with its
  source or "assumption".
- **Acceptance:** `bench plan pilot|core|full` prints cells, skips with reasons and totals; golden test against the
  Phase 0 table (70B FP32 `hbm-*` skip; 70B TL Q8 `hbm-2s` skip; 8B FP32 TL `hbm-1s` max context 97024).

Note: `estimate.py` is added to the ADR-001 list so capacity code does not share `workloads.py` with WP-2.1.

### WP-2.3 — Long-prompt importer (Sonnet)
- **Depends on:** WP-2.1; Q-02.
- **Owns:** `tools/long_prompt/`, `scripts/fetch-long-prompt.sh`, `configs/workloads/long-prompt.yaml`,
  `tests/test_long_prompt.py`.
- **Does:** generate (RULER) or fetch (fallback) the dataset outside git, apply one fixed template, tokenize, cut to
  the target lengths by a documented rule, record dataset revision/seed and sample ids; commit only manifests whose
  licence allows it.
- **Acceptance:** reproducible manifests from the recorded inputs; licence note in `docs/workloads.md`.

---

## Phase 3: engines (parallel; at most 4 at once)

First wave: WP-3.1, WP-3.3, WP-3.5, WP-4.1. Second wave as slots free: WP-3.2, WP-3.4, WP-3.6, WP-4.2, WP-4.3.

### WP-3.1 — Native timing core + TinyLlama.c driver (Opus)
- **Depends on:** WP-1.1 (driver contract, trace schema).
- **Owns:** `drivers/common/`, `drivers/tinyllama_driver.c`, `drivers/CMakeLists.txt`, `scripts/build-tinyllama.sh`,
  `docs/requests/tinyllama.md`, `tests/drivers/test_tinyllama_driver.py`.
- **Does:** port `TL@6647545:tools/xengine70/bench.h` into `drivers/common/bench.h` + `bench.c` with ADR-003
  (per-token stamps, markers, realtime anchor), ADR-013 prewarm, W/R loop, control pipe between requests (ADR-016),
  own argmax, exact output count; TL driver per ADR-006 (FP32 and Q8 targets); placement evidence via
  `engine_kv_stats`; the request document (J.1–J.4).
- **Acceptance:** builds on macOS against TL `c5c73e3` with scalar kernels; runs a synthetic TL model (TL's
  `tests/support/fixtures.py`) and, if available locally, the 1B FP32 export with `LLAMA_TOPOLOGY=virtual:1x4`;
  output validates with `bench.trace`; exactly `output_tokens` per request; greedy tokens equal TL's own `run` output
  for the same ids (where the CLI can be fed them).

### WP-3.2 — llama.cpp driver (Opus)
- **Depends on:** WP-3.1 (`drivers/common/`).
- **Owns:** `drivers/llamacpp_driver.cpp`, `scripts/build-llamacpp.sh`, `tests/drivers/test_llamacpp_driver.py`.
- **Does:** ADR-005 driver on the shared loop; build script for the pin with AMX on a compute node (`GGML_NATIVE=ON`,
  `GGML_OPENMP=OFF`, gcc ≥ 14 check) and a CPU-only build locally (`GGML_METAL=OFF`); records commit, compiler,
  flags, ISA.
- **Acceptance:** local CPU-only build of `b12864`; 1B F32 GGUF smoke (if prepared locally) with exact counts;
  `llama-bench` cross-check runs; trace validates.

### WP-3.3 — vLLM driver and adapter (Sonnet)
- **Depends on:** WP-1.1, WP-1.3.
- **Owns:** `drivers/vllm_driver.py`, `src/bench/engines/vllm.py`, `configs/engines/vllm.yaml`,
  `configs/engines/vllm-hbm.yaml`, `scripts/build-vllm.sh`, `tests/test_vllm_engine.py`, `docs/engines/vllm.md`
  (first version).
- **Does:** ADR-004 in-process `AsyncLLM` driver (and `--vllm-mode server` cross-check); ADR-007 environment
  (explicit `VLLM_CPU_OMP_THREADS_BIND` from `placement.py`, KV bytes, prefix caching off, never `OMP_PROC_BIND`);
  Apptainer command for the pinned image digest; merged-item detection.
- **Acceptance:** unit tests with a fake `AsyncLLM` (single and merged items); dry-run command dump for every
  placement on the Quadrant and SNC4 fixtures; a real local run only if Q-12 allows.

### WP-3.4 — vLLM HBM patch (Opus)
- **Depends on:** WP-3.3, WP-1.3.
- **Owns:** `patches/`, `src/bench/engines/vllm_patch.py`, `tests/test_vllm_patch.py`, `tests/fixtures/vllm/`.
- **Does:** ADR-007 generalized patch (`BENCH_VLLM_MEMORY_NODES`, list per rank, `determine_available_memory`),
  apply-and-hash function, bind-mount wiring, the placement check that names the variant that ran.
- **Acceptance:** the patch applies to the vendored `cpu_worker.py` of `v0.34.0` (Apache-2.0, notice kept); unit test
  of node-list selection on Quadrant and SNC4 fixtures; `patches/README.md`.

### WP-3.5 — Model preparation (Sonnet)
- **Depends on:** WP-1.2; Q-04, Q-07.
- **Owns:** `src/bench/prepare.py`, `scripts/prepare-models.sh`, `tools/repack_q8.py`, `configs/models/*.yaml`,
  `tests/test_prepare.py`, `tests/test_repack_q8.py`.
- **Does:** adapt `preparation.py`: pinned revisions, F32 and Q8_0 GGUF straight from the snapshot
  (`convert_hf_to_gguf.py --outtype f32|q8_0`), TL `fp32-v3` export and the generalized gs32 repack (any Llama 3 size,
  tied embeddings), vLLM W8A8 snapshot fetch, provenance manifest with sha256 of every artifact and the tokenizer.
- **Acceptance:** provenance tests carried over; repack test on a synthetic GGUF (tied and untied) proves
  byte-identical int8 blocks and scales; local 1B preparation if `HF_TOKEN` is available, otherwise "needs token".

### WP-3.6 — llama.cpp and TinyLlama.c adapters, `bench build` (Sonnet)
- **Depends on:** WP-1.1, WP-1.3 (contract only; drivers can land in parallel).
- **Owns:** `src/bench/engines/llamacpp.py`, `src/bench/engines/tinyllama.py`, `src/bench/build.py`,
  `configs/engines/{llamacpp,tinyllama}.yaml`, `tests/test_native_engines.py`, `docs/engines/{llamacpp,tinyllama}.md`
  (first versions).
- **Does:** ADR-011 and TL settings: commands, env (`LLAMA_*` recorded), numactl from `placement.py`, dry-run dump;
  `bench build` records build provenance.
- **Acceptance:** dry-run dumps for every placement × fixture match golden files; no node literal in code.

---

## Phase 4: monitoring (parallel with Phase 3)

### WP-4.1 — perf groups and slicing (Opus)
- **Owns:** `src/bench/monitor/perf.py`, `src/bench/monitor/markers.py`, `tests/test_perf.py`,
  `tests/fixtures/perf/`.
- **Does:** MEM and COMPUTE groups from `phase0/tinyllama-prior-art.md` §F (exact strings), resolved and checked
  against `perf list` at run time; `perf stat -a --per-socket -I 200 -x,` per request window driven by the control
  pipe; enabled/running ratio per event; idle baseline; slicing by markers with prorated partial intervals; `null`
  + warning when perf or an event is missing.
- **Acceptance:** fixture CSVs (hand-made from the prior-art format) slice to known totals; a missing-permission run
  yields `null` fields with the reason.

### WP-4.2 — RAPL, process sampling, power (Sonnet)
- **Owns:** `src/bench/monitor/rapl.py`, `src/bench/monitor/process.py`, `tests/test_rapl.py`,
  `tests/test_process.py`.
- **Does:** per-socket package and DRAM energy from powercap with wrap handling; RSS/peak RSS sampling; idle
  baseline; series to `power.csv.gz`.
- **Acceptance:** fake powercap tree tests (wrap, missing domain → `null`).

### WP-4.3 — Placement evidence (Sonnet)
- **Owns:** `src/bench/monitor/placement.py`, `tests/test_placement_evidence.py`, `tests/fixtures/numa/`.
- **Does:** `numastat -p` and `/proc/<pid>/numa_maps` snapshots after load and after the run, per process and per
  vLLM worker; per-node bytes by tier; TL placement report stored; requested-vs-measured comparison inputs for
  `checks.py`.
- **Acceptance:** parser tests on recorded text fixtures; graceful `null` on macOS.

---

## Phase 5: metrics and checks

### WP-5.1 — Metrics (Opus)
- **Owns:** `src/bench/metrics.py`, `tests/test_metrics.py`, `tests/golden/`.
- **Does:** brief §4.4 and §4.5 derived metrics from traces and sliced counters; aggregation over R; CV flag > 5%.
- **Acceptance:** golden-file tests from fixture traces with hand-computed values.

### WP-5.2 — Checks, agreement, index (Sonnet)
- **Owns:** `src/bench/checks.py`, the `index.csv` writer in `store.py` (coordinated), `tests/test_checks.py`.
- **Does:** §4.6 checks (exact length, manifest hash, placement thresholds, per-phase AMX, no multiplexing, merged
  stream items); cross-engine first-divergence index; `status: invalid` with reasons; append-only `index.csv`.
- **Acceptance:** each check has a passing and a failing fixture.

## Phase 6: campaign and Slurm

### WP-6.1 — Campaign runner (Sonnet)
- **Owns:** `src/bench/campaign.py`, `tests/test_campaign.py`.
- **Does:** resumable, one cell at a time, never overwrites; `bench campaign <name> --dry-run` prints the exact
  commands; idle baseline per campaign.
### WP-6.2 — Slurm and cluster config (Sonnet)
- **Owns:** `slurm/`, `configs/cluster/cresco8.example.env`, `scripts/_env.sh`.
- **Does:** `run-cell.sbatch`, `run-campaign.sbatch`; every cluster value from the git-ignored env file;
  placeholders only in the example.
- **Acceptance:** `bench campaign pilot --dry-run` on the laptop with the example env and a Quadrant fixture prints
  the full command list.

## Phase 7: docs and hand-off

- **WP-7.1 (Sonnet):** the full `docs/` tree of brief §10; README; `VALIDATION.md` runbook complete.
- **WP-7.2 (Haiku):** link, path and reference checks; consistency pass between docs and code.
- **WP-7.3 (Opus, fresh):** independent review with only the brief and the repository; findings fixed by WPs.
