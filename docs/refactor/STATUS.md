# Refactor status

Live board for the three-engine refactor. The brief is `docs/refactor/BRIEF.md`.
Last update: 2026-12-02.

## Phase

**Exploratory campaign — 2026-12-02 (in progress; brief: `main-agent-instructions.md`, not committed).** Plan:
1. Orient (done): both flat nodes idle and accept jobs; 8B and 70B fp32/q8 artifacts for all three families and the three builds are on the cluster; TinyLlama.c `develop` is at `b227bf5`.
2. Phase A in parallel worktrees: A1 metrics audit (`docs/explore/METRICS_AUDIT.md`), A2 `hybrid-1s`/`hybrid-2s` placements (tier `hybrid`, TinyLlama.c only) and the `tinyllama-rows` variant (`variant: hybrid-rows`), A3 `explore-q8`/`explore-fp32` campaigns and `submit-campaign.sh --cells-from`; TinyLlama.c pin bump to `b227bf5` (revert to `c5c73e3` if it fails).
3. Hybrid smoke cells on a node (8B Q8 `hybrid-1s`, 70B Q8 `hybrid-2s`, both TinyLlama.c variants), then `bench plan` against the ≤ 22 node-hour budget (trim ladder of the brief §5.4).
4. Phase B: `explore-q8` split into two disjoint cell lists, one per flat node, then `explore-fp32`; R = 3, prewarm 30 s.
5. Phase C: tables outside the repository (`../bench-analysis/`), refreshed after each runner report; then this section gets the results.

State 2026-12-02 19:55 CET: Phase A merged (A1 audit: nothing to capture beyond hybrid; A2 hybrid tier and `tinyllama-rows`, ADR-044 proposed; A3 campaigns, `--cells-from`, `split-cells.py`); TinyLlama.c pinned at **`b227bf5`** (pin-check cell valid); the four hybrid proof cells are `valid` with both tiers used (LOG). `explore-q8` (144 cells, 12.8 node-h planned) is running on both flat nodes. `explore-fp32` is trimmed by ladder steps 1–4 (13.2 node-h planned) but the total (≈ 26 node-h) is still over the ≈ 22 target, so it was put to Lucian (brief §8): **"Hold FP32"** until he has seen the Q8 tables.

**Smoke campaign — 2026-12-02 (`smoke`, one flat node).** The `smoke` campaign (configs/campaigns/smoke.yaml: the `smoke` suite, 32x8 and
128x16, on every model, checkpoint class, engine and placement of `full`, with its reduced 70B set) ran to the end on a
flat node: 118 cells (96 of 1B and 8B, 22 of 70B), **118 `valid`**, none invalid, none retried. Measured from the cells' own
files: the placement share is at least 0.870 on 1B and 8B (patched vLLM 1B `hbm-2s`; every other group 0.90 or more,
llama.cpp and TinyLlama.c 0.994 to 1.000) and 0.954 to 1.000 on 70B, so 0.70 (ADR-042) has headroom on 8B and on two
ranks (SNC4 not run); no perf window multiplexed (`no_multiplexing` passes in all 118); `amx_prefill` is attested on
every q8 cell (the fp32 passes are "AMX is not expected in prefill; nothing required", counter 0.0, so they attest nothing).
Warnings, not failures: `cv` 66 of 96 on 1B/8B (6 requests of 8 or 16 tokens) and 3 of 22 on 70B; `amx_unexpected`
(AMX busy in decode) on every vLLM q8 cell that was judged: 12 of 96, 6 of 22. Leads for the real campaigns, not
results (8 and 16 output tokens): llama.cpp decodes much slower on two sockets than on one (1B q8 `hbm-1s` 177 tok/s,
`hbm-2s` 50; 8B fp32 16.4 and 7.9; shares about 1.0, so it is not the memory tier, probably thread layout across
sockets), while TinyLlama.c about doubles; 70B q8 decode: TinyLlama.c `ddr-2s` 6.0 tok/s, patched vLLM `hbm-2s` 6.6 to 6.9, llama.cpp 2.5
to 3.0. Wall time: 3 h 05 min for the 96 cells and 2 h 34 min for the 22, mostly model loads (up to 11 min for a 70B vLLM
cell). Still open: the llama.cpp two-socket slowdown, whether vLLM q8 decode may use AMX (ADR-012), the SNC4 and rank checks
of the threshold, Q-10, R-21.

**Cluster day 1 — 2026-12-01 (first real run on CRESCO8; one flat node only).** The checkout was cloned on the cluster, the
three engines built (llama.cpp and TinyLlama.c with AMX compiled, vLLM image pulled by digest), the 1B model prepared for all
three families (fp32 and q8), and a smoke cell (`smoke` 32x8) run on every engine. After the fixes below all cells are `valid`:
fp32 `ddr-1s` (all three), q8 `ddr-1s` (all three, `EXE.AMX_BUSY` seen in prefill), fp32 `hbm-1s` (llama.cpp and TinyLlama.c
99.9% of memory on HBM, patched vLLM 80%, stock vLLM 0%: the R-09 expectation), and the Slurm path (R-12) with one cell.
Findings, each fixed on its own branch and merged into `develop`: (1) `build-vllm.sh` pulled `REPO:TAG@sha256:`, which
Apptainer 1.4.0 refuses (V-VLLM-1); (2) the official 1B `tokenizer.json` differs in bytes from the mirror the manifests were
built from, with identical vocabulary and merges, so the 1B was re-pinned to the official repository and the manifests rebuilt
with unchanged token ids (V-WL-2); (3) the perf monitor sent SIGINT to `sudo perf` from the same process group, sudo did not
relay it, and an orphaned root perf shared the core counters with the next request (`no_multiplexing` at 49%, and slower
engines): the child now starts in its own session (V-PERF-1, R-02); (4) under `--cleanenv` the vLLM container used the user's
AFS home with dangling links: the container gets a fresh node-local `--home` per run. Environment findings, not repository
bugs: compute nodes have no outbound network (clones, the image pull and `bench prepare` run on the login node);
`module load gcc/gcc14` puts a `sudo` wrapper first on `PATH` and breaks `sudo -n perf` (modules only for builds);
the store file system has a 95 GB project quota (models live on scratch, `BENCH_MODEL_ROOT`). The first `bench prepare`
resolved the 1B revision (`9213176…`, committed). Still open: Q-10, the 70B models, the
campaign beyond the smoke cells. `placement_threshold` is 0.70 in the shipped campaigns (ADR-042, Lucian, 2026-12-01), chosen from the shares in V-VLLM-9
and V-CHK-2. Its first re-measurement failed the patched vLLM 1B q8 cell (0.665: the share counts auxiliary processes on
socket 1; the worker is 95%): fixed by taking the share over the worker processes (ADR-042 amendment 2, Lucian: "Fix
measurement"; the value stays 0.70). Checked on hardware the same day: patched vLLM 1B q8 passes at 0.946 (was 0.665), fp32 at 0.971,
llama.cpp q8 at 0.998, and both vLLM cells name the variant `hbm-patched` (V-CHK-2).

**Phase 7 — done (2026-12-01; started 2026-11-30; Lucian: "Start Phase 7 when Phase 6 is merged").** WP-7.1 is split in two
with disjoint files: WP-7.1a (README, `docs/README.md`, overview, running, metrics, VALIDATION §2 runbook) and WP-7.1b
(setup, hardware, workloads, engines; retires `docs/02_*`/`docs/03_*` to `docs/history/`). WP-7.2 builds the link and
consistency checker (`tools/check_docs.py`) in parallel; the manager runs it on the new docs after 7.1 merges. WP-7.3
(fresh Opus review with only the brief and the repository) follows. WP-7.1a/b, WP-7.2 and WP-7.3 are done; the review's 20 findings
(`docs/refactor/REVIEW.md`) are being fixed in R-1..R-4: all four are merged (`REVIEW.md` has the fix of each
finding). Final state after follow-ups (a)/(b) and `bench publish`: 1291 passed, 6 skipped; ruff and `tools/check_docs.py` clean. F2 is plumbing only: the
threshold is `null` until Lucian chooses it. Everything is local; nothing is cluster-validated.

**Phase 6 — done (2026-11-30).** WP-6.1 (`bench campaign`), WP-6.2 (Slurm scripts, `cresco8.example.env`,
`scripts/_env.sh`), F-1 and the manager integration I-4 merged. `slurm/submit-campaign.sh --dry-run` ran end to end
with the real `bench campaign` on the `quadrant-flat` fixture (8 runnable cells of `pilot`, one `sbatch` line each).
Everything is local: no cluster job was submitted, and nothing here is cluster-validated (V-CAMP-*, V-SLURM-*, R-12).

**Phase 5 — done (2026-11-30).** WP-5.1 (metrics), WP-5.2 (checks, agreement) and I-3 (finalize) merged; the bye
contract fix (driver contract 1.1) merged after it.

**Phases 3 and 4 — done (started and merged 2026-11-30).** Lucian said "Start Phase 3", then "Start Phase 4 in
parallel" and chose to lift the parallel-WP cap from 4 to 7 (brief §11.3) for it. Phase 3 first wave: WP-3.1, WP-3.3,
WP-3.5, WP-3.6; WP-3.2 follows WP-3.1, WP-3.4 follows WP-3.3. Phase 4: WP-4.1, WP-4.2, WP-4.3. Before each wave the
manager fixed the shared interfaces: build and model stores (ADR-026, `bench.artifacts`) and the monitor interface
(ADR-031, `bench.monitor`; the manager wires monitors into the store after Phase 4 merges). No model weights are
downloaded (`HF_TOKEN` is not set); local tests use synthetic fixtures. Lucian (2026-11-30): "Merge them now, I'll review the format later" —
result-writing merges (I-1, I-2, I-3) no longer wait for his review of `docs/results-format.md` (Q-10); his review
later may change the format (schema bump + migration note if campaign results exist by then).

Phase 2: workloads — done (2026-11-30).

Deviation from `PLAN.md`: the plan lists WP-2.2 as depending on WP-2.1. The estimator needs only the suite shapes
(already in `configs/workloads/*.yaml` and parsed by `config.py`), not the manifests, so the two run in parallel. If
WP-2.1 changes a shape, WP-2.2 is rebased on it before its merge.

Phase 1: skeleton — done (2026-11-30).

Phase 0 done; Lucian said "go with defaults" on 2026-11-30, so every `OPEN_QUESTIONS.md` default and every pending
ADR is accepted.

Integration branch: `refactor/three-engine` (from `develop` at `0ed09ae`). Pushed to `origin` on 2026-12-01 at Lucian's request (new branch `origin/refactor/three-engine`); merged into `develop` with `--no-ff` on 2026-12-01 (Lucian: "so let's merge into develop"). `CLAUDE.md` removed afterwards
(Lucian: not needed any more); its rules are cited from brief §12 and ADR-041.

## Phase 0 outputs

| File | Content |
| --- | --- |
| `PLAN.md` | phases → WPs with model, owned paths, dependencies, acceptance criteria |
| `INVENTORY.md` | every tracked file: keep 2 / adapt 31 / delete 24 / history 16 |
| `DECISIONS.md` | 22 corrections to the brief (Part A) and ADR-001 … ADR-021 (Part B); 5 need Lucian |
| `OPEN_QUESTIONS.md` | Q-01 … Q-12 with proposed defaults |
| `VALIDATION.md` | feature status table (all "—") and the first-day cluster runbook draft |
| `phase0/` | the four discovery notes with citations |

## Work board

| WP | Title | Model | Branch / worktree | State | Last update |
| --- | --- | --- | --- | --- | --- |
| P0-inventory | Inventory of this repository | Sonnet | none (read-only) | done | 2026-11-30 |
| P0-priorart | Mine `TinyLlama.c@6647545` and `develop` engine API | Sonnet | none (read-only) | done | 2026-11-30 |
| P0-engines | Verify the engine facts marked "verify" | Opus | none (read-only) | done | 2026-11-30 |
| P0-workloads | Workloads, capacity and cost, long-prompt shortlist | Sonnet | none (read-only) | done | 2026-11-30 |
| WP-1.0 | Tree moves and dead-path removal | Haiku | merged (`2e8413a`) | done | 2026-11-30 |
| WP-1.1 | Core contracts: config, trace, engine base, results format | Opus | merged | done | 2026-11-30 |
| WP-1.2 | CLI, fake engine, store, old-code removal | Sonnet | merged | done | 2026-11-30 |
| WP-1.3 | Topology and placement | Opus | merged | done | 2026-11-30 |
| WP-2.1 | Token-ID manifests and suites | Sonnet | merged (`3011afe`); manifests built by the manager | done | 2026-11-30 |
| WP-2.2 | Capacity and cost estimator, `bench plan` | Sonnet | merged (`424dde4`) | done | 2026-11-30 |
| WP-2.3 | Long-prompt importer (RULER at `db43f92`) | Sonnet | merged (`5286713`) | done | 2026-11-30 |
| WP-3.1 | Native timing core + TinyLlama.c driver | Opus | merged | done (ADR-027 accepted; requests R-1..R-10 in `docs/requests/tinyllama.md`) | 2026-11-30 |
| WP-3.2 | llama.cpp driver | Opus | merged | done (ADR-036 accepted) | 2026-11-30 |
| WP-3.3 | vLLM driver and adapter | Sonnet | merged (`a59fe59`) | done (ADR-028 accepted; manager fix: SIF declared as the `image` program) | 2026-11-30 |
| WP-3.4 | vLLM HBM patch | Opus | merged | done (ADR-035; manager: driver verifies the imported `cpu_worker` hash) | 2026-11-30 |
| WP-3.5 | Model preparation | Sonnet | merged (`0ac00c8`) | done (ADR-029 accepted) | 2026-11-30 |
| WP-3.6 | llama.cpp and TinyLlama.c adapters, `bench build` | Sonnet | merged (`1807084`) | done | 2026-11-30 |
| WP-4.1 | perf groups and slicing | Opus | merged | done (ADR-032) | 2026-11-30 |
| WP-4.2 | RAPL, process sampling, power | Sonnet | merged | done (ADR-033) | 2026-11-30 |
| WP-4.3 | Placement evidence | Sonnet | merged | done (ADR-034) | 2026-11-30 |
| WP-5.1 | Metrics | Opus | merged | done (ADR-037 accepted; `itl_first_k = 8` is a recorded choice) | 2026-11-30 |
| WP-5.2 | Checks, agreement | Sonnet | merged | done (ADR-038 accepted) | 2026-11-30 |
| bye | Control pipe `bye` after `done n` (driver contract 1.1) | Sonnet | merged (`24b7224`) | done (ADR-034 amendment) | 2026-11-30 |
| I-3 | Metrics and checks at finalize | Opus (manager) | merged (`796d54e`) | done | 2026-11-30 |
| WP-6.1 | Campaign runner, `bench campaign`, idle baseline, agreement lock | Sonnet | merged (`3f409ce`) | done (ADR-039 accepted) | 2026-11-30 |
| I-4 | Idle baseline per node in the store, `index.csv` header race, Slurm wiring | Opus (manager) | `36db292`, `4e1e274` | done | 2026-11-30 |
| WP-6.2 | Slurm scripts, `cresco8.example.env`, `scripts/_env.sh` | Sonnet | merged (`9d984a0`) | done (ADR-040 accepted after the end-to-end dry run; V-SLURM-1..5, R-12) | 2026-11-30 |
| F-1 | Follow-ups: monitor warning fields, `metrics.py` per-group nulls and AMX totals | Sonnet | merged (`2c2f1c9`) | done | 2026-11-30 |
| WP-7.1a | Docs: README, index, overview, running, metrics, cluster runbook | Sonnet | merged (`4ebec06`) | done | 2026-12-01 |
| WP-7.1b | Docs: setup, hardware, workloads, engines; retire legacy guides | Sonnet | merged (`bb74b7a`) | done | 2026-12-01 |
| WP-7.2 | Docs link, path, CLI, ADR and V-row checker | Haiku | merged (`b17e333`); manager: record-file rule, strict repo test | done | 2026-12-01 |
| WP-7.3 | Fresh independent review (read-only; brief + repository only) | Opus | done; report in `docs/refactor/REVIEW.md` (1 blocker, 8 major, 11 minor/nit) | done | 2026-12-01 |
| R-1 | Review fixes: TinyLlama.c 2-socket threads (F1), vLLM prefix-cache hit (F11), AMX build check (F14), NaN logits (F17) | Opus | merged (`3f97469`) | done (driver contract 1.2, ADR-003 amendment) | 2026-12-01 |
| R-2 | Review fixes: placement threshold plumbing (F2), SIGTERM (F3), private env values (F4), protocol overrides + prewarm check (F5), in-flight resubmits (F15), dry-run paths (F16) | Opus | merged (`f07ff7f`) | done (ADR-038/039/040 amendments; V-RUN-1..4, V-SLURM-6, V-CAMP-5) | 2026-12-01 |
| R-3 | Review fixes: phase leakage (F6), perf RAPL energy fallback (F7), not-counted rows (F12), partial cover (F13) | Opus | merged (`08b6923`) | done (ADR-032/033/037/038 amendments) | 2026-12-01 |
| R-4 | Review fixes: results-format completeness (F9), cluster values in inventories (F10), comments (F18), SNC null (F19), guard tests (F20), vLLM frontend runbook step R-21 (F8) | Sonnet | merged (`46b6c6e`, `fbc37d2`) | done | 2026-12-01 |

## Manager integration backlog

Store changes no single WP owns; done by the manager once their inputs have merged.

- I-1 (done, `76f4362`): `bench run` passes the adapter's model path to `execute_cell` (today real engines get none);
  `run.yaml` `engine.build` from `Engine.describe()["build"]` + `build_block(cell)` instead of `null` +
  `build_not_recorded`; the adapter's `amx_expected(cell)` (ADR-030 refines ADR-012) written to `run.yaml` (today `plan.cell.amx_expected`; `amx_prefill` reads it); vLLM:
  `VllmEngine.resolve_model_path(plan)` and `engine.patch_records` into `store._engine_block` (WP-3.3).
- Follow-ups from I-2: (a) [done, `24b7224`, driver contract 1.1] `done n` → driver exits at once, so the `on_done` placement snapshot can lose the race on
  Linux (falls back to the last `on_ready`); fix = a `bye` line from the harness after `done n`, a contract amendment for
  all drivers; (b) nothing writes `<campaign>/idle/` yet (`idle.yaml` with `node`, `summary.json` per §6.3) — campaign
  runner (done: WP-6.1 writes it, I-4 reads it per node); (c) placement/RAPL/process text warnings lose `fields` — use perf's `code: message [fields]` form
  (F-1, done `2c2f1c9`).
- I-3 (done, `796d54e`): metrics and checks at finalize; `requests.jsonl` gets `metrics` once (driver bytes kept, one
  atomic replace); `checks.harness` always present; agreement campaign-only; adapter `collect` problems fail `trace_valid`.
- I-2 (done, merged): wire the Phase 4 monitors into `execute_cell` through the ADR-031 lifecycle. Notes from the
  reports: split `"code: message"` warnings into `{code, message, fields}`; fill `summary.power.idle_baseline` from
  the campaign's `idle/` run (`measure_idle_baseline`, WP-4.2); call `PlacementMonitor.on_done(n)` at `done n` (duck-typed,
  else the last request has no after-run snapshot); set `expect_engine_report=True` and `wrapper_argv` for TinyLlama.c;
  vLLM worker pids for `assign_rank` are not yet obtainable (open).
  perf (WP-4.1): `probe_perf(xeon_max=...)` before the driver command (unavailable → `perf_cycle: [none]`), pass it
  as `PerfMonitor(probe=...)`, `on_process` right after launch (covers load), `on_ready(k, protocol.perf_group(k))` from
  `ControlPipe.serve`, `stop()` only after `markers.jsonl`/`clock.json` are complete; merge `summary["perf"]`.
  Energy source for `phases.*.energy_*`: powercap (WP-4.2) — independent of perf availability and carries DRAM; the
  perf RAPL events stay as a cross-check (manager decision, 2026-11-30).
- Follow-ups from I-3: `metrics.py` should name empty `metrics_by_perf_group` Stats and expose per-phase AMX totals
  (done in F-1, `2c2f1c9`; the store patches are removed); `agreement.csv` appends are locked (WP-6.1, `checks.campaign_lock`);
  `index.csv` header race closed (I-4).
- Results-format points from WP-6.1 for the Q-10 review: `skip_reason` holds only `capacity` / `placement:<reason>`
  (a detail column?); `idle/summary.json` extra keys `power`, `perf`; `idle.yaml` extra `requested_s`;
  `campaign.yaml` `nodes` lists only the creating node (later nodes are in `run.yaml` and `idle/nodes/`).
- Follow-ups from Phase 7 docs (WP-7.1a/b reports; not done): a `bench check` probe for perf availability and the
  engine's detected ISA (the runbook uses `python -m bench.monitor.perf probe` and the run's `summary.perf` today);
  `reserve_cores_per_socket` is a `placement.resolve()` parameter that no config sets (always 0; the prior art kept one
  core per socket spare); the ADR-014 `D/1` skip is not implemented; `bench run --dry-run` of a per-length long-prompt
  shape writes its content-addressed prompt file into `$BENCH_CACHE/prompts/` (cache, not results) while printing
  that nothing was written.
- Results-format points from Phase 7 for the Q-10 review: [documented by R-4 as additions pending Q-10] §9 lists 14
  checks, the store also writes `harness`; the size budget is 20 MiB in code (`20*1024*1024`), "20 MB" in §1/§9.
- Results-format additions of R-1..R-3 (manager, `f078bff`, pending Q-10): `engine.build.amx_compiled`,
  `protocol.placement_threshold`, the `BENCH_*` redaction rule, checks `prewarm` and `amx_build`, `terminated:` harness
  reason, `shared_fraction`, `energy_source`, null partial windows, new warning codes; driver contract 1.2.
- Follow-ups from R-2/R-3: (a) [done, `db4a8dc`, ADR-019 amendment] `run.yaml` writes site roots as `${NAME}` tokens
  (`environment.path_tokens`); `engine/driver.json` `argv`, the engine logs and raw `placement/numa_maps-*` stay
  byte-exact in the results root and are scrubbed on the way into git (Lucian: "Scrub them"; `bench publish`,
  `87ec981`; cluster check V-PUB-1 / R-22); (b) [done, `db4a8dc`] campaign
  directory names must match the key pattern: `--protocol-from PATH` files under the campaign key, `--campaign-id` is
  checked (it could also escape the root); (c) a SIGTERM during the idle baseline leaves the hidden recording directory
  behind (never a result); (d) `window_shared_interval` will fire on nearly every real run while `shared_fraction`
  already carries the number: keep as a warning or make it data only (Lucian); (e) `index.csv` cannot name skipped
  checks (a column means a schema bump); (f) tests that failed once under full-suite load and never on rerun: one
  unidentified (R-2), `test_rapl.py::test_monitor_thread_end_to_end_writes_power_csv` (R-1 integration, edits landing
  mid-run), `test_store.py::test_a_failing_ready_hook_kills_the_driver_and_keeps_the_run` (2026-12-01; passed 11 reruns;
  hypothesis, not verified: since contract 1.1 the driver may exit on end of file before SIGKILL lands, so
  `driver_signal` is not `SIGKILL`); (g) `ruff format --check` lists 5 files at HEAD (style only; `ruff check` is clean).
- F8 (vLLM frontend on the worker cores), Lucian 2026-12-01: "Go with the runbook step for F8". No core is reserved
  now (`reserve_cores_per_socket` stays 0 for every engine); VALIDATION's runbook step decides with cluster data.
- Calibration (superseded 2026-12-02 by ADR-043): `roofline_gbps` and `ref_ghz` are now filled from
  `configs/calibration/xeon-max-9480.yaml` (hw-bench counted ceilings, `ref_ghz` 1.9 from the kernel log).
- Results-format additions to put to Lucian with Q-10 (applied by R-4 as additions marked pending Q-10, F9): `process.csv.gz`;
  `summary.power.sockets`/`notes`; §7.8 additive placement fields and raw files `placement/numa_maps-*.txt.gz`,
  `placement/numastat-*.txt`; new warning codes from WP-4.2/4.3 (`process_unavailable`, `numa_maps_*`, `process_vanished`,
  `numastat_*`, `placement_*`, `topology_unavailable`, `topology_not_provable`, `rank_attribution_unverified`).
  From WP-4.1: `perf/windows.json`, `perf/mem-load.raw.txt.gz`, empty `request_index` for load/idle rows (§7.6 says
  `int`), idle files `perf-<group>.csv.gz`; `summary.perf` extra keys (`reason`, `command_prefix`, `events`, `sessions`).

## Blockers

- The CRESCO8 cluster is down. Nothing here is cluster-validated.
- Long-prompt benchmark: RULER by default (Q-02).
- Tokenizers (computed from ungated mirrors, manager re-hashed two): 8B and 70B `tokenizer.json` are byte-identical
  (`79e3e522…`); the unsloth 1B mirror differed (`6b9e4e7f…`, merges serialised as pairs) → two manifests per stream.
  **Superseded 2026-12-01:** the official 1B file is `79e3e522…` too; the 1B was re-pinned to the official repository and one
  manifest per stream remains (token ids unchanged; see `docs/workloads.md`, V-WL-2).

## Local environment notes

- `scripts/setup-venv.sh` creates `.venv` (Python 3.14.2 locally); `.venv/bin/python -m pytest -q` → 1291 passed, 6 skipped on 2026-12-01 (Linux-only affinity test, 5 need `shellcheck`; TinyLlama.c driver tests need `BENCH_TINYLLAMA_REPO=<local clone>`, else they skip).
- `slurm/benchmark.sbatch` and `scripts/_common.sh` were removed by WP-6.2 (INVENTORY); the Slurm entry points are
  `slurm/run-cell.sbatch`, `run-campaign.sbatch` and `submit-campaign.sh`.
- Local machine: macOS arm64. Engine runs here prove function only (brief §6.2, §12).
