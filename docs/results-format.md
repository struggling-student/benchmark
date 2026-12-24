# Results format (schema 1.0)

> **This document is a contract with an external analysis repository.** That repository reads `results/` without
> access to this code, so everything it needs is defined here. **Status: draft. Lucian reviews it before any Phase 3
> work package that writes results is merged** (ADR-020, OPEN_QUESTIONS Q-10). Nothing described here is
> cluster-validated yet (see `docs/refactor/VALIDATION.md`).

Sources: brief §4 (measurement protocol), §7 (layout); ADR-003 (trace), ADR-009 (KV dtype), ADR-012 (AMX per phase),
ADR-016 (repeats and perf groups), ADR-017 (capacity skips), ADR-019 (storage), ADR-020 (this schema). Driver side:
`drivers/README.md`. Code: `src/bench/trace.py` (trace files and their validator), `src/bench/config.py` (configs,
cell ids, run ids).

---

## 1. Conventions

**Versioning.** Every JSON and YAML file has a top-level `schema_version: "1.0"`. JSON Lines files carry it per line
(`requests.jsonl`) or inherit it from the `run.yaml` of their directory (`markers.jsonl`). CSV files inherit it from
the `run.yaml` or `campaign.yaml` of their directory; `index.csv` also has a `schema_version` column. Config files
(`configs/`) have their own, independent `schema_version`.

**Types.** `int` is a JSON integer; `float` a JSON number; `string`; `bool`; `list[T]`; `object`. A type followed by
`?` may be `null`.

**Units.** Stamps: `int` nanoseconds of `CLOCK_MONOTONIC` (`*_ns`). Durations and latencies: `float` seconds
(`*_s`). Rates: tokens per second (`*_tps`). Bytes: `int` bytes (`*_bytes`). Bandwidth: `float` GB/s, 1 GB = 10⁹
bytes (`*_gbps`). Energy: `float` joules (`*_j`). Power: `float` watts (`*_w`). Frequency: `float` GHz. Wall-clock
times: ISO 8601 UTC strings ending in `Z` (`*_utc`).

**Null rule.** A value that cannot be measured or derived is `null`, never `0` and never an estimate, and the same
file's `warnings` list (or, for CSV files, the run's `summary.json`) has a warning that names the field and the reason
(§4.1). Local runs without privileged perf are expected to have mostly `null` hardware fields.

**Immutability.** A result is never deleted or overwritten. A re-run gets a new run id. `index.csv` and
`agreement.csv` are append-only. A run that fails a check stays, with `status: invalid` and its reasons.

**Size.** Series are gzip-compressed. A run directory above 20 MB gets a `size_budget` warning (ADR-019). No Git LFS.

The budget is 20 MiB, that is 20 · 1024 · 1024 bytes (`SIZE_BUDGET_BYTES` in `src/bench/checks.py`), not 20 · 10⁶ (added 2026-12-01; pending Lucian's review, Q-10).

**Compatibility.** Readers must ignore fields and files they do not know (§11). Enumerated values listed here are
complete for 1.0, except warning codes (§4.1), which may grow without a version bump.

## 2. Identifiers

| Id | Rule | Example |
| --- | --- | --- |
| campaign id | directory name chosen when the campaign starts: `<YYYY>-<MM>-<cluster>-<campaign key>`; must match the key pattern below, so it is one path component (enforced since 2026-12-01, ADR-019 amendment) | `2026-12-cresco8-pilot` |
| cell id | `<engine>_<model>_<ckpt>_<placement>_<suite>-<in>x<out>` | `vllm-hbm_llama-3.1-8b_q8_hbm-1s_decode-128x128` |
| run id | `<cell id>_<UTC start YYYYMMDDTHHMMSSZ>`, plus `-2`, `-3`, … if that id already exists | `vllm-hbm_llama-3.1-8b_q8_hbm-1s_decode-128x128_20261201T080507Z` |

Keys (engine, model, placement, suite, shape) match `^[a-z0-9][a-z0-9.-]*$`, so `_` only separates parts and every id
splits unambiguously (`bench.config.parse_run_id`). `<ckpt>` is `fp32` or `q8`. The engine key carries the variant
(`vllm` stock, `vllm-hbm` patched).

## 3. Layout

```
results/
  <campaign id>/
    campaign.yaml          campaign config, engine pins and builds, models, nodes, idle baseline reference   §5
    index.csv              one row per run or skipped cell (append-only)                                    §6.1
    agreement.csv          cross-engine greedy agreement (append-only)                                       §6.2
    idle/                  idle baseline: idle.yaml, summary.json, perf-<group>.csv.gz, power.csv.gz       §6.3
    publish.json           only in the committed copy made by `bench publish` (site paths scrubbed)           §6.4
    <run id>/
      run.yaml             resolved config and provenance, written before launch                            §7.1
      requests.jsonl       one line per request: trace, token ids, per-request metrics                      §7.2
      markers.jsonl        phase markers                                                                     §7.3
      clock.json           CLOCK_REALTIME / CLOCK_MONOTONIC anchors                                          §7.4
      summary.json         status, checks, warnings, aggregated metrics, per-phase hardware                 §7.5
      perf/<group>.csv.gz  interval counter series, one file per perf group (mem, compute)                  §7.6
      power.csv.gz         RAPL energy series                                                                §7.7
      placement.json       requested vs measured memory placement                                            §7.8
      engine/              raw driver and engine outputs                                                     §7.9
```

Local and test runs use the same layout under `results/_local/` (git-ignored).

Files and directories the store writes that the tree above does not show (added 2026-12-01; pending Lucian's review, Q-10):

- `<run id>/process.csv.gz`: RSS samples of the engine process tree (§7.10).
- `<run id>/sched.csv.gz`: what every thread ran and waited during each request (§7.11).
- `<run id>/perf/windows.json`: per-window values derived from the perf series (§7.6).
- `<run id>/perf/<group>-<request_index>.raw.txt.gz` and `<run id>/perf/<group>-load.raw.txt.gz`: raw perf output
  per request, and of the session that covers the load window (for example `perf/mem-load.raw.txt.gz`) (§7.6).
- `<run id>/placement/numa_maps-<tag>.txt.gz`, `<run id>/placement/numastat-<tag>.txt`: raw placement evidence (§7.8).
- `<run id>/engine/driver.json` (§7.9).
- `<campaign id>/idle/nodes/<hostname>/`: the idle baseline of a second and later node of the campaign (§6.3).
- Ad-hoc runs (`bench run` without `--protocol-from`) are filed under `<results root>/adhoc/` with an `index.csv`
  and no `campaign.yaml`; their `index.csv` `campaign` column and `run.yaml` `campaign` are empty.

## 4. Common objects

### 4.1 Warning

```json
{"code": "perf_unavailable", "message": "perf_event_paranoid=2 and no sudo", "fields": ["phases.decode.total.hbm_read_bytes"]}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `code` | string | stable machine-readable reason |
| `message` | string | for people |
| `fields` | list[string] | dotted paths of the values this warning explains (may be empty) |

Initial codes: `perf_unavailable` (no perf or no permission), `event_unavailable` (one event missing on this CPU or
node), `multiplexed` (an event ran less than 100% of an interval), `rapl_unavailable`, `rapl_domain_missing`,
`numastat_unavailable`, `placement_report_unavailable`, `not_applicable` (metric undefined for this shape, e.g. decode
metrics when `output_tokens = 1`), `revision_unresolved`, `manifest_not_built`, `unknown_setting`, `amx_unexpected`
(AMX busy where not expected, ADR-012: reported, not a failure), `cv_above_threshold`, `short_fp32_agreement`,
`size_budget`, `clock_drift`, `perf_overhead`. Readers must accept unknown codes.

Codes the code base emits that the list above does not name (added 2026-12-01; pending Lucian's review, Q-10). The meaning is taken from the message the code
writes; the list is not claimed to be complete.

| Code | Where | Meaning |
| --- | --- | --- |
| `process_unavailable` | `process.csv.gz`, `summary.process_tree`, `peak_rss_bytes` | the process tree could not be listed or read (no `psutil`, access denied, the driver pid was never reported); RSS values are missing or partial |
| `sched_unavailable` | `sched.csv.gz`, `summary.sched` | no `/proc/<pid>/schedstat` (not Linux) |
| `process_vanished` | placement | a process exited before its `numa_maps` could be read |
| `numa_maps_unavailable`, `numa_maps_permission_denied`, `numa_maps_partial` | placement | `/proc/<pid>/numa_maps` missing (not Linux), not readable, or readable for only some processes |
| `numastat_unavailable`, `numastat_partial` | placement | `numastat -p` gave no table, or a table for only some processes |
| `placement_pid_unknown` | placement | the harness never reported the driver pid, so no process was observed |
| `placement_after_run_missing` | placement | no after-run snapshot: `after_load` is the only evidence |
| `placement_report_not_embedded` | placement | an engine placement report larger than 256 KiB is kept as a file, not embedded |
| `placement_unavailable` | `placement.json`, `summary.json` | no process could be measured, or no placement monitor wrote `placement.json` |
| `rank_attribution_unverified` | placement | worker pids could not be tied to a rank; their requested nodes are the union over ranks |
| `topology_unavailable` | placement | no topology: bytes are per node but not per tier or socket |
| `topology_not_provable` | `run.yaml`, `summary.json`, `placement.json` | the topology is not read from NUMA sysfs (laptop fallback or a virtual topology): placement cannot be proved |
| `calibration_missing` | `summary.json` | a calibration factor (`roofline_gbps`, `ref_ghz`) is `null`, so the derived field is `null` |
| `roofline_hybrid` | `summary.json` | a `hybrid` run reads HBM and DDR at once: `roofline_fraction` is `null` (no single tier's ceiling applies) |
| `placement_match_hybrid` | `summary.json` | a `hybrid` run has no single requested tier: `placement_match` is `skipped`; the per-tier bytes stay in `placement.json` and TinyLlama.c's strict page verification is the guard |
| `monitor_error`, `monitor_conflict`, `monitor_missing`, `monitor_no_value`, `monitor_file_missing`, `monitor_file_outside_run` | `summary.json` | a monitor failed to start or to deliver: the factory raised, a monitor tried to set a store-owned or already-owned field, no monitor produced a field, a monitor produced a `null` field, or a listed file is absent or outside the run directory |
| `finalize_error` | `summary.json` | the metrics or checks stage raised; the run is `invalid` with a failed `harness` check |
| `perf_list_failed`, `perf_start_failed`, `perf_stop_timeout`, `perf_group_empty`, `perf_group_unknown`, `perf_no_data`, `perf_unknown_event`, `perf_alignment`, `event_fallback` | perf | `perf list` or a perf session failed, did not stop, had no usable event, printed nothing or an unrequested event, was aligned by a fallback method, or an event fell back to another one |
| `marker_malformed`, `marker_duplicate`, `window_missing`, `window_order`, `clock_unavailable`, `markers_unavailable` | perf slicing | `markers.jsonl` or `clock.json` is missing or inconsistent, so a window was not built |
| `idle_baseline_not_taken` | `campaign.yaml` | no idle baseline existed when the campaign started |
| `campaign_config_warning`, `campaign_block_unavailable` | `campaign.yaml` | a warning of the campaign config or planner, or the engine or model block of a cell could not be built (the entry is `null`) |
| `placement_threshold_unset` | `summary.json` | `placement_match` is `skipped`: no threshold has been chosen (ADR) |
| `build_amx_unknown` | `summary.json` (`checks.amx_build`) | `amx_build` is `skipped`: the recorded build facts do not say whether AMX kernels were compiled in (vLLM images record `isa: null`) |
| `prefix_caching_unverified` | `engine/driver.json` `resolved.warnings` (vLLM) | the engine's prefix-caching flag could not be read; the per-request hit check still runs |
| `window_shared_interval` | perf windows, `summary.json` | part of a window's value comes from sampling intervals that also overlap another phase window; `shared_fraction` gives how much |
| `window_below_resolution` | perf windows, `summary.json`, `checks.amx_unexpected` | the window is shorter than the longest sampling interval overlapping it; `amx_unexpected` may be skipped with this code |
| `event_not_counted` | perf, perf windows | perf printed `<not counted>` for an event (fields `perf.events.<group>.<event>`, `perf.min_running_pct`); a window covered partly by such rows is `null` |
| `perf_partial_cover` | perf windows | counted intervals do not cover the whole window: the value is `null` (since R-3; before, a partial sum) |
| `energy_source_perf` | `summary.json` (`phases.<p>.energy_source`) | the phase's energy comes from perf's RAPL rows, not powercap |
| `perf_energy_unit` | perf | a perf RAPL row did not carry the unit `Joules` and was not used for energy |
| `idle_baseline_unavailable` | `summary.json` | no idle baseline from the phase's energy source: the `_net` values are `null` |
| `variant_detection_unavailable`, `agreement_run_skipped`, `source_tree_dirty`, `build_fact_missing`, `build_not_recorded`, `build_script_warning`, `gguf_not_inspected` | various | the vLLM variant could not be decided; a run was left out of `agreement.csv`; a build or a model artifact lacks a fact |

### 4.2 Reason

Why a run is `invalid`: `{"check": "<check name>", "message": "..."}`. Check names are listed in §9.

### 4.3 Stat

Aggregate of one metric over the measured requests:

| Field | Type | Meaning |
| --- | --- | --- |
| `n` | int | number of values used |
| `median`, `min`, `max`, `mean` | float? | as named; `null` when `n = 0` |
| `stdev` | float? | sample standard deviation (n − 1); `null` when `n < 2` |
| `cv` | float? | `stdev / mean`; `null` when `n < 2` or `mean = 0` |

## 5. `campaign.yaml`

Written when the campaign starts; later updates append to `notes` and `warnings` only.

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `"1.0"` |
| `campaign` | string | campaign id (§2) |
| `key` | string | campaign config key (`pilot`, `core`, `full`, `smoke`) |
| `tier` | string | `pilot`, `core` or `full` |
| `config` | object | the campaign config as loaded: `matrix`, `protocol` (`warmup_requests`, `measured_requests`, `prewarm_seconds`, `perf_interval_ms`, `perf_cycle`, `cv_threshold`, and `placement_threshold` (float?, in (0, 1]; `null` until a sourced value is chosen; added 2026-12-01 by the review fixes R-1..R-3; pending Lucian's review, Q-10)) |
| `cells_planned` | int | cells in the expanded matrix |
| `engines` | object | per engine key: the `engine` provenance block of §7.1 (pin, build, variant, patched, patches) |
| `models` | object | per model key: `hf_id`, `revision`, `tokenizer`, artifact sha256s (§7.1 `model`, `checkpoint`) |
| `manifests` | list[object] | `path`, `sha256` (of the file), `tokenizer_json_sha256` of every manifest used |
| `nodes` | list[object] | `hostname`, `topology_sha256` (hash of the topology snapshot), `first_run_utc` |
| `idle_baseline` | object? | `path` (`idle/`), `node`, `started_utc`, `duration_s`; `null` + warning if none was taken |
| `bench` | object | `git_commit`, `git_dirty` (bool), `version` of this repository |
| `created_utc` | string | |
| `notes` | list[string] | |
| `warnings` | list[Warning] | |

Details of the fields above (added 2026-12-01; pending Lucian's review, Q-10):

- `config.matrix` is a list of blocks `{engines, models, checkpoints, placements, suites: [{suite, shapes}]}`
  (`shapes` is `null` for every non-optional shape). `config.protocol` is the campaign protocol as loaded.
- `engines.<key>` and `models.<key>` are `null` (with a `campaign_block_unavailable` warning) when the block of a
  cell could not be built.
- `nodes` lists only the node that created the campaign. Later nodes are visible in each run's `run.yaml`
  `environment.hostname` and in `idle/nodes/<hostname>/`.
- `idle_baseline` is the baseline of the creating node; `path` is `idle/` or `idle/nodes/<hostname>/`.
- The identity fields `key`, `tier`, `config` and `cells_planned` must match on every later `bench campaign`
  invocation for the same campaign id; otherwise the invocation is refused and the file is not rewritten.

## 6. Campaign-level files

### 6.1 `index.csv`

One row per run, and one row per cell skipped by the planner. Append-only; a re-run adds a row. Empty field = `null`.

| Column | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `1.0` |
| `campaign` | string | campaign id |
| `run_id` | string? | empty for a skipped cell |
| `cell_id` | string | §2 |
| `status` | string | `valid`, `invalid` or `skipped` |
| `reasons` | string? | `;`-separated check names (invalid) |
| `skip_reason` | string? | `capacity` (ADR-017) or another planner reason (skipped only) |

`skip_reason` values (added 2026-12-01; pending Lucian's review, Q-10): `capacity` (ADR-017: the planner says the cell does not fit; if its text has a `:`, the part
before the first `:` is used), or `placement:<reason>` when the placement cannot be resolved on the node. `<reason>`
is a `PlacementError.reason` of `src/bench/placement.py`: `no_sockets`, `invalid_sockets`, `no_such_socket`,
`not_enough_sockets`, `partial_multi_socket`, `no_cpu_nodes`, `no_hbm_nodes`, `hbm_pairing_unknown`, `unknown_tier`,
`invalid_ranks`, `invalid_reserve`, `reserve_exhausts_cores`, `cpus_not_allowed`, `mems_not_allowed`,
`multi_rank_numactl`, `engine_memory_policy`. An engine adapter that cannot run a tier or checkpoint class refuses the cell
in the planner (`Engine.refusal`): `placement:hybrid_unsupported` (llama.cpp, vLLM on a `hybrid-*` placement),
`engine:rows_ignored_by_packed_decode` and `engine:rows_refuses_weight_layers` (ADR-049), `engine:split_needs_packed_decode` (ADR-051),
`placement:rows_needs_hybrid` and `engine:rows_needs_q8` (the `tinyllama-rows` variant off a hybrid placement or in an
FP32 cell), `engine:placement_not_strict` (TinyLlama.c `hbm`/`hybrid` without `placement_strict`). The full text of a
skip is only printed by `bench campaign`; no column holds it.
| `engine`, `variant`, `patched` | string, string, bool | engine key, variant label, `true`/`false` |
| `model`, `checkpoint`, `weight_format`, `kv_dtype` | string | §7.1 |
| `placement`, `tier`, `sockets` | string, string, int | placement key, `hbm`/`ddr`/`hybrid`, 1/2 |
| `suite`, `shape_id`, `tag` | string | workload suite, shape, shape tag |
| `input_tokens`, `output_tokens`, `context_cap` | int | |
| `warmup_requests`, `measured_requests` | int | W, R |
| `started_utc` | string? | run start |
| `node` | string? | hostname |
| `ttft_s_median`, `prefill_tps_median`, `decode_tps_median`, `tpot_s_median`, `e2e_s_median` | float? | medians from `summary.json` |
| `ttft_s_cv`, `decode_tps_cv` | float? | |
| `cv_flag` | bool? | `true` when either CV is above the campaign's `cv_threshold` |
| `load_s` | float? | |
| `peak_rss_bytes` | int? | |
| `warnings_count` | int? | length of `summary.json` `warnings` |

### 6.2 `agreement.csv`

Cross-engine greedy agreement (brief §4.6), one row per pair of valid runs with the same model, checkpoint class,
suite and shape. Computed in Phase 5 (WP-5.2). This file is an addition to the brief §7 layout.

| Column | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `1.0` |
| `model`, `checkpoint`, `suite`, `shape_id` | string | the shared keys |
| `run_id_a`, `run_id_b` | string | the two runs (first measured request of each) |
| `engine_a`, `engine_b` | string | |
| `compared_tokens` | int | `output_tokens` |
| `first_divergence` | int? | 0-based index of the first differing generated token; empty = identical |
| `status` | string | `agree`, `diverged`, or `short_fp32_agreement` (FP32 cell diverging early: a warning to investigate; in Q8 cells divergence is expected and only reported) |

### 6.3 `idle/`

Idle baseline: at least 10 s on the same node with no engine running, once per campaign (brief §4.5).

| File | Content |
| --- | --- |
| `idle.yaml` | `schema_version`, `node`, `started_utc`, `duration_s`, `clock` (§7.4 anchors), `warnings` |
| `perf-<group>.csv.gz` | as §7.6 |
| `power.csv.gz` | as §7.7 |
| `summary.json` | `schema_version`, `per_socket`: list of `{socket, package_w, dram_w}` (float?), `warnings` |

Additions (added 2026-12-01; pending Lucian's review, Q-10):

- `idle.yaml` also has `requested_s` (the length asked for, per source), and its `duration_s` is the measured length
  (`float?`; the longest source), which can differ from `requested_s`. `idle.yaml` is written last: a directory
  that has it is complete.
- `summary.json` also has `node` (string), `power` (`source`, `duration_s` (float?), `notes`: RAPL `dram` does not
  include HBM) and `perf` (the perf block of the idle recording: availability and, per group, whole-window values per
  socket; `null` if perf was not run). `per_socket` has one entry per socket of the topology or of RAPL, with `null`
  watts and a `rapl_unavailable` warning when RAPL gave nothing.
- `perf-<group>.raw.txt.gz`: the unmodified perf output of the idle recording of that group. Rows of idle and load
  series have an empty `request_index` (§7.6).
- `idle/nodes/<hostname>/` holds the same files for a second and later node of the campaign (`<hostname>` with every
  character outside `A-Za-z0-9._-` replaced by `_`); `idle/` is the first node's. A run uses the baseline of its own
  node (`summary.power.idle_baseline`).

### 6.4 `publish.json` (added 2026-12-01, ADR-019 amendment; pending Lucian's review, Q-10)

Only in a campaign copied into the repository by `bench publish`. Every text file of the copy (also inside `.gz`)
has its site roots written as `${NAME}` tokens (§7.1, `bench.sitepaths`; plus `CONTROL_DIR` for any
`.../bench-control-*` directory and the `--root` names); binary files are copied as they are. Fields:
`schema_version`, `campaign`, `published_utc`, `bench` (`git_commit`, `git_dirty`, `version` of the publishing
checkout), `rule` (string), `path_tokens` (sorted list of the token names used anywhere in the copy), `files`
(`total`, `scrubbed`), `scrubbed` (list of `{path, tokens, replacements, source_sha256, sha256}`: the file relative to
the campaign directory, the tokens used in it, how many replacements, and the sha256 of the original and of the copy),
`incomplete_runs` (run ids without `summary.json`, published only with `--include-incomplete`), `leftovers`
(`allowed`: bool, `count`: int). No path value is written.

## 7. Run directory

### 7.1 `run.yaml`

The fully resolved configuration and provenance, written before the driver starts. Configuration values are copied
verbatim from `configs/` (`schema_version` "1.0" of the config files).

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `"1.0"` |
| `run_id`, `cell_id` | string | §2 |
| `campaign` | string? | campaign id; `null` for an ad-hoc run |
| `created_utc` | string | |
| `cell` | object | `engine`, `model`, `checkpoint`, `placement`, `suite`, `shape_id`, `input_tokens`, `output_tokens`, `context_cap` |
| `engine` | object | see below |
| `model` | object | see below |
| `checkpoint` | object | see below |
| `workload` | object | see below |
| `placement` | object | see below |
| `protocol` | object | `warmup_requests`, `measured_requests`, `prewarm_seconds`, `perf_interval_ms`, `perf_cycle` (list), `cv_threshold`, `placement_threshold` (float?, added 2026-12-01 by the review fixes R-1..R-3; pending Lucian's review, Q-10); the values used, with `perf_cycle: [none]` when perf is unavailable |
| `amx_expected` | object | `{prefill: bool, decode: bool}` (ADR-012): `prefill` is `true` only for `q8` cells; `decode` is always `false`; FP32 cells are `false` in both |
| `calibration` | object | factors used for derived bytes, each `{value, source}`: `ddr_cas_bytes` (64, brief §4.5), `hbm_cas_bytes` (32, brief §4.5; re-verified by VALIDATION V-PERF-2), `upi_flit_bytes` (64/9, an unverified assumption, V-PERF-3), `roofline_gbps` per tier per socket (`{hbm, ddr}` GB/s; from `configs/calibration/`, Flat mode only, ADR-043), `ref_ghz` (nominal reference-cycle frequency, same file); a factor that does not apply on the node is `null` + `calibration_missing` |
| `topology` | object | snapshot from `bench.topology` (WP-1.3; fields in `docs/hardware.md`): memory mode (`flat`/`cache`) and clustering (`quadrant`/`snc4`), sockets, NUMA nodes with their CPUs, `MemTotal`, kind (with cores / memory-only), socket pairing and the distance matrix, SMT |
| `environment` | object | see below |
| `command` | object | `argv` (list), `env` (object: the variables the adapter set), `cwd` (string): exactly what was launched, with site roots written as `${NAME}` tokens (see below; since 2026-12-01, pending Q-10) |
| `warnings` | list[Warning] | config warnings (e.g. `revision_unresolved`, `unknown_setting`) |

`engine`:

| Field | Type | Meaning |
| --- | --- | --- |
| `key` | string | `llamacpp`, `vllm`, `vllm-hbm`, `tinyllama` |
| `family` | string | `llamacpp`, `vllm`, `tinyllama` |
| `variant` | string | `stock`, or the patched variant's label (`hbm-patched`) |
| `patched` | bool | `true` for any modified engine; a patched result is never labelled stock (brief §12.3) |
| `patches` | list[object] | `path`, `sha256` of each patch file, and `applied_file_sha256` of the patched source as mounted |
| `pin` | object | `repo`, `ref`, `commit` (string?), `image` (string?), `image_digest` (string?), `source` (ADR) |
| `build` | object? | `commit`, `compiler`, `compiler_version`, `flags` (list), `isa` (e.g. `sapphirerapids`), `openmp` (bool?), `built_utc`, `binary_sha256`, `amx_compiled` (bool?; native builds only, from `build.json` `options.amx_compiled`; pending Q-10 review); `null` + warning for a prebuilt image whose build facts are unknown |
| `driver` | object | `source`, `program`, `program_sha256` |
| `adapter` | string | Python class that built the command |
| `settings` | object | the engine config's `settings`, verbatim (`kv_dtype` policy, `prefill_batch`, `thread_policy`, and per-family fields such as `flash_attention`, `load_mode`, `prefix_caching`, `mode`) |
| `resolved` | object | `engine/driver.json` `resolved`: the values actually used, including engine defaults |
| `env` | object | the engine config's extra environment, verbatim |
| `kv_dtype` | string | KV-cache dtype of this cell: `f32`, `f16` or `bf16` (ADR-009) |

`model`: `key`, `hf_id`, `revision` (the resolved commit; never `null` in a run: an unresolved revision fails
`prepare`), `mirror_of` (string?), `tokenizer` (`hf_id`, `revision`, `tokenizer_json_sha256`), `architecture` (the nine
facts of `configs/models/*.yaml`, each `{value, source}`).

`checkpoint` (brief §2.2: the real format, not only the class):

| Field | Type | Meaning |
| --- | --- | --- |
| `class` | string | `fp32` or `q8` |
| `artifact` | string | `gguf`, `tinyllama-v3`, `hf-snapshot` |
| `weight_format` | string | `f32`, `q8_0`, `int8-w8a8-per-channel` |
| `group_size` | int? | elements per scale group (32 for `q8_0`); `null` for per-channel and unquantized |
| `scale_dtype` | string? | dtype of the scales as published (`f16` for Q8_0) |
| `scale_storage_dtype` | string? | dtype the engine stores them in, when different (TinyLlama.c: `f32`, exact) |
| `activation_format` | string? | `f32`, `int8`, `int8-dynamic-per-token`; `null` when not verified |
| `lm_head_format`, `embedding_format` | string? | e.g. `q8_0`, `bf16`, `f32` |
| `source_repo`, `source_revision` | string, string? | where the artifact comes from |
| `base_revision` | string? | for artifacts from another repository: the base model revision, or `unstated` (ADR-008) |
| `derived_by` | string? | how it was made |
| `files` | list[object] | `path` (relative to the model store), `bytes`, `sha256` of every file loaded |

`workload`: `suite`, `shape_id`, `tag` (`prefill-heavy`, `decode-heavy`, `balanced`, `depth`, `long-prompt`),
`source` (citation), `input_tokens`, `output_tokens`, `context_cap` (= `ceil128(input + output)`, ADR-015), `depth`
(int?, = `input_tokens` for `depth` shapes, ADR-014), `manifest` (`path`, `file_sha256`, `prompt_sha256`: sha256 of
the little-endian uint32 bytes of `ids[:input_tokens]`).

`placement`: `key`, `tier`, `sockets`, `socket` (int?), `resolved` (the `ResolvedPlacement`: `tier`, `sockets`,
`policy` `membind`/`interleave`, `ranks`: list of `{cpus, cpu_nodes, mem_nodes}`), `wrapper` (list[string]: the
`numactl`/`taskset` prefix, empty if none).

`environment`: `hostname`, `slurm_job_id` (string?), `kernel`, `os`, `glibc` (string?), `python`, `variables` (object:
variables with the prefixes `LLAMA_`, `GGML_`, `VLLM_`, `OMP_`, `KMP_`, `MKL_`, `ONEDNN_`, `DNNL_`, `TORCH`, `HF_HUB_`,
`BENCH_`, and `CPU_VISIBLE_MEMORY_NODES`), `redacted` (list[string]: names of variables dropped because they look
secret; their values are never written). Since R-2 (added 2026-12-01; pending Lucian's review, Q-10) `redacted` also lists every `BENCH_*` variable
outside an allowlist: a `BENCH_*` value is recorded only when it changes what the engine or harness does in the run
and holds no site detail (`BENCH_LOG_LEVEL`, `BENCH_VLLM_MEMORY_NODES`, `BENCH_VLLM_IMAGE_CPU_WORKER`,
`BENCH_TEST_ALLOWED_CPUS`, `BENCH_FAKE_*`; `bench.store.RUN_DESCRIBING_BENCH_VARIABLES`). Cluster values such as
`BENCH_SLURM_*`, `BENCH_CONFIG` and `BENCH_CACHE` appear by name only.

Site roots (added 2026-12-01, ADR-019 amendment; pending Lucian's review, Q-10). Every string in `run.yaml` is
written with its site roots as `${NAME}` tokens (`bench.sitepaths`): `RUN_DIR` (this run's directory),
`RESULTS_ROOT`, `CONTROL_DIR` (the temporary control-pipe directory), `REPO` (the checkout), `HOME`, each private
`BENCH_*` variable whose value is an absolute path (e.g. `${BENCH_CACHE}/models/...`), `HF_HOME`, `HF_HUB_CACHE`
and `TMPDIR`. A root is replaced only at a path-component boundary, the longest root wins, and a root's resolved
form (symbolic links) is matched too. `environment.path_tokens` (list[string], sorted) names the tokens used; the
values are never written. A reader expands them with its own roots (`bench.sitepaths.expand`). Site paths can still
appear in files the harness does not write: `engine/driver.json` (`argv`, as the driver reports it), the engine's
own logs under `engine/`, and the raw `placement/numa_maps-*` files (every mapped file, the model included); these
are kept byte-exact in the results root; the committed copy made by `bench publish` scrubs them too (§6.4).

Keys of `run.yaml` that the tables above do not list (added 2026-12-01; pending Lucian's review, Q-10):

- `bench` (top level): `git_commit` (string), `git_dirty` (bool), `version` (string) of this repository, as in
  `campaign.yaml` (§5).
- `engine.synthetic` (bool: `true` for the fake engine, whose pin is a placeholder) and `engine.options` (object:
  adapter options; `{}` when none).
- `workload.manifest.synthetic` (bool).
- `placement.resolved` also has `treatment` (the placement key) and `notes` (list[string]); each `ranks[]` entry also
  has `socket` (int).
- `placement.resolved` of a placement with `thp: never` (ADR-048, added 2026-12-22) also has `thp`.
- `placement.resolved` of a placement with a rank unit (ADR-046, added 2026-12-09) also has `tp_unit` (`socket` or
  `domain`) and `domains_per_socket` (int?; `null` for `socket`), with one `ranks[]` entry per rank (per memory domain
  for `domain`); the keys are absent for every other placement. The same holds for `placement.json`
  `requested.resolved`.
- TinyLlama.c 2-socket cells have one `ranks[]` entry per socket since R-1 (2026-12-01): the driver's `--threads`
  is one socket's CPU count (the team size per socket), while the process still runs on both sockets' CPUs. Runs
  before R-1 had one combined rank and twice the thread count; they are not comparable (review F1).
- `topology` (the snapshot of `bench.topology`; field meaning in `docs/hardware.md`) has: `schema`
  (`bench.topology/1`), `source` (`sysfs`, `fallback` or `virtual`), `root`, `cpu_model` (string?), `xeon_max` (bool),
  `isa` (object of bools `avx512f`, `amx_tile`, `amx_int8`, `amx_bf16`, or `null`), `isa_source` (string?), `hbm_mode`
  (`flat`, `cache` or `null`), `snc_per_socket` (int?; `null` on the `fallback` topology, where it is unknown),
  `smt` (bool?), `sockets` (list of `{socket, cpu_nodes, memory_only_nodes, physical_cores, logical_cpus,
  first_sibling_cpus}`), `nodes` (list of `{node, kind, cpus, socket, mem_total_kib}`), `pairing`, `distance_matrix`
  (`null` without NUMA sysfs), `allowed_cpus`, `allowed_mems` (`null` when unknown) and `warnings` (list[string]).
- `engine.build` is `null` for the fake engine; `model.revision`, `model.tokenizer.revision` and
  `model.tokenizer.tokenizer_json_sha256` are `null` until `bench prepare` resolved them, with a
  `revision_unresolved` warning (the statement above that a run never has `null` there holds only for real runs).

### 7.2 `requests.jsonl`

One JSON object per line, one line per request (warm-up and measured), in request order. Written by the driver;
validated by `bench.trace.validate_request`. The harness adds `metrics` once, when it finalizes the run; it never
changes the other fields.

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `"1.0"` |
| `run_id` | string | |
| `request_index` | int | 0 … W+R−1 in file order; warm-ups first |
| `kind` | string | `warmup` or `measured` |
| `perf_group` | string? | `mem`, `compute` or `none` for measured requests; `null` for warm-ups (ADR-016) |
| `prompt_tokens` | int | prompt length fed to the engine, BOS included |
| `output_tokens_requested` | int | |
| `manifest_sha256` | string | sha256 of the prompt ids (§7.1 `workload.manifest.prompt_sha256`) |
| `t_submit_ns` | int | immediately before the first prefill call (vLLM: before `add_request`) |
| `t_first_token_ns` | int | after the argmax of the first token (vLLM: first stream item received); equals `t_token_ns[0]` |
| `t_token_ns` | list[int] | one stamp per generated token (per stream item for vLLM), non-decreasing |
| `t_done_ns` | int | equals `t_token_ns[-1]` |
| `token_ids` | list[int] | generated token ids |
| `clock` | string | `CLOCK_MONOTONIC` |
| `engine_timestamps` | object? | secondary evidence from the engine (e.g. vLLM engine-core first/last token): `clock` (string label of the engine's clock) and `*_ns` fields (int?). Never replaces the trace. |
| `notes` | list[string]? | driver notes for this request |
| `metrics` | object? | per-request metrics of §8.1 (added by the harness) |

A trace line is valid only if: `len(token_ids) == output_tokens_requested` (`token_count`); `len(t_token_ns) ==
len(token_ids)` (`merged_stream_items`); `t_token_ns[0] == t_first_token_ns` (`first_token_mismatch`); `t_done_ns ==
t_token_ns[-1]` (`done_mismatch`); `t_submit_ns <= t_first_token_ns` (`submit_after_first_token`); stamps
non-decreasing (`non_monotonic`); `clock` is `CLOCK_MONOTONIC` (`clock`); warm-ups have `perf_group: null` and
measured requests a group (`perf_group_mismatch`).

### 7.3 `markers.jsonl`

Phase markers in time order, same clock as the trace.

| Field | Type | Meaning |
| --- | --- | --- |
| `name` | string | one of the names below |
| `t_ns` | int | |
| `request_index` | int? | the request for per-request markers; `null` for process markers |

| Name | Scope | When |
| --- | --- | --- |
| `load_start`, `load_end` | process | around model load |
| `prewarm_start`, `prewarm_end` | process | around the untimed prewarm (ADR-013); both present even with 0 s |
| `request_start` | request | after the control-pipe `go`, before the KV reset |
| `prefill_start` | request | equals `t_submit_ns` |
| `first_token` | request | equals `t_first_token_ns` |
| `decode_end` | request | equals `t_done_ns` |

Each process marker appears once; each per-request marker once per request. Order:
`load_start ≤ load_end ≤ prewarm_start ≤ prewarm_end ≤ request_start(0) ≤ prefill_start ≤ first_token ≤ decode_end ≤
request_start(1) …`. Phase windows: **load** `[load_start, load_end]`, **prefill** `[prefill_start, first_token]`,
**decode** `[first_token, decode_end]` (brief §4.3).

### 7.4 `clock.json`

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `"1.0"` |
| `clock` | string | `CLOCK_MONOTONIC` |
| `start` | object | `{realtime_ns, monotonic_ns}` read back to back at process start |
| `end` | object | the same at process end (`null` only while the process runs) |

`realtime = start.realtime_ns + (t − start.monotonic_ns)` maps a trace stamp to wall-clock time for alignment with
perf and RAPL series. `(end.realtime − start.realtime) − (end.monotonic − start.monotonic)` is the clock drift over
the run (warning `clock_drift` when it is large; threshold set in Phase 5).

### 7.5 `summary.json`

Written once, when the run is finalized (Phase 5).

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `"1.0"` |
| `run_id`, `cell_id` | string | |
| `status` | string | `valid` or `invalid` |
| `reasons` | list[Reason] | empty when valid |
| `warnings` | list[Warning] | every `null` field of this run (here, in `requests.jsonl` metrics, and in the series) is explained here |
| `checks` | object | per check name (§9): `{result: pass|fail|warn|skipped, detail: string?, value: any?}` |
| `driver_exit_code` | int? | `null` if killed by a signal; then `driver_signal` (string) |
| `requests` | object | `warmup`, `measured`, `written` (int) |
| `parameters` | object | metric parameters used: `itl_first_k` (int), `depth_bucket_tokens` (int) |
| `load_s` | float? | `load_end − load_start` |
| `peak_rss_bytes` | int? | maximum RSS of the engine process tree |
| `rss_by_node_bytes` | object? | NUMA node id → bytes, after the run (from `placement.json`) |
| `metrics` | object | metric name → Stat (§4.3) over the R measured requests (§8.2) |
| `metrics_by_perf_group` | object | perf group → (metric name → Stat), for the perf-overhead comparison |
| `phases` | object | `load`, `prefill`, `decode`: per-phase hardware and power (§8.3) |
| `perf` | object | `available` (bool), `groups` (object: group → list of event strings as resolved, e.g. the raw encoding of `EXE.AMX_BUSY`), `interval_ms`, `alignment` (`method`, `skew_ns`), `min_running_pct` (float?) |
| `power` | object | `available` (bool), `source` (`powercap` or `perf`), `domains` (list), `idle_baseline` (path to `idle/summary.json` or `null`) |
| `size_bytes` | int | size of the run directory when finalized |

Keys of `summary.json` that the table above does not list (added 2026-12-01; pending Lucian's review, Q-10):

| Field | Type | Meaning |
| --- | --- | --- |
| `variant_detected` | string? | vLLM only: the variant the placement evidence shows (`stock`, `hbm-patched` or `undetermined`); `null` when not decided |
| `variant_check` | object? | detail of that decision: `variant`, `reasons` (list[string]), `min_share` (float?), `ranks` (list of objects, one per rank), `moment` (which placement snapshot was used), `labelled` (the variant the run was labelled with); `null` when not decided |
| `driver_signal` | string? | present with `driver_exit_code: null` when a signal ended the driver |
| `process_tree` | object | `interval_ms` (int), `samples` (int), `huge_pages` (list? of `{pid, name, thp_enabled, rss_bytes, anonymous_bytes, anon_huge_bytes}`, read once at the first `ready`; added 2026-12-22, ADR-048), `processes` (list of `{pid, name, peak_rss_bytes, first_seen_ns, last_seen_ns}`), `peak_rss_sum_of_process_peaks_bytes` (int: the upper bound that sums the per-process peaks; `peak_rss_bytes` is the peak of the summed samples). Source: the process monitor, which also writes `process.csv.gz` (§7.10). Absent or partial with a `process_unavailable` warning |
| `sched` | object | added 2026-12-22 (ADR-048): `harness_cpus` (list[int]) and `harness_cpus_source` (`reserved`, `unused_socket`, `shared`: where the harness's own threads and children ran; empty for `shared`, not pinned); `requests` (list? of per-request objects: `request_index`, `pinned_threads`, `pinned_wait_ms`, `pinned_wait_max_ms`, `pinned_involuntary`, `floating_engine_ms`, `harness_ms`, `other_ms`, `on_engine_cpus_ms`; meaning in `bench.monitor.sched`; `null` without `/proc/<pid>/schedstat`) |
| `monitors` | list[object] | one per monitor of the run: `name`, `output_dir` (string?, relative to the run directory), `files` (list[string], relative), `errors` (list[string]); `[]` when no monitor ran |
| `threads` | object? | TinyLlama.c runs only (`null` for other engines; added 2026-12-03; pending Lucian's review, Q-10): `requested_per_rank` (int?: the CPUs of one rank in the placement, that is `--threads`), `started_per_rank` (int?: the team size the engine started, `engine/driver.json` `resolved.threads`; `null` when the file lacks it or the teams differ in size), `ranks` (int?), `requested_total` and `started_total` (int?: per rank times `ranks`); for a placement with a rank unit (ADR-046, added 2026-12-09) also `tp_unit` (string), `started_ranks` (int?: records in `engine/placement_report.json` `ranks`), `driver_teams` (int?: `engine/driver.json` `resolved.teams`), `rank_layout` (list of `{rank, domain, threads, cpus, bound_nodes}` as the engine reported them) and `layout_problems` (list[string]: every difference from the requested ranks; empty when none) |
| `perf.reason` | string? | why perf is unavailable (`null` when available) |
| `perf.command_prefix` | list[string]? | the prefix put before `perf` (for example `sudo`), `null` when unavailable |
| `perf.events` | object | group → event name → the probe's description of the event (as resolved on this node; `{}` when unavailable) |
| `perf.sessions` | list[object] | one per perf process: `request_index` (int?; `null` for the load session), `group`, `command` (list), `spawn_ns`, `t0_ns`, `alignment` (method), `skew_ns`, `stop_ns`, `exit_code`, `raw_file` (name of the raw output under `perf/`) |
| `perf.windows_file` | string | `perf/windows.json` |
| `perf.warnings` | list[Warning] | the perf monitor's warnings |
| `power.sockets` | list[int] | sockets with a RAPL domain |
| `power.notes` | list[string] | for example that RAPL `dram` covers DDR only and HBM energy is inside the package domain |

`perf.groups` is `null` and `perf.alignment` is `null` when perf was not run. `metrics_by_perf_group` has the group
`none` when perf is unavailable. `checks` has one more entry, `harness` (§9), than the checks listed there.

### 7.6 `perf/<group>.csv.gz`

Interval counter series of one perf group (`mem` or `compute`), covering the requests of that group. Gzip CSV with a
header row. Times are already mapped to the trace clock.

| Column | Type | Meaning |
| --- | --- | --- |
| `t_start_ns`, `t_end_ns` | int | interval on the trace clock |
| `request_index` | int | request during which perf was running |
| `socket` | int? | socket ordinal; empty for system-wide values |
| `event` | string | normalized name: `cycles`, `ref_cycles`, `instructions`, `amx_busy`, `llc_misses`, `ddr_cas_rd`, `ddr_cas_wr`, `hbm_cas_rd`, `hbm_cas_wr`, `upi_rx_flits`, `upi_tx_flits`, `energy_pkg`, `energy_ram`, optional `dtlb_misses`, `topdown_*` |
| `raw_event` | string | the event string given to perf |
| `value` | float? | count in the interval as perf printed it; empty = `<not counted>` / `<not supported>` |
| `unit` | string | perf's unit field (may be empty) |
| `running_pct` | float? | enabled/running percentage (100 = no multiplexing) |

The unmodified perf output is kept as `perf/<group>-<request_index>.raw.txt.gz`.

Additions (added 2026-12-01; pending Lucian's review, Q-10):

- The perf session that covers the load window writes `perf/<group>-load.raw.txt.gz` (for example
  `perf/mem-load.raw.txt.gz`), and its rows have an empty `request_index`.
- `perf/windows.json` is written whenever the perf monitor ran, also when perf is unavailable (then every value is
  `null`). Fields: `schema_version`, `clock` (`CLOCK_MONOTONIC`), `calibration` (the factors of §7.1 `calibration`,
  each `{value, source}`), `warnings` (list[Warning]) and `windows`: one object per window of `markers.jsonl`
  (§7.3) with `phase` (`load`, `prefill` or `decode`), `request_index` (int?; `null` for load), `start_ns`, `end_ns`,
  `duration_s`, `perf_group` (string?), `per_socket` (list of objects with `socket`, `duration_s` and the values
  below), `total` (`duration_s` and the same values), `cover` (object; `{}` when no series covers the window),
  `min_running_pct` (float?) and `warnings`. The values, each `null` when not measured: `cycles`, `ref_cycles`,
  `instructions`, `amx_busy_cycles`, `llc_misses`, `ddr_cas_rd`, `ddr_cas_wr`, `hbm_cas_rd`, `hbm_cas_wr`,
  `upi_rx_flits`, `upi_tx_flits`, `energy_pkg_j`, `energy_dram_j`, `ipc`, `amx_busy_share`, `ghz_effective`,
  `ddr_read_bytes`, `ddr_write_bytes`, `hbm_read_bytes`, `hbm_write_bytes`, `upi_rx_bytes`, `upi_tx_bytes`,
  `ddr_read_gbps`, `ddr_write_gbps`, `hbm_read_gbps`, `hbm_write_gbps`, `power_pkg_w`, `power_dram_w`. The `total` and
  `per_socket` values of §8.3 are aggregated from these windows.
- Since R-3 (added 2026-12-01 by R-3; pending Lucian's review, Q-10): a value is `null` unless counted intervals cover the whole window (`perf_partial_cover`,
  or `event_not_counted` when part of it was `<not counted>`); a partial sum is never written. `min_running_pct` is
  taken over counted rows only. Each window has `shared_fraction` (`per_socket` list and `total`, keyed by the count
  fields `cycles` … `upi_tx_flits`, `energy_pkg_j`, `energy_dram_j`): the part of the value that comes from sampling
  intervals that also overlap another phase window, in [0, 1]; `null` where the value is `null`.

### 7.7 `power.csv.gz`

| Column | Type | Meaning |
| --- | --- | --- |
| `t_start_ns`, `t_end_ns` | int | interval on the trace clock |
| `socket` | int | socket ordinal |
| `domain` | string | `package` or `dram` |
| `energy_j` | float? | energy in the interval, counter wrap handled |

RAPL `dram` does not include HBM on Xeon Max (brief §3): HBM energy is not visible in this file.

### 7.8 `placement.json`

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `"1.0"` |
| `requested` | object | the `ResolvedPlacement` (§7.1 `placement.resolved`) and the wrapper argv |
| `snapshots` | list[object] | one per process (main process and each vLLM worker) and moment |
| `snapshots[].when` | string | `after_load` or `after_run` |
| `snapshots[].t_ns` | int | trace clock |
| `snapshots[].pid`, `snapshots[].role` | int, string | role: `main`, `rank-<r>` |
| `snapshots[].numastat_bytes` | object? | NUMA node id → bytes (`numastat -p`) |
| `snapshots[].numa_maps_bytes` | object? | NUMA node id → `{anon, file, heap, stack, total}` bytes (`/proc/<pid>/numa_maps`) |
| `measured` | object | `bytes_by_tier` (`hbm`, `ddr`: int?), `share_on_requested_tier` (float?; `null` for a `hybrid` placement, which requests both tiers) after load and after the run |
| `variant_detected` | string? | vLLM only: the variant the placement evidence shows (`stock` lands on the cores' DDR node in Flat mode) |
| `engine_reports` | list[string] | paths under `engine/` of engine placement reports (TinyLlama.c region report) |
| `warnings` | list[Warning] | |

Node ids here are measured data, read from the system, never configured.

Keys of `placement.json` that the table above does not list (added 2026-12-01; pending Lucian's review, Q-10) (the shape below is what
`src/bench/monitor/placement.py` writes; the rows above name fewer fields than it writes):

- `requested` also has `treatment`, `notes` (list[string]) and, per `ranks[]`, `socket`.
- `snapshots[]` also has `moment` (int), `source` (`on_ready_first`, `on_ready_last`, `on_done` or `stop`: which
  call took it), `request_index` (int?), `rank` (int?), `role_source` (`driver_pid`, `assigned`, `cpus_allowed` or
  `null`), `comm` (string?), `numastat_rows_bytes`, `policy_bytes`, `raw_files` (`numa_maps` and `numastat`: paths of
  the raw text under `placement/`, or `null`), `basis` (which source the bytes come from), `error` (`{code, message}`
  when the process could not be read, else absent), `requested_mem_nodes` (list[int]), `bytes_by_node`,
  `bytes_by_tier` (`hbm`, `ddr`), `bytes_by_socket` (all objects or `null`). `role` can also be `child`.
- `measured.after_load` and `measured.after_run` are each an object or `null`: `when`, `source`, `request_index`,
  `t_ns`, `basis`, `bytes_total`, `bytes_by_node`, `bytes_by_tier`, `bytes_by_socket`, `requested`
  (`tier`, `mem_nodes`, `policy`), `scope`, `bytes_scored`, `bytes_on_requested_nodes`, `share_on_requested_nodes`,
  `bytes_on_requested_tier`, `share_on_requested_tier`, `bytes_on_other_nodes_by_tier`, `per_process` (list: `pid`,
  `role`, `rank`, `comm`, `scored`, `basis`, `requested_mem_nodes`, the per-process byte and share fields, and
  `landing`: `dominant_tier`, `dominant_node`, `share_on_cpu_nodes`) and `processes_without_evidence`. The
  `bytes_by_tier` and `share_on_requested_tier` of the row `measured` above are the fields of these two objects.
  The totals (`bytes_total`, `bytes_by_node`, `bytes_by_tier`, `bytes_by_socket`) are over every process; the shares
  and `bytes_on_*` are over the **scored** processes only (`bytes_scored` is their total). `scope` is `workers` when
  the engine declared its worker process names and at least one was found (vLLM: `VLLM::Worker…`; the frontend and
  EngineCore have `scored: false`), else `all_processes` (llama.cpp and TinyLlama.c run as one process; if names were
  declared and none found, the warning `placement_workers_not_found` says so). Added 2026-12-01 (ADR-042 amendment;
  additive, pending Q-10).
- `variant_detected` here is always `null`; the decision is `summary.json` `variant_detected` (§7.5).
  `variant_detected_note` (string) says so.
- `engine_reports_parsed` (object: engine report path → parsed content, for reports up to 256 KiB).
- Raw files: `placement/numa_maps-<tag>.txt.gz` and `placement/numastat-<tag>.txt`, one pair per snapshot and
  process.

### 7.9 `engine/`

| File | Content |
| --- | --- |
| `driver.json` | driver self-description: `schema_version`, `driver`, `engine`, `argv`, `resolved`, `notes` (`drivers/README.md` §4); `driver` is `{name, version, source, contract}` (`contract` is the driver contract version, `1.2` today), `engine` is a string or `null` (as the driver reports it), `argv` the driver's own command line, `resolved` the values actually used (copied to `run.yaml` `engine.resolved`; the vLLM driver adds `resolved.warnings`, a list of `{code, message, fields}` objects such as `prefix_caching_unverified` when the engine's prefix-caching flag could not be read, added 2026-12-01 pending Q-10), `notes` list[string] (added 2026-12-01; pending Lucian's review, Q-10) |
| `stdout.log`, `stderr.log` | the driver's output streams |
| other files | raw engine self-reports, kept as produced (TinyLlama.c `--json` report, llama.cpp system info and buffer lines, vLLM worker logs, `llama-bench` cross-check output); never used in place of the trace |

### 7.10 `process.csv.gz` (added 2026-12-01; pending Lucian's review, Q-10)

RSS samples of the engine process tree (the driver and its descendants, for example vLLM workers), written by the
process monitor. Gzip CSV with a header row. Summary values are in `summary.json` `process_tree` and
`peak_rss_bytes` (§7.5).

| Column | Type | Meaning |
| --- | --- | --- |
| `t_ns` | int | sample time on the trace clock |
| `pid` | int | process id |
| `rss_bytes` | int | resident set size of that process at `t_ns` |

Since 2026-12-22 (ADR-048) the process tree is listed at every `ready` and between requests only; the samples inside a
request read the processes already known. Earlier runs listed it at every sample, which took 15 to 20 ms of a core each
time and stalled the token in flight when every core had an engine thread.

The file is written even when it holds only a few rows; an unreadable process is missing from the rows and has a
`process_unavailable` warning.

### 7.11 `sched.csv.gz` (added 2026-12-22, ADR-048)

One row per thread that ran or waited between the start and the end of a request (never during it: two snapshots of
`/proc`). Gzip CSV with a header row; written by the `sched` monitor.

| Column | Type | Meaning |
| --- | --- | --- |
| `request_index` | int | the request (warm-ups included) |
| `role` | string | `engine` (the driver's process tree), `harness` (the `bench` process and its other descendants) or `other` (any other process, main thread only) |
| `pid`, `tid`, `comm` | int, int, string | the thread |
| `cpu` | int | the CPU it last ran on |
| `pinned` | 0 or 1 | its allowed set is exactly one CPU |
| `run_ns`, `wait_ns` | int | time on a CPU, and time runnable but waiting for one, during the request |
| `voluntary`, `involuntary` | int | context switches during the request |

## 8. Metrics (definitions; computed in Phase 5)

### 8.1 Per request (`requests.jsonl` → `metrics`)

| Name | Unit | Definition |
| --- | --- | --- |
| `ttft_s` | s | `t_first_token − t_submit` |
| `prefill_tps` | tokens/s | `prompt_tokens / ttft_s` (includes the first sample) |
| `decode_tps` | tokens/s | `(output_tokens − 1) / (t_done − t_first_token)`; `null` (`not_applicable`) when `output_tokens = 1` |
| `tpot_s` | s | `1 / decode_tps` |
| `e2e_s` | s | `t_done − t_submit` |
| `itl_p50_s`, `itl_p90_s`, `itl_p99_s`, `itl_max_s`, `itl_mean_s`, `itl_stdev_s` | s | over the gaps `t_token[i] − t_token[i−1]`, i ≥ 1 |
| `itl_cv` | 1 | `itl_stdev_s / itl_mean_s` |
| `itl_first_k_mean_s`, `itl_steady_mean_s` | s | mean of the first `itl_first_k` gaps, and of the rest |
| `decode_tps_by_depth` | list[object] | `{position_start, position_end, tokens, tps}` per bucket of `depth_bucket_tokens` context positions; the token `t_token[i]` sits at position `prompt_tokens + i` |
| `first_divergence` | int? | filled only in `agreement.csv`, not here |

### 8.2 Aggregated (`summary.json` → `metrics`)

Every §8.1 scalar metric as a Stat (§4.3) over the R measured requests, all perf groups pooled. Warm-ups are never
included. `cv_above_threshold` is warned when the CV of `ttft_s` or `decode_tps` exceeds the protocol's
`cv_threshold` (0.05, brief §4.4). `metrics_by_perf_group` repeats the aggregation per group.

### 8.3 Per phase (`summary.json` → `phases.<load|prefill|decode>`)

Each phase has `per_socket` (list of objects with `socket`) and `total`, each with the fields below as Stats over the
requests whose perf group measures the field (memory fields from `mem`, compute fields from `compute`; power from
every request with power data). `load` has one value, not a Stat. The idle phase of brief §4.5 is the campaign's
idle baseline (§6.3), referenced from `summary.json` `power.idle_baseline`.

| Name | Unit | Definition |
| --- | --- | --- |
| `duration_s` | s | window length |
| `cycles`, `ref_cycles`, `instructions` | count | |
| `ipc` | 1 | `instructions / cycles` |
| `ghz_effective` | GHz | `cycles / ref_cycles × ref_ghz` (`calibration.ref_ghz`) |
| `amx_busy_cycles` | count | `EXE.AMX_BUSY` |
| `amx_busy_share` | 1 | `amx_busy_cycles / cycles` |
| `llc_misses` | count | |
| `ddr_read_bytes`, `ddr_write_bytes` | bytes | CAS count × `calibration.ddr_cas_bytes` |
| `hbm_read_bytes`, `hbm_write_bytes` | bytes | CAS count × `calibration.hbm_cas_bytes` |
| `ddr_read_gbps`, `ddr_write_gbps`, `hbm_read_gbps`, `hbm_write_gbps` | GB/s | bytes / `duration_s` / 10⁹ |
| `upi_rx_bytes`, `upi_tx_bytes` | bytes | flits × `calibration.upi_flit_bytes` |
| `bytes_read_per_token` | bytes | decode: `(ddr_read_bytes + hbm_read_bytes) / (output_tokens − 1)`; prefill: per prompt token |
| `nominal_bytes_per_token` | bytes | streamed weight bytes + KV bytes at the mean decode position, from the model facts and `kv_dtype` |
| `bytes_ratio` | 1 | `bytes_read_per_token / nominal_bytes_per_token` |
| `roofline_fraction` | 1 | achieved read GB/s of the tier / `calibration.roofline_gbps` of that tier |
| `upi_bytes_per_token` | bytes | `(upi_rx_bytes + upi_tx_bytes) / tokens` |
| `energy_pkg_j`, `energy_dram_j` | J | RAPL in the window |
| `power_pkg_w`, `power_dram_w` | W | energy / `duration_s` |
| `j_per_prompt_token`, `j_per_prompt_token_net` | J | prefill: `(energy_pkg_j + energy_dram_j) / prompt_tokens`; `_net` subtracts idle power × `duration_s` |
| `j_per_output_token`, `j_per_output_token_net` | J | decode: same over `output_tokens − 1` |

Additions (added 2026-12-01 by R-3; pending Lucian's review, Q-10):

- `shared_fraction`: object, count or energy field → Stat (`load`: float?) of the per-window `shared_fraction`
  (§7.6). It quantifies how much of prefill and decode values comes from intervals straddling `first_token`; the values
  themselves are not corrected.
- `energy_source`: `powercap`, `perf` or `null`. Chosen per phase: powercap when it gives package and DRAM for every
  socket of every window of the phase, else perf's RAPL rows (unit `Joules`) when they do the same for every request
  that ran perf, else whichever gives any value, powercap first. No value mixes the two sources; idle subtraction
  uses the same source. Under `perf`, energy Stats cover only the requests that ran perf (a `none`-group request has
  no energy: `not_measured`). `summary.json` `power.source` stays the powercap monitor's source.

## 9. Validity checks (`summary.json` → `checks`)

A `fail` makes the run `invalid` with a Reason; `warn` adds a warning only.

| Check | Fails when | Source |
| --- | --- | --- |
| `driver_exit` | the driver exited non-zero or by a signal | `drivers/README.md` §5 |
| `trace_valid` | `bench.trace.validate_trace` reports any problem (codes in its message) | ADR-003 |
| `output_length` | any request has `len(token_ids) ≠ output_tokens` | brief §4.1 |
| `merged_stream_items` | any request has fewer stamps than tokens | ADR-004 |
| `prompt_length` | `prompt_tokens ≠ input_tokens` | brief §4.1 |
| `manifest_hash` | `manifest_sha256` differs from `workload.manifest.prompt_sha256` | brief §4.6 |
| `request_count` | not exactly W warm-ups and R measured requests | brief §4.2 |
| `placement_match` | the measured share on the requested tier is below the documented threshold (set in WP-5.2) | brief §4.6 |
| `thread_count` | TinyLlama.c only: the team size the engine started differs from the requested one, or either cannot be determined (`skipped`, `not_applicable`, for other engines); added 2026-12-03, pending Lucian's review, Q-10; for a placement with a rank unit (ADR-046) also when the started rank count, a rank's threads, CPUs or domain, or its bound nodes (non-empty, within the requested memory nodes) differ from the request, or the engine report is missing | `summary.json` `threads` |
| `amx_prefill` | `amx_expected.prefill` is true and `amx_busy_cycles` in prefill is 0 (skipped, with a warning, when perf is unavailable) | ADR-012 |
| `amx_unexpected` | never fails: `warn` when AMX busy > 0 where not expected | ADR-012 |
| `no_multiplexing` | any perf event has `running_pct < 100` | brief §4.5 |
| `prefix_cache_off` | vLLM reports a prefix-cache hit | brief §4.1 |
| `cv` | never fails: `warn` above `cv_threshold` | brief §4.4 |
| `size_budget` | never fails: `warn` above 20 MB | ADR-019 |

Additions (added 2026-12-01; pending Lucian's review, Q-10):

- New checks (added 2026-12-01 by R-1 and R-2; pending Lucian's review, Q-10), in this order in `checks`: `prewarm`
  after `request_count`: fails when `prewarm_end − prewarm_start` in `markers.jsonl` is below
  `protocol.prewarm_seconds` (value: measured seconds; skipped for the fake engine and when the markers do not hold
  exactly one of each); `amx_build` after `amx_unexpected`: fails when `amx_expected` is true in a phase and
  `engine.build` says AMX kernels were not compiled in (`amx_compiled`, else the `isa` sentence; value
  `{amx_compiled, source, phases}`; skipped with `build_amx_unknown`, `build_not_recorded` or `not_applicable`).
- `thread_count` (added 2026-12-03; pending Lucian's review, Q-10) stands right after `placement_match` in `checks`.
- Since R-3, `amx_unexpected` judges decode only on perf intervals that do not overlap that request's prefill, and
  `no_multiplexing` only on counted rows.
- `placement_match` and the vLLM variant check use `protocol.placement_threshold` (R-2; 0.70 in the shipped campaigns,
  ADR-042); while it is `null` (a run with no campaign) they stay `skipped` (`placement_threshold_unset`).
- A run stopped by SIGTERM or SIGHUP (Slurm time limit, `scancel`) is finalized `invalid` with the Reason `harness`
  `terminated: SIGTERM` (or `SIGHUP`), usually with `driver_exit` and `request_count` failures; `bench` exits
  128 + the signal number (R-2).
- The budget of `size_budget` is 20 MiB = 20 · 1024 · 1024 bytes (`SIZE_BUDGET_BYTES`), not 20 · 10⁶ bytes.
- `summary.json` `checks` has one more entry, `harness`, written by the store, not by `bench.checks`. It is `pass`
  when the harness got through the run and its finalization, and `fail` (with a Reason `harness`) when the metrics or
  checks stage raised (`finalize_error` warning). It is listed first in `checks`.
- A check can be `skipped` (for example `amx_prefill` and `no_multiplexing` without perf, `prefix_cache_off` for
  engines other than vLLM, `placement_match` without placement evidence or without a threshold); the `detail` says
  why.

## 10. Where provenance lives

| Item | Location |
| --- | --- |
| engine pin, build, driver, variant, patched, patch hashes | `run.yaml` `engine`; `campaign.yaml` `engines` |
| model revision, tokenizer hash, artifact sha256 | `run.yaml` `model`, `checkpoint.files` |
| real checkpoint format | `run.yaml` `checkpoint` |
| KV dtype | `run.yaml` `engine.kv_dtype`; `index.csv` |
| manifest | `run.yaml` `workload.manifest`; every request line |
| topology | `run.yaml` `topology`; hash in `campaign.yaml` `nodes` |
| environment | `run.yaml` `environment`, `command` |
| AMX expectation | `run.yaml` `amx_expected`; result in `summary.json` `checks.amx_prefill` |

## 11. Changing the schema

1. Any change to a file described here bumps `schema_version`: **minor** (`1.0 → 1.1`) for additions (new optional
   field, new file, new enumerated value), **major** (`1.x → 2.0`) for a removal, a rename, or a change of meaning or
   unit. New warning codes need no bump.
2. A change needs an ADR (the schema is a contract, ADR-020) and Lucian's review for a major bump.
3. Update the constants (`bench.trace.TRACE_SCHEMA_VERSION` for the trace files) and this document in the same
   change, and add an entry below with the date, the ADR, what changed, and how to read old runs.
4. Existing results are never rewritten. A migration is either "readers handle both versions" or a script that writes
   **new** derived files next to the old ones; the entry names which.

### Migration notes

| Version | Date | ADR | Change | Old runs |
| --- | --- | --- | --- | --- |
| 1.0 | 2026-11-30 | ADR-020 | first version | — |
