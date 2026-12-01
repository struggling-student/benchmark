# WP-7.3 independent review (2026-12-01)

A fresh Opus agent reviewed the repository at `6174f22` with only `docs/refactor/BRIEF.md` and the repository as inputs,
read-only. This is its report, condensed by the manager without changing a finding; the fix status of each finding is
in the last column of the table (updated 2026-12-01 after R-1..R-4 merged) and in `docs/refactor/STATUS.md`. Everything the reviewer ran was local (macOS laptop,
fake engine, dry runs, synthetic models); nothing here is cluster-validated.

**Verdict (reviewer).** The repository covers nearly the whole brief and is unusually honest about what is unverified
(1166 passed, 6 skipped; docs checker clean). It is not hand-off ready as-is: one blocker (TinyLlama.c 2-socket thread
count), two normative checks that cannot fail on a real run (`placement_match`, the vLLM variant check), a Slurm
timeout or `scancel` that leaves a run with no status, and private cluster values that would be written into
`run.yaml`. All are small, local fixes.

## Findings

| # | Severity | Finding | Evidence (reviewer) | Fix |
| --- | --- | --- | --- | --- |
| F1 | blocker | TinyLlama.c 2-socket cells pass the CPU count of both sockets as `--threads`; at the pin `LLAMA_THREADS` is the team size per socket and a planned placement refuses a larger value | `src/bench/engines/tinyllama.py` `command()` uses `placement.union()`; TinyLlama.c `c5c73e3` `docs/configuration.md:92`, `src/kernels/kernels_simd.c:330-332` (checked again by the manager) | R-1 (`3f97469`): one rank per socket, `--threads` = one socket's CPUs; unequal sockets refused |
| F2 | major | `placement_match` and the vLLM variant check can never fail: no config sets `placement_threshold` | `store.py` passes `placement_threshold=None`; `checks.py` then returns `skipped` | R-2 (`f07ff7f`): **plumbing only** — `protocol.placement_threshold` reaches both checks, but every campaign leaves it `null`, so they stay `skipped` until Lucian chooses a sourced value (R-08/R-09) |
| F3 | major | SIGTERM (Slurm time limit, `scancel`) leaves a run with no `summary.json`, no index row, an orphaned driver; one time limit for all cells, never compared with the estimate | fake run killed with TERM: exit 143, no summary, driver still running | R-2 (`f07ff7f`): SIGTERM/SIGHUP finalize `invalid` (`terminated: SIGTERM`), driver tree killed, index row written, exit 143; optional `BENCH_SLURM_SIGNAL_GRACE`; time-limit warning per cell. Local only (V-RUN-*, V-SLURM-6) |
| F4 | major | `run.yaml` records the values of `BENCH_SLURM_*`, `BENCH_CONFIG`, `BENCH_CACHE`, … (private cluster values; campaigns are committed) | fake run with example values: all appeared in `environment.variables` | R-2 (`f07ff7f`): `BENCH_*` values recorded only from an allowlist; the rest by name in `environment.redacted`. Absolute paths in `command` remain (follow-up) |
| F5 | major | `bench run --protocol-from CAMPAIGN` with `--warmup/--measured/--prewarm-seconds` files a `valid` run the campaign then treats as done; prewarm under 30 s is never checked from the markers | fake run, then `cell_states()` reports `valid` | R-2 (`f07ff7f`): overrides with `--protocol-from` exit 2; new `prewarm` check from the markers |
| F6 | major | Per-phase counters and energy leak between prefill and decode (200 ms intervals prorated by overlap, no warning); decode `amx_unexpected` can fire on prefill AMX | constructed example: prefill AMX 100000, decode 150000 cycles | R-3 (`08b6923`): `shared_fraction` per field, `window_shared_interval`/`window_below_resolution`; decode AMX judged outside prefill |
| F7 | major (not verifiable locally) | Energy only from powercap `energy_uj` (root-only on recent kernels); perf's RAPL series is collected but unused | `rapl.py` note; `perf.py` collects `power/energy-*` | R-3 (`08b6923`): energy source per phase (powercap, else perf RAPL in Joules), never mixed, recorded as `energy_source`. Not verified on the cluster |
| F8 | major (not verified) | vLLM's frontend/EngineCore runs unpinned on the worker cores (`thread_policy: all-cores`, `reserve_cores_per_socket` always 0): may inflate vLLM inter-token times only | `bench campaign --dry-run`: `VLLM_CPU_OMP_THREADS_BIND` covers every core | Lucian (2026-12-01): "Go with the runbook step for F8" — matrix unchanged; the first cluster day records frontend/EngineCore thread placement and ITL with one core per socket left out (R-4) |
| F9 | major | `docs/results-format.md` misses files and keys the store writes (`process.csv.gz`, `perf/windows.json`, `engine/driver.json`, `process_tree`, `monitors`, `variant_check`, `harness`, 20 MiB) | greps | R-4 (`46b6c6e`; marked pending Q-10) |
| F10 | minor | Old scripts' cluster values (paths, partition, node, account) quoted in `INVENTORY.md` and `phase0/inventory.md` | the two files | R-4 (`46b6c6e`) |
| F11 | minor | A vLLM prefix-cache hit is only a note (brief §4.1: empty KV cache) | `drivers/vllm_driver.py` | R-1 (`3f97469`): exit 4 after the request is written; driver contract 1.2 |
| F12 | minor | A `<not counted>` perf row counts as multiplexing (`running_pct` 0) | `perf.py` parser | R-3 (`08b6923`): counted rows only; `event_not_counted` |
| F13 | minor | A partly covered perf window keeps a partial sum over the full window length (an estimate) | `markers.py` | R-3 (`08b6923`): partly covered window → `null` |
| F14 | minor | Nothing on the run path enforces an AMX build; without perf a Q8 cell on a non-AMX build is `valid` | `bench build --require-amx` off by default; adapters do not read build facts | R-1 (`3f97469`): new `amx_build` check; `engine.build.amx_compiled` (manager, `46b87b6`) |
| F15 | minor | Re-running `submit-campaign.sh` while jobs run resubmits in-flight cells (`--pending` reads only `index.csv`) | `campaign.py` | R-2 (`f07ff7f`): jobs named `bench-<campaign>-<cell>`, queued cells skipped via `squeue` |
| F16 | minor | `bench campaign --dry-run` prints placeholders instead of paths that exist | `campaign.py` dry-run renderer | R-2 (`f07ff7f`): dry runs print real model, build and manifest paths; placeholders only for run-time paths |
| F17 | nit | NaN logits pass `bench_argmax` silently | `drivers/common/bench.c` | R-1 (`3f97469`): `bench_argmax` → -1, exit 4; driver contract 1.2 |
| F18 | nit | `.gitignore` and the env example say results never live in git; brief §7 / ADR-019 commit reviewed campaigns | the two comments | R-4 (`46b6c6e`) |
| F19 | nit | The laptop fallback topology reports `snc_per_socket: 1` instead of null | `topology.py` fallback | R-4 (`46b6c6e`) |
| F20 | nit | The literal-guard tests scan only a few modules | `tests/test_topology*.py`, `tests/test_perf.py` | R-4 (`46b6c6e`) |

## Brief coverage (reviewer)

Met: §2.1, §2.2 (local), §3, §4.1 (except F11), §4.3 (local), §4.4, §5, §5.4, §6.1 (local), §8. Partly: §1 (F8), §2.3
(F14), §2.4 (F2), §4.2 (F3, F5), §4.5 (F6, F7, F13), §4.6 (F2), §6.2 (F1), §6.3 (F2), §7 (F4, F9), §10 (F1, F9), §12
(F4, F10). Phases met through 6. Not verifiable from the repository: §11.

## Not checked by the reviewer

Anything on the cluster (perf event names, `EXE.AMX_BUSY` on the pinned builds, powercap readability, real
`numa_maps`, vLLM affinity, the patch in the pinned image, `sbatch`/`flock` on the shared file system); real engine
runs on real weights; upstream behaviour of vLLM v0.34.0 and llama.cpp at the pin beyond the cited ADRs.
