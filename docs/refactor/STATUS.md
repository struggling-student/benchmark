# Refactor status

Live board for the three-engine refactor. The brief is `docs/refactor/BRIEF.md`.
Last update: 2026-11-30.

## Phase

**Phase 2: workloads — running (started 2026-11-30, Lucian's "Start Phase 2").** WP-2.1 and WP-2.2 run in
parallel; WP-2.3 follows WP-2.1. Still waiting for Lucian's review of `docs/results-format.md` (Q-10) before any
Phase 3 package that writes results is merged.

Deviation from `PLAN.md`: the plan lists WP-2.2 as depending on WP-2.1. The estimator needs only the suite shapes
(already in `configs/workloads/*.yaml` and parsed by `config.py`), not the manifests, so the two run in parallel. If
WP-2.1 changes a shape, WP-2.2 is rebased on it before its merge.

Phase 1: skeleton — done (2026-11-30).

Phase 0 done; Lucian said "go with defaults" on 2026-11-30, so every `OPEN_QUESTIONS.md` default and every pending
ADR is accepted.

Integration branch: `refactor/three-engine` (from `develop` at `0ed09ae`). Nothing is pushed to `origin`.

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
| WP-2.1 | Token-ID manifests and suites | Sonnet | `refactor/wp-2.1-manifests`, `../benchmark-wt/wp-2.1` | running | 2026-11-30 |
| WP-2.2 | Capacity and cost estimator, `bench plan` | Sonnet | `refactor/wp-2.2-estimator`, `../benchmark-wt/wp-2.2` | running | 2026-11-30 |
| WP-2.3 | Long-prompt importer (RULER) | Sonnet | — | waiting for WP-2.1 | 2026-11-30 |
| WP-3.1 … WP-7.3 | see `PLAN.md` | — | — | not started | 2026-11-30 |

## Blockers

- The CRESCO8 cluster is down. Nothing here is cluster-validated.
- Long-prompt benchmark: RULER by default (Q-02).

## Local environment notes

- `scripts/setup-venv.sh` creates `.venv` (Python 3.14.2 locally); `.venv/bin/python -m pytest -q` → 242 passed.
- Still on old code, replaced later: `legacy_config.py` + `preparation.py` (WP-3.5), `telemetry.py` (WP-4.2),
  `workloads.py` (WP-2.1), `slurm/benchmark.sbatch` + `scripts/_common.sh` (WP-6.2, currently broken: they call
  removed scripts).
- Local machine: macOS arm64. Engine runs here prove function only (brief §6.2, §12).
