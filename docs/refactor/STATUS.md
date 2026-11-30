# Refactor status

Live board for the three-engine refactor. The brief is `docs/refactor/BRIEF.md`.
Last update: 2026-11-30.

## Phase

**Phase 1: skeleton — in progress.** Phase 0 done; Lucian said "go with defaults" on 2026-11-30, so every
`OPEN_QUESTIONS.md` default and every pending ADR is accepted.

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
| WP-1.2 | CLI, fake engine, store, old-code removal | Sonnet | `refactor/wp-1.2-cli-store` · `../benchmark-wt/wp-1.2` | running | 2026-11-30 |
| WP-1.3 | Topology and placement | Opus | merged | done | 2026-11-30 |
| WP-2.1 … WP-7.3 | see `PLAN.md` | — | — | not started | 2026-11-30 |

## Blockers

- The CRESCO8 cluster is down. Nothing here is cluster-validated.
- Long-prompt benchmark: RULER by default (Q-02).

## Local environment notes

- The checkout has no `.venv` yet; the 84-test baseline was run with another project's interpreter (see
  `INVENTORY.md`). WP-1.2 adds `scripts/setup-venv.sh`.
- Local machine: macOS arm64. Engine runs here prove function only (brief §6.2, §12).
