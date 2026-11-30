# Refactor status

Live board for the three-engine refactor. The brief is `docs/refactor/BRIEF.md`.
Last update: 2026-11-30.

## Phase

**Phase 0: discovery and plan — done, waiting at the checkpoint.** Waiting for Lucian's go and answers to
`OPEN_QUESTIONS.md` (each has a default). Phase 1 does not start before that.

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
| WP-1.0 … WP-7.3 | see `PLAN.md` | — | — | not started (checkpoint) | 2026-11-30 |

## Blockers

- Lucian's go at the Phase 0 checkpoint.
- The CRESCO8 cluster is down. Nothing here is cluster-validated.
- The long-prompt benchmark is not named (Q-02; default RULER).

## Local environment notes

- The checkout has no `.venv` yet; the 84-test baseline was run with another project's interpreter (see
  `INVENTORY.md`). WP-1.2 adds `scripts/setup-venv.sh`.
- Local machine: macOS arm64. Engine runs here prove function only (brief §6.2, §12).
