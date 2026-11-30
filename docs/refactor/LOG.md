# Merge log

One line per merge into `refactor/three-engine`: date, WP, branch, summary, tests.

| Date | WP | Branch | Summary | Tests |
| --- | --- | --- | --- | --- |
| 2026-11-30 | — | `refactor/three-engine` | Integration branch created from `develop` at `0ed09ae`; brief committed | none (docs only) |
| 2026-11-30 | Phase 0 | `refactor/three-engine` | Phase 0 docs: PLAN, INVENTORY, DECISIONS, OPEN_QUESTIONS, VALIDATION, STATUS, discovery notes | old suite 84 passed (no code changed) |
| 2026-11-30 | WP-1.0 | `refactor/wp-1.0-tree-moves` | `src/llm_bench`→`src/bench`; history docs and `fixed_*` to `docs/history/`; banner, 11 profiles, 3 old scripts deleted; `.gitignore` per ADR-001. Manager fix: reverted `vllm_bench_*`→`vbench_*` mangling, restored preparation provenance test | 84 → 74 passed (10 tests removed with their premises, listed in INVENTORY §4) |
