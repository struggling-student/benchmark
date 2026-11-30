# Merge log

One line per merge into `refactor/three-engine`: date, WP, branch, summary, tests.

| Date | WP | Branch | Summary | Tests |
| --- | --- | --- | --- | --- |
| 2026-11-30 | — | `refactor/three-engine` | Integration branch created from `develop` at `0ed09ae`; brief committed | none (docs only) |
| 2026-11-30 | Phase 0 | `refactor/three-engine` | Phase 0 docs: PLAN, INVENTORY, DECISIONS, OPEN_QUESTIONS, VALIDATION, STATUS, discovery notes | old suite 84 passed (no code changed) |
| 2026-11-30 | WP-1.0 | `refactor/wp-1.0-tree-moves` | `src/llm_bench`→`src/bench`; history docs and `fixed_*` to `docs/history/`; banner, 11 profiles, 3 old scripts deleted; `.gitignore` per ADR-001. Manager fix: reverted `vllm_bench_*`→`vbench_*` mangling, restored preparation provenance test | 84 → 74 passed (10 tests removed with their premises, listed in INVENTORY §4) |
| 2026-11-30 | WP-1.3 | `refactor/wp-1.3-topology` | `topology.py` (sysfs discovery, HBM pairing by distance, Flat/Cache/SNC/SMT, allowed cpuset), `placement.py` (4 treatments, per-rank, renderers), 6 sysfs fixtures, `docs/hardware.md`. ADR-011 amended (`--physcpubind`) | 74 → 158 passed |
| 2026-11-30 | WP-1.1 | `refactor/wp-1.1-contracts` | config schema 1.0 (5 kinds, strict), trace schema + validators, `Engine` base, driver contract (`drivers/README.md`), `docs/results-format.md` (draft for Lucian's review), first configs. Manager fix: one placement type in `bench.types` (WP-1.3's `socket` + `union()` merged in) | 158 → 222 passed |
| 2026-11-30 | WP-1.2 | `refactor/wp-1.2-cli-store` | `bench` CLI (plan/run/check; prepare/build/campaign stubs), `store.py` per results-format, fake engine as a real driver subprocess with control pipe and failure injection, `launch.py` (Apptainer), old runner/results/backends/metadata/hardware removed, `setup-venv.sh`, dist `bench` 0.2.0. ADR-022 | 222 → 242 passed (venv and old interpreter) |
