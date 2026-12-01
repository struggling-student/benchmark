# Phase 0 discovery notes

Raw evidence behind `docs/refactor/{INVENTORY,DECISIONS,PLAN,OPEN_QUESTIONS,VALIDATION}.md`, written on 2026-11-30 by
four read-only discovery passes. Every claim cites a file and line, a commit, or a URL. They are kept as the record of
what was checked; they are not maintained. Where a note and `DECISIONS.md` disagree, `DECISIONS.md` wins.

| Note | Scope |
| --- | --- |
| `inventory.md` | every tracked file of this repository at `0ed09ae`: role, verdict, target path; the existing code in detail |
| `tinyllama-prior-art.md` | `TinyLlama.c@6647545` cross-engine comparison (drivers, perf groups, vLLM patch, Q8 repack, results, lessons) and the engine API at `develop` `c5c73e3` |
| `engine-facts.md` | the brief's "verify" items checked against llama.cpp `b12867` source and vLLM `v0.34.0` source and docs; proposed pins |
| `workloads-capacity-cost.md` | model facts, KV bytes, refined suites, capacity table, wall-clock estimator, long-prompt shortlist, manifest design |

Some notes mention facts from earlier, unpublished cluster sessions. Those are marked as such and are not evidence on
their own.
