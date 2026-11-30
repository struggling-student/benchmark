# Standing rules for agent sessions

This repository is being refactored into a three-engine CPU inference benchmark (llama.cpp, vLLM CPU, TinyLlama.c).
Read `docs/refactor/BRIEF.md` first; it is the source of truth. Decisions: `docs/refactor/DECISIONS.md`. Plan and work
packages: `docs/refactor/PLAN.md`. Live state: `docs/refactor/STATUS.md`.

## Rules

1. Never invent a number, path, partition, node name or engine capability. Unknown → `null` + a warning naming the
   reason in data; "not verified" in docs. Every number in a doc has a source.
2. Local runs prove function, never performance. Nothing is cluster-validated until `docs/refactor/VALIDATION.md` says
   so with a job id.
3. Never hard-code NUMA node ids or core counts. Derive them from `src/bench/topology.py`.
4. Never delete or overwrite a result. Re-runs get new run ids. Local runs go to `results/_local/` (git-ignored).
5. No secrets in files, logs or results (`HF_TOKEN` only from the environment). No weights, GGUFs or containers in git.
   No cluster connection details in the repository; cluster values live in the git-ignored `configs/cluster/*.env`.
6. Do not modify TinyLlama.c, llama.cpp or vLLM in their own repositories. vLLM changes go to `patches/`; needs from
   TinyLlama.c go to `docs/requests/tinyllama.md`. Patched variants are always labelled.
7. A work package changes only its owned paths (`docs/refactor/PLAN.md`). Report anything else instead of editing it.
8. Keep old tests passing until their code is removed on purpose; list the removal in `docs/refactor/INVENTORY.md`.
9. Conventional commits (`feat(engines): …`, `fix(monitor): …`, `docs(refactor): …`, `refactor: …`, `test: …`) with the
   repository's git identity. No co-author trailers, no tool names in commit messages or branch names. Never push,
   never force-push, never rewrite `develop`.

## Tests

```
scripts/setup-venv.sh        # once: creates .venv with the package and dev extras
.venv/bin/python -m pytest -q
```

In a worktree, run `scripts/setup-venv.sh` inside the worktree (each worktree has its own `.venv`).
