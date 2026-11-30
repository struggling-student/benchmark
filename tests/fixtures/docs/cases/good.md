# Good

Links: [decisions](../docs/refactor/DECISIONS.md), [section](../docs/refactor/DECISIONS.md#adr-001--sample-decision), [web](https://example.com/x), [mail](mailto:a@example.com), [self](#good).

Paths: `src/sample.py`, `tests/sample.txt`, `src/` and `src/sample.py::Thing`. Placeholders `src/<name>.py`, `configs/cluster/*.env` and `$BENCH_CACHE/src/x` are not checked.

Command: `bench check --configs`

```text
bench --log-level DEBUG run --engine x --model y --checkpoint z --placement p --workload w
bench check --topology
```

References: ADR-001, V-SAMPLE-1, step R-02.
