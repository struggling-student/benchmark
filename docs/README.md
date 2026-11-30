# Documentation

This benchmark runs llama.cpp, vLLM (CPU) and TinyLlama.c the same way, one request at a time, and stores every
measurement. The brief that defines the work is [refactor/BRIEF.md](refactor/BRIEF.md). Nothing described here is
validated on the cluster until [refactor/VALIDATION.md](refactor/VALIDATION.md) says so with a job id.

## Reading order

First time, read these in order.

| # | Document | What it gives you |
| --- | --- | --- |
| 1 | [overview.md](overview.md) | Purpose, the matrix, what is and is not measured, why local runs prove nothing about speed. |
| 2 | [setup.md](setup.md) | The Python environment, AMX builds of each engine, model preparation, the cluster env file. |
| 3 | [running.md](running.md) | One cell, a suite, a campaign, locally and on Slurm; where results land; exit codes. |
| 4 | [workloads.md](workloads.md) | Every suite and shape, its tag and source, the token-ID manifests, the long-prompt suite. |
| 5 | [metrics.md](metrics.md) | The definitions: metrics, phase windows, counters, energy, calibration, validity checks. |
| 6 | [results-format.md](results-format.md) | The storage contract with the analysis repository, field by field. |

## Reference

| Document | What it gives you |
| --- | --- |
| [hardware.md](hardware.md) | Xeon Max topology, Flat, Cache, Quadrant and SNC4, placement treatments, rooflines, what RAPL can see. |
| [engines/llamacpp.md](engines/llamacpp.md) | llama.cpp: settings, placement, AMX, driver, build, fairness notes. |
| [engines/vllm.md](engines/vllm.md) | vLLM: the stock and patched variants, the Flat-mode problem, settings, driver, checkpoints. |
| [engines/tinyllama.md](engines/tinyllama.md) | TinyLlama.c: settings, placement, Q8 treatment, driver. |
| [requests/tinyllama.md](requests/tinyllama.md) | What the benchmark asks of TinyLlama.c. Requests only; the engine is not modified here. |
| [history/](history/README.md) | Old documents kept for the record: the previous README, literature baselines, investigations. |

## The refactor record

These files belong to the refactor and are the source of truth for decisions and state.

| Document | What it gives you |
| --- | --- |
| [refactor/BRIEF.md](refactor/BRIEF.md) | The mission, the fixed matrix, the measurement protocol, the target layout. |
| [refactor/DECISIONS.md](refactor/DECISIONS.md) | The ADR log: context, decision and consequences, by number. |
| [refactor/PLAN.md](refactor/PLAN.md) | Phases and work packages. |
| [refactor/STATUS.md](refactor/STATUS.md) | The live board. |
| [refactor/VALIDATION.md](refactor/VALIDATION.md) | Per feature: implemented, tested locally, validated on the cluster. Section 2 is the runbook for the first day back on the cluster. |
| [refactor/INVENTORY.md](refactor/INVENTORY.md) | Old path to new path, or deleted with a reason. |
| [refactor/OPEN_QUESTIONS.md](refactor/OPEN_QUESTIONS.md) | Questions for the owner, each with a proposed default. |
| [refactor/LOG.md](refactor/LOG.md) | One line per merge. |

## Where to go for a task

- Run something on a laptop: the quick start in the [README](../README.md), then [running.md](running.md).
- Prepare a cluster session: [refactor/VALIDATION.md](refactor/VALIDATION.md) section 2, then [running.md](running.md).
- Read a result: [results-format.md](results-format.md) for fields, [metrics.md](metrics.md) for meaning.
- Understand why a placement or an engine behaves as it does: [hardware.md](hardware.md) and [engines/](engines/).

## Writing style

- Plain, precise, short sentences. Commands are examples to run, not claims about any cluster.
- Never invent a partition, an account, a node name, a module name, a path or a number. An unknown is "not verified".
- Every number names its source: a config file, an ADR, a section of the results format, or a job.
- If the code and a document disagree, the code is right and the document is fixed.
