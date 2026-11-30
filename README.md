# benchmark

A single-request CPU inference benchmark. It runs three engines the same way and stores everything it measures:

- **llama.cpp** (ggml CPU backend, AMX build),
- **vLLM** (CPU backend; stock, and a clearly labelled patched variant for HBM in Flat mode),
- **TinyLlama.c** (a C11 engine; `run` is FP32, `runq` is Q8_0).

The target is a two-socket Intel Xeon CPU Max node (HBM and DDR). The matrix is engine × model (Llama 3.2 1B,
Llama 3.1 8B and 70B) × checkpoint class (FP32, Q8) × placement (`hbm` or `ddr`, on 1 or 2 sockets) × workload shape.
One request is in flight at a time, batch 1. Prompts are fixed token IDs, decoding is greedy, and the output length is
exact. Every run writes a trace, hardware counters, power, placement evidence and validity checks in the format of
[results-format.md](docs/results-format.md). Analysis and plots are out of scope: a separate repository reads the
results.

Nothing here is validated on the cluster yet. Local runs prove that the code works, never what a machine can do. The
state is in [docs/refactor/VALIDATION.md](docs/refactor/VALIDATION.md).

## Quick start (laptop)

```bash
scripts/setup-venv.sh                      # creates .venv with the package and the dev extras
source .venv/bin/activate
bench plan pilot                           # the cells of the pilot campaign, with an estimate
bench run --engine fake --model llama-3.2-1b --checkpoint fp32 --placement ddr-1s \
    --workload smoke --shape 32x8          # one real run through the synthetic fake engine
bench campaign pilot --dry-run --topology quadrant-flat   # the exact commands, on a fixture topology
```

The fake engine computes nothing, and `bench campaign --dry-run` writes nothing. Results of local runs go to
`results/_local/`, which git ignores. The quick start needs no model, no engine build and no cluster.

## Documentation

Start at [docs/README.md](docs/README.md). The short list:

- [docs/overview.md](docs/overview.md): what is measured, the matrix, what a local run does and does not prove.
- [docs/setup.md](docs/setup.md): environment, engine builds, model preparation.
- [docs/running.md](docs/running.md): one cell, a suite, a campaign, Slurm.
- [docs/metrics.md](docs/metrics.md): the definitions, units, counters and validity checks.
- [docs/results-format.md](docs/results-format.md): the storage contract.
- [docs/refactor/BRIEF.md](docs/refactor/BRIEF.md): the brief this repository follows.
