# History

Material from the old two-backend GPU and CPU harness (`llm_bench`), kept for the record. Nothing here is
used by the code, and none of it is a current instruction.

- `old-README.md`: the README of the old harness (GPU, Docker, `sapienza.env`, `llm-bench`).
- `01_CLUSTER_PREREQUISITES.md`: Slurm/GPU/CUDA discovery guide for an empty cluster account.
- `02_ENVIRONMENT_AND_MODEL_SETUP.md`: environment, providers and model preparation of the old harness; replaced by `docs/setup.md`.
- `03_RUNNING_THE_BENCHMARKS.md`: composition, profiles and result directory of the old harness; replaced by `docs/running.md`.
- `04_METRICS_AND_RESULTS.md`: schema 2.0 metrics of the old harness; replaced by the new results format.
- `05_CPU_HBM_ROADMAP.md`: CPU-HBM roadmap and platform notes of the old campaign.
- `06_LITERATURE_RESULTS.md`: published baselines for the literature batch workloads.
- `fixed-workloads/`: the ten literature batch workloads (`number_of_prompts: 128`). They do not fit
  single-request measurement (brief §5.2); `fixed_30000_10000.yaml` is the only one already single-request.
- `investigations/llamacpp-placement-instability.md`: llama.cpp placement investigation, kept for the record.
