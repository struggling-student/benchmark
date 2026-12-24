# Overview

## Purpose

This repository measures how fast three CPU inference engines run Llama models on a node whose memory is HBM plus DDR,
and why. The focus is the memory system: where the weights and the KV cache live (HBM or DDR, one socket or two) and
what that does to decode.

It is one harness that runs the three engines the same way and stores the data of every run. "The same way" means the
same token IDs in, the same number of tokens out, the same decoding rule, the same context cap, the same warm-up
policy, the same timing boundaries, the same counters and power sampling, and the same result format. Differences that
cannot be removed (numeric formats, KV dtype, threading model) are recorded in every run and labelled, never hidden
([BRIEF §1](refactor/BRIEF.md)).

Analysis, statistics across runs and plots are out of scope. A separate repository reads `results/` and needs only
[results-format.md](results-format.md).

## The matrix

The matrix is fixed by [BRIEF §2](refactor/BRIEF.md) and lives in `configs/`. Nothing below is chosen here.

### Engines

| Key | Variant | Pin (from `configs/engines/<key>.yaml`) |
| --- | --- | --- |
| `llamacpp` | stock | `ggml-org/llama.cpp`, ref `b12864`, commit `2924a0e26b10f75e3f970443d5fca204cea4cae1` |
| `tinyllama` | stock | `LucianCrainic/TinyLlama.c`, branch `develop`, commit `c5c73e36f074addc08d705da7635101cda19c785` |
| `vllm` | stock | vLLM `v0.34.0`, commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, CPU image by digest `sha256:b14c3a46a4b08852b32528643e070d57f3731cccb0fa33ef86d4f3b3f8ac36c4` |
| `vllm-hbm` | patched (`patched: true`) | the same vLLM pin plus `patches/vllm-cpu-worker-hbm.patch` (ADR-007, ADR-035) |

The pins come from ADR-002. `fake` is a fifth engine key for tests: it computes nothing and cannot appear in a
campaign (ADR-022). A patched variant is always labelled `vllm-hbm` in data and in documents, and is never presented as
stock vLLM. On a Flat node stock vLLM rebinds its memory to the DDR node of its cores, so `vllm` is run on `ddr-*`
placements and `vllm-hbm` on `hbm-*` placements in the campaigns (see the `matrix:` of `configs/campaigns/*.yaml` and
[engines/vllm.md](engines/vllm.md)).

### Models

| Key | Hugging Face ID | Revision |
| --- | --- | --- |
| `llama-3.2-1b` | `meta-llama/Llama-3.2-1B-Instruct` | `null` in the config until the first `bench prepare` records it (ADR-008) |
| `llama-3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | `null` until the first `bench prepare` records it |
| `llama-3.1-70b` | `NousResearch/Meta-Llama-3.1-70B-Instruct` (a mirror of `meta-llama/Llama-3.1-70B-Instruct`) | `d50656ee28e2c2906d317cbbb6fcb55eb4055a84`, the revision of the earlier 70B comparison |

`llama-3.2-1b` is for development and smoke tests, `llama-3.1-8b` is the main research model. All three share the
Llama 3 tokenizer vocabulary (128256). Gated repositories need `HF_TOKEN` from the environment. The token is never
written to a file, a log or a result.

### Checkpoints

There are two classes. A result carries the real format, never only the class name.

| Class | llama.cpp | TinyLlama.c | vLLM |
| --- | --- | --- | --- |
| `fp32` | F32 GGUF from the pinned snapshot | v3 export, program `run` | the pinned snapshot loaded with `dtype=float32` |
| `q8` | Q8_0 GGUF (blocks of 32, F16 scales) | `runq` on the same Q8_0 blocks, repacked from the GGUF (ADR-010) | INT8 W8A8 checkpoint, label `int8-w8a8-per-channel` (a published RedHatAI checkpoint at a pinned revision, ADR-008) |

vLLM's Q8 cell is not Q8_0 and is never labelled so. The fields `weight_format`, `group_size`, `scale_dtype`,
`activation_format`, `kv_dtype` and `lm_head_format` are recorded per run (results-format §7.1).

The KV-cache dtype follows ADR-009 and `settings.kv_dtype` of each engine config: F32 in FP32 cells for all three
engines; in Q8 cells the native dtype (TinyLlama.c F32, or BF16 when set, ADR-049; llama.cpp F16; vLLM BF16). It is recorded in every run and in
`index.csv`.

### Placements

| Key | Tier | Sockets |
| --- | --- | --- |
| `hbm-1s` | HBM | 1 |
| `hbm-2s` | HBM | 2 |
| `ddr-1s` | DDR | 1 |
| `ddr-2s` | DDR | 2 |
| `hybrid-1s` | HBM + DDR (TinyLlama.c only) | 1 |
| `hybrid-2s` | HBM + DDR (TinyLlama.c only) | 2 |

A placement names a tier and a number of sockets. It contains no NUMA node id and no core count. Both are derived at
run time from the discovered topology (`src/bench/topology.py`, `src/bench/placement.py`), so the same placement works
on Quadrant and on SNC4 nodes. See [hardware.md](hardware.md).

### Suites

The suites are in `configs/workloads/`. Shapes, tags and sources are in [workloads.md](workloads.md).

| Suite | Shapes (input × output) | Tag |
| --- | --- | --- |
| `smoke` | 32×8, 128×16 | balanced |
| `prefill-sweep` | 128, 512, 1024, 2048, 4096, 8192, 16384, 32768 × 1 | prefill-heavy |
| `decode` | 128 × 128, 512, 2048 | decode-heavy |
| `depth` | 2048, 8192, 32768 × 128 | depth |
| `shapes` | 1024×1024, 1024×8192, 8192×1024, 1500×13, 1020×129, 2048×128, 128×2048, 5000×500 | balanced, decode-heavy or prefill-heavy per shape |
| `long-prompt` | 16384, 32768, 65536 × 128, and 130944 × 128 (optional) | long-prompt |

### Campaigns

| Campaign | Content (from the header of `configs/campaigns/<key>.yaml`) |
| --- | --- |
| `pilot` | 24 cells, estimated 0.61 h of node time: 1B on `hbm-1s` with `smoke`, 8B Q8 on `hbm-1s` and `ddr-1s` with two shapes |
| `core` | 288 cells, estimated 44.5 h: 8B only, FP32 and Q8, four placements, a trimmed set of shapes |
| `full` | 1440 cells listed, 9 skipped for capacity, about 216.8 h: 1B, 8B and a reduced 70B set, 70B Q8 also on HBM and DDR together; `vllm-hbm` keeps one spare core per socket. Quadrant nodes only |
| `full-snc4` | the same 1440 cells for an SNC4 node, each engine with the rank form recommended there (ADR-051) |
| `smoke` | 120 cells, 2 skipped for capacity, about 5.6 h (load times assumed): the `smoke` suite only, on every model, checkpoint class and engine of `full`, with `full`'s placements (vLLM on every core) and reduced 70B set, without the 70B cells on HBM and DDR together. It proves that these cells load and run; its tier label is `pilot` |

The estimates are from `bench plan`, with a stated error of ±35%: rates come from the earlier comparison and the load
time is an assumption (ADR-024). They are not measurements. Run `bench plan <campaign>` for the current numbers.

## What is measured

Per request, from one monotonic-clock trace that every driver writes in the same schema (ADR-003): time to first
token, prefill rate, decode rate, time per output token, inter-token latency percentiles, decode rate by context
depth, and end-to-end time. Per process: load time and peak RSS.

Per phase (load, prefill, decode) and per socket, from the hardware: cycles, instructions, IPC, AMX-busy cycles, LLC
misses, DDR and HBM read and write bytes from the uncore CAS counters, UPI traffic, package and DRAM energy from RAPL
(powercap), and the derived bandwidth, bytes per token, joules per token and fraction of the measured roofline.

Per run: where the memory actually landed (`numa_maps` and `numastat -p` after load and after the run), the build, the
topology, the environment and every setting that differs between engines.

Per pair of runs: the index of the first generated token where two engines diverge (greedy agreement).

The definitions are in [metrics.md](metrics.md).

## What is not measured

- Concurrency, batching and serving load. One request is in flight, batch 1 ([BRIEF §1.1](refactor/BRIEF.md)).
- Model quality. The agreement check compares greedy outputs across engines as a sanity check. It is not an accuracy
  score, and the long-prompt suite is for performance only: whether the model finds the needle is not measured.
- HBM power. RAPL's DRAM domain does not include HBM on the Xeon Max, so HBM energy is not visible and is never
  estimated ([hardware.md](hardware.md) §7).
- GPUs, containers other than the vLLM image, and MLPerf compliance.

A value that cannot be measured is `null` with a warning that names the reason. It is never `0` and never an estimate
(rule 1, results-format §1).

## The single-request rule

Every cell runs in its own process. The lifecycle is fixed (BRIEF §4.2, ADR-013, ADR-016, ADR-021):

```
start process -> load model (timed) -> prewarm >= 30 s of compute (untimed)
-> W = 1 warm-up request of the measured shape (untimed) -> R = 6 measured requests -> teardown
```

The defaults are in `bench.config.Protocol` and in each campaign's `protocol:` block. The six measured requests cycle
through the perf groups: two with the memory counters, two with the compute counters, two with no perf at all, so there
is a clean-timing sample (ADR-016). No measured request is ever dropped. Prefix caching is off, and each request starts
with an empty KV cache. The prewarm exists because a node-wide kernel stall of several seconds was observed early in the
first compute of a process in earlier work ([BRIEF §3](refactor/BRIEF.md)); whether the 30 s removes it on the current
stack is a cluster check (V-STALL-1).

## Local runs and cluster runs

Rule 2: local runs prove function, never performance. A laptop run shows that the code path works, that the files have
the right shape and that the checks fire. It says nothing about speed, bandwidth or placement on the target node.

Concretely, on a laptop:

- there is no Xeon Max topology, so `hbm-*` placements cannot be resolved except on a fixture (`--topology`);
- there is usually no `perf` and no RAPL, so hardware and power fields are `null` with warnings;
- the `fake` engine produces synthetic timing, and the real engines need builds and model artifacts that exist only
  after `bench build` and `bench prepare`.

Nothing is cluster-validated until `docs/refactor/VALIDATION.md` says so with a job id. Section 1 of that file lists every
feature with its state, and section 2 is the ordered runbook for the first day back on the cluster. Local results go to
`results/_local/` (git-ignored). Only cluster campaigns are committed ([BRIEF §7](refactor/BRIEF.md)).

## Where to go next

[setup.md](setup.md) to build the engines and prepare the models, [running.md](running.md) to run cells and campaigns,
[metrics.md](metrics.md) for the definitions.
