# Setup

First version: the "Model preparation" section only. The environment and engine-build sections come with their
work packages (`scripts/setup-venv.sh`, `bench build`).

## Model preparation

`bench prepare` turns a pinned Hugging Face snapshot into the files each engine loads, outside the repository
(brief section 12.4), under `${BENCH_MODEL_ROOT:-${BENCH_CACHE:-~/.cache/bench}/models}` (ADR-026). Design decisions:
ADR-029. Local runs of the tests prove the logic, not the real converters (VALIDATION V-PREP-1, V-PREP-2).

### What is made

One directory per `<model key>/<checkpoint class>/<engine family>/`, each with an `artifact.json`
(`schema: bench.artifact/1`; read it with `bench.artifacts.load_model_artifact`):

| Class | Family | Directory content | `files` keys | Made by |
| --- | --- | --- | --- | --- |
| `fp32` | `llamacpp` | `<model>-f32.gguf` | `gguf` | `convert_hf_to_gguf.py --outtype f32` from the snapshot |
| `q8` | `llamacpp` | `<model>-q8_0.gguf` | `gguf` | `convert_hf_to_gguf.py --outtype q8_0` from the snapshot (not via F16/BF16) |
| `fp32` | `tinyllama` | `<model>-fp32-v3.bin` | `checkpoint` | TinyLlama.c `tools/export.py --version 3 --hf <snapshot>` |
| `q8` | `tinyllama` | `<model>-q8-gs32-v3.bin` | `checkpoint` | `tools/repack_q8.py`: gs32 repack of the llama.cpp Q8_0 GGUF (ADR-010) |
| `fp32` | `vllm` | `snapshot/` | one per snapshot file, keyed by relative path; top-level `snapshot_dir` | the pinned snapshot (vLLM runs it with `dtype=float32`) |
| `q8` | `vllm` | `snapshot/` | as above | the RedHatAI W8A8 snapshot at the revision in the model config (ADR-008) |

Every `files` entry has `path` (relative to the directory), `bytes` and `sha256`. `artifact.json` also holds the
checkpoint fields of the model config (`weight_format`, `group_size`, ..., `derived_by`), `model_revision`,
`tokenizer_json_sha256`, `prepared_utc`, the tool provenance (`tools`: script sha256, commit) and `warnings`.

### Requirements

- `scripts/setup-venv.sh` (the `prepare` extra, `gguf` and `numpy`, is part of `dev`; or `pip install -e '.[prepare]'`).
- A llama.cpp source tree at the pinned commit (`configs/engines/llamacpp.yaml`) and a TinyLlama.c tree at its pin
  (`configs/engines/tinyllama.yaml`), for example from `git archive`; `bench prepare` never writes into them. If the tree
  is a git checkout its HEAD must be the pin; a tree without `.git` is accepted with a recorded warning.
- An interpreter with `torch` and `transformers` for the two conversion tools (`--python EXE`; default: the one running
  `bench`). Their other requirements are those of the tools themselves.
- `HF_TOKEN` in the environment for the gated `meta-llama/*` repositories (8B and 1B). It is read from the environment
  only, never printed, logged or written, and not passed to the conversion tools. The 70B (NousResearch mirror) and the
  RedHatAI W8A8 repositories are public. Without a token for a gated repository the command stops at once with
  "needs HF_TOKEN" and creates nothing.
- Disk and memory for the largest model are not measured here (the 70B listing is about 282 GB with the `original/`
  copy, about 141 GB without it, from the Hub listing on 2026-11-30).

### Commands

```bash
export HF_TOKEN=...                      # interactive shell; never in a file
scripts/prepare-models.sh llama-3.2-1b --checkpoint fp32 --record-revision \
    --llamacpp-source DIR --tinyllama-source DIR      # all three families, llama.cpp first
scripts/prepare-models.sh llama-3.2-1b --checkpoint q8 \
    --llamacpp-source DIR --tinyllama-source DIR      # needs the tinyllama fp32 artifact from the line above
git diff configs/models/llama-3.2-1b.yaml            # review and commit the recorded revision
```

`--engine llamacpp|tinyllama|vllm` limits a call to one family. TinyLlama.c Q8 repacks the llama.cpp Q8_0 GGUF and reuses
the header of the TinyLlama.c FP32 export (ADR-029 item 6), so `q8` for `tinyllama` needs `llamacpp q8` and
`tinyllama fp32` first; the command checks this before it touches the network.

### Revisions

The 70B model and every RedHatAI snapshot are pinned in `configs/models/*.yaml`. The 8B and 1B models are gated and
their `revision` is `null` until the first preparation with a token. A null revision makes `bench prepare` print what
`main` currently is and fail; `--record-revision` writes it into the YAML (the model, its tokenizer and the artifacts
derived from its repository) and continues. The change is left in the working tree: review it and commit it
(`docs(refactor): record the 1B revision`). A run needs a pinned revision (results-format 7.1).

### Checks that refuse

- **Tokenizer (VALIDATION V-WL-2).** The snapshot's `tokenizer.json` must have the sha256 recorded for the model in
  `configs/workloads/manifests/*/index.json`; the file is fetched and compared before any weights are downloaded. The
  recorded values are those of ungated mirrors. If the official repository differs, `prepare` refuses and prints both
  hashes: that is a finding to report, and the manifests are rebuilt with `bench.workloads`, not edited by hand.
- **Complete snapshot.** Every file of the Hub listing at the pinned commit (except `original/*`) must be present with its
  listed size; vLLM files are also compared with the Hub's LFS sha256.
- **Existing artifacts are never overwritten.** An intact artifact made from the same inputs prints `up-to-date` and
  nothing runs (its files are re-hashed). A different or unproven one is refused with the differences;
  `--move-aside` renames it to `<family>.<UTC stamp>` and prepares a new one.
- A failed preparation leaves no partial artifact: work happens in `.<family>.partial-<stamp>/` next to the target and
  is renamed when `artifact.json` is written.

### Not verified

The real converters on real weights, the official tokenizer hashes and the TinyLlama.c-versus-llama.cpp Q/K row order
are not exercised locally (no `HF_TOKEN`, no weights): VALIDATION rows V-PREP-2, V-TL-2 and runbook step R-12.
