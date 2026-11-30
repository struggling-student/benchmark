#!/usr/bin/env bash
# Prepare the model artifacts of one model (ADR-026): `bench prepare` with the repository's interpreter.
# A thin wrapper; every argument goes to the command (see `scripts/prepare-models.sh --help`).
#
#   export HF_TOKEN=...        # only for the gated meta-llama/* repositories (8B, 1B); never written anywhere
#   scripts/prepare-models.sh llama-3.2-1b --checkpoint fp32 --record-revision \
#       --llamacpp-source DIR --tinyllama-source DIR
#   scripts/prepare-models.sh llama-3.2-1b --checkpoint q8 --engine vllm
#
# Order matters for TinyLlama.c Q8 (ADR-010): fp32 (all engines) first, then q8 with llamacpp before tinyllama.
# Needs the venv of scripts/setup-venv.sh plus the `prepare` extra (included in `dev`); conversion tools need
# torch and transformers in the interpreter given with --python (default: the venv's).
# Exit codes: 0 prepared or already up to date; 2 refused (needs HF_TOKEN, tokenizer mismatch, incomplete
# snapshot, existing different artifact, ...).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON}" -m bench.cli prepare "$@"
