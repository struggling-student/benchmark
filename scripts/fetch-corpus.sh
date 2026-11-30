#!/usr/bin/env bash
# Put the pinned corpus of a token-ID manifest stream into ${BENCH_CACHE:-$HOME/.cache/bench}/corpus/
# (docs/workloads.md, ADR-023). The pins live in configs/workloads/manifests/<stream>/sources.json:
# the corpus file's sha256 and size, and, when the file is extracted from a dataset, the container's
# repository, revision, sha256 and size. Downloads are untrusted data: nothing in them is executed.
#
# Usage: scripts/fetch-corpus.sh [STREAM]        (default stream: natural-v1)
# Exit codes: 0 verified and in place; 2 mismatch, download failure or no pin.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
STREAM="${1:-natural-v1}"
[[ "${STREAM}" =~ ^[a-z0-9][a-z0-9-]*$ ]] || { echo "ERROR: invalid stream name: ${STREAM}" >&2; exit 2; }
PYTHON="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON}" -m bench.workloads fetch-corpus --stream "${STREAM}"
