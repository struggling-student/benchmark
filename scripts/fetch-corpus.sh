#!/usr/bin/env bash
# Download the pinned corpus of the token-ID manifests (docs/workloads.md, ADR-015/ADR-023).
#
# The pin (URL, sha256, size, file name) is read from
# configs/workloads/manifests/<stream>/sources.json. The file goes to
# ${BENCH_CACHE:-$HOME/.cache/bench}/corpus/, outside the repository, in a directory that holds
# nothing else. It is untrusted data: this script never executes or sources it.
#
# Usage: scripts/fetch-corpus.sh [STREAM]        (default stream: natural-v1)
# Exit codes: 0 verified and in place; 1 mismatch or download failure; 3 no pin recorded yet
# (the computed sha256 and size are printed so that they can be reviewed and pinned).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
STREAM="${1:-natural-v1}"
SOURCES="${REPO_ROOT}/configs/workloads/manifests/${STREAM}/sources.json"
PYTHON="${PYTHON:-python3}"
CORPUS_DIR="${BENCH_CACHE:-${HOME}/.cache/bench}/corpus"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[[ "${STREAM}" =~ ^[a-z0-9][a-z0-9-]*$ ]] || die "invalid stream name: ${STREAM}"
[[ -r "${SOURCES}" ]] || die "no pin file: ${SOURCES}"

# -I: isolated mode, so nothing is imported from the current directory.
read_pin() {
    "${PYTHON}" -I -c 'import json,sys
v = json.load(open(sys.argv[1]))["corpus"][sys.argv[2]]
print("" if v is None else v)' "${SOURCES}" "$1"
}

URL="$(read_pin url)"
FILENAME="$(read_pin filename)"
PIN_SHA="$(read_pin raw_sha256)"
PIN_SIZE="$(read_pin size_bytes)"
[[ "${URL}" == https://* ]] || die "the pinned URL must be https: ${URL}"
[[ "${FILENAME}" =~ ^[A-Za-z0-9._-]+$ ]] || die "unsafe file name in the pin: ${FILENAME}"

if command -v sha256sum >/dev/null 2>&1; then
    sha256_of() { sha256sum "$1" | cut -d' ' -f1; }
else
    sha256_of() { shasum -a 256 "$1" | cut -d' ' -f1; }
fi
size_of() { wc -c <"$1" | tr -d ' '; }

mkdir -p "${CORPUS_DIR}"
TARGET="${CORPUS_DIR}/${FILENAME}"
if [[ -n "${PIN_SHA}" && -f "${TARGET}" && "$(sha256_of "${TARGET}")" == "${PIN_SHA}" ]]; then
    printf 'ok: %s already present and matches the pin\n' "${TARGET}"
    exit 0
fi

PART="$(mktemp "${CORPUS_DIR}/.${FILENAME}.XXXXXX")"
trap 'rm -f "${PART}"' EXIT
curl --fail --silent --show-error --location --proto '=https' --max-time 300 \
    --max-filesize 20000000 --output "${PART}" "${URL}" || die "download failed: ${URL}"

GOT_SHA="$(sha256_of "${PART}")"
GOT_SIZE="$(size_of "${PART}")"
if [[ -z "${PIN_SHA}" || -z "${PIN_SIZE}" ]]; then
    printf 'NOT PINNED: sources.json has no sha256/size for %s\n' "${URL}" >&2
    printf '  downloaded sha256=%s size_bytes=%s\n' "${GOT_SHA}" "${GOT_SIZE}" >&2
    printf '  review the file header, record both values in %s, then rerun.\n' "${SOURCES}" >&2
    exit 3
fi
if [[ "${GOT_SHA}" != "${PIN_SHA}" || "${GOT_SIZE}" != "${PIN_SIZE}" ]]; then
    printf 'MISMATCH for %s\n  pinned     sha256=%s size=%s\n  downloaded sha256=%s size=%s\n' \
        "${URL}" "${PIN_SHA}" "${PIN_SIZE}" "${GOT_SHA}" "${GOT_SIZE}" >&2
    exit 1
fi
mv "${PART}" "${TARGET}"
trap - EXIT
printf 'ok: %s (sha256 %s, %s bytes)\n' "${TARGET}" "${GOT_SHA}" "${GOT_SIZE}"
