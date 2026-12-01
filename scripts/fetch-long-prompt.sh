#!/usr/bin/env bash
# Fetch the pinned RULER files that tools/long_prompt re-implements (docs/workloads.md, ADR-025).
#
# The pin (repository, commit, path -> sha256) is read from
# configs/workloads/manifests/<stream>/sources.json. Files go to
# ${BENCH_CACHE:-$HOME/.cache/bench}/long-prompt/ruler-files/<commit>/, outside the repository.
# They are untrusted data: this script never executes or sources them; the build only parses them.
# Only github.com raw URLs at the pinned commit are used.
#
# Usage: scripts/fetch-long-prompt.sh [STREAM]        (default stream: long-prompt-v1)
# Exit codes: 0 every file present and matching its sha256; 1 mismatch or download failure.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
STREAM="${1:-long-prompt-v1}"
SOURCES="${REPO_ROOT}/configs/workloads/manifests/${STREAM}/sources.json"
PYTHON="${PYTHON:-python3}"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[[ "${STREAM}" =~ ^[a-z0-9][a-z0-9-]*$ ]] || die "invalid stream name: ${STREAM}"
[[ -r "${SOURCES}" ]] || die "no pin file: ${SOURCES}"

# -I: isolated mode. Prints "<repo>\t<commit>" then one "<path>\t<sha256>" per pinned file.
PINS="$("${PYTHON}" -I -c 'import json,sys
r = json.load(open(sys.argv[1]))["ruler"]
print(r["repo"] + "\t" + r["commit"])
for p, s in sorted(r["files"].items()):
    print(p + "\t" + s)' "${SOURCES}")"

REPO_URL="$(head -n1 <<<"${PINS}" | cut -f1)"
COMMIT="$(head -n1 <<<"${PINS}" | cut -f2)"
[[ "${REPO_URL}" =~ ^https://github\.com/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || die "unexpected repo URL: ${REPO_URL}"
[[ "${COMMIT}" =~ ^[0-9a-f]{40}$ ]] || die "the commit must be a full 40-hex sha: ${COMMIT}"
RAW_BASE="https://raw.githubusercontent.com/${REPO_URL#https://github.com/}/${COMMIT}"
DEST="${BENCH_CACHE:-${HOME}/.cache/bench}/long-prompt/ruler-files/${COMMIT}"

if command -v sha256sum >/dev/null 2>&1; then
    sha256_of() { sha256sum "$1" | cut -d' ' -f1; }
else
    sha256_of() { shasum -a 256 "$1" | cut -d' ' -f1; }
fi

status=0
while IFS=$'\t' read -r path pin; do
    [[ "${path}" =~ ^[A-Za-z0-9._/-]+$ && "${path}" != *..* ]] || die "unsafe path in the pin: ${path}"
    [[ "${pin}" =~ ^[0-9a-f]{64}$ ]] || die "malformed sha256 for ${path}"
    target="${DEST}/${path}"
    if [[ -f "${target}" && "$(sha256_of "${target}")" == "${pin}" ]]; then
        printf 'ok (cached): %s\n' "${path}"
        continue
    fi
    mkdir -p "$(dirname "${target}")"
    part="$(mktemp "$(dirname "${target}")/.part.XXXXXX")"
    if ! curl --fail --silent --show-error --location --proto '=https' --max-time 120 \
            --max-filesize 2000000 --output "${part}" "${RAW_BASE}/${path}"; then
        rm -f "${part}"; printf 'FAILED download: %s\n' "${path}" >&2; status=1; continue
    fi
    got="$(sha256_of "${part}")"
    if [[ "${got}" != "${pin}" ]]; then
        rm -f "${part}"
        printf 'MISMATCH %s\n  pinned     %s\n  downloaded %s\n' "${path}" "${pin}" "${got}" >&2
        status=1; continue
    fi
    mv "${part}" "${target}"
    printf 'ok: %s\n' "${path}"
done < <(tail -n +2 <<<"${PINS}")

[[ "${status}" -eq 0 ]] || die "at least one file failed; nothing was built from it"
printf 'RULER files verified in %s\n' "${DEST}"
