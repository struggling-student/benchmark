#!/usr/bin/env bash
# "Build" the vLLM engine: pull the pinned CPU image by digest into a SIF and write build-facts.json
# (ADR-002, ADR-026). vLLM is not compiled here; it runs from the official image through Apptainer.
#
# Usage: scripts/build-vllm.sh --image REF@sha256:DIGEST --out DIR [--engine KEY]
#   --image   image reference pinned by digest, e.g. docker.io/vllm/vllm-openai-cpu:v0.34.0-x86_64@sha256:<64 hex>
#             (an optional docker:// prefix is accepted). It must equal the pin of the engine config.
#   --out     output directory; receives vllm.sif and build-facts.json. Never overwritten: a second
#             run into the same directory is refused.
#   --engine  engine config key whose pin is checked and whose commit is recorded (default: vllm).
#
# Environment: PYTHON (default <repo>/.venv/bin/python) reads the engine config and writes the JSON;
# apptainer must be on PATH. Pulling needs network access: run it where the cluster allows it (a
# compute node or the login node's transfer policy); it is not run by any test.
#
# Exit codes: 0 done; 2 usage, pin mismatch, output exists or apptainer missing; 3 pull failed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }

IMAGE="" OUT="" ENGINE="vllm"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --image) [[ $# -ge 2 ]] || die "--image needs a value"; IMAGE="$2"; shift 2 ;;
        --out) [[ $# -ge 2 ]] || die "--out needs a value"; OUT="$2"; shift 2 ;;
        --engine) [[ $# -ge 2 ]] || die "--engine needs a value"; ENGINE="$2"; shift 2 ;;
        -h|--help) sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done
[[ -n "${IMAGE}" ]] || die "--image is required"
[[ -n "${OUT}" ]] || die "--out is required"
[[ "${ENGINE}" =~ ^[a-z0-9][a-z0-9.-]*$ ]] || die "invalid --engine: ${ENGINE}"

REF="${IMAGE#docker://}"
[[ "${REF}" =~ ^[^[:space:]@]+@sha256:[0-9a-f]{64}$ ]] \
    || die "--image must be REF@sha256:<64 hex characters>; got: ${IMAGE}"
DIGEST="${REF##*@}"
# Apptainer (1.4.0 on the cluster) refuses a reference that has both a tag and a digest. The digest alone
# names the same image, so the pull uses NAME@DIGEST; the full pinned REF is still what the facts record.
PULL_REF="${REF%@*}"
PULL_REF="${PULL_REF%:*}@${DIGEST}"

# The image must be the one the engine config pins (the digest is the build key, ADR-026).
PIN="$("${PYTHON}" - "${ENGINE}" <<'PY'
import sys
from bench.config import load_engine

pin = load_engine(sys.argv[1]).pin
print(pin.image_digest or "")
print(pin.commit or "")
print(pin.image or "")
PY
)" || die "cannot read the engine config '${ENGINE}' with ${PYTHON}"
PIN_DIGEST="$(sed -n 1p <<<"${PIN}")"
PIN_COMMIT="$(sed -n 2p <<<"${PIN}")"
PIN_IMAGE="$(sed -n 3p <<<"${PIN}")"
[[ -n "${PIN_DIGEST}" ]] || die "engine '${ENGINE}' pins no image digest"
[[ "${DIGEST}" == "${PIN_DIGEST}" ]] \
    || die "image digest ${DIGEST} is not the pinned ${PIN_DIGEST} (changing a pin needs an ADR)"
[[ "${REF%@*}" == "${PIN_IMAGE}" ]] \
    || die "image reference ${REF%@*} is not the pinned ${PIN_IMAGE}"

SIF="${OUT}/vllm.sif"
FACTS="${OUT}/build-facts.json"
[[ ! -e "${SIF}" && ! -e "${FACTS}" ]] \
    || die "${OUT} already holds a build; builds are never overwritten (use a new --out)"
command -v apptainer >/dev/null 2>&1 || die "apptainer is not on PATH"

mkdir -p "${OUT}"
if ! apptainer pull "${SIF}" "docker://${PULL_REF}"; then
    printf 'ERROR: apptainer pull failed for docker://%s\n' "${PULL_REF}" >&2
    exit 3
fi
[[ -f "${SIF}" ]] || { printf 'ERROR: apptainer pull wrote no %s\n' "${SIF}" >&2; exit 3; }

if command -v sha256sum >/dev/null 2>&1; then
    SIF_SHA="$(sha256sum "${SIF}" | cut -d' ' -f1)"
else
    SIF_SHA="$(shasum -a 256 "${SIF}" | cut -d' ' -f1)"
fi
APPTAINER_VERSION="$(apptainer --version 2>/dev/null || true)"

"${PYTHON}" - "${FACTS}" "${REF}" "${DIGEST}" "${PIN_COMMIT}" "${SIF_SHA}" "${APPTAINER_VERSION}" <<'PY'
import json
import sys
from datetime import datetime, timezone

path, ref, digest, commit, sif_sha, apptainer = sys.argv[1:7]
prebuilt = "prebuilt image: not compiled by this repository"
facts = {
    "commit": commit or None,
    "compiler": None,
    "compiler_version": None,
    "flags": None,
    "isa": None,
    "openmp": None,
    "programs": {"image": "vllm.sif"},
    "options": {
        "image_ref": ref,
        "image_digest": digest,
        "sif": "vllm.sif",
        "sif_sha256": sif_sha,
        "apptainer_version": apptainer or None,
        "pulled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    },
    "warnings": [
        f"compiler: null ({prebuilt})",
        f"compiler_version: null ({prebuilt})",
        f"flags: null ({prebuilt})",
        "isa: null (the CPU kernels are selected at run time inside the image; the node's ISA "
        "flags come from topology discovery)",
        f"openmp: null ({prebuilt})",
        "commit is the pinned source commit of the release (ADR-002); that the image was built from "
        "it is the publisher's claim and is not verified here",
    ],
}
with open(path, "w", encoding="utf-8") as handle:
    json.dump(facts, handle, indent=2, allow_nan=False)
    handle.write("\n")
PY
printf 'wrote %s and %s\n' "${SIF}" "${FACTS}"
