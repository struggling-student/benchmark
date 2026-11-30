#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/_common.sh
source "${SCRIPT_DIR}/_common.sh"

CONFIG_PATH="${BENCH_CONFIG:-}"
MODEL=""
WORKLOAD=""
PROFILE=""
PROVIDER=""
VARIANT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config) CONFIG_PATH="${2:?--config requires a file}"; shift 2 ;;
        --model) MODEL="${2:?--model requires a YAML file}"; shift 2 ;;
        --workload) WORKLOAD="${2:?--workload requires a YAML file}"; shift 2 ;;
        --profile) PROFILE="${2:?--profile requires a YAML file}"; shift 2 ;;
        --provider) PROVIDER="${2:?--provider requires a value}"; shift 2 ;;
        --variant) VARIANT="${2:?--variant requires a value}"; shift 2 ;;
        -h|--help)
            printf 'Usage: %s --config FILE --model MODEL.yaml --workload WORKLOAD.yaml --profile PROFILE.yaml --provider PROVIDER --variant VARIANT\n' "$0"
            exit 0
            ;;
        *) die "Unknown argument: $1"; exit 2 ;;
    esac
done
for name in MODEL WORKLOAD PROFILE PROVIDER VARIANT; do
    [[ -n "${!name}" ]] || { die "${name} is required"; exit 2; }
done

load_cluster_config "${CONFIG_PATH}"
activate_bench_venv
command=(
    python -m bench.cli preflight
    --model "${MODEL}"
    --workload "${WORKLOAD}"
    --profile "${PROFILE}"
    --provider "${PROVIDER}"
    --variant "${VARIANT}"
)
[[ -n "${MODEL_ARTIFACT_ROOT:-}" ]] && command+=(--artifact-root "${MODEL_ARTIFACT_ROOT}")
"${command[@]}"
