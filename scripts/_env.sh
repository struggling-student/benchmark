#!/usr/bin/env bash
# Environment loader, sourced (never executed) by every cluster-facing script:
#
#     source "<checkout>/scripts/_env.sh" || exit $?
#
# What it does, in order:
#   1. BENCH_CONFIG must name a readable env file (configs/cluster/*.env, git-ignored). It is never guessed.
#   2. The file is scanned BEFORE it is executed: a non-comment line that still contains a <placeholder> marker, or
#      that sets HF_TOKEN / HUGGING_FACE_HUB_TOKEN, is refused. Secrets come only from the environment.
#   3. The file is sourced as trusted shell code (set -a).
#   4. BENCH_CACHE and BENCH_RESULTS_ROOT are required and exported (BENCH_BUILD_ROOT, BENCH_MODEL_ROOT only when set).
#   5. BENCH_MODULES (space-separated names) is loaded with an explicit `module load`; no shell evaluation of strings.
#   6. The virtual environment ($BENCH_VENV, default <checkout>/.venv) is activated.
# Failures return 2 after a message on stderr; values are never echoed (only variable names and line numbers).
# It also defines bench_require VAR..., which returns 2 when a variable is unset, empty or a placeholder.

_BENCH_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_ENV_REPO_ROOT="$(cd "${_BENCH_ENV_DIR}/.." && pwd)"
unset _BENCH_ENV_DIR

bench_env_error() {
    printf 'ERROR: %s\n' "$*" >&2
}

bench_require() {
    local name value
    for name in "$@"; do
        value="${!name:-}"
        if [[ -z "${value}" ]]; then
            bench_env_error "${name} is unset or empty; set it in the file named by BENCH_CONFIG."
            return 2
        fi
        if [[ "${value}" == *'<'*'>'* ]]; then
            bench_env_error "${name} still contains a <placeholder>; set it in the file named by BENCH_CONFIG."
            return 2
        fi
    done
}

# Scan the env file as text. Prints the offending line numbers (never the line contents) and returns 2.
_bench_scan_env_file() {
    local file="$1" hits
    hits="$(grep -nE '^[[:space:]]*[^#[:space:]].*<[^<>]*>' "${file}" | cut -d: -f1 | paste -sd, - || true)"
    if [[ -n "${hits}" ]]; then
        bench_env_error "${file} still contains <placeholder> markers (line(s): ${hits}); replace every one, or comment out the optional settings."
        return 2
    fi
    hits="$(grep -nE '^[[:space:]]*(export[[:space:]]+)?(HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=' "${file}" | cut -d: -f1 | paste -sd, - || true)"
    if [[ -n "${hits}" ]]; then
        bench_env_error "${file} sets a Hugging Face token (line(s): ${hits}); secrets never go into the file. Export HF_TOKEN in your shell instead."
        return 2
    fi
}

_bench_load_modules() {
    local name
    [[ -n "${BENCH_MODULES:-}" ]] || return 0
    if ! type module >/dev/null 2>&1; then
        bench_env_error "BENCH_MODULES is set but the 'module' command is not available in this shell."
        return 2
    fi
    for name in ${BENCH_MODULES}; do
        if [[ ! "${name}" =~ ^[A-Za-z0-9._/+-]+$ ]]; then
            bench_env_error "BENCH_MODULES contains an invalid module name; names are separated by spaces and hold no shell syntax."
            return 2
        fi
    done
    printf 'Loading environment modules: %s\n' "${BENCH_MODULES}"
    # shellcheck disable=SC2086  # word splitting is the point: one argument per validated name
    module load ${BENCH_MODULES} || {
        bench_env_error "module load failed."
        return 2
    }
}

_bench_env_main() {
    local venv
    if [[ -z "${BENCH_CONFIG:-}" ]]; then
        bench_env_error "BENCH_CONFIG is not set; export it as the path of your cluster env file (copy configs/cluster/cresco8.example.env)."
        return 2
    fi
    if [[ ! -f "${BENCH_CONFIG}" || ! -r "${BENCH_CONFIG}" ]]; then
        bench_env_error "BENCH_CONFIG does not name a readable file: ${BENCH_CONFIG}"
        return 2
    fi
    _bench_scan_env_file "${BENCH_CONFIG}" || return 2

    set -a
    # shellcheck disable=SC1090  # a private, user-owned file; trusted shell input
    source "${BENCH_CONFIG}"
    set +a

    bench_require BENCH_CACHE BENCH_RESULTS_ROOT || return 2
    export BENCH_CACHE BENCH_RESULTS_ROOT
    [[ -z "${BENCH_BUILD_ROOT:-}" ]] || export BENCH_BUILD_ROOT
    [[ -z "${BENCH_MODEL_ROOT:-}" ]] || export BENCH_MODEL_ROOT
    export BENCH_REPO_ROOT="${BENCH_REPO_ROOT:-${BENCH_ENV_REPO_ROOT}}"

    _bench_load_modules || return 2

    venv="${BENCH_VENV:-${BENCH_ENV_REPO_ROOT}/.venv}"
    if [[ ! -r "${venv}/bin/activate" ]]; then
        bench_env_error "no virtual environment at ${venv}; run scripts/setup-venv.sh (or set BENCH_VENV)."
        return 2
    fi
    # shellcheck disable=SC1091
    source "${venv}/bin/activate"
}

_bench_env_main
_bench_env_status=$?
unset -f _bench_env_main
return "${_bench_env_status}" 2>/dev/null || exit "${_bench_env_status}"
