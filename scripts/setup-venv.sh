#!/usr/bin/env bash
# Create ./.venv with a Python >= 3.10 and install this repository in editable mode with the dev extras.
#
#   scripts/setup-venv.sh            # picks the first python3.x >= 3.10 on PATH
#   PYTHON=/path/to/python scripts/setup-venv.sh
#
# No GPU or CUDA probing: this benchmark targets CPUs.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PATH="${VENV_PATH:-${REPO_ROOT}/.venv}"

is_supported() {
    "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1
}

pick_python() {
    if [[ -n "${PYTHON:-}" ]]; then
        printf '%s\n' "${PYTHON}"
        return 0
    fi
    local candidate
    for candidate in python3.14 python3.13 python3.12 python3.11 python3.10 python3 python; do
        if command -v "${candidate}" >/dev/null 2>&1 && is_supported "${candidate}"; then
            command -v "${candidate}"
            return 0
        fi
    done
    return 1
}

if ! python_bin="$(pick_python)"; then
    printf 'error: no Python >= 3.10 found on PATH; set PYTHON=/path/to/python\n' >&2
    exit 1
fi
if ! is_supported "${python_bin}"; then
    printf 'error: %s is older than Python 3.10\n' "${python_bin}" >&2
    exit 1
fi

if [[ -e "${VENV_PATH}" ]]; then
    printf 'error: %s already exists; remove it or set VENV_PATH to create another environment\n' \
        "${VENV_PATH}" >&2
    exit 1
fi

"${python_bin}" -m venv "${VENV_PATH}"
"${VENV_PATH}/bin/python" -m pip install --quiet --upgrade pip
"${VENV_PATH}/bin/python" -m pip install --quiet -e "${REPO_ROOT}[dev]"

printf 'Virtual environment: %s\n' "${VENV_PATH}"
"${VENV_PATH}/bin/python" -VV
printf 'Run the tests with: %s -m pytest -q\n' "${VENV_PATH}/bin/python"
