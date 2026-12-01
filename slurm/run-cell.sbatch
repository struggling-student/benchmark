#!/usr/bin/env bash
# One campaign cell on one exclusive node:  bench campaign NAME --only CELL_ID
#
#   sbatch ... slurm/run-cell.sbatch CAMPAIGN CELL_ID [CAMPAIGN_ID] [--retry-invalid]
#   (use slurm/submit-campaign.sh, which sets the options)
#
# Required environment (submit-campaign.sh exports it): BENCH_CONFIG (your cluster env file) and BENCH_REPO_ROOT (this
# checkout; Slurm copies the script to a spool directory, so it cannot be derived from BASH_SOURCE).
#
# Slurm resources (partition, account, QOS, time limit, --cpus-per-task, node list) are NOT written here: they come
# from the env file through submit-campaign.sh on the sbatch command line. Only the shape is fixed below.
# Prior observation (2026-09, not verified again): `--exclusive` alone gave the task ONE CPU, hence the explicit
# --cpus-per-task and the cpuset guard in the preflight, which refuses (exit 2) when the allowed CPUs are fewer than
# the cell's placement needs.
# Exit codes of `bench campaign`: 0 valid, 1 some invalid, 2 error; they are the job's exit code.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
set -euo pipefail

campaign="${1:?usage: run-cell.sbatch CAMPAIGN CELL_ID}"
cell="${2:?usage: run-cell.sbatch CAMPAIGN CELL_ID [CAMPAIGN_ID] [--retry-invalid]}"
id_args=()
for extra in "${@:3}"; do
    case "${extra}" in
        --retry-invalid) id_args+=(--retry-invalid) ;;
        -*) printf 'run-cell: unknown option %s\n' "${extra}" >&2; exit 2 ;;
        *) id_args+=(--campaign-id "${extra}") ;;
    esac
done
: "${BENCH_REPO_ROOT:?BENCH_REPO_ROOT must name the benchmark checkout (exported by submit-campaign.sh)}"

# shellcheck disable=SC1091
source "${BENCH_REPO_ROOT}/scripts/_env.sh"
# shellcheck disable=SC1091
source "${BENCH_REPO_ROOT}/slurm/_preflight.sh"

bench_preflight "${campaign}" "${cell}"
printf '== bench campaign %s --only %s ==\n' "${campaign}" "${cell}"
exec bench campaign "${campaign}" --only "${cell}" --results-root "${BENCH_RESULTS_ROOT}" ${id_args[@]+"${id_args[@]}"}
