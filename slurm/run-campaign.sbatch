#!/usr/bin/env bash
# A whole (small) campaign, cells one after the other on one exclusive node:  bench campaign NAME
#
#   sbatch ... slurm/run-campaign.sbatch CAMPAIGN [CAMPAIGN_ID]
#
# See run-cell.sbatch for the environment, the origin of the Slurm resources and the cpuset guard (here it checks every
# runnable cell of the campaign). The campaign is resumable (WP-6.1): resubmitting continues where it stopped, and a
# job that hits its time limit loses at most the cell in flight. Estimate first with `bench plan CAMPAIGN`.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
set -euo pipefail

campaign="${1:?usage: run-campaign.sbatch CAMPAIGN [CAMPAIGN_ID]}"
id_args=()
[[ -z "${2:-}" ]] || id_args=(--campaign-id "$2")
: "${BENCH_REPO_ROOT:?BENCH_REPO_ROOT must name the benchmark checkout (exported by submit-campaign.sh)}"

# shellcheck disable=SC1091
source "${BENCH_REPO_ROOT}/scripts/_env.sh"
# shellcheck disable=SC1091
source "${BENCH_REPO_ROOT}/slurm/_preflight.sh"

bench_preflight "${campaign}"
printf '== bench campaign %s ==\n' "${campaign}"
exec bench campaign "${campaign}" --results-root "${BENCH_RESULTS_ROOT}" ${id_args[@]+"${id_args[@]}"}
