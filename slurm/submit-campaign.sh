#!/usr/bin/env bash
# Submit one Slurm job per runnable cell of a campaign, shortest first.
#
#   slurm/submit-campaign.sh [--dry-run] [--max-concurrent N] [--campaign-id ID] [--retry-invalid]
#                            [--topology FIXTURE_OR_PATH] CAMPAIGN
#
# BENCH_CONFIG must name your cluster env file (see configs/cluster/cresco8.example.env); the Slurm resources come
# only from it. The cells and their order come from `bench campaign CAMPAIGN --list-cells --pending` (shortest
# estimated time first; cells already valid are left out, so resubmitting continues a campaign). Cells the planner
# skips get no job: their `skipped` rows are written once, before submitting, by `--record-skips`. Why the order matters (prior observation 2026-09, not verified again): the user's QOS capped how many nodes
# ran at once, so the submission order decided what ran.
#
# --dry-run            print the exact sbatch command lines, one per cell, and submit nothing.
# --max-concurrent N   at most N cells at once: cell K depends (--dependency=afterany) on cell K-N, so the order is
#                      kept and a failed cell does not block the others. Default: BENCH_SLURM_MAX_CONCURRENT from the
#                      env file; unset means no limit.
# --campaign-id ID     the campaign id and results directory (results-format §2, e.g. a dated name); default CAMPAIGN.
#                      Forwarded to every `bench campaign` call and to each job.
# --retry-invalid      also submit cells whose latest run is invalid (each job runs it again under a new run id).
# --topology X         forwarded to `bench campaign --list-cells` (a topology fixture for a laptop dry run).
set -euo pipefail

usage() { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
fail() { printf 'submit-campaign: %s\n' "$1" >&2; exit 2; }

dry_run=0 max_concurrent="" topology="" campaign="" campaign_id="" retry_invalid=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) dry_run=1; shift ;;
        --max-concurrent) max_concurrent="${2:-}"; shift 2 ;;
        --topology) topology="${2:-}"; shift 2 ;;
        --campaign-id) campaign_id="${2:-}"; shift 2 ;;
        --retry-invalid) retry_invalid=1; shift ;;
        -h | --help) usage ;;
        -*) fail "unknown option $1" ;;
        *) [[ -z "${campaign}" ]] || fail "one campaign only"; campaign="$1"; shift ;;
    esac
done
[[ -n "${campaign}" ]] || usage
[[ "${campaign}" =~ ^[A-Za-z0-9._-]+$ ]] || fail "campaign name must be a plain key"
[[ -z "${campaign_id}" || "${campaign_id}" =~ ^[A-Za-z0-9._-]+$ ]] || fail "campaign id must be a plain name"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/_env.sh"
bench_require BENCH_SLURM_PARTITION BENCH_SLURM_ACCOUNT BENCH_SLURM_TIME_LIMIT BENCH_SLURM_CPUS_PER_TASK \
    BENCH_SLURM_LOG_DIR || exit 2
[[ "${BENCH_SLURM_CPUS_PER_TASK}" =~ ^[0-9]+$ ]] || fail "BENCH_SLURM_CPUS_PER_TASK must be an integer"
max_concurrent="${max_concurrent:-${BENCH_SLURM_MAX_CONCURRENT:-}}"
if [[ -n "${max_concurrent}" ]]; then
    [[ "${max_concurrent}" =~ ^[1-9][0-9]*$ ]] || fail "--max-concurrent must be a positive integer"
    bench_require max_concurrent || exit 2
fi
for value in "${BENCH_CONFIG}" "${REPO_ROOT}"; do
    [[ "${value}" != *,* ]] || fail "paths passed through --export must not contain commas"
done

common_args=(campaign "${campaign}" --results-root "${BENCH_RESULTS_ROOT}")
[[ -z "${campaign_id}" ]] || common_args+=(--campaign-id "${campaign_id}")
[[ -z "${topology}" ]] || common_args+=(--topology "${topology}")
list_extra=()
[[ "${retry_invalid}" -eq 0 ]] || list_extra=(--retry-invalid)
listing="$(bench "${common_args[@]}" --list-cells --pending ${list_extra[@]+"${list_extra[@]}"})" || fail "bench campaign --list-cells failed"

if [[ "${dry_run}" -eq 0 ]]; then
    command -v sbatch >/dev/null 2>&1 || fail "sbatch not found (run this on the cluster login node)"
    bench "${common_args[@]}" --record-skips || fail "bench campaign --record-skips failed"
else
    printf '# would first record the skipped cells: bench %s--record-skips\n' "$(printf '%q ' "${common_args[@]}")"
fi
job_args=("${campaign}")
[[ -z "${campaign_id}" ]] || job_args+=("${campaign_id}")
[[ "${retry_invalid}" -eq 0 ]] || job_args+=(--retry-invalid)

job_ids=()
index=0
while IFS=$'\t' read -r cell_id seconds _rest; do
    [[ -n "${cell_id}" ]] || continue
    [[ "${cell_id}" =~ ^[A-Za-z0-9._-]+$ ]] || fail "unexpected cell id from --list-cells"
    cmd=(sbatch --parsable
        "--job-name=bench-${campaign}-${index}"
        "--partition=${BENCH_SLURM_PARTITION}"
        "--account=${BENCH_SLURM_ACCOUNT}")
    [[ -z "${BENCH_SLURM_QOS:-}" ]] || cmd+=("--qos=${BENCH_SLURM_QOS}")
    [[ -z "${BENCH_SLURM_NODELIST:-}" ]] || cmd+=("--nodelist=${BENCH_SLURM_NODELIST}")
    cmd+=("--time=${BENCH_SLURM_TIME_LIMIT}" --nodes=1 --ntasks=1 "--cpus-per-task=${BENCH_SLURM_CPUS_PER_TASK}" --exclusive
        "--output=${BENCH_SLURM_LOG_DIR}/%x-%j.out"
        "--export=ALL,BENCH_CONFIG=${BENCH_CONFIG},BENCH_REPO_ROOT=${REPO_ROOT}")
    if [[ -n "${max_concurrent}" && "${index}" -ge "${max_concurrent}" ]]; then
        dep="${job_ids[$((index - max_concurrent))]}"
        cmd+=("--dependency=afterany:${dep}")
    fi
    cmd+=("${REPO_ROOT}/slurm/run-cell.sbatch" "${job_args[0]}" "${cell_id}" "${job_args[@]:1}")
    if [[ "${dry_run}" -eq 1 ]]; then
        quoted="$(printf '%q ' "${cmd[@]}")"
        printf '%s# est %ss\n' "${quoted//\\,/,}" "${seconds:-?}"
        job_ids+=("<job-id-of-cell-${index}>")
    else
        out="$("${cmd[@]}")" || fail "sbatch failed for ${cell_id}"
        job_ids+=("${out%%;*}")
        printf 'submitted %s -> job %s\n' "${cell_id}" "${out%%;*}"
    fi
    index=$((index + 1))
done <<<"${listing}"
printf '%s cell(s) %s\n' "${index}" "$([[ "${dry_run}" -eq 1 ]] && echo 'listed (dry run, nothing submitted)' || echo submitted)"
