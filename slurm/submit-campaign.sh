#!/usr/bin/env bash
# Submit one Slurm job per runnable cell of a campaign, shortest first.
#
#   slurm/submit-campaign.sh [--dry-run] [--max-concurrent N] [--campaign-id ID] [--retry-invalid]
#                            [--topology FIXTURE_OR_PATH] [--cells-from FILE] CAMPAIGN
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
# --cells-from FILE    submit only the cells whose id is listed in FILE: one per line, the first whitespace-separated
#                      field counts, blank lines and `#` lines are ignored (so a `--list-cells` line works). Applied on
#                      top of the pending list; an id that is not in it (valid already, or unknown) is warned about
#                      on stderr and ignored. --record-skips is unchanged: it still covers the whole campaign.
#
# In-flight cells: each job is named `bench-<campaign id>-<cell id>` (campaign id = CAMPAIGN without --campaign-id).
# A cell whose job name `squeue --me -h -t PENDING,CONFIGURING,RUNNING -o %j` lists is not submitted again, so
# re-running this script while jobs are queued or running submits only the rest (`--pending` sees only index.csv).
# Not verified on the cluster: that squeue prints the full name with `%j` (the longest shipped name is
# 6 + campaign id + 56 characters) and that `--me` is supported by the site's Slurm.
# Time limit: a warning (never a failure) names every cell whose estimate x 1.35 (ADR-024: +-35 %) exceeds
# BENCH_SLURM_TIME_LIMIT. BENCH_SLURM_SIGNAL_GRACE=S (optional, seconds) adds --signal=B:TERM@S: the batch shell,
# which is `bench` (run-cell.sbatch execs it), gets SIGTERM S seconds before the time limit and finalizes the cell
# in flight `invalid` (`terminated: SIGTERM`) instead of losing it.
set -euo pipefail

usage() { sed -n '2,34p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
fail() { printf 'submit-campaign: %s\n' "$1" >&2; exit 2; }

dry_run=0 max_concurrent="" topology="" campaign="" campaign_id="" retry_invalid=0 cells_from=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) dry_run=1; shift ;;
        --max-concurrent) max_concurrent="${2:-}"; shift 2 ;;
        --topology) topology="${2:-}"; shift 2 ;;
        --campaign-id) campaign_id="${2:-}"; shift 2 ;;
        --retry-invalid) retry_invalid=1; shift ;;
        --cells-from) cells_from="${2:-}"; shift 2 ;;
        -h | --help) usage ;;
        -*) fail "unknown option $1" ;;
        *) [[ -z "${campaign}" ]] || fail "one campaign only"; campaign="$1"; shift ;;
    esac
done
[[ -n "${campaign}" ]] || usage
[[ "${campaign}" =~ ^[A-Za-z0-9._-]+$ ]] || fail "campaign name must be a plain key"
[[ -z "${campaign_id}" || "${campaign_id}" =~ ^[A-Za-z0-9._-]+$ ]] || fail "campaign id must be a plain name"

[[ -z "${cells_from}" || -r "${cells_from}" ]] || fail "--cells-from: cannot read ${cells_from}"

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
if [[ -n "${BENCH_SLURM_SIGNAL_GRACE:-}" ]]; then
    [[ "${BENCH_SLURM_SIGNAL_GRACE}" =~ ^[1-9][0-9]*$ ]] || fail "BENCH_SLURM_SIGNAL_GRACE must be a positive integer (seconds)"
fi

# Slurm time syntax to seconds: MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS (sbatch(1) --time). Prints nothing
# for anything else (UNLIMITED, a typo): the estimate comparison is then skipped with a warning.
slurm_seconds() {
    local value="$1" days=0 rest a b c
    if [[ "${value}" =~ ^([0-9]+)-([0-9]+)(:([0-9]+))?(:([0-9]+))?$ ]]; then
        days="${BASH_REMATCH[1]}"
        printf '%s\n' $(( (10#${days} * 24 + 10#${BASH_REMATCH[2]}) * 3600 + 10#${BASH_REMATCH[4]:-0} * 60 + 10#${BASH_REMATCH[6]:-0} ))
        return 0
    fi
    rest="${value}"
    if [[ "${rest}" =~ ^([0-9]+)$ ]]; then
        printf '%s\n' $(( 10#${BASH_REMATCH[1]} * 60 ))
    elif [[ "${rest}" =~ ^([0-9]+):([0-9]+)$ ]]; then
        a="${BASH_REMATCH[1]}" b="${BASH_REMATCH[2]}"
        printf '%s\n' $(( 10#${a} * 60 + 10#${b} ))
    elif [[ "${rest}" =~ ^([0-9]+):([0-9]+):([0-9]+)$ ]]; then
        a="${BASH_REMATCH[1]}" b="${BASH_REMATCH[2]}" c="${BASH_REMATCH[3]}"
        printf '%s\n' $(( 10#${a} * 3600 + 10#${b} * 60 + 10#${c} ))
    fi
}
limit_seconds="$(slurm_seconds "${BENCH_SLURM_TIME_LIMIT}")"
[[ -n "${limit_seconds}" ]] || printf 'warning: BENCH_SLURM_TIME_LIMIT is not in a form this script parses; the estimates are not compared with it\n' >&2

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
# Jobs of this campaign already pending or running, by name (F15). A dry run without squeue only says so.
job_prefix="bench-${campaign_id:-${campaign}}-"
queued=""
if command -v squeue >/dev/null 2>&1; then
    queued="$(squeue --me -h -t PENDING,CONFIGURING,RUNNING -o '%j')" || fail "squeue failed: cannot tell which cells are already queued"
elif [[ "${dry_run}" -eq 1 ]]; then
    printf '# squeue not found: cells already queued or running are not checked in this dry run\n'
else
    fail "squeue not found (run this on the cluster login node)"
fi

# --cells-from: the wanted ids, one per line (first field; blank lines and # comments dropped).
wanted=""
if [[ -n "${cells_from}" ]]; then
    listed_ids="$(cut -f1 <<<"${listing}")"
    wanted="$(awk '$1 != "" && $1 !~ /^#/ { print $1 }' "${cells_from}")"
    while IFS= read -r id; do
        [[ -n "${id}" ]] || continue
        grep -Fxq -- "${id}" <<<"${listed_ids}" ||
            printf 'warning: --cells-from: %s is not in the pending list of %s (already valid, or unknown): ignored\n' "${id}" "${campaign}" >&2
    done <<<"${wanted}"
fi

job_args=("${campaign}")
[[ -z "${campaign_id}" ]] || job_args+=("${campaign_id}")
[[ "${retry_invalid}" -eq 0 ]] || job_args+=(--retry-invalid)

job_ids=()
index=0
in_flight=0
while IFS=$'\t' read -r cell_id seconds _rest; do
    [[ -n "${cell_id}" ]] || continue
    [[ "${cell_id}" =~ ^[A-Za-z0-9._-]+$ ]] || fail "unexpected cell id from --list-cells"
    if [[ -n "${cells_from}" ]] && ! grep -Fxq -- "${cell_id}" <<<"${wanted}"; then
        continue
    fi
    job_name="${job_prefix}${cell_id}"
    if [[ -n "${queued}" ]] && grep -Fxq -- "${job_name}" <<<"${queued}"; then
        in_flight=$((in_flight + 1))
        if [[ "${dry_run}" -eq 1 ]]; then
            printf '# would skip %s: job %s is pending or running (squeue)\n' "${cell_id}" "${job_name}"
        else
            printf 'skipped %s: job %s is already pending or running\n' "${cell_id}" "${job_name}"
        fi
        continue
    fi
    if [[ -n "${limit_seconds}" ]]; then
        if [[ "${seconds}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
            if awk -v e="${seconds}" -v l="${limit_seconds}" 'BEGIN { exit !(e * 1.35 > l) }'; then
                printf 'warning: %s: estimate %ss x 1.35 (ADR-024) exceeds BENCH_SLURM_TIME_LIMIT=%s (%ss); the job may hit its time limit\n' \
                    "${cell_id}" "${seconds}" "${BENCH_SLURM_TIME_LIMIT}" "${limit_seconds}" >&2
            fi
        else
            printf 'warning: %s: no estimate; not compared with BENCH_SLURM_TIME_LIMIT\n' "${cell_id}" >&2
        fi
    fi
    cmd=(sbatch --parsable
        "--job-name=${job_name}"
        "--partition=${BENCH_SLURM_PARTITION}"
        "--account=${BENCH_SLURM_ACCOUNT}")
    [[ -z "${BENCH_SLURM_QOS:-}" ]] || cmd+=("--qos=${BENCH_SLURM_QOS}")
    [[ -z "${BENCH_SLURM_NODELIST:-}" ]] || cmd+=("--nodelist=${BENCH_SLURM_NODELIST}")
    [[ -z "${BENCH_SLURM_SIGNAL_GRACE:-}" ]] || cmd+=("--signal=B:TERM@${BENCH_SLURM_SIGNAL_GRACE}")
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
[[ "${in_flight}" -eq 0 ]] || printf '%s cell(s) already pending or running: not submitted again\n' "${in_flight}"
