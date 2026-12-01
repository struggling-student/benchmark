#!/usr/bin/env bash
# Job-start diagnostics and the cpuset guard, sourced by run-cell.sbatch and run-campaign.sbatch after _env.sh.
#
#     bench_preflight CAMPAIGN [CELL_ID]
#
# Everything here is read-only. It logs: job and node, the allowed CPUs, the memory mode and sockets from topology
# discovery (Flat vs Cache: a placement that needs Flat on a Cache node must fail inside `bench`, not here), the
# campaign's prewarm, perf access (perf_event_paranoid, perf binary, whether system-wide counters open plain or
# through `sudo -n`) and RAPL powercap readability. Then it runs the cpuset guard and returns 2 when the allowed CPUs are fewer than the placement needs.

# How system-wide hardware counters can be opened, tried the way the monitor's probe does (plain, then
# `sudo -n`): "plain", "sudo", "none", or "no-perf". `sudo -n true` is not the test: a site may allow sudo only
# for `perf stat` (CRESCO8 does), and then `true` is refused although the counters work through sudo.
bench_perf_system_wide() {
    command -v perf >/dev/null 2>&1 || { printf 'no-perf'; return 0; }
    if perf stat -a -x, -e cycles -- true >/dev/null 2>&1; then
        printf 'plain'
    elif sudo -n perf stat -a -x, -e cycles -- true >/dev/null 2>&1; then
        printf 'sudo'
    else
        printf 'none'
    fi
}

bench_preflight() {
    local campaign="$1" cell="${2:-}" f readable=0 total=0
    printf '== job start ==\n'
    printf 'job=%s array_task=%s node=%s date_utc=%s\n' "${SLURM_JOB_ID:-not-in-slurm}" "${SLURM_ARRAY_TASK_ID:-none}" \
        "$(hostname)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf 'campaign=%s cell=%s\n' "${campaign}" "${cell:-<all cells>}"
    printf 'nproc=%s cpus_allowed_list=%s\n' "$(nproc 2>/dev/null || echo unknown)" \
        "$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status 2>/dev/null || echo unknown)"
    printf 'topology (bench check --topology): '
    bench check --topology 2>/dev/null | python3 -c '
import json, sys
t = json.load(sys.stdin)
keys = ("source", "cpu_model", "hbm_mode", "snc_per_socket", "smt", "allowed_cpus", "allowed_mems")
print({k: t.get(k) for k in keys}, "sockets:", [(s["socket"], s["physical_cores"]) for s in t.get("sockets", [])])
' || printf 'unavailable\n'
    printf 'prewarm_seconds (campaign protocol): '
    bench plan "${campaign}" --json 2>/dev/null | python3 -c '
import json, sys
print(json.load(sys.stdin).get("protocol", {}).get("prewarm_seconds"))
' || printf 'unavailable\n'
    printf 'perf_event_paranoid=%s perf=%s system_wide_counters=%s\n' \
        "$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo unreadable)" \
        "$(command -v perf || echo missing)" "$(bench_perf_system_wide)"
    for f in /sys/class/powercap/*/energy_uj; do
        [[ -e "${f}" ]] || continue
        total=$((total + 1))
        [[ -r "${f}" ]] && readable=$((readable + 1))
    done
    printf 'powercap energy_uj readable: %s of %s\n' "${readable}" "${total}"
    printf 'note: the 1-CPU-cgroup and QOS-node-cap lessons are prior observations (2026-09), not verified now.\n'

    local args=(--repo-root "${BENCH_REPO_ROOT}" --campaign "${campaign}")
    [[ -z "${cell}" ]] || args+=(--cell "${cell}")
    python3 "${BENCH_REPO_ROOT}/slurm/cpuset_guard.py" "${args[@]}" || return 2
}
