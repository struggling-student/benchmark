"""Slurm scripts and the cluster env loader (WP-6.2).

Nothing here runs sbatch, srun or ssh: `sbatch` and `bench` are stubs on PATH, and the env file is
the example with test values filled in.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "configs" / "cluster" / "cresco8.example.env"
SCRIPTS = [
    REPO / "scripts" / "_env.sh",
    REPO / "slurm" / "_preflight.sh",
    REPO / "slurm" / "run-cell.sbatch",
    REPO / "slurm" / "run-campaign.sbatch",
    REPO / "slurm" / "submit-campaign.sh",
]

# Test values only; they name nothing real.
VALUES = {
    "<absolute path of the cache root>": "/t/cache",
    "<absolute path of the results root>": "/t/results",
    "<absolute path of the Slurm log directory>": "/t/logs",
    "<partition name>": "part-test",
    "<account name>": "acct-test",
    "<time limit in Slurm syntax>": "0-01:00:00",
    "<CPUs per node to request>": "7",
}

# Shortest first, as `bench campaign --list-cells` prints them. The placement is the last `_` part.
CELLS = [("cell-a_hbm-1s", 10.5), ("cell-b_hbm-1s", 20), ("cell-c_ddr-2s", 300)]

STUB_BENCH = r"""#!/usr/bin/env python3
import json, os, sys
a = sys.argv[1:]
if a[:1] == ["campaign"] and "--list-cells" in a:
    with open(os.environ["STUB_LOG"], "a") as f:
        f.write("bench " + " ".join(a) + "\n")
    for cell, sec in json.loads(os.environ["STUB_CELLS"]):
        print(f"{cell}\t{sec}")
elif a[:1] == ["campaign"] and "--record-skips" in a:
    with open(os.environ["STUB_LOG"], "a") as f:
        f.write("bench " + " ".join(a) + "\n")
elif a[:1] == ["campaign"]:
    print("RUN", a)
elif a[:1] == ["plan"]:
    listed = json.loads(os.environ["STUB_CELLS"])
    cells = [{"cell_id": c, "status": "run", "placement": c.split("_")[-1]} for c, _ in listed]
    print(json.dumps({"protocol": {"prewarm_seconds": 30}, "cells": cells}))
elif a[:2] == ["check", "--topology"]:
    print(os.environ["STUB_TOPOLOGY"])
else:
    sys.exit(f"stub bench: unexpected {a}")
"""

STUB_SBATCH = """#!/usr/bin/env bash
echo "sbatch $*" >> "$STUB_LOG"
echo "9${RANDOM}"
"""

# squeue: prints the job names in STUB_QUEUE (one per line; empty = nothing queued), logs its args.
STUB_SQUEUE = """#!/usr/bin/env bash
echo "squeue $*" >> "$STUB_LOG"
[[ -z "${STUB_QUEUE:-}" ]] || printf '%s\\n' ${STUB_QUEUE}
"""


def topology(allowed: str = "0-7") -> str:
    """Two sockets with 4 cores each (a test fixture, not a statement about any node)."""
    return json.dumps(
        {
            "hbm_mode": "flat",
            "allowed_cpus": allowed,
            "sockets": [
                {"socket": 0, "physical_cores": 4, "first_sibling_cpus": "0-3"},
                {"socket": 1, "physical_cores": 4, "first_sibling_cpus": "4-7"},
            ],
        }
    )


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    text = EXAMPLE.read_text()
    for placeholder, value in VALUES.items():
        assert placeholder in text, placeholder
        text = text.replace(placeholder, value)
    config = tmp_path / "test.env"
    config.write_text(text)
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text("# fake venv\n")
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name, body in (("bench", STUB_BENCH), ("sbatch", STUB_SBATCH), ("squeue", STUB_SQUEUE)):
        (stubs / name).write_text(body)
        (stubs / name).chmod(0o755)
    return {
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "BENCH_CONFIG": str(config),
        "BENCH_VENV": str(tmp_path / "venv"),
        "STUB_LOG": str(tmp_path / "stub.log"),
        "STUB_CELLS": json.dumps(CELLS),
        "STUB_TOPOLOGY": topology(),
    }


def run(cmd: list[str | Path], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(c) for c in cmd], env=env, capture_output=True, text=True, check=False
    )


def source_env(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    script = f'source "{REPO}/scripts/_env.sh" && echo "$BENCH_CACHE $BENCH_RESULTS_ROOT"'
    return run(["bash", "-c", script], env)


def append(env: dict[str, str], text: str) -> None:
    with open(env["BENCH_CONFIG"], "a") as handle:
        handle.write(text)


# --- syntax ---


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_bash_syntax(script: Path) -> None:
    assert subprocess.run(["bash", "-n", str(script)], check=False).returncode == 0


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_shellcheck(script: Path) -> None:
    if shutil.which("shellcheck") is None:
        pytest.skip("shellcheck not installed")
    assert subprocess.run(["shellcheck", "-x", str(script)], check=False).returncode == 0


def test_example_env_holds_only_placeholders_and_no_secrets() -> None:
    text = EXAMPLE.read_text()
    assert "HF_TOKEN" not in re.sub(r"(?m)^\s*#.*$", "", text)
    values = re.findall(r'(?m)^export (BENCH_[A-Z_]+)="([^"]*)"', text)
    names = {n for n, _ in values}
    assert {"BENCH_SLURM_PARTITION", "BENCH_SLURM_ACCOUNT", "BENCH_SLURM_CPUS_PER_TASK"} <= names
    for name, value in values:
        assert name == "BENCH_LOG_LEVEL" or re.fullmatch(r"<[^<>]+>", value), name


# --- _env.sh ---


def test_env_loads(env: dict[str, str]) -> None:
    done = source_env(env)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "/t/cache /t/results"


def test_env_refuses_unset_config(env: dict[str, str]) -> None:
    del env["BENCH_CONFIG"]
    done = source_env(env)
    assert done.returncode != 0
    assert "BENCH_CONFIG is not set" in done.stderr


def test_env_refuses_missing_file(env: dict[str, str]) -> None:
    env["BENCH_CONFIG"] += ".missing"
    done = source_env(env)
    assert done.returncode != 0
    assert "readable file" in done.stderr


def test_env_refuses_leftover_placeholders(env: dict[str, str]) -> None:
    Path(env["BENCH_CONFIG"]).write_text(EXAMPLE.read_text())
    done = source_env(env)
    assert done.returncode != 0
    assert "placeholder" in done.stderr
    assert "<absolute path" not in done.stderr  # line numbers only, never contents


def test_env_refuses_hf_token_in_file_without_echoing_it(env: dict[str, str]) -> None:
    append(env, 'export HF_TOKEN="hf_secret_value"\n')
    done = source_env(env)
    assert done.returncode != 0
    assert "token" in done.stderr
    assert "hf_secret_value" not in done.stderr + done.stdout


def test_env_does_not_run_a_refused_file(env: dict[str, str], tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    append(env, f'touch {marker}\nexport X="<todo>"\n')
    assert source_env(env).returncode != 0
    assert not marker.exists()


def test_env_refuses_missing_venv(env: dict[str, str]) -> None:
    env["BENCH_VENV"] += "-missing"
    done = source_env(env)
    assert done.returncode != 0
    assert "virtual environment" in done.stderr


def test_env_refuses_modules_without_module_command(env: dict[str, str]) -> None:
    append(env, 'export BENCH_MODULES="foo/1.0"\n')
    done = source_env(env)
    assert done.returncode != 0
    assert "'module' command" in done.stderr


def test_env_loads_modules_by_name_only(env: dict[str, str]) -> None:
    append(env, 'export BENCH_MODULES="foo/1.0 bar"\n')
    script = f'module() {{ echo "module $*"; }}; source "{REPO}/scripts/_env.sh"'
    done = run(["bash", "-c", script], env)
    assert done.returncode == 0, done.stderr
    assert "module load foo/1.0 bar" in done.stdout
    append(env, 'export BENCH_MODULES="foo; rm -rf x"\n')
    assert run(["bash", "-c", script], env).returncode != 0


# --- submit-campaign.sh ---


def submit(env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return run([REPO / "slurm" / "submit-campaign.sh", *args], env)


def sbatch_lines(done: subprocess.CompletedProcess[str]) -> list[str]:
    return [ln for ln in done.stdout.splitlines() if ln.startswith("sbatch")]


def test_submit_dry_run_prints_one_sbatch_per_cell_shortest_first(env: dict[str, str]) -> None:
    done = submit(env, "--dry-run", "--topology", "quadrant", "pilot")
    assert done.returncode == 0, done.stderr
    lines = sbatch_lines(done)
    assert len(lines) == len(CELLS)
    for line, (cell, seconds) in zip(lines, CELLS, strict=True):
        assert line.split("#")[0].split()[-2:] == ["pilot", cell]
        assert "--partition=part-test" in line
        assert "--account=acct-test" in line
        assert "--cpus-per-task=7" in line
        assert "--time=0-01:00:00" in line
        assert "--exclusive" in line
        assert "--nodes=1" in line
        assert "--qos" not in line
        assert "--dependency" not in line
        assert "slurm/run-cell.sbatch" in line
        assert f"BENCH_CONFIG={env['BENCH_CONFIG']}" in line
        assert f"# est {seconds}s" in line
    assert "dry run, nothing submitted" in done.stdout
    log = Path(env["STUB_LOG"]).read_text()
    assert "sbatch" not in log  # the stub sbatch was never called
    assert "--results-root /t/results" in log
    assert "--topology quadrant" in log
    assert "--list-cells --pending" in log  # resubmitting continues a campaign
    assert "--record-skips" not in log  # a dry run records nothing
    assert "would first record the skipped cells" in done.stdout


def test_submit_records_skips_once_before_the_jobs(env: dict[str, str]) -> None:
    done = submit(env, "pilot")
    assert done.returncode == 0, done.stderr
    calls = Path(env["STUB_LOG"]).read_text().splitlines()
    skips = [i for i, c in enumerate(calls) if "--record-skips" in c]
    first_sbatch = next(i for i, c in enumerate(calls) if c.startswith("sbatch"))
    assert len(skips) == 1 and skips[0] < first_sbatch


def test_submit_forwards_the_campaign_id(env: dict[str, str]) -> None:
    done = submit(env, "--dry-run", "--campaign-id", "dated-pilot", "pilot")
    assert done.returncode == 0, done.stderr
    assert "--campaign-id dated-pilot" in Path(env["STUB_LOG"]).read_text()
    for line in sbatch_lines(done):
        assert line.split("#")[0].split()[-3::2] == ["pilot", "dated-pilot"]
    assert submit(env, "--dry-run", "--campaign-id", "a;b", "pilot").returncode == 2
    run_cell = run(
        ["bash", REPO / "slurm" / "run-cell.sbatch", "pilot", "cell-a_hbm-1s", "x"],
        {**env, "BENCH_REPO_ROOT": str(REPO)},
    )
    assert "'--campaign-id', 'x'" in run_cell.stdout, run_cell.stderr


def test_submit_optional_values_and_max_concurrent(env: dict[str, str]) -> None:
    append(env, 'export BENCH_SLURM_QOS="qos-test"\nexport BENCH_SLURM_NODELIST="nodes-test"\n')
    done = submit(env, "--dry-run", "--max-concurrent", "2", "pilot")
    assert done.returncode == 0, done.stderr
    lines = sbatch_lines(done)
    assert all("--qos=qos-test" in ln and "--nodelist=nodes-test" in ln for ln in lines)
    assert "--dependency" not in lines[0] and "--dependency" not in lines[1]
    assert "--dependency=afterany:\\<job-id-of-cell-0\\>" in lines[2]


def test_submit_max_concurrent_from_env_file(env: dict[str, str]) -> None:
    append(env, 'export BENCH_SLURM_MAX_CONCURRENT="1"\n')
    lines = sbatch_lines(submit(env, "--dry-run", "pilot"))
    assert "--dependency" not in lines[0]
    assert "afterany" in lines[1] and "afterany" in lines[2]


def test_submit_really_submits_through_the_stub_in_order(env: dict[str, str]) -> None:
    done = submit(env, "--max-concurrent", "1", "pilot")
    assert done.returncode == 0, done.stderr
    calls = [ln for ln in Path(env["STUB_LOG"]).read_text().splitlines() if ln.startswith("sbatch")]
    assert [c.split()[-1] for c in calls] == [cell for cell, _ in CELLS]
    first_job = re.search(r"-> job (\S+)", done.stdout)
    assert first_job is not None
    assert f"--dependency=afterany:{first_job.group(1)}" in calls[1]


def test_submit_cells_from_submits_only_the_listed_cells(
    env: dict[str, str], tmp_path: Path
) -> None:
    wanted = tmp_path / "wanted.txt"
    # a --list-cells line a comment, a blank line, an id not in the pending list
    wanted.write_text("# part 1\n\ncell-c_ddr-2s\t300\ncell-a_hbm-1s\nnot-a-cell_x\n")
    args = ("--dry-run", "--max-concurrent", "1", "--cells-from", str(wanted), "pilot")
    done = submit(env, *args)
    assert done.returncode == 0, done.stderr
    lines = sbatch_lines(done)
    assert [ln.split("#")[0].split()[-1] for ln in lines] == ["cell-a_hbm-1s", "cell-c_ddr-2s"]
    assert "--dependency" not in lines[0] and "afterany" in lines[1]
    assert "not-a-cell_x" in done.stderr and "cell-b_hbm-1s" not in done.stderr
    assert "2 cell(s) listed" in done.stdout
    missing = str(tmp_path / "missing")
    assert submit(env, "--dry-run", "--cells-from", missing, "pilot").returncode == 2
    # --record-skips still covers the whole campaign
    real = submit(env, "--cells-from", str(wanted), "pilot")
    assert real.returncode == 0, real.stderr
    assert "--record-skips" in Path(env["STUB_LOG"]).read_text()


def test_submit_refuses_without_slurm_values(env: dict[str, str]) -> None:
    config = Path(env["BENCH_CONFIG"])
    config.write_text(config.read_text().replace('export BENCH_SLURM_PARTITION="part-test"\n', ""))
    done = submit(env, "--dry-run", "pilot")
    assert done.returncode == 2
    assert "BENCH_SLURM_PARTITION" in done.stderr


def test_submit_refuses_bad_arguments(env: dict[str, str]) -> None:
    assert submit(env, "--dry-run", "--max-concurrent", "0", "pilot").returncode == 2
    assert submit(env, "--dry-run").returncode == 2
    assert submit(env, "--dry-run", "a;b").returncode == 2


def test_split_cells_balances_and_keeps_70b_groups_together(tmp_path: Path) -> None:
    rows = [
        "llamacpp_llama-3.1-70b_q8_ddr-1s_decode-128x128\t900",
        "llamacpp_llama-3.1-70b_q8_hbm-2s_decode-128x128\t900",
        "tinyllama_llama-3.1-8b_q8_ddr-1s_decode-128x128\t500",
        "tinyllama_llama-3.1-8b_q8_ddr-2s_decode-128x128\t400",
        "vllm_llama-3.1-8b_q8_ddr-2s_decode-128x128\t?",
    ]
    listing = tmp_path / "listing.txt"
    listing.write_text("\n".join(rows) + "\n")
    done = run(
        [REPO / "slurm" / "split-cells.py", "--parts", "2", "--out", tmp_path / "p", listing], {}
    )
    assert done.returncode == 0, done.stderr
    parts = [(tmp_path / f"p-{n}.txt").read_text().splitlines() for n in (1, 2)]
    cells = [[ln.split("\t")[0] for ln in part] for part in parts]
    assert sorted(cells[0] + cells[1]) == sorted(r.split("\t")[0] for r in rows)
    seventy = [c for part in cells for c in part if "70b" in c]
    assert any(set(seventy) <= set(part) for part in cells)  # the two 70B cells share a part
    assert "2 cells" in done.stdout


# --- run-cell.sbatch / cpuset guard ---
# Placement configs (hbm-1s: 1 socket, ddr-2s: 2 sockets) are the repository's own;
# the stub answers the rest.


def run_cell(env: dict[str, str], cell: str = "cell-a_hbm-1s") -> subprocess.CompletedProcess[str]:
    return run(
        ["bash", REPO / "slurm" / "run-cell.sbatch", "pilot", cell],
        {**env, "BENCH_REPO_ROOT": str(REPO)},
    )


def test_cpuset_guard_refuses_a_smaller_cpuset(env: dict[str, str]) -> None:
    env["BENCH_TEST_ALLOWED_CPUS"] = "0-1"
    done = run_cell(env)
    assert done.returncode != 0
    assert "REFUSED" in done.stderr
    assert "OVERRIDDEN" in done.stdout
    assert "RUN" not in done.stdout  # never reached `bench campaign`


def test_cpuset_guard_refuses_unknown_cpuset(env: dict[str, str]) -> None:
    env["STUB_TOPOLOGY"] = topology(allowed="")
    done = run_cell(env)
    assert done.returncode != 0
    assert "unknown" in done.stderr


def test_cpuset_guard_two_socket_placement_needs_both_sockets(env: dict[str, str]) -> None:
    env["BENCH_TEST_ALLOWED_CPUS"] = "0-3"
    done = run_cell(env, "cell-c_ddr-2s")
    assert done.returncode != 0
    assert "REFUSED" in done.stderr
    env["BENCH_TEST_ALLOWED_CPUS"] = "0-7"
    assert run_cell(env, "cell-c_ddr-2s").returncode == 0


def test_cpuset_guard_passes_and_job_reaches_bench(env: dict[str, str]) -> None:
    done = run_cell(env)
    assert done.returncode == 0, done.stderr
    for text in ("hbm_mode", "prewarm_seconds", "perf_event_paranoid", "powercap"):
        assert text in done.stdout
    assert (
        "RUN ['campaign', 'pilot', '--only', 'cell-a_hbm-1s', '--results-root', '/t/results']"
        in done.stdout
    )


STUB_PERF = "#!/bin/sh\n[ \"$STUB_PERF\" = plain ] && exit 0\nexit 1\n"
# a site that allows sudo only for `perf stat` (CRESCO8's sudoers): `sudo -n true` is refused
STUB_SUDO = (
    "#!/bin/sh\nshift\n"
    '[ "$STUB_PERF" = sudo ] && [ "$1" = perf ] && [ "$2" = stat ] && exit 0\n'
    'echo "sudo: a password is required" >&2\nexit 1\n'
)


def with_perf_stubs(env: dict[str, str], mode: str) -> dict[str, str]:
    stubs = Path(env["PATH"].split(":")[0])
    for name, body in (("perf", STUB_PERF), ("sudo", STUB_SUDO)):
        (stubs / name).write_text(body)
        (stubs / name).chmod(0o755)
    return {**env, "STUB_PERF": mode}


@pytest.mark.parametrize("mode", ["plain", "sudo", "none"])
def test_preflight_reports_how_system_wide_counters_open(env: dict[str, str], mode: str) -> None:
    """Not `sudo -n true`: with sudo allowed only for `perf stat`, `true` is refused although the
    counters work through sudo, and the old line said `sudo_n=no` (CRESCO8, 2026-12-01)."""
    done = run_cell(with_perf_stubs(env, mode))
    assert done.returncode == 0, done.stderr
    assert f"system_wide_counters={mode}" in done.stdout
    assert "sudo_n=" not in done.stdout


def test_preflight_says_so_when_perf_is_missing(env: dict[str, str]) -> None:
    if shutil.which("perf", path=env["PATH"]) is not None:
        pytest.skip("a real perf sits on PATH next to the tools the script needs")
    path = ":".join(p for p in env["PATH"].split(":") if shutil.which("perf", path=p) is None)
    done = run_cell({**env, "PATH": path})
    assert done.returncode == 0, done.stderr
    assert "perf=missing system_wide_counters=no-perf" in done.stdout


def test_run_campaign_checks_every_cell_then_runs_all(env: dict[str, str]) -> None:
    env["BENCH_REPO_ROOT"] = str(REPO)
    done = run(["bash", REPO / "slurm" / "run-campaign.sbatch", "pilot"], env)
    assert done.returncode == 0, done.stderr
    assert "RUN ['campaign', 'pilot', '--results-root', '/t/results']" in done.stdout
    env["BENCH_TEST_ALLOWED_CPUS"] = "0-3"  # the campaign includes a 2-socket cell
    assert run(["bash", REPO / "slurm" / "run-campaign.sbatch", "pilot"], env).returncode != 0


def test_run_cell_refuses_without_env(env: dict[str, str]) -> None:
    del env["BENCH_CONFIG"]
    done = run_cell(env)
    assert done.returncode != 0
    assert "BENCH_CONFIG is not set" in done.stderr


def test_submit_retry_invalid_lists_and_reruns_invalid_cells(env: dict[str, str]) -> None:
    done = submit(env, "--dry-run", "--retry-invalid", "--campaign-id", "dated", "pilot")
    assert done.returncode == 0, done.stderr
    assert "--list-cells --pending --retry-invalid" in Path(env["STUB_LOG"]).read_text()
    for line in sbatch_lines(done):
        assert line.split("#")[0].split()[-2:] == ["dated", "--retry-invalid"]
    run_cell = run(
        ["bash", REPO / "slurm" / "run-cell.sbatch", "pilot", "cell-a_hbm-1s", "--retry-invalid"],
        {**env, "BENCH_REPO_ROOT": str(REPO)},
    )
    assert "'--retry-invalid'" in run_cell.stdout and "--campaign-id" not in run_cell.stdout


# --- R-2: job names, in-flight cells (F15), time limit and signal grace (F3) ---


def test_each_job_is_named_after_its_cell(env: dict[str, str]) -> None:
    for args, campaign_id in (
        (("pilot",), "pilot"),
        (("--campaign-id", "dated", "pilot"), "dated"),
    ):
        lines = sbatch_lines(submit(env, "--dry-run", *args))
        names = [re.search(r"--job-name=(\S+)", ln).group(1) for ln in lines]  # type: ignore[union-attr]
        assert names == [f"bench-{campaign_id}-{cell}" for cell, _ in CELLS]


def test_cells_already_queued_or_running_are_not_submitted_again(env: dict[str, str]) -> None:
    queued = f"bench-pilot-{CELLS[1][0]} bench-other-{CELLS[0][0]} unrelated-job"
    done = submit({**env, "STUB_QUEUE": queued}, "--max-concurrent", "1", "pilot")
    assert done.returncode == 0, done.stderr
    calls = Path(env["STUB_LOG"]).read_text().splitlines()
    assert any(c.startswith("squeue --me -h -t PENDING,CONFIGURING,RUNNING -o %j") for c in calls)
    submitted = [c.split()[-1] for c in calls if c.startswith("sbatch")]
    assert submitted == [CELLS[0][0], CELLS[2][0]]  # another campaign's job does not count
    assert f"skipped {CELLS[1][0]}: job bench-pilot-{CELLS[1][0]}" in done.stdout
    first_job = re.search(r"-> job (\S+)", done.stdout)
    assert first_job is not None  # the chain links submitted jobs only
    assert f"--dependency=afterany:{first_job.group(1)}" in [c for c in calls if "sbatch" in c][1]
    assert "1 cell(s) already pending or running" in done.stdout


def test_dry_run_says_which_cells_it_would_skip(env: dict[str, str]) -> None:
    queued = f"bench-pilot-{CELLS[0][0]}"
    done = submit({**env, "STUB_QUEUE": queued}, "--dry-run", "pilot")
    assert done.returncode == 0, done.stderr
    assert f"# would skip {CELLS[0][0]}: job {queued} is pending or running" in done.stdout
    assert len(sbatch_lines(done)) == len(CELLS) - 1


def test_dry_run_without_squeue_says_it_did_not_check(env: dict[str, str], tmp_path: Path) -> None:
    (tmp_path / "stubs" / "squeue").unlink()
    path = ":".join(p for p in env["PATH"].split(":") if shutil.which("squeue", path=p) is None)
    done = submit({**env, "PATH": path}, "--dry-run", "pilot")
    assert done.returncode == 0, done.stderr
    assert "squeue not found" in done.stdout and len(sbatch_lines(done)) == len(CELLS)
    assert submit({**env, "PATH": path}, "pilot").returncode == 2  # a real submission needs it


@pytest.mark.parametrize(
    ("limit", "warned"),
    [
        ("0-01:00:00", []),  # 3600 s: 300 x 1.35 = 405 fits
        ("6", ["cell-c_ddr-2s"]),  # MM: 360 s
        ("06:00", ["cell-c_ddr-2s"]),  # MM:SS: 360 s
        ("00:06:45", []),  # HH:MM:SS: 405 s, not exceeded
        ("00:06:44", ["cell-c_ddr-2s"]),  # 404 s
        ("0-00:00:20", ["cell-b_hbm-1s", "cell-c_ddr-2s"]),  # 14.2 fits; 27 and 405 > 20
        ("1-00", []),  # D-HH
        ("0-00:05", ["cell-c_ddr-2s"]),  # D-HH:MM: 300 s
    ],
)
def test_cells_whose_estimate_exceeds_the_time_limit_are_warned(
    env: dict[str, str], limit: str, warned: list[str]
) -> None:
    config = Path(env["BENCH_CONFIG"])
    config.write_text(config.read_text().replace('"0-01:00:00"', f'"{limit}"'))
    done = submit(env, "--dry-run", "pilot")
    assert done.returncode == 0, done.stderr  # a warning, never a failure
    found = re.findall(r"warning: (\S+): estimate", done.stderr)
    assert found == warned
    assert len(sbatch_lines(done)) == len(CELLS)


def test_an_unknown_estimate_or_limit_is_named_not_compared(env: dict[str, str]) -> None:
    done = submit({**env, "STUB_CELLS": json.dumps([("cell-a_hbm-1s", "?")])}, "--dry-run", "pilot")
    assert "cell-a_hbm-1s: no estimate" in done.stderr and done.returncode == 0
    config = Path(env["BENCH_CONFIG"])
    config.write_text(config.read_text().replace('"0-01:00:00"', '"UNLIMITED"'))
    done = submit(env, "--dry-run", "pilot")
    assert "not in a form this script parses" in done.stderr and done.returncode == 0


def test_signal_grace_adds_a_batch_signal_only_when_set(env: dict[str, str]) -> None:
    assert not any("--signal" in ln for ln in sbatch_lines(submit(env, "--dry-run", "pilot")))
    append(env, 'export BENCH_SLURM_SIGNAL_GRACE="120"\n')
    lines = sbatch_lines(submit(env, "--dry-run", "pilot"))
    assert lines and all("--signal=B:TERM@120" in ln for ln in lines)
    append(env, 'export BENCH_SLURM_SIGNAL_GRACE="2m"\n')
    done = submit(env, "--dry-run", "pilot")
    assert done.returncode == 2 and "BENCH_SLURM_SIGNAL_GRACE" in done.stderr
