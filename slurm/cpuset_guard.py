#!/usr/bin/env python3
"""Refuse a cell whose placement needs more CPUs than this job may use (job-start guard of run-cell.sbatch).

Prior observation (2026-09, not verified again): on CRESCO8 `--exclusive` alone gave the task a cgroup of ONE CPU. This
guard compares the CPUs the job may use (`Cpus_allowed_list`, as reported by `bench check --topology`) with the CPUs the
cell's placement needs: the physical cores of `sockets` sockets, where `sockets` is the `sockets:` key of
configs/placements/<placement>.yaml and the placement of the cell comes from `bench plan <campaign> --json`. No core
count or NUMA node id is written here (rule 3).

Exit codes: 0 enough CPUs; 2 too few, or something needed to decide is unknown (never guessed).
Standard library only; every fact comes from the `bench` command on PATH (stubbed in tests).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def parse_cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        low, _, high = part.partition("-")
        cpus.update(range(int(low), int(high or low) + 1))
    return cpus


def _bench_json(*args: str) -> dict:
    # `bench` logs warnings on stderr; stdout carries exactly one JSON document.
    done = subprocess.run(["bench", *args], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SystemExit(
            f"cpuset guard: `bench {' '.join(args)}` failed (exit {done.returncode}): {done.stderr.strip()[-300:]}"
        )
    try:
        return json.loads(done.stdout)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"cpuset guard: `bench {' '.join(args)}` did not print JSON: {exc}"
        ) from None


def placement_sockets(repo_root: Path, key: str) -> int:
    path = repo_root / "configs" / "placements" / f"{key}.yaml"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SystemExit(f"cpuset guard: cannot read placement config {path}: {exc}") from None
    match = re.search(r"^sockets:\s*(\d+)\s*(?:#.*)?$", text, re.MULTILINE)
    if match is None:
        raise SystemExit(f"cpuset guard: {path} has no integer `sockets:` key")
    return int(match.group(1))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--campaign", required=True)
    parser.add_argument(
        "--cell", help="cell id; omit to check every runnable cell of the campaign (run-campaign)"
    )
    args = parser.parse_args(argv)

    plan = _bench_json("plan", args.campaign, "--json")
    cells = [c for c in plan.get("cells", []) if c.get("status") == "run"]
    if args.cell is not None:
        cells = [c for c in cells if c.get("cell_id") == args.cell]
        if not cells:
            raise SystemExit(
                f"cpuset guard: cell {args.cell!r} is not a runnable cell of campaign {args.campaign!r}"
            )
    placements = sorted({c["placement"] for c in cells})
    needed_sockets = max((placement_sockets(args.repo_root, key) for key in placements), default=0)

    snapshot = _bench_json("check", "--topology")
    override = os.environ.get("BENCH_TEST_ALLOWED_CPUS")
    if override:  # tests only: simulates a smaller cpuset; loud on purpose
        print(
            f"cpuset guard: WARNING allowed CPUs OVERRIDDEN by BENCH_TEST_ALLOWED_CPUS={override}"
        )
        allowed = parse_cpulist(override)
    elif snapshot.get("allowed_cpus"):
        allowed = parse_cpulist(snapshot["allowed_cpus"])
    else:
        print(
            "cpuset guard: REFUSED: the allowed CPU set is unknown (Cpus_allowed_list unreadable); not guessing",
            file=sys.stderr,
        )
        return 2
    sockets = snapshot.get("sockets") or []
    if len(sockets) < needed_sockets or needed_sockets < 1:
        print(
            f"cpuset guard: REFUSED: placement(s) {placements} need {needed_sockets} socket(s); topology reports {len(sockets)}",
            file=sys.stderr,
        )
        return 2
    cores = [parse_cpulist(s["first_sibling_cpus"]) for s in sockets]
    best = max(
        (sum(len(c & allowed) for c in combo), sum(len(c) for c in combo))
        for combo in itertools.combinations(cores, needed_sockets)
    )
    have, need = best
    print(
        f"cpuset guard: placements {placements} need {needed_sockets} socket(s) = {need} physical cores; "
        f"allowed CPUs {len(allowed)}; best covered {have}/{need}"
    )
    if have < need:
        print(
            f"cpuset guard: REFUSED: the job may use only {have} of the {need} cores its placement needs "
            "(--cpus-per-task too small, or the cgroup is narrower than requested). Fix the allocation; nothing was run.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
