#!/usr/bin/env python3
"""Split a campaign's pending cells into N disjoint lists balanced by estimated seconds.

    bench campaign NAME --list-cells --pending | slurm/split-cells.py --parts 2 --out cells
    slurm/split-cells.py --parts 2 --out cells listing.txt

Input: `<cell_id>\t<seconds or ?>` per line (`bench campaign --list-cells`). Output: `PREFIX-1.txt`
... `PREFIX-N.txt`, the same two-column lines, usable as `slurm/submit-campaign.sh --cells-from`.
Greedy longest-first; a `?` estimate counts as the median of the known ones. The 70B cells of one
engine and checkpoint class (cell id `<engine>_<model>_<class>_...`) form one item, so that one
model load can serve them on one node.
"""

from __future__ import annotations

import argparse
import statistics
import sys


def parse(lines: list[str]) -> list[tuple[str, float | None]]:
    cells = []
    for line in lines:
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        try:
            seconds = float(fields[1]) if len(fields) > 1 else None
        except ValueError:
            seconds = None
        cells.append((fields[0], seconds))
    return cells


def split(cells: list[tuple[str, float | None]], parts: int) -> list[list[tuple[str, float]]]:
    known = [s for _, s in cells if s is not None]
    fill = statistics.median(known) if known else 0.0
    items: dict[str, list[tuple[str, float]]] = {}
    for cell, seconds in cells:
        fields = cell.split("_")
        group = (
            "_".join((fields[0], fields[1], fields[2]))
            if "llama-3.1-70b" in cell and len(fields) > 2
            else cell
        )
        items.setdefault(group, []).append((cell, fill if seconds is None else seconds))
    buckets: list[list[tuple[str, float]]] = [[] for _ in range(parts)]
    loads = [0.0] * parts
    for members in sorted(items.values(), key=lambda m: -sum(s for _, s in m)):
        target = loads.index(min(loads))
        buckets[target].extend(members)
        loads[target] += sum(s for _, s in members)
    for bucket in buckets:
        bucket.sort(key=lambda c: c[1])  # shortest first, like --list-cells
    return buckets


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("listing", nargs="?", help="a --list-cells output file (default: stdin)")
    parser.add_argument("--parts", type=int, required=True, help="number of lists")
    parser.add_argument(
        "--out", required=True, metavar="PREFIX", help="write PREFIX-1.txt ... PREFIX-N.txt"
    )
    args = parser.parse_args()
    if args.parts < 1:
        parser.error("--parts must be at least 1")
    text = open(args.listing).read() if args.listing else sys.stdin.read()
    buckets = split(parse(text.splitlines()), args.parts)
    for number, bucket in enumerate(buckets, start=1):
        path = f"{args.out}-{number}.txt"
        with open(path, "w") as handle:
            for cell, seconds in bucket:
                handle.write(f"{cell}\t{seconds:g}\n")
        total = sum(s for _, s in bucket)
        print(f"{path}: {len(bucket)} cells, {total / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
