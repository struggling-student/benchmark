"""Command line: python -m long_prompt build|verify|check-ruler."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from bench.workloads import WorkloadError, cache_root

from .build import (
    STREAM,
    build_stream,
    check_ruler_files,
    ruler_dir,
    verify_long_stream,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m long_prompt", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("build", "build the manifests and index.json of long-prompt-v1"),
        ("verify", "verify the committed manifests (no tokenizer, no network)"),
        ("check-ruler", "compare the fetched RULER files with the pins and the recorded task text"),
    ):
        child = sub.add_parser(name, help=text)
        child.add_argument("--stream", default=STREAM)
        if name != "verify":
            child.add_argument("--cache", type=Path, default=None, help="default: $BENCH_CACHE")
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            for line in verify_long_stream(args.stream):
                print(line)
        else:
            cache = args.cache or cache_root()
            if args.command == "check-ruler":
                check_ruler_files(args.stream, ruler_dir(cache, args.stream))
                print("ok: RULER files match the pins and the recorded task text")
            else:
                for path in build_stream(args.stream, cache=cache):
                    print(f"wrote {path}")
    except (WorkloadError, OSError) as exc:  # LongPromptError is a WorkloadError
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0
