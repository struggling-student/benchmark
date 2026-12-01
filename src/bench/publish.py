"""`bench publish SOURCE`: copy a finished campaign into the repository with site paths scrubbed.

Campaigns are committed (brief §7, ADR-019) and must not carry site paths (CLAUDE.md rule 5).
`run.yaml` already writes its site roots as `${NAME}` tokens (`bench.sitepaths`), but files the
harness does not write keep them: `engine/driver.json` (`argv`), the engine's own logs, the raw
`placement/numa_maps-*` files (every mapped file, the model included). Lucian (2026-12-01): scrub
them. They are evidence and the original is a result (rule 4), so they are never rewritten: this
command makes a scrubbed *copy*, and only the copy is committed.

- `SOURCE` is a campaign directory (`<results root>/<campaign id>/`). The copy goes to
  `<out>/<campaign id>/` (default `<repo>/results/`); an existing destination is refused, and
  the copy is built in a hidden sibling directory and renamed into place at the end.
- Every file is copied. A text file (also inside `.gz`) has its site roots replaced by `${NAME}`
  tokens (`bench.sitepaths`): `RUN_DIR` (per run), `RESULTS_ROOT`, `CONTROL_DIR` (any
  `.../bench-control-*` directory), `REPO`, `HOME`, the private `BENCH_*` paths of this
  environment, `HF_HOME`, `HF_HUB_CACHE`, `TMPDIR`, and every `--root NAME=PATH`. Run it in the
  environment the campaign ran in (the cluster env file), so the same roots are known.
  Unchanged files are copied byte for byte.
- Leftover check: after scrubbing, any absolute path whose first component is not a system
  directory (`SYSTEM_TOP`), and any root value inside a binary file, is a leftover. Leftovers are
  listed on stderr (never written to a file) and the copy is not installed (exit 1), unless
  `--allow-leftovers`. Add the missing root with `--root` and publish again.
- A run directory without `summary.json` (a run in progress, or one killed by SIGKILL) is refused
  unless `--include-incomplete`. The campaign lock (`checks.campaign_lock`) is held while copying.
- `publish.json` in the copy records the tokens used, every scrubbed file with the sha256 before
  and after, and counts; never a path value.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .checks import campaign_lock
from .config import REPO_ROOT
from .sitepaths import Root, redact
from .store import (
    CONTROL_DIR_PREFIX,
    SCHEMA_VERSION,
    SUMMARY_FILE,
    campaign_name_problem,
    git_state,
    site_roots,
)

__all__ = ["PUBLISH_FILE", "SYSTEM_TOP", "PublishError", "add_arguments", "publish", "run"]

PUBLISH_FILE = "publish.json"
DEFAULT_OUT = REPO_ROOT / "results"
LOCAL_RESULTS = REPO_ROOT / "results" / "_local"

#: First path components that name system or container directories, not site storage: an
#: absolute path under one of them is not a leftover (`/usr/lib/...` in `numa_maps`, `/proc`).
SYSTEM_TOP = frozenset(
    {"bin", "dev", "etc", "lib", "lib32", "lib64", "libx32", "opt", "proc", "run", "sbin", "sys"}
    | {"tmp", "usr", "var"}
)

#: An absolute path inside text: not preceded by a word character, `.`, `$`, `}`, `/` or `-`
#: (so `tokens/s`, `${REPO}/x` and `https://` do not count).
_ABSOLUTE = re.compile(r"(?<![\w.$}/-])/([A-Za-z0-9._@+-]+)(?:/[^\s'\",:;()\[\]{}]*)?")

_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")


class PublishError(RuntimeError):
    """A refusal or an error (exit 2)."""


@dataclass
class Leftover:
    path: str  # file, relative to the campaign directory
    line: int | None  # 1-based, `None` for a binary file
    text: str  # what was found (shown on stderr only)


@dataclass
class Report:
    files: int = 0
    scrubbed: list[dict[str, Any]] = field(default_factory=list)
    tokens: set[str] = field(default_factory=set)
    leftovers: list[Leftover] = field(default_factory=list)
    incomplete: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_roots(values: list[str]) -> list[tuple[str, str]]:
    roots = []
    for value in values:
        name, sep, path = value.partition("=")
        if not sep or not _NAME.match(name) or not os.path.isabs(os.path.expanduser(path)):
            raise PublishError(f"--root {value!r}: expected NAME=ABSOLUTE_PATH (NAME: A-Z0-9_)")
        roots.append((name, path))
    return roots


#: Any past run's control-pipe directory (`store.ControlPipe`: `tempfile.mkdtemp`, whose names
#: use lowercase letters, digits and `_`).
CONTROL_ROOT = Root.matching(
    "CONTROL_DIR",
    r"(?:/[^\s:=,;'\"()\[\]/]+)*/" + re.escape(CONTROL_DIR_PREFIX) + r"[a-z0-9_]+",
)


def _roots_for(source: Path, extra: list[tuple[str, str]], run_dir: Path | None) -> list[Root]:
    """The roots of one file: the control-pipe pattern first (always the most specific), then
    `RUN_DIR` (for a file of a run), `RESULTS_ROOT`, `--root` values and the site roots of this
    environment, longest first."""
    named: list[tuple[str, Path | None]] = [("RESULTS_ROOT", source.parent)]
    named += [(name, Path(path)) for name, path in extra]
    if run_dir is not None:
        named.append(("RUN_DIR", run_dir))
    return [CONTROL_ROOT, *site_roots(named)]


def _run_dir_of(relative: Path, source: Path) -> Path | None:
    """The run directory a file belongs to (`<source>/<run id>/...`), when there is one."""
    if len(relative.parts) > 1 and (source / relative.parts[0] / "run.yaml").is_file():
        return source / relative.parts[0]
    return None


def _decode(data: bytes, gz: bool) -> tuple[str | None, bytes]:
    raw = gzip.decompress(data) if gz else data
    try:
        return raw.decode("utf-8"), raw
    except UnicodeDecodeError:
        return None, raw


def _leftovers_in_text(text: str, relative: str) -> list[Leftover]:
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        for match in _ABSOLUTE.finditer(line):
            if match.group(1) not in SYSTEM_TOP:
                found.append(Leftover(relative, number, match.group(0)))
    return found


def _scrub_file(path: Path, relative: str, roots: list[Root], report: Report) -> tuple[bytes, bool]:
    """The bytes to write for `path` and whether they differ from the source."""
    data = path.read_bytes()
    gz = path.suffix == ".gz"
    try:
        text, raw = _decode(data, gz)
    except (OSError, EOFError, gzip.BadGzipFile) as exc:
        raise PublishError(f"{relative}: unreadable gzip file: {exc}") from exc
    if text is None:  # binary: copied as is; one leftover naming every root found inside it
        names = sorted(
            {root.name for root in roots if root is not CONTROL_ROOT and root.path.encode() in raw}
        )
        if names:
            report.leftovers.append(
                Leftover(relative, None, f"<binary file containing {', '.join(names)}>")
            )
        return data, False
    used: set[str] = set()
    scrubbed = redact(text, roots, used)
    report.leftovers.extend(_leftovers_in_text(scrubbed, relative))
    if scrubbed == text:
        return data, False
    count = sum(scrubbed.count("${" + n + "}") - text.count("${" + n + "}") for n in used)
    out = scrubbed.encode("utf-8")
    if gz:
        out = gzip.compress(out, mtime=0)
    report.tokens |= used
    report.scrubbed.append(
        {
            "path": relative,
            "tokens": sorted(used),
            "replacements": count,
            "source_sha256": _sha256(data),
            "sha256": _sha256(out),
        }
    )
    return out, True


def publish(
    source: Path,
    out: Path = DEFAULT_OUT,
    *,
    extra_roots: list[tuple[str, str]] = (),
    include_incomplete: bool = False,
    allow_leftovers: bool = False,
    dry_run: bool = False,
) -> tuple[Path, Report]:
    """Copy `source` to `<out>/<source name>/` with site paths scrubbed (module docstring).
    Returns the destination and the report; the copy is installed only when there is no leftover
    (or `allow_leftovers`) and not `dry_run`."""
    source = Path(source).expanduser().resolve()
    out = Path(out).expanduser().resolve()
    if source.is_relative_to(LOCAL_RESULTS.resolve()):
        raise PublishError(
            f"{source} holds local runs (results/_local/): they prove function only and are not "
            "committed (CLAUDE.md rule 2); publish a cluster campaign"
        )
    if not source.is_dir():
        raise PublishError(f"{source}: not a campaign directory")
    problem = campaign_name_problem(source.name)
    if problem:
        raise PublishError(problem)
    destination = out / source.name
    if destination.exists() or destination.is_symlink():
        raise PublishError(f"{destination} exists: a published campaign is never overwritten")
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise PublishError("the destination must lie outside the source and vice versa")

    report = Report()
    out.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{source.name}.publish-", dir=out))
    try:
        with campaign_lock(source):
            runs = sorted(p for p in source.iterdir() if (p / "run.yaml").is_file())
            report.incomplete = [p.name for p in runs if not (p / SUMMARY_FILE).is_file()]
            if report.incomplete and not include_incomplete:
                raise PublishError(
                    f"{len(report.incomplete)} run(s) have no {SUMMARY_FILE} (in progress, or "
                    f"killed): {', '.join(report.incomplete)}; wait for them, or pass "
                    "--include-incomplete to publish them as they are"
                )
            for path in sorted(source.rglob("*")):
                relative = path.relative_to(source)
                target = staging / relative
                if path.is_symlink():
                    raise PublishError(f"{relative}: a symbolic link is not published")
                if path.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                roots = _roots_for(source, list(extra_roots), _run_dir_of(relative, source))
                report.files += 1
                data, changed = _scrub_file(path, relative.as_posix(), roots, report)
                target.parent.mkdir(parents=True, exist_ok=True)
                if changed:
                    target.write_bytes(data)
                    shutil.copystat(path, target)
                else:
                    shutil.copy2(path, target)
        _write_record(staging, source.name, report, allow_leftovers)
        if dry_run or (report.leftovers and not allow_leftovers):
            shutil.rmtree(staging)
        else:
            os.rename(staging, destination)  # refuses an existing non-empty directory
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination, report


def _write_record(staging: Path, campaign: str, report: Report, allowed: bool) -> None:
    record = {
        "schema_version": SCHEMA_VERSION,
        "campaign": campaign,
        "published_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bench": git_state(),
        "rule": "site roots written as ${NAME} tokens (bench.sitepaths); the source is unchanged",
        "path_tokens": sorted(report.tokens),
        "files": {"total": report.files, "scrubbed": len(report.scrubbed)},
        "scrubbed": report.scrubbed,
        "incomplete_runs": report.incomplete,
        "leftovers": {"allowed": allowed, "count": len(report.leftovers)},
    }
    (staging / PUBLISH_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------------------
# CLI


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", type=Path, help="the campaign directory to publish")
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="parent of the copy (default: results/)"
    )
    parser.add_argument(
        "--root",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="one more site root written as ${NAME} (repeatable)",
    )
    parser.add_argument(
        "--include-incomplete", action="store_true", help="publish runs without summary.json"
    )
    parser.add_argument(
        "--allow-leftovers", action="store_true", help="install the copy despite leftovers"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="scrub and check, but install nothing"
    )


def run(args: argparse.Namespace) -> int:
    destination, report = publish(
        args.source,
        args.out,
        extra_roots=_parse_roots(args.root),
        include_incomplete=args.include_incomplete,
        allow_leftovers=args.allow_leftovers,
        dry_run=args.dry_run,
    )
    for item in report.leftovers:
        where = f"{item.path}:{item.line}" if item.line else item.path
        print(f"leftover: {where}: {item.text}", file=sys.stderr)
    tokens = ", ".join(sorted(report.tokens)) or "none"
    summary = (
        f"{report.files} file(s), {len(report.scrubbed)} scrubbed (tokens: {tokens}), "
        f"{len(report.leftovers)} leftover(s)"
    )
    if args.dry_run:
        print(f"dry run: {summary}; nothing installed")
    elif report.leftovers and not args.allow_leftovers:
        print(
            f"not published: {summary}. Add the missing root with --root NAME=PATH, or pass "
            "--allow-leftovers after reviewing them",
            file=sys.stderr,
        )
        return 1
    else:
        print(f"published {destination}: {summary}")
    return 1 if report.leftovers and not args.allow_leftovers else 0
