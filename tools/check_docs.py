#!/usr/bin/env python3
"""Check the Markdown documentation for broken links, paths and references.

    python tools/check_docs.py [PATHS...]

With no PATHS the default set is checked: README.md, docs/**/*.md except docs/history/ and
docs/refactor/phase0/ (historical), drivers/README.md, patches/README.md and tests/golden/README.md.
A directory argument is searched for *.md files.

Each finding is one line, `path:line: code: message`.
Exit status: 0 clean, 1 findings, 2 usage error.

Codes:
  link   a relative link [text](target) or [text](file#anchor) whose file, directory or
         heading is missing. Pure #anchors, external schemes (http, mailto, ...) and links
         inside code are skipped.
  path   a backticked repository path under src/, tests/, docs/, configs/, scripts/, slurm/,
         drivers/, patches/ or tools/ that does not exist. Paths with placeholders (<, >, *,
         {, }, ..., ...) and paths under $ or ~ are not checked; results/ is not a checked
         top-level directory. Only inline code spans are scanned: fenced blocks hold shell
         output and commands with placeholders.
  cli    `bench <subcommand>` in inline code or fenced code, where the subcommand or a --flag
         on that command line is not defined by bench.cli.build_parser(). Global options are
         accepted anywhere.
  adr    ADR-NNN with no `### ADR-NNN` heading in docs/refactor/DECISIONS.md.
  vrow   V-XXX-N with no row id in docs/refactor/VALIDATION.md; or R-NN in prose (not in code)
         with no step row in VALIDATION section 2. R-NN is not checked under docs/requests/,
         where R-1..R-10 are request ids for the TinyLlama.c engine, not runbook steps.

Reference-style links ([text]: target) are not checked.
"""

from __future__ import annotations

import argparse
import functools
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parent.parent

TOP_DIRS = ("src", "tests", "docs", "configs", "scripts", "slurm", "drivers", "patches", "tools")
PLACEHOLDERS = ("<", ">", "*", "{", "}", "…", "...")
DECISIONS = Path("docs/refactor/DECISIONS.md")
VALIDATION = Path("docs/refactor/VALIDATION.md")
REQUESTS_PREFIX = "docs/requests/"
#: Record files: they name removed paths (INVENTORY, LOG, PLAN, ...) and other projects' sources
#: (requests to TinyLlama.c) on purpose, as history. The `path` check does not apply to them; links,
#: CLI flags, ADR and V-row ids still do. Live docs write an external path with its project prefix
#: (`llama.cpp/src/llama-context.cpp`), which this check does not resolve (manager, WP-7.2 review).
RECORD_FILES = tuple(
    f"docs/refactor/{name}.md"
    for name in (
        "BRIEF",
        "DECISIONS",
        "INVENTORY",
        "LOG",
        "OPEN_QUESTIONS",
        "PLAN",
        "REVIEW",
        "STATUS",
    )
) + (REQUESTS_PREFIX,)
DEFAULT_EXTRA = ("drivers/README.md", "patches/README.md", "tests/golden/README.md")
DEFAULT_SKIP = ("docs/history/", "docs/refactor/phase0/")

FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
CODE_SPAN_RE = re.compile(r"(`+)(.+?)\1")
LINK_RE = re.compile(r"\[([^\]]*)\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)")
EXTERNAL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
HEADING_RE = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
ADR_MENTION_RE = re.compile(r"\bADR-\d{3}\b")
ADR_HEADING_RE = re.compile(r"^### (ADR-\d{3})\b", re.MULTILINE)
VROW_MENTION_RE = re.compile(r"\bV-[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*-\d+\b")
VROW_ID_RE = re.compile(r"^\|\s*(V-[A-Z0-9-]+)\s*\|", re.MULTILINE)
STEP_MENTION_RE = re.compile(r"\bR-\d{2}\b")
STEP_ID_RE = re.compile(r"^\|\s*(R-\d{2})\s*\|", re.MULTILINE)
SECTION_2_RE = re.compile(r"^## 2\..*?(?=^## |\Z)", re.MULTILINE | re.DOTALL)
# `bench` as the command word: at the start of a command (start of text, after ; & | ( or $)
BENCH_RE = re.compile(r"(?:^|[;&|(]|\$)\s*bench(?=\s)")
SEGMENT_END_RE = re.compile(r"\|\||&&|[|;&<>\n]|\s#")
SUBCOMMAND_RE = re.compile(r"^[a-z][a-z0-9-]*$")
LINE_SUFFIX_RE = re.compile(r":\d+(?:-\d+)?$")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.code}: {self.message}"


@dataclass(frozen=True)
class Line:
    number: int
    text: str
    kind: str  # "prose", "fence" (a delimiter line) or "code" (inside a fenced block)


def scan(text: str) -> list[Line]:
    """Split a Markdown document into prose, fence and code lines."""
    lines: list[Line] = []
    fence: str | None = None
    for number, raw in enumerate(text.splitlines(), start=1):
        match = FENCE_RE.match(raw)
        if fence is None:
            if match:
                fence = match.group(1)
                lines.append(Line(number, raw, "fence"))
            else:
                lines.append(Line(number, raw, "prose"))
        elif match and set(raw.strip()) == {fence[0]} and len(raw.strip()) >= len(fence):
            fence = None
            lines.append(Line(number, raw, "fence"))
        else:
            lines.append(Line(number, raw, "code"))
    return lines


def code_spans(text: str) -> list[str]:
    return [match.group(2) for match in CODE_SPAN_RE.finditer(text)]


def mask_code(text: str) -> str:
    """Blank out inline code spans, keeping the column positions."""
    return CODE_SPAN_RE.sub(lambda match: " " * len(match.group(0)), text)


def code_commands(lines: list[Line]) -> list[tuple[int, str]]:
    """Join the lines of each fenced block's shell commands (backslash continuations)."""
    commands: list[tuple[int, str]] = []
    buffer: str | None = None
    start = 0
    for line in lines:
        if line.kind != "code":
            if buffer is not None:
                commands.append((start, buffer))
                buffer = None
            continue
        stripped = line.text.rstrip()
        continued = stripped.endswith("\\")
        body = stripped[:-1] if continued else stripped
        if buffer is None:
            buffer = ""
            start = line.number
        buffer += body + " "
        if not continued:
            commands.append((start, buffer))
            buffer = None
    if buffer is not None:
        commands.append((start, buffer))
    return commands


def github_slug(heading: str) -> str:
    """The anchor GitHub generates for a heading (before duplicate numbering)."""
    text = heading.replace("`", "")
    text = LINK_RE.sub(lambda match: match.group(1), text)
    kept = "".join(char for char in text.strip().lower() if char.isalnum() or char in "-_ ")
    return kept.replace(" ", "-")


def repository_paths(span: str) -> list[str]:
    """Repository paths named in one code span (tokens under a known top-level directory)."""
    paths: list[str] = []
    for token in span.split():
        token = token.split("::", 1)[0].rstrip(".,;:)'\"")
        token = LINE_SUFFIX_RE.sub("", token)
        if "/" not in token or token.split("/", 1)[0] not in TOP_DIRS:
            continue
        if "$" in token or token.startswith("~") or any(mark in token for mark in PLACEHOLDERS):
            continue
        paths.append(token)
    return paths


@functools.lru_cache(maxsize=1)
def _bench_parser() -> argparse.ArgumentParser:
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from bench.cli import build_parser

    return build_parser()


def _subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def _option_names(parser: argparse.ArgumentParser) -> set[str]:
    return {option for action in parser._actions for option in action.option_strings}


def _global_options() -> tuple[set[str], set[str]]:
    """Top-level option strings, and the subset that takes a value."""
    names: set[str] = set()
    takes_value: set[str] = set()
    for action in _bench_parser()._actions:
        for option in action.option_strings:
            names.add(option)
            if action.nargs != 0:
                takes_value.add(option)
    return names, takes_value


def _invocation_problems(segment: str) -> list[str]:
    try:
        tokens = shlex.split(segment)
    except ValueError:
        tokens = segment.split()
    parser = _bench_parser()
    global_names, takes_value = _global_options()
    problems: list[str] = []
    i = 0
    while i < len(tokens) and tokens[i].startswith("-"):
        option = tokens[i].split("=", 1)[0]
        if option not in global_names:
            problems.append(f"unknown option `{option}`")
        elif option in takes_value and "=" not in tokens[i]:
            i += 1
        i += 1
    if i >= len(tokens) or not SUBCOMMAND_RE.match(tokens[i]):
        return problems  # no subcommand, or a placeholder such as <cmd>
    name = tokens[i]
    i += 1
    subcommands = _subparsers(parser)
    if name not in subcommands:
        return [*problems, f"unknown subcommand `bench {name}`"]
    command = f"bench {name}"
    current = subcommands[name]
    while True:  # nested subcommands, if any
        nested = _subparsers(current)
        if not nested or i >= len(tokens) or tokens[i] not in nested:
            break
        current = nested[tokens[i]]
        command += f" {tokens[i]}"
        i += 1
    valid = _option_names(current) | global_names
    for token in tokens[i:]:
        if token.startswith("--") and token != "--":
            option = token.split("=", 1)[0]
            if option not in valid:
                problems.append(f"unknown flag `{option}` for `{command}`")
    return problems


def cli_problems(text: str) -> list[str]:
    problems: list[str] = []
    for match in BENCH_RE.finditer(text):
        rest = text[match.end() :]
        end = SEGMENT_END_RE.search(rest)
        segment = rest[: end.start()] if end else rest
        problems.extend(_invocation_problems(segment))
    return problems


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


class Repo:
    """A repository root and the reference data read from it (cached per run)."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._slugs: dict[Path, set[str]] = {}
        self._adr: set[str] | None = None
        self._vrows: set[str] | None = None
        self._steps: set[str] | None = None

    def rel(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return str(path)

    def adr_headings(self) -> set[str]:
        if self._adr is None:
            self._adr = set(ADR_HEADING_RE.findall(_read(self.root / DECISIONS)))
        return self._adr

    def vrow_ids(self) -> set[str]:
        if self._vrows is None:
            self._vrows = set(VROW_ID_RE.findall(_read(self.root / VALIDATION)))
        return self._vrows

    def step_ids(self) -> set[str]:
        if self._steps is None:
            section = SECTION_2_RE.search(_read(self.root / VALIDATION))
            self._steps = set(STEP_ID_RE.findall(section.group(0))) if section else set()
        return self._steps

    def heading_slugs(self, path: Path) -> set[str]:
        path = path.resolve()
        if path not in self._slugs:
            slugs: set[str] = set()
            seen: dict[str, int] = {}
            for line in scan(_read(path)):
                match = HEADING_RE.match(line.text) if line.kind == "prose" else None
                if not match:
                    continue
                base = github_slug(match.group(1))
                count = seen.get(base, 0)
                seen[base] = count + 1
                slugs.add(base if count == 0 else f"{base}-{count}")
            self._slugs[path] = slugs
        return self._slugs[path]


def _link_problem(source: Path, target: str, repo: Repo) -> str | None:
    target = target.strip("<>")
    if not target or target.startswith("#") or EXTERNAL_RE.match(target):
        return None
    file_part, _, anchor = target.partition("#")
    file_part = unquote(file_part)
    if file_part.startswith("/"):
        dest = repo.root / file_part.lstrip("/")
    else:
        dest = source.parent / file_part
    if not dest.exists():
        return f"link target `{target}` does not exist"
    if anchor and dest.is_file() and dest.suffix == ".md":
        if unquote(anchor) not in repo.heading_slugs(dest):
            return f"no heading for `#{unquote(anchor)}` in {repo.rel(dest)}"
    return None


def check_file(path: Path, repo: Repo) -> list[Finding]:
    """All findings for one Markdown file, in line order."""
    path = path.resolve()
    rel = repo.rel(path)
    lines = scan(path.read_text(encoding="utf-8"))
    requests = rel.startswith(REQUESTS_PREFIX)
    record = rel.startswith(RECORD_FILES)
    found: list[Finding] = []

    def add(number: int, code: str, message: str) -> None:
        found.append(Finding(rel, number, code, message))

    for line in lines:
        if line.kind == "fence":
            continue
        if line.kind == "prose":
            masked = mask_code(line.text)
            for match in LINK_RE.finditer(masked):
                problem = _link_problem(path, match.group(2), repo)
                if problem:
                    add(line.number, "link", problem)
            for span in code_spans(line.text):
                for token in [] if record else repository_paths(span):
                    if not (repo.root / token.rstrip("/")).exists():
                        add(line.number, "path", f"`{token}` does not exist")
                for problem in cli_problems(span):
                    add(line.number, "cli", problem)
            if not requests:
                for match in STEP_MENTION_RE.finditer(masked):
                    if match.group(0) not in repo.step_ids():
                        add(
                            line.number,
                            "vrow",
                            f"{match.group(0)} is not a step row in {VALIDATION} section 2",
                        )
        for match in ADR_MENTION_RE.finditer(line.text):
            if match.group(0) not in repo.adr_headings():
                add(line.number, "adr", f"{match.group(0)} is not a heading in {DECISIONS}")
        for match in VROW_MENTION_RE.finditer(line.text):
            if match.group(0) not in repo.vrow_ids():
                add(line.number, "vrow", f"{match.group(0)} is not a row id in {VALIDATION}")
    for number, command in code_commands(lines):
        for problem in cli_problems(command):
            add(number, "cli", problem)
    return sorted(found, key=lambda finding: finding.line)


def check_paths(root: Path, paths: list[Path]) -> list[Finding]:
    """Findings for the given Markdown files, with repository references read from `root`."""
    repo = Repo(root)
    findings: list[Finding] = []
    for path in dict.fromkeys(path.resolve() for path in paths):
        findings.extend(check_file(path, repo))
    return findings


def default_paths(root: Path) -> list[Path]:
    paths: list[Path] = []
    readme = root / "README.md"
    if readme.is_file():
        paths.append(readme)
    for path in sorted((root / "docs").rglob("*.md")):
        rel = path.relative_to(root).as_posix()
        if not rel.startswith(DEFAULT_SKIP):
            paths.append(path)
    for rel in DEFAULT_EXTRA:
        if (root / rel).is_file():
            paths.append(root / rel)
    return paths


def _expand(names: list[str], root: Path) -> list[Path]:
    if not names:
        return default_paths(root)
    paths: list[Path] = []
    for name in names:
        path = Path(name)
        if path.is_dir():
            paths.extend(sorted(path.rglob("*.md")))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(name)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="check_docs.py",
        description="Check Markdown links, paths, bench CLI references and ADR/VALIDATION ids.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        metavar="PATH",
        help="Markdown files or directories (default: the documentation set)",
    )
    args = parser.parse_args(argv)
    try:
        targets = _expand(args.paths, REPO_ROOT)
    except FileNotFoundError as exc:
        print(f"check_docs.py: no such file or directory: {exc}", file=sys.stderr)
        return 2
    findings = check_paths(REPO_ROOT, targets)
    for finding in findings:
        print(finding)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
