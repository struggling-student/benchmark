"""`bench build`: build an engine from its pin and record the build (ADR-026).

What it does for an engine built from source (`llamacpp`, `tinyllama`):

1. Takes the source tree at the pinned commit without touching any engine repository: `git archive
   <commit>` from a local clone (`--source-repo PATH`), or from a clone of the pin's URL kept in the
   cache (`--clone`, the only network access, never implicit). The tree is extracted into a fresh
   directory under the build root.
2. Runs `scripts/build-<family>.sh --source DIR --out DIR` (WP-3.1, WP-3.2).
3. Reads `build-facts.json` from the output directory, hashes every program named in the engine
   config's `driver.programs`, writes `build.json` (`bench.build/1`) and validates it with
   `artifacts.load_build`.
4. Installs the directory at `artifacts.build_dir(engine)`. A previous build of the same key is
   moved aside to `<build key>.<UTC stamp>`; nothing is ever deleted.

An engine that runs from an image (`vllm`, `vllm-hbm`) has no source tree: the script is run as
`scripts/build-<family>.sh --image REF@DIGEST --out DIR`, and `image` (the pulled image file) joins
the programs. The digest must be the pin's: another image is another engine (ADR-002).

Contract with the build scripts (what they receive, what they must leave in `--out`):

- `--out DIR` is an empty directory the script owns. It must write `build-facts.json` and every
  program there, at `<name>` or `<out>/bin/<name>` (or at the relative path given in the optional
  `programs` object of the facts). Programs must be executable (a `.py` driver need not be).
- `build-facts.json`: object with `commit`, `compiler`, `compiler_version`, `flags` (list of
  strings), `isa`, `openmp` (bool), `options`, `warnings` (list of strings). A missing key is
  recorded `null` with a warning; a key of the wrong type fails the build.
- A Python driver that is its own source (`driver.source` has the program's name) need not be built:
  when the script leaves no such file, the repository's copy is installed and hashed (`origin`
  `repo-driver-source`).
- The script must not leave references into `--source`: the extracted tree is deleted after a
  successful build.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import artifacts
from .config import REPO_ROOT, EngineConfig, Pin
from .engines.base import EngineError

__all__ = [
    "BuildError",
    "BuildOutcome",
    "BuildPlan",
    "FACTS_FILE",
    "LOG_FILE",
    "SCRIPTS_DIR",
    "build_block",
    "locate_program",
    "plan_build",
    "render_plan",
    "run_build",
    "script_name",
]

logger = logging.getLogger("bench.build")

SCRIPTS_DIR = REPO_ROOT / "scripts"
FACTS_FILE = "build-facts.json"
LOG_FILE = "build.log"
IMAGE_PROGRAM = "image"
_IMAGE_FILES = ("image", "image.sif")
_IMAGE_REF = re.compile(r"(?P<ref>[^@\s]+)@(?P<digest>sha256:[0-9a-f]{64})")
_FACT_FIELDS = (
    "commit",
    "compiler",
    "compiler_version",
    "flags",
    "isa",
    "openmp",
    "options",
    "warnings",
)
_LOG_TAIL_LINES = 40


class BuildError(EngineError):
    """`bench build` cannot prepare, run or record a build."""


@dataclass(frozen=True, slots=True)
class BuildPlan:
    """Everything `run_build` will do, resolved without side effects (also what `--dry-run`
    prints)."""

    engine: EngineConfig
    mode: str  # "source" | "image"
    script: Path
    final_dir: Path
    programs: tuple[str, ...]
    source_repo: Path | None  # a local clone to `git archive` from
    clone_url: str | None  # the pin's URL, cloned into `clone_dir` (--clone)
    clone_dir: Path | None
    image: str | None  # REF@DIGEST
    notes: tuple[str, ...] = ()
    #: extra script options from `bench build` (`--require-amx`, `--mode`), appended to its argv
    script_options: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class BuildOutcome:
    directory: Path
    record: dict[str, Any]
    moved_aside: Path | None


# --------------------------------------------------------------------------------------------------
# Reading builds (used by the adapters)


def script_name(family: str) -> str:
    return f"build-{family}.sh"


def build_block(
    config: EngineConfig, program: str, root: Path | None = None
) -> dict[str, Any] | None:
    """The `docs/results-format.md` §7.1 `engine.build` block for a cell that runs `program`:
    the recorded build facts plus the sha256 of that program. `None` when the engine has not been
    built (`ArtifactMissing`); a malformed record still raises."""
    try:
        build = artifacts.load_build(config, root)
    except artifacts.ArtifactMissing:
        return None
    block = dict(build.record.get("build") or {})
    # The structured AMX fact of the native build scripts (`options.amx_compiled`: true, false or
    # null), so the `amx_build` check need not parse the `isa` sentence. Absent for image engines.
    options = build.record.get("options")
    if isinstance(options, dict) and "amx_compiled" in options:
        block["amx_compiled"] = options["amx_compiled"]
    _, digest = build.program(program)
    block["binary_sha256"] = digest
    return block


def locate_program(
    config: EngineConfig, program: str, root: Path | None = None, *, allow_missing: bool = False
) -> tuple[Path | str, str | None]:
    """Path and sha256 of `program` in the engine's build. With `allow_missing` (dry runs) a missing
    build gives a symbolic path `<build:ENGINE/PROGRAM>` and `None` instead of raising
    `ArtifactMissing`."""
    try:
        path, digest = artifacts.load_build(config, root).program(program)
    except artifacts.ArtifactMissing:
        if not allow_missing:
            raise
        return f"<build:{config.key}/{program}>", None
    return path, digest


# --------------------------------------------------------------------------------------------------
# Planning


def _cache_root() -> Path:
    configured = os.environ.get("BENCH_CACHE")
    return Path(configured).expanduser() if configured else Path.home() / ".cache" / "bench"


def source_cache(config: EngineConfig) -> Path:
    """Where `--clone` keeps its clone of the pin's repository."""
    return _cache_root() / "sources" / config.key


def _program_names(config: EngineConfig, mode: str) -> tuple[str, ...]:
    names = sorted(set(config.driver.programs.values()))
    return tuple(names + [IMAGE_PROGRAM]) if mode == "image" else tuple(names)


#: `--mode` values of scripts/build-llamacpp.sh (the only build script that has one).
LLAMACPP_BUILD_MODES = ("auto", "cluster", "local")


def plan_build(
    config: EngineConfig,
    *,
    source_repo: Path | None = None,
    clone: bool = False,
    image: str | None = None,
    scripts_dir: Path | None = None,
    root: Path | None = None,
    require_amx: bool = False,
    build_mode: str | None = None,
) -> BuildPlan:
    """Resolve what to build and from where. Raises `BuildError` for an unusable combination.

    `require_amx` passes `--require-amx` to a source build's script (brief §2.3: the script exits 3
    unless AMX kernels are compiled in); `build_mode` passes llama.cpp's `--mode`. Neither applies
    to image engines."""
    plan = _plan_build(
        config, source_repo=source_repo, clone=clone, image=image, scripts_dir=scripts_dir,
        root=root,
    )  # fmt: skip
    options: list[str] = []
    if require_amx:
        if plan.mode != "source":
            raise BuildError(
                f"engine {config.key!r} is an image: --require-amx applies to source builds only "
                "(the image's ISA is checked at run time)"
            )
        options.append("--require-amx")
    if build_mode is not None:
        if config.family != "llamacpp":
            raise BuildError(f"--mode applies to llama.cpp builds only, not {config.key!r}")
        if build_mode not in LLAMACPP_BUILD_MODES:
            raise BuildError(f"--mode must be one of {', '.join(LLAMACPP_BUILD_MODES)}")
        options += ["--mode", build_mode]
    return dataclasses.replace(plan, script_options=tuple(options))


def _plan_build(
    config: EngineConfig,
    *,
    source_repo: Path | None,
    clone: bool,
    image: str | None,
    scripts_dir: Path | None,
    root: Path | None,
) -> BuildPlan:
    if config.family == "fake":
        raise BuildError("the fake engine has nothing to build")
    scripts = scripts_dir if scripts_dir is not None else SCRIPTS_DIR
    script = scripts / script_name(config.family)
    notes: list[str] = []
    if not script.is_file():
        notes.append(f"{script} does not exist yet (the build scripts are separate work packages)")
    try:
        final_dir = artifacts.build_dir(config, root)
    except artifacts.ArtifactError as exc:
        raise BuildError(str(exc)) from exc

    if config.pin.image is not None:
        if source_repo is not None or clone:
            raise BuildError(
                f"engine {config.key!r} runs from an image: --source-repo and --clone do not apply"
            )
        assert (
            config.pin.image_digest is not None
        )  # Pin invariant: image and digest are set together
        pinned = f"{config.pin.image}@{config.pin.image_digest}"
        if image is None:
            image = pinned
            notes.append("--image not given: using the pinned image (ADR-002)")
        match = _IMAGE_REF.fullmatch(image)
        if match is None:
            raise BuildError(f"--image must be REF@sha256:<64 hex>, got {image!r}")
        if image != pinned:
            raise BuildError(
                f"--image {image} is not the pinned image {pinned}: a different image is a "
                "different engine (changing a pin needs an ADR)"
            )
        return BuildPlan(
            config, "image", script, final_dir, _program_names(config, "image"),
            None, None, None, image, tuple(notes),
        )  # fmt: skip

    if image is not None:
        raise BuildError(f"engine {config.key!r} is built from source: --image does not apply")
    if config.pin.commit is None:
        raise BuildError(f"engine {config.key!r} has no pinned commit")
    if source_repo is not None and clone:
        raise BuildError("give --source-repo or --clone, not both")
    if source_repo is None and not clone:
        raise BuildError(
            f"no source for {config.key!r}: give --source-repo PATH (a local clone, read with "
            f"`git archive {config.pin.commit[:12]}`) or --clone (clones {config.pin.repo} into "
            f"{source_cache(config)}; the only network access of this command)"
        )
    return BuildPlan(
        config, "source", script, final_dir, _program_names(config, "source"),
        source_repo.expanduser() if source_repo is not None else None,
        config.pin.repo if clone else None,
        source_cache(config) if clone else None,
        None, tuple(notes),
    )  # fmt: skip


def _script_argv(plan: BuildPlan, source: str, out: str) -> list[str]:
    if plan.mode == "image":
        assert plan.image is not None
        return ["bash", str(plan.script), "--image", plan.image, "--out", out, *plan.script_options]
    return ["bash", str(plan.script), "--source", source, "--out", out, *plan.script_options]


def render_plan(plan: BuildPlan) -> str:
    """The `--dry-run` text: every step, nothing executed."""
    config = plan.engine
    pin = config.pin
    lines = [f"bench build {config.key} (dry run: nothing is written)"]
    lines.append(f"build directory: {plan.final_dir}")
    lines.append(f"pin: {pin.repo} {pin.ref} commit={pin.commit} image={pin.image}")
    if plan.mode == "image":
        lines.append(f"image: {plan.image}")
    elif plan.source_repo is not None:
        present = _commit_present(plan.source_repo, pin.commit or "")
        lines.append(
            f"source: git archive {pin.commit} from {plan.source_repo} "
            f"(commit present: {'yes' if present else 'NO'})"
        )
    else:
        lines.append(f"source: git clone {plan.clone_url} into {plan.clone_dir}, then git archive")
    lines.append(
        "command: "
        + " ".join(_script_argv(plan, "<fresh directory under the build root>/src", "<staging>"))
    )
    lines.append(f"script: {plan.script} ({'found' if plan.script.is_file() else 'NOT FOUND'})")
    lines.append(f"expects in --out: {FACTS_FILE}; programs: {', '.join(plan.programs)}")
    existing = plan.final_dir / artifacts.BUILD_FILE
    lines.append(
        "existing build: will be moved aside to <build key>.<UTC stamp>"
        if existing.exists()
        else "existing build: none"
    )
    lines.extend(f"note: {text}" for text in plan.notes)
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------
# Source tree


def _git(args: Sequence[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=False
    )


def _commit_present(repo: Path, commit: str) -> bool:
    if not commit or not repo.is_dir():
        return False
    return _git(["-C", str(repo), "cat-file", "-e", f"{commit}^{{commit}}"]).returncode == 0


def _tree_sha(repo: Path, commit: str) -> str | None:
    result = _git(["-C", str(repo), "rev-parse", f"{commit}^{{tree}}"])
    return result.stdout.strip() or None if result.returncode == 0 else None


def _clone(plan: BuildPlan, commit: str) -> Path:
    assert plan.clone_dir is not None and plan.clone_url is not None
    directory = plan.clone_dir
    if (directory / ".git").exists() or (directory / "HEAD").exists():
        logger.info("fetching %s into %s", plan.clone_url, directory)
        result = _git(["-C", str(directory), "fetch", "--quiet", "--tags", "origin"])
    else:
        logger.info("cloning %s into %s", plan.clone_url, directory)
        directory.parent.mkdir(parents=True, exist_ok=True)
        result = _git(["clone", "--quiet", "--no-checkout", plan.clone_url, str(directory)])
    if result.returncode != 0:
        raise BuildError(f"git could not get {plan.clone_url}: {result.stderr.strip()}")
    if not _commit_present(directory, commit):
        fetched = _git(["-C", str(directory), "fetch", "--quiet", "origin", commit])
        if fetched.returncode != 0 or not _commit_present(directory, commit):
            raise BuildError(f"commit {commit} is not in {plan.clone_url} (clone: {directory})")
    return directory


def _extract(repo: Path, commit: str, destination: Path) -> None:
    """`git archive <commit>` of `repo` into `destination` (a new directory). Never writes to
    `repo`."""
    destination.mkdir(parents=True)
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            ["git", "-C", str(repo), "archive", "--format=tar", commit],
            stdout=subprocess.PIPE,
            stderr=errors,
        )
        assert process.stdout is not None
        try:
            with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
                if hasattr(tarfile, "data_filter"):
                    archive.extractall(destination, filter="data")
                else:  # pragma: no cover - Python without PEP 706
                    archive.extractall(destination)  # noqa: S202 - the archive is git's own
        finally:
            process.stdout.close()
        code = process.wait()
        errors.seek(0)
        message = errors.read().decode("utf-8", "replace").strip()
    if code != 0:
        raise BuildError(f"git archive {commit} failed in {repo}: {message}")


def _prepare_source(plan: BuildPlan, destination: Path) -> dict[str, Any]:
    pin = plan.engine.pin
    assert pin.commit is not None
    if plan.source_repo is not None:
        repo = plan.source_repo
        if not repo.is_dir() or not _commit_present(repo, pin.commit):
            raise BuildError(
                f"{repo} is not a git repository containing the pinned commit {pin.commit}"
            )
        obtained = "local-clone"
    else:
        repo = _clone(plan, pin.commit)
        obtained = "clone"
    _extract(repo, pin.commit, destination)
    return {
        "repo": pin.repo,
        "commit": pin.commit,
        "tree": _tree_sha(repo, pin.commit),
        "method": "git-archive",
        "obtained": obtained,
        "from": str(repo),
        "submodules": "not included (git archive)",
    }


# --------------------------------------------------------------------------------------------------
# Running the script and recording


def _utc(now: datetime) -> str:
    return now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp(now: datetime) -> str:
    return now.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _warning(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def _read_facts(out: Path, warnings: list[dict[str, str]]) -> dict[str, Any]:
    path = out / FACTS_FILE
    if not path.is_file():
        raise BuildError(f"the build script did not write {FACTS_FILE} into {out}")
    try:
        facts = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BuildError(f"cannot read {path}: {exc}") from exc
    if not isinstance(facts, dict):
        raise BuildError(f"{path}: expected a JSON object")
    checks: dict[str, tuple[type | tuple[type, ...], str]] = {
        "commit": (str, "a string"),
        "compiler": (str, "a string"),
        "compiler_version": (str, "a string"),
        "isa": (str, "a string"),
        "openmp": (bool, "a boolean"),
        "flags": (list, "a list of strings"),
        "warnings": (list, "a list"),
    }
    result: dict[str, Any] = {}
    for name in _FACT_FIELDS:
        value = facts.get(name)
        if value is None:
            if name not in ("options", "warnings"):
                warnings.append(
                    _warning("build_fact_missing", f"{FACTS_FILE} has no `{name}`: recorded null")
                )
        elif name in checks and not isinstance(value, checks[name][0]):
            raise BuildError(f"{path}: `{name}` must be {checks[name][1]}")
        elif name == "flags" and not all(isinstance(item, str) for item in value):
            raise BuildError(f"{path}: `flags` must be a list of strings")
        result[name] = value
    for text in result.get("warnings") or []:
        warnings.append(_warning("build_script_warning", str(text)))
    declared = facts.get("programs")
    if declared is not None and not isinstance(declared, dict):
        raise BuildError(f"{path}: `programs` must be an object name -> relative path")
    result["programs"] = declared or {}
    return result


def _inside(base: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
    except ValueError:
        return False
    return True


def _find_program(out: Path, name: str, declared: Mapping[str, Any]) -> Path | None:
    if name in declared:
        relative = Path(str(declared[name]))
        if relative.is_absolute() or ".." in relative.parts:
            raise BuildError(
                f"{FACTS_FILE}: program {name!r} needs a relative path, got {relative}"
            )
        candidates = [relative]
    elif name == IMAGE_PROGRAM:
        candidates = [Path(n) for n in _IMAGE_FILES] + [Path("bin") / n for n in _IMAGE_FILES]
    else:
        candidates = [Path(name), Path("bin") / name]
    for relative in candidates:
        path = out / relative
        if path.is_file():
            if not _inside(out, path):
                raise BuildError(f"program {name!r} resolves outside {out}: {path}")
            return path
    return None


def _record_programs(
    plan: BuildPlan, out: Path, facts: Mapping[str, Any], repo_root: Path
) -> dict[str, dict[str, Any]]:
    config = plan.engine
    programs: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for name in plan.programs:
        path = _find_program(out, name, facts["programs"])
        origin = "script"
        driver_source = repo_root / config.driver.source
        if path is None and Path(config.driver.source).name == name and driver_source.is_file():
            path = out / "bin" / name
            path.parent.mkdir(exist_ok=True)
            shutil.copy2(driver_source, path)
            origin = "repo-driver-source"
        if path is None:
            missing.append(name)
            continue
        if (
            name != IMAGE_PROGRAM
            and path.suffix != ".py"
            and origin == "script"
            and not os.access(path, os.X_OK)
        ):
            raise BuildError(f"program {name!r} is not executable: {path}")
        programs[name] = {
            "path": path.relative_to(out).as_posix(),
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
            "origin": origin,
        }
    if missing:
        raise BuildError(
            f"the build script left no program named {', '.join(missing)} in {out} "
            f"(looked at <name> and bin/<name>; engine config driver.programs)"
        )
    return programs


def _run_script(plan: BuildPlan, source: Path | None, out: Path, log: Path) -> None:
    argv = _script_argv(plan, str(source) if source else "", str(out))
    logger.info("running %s", " ".join(argv))
    with open(log, "wb") as stream:
        code = subprocess.run(
            argv,
            cwd=plan.script.parent.parent,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode
    if code != 0:
        tail = "\n".join(
            log.read_text(encoding="utf-8", errors="replace").splitlines()[-_LOG_TAIL_LINES:]
        )
        raise BuildError(f"{plan.script.name} exited with code {code}; last log lines:\n{tail}")


def _unique(path: Path) -> Path:
    candidate, count = path, 1
    while candidate.exists():
        count += 1
        candidate = path.with_name(f"{path.name}-{count}")
    return candidate


def _install(staged: Path, final: Path, stamp: str) -> Path | None:
    """Move `staged` to `final`; a previous `final` goes aside first and comes back if the second
    rename fails."""
    final.parent.mkdir(parents=True, exist_ok=True)
    aside: Path | None = None
    if final.exists():
        aside = _unique(final.with_name(f"{final.name}.{stamp}"))
        os.rename(final, aside)
    try:
        os.rename(staged, final)
    except OSError:
        if aside is not None:
            os.rename(aside, final)
        raise
    return aside


def run_build(
    config: EngineConfig,
    *,
    source_repo: Path | None = None,
    clone: bool = False,
    image: str | None = None,
    scripts_dir: Path | None = None,
    repo_root: Path | None = None,
    root: Path | None = None,
    now: datetime | None = None,
    require_amx: bool = False,
    build_mode: str | None = None,
) -> BuildOutcome:
    """Build `config` and install it at `artifacts.build_dir(config)`. Returns the new `build.json`
    record. On failure nothing is installed and the staging directory (log, source tree, partial
    output) is kept and named in the error."""
    plan = plan_build(
        config,
        source_repo=source_repo,
        clone=clone,
        image=image,
        scripts_dir=scripts_dir,
        root=root,
        require_amx=require_amx,
        build_mode=build_mode,
    )
    if not plan.script.is_file():
        raise BuildError(f"build script not found: {plan.script}")
    base = root if root is not None else artifacts.build_root()
    base.mkdir(parents=True, exist_ok=True)
    started = now or datetime.now(timezone.utc)
    stamp = _stamp(started)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=base))
    out = staging / config.key / plan.final_dir.name
    out.mkdir(parents=True)
    log = staging / LOG_FILE
    warnings: list[dict[str, str]] = []
    try:
        source_info: dict[str, Any]
        source_dir: Path | None = None
        if plan.mode == "image":
            source_info = {"method": "image", "image": plan.image}
        else:
            source_dir = staging / "src"
            source_info = _prepare_source(plan, source_dir)
        _run_script(plan, source_dir, out, log)
        facts = _read_facts(out, warnings)
        pin = config.pin
        commit = facts["commit"]
        if plan.mode == "source" and commit is not None and commit != pin.commit:
            raise BuildError(f"the script built commit {commit}, the pin is {pin.commit}")
        if commit is None and pin.commit is not None:
            commit = pin.commit
            warnings.append(
                _warning(
                    "build_commit_from_pin", "the script reported no commit: recorded the pin's"
                )
            )
        programs = _record_programs(plan, out, facts, repo_root or REPO_ROOT)
        built = _utc(started)
        record: dict[str, Any] = {
            "schema": artifacts.BUILD_SCHEMA,
            "engine": config.key,
            "family": config.family,
            "variant": config.variant,
            "patched": config.patched,
            "pin": {name: getattr(pin, name) for name in Pin.__slots__},
            "build": {
                "commit": commit,
                "compiler": facts["compiler"],
                "compiler_version": facts["compiler_version"],
                "flags": facts["flags"],
                "isa": facts["isa"],
                "openmp": facts["openmp"],
                "built_utc": built,
            },
            "programs": programs,
            "options": facts["options"],
            "source": source_info,
            "script": {
                "path": plan.script.relative_to(plan.script.parent.parent).as_posix(),
                "sha256": _sha256(plan.script),
                "options": list(plan.script_options),
            },
            "log": LOG_FILE,
            "warnings": warnings,
            "built_utc": built,
        }
        shutil.move(str(log), out / LOG_FILE)
        (out / artifacts.BUILD_FILE).write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        # Validate in the staging store before anything is installed.
        loaded = artifacts.load_build(config, staging)
        for name in plan.programs:
            path, digest = loaded.program(name)
            if not path.is_file() or _sha256(path) != digest:
                raise BuildError(f"program {name!r} does not match its recorded hash")
    except BaseException as exc:
        logger.error("build failed; staging directory kept: %s", staging)
        if isinstance(exc, BuildError):
            raise BuildError(f"{exc}\n(staging directory kept: {staging})") from exc
        raise
    aside = _install(out, plan.final_dir, stamp)
    assert staging.name.startswith(".staging-")
    shutil.rmtree(staging)  # only the extracted source tree and empty directories remain
    artifacts.load_build(config, root)  # the installed record must load too
    return BuildOutcome(plan.final_dir, record, aside)
