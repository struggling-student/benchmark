"""`bench prepare`: turn a pinned Hugging Face snapshot into the model artifacts the engines load.

One artifact directory per (model, checkpoint class, engine family), described by an
`artifact.json` (ADR-026, read back through `bench.artifacts`):

    llamacpp   fp32  gguf        convert_hf_to_gguf.py --outtype f32, straight from the snapshot
    llamacpp   q8    gguf        convert_hf_to_gguf.py --outtype q8_0, straight from the snapshot
                                 (never via an F16/BF16 intermediate)
    tinyllama  fp32  checkpoint  TinyLlama.c tools/export.py --version 3 --hf <snapshot>
    tinyllama  q8    checkpoint  tools/repack_q8.py: gs32 repack of the Q8_0 GGUF (ADR-010)
    vllm       fp32  snapshot/*  the pinned snapshot, loaded with dtype=float32
    vllm       q8    snapshot/*  the RedHatAI W8A8 snapshot at its recorded revision (ADR-008)

Design decisions are in ADR-029. In short: a null model revision is resolved and written to the
YAML only by `--record-revision` (a reviewable diff); the snapshot's `tokenizer.json` sha256 must
equal the hash the token-ID manifests were built for (VALIDATION V-WL-2); a prepared artifact is
never overwritten (identical: skipped; different: refused, or moved aside with `--move-aside`);
artifacts are built in a staging directory and renamed into place, so a failure leaves no partial
artifact; `HF_TOKEN` is read from the environment only and is never logged, written or passed to a
subprocess.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from .artifacts import (
    ARTIFACT_FILE,
    ARTIFACT_SCHEMA,
    ArtifactError,
    load_model_artifact,
    model_dir,
    model_root,
)
from .config import (
    ARTIFACT_FAMILIES,
    CHECKPOINT_CLASSES,
    REPO_ROOT,
    Artifact,
    ConfigError,
    ModelConfig,
    load_config,
    load_engine,
    load_model,
)
from .workloads import MANIFESTS_ROOT, cache_root, file_sha256

logger = logging.getLogger(__name__)

FAMILY_ORDER = ("llamacpp", "tinyllama", "vllm")  # llama.cpp first: TinyLlama.c Q8 repacks its GGUF
GATED_NAMESPACES = ("meta-llama",)  # the official repos; everything else we use is public
IGNORED = (
    "original/*",
)  # Meta's consolidated .pth copy: neither vLLM, the converters nor TinyLlama.c read it
TOKENIZER_FILE = "tokenizer.json"
SNAPSHOT_DIR = "snapshot"
OUTTYPE = {"fp32": "f32", "q8": "q8_0"}
REPACK = REPO_ROOT / "tools" / "repack_q8.py"
_SHA = re.compile(r"[0-9a-f]{40}")
_CHECKPOINT_FIELDS = (
    "artifact",
    "weight_format",
    "group_size",
    "scale_dtype",
    "scale_storage_dtype",
    "activation_format",
    "lm_head_format",
    "embedding_format",
    "source_repo",
    "source_revision",
    "base_revision",
    "derived_by",
    "notes",
)


class PrepareError(RuntimeError):
    """Preparation cannot continue; nothing partial is left in the model store."""


class NeedsToken(PrepareError):
    """A gated repository was requested without `HF_TOKEN` in the environment."""


class TokenizerMismatch(PrepareError):
    """The snapshot's tokenizer.json is not the file the token-ID manifests were built for."""


# --------------------------------------------------------------------------------------------------
# Hugging Face access (replaceable in tests)
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RepoFile:
    size: int | None
    sha256: str | None  # the LFS object id, when the Hub reports one


class Hub(Protocol):
    def resolve(self, repo: str, revision: str, token: str | None) -> str: ...

    def listing(self, repo: str, revision: str, token: str | None) -> dict[str, RepoFile]: ...

    def snapshot(self, repo: str, revision: str, token: str | None) -> Path: ...

    def file(self, repo: str, revision: str, name: str, token: str | None) -> Path: ...


def _hub_error(action: str, repo: str, exc: Exception) -> PrepareError:
    # Only the exception type and HTTP status are reported: messages can echo request headers.
    status = getattr(getattr(exc, "response", None), "status_code", None)
    detail = f"{type(exc).__name__}" + (f" (HTTP {status})" if status else "")
    name = type(exc).__name__
    if name in ("GatedRepoError", "RepositoryNotFoundError") or status in (401, 403):
        hint = (
            "; the token may lack access (accept the model terms on the Hub with the account "
            "that owns HF_TOKEN) or the repository may be private"
        )
    else:
        hint = ""
    return PrepareError(f"{action} {repo}: {detail}{hint}")


class HubClient:
    """`huggingface_hub` behind the calls prepare needs; its cache is `$BENCH_CACHE/hf`."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or cache_root() / "hf"

    def resolve(self, repo: str, revision: str, token: str | None) -> str:
        from huggingface_hub import HfApi

        try:
            sha = HfApi(token=token).model_info(repo, revision=revision).sha
        except Exception as exc:  # noqa: BLE001 - mapped to a message without request details
            raise _hub_error("cannot resolve", repo, exc) from exc
        if not sha or not _SHA.fullmatch(sha):
            raise PrepareError(f"{repo}@{revision}: the Hub returned no commit hash")
        return str(sha)

    def listing(self, repo: str, revision: str, token: str | None) -> dict[str, RepoFile]:
        from huggingface_hub import HfApi

        try:
            info = HfApi(token=token).model_info(repo, revision=revision, files_metadata=True)
        except Exception as exc:  # noqa: BLE001
            raise _hub_error("cannot list", repo, exc) from exc
        files: dict[str, RepoFile] = {}
        for sibling in info.siblings or []:
            lfs = getattr(sibling, "lfs", None)
            digest = lfs.get("sha256") if isinstance(lfs, Mapping) else getattr(lfs, "sha256", None)
            files[sibling.rfilename] = RepoFile(getattr(sibling, "size", None), digest)
        return files

    def snapshot(self, repo: str, revision: str, token: str | None) -> Path:
        from huggingface_hub import snapshot_download

        logger.info("downloading snapshot %s@%s into %s", repo, revision, self.cache_dir)
        try:
            location = snapshot_download(
                repo_id=repo,
                revision=revision,
                cache_dir=self.cache_dir,
                token=token,
                ignore_patterns=list(IGNORED),
            )
        except Exception as exc:  # noqa: BLE001
            raise _hub_error("cannot download", repo, exc) from exc
        return Path(location)

    def file(self, repo: str, revision: str, name: str, token: str | None) -> Path:
        from huggingface_hub import hf_hub_download

        try:
            return Path(
                hf_hub_download(
                    repo_id=repo,
                    filename=name,
                    revision=revision,
                    cache_dir=self.cache_dir,
                    token=token,
                )
            )
        except Exception as exc:  # noqa: BLE001
            raise _hub_error(f"cannot fetch {name} of", repo, exc) from exc


# --------------------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------------------


def is_gated(repo: str) -> bool:
    return repo.split("/", 1)[0] in GATED_NAMESPACES


def require_token(repo: str) -> str | None:
    """The token from the environment; a gated repository without one is `NeedsToken`."""
    token = os.environ.get("HF_TOKEN") or None
    if token is None and is_gated(repo):
        raise NeedsToken(
            f"{repo} is a gated repository and needs HF_TOKEN in the environment "
            "(export HF_TOKEN=... in an interactive shell; it is never printed or written). "
            "Nothing was downloaded or prepared."
        )
    return token


def _ignored(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in IGNORED)


def validate_snapshot(snapshot: Path, listing: Mapping[str, RepoFile]) -> list[str]:
    """Every file of the repository listing (minus `original/*`) is present with the listed size.
    Returns the relative names; raises with every problem found otherwise."""
    wanted = sorted(name for name in listing if not _ignored(name))
    if not wanted:
        raise PrepareError("the repository listing is empty")
    problems = []
    for name in wanted:
        path = snapshot / name
        if not path.is_file():  # follows the cache symlink: a dangling link is missing
            problems.append(f"{name}: missing")
            continue
        expected = listing[name].size
        if expected is not None and path.stat().st_size != expected:
            problems.append(f"{name}: {path.stat().st_size} bytes, the Hub lists {expected}")
    if problems:
        raise PrepareError(
            f"incomplete snapshot {snapshot} ({len(problems)} problem(s)): "
            + "; ".join(problems[:10])
        )
    return wanted


def tokenizer_expectations(
    model_key: str, manifests_root: Path | None = None
) -> list[tuple[str, str, bool]]:
    """(stream, tokenizer.json sha256, official) for `model_key` in every manifest stream index."""
    found = []
    for index in sorted((manifests_root or MANIFESTS_ROOT).glob("*/index.json")):
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
            tokenizer = data["models"][model_key]["tokenizer"]
            found.append(
                (index.parent.name, str(tokenizer["json_sha256"]), bool(tokenizer.get("official")))
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return found


def check_tokenizer(
    model_key: str, digest: str, manifests_root: Path | None = None
) -> list[dict[str, Any]]:
    """Refuse a tokenizer.json that differs from the one the manifests were built with (V-WL-2).
    Returns warnings (e.g. no manifest records this model, so nothing could be compared)."""
    expected = tokenizer_expectations(model_key, manifests_root)
    if not expected:
        return [
            _warning(
                "tokenizer_unverified",
                f"no manifest stream records a tokenizer.json hash for {model_key!r}: not compared",
                ["tokenizer_json_sha256"],
            )
        ]
    wrong = [(stream, want, official) for stream, want, official in expected if want != digest]
    if wrong:
        detail = "; ".join(
            f"stream {stream!r} was built for {want}"
            + ("" if official else " (an ungated mirror's file)")
            for stream, want, official in wrong
        )
        raise TokenizerMismatch(
            f"{model_key}: the snapshot's tokenizer.json has sha256 {digest}, but {detail}. "
            "A run would tokenize with another vocabulary than the token-ID manifest was built "
            "for, so prepare refuses. If the difference is the official repository against the "
            "mirror, that is a finding to report (VALIDATION V-WL-2): rebuild the manifest "
            "stream from the official file with `python -m bench.workloads`; do not edit "
            "index.json by hand."
        )
    return []


def _warning(code: str, message: str, fields: Sequence[str] = ()) -> dict[str, Any]:
    return {"code": code, "message": message, "fields": list(fields)}


# --------------------------------------------------------------------------------------------------
# Recording a resolved revision (the only edit prepare makes to configs/)
# --------------------------------------------------------------------------------------------------

_NULL_REVISION = re.compile(r"^(?P<indent>\s*)revision:\s*null\b[^\n]*$")
_NULL_SOURCE = re.compile(r"^(?P<indent>\s*)source_revision:\s*null\b[^\n]*$")
_SOURCE_REPO = re.compile(r"^\s*source_repo:\s*(?P<repo>\S+)\s*(#.*)?$")


def record_revision_text(text: str, hf_id: str, sha: str, stamp: str) -> tuple[str, int]:
    """`text` with `revision: null` of the model, of its tokenizer and `source_revision: null` of
    every artifact derived from the model's own repository replaced by `sha`. Returns the new text
    and the number of lines changed. Line-based on purpose: comments and layout stay as written."""
    note = f"   # recorded by `bench prepare --record-revision` {stamp}"
    lines = text.split("\n")
    out: list[str] = []
    section = ""
    repo = ""
    tokenizer_repo = ""
    changed = 0
    for line in lines:
        if line and not line[0].isspace() and not line.startswith("#"):
            section = line.split(":", 1)[0]
        match = _SOURCE_REPO.match(line)
        if match:
            repo = match.group("repo")
        if section == "tokenizer" and line.lstrip().startswith("hf_id:"):
            tokenizer_repo = line.split(":", 1)[1].split("#", 1)[0].strip()
        top = _NULL_REVISION.match(line)
        if top and (
            section == "revision"
            or (section == "tokenizer" and top.group("indent") and tokenizer_repo == hf_id)
        ):
            line = f"{top.group('indent')}revision: {sha}{note}"
            changed += 1
        elif section == "checkpoints" and repo == hf_id:
            src = _NULL_SOURCE.match(line)
            if src:
                line = f"{src.group('indent')}source_revision: {sha}{note}"
                changed += 1
        out.append(line)
    return "\n".join(out), changed


def record_revision(model: ModelConfig, sha: str, now: datetime) -> int:
    """Write `sha` into the model's YAML after checking the result still loads and carries it."""
    path = model.source_path
    text = path.read_text(encoding="utf-8")
    new, changed = record_revision_text(text, model.hf_id, sha, now.strftime("%Y-%m-%d"))
    if changed == 0:
        raise PrepareError(f"{path}: no `revision: null` line found to record {sha} into")
    with tempfile.TemporaryDirectory(prefix="bench-record-") as scratch:
        probe = Path(scratch) / path.name
        probe.write_text(new, encoding="utf-8")
        try:
            loaded = load_config("model", probe)
        except ConfigError as exc:
            raise PrepareError(f"recording the revision would break {path}: {exc}") from exc
        if loaded.revision != sha:
            raise PrepareError(f"recording the revision into {path} did not take effect")
    staged = path.with_name(path.name + ".new")
    staged.write_text(new, encoding="utf-8")
    os.replace(staged, path)
    return changed


# --------------------------------------------------------------------------------------------------
# Subprocesses and source trees
# --------------------------------------------------------------------------------------------------


def _run(command: Sequence[str], log: Path, env: Mapping[str, str] | None = None) -> None:
    """Run a conversion command, appending its output to `log`. Tests replace this function."""
    logger.info("running (log %s): %s", log, " ".join(command))
    with log.open("a", encoding="utf-8") as stream:
        stream.write("command=" + json.dumps(list(command)) + "\n")
        stream.flush()
        done = subprocess.run(  # noqa: S603 - fixed argv, no shell
            list(command),
            check=False,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            env=None if env is None else dict(env),
        )
    if done.returncode != 0:
        raise PrepareError(f"{Path(command[1]).name} failed with exit {done.returncode}; see {log}")


def _tool_env(extra_pythonpath: str | None = None) -> dict[str, str]:
    """The environment of a conversion: the parent's, without a Hugging Face credential, offline."""
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    if extra_pythonpath:
        env["PYTHONPATH"] = extra_pythonpath + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
    return env


def _git(path: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(  # noqa: S603, S607
            ["git", "-C", str(path), *args], check=False, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def check_source_tree(
    root: Path, script: str, pin_commit: str | None, label: str, warnings: list[dict[str, Any]]
) -> dict[str, Any]:
    """The tool's source tree: the script must exist; if the tree is a git checkout its HEAD must
    be the pinned commit (ADR-002). A tree without git metadata (a `git archive`) cannot be
    checked: that is recorded as a warning."""
    path = root / script
    if not path.is_file():
        raise PrepareError(f"{label} source tree {root} has no {script}")
    head = _git(root, "rev-parse", "HEAD") if (root / ".git").exists() else None
    if head is not None and pin_commit and head != pin_commit:
        raise PrepareError(f"{label} source tree is at {head}, the pin is {pin_commit}")
    if head is None:
        warnings.append(
            _warning(
                "source_commit_unverified",
                f"{label} source tree has no git metadata: its commit cannot be compared with "
                f"the pin {pin_commit}",
                ["tools"],
            )
        )
    elif _git(root, "status", "--porcelain", "--untracked-files=no"):
        warnings.append(
            _warning("source_tree_dirty", f"{label} source tree has uncommitted changes", ["tools"])
        )
    return {"script": script, "sha256": file_sha256(path), "commit": head, "pin": pin_commit}


# --------------------------------------------------------------------------------------------------
# Preparation
# --------------------------------------------------------------------------------------------------


def _utc(now: datetime) -> str:
    return now.strftime("%Y-%m-%dT%H:%M:%SZ")


def _entry(directory: Path, path: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(directory).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def _inspect_gguf(
    path: Path, checkpoint: str, warnings: list[dict[str, Any]]
) -> dict[str, int] | None:
    """Tensor type counts of the produced GGUF, checked against the class (best effort)."""
    try:
        from gguf import GGUFReader
    except ImportError:
        warnings.append(
            _warning("gguf_not_inspected", "the `gguf` package is not installed", ["files.gguf"])
        )
        return None
    try:
        counts: dict[str, int] = {}
        for tensor in GGUFReader(path).tensors:
            counts[tensor.tensor_type.name] = counts.get(tensor.tensor_type.name, 0) + 1
    except Exception as exc:  # noqa: BLE001
        raise PrepareError(
            f"{path.name} is not a readable GGUF: {type(exc).__name__}: {exc}"
        ) from exc
    allowed = {"fp32": {"F32"}, "q8": {"F32", "Q8_0"}}[checkpoint]
    stray = sorted(set(counts) - allowed)
    if stray or (checkpoint == "q8" and "Q8_0" not in counts):
        raise PrepareError(
            f"{path.name} holds tensor types {sorted(counts)}, expected {sorted(allowed)}"
        )
    return counts


@dataclass
class Context:
    """Everything one `prepare` call shares between engine families."""

    model: ModelConfig
    checkpoint: str
    revision: str
    token: str | None
    hub: Hub
    now: datetime
    python: str
    llamacpp_source: Path | None
    tinyllama_source: Path | None
    config_root: Path | None
    store: Path
    tokenizer_sha256: str
    tokenizer_warnings: list[dict[str, Any]]
    _snapshots: dict[tuple[str, str], tuple[Path, dict[str, RepoFile], list[str]]]

    def snapshot(self, repo: str, revision: str) -> tuple[Path, dict[str, RepoFile], list[str]]:
        """Download once per call, validate against the Hub listing: (dir, listing, names)."""
        key = (repo, revision)
        if key not in self._snapshots:
            listing = self.hub.listing(repo, revision, self.token)
            path = self.hub.snapshot(repo, revision, self.token)
            names = validate_snapshot(path, listing)
            self._snapshots[key] = (path, listing, names)
        return self._snapshots[key]

    def pin_commit(self, engine_key: str) -> str | None:
        return load_engine(engine_key, self.config_root).pin.commit


def _checkpoint_record(art: Artifact, ctx: Context) -> dict[str, Any]:
    fields = {name: getattr(art, name) for name in _CHECKPOINT_FIELDS}
    if fields["source_revision"] is None and art.source_repo == ctx.model.hf_id:
        fields["source_revision"] = ctx.revision
    if fields["source_revision"] is None:
        raise PrepareError(
            f"{ctx.model.key}: {art.family} {ctx.checkpoint} comes from {art.source_repo}, whose "
            "revision is not pinned in the model config (ADR-008); pin it first"
        )
    return fields


def _build_llamacpp(
    ctx: Context, art: Artifact, stage: Path, warnings: list[dict[str, Any]]
) -> dict[str, Any]:
    assert ctx.llamacpp_source is not None
    tool = check_source_tree(
        ctx.llamacpp_source,
        "convert_hf_to_gguf.py",
        ctx.pin_commit("llamacpp"),
        "llama.cpp",
        warnings,
    )
    snapshot, _, _ = ctx.snapshot(ctx.model.hf_id, ctx.revision)
    outtype = OUTTYPE[ctx.checkpoint]
    target = stage / f"{ctx.model.key}-{outtype}.gguf"
    command = [
        ctx.python,
        str(ctx.llamacpp_source / "convert_hf_to_gguf.py"),
        str(snapshot),
        "--outfile",
        str(target),
        "--outtype",
        outtype,
    ]
    _run(command, stage / "prepare.log", _tool_env())
    if not target.is_file():
        raise PrepareError("convert_hf_to_gguf.py finished without writing the GGUF")
    types = _inspect_gguf(target, ctx.checkpoint, warnings)
    return {
        "files": {"gguf": _entry(stage, target)},
        "tools": {"convert_hf_to_gguf.py": {**tool, "outtype": outtype}},
        "gguf_tensor_types": types,
    }


def _prerequisite(ctx: Context, checkpoint: str, family: str, what: str) -> Any:
    try:
        art = load_model_artifact(ctx.model.key, checkpoint, family, ctx.store)
    except ArtifactError as exc:
        raise PrepareError(
            f"tinyllama {ctx.checkpoint} needs the {family} {checkpoint} {what}: {exc}"
        ) from exc
    if art.record.get("model_revision") != ctx.revision:
        raise PrepareError(
            f"{family} {checkpoint} artifact was prepared from revision "
            f"{art.record.get('model_revision')}, not {ctx.revision}"
        )
    return art


def _build_tinyllama(
    ctx: Context, art: Artifact, stage: Path, warnings: list[dict[str, Any]]
) -> dict[str, Any]:
    if ctx.checkpoint == "fp32":
        assert ctx.tinyllama_source is not None
        tool = check_source_tree(
            ctx.tinyllama_source,
            "tools/export.py",
            ctx.pin_commit("tinyllama"),
            "TinyLlama.c",
            warnings,
        )
        snapshot, _, _ = ctx.snapshot(ctx.model.hf_id, ctx.revision)
        target = stage / f"{ctx.model.key}-fp32-v3.bin"
        command = [
            ctx.python,
            str(ctx.tinyllama_source / "tools" / "export.py"),
            str(target),
            "--hf",
            str(snapshot),
            "--version",
            "3",
        ]
        _run(command, stage / "prepare.log", _tool_env())
        if not target.is_file():
            raise PrepareError("tools/export.py finished without writing the checkpoint")
        return {
            "files": {"checkpoint": _entry(stage, target)},
            "tools": {"export.py": {**tool, "version": 3}},
        }
    # q8: gs32 repack of the llama.cpp Q8_0 GGUF; the header is TinyLlama.c's own FP32 export's.
    gguf_art = _prerequisite(
        ctx, "q8", "llamacpp", "GGUF (`bench prepare ... --checkpoint q8 --engine llamacpp`)"
    )
    fp32_art = _prerequisite(ctx, "fp32", "tinyllama", "export, whose header the repack reuses")
    gguf = gguf_art.file("gguf")
    reference = fp32_art.file("checkpoint")
    recorded = gguf_art.record["files"]["gguf"]["sha256"]
    if file_sha256(gguf) != recorded:
        raise PrepareError(f"{gguf} no longer matches its artifact.json sha256")
    if not REPACK.is_file():
        raise PrepareError(f"{REPACK} is missing")
    target = stage / f"{ctx.model.key}-q8-gs32-v3.bin"
    command = [ctx.python, str(REPACK), str(gguf), str(reference), str(target)]
    gguf_py = ctx.llamacpp_source / "gguf-py" if ctx.llamacpp_source else None
    pythonpath = str(gguf_py) if gguf_py is not None and gguf_py.is_dir() else None
    _run(command, stage / "prepare.log", _tool_env(pythonpath))
    if not target.is_file():
        raise PrepareError("repack_q8.py finished without writing the checkpoint")
    return {
        "files": {"checkpoint": _entry(stage, target)},
        "tools": {"repack_q8.py": {"script": "tools/repack_q8.py", "sha256": file_sha256(REPACK)}},
        "derived_from": {
            "gguf": {"artifact": f"{ctx.model.key}/q8/llamacpp", "sha256": recorded},
            "header": {
                "artifact": f"{ctx.model.key}/fp32/tinyllama",
                "sha256": fp32_art.record["files"]["checkpoint"]["sha256"],
            },
        },
    }


def _copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    real = source.resolve()
    try:
        os.link(real, target)  # same filesystem: no second copy of the weights
    except OSError:
        shutil.copy2(real, target)


def _build_vllm(
    ctx: Context, art: Artifact, stage: Path, warnings: list[dict[str, Any]]
) -> dict[str, Any]:
    repo = art.source_repo
    revision = art.source_revision if ctx.checkpoint == "q8" else ctx.revision
    if repo == ctx.model.hf_id:
        revision = ctx.revision
    if not revision:
        raise PrepareError(f"{repo}: no pinned revision for the vLLM {ctx.checkpoint} snapshot")
    snapshot, listing, names = ctx.snapshot(repo, revision)
    destination = stage / SNAPSHOT_DIR
    files: dict[str, Any] = {}
    for name in names:
        _copy_file(snapshot / name, destination / name)
        entry = _entry(stage, destination / name)
        lfs = listing[name].sha256
        if lfs and lfs != entry["sha256"]:
            raise PrepareError(
                f"{name}: sha256 {entry['sha256']} differs from the Hub's LFS id {lfs}"
            )
        files[name] = entry
    if repo != ctx.model.hf_id and TOKENIZER_FILE in files:
        own = files[TOKENIZER_FILE]["sha256"]
        if own != ctx.tokenizer_sha256:
            warnings.append(
                _warning(
                    "tokenizer_differs",
                    f"{repo}'s tokenizer.json (sha256 {own}) differs from the base model's "
                    f"({ctx.tokenizer_sha256}); the benchmark feeds token ids, so the vocabulary "
                    "the "
                    "manifests were built for is the base model's",
                    [f"files.{TOKENIZER_FILE}.sha256"],
                )
            )
    return {"files": files, "snapshot_dir": SNAPSHOT_DIR, "tools": {}}


_BUILDERS: dict[str, Callable[..., dict[str, Any]]] = {
    "llamacpp": _build_llamacpp,
    "tinyllama": _build_tinyllama,
    "vllm": _build_vllm,
}


def verify_directory(directory: Path, record: Mapping[str, Any]) -> list[str]:
    """Problems with the files an artifact.json lists (missing, size, sha256); empty = intact."""
    problems = []
    for name, entry in (record.get("files") or {}).items():
        path = directory / entry["path"]
        if not path.is_file():
            problems.append(f"{name}: missing")
        elif path.stat().st_size != entry.get("bytes"):
            problems.append(f"{name}: size changed")
        elif file_sha256(path) != entry["sha256"]:
            problems.append(f"{name}: sha256 changed")
    return problems


def _same_inputs(
    record: Mapping[str, Any], expected: Mapping[str, Any], revision: str
) -> list[str]:
    differences = []
    if record.get("model_revision") != revision:
        differences.append(f"model_revision {record.get('model_revision')} != {revision}")
    for name, value in expected.items():
        if name != "notes" and record.get(name) != value:
            differences.append(f"{name}: {record.get(name)!r} != {value!r}")
    return differences


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def prepare_family(ctx: Context, family: str, *, move_aside: bool = False) -> tuple[str, Path]:
    """Prepare one artifact. Returns ("prepared" | "up-to-date", directory)."""
    art = ctx.model.artifact(ctx.checkpoint, family)
    fields = _checkpoint_record(art, ctx)
    target = model_dir(ctx.model.key, ctx.checkpoint, family, ctx.store)
    if target.exists():
        existing = target / ARTIFACT_FILE
        reasons: list[str] = []
        if not existing.is_file():
            reasons.append(f"{target} exists without {ARTIFACT_FILE} (unproven)")
        else:
            try:
                record = json.loads(existing.read_text(encoding="utf-8"))
                problems = verify_directory(target, record) + _same_inputs(
                    record, fields, ctx.revision
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                problems = [f"unreadable {ARTIFACT_FILE}: {exc}"]
            if not problems:
                logger.info(
                    "%s %s %s is intact and was made from the same inputs: skipped",
                    ctx.model.key,
                    ctx.checkpoint,
                    family,
                )
                return "up-to-date", target
            reasons.extend(problems)
        if not move_aside:
            raise PrepareError(
                f"{target} exists and differs from what would be prepared "
                f"({'; '.join(reasons[:6])}). "
                "A prepared artifact is never overwritten; pass --move-aside to rename it to "
                f"{target.name}.<UTC stamp> and prepare a new one"
            )
        parked = target.with_name(f"{target.name}.{ctx.now.strftime('%Y%m%dT%H%M%SZ')}")
        if parked.exists():
            raise PrepareError(f"{parked} already exists")
        target.rename(parked)
        logger.warning("moved %s aside to %s", target, parked)

    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.parent / f".{family}.partial-{ctx.now.strftime('%Y%m%dT%H%M%SZ')}"
    if stage.exists():
        raise PrepareError(f"{stage} exists (an interrupted preparation); inspect and remove it")
    stage.mkdir()
    warnings: list[dict[str, Any]] = list(ctx.tokenizer_warnings)
    done = False
    try:
        built = _BUILDERS[family](ctx, art, stage, warnings)
        if not built["files"]:
            raise PrepareError("nothing was produced")
        record = {
            "schema": ARTIFACT_SCHEMA,
            "model": ctx.model.key,
            "class": ctx.checkpoint,
            "family": family,
            **fields,
            "hf_id": ctx.model.hf_id,
            "model_revision": ctx.revision,
            "tokenizer_json_sha256": ctx.tokenizer_sha256,
            "prepared_utc": _utc(ctx.now),
            "files": built.pop("files"),
            "warnings": warnings,
            **built,
        }
        _write_json(stage / ARTIFACT_FILE, record)
        stage.rename(target)
        done = True
    finally:
        if not done:
            shutil.rmtree(stage, ignore_errors=True)  # only our own staging directory
    return "prepared", target


def _needed_repos(model: ModelConfig, checkpoint: str, families: Sequence[str]) -> list[str]:
    repos = [model.hf_id]
    for family in families:
        if family == "vllm":
            repos.append(model.artifact(checkpoint, "vllm").source_repo)
    return list(dict.fromkeys(repos))


def _check_inputs(
    model: ModelConfig,
    checkpoint: str,
    families: Sequence[str],
    llamacpp: Path | None,
    tinyllama: Path | None,
) -> None:
    """Local requirements of the requested families, before any network access."""
    for family in families:
        model.artifact(checkpoint, family)
    if "llamacpp" in families and llamacpp is None:
        raise PrepareError(
            "llamacpp needs --llamacpp-source DIR (a llama.cpp tree at the pinned commit)"
        )
    if "tinyllama" in families and checkpoint == "fp32" and tinyllama is None:
        raise PrepareError(
            "tinyllama fp32 needs --tinyllama-source DIR (a TinyLlama.c tree at the pinned commit)"
        )
    for label, path in (("--llamacpp-source", llamacpp), ("--tinyllama-source", tinyllama)):
        if path is not None and not path.is_dir():
            raise PrepareError(f"{label} {path} is not a directory")


def prepare(
    model_key: str,
    checkpoint: str,
    families: Sequence[str] | None = None,
    *,
    llamacpp_source: Path | None = None,
    tinyllama_source: Path | None = None,
    python: str | None = None,
    record: bool = False,
    move_aside: bool = False,
    config_root: Path | None = None,
    store: Path | None = None,
    manifests_root: Path | None = None,
    hub: Hub | None = None,
    now: datetime | None = None,
) -> list[tuple[str, str, Path]]:
    """Prepare `checkpoint` of `model_key` for the given families (default: all, llama.cpp first).
    Returns (family, status, directory) per family."""
    if checkpoint not in CHECKPOINT_CLASSES:
        raise PrepareError(f"checkpoint must be one of {CHECKPOINT_CLASSES}")
    wanted = [f for f in FAMILY_ORDER if f in (families or FAMILY_ORDER)]
    model = load_model(model_key, config_root)
    _check_inputs(model, checkpoint, wanted, llamacpp_source, tinyllama_source)
    repos = _needed_repos(model, checkpoint, wanted)
    for repo in repos:  # every credential requirement is checked before the first network call
        require_token(repo)
    token = os.environ.get("HF_TOKEN") or None
    hub = hub or HubClient()
    now = now or datetime.now(timezone.utc)
    root = store or model_root()
    if "tinyllama" in wanted and checkpoint == "q8":  # fail before any download
        needed = [("fp32", "tinyllama")] + ([] if "llamacpp" in wanted else [("q8", "llamacpp")])
        for cls, family in needed:
            try:
                load_model_artifact(model.key, cls, family, root)
            except ArtifactError as exc:
                raise PrepareError(
                    f"tinyllama q8 needs the {family} {cls} artifact first: {exc}"
                ) from exc

    revision = model.revision
    if revision is None:
        sha = hub.resolve(model.hf_id, "main", token)
        if not record:
            raise PrepareError(
                f"{model.key}: `revision` is null in {model.source_path.name}; main of "
                f"{model.hf_id} is "
                f"currently {sha}. A run needs a pinned revision (ADR-008): run again with "
                "--record-revision to write it into the config, then review and commit that diff"
            )
        revision = sha
    elif record:
        logger.info(
            "%s: revision already pinned (%s); --record-revision changes nothing",
            model.key,
            revision,
        )
    if not _SHA.fullmatch(revision):
        raise PrepareError(f"{model.key}: revision {revision!r} is not a 40-hex commit hash")

    # Cheap and first: the tokenizer decides whether the weights are worth downloading (V-WL-2).
    tokenizer = hub.file(model.hf_id, revision, TOKENIZER_FILE, token)
    digest = file_sha256(tokenizer)
    tokenizer_warnings = check_tokenizer(model.key, digest, manifests_root)
    if model.revision is None:
        changed = record_revision(model, revision, now)
        logger.warning(
            "recorded revision %s in %s (%d lines): review and commit",
            revision,
            model.source_path,
            changed,
        )
        print(
            f"recorded revision {revision} in {model.source_path} ({changed} lines): "
            "review and commit the diff"
        )
        model = load_model(model_key, config_root)

    ctx = Context(
        model=model,
        checkpoint=checkpoint,
        revision=revision,
        token=token,
        hub=hub,
        now=now,
        python=python or sys.executable,
        llamacpp_source=llamacpp_source.resolve() if llamacpp_source else None,
        tinyllama_source=tinyllama_source.resolve() if tinyllama_source else None,
        config_root=config_root,
        store=root,
        tokenizer_sha256=digest,
        tokenizer_warnings=tokenizer_warnings,
        _snapshots={},
    )
    results = []
    for family in wanted:
        status, directory = prepare_family(ctx, family, move_aside=move_aside)
        results.append((family, status, directory))
    return results


# --------------------------------------------------------------------------------------------------
# Command line (wired into `bench prepare` by bench.cli)
# --------------------------------------------------------------------------------------------------


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("model", help="model key (configs/models/<key>.yaml)")
    parser.add_argument("--checkpoint", required=True, choices=CHECKPOINT_CLASSES)
    parser.add_argument(
        "--engine",
        choices=ARTIFACT_FAMILIES,
        help="engine family to prepare (default: all three, llama.cpp first)",
    )
    parser.add_argument(
        "--llamacpp-source", type=Path, metavar="DIR", help="llama.cpp tree at the pinned commit"
    )
    parser.add_argument(
        "--tinyllama-source", type=Path, metavar="DIR", help="TinyLlama.c tree at the pinned commit"
    )
    parser.add_argument(
        "--python",
        metavar="EXE",
        help="interpreter for convert_hf_to_gguf.py, tools/export.py and tools/repack_q8.py "
        "(needs torch, transformers, numpy, gguf as those tools do; default: this one)",
    )
    parser.add_argument(
        "--record-revision",
        action="store_true",
        help="when the model's revision is null: resolve `main`, write it into "
        "configs/models/<key>.yaml "
        "(review and commit the diff) and continue",
    )
    parser.add_argument(
        "--move-aside",
        action="store_true",
        help="rename a prepared artifact that differs from the requested one instead of refusing",
    )


def run(args: argparse.Namespace) -> int:
    families = [args.engine] if args.engine else None
    results = prepare(
        args.model,
        args.checkpoint,
        families,
        llamacpp_source=args.llamacpp_source,
        tinyllama_source=args.tinyllama_source,
        python=args.python,
        record=args.record_revision,
        move_aside=args.move_aside,
    )
    for family, status, directory in results:
        print(f"{family:<10} {args.checkpoint}  {status}  {directory}")
    return 0
