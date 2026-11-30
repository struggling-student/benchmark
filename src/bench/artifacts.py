"""Where engine builds and prepared model artifacts live (ADR-026).

Two stores, outside the repository (brief §12.4: no weights, GGUFs or binaries in git):

    ${BENCH_BUILD_ROOT:-$BENCH_CACHE/builds}/<engine key>/<build key>/build.json
    ${BENCH_MODEL_ROOT:-$BENCH_CACHE/models}/<model key>/<checkpoint>/<engine family>/artifact.json

`<build key>` is the first 12 hex characters of the image digest when the engine runs from an image
(what runs is the image, ADR-002), else of the pinned commit. `bench build` (WP-3.6) writes
`build.json`; `bench prepare` (WP-3.5) writes `artifact.json`; the engine adapters read both
through this module. The record layouts follow `docs/results-format.md` §7.1 (`engine.build`,
`checkpoint`); this module only checks the few fields every reader relies on.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import EngineConfig

__all__ = [
    "ARTIFACT_FILE",
    "BUILD_FILE",
    "ArtifactError",
    "ArtifactMissing",
    "Build",
    "ModelArtifact",
    "build_dir",
    "build_key",
    "build_root",
    "load_build",
    "load_model_artifact",
    "model_dir",
    "model_root",
]

BUILD_FILE = "build.json"
ARTIFACT_FILE = "artifact.json"
BUILD_SCHEMA = "bench.build/1"
ARTIFACT_SCHEMA = "bench.artifact/1"
_HEX = re.compile(r"[0-9a-f]{12,}")
_KEY = re.compile(r"[a-z0-9][a-z0-9.-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ArtifactError(RuntimeError):
    """A build or model record exists but is malformed or does not match what was asked for."""


class ArtifactMissing(ArtifactError):
    """No record: the message says which command creates it."""


def _cache() -> Path:
    configured = os.environ.get("BENCH_CACHE")
    return Path(configured).expanduser() if configured else Path.home() / ".cache" / "bench"


def build_root() -> Path:
    configured = os.environ.get("BENCH_BUILD_ROOT")
    return Path(configured).expanduser() if configured else _cache() / "builds"


def model_root() -> Path:
    configured = os.environ.get("BENCH_MODEL_ROOT")
    return Path(configured).expanduser() if configured else _cache() / "models"


def _key(value: str, what: str) -> str:
    if not _KEY.fullmatch(value):
        raise ArtifactError(f"invalid {what} {value!r}")
    return value


def build_key(engine: EngineConfig) -> str:
    """12 hex characters of the image digest (`sha256:` stripped), else of the pinned commit."""
    commit = engine.pin.commit
    digest = (engine.pin.image_digest or "").removeprefix("sha256:")
    for candidate in (digest, commit):
        if candidate and _HEX.fullmatch(candidate):
            return candidate[:12]
    raise ArtifactError(f"engine {engine.key!r} pins neither a commit nor an image digest")


def build_dir(engine: EngineConfig, root: Path | None = None) -> Path:
    return (root or build_root()) / _key(engine.key, "engine key") / build_key(engine)


def model_dir(model_key: str, checkpoint: str, family: str, root: Path | None = None) -> Path:
    return (
        (root or model_root())
        / _key(model_key, "model key")
        / _key(checkpoint, "checkpoint")
        / _key(family, "engine family")
    )


def _read(path: Path, missing: str) -> dict[str, Any]:
    if not path.is_file():
        raise ArtifactMissing(f"{path} not found: {missing}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ArtifactError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ArtifactError(f"{path}: expected a JSON object")
    return data


def _files(data: dict[str, Any], field: str, path: Path) -> dict[str, dict[str, Any]]:
    entries = data.get(field)
    if not isinstance(entries, dict) or not entries:
        raise ArtifactError(f"{path}: `{field}` must be a non-empty object")
    for name, entry in entries.items():
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("path"), str)
            or Path(entry["path"]).is_absolute()
            or ".." in Path(entry["path"]).parts
            or not _SHA256.fullmatch(str(entry.get("sha256")))
        ):
            raise ArtifactError(f"{path}: `{field}.{name}` needs a relative `path` and a `sha256`")
    return entries


@dataclass(frozen=True, slots=True)
class Build:
    """A `build.json`: the §7.1 `engine.build` block plus the programs it produced."""

    directory: Path
    record: dict[str, Any]

    def program(self, name: str) -> tuple[Path, str]:
        """Absolute path and recorded sha256 of a program named in `driver.programs`."""
        entry = self.record["programs"].get(name)
        if entry is None:
            raise ArtifactError(f"{self.directory / BUILD_FILE}: no program {name!r}")
        return self.directory / entry["path"], entry["sha256"]


def load_build(engine: EngineConfig, root: Path | None = None) -> Build:
    directory = build_dir(engine, root)
    path = directory / BUILD_FILE
    data = _read(path, f"run `bench build {engine.key}`")
    if data.get("schema") != BUILD_SCHEMA:
        raise ArtifactError(f"{path}: schema is not {BUILD_SCHEMA!r}")
    if data.get("engine") != engine.key:
        raise ArtifactError(f"{path}: built for engine {data.get('engine')!r}, not {engine.key!r}")
    _files(data, "programs", path)
    return Build(directory, data)


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """An `artifact.json`: the §7.1 `checkpoint` block (with `files`) plus the model revision and
    tokenizer hash it was prepared from."""

    directory: Path
    record: dict[str, Any]

    def file(self, name: str) -> Path:
        entry = self.record["files"].get(name)
        if entry is None:
            raise ArtifactError(f"{self.directory / ARTIFACT_FILE}: no file {name!r}")
        return self.directory / entry["path"]


def load_model_artifact(
    model_key: str, checkpoint: str, family: str, root: Path | None = None
) -> ModelArtifact:
    directory = model_dir(model_key, checkpoint, family, root)
    path = directory / ARTIFACT_FILE
    data = _read(path, f"run `bench prepare {model_key} --checkpoint {checkpoint}`")
    if data.get("schema") != ARTIFACT_SCHEMA:
        raise ArtifactError(f"{path}: schema is not {ARTIFACT_SCHEMA!r}")
    for field, expected in (("model", model_key), ("class", checkpoint), ("family", family)):
        if data.get(field) != expected:
            raise ArtifactError(f"{path}: `{field}` is {data.get(field)!r}, not {expected!r}")
    _files(data, "files", path)
    return ModelArtifact(directory, data)
