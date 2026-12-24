"""Configuration schema 1.0: models, engines, workload suites, placements and campaigns.

Every file lives at `configs/<kind-dir>/<key>.yaml`, carries `schema_version: "1.0"` and `kind:
<kind>`, and its `key` equals the file stem. Unknown fields are rejected with their dotted path.
Facts that are not known are `null`; the loader records a warning for the ones that matter
(`*.warnings`) and logs it on the `bench.config` logger.

The schema is documented field by field in `docs/results-format.md` (provenance blocks) and in the
YAML files themselves. The legacy v2 loader is `bench.legacy_config` until its users are removed.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import yaml

SCHEMA_VERSION = "1.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
KIND_DIRS = {
    "model": "models",
    "engine": "engines",
    "workload": "workloads",
    "placement": "placements",
    "campaign": "campaigns",
}
CHECKPOINT_CLASSES = ("fp32", "q8")
# Families that load a model artifact (the per-family blocks of a model config).
ARTIFACT_FAMILIES = ("llamacpp", "vllm", "tinyllama")
# `fake` is the test engine of `bench.engines.fake`: it has no model artifact and no upstream.
ENGINE_FAMILIES = (*ARTIFACT_FAMILIES, "fake")
SHAPE_TAGS = ("prefill-heavy", "decode-heavy", "balanced", "depth", "long-prompt")
TIERS = ("hbm", "ddr", "hybrid")  # hybrid: HBM + DDR at once
THP_MODES = ("never",)  # ADR-048
HYBRID_POLICIES = ("interleave",)  # ADR-050; unset = the engine plans both tiers
TP_UNITS = ("socket", "domain")  # ADR-046: what one engine rank is, when a placement says so
CAMPAIGN_TIERS = ("pilot", "core", "full")
PERF_GROUPS = ("mem", "compute", "none")
KV_DTYPES = ("f32", "f16", "bf16")
THREAD_POLICIES = ("all-cores", "all-cores-but-one")
ARTIFACT_KINDS = ("gguf", "tinyllama-v3", "hf-snapshot")
CONTEXT_CAP_ALIGN = 128
ARCHITECTURE_FIELDS = (
    "layers",
    "hidden",
    "heads",
    "kv_heads",
    "head_dim",
    "intermediate",
    "vocab",
    "tied_embeddings",
    "max_position_embeddings",
)
# Keys never contain "_": it separates the parts of a cell id and a run id.
KEY_PATTERN = re.compile(r"^[a-z0-9][a-z0-9.-]*$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
# Environment variables an engine config may never set (brief §12 rule 4; ADR-004/007; ADR-012).
_FORBIDDEN_ENV = {
    "*": ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "ONEDNN_DEFAULT_FPMATH_MODE"),
    "vllm": ("OMP_PROC_BIND", "OMP_PLACES"),
}

log = logging.getLogger(__name__)
T = TypeVar("T")


class ConfigError(ValueError):
    """A configuration file is invalid. `path` is the dotted field path inside the file."""

    def __init__(self, source: str, path: str, message: str) -> None:
        self.source = source
        self.path = path
        super().__init__(f"{source}: {path or '<root>'}: {message}")


# --------------------------------------------------------------------------------------------------
# Strict field reading
# --------------------------------------------------------------------------------------------------

Check = Callable[[Any, str, str], T]


def _join(path: str, key: str | int) -> str:
    if isinstance(key, int):
        return f"{path}[{key}]"
    return f"{path}.{key}" if path else key


class _Fields:
    """A mapping read with a known field set; unknown fields fail first, with their full path."""

    def __init__(self, data: Any, path: str, source: str, allowed: Iterable[str]) -> None:
        if not isinstance(data, Mapping):
            raise ConfigError(source, path, "must be a mapping")
        for name in data:
            if not isinstance(name, str):
                raise ConfigError(source, path, f"field names must be strings, got {name!r}")
        unknown = sorted(set(data) - set(allowed))
        if unknown:
            raise ConfigError(source, _join(path, unknown[0]), "unknown field")
        self.data, self.path, self.source = data, path, source

    def at(self, key: str) -> str:
        return _join(self.path, key)

    def error(self, key: str, message: str) -> ConfigError:
        return ConfigError(self.source, self.at(key), message)

    def req(self, key: str, check: Check[T]) -> T:
        if key not in self.data:
            raise self.error(key, "missing required field")
        return check(self.data[key], self.source, self.at(key))

    def opt(self, key: str, check: Check[T], default: T) -> T:
        if key not in self.data:
            return default
        return check(self.data[key], self.source, self.at(key))

    def child(self, key: str, allowed: Iterable[str], *, required: bool = True) -> _Fields | None:
        if key not in self.data:
            if required:
                raise self.error(key, "missing required field")
            return None
        return _Fields(self.data[key], self.at(key), self.source, allowed)


def _str(value: Any, source: str, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(source, path, "must be a non-empty string")
    return value


def _key(value: Any, source: str, path: str) -> str:
    text = _str(value, source, path)
    if not KEY_PATTERN.match(text):
        raise ConfigError(
            source, path, f"must match {KEY_PATTERN.pattern} (lowercase, no '_'), got {text!r}"
        )
    return text


def _bool(value: Any, source: str, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(source, path, "must be true or false")
    return value


def _int(minimum: int) -> Check[int]:
    def check(value: Any, source: str, path: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ConfigError(source, path, f"must be an integer >= {minimum}")
        return value

    return check


def _number(lower: float, upper: float) -> Check[float]:
    def check(value: Any, source: str, path: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(source, path, "must be a number")
        number = float(value)
        if not math.isfinite(number) or not lower < number < upper:
            raise ConfigError(source, path, f"must be a number in ({lower}, {upper})")
        return number

    return check


def _enum(values: Iterable[Any]) -> Check[Any]:
    allowed = tuple(values)

    def check(value: Any, source: str, path: str) -> Any:
        # `True == 1` in Python: a boolean is never a valid enum member here.
        if isinstance(value, bool) or value not in allowed:
            raise ConfigError(
                source, path, f"must be one of {', '.join(map(str, allowed))}; got {value!r}"
            )
        return value

    return check


def _pattern(regex: re.Pattern[str], what: str) -> Check[str]:
    def check(value: Any, source: str, path: str) -> str:
        if not isinstance(value, str) or not regex.match(value):
            raise ConfigError(source, path, f"must be {what}")
        return value

    return check


def _nullable(check: Check[T]) -> Check[T | None]:
    def wrapped(value: Any, source: str, path: str) -> T | None:
        return None if value is None else check(value, source, path)

    return wrapped


def _list(check: Check[T], *, min_items: int = 0, unique: bool = False) -> Check[tuple[T, ...]]:
    def wrapped(value: Any, source: str, path: str) -> tuple[T, ...]:
        if not isinstance(value, list):
            raise ConfigError(source, path, "must be a list")
        if len(value) < min_items:
            raise ConfigError(source, path, f"must have at least {min_items} item(s)")
        items = tuple(check(item, source, _join(path, index)) for index, item in enumerate(value))
        if unique and len(set(items)) != len(items):
            raise ConfigError(source, path, "must not contain duplicates")
        return items

    return wrapped


def _str_map(value: Any, source: str, path: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ConfigError(source, path, "must be a mapping")
    result: dict[str, str] = {}
    for name, item in value.items():
        if not isinstance(name, str) or not name:
            raise ConfigError(source, path, f"keys must be non-empty strings, got {name!r}")
        if not isinstance(item, str):
            raise ConfigError(source, _join(path, name), "must be a string (quote numbers in YAML)")
        result[name] = item
    return result


def _plain(value: Any, source: str, path: str) -> Any:
    """Any plain YAML value (scalars, lists, string-keyed mappings); recorded verbatim later."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, list):
        return [_plain(item, source, _join(path, index)) for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        out = {}
        for name, item in value.items():
            if not isinstance(name, str):
                raise ConfigError(source, path, f"keys must be strings, got {name!r}")
            out[name] = _plain(item, source, _join(path, name))
        return out
    raise ConfigError(source, path, f"unsupported YAML value {value!r}")


def _notes(fields: _Fields) -> str | None:
    return fields.opt("notes", _nullable(_str), None)


def _warn(warnings: list[str], source: str, message: str) -> None:
    warnings.append(message)
    log.warning("%s: %s", source, message)


# --------------------------------------------------------------------------------------------------
# Kinds
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Fact:
    """One architecture fact with its source (a URL, a file and line, or "derived: <rule>")."""

    value: int | bool | None
    source: str


@dataclass(frozen=True, slots=True)
class TokenizerRef:
    hf_id: str
    revision: str | None


@dataclass(frozen=True, slots=True)
class Artifact:
    """What one engine family loads for one checkpoint class. Field meanings: brief §2.2, ADR-008,
    ADR-010."""

    family: str
    artifact: str
    weight_format: str
    group_size: int | None
    scale_dtype: str | None
    scale_storage_dtype: str | None
    activation_format: str | None
    lm_head_format: str | None
    embedding_format: str | None
    source_repo: str
    source_revision: str | None
    base_revision: str | None
    derived_by: str | None
    notes: str | None

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}


@dataclass(frozen=True, slots=True)
class ModelConfig:
    key: str
    hf_id: str
    revision: str | None
    mirror_of: str | None
    tokenizer: TokenizerRef
    architecture: dict[str, Fact]
    checkpoints: dict[str, dict[str, Artifact]]
    notes: str | None
    source_path: Path
    warnings: tuple[str, ...]

    def fact(self, name: str) -> int | bool | None:
        return self.architecture[name].value

    def artifact(self, checkpoint: str, family: str) -> Artifact:
        try:
            return self.checkpoints[checkpoint][family]
        except KeyError:
            raise ConfigError(
                str(self.source_path),
                f"checkpoints.{checkpoint}.{family}",
                "no artifact for this engine family",
            ) from None


@dataclass(frozen=True, slots=True)
class Pin:
    """ADR-002: what exactly is built or pulled. `commit` or `image_digest` must be set."""

    repo: str
    ref: str
    commit: str | None
    image: str | None
    image_digest: str | None
    source: str


@dataclass(frozen=True, slots=True)
class DriverRef:
    """The driver program (`drivers/README.md`) and its source. `programs` maps checkpoint class ->
    program name."""

    source: str
    programs: dict[str, str]


@dataclass(frozen=True, slots=True)
class EngineConfig:
    key: str
    family: str
    variant: str
    patched: bool
    patches: tuple[str, ...]
    pin: Pin
    driver: DriverRef
    settings: dict[str, Any]
    env: dict[str, str]
    notes: str | None
    source_path: Path
    warnings: tuple[str, ...]

    def kv_dtype(self, checkpoint: str) -> str:
        return self.settings["kv_dtype"][checkpoint]

    def describe(self) -> dict[str, Any]:
        """Provenance block for run.yaml (`engine` section, without build facts)."""
        return {
            "key": self.key,
            "family": self.family,
            "variant": self.variant,
            "patched": self.patched,
            "patches": list(self.patches),
            "pin": {name: getattr(self.pin, name) for name in Pin.__slots__},
            "driver": {"source": self.driver.source, "programs": dict(self.driver.programs)},
            "settings": _plain(self.settings, "", ""),
            "env": dict(self.env),
        }


def context_cap(input_tokens: int, output_tokens: int) -> int:
    """ADR-015: the context cap of a shape, `ceil128(input + output)`, identical for every
    engine."""
    total = input_tokens + output_tokens
    return -(-total // CONTEXT_CAP_ALIGN) * CONTEXT_CAP_ALIGN


@dataclass(frozen=True, slots=True)
class Shape:
    id: str
    input_tokens: int
    output_tokens: int
    tag: str
    source: str
    optional: bool
    notes: str | None

    @property
    def context_cap(self) -> int:
        return context_cap(self.input_tokens, self.output_tokens)

    @property
    def depth(self) -> int | None:
        """ADR-014: for `depth` shapes the depth is the prompt length."""
        return self.input_tokens if self.tag == "depth" else None

    @property
    def label(self) -> str:
        return f"{self.input_tokens}x{self.output_tokens}"


@dataclass(frozen=True, slots=True)
class ManifestRef:
    """Token-ID manifest stream of a suite (ADR-015, ADR-023). `stream` names a directory under
    `configs/workloads/manifests/`; the manifest of a model is found through that stream's
    `index.json` (see `bench.workloads.resolve`). `None` means no stream is assigned."""

    stream: str | None


@dataclass(frozen=True, slots=True)
class WorkloadSuite:
    key: str
    description: str
    manifest: ManifestRef
    shapes: tuple[Shape, ...]
    notes: str | None
    source_path: Path
    warnings: tuple[str, ...]

    def shape(self, shape_id: str) -> Shape:
        for shape in self.shapes:
            if shape.id == shape_id:
                return shape
        raise ConfigError(str(self.source_path), "shapes", f"no shape with id {shape_id!r}")

    def select(self, shape_ids: Iterable[str] | None = None) -> tuple[Shape, ...]:
        """The named shapes, or every non-optional shape when `shape_ids` is None."""
        if shape_ids is None:
            return tuple(shape for shape in self.shapes if not shape.optional)
        return tuple(self.shape(shape_id) for shape_id in shape_ids)


@dataclass(frozen=True, slots=True)
class PlacementConfig:
    """A placement treatment. WP-1.3 (`bench.placement`) resolves it into a
    `bench.types.ResolvedPlacement`."""

    key: str
    tier: str
    sockets: int
    socket: int | None
    notes: str | None
    source_path: Path
    #: Physical cores kept per socket (the first N in ascending CPU id); `None` = all of them.
    cores_per_socket: int | None = None
    #: ADR-046: the rank unit (`socket` or `domain`) and, for `domain`, the memory domains used per
    #: socket; `None` = not set, the placement resolves as before.
    tp_unit: str | None = None
    domains_per_socket: int | None = None
    #: ADR-046: the CPU node count per socket the node must have (Quadrant: one, SNC4: four);
    #: `None` = any.
    snc_per_socket: int | None = None
    #: ADR-048: cores of every CPU node (a socket on Quadrant, a memory domain on SNC4) left free.
    reserve_cores_per_domain: int = 0
    #: ADR-048: `never` = transparent huge pages disabled for the engine; `None` = as the node.
    thp: str | None = None
    #: ADR-050, `tier: hybrid` only: `interleave` = pages round-robin over HBM and DDR (llama.cpp,
    #: vLLM); `None` = the engine plans both tiers (TinyLlama.c).
    hybrid_policy: str | None = None


@dataclass(frozen=True, slots=True)
class Protocol:
    """Measurement protocol (brief §4.2, ADR-013, ADR-016). Defaults are the accepted ADR values."""

    warmup_requests: int = 1
    measured_requests: int = 6
    prewarm_seconds: int = 30
    perf_interval_ms: int = 200
    perf_cycle: tuple[str, ...] = ("mem", "compute", "none")
    cv_threshold: float = 0.05
    #: Share of the run's memory on the requested tier below which `placement_match` fails
    #: (brief §4.6, ADR-038), in (0, 1]. `None` (the default) = no sourced value yet: the check is
    #: `skipped` with `placement_threshold_unset`. Never invented (brief §12 rule 1).
    placement_threshold: float | None = None

    def perf_group(self, request_index: int) -> str | None:
        """Perf group of request `request_index` (0-based over warm-up + measured). Warm-ups have
        none (`None`)."""
        if request_index < self.warmup_requests:
            return None
        return self.perf_cycle[(request_index - self.warmup_requests) % len(self.perf_cycle)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "warmup_requests": self.warmup_requests,
            "measured_requests": self.measured_requests,
            "prewarm_seconds": self.prewarm_seconds,
            "perf_interval_ms": self.perf_interval_ms,
            "perf_cycle": list(self.perf_cycle),
            "cv_threshold": self.cv_threshold,
            "placement_threshold": self.placement_threshold,
        }


@dataclass(frozen=True, slots=True)
class SuiteSelection:
    suite: str
    shapes: tuple[str, ...] | None


@dataclass(frozen=True, slots=True)
class MatrixBlock:
    """One cross product: engines x models x checkpoints x placements x (suite, shapes)."""

    engines: tuple[str, ...]
    models: tuple[str, ...]
    checkpoints: tuple[str, ...]
    placements: tuple[str, ...]
    suites: tuple[SuiteSelection, ...]


@dataclass(frozen=True, slots=True)
class CampaignConfig:
    key: str
    tier: str
    matrix: tuple[MatrixBlock, ...]
    protocol: Protocol
    notes: str | None
    source_path: Path
    warnings: tuple[str, ...]


ConfigObject = ModelConfig | EngineConfig | WorkloadSuite | PlacementConfig | CampaignConfig


# --------------------------------------------------------------------------------------------------
# Parsers
# --------------------------------------------------------------------------------------------------

_HEADER = ("schema_version", "kind", "key", "notes")


def _header(fields: _Fields, kind: str, stem: str) -> str:
    version = fields.req("schema_version", lambda v, s, p: v)
    if version != SCHEMA_VERSION:
        raise fields.error(
            "schema_version", f'must be the string "{SCHEMA_VERSION}", got {version!r}'
        )
    fields.req("kind", _enum((kind,)))
    key = fields.req("key", _key)
    if key != stem:
        raise fields.error("key", f"must equal the file name stem {stem!r}, got {key!r}")
    return key


def _fact(value: Any, source: str, path: str, *, boolean: bool) -> Fact:
    fields = _Fields(value, path, source, ("value", "source"))
    check: Check[Any] = _bool if boolean else _int(1)
    return Fact(value=fields.req("value", _nullable(check)), source=fields.req("source", _str))


_ARTIFACT_FIELDS = (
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


def _artifact(
    fields: _Fields, family: str, model_hf_id: str, model_revision: str | None, warnings: list[str]
) -> Artifact:
    nullable_str = _nullable(_str)
    artifact = Artifact(
        family=family,
        artifact=fields.req("artifact", _enum(ARTIFACT_KINDS)),
        weight_format=fields.req("weight_format", _str),
        group_size=fields.req("group_size", _nullable(_int(1))),
        scale_dtype=fields.req("scale_dtype", nullable_str),
        scale_storage_dtype=fields.opt("scale_storage_dtype", nullable_str, None),
        activation_format=fields.req("activation_format", nullable_str),
        lm_head_format=fields.req("lm_head_format", nullable_str),
        embedding_format=fields.opt("embedding_format", nullable_str, None),
        source_repo=fields.req("source_repo", _str),
        source_revision=fields.req("source_revision", nullable_str),
        base_revision=fields.opt("base_revision", nullable_str, None),
        derived_by=fields.opt("derived_by", nullable_str, None),
        notes=_notes(fields),
    )
    if artifact.source_repo == model_hf_id:
        # Derived from the model's own snapshot: same revision, no separate base.
        if artifact.source_revision != model_revision:
            raise fields.error(
                "source_revision", f"must equal the model revision {model_revision!r}"
            )
        if artifact.base_revision is not None:
            raise fields.error(
                "base_revision", "only for artifacts from another repository (ADR-008)"
            )
    else:
        if "base_revision" not in fields.data:
            raise fields.error(
                "base_revision",
                "required when source_repo differs from the model's hf_id (ADR-008); "
                "use `unstated` if unknown",
            )
        if artifact.source_revision is None:
            _warn(warnings, fields.source, f"{fields.path}.source_revision is null: not pinned yet")
    return artifact


def _parse_model(fields: _Fields, stem: str) -> ModelConfig:
    key = _header(fields, "model", stem)
    warnings: list[str] = []
    hf_id = fields.req("hf_id", _str)
    revision = fields.req("revision", _nullable(_str))
    if revision is None:
        _warn(
            warnings,
            fields.source,
            "revision is null: resolved at the first `bench prepare` and recorded (ADR-008)",
        )
    tok = fields.child("tokenizer", ("hf_id", "revision"))
    assert tok is not None
    tokenizer = TokenizerRef(
        hf_id=tok.req("hf_id", _str), revision=tok.req("revision", _nullable(_str))
    )
    arch_fields = fields.child("architecture", ARCHITECTURE_FIELDS)
    assert arch_fields is not None
    architecture = {
        name: arch_fields.req(
            name, lambda v, s, p, n=name: _fact(v, s, p, boolean=(n == "tied_embeddings"))
        )
        for name in ARCHITECTURE_FIELDS
    }
    for name, fact in architecture.items():
        if fact.value is None:
            _warn(warnings, fields.source, f"architecture.{name} is null: not known")
    ck = fields.child("checkpoints", CHECKPOINT_CLASSES)
    assert ck is not None
    checkpoints: dict[str, dict[str, Artifact]] = {}
    for checkpoint in CHECKPOINT_CLASSES:
        per_class = ck.child(checkpoint, ARTIFACT_FAMILIES)
        assert per_class is not None
        checkpoints[checkpoint] = {}
        for family in ARTIFACT_FAMILIES:
            art = per_class.child(family, _ARTIFACT_FIELDS)
            assert art is not None
            checkpoints[checkpoint][family] = _artifact(art, family, hf_id, revision, warnings)
    return ModelConfig(
        key=key,
        hf_id=hf_id,
        revision=revision,
        mirror_of=fields.opt("mirror_of", _nullable(_str), None),
        tokenizer=tokenizer,
        architecture=architecture,
        checkpoints=checkpoints,
        notes=_notes(fields),
        source_path=Path(fields.source),
        warnings=tuple(warnings),
    )


def _kv_policy(family: str) -> Check[dict[str, str]]:
    def check(value: Any, source: str, path: str) -> dict[str, str]:
        fields = _Fields(value, path, source, CHECKPOINT_CLASSES)
        policy = {name: fields.req(name, _enum(KV_DTYPES)) for name in CHECKPOINT_CLASSES}
        # ADR-009: FP32 cells use F32 KV in every engine; TinyLlama.c has F32 and BF16 (ADR-049).
        if policy["fp32"] != "f32":
            raise ConfigError(
                source, _join(path, "fp32"), "must be f32 (ADR-009: matched F32 KV in FP32 cells)"
            )
        if family == "tinyllama" and policy["q8"] not in ("f32", "bf16"):
            raise ConfigError(
                source, _join(path, "q8"), "must be f32 or bf16 (TinyLlama.c's KV caches, ADR-049)"
            )
        return policy

    return check


def _const(expected: Any, why: str) -> Check[Any]:
    def check(value: Any, source: str, path: str) -> Any:
        if value != expected or type(value) is not type(expected):
            raise ConfigError(source, path, f"must be {expected!r} ({why})")
        return value

    return check


def _vllm_dtype(value: Any, source: str, path: str) -> dict[str, str]:
    fields = _Fields(value, path, source, CHECKPOINT_CLASSES)
    dtypes = {
        name: fields.req(name, _enum(("float32", "bfloat16", "auto")))
        for name in CHECKPOINT_CLASSES
    }
    if dtypes["fp32"] != "float32":
        raise ConfigError(source, _join(path, "fp32"), "must be float32 (ADR-009)")
    return dtypes


# Known settings per family. Known keys are type-checked; unknown keys are kept verbatim and
# reported as warnings.
_COMMON_SETTINGS: dict[str, tuple[bool, Callable[[str], Check[Any]]]] = {
    "kv_dtype": (True, _kv_policy),
    "prefill_batch": (True, lambda family: _nullable(_int(1))),
    "thread_policy": (True, lambda family: _enum(THREAD_POLICIES)),
}
_FAMILY_SETTINGS: dict[str, dict[str, tuple[bool, Check[Any]]]] = {
    "llamacpp": {
        "flash_attention": (True, _enum(("on", "off", "auto"))),
        "load_mode": (True, _enum(("auto", "none", "mmap", "mlock", "mmap+mlock", "dio"))),
        "prefill_ubatch": (True, _nullable(_int(1))),
        "repack": (True, _bool),
    },
    "vllm": {
        "mode": (True, _enum(("in-process", "server"))),
        "dtype": (True, _vllm_dtype),
        "prefix_caching": (True, _const(False, "brief §4.1: prefix caching off")),
        "max_num_seqs": (True, _const(1, "brief §4.1: one request in flight")),
        "kv_cache_bytes": (True, _nullable(_int(1))),
        "tensor_parallel": (True, _enum(("one-rank-per-socket",))),
    },
    "tinyllama": {
        "kernels": (True, _enum(("auto", "scalar", "avx512", "amx"))),
        "placement_strict": (True, _bool),
        # ADR-046: the pin knows LLAMA_TP_UNIT and LLAMA_DOMAINS_PER_SOCKET; absent = it does not
        "tp_unit_knobs": (False, _bool),
        # ADR-049, Q8 cells only; absent or null = the engine's default, nothing set or checked
        "q8_decode": (False, _nullable(_enum(("rows", "packed")))),
        # ADR-051: `split` needs q8_decode packed (`TinyLlamaEngine.refusal`)
        "hybrid_packed": (False, _nullable(_enum(("hbm", "ddr", "split")))),
        "hybrid_weights_hbm_layers": (False, _nullable(_int(0))),
    },
    "fake": {},
}


def _settings(
    value: Any, source: str, path: str, family: str, warnings: list[str]
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(source, path, "must be a mapping")
    known: dict[str, tuple[bool, Check[Any]]] = {
        name: (required, factory(family)) for name, (required, factory) in _COMMON_SETTINGS.items()
    }
    known.update(_FAMILY_SETTINGS[family])
    result: dict[str, Any] = {}
    for name, (required, check) in known.items():
        if name not in value:
            if required:
                raise ConfigError(
                    source, _join(path, name), f"missing required setting for {family}"
                )
            continue
        result[name] = check(value[name], source, _join(path, name))
    for name in value:
        if name not in known:
            result[name] = _plain(value[name], source, _join(path, name))
            _warn(
                warnings,
                source,
                f"{_join(path, name)} is not a known {family} setting: recorded unchecked",
            )
    return result


def _parse_pin(fields: _Fields, family: str) -> Pin:
    """The `pin` block: its own fields, or `{same_as: <engine key>}`, which takes the pin of that
    config (same directory, same family), so engines built from one upstream commit name it once.
    `run.yaml` records the resolved pin either way. A chain of references is refused."""
    raw = fields.data.get("pin")
    if isinstance(raw, Mapping) and "same_as" in raw:
        ref = fields.child("pin", ("same_as",))
        assert ref is not None
        key = ref.req("same_as", _key)
        path = Path(fields.source).with_name(f"{key}.yaml")
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ref.error("same_as", f"cannot read engine config {key!r}: {exc}") from exc
        other = data.get("pin") if isinstance(data, Mapping) else None
        if not isinstance(other, Mapping) or "same_as" in other:
            raise ref.error("same_as", f"engine config {key!r} has no pin of its own")
        if data.get("family") != family:
            raise ref.error("same_as", f"engine config {key!r} is not of family {family!r}")
        return _parse_pin(_Fields({"pin": other}, "", str(path), ("pin",)), family)
    pin_fields = fields.child("pin", ("repo", "ref", "commit", "image", "image_digest", "source"))
    assert pin_fields is not None
    pin = Pin(
        repo=pin_fields.req("repo", _str),
        ref=pin_fields.req("ref", _str),
        commit=pin_fields.req(
            "commit", _nullable(_pattern(_COMMIT, "a 40-character lowercase commit hash"))
        ),
        image=pin_fields.req("image", _nullable(_str)),
        image_digest=pin_fields.req(
            "image_digest", _nullable(_pattern(_DIGEST, "sha256:<64 hex>"))
        ),
        source=pin_fields.req("source", _str),
    )
    if pin.commit is None and pin.image_digest is None:
        raise pin_fields.error("commit", "commit or image_digest must be set (ADR-002)")
    if (pin.image is None) != (pin.image_digest is None):
        raise pin_fields.error("image_digest", "image and image_digest are set together")
    return pin


def _parse_engine(fields: _Fields, stem: str) -> EngineConfig:
    key = _header(fields, "engine", stem)
    warnings: list[str] = []
    family = fields.req("family", _enum(ENGINE_FAMILIES))
    variant = fields.req("variant", _key)
    patched = fields.req("patched", _bool)
    patches = fields.req("patches", _list(_str, unique=True))
    if patched != bool(patches):
        raise fields.error("patches", "must be non-empty exactly when patched is true")
    # ADR-007: a patched variant is never `stock`. An unpatched one is `stock` or a labelled tuned
    # variant (a different setting of the same engine, brief §12 rule 3: e.g. `hybrid-rows`).
    if patched and variant == "stock":
        raise fields.error("variant", "must not be `stock` when patched is true (ADR-007)")
    pin = _parse_pin(fields, family)
    drv = fields.child("driver", ("source", "programs"))
    assert drv is not None
    prog = drv.child("programs", CHECKPOINT_CLASSES)
    assert prog is not None
    driver = DriverRef(
        source=drv.req("source", _str),
        programs={name: prog.req(name, _str) for name in CHECKPOINT_CLASSES},
    )
    settings = fields.req("settings", lambda v, s, p: _settings(v, s, p, family, warnings))
    env = fields.req("env", _str_map)
    for name in _FORBIDDEN_ENV["*"] + _FORBIDDEN_ENV.get(family, ()):
        if name in env:
            raise ConfigError(fields.source, f"env.{name}", "must not be set in an engine config")
    return EngineConfig(
        key=key,
        family=family,
        variant=variant,
        patched=patched,
        patches=patches,
        pin=pin,
        driver=driver,
        settings=settings,
        env=env,
        notes=_notes(fields),
        source_path=Path(fields.source),
        warnings=tuple(warnings),
    )


def _shape(value: Any, source: str, path: str) -> Shape:
    fields = _Fields(
        value,
        path,
        source,
        (
            "id",
            "input_tokens",
            "output_tokens",
            "tag",
            "source",
            "optional",
            "notes",
            "context_cap",
        ),
    )
    if "context_cap" in fields.data:
        raise fields.error(
            "context_cap", "is computed as ceil128(input + output) (ADR-015), never written"
        )
    return Shape(
        id=fields.req("id", _key),
        input_tokens=fields.req("input_tokens", _int(1)),
        output_tokens=fields.req("output_tokens", _int(1)),
        tag=fields.req("tag", _enum(SHAPE_TAGS)),
        source=fields.req("source", _str),
        optional=fields.opt("optional", _bool, False),
        notes=_notes(fields),
    )


def _stream_is_built(manifests_dir: Path, stream: str) -> bool:
    """True when the stream's `index.json` names at least one manifest file that exists."""
    stream_dir = manifests_dir / stream
    try:
        index = json.loads((stream_dir / "index.json").read_text(encoding="utf-8"))
        models = index["models"].values()
        return any(
            isinstance(entry.get("manifest"), str) and (stream_dir / entry["manifest"]).is_file()
            for entry in models
        )
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return False


def _parse_workload(fields: _Fields, stem: str) -> WorkloadSuite:
    key = _header(fields, "workload", stem)
    warnings: list[str] = []
    man = fields.child("manifest", ("stream",))
    assert man is not None
    manifest = ManifestRef(stream=man.req("stream", _nullable(_key)))
    if manifest.stream is None:
        _warn(warnings, fields.source, "manifest stream is null: no token-ID manifest assigned")
    elif not _stream_is_built(Path(fields.source).parent / "manifests", manifest.stream):
        _warn(
            warnings,
            fields.source,
            f"manifest stream {manifest.stream!r} is not built (no model resolves to a manifest "
            "file): token-ID manifest not available",
        )
    shapes = fields.req("shapes", _list(_shape, min_items=1))
    seen_ids: set[str] = set()
    seen_lengths: set[tuple[int, int]] = set()
    for index, shape in enumerate(shapes):
        if shape.id in seen_ids:
            raise ConfigError(
                fields.source, f"shapes[{index}].id", f"duplicate shape id {shape.id!r}"
            )
        if (shape.input_tokens, shape.output_tokens) in seen_lengths:
            raise ConfigError(
                fields.source,
                f"shapes[{index}]",
                f"duplicate shape {shape.label} (run ids collide)",
            )
        seen_ids.add(shape.id)
        seen_lengths.add((shape.input_tokens, shape.output_tokens))
    return WorkloadSuite(
        key=key,
        description=fields.req("description", _str),
        manifest=manifest,
        shapes=shapes,
        notes=_notes(fields),
        source_path=Path(fields.source),
        warnings=tuple(warnings),
    )


def _parse_placement(fields: _Fields, stem: str) -> PlacementConfig:
    key = _header(fields, "placement", stem)
    sockets = fields.req("sockets", _enum((1, 2)))
    socket = fields.opt("socket", _int(0), None)
    if sockets == 2 and socket is not None:
        raise fields.error("socket", "only valid with sockets: 1")
    if sockets == 1 and socket is None:
        socket = 0
    cores = fields.opt("cores_per_socket", _int(1), None)
    tp_unit = fields.opt("tp_unit", _enum(TP_UNITS), None)
    domains = fields.opt("domains_per_socket", _int(1), None)
    snc = fields.opt("snc_per_socket", _int(1), None)
    if tp_unit == "domain" and domains is None:
        raise fields.error("domains_per_socket", "required with tp_unit: domain (ADR-046)")
    if domains is not None and tp_unit != "domain":
        raise fields.error("domains_per_socket", "only valid with tp_unit: domain (ADR-046)")
    if tp_unit is not None and cores is not None:
        raise fields.error("cores_per_socket", "not valid together with tp_unit (ADR-046)")
    reserve = fields.opt("reserve_cores_per_domain", _int(1), 0)
    if reserve and cores is not None:
        raise fields.error("reserve_cores_per_domain", "not valid with cores_per_socket (ADR-048)")
    if domains is not None and snc is not None and domains > snc:
        raise fields.error(
            "domains_per_socket", f"{domains} domains per socket on a node with {snc} (ADR-046)"
        )
    tier = fields.req("tier", _enum(TIERS))
    hybrid_policy = fields.opt("hybrid_policy", _enum(HYBRID_POLICIES), None)
    if hybrid_policy is not None and tier != "hybrid":
        raise fields.error("hybrid_policy", "only valid with tier: hybrid (ADR-050)")
    return PlacementConfig(
        key=key,
        tier=tier,
        sockets=sockets,
        socket=socket,
        notes=_notes(fields),
        source_path=Path(fields.source),
        cores_per_socket=cores,
        tp_unit=tp_unit,
        domains_per_socket=domains,
        snc_per_socket=snc,
        reserve_cores_per_domain=reserve,
        thp=fields.opt("thp", _enum(THP_MODES), None),
        hybrid_policy=hybrid_policy,
    )


def _share(value: Any, source: str, path: str) -> float | None:
    """A share in (0, 1], or null (`placement_threshold`)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(source, path, "must be a number in (0, 1] or null")
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number <= 1.0:
        raise ConfigError(source, path, "must be a number in (0, 1] or null")
    return number


def _protocol(value: Any, source: str, path: str) -> Protocol:
    names = (
        "warmup_requests",
        "measured_requests",
        "prewarm_seconds",
        "perf_interval_ms",
        "perf_cycle",
        "cv_threshold",
        "placement_threshold",
    )
    fields = _Fields(value, path, source, names)
    return Protocol(
        warmup_requests=fields.req("warmup_requests", _int(0)),
        measured_requests=fields.req("measured_requests", _int(1)),
        prewarm_seconds=fields.req("prewarm_seconds", _int(0)),
        perf_interval_ms=fields.req("perf_interval_ms", _int(1)),
        perf_cycle=fields.req("perf_cycle", _list(_enum(PERF_GROUPS), min_items=1)),
        cv_threshold=fields.req("cv_threshold", _number(0.0, 1.0)),
        placement_threshold=fields.opt("placement_threshold", _share, None),
    )


def _suite_selection(value: Any, source: str, path: str) -> SuiteSelection:
    fields = _Fields(value, path, source, ("suite", "shapes"))
    return SuiteSelection(
        suite=fields.req("suite", _key),
        shapes=fields.opt("shapes", _nullable(_list(_key, min_items=1, unique=True)), None),
    )


def _matrix_block(value: Any, source: str, path: str) -> MatrixBlock:
    fields = _Fields(
        value, path, source, ("engines", "models", "checkpoints", "placements", "suites")
    )
    keys = _list(_key, min_items=1, unique=True)
    return MatrixBlock(
        engines=fields.req("engines", keys),
        models=fields.req("models", keys),
        checkpoints=fields.req(
            "checkpoints", _list(_enum(CHECKPOINT_CLASSES), min_items=1, unique=True)
        ),
        placements=fields.req("placements", keys),
        suites=fields.req("suites", _list(_suite_selection, min_items=1)),
    )


def _parse_campaign(fields: _Fields, stem: str) -> CampaignConfig:
    key = _header(fields, "campaign", stem)
    warnings: list[str] = []
    protocol = fields.req("protocol", _protocol)
    if protocol.prewarm_seconds < 30:
        _warn(warnings, fields.source, "protocol.prewarm_seconds < 30: below the ADR-013 minimum")
    return CampaignConfig(
        key=key,
        tier=fields.req("tier", _enum(CAMPAIGN_TIERS)),
        matrix=fields.req("matrix", _list(_matrix_block, min_items=1)),
        protocol=protocol,
        notes=_notes(fields),
        source_path=Path(fields.source),
        warnings=tuple(warnings),
    )


_KIND_FIELDS: dict[str, tuple[tuple[str, ...], Callable[[_Fields, str], Any]]] = {
    "model": (
        _HEADER + ("hf_id", "revision", "mirror_of", "tokenizer", "architecture", "checkpoints"),
        _parse_model,
    ),
    "engine": (
        _HEADER + ("family", "variant", "patched", "patches", "pin", "driver", "settings", "env"),
        _parse_engine,
    ),
    "workload": (_HEADER + ("description", "manifest", "shapes"), _parse_workload),
    "placement": (
        _HEADER
        + (
            "tier",
            "sockets",
            "socket",
            "cores_per_socket",
            "reserve_cores_per_domain",
            "thp",
            "tp_unit",
            "domains_per_socket",
            "snc_per_socket",
            "hybrid_policy",
        ),
        _parse_placement,
    ),
    "campaign": (_HEADER + ("tier", "matrix", "protocol"), _parse_campaign),
}


# --------------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------------


def config_path(kind: str, key: str, root: Path | None = None) -> Path:
    if kind not in KIND_DIRS:
        raise ValueError(f"unknown config kind {kind!r}; expected one of {', '.join(KIND_DIRS)}")
    return (root or REPO_ROOT) / "configs" / KIND_DIRS[kind] / f"{key}.yaml"


def _is_path(ref: str | Path) -> bool:
    text = str(ref)
    return isinstance(ref, Path) or "/" in text or text.endswith((".yaml", ".yml"))


def load_config(kind: str | None, ref: str | Path, root: Path | None = None) -> Any:
    """Load a config by key (`configs/<kind-dir>/<key>.yaml`) or by path. With `kind=None`, `ref`
    must be a path and the file's own `kind` decides the parser."""
    if _is_path(ref):
        path = Path(ref).expanduser()
    elif kind is None:
        raise ValueError("a key needs a kind; pass a path to load a file of any kind")
    else:
        path = config_path(kind, str(ref), root)
    source = str(path)
    if not path.is_file():
        raise ConfigError(source, "", "file not found")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(source, "", f"cannot read YAML: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ConfigError(source, "", "must be a mapping")
    file_kind = data.get("kind")
    if kind is None:
        if file_kind not in _KIND_FIELDS:
            raise ConfigError(
                source, "kind", f"must be one of {', '.join(_KIND_FIELDS)}; got {file_kind!r}"
            )
        kind = file_kind
    allowed, parser = _KIND_FIELDS[kind]
    return parser(_Fields(data, "", source, allowed), path.stem)


def load_model(ref: str | Path, root: Path | None = None) -> ModelConfig:
    return load_config("model", ref, root)


def load_engine(ref: str | Path, root: Path | None = None) -> EngineConfig:
    return load_config("engine", ref, root)


def load_workload(ref: str | Path, root: Path | None = None) -> WorkloadSuite:
    return load_config("workload", ref, root)


def load_placement(ref: str | Path, root: Path | None = None) -> PlacementConfig:
    return load_config("placement", ref, root)


def load_campaign(ref: str | Path, root: Path | None = None) -> CampaignConfig:
    return load_config("campaign", ref, root)


def config_keys(kind: str, root: Path | None = None) -> list[str]:
    """Keys of every schema-1.0 file of a kind. File names that are not valid keys (the legacy v2
    files such as `configs/models/llama32_1b.yaml`) are skipped."""
    directory = config_path(kind, "x", root).parent
    return sorted(path.stem for path in directory.glob("*.yaml") if KEY_PATTERN.match(path.stem))


# --------------------------------------------------------------------------------------------------
# Cells and run ids
# --------------------------------------------------------------------------------------------------

RUN_ID_PATTERN = re.compile(
    r"^(?P<engine>[a-z0-9][a-z0-9.-]*)_(?P<model>[a-z0-9][a-z0-9.-]*)_(?P<checkpoint>fp32|q8)"
    r"_(?P<placement>[a-z0-9][a-z0-9.-]*)_(?P<suite>[a-z0-9][a-z0-9.-]*)-(?P<input>[0-9]+)x(?P<output>[0-9]+)"
    r"_(?P<timestamp>[0-9]{8}T[0-9]{6}Z)(?:-(?P<suffix>[2-9]|[1-9][0-9]+))?$"
)


@dataclass(frozen=True, slots=True)
class Cell:
    """One point of the matrix: (engine, model, checkpoint class, placement, suite, shape)."""

    engine: str
    model: str
    checkpoint: str
    placement: str
    suite: str
    shape_id: str
    input_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        for name in ("engine", "model", "placement", "suite", "shape_id"):
            if not KEY_PATTERN.match(getattr(self, name)):
                raise ValueError(
                    f"{name} {getattr(self, name)!r} is not a valid key ({KEY_PATTERN.pattern})"
                )
        if self.checkpoint not in CHECKPOINT_CLASSES:
            raise ValueError(
                f"checkpoint must be one of {CHECKPOINT_CLASSES}, got {self.checkpoint!r}"
            )
        for name in ("input_tokens", "output_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")

    @property
    def context_cap(self) -> int:
        return context_cap(self.input_tokens, self.output_tokens)

    @property
    def cell_id(self) -> str:
        """Deterministic id: `<engine>_<model>_<ckpt>_<placement>_<suite>-<in>x<out>` (the run id
        without time)."""
        return (
            f"{self.engine}_{self.model}_{self.checkpoint}_{self.placement}"
            f"_{self.suite}-{self.input_tokens}x{self.output_tokens}"
        )

    @property
    def amx_expected(self) -> dict[str, bool]:
        """ADR-012: AMX is expected only in Q8 prefill; never in decode; never in FP32 cells."""
        return {"prefill": self.checkpoint == "q8", "decode": False}

    def run_id(self, started: datetime) -> str:
        """Brief §7 run id. `started` must be timezone-aware; it is converted to UTC. The store
        appends `-2`, `-3` ... on a collision."""
        if started.tzinfo is None:
            raise ValueError("started must be timezone-aware")
        return f"{self.cell_id}_{started.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "engine": self.engine,
            "model": self.model,
            "checkpoint": self.checkpoint,
            "placement": self.placement,
            "suite": self.suite,
            "shape_id": self.shape_id,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "context_cap": self.context_cap,
        }


def parse_run_id(run_id: str) -> dict[str, Any]:
    """Split a run id into its parts. Raises ValueError when it does not follow the rule."""
    match = RUN_ID_PATTERN.match(run_id)
    if not match:
        raise ValueError(f"not a valid run id: {run_id!r}")
    parts: dict[str, Any] = match.groupdict()
    parts["input"] = int(parts["input"])
    parts["output"] = int(parts["output"])
    parts["suffix"] = int(parts["suffix"]) if parts["suffix"] else None
    parts["started"] = datetime.strptime(parts["timestamp"], "%Y%m%dT%H%M%SZ").replace(
        tzinfo=timezone.utc
    )
    return parts


def expand_campaign(campaign: CampaignConfig, root: Path | None = None) -> list[Cell]:
    """Every cell of a campaign, in matrix order. Every referenced key must load; a context cap
    above a model's `max_position_embeddings` and a cell listed twice are errors. Capacity skips are
    the planner's job (WP-2.2)."""
    source = str(campaign.source_path)
    cells: list[Cell] = []
    seen: set[str] = set()
    for index, block in enumerate(campaign.matrix):
        where = f"matrix[{index}]"
        for engine in block.engines:
            load_engine(engine, root)
        for placement in block.placements:
            load_placement(placement, root)
        models = {key: load_model(key, root) for key in block.models}
        suites = [(sel, load_workload(sel.suite, root)) for sel in block.suites]
        for engine, model_key, checkpoint, placement, (selection, suite) in itertools.product(
            block.engines, block.models, block.checkpoints, block.placements, suites
        ):
            limit = models[model_key].fact("max_position_embeddings")
            for shape in suite.select(selection.shapes):
                if isinstance(limit, int) and shape.context_cap > limit:
                    raise ConfigError(
                        source,
                        where,
                        f"{suite.key}/{shape.id}: cap {shape.context_cap} > "
                        f"{model_key} max_position_embeddings {limit}",
                    )
                cell = Cell(
                    engine=engine,
                    model=model_key,
                    checkpoint=checkpoint,
                    placement=placement,
                    suite=suite.key,
                    shape_id=shape.id,
                    input_tokens=shape.input_tokens,
                    output_tokens=shape.output_tokens,
                )
                if cell.cell_id in seen:
                    raise ConfigError(source, where, f"cell {cell.cell_id} is listed twice")
                seen.add(cell.cell_id)
                cells.append(cell)
    return cells
