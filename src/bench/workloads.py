"""Token-ID manifests (ADR-015, ADR-023).

A *stream* is one long list of token ids: one BOS followed by the tokens of a fixed natural-text
corpus, tokenized once per distinct `tokenizer.json` sha256. The prompt of length n is `ids[:n]`
(prefix-nested). A manifest file stores the stream and, for every length used by a suite, the sha256
of the little-endian uint32 bytes of `ids[:n]` (`bench.store.prompt_sha256`, the one definition).

Layout (all under `configs/workloads/manifests/<stream>/`):

    sources.json              pins: corpus, tokenizers per model key, rules (hand-maintained)
    <tokenizer_sha256>.json   the manifest (derived; byte-identical rebuild)
    index.json                model key -> tokenizer record + manifest file name or null + warnings

Command line: `python -m bench.workloads build|verify|fetch-tokenizers|fetch-corpus`
(see docs/workloads.md).
The tokenizer library is imported lazily and only for `build`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .store import prompt_sha256

__all__ = [
    "ManifestUnavailable",
    "WorkloadError",
    "build_stream",
    "canonical_json",
    "clean_corpus",
    "load_sources",
    "main",
    "manifest_ids",
    "resolve",
    "suite_lengths",
    "tokenize_corpus",
    "verify_manifest",
    "verify_stream",
]

SCHEMA_VERSION = "1.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFESTS_ROOT = REPO_ROOT / "configs" / "workloads" / "manifests"
EXPECTED_BOS_ID = (
    128000  # Llama 3 `<|begin_of_text|>`; asserted against the tokenizer at build time.
)
BOS_TOKEN = "<|begin_of_text|>"
SOURCES_FILE = "sources.json"
INDEX_FILE = "index.json"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MAX_DOWNLOAD = 64 * 1024 * 1024

STRIP_RULE = (
    "Keep the text strictly between the line that starts with '*** START OF' and the line that "
    "starts with '*** END OF' (both marker lines excluded); exactly one of each must exist."
)
NORMALISATION = (
    "Decode as UTF-8 (a leading BOM is removed); CRLF and CR become LF; trailing spaces and tabs "
    "are removed from every line; runs of three or more LF become two; leading and trailing "
    "whitespace of the whole text is removed; no other change (no case folding, no Unicode "
    "normalisation)."
)
GENERATION_RULE = (
    "ids = [bos_id] + tokenizer.encode(clean_text, add_special_tokens=False)[: stream_length - 1]; "
    "the text must contain no special-token literal and no resulting id >= bos_id; no chat "
    "template. Prompt of length n = ids[:n] (one BOS at index 0, counted in n)."
)


class WorkloadError(RuntimeError):
    """A manifest, pin or corpus problem."""


class ManifestUnavailable(WorkloadError):
    """No usable manifest for (stream, model): the reason is the message (null + warning)."""


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_root() -> Path:
    """`${BENCH_CACHE:-$HOME/.cache/bench}`: outside the repository."""
    configured = os.environ.get("BENCH_CACHE")
    return Path(configured).expanduser() if configured else Path.home() / ".cache" / "bench"


def canonical_json(obj: dict[str, Any]) -> str:
    """Fixed byte layout: top-level keys sorted, one per line, compact values (nested keys sorted),
    one trailing newline. Valid JSON; identical input gives identical bytes."""
    lines = [
        f"{json.dumps(key)}:{json.dumps(obj[key], sort_keys=True, separators=(',', ':'))}"
        for key in sorted(obj)
    ]
    return "{\n" + ",\n".join(lines) + "\n}\n"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise WorkloadError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise WorkloadError(f"{path}: expected a JSON object")
    return data


def stream_dir(stream: str, root: Path | None = None) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", stream):
        raise WorkloadError(f"invalid stream name {stream!r}")
    return (root or MANIFESTS_ROOT) / stream


def load_sources(stream: str, root: Path | None = None) -> dict[str, Any]:
    sources = _read_json(stream_dir(stream, root) / SOURCES_FILE)
    if sources.get("stream") != stream:
        raise WorkloadError(f"{stream}/{SOURCES_FILE}: `stream` is not {stream!r}")
    return sources


def suite_lengths(config_root: Path | None = None) -> list[int]:
    """Every input length of every suite (optional shapes included), sorted."""
    from . import config

    lengths: set[int] = set()
    for key in config.config_keys("workload", config_root):
        suite = config.load_workload(key, config_root)
        lengths.update(shape.input_tokens for shape in suite.shapes)
    return sorted(lengths)


# --------------------------------------------------------------------------------------------------
# corpus -> text -> ids
# --------------------------------------------------------------------------------------------------

_START = re.compile(r"^\*\*\* ?START OF\b.*$", re.MULTILINE)
_END = re.compile(r"^\*\*\* ?END OF\b.*$", re.MULTILINE)


def clean_corpus(raw: bytes) -> str:
    """Apply STRIP_RULE then NORMALISATION to the raw bytes of a corpus file."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise WorkloadError(f"corpus is not valid UTF-8: {exc}") from exc
    text = text.removeprefix("﻿").replace("\r\n", "\n").replace("\r", "\n")
    starts, ends = list(_START.finditer(text)), list(_END.finditer(text))
    if len(starts) != 1 or len(ends) != 1:
        raise WorkloadError(
            f"corpus must contain exactly one START and one END marker line, found "
            f"{len(starts)} and {len(ends)}"
        )
    if ends[0].start() < starts[0].end():
        raise WorkloadError("corpus END marker precedes the START marker")
    body = text[starts[0].end() : ends[0].start()]
    body = "\n".join(line.rstrip(" \t") for line in body.split("\n"))
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def bos_of(tokenizer: Any) -> int:
    bos_id = tokenizer.token_to_id(BOS_TOKEN)
    if bos_id != EXPECTED_BOS_ID:
        raise WorkloadError(f"tokenizer BOS id is {bos_id!r}, expected {EXPECTED_BOS_ID}")
    return bos_id


def tokenize_corpus(text: str, tokenizer: Any, stream_length: int) -> list[int]:
    """Stream ids: one BOS + the text tokens, special-token parsing off.

    `tokenizer` follows the `tokenizers.Tokenizer` API (`encode(text, add_special_tokens=...)`
    with `.ids`, `token_to_id`, `get_vocab_size`). That library may still parse special-token
    literals found in the text, so the text is refused if it contains `<|`, and every resulting
    id must be below the BOS id (all Llama 3 special ids are >= 128000)."""
    if "<|" in text:
        raise WorkloadError("corpus text contains '<|': a special-token literal could be parsed")
    bos_id = bos_of(tokenizer)
    encoded = list(tokenizer.encode(text, add_special_tokens=False).ids)
    if len(encoded) < stream_length - 1:
        raise WorkloadError(
            f"corpus has {len(encoded)} text tokens; stream length {stream_length} needs "
            f"{stream_length - 1}"
        )
    ids = [bos_id, *encoded[: stream_length - 1]]
    _check_ids(ids, bos_id, tokenizer.get_vocab_size(with_added_tokens=True))
    return ids


def _check_ids(ids: Sequence[int], bos_id: int, vocab_size: int) -> None:
    if not ids or ids[0] != bos_id:
        raise WorkloadError("ids[0] is not the BOS id")
    if any(isinstance(i, bool) or not isinstance(i, int) for i in ids):
        raise WorkloadError("ids must be integers")
    if len(ids) > 1 and max(ids[1:]) >= bos_id:
        raise WorkloadError(f"an id >= bos_id ({bos_id}) occurs after index 0")
    if min(ids) < 0 or max(ids) >= vocab_size:
        raise WorkloadError(f"an id is outside [0, {vocab_size})")


# --------------------------------------------------------------------------------------------------
# manifest build / verify
# --------------------------------------------------------------------------------------------------


def _tokenizer_groups(sources: dict[str, Any]) -> dict[str, list[str]]:
    """json_sha256 -> model keys (only tokenizers whose hash is recorded)."""
    groups: dict[str, list[str]] = {}
    for model, record in sorted(sources["tokenizers"].items()):
        digest = record.get("json_sha256")
        if digest is not None:
            groups.setdefault(digest, []).append(model)
    return groups


def build_manifest(
    sources: dict[str, Any],
    digest: str,
    models: list[str],
    ids: list[int],
    lengths: Sequence[int],
    clean_text: str,
) -> dict[str, Any]:
    tokenizers = sources["tokenizers"]
    corpus = sources["corpus"]
    wanted = sorted({*lengths, len(ids)})
    if wanted[-1] > len(ids):
        raise WorkloadError(f"length {wanted[-1]} exceeds the stream ({len(ids)} ids)")
    return {
        "schema_version": SCHEMA_VERSION,
        "stream": sources["stream"],
        "tokenizer": {
            "json_sha256": digest,
            "bos_token": BOS_TOKEN,
            "sources": [
                {
                    "model": model,
                    "repo": tokenizers[model]["repo"],
                    "revision": tokenizers[model]["revision"],
                    "official": tokenizers[model]["official"],
                    "mirror_of": tokenizers[model]["mirror_of"],
                }
                for model in models
            ],
        },
        "bos_id": ids[0],
        "vocab_size": tokenizers[models[0]]["vocab_size"],
        "corpus": {
            "url": corpus["url"],
            "ebook": corpus["ebook"],
            "title": corpus["title"],
            "raw_sha256": corpus["raw_sha256"],
            "size_bytes": corpus["size_bytes"],
            "container": corpus.get("container"),
            "clean_text_sha256": hashlib.sha256(clean_text.encode("utf-8")).hexdigest(),
            "strip_rule": STRIP_RULE,
            "normalisation": NORMALISATION,
        },
        "generation_rule": GENERATION_RULE,
        "stream_length": len(ids),
        "lengths": {str(n): prompt_sha256(ids, n) for n in wanted},
        "ids": ids,
    }


def verify_manifest(data: dict[str, Any]) -> None:
    """Raise WorkloadError unless every invariant of a manifest holds."""
    if data.get("schema_version") != SCHEMA_VERSION:
        raise WorkloadError(f"schema_version is not {SCHEMA_VERSION!r}")
    ids, bos_id, vocab = data.get("ids"), data.get("bos_id"), data.get("vocab_size")
    if not isinstance(ids, list) or not ids:
        raise WorkloadError("`ids` must be a non-empty list")
    if not isinstance(bos_id, int) or not isinstance(vocab, int):
        raise WorkloadError("`bos_id` and `vocab_size` must be integers")
    _check_ids(ids, bos_id, vocab)
    if ids.count(bos_id) != 1:
        raise WorkloadError("the BOS id must occur exactly once (at index 0)")
    lengths = data.get("lengths")
    if not isinstance(lengths, dict) or not lengths:
        raise WorkloadError("`lengths` must be a non-empty object")
    if str(len(ids)) not in lengths:
        raise WorkloadError("`lengths` has no entry for the full stream")
    for key, expected in lengths.items():
        n = int(key) if key.isdigit() else -1
        if not 1 <= n <= len(ids):
            raise WorkloadError(f"length {key!r} is outside 1..{len(ids)}")
        if not isinstance(expected, str) or not _SHA256.match(expected):
            raise WorkloadError(f"length {key}: not a sha256")
        if prompt_sha256(ids, n) != expected:
            raise WorkloadError(f"length {n}: sha256 does not match ids[:{n}]")
    tokenizer = data.get("tokenizer")
    if not isinstance(tokenizer, dict) or not _SHA256.match(str(tokenizer.get("json_sha256"))):
        raise WorkloadError("`tokenizer.json_sha256` missing or malformed")


def manifest_ids(path: Path) -> list[int]:
    """Read and fully verify a manifest file; return its ids."""
    data = _read_json(path)
    try:
        verify_manifest(data)
    except WorkloadError as exc:
        raise WorkloadError(f"manifest {path}: {exc}") from exc
    if path.stem != data["tokenizer"]["json_sha256"]:
        raise WorkloadError(f"manifest {path}: file name is not the tokenizer.json sha256")
    return data["ids"]


def _per_length_prompt(data: dict[str, Any], length: int) -> list[int]:
    """The exact prompt of `length` ids of a per-length manifest (ADR-025), fully checked."""
    entry = (data.get("prompts") or {}).get(str(length))
    if not isinstance(entry, dict):
        raise WorkloadError(f"no prompt of length {length} (per-length manifest)")
    ids = entry.get("ids")
    if not isinstance(ids, list) or len(ids) != length:
        raise WorkloadError(f"prompt {length}: `ids` must be a list of exactly {length} ids")
    _check_ids(ids, data["bos_id"], data["vocab_size"])
    if ids.count(data["bos_id"]) != 1:
        raise WorkloadError(f"prompt {length}: the BOS id must occur exactly once (at index 0)")
    if prompt_sha256(ids) != entry.get("sha256"):
        raise WorkloadError(f"prompt {length}: sha256 does not match its ids")
    return ids


def prompt_file(path: Path, length: int, *, cache: Path | None = None) -> tuple[Path, list[int]]:
    """The file a driver reads for a prompt of `length` ids, and those ids.

    Drivers take `ids[:input_tokens]` of the file they are given (drivers/README.md). A
    prefix-nested manifest is that file. For a per-length manifest (ADR-025) the exact prompt is
    written once to `<cache>/prompts/<prompt_sha256>.json` (content-addressed, re-verified on reuse)
    and that file is returned, so the driver contract is unchanged."""
    manifest_ids(path)  # full verification of the manifest file
    data = _read_json(path)
    if data.get("prompt_layout", "nested") == "nested":
        if length > len(data["ids"]):
            raise WorkloadError(f"manifest {path} has {len(data['ids'])} ids; {length} needed")
        return path, data["ids"][:length]
    if data.get("prompt_layout") != "per-length":
        raise WorkloadError(f"manifest {path}: unknown prompt_layout {data.get('prompt_layout')!r}")
    try:
        ids = _per_length_prompt(data, length)
    except WorkloadError as exc:
        raise WorkloadError(f"manifest {path}: {exc}") from exc
    digest = prompt_sha256(ids)
    target = (cache or cache_root()) / "prompts" / f"{digest}.json"
    if target.is_file():
        try:
            if prompt_sha256(_read_json(target).get("ids") or []) == digest:
                return target, ids
        except (WorkloadError, TypeError, struct.error):
            pass  # unreadable or tampered cache entry: rewrite it
    target.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "ids": ids,
        "prompt_sha256": digest,
        "source_manifest": f"{path.parent.name}/{path.name}",
        "length": length,
    }
    tmp = target.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(canonical_json(document), encoding="utf-8")
    tmp.replace(target)
    return target, ids


def build_index(sources: dict[str, Any], built: set[str], reason: str | None) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for model, record in sorted(sources["tokenizers"].items()):
        digest = record.get("json_sha256")
        warnings = list(record.get("warnings", []))
        manifest = f"{digest}.json" if digest in built else None
        if digest is None:
            warnings.append("tokenizer.json sha256 not recorded: no manifest can be built")
        elif manifest is None:
            warnings.append(reason or "manifest not built")
        models[model] = {
            "tokenizer": {
                key: record.get(key)
                for key in ("repo", "revision", "json_sha256", "official", "mirror_of")
            },
            "manifest": manifest,
            "warnings": warnings,
        }
    return {"schema_version": SCHEMA_VERSION, "stream": sources["stream"], "models": models}


def _corpus_path(sources: dict[str, Any], cache: Path) -> Path:
    return cache / "corpus" / sources["corpus"]["filename"]


def _tokenizer_path(digest: str, cache: Path) -> Path:
    return cache / "tokenizers" / digest / "tokenizer.json"


def build_stream(
    stream: str,
    *,
    cache: Path | None = None,
    root: Path | None = None,
    lengths: Sequence[int] | None = None,
    load_tokenizer: Callable[[Path], Any] | None = None,
    index_only: bool = False,
) -> list[Path]:
    """(Re)build the manifests of a stream and its index; return the files written.

    When the corpus is unpinned or missing, or a tokenizer file is missing, the affected
    manifest is not built and the index records `null` + the reason. `index_only` rewrites only
    the index (manifest files already present are listed)."""
    cache = cache or cache_root()
    sdir = stream_dir(stream, root)
    sources = load_sources(stream, root)
    written: list[Path] = []
    reason: str | None = None
    built = {d for d in _tokenizer_groups(sources) if (sdir / f"{d}.json").is_file()}
    if not index_only:
        built = set()
        corpus = sources["corpus"]
        corpus_file = _corpus_path(sources, cache)
        if corpus["raw_sha256"] is None or corpus["size_bytes"] is None:
            reason = "corpus sha256/size not pinned in sources.json: corpus not fetched, no build"
        elif not corpus_file.is_file():
            reason = f"corpus file {corpus_file} missing: run scripts/fetch-corpus.sh"
        else:
            raw = corpus_file.read_bytes()
            if (
                len(raw) != corpus["size_bytes"]
                or hashlib.sha256(raw).hexdigest() != corpus["raw_sha256"]
            ):
                raise WorkloadError(f"{corpus_file} does not match the pinned size/sha256")
            text = clean_corpus(raw)
            wanted = list(lengths) if lengths is not None else suite_lengths()
            for digest, models in sorted(_tokenizer_groups(sources).items()):
                tok_file = _tokenizer_path(digest, cache)
                if not tok_file.is_file():
                    reason = f"tokenizer.json {digest[:12]} not in the cache: fetch-tokenizers"
                    continue
                if file_sha256(tok_file) != digest:
                    raise WorkloadError(f"{tok_file} does not match its pinned sha256")
                tokenizer = (load_tokenizer or _load_tokenizer)(tok_file)
                pinned = sources["tokenizers"][models[0]]["vocab_size"]
                if tokenizer.get_vocab_size(with_added_tokens=True) != pinned:
                    raise WorkloadError(f"tokenizer {digest[:12]}: vocab size differs from the pin")
                ids = tokenize_corpus(text, tokenizer, sources["stream_length"])
                data = build_manifest(sources, digest, models, ids, wanted, text)
                target = sdir / f"{digest}.json"
                target.write_text(canonical_json(data), encoding="utf-8")
                written.append(target)
                built.add(digest)
    index_path = sdir / INDEX_FILE
    index_path.write_text(
        json.dumps(build_index(sources, built, reason), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    written.append(index_path)
    return written


def _load_tokenizer(path: Path) -> Any:
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise WorkloadError(
            "the `tokenizers` package is required to build manifests: "
            "pip install -e '.[tokenizers]'"
        ) from exc
    return Tokenizer.from_file(str(path))


def verify_stream(stream: str, *, root: Path | None = None) -> list[str]:
    """Verify every manifest file of a stream against its index; return report lines.

    Raises WorkloadError on the first violation. A null manifest in the index is reported, not an
    error (rule 1: null + warning)."""
    sdir = stream_dir(stream, root)
    sources = load_sources(stream, root)
    index = _read_json(sdir / INDEX_FILE)
    lines: list[str] = []
    for model, entry in sorted(index.get("models", {}).items()):
        if model not in sources["tokenizers"]:
            raise WorkloadError(f"index lists {model!r}, absent from sources.json")
        pinned = sources["tokenizers"][model].get("json_sha256")
        if entry["tokenizer"]["json_sha256"] != pinned:
            raise WorkloadError(f"index tokenizer sha256 of {model} differs from sources.json")
        if entry["manifest"] is None:
            lines.append(f"{model}: no manifest ({'; '.join(entry['warnings']) or 'no reason'})")
            continue
        if entry["manifest"] != f"{pinned}.json":
            raise WorkloadError(f"index manifest of {model} is not named after the sha256")
        ids = manifest_ids(sdir / entry["manifest"])
        lines.append(f"{model}: {entry['manifest']} ok ({len(ids)} ids)")
    return lines


# --------------------------------------------------------------------------------------------------
# resolution (used by bench.cli)
# --------------------------------------------------------------------------------------------------


def resolve(
    stream: str | None, model_key: str, *, root: Path | None = None
) -> tuple[Path, list[int]]:
    """Path and ids of the verified manifest of `model_key` in `stream`.

    Raises ManifestUnavailable (its message is the null-with-warning reason) when no stream is
    assigned, the stream or its index is absent, the model is unknown, or its manifest is null or
    missing; raises WorkloadError when a manifest exists but fails verification."""
    if stream is None:
        raise ManifestUnavailable("the suite has no manifest stream")
    sdir = stream_dir(stream, root)
    try:
        index = _read_json(sdir / INDEX_FILE)
    except WorkloadError as exc:
        raise ManifestUnavailable(f"stream {stream!r} is not built ({exc})") from exc
    entry = (index.get("models") or {}).get(model_key)
    if not isinstance(entry, dict):
        raise ManifestUnavailable(f"stream {stream!r} has no entry for model {model_key!r}")
    name = entry.get("manifest")
    if name is None:
        why = "; ".join(entry.get("warnings") or []) or "no reason recorded"
        raise ManifestUnavailable(f"stream {stream!r}, model {model_key!r}: no manifest ({why})")
    path = sdir / name
    if not path.is_file():
        raise ManifestUnavailable(f"manifest {path} listed in the index is missing")
    return path, manifest_ids(path)


# --------------------------------------------------------------------------------------------------
# fetch of the pinned tokenizer files (ungated mirrors only; no credential is sent)
# --------------------------------------------------------------------------------------------------


Downloader = Callable[[str, int], bytes]


def _download(url: str, limit: int) -> bytes:
    """GET an https URL; refuse a body longer than `limit` bytes."""
    if not url.startswith("https://"):
        raise WorkloadError(f"refusing a non-https URL: {url}")
    with urllib.request.urlopen(url, timeout=300) as response:  # noqa: S310 (https, pinned)
        data = response.read(limit + 1)
    if len(data) > limit:
        raise WorkloadError(f"{url}: larger than the pinned {limit} bytes")
    return data


def _sha_size(data: bytes) -> tuple[str, int]:
    return hashlib.sha256(data).hexdigest(), len(data)


def _write_atomic(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.part{os.getpid()}")
    partial.write_bytes(data)
    partial.replace(target)


def container_url(container: dict[str, Any]) -> str:
    """Download URL of a pinned Hugging Face dataset file (ADR-023 amendment)."""
    return (
        f"https://huggingface.co/datasets/{container['repo']}/resolve/"
        f"{container['revision']}/{container['path']}"
    )


def extract_csv_book(data: bytes, *, row_column: str, row_value: str, text_column: str) -> bytes:
    """Raw bytes of one book from a CSV whose text column holds a Python bytes literal
    (`b'\\xef\\xbb\\xbfThe Project Gutenberg eBook ...'`). `ast.literal_eval` accepts literals only
    and never runs code; anything but a single bytes literal is refused."""
    import ast
    import csv
    import io

    previous = csv.field_size_limit(1 << 30)
    try:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
        rows = [row for row in reader if row.get(row_column) == row_value]
    except (UnicodeDecodeError, csv.Error) as exc:
        raise WorkloadError(f"container is not a readable UTF-8 CSV: {exc}") from exc
    finally:
        csv.field_size_limit(previous)
    if len(rows) != 1:
        raise WorkloadError(f"container has {len(rows)} rows with {row_column} == {row_value!r}")
    literal = rows[0].get(text_column)
    if not isinstance(literal, str) or not literal.startswith(("b'", 'b"')):
        raise WorkloadError(f"column {text_column!r} is not a Python bytes literal")
    try:
        value = ast.literal_eval(literal)
    except (ValueError, SyntaxError, MemoryError, RecursionError) as exc:
        raise WorkloadError(f"column {text_column!r} does not parse as a bytes literal") from exc
    if not isinstance(value, bytes):
        raise WorkloadError(f"column {text_column!r} is not a bytes literal")
    return value


def fetch_corpus(
    stream: str,
    *,
    cache: Path | None = None,
    root: Path | None = None,
    download: Downloader | None = None,
) -> Path:
    """Put the pinned corpus file into `<cache>/corpus/` and return its path.

    The corpus pin (`raw_sha256`, `size_bytes`) is the authority. With a `container` pin the
    bytes are extracted from a pinned Hugging Face dataset file (verified first by its own sha256
    and size); without one they are downloaded from `url` directly."""
    cache = cache or cache_root()
    get = download or _download
    corpus = load_sources(stream, root)["corpus"]
    target = cache / "corpus" / corpus["filename"]
    pin = (corpus.get("raw_sha256"), corpus.get("size_bytes"))
    if None not in pin and target.is_file() and _sha_size(target.read_bytes()) == pin:
        return target
    container = corpus.get("container")
    if container is None:
        if corpus.get("size_bytes") is None:
            raise WorkloadError("corpus size not pinned: no download limit (pin size_bytes first)")
        raw = get(corpus["url"], corpus["size_bytes"])
    else:
        if container.get("kind") != "hf-dataset-csv":
            raise WorkloadError(f"unknown corpus container kind {container.get('kind')!r}")
        cpin = (container["sha256"], container["size_bytes"])
        cfile = cache / "corpus" / "containers" / container["sha256"] / Path(container["path"]).name
        data = cfile.read_bytes() if cfile.is_file() else b""
        if _sha_size(data) != cpin:
            data = get(container_url(container), container["size_bytes"])
            if _sha_size(data) != cpin:
                raise WorkloadError(
                    f"container {container['repo']}/{container['path']} does not match its pin "
                    f"(got sha256 {_sha_size(data)[0]}, {len(data)} bytes)"
                )
            _write_atomic(cfile, data)
        raw = extract_csv_book(
            data,
            row_column=container["row_column"],
            row_value=str(container["row_value"]),
            text_column=container["text_column"],
        )
    got = _sha_size(raw)
    if None in pin:
        raise WorkloadError(
            f"corpus not pinned: extracted sha256 {got[0]}, {got[1]} bytes; review and pin them"
        )
    if got != pin:
        raise WorkloadError(f"corpus does not match its pin (got sha256 {got[0]}, {got[1]} bytes)")
    _write_atomic(target, raw)
    return target


def fetch_tokenizers(stream: str, *, cache: Path | None = None, root: Path | None = None) -> None:
    cache = cache or cache_root()
    sources = load_sources(stream, root)
    for model, record in sorted(sources["tokenizers"].items()):
        digest = record.get("json_sha256")
        if digest is None:
            print(f"{model}: no pinned sha256, skipped", file=sys.stderr)
            continue
        target = _tokenizer_path(digest, cache)
        if target.is_file() and file_sha256(target) == digest:
            print(f"{model}: cached {target}")
            continue
        url = f"https://huggingface.co/{record['repo']}/resolve/{record['revision']}/tokenizer.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 (https, pinned)
            data = response.read(_MAX_DOWNLOAD + 1)
        if len(data) > _MAX_DOWNLOAD or hashlib.sha256(data).hexdigest() != digest:
            raise WorkloadError(f"{model}: downloaded tokenizer.json does not match the pin")
        partial = target.with_name("tokenizer.json.part")
        partial.write_bytes(data)
        partial.replace(target)
        print(f"{model}: fetched {target}")


# --------------------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.workloads", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("build", "build the manifests and the index of a stream"),
        ("verify", "verify the manifests of a stream"),
        ("fetch-tokenizers", "download the pinned tokenizer.json files into the cache"),
        ("fetch-corpus", "download (or extract) the pinned corpus file into the cache"),
    ):
        child = sub.add_parser(name, help=text)
        child.add_argument("--stream", default="natural-v1")
        if name != "verify":
            child.add_argument("--cache", type=Path, default=None, help="default: $BENCH_CACHE")
    sub.choices["build"].add_argument(
        "--index-only", action="store_true", help="only rewrite index.json from what exists"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            for path in build_stream(args.stream, cache=args.cache, index_only=args.index_only):
                print(f"wrote {path}")
        elif args.command == "fetch-tokenizers":
            fetch_tokenizers(args.stream, cache=args.cache)
        elif args.command == "fetch-corpus":
            print(f"ok: {fetch_corpus(args.stream, cache=args.cache)}")
        else:
            for line in verify_stream(args.stream):
                print(line)
    except WorkloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
