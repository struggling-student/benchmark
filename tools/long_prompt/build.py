"""Build and verify the long-prompt-v1 manifests: RULER single-needle NIAH, noise haystack.

The task is re-implemented from RULER at the commit pinned in `sources.json`
(`scripts/data/synthetic/niah.py`, `constants.py`, `synthetic.yaml`: task `niah_single_1`, base
template, no chat template). RULER's code is never executed: `check_ruler_files` only parses it
(`ast`) to confirm that the strings recorded in `sources.json` are the ones in the pinned files.

Prompt of input length n (the BOS counts, ADR-015), built from token-id pieces, never by decoding:

    [BOS] + head + filler[:d] + needle + filler[d:] + sep + tail

    head    tokens of the template text before the context (ends with a newline)
    unit    tokens of one noise unit: the five noise sentences plus a newline (RULER joins units
            with a newline); filler = unit repeated, cut to exactly F tokens
    needle  tokens of "One of the special magic numbers for KEY is: VALUE." plus a newline
    sep     the single newline token between the context and the question
    tail    question + answer prefix (the prompt ends where the model must answer)
    F       = n - (1 + len(head) + len(needle) + 1 + len(tail))      -> the length is exact
    d       = largest multiple of len(unit) not above F * depth_percent / 100 (needle between units)

Prompts of different lengths are NOT prefix-nested (head/needle/tail are the same, F differs), so a
manifest holds one materialised prompt per length (`prompts`), see ADR-025.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from bench import config
from bench.store import prompt_sha256
from bench.workloads import (
    BOS_TOKEN,
    EXPECTED_BOS_ID,
    INDEX_FILE,
    SCHEMA_VERSION,
    WorkloadError,
    bos_of,
    build_index,
    canonical_json,
    file_sha256,
    load_sources,
    stream_dir,
    verify_manifest,
    verify_stream,
)

STREAM = "long-prompt-v1"
SUITE = "long-prompt"
LAYOUT = "per-length"
SINGULAR_RULES = (("Some", "A"), ("are all", "is"), ("are", "is"), ("answers", "answer"))
GENERATION_RULE = (
    "prompt(n) = [bos] + head + filler[:d] + needle + filler[d:] + sep + tail with F = n - (1 + "
    "len(head) + len(needle) + 1 + len(tail)) filler tokens (the unit ids repeated, cut at F) and "
    "d = largest multiple of len(unit) <= F * depth_percent // 100; every piece is tokenized "
    "separately with add_special_tokens=False; len(prompt(n)) == n exactly; prompts are not "
    "prefix-nested. See tools/long_prompt/build.py and docs/workloads.md (Long-prompt)."
)
COMPAT_NOTE = (
    "per-length prompts: bench.workloads.resolve and bench.cli use ids[:n] of the manifest `ids`; "
    "here `ids` is only the shortest prompt, so shapes longer than it fail loudly and the shortest "
    "one is exact. Prompts of the other lengths are in `prompts` (ADR-025); bench.workloads has no "
    "per-length selection yet."
)


class LongPromptError(WorkloadError):
    """A long-prompt pin, piece or prompt problem."""


# --------------------------------------------------------------------------------------------------
# pins and RULER files
# --------------------------------------------------------------------------------------------------


def ruler_dir(cache: Path, stream: str = STREAM, root: Path | None = None) -> Path:
    """Where scripts/fetch-long-prompt.sh puts the pinned RULER files."""
    commit = load_sources(stream, root)["ruler"]["commit"]
    return cache / "long-prompt" / "ruler-files" / commit


def _string_constants(tree: ast.AST) -> set[str]:
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def _default_seed(tree: ast.AST) -> object:
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--random_seed"
        ):
            for keyword in node.keywords:
                if keyword.arg == "default" and isinstance(keyword.value, ast.Constant):
                    return keyword.value.value
    return None


def check_ruler_files(stream: str, directory: Path, root: Path | None = None) -> None:
    """sha256 of every pinned RULER file, then the recorded task strings against the parsed code."""
    sources = load_sources(stream, root)
    pins = sources["ruler"]["files"]
    for relative, expected in sorted(pins.items()):
        target = directory / relative
        if not target.is_file():
            raise LongPromptError(f"{target} missing: run scripts/fetch-long-prompt.sh")
        if file_sha256(target) != expected:
            raise LongPromptError(f"{target} does not match its pinned sha256")
    task = sources["task"]
    constants = ast.parse((directory / "scripts/data/synthetic/constants.py").read_text("utf-8"))
    tasks: Any = None
    for node in ast.walk(constants):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "TASKS" for t in node.targets
        ):
            tasks = ast.literal_eval(node.value)  # pure data; nothing is executed
    niah = (tasks or {}).get("niah")
    if not isinstance(niah, dict):
        raise LongPromptError("constants.py: no TASKS['niah'] literal found")
    for key in ("template", "answer_prefix"):
        if niah.get(key) != task[key]:
            raise LongPromptError(f"constants.py TASKS['niah'][{key!r}] differs from sources.json")
    tree = ast.parse((directory / "scripts/data/synthetic/niah.py").read_text("utf-8"))
    strings = _string_constants(tree)
    for key in ("haystack_unit", "needle"):
        if task[key] not in strings:
            raise LongPromptError(f"niah.py has no string equal to task.{key} of sources.json")
    if _default_seed(tree) != task["ruler_default_seed"]:
        raise LongPromptError("niah.py default --random_seed differs from task.ruler_default_seed")
    synthetic = (directory / "scripts/synthetic.yaml").read_text("utf-8")
    block = synthetic.split("niah_single_1:", 1)[-1].split("niah_single_2:", 1)[0]
    for needle in ("type_haystack: noise", "type_needle_k: words", "type_needle_v: numbers"):
        if needle not in block:
            raise LongPromptError(f"synthetic.yaml niah_single_1 lacks {needle!r}")


# --------------------------------------------------------------------------------------------------
# task text and pieces
# --------------------------------------------------------------------------------------------------


def needle_value(task: dict[str, Any]) -> str:
    digits = task["value_digits"]
    value = str(random.Random(task["seed"]).randint(10 ** (digits - 1), 10**digits - 1))
    if value != task["value"]:
        raise LongPromptError(
            f"needle value derived from the seed is {value}, pinned {task['value']}"
        )
    return value


def task_texts(sources: dict[str, Any]) -> dict[str, str]:
    """head, unit, needle, tail texts (RULER's single-needle substitutions, niah.py)."""
    task = sources["task"]
    full = task["template"] + task["answer_prefix"]
    for old, new in SINGULAR_RULES:
        full = full.replace(old, new)
    plural = task["type_needle_v"]
    full = full.format(type_needle_v=plural[:-1], context="{context}", query=task["key"])
    before, after = full.split("{context}")
    if not after.startswith("\n") or not before.endswith("\n"):
        raise LongPromptError("template: the context must sit between two newlines")
    needle = task["needle"].format(type_needle_v=plural, key=task["key"], value=needle_value(task))
    return {
        "head": before,
        "unit": task["haystack_unit"] + "\n",
        "needle": needle + "\n",
        "sep": "\n",
        "tail": after[1:],
    }


def _encode(tokenizer: Any, text: str, bos_id: int) -> list[int]:
    if "<|" in text:
        raise LongPromptError("text contains '<|': a special-token literal could be parsed")
    ids = [int(i) for i in tokenizer.encode(text, add_special_tokens=False).ids]
    if not ids or max(ids) >= bos_id:
        raise LongPromptError("a piece is empty or contains an id >= the BOS id")
    return ids


def make_parts(sources: dict[str, Any], tokenizer: Any, bos_id: int) -> dict[str, Any]:
    texts = task_texts(sources)
    ids = {name: _encode(tokenizer, text, bos_id) for name, text in texts.items()}
    if len(ids["sep"]) != 1:
        raise LongPromptError("the newline separator must be a single token")
    return {"texts": texts, "ids": ids}


def assemble_prompt(
    parts: dict[str, Any], bos_id: int, length: int, depth_percent: int
) -> tuple[list[int], int, int]:
    """(ids, index of the first needle token, filler tokens) of the prompt of `length` ids."""
    ids = parts["ids"]
    head, unit, needle, sep, tail = (ids[k] for k in ("head", "unit", "needle", "sep", "tail"))
    filler_len = length - (1 + len(head) + len(needle) + len(sep) + len(tail))
    if filler_len < len(unit):
        raise LongPromptError(f"length {length} is too short for the template")
    filler = (unit * (filler_len // len(unit) + 1))[:filler_len]
    cut = (filler_len * depth_percent // 100 // len(unit)) * len(unit)
    body = filler[:cut] + needle + filler[cut:] + sep
    prompt = [bos_id, *head, *body, *tail]
    if len(prompt) != length:
        raise LongPromptError(f"internal error: built {len(prompt)} ids for length {length}")
    return prompt, 1 + len(head) + cut, filler_len


def suite_input_lengths(config_root: Path | None = None) -> list[int]:
    suite = config.load_workload(SUITE, config_root)
    return sorted({shape.input_tokens for shape in suite.shapes})


# --------------------------------------------------------------------------------------------------
# manifests
# --------------------------------------------------------------------------------------------------


def build_manifest(
    sources: dict[str, Any],
    digest: str,
    models: list[str],
    tokenizer: Any,
    lengths: Sequence[int],
) -> dict[str, Any]:
    tokenizers = sources["tokenizers"]
    bos_id = bos_of(tokenizer)
    parts = make_parts(sources, tokenizer, bos_id)
    depth = sources["task"]["depth_percent"]
    prompts: dict[str, Any] = {}
    for n in sorted(set(lengths)):
        ids, needle_index, filler = assemble_prompt(parts, bos_id, n, depth)
        prompts[str(n)] = {
            "filler_tokens": filler,
            "ids": ids,
            "needle_index": needle_index,
            "sha256": prompt_sha256(ids),
        }
    first = prompts[str(min(int(k) for k in prompts))]
    task = {k: v for k, v in sources["task"].items()}
    return {
        "schema_version": SCHEMA_VERSION,
        "stream": sources["stream"],
        "prompt_layout": LAYOUT,
        "compat_note": COMPAT_NOTE,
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
        "bos_id": bos_id,
        "vocab_size": tokenizers[models[0]]["vocab_size"],
        "source": {"ruler": sources["ruler"], "task": task},
        "parts": parts,
        "generation_rule": GENERATION_RULE,
        "stream_length": len(first["ids"]),
        "ids": first["ids"],
        "lengths": {str(len(first["ids"])): first["sha256"]},
        "prompts": prompts,
    }


def verify_long_manifest(
    data: dict[str, Any], expected_lengths: Sequence[int] | None = None
) -> None:
    """Every invariant of a long-prompt manifest; needs no tokenizer and no network."""
    verify_manifest(data)  # compat view: ids, BOS, lengths of `ids`
    if data.get("prompt_layout") != LAYOUT:
        raise LongPromptError(f"prompt_layout is not {LAYOUT!r}")
    prompts, parts = data.get("prompts"), data.get("parts")
    if not isinstance(prompts, dict) or not prompts or not isinstance(parts, dict):
        raise LongPromptError("`prompts` and `parts` are required")
    bos_id, vocab = data["bos_id"], data["vocab_size"]
    depth = data["source"]["task"]["depth_percent"]
    sizes = sorted(int(k) for k in prompts)
    if expected_lengths is not None and sizes != sorted(set(expected_lengths)):
        raise LongPromptError(
            f"prompt lengths {sizes} differ from the suite {sorted(expected_lengths)}"
        )
    if data["ids"] != prompts[str(sizes[0])]["ids"]:
        raise LongPromptError("`ids` is not the shortest prompt")
    needle = parts["ids"]["needle"]
    for n in sizes:
        entry = prompts[str(n)]
        ids = entry["ids"]
        if len(ids) != n:
            raise LongPromptError(f"prompt {n}: has {len(ids)} ids")
        if ids[0] != bos_id or ids.count(bos_id) != 1:
            raise LongPromptError(f"prompt {n}: exactly one BOS at index 0 required")
        if max(ids[1:]) >= bos_id or min(ids) < 0 or max(ids) >= vocab:
            raise LongPromptError(f"prompt {n}: an id is special or out of range")
        if prompt_sha256(ids) != entry["sha256"]:
            raise LongPromptError(f"prompt {n}: sha256 does not match the ids")
        start = entry["needle_index"]
        if ids[start : start + len(needle)] != needle:
            raise LongPromptError(f"prompt {n}: needle ids are not at needle_index")
        rebuilt, index, filler = assemble_prompt(parts, bos_id, n, depth)
        if rebuilt != ids or index != start or filler != entry["filler_tokens"]:
            raise LongPromptError(f"prompt {n}: differs from the documented assembly rule")


def _groups(sources: dict[str, Any]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for model, record in sorted(sources["tokenizers"].items()):
        digest = record.get("json_sha256")
        if digest is not None:
            groups.setdefault(digest, []).append(model)
    return groups


def _load_tokenizer(path: Path) -> Any:
    from bench.workloads import _load_tokenizer as load

    return load(path)


def build_stream(
    stream: str = STREAM,
    *,
    cache: Path,
    root: Path | None = None,
    lengths: Sequence[int] | None = None,
    load_tokenizer: Callable[[Path], Any] | None = None,
    check_ruler: bool = True,
) -> list[Path]:
    """(Re)build the manifests of the stream and its index; return the files written."""
    sdir = stream_dir(stream, root)
    sources = load_sources(stream, root)
    if check_ruler:
        check_ruler_files(stream, ruler_dir(cache, stream, root), root)
    wanted = list(lengths) if lengths is not None else suite_input_lengths()
    written: list[Path] = []
    built: set[str] = set()
    reason: str | None = None
    for digest, models in sorted(_groups(sources).items()):
        tok_file = cache / "tokenizers" / digest / "tokenizer.json"
        if not tok_file.is_file():
            reason = f"tokenizer.json {digest[:12]} not in the cache: fetch-tokenizers"
            continue
        if file_sha256(tok_file) != digest:
            raise LongPromptError(f"{tok_file} does not match its pinned sha256")
        tokenizer = (load_tokenizer or _load_tokenizer)(tok_file)
        if (
            tokenizer.get_vocab_size(with_added_tokens=True)
            != sources["tokenizers"][models[0]]["vocab_size"]
        ):
            raise LongPromptError(f"tokenizer {digest[:12]}: vocab size differs from the pin")
        data = build_manifest(sources, digest, models, tokenizer, wanted)
        target = sdir / f"{digest}.json"
        target.write_text(canonical_json(data), encoding="utf-8")
        written.append(target)
        built.add(digest)
    index = build_index(sources, built, reason or "manifest not built")
    for entry in index["models"].values():
        if entry["manifest"] is not None:
            entry["warnings"].append(COMPAT_NOTE)
    index_path = sdir / INDEX_FILE
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    written.append(index_path)
    return written


def verify_long_stream(stream: str = STREAM, *, root: Path | None = None) -> list[str]:
    """workloads.verify_stream (index, pins, compat view) plus verify_long_manifest per file."""
    lines = verify_stream(stream, root=root)
    sdir = stream_dir(stream, root)
    sources = load_sources(stream, root)
    expected = suite_input_lengths() if root is None else None
    for digest in sorted(_groups(sources)):
        path = sdir / f"{digest}.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        verify_long_manifest(data, expected)
        sizes = sorted(int(k) for k in data["prompts"])
        lines.append(
            f"{path.name}: per-length prompts {sizes} ok; needle at "
            + ", ".join(f"{k}:{data['prompts'][str(k)]['needle_index']}" for k in sizes)
        )
    return lines


def pieces_sha256(parts: dict[str, Any]) -> str:
    """Fingerprint of the recorded text pieces (for docs and tests)."""
    blob = json.dumps(parts["texts"], sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


__all__ = [
    "EXPECTED_BOS_ID",
    "LongPromptError",
    "assemble_prompt",
    "build_manifest",
    "build_stream",
    "check_ruler_files",
    "pieces_sha256",
    "task_texts",
    "verify_long_manifest",
    "verify_long_stream",
]
