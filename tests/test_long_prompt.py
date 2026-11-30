"""Long-prompt NIAH manifests (WP-2.3, ADR-025). No test needs the network or HF_TOKEN."""

from __future__ import annotations

import copy
import json
import re
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench import config, workloads
from bench.store import prompt_sha256

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import long_prompt  # noqa: E402
from long_prompt import build as lp  # noqa: E402

STREAM = "long-prompt-v1"
BOS = 128000
VOCAB = 128256
LENGTHS = (16384, 32768, 65536, 130944)


class FakeTokenizer:
    """One id per word, one id per newline; the `tokenizers.Tokenizer` surface the build uses."""

    def __init__(self, salt: int = 0) -> None:
        self.salt = salt

    def token_to_id(self, token: str) -> int | None:
        return BOS if token == "<|begin_of_text|>" else None

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return VOCAB

    def encode(self, text: str, add_special_tokens: bool = True) -> SimpleNamespace:
        assert add_special_tokens is False
        words = re.findall(r"\n|[^\s]+", text)
        return SimpleNamespace(
            ids=[zlib.crc32(f"{self.salt}{w!r}".encode()) % 100_000 + 1_000 for w in words]
        )


@pytest.fixture(scope="module")
def sources() -> dict:
    return workloads.load_sources(STREAM)


@pytest.fixture(scope="module")
def parts(sources: dict) -> dict:
    return lp.make_parts(sources, FakeTokenizer(), BOS)


def test_template_is_rulers_single_needle_text(sources: dict) -> None:
    texts = lp.task_texts(sources)
    assert texts["head"] == (
        "A special magic number is hidden within the following text. Make sure to memorize it. "
        "I will quiz you about the number afterwards.\n"
    )
    key, value = sources["task"]["key"], sources["task"]["value"]
    assert texts["tail"] == (
        f"What is the special magic number for {key} mentioned in the provided text? "
        f"The special magic number for {key} mentioned in the provided text is"
    )
    assert texts["needle"] == f"One of the special magic numbers for {key} is: {value}.\n"
    assert texts["unit"].endswith("again.\n") and texts["sep"] == "\n"
    assert "{" not in "".join(texts.values())
    assert re.fullmatch(r"\d{7}", value)
    assert lp.task_texts(sources) == texts  # deterministic


def test_needle_value_follows_the_seed(sources: dict) -> None:
    changed = copy.deepcopy(sources)
    changed["task"]["seed"] = 43
    with pytest.raises(long_prompt.LongPromptError, match="pinned"):
        lp.task_texts(changed)


@pytest.mark.parametrize("length", [200, 1000, 16384, 32768, 65536, 130944])
def test_exact_length_one_bos_no_special_ids(parts: dict, length: int) -> None:
    ids, needle_index, filler = lp.assemble_prompt(parts, BOS, length, 50)
    assert len(ids) == length
    assert ids[0] == BOS and ids.count(BOS) == 1
    assert max(ids[1:]) < BOS and min(ids) >= 0
    fixed = sum(len(parts["ids"][k]) for k in ("head", "needle", "sep", "tail"))
    assert filler == length - 1 - fixed
    needle = parts["ids"]["needle"]
    assert ids[needle_index : needle_index + len(needle)] == needle
    assert ids[-len(parts["ids"]["tail"]) :] == parts["ids"]["tail"]
    assert ids[1 : 1 + len(parts["ids"]["head"])] == parts["ids"]["head"]


def test_needle_is_at_half_depth_on_a_unit_boundary(parts: dict) -> None:
    unit = len(parts["ids"]["unit"])
    ids, index, filler = lp.assemble_prompt(parts, BOS, 16384, 50)
    offset = index - 1 - len(parts["ids"]["head"])
    assert offset % unit == 0
    assert 0 <= filler // 2 - offset < unit
    assert ids.count(parts["ids"]["needle"][0]) >= 1


def test_prompts_are_not_prefix_nested(parts: dict) -> None:
    short, _, _ = lp.assemble_prompt(parts, BOS, 16384, 50)
    longer, _, _ = lp.assemble_prompt(parts, BOS, 32768, 50)
    assert longer[:16384] != short
    assert longer[-len(parts["ids"]["tail"]) :] == short[-len(parts["ids"]["tail"]) :]


def test_too_short_length_is_refused(parts: dict) -> None:
    with pytest.raises(long_prompt.LongPromptError, match="too short"):
        lp.assemble_prompt(parts, BOS, 50, 50)


def test_special_literal_and_special_ids_are_refused(sources: dict) -> None:
    bad = copy.deepcopy(sources)
    bad["task"]["haystack_unit"] = "The <|eot_id|> sky."
    with pytest.raises(long_prompt.LongPromptError, match="<\\|"):
        lp.make_parts(bad, FakeTokenizer(), BOS)

    class Special(FakeTokenizer):
        def encode(self, text: str, add_special_tokens: bool = True) -> SimpleNamespace:
            return SimpleNamespace(ids=[BOS + 1])

    with pytest.raises(long_prompt.LongPromptError, match="BOS"):
        lp.make_parts(sources, Special(), BOS)


def _manifest(sources: dict, lengths=(1000, 2000)) -> dict:
    return lp.build_manifest(sources, "a" * 64, ["llama-3.1-8b"], FakeTokenizer(), lengths)


def test_manifest_verifies_and_is_per_length(sources: dict) -> None:
    data = _manifest(sources)
    lp.verify_long_manifest(data, [1000, 2000])
    assert data["prompt_layout"] == "per-length"
    assert data["ids"] == data["prompts"]["1000"]["ids"]  # shortest: longer shapes fail loudly
    assert data["lengths"] == {"1000": prompt_sha256(data["ids"])}
    for n, entry in data["prompts"].items():
        assert len(entry["ids"]) == int(n) and entry["sha256"] == prompt_sha256(entry["ids"])
    # the compat view fails loudly for a longer shape, as bench.cli does
    assert len(data["ids"]) < 2000


def test_verifier_rejects_tampering(sources: dict) -> None:
    data = _manifest(sources)
    broken = copy.deepcopy(data)
    broken["prompts"]["2000"]["ids"][500] += 1
    with pytest.raises(workloads.WorkloadError):
        lp.verify_long_manifest(broken, [1000, 2000])
    broken = copy.deepcopy(data)
    broken["prompts"]["2000"]["ids"][5] = BOS
    with pytest.raises(workloads.WorkloadError):
        lp.verify_long_manifest(broken)
    with pytest.raises(workloads.WorkloadError, match="differ from the suite"):
        lp.verify_long_manifest(data, [1000, 2000, 4000])


def _tree(tmp_path: Path, sources: dict) -> tuple[Path, Path]:
    root, cache = tmp_path / "manifests", tmp_path / "cache"
    (root / STREAM).mkdir(parents=True)
    tok = cache / "tokenizers"
    sources = copy.deepcopy(sources)
    for i, (_model, record) in enumerate(sorted(sources["tokenizers"].items())):
        data = f"fake-{i}".encode()
        digest = __import__("hashlib").sha256(data).hexdigest()
        (tok / digest).mkdir(parents=True, exist_ok=True)
        (tok / digest / "tokenizer.json").write_bytes(data)
        record["json_sha256"] = digest
    (root / STREAM / "sources.json").write_text(json.dumps(sources), encoding="utf-8")
    return root, cache


def test_build_is_byte_identical_and_resolves(tmp_path: Path, sources: dict) -> None:
    root, cache = _tree(tmp_path, sources)
    kw = dict(
        cache=cache,
        root=root,
        lengths=(1000, 3000),
        load_tokenizer=lambda path: FakeTokenizer(),
        check_ruler=False,
    )
    first = {p.name: p.read_bytes() for p in long_prompt.build_stream(STREAM, **kw)}
    second = {p.name: p.read_bytes() for p in long_prompt.build_stream(STREAM, **kw)}
    assert first == second and "index.json" in first
    path, ids = workloads.resolve(STREAM, "llama-3.1-8b", root=root)
    assert len(ids) == 1000 and path.suffix == ".json"
    index = json.loads(first["index.json"])
    assert any("per-length" in w for w in index["models"]["llama-3.1-8b"]["warnings"])
    lines = long_prompt.verify_long_stream(STREAM, root=root)
    assert any("per-length prompts [1000, 3000] ok" in line for line in lines)


def test_ruler_pins_and_licence_recorded(sources: dict) -> None:
    ruler = sources["ruler"]
    assert re.fullmatch(r"[0-9a-f]{40}", ruler["commit"])
    assert ruler["licence"]["spdx"] == "Apache-2.0"
    assert set(ruler["files"]) >= {"LICENSE", "scripts/data/synthetic/niah.py"}
    assert all(re.fullmatch(r"[0-9a-f]{64}", v) for v in ruler["files"].values())


def test_licence_copy_is_the_pinned_file(sources: dict) -> None:
    copy_ = workloads.MANIFESTS_ROOT / STREAM / "LICENSE-RULER"
    assert workloads.file_sha256(copy_) == sources["ruler"]["files"]["LICENSE"]


def test_check_ruler_files_detects_a_changed_file(tmp_path: Path, sources: dict) -> None:
    root = tmp_path / "manifests"
    (root / STREAM).mkdir(parents=True)
    pinned = copy.deepcopy(sources)
    pinned["ruler"]["files"] = {"LICENSE": "0" * 64}
    (root / STREAM / "sources.json").write_text(json.dumps(pinned), encoding="utf-8")
    directory = tmp_path / "ruler"
    directory.mkdir()
    with pytest.raises(long_prompt.LongPromptError, match="missing"):
        long_prompt.check_ruler_files(STREAM, directory, root)
    (directory / "LICENSE").write_text("changed", encoding="utf-8")
    with pytest.raises(long_prompt.LongPromptError, match="does not match"):
        long_prompt.check_ruler_files(STREAM, directory, root)


def test_tokenizer_pins_equal_natural_v1(sources: dict) -> None:
    natural = workloads.load_sources("natural-v1")
    assert sources["tokenizers"] == natural["tokenizers"]


def test_suite_lengths_are_the_shapes_of_the_long_prompt_suite() -> None:
    suite = config.load_workload("long-prompt")
    assert suite.manifest.stream == STREAM
    assert lp.suite_input_lengths() == list(LENGTHS)


# ---- committed manifests ---------------------------------------------------------------------


def _committed() -> list[Path]:
    sdir = workloads.MANIFESTS_ROOT / STREAM
    return sorted(p for p in sdir.glob("*.json") if re.fullmatch(r"[0-9a-f]{64}\.json", p.name))


@pytest.mark.skipif(not _committed(), reason="long-prompt-v1 manifests are not built")
def test_committed_manifests_verify() -> None:
    lines = long_prompt.verify_long_stream(STREAM)
    assert any("per-length prompts" in line for line in lines)
    for path in _committed():
        assert path.stat().st_size < 2 * 1024 * 1024


@pytest.mark.skipif(not _committed(), reason="long-prompt-v1 manifests are not built")
def test_committed_index_resolves_every_model() -> None:
    for model in ("llama-3.2-1b", "llama-3.1-8b", "llama-3.1-70b"):
        _, ids = workloads.resolve(STREAM, model)
        assert len(ids) == 16384


@pytest.mark.skipif(not _committed(), reason="long-prompt-v1 manifests are not built")
def test_committed_manifests_match_a_rebuild_from_pieces() -> None:
    data = json.loads(_committed()[0].read_text(encoding="utf-8"))
    sources = workloads.load_sources(STREAM)
    assert data["parts"]["texts"] == lp.task_texts(sources)
    assert data["source"]["ruler"] == sources["ruler"]
