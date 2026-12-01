"""Token-ID manifests (WP-2.1, ADR-015, ADR-023). No test needs the network or HF_TOKEN."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bench import cli, config, workloads
from bench.store import prompt_sha256

BOS = 128000
VOCAB = 128256
SHA = re.compile(r"^[0-9a-f]{64}$")
MODELS = ("llama-3.2-1b", "llama-3.1-8b", "llama-3.1-70b")
STREAM = "natural-v1"

CORPUS = (
    "Preface that is not part of the book.\r\n"
    "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\r\n"
    "\r\n\r\n\r\n"
    + " ".join(f"word{i % 97} Alpha{i % 13}, beta{i % 7}." for i in range(1500))
    + "   \r\n\r\n\r\n\r\nEnd of the story.\t \r\n"
    "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\r\n"
    "Licence text that is not part of the book.\r\n"
).encode()


class FakeTokenizer:
    """The `tokenizers.Tokenizer` surface that workloads uses; one id per whitespace word."""

    def __init__(self, salt: int = 0, special_at: int | None = None) -> None:
        self.salt, self.special_at = salt, special_at

    def token_to_id(self, token: str) -> int | None:
        return BOS if token == "<|begin_of_text|>" else None

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return VOCAB

    def encode(self, text: str, add_special_tokens: bool = True) -> SimpleNamespace:
        assert add_special_tokens is False
        ids = [zlib.crc32(f"{self.salt}{w}".encode()) % 100_000 + 1_000 for w in text.split()]
        if self.special_at is not None:
            ids[self.special_at] = BOS + 1
        return SimpleNamespace(ids=ids)


def _sources(
    digests: dict[str, str | None], *, raw: bytes | None = CORPUS, stream_length: int = 600
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "stream": STREAM,
        "stream_length": stream_length,
        "corpus": {
            "title": "Test book",
            "ebook": 1,
            "filename": "book.txt",
            "url": "https://example.invalid/book.txt",
            "raw_sha256": hashlib.sha256(raw).hexdigest() if raw else None,
            "size_bytes": len(raw) if raw else None,
        },
        "tokenizers": {
            model: {
                "repo": f"mirror/{model}",
                "revision": "r" * 40,
                "official": False,
                "mirror_of": f"official/{model}",
                "json_sha256": digest,
                "bos_token": "<|begin_of_text|>",
                "bos_id": BOS,
                "vocab_size": VOCAB,
                "warnings": (
                    ["byte identity with the gated repo not verified"]
                    if digest
                    else ["tokenizer could not be obtained (test)"]
                ),
            }
            for model, digest in digests.items()
        },
    }


class Env:
    def __init__(self, tmp: Path, digests: dict[str, str | None], raw: bytes | None = CORPUS):
        self.root = tmp / "manifests"
        self.cache = tmp / "cache"
        self.stream = self.root / STREAM
        self.stream.mkdir(parents=True)
        (self.cache / "corpus").mkdir(parents=True)
        if raw:
            (self.cache / "corpus" / "book.txt").write_bytes(raw)
        sources = _sources(digests, raw=raw)
        for digest in {d for d in digests.values() if d}:
            target = self.cache / "tokenizers" / digest
            target.mkdir(parents=True)
        self.sources = sources
        (self.stream / "sources.json").write_text(json.dumps(sources), encoding="utf-8")

    def build(self, **kwargs: Any) -> list[Path]:
        return workloads.build_stream(
            STREAM,
            cache=self.cache,
            root=self.root,
            lengths=kwargs.pop("lengths", [32, 128, 512]),
            load_tokenizer=kwargs.pop(
                "load_tokenizer", lambda path: FakeTokenizer(len(path.read_bytes()))
            ),
            **kwargs,
        )


def make_env(
    tmp_path: Path, tokenizers: dict[str, bytes | None], raw: bytes | None = CORPUS
) -> Env:
    """`tokenizers`: model -> fake tokenizer.json bytes (None = tokenizer not obtainable)."""
    digests = {m: (hashlib.sha256(b).hexdigest() if b else None) for m, b in tokenizers.items()}
    env = Env(tmp_path, digests, raw)
    for model, data in tokenizers.items():
        if data:
            (env.cache / "tokenizers" / digests[model] / "tokenizer.json").write_bytes(data)
    return env


@pytest.fixture
def env(tmp_path: Path) -> Env:
    # 8B and 70B share one tokenizer.json (one manifest); 1B differs (second manifest).
    return make_env(
        tmp_path,
        {"llama-3.2-1b": b"tok-one", "llama-3.1-8b": b"tok-shared", "llama-3.1-70b": b"tok-shared"},
    )


def _manifest_files(env: Env) -> list[Path]:
    return sorted(
        p for p in env.stream.glob("*.json") if p.name not in ("sources.json", "index.json")
    )


# ---- corpus cleaning -----------------------------------------------------------------------------


def test_clean_corpus_keeps_only_the_text_between_the_markers_and_normalises() -> None:
    text = workloads.clean_corpus(CORPUS)
    assert "Preface" not in text and "Licence text" not in text and "***" not in text
    assert text.startswith("word0 Alpha0, beta0.") and text.endswith("End of the story.")
    assert "\r" not in text and "\n\n\n" not in text and not re.search(r"[ \t]\n", text)
    assert workloads.clean_corpus(b"\xef\xbb\xbf" + CORPUS) == text  # BOM removed


@pytest.mark.parametrize(
    "raw",
    [
        b"no markers at all",
        b"*** START OF A\nx\n*** START OF B\ny\n*** END OF A\n",
        b"*** END OF A\nx\n*** START OF A\n",
        b"\xff\xfe not utf-8 *** START OF A\n*** END OF A\n",
    ],
)
def test_clean_corpus_refuses_what_the_rule_cannot_handle(raw: bytes) -> None:
    with pytest.raises(workloads.WorkloadError):
        workloads.clean_corpus(raw)


# ---- build ----------------------------------------------------------------------------------


def test_build_writes_one_manifest_per_distinct_tokenizer_hash(env: Env) -> None:
    env.build()
    files = _manifest_files(env)
    assert len(files) == 2  # 8B and 70B share a hash
    index = json.loads((env.stream / "index.json").read_text())
    shared = index["models"]["llama-3.1-8b"]["manifest"]
    assert shared == index["models"]["llama-3.1-70b"]["manifest"]
    assert shared != index["models"]["llama-3.2-1b"]["manifest"]
    data = json.loads((env.stream / shared).read_text())
    assert [s["model"] for s in data["tokenizer"]["sources"]] == ["llama-3.1-70b", "llama-3.1-8b"]


def test_rebuild_is_byte_identical(env: Env, tmp_path: Path) -> None:
    env.build()
    first = {p.name: p.read_bytes() for p in _manifest_files(env) + [env.stream / "index.json"]}
    env.build()
    second = {p.name: p.read_bytes() for p in _manifest_files(env) + [env.stream / "index.json"]}
    assert first == second
    assert all(blob.endswith(b"}\n") for blob in first.values())
    # A different directory (other root and cache path) gives the same manifest bytes.
    other = make_env(
        tmp_path / "other",
        {"llama-3.2-1b": b"tok-one", "llama-3.1-8b": b"tok-shared", "llama-3.1-70b": b"tok-shared"},
    )
    other.build()
    assert {p.name: p.read_bytes() for p in _manifest_files(other)} == {
        k: v for k, v in first.items() if k != "index.json"
    }


def test_every_length_hash_verifies_and_uses_the_store_definition(env: Env) -> None:
    env.build(lengths=[32, 128, 512])
    for path in _manifest_files(env):
        data = json.loads(path.read_text())
        ids = data["ids"]
        assert sorted(map(int, data["lengths"])) == [32, 128, 512, 600]
        for n, digest in data["lengths"].items():
            assert SHA.match(digest) and digest == prompt_sha256(ids, int(n))
        workloads.verify_manifest(data)
        assert data["bos_id"] == BOS == ids[0] and data["vocab_size"] == VOCAB
        assert data["stream_length"] == len(ids) == 600


def test_ids_have_exactly_one_bos_and_no_special_id_after_index_zero(env: Env) -> None:
    env.build()
    for path in _manifest_files(env):
        ids = json.loads(path.read_text())["ids"]
        assert ids[0] == BOS and ids.count(BOS) == 1
        assert max(ids[1:]) < BOS and min(ids) >= 0 and max(ids) < VOCAB


def test_prompts_are_prefix_nested(env: Env) -> None:
    env.build()
    path, ids = workloads.resolve(STREAM, "llama-3.1-8b", root=env.root)
    assert prompt_sha256(ids, 128)  # defined
    assert ids[:32] == ids[:128][:32]


def test_a_special_token_in_the_text_or_the_ids_is_refused(env: Env) -> None:
    with pytest.raises(workloads.WorkloadError, match="special-token literal"):
        workloads.tokenize_corpus("a <|eot_id|> b " * 100, FakeTokenizer(), 50)
    with pytest.raises(workloads.WorkloadError, match="id >="):
        workloads.tokenize_corpus("a b c " * 100, FakeTokenizer(special_at=5), 50)
    with pytest.raises(workloads.WorkloadError, match="needs"):
        workloads.tokenize_corpus("a b c", FakeTokenizer(), 50)


def test_the_bos_id_is_asserted_against_the_tokenizer() -> None:
    class Wrong(FakeTokenizer):
        def token_to_id(self, token: str) -> int | None:
            return 1

    with pytest.raises(workloads.WorkloadError, match="BOS id"):
        workloads.tokenize_corpus("a b c " * 100, Wrong(), 50)


def test_a_corpus_that_differs_from_the_pin_is_refused(env: Env) -> None:
    (env.cache / "corpus" / "book.txt").write_bytes(CORPUS + b"x")
    with pytest.raises(workloads.WorkloadError, match="does not match the pinned"):
        env.build()


def test_a_corpus_too_short_for_the_stream_fails_loudly(tmp_path: Path) -> None:
    short = b"*** START OF X\nonly a few words here\n*** END OF X\n"
    e = make_env(tmp_path, {"llama-3.2-1b": b"tok-one"}, raw=short)
    with pytest.raises(workloads.WorkloadError, match="needs"):
        e.build()


# ---- tamper detection ------------------------------------------------------------------------


def _loaded(env: Env) -> dict[str, Any]:
    env.build()
    return json.loads(_manifest_files(env)[0].read_text())


def test_verify_accepts_the_untouched_manifest(env: Env) -> None:
    workloads.verify_manifest(_loaded(env))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["ids"].__setitem__(100, d["ids"][100] + 1), "sha256 does not match"),
        (lambda d: d["ids"].__setitem__(599, d["ids"][599] + 1), "sha256 does not match"),
        (lambda d: d["lengths"].__setitem__("128", "0" * 64), "sha256 does not match"),
        (lambda d: d["lengths"].__setitem__("128", "xyz"), "not a sha256"),
        (lambda d: d["lengths"].__setitem__("601", "0" * 64), "outside"),
        (lambda d: d["lengths"].pop("600"), "full stream"),
        (lambda d: d["ids"].__setitem__(0, 5), "not the BOS"),
        (lambda d: d["ids"].__setitem__(10, BOS), "id >="),
        (lambda d: d["ids"].__setitem__(10, BOS + 3), "id >="),
        (lambda d: d["ids"].__setitem__(10, VOCAB + 1), "id >="),
        (lambda d: d["ids"].__setitem__(10, -1), "outside"),
        (lambda d: d.__setitem__("vocab_size", 1000), "outside"),
        (lambda d: d.__setitem__("schema_version", "9"), "schema_version"),
        (lambda d: d.pop("ids"), "ids"),
        (lambda d: d["tokenizer"].__setitem__("json_sha256", "short"), "json_sha256"),
    ],
)
def test_tampering_is_detected(env: Env, mutate: Any, message: str) -> None:
    data = _loaded(env)
    mutate(data)
    with pytest.raises(workloads.WorkloadError, match=message):
        workloads.verify_manifest(data)


def test_a_second_bos_is_detected_even_if_hashes_are_recomputed(env: Env) -> None:
    data = _loaded(env)
    data["ids"][50] = BOS
    data["lengths"] = {k: prompt_sha256(data["ids"], int(k)) for k in data["lengths"]}
    with pytest.raises(workloads.WorkloadError):
        workloads.verify_manifest(data)


def test_a_manifest_file_renamed_or_edited_is_refused_by_resolve(env: Env) -> None:
    env.build()
    path, _ids = workloads.resolve(STREAM, "llama-3.2-1b", root=env.root)
    data = json.loads(path.read_text())
    data["ids"][7] += 1
    path.write_text(workloads.canonical_json(data), encoding="utf-8")
    with pytest.raises(workloads.WorkloadError, match="sha256 does not match"):
        workloads.resolve(STREAM, "llama-3.2-1b", root=env.root)
    with pytest.raises(workloads.WorkloadError):
        workloads.verify_stream(STREAM, root=env.root)
    data["ids"][7] -= 1
    renamed = path.with_name("f" * 64 + ".json")
    renamed.write_text(workloads.canonical_json(data), encoding="utf-8")
    with pytest.raises(workloads.WorkloadError, match="file name"):
        workloads.manifest_ids(renamed)


# ---- index and resolution ------------------------------------------------------------------------


def test_resolve_returns_the_verified_path_and_ids(env: Env) -> None:
    env.build()
    for model in MODELS:
        path, ids = workloads.resolve(STREAM, model, root=env.root)
        assert path.parent == env.stream and len(ids) == 600
    lines = workloads.verify_stream(STREAM, root=env.root)
    assert len(lines) == 3 and all("ok" in line for line in lines)


def test_an_unobtainable_tokenizer_is_null_with_a_warning(tmp_path: Path) -> None:
    e = make_env(
        tmp_path, {"llama-3.2-1b": None, "llama-3.1-8b": b"tok-8", "llama-3.1-70b": b"tok-8"}
    )
    e.build()
    index = json.loads((e.stream / "index.json").read_text())
    entry = index["models"]["llama-3.2-1b"]
    assert entry["manifest"] is None and entry["tokenizer"]["json_sha256"] is None
    assert any("not recorded" in w for w in entry["warnings"])
    with pytest.raises(workloads.ManifestUnavailable, match="no manifest"):
        workloads.resolve(STREAM, "llama-3.2-1b", root=e.root)
    assert workloads.resolve(STREAM, "llama-3.1-8b", root=e.root)[1]
    assert any("no manifest" in line for line in workloads.verify_stream(STREAM, root=e.root))


def test_an_unpinned_corpus_builds_nothing_and_says_why(tmp_path: Path) -> None:
    e = make_env(tmp_path, {"llama-3.2-1b": b"tok-one"}, raw=None)
    e.build()
    assert _manifest_files(e) == []
    entry = json.loads((e.stream / "index.json").read_text())["models"]["llama-3.2-1b"]
    assert entry["manifest"] is None
    assert any("corpus" in w for w in entry["warnings"])


def test_a_missing_tokenizer_file_only_skips_its_manifest(env: Env) -> None:
    (
        env.cache
        / "tokenizers"
        / env.sources["tokenizers"]["llama-3.2-1b"]["json_sha256"]
        / "tokenizer.json"
    ).unlink()
    env.build()
    index = json.loads((env.stream / "index.json").read_text())["models"]
    assert index["llama-3.2-1b"]["manifest"] is None
    assert any("fetch-tokenizers" in w for w in index["llama-3.2-1b"]["warnings"])
    assert index["llama-3.1-8b"]["manifest"] is not None


def test_a_tokenizer_file_that_differs_from_the_pin_is_refused(env: Env) -> None:
    digest = env.sources["tokenizers"]["llama-3.2-1b"]["json_sha256"]
    (env.cache / "tokenizers" / digest / "tokenizer.json").write_bytes(b"swapped")
    with pytest.raises(workloads.WorkloadError, match="pinned sha256"):
        env.build()


def test_index_only_lists_only_manifests_that_exist(env: Env) -> None:
    env.build()
    (env.stream / "index.json").unlink()
    env.build(index_only=True)
    index = json.loads((env.stream / "index.json").read_text())["models"]
    assert all(entry["manifest"] for entry in index.values())
    _manifest_files(env)[0].unlink()
    env.build(index_only=True)
    index = json.loads((env.stream / "index.json").read_text())["models"]
    assert sum(entry["manifest"] is None for entry in index.values()) in (1, 2)


@pytest.mark.parametrize(
    ("stream", "model", "message"),
    [
        (None, "llama-3.2-1b", "no manifest stream"),
        ("long-prompt-v1", "llama-3.2-1b", "not built"),
        (STREAM, "llama-3.9-1t", "no entry"),
    ],
)
def test_resolve_reports_unavailable_manifests(
    env: Env, stream: str | None, model: str, message: str
) -> None:
    env.build()
    with pytest.raises(workloads.ManifestUnavailable, match=message):
        workloads.resolve(stream, model, root=env.root)


# ---- bench.cli integration -----------------------------------------------------------------------


def _cli_manifest(family: str, shape_label: str = "32x8") -> Any:
    suite = config.load_workload("smoke")
    model = config.load_model("llama-3.2-1b")
    return cli._manifest(
        argparse.Namespace(manifest=None), suite, model, suite.shape(shape_label), family
    )


def test_cli_uses_the_resolved_manifest_and_falls_back_only_for_the_fake_engine(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workloads, "MANIFESTS_ROOT", env.root)
    with pytest.raises(cli.CliError, match="need one"):
        _cli_manifest("vllm")  # nothing built: real engines refuse (ADR-022)
    assert _cli_manifest("fake").synthetic is True
    env.build(lengths=[32, 128])
    for family in ("fake", "vllm"):
        info = _cli_manifest(family)
        assert info.synthetic is False and info.path is not None
        ids = json.loads(info.path.read_text())["ids"]
        assert info.prompt_sha256 == prompt_sha256(ids, 32)
        assert info.file_sha256 == hashlib.sha256(info.path.read_bytes()).hexdigest()


# ---- the committed files -------------------------------------------------------------------------


def test_suite_lengths_cover_every_shape_including_the_xl_shape() -> None:
    lengths = workloads.suite_lengths()
    assert 130944 in lengths and 32 in lengths and lengths == sorted(set(lengths))
    sources = workloads.load_sources(STREAM)
    assert sources["stream_length"] >= max(lengths)


def test_every_suite_names_a_stream() -> None:
    for key in config.config_keys("workload"):
        suite = config.load_workload(key)
        assert suite.manifest.stream == ("long-prompt-v1" if key == "long-prompt" else STREAM)


def test_tokenizer_hashes_of_the_three_models_are_recorded_or_null_with_a_warning() -> None:
    sources = workloads.load_sources(STREAM)
    assert sorted(sources["tokenizers"]) == sorted(MODELS)
    for model in MODELS:
        record = sources["tokenizers"][model]
        digest = record["json_sha256"]
        assert digest is None or SHA.match(digest)
        if digest is None:
            assert record["warnings"], f"{model}: null hash needs a warning"
        else:
            assert re.fullmatch(r"[0-9a-f]{40}", record["revision"])
            if record["official"]:
                # the official repository (the 1B since 2026-12-01): no mirror
                assert record["mirror_of"] is None and record["repo"].startswith("meta-llama/")
            else:
                assert record["mirror_of"]
                assert any("not verified" in w for w in record["warnings"])
        assert record["bos_id"] == BOS and record["vocab_size"] == VOCAB
    # The 70B pin is the revision of the model config (one source of truth for comparability).
    assert (
        sources["tokenizers"]["llama-3.1-70b"]["revision"]
        == config.load_model("llama-3.1-70b").revision
    )


def test_the_committed_index_matches_sources_and_every_committed_manifest_verifies() -> None:
    lines = workloads.verify_stream(STREAM)
    assert len(lines) == len(MODELS)
    index = json.loads((workloads.MANIFESTS_ROOT / STREAM / "index.json").read_text())
    built = [e["manifest"] for e in index["models"].values() if e["manifest"]]
    if not built:
        for entry in index["models"].values():
            assert entry["warnings"], "a null manifest needs a warning naming the reason"
        pytest.skip("no manifest committed yet (corpus not pinned: see sources.json warnings)")
    for name in built:
        ids = workloads.manifest_ids(workloads.MANIFESTS_ROOT / STREAM / name)
        assert len(ids) == workloads.load_sources(STREAM)["stream_length"]


# --- prompt_file: nested and per-length layouts (ADR-025 manager amendment) -----------------------


def test_prompt_file_per_length_is_exact_and_cached(tmp_path: Path) -> None:
    from bench.store import prompt_sha256
    from bench.workloads import prompt_file, resolve

    source, _ = resolve("long-prompt-v1", "llama-3.1-8b")
    data = json.loads(source.read_text(encoding="utf-8"))
    for key, entry in data["prompts"].items():
        n = int(key)
        path, ids = prompt_file(source, n, cache=tmp_path)
        assert len(ids) == n and prompt_sha256(ids) == entry["sha256"]
        assert path == tmp_path / "prompts" / f"{entry['sha256']}.json"
        # the driver contract: ids[:input_tokens] of the file it is given is the prompt
        assert json.loads(path.read_text(encoding="utf-8"))["ids"][:n] == ids
    # a tampered cache entry is rewritten, not trusted
    path, ids = prompt_file(source, 16384, cache=tmp_path)
    path.write_text('{"ids": [1, 2, 3]}', encoding="utf-8")
    again, _ = prompt_file(source, 16384, cache=tmp_path)
    assert json.loads(again.read_text(encoding="utf-8"))["ids"] == ids


def test_prompt_file_per_length_rejects_unknown_length(tmp_path: Path) -> None:
    from bench.workloads import WorkloadError, prompt_file, resolve

    source, _ = resolve("long-prompt-v1", "llama-3.2-1b")
    with pytest.raises(WorkloadError, match="no prompt of length 1000"):
        prompt_file(source, 1000, cache=tmp_path)


# --- corpus fetch: direct file and Hugging Face CSV container (ADR-023 amendment) -----------------


def _csv_container(raw: bytes, *, extra_rows: int = 2) -> bytes:
    import csv
    import io

    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["id", "title", "author", "text"])
    for k in range(extra_rows):
        writer.writerow([str(900 + k), "'Other'", "'Someone'", repr(b"other book")])
    writer.writerow(["7", "'Test book'", "'Author'", repr(raw)])
    return out.getvalue().encode("utf-8")


def _pin_container(env: Env, container: bytes) -> None:
    env.sources["corpus"]["container"] = {
        "kind": "hf-dataset-csv",
        "repo": "someone/books",
        "revision": "c" * 40,
        "path": "books.csv",
        "sha256": hashlib.sha256(container).hexdigest(),
        "size_bytes": len(container),
        "row_column": "id",
        "row_value": "7",
        "text_column": "text",
    }
    (env.stream / "sources.json").write_text(json.dumps(env.sources), encoding="utf-8")


def test_fetch_corpus_extracts_the_pinned_book_from_a_csv_container(tmp_path: Path) -> None:
    env = Env(tmp_path, {"m": "a" * 64}, raw=None)
    env.sources = _sources({"m": "a" * 64})  # corpus pin = CORPUS, file not in the cache
    container = _csv_container(CORPUS)
    _pin_container(env, container)
    calls: list[tuple[str, int]] = []

    def download(url: str, limit: int) -> bytes:
        calls.append((url, limit))
        return container

    path = workloads.fetch_corpus(STREAM, cache=env.cache, root=env.root, download=download)
    assert path.read_bytes() == CORPUS
    assert calls == [
        (
            f"https://huggingface.co/datasets/someone/books/resolve/{'c' * 40}/books.csv",
            len(container),
        )
    ]
    # second call: everything cached and verified, no download
    workloads.fetch_corpus(STREAM, cache=env.cache, root=env.root, download=download)
    assert len(calls) == 1


def test_fetch_corpus_refuses_a_container_or_book_that_differs_from_its_pin(tmp_path: Path) -> None:
    env = Env(tmp_path, {"m": "a" * 64}, raw=None)
    env.sources = _sources({"m": "a" * 64})
    container = _csv_container(CORPUS)
    _pin_container(env, container)
    with pytest.raises(workloads.WorkloadError, match="does not match its pin"):
        workloads.fetch_corpus(
            STREAM, cache=env.cache, root=env.root, download=lambda u, n: container + b"x"
        )
    other = _csv_container(CORPUS + b"tampered")
    _pin_container(env, other)  # container pin matches, the book inside does not
    with pytest.raises(workloads.WorkloadError, match="corpus does not match its pin"):
        workloads.fetch_corpus(STREAM, cache=env.cache, root=env.root, download=lambda u, n: other)


@pytest.mark.parametrize(
    "text",
    ["'not bytes'", "b'ok' + __import__('os').getcwd()", "plain text", "b'unterminated"],
)
def test_extract_csv_book_accepts_only_a_bytes_literal(text: str) -> None:
    data = ("id,text\n7," + json.dumps(text) + "\n").encode("utf-8")
    with pytest.raises(workloads.WorkloadError):
        workloads.extract_csv_book(data, row_column="id", row_value="7", text_column="text")


def test_extract_csv_book_needs_exactly_one_row() -> None:
    data = _csv_container(CORPUS, extra_rows=0) + b"7,x,y,\"b'dup'\"\n"
    with pytest.raises(workloads.WorkloadError, match="2 rows"):
        workloads.extract_csv_book(data, row_column="id", row_value="7", text_column="text")
