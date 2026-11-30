"""ADR-026: build and model stores."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench import artifacts as a
from bench import config as c

SHA = "ab" * 32


def _build(directory: Path, engine_key: str, **extra: object) -> None:
    directory.mkdir(parents=True)
    (directory / "bin").mkdir()
    (directory / "bin" / "prog").write_bytes(b"x")
    record = {
        "schema": "bench.build/1",
        "engine": engine_key,
        "programs": {"prog": {"path": "bin/prog", "sha256": SHA}},
        **extra,
    }
    (directory / "build.json").write_text(json.dumps(record), encoding="utf-8")


def test_build_key_prefers_the_image_digest_then_the_commit() -> None:
    vllm, llamacpp = c.load_engine("vllm"), c.load_engine("llamacpp")
    assert vllm.pin.image_digest is not None
    assert a.build_key(vllm) == vllm.pin.image_digest.removeprefix("sha256:")[:12]
    assert a.build_key(llamacpp) == "2924a0e26b10"  # configs/engines/llamacpp.yaml pin (ADR-002)


def test_roots_follow_the_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("BENCH_BUILD_ROOT", raising=False)
    monkeypatch.delenv("BENCH_MODEL_ROOT", raising=False)
    monkeypatch.setenv("BENCH_CACHE", str(tmp_path / "cache"))
    assert a.build_root() == tmp_path / "cache" / "builds"
    assert a.model_root() == tmp_path / "cache" / "models"
    monkeypatch.setenv("BENCH_BUILD_ROOT", str(tmp_path / "b"))
    monkeypatch.setenv("BENCH_MODEL_ROOT", str(tmp_path / "m"))
    assert a.build_root() == tmp_path / "b" and a.model_root() == tmp_path / "m"


def test_load_build_returns_programs_and_names_the_command_when_missing(tmp_path: Path) -> None:
    engine = c.load_engine("llamacpp")
    with pytest.raises(a.ArtifactMissing, match="bench build llamacpp"):
        a.load_build(engine, tmp_path)
    _build(a.build_dir(engine, tmp_path), "llamacpp")
    path, sha = a.load_build(engine, tmp_path).program("prog")
    assert path == tmp_path / "llamacpp" / "2924a0e26b10" / "bin" / "prog" and sha == SHA


@pytest.mark.parametrize(
    "change",
    [
        {"engine": "tinyllama"},
        {"schema": "other"},
        {"programs": {"prog": {"path": "/abs/prog", "sha256": SHA}}},
        {"programs": {"prog": {"path": "../escape", "sha256": SHA}}},
        {"programs": {"prog": {"path": "bin/prog", "sha256": "short"}}},
        {"programs": {}},
    ],
)
def test_load_build_rejects_malformed_records(tmp_path: Path, change: dict) -> None:
    engine = c.load_engine("llamacpp")
    _build(a.build_dir(engine, tmp_path), "llamacpp", **change)
    with pytest.raises(a.ArtifactError):
        a.load_build(engine, tmp_path)


def test_model_artifact_round_trip_and_mismatch(tmp_path: Path) -> None:
    with pytest.raises(a.ArtifactMissing, match="bench prepare llama-3.2-1b --checkpoint q8"):
        a.load_model_artifact("llama-3.2-1b", "q8", "llamacpp", tmp_path)
    directory = a.model_dir("llama-3.2-1b", "q8", "llamacpp", tmp_path)
    directory.mkdir(parents=True)
    record = {
        "schema": "bench.artifact/1",
        "model": "llama-3.2-1b",
        "class": "q8",
        "family": "llamacpp",
        "files": {"gguf": {"path": "model.gguf", "sha256": SHA}},
    }
    (directory / "artifact.json").write_text(json.dumps(record), encoding="utf-8")
    art = a.load_model_artifact("llama-3.2-1b", "q8", "llamacpp", tmp_path)
    assert art.file("gguf") == directory / "model.gguf"
    record["class"] = "fp32"
    (directory / "artifact.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(a.ArtifactError, match="`class`"):
        a.load_model_artifact("llama-3.2-1b", "q8", "llamacpp", tmp_path)


def test_keys_cannot_escape_the_store(tmp_path: Path) -> None:
    with pytest.raises(a.ArtifactError):
        a.model_dir("../x", "q8", "llamacpp", tmp_path)
