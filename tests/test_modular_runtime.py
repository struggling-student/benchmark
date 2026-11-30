from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bench.legacy_config import config_from_mapping, load_model_manifest
from bench.preparation import prepare_model, sha256_file
from bench.telemetry import (
    DockerTelemetryCollector,
    NvidiaTelemetryCollector,
    ProcessTelemetryCollector,
    RaplTelemetryCollector,
)
from bench.workloads import build_native_workload_manifest, build_workload_manifest

ROOT = Path(__file__).parents[1]


def _config(**overrides: Any):
    values: dict[str, Any] = {
        "experiment_name": "modular-test",
        "benchmark_type": "serving",
        "backend": "llamacpp",
        "model_id": "test/model",
        "tokenizer_id": "test/model",
        "dtype": "float16",
        "number_of_prompts": 2,
        "input_length": 4,
        "output_length": 2,
        "temperature": 0.0,
        "top_p": 1.0,
        "ignore_eos": True,
        "maximum_concurrency": 1,
        "request_rate": None,
        "artifact_format": "gguf",
        "artifact_path": "/models/model.gguf",
        "provider": "native",
        "hardware_type": "cpu",
        "gpu_layers": 0,
        "thread_count": 4,
        "batch_size": 32,
        "ubatch_size": 16,
        "parallel_slots": 1,
    }
    values.update(overrides)
    return config_from_mapping(values)


class _Tokenizer:
    all_special_ids = [0]
    vocab_size = 32

    def decode(self, token_ids: list[int], **_: Any) -> str:
        return " ".join(str(value) for value in token_ids)

    def encode(self, text: str, **_: Any) -> list[int]:
        return [int(value) for value in text.split()]


def test_workload_manifest_is_deterministic_and_exact_length() -> None:
    config = _config()
    first = build_workload_manifest(config, tokenizer=_Tokenizer())
    second = build_workload_manifest(config, tokenizer=_Tokenizer())

    assert first == second
    assert {prompt["token_count"] for prompt in first["prompts"]} == {4}
    assert len(first["sha256"]) == 64

    native = build_native_workload_manifest(
        _config(benchmark_type="offline", temperature=None, top_p=None, ignore_eos=None)
    )
    assert native["kind"] == "backend_native_shape"
    assert native["number_of_prompts"] == 2


def test_telemetry_collectors_keep_process_docker_gpu_and_rapl_scopes_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "bench.telemetry._process_sample", lambda pid, tracked=None: (pid / 10, 12.0)
    )
    monkeypatch.setattr("bench.telemetry._docker_sample", lambda name: (3.0, len(name)))
    monkeypatch.setattr("bench.telemetry._gpu_sample", lambda: (4.0, 5.0, 6.0))
    energies = iter((10.0, 12.0))
    monkeypatch.setattr("bench.telemetry._rapl_energy", lambda: next(energies))

    assert ProcessTelemetryCollector(20).sample(1.0)["cpu_utilization_percent"] == 2.0
    assert DockerTelemetryCollector("container").sample(1.0)["rss_mib"] == 9
    assert NvidiaTelemetryCollector().sample(1.0)["power_draw_watts"] == 6.0
    rapl = RaplTelemetryCollector()
    assert rapl.sample(1.0)["package_power_watts"] is None
    assert rapl.sample(2.0)["package_power_watts"] == 2.0


def test_model_preparation_records_revision_hashes_and_quantization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = load_model_manifest(ROOT / "configs/models/llama32_1b.yaml")
    snapshot = tmp_path / "cache/models--test/snapshots" / ("c" * 40)
    snapshot.mkdir(parents=True)
    converter = tmp_path / "convert.py"
    converter.write_text("# converter", encoding="utf-8")
    monkeypatch.setenv("LLAMA_CPP_CONVERT_SCRIPT", str(converter))
    monkeypatch.setattr("bench.preparation._snapshot", lambda *args, **kwargs: snapshot)

    def fake_run(command: list[str], log: Path) -> None:
        del log
        if "--outfile" in command:
            output = Path(command[command.index("--outfile") + 1])
        else:
            output = Path(command[-2])
        output.write_bytes(("artifact:" + command[-1]).encode())

    monkeypatch.setattr("bench.preparation._run", fake_run)
    manifest = prepare_model(
        model,
        provider_name="native",
        variants=("f16", "q8_0"),
        artifact_root=tmp_path / "artifacts",
        cache_root=tmp_path / "cache",
    )

    assert manifest["resolved_revision"] == "c" * 40
    assert set(manifest["artifacts"]) == {"f16", "q8_0"}
    assert all(len(value["sha256"]) == 64 for value in manifest["artifacts"].values())
    assert manifest["tool_provenance"]["converter"]["sha256"]

    calls = 0

    def fail_if_called(command: list[str], log: Path) -> None:
        nonlocal calls
        del command, log
        calls += 1

    monkeypatch.setattr("bench.preparation._run", fail_if_called)
    reused = prepare_model(
        model,
        provider_name="native",
        variants=("f16", "q8_0"),
        artifact_root=tmp_path / "artifacts",
        cache_root=tmp_path / "cache",
    )
    assert calls == 0
    assert reused["artifacts"]["f16"]["reused"] is True
    assert reused["artifacts"]["q8_0"]["reused"] is True


def test_vllm_bf16_preparation_only_caches_the_source_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # llama31_8b's bf16 is vLLM-only; llama32_1b's also carries a GGUF artifact.
    model = load_model_manifest(ROOT / "configs/models/llama31_8b.yaml")
    snapshot = tmp_path / "cache/models--test/snapshots" / ("d" * 40)
    snapshot.mkdir(parents=True)
    monkeypatch.setattr("bench.preparation._snapshot", lambda *args, **kwargs: snapshot)

    def fail_if_called(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("snapshot-only preparation must not run GGUF tools")

    monkeypatch.setattr("bench.preparation._run", fail_if_called)

    manifest = prepare_model(
        model,
        provider_name="native",
        variants=("bf16",),
        artifact_root=tmp_path / "artifacts",
        cache_root=tmp_path / "cache",
    )

    assert manifest["resolved_revision"] == "d" * 40
    assert manifest["snapshot_path"] == str(snapshot)
    assert manifest["tool_provenance"] == {"operation": "huggingface_snapshot_only"}
    assert manifest["artifacts"] == {}


def test_bf16_gguf_is_converted_from_the_snapshot_not_from_the_f16_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = load_model_manifest(ROOT / "configs/models/llama32_1b.yaml")
    snapshot = tmp_path / "cache/models--test/snapshots" / ("e" * 40)
    snapshot.mkdir(parents=True)
    monkeypatch.setattr("bench.preparation._snapshot", lambda *args, **kwargs: snapshot)
    monkeypatch.setenv("LLAMA_CPP_CONVERT_SCRIPT", str(tmp_path / "convert_hf_to_gguf.py"))
    (tmp_path / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")

    commands: list[list[str]] = []

    def record(command: list[str], log: Path) -> None:
        commands.append(list(command))
        # The converter writes to the temporary path that follows --outfile.
        Path(command[command.index("--outfile") + 1]).write_bytes(b"GGUF")

    monkeypatch.setattr("bench.preparation._run", record)

    manifest = prepare_model(
        model,
        provider_name="native",
        variants=("bf16",),
        artifact_root=tmp_path / "artifacts",
        cache_root=tmp_path / "cache",
    )

    assert len(commands) == 1, "bf16 must not also build the f16 base"
    assert commands[0][-2:] == ["--outtype", "bf16"]
    assert str(snapshot) in commands[0]
    assert "llama-quantize" not in " ".join(commands[0])
    assert set(manifest["artifacts"]) == {"bf16"}
    record_bf16 = manifest["artifacts"]["bf16"]
    assert record_bf16["precision"] == "bfloat16"
    assert record_bf16["quantization"] is None
    assert record_bf16["path"].endswith("llama32-1b-instruct-bf16.gguf")


def test_preparing_one_variant_keeps_the_other_artifacts_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = load_model_manifest(ROOT / "configs/models/llama32_1b.yaml")
    snapshot = tmp_path / "cache/models--test/snapshots" / ("f" * 40)
    snapshot.mkdir(parents=True)
    monkeypatch.setattr("bench.preparation._snapshot", lambda *args, **kwargs: snapshot)
    monkeypatch.setenv("LLAMA_CPP_CONVERT_SCRIPT", str(tmp_path / "convert_hf_to_gguf.py"))
    (tmp_path / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")

    # An f16 GGUF already prepared from the same revision, with its manifest.
    model_root = tmp_path / "artifacts" / "llama32_1b"
    model_root.mkdir(parents=True)
    existing = model_root / "llama32-1b-instruct-f16.gguf"
    existing.write_bytes(b"EXISTING F16")
    (model_root / "artifact-manifest.json").write_text(
        json.dumps(
            {
                "model_id": model.model_id,
                "resolved_revision": "f" * 40,
                "artifacts": {
                    "f16": {
                        "path": str(existing),
                        "format": "gguf",
                        "precision": "float16",
                        "quantization": None,
                        "sha256": sha256_file(existing),
                        "size_bytes": existing.stat().st_size,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    def convert(command: list[str], log: Path) -> None:
        Path(command[command.index("--outfile") + 1]).write_bytes(b"NEW BF16")

    monkeypatch.setattr("bench.preparation._run", convert)

    manifest = prepare_model(
        model,
        provider_name="native",
        variants=("bf16",),
        artifact_root=tmp_path / "artifacts",
        cache_root=tmp_path / "cache",
    )

    assert set(manifest["artifacts"]) == {"bf16", "f16"}
    assert manifest["artifacts"]["f16"]["reused"] is True
    assert manifest["artifacts"]["bf16"]["reused"] is False
    assert existing.read_bytes() == b"EXISTING F16"
