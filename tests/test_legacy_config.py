from __future__ import annotations

from pathlib import Path

import pytest

from bench.legacy_config import (
    ConfigurationError,
    load_execution_profile,
    load_experiment,
    load_workload,
)

ROOT = Path(__file__).parents[1]


def test_vllm_profile_still_rejects_llamacpp_controls(tmp_path: Path) -> None:
    original = (
        ROOT / "configs/profiles/vllm_cpu_amx_hbm_flat.yaml"
    ).read_text(encoding="utf-8")
    profile = tmp_path / "vllm-threads.yaml"
    profile.write_text(
        original.replace("thread_count: null", "thread_count: 112"), encoding="utf-8"
    )

    with pytest.raises(ConfigurationError, match="llama.cpp execution controls"):
        load_execution_profile(profile)


def test_flat_single_tier_profile_requires_memory_binding(tmp_path: Path) -> None:
    original = (
        ROOT / "configs/profiles/llamacpp_cpu_amx_hbm_flat.yaml"
    ).read_text(encoding="utf-8")
    profile = tmp_path / "flat.yaml"
    profile.write_text(
        original.replace("memory_binding: hbm", "memory_binding: null"),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="requires an explicit memory_binding"):
        load_execution_profile(profile)


def test_flat_profile_can_select_discovered_ddr_tier(tmp_path: Path) -> None:
    original = (
        ROOT / "configs/profiles/llamacpp_cpu_amx_hbm_flat.yaml"
    ).read_text(encoding="utf-8")
    profile = tmp_path / "flat-ddr.yaml"
    profile.write_text(
        original.replace("memory_binding: hbm", "memory_binding: ddr").replace(
            "memory_type: hbm2e", "memory_type: ddr5"
        ),
        encoding="utf-8",
    )

    loaded = load_execution_profile(profile)

    assert loaded.memory_mode == "flat"
    assert loaded.memory_type == "ddr5"
    assert loaded.memory_binding == "ddr"


def test_legacy_monolithic_experiment_is_rejected(tmp_path: Path) -> None:
    legacy = tmp_path / "experiment.yaml"
    legacy.write_text("backend: vllm\nmodel_id: model\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="legacy monolithic"):
        load_experiment(legacy)


def test_unknown_workload_field_is_rejected(tmp_path: Path) -> None:
    workload = tmp_path / "workload.yaml"
    workload.write_text(
        """
schema_version: "2.0"
workload_key: smoke
benchmark_type: smoke
seed: 1
number_of_prompts: 1
input_length: 8
output_length: 4
repetitions: 1
warmup_runs: 0
telemetry_interval_ms: 1000
temperature: 0.0
top_p: 1.0
ignore_eos: true
request_rate: null
maximum_concurrency: 1
reqeust_rate: 2
""".lstrip(),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="reqeust_rate"):
        load_workload(workload)


def test_serving_workload_requires_rate(tmp_path: Path) -> None:
    workload = tmp_path / "serving.yaml"
    workload.write_text(
        """
schema_version: "2.0"
workload_key: serving_fixture
benchmark_type: serving
seed: 42
number_of_prompts: 2
input_length: 32
output_length: 16
temperature: 0.0
top_p: 1.0
ignore_eos: true
request_rate: null
maximum_concurrency: 1
repetitions: 1
warmup_runs: 0
telemetry_interval_ms: 1000
""".lstrip(),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="request_rate"):
        load_workload(workload)


def test_profile_rejects_cpu_gpu_offload(tmp_path: Path) -> None:
    profile_path = ROOT / "configs/profiles/llamacpp_cpu_amx_hbm_flat.yaml"
    original = profile_path.read_text(encoding="utf-8")
    profile = tmp_path / "profile.yaml"
    profile.write_text(original.replace("gpu_layers: 0", "gpu_layers: 4"), encoding="utf-8")

    with pytest.raises(ConfigurationError, match="CPU llama.cpp"):
        load_execution_profile(profile)


