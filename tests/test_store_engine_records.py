"""I-1: the store records what the adapter knows (model path, build, patches, refined AMX)."""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from bench import config as c
from bench import store
from bench.artifacts import ArtifactMissing
from bench.engines import llamacpp, vllm
from bench.engines.base import CellPlan
from bench.engines.fake import FakeEngine

STARTED = datetime(2026, 11, 30, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def empty_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BENCH_BUILD_ROOT", str(tmp_path / "builds"))
    monkeypatch.setenv("BENCH_MODEL_ROOT", str(tmp_path / "models"))


def _plan(
    engine_key: str, checkpoint: str = "q8", engine: c.EngineConfig | None = None
) -> CellPlan:
    engine = engine or c.load_engine(engine_key)
    model = c.load_model("llama-3.2-1b")
    suite = c.load_workload("smoke")
    shape = suite.shape("32x8")
    cell = c.Cell(engine_key, model.key, checkpoint, "ddr-1s", suite.key, shape.id, 32, 8)
    return CellPlan(
        cell=cell,
        run_id=cell.run_id(STARTED),
        engine=engine,
        model=model,
        shape=shape,
        protocol=c.Protocol(),
        manifest_sha256="0" * 64,
    )


def test_base_hooks_keep_the_fake_engine_on_its_own_inputs() -> None:
    plan = _plan("fake")
    engine = FakeEngine(plan.engine)
    assert engine.model_path(plan) is None
    assert engine.build_block(plan) is None
    assert engine.amx_expected(plan) == dict(plan.cell.amx_expected)
    warnings: list[dict[str, Any]] = []
    block = store._engine_block(plan, engine, warnings)
    assert block["build"] is None and warnings == []  # the fake engine has nothing to build


def test_missing_build_and_model_artifacts_are_named() -> None:
    plan = _plan("llamacpp")
    engine = llamacpp.ENGINE(plan.engine)
    with pytest.raises(ArtifactMissing, match="bench prepare llama-3.2-1b --checkpoint q8"):
        engine.model_path(plan)
    warnings: list[dict[str, Any]] = []
    block = store._engine_block(plan, engine, warnings)
    assert block["build"] is None
    assert [w["code"] for w in warnings] == ["build_not_recorded"]
    assert "bench build llamacpp" in warnings[0]["message"]


def test_refined_amx_expected_comes_from_the_adapter() -> None:
    config = c.load_engine("llamacpp")
    no_repack = dataclasses.replace(config, settings={**config.settings, "repack": False})
    plan = _plan("llamacpp", engine=no_repack)
    assert llamacpp.ENGINE(plan.engine).amx_expected(plan)["prefill"] is False  # ADR-030


def test_patch_records_replace_the_placeholders() -> None:
    plan = _plan("vllm-hbm")
    engine = vllm.ENGINE(plan.engine)
    record = {"path": "patches/vllm-cpu-worker-hbm.patch", "sha256": "a" * 64,
              "applied_file_sha256": "b" * 64}  # fmt: skip
    engine.patch_records = (record,)
    block = store._engine_block(plan, engine, [])
    assert block["patches"] == [record]


def test_vllm_model_path_is_the_prepared_snapshot() -> None:
    plan = _plan("vllm")
    engine = vllm.ENGINE(plan.engine)
    with pytest.raises(ArtifactMissing, match="bench prepare"):
        engine.model_path(plan)


def test_bench_run_refuses_before_reserving_when_the_model_is_not_prepared(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from bench import cli

    results = tmp_path / "results"
    code = cli.main(
        [
            "run", "--engine", "llamacpp", "--model", "llama-3.2-1b", "--checkpoint", "q8",
            "--placement", "ddr-1s", "--workload", "smoke", "--shape", "32x8",
            "--results-root", str(results),
        ]
    )  # fmt: skip
    assert code != 0
    assert "bench prepare llama-3.2-1b --checkpoint q8" in capsys.readouterr().err
    assert not any(results.rglob("run.yaml"))  # no run directory was reserved
