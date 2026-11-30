"""Engine adapter contract (bench.engines.base) with a trivial test subclass. No engine-specific
logic here."""

from __future__ import annotations

import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from bench import config as c
from bench.engines import (
    CellPlan,
    Command,
    Engine,
    EngineError,
    RankPlacement,
    ResolvedPlacement,
    RunPaths,
)

FIXTURES = Path(__file__).parent / "fixtures" / "trace"


class EchoEngine(Engine):
    """Runs the driver program through the current Python interpreter, nothing else."""

    family = "llamacpp"

    def command(self, cell: CellPlan, placement: ResolvedPlacement, paths: RunPaths) -> Command:
        argv = [sys.executable, self.config.driver.programs[cell.cell.checkpoint]]
        return Command(
            argv=argv + self.driver_arguments(cell, placement, paths),
            env=self.config.env,
            cwd=Path("."),
        )


def _placement(cpus_per_rank: int = 4, ranks: int = 1) -> ResolvedPlacement:
    return ResolvedPlacement(
        tier="ddr",
        sockets=ranks,
        policy="membind" if ranks == 1 else "interleave",
        treatment="ddr-1s" if ranks == 1 else "ddr-2s",
        ranks=tuple(
            RankPlacement(
                cpus=range(r * cpus_per_rank, (r + 1) * cpus_per_rank),
                cpu_nodes=(r,),
                mem_nodes=(r,),
            )
            for r in range(ranks)
        ),
    )


def _plan(**protocol) -> CellPlan:
    engine = c.load_engine("llamacpp")
    model = c.load_model("llama-3.2-1b")
    suite = c.load_workload("smoke")
    shape = suite.shape("32x8")
    cell = c.Cell("llamacpp", model.key, "fp32", "ddr-1s", suite.key, shape.id, 32, 8)
    run_id = cell.run_id(datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc))
    return CellPlan(
        cell=cell,
        run_id=run_id,
        engine=engine,
        model=model,
        shape=shape,
        protocol=c.Protocol(**protocol),
        manifest_sha256="b4366dcc6a65c1201bc6499f3cf4ab71f2d6cf063e78bd139e4ec7e9a72033a5",
    )


def test_dry_run_returns_the_exact_command_without_side_effects(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    engine = EchoEngine(c.load_engine("llamacpp"))
    plan = _plan()
    command = engine.dry_run(plan, _placement())
    assert list(tmp_path.iterdir()) == []
    assert command.argv[1] == "llamacpp_driver"
    args = list(command.argv[2:])
    expected = {
        "--run-id": "llamacpp_llama-3.2-1b_fp32_ddr-1s_smoke-32x8_20261130T120000Z",
        "--model": "<model-artifact>",
        "--manifest": "<manifest>",
        "--manifest-sha256": plan.manifest_sha256,
        "--input-tokens": "32",
        "--output-tokens": "8",
        "--context-cap": "128",
        "--warmup-requests": "1",
        "--measured-requests": "6",
        "--prewarm-seconds": "30",
        "--perf-cycle": "mem,compute,none",
        "--threads": "4",
        "--output-dir": str(Path("<results>") / plan.run_id),
    }
    assert dict(zip(args[0::2], args[1::2], strict=True)) == expected
    assert command.env == {}
    assert "--context-cap 128" in command.render()
    assert command.to_dict()["argv"] == list(command.argv)


def test_optional_driver_arguments_and_thread_policy() -> None:
    engine = EchoEngine(c.load_engine("llamacpp"))
    paths = RunPaths(
        Path("/r"), Path("/m.gguf"), Path("/ids.json"), control_pipe=Path("/r/control")
    )
    command = engine.dry_run(_plan(), _placement(), paths)
    assert command.argv[-2:] == ("--control-pipe", "/r/control")
    assert engine.threads_per_rank(_placement(cpus_per_rank=6, ranks=2)) == 6

    config = c.load_engine("llamacpp")
    settings = dict(config.settings, thread_policy="all-cores-but-one", prefill_batch=256)
    tuned = EchoEngine(
        c.EngineConfig(
            **{**{f: getattr(config, f) for f in config.__slots__}, "settings": settings}
        )
    )
    argv = tuned.dry_run(_plan(), _placement()).argv
    assert argv[argv.index("--threads") + 1] == "3"
    assert argv[argv.index("--prefill-batch") + 1] == "256"
    with pytest.raises(EngineError, match="leaves no thread"):
        tuned.threads_per_rank(_placement(cpus_per_rank=1))


def test_family_mismatch_is_refused() -> None:
    with pytest.raises(EngineError, match="family"):
        EchoEngine(c.load_engine("vllm"))


def test_describe_is_provenance() -> None:
    info = EchoEngine(c.load_engine("llamacpp")).describe()
    assert info["pin"]["commit"] == "2924a0e26b10f75e3f970443d5fca204cea4cae1"
    assert (info["variant"], info["patched"]) == ("stock", False)
    assert info["settings"]["kv_dtype"] == {"fp32": "f32", "q8": "f16"}
    assert info["adapter"].endswith("EchoEngine")


def test_lifecycle_with_a_driver_that_copies_the_fixture_trace(tmp_path: Path) -> None:
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import shutil, sys\n"
        "out = sys.argv[sys.argv.index('--output-dir') + 1]\n"
        f"shutil.copytree({str(FIXTURES / 'valid')!r}, out, dirs_exist_ok=True)\n",
        encoding="utf-8",
    )
    (tmp_path / "model.gguf").write_bytes(b"")
    (tmp_path / "ids.json").write_text("[]", encoding="utf-8")
    config = c.load_engine("llamacpp")
    programs = {"fp32": str(driver), "q8": str(driver)}
    fields = {f: getattr(config, f) for f in config.__slots__}
    engine = EchoEngine(
        c.EngineConfig(**{**fields, "driver": c.DriverRef(source="test", programs=programs)})
    )
    plan = _plan()
    paths = RunPaths(tmp_path / "run", tmp_path / "model.gguf", tmp_path / "ids.json")

    engine.prepare_cell(plan, paths)
    process = engine.launch(engine.command(plan, _placement(), paths), paths)
    assert engine.teardown(process) == 0
    collected = engine.collect(paths, cell=plan)
    assert collected.problems == []
    assert len(collected.requests) == 7
    assert collected.driver_info["resolved"]["threads"] == 4
    assert (paths.engine_dir / "stderr.log").exists()


def test_collect_reports_missing_files_as_problems(tmp_path: Path) -> None:
    engine = EchoEngine(c.load_engine("llamacpp"))
    paths = RunPaths(tmp_path, tmp_path / "m", tmp_path / "i")
    shutil.copy(FIXTURES / "valid" / "requests.jsonl", tmp_path / "requests.jsonl")
    collected = engine.collect(paths)
    assert {p.code for p in collected.problems} == {"missing_file"}
    assert len(collected.problems) == 3


def test_prepare_cell_needs_inputs(tmp_path: Path) -> None:
    engine = EchoEngine(c.load_engine("llamacpp"))
    with pytest.raises(EngineError, match="model artifact not found"):
        engine.prepare_cell(
            _plan(), RunPaths(tmp_path / "run", tmp_path / "nope", tmp_path / "ids")
        )


def test_resolved_placement_contract() -> None:
    placement = _placement(cpus_per_rank=2, ranks=2)
    assert placement.cpus == (0, 1, 2, 3)
    assert placement.mem_nodes == (0, 1)
    assert ResolvedPlacement.from_dict(placement.to_dict()) == placement
    with pytest.raises(ValueError, match="policy"):
        ResolvedPlacement(tier="hbm", sockets=1, ranks=placement.ranks[:1], policy="bind")
    with pytest.raises(ValueError, match="cpus"):
        RankPlacement(cpus=(), cpu_nodes=(0,), mem_nodes=(0,))
    with pytest.raises(ValueError, match="sockets"):
        ResolvedPlacement(tier="hbm", sockets=True, ranks=placement.ranks[:1], policy="membind")
