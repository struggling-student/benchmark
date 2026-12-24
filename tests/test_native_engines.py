"""The llama.cpp and TinyLlama.c adapters (WP-3.6): dry-run command dumps against golden files for
every placement x topology fixture x engine x checkpoint, settings variations, the no-node-literal
scan and one lifecycle through stub `numactl` and driver programs. Nothing here runs an engine or a
compiler.

Golden files: `tests/fixtures/engines/<engine>/<fixture>.txt`. They change only when the command
line changes on purpose; regenerate and review the diff with

    BENCH_UPDATE_GOLDEN=1 .venv/bin/python -m pytest tests/test_native_engines.py -q
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from bench import artifacts as a
from bench import config as c
from bench.engines import llamacpp, tinyllama
from bench.engines.base import CellPlan, EngineError, RunPaths
from bench.placement import PlacementError, resolve
from bench.topology import Topology, discover, format_cpulist

ROOT = Path(__file__).parent
TOPOLOGIES = ROOT / "fixtures" / "topology"
GOLDEN = ROOT / "fixtures" / "engines"
TRACE = ROOT / "fixtures" / "trace" / "valid"
SRC = ROOT.parent / "src" / "bench"
UPDATE = bool(os.environ.get("BENCH_UPDATE_GOLDEN"))
SHA = "ab" * 32
STARTED = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
FIXTURES = [
    "quadrant-flat",
    "quadrant-flat-interleaved",
    "quadrant-flat-smt",
    "snc4-flat",
    "cache",
    "laptop",
]
PLACEMENTS = ["hbm-1s", "hbm-2s", "ddr-1s", "ddr-2s", "hybrid-1s", "hybrid-2s"]
ENGINES = {"llamacpp": llamacpp.ENGINE, "tinyllama": tinyllama.ENGINE}
#: Engine configs with golden dumps: the stock ones plus the labelled `hybrid-rows` variant.
GOLDEN_ENGINES = {**ENGINES, "tinyllama-rows": tinyllama.ENGINE}


@pytest.fixture(autouse=True)
def empty_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dry runs must not depend on what is built or prepared on this machine."""
    monkeypatch.setenv("BENCH_BUILD_ROOT", str(tmp_path / "builds"))
    monkeypatch.setenv("BENCH_MODEL_ROOT", str(tmp_path / "models"))


def _plan(
    engine_key: str, checkpoint: str, placement_key: str, config: c.EngineConfig | None = None
):
    engine = config or c.load_engine(engine_key)
    model = c.load_model("llama-3.2-1b")
    suite = c.load_workload("smoke")
    shape = suite.shape("32x8")
    cell = c.Cell(engine_key, model.key, checkpoint, placement_key, suite.key, shape.id, 32, 8)
    return CellPlan(
        cell=cell,
        run_id=cell.run_id(STARTED),
        engine=engine,
        model=model,
        shape=shape,
        protocol=c.Protocol(),
        manifest_sha256=SHA,
    )


def _resolve(placement_key: str, topology: Topology, ranks: str = "single"):
    """As the harness does (`bench.cli._placement`): `ranks` is the adapter's `rank_mode`."""
    config = c.load_placement(placement_key)
    resolved = resolve(
        config.tier, config.sockets, config.socket or 0, topology=topology, ranks=ranks
    )
    return dataclasses.replace(resolved, treatment=placement_key)


def _with_settings(config: c.EngineConfig, **settings: Any) -> c.EngineConfig:
    return dataclasses.replace(config, settings={**config.settings, **settings})


#: The Q8 settings of ADR-049 switched off: the tests of the derived variables hold whatever the
#: shipped configs set (the golden files show the shipped commands).
OFF = {
    "kv_dtype": {"fp32": "f32", "q8": "f32"},
    "q8_decode": None,
    "hybrid_packed": None,
    "hybrid_weights_hbm_layers": None,
}


def dump(engine_key: str, fixture: str) -> str:
    topology = discover(TOPOLOGIES / fixture)
    engine = GOLDEN_ENGINES[engine_key](c.load_engine(engine_key))
    lines = [
        f"# {engine_key}, topology fixture {fixture}: dry-run dumps (tests/test_native_engines.py)"
    ]
    for placement_key in PLACEMENTS:
        for checkpoint in c.CHECKPOINT_CLASSES:
            lines.append(f"## {placement_key} {checkpoint}")
            tier = c.load_placement(placement_key).tier
            refused = engine.refusal(engine.config, tier, checkpoint)
            if refused is not None:
                lines.append(f"refused: {refused[0]}")
                continue
            try:
                placement = _resolve(placement_key, topology, engine.rank_mode)
            except PlacementError as exc:
                lines.append(f"refused: {exc.reason}")
                continue
            plan = _plan(engine_key, checkpoint, placement_key)
            command = engine.dry_run(plan, placement)
            lines.append(f"placement: {json.dumps(placement.to_dict(), sort_keys=True)}")
            lines.append(f"wrapper: {' '.join(engine.placement_wrapper(plan, placement))}")
            lines.append(f"amx_expected: {json.dumps(engine.amx_expected(plan), sort_keys=True)}")
            for note in getattr(engine, "placement_notes", lambda _: [])(placement):
                lines.append(f"note: {note}")
            lines.append(f"command: {command.render()}")
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("fixture", FIXTURES)
@pytest.mark.parametrize("engine_key", sorted(GOLDEN_ENGINES))
def test_dry_run_dumps_match_the_golden_files(engine_key: str, fixture: str) -> None:
    actual = dump(engine_key, fixture)
    path = GOLDEN / engine_key / f"{fixture}.txt"
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual, encoding="utf-8")
    assert path.is_file(), f"{path} missing: BENCH_UPDATE_GOLDEN=1 regenerates the golden files"
    assert actual == path.read_text(encoding="utf-8")


def test_golden_files_cover_every_fixture_and_nothing_else() -> None:
    for engine_key in GOLDEN_ENGINES:
        on_disk = sorted(p.stem for p in (GOLDEN / engine_key).glob("*.txt"))
        assert on_disk == sorted(FIXTURES)


def test_hbm_is_refused_cleanly_on_a_node_without_hbm() -> None:
    text = dump("llamacpp", "cache")
    assert "## hbm-1s fp32\nrefused: no_hbm_nodes" in text
    assert "## ddr-1s fp32\nplacement:" in text
    assert "numactl" in text


# --------------------------------------------------------------------------------------------------
# What the command contains


def _command(
    engine_key: str, checkpoint="fp32", placement_key="ddr-1s", fixture="quadrant-flat", config=None
):
    topology = discover(TOPOLOGIES / fixture)
    engine_config = config or c.load_engine(engine_key)
    engine = GOLDEN_ENGINES[engine_key](engine_config)
    plan = _plan(engine_key, checkpoint, placement_key, engine_config)
    return engine, plan, engine.dry_run(plan, _resolve(placement_key, topology, engine.rank_mode))


def _option(argv: tuple[str, ...], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_llamacpp_command_follows_adr_011_and_adr_009() -> None:
    _, _, command = _command("llamacpp", "fp32", "hbm-1s")
    argv = command.argv
    assert argv[:3] == ("numactl", "--physcpubind=0-3", "--membind=2")
    assert argv[3] == "<build:llamacpp/llamacpp_driver>"
    assert _option(argv, "--threads") == "4"  # threads = cores used
    assert _option(argv, "--load-mode") == "none"
    assert _option(argv, "--flash-attn") == "on"
    assert (_option(argv, "--cache-type-k"), _option(argv, "--cache-type-v")) == ("f32", "f32")
    assert _option(argv, "--repack") == "1"
    assert "--numa" not in argv and "--prefill-batch" not in argv and "--prefill-ubatch" not in argv
    assert command.env == {}  # GGML_OPENMP=OFF: no OMP_* variables
    _, _, q8 = _command("llamacpp", "q8", "hbm-1s")
    assert (_option(q8.argv, "--cache-type-k"), _option(q8.argv, "--cache-type-v")) == (
        "f16",
        "f16",
    )


def test_llamacpp_two_sockets_interleave_and_the_snc4_node_set_comes_from_the_topology() -> None:
    _, _, quadrant = _command("llamacpp", placement_key="hbm-2s")
    assert quadrant.argv[1:3] == ("--physcpubind=0-7", "--interleave=2,3")
    assert _option(quadrant.argv, "--threads") == "8"
    _, _, snc4 = _command("llamacpp", placement_key="hbm-1s", fixture="snc4-flat")
    assert snc4.argv[2].startswith("--interleave=") and "," in snc4.argv[2]


def test_llamacpp_smt_node_uses_one_thread_per_physical_core() -> None:
    topology = discover(TOPOLOGIES / "quadrant-flat-smt")
    placement = _resolve("ddr-1s", topology)
    _, _, command = _command("llamacpp", fixture="quadrant-flat-smt")
    cpus = placement.ranks[0].cpus
    assert command.argv[1] == f"--physcpubind={format_cpulist(list(cpus))}"
    assert int(_option(command.argv, "--threads")) == len(cpus)


def test_llamacpp_optional_settings_are_passed_and_recorded() -> None:
    config = _with_settings(
        c.load_engine("llamacpp"),
        prefill_batch=256,
        prefill_ubatch=64,
        flash_attention="off",
        repack=False,
        thread_policy="all-cores-but-one",
    )
    engine, plan, command = _command("llamacpp", "q8", config=config)
    assert _option(command.argv, "--prefill-batch") == "256"
    assert _option(command.argv, "--prefill-ubatch") == "64"
    assert _option(command.argv, "--flash-attn") == "off"
    assert _option(command.argv, "--repack") == "0"
    assert _option(command.argv, "--threads") == "3"
    assert engine.amx_expected(plan) == {"prefill": False, "decode": False}  # no repack, no AMX


def test_amx_expected_per_phase_adr_012() -> None:
    for key in ENGINES:
        config = c.load_engine(key)
        if config.family == "tinyllama":
            config = _with_settings(config, **OFF)
        engine = ENGINES[key](config)
        assert engine.amx_expected(_plan(key, "fp32", "ddr-1s")) == {
            "prefill": False,
            "decode": False,
        }
        assert engine.amx_expected(_plan(key, "q8", "ddr-1s", config)) == {
            "prefill": True,
            "decode": False,
        }


def test_tinyllama_environment_and_wrapper() -> None:
    config = _with_settings(c.load_engine("tinyllama"), **OFF)
    _, _, command = _command("tinyllama", "q8", "hbm-1s", config=config)
    assert command.argv[:2] == ("numactl", "--physcpubind=0-3")  # CPU set only, no memory policy
    assert not any(arg.startswith(("--membind", "--interleave")) for arg in command.argv)
    assert command.argv[2] == "<build:tinyllama/tinyllama_driver_q8>"
    assert command.env == {
        "LLAMA_KERNELS": "auto",
        "LLAMA_PLACEMENT": "hbm-only",
        "LLAMA_PLACEMENT_STRICT": "1",
        "LLAMA_SOCKETS": "1",
    }
    assert "LLAMA_BENCH_PREWARM_SECONDS" not in command.env  # the driver prewarms (ADR-013, C10)
    _, _, ddr = _command("tinyllama", "fp32", "ddr-2s")
    assert ddr.env["LLAMA_PLACEMENT"] == "ddr" and ddr.env["LLAMA_SOCKETS"] == "2"
    assert ddr.argv[2] == "<build:tinyllama/tinyllama_driver_fp32>"


@pytest.mark.parametrize("fixture", ["quadrant-flat", "quadrant-flat-interleaved", "snc4-flat"])
def test_tinyllama_threads_are_per_socket(fixture: str) -> None:
    """F1: at the pin LLAMA_THREADS is the team size of each socket (TL-config:92), so a 2-socket
    cell gets the CPUs of ONE socket; the numactl CPU set stays the union of both sockets."""
    topology = discover(TOPOLOGIES / fixture)
    for key in ("ddr-2s", "hbm-2s"):
        placement = _resolve(key, topology, tinyllama.ENGINE.rank_mode)
        assert len(placement.ranks) == 2
        per_socket = {len(rank.cpus) for rank in placement.ranks}
        assert len(per_socket) == 1
        _, _, command = _command("tinyllama", "q8", key, fixture=fixture)
        assert int(_option(command.argv, "--threads")) == per_socket.pop()
        union = sorted(cpu for rank in placement.ranks for cpu in rank.cpus)
        assert command.argv[1] == f"--physcpubind={format_cpulist(union)}"
        assert command.env["LLAMA_SOCKETS"] == "2"
    for key in ("ddr-1s", "hbm-1s"):  # one socket: unchanged, the socket's CPUs
        placement = _resolve(key, topology, tinyllama.ENGINE.rank_mode)
        _, _, command = _command("tinyllama", "fp32", key, fixture=fixture)
        assert int(_option(command.argv, "--threads")) == len(placement.ranks[0].cpus)


def test_tinyllama_refuses_unequal_sockets_and_a_collapsed_two_socket_placement() -> None:
    topology = discover(TOPOLOGIES / "quadrant-flat")
    engine = tinyllama.ENGINE(c.load_engine("tinyllama"))
    plan = _plan("tinyllama", "fp32", "ddr-2s")
    placement = _resolve("ddr-2s", topology, "per-socket")
    first, second = placement.ranks
    unequal = dataclasses.replace(
        placement, ranks=(first, dataclasses.replace(second, cpus=second.cpus[:-1]))
    )
    with pytest.raises(EngineError, match="unequal CPU counts"):
        engine.dry_run(plan, unequal)
    with pytest.raises(EngineError, match="one rank per socket"):
        engine.dry_run(plan, placement.union())


def test_llamacpp_threads_stay_the_cpus_of_both_sockets() -> None:
    """llama.cpp runs one ggml threadpool over the process's allowed CPUs (ADR-036): its 2-socket
    thread count is the union, unlike TinyLlama.c's per-socket teams."""
    topology = discover(TOPOLOGIES / "quadrant-flat")
    for key in ("ddr-2s", "hbm-2s"):
        placement = _resolve(key, topology, llamacpp.ENGINE.rank_mode)
        _, _, command = _command("llamacpp", "q8", key)
        assert (
            int(_option(command.argv, "--threads"))
            == len(placement.ranks[0].cpus)
            == len(placement.union().ranks[0].cpus)
        )


def test_tinyllama_settings_variations() -> None:
    config = _with_settings(
        c.load_engine("tinyllama"),
        **OFF,
        prefill_batch=128,
        kernels="avx512",
        placement_strict=False,
    )
    engine, plan, ddr = _command("tinyllama", "q8", "ddr-1s", config=config)
    assert ddr.env["LLAMA_PREFILL_BATCH"] == "128"
    assert _option(ddr.argv, "--prefill-batch") == "128"
    assert ddr.env["LLAMA_KERNELS"] == "avx512" and ddr.env["LLAMA_PLACEMENT_STRICT"] == "0"
    assert engine.amx_expected(plan) == {"prefill": False, "decode": False}
    assert any(
        "not enforced" in note
        for note in engine.placement_notes(
            _resolve("ddr-1s", discover(TOPOLOGIES / "quadrant-flat"))
        )
    )
    with pytest.raises(EngineError, match="requires placement_strict"):
        _command("tinyllama", "q8", "hbm-1s", config=config)


# -- the Q8 settings of ADR-049

PACKED_BF16 = {"kv_dtype": {"fp32": "f32", "q8": "bf16"}, "q8_decode": "packed"}
HYBRID = {"hybrid_packed": "hbm", "hybrid_weights_hbm_layers": 0}


def _new_variables(env: dict[str, str]) -> dict[str, str]:
    names = ("LLAMA_KV_DTYPE", "LLAMA_Q8_DECODE", "LLAMA_HYBRID_")
    return {k: v for k, v in env.items() if k.startswith(names)}


def test_tinyllama_q8_settings_reach_q8_cells_only() -> None:
    config = _with_settings(c.load_engine("tinyllama"), **PACKED_BF16, **HYBRID)
    both = {"LLAMA_KV_DTYPE": "bf16", "LLAMA_Q8_DECODE": "packed"}
    engine, plan, command = _command("tinyllama", "q8", "hbm-2s", config=config)
    assert _new_variables(command.env) == both
    assert plan.kv_dtype == "bf16"  # run.yaml engine.kv_dtype, the KV bytes of §8.3
    assert engine.amx_expected(plan) == {"prefill": True, "decode": True}
    _, _, hybrid = _command("tinyllama", "q8", "hybrid-2s", config=config)
    assert _new_variables(hybrid.env) == {
        **both,
        "LLAMA_HYBRID_PACKED": "hbm",
        "LLAMA_HYBRID_WEIGHTS_HBM_LAYERS": "0",
    }
    for placement in ("hbm-2s", "hybrid-2s"):
        engine, plan, fp32 = _command("tinyllama", "fp32", placement, config=config)
        assert _new_variables(fp32.env) == {} and plan.kv_dtype == "f32"
        assert engine.amx_expected(plan) == {"prefill": False, "decode": False}


def test_tinyllama_q8_settings_set_nothing_when_off_and_are_shared_by_both_node_modes() -> None:
    off = _with_settings(c.load_engine("tinyllama"), **OFF)
    assert tinyllama.ENGINE.q8_environment(off, "hybrid") == {}
    one, other = (dict(c.load_engine(k).settings) for k in ("tinyllama", "tinyllama-snc4"))
    assert other.pop("tp_unit_knobs") is True
    assert one == other  # both node modes measure the same engine
    raw = dataclasses.replace(c.load_engine("tinyllama"), env={"LLAMA_Q8_DECODE": "packed"})
    with pytest.raises(EngineError, match="LLAMA_Q8_DECODE"):  # env would reach FP32 cells
        tinyllama.ENGINE(raw)


def test_shipped_tinyllama_q8_settings_reach_the_cells_they_were_measured_for() -> None:
    both = {"LLAMA_KV_DTYPE": "bf16", "LLAMA_Q8_DECODE": "packed"}
    copies = {"LLAMA_HYBRID_PACKED": "split", "LLAMA_HYBRID_WEIGHTS_HBM_LAYERS": "0"}
    for key in ("tinyllama", "tinyllama-snc4"):
        for tier in ("hbm", "ddr"):  # every 8B cell of these keys: no hybrid variable
            assert tinyllama.ENGINE.q8_environment(c.load_engine(key), tier) == both
        assert tinyllama.ENGINE.q8_environment(c.load_engine(key), "hybrid") == {**both, **copies}
    for key in ("tinyllama-rows", "tinyllama-snc4-rows"):  # rows decode, the engine's default
        assert tinyllama.ENGINE.q8_environment(c.load_engine(key), "hybrid") == {}


def test_tinyllama_packed_split_needs_packed_decode() -> None:
    config = c.load_engine("tinyllama")
    assert config.settings["hybrid_packed"] == "split"
    assert tinyllama.ENGINE.refusal(config, "hybrid", "q8") is None
    for decode in ("rows", None):  # the engine refuses it too: only packed decode reads the copies
        loose = _with_settings(config, q8_decode=decode)
        refused = tinyllama.ENGINE.refusal(loose, "hybrid", "q8")
        assert refused is not None and refused[0] == "engine:split_needs_packed_decode"
        for tier, checkpoint in (("hybrid", "fp32"), ("hbm", "q8"), ("ddr", "q8")):
            assert tinyllama.ENGINE.refusal(loose, tier, checkpoint) is None  # variable not set


def test_tinyllama_row_split_refuses_the_settings_that_undo_it() -> None:
    rows = c.load_engine("tinyllama-rows")
    for settings, code in (
        ({"q8_decode": "packed"}, "engine:rows_ignored_by_packed_decode"),
        ({"hybrid_weights_hbm_layers": 0}, "engine:rows_refuses_weight_layers"),
    ):
        refused = tinyllama.ENGINE.refusal(_with_settings(rows, **settings), "hybrid", "q8")
        assert refused is not None and refused[0] == code


@pytest.mark.parametrize(
    ("checkpoint", "settings", "resolved", "codes"),
    [
        ("q8", PACKED_BF16, {"kv_dtype": "bf16", "q8_decode": "packed"}, set()),
        ("q8", PACKED_BF16, {"kv_dtype": "bf16", "q8_decode": "rows"}, {"q8_decode_mismatch"}),
        ("q8", PACKED_BF16, {"kv_dtype": "f32", "q8_decode": "packed"}, {"kv_dtype_mismatch"}),
        ("q8", PACKED_BF16, {}, {"kv_dtype_mismatch", "q8_decode_mismatch"}),
        ("q8", OFF, {"kv_dtype": "bf16", "q8_decode": "packed"}, {"kv_dtype_mismatch"}),
        ("q8", OFF, {"kv_dtype": "f32", "q8_decode": "rows"}, set()),
        ("q8", {**OFF, "q8_decode": "rows"}, {"q8_decode": "packed"}, {"q8_decode_mismatch"}),
        ("fp32", PACKED_BF16, {"kv_dtype": "f32", "q8_decode": None}, set()),
        ("fp32", PACKED_BF16, {"kv_dtype": "bf16"}, {"kv_dtype_mismatch"}),
    ],
)
def test_tinyllama_settings_are_checked_against_the_engine_report(
    tmp_path: Path, checkpoint: str, settings: dict, resolved: dict, codes: set[str]
) -> None:
    config = _with_settings(c.load_engine("tinyllama"), **settings)
    engine, plan, _ = _command("tinyllama", checkpoint, "hbm-1s", config=config)
    (tmp_path / "engine").mkdir()
    (tmp_path / "engine" / "driver.json").write_text(json.dumps({"resolved": resolved}))
    collected = engine.collect(RunPaths(tmp_path, tmp_path, tmp_path), cell=plan)
    assert {p.code for p in collected.problems if p.code.endswith("_mismatch")} == codes


def test_tinyllama_snc4_is_flagged_as_not_verified() -> None:
    engine, _, _ = _command("tinyllama", "fp32", "hbm-1s", fixture="snc4-flat")
    notes = engine.placement_notes(_resolve("hbm-1s", discover(TOPOLOGIES / "snc4-flat")))
    assert any("not verified" in note for note in notes)
    quiet = engine.placement_notes(_resolve("hbm-1s", discover(TOPOLOGIES / "quadrant-flat")))
    assert quiet == []


def test_tinyllama_refuses_a_config_env_that_shadows_a_derived_variable() -> None:
    config = dataclasses.replace(c.load_engine("tinyllama"), env={"LLAMA_SOCKETS": "1"})
    with pytest.raises(EngineError, match="LLAMA_SOCKETS"):
        tinyllama.ENGINE(config)
    extra = dataclasses.replace(c.load_engine("tinyllama"), env={"LLAMA_PROFILE": "1"})
    _, _, command = _command("tinyllama", config=extra)
    assert command.env["LLAMA_PROFILE"] == "1"  # other variables pass through, recorded


# -- the hybrid tier


def test_tinyllama_hybrid_environment_and_wrapper() -> None:
    engine, plan, command = _command("tinyllama", "fp32", "hybrid-2s")
    assert command.env["LLAMA_PLACEMENT"] == "hybrid"
    assert command.env["LLAMA_PLACEMENT_STRICT"] == "1"
    assert command.env["LLAMA_SOCKETS"] == "2"
    assert command.argv[:2] == ("numactl", "--physcpubind=0-7")  # CPU set only
    assert not any(arg.startswith(("--membind", "--interleave")) for arg in command.argv)
    assert _option(command.argv, "--threads") == "4"  # one socket's team
    # LLAMA_HYBRID_* comes from the engine config and passes through (not a derived variable)
    knobs = {"LLAMA_HYBRID_SPLIT": "layers", "LLAMA_HBM_BUDGET_GIB": "48"}
    tuned = dataclasses.replace(c.load_engine("tinyllama"), env=knobs)
    _, _, command = _command("tinyllama", "q8", "hybrid-1s", config=tuned)
    assert {k: command.env[k] for k in knobs} == knobs


def test_tinyllama_hybrid_needs_strict_placement() -> None:
    loose = _with_settings(c.load_engine("tinyllama"), placement_strict=False)
    assert tinyllama.ENGINE.refusal(loose, "hybrid", "q8") == (
        "engine:placement_not_strict",
        "LLAMA_PLACEMENT=hybrid requires placement_strict (TL-config:97)",
    )
    with pytest.raises(EngineError, match="requires placement_strict"):
        _command("tinyllama", "q8", "hybrid-1s", config=loose)


def test_tinyllama_rows_variant_is_labelled_and_refuses_fp32_and_non_hybrid() -> None:
    config = c.load_engine("tinyllama-rows")
    assert (config.family, config.variant, config.patched) == ("tinyllama", "hybrid-rows", False)
    assert config.env == {"LLAMA_HYBRID_SPLIT": "rows"}
    stock = c.load_engine("tinyllama")
    assert (config.pin, config.driver) == (stock.pin, stock.driver)
    assert tinyllama.ENGINE.refusal(config, "hybrid", "q8") is None
    assert tinyllama.ENGINE.refusal(config, "hybrid", "fp32")[0] == "engine:rows_needs_q8"
    for tier in ("hbm", "ddr"):
        assert tinyllama.ENGINE.refusal(config, tier, "q8")[0] == "placement:rows_needs_hybrid"
    with pytest.raises(EngineError, match="rows_needs_q8"):
        _command("tinyllama-rows", "fp32", "hybrid-2s")
    with pytest.raises(EngineError, match="rows_needs_hybrid"):
        _command("tinyllama-rows", "q8", "hbm-2s")
    _, _, command = _command("tinyllama-rows", "q8", "hybrid-2s")
    assert command.env["LLAMA_HYBRID_SPLIT"] == "rows"
    assert command.env["LLAMA_PLACEMENT"] == "hybrid"
    assert tinyllama.ENGINE(config).describe()["variant"] == "hybrid-rows"  # run.yaml engine block


def test_llamacpp_refuses_hybrid() -> None:
    assert llamacpp.ENGINE.refusal(c.load_engine("llamacpp"), "hybrid", "q8")[0] == (
        "placement:hybrid_unsupported"
    )
    with pytest.raises(EngineError, match="hybrid_unsupported"):
        _command("llamacpp", "q8", "hybrid-1s")


def test_adapters_refuse_the_wrong_family() -> None:
    with pytest.raises(EngineError, match="family"):
        llamacpp.ENGINE(c.load_engine("tinyllama"))
    with pytest.raises(EngineError, match="family"):
        tinyllama.ENGINE(c.load_engine("llamacpp"))


def test_two_rank_placement_is_collapsed_to_the_union() -> None:
    topology = discover(TOPOLOGIES / "quadrant-flat")
    ranks = resolve("hbm", 2, topology=topology)  # per-socket ranks, as vLLM would get
    assert len(ranks.ranks) == 2
    engine = llamacpp.ENGINE(c.load_engine("llamacpp"))
    command = engine.dry_run(_plan("llamacpp", "fp32", "hbm-2s"), ranks)
    assert command.argv[1:3] == ("--physcpubind=0-7", "--interleave=2,3")
    assert _option(command.argv, "--threads") == "8"


# --------------------------------------------------------------------------------------------------
# Stores: build and model


def _store_build(config: c.EngineConfig, programs: list[str], options: dict | None = None) -> Path:
    directory = a.build_dir(config)
    (directory / "bin").mkdir(parents=True)
    entries = {}
    for name in programs:
        program = directory / "bin" / name
        program.write_text(
            f"#!{sys.executable}\n"
            "import shutil, sys\n"
            "out = sys.argv[sys.argv.index('--output-dir') + 1]\n"
            f"shutil.copytree({str(TRACE)!r}, out, dirs_exist_ok=True)\n",
            encoding="utf-8",
        )
        program.chmod(program.stat().st_mode | stat.S_IXUSR)
        entries[name] = {"path": f"bin/{name}", "sha256": name_hash(name)}
    record = {
        "schema": "bench.build/1",
        "engine": config.key,
        "programs": entries,
        "build": {"commit": config.pin.commit, "compiler": "gcc", "isa": "sapphirerapids"},
    }
    if options is not None:
        record["options"] = options
    (directory / "build.json").write_text(json.dumps(record), encoding="utf-8")
    return directory


def name_hash(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def test_the_program_comes_from_the_build_store_and_describe_carries_the_build() -> None:
    config = c.load_engine("tinyllama")
    directory = _store_build(config, ["tinyllama_driver_fp32", "tinyllama_driver_q8"])
    engine, plan, command = _command("tinyllama", "q8")
    assert command.argv[2] == str(directory / "bin" / "tinyllama_driver_q8")
    assert engine.describe()["build"]["compiler"] == "gcc"
    block = engine.build_block(plan)
    assert block is not None and block["binary_sha256"] == name_hash("tinyllama_driver_q8")
    assert "amx_compiled" not in block  # no `options` in the record: nothing to copy


@pytest.mark.parametrize("amx", [True, False, None])
def test_build_block_carries_the_structured_amx_fact(amx: bool | None) -> None:
    """Review F14: `options.amx_compiled` of build.json reaches run.yaml `engine.build`."""
    config = c.load_engine("tinyllama")
    _store_build(config, ["tinyllama_driver_q8"], options={"amx_compiled": amx})
    engine, plan, _ = _command("tinyllama", "q8")
    block = engine.build_block(plan)
    assert block is not None and block["amx_compiled"] is amx


def test_without_a_build_describe_has_none_and_a_real_command_raises() -> None:
    engine, plan, _ = _command("llamacpp")
    assert engine.describe()["build"] is None
    assert engine.build_block(plan) is None
    with pytest.raises(a.ArtifactMissing, match="bench build llamacpp"):
        engine.command(
            plan,
            _resolve("ddr-1s", discover(TOPOLOGIES / "quadrant-flat")),
            RunPaths.placeholder("x"),
        )


def _store_model(family: str, checkpoint: str, filename: str) -> Path:
    directory = a.model_dir("llama-3.2-1b", checkpoint, family)
    directory.mkdir(parents=True)
    (directory / filename).write_bytes(b"weights")
    name = "gguf" if family == "llamacpp" else "checkpoint"
    record = {
        "schema": "bench.artifact/1",
        "model": "llama-3.2-1b",
        "class": checkpoint,
        "family": family,
        "files": {name: {"path": filename, "bytes": 7, "sha256": SHA}},
    }
    (directory / "artifact.json").write_text(json.dumps(record), encoding="utf-8")
    return directory / filename


@pytest.mark.parametrize(("key", "family_file"), [("llamacpp", "m.gguf"), ("tinyllama", "m.bin")])
def test_the_model_path_comes_from_the_model_store(key: str, family_file: str) -> None:
    path = _store_model(key, "fp32", family_file)
    engine = ENGINES[key](c.load_engine(key))
    assert engine.model_path(_plan(key, "fp32", "ddr-1s")) == path
    with pytest.raises(a.ArtifactMissing, match="bench prepare"):
        engine.model_path(_plan(key, "q8", "ddr-1s"))


# --------------------------------------------------------------------------------------------------
# Lifecycle through stub numactl and driver programs


@pytest.mark.parametrize("key", sorted(ENGINES))
def test_lifecycle_with_a_stub_numactl_and_driver(
    key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = c.load_engine(key)
    name = config.driver.programs["fp32"]
    _store_build(config, [name])
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    numactl = bin_dir / "numactl"
    numactl.write_text(
        "#!/bin/sh\n"
        'while [ $# -gt 0 ]; do case "$1" in --*) shift;; *) break;; esac; done\n'
        'exec "$@"\n',
        encoding="utf-8",
    )
    numactl.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    model = _store_model(key, "fp32", "model.bin")
    manifest = tmp_path / "ids.json"
    manifest.write_text("{}", encoding="utf-8")
    engine = ENGINES[key](config)
    plan = _plan(key, "fp32", "ddr-1s")
    paths = RunPaths(tmp_path / "run", model, manifest)
    paths.run_dir.mkdir()
    placement = _resolve("ddr-1s", discover(TOPOLOGIES / "quadrant-flat"))
    engine.prepare_cell(plan, paths)
    command = engine.command(plan, placement, paths)
    assert command.cwd == paths.run_dir
    process = engine.launch(command, paths)
    assert engine.teardown(process) == 0
    collected = engine.collect(paths, cell=None)
    assert collected.problems == []
    assert len(collected.requests) == 7


def test_prepare_cell_refuses_a_missing_numactl_or_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = llamacpp.ENGINE(c.load_engine("llamacpp"))
    plan = _plan("llamacpp", "fp32", "ddr-1s")
    paths = RunPaths(tmp_path / "run", tmp_path / "m.gguf", tmp_path / "ids.json")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(EngineError, match="numactl not found"):
        engine.prepare_cell(plan, paths)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/numactl")
    with pytest.raises(a.ArtifactMissing):  # no build
        engine.prepare_cell(plan, paths)


# --------------------------------------------------------------------------------------------------
# Rule 3: no node or core literals


@pytest.mark.parametrize("module", ["engines/llamacpp.py", "engines/tinyllama.py", "build.py"])
def test_no_node_or_core_literals_in_source(module: str) -> None:
    text = (SRC / module).read_text(encoding="utf-8")
    code = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith(("#", '"""'))
    )
    assert not re.findall(r"node[s]?\s*=\s*\[?[0-9]", code)
    assert not re.findall(r"(?:membind|interleave|physcpubind|cpunodebind)\s*=\s*\S*[0-9]", code)
    assert not re.findall(r"(?:threads|cores|cpus|sockets)\s*=\s*[0-9]", code)
    assert not re.findall(r"LLAMA_(?:SOCKETS|THREADS)\"\]?\s*[=:]\s*\"?[0-9]", code)
