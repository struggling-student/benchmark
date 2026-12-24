"""Capacity and cost estimator (WP-2.2, ADR-017/022/024).

The reference numbers are the Phase 0 tables (`docs/refactor/phase0/workloads-capacity-cost.md` §4
and §5), produced there by `workloads_calc.py`. Tests that reproduce them use `kv_policy="native"`
(Phase 0 priced the KV cache in each engine's native dtype even in FP32 cells); the shipped default
follows ADR-009 (F32 KV in FP32 cells) and is checked against the same totals with a tolerance.
Local numbers prove the arithmetic, never performance.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest
import yaml

from bench import estimate
from bench.config import (
    REPO_ROOT,
    CampaignConfig,
    MatrixBlock,
    Protocol,
    SuiteSelection,
    load_campaign,
    load_engine,
    load_model,
    load_placement,
)
from bench.estimate import (
    Budget,
    EstimateError,
    budget_from_profile,
    budget_from_topology,
    capacity,
    load_node_profile,
    max_context,
    plan_campaign,
)
from bench.topology import discover, virtual

FIXTURES = Path(__file__).parent / "fixtures" / "topology"
PROFILE = load_node_profile()
BUDGET = budget_from_profile(PROFILE)
GIB = 1024**3

# P0 §4 table, as printed by workloads_calc.py 4 (resident GiB with the engine's repack copy; max
# context per placement, 131072 = every suite fits, 0 = the weights alone do not fit).
# (model, checkpoint, engine): (resident GiB, hbm-1s, hbm-2s, ddr-1s, ddr-2s)
P0_TABLE = {
    ("llama-3.2-1b", "fp32", "tinyllama"): (4.6, 131072, 131072, 131072, 131072),
    ("llama-3.2-1b", "q8", "tinyllama"): (2.2, 131072, 131072, 131072, 131072),
    ("llama-3.2-1b", "q8", "llamacpp"): (1.4, 131072, 131072, 131072, 131072),
    ("llama-3.2-1b", "q8", "vllm"): (1.4, 131072, 131072, 131072, 131072),
    ("llama-3.1-8b", "fp32", "tinyllama"): (29.9, 97024, 131072, 131072, 131072),
    ("llama-3.1-8b", "fp32", "llamacpp"): (29.9, 131072, 131072, 131072, 131072),
    ("llama-3.1-8b", "fp32", "vllm"): (29.9, 131072, 131072, 131072, 131072),
    ("llama-3.1-8b", "q8", "tinyllama"): (15.3, 131072, 131072, 131072, 131072),
    ("llama-3.1-8b", "q8", "llamacpp"): (8.9, 131072, 131072, 131072, 131072),
    ("llama-3.1-8b", "q8", "vllm"): (8.5, 131072, 131072, 131072, 131072),
    ("llama-3.1-70b", "fp32", "tinyllama"): (262.8, 0, 0, 131072, 131072),
    ("llama-3.1-70b", "fp32", "llamacpp"): (262.8, 0, 0, 131072, 131072),
    ("llama-3.1-70b", "fp32", "vllm"): (262.8, 0, 0, 131072, 131072),
    ("llama-3.1-70b", "q8", "tinyllama"): (141.6, 0, 0, 131072, 131072),
    ("llama-3.1-70b", "q8", "llamacpp"): (78.1, 0, 90752, 131072, 131072),
    ("llama-3.1-70b", "q8", "vllm"): (67.7, 0, 127360, 131072, 131072),
}
PLACEMENTS = ("hbm-1s", "hbm-2s", "ddr-1s", "ddr-2s")


def _cap(model, ckpt, engine, placement, cap=128, *, kv_policy="config", budget=BUDGET):
    return capacity(
        load_model(model),
        load_engine(engine),
        ckpt,
        load_placement(placement),
        cap,
        budget,
        kv_policy=kv_policy,
    )


# --- node profile (ADR-024) ---------------------------------------------------------------------


def test_node_profile_values_all_have_a_source_and_a_label() -> None:
    assert PROFILE.warnings == ()
    for name in estimate._PROFILE_FIELDS:
        item = getattr(PROFILE, name)
        assert item.value and item.source != "none" and item.label in estimate._PROFILE_LABELS, name
    assert PROFILE.hbm_usable_gib_per_socket.value == 56  # ADR-017
    assert PROFILE.ddr_nominal_gib_per_socket.label == "assumption"
    assert PROFILE.ddr_usable_gib_per_socket.label == "assumption"
    assert abs(PROFILE.ddr_usable_gib_per_socket.value - 512 * 56 / (64e9 / GIB)) < 0.01


def test_node_profile_holds_no_cluster_connection_details() -> None:
    text = (REPO_ROOT / "configs" / "nodes" / "xeon-max-9480-2s.yaml").read_text().lower()
    for word in ("cresco", "enea", "ssh", "gateway", "login", "password", "@"):
        assert word not in text


def test_node_profile_without_a_source_gives_none_and_a_warning(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs/nodes/xeon-max-9480-2s.yaml").read_text())
    del raw["hbm_usable_gib_per_socket"]["source"]
    raw["ddr_usable_gib_per_socket"]["value"] = "lots"
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(raw))
    profile = load_node_profile(path)
    assert profile.hbm_usable_gib_per_socket.value is None
    assert profile.ddr_usable_gib_per_socket.value is None
    assert any(
        "hbm_usable_gib_per_socket" in text and "source" in text for text in profile.warnings
    )
    budget = budget_from_profile(profile)
    result = _cap("llama-3.1-8b", "q8", "llamacpp", "hbm-1s", budget=budget)
    assert result.fits is None and "not verified" in (result.reason or "")


def test_node_profile_rejects_other_files(tmp_path: Path) -> None:
    path = tmp_path / "x.yaml"
    path.write_text("kind: placement\n")
    with pytest.raises(EstimateError, match="not a node profile"):
        load_node_profile(path)
    with pytest.raises(EstimateError, match="cannot read"):
        load_node_profile(tmp_path / "missing.yaml")


def test_reference_architectures_match_the_shipped_model_configs() -> None:
    for ref, key in ((estimate.REF_8B, "llama-3.1-8b"), (estimate.REF_70B, "llama-3.1-70b")):
        assert estimate.arch_of(load_model(key), []) == ref


# --- capacity: golden values ----------------------------------------------------------------------


@pytest.mark.parametrize("engine", ["tinyllama", "llamacpp", "vllm"])
@pytest.mark.parametrize("placement", ["hbm-1s", "hbm-2s"])
def test_70b_fp32_does_not_fit_hbm(engine: str, placement: str) -> None:
    result = _cap("llama-3.1-70b", "fp32", engine, placement, 256)
    assert result.fits is False
    assert result.reason is not None and result.reason.startswith("capacity: ")
    assert "HBM budget 56.0 GiB per socket" in result.reason
    assert result.max_context == 0
    assert result.weights_gib == pytest.approx(262.8, abs=0.05)


def test_70b_tinyllama_q8_does_not_fit_hbm_2s_but_fits_ddr() -> None:
    result = _cap("llama-3.1-70b", "q8", "tinyllama", "hbm-2s", 256)
    assert result.fits is False and result.tier == "hbm" and result.sockets == 2
    assert result.weights_gib == pytest.approx(141.6, abs=0.05)  # with the AMX packed copy
    assert result.needed_gib_per_socket == pytest.approx(
        (result.weights_gib + result.kv_gib + result.workspace_gib) / 2
    )
    assert result.needed_gib_per_socket > result.budget_gib_per_socket == 56
    assert _cap("llama-3.1-70b", "q8", "tinyllama", "ddr-2s", 256).fits is True


def test_8b_fp32_tinyllama_hbm_1s_max_context_is_97024() -> None:
    engine = load_engine("tinyllama")
    assert (
        max_context(load_model("llama-3.1-8b"), engine, "fp32", load_placement("hbm-1s"), BUDGET)
        == 97024
    )
    assert (
        _cap("llama-3.1-8b", "fp32", "tinyllama", "hbm-1s", 65664).fits is True
    )  # long-prompt 64k
    skip = _cap("llama-3.1-8b", "fp32", "tinyllama", "hbm-1s", 131072)
    assert skip.fits is False and "KV 32.0 f32 at 131072" in skip.reason  # type: ignore[operator]


@pytest.mark.parametrize(("model", "ckpt", "engine"), list(P0_TABLE))
def test_max_context_table_reproduces_phase0_section_4(model: str, ckpt: str, engine: str) -> None:
    resident, *expected = P0_TABLE[(model, ckpt, engine)]
    got = [
        max_context(
            load_model(model),
            load_engine(engine),
            ckpt,
            load_placement(p),
            BUDGET,
            kv_policy="native",
        )
        for p in PLACEMENTS
    ]
    assert got == expected
    assert _cap(model, ckpt, engine, "ddr-1s", kv_policy="native").weights_gib == pytest.approx(
        resident, abs=0.05
    )


def test_adr_009_f32_kv_moves_8b_fp32_llamacpp_and_vllm_hbm_1s_to_97024() -> None:
    """Phase 0 priced FP32 llama.cpp/vLLM KV in F16/BF16; ADR-009 says F32 in FP32 cells."""
    for engine in ("llamacpp", "vllm", "vllm-hbm"):
        model, placement = load_model("llama-3.1-8b"), load_placement("hbm-1s")
        cfg = load_engine(engine)
        assert max_context(model, cfg, "fp32", placement, BUDGET) == 97024
        assert max_context(model, cfg, "fp32", placement, BUDGET, kv_policy="native") == 131072
        assert _cap("llama-3.1-8b", "fp32", engine, "hbm-1s").kv_dtype == "f32"
    assert _cap("llama-3.1-8b", "q8", "llamacpp", "hbm-1s").kv_dtype == "f16"
    assert _cap("llama-3.1-8b", "q8", "vllm", "hbm-1s").kv_dtype == "bf16"
    tinyllama = _cap("llama-3.1-8b", "q8", "tinyllama", "hbm-1s")
    assert tinyllama.kv_dtype == load_engine("tinyllama").kv_dtype("q8")  # ADR-049


def test_kv_bytes_per_token_matches_phase0_section_2() -> None:
    expected = {
        "llama-3.2-1b": (65536, 32768),
        "llama-3.1-8b": (262144, 131072),
        "llama-3.1-70b": (655360, 327680),
    }
    for key, (f32, f16) in expected.items():
        arch = estimate.arch_of(load_model(key), [])
        assert arch is not None
        assert estimate.kv_bytes_per_token(arch, "f32") == f32
        assert estimate.kv_bytes_per_token(arch, "bf16") == f16


def test_workspace_is_the_larger_of_2_gib_and_8_percent() -> None:
    assert estimate.workspace_bytes(10 * GIB) == 2 * GIB
    assert estimate.workspace_bytes(100 * GIB) == pytest.approx(8 * GIB)


def test_two_socket_capacity_is_reported_per_socket() -> None:
    one = _cap("llama-3.1-70b", "q8", "vllm", "hbm-2s", 256)
    assert one.fits is True and one.sockets == 2
    assert one.needed_gib_per_socket == pytest.approx(one.needed_gib / 2)
    assert one.budget_gib_per_socket == 56


def test_unknown_budget_gives_none_not_a_guess() -> None:
    unknown = Budget(None, None, None, "test budget")
    result = _cap("llama-3.1-8b", "fp32", "tinyllama", "hbm-1s", budget=unknown)
    assert result.fits is None and result.needed_gib is None and result.max_context is None
    assert "HBM per socket unknown" in (result.reason or "")


def test_placement_with_more_sockets_than_the_budget_is_unknown() -> None:
    one_socket = Budget(56.0, 481.0, 1, "one-socket machine")
    result = _cap("llama-3.1-8b", "q8", "vllm", "ddr-2s", budget=one_socket)
    assert result.fits is None and "needs 2 sockets" in (result.reason or "")


def test_topology_wins_over_the_profile() -> None:
    topology = discover(FIXTURES / "quadrant-flat")
    budget = budget_from_topology(topology)
    assert budget.warnings == ()
    expected_hbm = min(
        sum(topology.node(n).mem_total_kib for n in topology.memory_nodes_of_socket(s)) * 1024 / GIB
        for s in topology.sockets
    )
    assert budget.hbm_gib_per_socket == pytest.approx(expected_hbm)
    assert budget.sockets == 2 and "topology" in budget.source
    assert budget.hbm_gib_per_socket != BUDGET.hbm_gib_per_socket


def test_topology_without_hbm_nodes_gives_none_and_a_warning() -> None:
    for topology in (discover(FIXTURES / "laptop"), discover(FIXTURES / "cache"), virtual(2, 4)):
        budget = budget_from_topology(topology)
        assert budget.hbm_gib_per_socket is None
        assert any("no HBM node" in text for text in budget.warnings)


# --- wall clock -----------------------------------------------------------------------------------


def _time(model, ckpt, engine, placement, n, o, *, r=5, kv_policy="config"):
    from bench.config import Cell

    cfg = load_engine(engine)
    cell = Cell(engine, model, ckpt, placement, "decode", f"{n}x{o}", n, o)
    warnings: list[str] = []
    result = estimate.cell_time(
        load_model(model),
        cfg,
        cell,
        load_placement(placement),
        PROFILE,
        Protocol(measured_requests=r),
        warnings,
        kv_policy=kv_policy,
    )
    assert warnings == []
    assert result is not None
    return result


@pytest.mark.parametrize(
    ("args", "load", "decode", "cell"),
    [  # P0 §5 per-cell examples (R = 5, `workloads_calc.py 6`)
        (("llama-3.1-8b", "q8", "tinyllama", "hbm-1s", 128, 128), 44, 50.21, 90),
        (("llama-3.1-8b", "fp32", "tinyllama", "ddr-1s", 128, 128), 110, 7.75, 242),
        (("llama-3.1-8b", "q8", "llamacpp", "hbm-2s", 32768, 1), 44, 16.11, 1183),
        (("llama-3.1-8b", "q8", "tinyllama", "hbm-1s", 32768, 1), 44, 24.33, 977),
        (("llama-3.1-8b", "q8", "vllm-hbm", "hbm-1s", 32768, 1), 85, 25.96, 206),
        (("llama-3.1-70b", "fp32", "tinyllama", "ddr-2s", 128, 128), 808, 1.53, 1361),
        (("llama-3.1-70b", "q8", "vllm-hbm", "hbm-2s", 8192, 1), 263, 6.33, 374),
    ],
)
def test_cell_time_reproduces_phase0_examples(
    args, load: float, decode: float, cell: float
) -> None:
    result = _time(*args, kv_policy="native")
    assert result.load_s == pytest.approx(load, abs=1)
    assert result.decode_tokens_per_s == pytest.approx(decode, abs=0.01)
    assert result.total_s == pytest.approx(cell, abs=1)
    assert result.band == estimate.ESTIMATE_BAND == 0.35
    assert result.requests == 6  # W + R
    assert result.prewarm_s == 30


@pytest.mark.parametrize(
    ("engine", "ckpt", "ttft", "decode"),
    [  # P0 §5 validation rows: 70B DDR-2S, estimated TTFT at 547 tokens and decode tok/s
        ("tinyllama", "q8", 3.38, 5.72),
        ("llamacpp", "q8", 7.38, 3.17),
        ("tinyllama", "fp32", 16.79, 1.52),
        ("llamacpp", "fp32", 27.83, 0.92),
        ("vllm", "fp32", 9.23, 1.15),
    ],
)
def test_70b_ddr_2s_rates_reproduce_phase0_validation_table(
    engine: str, ckpt: str, ttft: float, decode: float
) -> None:
    arch = estimate.arch_of(load_model("llama-3.1-70b"), [])
    assert arch is not None
    assert estimate.prefill_seconds(arch, engine, ckpt, "ddr", 2, 547) == pytest.approx(
        ttft, abs=0.01
    )
    result = _time("llama-3.1-70b", ckpt, engine, "ddr-2s", 547, 64, kv_policy="native")
    # P0's validation row evaluates the decode rate at a context of 547 + 64 tokens
    arch_rate = estimate.decode_tokens_per_s(
        arch,
        estimate.weight_bytes(
            arch, engine, load_model("llama-3.1-70b").artifact(ckpt, engine), [], "t"
        ),  # type: ignore[arg-type]
        estimate.NATIVE_KV_DTYPE[engine],
        estimate.DECODE_EFFICIENCY[(engine, "ddr", 2)],
        PROFILE.ddr_bandwidth_gb_s_per_socket.value,  # type: ignore[arg-type]
        2,
        547 + 64,
    )
    assert arch_rate == pytest.approx(decode, abs=0.01)
    assert result.decode_tokens_per_s == pytest.approx(arch_rate, rel=0.01)


def test_stock_vllm_on_hbm_is_estimated_with_ddr_rates_and_says_so() -> None:
    stock = _time("llama-3.1-8b", "q8", "vllm", "hbm-1s", 128, 128)
    ddr = _time("llama-3.1-8b", "q8", "vllm", "ddr-1s", 128, 128)
    assert stock.total_s != _time("llama-3.1-8b", "q8", "vllm-hbm", "hbm-1s", 128, 128).total_s
    assert stock.decode_tokens_per_s == pytest.approx(ddr.decode_tokens_per_s, rel=1e-9)
    assert stock.prefill_s == pytest.approx(ddr.prefill_s, rel=1e-9)
    assert any("DDR rates" in note for note in stock.notes)


def test_every_rate_has_a_source_string() -> None:
    for key in (
        "decode_efficiency",
        "roofline",
        "prefill",
        "load",
        "prewarm",
        "requests",
        "kv",
        "capacity",
    ):
        assert estimate.RATE_SOURCES[key].strip()
    assert "assumption" in estimate.RATE_SOURCES["load"]
    assert estimate.ESTIMATE_LABEL == "estimate (±35%)"


def test_unknown_rate_gives_none_and_a_warning() -> None:
    from bench.config import Cell

    cell = Cell("fake", "llama-3.2-1b", "fp32", "hbm-1s", "smoke", "32x8", 32, 8)
    warnings: list[str] = []
    result = estimate.cell_time(
        load_model("llama-3.2-1b"),
        load_engine("fake"),
        cell,
        load_placement("hbm-1s"),
        PROFILE,
        Protocol(),
        warnings,
    )
    assert result is None and warnings and "no rate model" in warnings[0]


# --- campaigns ------------------------------------------------------------------------------------

# Phase 0 reference totals, computed with workloads_calc.py (camp2 / cell_s) for the same matrices:
# (cells, skipped, seconds) at R = 5 and R = 6.
P0_PILOT = {5: 2164.68, 6: 2205.75}
P0_CORE = {5: 141859.92, 6: 159724.79}
P0_FULL_P0_70B = {5: 208.5268 * 3600, 6: 234.4684 * 3600}  # 1B all + 8B all + 70B 126-cell set


def _with_r(campaign: CampaignConfig, r: int) -> CampaignConfig:
    return dataclasses.replace(
        campaign, protocol=dataclasses.replace(campaign.protocol, measured_requests=r)
    )


@pytest.mark.parametrize("r", [5, 6])
def test_pilot_and_core_totals_match_phase0_to_a_hundredth_of_a_percent(r: int) -> None:
    for key, reference, cells in (("pilot", P0_PILOT, 24), ("core", P0_CORE, 288)):
        plan = plan_campaign(_with_r(load_campaign(key), r), kv_policy="native")
        assert len(plan.cells) == cells and not plan.skipped and not plan.unknown_time
        assert plan.estimated_seconds == pytest.approx(reference[r], rel=1e-4), key


def _phase0_full(r: int) -> CampaignConfig:
    """1B and 8B: every non-optional shape of the six suites; 70B: Phase 0's reduced set on all four
    placements (126 cells run, 90 skipped)."""
    everything = tuple(
        SuiteSelection(s, None)
        for s in ("smoke", "prefill-sweep", "decode", "depth", "shapes", "long-prompt")
    )
    big = (
        SuiteSelection("decode", ("128x128", "128x512")),
        SuiteSelection("prefill-sweep", ("128x1", "512x1", "2048x1", "8192x1")),
        SuiteSelection("depth", ("2048x128", "8192x128")),
        SuiteSelection("shapes", ("1024x1024",)),
    )
    blocks = []
    for model, suites in (
        ("llama-3.2-1b", everything),
        ("llama-3.1-8b", everything),
        ("llama-3.1-70b", big),
    ):
        blocks.append(
            MatrixBlock(
                ("llamacpp", "tinyllama", "vllm-hbm"),
                (model,),
                ("fp32", "q8"),
                ("hbm-1s", "hbm-2s"),
                suites,
            )
        )
        blocks.append(
            MatrixBlock(
                ("llamacpp", "tinyllama", "vllm"),
                (model,),
                ("fp32", "q8"),
                ("ddr-1s", "ddr-2s"),
                suites,
            )
        )
    return CampaignConfig(
        "phase0-full",
        "full",
        tuple(blocks),
        Protocol(measured_requests=r),
        None,
        Path("phase0-full"),
        (),
    )


@pytest.mark.parametrize("r", [5, 6])
def test_phase0_full_totals_are_reproduced(r: int) -> None:
    plan = plan_campaign(_phase0_full(r), kv_policy="native")
    assert len(plan.cells) == 648 + 648 + 216
    assert len(plan.skipped) == 90 and len(plan.to_run) == 648 + 648 + 126
    assert all(p.cell.model == "llama-3.1-70b" for p in plan.skipped)
    assert plan.estimated_seconds == pytest.approx(P0_FULL_P0_70B[r], rel=1e-4)


def test_shipped_campaigns_with_adr_009_kv_stay_within_one_percent_of_phase0() -> None:
    """Why 1%: ADR-009 prices the FP32 KV cache of llama.cpp/vLLM in F32 (Phase 0: F16/BF16). That
    changes only the KV share of the decode read, which is small at the shipped shapes; the band of
    the estimate itself is ±35% (P0 §5)."""
    pilot = plan_campaign(load_campaign("pilot"))
    core = plan_campaign(load_campaign("core"))
    assert pilot.estimated_seconds == pytest.approx(P0_PILOT[6], rel=0.01)
    assert core.estimated_seconds == pytest.approx(P0_CORE[6], rel=0.01)
    assert (len(pilot.cells), len(core.cells)) == (24, 288)


def test_shipped_full_campaign_follows_the_reduced_70b_set_of_q08() -> None:
    plan = plan_campaign(load_campaign("full"))
    by_model = {
        m: [p for p in plan.cells if p.cell.model == m]
        for m in ("llama-3.2-1b", "llama-3.1-8b", "llama-3.1-70b")
    }
    assert len(by_model["llama-3.2-1b"]) == 648 and len(by_model["llama-3.1-8b"]) == 648
    seventy = by_model["llama-3.1-70b"]
    # 9 shapes x (3 engines x (FP32 ddr-2s + Q8 on ddr-1s, ddr-2s, hbm-2s) + 4 with both tiers)
    assert len(seventy) == 144
    assert {(p.cell.engine, p.cell.placement) for p in seventy if p.capacity.tier == "hybrid"} == {
        ("tinyllama", "hybrid-1s"),
        ("tinyllama", "hybrid-2s"),
        ("llamacpp", "mixed-1s"),
        ("vllm-hbm", "mixed-1s-r1d"),
    }
    assert {
        (p.cell.checkpoint, p.cell.placement) for p in seventy if p.cell.checkpoint == "fp32"
    } == {("fp32", "ddr-2s")}
    assert all(p.cell.placement != "hbm-1s" for p in seventy)
    # Only TinyLlama.c Q8 on hbm-2s is skipped, and it is skipped for capacity
    assert {(p.cell.engine, p.cell.checkpoint, p.cell.placement) for p in plan.skipped} == {
        ("tinyllama", "q8", "hbm-2s")
    }
    assert len(plan.skipped) == 9 and len(plan.to_run) == 1431
    assert all("capacity" in (p.skip_reason or "") for p in plan.skipped)
    # Phase 0 §5 (R = 6): 1B 33.94 h + 8B 134.40 h + the reduced 70B set. Reference for that set at
    # R = 6 (99 cells): 38.54 h, from workloads_calc.py with FP32 on ddr-2s only. 1% as above. The
    # cells on both tiers (ADR-051) came later and are not in that reference.
    hours = sum(p.time.total_s for p in plan.to_run if p.time and p.capacity.tier != "hybrid")
    assert hours / 3600 == pytest.approx(33.94 + 134.40 + 38.54, rel=0.01)


def test_the_plan_totals_are_labelled_as_an_estimate() -> None:
    plan = plan_campaign(load_campaign("pilot"))
    totals = plan.totals()
    assert totals["label"] == "estimate (±35%)" and totals["band"] == 0.35
    assert totals["cells"] == 24 and totals["to_run"] == 24 and totals["skipped"] == 0
    assert totals["estimated_node_hours"] == pytest.approx(totals["estimated_seconds"] / 3600)
    data = plan.to_dict()
    assert data["rate_sources"]["load"].startswith("assumption")
    assert data["cells"][0]["time"]["band"] == 0.35


def _campaign_with_engine(tmp_path: Path, engine: str) -> Path:
    raw = yaml.safe_load((REPO_ROOT / "configs/campaigns/pilot.yaml").read_text())
    raw["key"] = "with-fake"
    raw["matrix"] = [
        {
            "engines": [engine],
            "models": ["llama-3.2-1b"],
            "checkpoints": ["fp32"],
            "placements": ["hbm-1s"],
            "suites": [{"suite": "smoke"}],
        }
    ]
    path = tmp_path / "with-fake.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_a_campaign_with_the_fake_engine_is_rejected(tmp_path: Path) -> None:
    campaign = load_campaign(_campaign_with_engine(tmp_path, "fake"))
    with pytest.raises(EstimateError, match="fake engine.*rejected in campaigns.*ADR-022"):
        plan_campaign(campaign)
    # the same campaign with a real engine plans fine
    ok = plan_campaign(load_campaign(_campaign_with_engine(tmp_path, "tinyllama")))
    assert len(ok.cells) == 2


# --------------------------------------------------------------------------------------------------
# The hybrid tier (TinyLlama.c only): HBM + DDR budget, DDR rates, refusals as skips


@pytest.mark.parametrize("ckpt", ["fp32", "q8"])
@pytest.mark.parametrize("placement", ["hybrid-1s", "hybrid-2s"])
def test_hybrid_budget_is_hbm_plus_ddr_so_70b_is_planned(ckpt: str, placement: str) -> None:
    hbm = BUDGET.hbm_gib_per_socket
    ddr = BUDGET.ddr_gib_per_socket
    assert hbm is not None and ddr is not None
    cap = _cap("llama-3.1-70b", ckpt, "tinyllama", placement)
    assert cap.budget_gib_per_socket == pytest.approx(hbm + ddr)
    assert cap.fits is True  # HBM alone refuses both (P0 §4: 0 tokens on hbm-*)
    hbm_only = placement.replace("hybrid", "hbm")
    assert _cap("llama-3.1-70b", ckpt, "tinyllama", hbm_only).fits is False


@pytest.mark.parametrize("engine", ["tinyllama", "tinyllama-snc4"])
@pytest.mark.parametrize(
    ("packed", "sockets", "fits"),
    [("hbm", 1, False), ("hbm", 2, True), ("split", 1, True), ("split", 2, True)],
)
def test_70b_packed_copies_must_fit_hbm_as_the_engine_decides(
    engine: str, packed: str, sockets: int, fits: bool
) -> None:
    """The verdicts of the engine at the pin (`--plan-only`, 70B gs32, BF16 K/V, packed decode, on
    its Quadrant and SNC4 fixtures): the same at every context from 256 to 131072 (ADR-051)."""
    config = load_engine(engine)
    config = dataclasses.replace(config, settings={**config.settings, "hybrid_packed": packed})
    key = f"hybrid-{sockets}s" if engine == "tinyllama" else f"snc4-hybrid-{sockets}s-dom"
    for context in (256, 32896, 131072):
        cap = capacity(
            load_model("llama-3.1-70b"), config, "q8", load_placement(key), context, BUDGET
        )
        assert cap.fits is fits, (key, context, cap.reason)
        if not fits:  # the engine: 71.82 GiB on Quadrant and 72.01 on SNC4 at context 256
            assert cap.max_context == 0
            assert "needs 71.8 GiB of HBM per socket for the packed weights" in cap.reason


def test_the_packed_split_keeps_the_kv_cache_in_hbm() -> None:
    """A smaller HBM budget shows the KV term: all of it stays in HBM with `split`, while `hbm` may
    move KV layers to DDR, and FP32 cells and the row split have no packed copies in HBM."""
    small = dataclasses.replace(BUDGET, hbm_gib_per_socket=20.0)
    args = ("llama-3.1-70b", "q8", "tinyllama", "hybrid-1s")
    limit = _cap(*args, budget=small).max_context
    assert 0 < limit < 131072
    assert _cap(*args, limit, budget=small).fits is True
    over = _cap(*args, limit + 128, budget=small)
    assert over.fits is False and "and the KV cache (hybrid_packed: split)" in over.reason
    for engine, ckpt in (("tinyllama", "fp32"), ("tinyllama-rows", "q8")):
        assert _cap("llama-3.1-70b", ckpt, engine, "hybrid-1s", budget=small).fits is True


def test_hybrid_budget_is_unknown_without_hbm() -> None:
    no_hbm = dataclasses.replace(BUDGET, hbm_gib_per_socket=None)
    assert no_hbm.tier_gib("hybrid") is None
    assert _cap("llama-3.2-1b", "q8", "tinyllama", "hybrid-1s", budget=no_hbm).fits is None


def test_hybrid_time_uses_the_ddr_rates_and_says_so() -> None:
    hybrid = _time("llama-3.1-8b", "q8", "tinyllama", "hybrid-2s", 128, 128)
    ddr = _time("llama-3.1-8b", "q8", "tinyllama", "ddr-2s", 128, 128)
    assert hybrid.decode_tokens_per_s == pytest.approx(ddr.decode_tokens_per_s, rel=1e-9)
    assert hybrid.total_s == pytest.approx(ddr.total_s, rel=1e-9)
    assert any("hybrid is estimated with the DDR rates" in note for note in hybrid.notes)


def _hybrid_campaign(tmp_path: Path) -> CampaignConfig:
    raw = yaml.safe_load((REPO_ROOT / "configs/campaigns/pilot.yaml").read_text())
    raw["key"] = "hybrid-probe"
    raw["matrix"] = [
        {
            "engines": ["tinyllama", "tinyllama-rows", "llamacpp", "vllm", "vllm-hbm"],
            "models": ["llama-3.1-70b"],
            "checkpoints": ["fp32", "q8"],
            "placements": ["hybrid-1s", "hybrid-2s", "ddr-2s"],
            "suites": [{"suite": "smoke", "shapes": ["32x8"]}],
        }
    ]
    path = tmp_path / "hybrid-probe.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_campaign(path)


def test_hybrid_refusals_are_skipped_cells_with_a_code(tmp_path: Path) -> None:
    plan = plan_campaign(_hybrid_campaign(tmp_path))
    by = {(p.cell.engine, p.cell.checkpoint, p.cell.placement): p for p in plan.cells}
    for engine in ("llamacpp", "vllm", "vllm-hbm"):
        for ckpt in ("fp32", "q8"):
            for placement in ("hybrid-1s", "hybrid-2s"):
                item = by[(engine, ckpt, placement)]
                assert item.skipped and item.time is None
                assert item.skip_code == "placement:hybrid_unsupported"
                assert (item.skip_reason or "").startswith("placement:hybrid_unsupported: ")
    for placement in ("hybrid-1s", "hybrid-2s"):  # TinyLlama.c runs both classes
        for ckpt in ("fp32", "q8"):
            assert not by[("tinyllama", ckpt, placement)].skipped
        assert by[("tinyllama-rows", "fp32", placement)].skip_code == "engine:rows_needs_q8"
        assert not by[("tinyllama-rows", "q8", placement)].skipped
    assert by[("tinyllama-rows", "q8", "ddr-2s")].skip_code == "placement:rows_needs_hybrid"
    assert by[("tinyllama", "q8", "ddr-2s")].skip_code is None
    # 3 engines x 2 classes x 2 hybrid placements, rows fp32 on 2 hybrid, rows on ddr-2s x 2
    assert plan.totals()["refused"] == 12 + 2 + 2


def test_estimate_module_has_no_numa_node_literals() -> None:
    text = (REPO_ROOT / "src" / "bench" / "estimate.py").read_text()
    assert not re.findall(r"node[s]?\s*=\s*\[?[0-9]", text)
