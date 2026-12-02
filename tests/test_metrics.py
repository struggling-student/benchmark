"""Golden tests for `bench.metrics` (WP-5.1). The expected values are computed by hand in the
README.md next to each fixture under `tests/golden/`; the section is named at each assertion."""

from __future__ import annotations

import csv
import gzip
import json
import math
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from bench import config as c
from bench import metrics as m
from bench.checks import evaluate_run
from bench.trace import read_jsonl

GOLDEN = Path(__file__).parent / "golden"
SMALL = m.MetricParameters(itl_first_k=2, depth_bucket_tokens=4)


def approx(value: Any) -> Any:
    return pytest.approx(value, rel=1e-9, abs=1e-12)


def codes(warnings: list[dict[str, Any]]) -> set[str]:
    return {w["code"] for w in warnings}


def fields_of(warnings: list[dict[str, Any]], code: str) -> set[str]:
    return {f for w in warnings if w["code"] == code for f in w["fields"]}


def records(name: str) -> list[dict[str, Any]]:
    return read_jsonl(GOLDEN / name / "requests.jsonl")


# --------------------------------------------------------------------------------------------------
# Small statistics
# --------------------------------------------------------------------------------------------------


def test_percentile_is_linear_type_7() -> None:
    # h = (n − 1)·p over [10, 20, 30, 40]: README conventions
    values = [40.0, 10.0, 30.0, 20.0]
    assert m.percentile(values, 0.5) == approx(25.0)
    assert m.percentile(values, 0.9) == approx(37.0)
    assert m.percentile(values, 0.99) == approx(39.7)
    assert m.percentile(values, 0.0) == 10.0
    assert m.percentile(values, 1.0) == 40.0
    assert m.percentile([7.0], 0.99) == 7.0
    with pytest.raises(ValueError):
        m.percentile([], 0.5)


def test_stat_follows_results_format_4_3() -> None:
    assert m.stat([]) == {
        "n": 0, "median": None, "min": None, "max": None, "mean": None, "stdev": None, "cv": None
    }
    one = m.stat([3.0, None])
    assert one["n"] == 1 and one["median"] == 3.0 and one["stdev"] is None and one["cv"] is None
    zero_mean = m.stat([-1.0, 1.0])
    assert zero_mean["mean"] == 0 and zero_mean["cv"] is None
    two = m.stat([1.0, 3.0])
    assert two["stdev"] == approx(math.sqrt(2)) and two["cv"] == approx(math.sqrt(2) / 2)


def test_parameters_reject_nonsense_and_default_from_sources() -> None:
    assert m.MetricParameters().to_dict() == {"itl_first_k": 8, "depth_bucket_tokens": 256}
    with pytest.raises(ValueError):
        m.MetricParameters(itl_first_k=0)
    with pytest.raises(ValueError):
        m.MetricParameters(depth_bucket_tokens=True)


# --------------------------------------------------------------------------------------------------
# Per request (requests_r5/README.md, special/README.md)
# --------------------------------------------------------------------------------------------------


def test_request_1_by_hand() -> None:  # requests_r5/README.md "Request 1"
    out, warnings = m.request_metrics(records("requests_r5")[1], SMALL)
    assert warnings == []
    expected = {
        "ttft_s": 0.1, "prefill_tps": 100.0, "decode_tps": 40.0, "tpot_s": 0.025, "e2e_s": 0.2,
        "itl_p50_s": 0.025, "itl_p90_s": 0.037, "itl_p99_s": 0.0397, "itl_max_s": 0.04,
        "itl_mean_s": 0.025, "itl_stdev_s": math.sqrt(500 / 3) / 1000,
        "itl_cv": math.sqrt(500 / 3) / 25,
        "itl_first_k_mean_s": 0.015, "itl_steady_mean_s": 0.035,
    }
    for name, value in expected.items():
        assert out[name] == approx(value), name
    assert out["decode_tps_by_depth"] == [
        {"position_start": 8, "position_end": 12, "tokens": 1, "tps": approx(100.0)},
        {"position_start": 12, "position_end": 16, "tokens": 3, "tps": approx(3 / 0.09)},
    ]


def test_request_3_reversed_gaps() -> None:  # requests_r5/README.md "Request 3"
    out, _ = m.request_metrics(records("requests_r5")[3], SMALL)
    assert out["itl_p90_s"] == approx(0.037)
    assert out["itl_first_k_mean_s"] == approx(0.035)
    assert out["itl_steady_mean_s"] == approx(0.015)
    assert [b["tps"] for b in out["decode_tps_by_depth"]] == [approx(25.0), approx(50.0)]


def test_merged_items_never_invent_stamps() -> None:  # requests_r5/README.md "Request 4"
    out, warnings = m.request_metrics(records("requests_r5")[4], SMALL)
    assert out["ttft_s"] == approx(0.1)
    assert out["decode_tps"] == approx(40.0)
    assert out["e2e_s"] == approx(0.2)
    for name in (*m.AGGREGATED_METRICS[5:], "decode_tps_by_depth"):
        assert out[name] is None, name
    assert codes(warnings) == {"merged_stream_items"}
    assert "3 stamps for 5 tokens" in warnings[0]["message"]
    assert "requests.4.metrics.itl_p50_s" in warnings[0]["fields"]
    assert "requests.4.metrics.decode_tps_by_depth" in warnings[0]["fields"]


def test_null_stamp_leaves_the_gaps_out() -> None:  # requests_r5/README.md "Request 5"
    out, warnings = m.request_metrics(records("requests_r5")[5], SMALL)
    assert out["ttft_s"] == approx(0.2)
    assert out["prefill_tps"] == approx(50.0)
    assert out["decode_tps"] == approx(40.0)
    assert out["itl_p50_s"] == approx(0.025)
    assert out["itl_p90_s"] == approx(0.037)
    assert out["itl_stdev_s"] == approx(math.sqrt(450) / 1000)
    assert out["itl_cv"] == approx(math.sqrt(450) / 25)
    assert out["itl_first_k_mean_s"] == approx(0.010)
    assert out["itl_steady_mean_s"] == approx(0.040)
    assert out["decode_tps_by_depth"] == [
        {"position_start": 8, "position_end": 12, "tokens": 1, "tps": approx(100.0)},
        {"position_start": 12, "position_end": 16, "tokens": 3, "tps": None},
    ]
    assert codes(warnings) == {"stamp_missing"}
    messages = " ".join(w["message"] for w in warnings)
    assert "2 of 4 inter-token gaps" in messages and "bucket [12, 16)" in messages
    assert "requests.5.metrics.decode_tps_by_depth" in fields_of(warnings, "stamp_missing")


def test_one_output_token_is_not_applicable() -> None:  # special/README.md "Request 0"
    out, warnings = m.request_metrics(records("special")[0])
    assert out["ttft_s"] == approx(0.05)
    assert out["prefill_tps"] == approx(200.0)
    assert out["e2e_s"] == approx(0.05)
    for name in ("decode_tps", "tpot_s", "decode_tps_by_depth", *m.AGGREGATED_METRICS[5:]):
        assert out[name] is None, name
    assert codes(warnings) == {"not_applicable"}
    assert "requests.0.metrics.decode_tps" in fields_of(warnings, "not_applicable")


def test_depth_buckets_cross_the_prompt_boundary() -> None:  # special/README.md "Request 1"
    out, warnings = m.request_metrics(records("special")[1])
    assert out["decode_tps"] == approx(62.5)
    assert out["tpot_s"] == approx(0.016)
    assert out["e2e_s"] == approx(1.08)
    assert out["itl_p50_s"] == approx(0.020)
    assert out["itl_mean_s"] == approx(0.016)
    assert out["itl_stdev_s"] == approx(math.sqrt(30) / 1000)
    assert out["decode_tps_by_depth"] == [
        {"position_start": 0, "position_end": 256, "tokens": 1, "tps": approx(100.0)},
        {"position_start": 256, "position_end": 512, "tokens": 4, "tps": approx(4 / 0.07)},
    ]
    # 5 gaps < default itl_first_k = 8
    assert out["itl_first_k_mean_s"] is None and out["itl_steady_mean_s"] is None
    assert fields_of(warnings, "not_applicable") == {
        "requests.1.metrics.itl_first_k_mean_s", "requests.1.metrics.itl_steady_mean_s"
    }


def test_first_k_boundaries() -> None:
    base = records("requests_r5")[1]  # 4 gaps: 10 20 30 40 ms
    out, warnings = m.request_metrics(base, m.MetricParameters(itl_first_k=4))
    assert out["itl_first_k_mean_s"] == approx(0.025)
    assert out["itl_steady_mean_s"] is None
    assert "exactly itl_first_k = 4" in warnings[0]["message"]
    out, _ = m.request_metrics(base, m.MetricParameters(itl_first_k=3))
    assert out["itl_first_k_mean_s"] == approx(0.02) and out["itl_steady_mean_s"] == approx(0.04)


def test_malformed_record_gives_nulls_with_reasons() -> None:
    record = dict(records("requests_r5")[1])
    record["t_first_token_ns"] = None
    record["token_ids"] = "x"
    out, warnings = m.request_metrics(record, SMALL)
    assert out["ttft_s"] is None and out["prefill_tps"] is None and out["decode_tps"] is None
    assert out["e2e_s"] == approx(0.2)
    assert {"stamp_missing", "trace_invalid"} <= codes(warnings)


def test_requests_metrics_keys_by_index_and_merges_warnings() -> None:
    per, warnings = m.requests_metrics(records("requests_r5"), m.MetricParameters())
    assert sorted(per) == [0, 1, 2, 3, 4, 5]
    first_k = [w for w in warnings if w["message"].startswith("fewer than itl_first_k")]
    assert len(first_k) == 1 and first_k[0]["message"].endswith("(requests 0, 1, 2, 3, 5)")


# --------------------------------------------------------------------------------------------------
# Aggregation (requests_r5/README.md "Aggregation")
# --------------------------------------------------------------------------------------------------


def _aggregate(threshold: float):
    recs = records("requests_r5")
    per, _ = m.requests_metrics(recs, SMALL)
    return m.aggregate(recs, per, threshold)


def _assert_stat(got: dict[str, Any], **expected: float | None) -> None:
    for key, value in expected.items():
        if value is None:
            assert got[key] is None, key
        else:
            assert got[key] == approx(value), key


def test_aggregation_over_r5_excludes_the_warmup() -> None:
    metrics, _, _ = _aggregate(0.05)
    sd = math.sqrt(0.002)
    _assert_stat(metrics["ttft_s"], n=5, median=0.1, mean=0.12, min=0.1, max=0.2, stdev=sd,
                 cv=sd / 0.12)
    _assert_stat(metrics["prefill_tps"], n=5, median=100, mean=90, min=50, max=100,
                 stdev=math.sqrt(500), cv=math.sqrt(500) / 90)
    _assert_stat(metrics["decode_tps"], n=5, median=40, mean=40, min=40, max=40, stdev=0, cv=0)
    _assert_stat(metrics["e2e_s"], n=5, median=0.2, mean=0.22, stdev=sd, cv=sd / 0.22)
    _assert_stat(metrics["itl_max_s"], n=4, median=0.04, mean=0.03625, min=0.025, max=0.04,
                 stdev=0.0075, cv=0.0075 / 0.03625)
    sd_k = math.sqrt((0.00625**2 + 0.00375**2 + 0.01375**2 + 0.01125**2) / 3)
    _assert_stat(metrics["itl_first_k_mean_s"], n=4, median=0.02, mean=0.02125, min=0.01,
                 max=0.035, stdev=sd_k, cv=sd_k / 0.02125)
    assert set(metrics) == set(m.AGGREGATED_METRICS)


def test_aggregation_per_perf_group() -> None:
    _, by_group, _ = _aggregate(0.05)
    assert sorted(by_group) == ["compute", "mem", "none"]
    _assert_stat(by_group["mem"]["ttft_s"], n=2, median=0.1, stdev=0, cv=0)
    _assert_stat(by_group["mem"]["itl_max_s"], n=1, median=0.04, stdev=None, cv=None)
    sd = math.sqrt(2 * 0.05**2)
    _assert_stat(by_group["compute"]["ttft_s"], n=2, median=0.15, mean=0.15, stdev=sd,
                 cv=sd / 0.15)
    _assert_stat(by_group["none"]["ttft_s"], n=1, median=0.1, stdev=None)


def test_cv_flag_above_and_below_threshold() -> None:
    _, _, warnings = _aggregate(0.05)
    flagged = [w for w in warnings if w["code"] == "cv_above_threshold"]
    assert len(flagged) == 1 and flagged[0]["fields"] == ["metrics.ttft_s.cv"]
    metrics, _, _ = _aggregate(0.05)
    cv = m.cv_values(metrics, 0.05)
    assert cv["above"] == ["ttft_s"]
    assert cv["ttft_s"] == approx(math.sqrt(0.002) / 0.12) and cv["decode_tps"] == 0
    _, _, warnings = _aggregate(0.5)
    assert "cv_above_threshold" not in codes(warnings)
    assert m.cv_values(metrics, 0.5)["above"] == []


def test_cv_equal_to_threshold_is_not_above_and_null_is_never_above() -> None:
    metrics = {"ttft_s": {"cv": 0.05}, "decode_tps": {"cv": None}}
    assert m.cv_values(metrics, 0.05) == {
        "threshold": 0.05, "ttft_s": 0.05, "decode_tps": None, "above": []
    }


def test_empty_stats_are_explained() -> None:
    recs = [records("special")[0]]  # output_tokens = 1
    per, _ = m.requests_metrics(recs)
    metrics, _, warnings = m.aggregate(recs, per, 0.05)
    assert metrics["decode_tps"]["n"] == 0 and metrics["decode_tps"]["median"] is None
    assert "metrics.decode_tps" in fields_of(warnings, "no_values")


def test_empty_per_group_stats_are_explained() -> None:
    recs = [records("special")[0]]  # output_tokens = 1: no decode value in its group
    per, _ = m.requests_metrics(recs)
    _, by_group, warnings = m.aggregate(recs, per, 0.05)
    empty = {
        f"metrics_by_perf_group.{group}.{name}"
        for group, block in by_group.items()
        for name, value in block.items()
        if value["n"] == 0
    }
    assert empty and empty <= fields_of(warnings, "no_values")


# --------------------------------------------------------------------------------------------------
# Nominal bytes per token
# --------------------------------------------------------------------------------------------------

TINY_FACTS = {
    name: {"value": value, "source": "test"}
    for name, value in {
        "layers": 2, "hidden": 64, "heads": 4, "kv_heads": 2, "head_dim": 16,
        "intermediate": 128, "vocab": 100, "tied_embeddings": False,
    }.items()
}
F32 = {"weight_format": "f32", "lm_head_format": "f32", "embedding_format": "f32"}


def test_nominal_bytes_tiny_model() -> None:  # phases_2s/README.md "nominal_bytes_per_token"
    assert m.nominal_bytes_per_token(TINY_FACTS, F32, "f32", 1000, 5) == (833_792, None)


def test_nominal_bytes_8b_q8_0_matches_the_prior_art_without_norms() -> None:
    # X8:207 (via phase0/workloads-capacity-cost.md §1): 7 974 764 544 B streamed for 8B Q8_0,
    # including the norms in f32: (2·32 + 1)·4096·4 = 1 064 960 B, which this definition leaves out.
    model = c.load_model("llama-3.1-8b")
    artifact = model.artifact("q8", "llamacpp").to_dict()
    weights, _ = m.nominal_bytes_per_token(model.architecture, artifact, "f16", 0, 2)
    kv_per_position = 2 * 32 * 8 * 128 * 2
    assert weights - kv_per_position == 7_974_764_544 - 1_064_960
    full, reason = m.nominal_bytes_per_token(model.architecture, artifact, "f16", 128, 128)
    assert reason is None and full == 7_973_699_584 + kv_per_position * (128 + 64)


def test_nominal_bytes_use_the_artifact_scale_storage() -> None:
    model = c.load_model("llama-3.1-8b")
    tl = model.artifact("q8", "tinyllama").to_dict()  # gs32, f16 scales stored as f32
    weights, _ = m.nominal_bytes_per_token(model.architecture, tl, "f32", 0, 2)
    elements = 6_979_321_856 + 128_256 * 4096
    assert weights == elements * 36 // 32 + 2 * 32 * 8 * 128 * 4


def test_nominal_bytes_tied_model_reads_the_embedding_format() -> None:
    facts = {**TINY_FACTS, "tied_embeddings": {"value": True, "source": "test"}}
    ckpt = {"weight_format": "f32", "lm_head_format": None, "embedding_format": "bf16"}
    value, reason = m.nominal_bytes_per_token(facts, ckpt, "f32", 0, 2)
    assert reason is None and value == 294_912 + 100 * 64 * 2 + 512


@pytest.mark.parametrize(
    ("facts", "ckpt", "kv", "output", "reason"),
    [
        (TINY_FACTS, F32, "f32", 1, "output_tokens = 1"),
        ({**TINY_FACTS, "vocab": {"value": 100, "source": ""}}, F32, "f32", 5, "has no source"),
        ({k: v for k, v in TINY_FACTS.items() if k != "heads"}, F32, "f32", 5, "missing"),
        (TINY_FACTS, F32, None, 5, "kv_dtype"),
        (TINY_FACTS, {**F32, "weight_format": "int8-w8a8-per-channel"}, "bf16", 5, "not known"),
        (TINY_FACTS, {**F32, "weight_format": "q8_0", "group_size": None}, "f32", 5, "group_size"),
        (TINY_FACTS, None, "f32", 5, "checkpoint"),
    ],
)
def test_nominal_bytes_unknown_is_null_with_reason(facts, ckpt, kv, output, reason) -> None:
    value, why = m.nominal_bytes_per_token(facts, ckpt, kv, 10, output)
    assert value is None and reason in why


def test_vllm_w8a8_nominal_is_null_because_the_scale_dtype_is_not_verified() -> None:
    model = c.load_model("llama-3.1-8b")
    artifact = model.artifact("q8", "vllm").to_dict()
    value, why = m.nominal_bytes_per_token(model.architecture, artifact, "bf16", 128, 128)
    assert value is None and "int8-w8a8-per-channel" in why


# --------------------------------------------------------------------------------------------------
# Per phase (phases_2s/README.md)
# --------------------------------------------------------------------------------------------------

CALIBRATION = {
    "ddr_cas_bytes": {"value": 64, "source": "test"},
    "hbm_cas_bytes": {"value": 32, "source": "test"},
    "upi_flit_bytes": {"value": 64 / 9, "source": "test"},
    "ref_ghz": {"value": 2.0, "source": "test"},
    "roofline_gbps": {"value": {"hbm": 1.28e-4, "ddr": 1e-4}, "source": "test"},
}


def run_dir(tmp_path: Path, *, perf: bool = True, name: str = "phases_2s") -> Path:
    """Copy a golden run into a run directory, gzipping the CSV series as the store keeps them."""
    source = GOLDEN / name
    target = tmp_path / "run"
    for path in source.rglob("*"):
        if not path.is_file() or path.name == "README.md":
            continue
        rel = path.relative_to(source)
        if rel.parts[0] == "perf" and not perf:
            continue
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".csv":
            with gzip.open(dest.with_name(dest.name + ".gz"), "wt", encoding="utf-8") as handle:
                handle.write(path.read_text(encoding="utf-8"))
        else:
            shutil.copyfile(path, dest)
    return target


def edit_series(path: Path, change: Any) -> None:
    """Rewrite a gzipped CSV series row by row: `change(row)` returns the row (a dict, possibly
    edited) or `None` to drop it."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        rows = [r for r in (change(row) for row in reader) if r is not None]
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(directory: Path, *, calibration=CALIBRATION, idle: bool = True, perf=None):
    return m.compute_summary_metrics(
        directory,
        c.Protocol(warmup_requests=1, measured_requests=3),
        TINY_FACTS,
        calibration,
        directory / "idle" if idle else None,
        checkpoint=F32,
        kv_dtype="f32",
        placement={"tier": "hbm", "sockets": 1},
        sockets=[0, 1],
        perf=perf,
    )


def medians(block: dict[str, Any]) -> dict[str, Any]:
    return {k: v["median"] for k, v in block.items() if isinstance(v, dict)}


def socket(phase: dict[str, Any], s: int) -> dict[str, Any]:
    return next(entry for entry in phase["per_socket"] if entry["socket"] == s)


def test_phases_memory_fields_with_edge_prorating(tmp_path: Path) -> None:
    result = summarize(run_dir(tmp_path))
    prefill, decode = result.phases["prefill"], result.phases["decode"]
    # "Request 1, prefill [21, 22]": Stats over the one mem request
    assert prefill["total"]["ddr_read_bytes"]["n"] == 1
    p0, p1, pt = medians(socket(prefill, 0)), medians(socket(prefill, 1)), medians(prefill["total"])
    assert p0["ddr_read_bytes"] == approx(128_000) and p1["ddr_read_bytes"] == approx(32_000)
    assert pt["ddr_read_bytes"] == approx(160_000) and pt["hbm_read_bytes"] == approx(96_000)
    assert pt["ddr_write_bytes"] == approx(9_600) and pt["hbm_write_bytes"] == approx(9_600)
    assert pt["upi_rx_bytes"] == approx(960) and pt["upi_tx_bytes"] == approx(1_920)
    assert pt["bytes_read_per_token"] == approx(256) and p0["bytes_read_per_token"] == approx(192)
    assert pt["upi_bytes_per_token"] == approx(2.88)
    assert pt["hbm_read_gbps"] == approx(9.6e-5)
    assert p0["roofline_fraction"] == approx(0.5) and p1["roofline_fraction"] == approx(0.25)
    assert pt["roofline_fraction"] == approx(0.75)
    assert pt["nominal_bytes_per_token"] is None and pt["bytes_ratio"] is None
    # "Request 1, decode [22, 26]"
    d0, dt = medians(socket(decode, 0)), medians(decode["total"])
    assert d0["ddr_read_bytes"] == approx(928_000)
    assert dt["ddr_read_bytes"] == approx(1_056_000) and dt["hbm_read_bytes"] == approx(384_000)
    assert dt["bytes_read_per_token"] == approx(360_000)
    assert d0["bytes_read_per_token"] == approx(296_000)
    assert dt["upi_bytes_per_token"] == approx(2_880) and d0["upi_bytes_per_token"] == approx(1_920)
    assert dt["roofline_fraction"] == approx(0.75) and d0["roofline_fraction"] == approx(0.5)
    assert dt["nominal_bytes_per_token"] == approx(833_792)
    assert decode["total"]["nominal_bytes_per_token"]["n"] == 3  # a model quantity: every request
    assert dt["bytes_ratio"] == approx(360_000 / 833_792)
    assert decode["total"]["bytes_ratio"]["n"] == 1
    assert d0["nominal_bytes_per_token"] is None and d0["bytes_ratio"] is None


def test_amx_busy_cycles_totals(tmp_path: Path) -> None:
    result = summarize(run_dir(tmp_path))
    totals = result.amx_busy_cycles
    # decode_outside_prefill (review F6): phases_2s/README.md "Shared intervals"
    assert set(totals) == {"prefill", "decode", "decode_outside_prefill"}
    prefill = result.phases["prefill"]["total"]["amx_busy_cycles"]
    assert prefill["n"] == 1 and totals["prefill"] == prefill["median"]
    decode = result.phases["decode"]["total"]["amx_busy_cycles"]
    assert totals["decode"] == (decode["median"] if decode["n"] else None)
    assert totals["decode"] == approx(3.6e9)
    assert totals["decode_outside_prefill"] == approx(3.15e9)
    no_perf = summarize(run_dir(tmp_path / "x", perf=False), perf={"available": False})
    assert no_perf.amx_busy_cycles == {"prefill": None, "decode": None}


def test_exact_sum_does_not_round_like_mean_times_n() -> None:
    counts = [2**60 + 1, 2**60 + 3, 7]
    assert m.exact_sum(counts) == sum(counts)
    assert m.exact_sum([float(2**40), None, 5]) == 2**40 + 5
    stat = m.stat(counts)
    assert stat["mean"] * stat["n"] != sum(counts)  # what the store used to derive
    assert m.exact_sum([None, None]) is None and m.exact_sum([]) is None


def test_phases_compute_fields(tmp_path: Path) -> None:  # "Request 2 (compute)"
    result = summarize(run_dir(tmp_path))
    prefill, decode = result.phases["prefill"], result.phases["decode"]
    assert prefill["total"]["ipc"]["n"] == 1
    p0, p1, pt = medians(socket(prefill, 0)), medians(socket(prefill, 1)), medians(prefill["total"])
    assert p0["ipc"] == approx(2.0) and p0["ghz_effective"] == approx(1.8)
    assert p0["amx_busy_share"] == approx(0.5) and p0["llc_misses"] == approx(1e6)
    assert p1["ipc"] == approx(1.0) and p1["ghz_effective"] == approx(0.9)
    assert p1["amx_busy_cycles"] == 0 and p1["amx_busy_share"] == 0  # a counted zero stays zero
    assert pt["cycles"] == approx(2.7e9) and pt["instructions"] == approx(4.5e9)
    assert pt["ipc"] == approx(4.5 / 2.7) and pt["ghz_effective"] == approx(1.35)
    assert pt["amx_busy_share"] == approx(1 / 3) and pt["llc_misses"] == approx(3e6)
    dt = medians(decode["total"])
    assert dt["cycles"] == approx(1.08e10) and dt["ipc"] == approx(4.5 / 2.7)


def test_phases_power_and_idle_subtraction(tmp_path: Path) -> None:  # "Power"
    result = summarize(run_dir(tmp_path))
    prefill, decode = result.phases["prefill"], result.phases["decode"]
    total = prefill["total"]
    sd = math.sqrt(((0.38 - 0.346_666_666_666_666_7) ** 2 + 2 * (0.33 - 0.346_666_666_666_666_7)
                    ** 2) / 2)
    _assert_stat(total["j_per_prompt_token"], n=3, median=0.33, mean=(0.38 + 0.66) / 3, min=0.33,
                 max=0.38, stdev=sd, cv=sd / ((0.38 + 0.66) / 3))
    _assert_stat(total["j_per_prompt_token_net"], n=3, median=0.231, max=0.281)
    _assert_stat(total["energy_pkg_j"], n=3, median=300, max=350)
    _assert_stat(socket(prefill, 0)["power_pkg_w"], n=3, median=200, max=250)
    _assert_stat(socket(prefill, 0)["j_per_prompt_token"], max=0.27, min=0.22)
    _assert_stat(socket(prefill, 0)["j_per_prompt_token_net"], max=0.215, min=0.165)
    _assert_stat(socket(prefill, 1)["j_per_prompt_token_net"], median=0.066, max=0.066)
    dec = decode["total"]
    _assert_stat(dec["j_per_output_token"], n=3, median=330, max=342.5, mean=(342.5 + 660) / 3)
    _assert_stat(dec["j_per_output_token_net"], n=3, median=231, max=243.5,
                 mean=(243.5 + 462) / 3)
    _assert_stat(dec["power_pkg_w"], median=300, max=(850 + 400) / 4)
    _assert_stat(prefill["total"]["duration_s"], n=3, median=1.0, stdev=0)
    _assert_stat(dec["duration_s"], n=3, median=4.0)
    # perf's RAPL rows (999 J per interval and socket) would give 2·999 J per second: the energy
    # above (300 J/s in total) is the powercap series
    assert result.phases["load"]["total"]["energy_pkg_j"] == approx(3000)


def test_phases_load_is_one_value(tmp_path: Path) -> None:  # "load"
    result = summarize(run_dir(tmp_path))
    load = result.phases["load"]
    assert result.load_s == approx(10.0)
    assert load["total"]["duration_s"] == approx(10.0)
    assert socket(load, 0)["ddr_read_bytes"] == 640_000
    assert load["total"]["hbm_read_bytes"] == 960_000
    assert load["total"]["roofline_fraction"] == approx(0.75)
    assert load["total"]["energy_pkg_j"] == approx(3000) and load["total"]["power_pkg_w"] == 300
    assert socket(load, 0)["energy_dram_j"] == approx(200)
    assert load["total"]["cycles"] is None
    assert "phases.load.total.cycles" in fields_of(result.warnings, "not_measured")
    assert "bytes_read_per_token" not in load["total"]


def test_roofline_fraction_is_null_for_hybrid_with_a_named_warning(tmp_path: Path) -> None:
    """hybrid reads two tiers at once: no single-tier ceiling; the bytes per tier stay."""
    result = m.compute_summary_metrics(
        run_dir(tmp_path),
        c.Protocol(warmup_requests=1, measured_requests=3),
        TINY_FACTS,
        CALIBRATION,
        None,
        checkpoint=F32,
        kv_dtype="f32",
        placement={"tier": "hybrid", "sockets": 1},
        sockets=[0, 1],
    )
    pt = medians(result.phases["prefill"]["total"])
    assert pt["roofline_fraction"] is None
    assert pt["hbm_read_bytes"] == approx(96_000) and pt["ddr_read_bytes"] == approx(160_000)
    fields = fields_of(result.warnings, "roofline_hybrid")
    assert "phases.decode.total.roofline_fraction" in fields
    assert "phases.prefill.per_socket.0.roofline_fraction" in fields
    assert not any("roofline" in f for f in fields_of(result.warnings, "calibration_missing"))


def test_unknown_calibration_is_null_with_warning(tmp_path: Path) -> None:
    calibration = {k: v for k, v in CALIBRATION.items() if k not in ("ref_ghz", "roofline_gbps")}
    result = summarize(run_dir(tmp_path), calibration=calibration)
    pt = medians(result.phases["prefill"]["total"])
    assert pt["ghz_effective"] is None and pt["roofline_fraction"] is None
    assert pt["ipc"] == approx(4.5 / 2.7) and pt["ddr_read_bytes"] == approx(160_000)
    missing = fields_of(result.warnings, "calibration_missing")
    assert "phases.prefill.total.ghz_effective" in missing
    assert "phases.decode.per_socket.0.roofline_fraction" in missing
    assert "phases.load.total.roofline_fraction" in missing


def test_perf_unavailable_keeps_power(tmp_path: Path) -> None:
    perf = {"available": False, "reason": "perf_event_paranoid=2 and no sudo"}
    result = summarize(run_dir(tmp_path, perf=False), perf=perf)
    decode = result.phases["decode"]["total"]
    for name in ("cycles", "ipc", "hbm_read_bytes", "bytes_read_per_token", "roofline_fraction",
                 "bytes_ratio"):
        assert decode[name]["n"] == 0, name
    warned = [w for w in result.warnings if w["code"] == "perf_unavailable"]
    assert len(warned) == 1 and "perf_event_paranoid=2" in warned[0]["message"]
    assert "phases.decode.total.hbm_read_bytes" in warned[0]["fields"]
    assert "phases.load.per_socket.1.cycles" in warned[0]["fields"]
    _assert_stat(decode["j_per_output_token"], n=3, median=330)
    _assert_stat(decode["duration_s"], n=3, median=4.0)
    assert decode["nominal_bytes_per_token"]["median"] == approx(833_792)
    assert result.phases["load"]["total"]["energy_pkg_j"] == approx(3000)


def test_perf_series_missing_without_perf_summary_means_unavailable(tmp_path: Path) -> None:
    result = summarize(run_dir(tmp_path, perf=False))
    assert "perf_unavailable" in codes(result.warnings)
    assert result.phases["prefill"]["total"]["ipc"]["n"] == 0


def test_no_idle_baseline_nulls_only_the_net_fields(tmp_path: Path) -> None:
    result = summarize(run_dir(tmp_path), idle=False)
    total = result.phases["decode"]["total"]
    assert total["j_per_output_token_net"]["n"] == 0
    assert total["j_per_output_token"]["median"] == approx(330)
    assert "phases.decode.per_socket.0.j_per_output_token_net" in fields_of(
        result.warnings, "idle_baseline_unavailable"
    )


def test_no_power_series_and_no_perf_energy(tmp_path: Path) -> None:
    directory = run_dir(tmp_path)
    (directory / "power.csv.gz").unlink()
    for group in ("mem", "compute"):  # no perf RAPL rows either
        edit_series(directory / "perf" / f"{group}.csv.gz",
                    lambda row: None if row["event"].startswith("energy_") else row)
    result = summarize(directory)
    assert result.phases["decode"]["total"]["energy_pkg_j"]["n"] == 0
    assert result.phases["load"]["total"]["energy_pkg_j"] is None
    assert result.phases["decode"]["energy_source"] is None
    unavailable = fields_of(result.warnings, "rapl_unavailable")
    assert "phases.decode.total.j_per_output_token" in unavailable
    assert "phases.decode.energy_source" in unavailable
    assert result.phases["decode"]["total"]["ipc"]["median"] == approx(4.5 / 2.7)


def test_event_unavailable_names_the_reason(tmp_path: Path) -> None:
    perf = {"available": True, "events": {"mem": {"hbm_cas_rd": {
        "available": False, "reason": "uncore_type_14 PMU not found"}}}}
    result = summarize(run_dir(tmp_path), perf=perf)
    pt = result.phases["prefill"]["total"]
    assert pt["hbm_read_bytes"]["n"] == 0 and pt["bytes_read_per_token"]["n"] == 0
    assert pt["ddr_read_bytes"]["median"] == approx(160_000)
    unavailable = [w for w in result.warnings if w["code"] == "event_unavailable"]
    assert unavailable and "uncore_type_14 PMU not found" in unavailable[0]["message"]
    assert "phases.prefill.per_socket.0.hbm_read_bytes" in unavailable[0]["fields"]
    assert "phases.prefill.total.hbm_read_bytes" in fields_of(result.warnings, "derived_missing")


# --------------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------------


def test_entry_point_outputs(tmp_path: Path) -> None:
    result = summarize(run_dir(tmp_path))
    assert sorted(result.requests_metrics) == [0, 1, 2, 3]
    assert result.requests_metrics[1]["decode_tps"] == approx(1.0)  # 4 tokens in 4 s
    assert result.parameters == {"itl_first_k": 8, "depth_bucket_tokens": 256}
    summary = result.to_summary()
    assert set(summary) == {"parameters", "load_s", "metrics", "metrics_by_perf_group", "phases"}
    assert summary["metrics"]["ttft_s"]["n"] == 3
    assert sorted(summary["metrics_by_perf_group"]) == ["compute", "mem", "none"]
    assert set(result.phases) == {"load", "prefill", "decode"}
    json.dumps(summary, allow_nan=False)  # JSON-able, no NaN
    json.dumps(result.requests_metrics, allow_nan=False)
    for item in result.warnings:
        assert set(item) == {"code", "message", "fields"}
    assert result.cv["above"] == []  # identical requests: cv 0


def test_entry_point_writes_nothing(tmp_path: Path) -> None:
    directory = run_dir(tmp_path)
    before = {p: p.stat().st_mtime_ns for p in directory.rglob("*")}
    summarize(directory)
    assert {p: p.stat().st_mtime_ns for p in directory.rglob("*")} == before


def test_inputs_from_run_yaml() -> None:
    run_yaml = {
        "protocol": {"cv_threshold": 0.05},
        "model": {"architecture": TINY_FACTS},
        "calibration": CALIBRATION,
        "checkpoint": F32,
        "engine": {"kv_dtype": "f32"},
        "placement": {"tier": "hbm", "sockets": 1},
        "topology": {"sockets": [{"socket": 0}, {"socket": 1}]},
    }
    got = m.inputs_from_run_yaml(run_yaml)
    assert got["sockets"] == [0, 1] and got["kv_dtype"] == "f32"
    assert got["model_facts"] is TINY_FACTS and got["placement"]["tier"] == "hbm"


def test_read_perf_series_parses_empty_cells(tmp_path: Path) -> None:
    path = tmp_path / "mem.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("t_start_ns,t_end_ns,request_index,socket,event,raw_event,value,unit,"
                     "running_pct\n1,2,,,ddr_cas_rd,\"a,b\",,,\n")
    (row,) = m.read_perf_series(path)
    assert row.request_index is None and row.socket is None and row.value is None
    assert row.raw_event == "a,b" and row.running_pct is None


def null_paths(result: m.MetricsResult) -> set[str]:
    """Dotted paths of every null value (Stat with n = 0, or a single null) in the result."""
    out: set[str] = set()
    for name, value in result.metrics.items():
        if value["n"] == 0:
            out.add(f"metrics.{name}")
    for index, values in result.requests_metrics.items():
        out |= {f"requests.{index}.metrics.{k}" for k, v in values.items() if v is None}
    for phase, block in result.phases.items():
        scopes = [(f"per_socket.{e['socket']}", e) for e in block["per_socket"]]
        shared = ("shared_fraction", block["shared_fraction"])
        for where, values in [*scopes, ("total", block["total"]), shared]:
            for name, value in values.items():
                empty = value["n"] == 0 if isinstance(value, dict) else value is None
                if name != "socket" and empty:
                    out.add(f"phases.{phase}.{where}.{name}")
        if block["energy_source"] is None:
            out.add(f"phases.{phase}.energy_source")
    return out


@pytest.mark.parametrize("variant", ["full", "no_calibration", "no_perf", "no_idle", "no_power"])
def test_every_null_is_explained_by_a_warning(tmp_path: Path, variant: str) -> None:
    directory = run_dir(tmp_path, perf=variant != "no_perf")
    kwargs: dict[str, Any] = {}
    if variant == "no_calibration":
        kwargs["calibration"] = {k: v for k, v in CALIBRATION.items() if k != "ref_ghz"}
    if variant == "no_perf":
        kwargs["perf"] = {"available": False, "reason": "no permission"}
    if variant == "no_idle":
        kwargs["idle"] = False
    if variant == "no_power":
        (directory / "power.csv.gz").unlink()
    result = summarize(directory, **kwargs)
    explained = {f for w in result.warnings for f in w["fields"]}
    # Stats of fields whose perf group no request of this fixture ran are not nulls here; the
    # mem/compute split is by design (results-format §8.3)
    unexplained = sorted(null_paths(result) - explained)
    assert unexplained == []


def test_run_without_markers_or_series_explains_every_null(tmp_path: Path) -> None:
    directory = tmp_path / "run"
    directory.mkdir()
    shutil.copyfile(GOLDEN / "requests_r5" / "requests.jsonl", directory / "requests.jsonl")
    result = m.compute_summary_metrics(directory, {"cv_threshold": 0.05}, TINY_FACTS,
                                       CALIBRATION, parameters=SMALL)
    assert result.metrics["ttft_s"]["n"] == 5 and result.load_s is None
    assert result.phases["load"] is None
    explained = {f for w in result.warnings for f in w["fields"]}

    def covered(path: str) -> bool:
        parts = path.split(".")
        return any(".".join(parts[:i]) in explained for i in range(1, len(parts) + 1))

    result.phases.pop("load")
    assert [p for p in sorted(null_paths(result)) if not covered(p)] == []
    assert {"markers_unavailable", "window_missing", "cv_above_threshold"} <= codes(result.warnings)


# --------------------------------------------------------------------------------------------------
# Review fixes R-3: shared intervals (F6) and the perf RAPL fallback (F7)
# --------------------------------------------------------------------------------------------------


def test_phases_2s_shared_fractions(tmp_path: Path) -> None:  # phases_2s "Shared intervals"
    result = summarize(run_dir(tmp_path))
    prefill, decode = result.phases["prefill"], result.phases["decode"]
    assert medians(prefill["shared_fraction"])["ddr_read_bytes"] == approx(0.7)
    assert medians(prefill["shared_fraction"])["hbm_read_bytes"] == approx(0.5)
    assert medians(decode["shared_fraction"])["ddr_read_bytes"] == approx(3000 / 16500)
    assert medians(decode["shared_fraction"])["hbm_read_bytes"] == approx(0.25)
    assert medians(prefill["shared_fraction"])["amx_busy_cycles"] == approx(0.5)
    assert medians(decode["shared_fraction"])["amx_busy_cycles"] == approx(0.25)
    _assert_stat(prefill["shared_fraction"]["energy_pkg_j"], n=3, median=0.5, max=200 / 350)
    _assert_stat(decode["shared_fraction"]["energy_pkg_j"], n=3, median=0.25, max=0.28,
                 min=0.125)
    load = result.phases["load"]["shared_fraction"]
    assert load["energy_pkg_j"] == 0.0 and load["ddr_read_bytes"] == 0.0
    assert load["cycles"] is None  # the load session runs the mem group
    shared = fields_of(result.warnings, "window_shared_interval")
    assert {"phases.decode.total.amx_busy_cycles", "phases.prefill.per_socket.0.ddr_read_bytes",
            "phases.decode.total.energy_pkg_j"} <= shared
    assert not any(f.startswith("phases.load.") for f in shared)
    assert "window_below_resolution" not in codes(result.warnings)  # 1 s windows, 1 s intervals
    for phase in ("load", "prefill", "decode"):
        assert result.phases[phase]["energy_source"] == "powercap"
    assert "energy_source_perf" not in codes(result.warnings)


def amx_prefill_only(tmp_path: Path):
    return m.compute_summary_metrics(
        run_dir(tmp_path, name="amx_prefill_only"),
        {"cv_threshold": 0.05},
        TINY_FACTS,
        CALIBRATION,
        None,
        checkpoint=F32,
        kv_dtype="f32",
        placement={"tier": "hbm", "sockets": 1},
        sockets=[0],
    )


def test_amx_in_prefill_only_is_attributed_or_flagged(tmp_path: Path) -> None:
    """amx_prefill_only/README.md: every AMX cycle is in prefill, inside the 200 ms interval
    that decode shares. Prorating gives decode 60 000 AMX cycles; the attributable value is 0."""
    result = amx_prefill_only(tmp_path)
    assert result.amx_busy_cycles == {
        "prefill": 90_000,
        "decode": 60_000,
        "decode_outside_prefill": 0,
    }
    prefill, decode = result.phases["prefill"], result.phases["decode"]
    assert prefill["total"]["amx_busy_cycles"]["median"] == approx(90_000)
    assert decode["total"]["amx_busy_cycles"]["median"] == approx(60_000)  # kept, flagged
    assert prefill["total"]["cycles"]["median"] == approx(6e7)
    assert decode["total"]["cycles"]["median"] == approx(7.9e8)
    assert prefill["shared_fraction"]["amx_busy_cycles"]["median"] == 1.0
    assert decode["shared_fraction"]["amx_busy_cycles"]["median"] == 1.0
    assert decode["shared_fraction"]["cycles"]["median"] == approx(4e7 / 7.9e8)
    assert decode["shared_fraction"]["energy_pkg_j"]["median"] == approx(8 / 158)
    assert prefill["shared_fraction"]["energy_pkg_j"]["median"] == 1.0
    assert prefill["total"]["energy_pkg_j"]["median"] == approx(12.0)
    assert decode["total"]["energy_pkg_j"]["median"] == approx(158.0)
    assert prefill["total"]["j_per_prompt_token"]["median"] == approx(0.132)
    assert decode["total"]["j_per_output_token"]["median"] == approx(43.45)
    below = fields_of(result.warnings, "window_below_resolution")
    assert "phases.prefill.total.amx_busy_cycles" in below
    assert "phases.prefill.total.energy_pkg_j" in below
    assert not any(f.startswith("phases.decode.") for f in below)  # 790 ms > 200 ms
    shared = fields_of(result.warnings, "window_shared_interval")
    assert "phases.decode.total.amx_busy_cycles" in shared
    explained = {f for w in result.warnings for f in w["fields"]}
    new_paths = {p for p in null_paths(result) if "shared_fraction" in p or "energy_source" in p}
    assert sorted(new_paths - explained) == []


def test_amx_in_prefill_only_does_not_warn_amx_unexpected(tmp_path: Path) -> None:
    """amx_prefill_only/README.md "Check": the decode AMX check counts only decode intervals that
    do not overlap prefill; with the old input (decode 60 000) it warned amx_unexpected."""
    amx = amx_prefill_only(tmp_path).amx_busy_cycles
    run = tmp_path / "checked"
    shutil.copytree(Path(__file__).parent / "fixtures" / "checks" / "run_fp32", run)
    data = yaml.safe_load((run / "run.yaml").read_text())
    data["amx_expected"] = {"prefill": True, "decode": False}
    (run / "run.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    perf = {"available": True, "min_running_pct": 100.0}
    outcome = evaluate_run(run, driver_exit_code=0, perf=perf, amx_busy_cycles=amx)
    assert outcome.checks["amx_prefill"]["result"] == "pass"
    check = outcome.checks["amx_unexpected"]
    assert check["result"] == "pass" and check["value"] == {"decode": 0.0}
    assert "do not overlap prefill" in check["detail"] and "60000" in check["detail"]
    old = {"prefill": amx["prefill"], "decode": amx["decode"]}
    before = evaluate_run(run, driver_exit_code=0, perf=perf, amx_busy_cycles=old)
    assert before.checks["amx_unexpected"]["result"] == "warn"  # the reviewer's false positive
    assert "shared with prefill" in before.checks["amx_unexpected"]["detail"]


def test_decode_inside_the_shared_interval_is_below_resolution_in_the_check(tmp_path: Path) -> None:
    run = tmp_path / "checked"
    shutil.copytree(Path(__file__).parent / "fixtures" / "checks" / "run_fp32", run)
    data = yaml.safe_load((run / "run.yaml").read_text())
    data["amx_expected"] = {"prefill": True, "decode": False}
    (run / "run.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    amx = {"prefill": 5.0, "decode": 3.0, "decode_outside_prefill": None}
    outcome = evaluate_run(run, driver_exit_code=0, perf={"available": True}, amx_busy_cycles=amx)
    assert outcome.checks["amx_unexpected"]["result"] == "skipped"
    assert "window_below_resolution" in {w["code"] for w in outcome.warnings}


IDLE_PERF_W = {(0, "energy_pkg"): 500.0, (0, "energy_ram"): 50.0,
               (1, "energy_pkg"): 400.0, (1, "energy_ram"): 40.0}


def write_idle_perf(directory: Path) -> None:
    """`idle/perf-mem.csv.gz`: 10 × 1 s of perf RAPL rows (phases_2s/README.md "perf RAPL")."""
    lines = ["t_start_ns,t_end_ns,request_index,socket,event,raw_event,value,unit,running_pct"]
    for k in range(10):
        for (socket_id, event), joules in IDLE_PERF_W.items():
            lines.append(f"{k * 10**9},{(k + 1) * 10**9},,{socket_id},{event},{event},{joules},"
                         "Joules,100.0")
    with gzip.open(directory / "idle" / "perf-mem.csv.gz", "wt", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def test_perf_rapl_fills_energy_when_powercap_is_missing(tmp_path: Path) -> None:
    """phases_2s/README.md "perf RAPL fallback": no power.csv.gz, perf energy in Joules."""
    directory = run_dir(tmp_path)
    (directory / "power.csv.gz").unlink()
    result = summarize(directory)
    prefill, decode, load = (result.phases[p] for p in ("prefill", "decode", "load"))
    for block in (prefill, decode, load):
        assert block["energy_source"] == "perf"
    _assert_stat(prefill["total"]["energy_pkg_j"], n=2, median=1998, min=1998, max=1998)
    _assert_stat(socket(prefill, 0)["energy_dram_j"], n=2, median=99)
    _assert_stat(prefill["total"]["j_per_prompt_token"], n=2, median=2.196)
    _assert_stat(decode["total"]["j_per_output_token"], n=2, median=2196)
    _assert_stat(decode["total"]["power_pkg_w"], n=2, median=1998)
    assert load["total"]["energy_pkg_j"] == approx(19980)
    assert decode["shared_fraction"]["energy_pkg_j"]["median"] == approx(0.25)
    # the idle baseline has powercap only: no perf energy to subtract
    assert decode["total"]["j_per_output_token_net"]["n"] == 0
    idle = [w for w in result.warnings if w["code"] == "idle_baseline_unavailable"]
    assert idle and "no perf energy" in idle[0]["message"]
    assert "phases.decode.per_socket.0.j_per_output_token_net" in idle[0]["fields"]
    assert "phases.decode.energy_source" in fields_of(result.warnings, "energy_source_perf")
    none = [w for w in result.warnings if w["code"] == "not_measured" and "energy source" in
            w["message"]]
    assert none and "request 3" in none[0]["message"]  # the request without perf
    explained = {f for w in result.warnings for f in w["fields"]}
    assert sorted(null_paths(result) - explained) == []


def test_perf_idle_baseline_is_subtracted_from_perf_energy(tmp_path: Path) -> None:
    directory = run_dir(tmp_path)
    (directory / "power.csv.gz").unlink()
    write_idle_perf(directory)
    result = summarize(directory)
    # prefill: 2196 J − (500 + 50 + 400 + 40) W × 1 s = 1206 J over 1000 tokens
    _assert_stat(result.phases["prefill"]["total"]["j_per_prompt_token_net"], n=2, median=1.206)
    # decode: 8784 J − 990 W × 4 s = 4824 J over 4 tokens
    _assert_stat(result.phases["decode"]["total"]["j_per_output_token_net"], n=2, median=1206)
    # socket 0 prefill: (999 + 99 − 550) / 1000
    _assert_stat(socket(result.phases["prefill"], 0)["j_per_prompt_token_net"], median=0.548)


def test_powercap_net_values_never_use_the_perf_idle_baseline(tmp_path: Path) -> None:
    directory = run_dir(tmp_path)
    write_idle_perf(directory)
    result = summarize(directory)  # powercap is complete: powercap idle (phases_2s "Power")
    assert result.phases["decode"]["energy_source"] == "powercap"
    _assert_stat(result.phases["decode"]["total"]["j_per_output_token_net"], n=3, median=231)


def test_one_source_per_phase_never_mixed(tmp_path: Path) -> None:
    """powercap without DRAM rows and complete perf RAPL: the phase takes perf for every value,
    package included (powercap's 200 J/s package is not mixed with perf's DRAM)."""
    directory = run_dir(tmp_path)
    edit_series(directory / "power.csv.gz", lambda row: None if row["domain"] == "dram" else row)
    result = summarize(directory)
    prefill = result.phases["prefill"]
    assert prefill["energy_source"] == "perf"
    _assert_stat(prefill["total"]["energy_pkg_j"], n=2, median=1998)
    _assert_stat(prefill["total"]["energy_dram_j"], n=2, median=198)
    # without perf RAPL rows the same powercap series stays the source; DRAM is null
    for group in ("mem", "compute"):
        edit_series(directory / "perf" / f"{group}.csv.gz",
                    lambda row: None if row["event"].startswith("energy_") else row)
    result = summarize(directory)
    prefill = result.phases["prefill"]
    assert prefill["energy_source"] == "powercap"
    _assert_stat(prefill["total"]["energy_pkg_j"], n=3, median=300)
    assert prefill["total"]["energy_dram_j"]["n"] == 0
    assert "phases.prefill.per_socket.0.energy_dram_j" in fields_of(result.warnings,
                                                                     "rapl_unavailable")


def test_perf_energy_in_an_unknown_unit_is_never_used(tmp_path: Path) -> None:
    directory = run_dir(tmp_path)
    (directory / "power.csv.gz").unlink()
    for group in ("mem", "compute"):
        edit_series(directory / "perf" / f"{group}.csv.gz",
                    lambda row: {**row, "unit": "mJ"} if row["event"].startswith("energy_")
                    else row)
    result = summarize(directory)
    assert result.phases["prefill"]["energy_source"] is None
    assert result.phases["prefill"]["total"]["energy_pkg_j"]["n"] == 0
    assert "perf_energy_unit" in codes(result.warnings)
