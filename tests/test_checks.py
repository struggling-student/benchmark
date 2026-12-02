"""Validity checks and cross-engine agreement (brief §4.6, results-format §9 and §6.2).

The base fixture `tests/fixtures/checks/run_fp32` is a trimmed fake-engine run (1 warm-up, 3
measured requests, FP32, no perf). Failing cases are made by copying it and changing one file.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from bench import checks
from bench.checks import (
    AGREEMENT_COLUMNS,
    CHECK_NAMES,
    ChecksError,
    cv_flag,
    evaluate_run,
    first_divergence,
    index_status,
    write_agreement,
)

FIXTURES = Path(__file__).parent / "fixtures" / "checks"
BASE = FIXTURES / "run_fp32"


def fixture_json(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def edit_requests(directory: Path, mutate: Any) -> None:
    file = directory / "requests.jsonl"
    lines = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
    mutate(lines)
    file.write_text("".join(json.dumps(line) + "\n" for line in lines))


class Run:
    """A writable copy of the base run directory."""

    def __init__(self, path: Path) -> None:
        shutil.copytree(BASE, path)
        self.path = path

    def yaml(self, mutate: Any) -> None:
        file = self.path / "run.yaml"
        data = yaml.safe_load(file.read_text())
        mutate(data)
        file.write_text(yaml.safe_dump(data, sort_keys=False))

    def requests(self, mutate: Any) -> None:
        edit_requests(self.path, mutate)

    def json(self, name: str, data: Any) -> None:
        file = self.path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(data))

    def placement(self, fixture: str) -> None:
        self.json("placement.json", fixture_json(fixture))


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run(tmp_path / "run")


def result_of(outcome: checks.CheckResult, name: str) -> str:
    return outcome.checks[name]["result"]


def warning_codes(outcome: checks.CheckResult) -> list[str]:
    return [w["code"] for w in outcome.warnings]


def evaluate(run: Run, **kwargs: Any) -> checks.CheckResult:
    kwargs.setdefault("driver_exit_code", 0)
    return evaluate_run(run.path, **kwargs)


# --- the base run ---------------------------------------------------------------------------------


def test_base_run_is_valid_and_reports_every_check_in_order(run: Run) -> None:
    outcome = evaluate(run)
    assert tuple(outcome.checks) == CHECK_NAMES
    assert outcome.status == "valid" and outcome.reasons == []
    for name in (
        "driver_exit",
        "trace_valid",
        "output_length",
        "merged_stream_items",
        "prompt_length",
        "manifest_hash",
        "request_count",
        "size_budget",
    ):
        assert result_of(outcome, name) == "pass", name
    for check in outcome.checks.values():
        assert set(check) == {"result", "detail", "value"}
        assert check["result"] in {"pass", "fail", "warn", "skipped"}


def test_every_skipped_check_carries_a_warning_naming_it(run: Run) -> None:
    outcome = evaluate(run)
    skipped = [n for n, c in outcome.checks.items() if c["result"] == "skipped"]
    assert {"placement_match", "no_multiplexing", "prefix_cache_off", "cv"} <= set(skipped)
    for name in skipped:
        assert any(f"checks.{name}" in w["fields"] for w in outcome.warnings), name
    # nothing was measured, so no pass is claimed for what needs measurements
    assert outcome.checks["no_multiplexing"]["result"] == "skipped"


def test_to_summary_fields_and_index_status_for_a_valid_run(run: Run) -> None:
    outcome = evaluate(run)
    fields = outcome.to_summary_fields()
    assert fields["status"] == "valid" and fields["reasons"] == []
    assert list(fields["checks"]) == list(CHECK_NAMES)
    assert index_status(outcome) == ("valid", None)


# --- driver_exit ----------------------------------------------------------------------------------


def test_driver_exit_passes_on_zero_and_fails_on_nonzero_signal_or_unknown(run: Run) -> None:
    assert result_of(evaluate(run, driver_exit_code=0), "driver_exit") == "pass"
    bad = evaluate(run, driver_exit_code=3)
    assert result_of(bad, "driver_exit") == "fail" and bad.status == "invalid"
    assert "code 3" in bad.reasons[0]["message"] and bad.reasons[0]["check"] == "driver_exit"
    killed = evaluate(run, driver_exit_code=None, driver_signal="SIGKILL")
    assert "SIGKILL" in killed.checks["driver_exit"]["detail"]
    (run.path / "summary.json").unlink()
    unknown = evaluate_run(run.path)
    assert result_of(unknown, "driver_exit") == "fail"  # never passes silently


def test_driver_exit_falls_back_to_summary_json(run: Run) -> None:
    assert result_of(evaluate_run(run.path), "driver_exit") == "pass"  # fixture summary says 0
    summary = json.loads((run.path / "summary.json").read_text())
    summary["driver_exit_code"] = 2
    run.json("summary.json", summary)
    assert result_of(evaluate_run(run.path), "driver_exit") == "fail"


# --- trace and per-request checks -----------------------------------------------------------------


def test_trace_valid_fails_on_a_broken_stamp_and_names_the_code(run: Run) -> None:
    def break_done(lines: list[dict[str, Any]]) -> None:
        lines[1]["t_done_ns"] += 1

    run.requests(break_done)
    outcome = evaluate(run)
    assert result_of(outcome, "trace_valid") == "fail"
    assert "done_mismatch" in outcome.checks["trace_valid"]["detail"]
    assert "done_mismatch" in outcome.checks["trace_valid"]["value"]
    assert [r["check"] for r in outcome.reasons] == ["trace_valid"]
    assert index_status(outcome) == ("invalid", "trace_valid")


def test_trace_valid_fails_when_a_trace_file_is_missing(run: Run) -> None:
    (run.path / "markers.jsonl").unlink()
    outcome = evaluate(run)
    assert result_of(outcome, "trace_valid") == "fail"
    assert "markers.jsonl" in outcome.checks["trace_valid"]["detail"]
    assert outcome.status == "invalid"


def test_output_length_fails_when_a_request_has_the_wrong_token_count(run: Run) -> None:
    def short(lines: list[dict[str, Any]]) -> None:
        lines[2]["token_ids"] = lines[2]["token_ids"][:-1]

    run.requests(short)
    outcome = evaluate(run)
    assert result_of(outcome, "output_length") == "fail"
    assert outcome.checks["output_length"]["value"] == [2]
    assert "output_length" in [r["check"] for r in outcome.reasons]


def test_merged_stream_items_fails_when_there_are_fewer_stamps_than_tokens(run: Run) -> None:
    def merge(lines: list[dict[str, Any]]) -> None:
        lines[1]["t_token_ns"] = lines[1]["t_token_ns"][:-1]

    run.requests(merge)
    outcome = evaluate(run)
    assert result_of(outcome, "merged_stream_items") == "fail"
    assert "ADR-004" in outcome.checks["merged_stream_items"]["detail"]
    assert result_of(outcome, "output_length") == "pass"


def test_prompt_length_fails_when_prompt_tokens_differ_from_input_tokens(run: Run) -> None:
    def wrong(lines: list[dict[str, Any]]) -> None:
        lines[3]["prompt_tokens"] = 31

    run.requests(wrong)
    outcome = evaluate(run)
    assert result_of(outcome, "prompt_length") == "fail"
    assert outcome.checks["prompt_length"]["value"] == [3]


def test_manifest_hash_fails_when_a_request_has_another_hash(run: Run) -> None:
    def wrong(lines: list[dict[str, Any]]) -> None:
        lines[0]["manifest_sha256"] = "0" * 64

    run.requests(wrong)
    outcome = evaluate(run)
    assert result_of(outcome, "manifest_hash") == "fail"
    assert result_of(outcome, "prompt_length") == "pass"


def test_request_count_fails_on_a_missing_request_and_on_wrong_kinds(run: Run) -> None:
    run.requests(lambda lines: lines.pop())
    outcome = evaluate(run)
    assert result_of(outcome, "request_count") == "fail"
    assert outcome.checks["request_count"]["value"] == {"warmup": 1, "measured": 2}
    assert "3 expected" in outcome.checks["request_count"]["detail"]


def test_request_count_follows_the_protocol_of_run_yaml(run: Run) -> None:
    run.requests(lambda lines: lines.pop())

    def two(data: dict[str, Any]) -> None:
        data["protocol"]["measured_requests"] = 2

    run.yaml(two)
    assert result_of(evaluate(run), "request_count") == "pass"


# --- missing inputs never crash and never pass silently -------------------------------------------


def test_missing_requests_file_is_a_failure_and_dependents_are_skipped_with_warnings(
    run: Run,
) -> None:
    (run.path / "requests.jsonl").unlink()
    outcome = evaluate(run)
    assert outcome.status == "invalid"
    assert result_of(outcome, "trace_valid") == "fail"
    for name in (
        "output_length",
        "merged_stream_items",
        "prompt_length",
        "manifest_hash",
        "request_count",
    ):
        assert result_of(outcome, name) == "skipped", name
        assert any(f"checks.{name}" in w["fields"] for w in outcome.warnings)
    assert "trace_unavailable" in warning_codes(outcome)


def test_missing_run_yaml_invalidates_the_run_and_skips_what_needs_it(run: Run) -> None:
    (run.path / "run.yaml").unlink()
    outcome = evaluate(run)
    assert outcome.status == "invalid"
    assert result_of(outcome, "trace_valid") == "fail"
    assert "run.yaml" in outcome.checks["trace_valid"]["detail"]
    assert result_of(outcome, "prompt_length") == "skipped"
    assert result_of(outcome, "amx_prefill") == "skipped"
    assert "run_yaml_unavailable" in warning_codes(outcome)


def test_corrupt_files_do_not_crash(run: Run) -> None:
    (run.path / "requests.jsonl").write_text("{not json\n")
    (run.path / "placement.json").write_text("[]")
    (run.path / "run.yaml").write_text(":\n  - [unterminated")
    outcome = evaluate(run)
    assert outcome.status == "invalid"
    assert result_of(outcome, "placement_match") == "skipped"


def test_a_missing_directory_does_not_crash(tmp_path: Path) -> None:
    outcome = evaluate_run(tmp_path / "nothing-here", driver_exit_code=0)
    assert outcome.status == "invalid"
    assert all(c["result"] in {"fail", "skipped", "pass"} for c in outcome.checks.values())
    assert outcome.checks["size_budget"]["value"] == 0


# --- placement_match ------------------------------------------------------------------------------


def test_placement_threshold_unset_skips_with_a_warning_and_reports_the_share(run: Run) -> None:
    run.placement("placement_ok.json")
    outcome = evaluate(run)
    check = outcome.checks["placement_match"]
    assert check["result"] == "skipped"
    assert check["value"] == {"after_load": 0.995, "after_run": 0.99}
    assert "placement_threshold_unset" in warning_codes(outcome)
    assert outcome.status == "valid"


def test_placement_match_passes_above_and_fails_below_the_threshold(run: Run) -> None:
    run.placement("placement_ok.json")
    assert result_of(evaluate(run, placement_threshold=0.9), "placement_match") == "pass"
    run.placement("placement_low.json")
    outcome = evaluate(run, placement_threshold=0.9)
    assert result_of(outcome, "placement_match") == "fail"
    assert "after_run" in outcome.checks["placement_match"]["detail"]
    assert outcome.checks["placement_match"]["value"]["after_run"] == 0.40
    assert index_status(outcome) == ("invalid", "placement_match")


def test_placement_match_without_evidence_or_file_is_skipped_with_a_warning(run: Run) -> None:
    assert result_of(evaluate(run, placement_threshold=0.9), "placement_match") == "skipped"
    run.placement("placement_no_evidence.json")
    outcome = evaluate(run, placement_threshold=0.9)
    assert result_of(outcome, "placement_match") == "skipped"
    assert "placement_report_unavailable" in warning_codes(outcome)


def test_placement_match_reads_the_flat_shape_of_results_format(run: Run) -> None:
    run.json(
        "placement.json",
        {"requested": {}, "measured": {"bytes_by_tier": {}, "share_on_requested_tier": 0.5}},
    )
    assert result_of(evaluate(run, placement_threshold=0.9), "placement_match") == "fail"
    assert result_of(evaluate(run, placement_threshold=0.4), "placement_match") == "pass"


def test_placement_match_is_skipped_for_hybrid_with_a_named_warning(run: Run) -> None:
    """hybrid has no single requested tier: skipped (never fail), whatever the share says."""
    run.yaml(lambda d: d["placement"].update(key="hybrid-2s", tier="hybrid", sockets=2))
    bytes_by_tier = {"hbm": 6 * 2**30, "ddr": 2 * 2**30, "unknown": 0}
    run.json(
        "placement.json",
        {
            "requested": {"tier": "hybrid"},
            "measured": {"bytes_by_tier": bytes_by_tier, "share_on_requested_tier": None},
        },
    )
    outcome = evaluate(run, placement_threshold=0.9)
    assert result_of(outcome, "placement_match") == "skipped"
    assert "placement_match_hybrid" in warning_codes(outcome)
    assert outcome.status == "valid"


@pytest.mark.parametrize("bad", [0, -0.1, 1.5, True])
def test_placement_threshold_must_be_a_share(run: Run, bad: Any) -> None:
    with pytest.raises(ValueError, match="placement_threshold"):
        evaluate(run, placement_threshold=bad)


def vllm(run: Run, variant: str, placement: str) -> None:
    def label(data: dict[str, Any]) -> None:
        data["engine"] = {"key": "vllm", "family": "vllm", "variant": variant, "patched": False}

    run.yaml(label)
    run.placement(placement)


def test_variant_detection_names_the_variant_and_warns_on_a_mismatch(run: Run) -> None:
    vllm(run, "hbm-patched", "placement_vllm_stock.json")
    outcome = evaluate(run, placement_threshold=0.9)
    assert outcome.variant_detected == "stock"
    assert outcome.variant_check["labelled"] == "hbm-patched"
    assert "variant_mismatch" in warning_codes(outcome)
    assert result_of(outcome, "placement_match") == "fail"  # 2% on the HBM tier

    vllm(run, "stock", "placement_vllm_stock.json")
    outcome = evaluate(run, placement_threshold=0.9)
    assert outcome.variant_detected == "stock" and "variant_mismatch" not in warning_codes(outcome)


def test_variant_detection_agrees_with_the_label_for_the_patched_variant(run: Run) -> None:
    vllm(run, "hbm-patched", "placement_vllm_hbm.json")
    outcome = evaluate(run, placement_threshold=0.9)
    assert outcome.variant_detected == "hbm-patched"
    assert "variant_mismatch" not in warning_codes(outcome)
    assert result_of(outcome, "placement_match") == "pass"


def test_variant_undetermined_warns(run: Run) -> None:
    vllm(run, "hbm-patched", "placement_vllm_mixed.json")
    outcome = evaluate(run, placement_threshold=0.9)
    assert outcome.variant_detected == "undetermined"
    assert "variant_undetermined" in warning_codes(outcome)


def test_variant_is_not_detected_without_a_threshold_or_for_other_engines(run: Run) -> None:
    vllm(run, "hbm-patched", "placement_vllm_stock.json")
    outcome = evaluate(run)  # no threshold: detect_variant has no default min_share
    assert outcome.variant_detected is None
    assert "variant_detection_unavailable" in warning_codes(outcome)
    run.placement("placement_ok.json")
    run.yaml(lambda d: d.update(engine={"key": "llamacpp", "family": "llamacpp"}))
    other = evaluate(run, placement_threshold=0.9)
    assert other.variant_detected is None
    assert "variant_detection_unavailable" not in warning_codes(other)


# --- amx ------------------------------------------------------------------------------------------

PERF_OK = fixture_json("perf_ok.json")
PERF_OFF = fixture_json("perf_unavailable.json")


def q8(run: Run) -> None:
    run.yaml(lambda d: d.update(amx_expected={"prefill": True, "decode": False}))


def test_amx_prefill_passes_when_busy_and_fails_when_zero(run: Run) -> None:
    q8(run)
    ok = evaluate(run, perf=PERF_OK, amx_busy_cycles={"prefill": 1.5e9, "decode": 0})
    assert result_of(ok, "amx_prefill") == "pass" and ok.checks["amx_prefill"]["value"] == 1.5e9
    assert result_of(ok, "amx_unexpected") == "pass"
    bad = evaluate(run, perf=PERF_OK, amx_busy_cycles={"prefill": 0, "decode": 0})
    assert result_of(bad, "amx_prefill") == "fail" and bad.status == "invalid"
    assert index_status(bad) == ("invalid", "amx_prefill")


def test_amx_prefill_is_skipped_when_perf_is_unavailable(run: Run) -> None:
    q8(run)
    outcome = evaluate(run, perf=PERF_OFF, amx_busy_cycles=None)
    assert result_of(outcome, "amx_prefill") == "skipped"
    assert result_of(outcome, "amx_unexpected") == "skipped"
    assert "perf_unavailable" in warning_codes(outcome)
    assert "perf_event_paranoid=2" in outcome.checks["amx_prefill"]["detail"]
    assert outcome.status == "valid"  # unavailable evidence is a warning, not a failure (ADR-012)


def test_amx_prefill_without_the_event_while_perf_runs_is_skipped_with_a_warning(run: Run) -> None:
    q8(run)
    outcome = evaluate(run, perf=PERF_OK, amx_busy_cycles={"prefill": None, "decode": 0})
    assert result_of(outcome, "amx_prefill") == "skipped"
    assert "event_unavailable" in warning_codes(outcome)


def test_amx_is_not_required_in_fp32_cells(run: Run) -> None:
    outcome = evaluate(run, perf=PERF_OK, amx_busy_cycles={"prefill": 0, "decode": 0})
    assert result_of(outcome, "amx_prefill") == "pass"
    assert "not expected" in outcome.checks["amx_prefill"]["detail"]


def test_amx_unexpected_only_warns(run: Run) -> None:
    q8(run)
    outcome = evaluate(run, perf=PERF_OK, amx_busy_cycles={"prefill": 10, "decode": 5})
    assert result_of(outcome, "amx_unexpected") == "warn"
    assert outcome.checks["amx_unexpected"]["value"] == {"decode": 5.0}
    assert "amx_unexpected" in warning_codes(outcome)
    assert outcome.status == "valid"
    fp32 = evaluate(
        Run(run.path.parent / "again"), perf=PERF_OK, amx_busy_cycles={"prefill": 1, "decode": 0}
    )
    assert result_of(fp32, "amx_unexpected") == "warn"
    assert fp32.checks["amx_unexpected"]["value"] == {"prefill": 1.0, "decode": 0.0}


def test_amx_unexpected_notes_a_phase_that_was_not_measured(run: Run) -> None:
    q8(run)
    outcome = evaluate(run, perf=PERF_OK, amx_busy_cycles={"prefill": 10, "decode": None})
    # decode is the only phase watched in a Q8 cell and it was not measured
    assert result_of(outcome, "amx_unexpected") == "skipped"
    outcome = evaluate(run, perf=PERF_OK, amx_busy_cycles={"prefill": None, "decode": 0})
    assert result_of(outcome, "amx_unexpected") == "pass"


# --- amx_build (review F14) -----------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]
# The `isa` sentences of scripts/build-tinyllama.sh and scripts/build-llamacpp.sh, verbatim.
TL_ISA_AMX = (
    "x86-64: AVX-512 and AMX (AMX-INT8, AMX-BF16) kernels compiled; "
    "chosen at run time (LLAMA_KERNELS)"
)
TL_ISA_AVX512 = "x86-64: AVX-512 kernels compiled, no AMX; chosen at run time (LLAMA_KERNELS)"
TL_ISA_SCALAR = "arm64: scalar kernels only (no AVX-512 or AMX code compiled)"
LC_ISA_AMX = (
    "x86-64: AMX-INT8 kernels compiled (AMX extra buffer type for Q4_0/Q4_1/Q8_0/K-quants/IQ4_XS); "
    "CPU backend predefined macros: x86_64, AVX512F, AVX512VNNI, AMX_INT8"
)
LC_ISA_AVX512 = (
    "x86-64: AVX-512 kernels compiled, no AMX kernels; "
    "CPU backend predefined macros: x86_64, AVX512F"
)
LC_ISA_NONE = "aarch64: no AVX-512 or AMX kernels; CPU backend predefined macros: aarch64"


def built(run: Run, family: str, build: dict[str, Any] | None, prefill: bool = True) -> None:
    """A Q8 (or FP32) cell of a native engine with the given `run.yaml` `engine.build`."""

    def mutate(data: dict[str, Any]) -> None:
        data["amx_expected"] = {"prefill": prefill, "decode": False}
        data["engine"]["family"] = family
        data["engine"]["build"] = build

    run.yaml(mutate)


def test_amx_build_passes_for_fp32_and_skips_the_fake_engine(run: Run) -> None:
    outcome = evaluate(run)
    assert result_of(outcome, "amx_build") == "pass" and outcome.status == "valid"
    q8(run)  # a fake-engine Q8 cell: there is no build, the run stays valid
    outcome = evaluate(run)
    assert result_of(outcome, "amx_build") == "skipped" and outcome.status == "valid"
    assert "not_applicable" in warning_codes(outcome)


@pytest.mark.parametrize(
    ("family", "build"),
    [
        ("tinyllama", {"isa": TL_ISA_AMX, "options": {"amx_compiled": False}}),  # structured wins
        ("tinyllama", {"isa": TL_ISA_AMX, "amx_compiled": False}),
        ("tinyllama", {"isa": TL_ISA_AVX512}),
        ("tinyllama", {"isa": TL_ISA_SCALAR}),
        ("llamacpp", {"isa": LC_ISA_AVX512}),
        ("llamacpp", {"isa": LC_ISA_NONE}),
    ],
)
def test_amx_build_fails_a_q8_cell_on_a_build_without_amx(
    run: Run, family: str, build: dict[str, Any]
) -> None:
    built(run, family, build)
    outcome = evaluate(run)  # no perf at all: amx_prefill is skipped, amx_build still decides
    assert result_of(outcome, "amx_prefill") == "skipped"
    assert result_of(outcome, "amx_build") == "fail" and outcome.status == "invalid"
    assert outcome.checks["amx_build"]["value"]["amx_compiled"] is False
    assert index_status(outcome) == ("invalid", "amx_build")


@pytest.mark.parametrize(
    ("family", "build"),
    [
        ("tinyllama", {"isa": TL_ISA_AVX512, "options": {"amx_compiled": True}}),
        ("tinyllama", {"isa": TL_ISA_AMX}),
        ("llamacpp", {"isa": LC_ISA_AMX}),
    ],
)
def test_amx_build_passes_on_an_amx_build(run: Run, family: str, build: dict[str, Any]) -> None:
    built(run, family, build)
    outcome = evaluate(run)
    assert result_of(outcome, "amx_build") == "pass" and outcome.status == "valid"


def test_amx_build_is_not_required_where_amx_is_not_expected(run: Run) -> None:
    built(run, "llamacpp", {"isa": LC_ISA_AVX512}, prefill=False)
    outcome = evaluate(run)
    assert result_of(outcome, "amx_build") == "pass" and outcome.status == "valid"


@pytest.mark.parametrize(
    ("family", "build", "code"),
    [
        ("vllm", {"isa": None, "compiler": None}, "build_amx_unknown"),  # image: isa null
        ("llamacpp", {"isa": "something else"}, "build_amx_unknown"),
        ("tinyllama", None, "build_not_recorded"),
    ],
)
def test_amx_build_is_skipped_with_a_warning_when_the_facts_do_not_say(
    run: Run, family: str, build: dict[str, Any] | None, code: str
) -> None:
    built(run, family, build)
    outcome = evaluate(run)
    assert result_of(outcome, "amx_build") == "skipped" and outcome.status == "valid"
    assert any(w["code"] == code and "checks.amx_build" in w["fields"] for w in outcome.warnings)


def test_amx_build_isa_phrases_are_the_build_scripts_own() -> None:
    tl = (REPO / "scripts" / "build-tinyllama.sh").read_text(encoding="utf-8")
    lc = (REPO / "scripts" / "build-llamacpp.sh").read_text(encoding="utf-8")
    for isa in (TL_ISA_AMX, TL_ISA_AVX512):
        assert isa in tl
    assert "scalar kernels only (no AVX-512 or AMX code compiled)" in tl
    assert "AMX-INT8 kernels compiled (AMX extra buffer type" in lc
    assert "AVX-512 kernels compiled, no AMX kernels" in lc and "no AVX-512 or AMX kernels" in lc
    for phrase in checks.ISA_AMX_COMPILED:
        assert phrase in tl or phrase in lc
    for phrase in checks.ISA_AMX_NOT_COMPILED:
        assert phrase in tl and phrase in lc


def test_amx_unexpected_counts_decode_outside_prefill_only(run: Run) -> None:  # review F6
    q8(run)
    leak = {"prefill": 9.0, "decode": 6.0, "decode_outside_prefill": 0}
    outcome = evaluate(run, perf=PERF_OK, amx_busy_cycles=leak)
    check = outcome.checks["amx_unexpected"]
    assert check["result"] == "pass" and check["value"] == {"decode": 0.0}
    assert "do not overlap prefill" in check["detail"] and "6.0" in check["detail"]
    busy = {"prefill": 9.0, "decode": 6.0, "decode_outside_prefill": 4}
    outcome = evaluate(run, perf=PERF_OK, amx_busy_cycles=busy)
    assert result_of(outcome, "amx_unexpected") == "warn"
    assert outcome.checks["amx_unexpected"]["value"] == {"decode": 4.0}
    fp32 = Run(run.path.parent / "fp32")
    below = {"prefill": 0, "decode": 6.0, "decode_outside_prefill": None}
    outcome = evaluate(fp32, perf=PERF_OK, amx_busy_cycles=below)
    check = outcome.checks["amx_unexpected"]
    assert check["result"] == "pass" and check["value"] == {"prefill": 0.0}
    assert "no perf interval that does not overlap prefill" in check["detail"]


def test_amx_checks_follow_amx_expected_of_run_yaml_and_skip_without_it(run: Run) -> None:
    run.yaml(lambda d: d.pop("amx_expected"))
    outcome = evaluate(run, perf=PERF_OK, amx_busy_cycles={"prefill": 0, "decode": 0})
    assert result_of(outcome, "amx_prefill") == "skipped"
    assert result_of(outcome, "amx_unexpected") == "skipped"
    assert "run_yaml_unavailable" in warning_codes(outcome)


# --- no_multiplexing ------------------------------------------------------------------------------


def test_no_multiplexing_passes_fails_and_skips(run: Run) -> None:
    assert result_of(evaluate(run, perf=PERF_OK), "no_multiplexing") == "pass"
    bad = evaluate(
        run,
        perf=fixture_json("perf_multiplexed.json"),
        running_pct_by_event={"cycles": 100.0, "ddr_cas_rd": 71.5},
    )
    assert result_of(bad, "no_multiplexing") == "fail"
    assert "71.5" in bad.checks["no_multiplexing"]["detail"]
    assert "ddr_cas_rd" in bad.checks["no_multiplexing"]["detail"]
    assert index_status(bad) == ("invalid", "no_multiplexing")
    off = evaluate(run, perf=PERF_OFF)
    assert result_of(off, "no_multiplexing") == "skipped" and "perf_unavailable" in warning_codes(
        off
    )
    unknown = evaluate(run, perf={"available": True, "min_running_pct": None})
    assert result_of(unknown, "no_multiplexing") == "skipped"
    assert "running_pct_unavailable" in warning_codes(unknown)


def test_perf_falls_back_to_summary_json(run: Run) -> None:
    summary = json.loads((run.path / "summary.json").read_text())
    summary["perf"] = fixture_json("perf_multiplexed.json")
    run.json("summary.json", summary)
    assert result_of(evaluate_run(run.path, driver_exit_code=0), "no_multiplexing") == "fail"


# --- prefix_cache_off -----------------------------------------------------------------------------


def as_vllm(run: Run) -> None:
    run.yaml(lambda d: d.update(engine={"key": "vllm", "family": "vllm", "variant": "stock"}))
    run.json("engine/driver.json", {"resolved": {"enable_prefix_caching": False}, "notes": []})


def test_prefix_cache_off_is_not_applicable_outside_vllm(run: Run) -> None:
    outcome = evaluate(run)
    assert result_of(outcome, "prefix_cache_off") == "skipped"
    assert "not_applicable" in warning_codes(outcome)


def test_prefix_cache_off_passes_and_fails_for_vllm(run: Run) -> None:
    as_vllm(run)
    assert result_of(evaluate(run), "prefix_cache_off") == "pass"

    def hit(lines: list[dict[str, Any]]) -> None:
        lines[2]["notes"] = ["prefix_cache_hit: the engine reports 31 cached prompt tokens"]

    run.requests(hit)
    outcome = evaluate(run)
    assert result_of(outcome, "prefix_cache_off") == "fail"
    assert outcome.checks["prefix_cache_off"]["value"] == [2]
    assert index_status(outcome) == ("invalid", "prefix_cache_off")


def test_prefix_cache_off_fails_when_the_engine_reports_it_enabled(run: Run) -> None:
    as_vllm(run)
    run.json("engine/driver.json", {"resolved": {"enable_prefix_caching": True}})
    assert result_of(evaluate(run), "prefix_cache_off") == "fail"


def test_prefix_cache_setting_not_recorded_is_passed_with_a_warning(run: Run) -> None:
    as_vllm(run)
    run.json("engine/driver.json", {"resolved": {}})
    outcome = evaluate(run)
    assert result_of(outcome, "prefix_cache_off") == "pass"
    assert "prefix_cache_setting_unverified" in warning_codes(outcome)


# --- cv -------------------------------------------------------------------------------------------


def test_cv_passes_warns_and_skips(run: Run) -> None:
    ok = evaluate(run, cv={"ttft_s": 0.01, "decode_tps": 0.02})
    assert result_of(ok, "cv") == "pass" and cv_flag(ok) is False
    high = evaluate(run, cv={"ttft_s": 0.01, "decode_tps": 0.2})  # threshold 0.05 from run.yaml
    assert result_of(high, "cv") == "warn" and cv_flag(high) is True
    assert high.checks["cv"]["value"] == {"ttft_s": 0.01, "decode_tps": 0.2}
    assert "cv_above_threshold" in warning_codes(high)
    assert high.status == "valid"  # warn never invalidates
    skipped = evaluate(run)
    assert result_of(skipped, "cv") == "skipped" and cv_flag(skipped) is None
    assert "metrics_not_computed" in warning_codes(skipped)


def test_cv_threshold_argument_overrides_run_yaml_and_none_values_are_handled(run: Run) -> None:
    assert (
        result_of(evaluate(run, cv={"ttft_s": 0.08, "decode_tps": None}, cv_threshold=0.1), "cv")
        == "pass"
    )
    one = evaluate(run, cv={"ttft_s": 0.08, "decode_tps": None})
    assert result_of(one, "cv") == "warn"
    assert "no value for decode_tps" in one.checks["cv"]["detail"]
    none = evaluate(run, cv={"ttft_s": None, "decode_tps": None})
    assert result_of(none, "cv") == "skipped"
    run.yaml(lambda d: d["protocol"].pop("cv_threshold"))
    unset = evaluate(run, cv={"ttft_s": 0.5, "decode_tps": 0.5})
    assert result_of(unset, "cv") == "skipped" and "cv_threshold_unset" in warning_codes(unset)


# --- size_budget ----------------------------------------------------------------------------------


def test_size_budget_warns_above_20_mb_and_never_fails(run: Run) -> None:
    assert checks.SIZE_BUDGET_BYTES == 20 * 1024 * 1024
    at = evaluate(run, size_bytes=checks.SIZE_BUDGET_BYTES)
    assert result_of(at, "size_budget") == "pass"
    over = evaluate(run, size_bytes=checks.SIZE_BUDGET_BYTES + 1)
    assert result_of(over, "size_budget") == "warn" and over.status == "valid"
    assert "size_budget" in warning_codes(over)
    measured = evaluate(run)
    assert 0 < measured.checks["size_budget"]["value"] < 100_000


# --- statuses -------------------------------------------------------------------------------------


def test_several_failures_give_one_reason_each_and_one_name_per_column(run: Run) -> None:
    def break_two(lines: list[dict[str, Any]]) -> None:
        lines[1]["prompt_tokens"] = 1
        lines[1]["manifest_sha256"] = "f" * 64

    run.requests(break_two)
    outcome = evaluate(run, driver_exit_code=1)
    names = [r["check"] for r in outcome.reasons]
    assert names == [n for n in CHECK_NAMES if result_of(outcome, n) == "fail"]
    assert {"driver_exit", "prompt_length", "manifest_hash", "trace_valid"} <= set(names)
    status, column = index_status(outcome)
    assert status == "invalid" and column == ";".join(names)
    assert all(r["message"] for r in outcome.reasons)


# --- first_divergence -----------------------------------------------------------------------------


def test_first_divergence() -> None:
    assert first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert first_divergence([1, 2, 3], [1, 9, 3]) == 1
    assert first_divergence([9, 2, 3], [1, 2, 3]) == 0
    assert first_divergence([1, 2, 3], [1, 2, 4]) == 2
    assert first_divergence([1, 2], [1, 2, 3]) == 2  # a prefix diverges where it ends
    assert first_divergence([], []) is None


# --- agreement ------------------------------------------------------------------------------------

SHAPE = "32x8"


def make_run(
    campaign: Path,
    name: str,
    engine: str,
    tokens: list[int],
    *,
    checkpoint: str = "fp32",
    shape: str = SHAPE,
    suite: str = "smoke",
    model: str = "llama-3.2-1b",
    status: str = "valid",
) -> Path:
    path = campaign / name
    Run(path)

    file = path / "run.yaml"
    data = yaml.safe_load(file.read_text())
    data["run_id"] = name
    data["cell"].update(
        engine=engine, checkpoint=checkpoint, shape_id=shape, suite=suite, model=model
    )
    file.write_text(yaml.safe_dump(data, sort_keys=False))
    requests = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    for request in requests:
        request["token_ids"] = list(tokens)
    (path / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in requests))
    summary = json.loads((path / "summary.json").read_text())
    summary["status"] = status
    (path / "summary.json").write_text(json.dumps(summary))
    return path


def rows_of(campaign: Path) -> list[dict[str, str]]:
    with open(campaign / "agreement.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


TOKENS = [11, 12, 13, 14, 15, 16, 17, 18]


def test_agreement_fp32_identical_is_agree(tmp_path: Path) -> None:
    make_run(tmp_path, "a1", "llamacpp", TOKENS)
    make_run(tmp_path, "b1", "tinyllama", TOKENS)
    report = write_agreement(tmp_path)
    (row,) = rows_of(tmp_path)
    assert row["status"] == "agree" and row["first_divergence"] == ""
    assert (row["engine_a"], row["engine_b"]) == ("llamacpp", "tinyllama")
    assert (row["run_id_a"], row["run_id_b"]) == ("a1", "b1")
    assert row["compared_tokens"] == "8" and row["schema_version"] == "1.0"
    assert (row["model"], row["checkpoint"], row["suite"], row["shape_id"]) == (
        "llama-3.2-1b",
        "fp32",
        "smoke",
        SHAPE,
    )
    assert len(report.appended) == 1


def test_agreement_fp32_divergence_is_a_short_agreement_warning(tmp_path: Path) -> None:
    make_run(tmp_path, "a1", "llamacpp", TOKENS)
    make_run(tmp_path, "b1", "tinyllama", [11, 12, 99, 14, 15, 16, 17, 18])
    write_agreement(tmp_path)
    (row,) = rows_of(tmp_path)
    assert row["status"] == "short_fp32_agreement" and row["first_divergence"] == "2"


def test_agreement_short_threshold_is_a_parameter(tmp_path: Path) -> None:
    make_run(tmp_path, "a1", "llamacpp", TOKENS)
    make_run(tmp_path, "b1", "tinyllama", [11, 12, 13, 14, 15, 16, 99, 18])
    write_agreement(tmp_path, short_fp32_before=4)  # diverges at 6, not before 4
    (row,) = rows_of(tmp_path)
    assert row["status"] == "diverged" and row["first_divergence"] == "6"


def test_agreement_q8_divergence_is_only_reported(tmp_path: Path) -> None:
    make_run(tmp_path, "a1", "llamacpp", TOKENS, checkpoint="q8")
    make_run(tmp_path, "b1", "vllm", [11, 99, 13, 14, 15, 16, 17, 18], checkpoint="q8")
    make_run(tmp_path, "c1", "tinyllama", TOKENS, checkpoint="q8")
    write_agreement(tmp_path)
    by_pair = {(r["run_id_a"], r["run_id_b"]): r for r in rows_of(tmp_path)}
    assert by_pair[("a1", "b1")]["status"] == "diverged"
    assert by_pair[("a1", "b1")]["first_divergence"] == "1"
    assert by_pair[("a1", "c1")]["status"] == "agree"
    assert by_pair[("c1", "b1")]["status"] == "diverged"  # ordered by engine key


def test_agreement_does_not_pair_mismatched_shapes_models_classes_or_suites(tmp_path: Path) -> None:
    make_run(tmp_path, "a", "llamacpp", TOKENS)
    make_run(tmp_path, "b-shape", "tinyllama", TOKENS, shape="64x8")
    make_run(tmp_path, "c-model", "tinyllama", TOKENS, model="llama-3.1-8b")
    make_run(tmp_path, "d-class", "tinyllama", TOKENS, checkpoint="q8")
    make_run(tmp_path, "e-suite", "tinyllama", TOKENS, suite="decode")
    report = write_agreement(tmp_path)
    assert report.appended == [] and not (tmp_path / "agreement.csv").exists()


def test_agreement_does_not_pair_runs_of_the_same_engine(tmp_path: Path) -> None:
    make_run(tmp_path, "a1", "llamacpp", TOKENS)
    make_run(tmp_path, "a2", "llamacpp", [1, 2, 3, 4, 5, 6, 7, 8])
    assert write_agreement(tmp_path).appended == []


def test_agreement_excludes_invalid_and_unreadable_runs(tmp_path: Path) -> None:
    make_run(tmp_path, "a1", "llamacpp", TOKENS)
    make_run(tmp_path, "b1", "tinyllama", TOKENS, status="invalid")
    nosummary = make_run(tmp_path, "c1", "vllm", TOKENS)
    (nosummary / "summary.json").unlink()
    report = write_agreement(tmp_path)
    assert report.appended == []
    assert [w["code"] for w in report.warnings] == ["agreement_run_skipped"]
    assert "c1" in report.warnings[0]["message"]


def test_agreement_uses_the_first_measured_request(tmp_path: Path) -> None:
    a = make_run(tmp_path, "a1", "llamacpp", TOKENS)
    make_run(tmp_path, "b1", "tinyllama", TOKENS)

    def other_warmup_and_later(lines: list[dict[str, Any]]) -> None:
        lines[0]["token_ids"] = [0] * 8  # the warm-up is ignored
        lines[3]["token_ids"] = [0] * 8  # so are later measured requests

    edit_requests(a, other_warmup_and_later)
    write_agreement(tmp_path)
    assert rows_of(tmp_path)[0]["status"] == "agree"


def test_agreement_rerun_is_idempotent_and_appends_only_new_pairs(tmp_path: Path) -> None:
    make_run(tmp_path, "a1", "llamacpp", TOKENS)
    make_run(tmp_path, "b1", "tinyllama", TOKENS)
    write_agreement(tmp_path)
    before = (tmp_path / "agreement.csv").read_bytes()
    again = write_agreement(tmp_path)
    assert again.appended == [] and again.existing == 1
    assert (tmp_path / "agreement.csv").read_bytes() == before

    make_run(tmp_path, "c1", "vllm", TOKENS)
    third = write_agreement(tmp_path)
    after = (tmp_path / "agreement.csv").read_bytes()
    assert after.startswith(before)  # append-only: the old bytes are untouched
    assert sorted((r["run_id_a"], r["run_id_b"]) for r in third.appended) == [
        ("a1", "c1"),
        ("b1", "c1"),
    ]
    assert after.decode().count("schema_version,model") == 1  # one header
    assert len(rows_of(tmp_path)) == 3


def test_agreement_known_pair_in_the_other_order_is_not_duplicated(tmp_path: Path) -> None:
    make_run(tmp_path, "a1", "llamacpp", TOKENS)
    make_run(tmp_path, "b1", "tinyllama", TOKENS)
    (tmp_path / "agreement.csv").write_text(
        ",".join(AGREEMENT_COLUMNS)
        + "\n1.0,llama-3.2-1b,fp32,smoke,32x8,b1,a1,tinyllama,llamacpp,8,,agree\n"
    )
    assert write_agreement(tmp_path).appended == []
    assert len(rows_of(tmp_path)) == 1


def test_agreement_refuses_a_file_with_another_header(tmp_path: Path) -> None:
    make_run(tmp_path, "a1", "llamacpp", TOKENS)
    make_run(tmp_path, "b1", "tinyllama", TOKENS)
    (tmp_path / "agreement.csv").write_text("something,else\n1,2\n")
    with pytest.raises(ChecksError, match="header"):
        write_agreement(tmp_path)
    assert (tmp_path / "agreement.csv").read_text() == "something,else\n1,2\n"


def test_agreement_on_an_empty_or_missing_campaign(tmp_path: Path) -> None:
    assert write_agreement(tmp_path).appended == []
    assert write_agreement(tmp_path / "missing").appended == []


def test_agreement_ignores_the_idle_directory_and_files(tmp_path: Path) -> None:
    (tmp_path / "idle").mkdir()
    (tmp_path / "idle" / "idle.yaml").write_text("schema_version: '1.0'\n")
    (tmp_path / "index.csv").write_text("schema_version\n")
    assert write_agreement(tmp_path).appended == []


# --- a real run directory written by the store ---------------------------------------------------


def test_evaluate_run_on_a_real_fake_engine_run_agrees_with_the_store(tmp_path: Path) -> None:
    from helpers import read_summary, run_fake

    result = run_fake(tmp_path, campaign="c", measured=2)
    summary = read_summary(result)
    outcome = evaluate_run(result.run_dir, driver_exit_code=0)
    assert outcome.status == summary["status"] == "valid"
    for name in (
        "driver_exit",
        "trace_valid",
        "output_length",
        "merged_stream_items",
        "prompt_length",
        "manifest_hash",
        "request_count",
    ):
        assert outcome.checks[name]["result"] == summary["checks"][name]["result"] == "pass", name
    assert outcome.checks["placement_match"]["result"] == "skipped"
    assert outcome.checks["amx_prefill"]["result"] == "pass"  # fp32: nothing required
    assert write_agreement(tmp_path / "c").appended == []  # one run: nothing to pair


# --- R-2: placement_threshold from run.yaml (F2) and the prewarm check (F5) -----------------------


def test_placement_threshold_is_read_from_the_run_yaml_protocol(run: Run) -> None:
    run.placement("placement_low.json")
    run.yaml(lambda d: d["protocol"].update(placement_threshold=0.9))
    outcome = evaluate(run)
    assert result_of(outcome, "placement_match") == "fail"
    run.yaml(lambda d: d["protocol"].update(placement_threshold=None))
    outcome = evaluate(run)
    assert result_of(outcome, "placement_match") == "skipped"
    assert "placement_threshold_unset" in warning_codes(outcome)


def _as_real_engine(run: Run, prewarm_seconds: Any = 30) -> None:
    def mutate(data: dict[str, Any]) -> None:
        data["engine"]["family"] = "llamacpp"
        data["protocol"]["prewarm_seconds"] = prewarm_seconds

    run.yaml(mutate)


def _set_prewarm_markers(run: Run, seconds: float | None) -> None:
    file = run.path / "markers.jsonl"
    markers = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
    start = next(m for m in markers if m["name"] == "prewarm_start")
    end = next(m for m in markers if m["name"] == "prewarm_end")
    if seconds is None:
        markers = [m for m in markers if m["name"] != "prewarm_end"]
    else:
        start["t_ns"] = end["t_ns"] - int(seconds * 1e9)
    file.write_text("".join(json.dumps(m) + "\n" for m in markers))


def test_prewarm_is_not_applicable_to_the_fake_engine(run: Run) -> None:
    outcome = evaluate(run)
    assert result_of(outcome, "prewarm") == "skipped"
    assert "not_applicable" in warning_codes(outcome)


def test_prewarm_fails_when_the_measured_prewarm_is_below_the_protocol(run: Run) -> None:
    _as_real_engine(run, 30)
    _set_prewarm_markers(run, 12.5)
    outcome = evaluate(run)
    check = outcome.checks["prewarm"]
    assert check["result"] == "fail" and check["value"] == pytest.approx(12.5)
    assert "prewarm" in [r["check"] for r in outcome.reasons]


def test_prewarm_passes_when_the_measured_prewarm_reaches_the_protocol(run: Run) -> None:
    _as_real_engine(run, 30)
    _set_prewarm_markers(run, 30.2)
    assert result_of(evaluate(run), "prewarm") == "pass"


def test_prewarm_without_both_markers_is_skipped_with_a_warning(run: Run) -> None:
    _as_real_engine(run, 30)
    _set_prewarm_markers(run, None)
    outcome = evaluate(run)
    assert result_of(outcome, "prewarm") == "skipped"
    assert "trace_unavailable" in warning_codes(outcome)
