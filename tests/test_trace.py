"""Trace schema 1.0 (bench.trace).

Fixtures in tests/fixtures/trace: `valid/` is one complete smoke-shaped trace (W = 1, R = 6, 8
tokens per request). Each file under `invalid/<part>/` breaks exactly one rule; its file name is the
problem code it must produce.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from bench import trace as t

FIXTURES = Path(__file__).parent / "fixtures" / "trace"
VALID = FIXTURES / "valid"


@pytest.fixture()
def valid() -> t.RawTrace:
    return t.read_trace(VALID)


def _codes(problems: list[t.Problem]) -> set[str]:
    return {problem.code for problem in problems}


def test_valid_trace_has_no_problems(valid: t.RawTrace) -> None:
    assert len(valid.requests) == 7
    problems = t.validate_trace(
        valid.requests,
        valid.markers,
        valid.clock,
        warmup_requests=1,
        measured_requests=6,
        run_id="llamacpp_llama-3.2-1b_fp32_ddr-1s_smoke-32x8_20261130T120000Z",
        manifest_sha256=valid.requests[0]["manifest_sha256"],
    )
    assert problems == []
    for line in valid.requests:
        trace = t.RequestTrace.from_dict(line)
        assert trace.to_dict() == line
    assert [r["perf_group"] for r in valid.requests] == [
        None,
        "mem",
        "compute",
        "none",
        "mem",
        "compute",
        "none",
    ]


@pytest.mark.parametrize(
    "path", sorted((FIXTURES / "invalid" / "requests").glob("*.json")), ids=lambda p: p.stem
)
def test_each_invalid_request_fails_with_its_named_reason(path: Path) -> None:
    problems = t.validate_request(t.read_json(path))
    assert _codes(problems) == {path.stem}, [str(p) for p in problems]
    assert all(problem.request_index == 2 for problem in problems)
    with pytest.raises(t.TraceError):
        t.RequestTrace.from_dict(t.read_json(path))


@pytest.mark.parametrize(
    "path", sorted((FIXTURES / "invalid" / "markers").glob("*.jsonl")), ids=lambda p: p.stem
)
def test_each_invalid_marker_file_fails_with_its_named_reason(
    valid: t.RawTrace, path: Path
) -> None:
    problems = t.validate_markers(t.read_jsonl(path), valid.requests)
    assert _codes(problems) == {path.stem}, [str(p) for p in problems]


@pytest.mark.parametrize(
    "path", sorted((FIXTURES / "invalid" / "clock").glob("*.json")), ids=lambda p: p.stem
)
def test_each_invalid_clock_fails_with_its_named_reason(path: Path) -> None:
    assert _codes(t.validate_clock(t.read_json(path))) == {path.stem}


def test_every_request_rule_has_a_fixture() -> None:
    names = {path.stem for path in (FIXTURES / "invalid" / "requests").glob("*.json")}
    assert {
        "token_count",
        "merged_stream_items",
        "first_token_mismatch",
        "done_mismatch",
        "submit_after_first_token",
        "non_monotonic",
        "clock",
        "perf_group_mismatch",
    } <= names


def test_cross_file_rules(valid: t.RawTrace) -> None:
    requests = copy.deepcopy(valid.requests)
    requests[1], requests[2] = requests[2], requests[1]
    assert "request_order" in _codes(t.validate_trace(requests, valid.markers, valid.clock))

    assert "request_count" in _codes(
        t.validate_trace(
            valid.requests, valid.markers, valid.clock, warmup_requests=1, measured_requests=5
        )
    )
    assert "run_id_mismatch" in _codes(
        t.validate_trace(valid.requests, valid.markers, valid.clock, run_id="other")
    )
    assert "manifest_mismatch" in _codes(
        t.validate_trace(valid.requests, valid.markers, valid.clock, manifest_sha256="0" * 64)
    )
    clock = copy.deepcopy(valid.clock)
    clock["end"]["monotonic_ns"] = valid.requests[-1]["t_done_ns"] - 1
    assert "clock_range" in _codes(t.validate_trace(valid.requests, valid.markers, clock))

    warm_last = copy.deepcopy(valid.requests)
    warm_last[0]["kind"], warm_last[0]["perf_group"] = "measured", "mem"
    warm_last[6]["kind"], warm_last[6]["perf_group"] = "warmup", None
    assert "request_kinds" in _codes(t.validate_trace(warm_last, valid.markers, valid.clock))


def test_engine_timestamps_are_secondary_and_labelled(valid: t.RawTrace) -> None:
    line = copy.deepcopy(valid.requests[1])
    line["engine_timestamps"] = {
        "clock": "vllm-engine-core-monotonic",
        "first_token_ns": 1,
        "last_token_ns": None,
    }
    assert t.validate_request(line) == []
    line["engine_timestamps"] = {"first_token_ns": 1.5}
    assert _codes(t.validate_request(line)) == {"bad_type"}


def test_clock_record_maps_monotonic_to_realtime(valid: t.RawTrace) -> None:
    record = t.ClockRecord.from_dict(valid.clock)
    start = record.start
    assert record.to_realtime_ns(start.monotonic_ns + 1_000) == start.realtime_ns + 1_000
    assert record.drift_ns == 12_345
    assert record.to_dict() == valid.clock
    running = dict(valid.clock, end=None)
    assert t.ClockRecord.from_dict(running).drift_ns is None
    assert "bad_type" in _codes(t.validate_clock(running))


def test_jsonl_round_trip(tmp_path: Path, valid: t.RawTrace) -> None:
    path = tmp_path / "requests.jsonl"
    t.write_jsonl(path, [t.RequestTrace.from_dict(line) for line in valid.requests[:2]])
    t.append_jsonl(path, valid.requests[2])
    t.append_jsonl(path, t.Marker("load_start", 5))
    records = t.read_jsonl(path)
    assert records[:3] == valid.requests[:3]
    assert records[3] == {"name": "load_start", "t_ns": 5, "request_index": None}
    path.write_text('{"a": 1}\n\n{broken\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":3: invalid JSON"):
        t.read_jsonl(path)


def test_non_object_inputs_do_not_raise() -> None:
    assert _codes(t.validate_request([1, 2])) == {"not_an_object"}
    assert _codes(t.validate_markers([1])) == {"not_an_object", "marker_missing"}
    assert _codes(t.validate_clock(None)) == {"not_an_object"}


def test_results_format_documents_every_file_and_trace_field() -> None:
    doc = (Path(__file__).parents[1] / "docs" / "results-format.md").read_text(encoding="utf-8")
    for name in (
        "campaign.yaml",
        "index.csv",
        "idle/",
        "run.yaml",
        "requests.jsonl",
        "markers.jsonl",
        "clock.json",
        "summary.json",
        "perf/<group>.csv.gz",
        "power.csv.gz",
        "placement.json",
        "engine/",
    ):
        assert f"`{name}`" in doc, name
    for name in t.REQUEST_FIELDS + t.OPTIONAL_REQUEST_FIELDS + t.MARKER_NAMES:
        assert f"`{name}`" in doc, name
