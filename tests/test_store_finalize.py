"""Finalizing a run (manager item I-3): metrics (WP-5.1) and validity checks (WP-5.2) in the store.

Every test runs the real fake driver through `execute_cell`; only the stage under test is replaced
where a failure has to be injected. Nothing here measures performance (brief §12 rule 2).
"""

from __future__ import annotations

import csv
import dataclasses
import json
import logging
import os
import socket
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from helpers import STARTED, read_summary, run_fake

from bench import config as c
from bench import store
from bench.checks import CHECK_NAMES, AgreementReport
from bench.engines.base import CellPlan
from bench.engines.fake import FakeEngine, synthetic_ids
from bench.metrics import MetricsResult, compute_summary_metrics, inputs_from_run_yaml
from bench.monitor import MonitorContext, MonitorResult
from bench.placement import resolve
from bench.store import ManifestInfo, RunResult, execute_cell, prompt_sha256, reserve_run
from bench.topology import virtual

MEDIANS = ("ttft_s", "prefill_tps", "decode_tps", "tpot_s", "e2e_s")


def run(
    results: Path,
    *,
    engine_key: str = "fake",
    campaign: str | None = None,
    options: Mapping[str, str] | None = None,
    cv_threshold: float = 0.05,
    shape_id: str = "32x8",
    checkpoint: str = "fp32",
    measured: int = 6,
    started: datetime | None = STARTED,
    monitors: Any = (),
) -> RunResult:
    """`helpers.run_fake` with an engine key and a `cv_threshold` of choice: the fake engine
    under another key stands in for a second engine (agreement pairs need different keys)."""
    engine_config = dataclasses.replace(c.load_engine("fake"), key=engine_key)
    model = c.load_model("llama-3.2-1b")
    suite = c.load_workload("smoke")
    shape = suite.shape(shape_id)
    placement_config = c.load_placement("ddr-1s")
    topology = virtual(1, 4)
    placement = resolve("ddr", 1, 0, topology=topology, ranks="single")
    cell = c.Cell(
        engine=engine_key,
        model=model.key,
        checkpoint=checkpoint,
        placement=placement_config.key,
        suite=suite.key,
        shape_id=shape.id,
        input_tokens=shape.input_tokens,
        output_tokens=shape.output_tokens,
    )
    ids = synthetic_ids(model.fact("vocab"), shape.input_tokens)
    manifest = ManifestInfo(None, None, prompt_sha256(ids), synthetic=True)
    reservation = reserve_run(results / (campaign or "adhoc"), cell, started)
    plan = CellPlan(
        cell=cell,
        run_id=reservation.run_id,
        engine=engine_config,
        model=model,
        shape=shape,
        protocol=c.Protocol(
            warmup_requests=1,
            measured_requests=measured,
            prewarm_seconds=0,
            perf_cycle=("none",),
            cv_threshold=cv_threshold,
        ),
        manifest_sha256=manifest.prompt_sha256,
    )
    return execute_cell(
        plan,
        FakeEngine(engine_config, options=options or {}),
        placement_config=placement_config,
        placement=placement,
        topology=topology,
        suite=suite,
        manifest=manifest,
        reservation=reservation,
        campaign=campaign,
        monitors=monitors,
    )


def index_rows(directory: Path) -> list[dict[str, str]]:
    with open(directory / "index.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def request_lines(result: RunResult) -> list[dict[str, Any]]:
    text = (result.run_dir / "requests.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def codes(warnings: list[dict[str, Any]]) -> set[str]:
    return {w["code"] for w in warnings}


class CopyRequests:
    """A monitor whose `stop()` (after the driver exited, before finalize) keeps a copy of the
    driver's `requests.jsonl` bytes, to compare with the finalized file."""

    name = "copy-requests"

    def __init__(self) -> None:
        self.run_dir: Path | None = None
        self.driver_bytes: bytes | None = None

    def start(self, ctx: MonitorContext) -> None:
        self.run_dir = ctx.run_dir

    def on_process(self, pid: int) -> None:
        del pid

    def on_ready(self, request_index: int, group: str | None) -> None:
        del request_index, group

    def stop(self) -> MonitorResult:
        assert self.run_dir is not None
        self.driver_bytes = (self.run_dir / "requests.jsonl").read_bytes()
        return MonitorResult(self.name)


# --- requests.jsonl -------------------------------------------------------------------------------


def test_each_request_line_gets_its_metrics_once_and_keeps_the_driver_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replaced: list[str] = []
    real_replace = os.replace

    def spy(source: Any, target: Any) -> None:
        replaced.append(Path(target).name)
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", spy)
    copier = CopyRequests()
    result = run(tmp_path, monitors=[copier])
    assert result.status == "valid"
    assert replaced.count("requests.jsonl") == 1  # written once, at finalize
    assert not (result.run_dir / "requests.jsonl.tmp").exists()

    final = (result.run_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    assert copier.driver_bytes is not None
    driver = copier.driver_bytes.decode("utf-8").splitlines()
    assert len(final) == len(driver) == 7
    originals = [json.loads(line) for line in driver]
    expected = compute_summary_metrics(
        result.run_dir,
        **{
            k: v
            for k, v in inputs_from_run_yaml(
                yaml.safe_load((result.run_dir / "run.yaml").read_text(encoding="utf-8"))
            ).items()
        },
        perf={"available": False},
        records=originals,
    ).requests_metrics
    for before, after, original in zip(driver, final, originals, strict=True):
        assert after.startswith(before[:-1] + ',"metrics":')  # every driver byte is kept
        parsed = json.loads(after)
        assert {k: v for k, v in parsed.items() if k != "metrics"} == original
        assert parsed["metrics"] == expected[original["request_index"]]
    measured = [json.loads(line) for line in final if '"kind":"measured"' in line]
    assert all(r["metrics"]["ttft_s"] > 0 for r in measured)


def test_a_line_that_cannot_take_metrics_is_kept_and_warned(tmp_path: Path) -> None:
    path = tmp_path / "requests.jsonl"
    lines = [
        '{"request_index":0,"kind":"warmup"}\n',
        '{"request_index":1,"kind":"measured","metrics":{"x":1}}\n',
        "[1, 2]\n",
        "\n",
        '{"request_index":3}\n',
        '{"request_index":3}\n',
        '{"request_index":4}',
    ]
    path.write_text("".join(lines), encoding="utf-8")
    per_request = {0: {"ttft_s": 0.5}, 1: {"ttft_s": 0.25}, 3: {"ttft_s": 1.0}}
    warnings = store._attach_request_metrics(tmp_path, per_request)
    out = path.read_text(encoding="utf-8").splitlines(keepends=True)
    assert out[0] == '{"request_index":0,"kind":"warmup","metrics":{"ttft_s":0.5}}\n'
    assert out[1:] == lines[1:]  # unchanged: own metrics, not an object, blank, duplicate, no value
    fields = {w["message"]: w["fields"] for w in warnings}
    assert codes(warnings) == {"request_metrics_not_attached"}
    assert fields["requests.jsonl: no metrics added to a line that is not a JSON object"] == [
        "requests.line3"
    ]
    assert sorted(f for w in warnings for f in w["fields"]) == sorted(
        [
            "requests.1.metrics",
            "requests.line3",
            "requests.3.metrics",
            "requests.3.metrics",
            "requests.4.metrics",
        ]
    )


def test_nothing_is_written_when_no_line_gets_metrics(tmp_path: Path) -> None:
    path = tmp_path / "requests.jsonl"
    path.write_text('{"request_index":0}\n', encoding="utf-8")
    before = path.stat().st_ino, path.stat().st_mtime_ns
    assert store._attach_request_metrics(tmp_path, {})[0]["fields"] == ["requests.0.metrics"]
    assert (path.stat().st_ino, path.stat().st_mtime_ns) == before
    assert store._attach_request_metrics(tmp_path / "missing", {0: {}}) == []


# --- summary.json ---------------------------------------------------------------------------------


def test_summary_has_metrics_phases_parameters_checks_and_variant(tmp_path: Path) -> None:
    result = run(tmp_path)
    summary = read_summary(result)
    assert summary["status"] == "valid" and summary["reasons"] == []
    assert summary["parameters"] == {"itl_first_k": 8, "depth_bucket_tokens": 256}
    assert summary["load_s"] is not None and summary["load_s"] > 0
    assert summary["metrics"]["ttft_s"]["n"] == 6
    assert set(summary["metrics_by_perf_group"]) == {"none"}
    assert set(summary["phases"]) == {"load", "prefill", "decode"}
    assert summary["phases"]["decode"]["total"]["duration_s"]["n"] == 6
    assert list(summary["checks"]) == ["harness", *CHECK_NAMES]
    assert summary["checks"]["harness"]["result"] == "pass"
    assert summary["checks"]["cv"]["value"] == {
        "ttft_s": summary["metrics"]["ttft_s"]["cv"],
        "decode_tps": summary["metrics"]["decode_tps"]["cv"],
    }
    assert summary["checks"]["size_budget"]["value"] == summary["size_bytes"]
    assert summary["size_bytes"] < sum(
        p.stat().st_size for p in result.run_dir.rglob("*") if p.is_file()
    )  # measured before summary.json was written
    assert "variant_detected" in summary and summary["variant_detected"] is None
    assert "variant_check" in summary
    assert "threads" in summary  # None for the fake engine, the thread facts for TinyLlama.c
    # the placeholders of the stub checks and of the metrics are gone
    assert "metrics_not_computed" not in codes(summary["warnings"])
    assert not any("WP-5" in (c["detail"] or "") for c in summary["checks"].values())
    # placement.json stays as written (the fallback here): variant fields are not added to it
    placement = json.loads((result.run_dir / "placement.json").read_text(encoding="utf-8"))
    assert placement["variant_detected"] is None and "variant_check" not in placement


def test_store_inputs_reach_metrics_and_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def metrics_spy(*args: Any, **kwargs: Any) -> MetricsResult:
        seen["metrics"] = (args, kwargs)
        return compute_summary_metrics(*args, **kwargs)

    real_evaluate = store.evaluate_run

    def checks_spy(*args: Any, **kwargs: Any) -> Any:
        seen["checks"] = (args, kwargs)
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(store, "compute_summary_metrics", metrics_spy)
    monkeypatch.setattr(store, "evaluate_run", checks_spy)
    campaign = tmp_path / "camp"
    (campaign / "idle").mkdir(parents=True)
    (campaign / "idle" / "summary.json").write_text('{"schema_version": "1.0"}', encoding="utf-8")
    (campaign / "idle" / "idle.yaml").write_text(
        yaml.safe_dump({"node": socket.gethostname()}), encoding="utf-8"
    )
    result = run(tmp_path, campaign="camp")
    summary = read_summary(result)
    args, kwargs = seen["metrics"]
    assert args[0] == result.run_dir
    assert args[1]["cv_threshold"] == 0.05 and args[3]["ddr_cas_bytes"]["value"] == 64
    assert kwargs["idle_dir"] == campaign / "idle"
    assert kwargs["sockets"] == [0] and kwargs["kv_dtype"] == "f32"
    assert kwargs["perf"] == summary["perf"]
    assert [r["request_index"] for r in kwargs["records"]] == list(range(7))
    _, kw = seen["checks"]
    assert (kw["driver_exit_code"], kw["driver_signal"]) == (0, None)
    assert kw["amx_busy_cycles"] == {"prefill": None, "decode": None}  # perf not measured
    assert kw["cv"] == {k: summary["metrics"][k]["cv"] for k in ("ttft_s", "decode_tps")}
    assert kw["size_bytes"] == summary["size_bytes"]
    assert kw["placement_threshold"] is None and kw["cv_threshold"] is None

    seen.clear()
    run(tmp_path)  # ad-hoc: no campaign idle baseline
    assert seen["metrics"][1]["idle_dir"] is None


def test_amx_busy_cycles_are_the_exact_phase_sums() -> None:
    big = 2**60 + 1  # mean x n would round here
    result = MetricsResult(
        requests_metrics={},
        metrics={},
        metrics_by_perf_group={},
        phases={},
        parameters={},
        load_s=None,
        cv={},
        warnings=[],
        amx_busy_cycles={"prefill": 3 * big, "decode": None},
    )
    assert store._amx_busy_cycles(result) == {"prefill": 3 * big, "decode": None}
    assert isinstance(store._amx_busy_cycles(result)["prefill"], int)
    assert store._amx_busy_cycles(None) is None


# --- failing checks -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "failed"),
    [
        ("token_count", {"driver_exit", "trace_valid", "output_length"}),
        ("merged_item", {"trace_valid", "merged_stream_items"}),
        ("non_monotonic", {"trace_valid"}),
    ],
)
def test_a_failing_check_makes_the_run_invalid_in_summary_and_index(
    tmp_path: Path, mode: str, failed: set[str]
) -> None:
    result = run(tmp_path, options={"BENCH_FAKE_FAIL": mode, "BENCH_FAKE_FAIL_REQUEST": "3"})
    summary = read_summary(result)
    assert result.status == summary["status"] == "invalid"
    names = [r["check"] for r in summary["reasons"]]
    assert set(names) == failed
    assert {n for n, c in summary["checks"].items() if c["result"] == "fail"} == failed
    assert summary["checks"]["harness"]["result"] == "pass"
    (row,) = index_rows(tmp_path / "adhoc")
    assert row["status"] == "invalid" and row["reasons"] == ";".join(names)
    assert summary["metrics"] is not None  # an invalid run keeps its metrics


def test_merged_stream_items_nulls_the_gap_metrics_with_a_warning(tmp_path: Path) -> None:
    result = run(
        tmp_path, options={"BENCH_FAKE_FAIL": "merged_item", "BENCH_FAKE_FAIL_REQUEST": "3"}
    )
    line = next(r for r in request_lines(result) if r["request_index"] == 3)
    assert line["metrics"]["itl_p50_s"] is None and line["metrics"]["ttft_s"] is not None
    named = {
        f
        for w in read_summary(result)["warnings"]
        if w["code"] == "merged_stream_items"
        for f in w["fields"]
    }
    assert "requests.3.metrics.itl_p50_s" in named


# --- index.csv ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("threshold", "flag"), [(1e-12, "true"), (1e6, "false")])
def test_index_has_medians_cvs_load_and_cv_flag(
    tmp_path: Path, threshold: float, flag: str
) -> None:
    result = run(tmp_path, cv_threshold=threshold)
    summary = read_summary(result)
    (row,) = index_rows(tmp_path / "adhoc")
    for name in MEDIANS:
        assert row[f"{name}_median"] == str(summary["metrics"][name]["median"]), name
    assert row["ttft_s_cv"] == str(summary["metrics"]["ttft_s"]["cv"])
    assert row["decode_tps_cv"] == str(summary["metrics"]["decode_tps"]["cv"])
    assert row["load_s"] == str(summary["load_s"])
    assert row["cv_flag"] == flag
    assert summary["checks"]["cv"]["result"] == ("warn" if flag == "true" else "pass")
    assert ("cv_above_threshold" in codes(summary["warnings"])) is (flag == "true")
    assert row["status"] == "valid"  # cv never fails a run
    assert int(row["warnings_count"]) == len(summary["warnings"])


def test_a_single_measured_request_has_no_cv_and_an_empty_cv_flag(tmp_path: Path) -> None:
    result = run(tmp_path, measured=1)
    summary = read_summary(result)
    (row,) = index_rows(tmp_path / "adhoc")
    assert summary["checks"]["cv"]["result"] == "skipped"
    assert row["cv_flag"] == "" and row["ttft_s_cv"] == ""
    assert row["ttft_s_median"] == str(summary["metrics"]["ttft_s"]["median"])


# --- a stage that raises never loses the run ------------------------------------------------------


def _boom(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("stage exploded")


@pytest.mark.parametrize(
    ("target", "stage"),
    [
        ("compute_summary_metrics", "metrics"),
        ("_attach_request_metrics", "requests.jsonl metrics"),
        ("evaluate_run", "checks"),
    ],
)
def test_a_raising_stage_is_a_harness_failure_and_everything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str, stage: str
) -> None:
    monkeypatch.setattr(store, target, _boom)
    result = run(tmp_path)
    summary = read_summary(result)
    assert result.status == summary["status"] == "invalid"
    assert [r["check"] for r in summary["reasons"]] == ["harness"]
    message = f"the {stage} stage raised RuntimeError: stage exploded"
    assert summary["checks"]["harness"] == {"result": "fail", "detail": message, "value": None}
    (note,) = [w for w in summary["warnings"] if w["code"] == "finalize_error"]
    assert note["message"] == message and note["fields"]
    (row,) = index_rows(tmp_path / "adhoc")
    assert row["status"] == "invalid" and row["reasons"] == "harness"
    assert (result.run_dir / "run.yaml").exists() and (result.run_dir / "placement.json").exists()
    lines = request_lines(result)
    assert len(lines) == 7
    if stage == "metrics":
        assert all(summary[k] is None for k in ("metrics", "phases", "parameters", "load_s"))
        assert all("metrics" not in line for line in lines)
        assert "requests.0.metrics" in note["fields"] and "metrics" in note["fields"]
        assert summary["checks"]["cv"]["result"] == "skipped"  # no CV without metrics
        assert row["ttft_s_median"] == "" and row["cv_flag"] == ""
    if stage == "requests.jsonl metrics":
        assert summary["metrics"]["ttft_s"]["n"] == 6
        assert all("metrics" not in line for line in lines)
    if stage == "checks":
        assert list(summary["checks"]) == ["harness", *CHECK_NAMES]
        assert {c["result"] for n, c in summary["checks"].items() if n != "harness"} == {"skipped"}
        assert "checks.cv" in note["fields"] and row["cv_flag"] == ""
        assert all("metrics" in line for line in lines)


def test_a_harness_error_and_a_failing_stage_share_the_harness_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store, "compute_summary_metrics", _boom)
    result = run(tmp_path, options={"BENCH_FAKE_LOAD_MS": "abc"})  # the driver refuses its argv
    summary = read_summary(result)
    reasons = {r["check"]: r["message"] for r in summary["reasons"]}
    assert "metrics stage raised RuntimeError" in reasons["harness"]
    assert "driver_exit" in reasons


# --- agreement.csv --------------------------------------------------------------------------------


def _agreement(directory: Path) -> list[dict[str, str]]:
    with open(directory / "agreement.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_two_valid_runs_of_different_engines_get_one_agreement_row(tmp_path: Path) -> None:
    first = run(tmp_path, campaign="camp", engine_key="fake")
    assert not (tmp_path / "camp" / "agreement.csv").exists()  # no pair yet
    run(tmp_path, campaign="camp", engine_key="fake", started=STARTED)  # same engine: no pair
    assert not (tmp_path / "camp" / "agreement.csv").exists()
    second = run(tmp_path, campaign="camp", engine_key="fake-b")
    rows = _agreement(tmp_path / "camp")
    assert len(rows) == 2  # fake-b pairs with each of the two fake runs
    row = next(r for r in rows if first.run_id in (r["run_id_a"], r["run_id_b"]))
    assert {row["run_id_a"], row["run_id_b"]} == {first.run_id, second.run_id}
    assert {row["engine_a"], row["engine_b"]} == {"fake", "fake-b"}
    assert (
        row["status"] == "agree" and row["first_divergence"] == "" and row["compared_tokens"] == "8"
    )
    # an invalid run adds nothing and leaves the file as it was
    before = (tmp_path / "camp" / "agreement.csv").read_bytes()
    run(tmp_path, campaign="camp", engine_key="fake-c", options={"BENCH_FAKE_FAIL": "token_count"})
    assert (tmp_path / "camp" / "agreement.csv").read_bytes() == before
    # the run's own summary says nothing about agreement
    assert not any("agreement" in w["code"] for w in read_summary(second)["warnings"])


def test_ad_hoc_runs_never_write_agreement(tmp_path: Path) -> None:
    run(tmp_path, engine_key="fake")
    run(tmp_path, engine_key="fake-b")
    assert not (tmp_path / "adhoc" / "agreement.csv").exists()


def test_short_fp32_agreement_is_logged_and_a_failure_does_not_touch_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    row = {
        "run_id_a": "a",
        "run_id_b": "b",
        "engine_a": "fake",
        "engine_b": "fake-b",
        "first_divergence": 2,
        "status": "short_fp32_agreement",
    }
    calls: list[Path] = []

    def stub(campaign_dir: Path) -> AgreementReport:
        calls.append(Path(campaign_dir))
        return AgreementReport(appended=[row])

    monkeypatch.setattr(store, "write_agreement", stub)
    with caplog.at_level(logging.INFO, logger="bench.store"):
        result = run(tmp_path, campaign="camp")
    assert calls == [tmp_path / "camp"]
    (logged,) = [r for r in caplog.records if r.getMessage().startswith("agreement:")]
    assert logged.levelno == logging.WARNING and "first divergence 2" in logged.getMessage()
    assert not any("agreement" in w["code"] for w in read_summary(result)["warnings"])

    monkeypatch.setattr(store, "write_agreement", _boom)
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="bench.store"):
        result = run(tmp_path, campaign="camp")
    assert result.status == "valid" and read_summary(result)["status"] == "valid"
    assert any("could not update agreement.csv" in r.getMessage() for r in caplog.records)


# --- every null is named --------------------------------------------------------------------------


def null_paths(summary: Mapping[str, Any], lines: list[dict[str, Any]]) -> set[str]:
    """Dotted paths of every null (Stat with n = 0, or a single null) in summary.json `metrics`,
    `metrics_by_perf_group`, `phases` and the `metrics` of each `requests.jsonl` line (the same
    walk as tests/test_metrics.py `null_paths`, on the written files)."""
    out: set[str] = set()
    for name, value in summary["metrics"].items():
        if value["n"] == 0:
            out.add(f"metrics.{name}")
    for group, block in summary["metrics_by_perf_group"].items():
        out |= {f"metrics_by_perf_group.{group}.{k}" for k, v in block.items() if v["n"] == 0}
    for line in lines:
        index = line["request_index"]
        out |= {f"requests.{index}.metrics.{k}" for k, v in line["metrics"].items() if v is None}
    for phase, block in summary["phases"].items():
        if block is None:
            out.add(f"phases.{phase}")
            continue
        scopes = [(f"per_socket.{e['socket']}", e) for e in block["per_socket"]]
        for where, values in [*scopes, ("total", block["total"])]:
            for name, value in values.items():
                empty = value["n"] == 0 if isinstance(value, dict) else value is None
                if name != "socket" and empty:
                    out.add(f"phases.{phase}.{where}.{name}")
    if summary["load_s"] is None:
        out.add("load_s")
    return out


@pytest.mark.parametrize("monitors", [(), None], ids=["no-monitors", "default-monitors"])
def test_every_null_in_metrics_and_phases_is_named_by_a_warning(
    tmp_path: Path, monitors: Any
) -> None:
    result = run(tmp_path, monitors=monitors)
    summary = read_summary(result)
    explained = {f for w in summary["warnings"] for f in w["fields"]}

    def covered(path: str) -> bool:
        parts = path.split(".")
        return any(".".join(parts[:i]) in explained for i in range(1, len(parts) + 1))

    nulls = null_paths(summary, request_lines(result))
    assert nulls  # this machine has no perf and no RAPL: there are nulls to explain
    assert sorted(p for p in nulls if not covered(p)) == []
    for name, check in summary["checks"].items():  # a skipped check is named as well
        if check["result"] == "skipped":
            assert f"checks.{name}" in explained, name


def test_adapter_collect_problems_still_invalidate_the_run(tmp_path: Path) -> None:
    """A problem only the adapter finds (here a stand-in for vLLM `kv_dtype_mismatch`) fails
    `trace_valid`; I-3 must not drop the `Engine.collect` findings."""
    from bench.engines.base import CollectedTrace
    from bench.engines.fake import FakeEngine
    from bench.trace import Problem

    class FindsAProblem(FakeEngine):
        def collect(self, paths, cell=None) -> CollectedTrace:  # type: ignore[override]
            found = super().collect(paths, cell=cell)
            found.problems.append(Problem("kv_dtype_mismatch", "resolved bf16, cell asks f32"))
            return found

    result = run_fake(tmp_path / "results", engine_class=FindsAProblem, monitors=())
    assert result.status == "invalid"
    summary = read_summary(result)
    assert summary["checks"]["trace_valid"]["result"] == "fail"
    assert "kv_dtype_mismatch" in summary["checks"]["trace_valid"]["value"]
    assert [r["check"] for r in summary["reasons"]] == ["trace_valid"]
