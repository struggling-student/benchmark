"""The results store: run directories, run.yaml, summary.json, index.csv (results-format.md)."""

from __future__ import annotations

import csv
import hashlib
import json
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml
from helpers import STARTED, read_summary, run_fake

from bench import config as c
from bench import store
from bench.engines.base import EngineError
from bench.engines.fake import FakeEngine
from bench.store import (
    INDEX_COLUMNS,
    StoreError,
    append_index,
    binary_identity,
    campaign_dir,
    environment_info,
    file_sha256,
    git_state,
    load_manifest,
    prompt_sha256,
    reserve_run,
)

CELL = c.Cell("fake", "llama-3.2-1b", "fp32", "ddr-1s", "smoke", "32x8", 32, 8)


def _index(directory: Path) -> list[dict[str, str]]:
    with open(directory / "index.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# --- run directories ------------------------------------------------------------------------------


def test_reserve_run_appends_suffixes_instead_of_reusing_a_name(tmp_path: Path) -> None:
    first = reserve_run(tmp_path, CELL, STARTED)
    second = reserve_run(tmp_path, CELL, STARTED)
    third = reserve_run(tmp_path, CELL, STARTED)
    assert first.run_id == "fake_llama-3.2-1b_fp32_ddr-1s_smoke-32x8_20261130T120000Z"
    assert second.run_id == first.run_id + "-2" and third.run_id == first.run_id + "-3"
    assert [d.name for d in sorted(tmp_path.iterdir())] == sorted(
        [first.run_id, second.run_id, third.run_id]
    )
    for reservation in (first, second, third):
        parsed = c.parse_run_id(reservation.run_id)
        assert parsed["started"] == STARTED
    assert c.parse_run_id(third.run_id)["suffix"] == 3


def test_reserve_run_uses_the_utc_start_time(tmp_path: Path) -> None:
    local = datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone(timedelta(hours=2)))
    assert reserve_run(tmp_path, CELL, local).run_id.endswith("_20261201T070000Z")


def test_campaign_dir_defaults_to_adhoc(tmp_path: Path) -> None:
    assert campaign_dir(tmp_path, None) == tmp_path / "adhoc"
    assert campaign_dir(tmp_path, "pilot") == tmp_path / "pilot"


@pytest.mark.parametrize(
    "name", ["/abs/pilot.yaml", "../pilot", "pilot/x", "Pilot", "pilot_1", "..", ""]
)
def test_campaign_dir_refuses_a_name_that_is_not_one_plain_component(
    tmp_path: Path, name: str
) -> None:
    """`Path(root) / "/abs"` is `/abs`: a path must never name a campaign directory."""
    with pytest.raises(ValueError, match="campaign name"):
        campaign_dir(tmp_path, name)


def test_execute_cell_refuses_a_run_directory_that_is_not_empty(tmp_path: Path) -> None:
    reservation = reserve_run(tmp_path, CELL, STARTED)
    (reservation.run_dir / "keep.txt").write_text("evidence")
    with pytest.raises(StoreError, match="never reused"):
        store.execute_cell(
            plan=None,  # type: ignore[arg-type]  # refused before the plan is touched
            engine=None,  # type: ignore[arg-type]
            placement_config=None,  # type: ignore[arg-type]
            placement=None,  # type: ignore[arg-type]
            topology=None,  # type: ignore[arg-type]
            suite=None,  # type: ignore[arg-type]
            manifest=None,  # type: ignore[arg-type]
            reservation=reservation,
        )
    assert (reservation.run_dir / "keep.txt").read_text() == "evidence"


# --- a complete run -------------------------------------------------------------------------------


def test_two_runs_get_two_run_ids_and_two_index_rows(tmp_path: Path) -> None:
    a = run_fake(tmp_path, measured=2, started=STARTED)
    b = run_fake(tmp_path, measured=2, started=STARTED)
    assert a.run_id != b.run_id and b.run_id == a.run_id + "-2"
    rows = _index(tmp_path / "adhoc")
    assert [r["run_id"] for r in rows] == [a.run_id, b.run_id]
    assert {r["status"] for r in rows} == {"valid"}


def test_run_yaml_has_the_fields_of_the_format(tmp_path: Path) -> None:
    result = run_fake(tmp_path, checkpoint="q8", campaign="pilot")
    record = yaml.safe_load((result.run_dir / "run.yaml").read_text(encoding="utf-8"))
    assert record["schema_version"] == "1.0"
    assert record["run_id"] == result.run_id and record["campaign"] == "pilot"
    assert record["cell"] == {
        "engine": "fake",
        "model": "llama-3.2-1b",
        "checkpoint": "q8",
        "placement": "ddr-1s",
        "suite": "smoke",
        "shape_id": "32x8",
        "input_tokens": 32,
        "output_tokens": 8,
        "context_cap": 128,
    }
    assert record["amx_expected"] == {"prefill": True, "decode": False}
    assert record["protocol"]["perf_cycle"] == ["none"]
    assert record["engine"]["family"] == "fake" and record["engine"]["kv_dtype"] == "f32"
    assert (
        record["engine"]["resolved"]["threads"] == 4
    )  # from the resolved placement, not a literal
    assert record["engine"]["adapter"] == "bench.engines.fake.FakeEngine"
    assert record["engine"]["driver"]["program_sha256"]
    workload = record["workload"]
    assert workload["manifest"]["synthetic"] is True
    assert workload["manifest"]["path"] == "engine/synthetic-manifest.json"
    manifest_file = result.run_dir / workload["manifest"]["path"]
    assert workload["manifest"]["file_sha256"] == file_sha256(manifest_file)
    ids = json.loads(manifest_file.read_text())["ids"]
    assert workload["manifest"]["prompt_sha256"] == prompt_sha256(ids, 32)
    assert record["placement"]["resolved"]["ranks"][0]["cpus"] == [0, 1, 2, 3]
    assert record["placement"]["resolved"]["treatment"] is None  # the helper resolves directly
    assert record["topology"]["source"] == "virtual"
    assert set(record["bench"]) == {"git_commit", "git_dirty", "version"}
    assert record["command"]["argv"][1:3] == ["-m", "bench.engines.fake_driver"]
    assert "PYTHONPATH" in record["command"]["env"]
    assert {"hostname", "python", "kernel", "variables", "redacted"} <= set(record["environment"])
    assert record["checkpoint"]["class"] == "q8" and record["checkpoint"]["artifact"] is None
    assert {w["code"] for w in record["warnings"]} >= {"revision_unresolved", "manifest_not_built"}
    assert record["created_utc"].endswith("Z")


def test_summary_has_null_monitored_fields_and_computed_metrics(tmp_path: Path) -> None:
    # No monitor (monitored fields: test_store_monitors.py): every monitored field is null and
    # a `monitor_missing` warning names it. Metrics and checks: test_store_finalize.py (I-3).
    result = run_fake(tmp_path, monitors=())
    summary = read_summary(result)
    assert summary["status"] == "valid" and summary["reasons"] == []
    assert summary["driver_exit_code"] == 0
    assert summary["requests"] == {"warmup": 1, "measured": 6, "written": 7}
    assert summary["peak_rss_bytes"] is None
    for name in ("metrics", "metrics_by_perf_group", "phases", "load_s"):
        assert summary[name] is not None, name
    assert summary["perf"]["available"] is False and summary["power"]["available"] is False
    warnings = {w["code"]: w for w in summary["warnings"]}
    assert "metrics_not_computed" not in warnings
    missing = {
        name for w in summary["warnings"] if w["code"] == "monitor_missing" for name in w["fields"]
    }
    assert missing == {"perf", "power", "peak_rss_bytes", "rss_by_node_bytes"}
    assert summary["checks"]["driver_exit"]["result"] == "pass"
    assert summary["checks"]["trace_valid"]["result"] == "pass"
    assert summary["checks"]["amx_prefill"]["result"] == "pass"  # fp32: AMX not expected
    assert summary["size_bytes"] > 0


def test_placement_json_has_null_evidence_and_the_topology(tmp_path: Path) -> None:
    result = run_fake(tmp_path, monitors=())  # no placement monitor: the store's fallback file
    placement = json.loads((result.run_dir / "placement.json").read_text(encoding="utf-8"))
    assert placement["schema_version"] == "1.0"
    assert placement["requested"]["resolved"]["tier"] == "ddr"
    assert placement["topology"]["source"] == "virtual"
    assert placement["snapshots"] == []
    assert placement["measured"] == {
        "bytes_by_tier": {"hbm": None, "ddr": None},
        "share_on_requested_tier": None,
    }
    assert placement["warnings"][0]["code"] == "placement_unavailable"


def test_index_row_has_keys_status_and_metrics(tmp_path: Path) -> None:
    result = run_fake(tmp_path, checkpoint="q8", monitors=())  # no process monitor: no peak RSS
    (row,) = _index(tmp_path / "adhoc")
    assert list(row) == list(INDEX_COLUMNS)
    assert row["run_id"] == result.run_id and row["status"] == "valid" and row["reasons"] == ""
    assert (row["engine"], row["variant"], row["patched"]) == ("fake", "stock", "false")
    assert (row["model"], row["checkpoint"], row["kv_dtype"]) == ("llama-3.2-1b", "q8", "f32")
    assert (row["placement"], row["tier"], row["sockets"]) == ("ddr-1s", "ddr", "1")
    assert (row["suite"], row["shape_id"], row["tag"]) == ("smoke", "32x8", "balanced")
    assert (row["input_tokens"], row["output_tokens"], row["context_cap"]) == ("32", "8", "128")
    assert (row["warmup_requests"], row["measured_requests"]) == ("1", "6")
    assert row["campaign"] == "" and row["skip_reason"] == ""
    assert row["peak_rss_bytes"] == ""
    for name in ("ttft_s_median", "decode_tps_median", "load_s"):  # values: test_store_finalize
        assert float(row[name]) > 0, name
    assert row["cv_flag"] in ("true", "false")  # synthetic timing: either is possible
    assert int(row["warnings_count"]) == len(read_summary(result)["warnings"])


def test_invalid_run_row_lists_the_failed_checks(tmp_path: Path) -> None:
    run_fake(tmp_path, options={"BENCH_FAKE_FAIL": "merged_item"})
    (row,) = _index(tmp_path / "adhoc")
    assert row["status"] == "invalid" and "merged_stream_items" in row["reasons"].split(";")


# --- harness failures still leave a run -----------------------------------------------------------


class _BrokenEngine(FakeEngine):
    def command(self, cell, placement, paths):  # type: ignore[no-untyped-def]
        raise EngineError("no command for this cell")


def test_a_harness_error_leaves_an_invalid_run_not_an_exception(tmp_path: Path) -> None:
    result = run_fake(tmp_path, engine_class=_BrokenEngine)
    assert result.status == "invalid"
    assert [r["check"] for r in result.reasons][0] == "harness"
    assert "no command for this cell" in result.reasons[0]["message"]
    assert (result.run_dir / "summary.json").exists() and (result.run_dir / "run.yaml").exists()
    record = yaml.safe_load((result.run_dir / "run.yaml").read_text(encoding="utf-8"))
    assert record["command"] is None
    assert _index(tmp_path / "adhoc")[0]["status"] == "invalid"


def test_a_failing_ready_hook_kills_the_driver_and_keeps_the_run(tmp_path: Path) -> None:
    def hook(index: int) -> None:
        if index == 2:
            raise RuntimeError("perf group could not start")

    result = run_fake(tmp_path, on_ready=hook)
    assert result.status == "invalid"
    assert "perf group could not start" in result.reasons[0]["message"]
    assert read_summary(result)["driver_signal"] == "SIGKILL"


def test_a_driver_that_outlives_the_timeout_is_killed_and_reported(tmp_path: Path) -> None:
    result = run_fake(tmp_path, prewarm_seconds=30, measured=1, timeout_s=0.5)
    assert result.status == "invalid"
    assert any("did not finish" in r["message"] for r in result.reasons)
    assert read_summary(result)["driver_signal"] == "SIGKILL"


# --- index.csv ------------------------------------------------------------------------------------


def test_index_is_append_only_and_header_checked(tmp_path: Path) -> None:
    row = {"run_id": "a", "status": "valid", "patched": False, "sockets": 1, "reasons": None}
    append_index(tmp_path, row)
    append_index(tmp_path, {**row, "run_id": "b"})
    lines = (tmp_path / "index.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == list(INDEX_COLUMNS) and len(lines) == 3
    (tmp_path / "index.csv").write_text("something,else\n", encoding="utf-8")
    with pytest.raises(StoreError, match="header differs"):
        append_index(tmp_path, row)
    assert (tmp_path / "index.csv").read_text(encoding="utf-8") == "something,else\n"


# --- helpers --------------------------------------------------------------------------------------


def test_prompt_sha256_hashes_little_endian_uint32() -> None:
    expected = hashlib.sha256(struct.pack("<3I", 1, 2, 3)).hexdigest()
    assert prompt_sha256([1, 2, 3]) == expected
    assert prompt_sha256([1, 2, 3, 9, 9], 3) == expected


def test_load_manifest_reads_ids_and_the_file_hash(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"ids": [5, 6, 7]}), encoding="utf-8")
    assert load_manifest(path) == ([5, 6, 7], file_sha256(path))
    path.write_text(json.dumps({"ids": [5, -1]}), encoding="utf-8")
    with pytest.raises(StoreError, match="ids"):
        load_manifest(path)
    with pytest.raises(StoreError, match="cannot read"):
        load_manifest(tmp_path / "missing.json")


def test_binary_identity_and_git_state(tmp_path: Path) -> None:
    binary = tmp_path / "tool"
    binary.write_bytes(b"\x7fELF-not-really")
    identity = binary_identity(binary)
    assert identity is not None and identity["sha256"] == file_sha256(binary)
    assert identity["size_bytes"] == len(b"\x7fELF-not-really")
    assert binary_identity(tmp_path / "nope") is None
    assert binary_identity(None) is None
    state = git_state(tmp_path)  # not a repository
    assert state["git_commit"] is None and state["git_dirty"] is None
    assert git_state()["version"]


def test_environment_info_drops_secret_looking_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BENCH_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("BENCH_API_TOKEN", "hunter2")
    monkeypatch.setenv("HF_HUB_TOKEN", "hunter3")
    monkeypatch.setenv("UNRELATED_VARIABLE", "x")
    info = environment_info()
    assert info["variables"]["BENCH_LOG_LEVEL"] == "DEBUG"
    assert "BENCH_API_TOKEN" in info["redacted"] and "HF_HUB_TOKEN" in info["redacted"]
    assert "hunter2" not in json.dumps(info) and "UNRELATED_VARIABLE" not in info["variables"]


def test_index_header_is_written_once_when_two_writers_create_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """I-4: two Slurm jobs that both see no index.csv must not both write a header."""
    from bench import store as store_module

    row = {"run_id": "a", "status": "valid"}
    append_index(tmp_path, row)  # the other job won the race
    real_exists = Path.exists
    monkeypatch.setattr(  # this job checked before the file appeared
        Path, "exists", lambda self: False if self.name == "index.csv" else real_exists(self)
    )
    append_index(tmp_path, {**row, "run_id": "b"})
    monkeypatch.undo()
    lines = (tmp_path / store_module.INDEX_FILE).read_text().splitlines()
    assert lines[0] == ",".join(store_module.INDEX_COLUMNS)
    assert sum(line == lines[0] for line in lines) == 1
    import csv

    with open(tmp_path / store_module.INDEX_FILE, newline="") as handle:
        assert [r["run_id"] for r in csv.DictReader(handle)] == ["a", "b"]
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def _append_once(directory: str, name: str, barrier: Any) -> None:
    barrier.wait(30)  # all writers find no index.csv at the same moment
    append_index(Path(directory), {"run_id": name, "status": "valid"})


def test_index_appends_from_parallel_processes_keep_one_header(tmp_path: Path) -> None:
    """Smoke test across processes; the deterministic race test is the one above. Each round
    starts from a missing index.csv with all writers released together."""
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    for round_ in range(5):
        directory = tmp_path / f"round-{round_}"
        directory.mkdir()
        barrier = context.Barrier(8)
        workers = [
            context.Process(target=_append_once, args=(str(directory), f"w{n}", barrier))
            for n in range(8)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(60)
            assert worker.exitcode == 0
        lines = (directory / "index.csv").read_text().splitlines()
        assert lines[0].startswith("schema_version,")
        assert sum(line == lines[0] for line in lines) == 1
        assert len(lines) == 1 + 8
