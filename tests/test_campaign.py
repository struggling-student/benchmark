"""`bench campaign` (WP-6.1, ADR-039): planning order, dry run, resume, idle baseline,
campaign.yaml, skipped rows and the agreement lock. Fake engine only; results go to a temp root."""

from __future__ import annotations

import csv
import gzip
import json
import socket
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_checks import TOKENS, make_run, rows_of

from bench import campaign, cli
from bench.campaign import CampaignError, Options
from bench.cli import main
from bench.config import expand_campaign, load_campaign
from bench.estimate import CampaignPlan, Capacity, CellTime, PlannedCell
from bench.monitor import perf as perf_module
from bench.monitor import rapl as rapl_module
from bench.topology import Topology, discover, virtual

FIXTURES = Path(__file__).parent / "fixtures"
FAKE = FIXTURES / "campaign" / "fake.yaml"
CELLS = [
    "fake_llama-3.2-1b_fp32_ddr-1s_smoke-32x8",
    "fake_llama-3.2-1b_fp32_ddr-1s_smoke-128x16",
    "fake_llama-3.2-1b_q8_ddr-1s_smoke-32x8",
]
NODE = "node-a"
REAL_RECORDER = campaign.record_idle_sources  # the fixture below replaces the module attribute


# --- helpers --------------------------------------------------------------------------------------


def _capacity(cell: Any, fits: bool | None) -> Capacity:
    reason = "capacity: needs more than the budget (test)" if fits is False else None
    return Capacity(
        fits, "ddr", 1, cell.context_cap, "f32", None, None, None, None, None, None, None, reason
    )


def _time(seconds: float | None) -> CellTime | None:
    if seconds is None:
        return None
    return CellTime(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1, seconds, 0.35, ())


def make_planner(
    seconds: dict[str, float | None] | None = None, skip: tuple[str, ...] = ()
) -> Callable[..., CampaignPlan]:
    """What `bench.estimate.plan_campaign` would give, for the fake engine it rejects (ADR-022)."""
    seconds = seconds or {}

    def planner(config: Any, topology: Topology | None) -> CampaignPlan:
        cells = expand_campaign(config)
        planned = tuple(
            PlannedCell(
                cell,
                _capacity(cell, False if cell.cell_id in skip else True),
                _time(seconds.get(cell.cell_id, 10.0)),
            )
            for cell in cells
        )
        return CampaignPlan(
            campaign=config.key,
            tier=config.tier,
            protocol=config.protocol,
            node="test",
            budget_source="test",
            kv_policy="config",
            cells=planned,
        )

    return planner


class FakeRecorder:
    """Stands for `campaign.record_idle_sources`: writes the two series files, counts its calls."""

    def __init__(self, with_values: bool = True) -> None:
        self.calls: list[Path] = []
        self.with_values = with_values

    def __call__(self, out_dir: Path, topology: Topology, duration_s: float) -> tuple[Any, Any]:
        self.calls.append(out_dir)
        intervals = [
            rapl_module.PowerInterval(0, 10_000_000_000, 0, "package", 550.0),
            rapl_module.PowerInterval(0, 10_000_000_000, 0, "dram", 75.0),
        ]
        series = rapl_module.PowerSeries(intervals if self.with_values else [])
        idle_w = {"0": {"package": 55.0, "dram": 7.5}} if self.with_values else {}
        if self.with_values:
            series.to_csv_gz(out_dir / "power.csv.gz")
            (out_dir / "perf-mem.csv.gz").write_bytes(gzip.compress(b"t_start_ns\n"))
        rapl = rapl_module.IdleBaseline(
            series, 10.0 if self.with_values else 0.0, ("rapl_domain_missing: test",), idle_w
        )
        perf = perf_module.IdleBaseline(
            [],
            {
                "perf": {
                    "available": self.with_values,
                    "reason": None,
                    "duration_s": duration_s,
                    "windows": {"mem": {"window": {}}} if self.with_values else {},
                }
            },
            [{"code": "perf_unavailable", "message": "test", "fields": ["idle.perf"]}],
        )
        return rapl, perf


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> FakeRecorder:
    """A 4-core virtual node named `node-a`, no inherited fake-engine settings, no real idle."""
    monkeypatch.setattr(campaign, "discover", lambda root="/": virtual(1, 4))
    monkeypatch.setattr(socket, "gethostname", lambda: NODE)
    recorder = FakeRecorder()
    monkeypatch.setattr(campaign, "record_idle_sources", recorder)
    for name in list(__import__("os").environ):
        if name.startswith("BENCH_FAKE_"):
            monkeypatch.delenv(name)
    return recorder


def options(root: Path, **changes: Any) -> Options:
    return Options(name=str(FAKE), results_root=root, **changes)


def go(root: Path, planner: Callable[..., CampaignPlan] | None = None, **changes: Any) -> int:
    return campaign.run(options(root, **changes), planner=planner or make_planner())


def index_rows(root: Path, campaign_id: str = "fake") -> list[dict[str, str]]:
    with open(root / campaign_id / "index.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def run_dirs(root: Path, campaign_id: str = "fake") -> list[Path]:
    return sorted(
        p for p in (root / campaign_id).iterdir() if p.is_dir() and p.name.startswith("fake_")
    )


# --- listing and order ----------------------------------------------------------------------------


def test_list_cells_prints_runnable_cells_shortest_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    planner = make_planner({CELLS[0]: 300.0, CELLS[1]: 20.0, CELLS[2]: 20.0}, skip=())
    assert go(tmp_path, planner, list_cells=True) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split("\t")[0] for line in lines] == [
        CELLS[1],
        CELLS[2],
        CELLS[0],
    ]  # ties: matrix order
    assert [line.split("\t")[1] for line in lines] == ["20", "20", "300"]
    assert not tmp_path.exists() or list(tmp_path.iterdir()) == []  # listing writes nothing


def test_list_cells_leaves_out_skipped_cells_and_puts_unknown_estimates_last(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    planner = make_planner({CELLS[0]: None, CELLS[1]: 5.0}, skip=(CELLS[2],))
    assert go(tmp_path, planner, list_cells=True) == 0
    assert capsys.readouterr().out.splitlines() == [f"{CELLS[1]}\t5", f"{CELLS[0]}\t?"]


def test_list_cells_of_a_real_campaign_is_sorted_with_integer_seconds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["campaign", "pilot", "--list-cells"]) == 0
    rows = [line.split("\t") for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 24
    seconds = [int(second) for _, second in rows]
    assert seconds == sorted(seconds) and len({cell for cell, _ in rows}) == 24


def test_list_cells_pending_leaves_out_finished_cells(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert go(tmp_path, only=(CELLS[0],), no_idle=True) == 0
    capsys.readouterr()
    assert go(tmp_path, list_cells=True, pending=True) == 0
    assert capsys.readouterr().out.splitlines() == [f"{CELLS[1]}\t10", f"{CELLS[2]}\t10"]


def test_cells_run_in_the_listed_order(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    planner = make_planner({CELLS[0]: 30.0, CELLS[1]: 10.0, CELLS[2]: 20.0})
    assert go(tmp_path, planner, no_idle=True) == 0
    ran = [
        line.split()[1].rsplit("_", 1)[0]
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("valid")
    ]
    assert ran == [CELLS[1], CELLS[2], CELLS[0]]


# --- dry run --------------------------------------------------------------------------------------


def test_dry_run_prints_every_runnable_cell_with_its_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "results"
    args = ["campaign", "pilot", "--topology", "quadrant-flat", "--results-root", str(root)]
    assert main([*args, "--list-cells"]) == 0
    runnable = [line.split("\t")[0] for line in capsys.readouterr().out.splitlines()]
    assert runnable
    assert main([*args, "--dry-run"]) == 0
    captured = capsys.readouterr()
    for cell_id in runnable:
        assert f"# {cell_id}\n# placement " in captured.out
    assert captured.out.count("# manifest: ") == len(runnable)
    assert captured.out.count("--control-pipe") >= len(runnable)  # the exact driver command
    assert "numactl --physcpubind=" in captured.out and "--membind=" in captured.out
    assert "# idle baseline: would record RAPL and perf" in captured.out
    assert "# SKIP (capacity)" in captured.out  # the skipped cells are named, not run
    assert not root.exists()  # a dry run writes nothing, not even the results root


def test_dry_run_resolves_the_placement_on_the_given_topology(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # a Cache-mode node has no HBM node: hbm-* cannot be placed, ddr-* can
    args = ["campaign", "pilot", "--topology", "cache", "--results-root", str(tmp_path / "r")]
    assert main([*args, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "# SKIP (placement:no_hbm_nodes) no_hbm_nodes:" in out
    assert "# placement ddr-1s" in out and "# placement hbm-1s" not in out
    assert not (tmp_path / "r").exists()


def test_dry_run_with_only_prints_just_those_cells(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert go(tmp_path / "r", only=(CELLS[2],), dry_run=True, topology="quadrant-flat") == 0
    out = capsys.readouterr().out
    assert f"# {CELLS[2]}" in out and CELLS[0] not in out
    assert not (tmp_path / "r").exists()


def test_dry_run_does_not_measure_idle_or_write_anything(
    tmp_path: Path, _isolated: FakeRecorder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert go(tmp_path / "r", dry_run=True) == 0
    assert _isolated.calls == [] and not (tmp_path / "r").exists()
    assert "# idle baseline: would record" in capsys.readouterr().out


def test_dry_run_notes_that_idle_exists_and_that_cells_are_done(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert go(tmp_path, only=(CELLS[0],)) == 0
    capsys.readouterr()
    assert go(tmp_path, dry_run=True) == 0
    out = capsys.readouterr().out
    assert f"idle baseline: already taken on {NODE}" in out
    assert f"# {CELLS[0]}\n# already valid" in out


# --- running, resume ------------------------------------------------------------------------------


def test_a_campaign_runs_every_cell_into_one_directory(tmp_path: Path) -> None:
    assert go(tmp_path) == 0
    rows = index_rows(tmp_path)
    assert sorted(r["cell_id"] for r in rows) == sorted(CELLS)
    assert {r["status"] for r in rows} == {"valid"} and {r["campaign"] for r in rows} == {"fake"}
    assert len(run_dirs(tmp_path)) == 3
    summary = json.loads((run_dirs(tmp_path)[0] / "summary.json").read_text())
    assert summary["power"]["idle_baseline"] == "idle/summary.json"  # the store finds our baseline


def test_resume_skips_valid_cells_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert go(tmp_path) == 0
    capsys.readouterr()
    before = (tmp_path / "fake" / "index.csv").read_bytes()
    dirs = run_dirs(tmp_path)
    assert go(tmp_path) == 0
    out = capsys.readouterr().out
    assert out.count("resume") == 3 and "already valid" in out
    assert (tmp_path / "fake" / "index.csv").read_bytes() == before
    assert run_dirs(tmp_path) == dirs


def test_resume_runs_only_the_missing_cells(tmp_path: Path) -> None:
    assert go(tmp_path, only=(CELLS[0],)) == 0
    assert go(tmp_path) == 0
    rows = index_rows(tmp_path)
    assert sorted(r["cell_id"] for r in rows) == sorted(CELLS)  # the first cell ran once
    assert len(run_dirs(tmp_path)) == 3


def test_an_invalid_cell_is_kept_until_retry_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("BENCH_FAKE_FAIL", "merged_item")
    assert go(tmp_path, only=(CELLS[0],)) == 1
    monkeypatch.delenv("BENCH_FAKE_FAIL")
    (old,) = run_dirs(tmp_path)
    capsys.readouterr()

    assert go(tmp_path, only=(CELLS[0],)) == 1  # not run again, and still reported
    assert "--retry-invalid" in capsys.readouterr().out
    assert run_dirs(tmp_path) == [old]

    assert go(tmp_path, only=(CELLS[0],), retry_invalid=True) == 0
    assert old in run_dirs(tmp_path) and len(run_dirs(tmp_path)) == 2  # the old run stays
    assert [r["status"] for r in index_rows(tmp_path)] == ["invalid", "valid"]
    ids = [r["run_id"] for r in index_rows(tmp_path)]
    assert ids[0] != ids[1]

    capsys.readouterr()
    assert go(tmp_path, only=(CELLS[0],), retry_invalid=True) == 0  # valid now: nothing runs
    assert "already valid" in capsys.readouterr().out and len(index_rows(tmp_path)) == 2


def test_a_run_directory_without_summary_is_reported_and_left_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    killed = tmp_path / "fake" / f"{CELLS[0]}_20260101T000000Z"
    killed.mkdir(parents=True)
    (killed / "run.yaml").write_text("run_id: killed\n", encoding="utf-8")
    assert go(tmp_path, only=(CELLS[0],)) == 0
    captured = capsys.readouterr()
    assert str(killed) in captured.err and "killed job, or one still running" in captured.err
    assert sorted(p.name for p in killed.iterdir()) == ["run.yaml"]  # not reused, not touched
    assert (killed / "run.yaml").read_text(encoding="utf-8") == "run_id: killed\n"
    (row,) = index_rows(tmp_path)
    assert row["status"] == "valid" and row["run_id"] != killed.name


def test_only_runs_just_those_cells_and_checks_the_ids(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert go(tmp_path, only=(CELLS[2], CELLS[0])) == 0
    assert sorted(r["cell_id"] for r in index_rows(tmp_path)) == sorted([CELLS[0], CELLS[2]])
    with pytest.raises(CampaignError, match="not a cell of this campaign: nope"):
        go(tmp_path, only=("nope",))
    capsys.readouterr()
    assert main(["campaign", "pilot", "--list-cells", "--only", "nope"]) == 2
    assert "not a cell of this campaign" in capsys.readouterr().err


def test_a_cell_that_cannot_start_is_an_error_and_the_rest_still_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = campaign.prepare_cell

    def flaky(cell: Any, protocol: Any, topology: Any) -> Any:
        if cell.cell_id == CELLS[0]:
            raise cli.CliError("no model artifact for this cell")
        return real(cell, protocol, topology)

    monkeypatch.setattr(campaign, "prepare_cell", flaky)
    assert go(tmp_path) == 2
    assert f"error  {CELLS[0]}  no model artifact" in capsys.readouterr().err
    assert sorted(r["cell_id"] for r in index_rows(tmp_path)) == sorted(CELLS[1:])  # no row for it


# --- skipped cells --------------------------------------------------------------------------------


def test_a_skipped_cell_is_one_index_row_written_once(tmp_path: Path) -> None:
    planner = make_planner(skip=(CELLS[1],))
    assert go(tmp_path, planner) == 0
    assert go(tmp_path, planner) == 0
    assert go(tmp_path, planner, only=(CELLS[1],)) == 0
    rows = [r for r in index_rows(tmp_path) if r["status"] == "skipped"]
    assert len(rows) == 1
    (row,) = rows
    assert row["cell_id"] == CELLS[1] and row["skip_reason"] == "capacity" and row["run_id"] == ""
    assert (row["engine"], row["model"], row["checkpoint"], row["placement"], row["tier"]) == (
        "fake",
        "llama-3.2-1b",
        "fp32",
        "ddr-1s",
        "ddr",
    )
    assert (row["input_tokens"], row["output_tokens"], row["context_cap"]) == ("128", "16", "256")
    assert len(run_dirs(tmp_path)) == 2  # the skipped cell never got a run directory


def test_record_skips_writes_only_the_skip_rows(
    tmp_path: Path, _isolated: FakeRecorder, capsys: pytest.CaptureFixture[str]
) -> None:
    planner = make_planner(skip=(CELLS[1],))
    assert go(tmp_path, planner, record_skips=True) == 0
    assert go(tmp_path, planner, record_skips=True) == 0
    rows = index_rows(tmp_path)
    assert [(r["cell_id"], r["status"]) for r in rows] == [(CELLS[1], "skipped")]
    assert not (tmp_path / "fake" / "campaign.yaml").exists() and _isolated.calls == []
    assert capsys.readouterr().out.count("skipped  ") == 1


def test_concurrent_skip_records_write_one_row(tmp_path: Path) -> None:
    entries = campaign.classify(make_planner(skip=(CELLS[0],))(load_campaign(FAKE), None), None)
    directory = tmp_path / "fake"
    assert len(campaign.record_skips(directory, entries, "fake")) == 1
    assert campaign.record_skips(directory, entries, "fake") == []


def test_a_placement_that_cannot_be_resolved_skips_the_cell_with_its_reason() -> None:
    config = load_campaign("pilot")
    plan = campaign.build_plan(config, None)
    entries = campaign.classify(plan, virtual(1, 4))  # no HBM node: hbm-* cannot be placed
    skipped = [e for e in entries if e.skipped]
    hbm = [e for e in skipped if e.cell.placement.startswith("hbm")]
    assert hbm and all(
        e.skip_reason is not None and e.skip_reason.startswith("placement:") for e in hbm
    )
    assert all(e.skip_detail and "no_hbm_nodes" in e.skip_detail for e in hbm)
    ddr = [e for e in entries if e.cell.placement.startswith("ddr")]
    assert ddr and not any(e.skipped for e in ddr)


def test_hybrid_refusals_and_a_node_without_hbm_are_skips_with_their_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = yaml.safe_load(load_campaign("pilot").source_path.read_text())
    raw["key"] = "hybrid-probe"
    raw["matrix"] = [
        {
            "engines": ["tinyllama", "tinyllama-rows", "llamacpp", "vllm"],
            "models": ["llama-3.2-1b"],
            "checkpoints": ["q8"],
            "placements": ["hybrid-1s", "hybrid-2s"],
            "suites": [{"suite": "smoke", "shapes": ["32x8"]}],
        }
    ]
    path = tmp_path / "hybrid-probe.yaml"
    path.write_text(yaml.safe_dump(raw))
    plan = campaign.build_plan(load_campaign(path), None)
    flat = campaign.classify(plan, discover(FIXTURES / "topology" / "quadrant-flat"))
    codes = {(e.cell.engine, e.cell.placement): e.skip_reason for e in flat}
    for placement in ("hybrid-1s", "hybrid-2s"):
        assert codes[("tinyllama", placement)] is None
        assert codes[("tinyllama-rows", placement)] is None
        assert codes[("llamacpp", placement)] == "placement:hybrid_unsupported"
        assert codes[("vllm", placement)] == "placement:hybrid_unsupported"
    cache = campaign.classify(plan, discover(FIXTURES / "topology" / "cache"))
    tl = [e for e in cache if e.cell.engine.startswith("tinyllama")]
    assert tl and all(e.skip_reason == "placement:no_hbm_nodes" for e in tl)
    assert main(["campaign", str(path), "--topology", "quadrant-flat", "--list-cells"]) == 0
    listed = capsys.readouterr().out
    assert listed.count("\n") == 4 and "llamacpp" not in listed and "vllm" not in listed


def test_the_fake_engine_is_rejected_in_real_campaigns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["campaign", str(FAKE), "--list-cells"]) == 2
    assert "ADR-022" in capsys.readouterr().err


def test_a_real_run_refuses_a_topology_option(tmp_path: Path) -> None:
    with pytest.raises(CampaignError, match="--topology is for"):
        go(tmp_path, topology="quadrant-flat")
    with pytest.raises(CampaignError, match="neither a directory nor a fixture"):
        go(tmp_path, topology="nope", dry_run=True)


# --- campaign.yaml --------------------------------------------------------------------------------


def test_campaign_yaml_is_written_once(tmp_path: Path) -> None:
    assert go(tmp_path) == 0
    path = tmp_path / "fake" / "campaign.yaml"
    first = path.read_bytes()
    record = yaml.safe_load(first)
    assert record["schema_version"] == "1.0" and record["campaign"] == "fake"
    assert (record["key"], record["tier"], record["cells_planned"]) == ("fake", "pilot", 3)
    assert record["config"]["protocol"]["measured_requests"] == 2
    assert record["config"]["matrix"][1]["suites"] == [{"suite": "smoke", "shapes": ["32x8"]}]
    assert record["engines"]["fake"]["key"] == "fake" and "llama-3.2-1b" in record["models"]
    assert (
        record["nodes"][0]["hostname"] == NODE and len(record["nodes"][0]["topology_sha256"]) == 64
    )
    assert record["idle_baseline"]["path"] == "idle/" and record["idle_baseline"]["node"] == NODE
    assert {"git_commit", "git_dirty", "version"} <= set(record["bench"])
    assert record["notes"] == ["Test campaign (WP-6.1)."]
    assert go(tmp_path, only=(CELLS[0],), retry_invalid=True) == 0  # a second invocation
    assert path.read_bytes() == first  # never rewritten
    assert not [p for p in (tmp_path / "fake").iterdir() if p.name.startswith(".")]


def test_a_campaign_yaml_that_differs_is_refused_and_kept(tmp_path: Path) -> None:
    assert go(tmp_path, only=(CELLS[0],)) == 0
    path = tmp_path / "fake" / "campaign.yaml"
    before = path.read_bytes()
    changed = yaml.safe_load(FAKE.read_text(encoding="utf-8"))
    changed["protocol"]["measured_requests"] = 3
    other = tmp_path / "fake.yaml"
    other.write_text(yaml.safe_dump(changed), encoding="utf-8")
    runs = len(run_dirs(tmp_path))
    with pytest.raises(CampaignError, match="describes another campaign.*config"):
        campaign.run(
            Options(name=str(other), results_root=tmp_path, campaign_id="fake"),
            planner=make_planner(),
        )
    assert path.read_bytes() == before and len(run_dirs(tmp_path)) == runs


def test_campaign_id_names_the_directory(tmp_path: Path) -> None:
    assert go(tmp_path, only=(CELLS[0],), campaign_id="2026-12-test-fake") == 0
    record = yaml.safe_load((tmp_path / "2026-12-test-fake" / "campaign.yaml").read_text())
    assert (record["campaign"], record["key"]) == ("2026-12-test-fake", "fake")
    assert index_rows(tmp_path, "2026-12-test-fake")[0]["campaign"] == "2026-12-test-fake"
    with pytest.raises(CampaignError, match="reserved"):
        go(tmp_path, campaign_id="adhoc")


@pytest.mark.parametrize("campaign_id", ["../escape", "/tmp/escape", "Day-One"])
def test_campaign_id_must_be_a_plain_name(tmp_path: Path, campaign_id: str) -> None:
    with pytest.raises(CampaignError, match="--campaign-id: campaign name"):
        go(tmp_path, campaign_id=campaign_id)
    assert list(tmp_path.iterdir()) == []


# --- idle baseline --------------------------------------------------------------------------------


def test_the_idle_baseline_is_taken_once_with_its_files(
    tmp_path: Path, _isolated: FakeRecorder
) -> None:
    assert go(tmp_path) == 0
    assert go(tmp_path, retry_invalid=True) == 0
    assert len(_isolated.calls) == 1
    idle = tmp_path / "fake" / "idle"
    assert sorted(p.name for p in idle.iterdir()) == [
        "idle.yaml",
        "perf-mem.csv.gz",
        "power.csv.gz",
        "summary.json",
    ]
    record = yaml.safe_load((idle / "idle.yaml").read_text())
    assert record["schema_version"] == "1.0" and record["node"] == NODE
    assert record["started_utc"].endswith("Z") and record["duration_s"] == 10.0
    assert record["requested_s"] == 10.0  # the brief's minimum: the protocol has no idle duration
    assert set(record["clock"]) == {"clock", "start", "end"}
    assert set(record["clock"]["start"]) == {"realtime_ns", "monotonic_ns"}
    assert {w["code"] for w in record["warnings"]} >= {"rapl_domain_missing", "perf_unavailable"}
    summary = json.loads((idle / "summary.json").read_text())
    assert summary["schema_version"] == "1.0" and summary["node"] == NODE
    assert summary["per_socket"] == [{"socket": 0, "package_w": 55.0, "dram_w": 7.5}]
    assert summary["power"]["source"] == "powercap" and summary["power"]["duration_s"] == 10.0
    assert summary["perf"]["available"] is True
    assert not [p for p in (tmp_path / "fake").iterdir() if p.name.startswith(".idle")]


def test_a_second_node_gets_its_own_baseline_beside_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _isolated: FakeRecorder
) -> None:
    assert go(tmp_path, only=(CELLS[0],)) == 0
    monkeypatch.setattr(socket, "gethostname", lambda: "node-b")
    assert go(tmp_path, only=(CELLS[1],)) == 0
    assert go(tmp_path, only=(CELLS[2],)) == 0  # node-b again: no third recording
    assert len(_isolated.calls) == 2
    idle = tmp_path / "fake" / "idle"
    assert yaml.safe_load((idle / "idle.yaml").read_text())["node"] == NODE
    second = idle / "nodes" / "node-b"
    assert yaml.safe_load((second / "idle.yaml").read_text())["node"] == "node-b"
    assert {p.name for p in second.iterdir()} == {
        "idle.yaml",
        "perf-mem.csv.gz",
        "power.csv.gz",
        "summary.json",
    }
    assert campaign.idle_dir_for(tmp_path / "fake", "node-b") == second
    assert campaign.idle_dir_for(tmp_path / "fake", NODE) == idle
    assert campaign.idle_dir_for(tmp_path / "fake", "node-c") is None
    record = yaml.safe_load((tmp_path / "fake" / "campaign.yaml").read_text())
    assert record["idle_baseline"]["node"] == NODE  # written once, by the first node


def test_no_idle_takes_none_and_campaign_yaml_says_so(
    tmp_path: Path, _isolated: FakeRecorder
) -> None:
    assert go(tmp_path, only=(CELLS[0],), no_idle=True) == 0
    assert _isolated.calls == [] and not (tmp_path / "fake" / "idle").exists()
    record = yaml.safe_load((tmp_path / "fake" / "campaign.yaml").read_text())
    assert record["idle_baseline"] is None
    assert "idle_baseline_not_taken" in [w["code"] for w in record["warnings"]]
    summary = json.loads((run_dirs(tmp_path)[0] / "summary.json").read_text())
    assert summary["power"]["idle_baseline"] is None  # the store warns (idle_baseline_unavailable)


def test_a_failed_campaign_yaml_check_spends_no_idle_time(
    tmp_path: Path, _isolated: FakeRecorder
) -> None:
    (tmp_path / "fake").mkdir()
    (tmp_path / "fake" / "campaign.yaml").write_text("key: other\n", encoding="utf-8")
    with pytest.raises(CampaignError):
        go(tmp_path)
    assert _isolated.calls == []


def test_an_unfinished_idle_directory_is_never_removed(tmp_path: Path) -> None:
    broken = tmp_path / "fake" / "idle"
    broken.mkdir(parents=True)
    (broken / "power.csv.gz").write_bytes(b"x")
    with pytest.raises(CampaignError, match="unfinished baseline"):
        go(tmp_path, only=(CELLS[0],))
    assert (broken / "power.csv.gz").read_bytes() == b"x"
    assert go(tmp_path, only=(CELLS[0],), no_idle=True) == 0  # the way out the message names


def test_idle_values_missing_are_null_with_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(campaign, "record_idle_sources", FakeRecorder(with_values=False))
    assert go(tmp_path, only=(CELLS[0],)) == 0
    idle = tmp_path / "fake" / "idle"
    summary = json.loads((idle / "summary.json").read_text())
    assert summary["per_socket"] == [{"socket": 0, "package_w": None, "dram_w": None}]
    codes = {w["code"] for w in summary["warnings"]}
    assert {"rapl_unavailable", "rapl_domain_missing", "perf_unavailable"} <= codes
    named = [w for w in summary["warnings"] if w["fields"]]
    assert ["per_socket[0].package_w", "per_socket[0].dram_w"] in [w["fields"] for w in named]
    assert (
        yaml.safe_load((idle / "idle.yaml").read_text())["duration_s"] is None
    )  # nothing measured


@pytest.mark.skipif(sys.platform == "linux", reason="Linux may have powercap and perf: ~30 s")
def test_the_real_sources_without_rapl_and_perf_give_nulls_and_warnings(tmp_path: Path) -> None:
    rapl, perf = REAL_RECORDER(tmp_path, virtual(2, 2), 10.0)
    summary = campaign.idle_summary("n", rapl, perf, virtual(2, 2))
    assert summary["per_socket"] == [
        {"socket": 0, "package_w": None, "dram_w": None},
        {"socket": 1, "package_w": None, "dram_w": None},
    ]
    assert summary["perf"]["available"] is False
    assert {w["code"] for w in summary["warnings"]} >= {"rapl_unavailable", "perf_unavailable"}


# --- agreement lock -------------------------------------------------------------------------------

_WORKER = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    from bench import checks

    read = checks._existing_pairs
    def slow(path):
        pairs = read(path)
        time.sleep(0.6)  # long enough for the other process to arrive between read and append
        return pairs
    checks._existing_pairs = slow
    checks.write_agreement(Path(sys.argv[1]))
    """
)


def test_two_processes_finishing_the_same_pair_append_one_row(tmp_path: Path) -> None:
    make_run(tmp_path, "a1", "llamacpp", TOKENS)
    make_run(tmp_path, "b1", "tinyllama", TOKENS)
    env = {"PYTHONPATH": str(Path(__file__).parents[1] / "src"), "PATH": "/usr/bin:/bin"}
    workers = [
        subprocess.Popen([sys.executable, "-c", _WORKER, str(tmp_path)], env=env) for _ in range(2)
    ]
    assert [w.wait(timeout=60) for w in workers] == [0, 0]
    (row,) = rows_of(tmp_path)
    assert (row["run_id_a"], row["run_id_b"]) == ("a1", "b1")
    text = (tmp_path / "agreement.csv").read_text(encoding="utf-8")
    assert text.count("schema_version") == 1  # one header


def test_the_lock_is_released_and_leaves_no_file(tmp_path: Path) -> None:
    make_run(tmp_path, "a1", "llamacpp", TOKENS)
    make_run(tmp_path, "b1", "tinyllama", TOKENS)
    before = sorted(p.name for p in tmp_path.iterdir())
    from bench.checks import write_agreement

    assert len(write_agreement(tmp_path).appended) == 1
    assert write_agreement(tmp_path).appended == []
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*before, "agreement.csv"])


def test_the_lock_excludes_a_second_holder(tmp_path: Path) -> None:
    from bench.checks import campaign_lock

    probe = textwrap.dedent(
        """
        import fcntl, os, sys
        fd = os.open(sys.argv[1], os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(7)
        """
    )
    with campaign_lock(tmp_path):
        assert subprocess.run([sys.executable, "-c", probe, str(tmp_path)]).returncode == 7
    assert subprocess.run([sys.executable, "-c", probe, str(tmp_path)]).returncode == 0


def test_the_runner_leaves_agreement_to_the_store_and_adds_no_row_on_resume(
    tmp_path: Path,
) -> None:
    """The store calls `write_agreement` after a valid campaign run; the runner does not."""
    make_run(tmp_path / "fake", "x1", "llamacpp", TOKENS)
    make_run(tmp_path / "fake", "y1", "tinyllama", TOKENS)
    assert go(tmp_path, only=(CELLS[0],), no_idle=True) == 0
    rows = rows_of(tmp_path / "fake")
    assert len(rows) == 3  # x1-y1 and the fake run against each: one row per pair
    assert go(tmp_path, only=(CELLS[0],), no_idle=True) == 0
    assert rows_of(tmp_path / "fake") == rows


def test_topology_fixtures_resolve_by_name_or_path() -> None:
    by_name = campaign.resolve_topology("quadrant-flat")
    by_path = campaign.resolve_topology(str(FIXTURES / "topology" / "quadrant-flat"))
    assert by_name is not None and by_path is not None
    assert (
        by_name.sockets
        == by_path.sockets
        == discover(FIXTURES / "topology" / "quadrant-flat").sockets
    )
    assert campaign.resolve_topology(None) is None


# --- R-2 (F16): the dry run resolves what exists, and says what does not --------------------------


def test_dry_run_resolves_the_build_and_the_model_when_they_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from test_native_engines import _store_build, _store_model

    from bench.config import load_engine

    monkeypatch.setenv("BENCH_BUILD_ROOT", str(tmp_path / "builds"))
    monkeypatch.setenv("BENCH_MODEL_ROOT", str(tmp_path / "models"))
    cell = "llamacpp_llama-3.2-1b_q8_hbm-1s_smoke-32x8"
    other = "llamacpp_llama-3.1-8b_q8_ddr-1s_decode-128x128"
    args = ["campaign", "pilot", "--topology", "quadrant-flat", "--dry-run"]
    args += ["--results-root", str(tmp_path / "r"), "--only", cell, other]

    assert main(args) == 0
    out = capsys.readouterr().out
    assert out.count("# note: model artifact not found, placeholder kept") == 2
    assert out.count("# note: build of 'llamacpp' not found in the build store") == 2
    assert "<build:llamacpp/" in out and "--model '<model-artifact>'" in out

    builds = _store_build(load_engine("llamacpp"), ["llamacpp_driver"])
    model = _store_model("llamacpp", "q8", "m.gguf")
    assert main(args) == 0
    out = capsys.readouterr().out
    block = out.split(f"# {cell}\n", 1)[1].split(f"# {other}\n", 1)[0]
    assert str(builds / "bin" / "llamacpp_driver") in block and "<build:" not in block
    assert f"# model: {model}" in block and f"--model {model}" in block
    assert "# note:" not in block
    rest = out.split(f"# {other}\n", 1)[1]  # the 8B model is still not prepared
    assert "# note: model artifact not found" in rest and "--model '<model-artifact>'" in rest
    assert "<build:" not in rest and "# note: build" not in rest
    # said once: the run directory and the control pipe never exist before a run
    assert out.count("are placeholders: the run directory and the control pipe") == 1
    assert "'<results>/" in out and "<control-pipe>" in out
