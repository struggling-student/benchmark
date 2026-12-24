"""The `bench` command line."""

from __future__ import annotations

import csv
import dataclasses
import json
import logging
import os
import sys
from pathlib import Path

import pytest
import yaml

from bench import cli
from bench.cli import build_parser, main
from bench.config import REPO_ROOT, load_campaign
from bench.logging import LOG_LEVEL_ENV_VAR
from bench.placement import PlacementError, resolve
from bench.sitepaths import expand
from bench.topology import virtual


def _site_path(text: str, run_dir: Path) -> Path:
    """A `run.yaml` path with its `${NAME}` site roots expanded (bench.sitepaths), resolved."""
    roots = {
        **os.environ,
        "RUN_DIR": run_dir,
        "RESULTS_ROOT": run_dir.parent.parent,
        "REPO": REPO_ROOT,
        "HOME": Path.home(),
    }
    return Path(os.path.realpath(expand(text, roots)))


RUN = [
    "run",
    "--engine",
    "fake",
    "--model",
    "llama-3.2-1b",
    "--checkpoint",
    "fp32",
    "--placement",
    "ddr-1s",
    "--workload",
    "smoke",
]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same result on any machine: a 4-core virtual node, no inherited fake-engine settings."""
    monkeypatch.setattr(cli, "discover", lambda: virtual(1, 4))
    for name in list(__import__("os").environ):
        if name.startswith("BENCH_FAKE_"):
            monkeypatch.delenv(name)


def _run_dirs(root: Path) -> list[Path]:
    return sorted(p for p in (root / "adhoc").iterdir() if p.is_dir())


def _index(root: Path, campaign: str = "adhoc") -> list[dict[str, str]]:
    with open(root / campaign / "index.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# --- logging flag ---------------------------------------------------------------------------------


def test_log_level_flag_defaults_to_none() -> None:
    assert build_parser().parse_args(["plan", "pilot"]).log_level is None


def test_log_level_flag_must_precede_subcommand_and_is_validated() -> None:
    assert build_parser().parse_args(["--log-level", "DEBUG", "plan", "pilot"]).log_level == "DEBUG"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["plan", "--log-level", "DEBUG", "pilot"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--log-level", "LOUD", "plan", "pilot"])


def test_main_configures_the_bench_logger_from_the_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(LOG_LEVEL_ENV_VAR, raising=False)
    assert main(["--log-level", "DEBUG", "plan", "pilot"]) == 0
    assert logging.getLogger("bench").level == logging.DEBUG
    capsys.readouterr()


def test_cli_logger_stays_in_the_bench_hierarchy() -> None:
    # `python -m bench.cli` makes this module's __name__ "__main__", outside the `bench` logger tree
    # that configure_logging() sets up; cli.py binds the explicit name "bench.cli" instead.
    assert cli.logger.name == "bench.cli"


# --- not implemented yet --------------------------------------------------------------------------


def test_no_subcommand_is_a_stub_any_more() -> None:
    # WP-6.1 implemented the last one (`campaign`); the stub mechanism stays for later additions
    assert cli.NOT_IMPLEMENTED == {}
    args = build_parser().parse_args(["campaign", "pilot", "--list-cells"])
    assert args.handler is cli._cmd_campaign and args.list_cells is True


# --- plan -----------------------------------------------------------------------------------------


def test_plan_pilot_prints_24_cells(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", "pilot"]) == 0
    out = capsys.readouterr().out.splitlines()
    cells = [line for line in out if "engine=" in line]
    assert len(cells) == 24 and "24 cells in campaign 'pilot'" in "\n".join(out)
    first = cells[0]
    for field in (
        "engine=",
        "model=",
        "checkpoint=",
        "placement=",
        "shape=",
        "context_cap=",
        "amx_expected=",
    ):
        assert field in first
    assert any("amx_expected=prefill" in line for line in cells)
    assert any("amx_expected=none" in line for line in cells)
    assert all("status=run" in line and "est_s=" in line for line in cells)
    text = "\n".join(out)
    assert "cells to run: 24; skipped (capacity): 0" in text
    assert "estimate (±35%)" in text and "node-hours" in text


@pytest.mark.parametrize(
    ("campaign", "cells", "skipped"), [("core", 288, 0), ("full", 1440, 9), ("full-snc4", 1440, 9)]
)
def test_plan_core_and_full_print_cells_skips_and_totals(
    campaign: str, cells: int, skipped: int, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["plan", campaign]) == 0
    out = capsys.readouterr().out
    assert f"{cells} cells in campaign {campaign!r}" in out
    assert f"cells to run: {cells - skipped}; skipped (capacity): {skipped}" in out
    assert out.count("status=skip") == skipped
    if skipped:
        assert "skipped cells (9):" in out
        assert "skip: capacity: needs" in out and "HBM budget 56.0 GiB per socket" in out
    assert "estimate (±35%)" in out


def test_plan_json_is_machine_readable(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", "pilot", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["totals"]["cells"] == 24 and data["totals"]["label"] == "estimate (±35%)"
    assert data["cells"][0]["status"] == "run" and data["cells"][0]["time"]["total_s"] > 0
    assert data["rate_sources"]["load"].startswith("assumption")


def test_plan_rejects_a_campaign_with_the_fake_engine(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = yaml.safe_load((Path(__file__).parents[1] / "configs/campaigns/pilot.yaml").read_text())
    raw["key"] = "fake-campaign"
    raw["matrix"] = [
        {
            "engines": ["fake"],
            "models": ["llama-3.2-1b"],
            "checkpoints": ["fp32"],
            "placements": ["ddr-1s"],
            "suites": [{"suite": "smoke"}],
        }
    ]
    path = tmp_path / "fake-campaign.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert main(["plan", str(path)]) == 2
    assert "ADR-022" in capsys.readouterr().err


def test_plan_with_topology_uses_the_machine_budget(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("bench.topology.discover", lambda: virtual(1, 4))
    assert main(["plan", "pilot", "--topology"]) == 0
    captured = capsys.readouterr()
    assert "capacity from topology (virtual) MemTotal" in captured.out
    assert "status=unverified" in captured.out and "cells to run: 24" in captured.out
    assert "capacity not verified" in captured.err


def test_plan_accepts_a_path_and_rejects_an_unknown_campaign(
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = Path(__file__).parents[1] / "configs" / "campaigns" / "pilot.yaml"
    assert main(["plan", str(path)]) == 0
    capsys.readouterr()
    assert main(["plan", "nope"]) == 2
    assert "file not found" in capsys.readouterr().err


# --- check ----------------------------------------------------------------------------------------


def test_check_configs_passes_on_the_shipped_configs(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", "--configs"]) == 0
    out = capsys.readouterr().out
    assert "0 error(s)" in out and "campaign pilot: 24 cells expand" in out
    assert "0 legacy v2 files skipped" in out  # the v2 files were removed in WP-3.5
    assert "0 warning(s)" in out  # every shipped model has a resolved revision since 2026-12-01


def test_check_configs_reports_a_broken_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "repo"
    for kind_dir in ("campaigns", "engines", "models", "placements", "workloads"):
        (root / "configs" / kind_dir).mkdir(parents=True)
    (root / "configs" / "placements" / "bad.yaml").write_text("kind: placement\n", encoding="utf-8")
    monkeypatch.setattr(cli, "REPO_ROOT", root)
    from bench import config

    monkeypatch.setattr(config, "REPO_ROOT", root)
    assert main(["check", "--configs"]) == 1
    assert "error:" in capsys.readouterr().out


def test_check_topology_prints_the_snapshot_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", "--topology"]) == 0
    snapshot = json.loads(capsys.readouterr().out)
    assert snapshot["schema"] == "bench.topology/1" and snapshot["source"] == "virtual"


def test_check_without_flags_does_both(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check"]) == 0
    out = capsys.readouterr().out
    assert '"schema": "bench.topology/1"' in out and "0 error(s)" in out


# --- run ------------------------------------------------------------------------------------------


def test_run_fake_writes_a_valid_run_per_shape(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*RUN, "--results-root", str(tmp_path)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in out] == ["valid", "valid"]  # smoke has two shapes
    dirs = _run_dirs(tmp_path)
    assert [d.name.split("_")[4].split("-", 1)[1] for d in dirs] == ["128x16", "32x8"]
    for directory in dirs:
        summary = json.loads((directory / "summary.json").read_text())
        assert summary["status"] == "valid" and summary["checks"]["trace_valid"]["result"] == "pass"
        record = yaml.safe_load((directory / "run.yaml").read_text())
        assert record["campaign"] is None and record["protocol"]["prewarm_seconds"] == 0
        assert record["placement"]["resolved"]["treatment"] == "ddr-1s"
        # natural-v1 is built (ADR-023): the fake engine reads the committed manifest; the
        # synthetic fallback is covered in tests/test_workloads.py
        manifest = record["workload"]["manifest"]
        assert manifest["synthetic"] is False and "/natural-v1/" in manifest["path"]
        shape = directory.name.split("_")[4].split("-", 1)[1]
        assert manifest["path"].startswith("${REPO}/")  # site root as a token (follow-up (a))
        source = json.loads(_site_path(manifest["path"], directory).read_text())
        assert manifest["prompt_sha256"] == source["lengths"][shape.split("x")[0]]
    assert len(_index(tmp_path)) == 2


def test_run_yaml_writes_site_roots_as_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Follow-up (a): no checkout, home, results, cache or Hugging Face path in run.yaml."""
    cache, hub, results = tmp_path / "cache", tmp_path / "hub", tmp_path / "results"
    monkeypatch.setenv("BENCH_CACHE", str(cache))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    assert main([*RUN, "--shape", "32x8", "--results-root", str(results)]) == 0
    capsys.readouterr()
    (directory,) = _run_dirs(results)
    text = (directory / "run.yaml").read_text()
    for private in {str(REPO_ROOT), str(Path.home()), str(tmp_path), os.path.realpath(tmp_path)}:
        assert private not in text, private
    record = yaml.safe_load(text)
    tokens = record["environment"]["path_tokens"]
    assert {"REPO", "RUN_DIR", "HF_HUB_CACHE"} <= set(tokens) and tokens == sorted(tokens)
    assert record["environment"]["variables"]["HF_HUB_CACHE"] == "${HF_HUB_CACHE}"
    assert "BENCH_CACHE" in record["environment"]["redacted"]
    assert record["command"]["cwd"] == "${REPO}"
    assert any(arg.startswith("${RUN_DIR}/") for arg in record["command"]["argv"])
    # the driver's own self-report is kept byte-exact (results-format §7.1)
    assert str(REPO_ROOT) in (directory / "engine" / "driver.json").read_text()


def test_running_twice_gives_two_run_ids_and_two_index_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*RUN, "--shape", "32x8", "--results-root", str(tmp_path)]
    assert main(args) == 0 and main(args) == 0
    capsys.readouterr()
    rows = _index(tmp_path)
    assert len(rows) == 2 and rows[0]["run_id"] != rows[1]["run_id"]
    assert len(_run_dirs(tmp_path)) == 2


def test_run_takes_the_protocol_from_a_campaign_and_files_under_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The fake test campaign's protocol (0 s prewarm) under the key `pilot`: since R-2 (F5) the
    # protocol cannot be overridden next to --protocol-from, and pilot's prewarm is 30 s.
    # The run is filed under the loaded campaign's key, so the stand-in carries pilot's key.
    fake = load_campaign(Path(__file__).parent / "fixtures" / "campaign" / "fake.yaml")
    fake = dataclasses.replace(fake, key="pilot")
    monkeypatch.setattr(cli, "load_campaign", lambda name: fake)
    args = [*RUN, "--shape", "32x8", "--protocol-from", "pilot", "--results-root", str(tmp_path)]
    assert main(args) == 0
    capsys.readouterr()
    (directory,) = [p for p in (tmp_path / "pilot").iterdir() if p.is_dir()]
    record = yaml.safe_load((directory / "run.yaml").read_text())
    assert record["campaign"] == "pilot"
    assert record["protocol"] == {**fake.protocol.to_dict(), "placement_threshold": None}
    assert record["protocol"]["cv_threshold"] == 0.5  # from the campaign
    assert _index(tmp_path, "pilot")[0]["campaign"] == "pilot"


def test_protocol_from_a_path_files_under_the_campaign_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Follow-up (b): a path to the campaign file names the directory by the campaign's key, as
    `bench campaign PATH` does; before, `Path(root) / "/abs/fake.yaml"` left the results root."""
    path = Path(__file__).parent / "fixtures" / "campaign" / "fake.yaml"
    results = tmp_path / "results"
    args = [*RUN, "--shape", "32x8", "--protocol-from", str(path), "--results-root", str(results)]
    assert main(args) == 0
    capsys.readouterr()
    assert [p.name for p in results.iterdir()] == ["fake"]
    (directory,) = [p for p in (results / "fake").iterdir() if p.is_dir()]
    assert yaml.safe_load((directory / "run.yaml").read_text())["campaign"] == "fake"
    assert _index(results, "fake")[0]["campaign"] == "fake"


@pytest.mark.parametrize(
    "override",
    [["--warmup", "2"], ["--measured", "3"], ["--prewarm-seconds", "0.05"]],
)
def test_protocol_overrides_are_refused_with_protocol_from(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], override: list[str]
) -> None:
    args = [*RUN, "--shape", "32x8", "--protocol-from", "pilot", *override]
    assert main([*args, "--results-root", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert f"{override[0]} cannot be combined with --protocol-from" in err
    assert list(tmp_path.iterdir()) == []  # nothing filed into the campaign


def test_protocol_overrides_still_work_for_ad_hoc_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*RUN, "--shape", "32x8", "--warmup", "2", "--measured", "3"]
    assert main([*args, "--prewarm-seconds", "0.05", "--results-root", str(tmp_path)]) == 0
    capsys.readouterr()
    (directory,) = _run_dirs(tmp_path)
    protocol = yaml.safe_load((directory / "run.yaml").read_text())["protocol"]
    assert (protocol["warmup_requests"], protocol["measured_requests"]) == (2, 3)
    assert protocol["prewarm_seconds"] == 0.05


def test_run_with_a_failure_injected_exits_1_and_keeps_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("BENCH_FAKE_FAIL", "merged_item")
    assert main([*RUN, "--shape", "32x8", "--results-root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("invalid") and "merged_stream_items" in out
    (directory,) = _run_dirs(tmp_path)
    assert json.loads((directory / "summary.json").read_text())["status"] == "invalid"
    assert _index(tmp_path)[0]["status"] == "invalid"


def test_dry_run_prints_the_command_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "results"
    assert main([*RUN, "--dry-run", "--results-root", str(root)]) == 0
    captured = capsys.readouterr()
    assert "bench.engines.fake_driver" in captured.out and "--control-pipe" in captured.out
    assert "--threads 4" in captured.out and "PYTHONPATH=" in captured.out
    assert captured.out.count("# fake_llama-3.2-1b_fp32_ddr-1s_smoke-") == 2
    assert not root.exists() and list(tmp_path.iterdir()) == []


def test_hbm_placement_fails_cleanly_where_there_is_no_hbm(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(PlacementError) as expected:
        resolve("hbm", 1, 0, topology=virtual(1, 4), ranks="single")
    args = [part if part != "ddr-1s" else "hbm-1s" for part in RUN]
    assert main([*args, "--results-root", str(tmp_path / "results")]) == 2
    err = capsys.readouterr().err
    assert "placement hbm-1s cannot be resolved" in err and expected.value.reason in err
    assert not (tmp_path / "results").exists()  # nothing was written


def test_run_rejects_an_engine_without_an_adapter_yet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every family has an adapter by now (WP-3.x); a family whose module is missing still fails
    # cleanly. `None` in sys.modules makes the import raise ModuleNotFoundError.
    monkeypatch.setitem(sys.modules, "bench.engines.llamacpp", None)
    args = [part if part != "fake" else "llamacpp" for part in RUN]
    assert main([*args, "--results-root", str(tmp_path)]) == 2
    assert "no adapter yet" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_run_rejects_unknown_keys_and_shapes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*RUN, "--shape", "nope", "--results-root", str(tmp_path)]) == 2
    assert "no shape with id 'nope'" in capsys.readouterr().err
    assert main([*RUN[:2], "ghost", *RUN[3:], "--results-root", str(tmp_path)]) == 2
    assert "file not found" in capsys.readouterr().err


def test_run_with_a_manifest_file_uses_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "ids.json"
    manifest.write_text(json.dumps({"ids": list(range(1, 200))}), encoding="utf-8")
    assert (
        main(
            [
                *RUN,
                "--shape",
                "32x8",
                "--manifest",
                str(manifest),
                "--results-root",
                str(tmp_path / "r"),
            ]
        )
        == 0
    )
    capsys.readouterr()
    (directory,) = _run_dirs(tmp_path / "r")
    record = yaml.safe_load((directory / "run.yaml").read_text())
    assert record["workload"]["manifest"]["synthetic"] is False
    path = record["workload"]["manifest"]["path"]
    assert str(tmp_path) not in path and _site_path(path, directory) == Path(
        os.path.realpath(manifest)
    )
    from bench.store import file_sha256, prompt_sha256

    assert record["workload"]["manifest"]["file_sha256"] == file_sha256(manifest)
    assert record["workload"]["manifest"]["prompt_sha256"] == prompt_sha256(list(range(1, 33)))
