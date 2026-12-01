"""`bench publish`: a scrubbed copy of a campaign for git (ADR-019 amendment, Lucian 2026-12-01)."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import pytest

from bench.cli import main
from bench.config import REPO_ROOT
from bench.publish import PUBLISH_FILE, PublishError, publish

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
    "--shape",
    "32x8",
]


def _private(tmp_path: Path) -> set[str]:
    return {str(REPO_ROOT), str(Path.home()), str(tmp_path), os.path.realpath(tmp_path)}


def _all_text(directory: Path, skip: str = "blob.bin") -> str:
    """Every file's text (gzip decompressed), except the deliberate binary leftover."""
    parts = []
    for path in directory.rglob("*"):
        if path.is_file() and path.name != skip:
            data = path.read_bytes()
            raw = gzip.decompress(data) if path.suffix == ".gz" else data
            parts.append(raw.decode(errors="replace"))
    return "\n".join(parts)


@pytest.fixture
def campaign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> Path:
    """Two fake runs under `<root>/adhoc/`, plus the files only an engine or the kernel writes on
    the cluster: a model mapped from the cache in `numa_maps`, a log naming the checkout, and a
    binary file."""
    cache = tmp_path / "cache"
    monkeypatch.setenv("BENCH_CACHE", str(cache))
    root = tmp_path / "root"
    for _ in range(2):
        assert main([*RUN, "--results-root", str(root)]) == 0
    capsys.readouterr()
    source = root / "adhoc"
    run = sorted(p for p in source.iterdir() if p.is_dir())[0]
    maps = (
        f"7f00 default file={cache}/models/llama/model.gguf mapped=10 N0=10\n"
        "7f10 default file=/usr/lib/x86_64-linux-gnu/libc.so.6 mapped=3 N0=3\n"
        f"7f20 default file={REPO_ROOT}/.venv/lib/python3.12/site-packages/torch/lib/x.so N1=1\n"
    )
    (run / "placement").mkdir(exist_ok=True)
    (run / "placement" / "numa_maps-1.txt.gz").write_bytes(gzip.compress(maps.encode(), mtime=0))
    (run / "engine" / "engine.log").write_text(f"loading {run}/engine/x from {REPO_ROOT}\n")
    (run / "engine" / "blob.bin").write_bytes(b"\xff\xfe\x00" + str(cache).encode() + b"\x00")
    return source


def test_the_copy_has_no_site_path_and_the_source_is_unchanged(
    campaign: Path, tmp_path: Path
) -> None:
    before = {p: p.read_bytes() for p in campaign.rglob("*") if p.is_file()}
    assert str(REPO_ROOT) in (next(campaign.glob("*/engine/driver.json"))).read_text()
    out = tmp_path / "published"
    destination, report = publish(campaign, out, allow_leftovers=True)  # the blob is a leftover
    assert destination == out / "adhoc" and destination.is_dir()
    assert {p: p.read_bytes() for p in campaign.rglob("*") if p.is_file()} == before  # rule 4
    text = _all_text(destination)
    for private in _private(tmp_path):
        assert private not in text, private
    run = sorted(p for p in destination.iterdir() if p.is_dir())[0]
    maps = gzip.decompress((run / "placement" / "numa_maps-1.txt.gz").read_bytes()).decode()
    assert "file=${BENCH_CACHE}/models/llama/model.gguf" in maps
    assert "file=/usr/lib/x86_64-linux-gnu/libc.so.6" in maps  # system paths stay
    assert "${REPO}/.venv/lib" in maps
    log = (run / "engine" / "engine.log").read_text()
    assert log == "loading ${RUN_DIR}/engine/x from ${REPO}\n"
    driver = json.loads((run / "engine" / "driver.json").read_text())
    assert any(a.startswith("${RUN_DIR}/") for a in driver["argv"])
    assert any("${CONTROL_DIR}" in a for a in driver["argv"])
    # the binary file is copied as is and reported, never edited
    assert (run / "engine" / "blob.bin").read_bytes() == (
        campaign / run.name / "engine" / "blob.bin"
    ).read_bytes()
    assert [(x.path, x.line) for x in report.leftovers] == [(f"{run.name}/engine/blob.bin", None)]


def test_publish_json_records_tokens_hashes_and_no_path(campaign: Path, tmp_path: Path) -> None:
    destination, report = publish(campaign, tmp_path / "published", allow_leftovers=True)
    text = (destination / PUBLISH_FILE).read_text()
    for private in _private(tmp_path):
        assert private not in text
    record = json.loads(text)
    assert {"BENCH_CACHE", "CONTROL_DIR", "REPO", "RUN_DIR"} <= set(record["path_tokens"])
    assert record["files"]["scrubbed"] == len(record["scrubbed"]) > 0
    assert record["leftovers"] == {"allowed": True, "count": 1}
    for entry in record["scrubbed"]:
        source = (campaign / entry["path"]).read_bytes()
        assert entry["source_sha256"] == hashlib.sha256(source).hexdigest()
        copy = (destination / entry["path"]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(copy).hexdigest() != entry["source_sha256"]
        assert entry["replacements"] >= 1


def test_leftovers_block_the_copy_and_a_root_option_clears_them(
    campaign: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = sorted(p for p in campaign.iterdir() if p.is_dir())[0]
    (run / "engine" / "blob.bin").unlink()
    (run / "engine" / "site.log").write_text("weights at /lustre/proj/w.bin\n")
    out = tmp_path / "published"
    assert main(["publish", str(campaign), "--out", str(out)]) == 1
    err = capsys.readouterr().err
    assert f"leftover: {run.name}/engine/site.log:1: /lustre/proj/w.bin" in err
    assert not (out / "adhoc").exists() and list(out.iterdir()) == []  # nothing installed
    args = ["publish", str(campaign), "--out", str(out), "--root", "SITE_PROJECT=/lustre/proj"]
    assert main(args) == 0
    log = (out / "adhoc" / run.name / "engine" / "site.log").read_text()
    assert log == "weights at ${SITE_PROJECT}/w.bin\n"


def test_an_existing_destination_is_never_overwritten(campaign: Path, tmp_path: Path) -> None:
    out = tmp_path / "published"
    (out / "adhoc").mkdir(parents=True)
    with pytest.raises(PublishError, match="never overwritten"):
        publish(campaign, out, allow_leftovers=True)
    assert list((out / "adhoc").iterdir()) == []


def test_incomplete_runs_are_refused_unless_asked(campaign: Path, tmp_path: Path) -> None:
    run = sorted(p for p in campaign.iterdir() if p.is_dir())[1]
    (run / "summary.json").rename(tmp_path / "kept-summary.json")
    with pytest.raises(PublishError, match="no summary.json"):
        publish(campaign, tmp_path / "a", allow_leftovers=True)
    _, report = publish(campaign, tmp_path / "b", allow_leftovers=True, include_incomplete=True)
    assert report.incomplete == [run.name]


def test_a_dry_run_installs_nothing(campaign: Path, tmp_path: Path) -> None:
    out = tmp_path / "published"
    _, report = publish(campaign, out, dry_run=True)
    assert report.scrubbed and list(out.iterdir()) == []


@pytest.mark.parametrize("value", ["noequals", "lower=/x", "NAME=relative/x"])
def test_bad_root_options_are_refused(
    campaign: Path, tmp_path: Path, value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["publish", str(campaign), "--out", str(tmp_path / "o"), "--root", value]) == 2
    assert "--root" in capsys.readouterr().err


def test_local_runs_are_not_published(tmp_path: Path) -> None:
    with pytest.raises(PublishError, match="local runs"):
        publish(REPO_ROOT / "results" / "_local" / "adhoc", tmp_path, dry_run=True)
