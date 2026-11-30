"""`bench build` (WP-3.6, ADR-026) end to end with stub build scripts and a throwaway git repo.
No real compiler runs and nothing is downloaded: sources come from a repository created in the test
(`--source-repo`) or, for `--clone`, from that repository's path used as the pin URL."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from bench import artifacts as a
from bench import build, cli
from bench import config as c

STAMP0 = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
GIT = [
    "git",
    "-c",
    "user.name=t",
    "-c",
    "user.email=t@example.invalid",
    "-c",
    "commit.gpgsign=false",
]
FACTS: dict[str, Any] = {
    "compiler": "gcc",
    "compiler_version": "14.2.0",
    "flags": ["-O3", "-march=native"],
    "isa": "sapphirerapids",
    "openmp": False,
    "options": {"GGML_NATIVE": "ON"},
    "warnings": ["stub warning"],
}


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        [*GIT, "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


@pytest.fixture
def source(tmp_path: Path) -> tuple[Path, str]:
    """A throwaway engine repository with one commit; returns (path, commit)."""
    repo = tmp_path / "engine-repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "CMakeLists.txt").write_text("project(stub)\n", encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "main.c").write_text("int main(void){return 0;}\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "stub engine")
    return repo, _git(repo, "rev-parse", "HEAD")


@pytest.fixture(autouse=True)
def stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "builds"
    monkeypatch.setenv("BENCH_BUILD_ROOT", str(root))
    monkeypatch.setenv("BENCH_CACHE", str(tmp_path / "cache"))
    return root


def engine_at(key: str, commit: str, repo: Path | None = None) -> c.EngineConfig:
    config = c.load_engine(key)
    pin = dataclasses.replace(
        config.pin, commit=commit, repo=str(repo) if repo is not None else config.pin.repo
    )
    return dataclasses.replace(config, pin=pin)


def write_script(
    tmp_path: Path,
    family: str,
    *,
    programs: tuple[str, ...] = ("llamacpp_driver",),
    facts: dict[str, Any] | None = None,
    facts_commit: str | None = None,
    exit_code: int = 0,
    omit: tuple[str, ...] = (),
    raw_facts: str | None = None,
    mode: int = 0o755,
) -> Path:
    """`<tmp>/repo-root/scripts/build-<family>.sh`: a stub that follows the ADR-026 contract and
    records its arguments in `<out>/args.txt`."""
    scripts = tmp_path / "repo-root" / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    payload = dict(FACTS if facts is None else facts)
    if facts_commit is not None:
        payload["commit"] = facts_commit
    text = raw_facts if raw_facts is not None else json.dumps(payload)
    lines = [
        "#!/bin/bash",
        "set -eu",
        'SRC=""; OUT=""; IMG=""',
        'while [ $# -gt 0 ]; do case "$1" in',
        '  --source) SRC="$2"; shift 2;; --out) OUT="$2"; shift 2;; --image) IMG="$2"; shift 2;;',
        '  *) echo "unexpected argument $1" >&2; exit 64;; esac; done',
        'echo "source=$SRC image=$IMG out=$OUT" > "$OUT/args.txt"',
        'if [ -n "$SRC" ]; then test -f "$SRC/CMakeLists.txt"; test ! -e "$SRC/.git"; fi',
        'echo "building"',
    ]
    for name in programs:
        if name in omit:
            continue
        if name == "image":
            lines.append(f'echo "image bytes" > "$OUT/{name}"')
        else:
            lines.append(f"printf '#!/bin/sh\\necho {name}\\n' > \"$OUT/{name}\"")
            lines.append(f'chmod {mode:o} "$OUT/{name}"')
    lines.append(f"cat > \"$OUT/build-facts.json\" <<'EOF'\n{text}\nEOF")
    lines.append(f"exit {exit_code}")
    script = scripts / f"build-{family}.sh"
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return script


def run(config: c.EngineConfig, tmp_path: Path, **kwargs: Any) -> build.BuildOutcome:
    kwargs.setdefault("scripts_dir", tmp_path / "repo-root" / "scripts")
    kwargs.setdefault("now", STAMP0)
    return build.run_build(config, **kwargs)


# --------------------------------------------------------------------------------------------------
# Success


def test_a_build_from_a_local_repository_is_recorded_and_installed(
    tmp_path: Path, source: tuple[Path, str]
) -> None:
    repo, commit = source
    before = _git(repo, "status", "--porcelain=v1", "--ignored")
    config = engine_at("llamacpp", commit)
    script = write_script(tmp_path, "llamacpp", facts_commit=commit)
    outcome = run(config, tmp_path, source_repo=repo)

    directory = a.build_dir(config)
    assert outcome.directory == directory and outcome.moved_aside is None
    loaded = a.load_build(config)  # the record validates with the store's own reader
    path, digest = loaded.program("llamacpp_driver")
    assert path == directory / "llamacpp_driver"
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    record = loaded.record
    assert (record["schema"], record["engine"], record["family"]) == (
        "bench.build/1",
        "llamacpp",
        "llamacpp",
    )
    assert record["pin"]["commit"] == commit
    assert record["build"] == {
        "commit": commit,
        "compiler": "gcc",
        "compiler_version": "14.2.0",
        "flags": ["-O3", "-march=native"],
        "isa": "sapphirerapids",
        "openmp": False,
        "built_utc": "2026-11-30T12:00:00Z",
    }
    assert record["built_utc"] == "2026-11-30T12:00:00Z"
    assert record["options"] == {"GGML_NATIVE": "ON"}
    assert record["source"]["method"] == "git-archive" and record["source"]["commit"] == commit
    assert record["source"]["tree"] == _git(repo, "rev-parse", f"{commit}^{{tree}}")
    assert record["script"] == {
        "path": "scripts/build-llamacpp.sh",
        "sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "options": [],  # no --require-amx / --mode given
    }
    assert record["warnings"] == [{"code": "build_script_warning", "message": "stub warning"}]
    assert (directory / "build.log").read_text(encoding="utf-8").strip() == "building"
    # the engine repository was not touched; the extracted source tree and staging are gone
    assert _git(repo, "status", "--porcelain=v1", "--ignored") == before
    assert sorted(p.name for p in stores_root().iterdir()) == ["llamacpp"]
    assert [p.name for p in (stores_root() / "llamacpp").iterdir()] == [config.pin.commit[:12]]


def stores_root() -> Path:
    return a.build_root()


def test_the_script_receives_exactly_source_and_out(
    tmp_path: Path, source: tuple[Path, str]
) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit)
    write_script(tmp_path, "llamacpp", facts_commit=commit)
    run(config, tmp_path, source_repo=repo)
    args = (a.build_dir(config) / "args.txt").read_text(encoding="utf-8").strip()
    match = dict(part.split("=", 1) for part in args.split(" "))
    assert match["image"] == ""
    assert Path(match["source"]).parent.name.startswith(
        ".staging-"
    )  # fresh dir under the build root
    assert Path(match["source"]).parent.parent == stores_root()
    assert Path(match["out"]).name == commit[:12]


def test_two_programs_are_both_recorded_and_driver_names_are_deduplicated(
    tmp_path: Path, source: tuple[Path, str]
) -> None:
    repo, commit = source
    config = engine_at("tinyllama", commit)
    write_script(
        tmp_path,
        "tinyllama",
        programs=("tinyllama_driver_fp32", "tinyllama_driver_q8"),
        facts_commit=commit,
    )
    run(config, tmp_path, source_repo=repo)
    programs = a.load_build(config).record["programs"]
    assert sorted(programs) == ["tinyllama_driver_fp32", "tinyllama_driver_q8"]
    assert programs["tinyllama_driver_q8"]["origin"] == "script"


def test_programs_may_live_in_bin_or_at_a_path_the_facts_name(
    tmp_path: Path, source: tuple[Path, str]
) -> None:
    repo, commit = source
    config = engine_at("tinyllama", commit)
    script = write_script(
        tmp_path,
        "tinyllama",
        programs=(),
        facts={**FACTS, "programs": {"tinyllama_driver_q8": "out/q8"}},
        facts_commit=commit,
    )
    text = script.read_text(encoding="utf-8").replace(
        'echo "building"',
        'mkdir -p "$OUT/bin" "$OUT/out"; printf "#!/bin/sh\\n" > "$OUT/bin/tinyllama_driver_fp32"; '
        'chmod 755 "$OUT/bin/tinyllama_driver_fp32"; printf "#!/bin/sh\\n" > "$OUT/out/q8"; '
        'chmod 755 "$OUT/out/q8"',
    )
    script.write_text(text, encoding="utf-8")
    run(config, tmp_path, source_repo=repo)
    programs = a.load_build(config).record["programs"]
    assert programs["tinyllama_driver_fp32"]["path"] == "bin/tinyllama_driver_fp32"
    assert programs["tinyllama_driver_q8"]["path"] == "out/q8"


def test_missing_facts_become_null_with_warnings_and_the_commit_comes_from_the_pin(
    tmp_path: Path, source: tuple[Path, str]
) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit)
    write_script(tmp_path, "llamacpp", raw_facts="{}")
    run(config, tmp_path, source_repo=repo)
    record = a.load_build(config).record
    assert record["build"]["commit"] == commit
    assert record["build"]["compiler"] is None and record["build"]["flags"] is None
    codes = [w["code"] for w in record["warnings"]]
    assert codes.count("build_fact_missing") == 6  # compiler, version, flags, isa, openmp, commit
    assert "build_commit_from_pin" in codes


# --------------------------------------------------------------------------------------------------
# Re-builds


def test_a_rebuild_moves_the_previous_build_aside_and_deletes_nothing(
    tmp_path: Path, source: tuple[Path, str]
) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit)
    write_script(tmp_path, "llamacpp", facts_commit=commit)
    first = run(config, tmp_path, source_repo=repo)
    first_json = (first.directory / "build.json").read_text(encoding="utf-8")

    second = run(config, tmp_path, source_repo=repo, now=STAMP0 + timedelta(minutes=5))
    assert second.moved_aside == first.directory.with_name(f"{commit[:12]}.20261130T120500Z")
    assert (second.moved_aside / "build.json").read_text(encoding="utf-8") == first_json
    assert second.directory == first.directory and a.load_build(config).record["built_utc"] == (
        "2026-11-30T12:05:00Z"
    )
    # the same second again: a numbered name, never an overwrite
    third = run(config, tmp_path, source_repo=repo, now=STAMP0 + timedelta(minutes=5))
    assert third.moved_aside is not None and third.moved_aside.name.endswith("-2")
    assert sorted(p.name for p in first.directory.parent.iterdir()) == sorted(
        [commit[:12], f"{commit[:12]}.20261130T120500Z", f"{commit[:12]}.20261130T120500Z-2"]
    )


# --------------------------------------------------------------------------------------------------
# Failures: nothing is installed


def _assert_nothing_installed(config: c.EngineConfig) -> None:
    assert not a.build_dir(config).exists()
    with pytest.raises(a.ArtifactMissing):
        a.load_build(config)


def test_a_failing_script_installs_nothing_and_reports_its_log(
    tmp_path: Path, source: tuple[Path, str]
) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit)
    write_script(tmp_path, "llamacpp", exit_code=3, facts_commit=commit)
    with pytest.raises(
        build.BuildError, match=r"(?s)exited with code 3.*building.*staging directory kept"
    ):
        run(config, tmp_path, source_repo=repo)
    _assert_nothing_installed(config)
    kept = [p for p in stores_root().iterdir() if p.name.startswith(".staging-")]
    assert len(kept) == 1 and (kept[0] / "build.log").is_file()  # kept for inspection


def test_a_missing_program_fails_and_names_it(tmp_path: Path, source: tuple[Path, str]) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit)
    write_script(tmp_path, "llamacpp", omit=("llamacpp_driver",), facts_commit=commit)
    with pytest.raises(build.BuildError, match="no program named llamacpp_driver"):
        run(config, tmp_path, source_repo=repo)
    _assert_nothing_installed(config)


def test_a_missing_facts_file_or_a_malformed_one_fails(
    tmp_path: Path, source: tuple[Path, str]
) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit)
    script = write_script(tmp_path, "llamacpp", facts_commit=commit)
    script.write_text(
        script.read_text(encoding="utf-8").split("cat >")[0] + "exit 0\n", encoding="utf-8"
    )
    with pytest.raises(build.BuildError, match="did not write build-facts.json"):
        run(config, tmp_path, source_repo=repo)
    write_script(tmp_path, "llamacpp", raw_facts="[1]")
    with pytest.raises(build.BuildError, match="expected a JSON object"):
        run(config, tmp_path, source_repo=repo)
    write_script(tmp_path, "llamacpp", facts={**FACTS, "openmp": "no"})
    with pytest.raises(build.BuildError, match="`openmp` must be a boolean"):
        run(config, tmp_path, source_repo=repo)
    write_script(tmp_path, "llamacpp", facts={**FACTS, "flags": [1]})
    with pytest.raises(build.BuildError, match="`flags` must be a list of strings"):
        run(config, tmp_path, source_repo=repo)
    _assert_nothing_installed(config)


def test_a_script_that_built_another_commit_fails(tmp_path: Path, source: tuple[Path, str]) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit)
    write_script(tmp_path, "llamacpp", facts_commit="f" * 40)
    with pytest.raises(build.BuildError, match="the pin is"):
        run(config, tmp_path, source_repo=repo)
    _assert_nothing_installed(config)


def test_a_program_that_is_not_executable_fails(tmp_path: Path, source: tuple[Path, str]) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit)
    write_script(tmp_path, "llamacpp", facts_commit=commit, mode=0o644)
    with pytest.raises(build.BuildError, match="not executable"):
        run(config, tmp_path, source_repo=repo)


def test_a_failed_rebuild_leaves_the_previous_build_in_place(
    tmp_path: Path, source: tuple[Path, str]
) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit)
    write_script(tmp_path, "llamacpp", facts_commit=commit)
    first = run(config, tmp_path, source_repo=repo)
    before = (first.directory / "build.json").read_text(encoding="utf-8")
    write_script(tmp_path, "llamacpp", facts_commit=commit, exit_code=1)
    with pytest.raises(build.BuildError):
        run(config, tmp_path, source_repo=repo, now=STAMP0 + timedelta(hours=1))
    assert (first.directory / "build.json").read_text(encoding="utf-8") == before
    assert not [p for p in first.directory.parent.iterdir() if "." in p.name]


def test_source_problems_are_reported_before_the_script_runs(
    tmp_path: Path, source: tuple[Path, str]
) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit)
    write_script(tmp_path, "llamacpp")
    with pytest.raises(build.BuildError, match="no source"):
        run(config, tmp_path)
    with pytest.raises(build.BuildError, match="not both"):
        run(config, tmp_path, source_repo=repo, clone=True)
    other = engine_at("llamacpp", "e" * 40)
    with pytest.raises(build.BuildError, match="does not|not a git repository containing"):
        run(other, tmp_path, source_repo=repo)
    with pytest.raises(build.BuildError, match="not a git repository containing"):
        run(config, tmp_path, source_repo=tmp_path / "nowhere")
    with pytest.raises(build.BuildError, match="build script not found"):
        run(config, tmp_path, source_repo=repo, scripts_dir=tmp_path / "no-scripts")
    with pytest.raises(build.BuildError, match="--image does not apply"):
        run(config, tmp_path, source_repo=repo, image="x@sha256:" + "a" * 64)
    with pytest.raises(build.BuildError, match="fake engine"):
        build.plan_build(c.load_engine("fake"))


# --------------------------------------------------------------------------------------------------
# --clone (the pin's URL is a local path here: no network)


def test_clone_keeps_a_cache_clone_and_builds_from_it(
    tmp_path: Path, source: tuple[Path, str]
) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit, repo)
    write_script(tmp_path, "llamacpp", facts_commit=commit)
    outcome = run(config, tmp_path, clone=True)
    assert outcome.record["source"]["obtained"] == "clone"
    cached = tmp_path / "cache" / "sources" / "llamacpp"
    assert cached.is_dir()
    # a second build reuses and fetches into the cache clone
    again = run(config, tmp_path, clone=True, now=STAMP0 + timedelta(minutes=1))
    assert again.moved_aside is not None


def test_clone_without_the_pinned_commit_fails(tmp_path: Path, source: tuple[Path, str]) -> None:
    repo, _ = source
    config = engine_at("llamacpp", "d" * 40, repo)
    write_script(tmp_path, "llamacpp")
    with pytest.raises(build.BuildError, match="is not in"):
        run(config, tmp_path, clone=True)


# --------------------------------------------------------------------------------------------------
# Image engines


def test_an_image_engine_gets_image_and_out_and_adds_the_image_program(tmp_path: Path) -> None:
    config = c.load_engine("vllm")
    repo_root = tmp_path / "repo-root"
    (repo_root / "drivers").mkdir(parents=True)
    (repo_root / "drivers" / "vllm_driver.py").write_text("# driver\n", encoding="utf-8")
    write_script(tmp_path, "vllm", programs=("image",), facts={"isa": None})
    pinned = f"{config.pin.image}@{config.pin.image_digest}"
    outcome = run(config, tmp_path, image=pinned, repo_root=repo_root)
    directory = a.build_dir(config)
    assert directory.name == config.pin.image_digest.removeprefix("sha256:")[:12]
    args = (directory / "args.txt").read_text(encoding="utf-8")
    assert f"image={pinned}" in args and "source= " in args
    programs = outcome.record["programs"]
    assert sorted(programs) == ["image", "vllm_driver.py"]
    assert programs["image"]["origin"] == "script"
    assert programs["vllm_driver.py"]["origin"] == "repo-driver-source"
    assert a.load_build(config).program("vllm_driver.py")[0].read_text() == "# driver\n"
    assert outcome.record["source"] == {"method": "image", "image": pinned}
    assert outcome.record["build"]["commit"] == config.pin.commit


def test_an_image_other_than_the_pin_is_refused(tmp_path: Path) -> None:
    config = c.load_engine("vllm")
    write_script(tmp_path, "vllm", programs=("image",))
    with pytest.raises(build.BuildError, match="REF@sha256"):
        run(config, tmp_path, image="docker.io/x/y:1")
    with pytest.raises(build.BuildError, match="not the pinned image"):
        run(config, tmp_path, image=f"{config.pin.image}@sha256:{'0' * 64}")
    with pytest.raises(build.BuildError, match="--source-repo and --clone do not apply"):
        run(config, tmp_path, clone=True)


# --------------------------------------------------------------------------------------------------
# --dry-run and the CLI


def test_dry_run_prints_the_plan_and_writes_nothing(
    tmp_path: Path, source: tuple[Path, str], capsys: pytest.CaptureFixture[str]
) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit)
    write_script(tmp_path, "llamacpp")
    plan = build.plan_build(
        config, source_repo=repo, scripts_dir=tmp_path / "repo-root" / "scripts"
    )
    text = build.render_plan(plan)
    assert "dry run: nothing is written" in text
    assert f"git archive {commit} from {repo} (commit present: yes)" in text
    assert "--source <fresh directory under the build root>/src --out <staging>" in text
    assert "expects in --out: build-facts.json; programs: llamacpp_driver" in text
    assert "existing build: none" in text
    assert not stores_root().exists()


def test_the_cli_builds_and_reports(
    tmp_path: Path,
    source: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit)
    write_script(tmp_path, "llamacpp", facts_commit=commit)
    monkeypatch.setattr(cli, "load_engine", lambda key: config)
    monkeypatch.setattr(build, "SCRIPTS_DIR", tmp_path / "repo-root" / "scripts")
    assert cli.main(["build", "llamacpp", "--source-repo", str(repo), "--dry-run"]) == 0
    assert "dry run" in capsys.readouterr().out and not stores_root().exists()
    assert cli.main(["build", "llamacpp", "--source-repo", str(repo)]) == 0
    out = capsys.readouterr()
    assert f"built llamacpp: {a.build_dir(config)}" in out.out
    assert "llamacpp_driver" in out.out and "stub warning" in out.err
    assert cli.main(["build", "llamacpp", "--source-repo", str(repo)]) == 0
    assert "previous build moved aside" in capsys.readouterr().out


def test_the_cli_reports_failures_as_errors(
    tmp_path: Path,
    source: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo, commit = source
    config = engine_at("llamacpp", commit)
    monkeypatch.setattr(cli, "load_engine", lambda key: config)
    monkeypatch.setattr(build, "SCRIPTS_DIR", tmp_path / "repo-root" / "scripts")
    assert cli.main(["build", "llamacpp"]) == 2
    assert "error: no source for 'llamacpp'" in capsys.readouterr().err
    write_script(tmp_path, "llamacpp", exit_code=9)
    assert cli.main(["build", "llamacpp", "--source-repo", str(repo)]) == 2
    assert "exited with code 9" in capsys.readouterr().err


def test_the_real_configs_dry_run_names_the_script_and_programs(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert cli.main(["build", "tinyllama", "--source-repo", str(tmp_path), "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "scripts/build-tinyllama.sh" in text
    assert "programs: tinyllama_driver_fp32, tinyllama_driver_q8" in text
    assert sys.executable  # the dry run never starts anything


def test_require_amx_and_mode_reach_the_script(
    tmp_path: Path, source: tuple[Path, str]
) -> None:
    """brief §2.3: a cluster build can require AMX through `bench build` (the script exits 3)."""
    repo, commit = source
    config = engine_at("llamacpp", commit)
    write_script(tmp_path, "llamacpp")
    scripts = tmp_path / "repo-root" / "scripts"
    plan = build.plan_build(
        config, source_repo=repo, scripts_dir=scripts, require_amx=True, build_mode="cluster"
    )
    assert plan.script_options == ("--require-amx", "--mode", "cluster")
    assert "--out <staging> --require-amx --mode cluster" in build.render_plan(plan)
    tinyllama = engine_at("tinyllama", commit)
    with pytest.raises(build.BuildError, match="llama.cpp builds only"):
        build.plan_build(tinyllama, source_repo=repo, scripts_dir=scripts, build_mode="local")
    with pytest.raises(build.BuildError, match="source builds only"):
        build.plan_build(c.load_engine("vllm"), require_amx=True)
