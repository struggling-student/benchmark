"""The TinyLlama.c driver (WP-3.1, ADR-006) and the native timing core (`drivers/common`).

Builds both driver programs with `scripts/build-tinyllama.sh` from a TinyLlama.c tree at the pin
and runs them on a synthetic model made by TinyLlama.c's own `tests/support/fixtures.py`, with
`LLAMA_TOPOLOGY=virtual:SxT` and scalar kernels, through the real control pipe. The output is
checked with `bench.trace.validate_trace`, and the greedy tokens are compared with TinyLlama.c's
own `run`/`runq` on the same ids. Local runs prove function, never performance.

The TinyLlama.c tree is found, in order, at `$BENCH_TINYLLAMA_SOURCE`, at
`${BENCH_CACHE:-~/.cache/bench}/src/tinyllama-<pin[:12]>`, or exported read-only with
`git archive <pin>` from the clone named by `$BENCH_TINYLLAMA_REPO`. Without one of them (or
without cmake and a C compiler) the tests are skipped.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import random
import shutil
import struct
import subprocess
import tarfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from bench import config as c
from bench.store import ControlPipe, PipeLog, prompt_sha256
from bench.trace import read_jsonl, read_trace, validate_trace

REPO = Path(__file__).resolve().parents[2]
BUILD_SCRIPT = REPO / "scripts" / "build-tinyllama.sh"
ENGINE = c.load_engine("tinyllama")
PIN = ENGINE.pin.commit
assert PIN is not None
PROGRAMS = ENGINE.driver.programs  # {"fp32": "tinyllama_driver_fp32", "q8": "tinyllama_driver_q8"}
# Synthetic model: TinyLlama.c's two-socket test shape (fixtures.TP_CONFIG), 512 positions.
MODEL_CONFIG = (16, 32, 2, 4, 2, 128010, 512)
VOCAB = MODEL_CONFIG[5]
CHECKPOINT = {"fp32": "fp32.bin", "q8": "int8.bin"}
CLI = {"fp32": "run", "q8": "runq"}
BOS = 128000


def _tree() -> Path | None:
    explicit = os.environ.get("BENCH_TINYLLAMA_SOURCE")
    if explicit:
        return Path(explicit).expanduser()
    cache = Path(os.environ.get("BENCH_CACHE", Path.home() / ".cache" / "bench")).expanduser()
    candidate = cache / "src" / f"tinyllama-{PIN[:12]}"
    return candidate if (candidate / "CMakeLists.txt").is_file() else None


def _snapshot(tree: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(tree)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in tree.rglob("*")
        if p.is_file()
    }


@dataclass(frozen=True)
class Build:
    tree: Path
    out: Path
    models: Path

    def program(self, checkpoint: str) -> Path:
        return self.out / PROGRAMS[checkpoint]


@pytest.fixture(scope="session")
def tl_build(tmp_path_factory: pytest.TempPathFactory) -> Build:
    if shutil.which("cmake") is None or shutil.which("cc") is None:
        pytest.skip("cmake or a C compiler (cc) is not available")
    tree = _tree()
    if tree is None:
        repo = os.environ.get("BENCH_TINYLLAMA_REPO")
        if not repo:
            pytest.skip(
                "no TinyLlama.c tree: set BENCH_TINYLLAMA_SOURCE, export the pin to "
                f"$BENCH_CACHE/src/tinyllama-{PIN[:12]}, or set BENCH_TINYLLAMA_REPO to a clone"
            )
        tree = tmp_path_factory.mktemp("tinyllama-src")
        archive = subprocess.run(
            ["git", "-C", repo, "archive", PIN], capture_output=True, check=False, timeout=120
        )
        if archive.returncode:
            pytest.skip(f"git archive {PIN} failed in {repo}: {archive.stderr.decode()[:200]}")
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            tar.extractall(tree, filter="data")
    if not (tree / "src" / "core" / "runtime.h").is_file():
        pytest.skip(f"{tree} is not a TinyLlama.c tree")
    before = _snapshot(tree)
    out = tmp_path_factory.mktemp("tinyllama-build")
    result = subprocess.run(
        [
            str(BUILD_SCRIPT),
            "--source",
            str(tree),
            "--out",
            str(out),
            "--commit",
            PIN,
            "--with-engine-cli",
        ],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert _snapshot(tree) == before, "the build wrote into the TinyLlama.c tree"

    # The synthetic checkpoints and tokenizer, made by TinyLlama.c's own test fixtures (v3 headers).
    spec = importlib.util.spec_from_file_location(
        "tinyllama_fixtures", tree / "tests" / "support" / "fixtures.py"
    )
    assert spec is not None and spec.loader is not None
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    models = tmp_path_factory.mktemp("tinyllama-model")
    fixtures.create(models, shared=True, config=MODEL_CONFIG, gs=4)
    fixtures.upgrade_v3(models, config=MODEL_CONFIG, gs=4)
    return Build(tree=tree, out=out, models=models)


# --------------------------------------------------------------------------------------------------
# running the driver
# --------------------------------------------------------------------------------------------------

# Byte tokens of the synthetic tokenizer: id = byte + 3 ("A".."T" -> 68..87), so TinyLlama.c's
# `run` reads them back from plain text (fixtures.py: piece of id i is bytes([i - 3]) for
# 3 <= i < 259).
PROMPT_IDS = [BOS] + [68 + (i * 7) % 20 for i in range(47)]


def _engine_env(sockets: int = 1, threads: int = 4, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
    env.update(
        LLAMA_TOPOLOGY=f"virtual:{sockets}x{threads}",
        LLAMA_KERNELS="scalar",
        LLAMA_SOCKETS=str(sockets),
    )
    env.update(extra)
    return env


def _write_manifest(path: Path, ids: Sequence[int]) -> Path:
    path.write_text(
        json.dumps({"schema_version": "test", "nested": {"ids": "not these"}, "ids": list(ids)})
    )
    return path


@dataclass
class Run:
    code: int
    out: Path
    stderr: str
    pipe: PipeLog | None
    # contract 1.1, at `done n`: (driver still running, clock.json end) -- it waits for `bye`
    at_done: tuple[bool, Any] | None = None

    @property
    def driver(self) -> dict[str, Any]:
        return json.loads((self.out / "engine" / "driver.json").read_text())

    def requests(self) -> list[dict[str, Any]]:
        path = self.out / "requests.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _args(
    build: Build,
    tmp: Path,
    checkpoint: str = "fp32",
    *,
    ids: Sequence[int] = PROMPT_IDS,
    sha: str | None = None,
    overrides: Mapping[str, str] | None = None,
    extra: Sequence[str] = (),
) -> tuple[list[str], dict[str, str]]:
    manifest = _write_manifest(tmp / "manifest.json", ids)
    values = {
        "--run-id": "20261130T120000Z-tinyllama-test",
        "--model": str(build.models / CHECKPOINT[checkpoint]),
        "--manifest": str(manifest),
        "--manifest-sha256": sha or prompt_sha256(ids, 32),
        "--input-tokens": "32",
        "--output-tokens": "12",
        "--context-cap": "128",
        "--warmup-requests": "1",
        "--measured-requests": "3",
        "--prewarm-seconds": "0",
        "--perf-cycle": "mem,compute,none",
        "--threads": "4",
        "--output-dir": str(tmp / "run"),
    }
    values.update(overrides or {})
    argv = [str(build.program(checkpoint))]
    for name, value in values.items():
        argv += [name, value]
    return argv + list(extra), values


def _run(argv: list[str], out: Path, env: Mapping[str, str], *, control_pipe: bool = True) -> Run:
    log_dir = out.parent
    with open(log_dir / "stderr.log", "w") as stderr, open(log_dir / "stdout.log", "w") as stdout:
        if not control_pipe:
            code = subprocess.run(
                argv, env=dict(env), stdout=stdout, stderr=stderr, timeout=300
            ).returncode
            log = None
            at_done = None
        else:
            pipe = ControlPipe()
            try:
                process = subprocess.Popen(
                    argv + ["--control-pipe", str(pipe.directory)],
                    env=dict(env),
                    stdout=stdout,
                    stderr=stderr,
                )
                at_done = None

                def on_done(count: int) -> None:
                    nonlocal at_done
                    del count
                    clock = json.loads((out / "clock.json").read_text())
                    flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
                    at_done = (os.waitid(os.P_PID, process.pid, flags) is None, clock["end"])

                log = pipe.serve(process, on_done=on_done, timeout_s=300)
                code = process.wait(timeout=60)
            finally:
                pipe.close()
    stderr_text = (log_dir / "stderr.log").read_text()
    return Run(code=code, out=out, stderr=stderr_text, pipe=log, at_done=at_done)


def _driver(
    build: Build,
    tmp: Path,
    checkpoint: str = "fp32",
    *,
    env: Mapping[str, str] | None = None,
    control_pipe: bool = True,
    **kwargs: Any,
) -> Run:
    argv, values = _args(build, tmp, checkpoint, **kwargs)
    return _run(argv, Path(values["--output-dir"]), env or _engine_env(), control_pipe=control_pipe)


def _validate(
    run: Run, *, warmup: int = 1, measured: int = 3, ids: Sequence[int] = PROMPT_IDS
) -> list[Any]:
    trace = read_trace(run.out)
    return validate_trace(
        trace.requests,
        trace.markers,
        trace.clock,
        warmup_requests=warmup,
        measured_requests=measured,
        run_id="20261130T120000Z-tinyllama-test",
        manifest_sha256=prompt_sha256(ids, 32),
    )


# --------------------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------------------


def test_build_script_writes_both_programs_and_the_build_facts(tl_build: Build) -> None:
    for program in PROGRAMS.values():
        assert os.access(tl_build.out / program, os.X_OK)
    facts = json.loads((tl_build.out / "build-facts.json").read_text())
    assert {
        "commit",
        "compiler",
        "compiler_version",
        "flags",
        "isa",
        "openmp",
        "options",
        "warnings",
    } <= set(facts)
    assert facts["commit"] == PIN and facts["options"]["commit_source"] == "--commit"
    assert facts["openmp"] is False
    assert isinstance(facts["flags"], list) and "-O3" in facts["flags"]
    assert "-DNDEBUG" not in facts["flags"]  # TinyLlama.c's Release keeps asserts live
    assert facts["options"]["programs"] == PROGRAMS
    sources = facts["options"]["tinyllama_sources"]
    assert sources["engine"] == ["src/model/engine.c"] and "src/core/runtime.c" in sources["common"]
    assert sources["fp32"] == ["src/model/format_fp32.c"] and sources["int8"] == [
        "src/model/format_q8.c"
    ]
    assert all({"code", "message", "fields"} == set(w) for w in facts["warnings"])
    compiles = facts["options"]["driver_compile"]
    assert len(compiles["drivers/tinyllama_driver.c"]) == 2  # once per program
    assert len(compiles["drivers/common/bench.c"]) == 1
    if not facts["options"]["amx_compiled"]:
        assert any(w["code"] == "amx_not_compiled" for w in facts["warnings"])
    assert not any(w["code"] == "compiler_warnings" for w in facts["warnings"]), (
        "-Wall -Wextra not clean"
    )


def test_build_script_refuses_a_tree_that_is_not_tinyllama(tmp_path: Path) -> None:
    result = subprocess.run(
        [str(BUILD_SCRIPT), "--source", str(tmp_path), "--out", str(tmp_path / "out")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 2 and "not a TinyLlama.c tree" in result.stderr


# --------------------------------------------------------------------------------------------------
# the contract
# --------------------------------------------------------------------------------------------------


def _declares(build: Build, function: str) -> bool:
    return f"{function}(" in (build.tree / "src" / "kernels" / "kernels.h").read_text()


@pytest.mark.parametrize("checkpoint", ["fp32", "q8"])
def test_the_decode_weights_are_the_ones_in_use_after_a_fallback(
    tl_build: Build, tmp_path: Path, checkpoint: str
) -> None:
    """ADR-049: without AMX there is no packed copy, so the engine decodes from the rows. An engine
    from before the setting, and an FP32 engine, report null."""
    run = _driver(tl_build, tmp_path, checkpoint, env=_engine_env(LLAMA_Q8_DECODE="packed"))
    assert run.code == 0, run.stderr
    known = checkpoint == "q8" and _declares(tl_build, "k_q8_decode_name")
    assert run.driver["resolved"]["q8_decode"] == ("rows" if known else None)
    assert run.driver["resolved"]["llama_env"]["LLAMA_Q8_DECODE"] == "packed"


def test_a_bf16_cache_is_never_reported_as_f32(tl_build: Build, tmp_path: Path) -> None:
    run = _driver(tl_build, tmp_path, "q8", env=_engine_env(LLAMA_KV_DTYPE="bf16"))
    if _declares(tl_build, "kernels_kv_dtype_name"):
        assert run.code == 4 and "LLAMA_KV_DTYPE" in run.stderr  # it needs AMX and a placement
    else:
        assert run.code == 0, run.stderr
        assert run.driver["resolved"]["kv_dtype"] is None  # ignored by the engine: not claimed


@pytest.mark.parametrize("checkpoint", ["fp32", "q8"])
def test_driver_output_validates_through_the_control_pipe(
    tl_build: Build, tmp_path: Path, checkpoint: str
) -> None:
    run = _driver(tl_build, tmp_path, checkpoint)
    assert run.code == 0, run.stderr
    assert _validate(run) == []
    assert run.pipe is not None and run.pipe.ready == [0, 1, 2, 3] and run.pipe.done == 4
    assert not run.pipe.unexpected
    assert run.at_done == (True, None)  # alive and not torn down until `bye`
    assert not any("instead of 'bye'" in note for note in run.driver["notes"])
    requests = run.requests()
    assert [r["kind"] for r in requests] == ["warmup", "measured", "measured", "measured"]
    assert [r["perf_group"] for r in requests] == [None, "mem", "compute", "none"]
    assert all(len(r["token_ids"]) == 12 == len(r["t_token_ns"]) for r in requests)
    assert len({tuple(r["token_ids"]) for r in requests}) == 1, (
        "greedy output differs between requests"
    )
    assert all(0 <= t < VOCAB for r in requests for t in r["token_ids"])

    driver = run.driver
    assert driver["driver"] == {
        "name": PROGRAMS[checkpoint],
        "version": "1.0",
        "source": "drivers/tinyllama_driver.c",
        "contract": "1.2",
    }
    resolved = driver["resolved"]
    assert (
        resolved["threads"] == 4
        and resolved["context_cap"] == 128
        and resolved["kv_dtype"] == "f32"
    )
    assert resolved["prefill_batch"] >= 1 and resolved["vocab_size"] == VOCAB
    assert resolved["llama_env"]["LLAMA_TOPOLOGY"] == "virtual:1x4"
    assert resolved["llama_env"]["LLAMA_THREADS"] == "4"
    assert resolved["llama_env_set_by_driver"] == ["LLAMA_THREADS"]
    assert resolved["kernels"] == "scalar" and resolved["sockets"] == 1
    engine = driver["engine"]
    assert engine["commit"] == PIN and engine["engine_of"] == CLI[checkpoint]
    assert engine["precision"].startswith("fp32" if checkpoint == "fp32" else "int8")
    assert engine["kv"]["positions"] == 32 + 12 - 1
    assert driver["argv"][0].endswith(PROGRAMS[checkpoint])
    report = json.loads((run.out / "engine" / "placement_report.json").read_text())
    assert report["status"] == "completed" and report["schema_version"] == 2
    assert report["topology"]["sockets"][0]["classification"] == "virtual"
    assert report["kv"]["active_bytes"] == engine["kv"]["active_bytes"]


def test_markers_bracket_each_request_and_follow_the_prewarm(
    tl_build: Build, tmp_path: Path
) -> None:
    run = _driver(tl_build, tmp_path, overrides={"--prewarm-seconds": "0.3"})
    assert run.code == 0, run.stderr
    assert _validate(run) == []
    markers = read_trace(run.out).markers
    process = {m["name"]: m["t_ns"] for m in markers if m["request_index"] is None}
    assert list(process) == ["load_start", "load_end", "prewarm_start", "prewarm_end"]
    assert process["prewarm_end"] - process["prewarm_start"] >= 300_000_000
    prewarm = run.driver["resolved"]["prewarm"]
    assert (
        prewarm["passes"] >= 1
        and prewarm["tokens_per_pass"] == 32
        and prewarm["seconds_spent"] >= 0.3
    )
    for request in run.requests():
        index = request["request_index"]
        mine = {m["name"]: m["t_ns"] for m in markers if m["request_index"] == index}
        assert mine["prefill_start"] == request["t_submit_ns"]
        assert mine["first_token"] == request["t_first_token_ns"] == request["t_token_ns"][0]
        assert mine["decode_end"] == request["t_done_ns"] == request["t_token_ns"][-1]
        assert mine["request_start"] <= request["t_submit_ns"]


def test_zero_prewarm_still_writes_both_markers_and_no_pipe_is_fine(
    tl_build: Build, tmp_path: Path
) -> None:
    run = _driver(tl_build, tmp_path, control_pipe=False)
    assert run.code == 0, run.stderr
    assert _validate(run) == []
    assert run.driver["resolved"]["prewarm"]["passes"] == 0
    names = [m["name"] for m in read_trace(run.out).markers]
    assert names[:4] == ["load_start", "load_end", "prewarm_start", "prewarm_end"]


def test_prefill_batch_option_sets_the_engine_batch(tl_build: Build, tmp_path: Path) -> None:
    run = _driver(tl_build, tmp_path, extra=["--prefill-batch", "8"])
    assert run.code == 0, run.stderr
    resolved = run.driver["resolved"]
    assert resolved["prefill_batch"] == 8 and resolved["prefill_batch_requested"] == 8
    assert resolved["llama_env"]["LLAMA_PREFILL_BATCH"] == "8"


# --------------------------------------------------------------------------------------------------
# greedy agreement with TinyLlama.c's own CLI
# --------------------------------------------------------------------------------------------------


def _cli_tokens(
    build: Build, tmp: Path, checkpoint: str, env: Mapping[str, str], count: int
) -> dict[str, list[int]]:
    """TinyLlama.c's own `run`/`runq` on the same ids: the prompt goes in as text whose bytes the
    synthetic tokenizer maps back to exactly PROMPT_IDS (the CLI has no token-ID input,
    docs/requests/tinyllama.md R-4); LLAMA_TOKENS_OUT gives back the prompt ids it forwarded and
    every id it sampled (greedy: -t 0)."""
    text = bytes(i - 3 for i in PROMPT_IDS[1:32]).decode("ascii")
    (tmp / "prompt.txt").write_text(text)
    tokens = tmp / "cli-tokens.json"
    result = subprocess.run(
        [
            str(build.out / CLI[checkpoint]),
            str(build.models / CHECKPOINT[checkpoint]),
            "-z",
            str(build.models / "tokenizer.bin"),
            "-t",
            "0",
            "--prompt-file",
            str(tmp / "prompt.txt"),
            "--generation-length",
            str(count),
            "--context-length",
            "128",
            "--no-text",
            "--log-level",
            "error",
        ],
        env={**env, "LLAMA_TOKENS_OUT": str(tokens)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(tokens.read_text())


@pytest.mark.parametrize("checkpoint", ["fp32", "q8"])
@pytest.mark.parametrize(
    "layout",
    [
        {"sockets": 1, "threads": 4},
        {"sockets": 2, "threads": 2},
        {"sockets": 1, "threads": 4, "LLAMA_PREFILL_GEMM": "on", "LLAMA_PREFILL_BATCH": "8"},
    ],
    ids=["1x4", "2x2", "1x4-gemm-b8"],
)
def test_greedy_tokens_equal_tinyllama_cli(
    tl_build: Build, tmp_path: Path, checkpoint: str, layout: dict[str, Any]
) -> None:
    layout = dict(layout)
    env = _engine_env(layout.pop("sockets"), layout.pop("threads"), **layout)
    threads = env["LLAMA_TOPOLOGY"].rsplit("x", 1)[1]
    run = _driver(tl_build, tmp_path, checkpoint, env=env, overrides={"--threads": threads})
    assert run.code == 0, run.stderr
    assert _validate(run) == []
    driver_tokens = run.requests()[-1]["token_ids"]
    cli = _cli_tokens(tl_build, tmp_path, checkpoint, {**env, "LLAMA_THREADS": threads}, 12)
    assert cli["prompt"] == PROMPT_IDS[:32]
    # The CLI stops at EOS/EOT/EOM (the stop id is the last one it sampled); the driver ignores
    # them (README §2), so the CLI's tokens are a prefix of the driver's.
    assert cli["generated"] == driver_tokens[: len(cli["generated"])]
    assert len(cli["generated"]) >= 1


def _adapter_threads(sockets: int, cores: int) -> str:
    """`--threads` exactly as the TinyLlama.c adapter computes it for a `ddr` placement on the
    harness's own virtual topology (the twin of LLAMA_TOPOLOGY=virtual:SxT), never hand-written."""
    from datetime import datetime, timezone

    from bench.engines import tinyllama
    from bench.engines.base import CellPlan, RunPaths
    from bench.placement import resolve
    from bench.topology import virtual

    engine = tinyllama.ENGINE(ENGINE)
    model, suite = c.load_model("llama-3.2-1b"), c.load_workload("smoke")
    shape = suite.shape("32x8")
    cell = c.Cell("tinyllama", model.key, "fp32", f"ddr-{sockets}s", suite.key, shape.id, 32, 8)
    plan = CellPlan(
        cell=cell,
        run_id=cell.run_id(datetime(2026, 11, 30, tzinfo=timezone.utc)),
        engine=ENGINE,
        model=model,
        shape=shape,
        protocol=c.Protocol(),
        manifest_sha256="ab" * 32,
    )
    placement = resolve("ddr", sockets, topology=virtual(sockets, cores), ranks=engine.rank_mode)
    argv = engine.driver_arguments(plan, placement, RunPaths.placeholder(plan.run_id))
    return argv[argv.index("--threads") + 1]


def test_two_socket_threads_from_the_adapter_are_the_team_size_per_socket(
    tl_build: Build, tmp_path: Path
) -> None:
    """F1: with two sockets of 2 CPUs the adapter passes 2, and TinyLlama.c starts two teams of 2
    (LLAMA_THREADS is per socket at the pin); the old union count (4) would start teams of 4."""
    threads = _adapter_threads(2, 2)
    assert threads == "2"
    run = _driver(tl_build, tmp_path, env=_engine_env(2, 2), overrides={"--threads": threads})
    assert run.code == 0, run.stderr
    assert _validate(run) == []
    resolved = run.driver["resolved"]
    assert resolved["sockets"] == 2 and resolved["threads"] == 2
    assert resolved["llama_env"]["LLAMA_THREADS"] == "2"
    assert not any("threads per team" in n or "different sizes" in n for n in run.driver["notes"])


# --------------------------------------------------------------------------------------------------
# refusals and exit codes
# --------------------------------------------------------------------------------------------------


def _assert_files_kept(run: Run) -> None:
    clock = json.loads((run.out / "clock.json").read_text())
    assert (
        clock["end"] is not None and clock["end"]["monotonic_ns"] >= clock["start"]["monotonic_ns"]
    )
    assert run.driver["schema_version"] == "1.0"


def test_prompt_hash_mismatch_exits_3_before_loading(tl_build: Build, tmp_path: Path) -> None:
    run = _driver(tl_build, tmp_path, sha="0" * 64, control_pipe=False)
    assert run.code == 3
    assert "manifest sha256 mismatch" in run.stderr
    _assert_files_kept(run)
    assert not (run.out / "markers.jsonl").exists()  # refused before load_start
    assert run.requests() == []
    assert any("sha256 mismatch" in note for note in run.driver["notes"])


def test_a_hash_of_more_or_fewer_ids_is_refused(tl_build: Build, tmp_path: Path) -> None:
    run = _driver(tl_build, tmp_path, sha=prompt_sha256(PROMPT_IDS, 31), control_pipe=False)
    assert run.code == 3


@pytest.mark.parametrize(
    ("ids", "message"),
    [
        (PROMPT_IDS[:20], "fewer than --input-tokens"),
        ([BOS, *PROMPT_IDS[1:31], VOCAB], "outside the vocabulary"),
    ],
    ids=["prompt-longer-than-manifest", "id-outside-vocabulary"],
)
def test_input_errors_exit_3(tl_build: Build, tmp_path: Path, ids: list[int], message: str) -> None:
    sha = prompt_sha256(ids, min(32, len(ids)))
    run = _driver(tl_build, tmp_path, ids=ids, sha=sha, control_pipe=False)
    assert run.code == 3, run.stderr
    assert message in run.stderr
    _assert_files_kept(run)


@pytest.mark.parametrize(
    "text",
    [
        '{"ids": [128000, -1]}',
        '{"ids": [1.5]}',
        '{"ids": [1, 2',
        "[1, 2, 3]",
        '{"other": []}',
        '{"ids": [4294967296]}',
        '{"ids": "1 2 3"}',
    ],
)
def test_malformed_manifests_exit_3(tl_build: Build, tmp_path: Path, text: str) -> None:
    argv, values = _args(tl_build, tmp_path)
    (tmp_path / "manifest.json").write_text(text)
    run = _run(argv, Path(values["--output-dir"]), _engine_env(), control_pipe=False)
    assert run.code == 3, run.stderr


def test_unreadable_model_exits_3(tl_build: Build, tmp_path: Path) -> None:
    run = _driver(
        tl_build, tmp_path, overrides={"--model": str(tmp_path / "missing.bin")}, control_pipe=False
    )
    assert run.code == 3 and "model unreadable" in run.stderr


@pytest.mark.parametrize(
    ("overrides", "extra", "env"),
    [
        ({"--context-cap": "40"}, [], {}),  # 32 + 12 > 40
        ({"--perf-cycle": "mem,bogus"}, [], {}),
        ({"--manifest-sha256": "ABC"}, [], {}),
        ({"--output-tokens": "0"}, [], {}),
        ({}, ["--flash-attention", "on"], {}),  # no engine options in this driver
        ({}, [], {"LLAMA_THREADS": "3"}),  # conflicts with --threads 4
        ({}, [], {"LLAMA_PROFILE": "1"}),
    ],
    ids=[
        "over-cap",
        "perf-cycle",
        "sha-format",
        "zero-output",
        "unknown-option",
        "threads-conflict",
        "profile",
    ],
)
def test_usage_errors_exit_2(
    tl_build: Build,
    tmp_path: Path,
    overrides: dict[str, str],
    extra: list[str],
    env: dict[str, str],
) -> None:
    argv, values = _args(tl_build, tmp_path, overrides=overrides, extra=extra)
    run = _run(argv, Path(values["--output-dir"]), _engine_env(**env), control_pipe=False)
    assert run.code == 2, run.stderr


def test_engine_failure_exits_4_and_keeps_its_files(tl_build: Build, tmp_path: Path) -> None:
    # The checkpoint holds 512 positions; asking for more makes TinyLlama.c's load fail(), an
    # exit() inside the engine.
    run = _driver(tl_build, tmp_path, overrides={"--context-cap": "1024"}, control_pipe=False)
    assert run.code == 4, run.stderr
    _assert_files_kept(run)
    assert any("requested context exceeds checkpoint context" in n for n in run.driver["notes"])
    markers = read_jsonl(run.out / "markers.jsonl")
    assert [m["name"] for m in markers] == ["load_start"]
    report = json.loads((run.out / "engine" / "placement_report.json").read_text())
    assert report["status"] == "error" and "context" in report["error"]


@pytest.mark.parametrize(
    "answer", [b"go 7\n", b"nonsense\n", None], ids=["wrong-index", "wrong-line", "eof"]
)
def test_control_pipe_errors_exit_5(tl_build: Build, tmp_path: Path, answer: bytes | None) -> None:
    import errno
    import time

    argv, values = _args(tl_build, tmp_path)
    pipe = ControlPipe()
    try:
        process = subprocess.Popen(
            argv + ["--control-pipe", str(pipe.directory)],
            env=_engine_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        reader = os.open(pipe.to_harness, os.O_RDONLY | os.O_NONBLOCK)
        deadline = time.monotonic() + 60
        while True:
            try:
                writer = os.open(pipe.to_driver, os.O_WRONLY | os.O_NONBLOCK)
                break
            except OSError as exc:
                assert exc.errno == errno.ENXIO and time.monotonic() < deadline
                time.sleep(0.005)
        data = b""
        while b"\n" not in data:
            try:
                data += os.read(reader, 64)
            except BlockingIOError:
                time.sleep(0.002)
            assert time.monotonic() < deadline
        assert data == b"ready 0\n"
        if answer is None:
            os.close(writer)
        else:
            os.write(writer, answer)
        assert process.wait(timeout=60) == 5
        os.close(reader)
        if answer is not None:
            os.close(writer)
    finally:
        pipe.close()
    out = Path(values["--output-dir"])
    assert json.loads((out / "clock.json").read_text())["end"] is not None
    assert not (out / "requests.jsonl").exists()


@pytest.mark.parametrize(
    ("answer", "code"),
    [(None, 0), (b"nonsense\n", 5), (b"go 4\n", 5)],
    ids=["eof", "wrong-line", "go"],
)
def test_control_pipe_answer_after_done(
    tl_build: Build, tmp_path: Path, answer: bytes | None, code: int
) -> None:
    """Contract 1.1 (drivers/common/bench.c): after `done 4` the driver waits; end of file ends
    the wait normally (noted in driver.json), any line but `bye` is exit 5."""
    import errno
    import time

    argv, values = _args(tl_build, tmp_path)
    pipe = ControlPipe()
    try:
        process = subprocess.Popen(
            argv + ["--control-pipe", str(pipe.directory)],
            env=_engine_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        reader = os.open(pipe.to_harness, os.O_RDONLY | os.O_NONBLOCK)
        deadline = time.monotonic() + 120
        while True:
            try:
                writer = os.open(pipe.to_driver, os.O_WRONLY | os.O_NONBLOCK)
                break
            except OSError as exc:
                assert exc.errno == errno.ENXIO and time.monotonic() < deadline
                time.sleep(0.005)

        def line() -> bytes:
            data = b""
            while b"\n" not in data:
                try:
                    data += os.read(reader, 64)
                except BlockingIOError:
                    time.sleep(0.002)
                assert time.monotonic() < deadline
            return data

        for index in range(4):
            assert line() == f"ready {index}\n".encode()
            os.write(writer, f"go {index}\n".encode())
        assert line() == b"done 4\n"
        time.sleep(0.2)
        assert process.poll() is None  # waiting for `bye`
        if answer is None:
            os.close(writer)
        else:
            os.write(writer, answer)
        assert process.wait(timeout=60) == code
        os.close(reader)
        if answer is not None:
            os.close(writer)
    finally:
        pipe.close()
    out = Path(values["--output-dir"])
    notes = json.loads((out / "engine" / "driver.json").read_text())["notes"]
    assert any("instead of 'bye'" in note for note in notes) == (answer is None)
    assert any("expected 'bye'" in note for note in notes) == (code == 5)
    assert json.loads((out / "clock.json").read_text())["end"] is not None
    assert len(read_jsonl(out / "requests.jsonl")) == 4


# --------------------------------------------------------------------------------------------------
# drivers/common pieces, through bench_selftest
# --------------------------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def selftest(tl_build: Build) -> Path:
    build_dir = tl_build.out / "cmake-build"
    result = subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "bench_selftest"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "warning:" not in result.stdout + result.stderr
    return build_dir / "common" / "bench_selftest"


def _selftest(binary: Path, *args: str) -> str:
    result = subprocess.run(
        [str(binary), *args], capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize("size", [0, 1, 3, 55, 56, 63, 64, 65, 119, 120, 128, 4093, 100_003])
def test_sha256_matches_hashlib(selftest: Path, tmp_path: Path, size: int) -> None:
    data = random.Random(size).randbytes(size)
    (tmp_path / "data").write_bytes(data)
    assert (
        _selftest(selftest, "sha256", str(tmp_path / "data")).strip()
        == hashlib.sha256(data).hexdigest()
    )


def test_prompt_sha256_and_manifest_reader_match_python(selftest: Path) -> None:
    manifest = next(
        (REPO / "configs" / "workloads" / "manifests" / "natural-v1").glob("[0-9a-f]*.json")
    )
    ids = json.loads(manifest.read_text())["ids"]
    read = json.loads(_selftest(selftest, "manifest", str(manifest)))
    assert read["count"] == len(ids) and read["ids"] == ids
    for n in (1, 2, 32, 2048, len(ids)):
        assert _selftest(selftest, "prompt-sha256", str(manifest), str(n)).strip() == prompt_sha256(
            ids, n
        )
        assert prompt_sha256(ids, n) == hashlib.sha256(struct.pack(f"<{n}I", *ids[:n])).hexdigest()


@pytest.mark.parametrize(
    "text",
    [
        "plain",
        'quote " backslash \\ slash /',
        "tab\tnewline\ncarriage\rbell\x07",
        "é ü 漢字 😀",
        "\x7f",
    ],
)
def test_json_strings_round_trip(selftest: Path, text: str) -> None:
    assert json.loads(_selftest(selftest, "json-string", text)) == text


def test_json_writer_output_parses(selftest: Path) -> None:
    sample = json.loads(_selftest(selftest, "json-sample"))
    assert sample["empty_object"] == {} and sample["empty_array"] == []
    assert sample["values"][:4] == [-42, 2**64 - 1, 0.25, None]
    assert sample["nested"] == {"a": [{"b": 1}]}


def test_manifest_reader_skips_nested_ids_and_takes_the_top_level(
    selftest: Path, tmp_path: Path
) -> None:
    path = tmp_path / "m.json"
    path.write_text(
        '{"a": {"ids": [9]}, "s": "ids \\" [", "ids": [1, 2, 3], "z": [[], {}, null, true, -1.5e3]}'
    )
    assert json.loads(_selftest(selftest, "manifest", str(path)))["ids"] == [1, 2, 3]


def test_argmax_takes_the_first_maximum(selftest: Path) -> None:
    assert _selftest(selftest, "argmax", "1", "3", "3", "2").strip() == "1"
    assert _selftest(selftest, "argmax", "-5").strip() == "0"
    assert _selftest(selftest, "argmax", "-1", "-0.5", "-0.5").strip() == "1"


@pytest.mark.parametrize(
    "values",
    [["1", "nan", "3"], ["nan", "1"], ["2", "inf"], ["-inf", "0"], ["nan"], ["0", "1", "-nan"]],
)
def test_argmax_refuses_non_finite_logits(selftest: Path, values: list[str]) -> None:
    """F17: with strict > a NaN never wins, so it used to pass silently; now any NaN or infinite
    logit makes the argmax return -1 and the core fails the request."""
    assert _selftest(selftest, "argmax", *values).strip() == "-1"


def test_non_finite_logits_fail_the_request_with_exit_4(tl_build: Build, tmp_path: Path) -> None:
    """F17 end to end: the final RMS-norm weights of a copy of the synthetic fp32 checkpoint are
    NaN. With the shared classifier (`fixtures.create(shared=True)`) they are the last `dim` floats
    of the v3 file (`fixtures.py`: ... norms, FFN, final norm; the v0 tables are dropped), so
    attention stays finite (TinyLlama.c refuses NaN in its softmax itself) and only the logits are
    NaN. The core takes no token, notes how many logits were not finite and exits 4
    (drivers/README.md §5)."""
    dim = MODEL_CONFIG[0]
    source = (tl_build.models / CHECKPOINT["fp32"]).read_bytes()
    poisoned = tmp_path / "nan-final-norm.bin"
    poisoned.write_bytes(source[: -4 * dim] + struct.pack("<f", float("nan")) * dim)
    run = _driver(tl_build, tmp_path, overrides={"--model": str(poisoned)}, control_pipe=False)
    assert run.code == 4, run.stderr
    _assert_files_kept(run)
    assert any(
        f"{VOCAB} of {VOCAB} logits for token 0 are NaN or infinite" in note
        for note in run.driver["notes"]
    ), run.driver["notes"]
    assert run.requests() == []
