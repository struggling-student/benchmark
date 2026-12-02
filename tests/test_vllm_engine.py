"""The vLLM adapter, driver and build script (WP-3.3), without vLLM, an image or a cluster.

The driver (`drivers/vllm_driver.py`) runs as a subprocess against a fake `vllm` package written
into a temporary directory: it implements exactly the calls the driver makes (`AsyncEngineArgs`,
`AsyncLLM.from_engine_args` / `generate`, `TokensPrompt`, `SamplingParams`, `RequestOutputKind`)
with deterministic tokens. The adapter is tested with dry-run command dumps (golden files under
`tests/fixtures/engines/vllm/`; regenerate with `BENCH_UPDATE_GOLDEN=1`). Nothing here proves
anything about vLLM or about performance (brief §12 rule 2); `docs/engines/vllm.md` lists what is
verified and what is not.
"""

from __future__ import annotations

import argparse
import dataclasses
import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import types
from collections.abc import Iterator
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from bench import config as c
from bench.artifacts import BUILD_SCHEMA, build_dir
from bench.engines import vllm as vllm_adapter
from bench.engines.base import CellPlan, EngineError, RunPaths
from bench.engines.fake import synthetic_ids
from bench.engines.vllm import ENGINE, PatchMount
from bench.launch import Bind
from bench.placement import resolve
from bench.store import ControlPipe, prompt_sha256
from bench.topology import discover
from bench.trace import read_json, read_jsonl, validate_trace

REPO = Path(__file__).resolve().parents[1]
DRIVER = REPO / "drivers" / "vllm_driver.py"
BUILD_SCRIPT = REPO / "scripts" / "build-vllm.sh"
TOPOLOGIES = REPO / "tests" / "fixtures" / "topology"
GOLDEN = REPO / "tests" / "fixtures" / "engines" / "vllm"
FIXTURES = ("quadrant-flat", "snc4-flat")
PLACEMENTS = ("hbm-1s", "hbm-2s", "ddr-1s", "ddr-2s")
ENGINES = ("vllm", "vllm-hbm")
DIGEST = "b14c3a46a4b08852b32528643e070d57f3731cccb0fa33ef86d4f3b3f8ac36c4"
MANIFEST_SHA = "b4366dcc6a65c1201bc6499f3cf4ab71f2d6cf063e78bd139e4ec7e9a72033a5"

# --------------------------------------------------------------------------------------------------
# A fake `vllm` package (only what drivers/vllm_driver.py imports)
# --------------------------------------------------------------------------------------------------

FAKE_VLLM = {
    "vllm/__init__.py": """
        __version__ = "0.34.0+fake"
        from vllm.sampling_params import SamplingParams  # noqa: F401
    """,
    "vllm/sampling_params.py": """
        import enum

        class RequestOutputKind(enum.Enum):
            CUMULATIVE = 0
            DELTA = 1
            FINAL_ONLY = 2

        class SamplingParams:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
    """,
    "vllm/inputs/__init__.py": """
        class TokensPrompt(dict):
            def __init__(self, prompt_token_ids):
                super().__init__(prompt_token_ids=prompt_token_ids)
    """,
    "vllm/engine/__init__.py": "",
    "vllm/engine/arg_utils.py": """
        class AsyncEngineArgs:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
    """,
    "vllm/v1/__init__.py": "",
    "vllm/v1/engine/__init__.py": "",
    "vllm/v1/engine/async_llm.py": """
        import asyncio
        import json
        import os
        import time
        from types import SimpleNamespace as NS

        def _behaviors():
            return set(filter(None, os.environ.get("FAKE_VLLM", "").split(",")))

        class AsyncLLM:
            @classmethod
            def from_engine_args(cls, args):
                behaviors = _behaviors()
                if "loadfail" in behaviors:
                    raise RuntimeError("fake load failure")
                self = cls()
                tp = args.tensor_parallel_size
                gib = int(os.environ.get("VLLM_CPU_KVCACHE_SPACE", "0"))
                self.vllm_config = NS(
                    model_config=NS(
                        dtype="torch.float32" if args.dtype == "float32" else "torch.bfloat16",
                        max_model_len=args.max_model_len,
                    ),
                    cache_config=NS(
                        cache_dtype="auto",
                        block_size=32,
                        kv_cache_memory_bytes=gib * 2**30,
                        # "noprefixflag": an engine config whose flag cannot be read
                        **(
                            {}
                            if "noprefixflag" in behaviors
                            else {"enable_prefix_caching": args.enable_prefix_caching}
                        ),
                    ),
                    scheduler_config=NS(
                        max_num_batched_tokens=getattr(args, "max_num_batched_tokens", None)
                        or 4096 * tp,
                        max_num_seqs=args.max_num_seqs,
                        enable_chunked_prefill=True,
                    ),
                    parallel_config=NS(
                        tensor_parallel_size=tp,
                        distributed_executor_backend=(
                            "uni" if "uni" in behaviors else "mp"
                        ),
                    ),
                )
                log = os.environ.get("FAKE_VLLM_LOG")
                if log:
                    with open(log, "w") as handle:
                        json.dump(args.__dict__, handle)
                return self

            def shutdown(self):
                marker = os.environ.get("FAKE_VLLM_SHUTDOWN")
                if marker:  # when the engine (and its workers) went away
                    with open(marker, "w") as handle:
                        handle.write(str(time.monotonic_ns()))

            async def generate(self, prompt, sampling_params, request_id):
                behaviors = _behaviors()
                n = sampling_params.max_tokens
                assert sampling_params.min_tokens == n and sampling_params.ignore_eos
                assert sampling_params.temperature == 0.0 and sampling_params.detokenize is False
                assert sampling_params.output_kind.name == "DELTA"
                if "short" in behaviors and n > 1:
                    n -= 1
                seed = sum(prompt["prompt_token_ids"])
                ids = [(seed + i) % 1000 for i in range(n)]
                position, first = 0, None
                while position < n:
                    step = 2 if ("merge" in behaviors and position == 2 and position + 1 < n) else 1
                    await asyncio.sleep(0.001)
                    first = first or time.monotonic()
                    last = time.monotonic()
                    position += step
                    yield NS(
                        request_id=request_id,
                        outputs=[NS(token_ids=ids[position - step : position])],
                        finished=position >= n and "emptyfinal" not in behaviors,
                        metrics=None
                        if "nometrics" in behaviors
                        else NS(first_token_ts=first, last_token_ts=last),
                        num_cached_tokens=5 if "cached" in behaviors else 0,
                    )
                if "emptyfinal" in behaviors:
                    yield NS(
                        request_id=request_id,
                        outputs=[NS(token_ids=[])],
                        finished=True,
                        metrics=NS(first_token_ts=first, last_token_ts=last),
                        num_cached_tokens=0,
                    )
    """,
}


@pytest.fixture(scope="session")
def fake_vllm(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("fake-vllm")
    for name, source in FAKE_VLLM.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(textwrap.dedent(source), encoding="utf-8")
    return root


def _clean_environment() -> dict[str, str]:
    """The test process's environment without anything that vLLM or the driver reads."""
    drop = ("OMP_PROC_BIND", "OMP_PLACES", "FAKE_VLLM", "FAKE_VLLM_LOG", "FAKE_VLLM_SHUTDOWN")
    return {k: v for k, v in os.environ.items() if k not in drop and not k.startswith("VLLM_")}


BIND = "0-3"
DRIVER_ENV = {"VLLM_CPU_OMP_THREADS_BIND": BIND, "VLLM_CPU_KVCACHE_SPACE": "1"}


def _write_inputs(tmp_path: Path, *, input_tokens: int = 8, vocab: int = 1000) -> tuple[Path, Path]:
    model = tmp_path / "snapshot"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text(json.dumps({"vocab_size": vocab}), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"ids": synthetic_ids(vocab, 64)}), encoding="utf-8")
    return model, manifest


def _driver_argv(tmp_path: Path, *, input_tokens: int = 8, sha: str | None = None, **over: str):
    model, manifest = _write_inputs(tmp_path)
    ids = synthetic_ids(1000, 64)[:input_tokens]
    values = {
        "--run-id": "r",
        "--model": str(model),
        "--manifest": str(manifest),
        "--manifest-sha256": sha or prompt_sha256(ids),
        "--input-tokens": str(input_tokens),
        "--output-tokens": "6",
        "--context-cap": "128",
        "--warmup-requests": "1",
        "--measured-requests": "2",
        "--prewarm-seconds": "0",
        "--perf-cycle": "none",
        "--threads": "4",
        "--output-dir": str(tmp_path / "out"),
    }
    values.update(over)
    argv = [sys.executable, str(DRIVER)]
    for name, value in values.items():
        argv += [name, value]
    for name, value in DRIVER_ENV.items():
        argv += ["--expect-env", f"{name}={value}"]
    return argv


def _spawn(argv: list[str], fake: Path, **env: str) -> subprocess.Popen[bytes]:
    full = {**_clean_environment(), **DRIVER_ENV, "PYTHONPATH": str(fake), **env}
    return subprocess.Popen(argv, env=full, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _run_driver(tmp_path: Path, fake: Path, *, env: dict[str, str] | None = None, **kwargs):
    process = _spawn(_driver_argv(tmp_path, **kwargs), fake, **(env or {}))
    stdout, stderr = process.communicate(timeout=120)
    return process.returncode, stdout.decode(), stderr.decode()


def _trace(out: Path):
    return (
        read_jsonl(out / "requests.jsonl"),
        read_jsonl(out / "markers.jsonl"),
        read_json(out / "clock.json"),
    )


def _problems(out: Path, **expected):
    requests, markers, clock = _trace(out)
    return validate_trace(
        requests,
        markers,
        clock,
        warmup_requests=1,
        measured_requests=2,
        run_id="r",
        manifest_sha256=prompt_sha256(synthetic_ids(1000, 64)[:8]),
        **expected,
    )


# --------------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------------


def test_single_token_items_give_a_valid_trace_and_driver_json(
    tmp_path: Path, fake_vllm: Path
) -> None:
    log = tmp_path / "engine-args.json"
    code, _out, err = _run_driver(tmp_path, fake_vllm, env={"FAKE_VLLM_LOG": str(log)})
    assert code == 0, err
    out = tmp_path / "out"
    assert _problems(out) == []
    requests, markers, clock = _trace(out)
    assert [r["kind"] for r in requests] == ["warmup", "measured", "measured"]
    assert all(len(r["token_ids"]) == 6 == len(r["t_token_ns"]) for r in requests)
    assert all(r["t_first_token_ns"] == r["t_token_ns"][0] for r in requests)
    assert clock["end"] is not None
    names = [m["name"] for m in markers if m["request_index"] is None]
    assert names == ["load_start", "load_end", "prewarm_start", "prewarm_end"]
    # secondary evidence: engine-core stamps and the IPC difference, all integers
    engine_ts = requests[1]["engine_timestamps"]
    assert engine_ts["first_token_ns"] and engine_ts["last_token_ns"]
    assert engine_ts["frontend_minus_engine_first_token_ns"] >= 0
    assert "notes" not in requests[1]

    info = read_json(out / "engine" / "driver.json")
    assert info["driver"]["source"] == "drivers/vllm_driver.py"
    assert info["engine"]["name"] == "vllm" and info["engine"]["version"] == "0.34.0+fake"
    resolved = info["resolved"]
    assert resolved["threads"] == 4 and resolved["context_cap"] == 128
    assert resolved["kv_dtype"] == "bf16" and resolved["prefill_batch"] == 4096
    assert resolved["enable_prefix_caching"] is False and resolved["max_num_seqs"] == 1
    assert resolved["env"]["VLLM_CPU_OMP_THREADS_BIND"] == BIND
    assert resolved["stream"]["merged_items"] == 0
    assert resolved["stream"]["frontend_minus_engine_first_token_ns"]["n"] == 3

    # what the engine was asked for (ADR-004)
    args = json.loads(log.read_text())
    assert args["enable_prefix_caching"] is False and args["max_num_seqs"] == 1
    assert args["disable_log_stats"] is False and args["generation_config"] == "vllm"
    assert args["max_model_len"] == 128 and args["tensor_parallel_size"] == 1
    assert "max_num_batched_tokens" not in args  # the engine default, recorded after load


def test_float32_dtype_resolves_to_an_f32_kv_cache(tmp_path: Path, fake_vllm: Path) -> None:
    code, _o, err = _run_driver(tmp_path, fake_vllm, **{"--dtype": "float32"})
    assert code == 0, err
    resolved = read_json(tmp_path / "out" / "engine" / "driver.json")["resolved"]
    assert resolved["kv_dtype"] == "f32" and resolved["model_dtype"] == "float32"


def test_prefill_batch_is_passed_and_recorded(tmp_path: Path, fake_vllm: Path) -> None:
    log = tmp_path / "args.json"
    code, _o, err = _run_driver(
        tmp_path, fake_vllm, env={"FAKE_VLLM_LOG": str(log)}, **{"--prefill-batch": "512"}
    )
    assert code == 0, err
    assert json.loads(log.read_text())["max_num_batched_tokens"] == 512
    assert (
        read_json(tmp_path / "out" / "engine" / "driver.json")["resolved"]["prefill_batch"] == 512
    )


def test_merged_items_get_one_stamp_and_are_counted_never_spread(
    tmp_path: Path, fake_vllm: Path
) -> None:
    code, _o, err = _run_driver(tmp_path, fake_vllm, env={"FAKE_VLLM": "merge"})
    assert code == 0, err  # all tokens arrived: the count is right, the stamps are one short
    assert "WARNING" in err and "merged stream item" in err
    out = tmp_path / "out"
    requests, _m, _c = _trace(out)
    for request in requests:
        assert len(request["token_ids"]) == 6 and len(request["t_token_ns"]) == 5
        assert any(note.startswith("merged_stream_items: 1 of 5") for note in request["notes"])
        assert request["t_done_ns"] == request["t_token_ns"][-1]
    codes = {p.code for p in _problems(out)}
    assert codes == {"merged_stream_items"}
    stream = read_json(out / "engine" / "driver.json")["resolved"]["stream"]
    assert stream["merged_items"] == 3 and stream["requests_with_merged_items"] == 3
    assert stream["merged_extra_tokens"] == 3
    notes = read_json(out / "engine" / "driver.json")["notes"]
    assert any(n.startswith("merged_stream_items: 3 stream items in 3 of 3") for n in notes)


def test_wrong_token_count_is_written_as_observed_and_exits_6(
    tmp_path: Path, fake_vllm: Path
) -> None:
    code, _o, _e = _run_driver(tmp_path, fake_vllm, env={"FAKE_VLLM": "short"})
    assert code == 6
    out = tmp_path / "out"
    requests, _m, _c = _trace(out)
    assert len(requests) == 3 and all(len(r["token_ids"]) == 5 for r in requests)  # all written
    assert {p.code for p in _problems(out)} == {"token_count"}


def test_a_prefix_cache_hit_is_written_as_observed_and_exits_4(
    tmp_path: Path, fake_vllm: Path
) -> None:
    """F11, brief 4.1: a request that reports cached prompt tokens is written as observed (its
    `prefix_cache_hit` note fails the `prefix_cache_off` check) and ends the run with exit 4, the
    code the driver already uses for prefix caching on (ADR-028); no further request runs."""
    code, _o, err = _run_driver(tmp_path, fake_vllm, env={"FAKE_VLLM": "cached"})
    assert code == 4, err
    out = tmp_path / "out"
    requests, markers, clock = _trace(out)
    assert [r["request_index"] for r in requests] == [0]  # written, then stopped
    assert any(n.startswith("prefix_cache_hit") for n in requests[0]["notes"])
    assert {m["name"] for m in markers if m["request_index"] == 0} >= {
        "request_start",
        "decode_end",
    }
    assert clock["end"] is not None
    driver = read_json(out / "engine" / "driver.json")
    assert any("empty KV cache" in n and "request 0" in n for n in driver["notes"])
    assert any(n.startswith("prefix_cache_hit: 1 request(s)") for n in driver["notes"])
    assert driver["resolved"]["warnings"] == []


def test_an_unreadable_prefix_caching_flag_is_a_structured_warning(
    tmp_path: Path, fake_vllm: Path
) -> None:
    code, _o, err = _run_driver(tmp_path, fake_vllm, env={"FAKE_VLLM": "noprefixflag"})
    assert code == 0, err
    assert "WARNING enable_prefix_caching is not readable" in err
    out = tmp_path / "out"
    assert _problems(out) == []
    resolved = read_json(out / "engine" / "driver.json")["resolved"]
    assert resolved["enable_prefix_caching"] is None
    assert [w["code"] for w in resolved["warnings"]] == ["prefix_caching_unverified"]
    assert resolved["warnings"][0]["fields"] == ["resolved.enable_prefix_caching"]
    assert resolved["warnings"][0]["message"]


def test_missing_engine_stamps_are_noted(tmp_path: Path, fake_vllm: Path) -> None:
    code, _o, err = _run_driver(tmp_path, fake_vllm, env={"FAKE_VLLM": "nometrics"})
    assert code == 0, err
    requests, _m, _c = _trace(tmp_path / "out")
    assert "engine-core timestamps unavailable" in " ".join(requests[1]["notes"])
    assert requests[1]["engine_timestamps"]["first_token_ns"] is None
    assert not any("prefix_cache_hit" in n for r in requests for n in r.get("notes", []))


def test_a_final_item_without_tokens_gets_no_stamp(tmp_path: Path, fake_vllm: Path) -> None:
    code, _o, err = _run_driver(tmp_path, fake_vllm, env={"FAKE_VLLM": "emptyfinal"})
    assert code == 0, err
    out = tmp_path / "out"
    assert _problems(out) == []
    requests, _m, _c = _trace(out)
    assert len(requests[1]["t_token_ns"]) == 6
    assert any("carried no token" in n for n in requests[1]["notes"])


def test_prewarm_sends_one_token_requests_for_at_least_the_time(
    tmp_path: Path, fake_vllm: Path
) -> None:
    code, _o, err = _run_driver(tmp_path, fake_vllm, **{"--prewarm-seconds": "0.3"})
    assert code == 0, err
    out = tmp_path / "out"
    marks = {m["name"]: m["t_ns"] for m in _trace(out)[1] if m["request_index"] is None}
    assert marks["prewarm_end"] - marks["prewarm_start"] >= 300_000_000
    assert read_json(out / "engine" / "driver.json")["resolved"]["stream"]["prewarm_requests"] >= 1
    assert _problems(out) == []  # prewarm requests are not trace lines


def test_prompt_hash_mismatch_exits_3_before_loading_and_keeps_files(
    tmp_path: Path, fake_vllm: Path
) -> None:
    log = tmp_path / "args.json"
    code, _o, err = _run_driver(tmp_path, fake_vllm, env={"FAKE_VLLM_LOG": str(log)}, sha="0" * 64)
    assert code == 3 and "sha256 mismatch" in err
    out = tmp_path / "out"
    assert not log.exists()  # the engine was never created
    assert not (out / "requests.jsonl").exists()
    assert read_json(out / "clock.json")["end"] is not None
    assert "manifest sha256 mismatch" in read_json(out / "engine" / "driver.json")["notes"]


def test_token_id_outside_the_vocabulary_exits_3(tmp_path: Path, fake_vllm: Path) -> None:
    argv = _driver_argv(tmp_path)  # writes the snapshot; shrink its vocabulary afterwards
    smallest = max(synthetic_ids(1000, 64)[:8])
    (tmp_path / "snapshot" / "config.json").write_text(
        json.dumps({"vocab_size": smallest}), encoding="utf-8"
    )
    process = _spawn(argv, fake_vllm)
    _out, err = process.communicate(timeout=60)
    assert process.returncode == 3 and b"outside the vocabulary" in err


@pytest.mark.parametrize("name", ["OMP_PROC_BIND", "OMP_PLACES"])
def test_omp_proc_bind_and_places_are_refused(tmp_path: Path, fake_vllm: Path, name: str) -> None:
    log = tmp_path / "args.json"
    code, _o, err = _run_driver(tmp_path, fake_vllm, env={name: "true", "FAKE_VLLM_LOG": str(log)})
    assert code == 2 and name in err and "one core" in err
    assert not log.exists()


def test_an_environment_the_runtime_changed_is_refused(tmp_path: Path, fake_vllm: Path) -> None:
    code, _o, err = _run_driver(tmp_path, fake_vllm, env={"VLLM_CPU_OMP_THREADS_BIND": "0,1,2"})
    assert code == 2 and "VLLM_CPU_OMP_THREADS_BIND" in err and "dropped or changed" in err


def test_thread_bind_must_match_the_rank_and_thread_counts(tmp_path: Path, fake_vllm: Path) -> None:
    code, _o, err = _run_driver(tmp_path, fake_vllm, **{"--threads": "3"})
    assert code == 2 and "CPUs per rank" in err
    code, _o, err = _run_driver(tmp_path, fake_vllm, **{"--tensor-parallel-size": "2"})
    assert code == 2 and "rank list" in err


def test_a_non_mp_executor_is_an_engine_error(tmp_path: Path, fake_vllm: Path) -> None:
    code, _o, err = _run_driver(tmp_path, fake_vllm, env={"FAKE_VLLM": "uni"})
    assert code == 4 and "multiprocess" in err
    assert not (tmp_path / "out" / "requests.jsonl").exists()


def test_a_failed_load_exits_4(tmp_path: Path, fake_vllm: Path) -> None:
    code, _o, err = _run_driver(tmp_path, fake_vllm, env={"FAKE_VLLM": "loadfail"})
    assert code == 4 and "engine load failed" in err


@pytest.mark.parametrize(
    "bad",
    [
        {"--context-cap": "10"},
        {"--max-num-seqs": "2"},
        {"--perf-cycle": "bogus"},
        {"--vllm-mode": "grpc"},
    ],
)
def test_usage_errors_exit_2(tmp_path: Path, fake_vllm: Path, bad: dict[str, str]) -> None:
    code, _o, _e = _run_driver(tmp_path, fake_vllm, **bad)
    assert code == 2


def test_control_pipe_through_the_store_pipe_runs_every_request(
    tmp_path: Path, fake_vllm: Path
) -> None:
    pipe = ControlPipe()
    seen: list[int] = []
    shutdown = tmp_path / "shutdown"
    at_done: list[tuple[bool, bool]] = []
    returned: list[int] = []
    try:
        argv = _driver_argv(
            tmp_path, **{"--perf-cycle": "mem,compute,none", "--measured-requests": "3"}
        )
        argv += ["--control-pipe", str(pipe.directory)]
        process = _spawn(argv, fake_vllm, FAKE_VLLM_SHUTDOWN=str(shutdown))

        def on_done(count: int) -> None:  # contract 1.1: the driver waits for `bye`
            del count
            time.sleep(0.2)
            running = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            at_done.append((running is None, shutdown.exists()))
            returned.append(time.monotonic_ns())

        log = pipe.serve(process, on_ready=seen.append, on_done=on_done, timeout_s=120)
        assert process.wait(timeout=60) == 0, process.stderr.read().decode()
    finally:
        pipe.close()
    assert log.ready == [0, 1, 2, 3] == seen and log.done == 4 and not log.unexpected
    # alive, engine not shut down, until `bye`; the engine shuts down after it
    assert at_done == [(True, False)]
    assert int(shutdown.read_text()) > returned[0]
    out = tmp_path / "out"
    driver = read_json(out / "engine" / "driver.json")
    assert driver["driver"]["contract"] == "1.2"
    assert not any("instead of 'bye'" in note for note in driver["notes"])
    requests, markers, clock = _trace(out)
    assert [r["perf_group"] for r in requests] == [None, "mem", "compute", "none"]
    assert (
        validate_trace(
            requests,
            markers,
            clock,
            warmup_requests=1,
            measured_requests=3,
            run_id="r",
            manifest_sha256=prompt_sha256(synthetic_ids(1000, 64)[:8]),
        )
        == []
    )
    # the wait between requests is outside every timed window: request_start follows decode_end
    by_request = {(m["name"], m["request_index"]): m["t_ns"] for m in markers}
    assert by_request[("request_start", 1)] >= by_request[("decode_end", 0)]


def _connect(pipe: ControlPipe) -> tuple[int, int]:
    """The harness side of the open order (reader first, then writer), without blocking forever."""
    reader = os.open(pipe.to_harness, os.O_RDONLY | os.O_NONBLOCK)
    deadline = time.monotonic() + 60
    while True:
        try:
            return reader, os.open(pipe.to_driver, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno != errno.ENXIO or time.monotonic() > deadline:
                raise
            time.sleep(0.005)


def _read_line(reader: int) -> bytes:
    deadline = time.monotonic() + 60
    data = b""
    while b"\n" not in data:
        try:
            data += os.read(reader, 100)
        except BlockingIOError:
            pass
        assert time.monotonic() < deadline, "no line from the driver"
        time.sleep(0.002)
    return data


@pytest.mark.parametrize("answer", [b"nonsense\n", b"go 7\n", None])
def test_control_pipe_wrong_line_or_end_of_file_exits_5(
    tmp_path: Path, fake_vllm: Path, answer: bytes | None
) -> None:
    pipe = ControlPipe()
    try:
        argv = _driver_argv(tmp_path) + ["--control-pipe", str(pipe.directory)]
        process = _spawn(argv, fake_vllm)
        reader, writer = _connect(pipe)
        assert _read_line(reader) == b"ready 0\n"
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
    assert read_json(tmp_path / "out" / "clock.json")["end"] is not None


@pytest.mark.parametrize(
    ("answer", "code"),
    [(None, 0), (b"nonsense\n", 5), (b"go 3\n", 5)],
    ids=["eof", "wrong-line", "go"],
)
def test_control_pipe_answer_after_done(
    tmp_path: Path, fake_vllm: Path, answer: bytes | None, code: int
) -> None:
    """Contract 1.1: after `done n`, end of file ends the wait normally; any line but `bye` is
    exit 5."""
    pipe = ControlPipe()
    try:
        argv = _driver_argv(tmp_path) + ["--control-pipe", str(pipe.directory)]
        process = _spawn(argv, fake_vllm)
        reader, writer = _connect(pipe)
        for index in range(3):
            assert _read_line(reader) == f"ready {index}\n".encode()
            os.write(writer, f"go {index}\n".encode())
        assert _read_line(reader) == b"done 3\n"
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
    out = tmp_path / "out"
    notes = read_json(out / "engine" / "driver.json")["notes"]
    assert any("instead of 'bye'" in note for note in notes) == (answer is None)
    assert any("expected 'bye'" in note for note in notes) == (code == 5)
    assert read_json(out / "clock.json")["end"] is not None
    assert len(read_jsonl(out / "requests.jsonl")) == 3


# --- server mode ----------------------------------------------------------------------------------


class _FakeServer(BaseHTTPRequestHandler):
    """/health and a streaming /v1/completions that echoes the request into the chunks."""

    seen: list[dict] = []

    def log_message(self, *args) -> None:  # silence the test output
        pass

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(200 if self.path == "/health" else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append(body)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        n = body["max_tokens"]
        for i in range(n):
            choice = {"token_ids": [(sum(body["prompt"]) + i) % 1000]}
            choice["finish_reason"] = "length" if i == n - 1 else None
            self.wfile.write(f"data: {json.dumps({'choices': [choice]})}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b'data: {"choices": [], "usage": {}}\n\ndata: [DONE]\n\n')
        self.wfile.flush()


@pytest.fixture
def fake_server() -> Iterator[str]:
    _FakeServer.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    thread.join(timeout=10)


def test_server_mode_streams_token_id_prompts_and_records_the_transport_probe(
    tmp_path: Path, fake_vllm: Path, fake_server: str
) -> None:
    code, _o, err = _run_driver(
        tmp_path,
        fake_vllm,
        **{"--vllm-mode": "server", "--server-url": fake_server, "--server-probe-count": "5"},
    )
    assert code == 0, err
    out = tmp_path / "out"
    assert _problems(out) == []
    requests, _m, _c = _trace(out)
    assert all("engine_timestamps" not in r for r in requests)  # none in server mode
    body = _FakeServer.seen[0]
    assert body["prompt"] == synthetic_ids(1000, 64)[:8] and body["stream"] is True
    assert body["min_tokens"] == body["max_tokens"] == 6 and body["ignore_eos"] is True
    assert body["temperature"] == 0 and body["return_token_ids"] is True
    info = read_json(out / "engine" / "driver.json")
    assert info["engine"]["mode"] == "server"
    assert info["resolved"]["server_probe_rtt_ns"]["n"] == 5
    assert any("cross-check" in n for n in info["notes"])


# --------------------------------------------------------------------------------------------------
# Adapter
# --------------------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def empty_stores(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No build and no model record: dry runs use placeholders; no real cache is read."""
    root = tmp_path_factory.mktemp("stores")
    monkeypatch.setenv("BENCH_BUILD_ROOT", str(root / "builds"))
    monkeypatch.setenv("BENCH_MODEL_ROOT", str(root / "models"))
    return root


def _plan(
    engine_key: str = "vllm",
    *,
    model: str = "llama-3.1-8b",
    checkpoint: str = "q8",
    suite: str = "depth",
    shape: str = "2048x128",
    placement: str = "hbm-1s",
    perf_cycle: tuple[str, ...] = ("none",),
) -> CellPlan:
    engine = c.load_engine(engine_key)
    model_config = c.load_model(model)
    workload = c.load_workload(suite)
    chosen = workload.shape(shape)
    cell = c.Cell(
        engine_key, model, checkpoint, placement, suite, shape, chosen.input_tokens,
        chosen.output_tokens,
    )  # fmt: skip
    return CellPlan(
        cell=cell,
        run_id=cell.run_id(datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)),
        engine=engine,
        model=model_config,
        shape=chosen,
        protocol=c.Protocol(perf_cycle=perf_cycle),
        manifest_sha256=MANIFEST_SHA,
    )


def _placement(fixture: str, key: str):
    config = c.load_placement(key)
    return resolve(
        config.tier, config.sockets, config.socket or 0, topology=discover(TOPOLOGIES / fixture)
    )


def _dry_paths(plan: CellPlan) -> RunPaths:
    return RunPaths(
        run_dir=Path("<results>") / plan.run_id,
        model_path=Path("<model-artifact>"),
        manifest_path=Path("<manifest>"),
        control_pipe=Path("<control-pipe>"),
    )


def _no_apptainer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vllm_adapter.shutil, "which", lambda name: None)


def _golden_text(plan: CellPlan, fixture: str, key: str, command) -> str:
    lines = [f"# {plan.cell.cell_id}  fixture={fixture}  placement={key}", "argv:"]
    lines += [f"  {arg}" for arg in command.argv]
    lines.append("env:")
    lines += [f"  {name}={value}" for name, value in sorted(command.env.items())]
    lines.append(f"cwd: {command.cwd}")
    return "\n".join(lines).replace(str(REPO), "<repo>") + "\n"


@pytest.mark.parametrize("engine_key", ENGINES)
@pytest.mark.parametrize("fixture", FIXTURES)
@pytest.mark.parametrize("key", PLACEMENTS)
def test_dry_run_command_matches_the_golden_file(
    monkeypatch: pytest.MonkeyPatch, engine_key: str, fixture: str, key: str
) -> None:
    _no_apptainer(monkeypatch)
    plan = _plan(engine_key, placement=key)
    engine = ENGINE(plan.engine)
    command = engine.dry_run(plan, _placement(fixture, key), _dry_paths(plan))
    text = _golden_text(plan, fixture, key, command)
    golden = GOLDEN / f"{engine_key}_{fixture}_{key}.txt"
    if os.environ.get("BENCH_UPDATE_GOLDEN") == "1":
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(text, encoding="utf-8")
    assert golden.is_file(), f"missing golden file {golden} (BENCH_UPDATE_GOLDEN=1 writes it)"
    assert text == golden.read_text(encoding="utf-8")


@pytest.mark.parametrize("engine_key", ["vllm", "vllm-hbm"])
def test_both_variants_refuse_the_hybrid_tier(
    monkeypatch: pytest.MonkeyPatch, engine_key: str
) -> None:
    _no_apptainer(monkeypatch)
    plan = _plan(engine_key, placement="hybrid-2s")
    refused = ENGINE.refusal(plan.engine, "hybrid", "q8")
    assert refused is not None and refused[0] == "placement:hybrid_unsupported"
    assert ENGINE.refusal(plan.engine, "hbm", "q8") is None
    with pytest.raises(EngineError, match="hybrid_unsupported"):
        ENGINE(plan.engine).dry_run(
            plan, _placement("quadrant-flat", "hybrid-2s"), _dry_paths(plan)
        )


def test_every_golden_file_has_a_test_case() -> None:
    expected = {f"{e}_{f}_{p}.txt" for e in ENGINES for f in FIXTURES for p in PLACEMENTS}
    assert {p.name for p in GOLDEN.glob("*.txt")} == expected


def test_stock_dry_run_content(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_apptainer(monkeypatch)
    plan = _plan(placement="hbm-2s")
    placement = _placement("quadrant-flat", "hbm-2s")
    command = ENGINE(plan.engine).dry_run(plan, placement, _dry_paths(plan))
    assert command.argv[:3] == ("apptainer", "exec", "--cleanenv")
    assert command.env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"
    assert command.env["VLLM_CPU_OMP_THREADS_BIND"] == "0-3|4-7"  # one list per rank (per socket)
    assert "BENCH_VLLM_MEMORY_NODES" not in command.env  # stock: nothing patched
    argv = list(command.argv)
    assert argv[argv.index("--tensor-parallel-size") + 1] == "2"
    assert argv[argv.index("--threads") + 1] == "4"  # per rank
    assert argv[argv.index("--vllm-mode") + 1] == "in-process"
    assert argv[argv.index("--dtype") + 1] == "auto"  # q8: the W8A8 checkpoint's own dtype
    assert argv[argv.index("--max-num-seqs") + 1] == "1"
    assert "--prefill-batch" not in argv  # the engine default is recorded by the driver
    assert "<vllm-image.sif>" in argv and "numactl" not in " ".join(argv)
    assert ENGINE(plan.engine).placement_wrapper(plan, placement) == []
    assert ENGINE(plan.engine).describe()["patched"] is False


def test_fp32_cell_uses_float32_and_an_f32_kv_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_apptainer(monkeypatch)
    plan = _plan(checkpoint="fp32", placement="ddr-1s")
    assert plan.kv_dtype == "f32"
    command = ENGINE(plan.engine).dry_run(plan, _placement("quadrant-flat", "ddr-1s"))
    argv = list(command.argv)
    assert argv[argv.index("--dtype") + 1] == "float32"


def test_patched_variant_is_labelled_and_shows_where_the_patch_mounts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_apptainer(monkeypatch)
    plan = _plan("vllm-hbm", placement="hbm-2s")
    engine = ENGINE(plan.engine)
    assert engine.describe()["patched"] is True and engine.describe()["variant"] == "hbm-patched"
    for fixture, expected in (("quadrant-flat", "2|3"), ("snc4-flat", "8,9,10,11|12,13,14,15")):
        command = engine.dry_run(plan, _placement(fixture, "hbm-2s"), _dry_paths(plan))
        assert command.env["BENCH_VLLM_MEMORY_NODES"] == expected
        assert (
            f"{vllm_adapter.PATCH_SOURCE_PLACEHOLDER}:{vllm_adapter.PATCH_TARGET_PLACEHOLDER}:ro"
            in (command.argv)
        )


def test_real_launch_of_the_patched_variant_without_the_patch_module_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, vllm_adapter.PATCH_MODULE, None)  # the module is missing
    plan = _plan("vllm-hbm")
    engine = ENGINE(plan.engine)
    paths = _real_paths(tmp_path)
    placement = _placement("quadrant-flat", "hbm-1s")
    with pytest.raises(EngineError, match=r"patch not available yet \(WP-3\.4\)"):
        engine.command(plan, placement, paths)
    with pytest.raises(EngineError, match=r"patch not available yet \(WP-3\.4\)"):
        engine.prepare_cell(plan, paths)


def _real_paths(tmp_path: Path) -> RunPaths:
    model = tmp_path / "snapshot"
    model.mkdir(exist_ok=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    return RunPaths(tmp_path / "run", model, manifest, tmp_path / "pipe")


def _stub_apptainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    stub = tmp_path / "bin" / "apptainer"
    stub.parent.mkdir(exist_ok=True)
    stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub.parent}{os.pathsep}{os.environ['PATH']}")
    return stub


def _write_build(plan: CellPlan, tmp_path: Path) -> Path:
    directory = build_dir(plan.engine)
    directory.mkdir(parents=True)
    sif = directory / "vllm.sif"
    sif.write_bytes(b"not a real image")
    record = {
        "schema": BUILD_SCHEMA,
        "engine": plan.engine.key,
        "programs": {"image": {"path": "vllm.sif", "sha256": hashlib.sha256(b"x").hexdigest()}},
    }
    (directory / "build.json").write_text(json.dumps(record), encoding="utf-8")
    return sif


def test_placeholder_wrapper_equals_the_real_apptainer_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan()
    sif = _write_build(plan, tmp_path)
    stub = _stub_apptainer(tmp_path, monkeypatch)
    placement = _placement("quadrant-flat", "hbm-1s")
    engine = ENGINE(plan.engine)
    real = engine.dry_run(plan, placement, _dry_paths(plan))
    assert real.argv[0] == str(stub) and str(sif) in real.argv  # launch.apptainer_command
    _no_apptainer(monkeypatch)
    mirrored = engine.dry_run(plan, placement, _dry_paths(plan))
    assert mirrored.argv[0] == "apptainer"
    assert mirrored.argv[1:] == real.argv[1:]
    assert mirrored.env == real.env


def test_real_command_uses_the_build_image_the_given_paths_and_same_path_binds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan(placement="hbm-2s")
    sif = _write_build(plan, tmp_path)
    _stub_apptainer(tmp_path, monkeypatch)
    paths = _real_paths(tmp_path)
    command = ENGINE(plan.engine).command(plan, _placement("quadrant-flat", "hbm-2s"), paths)
    argv = list(command.argv)
    assert argv[argv.index(str(sif)) + 1] == vllm_adapter.IMAGE_PYTHON
    assert argv[argv.index("--model") + 1] == str(paths.model_path)
    assert f"{paths.run_dir}:{paths.run_dir}:rw" in argv
    assert f"{paths.control_pipe}:{paths.control_pipe}:rw" in argv
    assert f"{paths.model_path}:{paths.model_path}:ro" in argv
    assert f"{REPO / 'drivers'}:{REPO / 'drivers'}:ro" in argv
    # every variable the harness set is also asserted inside the container
    for name, value in command.env.items():
        assert f"{name}={value}" in argv
        assert argv[argv.index(f"{name}={value}") - 1] in ("--env", "--expect-env")


def test_real_command_gives_the_container_a_fresh_node_local_home_removed_at_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The container's HOME must be writable: on CRESCO8 the user's home held dangling links and
    vLLM failed on `~/.triton/cache` (2026-12-01). The home is temp storage, not the run
    directory (20 MB size budget), and a dry run creates nothing."""
    plan = _plan()
    _write_build(plan, tmp_path)
    _stub_apptainer(tmp_path, monkeypatch)
    temp_root = tmp_path / "tmp"
    temp_root.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp_root))
    monkeypatch.setattr(vllm_adapter.tempfile, "tempdir", None)  # re-read TMPDIR
    paths = _real_paths(tmp_path)
    engine = ENGINE(plan.engine)
    placement = _placement("quadrant-flat", "hbm-1s")

    engine.dry_run(plan, placement, _dry_paths(plan))
    assert list(temp_root.iterdir()) == []  # a dry run creates no directory

    argv = list(engine.command(plan, placement, paths).argv)
    home = Path(argv[argv.index("--home") + 1])
    assert home.is_dir() and home.parent == temp_root and home.name.startswith("bench-home-")
    assert paths.run_dir not in home.parents  # never inside the results
    assert argv.index("--home") < argv.index("--env")  # an option of apptainer, before the image
    (home / "cache").mkdir()  # something the container wrote
    assert list(engine.command(plan, placement, paths).argv) == argv  # one home per run

    assert engine.teardown(None) is None
    assert not home.exists()
    assert list(temp_root.iterdir()) == []


def test_real_command_without_a_build_names_the_command_that_creates_it(
    tmp_path: Path,
) -> None:
    plan = _plan()
    with pytest.raises(EngineError, match="bench build vllm"):
        ENGINE(plan.engine).command(
            plan, _placement("quadrant-flat", "ddr-1s"), _real_paths(tmp_path)
        )


def test_patched_variant_mounts_what_wp_3_4_provides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan("vllm-hbm", placement="hbm-1s")
    _write_build(plan, tmp_path)
    _stub_apptainer(tmp_path, monkeypatch)
    patched = tmp_path / "cpu_worker.py"
    patched.write_text("# patched", encoding="utf-8")
    seen: list[Path] = []

    def build_mount(config, work_dir):
        seen.append(work_dir)
        return PatchMount(
            binds=(Bind(patched, Path("/opt/vllm/v1/worker/cpu_worker.py"), True),),
            records=(
                {"path": config.patches[0], "sha256": "a" * 64, "applied_file_sha256": "b" * 64},
            ),
        )

    module = types.ModuleType(vllm_adapter.PATCH_MODULE)
    module.build_mount = build_mount
    monkeypatch.setitem(sys.modules, vllm_adapter.PATCH_MODULE, module)
    paths = _real_paths(tmp_path)
    engine = ENGINE(plan.engine)
    engine.prepare_cell(plan, paths)  # no longer refuses
    command = engine.command(plan, _placement("quadrant-flat", "hbm-1s"), paths)
    assert f"{patched}:/opt/vllm/v1/worker/cpu_worker.py:ro" in command.argv
    assert command.env["BENCH_VLLM_MEMORY_NODES"] == "2"
    assert seen == [paths.engine_dir]
    assert engine.patch_records[0]["applied_file_sha256"] == "b" * 64


def test_two_sockets_need_one_rank_per_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_apptainer(monkeypatch)
    plan = _plan(placement="ddr-2s")
    union = _placement("quadrant-flat", "ddr-2s").union()
    with pytest.raises(EngineError, match="one rank per socket"):
        ENGINE(plan.engine).dry_run(plan, union)


def test_server_mode_refuses_perf_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_apptainer(monkeypatch)
    plan = _plan(perf_cycle=("mem", "compute", "none"))
    engine = ENGINE(plan.engine)
    engine.config.settings["mode"] = "server"  # a loaded config dict: mutated on purpose
    try:
        with pytest.raises(EngineError, match="cross-check"):
            engine.dry_run(plan, _placement("quadrant-flat", "ddr-1s"))
    finally:
        engine.config.settings["mode"] = "in-process"


# --- KV sizing (VLLM_CPU_KVCACHE_SPACE) -----------------------------------------------------------


def test_kv_space_is_the_per_rank_kv_bytes_with_headroom_rounded_up_to_gib() -> None:
    # 70B FP32, 32768x128 -> cap 32896, TP=2: 2 * 80 layers * (8/2) kv heads * 128 * 4 B = 327,680 B
    # per token per rank; x 32,896 = 10,779,361,280 B; x 1.10 = 11,857,297,408 B = 11.04 GiB -> 12.
    plan = _plan(model="llama-3.1-70b", checkpoint="fp32", suite="depth", shape="32768x128")
    assert plan.context_cap == 32896
    engine = ENGINE(plan.engine)
    assert engine.kv_cache_gib(plan, 2) == (12, None)
    # TP=1 doubles the bytes per rank: 21,558,722,560 x 1.1 = 22.08 GiB -> 23.
    assert engine.kv_cache_gib(plan, 1) == (23, None)


def test_small_cells_get_at_least_one_gib() -> None:
    plan = _plan(model="llama-3.2-1b", suite="smoke", shape="32x8")
    assert ENGINE(plan.engine).kv_cache_gib(plan, 1) == (1, None)


def test_unknown_architecture_facts_give_none_and_a_reason() -> None:
    plan = _plan()
    facts = dict(plan.model.architecture)
    facts["head_dim"] = c.Fact(None, "test")
    model = dataclasses.replace(plan.model, architecture=facts)
    plan = CellPlan(
        cell=plan.cell, run_id=plan.run_id, engine=plan.engine, model=model, shape=plan.shape,
        protocol=plan.protocol, manifest_sha256=plan.manifest_sha256,
    )  # fmt: skip
    gib, reason = ENGINE(plan.engine).kv_cache_gib(plan, 1)
    assert gib is None and "head_dim" in reason


def test_kv_heads_must_split_over_the_ranks() -> None:
    plan = _plan()
    with pytest.raises(EngineError, match="cannot be split"):
        ENGINE(plan.engine).kv_cache_gib(plan, 3)


# --- the driver and adapter agree -----------------------------------------------------------------


def test_kv_dtype_mismatch_between_cell_and_engine_report_is_a_problem(tmp_path: Path) -> None:
    plan = _plan()  # q8 -> bf16
    paths = RunPaths(tmp_path, tmp_path, tmp_path)
    (tmp_path / "engine").mkdir()
    (tmp_path / "engine" / "driver.json").write_text(
        json.dumps({"resolved": {"kv_dtype": "f32"}}), encoding="utf-8"
    )
    collected = ENGINE(plan.engine).collect(paths, cell=plan)
    assert "kv_dtype_mismatch" in {p.code for p in collected.problems}
    (tmp_path / "engine" / "driver.json").write_text(
        json.dumps({"resolved": {"kv_dtype": None}}), encoding="utf-8"
    )
    codes = {p.code for p in ENGINE(plan.engine).collect(paths, cell=plan).problems}
    assert "kv_dtype_mismatch" not in codes  # null = not reported, never a guess


def test_adapter_command_is_accepted_by_the_driver_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    """The argv the adapter builds parses with the driver's own parser, and every --expect-env
    holds in the environment the adapter returns (what the container is given)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("vllm_driver_under_test", DRIVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _no_apptainer(monkeypatch)
    for key in PLACEMENTS:
        plan = _plan(placement=key)
        placement = _placement("snc4-flat", key)
        command = ENGINE(plan.engine).dry_run(plan, placement, _dry_paths(plan))
        argv = list(command.argv)
        driver_args = argv[argv.index(vllm_adapter.IMAGE_PYTHON) + 2 :]
        args = module.parse_args(driver_args)
        assert args.tensor_parallel_size == len(placement.ranks)
        assert module.check_environment(args, command.env)  # raises DriverExit if inconsistent


def test_driver_refuses_a_module_that_is_not_the_mounted_file(tmp_path: Path) -> None:
    """ADR-035: a wrong bind target would load the stock worker under a patched label."""
    import hashlib
    import importlib.util

    spec = importlib.util.spec_from_file_location("vllm_driver_modules", DRIVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    stand_in = tmp_path / "bench_stand_in_worker.py"
    stand_in.write_text("X = 1\n", encoding="utf-8")
    digest = hashlib.sha256(stand_in.read_bytes()).hexdigest()
    sys.path.insert(0, str(tmp_path))
    try:
        ok = argparse.Namespace(expect_module_sha256=[f"bench_stand_in_worker={digest}"])
        assert module.check_modules(ok) == [
            f"module bench_stand_in_worker verified: {stand_in} sha256 {digest}"
        ]
        wrong = argparse.Namespace(expect_module_sha256=[f"bench_stand_in_worker={'0' * 64}"])
        with pytest.raises(module.DriverExit, match="not what Python imports"):
            module.check_modules(wrong)
        missing = argparse.Namespace(expect_module_sha256=[f"bench_no_such_module={digest}"])
        with pytest.raises(module.DriverExit, match="no source file"):
            module.check_modules(missing)
    finally:
        sys.path.remove(str(tmp_path))


# --- hygiene --------------------------------------------------------------------------------------


@pytest.mark.parametrize("engine_key", ENGINES)
@pytest.mark.parametrize("fixture", FIXTURES)
@pytest.mark.parametrize("key", PLACEMENTS)
def test_omp_proc_bind_and_places_never_appear(
    monkeypatch: pytest.MonkeyPatch, engine_key: str, fixture: str, key: str
) -> None:
    monkeypatch.setenv("OMP_PROC_BIND", "close")  # even a polluted parent must not leak in
    _no_apptainer(monkeypatch)
    plan = _plan(engine_key, placement=key)
    command = ENGINE(plan.engine).dry_run(plan, _placement(fixture, key), _dry_paths(plan))
    text = " ".join(command.argv) + " ".join(command.env)
    assert "OMP_PROC_BIND" not in text and "OMP_PLACES" not in text


def test_engine_configs_never_set_them_and_label_the_variants() -> None:
    stock, patched = c.load_engine("vllm"), c.load_engine("vllm-hbm")
    for config in (stock, patched):
        assert "OMP_PROC_BIND" not in config.env and "OMP_PLACES" not in config.env
        assert config.env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"
        assert config.settings["prefix_caching"] is False and config.settings["max_num_seqs"] == 1
    assert (stock.variant, stock.patched) == ("stock", False)
    assert (patched.variant, patched.patched) == ("hbm-patched", True) and patched.patches


@pytest.mark.parametrize("path", ["src/bench/engines/vllm.py", "drivers/vllm_driver.py"])
def test_no_numa_node_or_core_literals_in_the_sources(path: str) -> None:
    text = (REPO / path).read_text(encoding="utf-8")
    assert not re.findall(r"node[s]?\s*=\s*\[?[0-9]", text)
    assert not re.findall(r"\b(?:node|nodes)\b.*=.*\b[0-9]+\b", text)
    if path.startswith("src/"):
        assert "numactl_prefix" not in text  # vLLM binds itself; no host wrapper


def test_the_driver_needs_only_the_standard_library_and_vllm() -> None:
    import ast

    tree = ast.parse(DRIVER.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".")[0])
    assert not {"bench", "yaml", "psutil", "numpy"} & imported
    assert imported - set(sys.stdlib_module_names) <= {"vllm"}


# --------------------------------------------------------------------------------------------------
# scripts/build-vllm.sh (with a stub apptainer; nothing is pulled)
# --------------------------------------------------------------------------------------------------

PIN_IMAGE = "docker.io/vllm/vllm-openai-cpu:v0.34.0-x86_64"
PIN_COMMIT = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
STUB = """#!/bin/sh
echo "$@" >> "$STUB_LOG"
case "$1" in
  --version) echo "apptainer version 0.0-stub" ;;
  pull)
    # Apptainer 1.4.0 refuses "REPO:TAG@sha256:..." (seen on the cluster, 2026-12-01)
    case "${3#docker://}" in
      *:*@sha256:*)
        echo "FATAL: Docker references with both a tag and digest are not supported" >&2
        exit 255 ;;
    esac
    printf 'stub image for %s' "$3" > "$2" ;;
esac
"""


def _tools(tmp_path: Path, *, with_apptainer: bool) -> Path:
    """A PATH directory with only the tools the script uses (plus, optionally, the stub)."""
    directory = Path(tempfile.mkdtemp(prefix="tools-", dir=tmp_path))
    for name in ("sed", "cut", "mkdir", "dirname", "cat", "sha256sum", "shasum", "env"):
        found = shutil.which(name)
        if found:
            (directory / name).symlink_to(found)
    if with_apptainer:
        stub = directory / "apptainer"
        stub.write_text(STUB, encoding="utf-8")
        stub.chmod(0o755)
    return directory


def _build(tmp_path: Path, *args: str, with_apptainer: bool = True):
    tools = _tools(tmp_path, with_apptainer=with_apptainer)
    log = tmp_path / "stub.log"
    env = {
        "PATH": str(tools),
        "PYTHON": sys.executable,
        "STUB_LOG": str(log),
        "HOME": str(tmp_path),
    }
    bash = shutil.which("bash")
    result = subprocess.run(
        [bash, str(BUILD_SCRIPT), *args], env=env, capture_output=True, text=True, timeout=120
    )
    return result, log


def test_build_script_writes_the_sif_and_the_facts(tmp_path: Path) -> None:
    out = tmp_path / "build"
    result, log = _build(tmp_path, "--image", f"{PIN_IMAGE}@sha256:{DIGEST}", "--out", str(out))
    assert result.returncode == 0, result.stderr
    pulls = [line for line in log.read_text().splitlines() if line.startswith("pull")]
    # the pull names the image by digest alone (Apptainer refuses tag and digest together)
    assert pulls == [f"pull {out}/vllm.sif docker://{PIN_IMAGE.rsplit(':', 1)[0]}@sha256:{DIGEST}"]
    facts = json.loads((out / "build-facts.json").read_text())
    assert facts["commit"] == PIN_COMMIT
    assert facts["compiler"] is facts["compiler_version"] is facts["flags"] is None
    assert facts["isa"] is None and facts["openmp"] is None
    assert any("prebuilt image" in w for w in facts["warnings"])
    options = facts["options"]
    assert options["image_digest"] == f"sha256:{DIGEST}" and options["sif"] == "vllm.sif"
    assert options["image_ref"] == f"{PIN_IMAGE}@sha256:{DIGEST}"
    assert options["sif_sha256"] == hashlib.sha256((out / "vllm.sif").read_bytes()).hexdigest()
    assert options["apptainer_version"] == "apptainer version 0.0-stub"


def test_build_script_accepts_the_docker_prefix(tmp_path: Path) -> None:
    result, _log = _build(
        tmp_path, "--image", f"docker://{PIN_IMAGE}@sha256:{DIGEST}", "--out", str(tmp_path / "o")
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (f"{PIN_IMAGE}", "must be REF@sha256"),
        (f"{PIN_IMAGE}@sha256:{'a' * 64}", "is not the pinned"),
        (f"docker.io/other/image:tag@sha256:{DIGEST}", "is not the pinned"),
        (f"{PIN_IMAGE}@sha256:{DIGEST[:-1]}", "must be REF@sha256"),
    ],
)
def test_build_script_refuses_unpinned_or_different_images(
    tmp_path: Path, image: str, message: str
) -> None:
    result, log = _build(tmp_path, "--image", image, "--out", str(tmp_path / "o"))
    assert result.returncode == 2 and message in result.stderr
    assert not log.exists() and not (tmp_path / "o").exists()  # nothing was pulled or created


def test_build_script_never_overwrites_a_build(tmp_path: Path) -> None:
    out = tmp_path / "build"
    args = ("--image", f"{PIN_IMAGE}@sha256:{DIGEST}", "--out", str(out))
    assert _build(tmp_path, *args)[0].returncode == 0
    result, _log = _build(tmp_path, *args)
    assert result.returncode == 2 and "never overwritten" in result.stderr


def test_build_script_requires_apptainer_and_arguments(tmp_path: Path) -> None:
    args = ("--image", f"{PIN_IMAGE}@sha256:{DIGEST}", "--out", str(tmp_path / "o"))
    result, _log = _build(tmp_path, *args, with_apptainer=False)
    assert result.returncode == 2 and "apptainer is not on PATH" in result.stderr
    result, _log = _build(tmp_path, "--out", str(tmp_path / "o2"))
    assert result.returncode == 2 and "--image is required" in result.stderr
    result, _log = _build(tmp_path, "--bogus")
    assert result.returncode == 2 and "unknown argument" in result.stderr
