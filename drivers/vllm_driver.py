#!/usr/bin/env python3
"""vLLM driver: implements `drivers/README.md` (contract 1.1) for the vLLM CPU backend (WP-3.3).

Default mode `in-process` (ADR-004): one `vllm.v1.engine.async_llm.AsyncLLM` in this process,
prompts as `TokensPrompt` token ids, greedy, `ignore_eos`, exactly `--output-tokens` tokens per
request (`min_tokens == max_tokens`), `RequestOutputKind.DELTA`, `detokenize=False`,
`disable_log_stats=False`, prefix caching off, `max_num_seqs=1`. `t_token_ns[i]` is
`time.monotonic_ns()` read when the i-th
stream item arrives in this process. Engine-core timestamps (`first_token_ts`, `last_token_ts`,
engine-process `time.monotonic()`) are stored as secondary evidence in `engine_timestamps`; the
difference to the frontend stamp is the IPC overhead (VALIDATION V-VLLM-3).

A stream item that carries more than one token (DELTA outputs are merged when the consumer lags,
`vllm/v1/engine/output_processor.py:58-80`) gets ONE stamp for all its tokens: the stamps are never
spread, duplicated or interpolated. Every such item is counted and noted per request and in
`engine/driver.json`, and a warning goes to stderr. The trace validator then reports
`merged_stream_items` because there are fewer stamps than tokens.

Optional `--vllm-mode server`: starts (or attaches to, with `--server-url`) the OpenAI-compatible
server and streams `/v1/completions` with token-id prompts. Used as a cross-check of the transport
cost, never as a result (ADR-004).

Rules that come from earlier cluster work (ADR-004, ADR-007) and are enforced here, before anything
is loaded:
- `OMP_PROC_BIND` and `OMP_PLACES` must not be set (they collapse vLLM to one core);
- every `--expect-env NAME=VALUE` of the harness must hold in this process's environment
  (`VLLM_CPU_OMP_THREADS_BIND`, `VLLM_CPU_KVCACHE_SPACE`, `VLLM_ENABLE_V1_MULTIPROCESSING`, ...), so
  a container runtime that dropped or split a variable fails the run instead of measuring the
  wrong placement; the per-rank CPU counts of the thread bind must equal `--threads`;
- the executor must be `mp` (the OMP binding manager only runs there).

Brief §4.1 (every request starts with an empty KV cache, prefix caching off) is enforced twice:
prefix caching on in the engine config after load exits 4, and a request whose output reports
`num_cached_tokens > 0` is written as observed (with a `prefix_cache_hit` note, which the
`prefix_cache_off` check fails on) and then ends the run with exit 4. A flag that cannot be read
from the engine config is a structured warning in `engine/driver.json` `resolved.warnings`
(`prefix_caching_unverified`); the per-request hit check still runs.

Dependencies: Python standard library and `vllm` (imported lazily, so tests run without it). The
Python version of the pinned image is not verified; the code uses `from __future__ import
annotations` and nothing newer than Python 3.10 (vLLM v0.34.0 itself requires >= 3.11,
`pyproject.toml:34`). Guard `if __name__ == "__main__":` is required: the engine spawns processes.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import http.client
import json
import os
import re
import signal
import socket
import statistics
import struct
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

DRIVER_NAME = "vllm_driver"
DRIVER_VERSION = "1.0"
DRIVER_SOURCE = "drivers/vllm_driver.py"
CONTRACT_VERSION = "1.1"  # drivers/README.md
SCHEMA_VERSION = "1.0"
CLOCK = "CLOCK_MONOTONIC"
ENGINE_CLOCK_LABEL = (
    "engine-core time.monotonic() (CLOCK_MONOTONIC on Linux); "
    "same-host comparison with the frontend clock is not verified"
)

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_USAGE = 2
EXIT_INPUT = 3
EXIT_ENGINE = 4
EXIT_PIPE = 5
EXIT_COUNT = 6
EXIT_WRITE = 7

FORBIDDEN_ENV = ("OMP_PROC_BIND", "OMP_PLACES")
PREWARM_PREFIX_TOKENS = 1024  # ADR-013: the first min(input_tokens, 1024) prompt tokens
SERVED_MODEL_NAME = "bench"
ENV_RECORDED = (
    "VLLM_CPU_OMP_THREADS_BIND",
    "VLLM_CPU_KVCACHE_SPACE",
    "VLLM_ENABLE_V1_MULTIPROCESSING",
    "BENCH_VLLM_MEMORY_NODES",
    "CPU_VISIBLE_MEMORY_NODES",
    "VLLM_CPU_NUM_OF_RESERVED_CPU",
    "HF_HUB_OFFLINE",
    "LD_PRELOAD",
)


class DriverExit(Exception):
    """Stop with an exit code after finishing the files already started."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vllm_driver.py",
        description=f"vLLM driver (drivers/README.md contract {CONTRACT_VERSION}).",
    )
    add = parser.add_argument
    add("--run-id", required=True)
    add("--model", required=True, type=Path, help="Hugging Face snapshot directory")
    add("--manifest", required=True, type=Path)
    add("--manifest-sha256", required=True)
    add("--input-tokens", required=True, type=int)
    add("--output-tokens", required=True, type=int)
    add("--context-cap", required=True, type=int)
    add("--warmup-requests", required=True, type=int)
    add("--measured-requests", required=True, type=int)
    add("--prewarm-seconds", required=True, type=float)
    add("--perf-cycle", required=True)
    add("--threads", required=True, type=int, help="compute threads per rank")
    add("--output-dir", required=True, type=Path)
    add("--prefill-batch", type=int, default=None, help="max_num_batched_tokens")
    add("--control-pipe", type=Path, default=None)
    group = parser.add_argument_group("vLLM options")
    group.add_argument("--vllm-mode", choices=("in-process", "server"), default="in-process")
    group.add_argument("--tensor-parallel-size", type=int, default=1)
    group.add_argument("--dtype", default="auto", help="vLLM dtype: float32, bfloat16, auto, ...")
    group.add_argument("--max-num-seqs", type=int, default=1)
    group.add_argument(
        "--expect-module-sha256",
        action="append",
        default=[],
        metavar="MODULE=SHA256",
        help="a module the harness mounted (a patched variant); the driver refuses to run if the "
        "file Python imports for it has another sha256 (ADR-035)",
    )
    group.add_argument(
        "--expect-env",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="a variable the harness set; the driver refuses to run if it differs here",
    )
    group.add_argument("--server-url", default=None, help="server mode: attach, do not start")
    group.add_argument("--server-start-timeout", type=float, default=3600.0)
    group.add_argument("--server-probe-count", type=int, default=20)
    return parser


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(list(argv))
    problems = []
    if args.input_tokens < 1 or args.output_tokens < 1:
        problems.append("--input-tokens and --output-tokens must be >= 1")
    if args.warmup_requests < 0 or args.measured_requests < 1:
        problems.append("--warmup-requests must be >= 0 and --measured-requests >= 1")
    if args.prewarm_seconds < 0 or args.threads < 1:
        problems.append("--prewarm-seconds must be >= 0 and --threads >= 1")
    if args.input_tokens + args.output_tokens > args.context_cap:
        problems.append("input tokens + output tokens exceed --context-cap")
    cycle = [part.strip() for part in args.perf_cycle.split(",")]
    if not cycle or any(part not in ("mem", "compute", "none") for part in cycle):
        problems.append("--perf-cycle must be a comma list of mem, compute, none")
    if args.prefill_batch is not None and args.prefill_batch < 1:
        problems.append("--prefill-batch must be >= 1")
    if args.tensor_parallel_size < 1 or args.max_num_seqs < 1:
        problems.append("--tensor-parallel-size and --max-num-seqs must be >= 1")
    if args.max_num_seqs != 1:
        problems.append("--max-num-seqs must be 1 (brief 4.1: one request in flight)")
    for item in args.expect_module_sha256:
        name, _, digest = item.partition("=")
        if not name or not re.fullmatch(r"[0-9a-f]{64}", digest):
            problems.append(f"--expect-module-sha256 expects MODULE=<64 hex>, got {item!r}")
    for item in args.expect_env:
        if "=" not in item or not item.split("=", 1)[0]:
            problems.append(f"--expect-env expects NAME=VALUE, got {item!r}")
    if problems:
        parser.error("; ".join(problems))
    args.cycle = cycle
    return args


# --------------------------------------------------------------------------------------------------
# Small file helpers (stdlib only; they mirror bench.trace so the image needs no `bench` package)
# --------------------------------------------------------------------------------------------------


def write_json(path: Path, record: Any) -> None:
    target = Path(path)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def append_jsonl(path: Path, record: Any) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        handle.flush()


def prompt_sha256(ids: Sequence[int]) -> str:
    """sha256 of the little-endian uint32 bytes of `ids` (ADR-015)."""
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def parse_cpulist(text: str) -> list[int]:
    """`0-3,8,10-11` -> [0, 1, 2, 3, 8, 10, 11]."""
    cpus: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        low, _, high = part.partition("-")
        cpus.extend(range(int(low), int(high or low) + 1))
    return cpus


def marker(name: str, t_ns: int, index: int | None) -> dict[str, Any]:
    return {"name": name, "t_ns": t_ns, "request_index": index}


def flush_markers(path: Path, pending: list[dict[str, Any]]) -> None:
    for item in pending:
        append_jsonl(path, item)
    pending.clear()


def seconds_to_ns(value: Any) -> int | None:
    """Engine-core `time.monotonic()` seconds -> integer ns; `0.0` is vLLM's "not set"."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return int(round(value * 1e9))
    return None


# --------------------------------------------------------------------------------------------------
# Environment checks (ADR-004 driver rules)
# --------------------------------------------------------------------------------------------------


def check_modules(args: argparse.Namespace) -> list[str]:
    """Refuse to run when a mounted (patched) module is not the file Python imports: a wrong bind
    target would load the stock file under a patched label (brief 12.3, ADR-035). Returns notes."""
    import importlib.util

    notes = []
    for item in args.expect_module_sha256:
        name, _, expected = item.partition("=")
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError) as exc:
            raise DriverExit(EXIT_USAGE, f"cannot locate module {name}: {exc}") from exc
        origin = getattr(spec, "origin", None) if spec is not None else None
        if not origin or not Path(origin).is_file():
            raise DriverExit(EXIT_USAGE, f"module {name} has no source file to verify")
        actual = hashlib.sha256(Path(origin).read_bytes()).hexdigest()
        if actual != expected:
            raise DriverExit(
                EXIT_USAGE,
                f"module {name} is {origin} with sha256 {actual}, the harness mounted {expected}: "
                "the patched file is not what Python imports (bind target wrong?)",
            )
        notes.append(f"module {name} verified: {origin} sha256 {actual}")
    return notes


def check_environment(args: argparse.Namespace, environ: Mapping[str, str]) -> dict[str, str]:
    """Refuse a process environment that would measure the wrong thing. Returns the recorded
    subset of the environment."""
    for name in FORBIDDEN_ENV:
        if name in environ:
            raise DriverExit(
                EXIT_USAGE,
                f"{name} is set ({environ[name]!r}); it collapses vLLM to one core and must never "
                "be set for vLLM (ADR-004)",
            )
    for item in args.expect_env:
        name, _, value = item.partition("=")
        actual = environ.get(name)
        if actual != value:
            raise DriverExit(
                EXIT_USAGE,
                f"environment variable {name} is {actual!r} in the driver process, the harness "
                f"set {value!r}: the container runtime dropped or changed it",
            )
    bind = environ.get("VLLM_CPU_OMP_THREADS_BIND")
    if bind is not None and bind not in ("auto", "nobind"):
        ranks = bind.split("|")
        if len(ranks) != args.tensor_parallel_size:
            raise DriverExit(
                EXIT_USAGE,
                f"VLLM_CPU_OMP_THREADS_BIND has {len(ranks)} rank list(s) for "
                f"--tensor-parallel-size {args.tensor_parallel_size}",
            )
        try:
            counts = [len(parse_cpulist(rank)) for rank in ranks]
        except ValueError as exc:
            raise DriverExit(EXIT_USAGE, f"VLLM_CPU_OMP_THREADS_BIND is malformed: {exc}") from exc
        if any(count != args.threads for count in counts):
            raise DriverExit(
                EXIT_USAGE,
                f"VLLM_CPU_OMP_THREADS_BIND gives {counts} CPUs per rank, --threads is "
                f"{args.threads}",
            )
    return {name: environ[name] for name in ENV_RECORDED if name in environ}


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------


def load_inputs(args: argparse.Namespace) -> tuple[list[int], int]:
    """Read the manifest and the model's vocabulary size; verify the prompt hash and ids."""
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        ids = manifest["ids"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DriverExit(EXIT_INPUT, f"manifest unreadable: {exc!r}") from exc
    config_path = args.model / "config.json"
    try:
        vocab = json.loads(config_path.read_text(encoding="utf-8"))["vocab_size"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DriverExit(
            EXIT_INPUT, f"model snapshot has no readable vocab_size in {config_path}: {exc!r}"
        ) from exc
    if isinstance(vocab, bool) or not isinstance(vocab, int) or vocab < 1:
        raise DriverExit(EXIT_INPUT, f"vocab_size must be a positive integer, got {vocab!r}")
    if not isinstance(ids, list) or len(ids) < args.input_tokens:
        raise DriverExit(
            EXIT_INPUT, f"manifest has fewer than {args.input_tokens} ids (prompt longer than it)"
        )
    prompt = ids[: args.input_tokens]
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in prompt):
        raise DriverExit(EXIT_INPUT, "manifest ids must be integers >= 0")
    if prompt_sha256(prompt) != args.manifest_sha256:
        raise DriverExit(EXIT_INPUT, "manifest sha256 mismatch")
    if any(i >= vocab for i in prompt):
        raise DriverExit(EXIT_INPUT, f"a prompt token id is outside the vocabulary ({vocab})")
    return prompt, vocab


# --------------------------------------------------------------------------------------------------
# Control pipe (drivers/README.md section 3)
# --------------------------------------------------------------------------------------------------


class Pipe:
    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._out: TextIO | None = None
        self._in: TextIO | None = None

    def open(self) -> None:
        # Order avoids a deadlock: write end of to-harness first, then read end of to-driver.
        self._out = open(self._directory / "to-harness", "w", encoding="ascii")  # noqa: SIM115
        self._in = open(self._directory / "to-driver", encoding="ascii")  # noqa: SIM115

    def _send(self, line: str) -> None:
        assert self._out is not None
        try:
            self._out.write(line + "\n")
            self._out.flush()
        except (BrokenPipeError, OSError) as exc:
            raise DriverExit(EXIT_PIPE, f"control pipe closed by the harness: {exc}") from exc

    def wait_for_go(self, index: int) -> None:
        self._send(f"ready {index}")
        assert self._in is not None
        line = self._in.readline()
        if line.rstrip("\n") != f"go {index}":
            shown = "end of file" if not line else repr(line)
            raise DriverExit(EXIT_PIPE, f"expected 'go {index}', got {shown}")

    def finish(self, count: int) -> str | None:
        """Write `done n`, then wait for `bye` or end of file before tearing down (contract 1.1,
        `drivers/README.md` §2 step 6): the harness reads the process while it is alive. Returns a
        note for `engine/driver.json` on end of file; any other line exits 5."""
        self._send(f"done {count}")
        assert self._in is not None
        line = self._in.readline()
        if not line:
            return (
                f"control pipe: end of file instead of 'bye' after 'done {count}' "
                "(the harness closed its end)"
            )
        if line.rstrip("\n") != "bye":
            raise DriverExit(EXIT_PIPE, f"expected 'bye', got {line!r}")
        return None

    def close(self) -> None:
        for handle in (self._out, self._in):
            if handle is not None:
                try:
                    handle.close()
                except OSError:
                    pass


# --------------------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class Item:
    """One stream item as received: the stamp, the tokens it carried, engine-core evidence."""

    t_ns: int
    token_ids: list[int]
    finished: bool = False
    engine_first_ts: float | None = None  # engine-core monotonic seconds (in-process mode only)
    engine_last_ts: float | None = None
    num_cached_tokens: int | None = None


class VllmApi:
    """The few vLLM calls the driver makes, imported lazily. Tests replace `load_api`.

    API facts relied on (vLLM v0.34.0 = 62d4bc3c, cited in docs/engines/vllm.md):
    `AsyncEngineArgs` (`vllm/engine/arg_utils.py:3281`), `AsyncLLM.from_engine_args`
    (`vllm/v1/engine/async_llm.py:280`), `AsyncLLM.generate` (`async_llm.py:740`),
    `TokensPrompt` (`vllm/inputs/llm.py:111`),
    `SamplingParams` / `RequestOutputKind` (`vllm/sampling_params.py:208,308-339,382`).
    """

    def __init__(self) -> None:
        import vllm  # noqa: PLC0415
        from vllm import SamplingParams  # noqa: PLC0415
        from vllm.engine.arg_utils import AsyncEngineArgs  # noqa: PLC0415
        from vllm.inputs import TokensPrompt  # noqa: PLC0415
        from vllm.sampling_params import RequestOutputKind  # noqa: PLC0415
        from vllm.v1.engine.async_llm import AsyncLLM  # noqa: PLC0415

        self.version = getattr(vllm, "__version__", None)
        self._args, self._llm = AsyncEngineArgs, AsyncLLM
        self._prompt, self._sampling, self._kind = TokensPrompt, SamplingParams, RequestOutputKind

    def create_engine(self, **engine_args: Any) -> Any:
        return self._llm.from_engine_args(self._args(**engine_args))

    def tokens_prompt(self, ids: list[int]) -> Any:
        return self._prompt(prompt_token_ids=ids)

    def sampling_params(self, max_tokens: int) -> Any:
        return self._sampling(
            temperature=0.0,
            max_tokens=max_tokens,
            min_tokens=max_tokens,
            ignore_eos=True,
            detokenize=False,
            output_kind=self._kind.DELTA,
        )


def load_api() -> VllmApi:
    try:
        return VllmApi()
    except ImportError as exc:
        raise DriverExit(EXIT_ENGINE, f"vllm cannot be imported: {exc}") from exc


def _dtype_name(value: Any) -> str | None:
    """`torch.float32` -> `f32`; anything unknown -> None (never guessed)."""
    text = str(value).removeprefix("torch.")
    return {
        "float32": "f32",
        "float": "f32",
        "bfloat16": "bf16",
        "float16": "f16",
        "half": "f16",
    }.get(text)


class InProcessBackend:
    mode = "in-process"

    def __init__(self, api: Any, args: argparse.Namespace) -> None:
        self.api, self.args, self.engine = api, args, None
        self.notes: list[str] = []
        self.warnings: list[dict[str, Any]] = []  # {code, message, fields}, results-format §4.1

    async def start(self) -> None:
        args = self.args
        settings: dict[str, Any] = {
            "model": str(args.model),
            "dtype": args.dtype,
            "max_model_len": args.context_cap,
            "enable_prefix_caching": False,
            "max_num_seqs": args.max_num_seqs,
            "tensor_parallel_size": args.tensor_parallel_size,
            "disable_log_stats": False,
            # "vllm": do not read generation_config.json (vllm/config/model.py:372-378)
            "generation_config": "vllm",
        }
        if args.prefill_batch is not None:
            settings["max_num_batched_tokens"] = args.prefill_batch
        try:
            self.engine = self.api.create_engine(**settings)
        except Exception as exc:  # engine load failure, any cause
            raise DriverExit(
                EXIT_ENGINE, f"engine load failed: {type(exc).__name__}: {exc}"
            ) from exc

    def engine_info(self) -> dict[str, Any]:
        return {
            "name": "vllm",
            "version": getattr(self.api, "version", None),
            "mode": self.mode,
            "python": sys.version.split()[0],
        }

    def resolved(self) -> dict[str, Any]:
        """What the engine reports it uses (read from its config after load); unknown -> None."""
        config = getattr(self.engine, "vllm_config", None)
        model = getattr(config, "model_config", None)
        cache = getattr(config, "cache_config", None)
        sched = getattr(config, "scheduler_config", None)
        par = getattr(config, "parallel_config", None)
        cache_dtype = getattr(cache, "cache_dtype", None)
        model_dtype = getattr(model, "dtype", None)
        # `auto` resolves to the model dtype (vllm/utils/torch_utils.py:539-545).
        kv_dtype = _dtype_name(model_dtype) if cache_dtype == "auto" else cache_dtype
        return {
            "model_dtype": None if model_dtype is None else str(model_dtype).removeprefix("torch."),
            "kv_cache_dtype_setting": cache_dtype,
            "kv_dtype": kv_dtype,
            "max_model_len": getattr(model, "max_model_len", None),
            "max_num_batched_tokens": getattr(sched, "max_num_batched_tokens", None),
            "max_num_seqs": getattr(sched, "max_num_seqs", None),
            "enable_chunked_prefill": getattr(sched, "enable_chunked_prefill", None),
            "enable_prefix_caching": getattr(cache, "enable_prefix_caching", None),
            "block_size": getattr(cache, "block_size", None),
            "kv_cache_memory_bytes": getattr(cache, "kv_cache_memory_bytes", None),
            "tensor_parallel_size": getattr(par, "tensor_parallel_size", None),
            "distributed_executor_backend": getattr(par, "distributed_executor_backend", None),
            "output_kind": "DELTA",
            "detokenize": False,
        }

    def check_resolved(self, resolved: Mapping[str, Any]) -> None:
        backend = resolved.get("distributed_executor_backend")
        if backend is not None and backend != "mp":
            raise DriverExit(
                EXIT_ENGINE,
                f"the engine uses executor {backend!r}, expected 'mp': the OMP thread binding only "
                "runs under the multiprocess executor (vllm/platforms/cpu.py:349-357), so the "
                "placement would not be applied",
            )
        if resolved.get("enable_prefix_caching") not in (False, None):
            raise DriverExit(EXIT_ENGINE, "prefix caching is on after load; it must be off")
        if resolved.get("enable_prefix_caching") is None:
            message = (
                "enable_prefix_caching is not readable from the engine config "
                "(vllm_config.cache_config): prefix caching off is not verified; every request is "
                "still checked for cached prompt tokens"
            )
            self.warnings.append(
                {
                    "code": "prefix_caching_unverified",
                    "message": message,
                    "fields": ["resolved.enable_prefix_caching"],
                }
            )
            self.notes.append(f"prefix_caching_unverified: {message}")
            print(f"vllm_driver: WARNING {message}", file=sys.stderr, flush=True)

    def open(self, request_id: str, ids: list[int], max_tokens: int) -> AsyncIterator[Item]:
        """Build the request (untimed) and return the item stream. Nothing is sent until the
        caller awaits the first item: `t_submit` is read right before that (before `add_request`).
        """
        prompt = self.api.tokens_prompt(ids)
        params = self.api.sampling_params(max_tokens)
        generator = self.engine.generate(prompt, params, request_id)
        return self._items(generator)

    @staticmethod
    async def _items(generator: Any) -> AsyncIterator[Item]:
        async for out in generator:
            stamp = time.monotonic_ns()
            outputs = getattr(out, "outputs", None) or []
            token_ids = list(outputs[0].token_ids) if outputs else []
            metrics = getattr(out, "metrics", None)
            yield Item(
                t_ns=stamp,
                token_ids=token_ids,
                finished=bool(getattr(out, "finished", False)),
                engine_first_ts=getattr(metrics, "first_token_ts", None),
                engine_last_ts=getattr(metrics, "last_token_ts", None),
                num_cached_tokens=getattr(out, "num_cached_tokens", None),
            )

    async def close(self) -> None:
        engine, self.engine = self.engine, None
        if engine is not None:
            try:
                engine.shutdown()
            except Exception as exc:  # teardown must not hide the run's own result
                print(f"vllm_driver: engine shutdown failed: {exc!r}", file=sys.stderr)


class ServerBackend:
    """Cross-check path: OpenAI-compatible server + streaming client (ADR-004 option c)."""

    mode = "server"

    def __init__(self, args: argparse.Namespace, environ: Mapping[str, str]) -> None:
        self.args, self.environ = args, environ
        self.process: subprocess.Popen[bytes] | None = None
        self.host, self.port = "127.0.0.1", 0
        self.probe_rtt_ns: list[int] = []
        self.notes: list[str] = [
            "server mode is a transport cross-check, not a result (ADR-004)",
            "server mode: max_num_batched_tokens is the server default unless --prefill-batch is "
            "given (2048 x TP at the pin, arg_utils.py:3066-3075); it is not read back",
            "server mode has no engine-core timestamps",
        ]

    def _server_argv(self) -> list[str]:
        args = self.args
        argv = [
            sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(args.model),
            "--host", self.host, "--port", str(self.port),
            "--served-model-name", SERVED_MODEL_NAME,
            "--dtype", args.dtype,
            "--max-model-len", str(args.context_cap),
            "--max-num-seqs", str(args.max_num_seqs),
            "--tensor-parallel-size", str(args.tensor_parallel_size),
            "--no-enable-prefix-caching",
            "--generation-config", "vllm",
        ]  # fmt: skip
        if args.prefill_batch is not None:
            argv += ["--max-num-batched-tokens", str(args.prefill_batch)]
        return argv

    async def start(self) -> None:
        args = self.args
        if args.server_url:
            match = re.fullmatch(r"https?://([^:/]+):(\d+)/?", args.server_url)
            if match is None:
                raise DriverExit(
                    EXIT_USAGE, f"--server-url must be http://HOST:PORT, got {args.server_url!r}"
                )
            self.host, self.port = match.group(1), int(match.group(2))
        else:
            with socket.socket() as probe:
                probe.bind((self.host, 0))
                self.port = probe.getsockname()[1]
            self.process = subprocess.Popen(self._server_argv(), env=dict(self.environ))
        deadline = time.monotonic() + args.server_start_timeout
        while True:
            if self.process is not None and self.process.poll() is not None:
                raise DriverExit(EXIT_ENGINE, f"server exited with {self.process.returncode}")
            try:
                if self._get("/health") == 200:
                    break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise DriverExit(EXIT_ENGINE, "server did not become healthy in time")
            await asyncio.sleep(0.5)
        self._probe()

    def _get(self, path: str) -> int:
        connection = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            response.read()
            return response.status
        finally:
            connection.close()

    def _probe(self) -> None:
        """Idle HTTP round trips to /health: a lower bound of the transport cost, NOT the
        streaming overhead and not attributable to the engine."""
        for _ in range(self.args.server_probe_count):
            start = time.monotonic_ns()
            try:
                self._get("/health")
            except OSError:
                self.notes.append("transport probe failed; server_probe_rtt_ns is incomplete")
                return
            self.probe_rtt_ns.append(time.monotonic_ns() - start)

    def engine_info(self) -> dict[str, Any]:
        return {
            "name": "vllm",
            "version": None,
            "mode": self.mode,
            "python": sys.version.split()[0],
        }

    def resolved(self) -> dict[str, Any]:
        probes = self.probe_rtt_ns
        return {
            "model_dtype": None,
            "kv_dtype": None,
            "max_model_len": self.args.context_cap,
            "max_num_batched_tokens": self.args.prefill_batch,
            "enable_prefix_caching": False,
            "tensor_parallel_size": self.args.tensor_parallel_size,
            "server_endpoint": f"http://{self.host}:{self.port}",
            "server_probe_rtt_ns": {
                "n": len(probes),
                "min": min(probes) if probes else None,
                "median": int(statistics.median(probes)) if probes else None,
                "max": max(probes) if probes else None,
            },
        }

    def check_resolved(self, resolved: Mapping[str, Any]) -> None:
        del resolved

    def open(self, request_id: str, ids: list[int], max_tokens: int) -> AsyncIterator[Item]:
        del request_id
        body = json.dumps(
            {
                "model": SERVED_MODEL_NAME,
                "prompt": ids,
                "max_tokens": max_tokens,
                "min_tokens": max_tokens,
                "temperature": 0,
                "ignore_eos": True,
                "stream": True,
                "return_token_ids": True,
            }
        ).encode("utf-8")
        return self._items(body)

    async def _items(self, body: bytes) -> AsyncIterator[Item]:
        connection = http.client.HTTPConnection(self.host, self.port, timeout=3600)
        try:
            connection.request(
                "POST", "/v1/completions", body, {"Content-Type": "application/json"}
            )
            response = connection.getresponse()
            if response.status != 200:
                detail = response.read(500).decode("utf-8", "replace")
                raise DriverExit(EXIT_ENGINE, f"server answered {response.status}: {detail}")
            while True:
                line = response.readline()
                stamp = time.monotonic_ns()
                if not line:
                    return
                text = line.decode("utf-8", "replace").strip()
                if not text.startswith("data:"):
                    continue
                payload = text[5:].strip()
                if payload == "[DONE]":
                    return
                try:
                    choice = json.loads(payload)["choices"][0]
                except (ValueError, KeyError, IndexError):
                    continue  # a usage-only or keep-alive chunk: carries no token
                yield Item(
                    t_ns=stamp,
                    token_ids=list(choice.get("token_ids") or []),
                    finished=choice.get("finish_reason") is not None,
                )
        finally:
            connection.close()

    async def close(self) -> None:
        process, self.process = self.process, None
        if process is None:
            return
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


# --------------------------------------------------------------------------------------------------
# One request
# --------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class RequestStats:
    items: int = 0
    merged_items: int = 0
    merged_extra_tokens: int = 0
    empty_items: int = 0
    prefix_cache_hits: int = 0
    first_token_ipc_ns: int | None = None
    last_token_ipc_ns: int | None = None


@dataclass(slots=True)
class Totals:
    requests: int = 0
    requests_with_merged_items: int = 0
    merged_items: int = 0
    merged_extra_tokens: int = 0
    prefix_cache_hit_requests: int = 0
    first_token_ipc_ns: list[int] = field(default_factory=list)
    last_token_ipc_ns: list[int] = field(default_factory=list)


async def run_request(
    backend: Any,
    args: argparse.Namespace,
    prompt: list[int],
    index: int,
    kind: str,
    perf_group: str | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], RequestStats]:
    """Run one request and return its trace line, its markers and what it observed. No file I/O
    between `t_submit` and `t_done`."""
    markers = [marker("request_start", time.monotonic_ns(), index)]
    gc.collect()  # untimed; the collector stays off inside the timed window
    stream = backend.open(f"{args.run_id}:{index}", list(prompt), args.output_tokens)
    stamps: list[int] = []
    tokens: list[int] = []
    stats = RequestStats()
    engine_first: float | None = None
    engine_last: float | None = None
    gc.disable()
    try:
        # --- timed window -------------------------------------------------------------------
        t_submit = time.monotonic_ns()
        async for item in stream:
            count = len(item.token_ids)
            stats.items += 1
            if item.num_cached_tokens:
                stats.prefix_cache_hits = max(stats.prefix_cache_hits, item.num_cached_tokens)
            if count == 0:
                stats.empty_items += 1  # e.g. a final item that only carries finish_reason
                continue
            stamps.append(item.t_ns)  # one stamp per item, whatever it carries
            tokens.extend(item.token_ids)
            if count > 1:
                stats.merged_items += 1
                stats.merged_extra_tokens += count - 1
            if item.engine_first_ts and engine_first is None:
                engine_first = item.engine_first_ts
            if item.engine_last_ts:
                engine_last = item.engine_last_ts
        # --------------------------------------------------------------------------------------
    finally:
        gc.enable()
    if not stamps:
        raise DriverExit(EXIT_ENGINE, f"request {index} produced no token")
    t_first, t_done = stamps[0], stamps[-1]
    first_ns, last_ns = seconds_to_ns(engine_first), seconds_to_ns(engine_last)
    if first_ns is not None:
        stats.first_token_ipc_ns = t_first - first_ns
    if last_ns is not None:
        stats.last_token_ipc_ns = t_done - last_ns
    notes = _request_notes(stats, len(stamps), len(tokens), first_ns is None)
    request: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": args.run_id,
        "request_index": index,
        "kind": kind,
        "perf_group": perf_group,
        "prompt_tokens": args.input_tokens,
        "output_tokens_requested": args.output_tokens,
        "manifest_sha256": args.manifest_sha256,
        "t_submit_ns": t_submit,
        "t_first_token_ns": t_first,
        "t_token_ns": stamps,
        "t_done_ns": t_done,
        "token_ids": tokens,
        "clock": CLOCK,
    }
    if backend.mode == "in-process":
        request["engine_timestamps"] = {
            "clock": ENGINE_CLOCK_LABEL,
            "first_token_ns": first_ns,
            "last_token_ns": last_ns,
            "frontend_minus_engine_first_token_ns": stats.first_token_ipc_ns,
            "frontend_minus_engine_last_token_ns": stats.last_token_ipc_ns,
        }
    if notes:
        request["notes"] = notes
    markers.append(marker("prefill_start", t_submit, index))
    markers.append(marker("first_token", t_first, index))
    markers.append(marker("decode_end", t_done, index))
    return request, markers, stats


def _request_notes(stats: RequestStats, stamps: int, tokens: int, no_engine_ts: bool) -> list[str]:
    notes = []
    if stats.merged_items:
        notes.append(
            f"merged_stream_items: {stats.merged_items} of {stats.items} stream items carried "
            f"more than one token ({stats.merged_extra_tokens} tokens share a stamp with another "
            f"token); {stamps} stamps for {tokens} tokens, none were spread or invented"
        )
    if stats.empty_items:
        notes.append(f"{stats.empty_items} stream item(s) carried no token and got no stamp")
    if stats.prefix_cache_hits:
        notes.append(
            f"prefix_cache_hit: the engine reports {stats.prefix_cache_hits} cached prompt tokens"
        )
    if no_engine_ts:
        notes.append("engine-core timestamps unavailable for this request")
    return notes


# --------------------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------------------


async def prewarm(backend: Any, args: argparse.Namespace, prompt: list[int]) -> int:
    """ADR-013: repeated one-token requests with the first min(input, 1024) prompt tokens until at
    least `--prewarm-seconds` have passed. Returns the number of prewarm requests."""
    prefix = prompt[: min(len(prompt), PREWARM_PREFIX_TOKENS)]
    deadline = time.monotonic() + args.prewarm_seconds
    count = 0
    while time.monotonic() < deadline:
        async for _item in backend.open(f"{args.run_id}:prewarm-{count}", list(prefix), 1):
            pass
        count += 1
    return count


def _summarize(values: list[int]) -> dict[str, int | None]:
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {
        "n": len(values),
        "min": min(values),
        "median": int(statistics.median(values)),
        "max": max(values),
    }


async def run(
    args: argparse.Namespace,
    argv: Sequence[str],
    environ: Mapping[str, str],
    out: Path,
    start: dict[str, int],
) -> int:
    notes: list[str] = []
    totals = Totals()
    pipe: Pipe | None = None
    backend: Any = None
    resolved: dict[str, Any] = {}
    env_recorded: dict[str, str] = {}
    warnings: list[dict[str, Any]] = []
    engine_info: dict[str, Any] | None = None
    prewarm_requests = 0
    code = EXIT_OK
    markers_path, requests_path = out / "markers.jsonl", out / "requests.jsonl"
    pending: list[dict[str, Any]] = []
    try:
        env_recorded = check_environment(args, environ)
        notes.extend(check_modules(args))
        prompt, _vocab = load_inputs(args)  # vocabulary already checked against the prompt
        if args.vllm_mode == "server":
            backend = ServerBackend(args, environ)
        else:
            backend = InProcessBackend(load_api(), args)
        pending.append(marker("load_start", time.monotonic_ns(), None))
        await backend.start()
        pending.append(marker("load_end", time.monotonic_ns(), None))
        flush_markers(markers_path, pending)
        engine_info = backend.engine_info()
        resolved = backend.resolved()
        try:
            backend.check_resolved(resolved)
        finally:
            notes.extend(backend.notes)
            warnings.extend(getattr(backend, "warnings", []))

        pending.append(marker("prewarm_start", time.monotonic_ns(), None))
        prewarm_requests = await prewarm(backend, args, prompt)
        pending.append(marker("prewarm_end", time.monotonic_ns(), None))
        flush_markers(markers_path, pending)

        if args.control_pipe is not None:
            pipe = Pipe(args.control_pipe)
            pipe.open()
        total = args.warmup_requests + args.measured_requests
        mismatched = False
        for index in range(total):
            if pipe is not None:
                pipe.wait_for_go(index)
            warmup = index < args.warmup_requests
            kind = "warmup" if warmup else "measured"
            group = None if warmup else args.cycle[(index - args.warmup_requests) % len(args.cycle)]
            request, markers, stats = await run_request(backend, args, prompt, index, kind, group)
            totals.requests += 1
            if stats.merged_items:
                totals.requests_with_merged_items += 1
                totals.merged_items += stats.merged_items
                totals.merged_extra_tokens += stats.merged_extra_tokens
                print(
                    f"vllm_driver: WARNING request {index}: {stats.merged_items} merged stream "
                    f"item(s) ({stats.merged_extra_tokens} tokens share a stamp)",
                    file=sys.stderr,
                    flush=True,
                )
            if stats.prefix_cache_hits:
                totals.prefix_cache_hit_requests += 1
            if stats.first_token_ipc_ns is not None:
                totals.first_token_ipc_ns.append(stats.first_token_ipc_ns)
            if stats.last_token_ipc_ns is not None:
                totals.last_token_ipc_ns.append(stats.last_token_ipc_ns)
            mismatched |= len(request["token_ids"]) != args.output_tokens
            pending.extend(markers)
            append_jsonl(requests_path, request)
            flush_markers(markers_path, pending)
            if stats.prefix_cache_hits:  # brief 4.1: written as observed above, then the run fails
                raise DriverExit(
                    EXIT_ENGINE,
                    f"request {index}: the engine reports {stats.prefix_cache_hits} cached prompt "
                    "tokens although prefix caching is off; brief 4.1 requires an empty KV cache "
                    "for every request (the request is written as observed, no further request "
                    "runs)",
                )
        if pipe is not None and (note := pipe.finish(total)) is not None:
            notes.append(note)
        if mismatched:
            code = EXIT_COUNT
            notes.append("at least one request produced a different number of tokens")
    except DriverExit as exc:
        print(f"vllm_driver: {exc.message}", file=sys.stderr)
        notes.append(exc.message)
        code = exc.code
        if pending:
            try:
                flush_markers(markers_path, pending)
            except OSError:
                pass
    except OSError as exc:
        print(f"vllm_driver: cannot write an output file: {exc}", file=sys.stderr)
        code = EXIT_WRITE
    finally:
        if pipe is not None:
            pipe.close()
        if backend is not None:
            await backend.close()
    if totals.merged_items:
        notes.append(
            f"merged_stream_items: {totals.merged_items} stream items in "
            f"{totals.requests_with_merged_items} of {totals.requests} requests carried more than "
            "one token; each got one stamp (never spread)"
        )
    if totals.prefix_cache_hit_requests:
        notes.append(
            f"prefix_cache_hit: {totals.prefix_cache_hit_requests} request(s) report cached "
            "prompt tokens although prefix caching is off"
        )
    if totals.requests and not totals.first_token_ipc_ns and args.vllm_mode == "in-process":
        notes.append("no engine-core timestamps were exposed: IPC overhead is null")
    summary = {
        "requests_observed": totals.requests,
        "requests_with_merged_items": totals.requests_with_merged_items,
        "merged_items": totals.merged_items,
        "merged_extra_tokens": totals.merged_extra_tokens,
        "prewarm_requests": prewarm_requests,
        "frontend_minus_engine_first_token_ns": _summarize(totals.first_token_ipc_ns),
        "frontend_minus_engine_last_token_ns": _summarize(totals.last_token_ipc_ns),
    }
    try:
        finish(
            args, argv, start, out, engine_info, resolved, env_recorded, summary, notes, warnings
        )
    except OSError as exc:
        print(f"vllm_driver: cannot write an output file: {exc}", file=sys.stderr)
        return EXIT_WRITE
    return code


def finish(
    args: argparse.Namespace,
    argv: Sequence[str],
    start: dict[str, int],
    out: Path,
    engine_info: dict[str, Any] | None,
    resolved: Mapping[str, Any],
    env_recorded: Mapping[str, str],
    summary: Mapping[str, Any],
    notes: list[str],
    warnings: Sequence[Mapping[str, Any]] = (),
) -> None:
    write_json(
        out / "clock.json",
        {
            "schema_version": SCHEMA_VERSION,
            "clock": CLOCK,
            "start": start,
            "end": {"realtime_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()},
        },
    )
    all_resolved = {
        "threads": args.threads,
        "prefill_batch": resolved.get("max_num_batched_tokens"),
        "context_cap": args.context_cap,
        "kv_dtype": resolved.get("kv_dtype"),
        "mode": args.vllm_mode,
        "dtype_requested": args.dtype,
        "seed_note": "greedy: temperature=0 (tie-break is the engine's; not verified)",
        "gc_during_timed_window": "disabled (gc.collect() before each request)",
        "env": dict(env_recorded),
        **{k: v for k, v in resolved.items() if k not in ("kv_dtype",)},
        "stream": dict(summary),
        "warnings": [dict(w) for w in warnings],
    }
    write_json(
        out / "engine" / "driver.json",
        {
            "schema_version": SCHEMA_VERSION,
            "driver": {
                "name": DRIVER_NAME,
                "version": DRIVER_VERSION,
                "source": DRIVER_SOURCE,
                "contract": CONTRACT_VERSION,
            },
            "engine": engine_info,
            "argv": [sys.argv[0], *argv],  # contract: argv[0] included
            "resolved": all_resolved,
            "notes": notes,
        },
    )


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    environ = os.environ if environ is None else environ
    args = parse_args(argv)
    out: Path = args.output_dir
    try:
        (out / "engine").mkdir(parents=True, exist_ok=True)
        start = {"realtime_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()}
        write_json(
            out / "clock.json",
            {"schema_version": SCHEMA_VERSION, "clock": CLOCK, "start": start, "end": None},
        )
    except OSError as exc:
        print(f"vllm_driver: cannot write the output directory: {exc}", file=sys.stderr)
        return EXIT_WRITE
    return asyncio.run(run(args, argv, environ, out, start))


if __name__ == "__main__":
    sys.exit(main())
