"""The fake engine's driver: a real program that implements `drivers/README.md` with synthetic work.

Run it as `python -m bench.engines.fake_driver <driver options>`. It reads the manifest, "loads" a
model (a tiny JSON file with a vocabulary size), "prewarms" by sleeping, then runs W + R requests
whose per-token timing is a configurable sleep with jitter, taken from the real monotonic clock.
Token ids are a deterministic hash of the prompt and the position, always inside the vocabulary.

Every number it writes is synthetic: it proves that the harness, the trace validator and the store
work, never anything about performance (CLAUDE.md rule 2).

Failure injection (`--fake-fail MODE`, at request `--fake-fail-request K`), for tests:

- `token_count`: the request ends one token short (exit code 6, all lines written);
- `merged_item`: one stream stamp is missing, as when a stream item carried two tokens (exit 0);
- `non_monotonic`: one stamp goes backwards (exit 0);
- `crash`: the process kills itself with SIGKILL before writing request K;
- `error`: an engine error before request K (exit 4).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import signal
import struct
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from ..trace import (
    CLOCK,
    CLOCK_FILE,
    MARKERS_FILE,
    REQUESTS_FILE,
    TRACE_SCHEMA_VERSION,
    append_jsonl,
    write_json,
)

__all__ = ["CONTRACT_VERSION", "DRIVER_NAME", "DRIVER_VERSION", "FAIL_MODES", "main", "token_id"]

DRIVER_NAME = "fake_driver"
DRIVER_VERSION = "1.0"
CONTRACT_VERSION = "1.1"  # drivers/README.md
FAIL_MODES = ("none", "token_count", "merged_item", "non_monotonic", "crash", "error")

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_USAGE = 2
EXIT_INPUT = 3
EXIT_ENGINE = 4
EXIT_PIPE = 5
EXIT_COUNT = 6
EXIT_WRITE = 7


class DriverExit(Exception):
    """Stop with an exit code after finishing the files already started."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def token_id(prompt_sha256: str, position: int, vocab_size: int) -> int:
    """Deterministic generated token at `position`: a hash of the prompt and the position."""
    digest = hashlib.sha256(f"{prompt_sha256}:{position}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little") % vocab_size


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m bench.engines.fake_driver",
        description="Fake engine driver (drivers/README.md contract, synthetic timing).",
    )
    add = parser.add_argument
    add("--run-id", required=True)
    add("--model", required=True, type=Path)
    add("--manifest", required=True, type=Path)
    add("--manifest-sha256", required=True)
    add("--input-tokens", required=True, type=int)
    add("--output-tokens", required=True, type=int)
    add("--context-cap", required=True, type=int)
    add("--warmup-requests", required=True, type=int)
    add("--measured-requests", required=True, type=int)
    add("--prewarm-seconds", required=True, type=float)
    add("--perf-cycle", required=True)
    add("--threads", required=True, type=int)
    add("--output-dir", required=True, type=Path)
    add("--prefill-batch", type=int, default=None)
    add("--control-pipe", type=Path, default=None)
    fake = parser.add_argument_group("fake engine options (synthetic timing and failure injection)")
    fake.add_argument("--fake-load-ms", type=float, default=2.0)
    fake.add_argument("--fake-prefill-ms-per-token", type=float, default=0.02)
    fake.add_argument("--fake-decode-ms", type=float, default=0.3)
    fake.add_argument("--fake-jitter", type=float, default=0.1, help="relative, in [0, 1)")
    fake.add_argument("--fake-seed", type=int, default=0)
    fake.add_argument("--fake-fail", choices=FAIL_MODES, default="none")
    fake.add_argument("--fake-fail-request", type=int, default=1)
    args = parser.parse_args(argv)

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
    if not 0.0 <= args.fake_jitter < 1.0:
        problems.append("--fake-jitter must be in [0, 1)")
    if args.prefill_batch is not None and args.prefill_batch < 1:
        problems.append("--prefill-batch must be >= 1")
    if problems:
        parser.error("; ".join(problems))
    args.cycle = cycle
    return args


def _prompt_sha256(ids: Sequence[int]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


class _Pipe:
    """The driver side of the control pipe (`drivers/README.md` §3)."""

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


def _sleep_s(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


def _load_inputs(args: argparse.Namespace) -> tuple[list[int], int]:
    """Read the manifest and the fake model; verify the prompt hash and the vocabulary."""
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        ids = manifest["ids"]
        model = json.loads(args.model.read_text(encoding="utf-8"))
        vocab = model["vocab_size"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DriverExit(EXIT_INPUT, f"model or manifest unreadable: {exc!r}") from exc
    if not isinstance(vocab, int) or vocab < 1:
        raise DriverExit(EXIT_INPUT, f"model vocab_size must be a positive integer, got {vocab!r}")
    if not isinstance(ids, list) or len(ids) < args.input_tokens:
        raise DriverExit(
            EXIT_INPUT, f"manifest has fewer than {args.input_tokens} ids (prompt longer than it)"
        )
    prompt = ids[: args.input_tokens]
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in prompt):
        raise DriverExit(EXIT_INPUT, "manifest ids must be integers >= 0")
    if _prompt_sha256(prompt) != args.manifest_sha256:
        raise DriverExit(EXIT_INPUT, "manifest sha256 mismatch")
    if any(i >= vocab for i in prompt):
        raise DriverExit(EXIT_INPUT, f"a prompt token id is outside the vocabulary ({vocab})")
    return prompt, vocab


def _request(
    args: argparse.Namespace, index: int, vocab: int, rng: random.Random
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one synthetic request and return its trace line and its markers."""
    kind = "warmup" if index < args.warmup_requests else "measured"
    perf_group = (
        None if kind == "warmup" else args.cycle[(index - args.warmup_requests) % len(args.cycle)]
    )
    fail = args.fake_fail if index == _fail_index(args) else "none"

    def jitter() -> float:
        return 1.0 + args.fake_jitter * (2.0 * rng.random() - 1.0)

    markers: list[dict[str, Any]] = []
    markers.append(_marker("request_start", time.monotonic_ns(), index))
    generated = args.output_tokens - 1 if fail == "token_count" else args.output_tokens
    generated = max(generated, 1)  # at least the first token, so the line stays well formed

    # --- timed window: no file I/O from here to t_done -----------------------------------------
    t_submit = time.monotonic_ns()
    _sleep_s(args.fake_prefill_ms_per_token * args.input_tokens * jitter() / 1000.0)
    stamps = [time.monotonic_ns()]
    for _ in range(generated - 1):
        _sleep_s(args.fake_decode_ms * jitter() / 1000.0)
        stamps.append(time.monotonic_ns())
    # --------------------------------------------------------------------------------------------

    tokens = [token_id(args.manifest_sha256, position, vocab) for position in range(generated)]
    t_first = stamps[0]
    if fail == "merged_item" and len(stamps) > 2:
        del stamps[len(stamps) // 2]  # a stream item that carried two tokens: one stamp too few
    elif fail == "non_monotonic" and len(stamps) > 2:
        middle = len(stamps) // 2
        stamps[middle] = stamps[middle - 1] - 1_000
    t_done = stamps[-1]
    request = {
        "schema_version": TRACE_SCHEMA_VERSION,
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
    if fail != "none":
        request["notes"] = [f"fake failure injected: {fail}"]
    markers.append(_marker("prefill_start", t_submit, index))
    markers.append(_marker("first_token", t_first, index))
    markers.append(_marker("decode_end", t_done, index))
    return request, markers


def _fail_index(args: argparse.Namespace) -> int:
    total = args.warmup_requests + args.measured_requests
    return min(max(args.fake_fail_request, 0), total - 1)


def _marker(name: str, t_ns: int, index: int | None) -> dict[str, Any]:
    return {"name": name, "t_ns": t_ns, "request_index": index}


def _flush_markers(path: Path, pending: list[dict[str, Any]]) -> None:
    for marker in pending:
        append_jsonl(path, marker)
    pending.clear()


def _finish(
    args: argparse.Namespace,
    argv: Sequence[str],
    start: dict[str, int],
    vocab: int | None,
    notes: list[str],
) -> None:
    realtime, monotonic = time.time_ns(), time.monotonic_ns()
    write_json(
        args.output_dir / CLOCK_FILE,
        {
            "schema_version": TRACE_SCHEMA_VERSION,
            "clock": CLOCK,
            "start": start,
            "end": {"realtime_ns": realtime, "monotonic_ns": monotonic},
        },
    )
    write_json(
        args.output_dir / "engine" / "driver.json",
        {
            "schema_version": TRACE_SCHEMA_VERSION,
            "driver": {
                "name": DRIVER_NAME,
                "version": DRIVER_VERSION,
                "source": "src/bench/engines/fake_driver.py",
                "contract": CONTRACT_VERSION,
            },
            "engine": None,
            "argv": [sys.argv[0], *argv],  # contract: argv[0] included
            "resolved": {
                "threads": args.threads,
                "prefill_batch": args.prefill_batch,
                "context_cap": args.context_cap,
                "kv_dtype": "f32",
                "vocab_size": vocab,
                "fake_fail": args.fake_fail,
                "fake_seed": args.fake_seed,
            },
            "notes": [
                "synthetic engine: timing is a sleep with jitter and token ids are hashes",
                *notes,
            ],
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parse(argv)
    out: Path = args.output_dir
    notes: list[str] = []
    pipe: _Pipe | None = None
    vocab: int | None = None
    code = EXIT_OK
    try:
        (out / "engine").mkdir(parents=True, exist_ok=True)
        # 1. Start anchor: both clocks back to back, clock.json with end null.
        start = {"realtime_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()}
        write_json(
            out / CLOCK_FILE,
            {"schema_version": TRACE_SCHEMA_VERSION, "clock": CLOCK, "start": start, "end": None},
        )
    except OSError as exc:
        print(f"cannot write the output directory: {exc}", file=sys.stderr)
        return EXIT_WRITE
    markers_path, requests_path = out / MARKERS_FILE, out / REQUESTS_FILE
    pending: list[dict[str, Any]] = []
    try:
        # 2. Inputs, verified before the "model" is loaded.
        _prompt, vocab = _load_inputs(args)
        # 3. Load.
        pending.append(_marker("load_start", time.monotonic_ns(), None))
        _sleep_s(args.fake_load_ms / 1000.0)
        pending.append(_marker("load_end", time.monotonic_ns(), None))
        _flush_markers(markers_path, pending)
        # 4. Prewarm: untimed compute (a sleep here) for at least --prewarm-seconds.
        pending.append(_marker("prewarm_start", time.monotonic_ns(), None))
        deadline = time.monotonic() + args.prewarm_seconds
        while (remaining := deadline - time.monotonic()) > 0:
            time.sleep(min(remaining, 0.01))
        pending.append(_marker("prewarm_end", time.monotonic_ns(), None))
        _flush_markers(markers_path, pending)
        if args.control_pipe is not None:
            pipe = _Pipe(args.control_pipe)
            pipe.open()
        # 5. Requests.
        total = args.warmup_requests + args.measured_requests
        mismatched = False
        for index in range(total):
            if pipe is not None:
                pipe.wait_for_go(index)
            if index == _fail_index(args) and args.fake_fail == "crash":
                print(f"fake failure: SIGKILL before request {index}", file=sys.stderr, flush=True)
                os.kill(os.getpid(), signal.SIGKILL)
            if index == _fail_index(args) and args.fake_fail == "error":
                raise DriverExit(EXIT_ENGINE, f"fake engine error before request {index}")
            rng = random.Random(f"{args.fake_seed}:{index}")
            request, markers = _request(args, index, vocab, rng)
            mismatched |= len(request["token_ids"]) != args.output_tokens
            pending.extend(markers)
            append_jsonl(requests_path, request)
            _flush_markers(markers_path, pending)
        if pipe is not None and (note := pipe.finish(total)) is not None:
            notes.append(note)
        if mismatched:
            code = EXIT_COUNT
            notes.append("at least one request produced a different number of tokens")
    except DriverExit as exc:
        print(f"fake_driver: {exc.message}", file=sys.stderr)
        notes.append(exc.message)
        code = exc.code
        _flush_markers(markers_path, pending)
    except OSError as exc:
        print(f"fake_driver: cannot write an output file: {exc}", file=sys.stderr)
        return EXIT_WRITE
    finally:
        if pipe is not None:
            pipe.close()
    try:
        _finish(args, argv, start, vocab, notes)
    except OSError as exc:
        print(f"fake_driver: cannot write an output file: {exc}", file=sys.stderr)
        return EXIT_WRITE
    return code


if __name__ == "__main__":
    sys.exit(main())
