"""The llama.cpp driver (WP-3.2, ADR-005, ADR-030) on the shared timing core (`drivers/common`).

Builds `llamacpp_driver`, `llama-bench` and `llama-simple` with `scripts/build-llamacpp.sh` from a
llama.cpp tree at the pin (CPU only on macOS) and runs the driver on two synthetic random-weight
llama GGUFs (F32 and Q8_0, written here with the `gguf` package; nothing is downloaded) through
the real control pipe. The output is checked with `bench.trace.validate_trace`; the greedy tokens
are compared with llama.cpp's own `llama-simple` from the same build on the same ids; `llama-bench`
(the ADR-005 cross-check) is run once. Local runs prove function, never performance: no timing is
asserted beyond ordering.

The llama.cpp tree is found, in order, at `$BENCH_LLAMACPP_SOURCE`, at
`${BENCH_CACHE:-~/.cache/bench}/src/llamacpp-<pin[:12]>`, or exported read-only with
`git archive <pin>` from the clone named by `$BENCH_LLAMACPP_REPO`. Without one of them (or
without cmake and a C++ compiler, or without `gguf`/`numpy`) the tests are skipped.
"""

from __future__ import annotations

import errno
import io
import json
import os
import platform
import shutil
import subprocess
import tarfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from bench import config as c
from bench.store import ControlPipe, PipeLog, prompt_sha256
from bench.trace import read_jsonl, read_trace, validate_trace

REPO = Path(__file__).resolve().parents[2]
BUILD_SCRIPT = REPO / "scripts" / "build-llamacpp.sh"
ENGINE = c.load_engine("llamacpp")
PIN = ENGINE.pin.commit
assert PIN is not None
PROGRAM = ENGINE.driver.programs["fp32"]  # llamacpp_driver (one program for both checkpoints)
assert set(ENGINE.driver.programs.values()) == {PROGRAM}
RUN_ID = "20261130T120000Z-llamacpp-test"

# Synthetic model: a 2-layer llama with an SPM vocabulary of one token per printable ASCII
# character (no merges are possible, so llama.cpp's tokenizer maps a string of those characters
# to exactly one id per character; `llama-simple` can then be fed the driver's ids as text).
CHARS = [chr(code) for code in range(33, 127)]
SPECIALS = ["<unk>", "<s>", "</s>"]
VOCAB = len(SPECIALS) + len(CHARS)
BOS = 1
EMBD, HEADS, HEADS_KV, FFN, LAYERS, CTX_TRAIN = 64, 4, 2, 128, 2, 512
CHECKPOINTS = {"fp32": "f32", "q8": "q8_0"}


def char_id(ch: str) -> int:
    return len(SPECIALS) + CHARS.index(ch)


def id_char(token: int) -> str:
    return CHARS[token - len(SPECIALS)]


PROMPT_TEXT = "".join(CHARS[(i * 7) % len(CHARS)] for i in range(47))
PROMPT_IDS = [BOS] + [char_id(ch) for ch in PROMPT_TEXT]
INPUT = 32


def _write_gguf(path: Path, weight_type: str) -> None:
    """A random-weight llama GGUF. The output rows of the three special tokens are zero, so their
    logits are 0 while the maximum over the 94 others is positive: the greedy path never meets EOS
    (llama-simple would stop there; the driver would not)."""
    gguf = pytest.importorskip("gguf")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(1234)
    head_dim = EMBD // HEADS
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_context_length(CTX_TRAIN)
    writer.add_embedding_length(EMBD)
    writer.add_block_count(LAYERS)
    writer.add_feed_forward_length(FFN)
    writer.add_head_count(HEADS)
    writer.add_head_count_kv(HEADS_KV)
    writer.add_rope_dimension_count(head_dim)
    writer.add_rope_freq_base(10000.0)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_tokenizer_model("llama")
    writer.add_tokenizer_pre("default")
    writer.add_token_list(SPECIALS + CHARS)
    writer.add_token_scores([0.0] * VOCAB)
    writer.add_token_types([2, 3, 3] + [1] * len(CHARS))  # unknown, control, control, normal
    writer.add_bos_token_id(BOS)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(True)
    writer.add_add_eos_token(False)
    writer.add_add_space_prefix(False)
    q8 = gguf.GGMLQuantizationType.Q8_0

    def matrix(name: str, rows: int, cols: int, zero_specials: bool = False) -> None:
        values = (rng.standard_normal((rows, cols)) / np.sqrt(cols)).astype(np.float32)
        if zero_specials:
            values[: len(SPECIALS)] = 0.0
        if weight_type == "q8_0":
            writer.add_tensor(name, gguf.quants.quantize(values, q8), raw_dtype=q8)
        else:
            writer.add_tensor(name, values)

    def norm(name: str) -> None:
        writer.add_tensor(name, (1.0 + 0.1 * rng.standard_normal(EMBD)).astype(np.float32))

    matrix("token_embd.weight", VOCAB, EMBD)
    for layer in range(LAYERS):
        norm(f"blk.{layer}.attn_norm.weight")
        matrix(f"blk.{layer}.attn_q.weight", HEADS * head_dim, EMBD)
        matrix(f"blk.{layer}.attn_k.weight", HEADS_KV * head_dim, EMBD)
        matrix(f"blk.{layer}.attn_v.weight", HEADS_KV * head_dim, EMBD)
        matrix(f"blk.{layer}.attn_output.weight", EMBD, HEADS * head_dim)
        norm(f"blk.{layer}.ffn_norm.weight")
        matrix(f"blk.{layer}.ffn_gate.weight", FFN, EMBD)
        matrix(f"blk.{layer}.ffn_up.weight", FFN, EMBD)
        matrix(f"blk.{layer}.ffn_down.weight", EMBD, FFN)
    norm("output_norm.weight")
    matrix("output.weight", VOCAB, EMBD, zero_specials=True)
    writer.add_file_type(
        gguf.LlamaFileType.MOSTLY_Q8_0 if weight_type == "q8_0" else gguf.LlamaFileType.ALL_F32
    )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _tree() -> Path | None:
    explicit = os.environ.get("BENCH_LLAMACPP_SOURCE")
    if explicit:
        return Path(explicit).expanduser()
    cache = Path(os.environ.get("BENCH_CACHE", Path.home() / ".cache" / "bench")).expanduser()
    candidate = cache / "src" / f"llamacpp-{PIN[:12]}"
    return candidate if (candidate / "include" / "llama.h").is_file() else None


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

    @property
    def program(self) -> Path:
        return self.out / PROGRAM

    def model(self, checkpoint: str) -> Path:
        return self.models / f"{CHECKPOINTS[checkpoint]}.gguf"


def _source_tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if shutil.which("cmake") is None or shutil.which("c++") is None:
        pytest.skip("cmake or a C++ compiler (c++) is not available")
    pytest.importorskip("gguf")
    pytest.importorskip("numpy")
    tree = _tree()
    if tree is None:
        repo = os.environ.get("BENCH_LLAMACPP_REPO")
        if not repo:
            pytest.skip(
                "no llama.cpp tree: set BENCH_LLAMACPP_SOURCE, export the pin to "
                f"$BENCH_CACHE/src/llamacpp-{PIN[:12]}, or set BENCH_LLAMACPP_REPO to a clone"
            )
        tree = tmp_path_factory.mktemp("llamacpp-src")
        archive = subprocess.run(
            ["git", "-C", repo, "archive", PIN], capture_output=True, check=False, timeout=300
        )
        if archive.returncode:
            pytest.skip(f"git archive {PIN} failed in {repo}: {archive.stderr.decode()[:200]}")
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            tar.extractall(tree, filter="data")
    if not (tree / "include" / "llama.h").is_file():
        pytest.skip(f"{tree} is not a llama.cpp tree")
    return tree


@pytest.fixture(scope="session")
def lc_tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _source_tree(tmp_path_factory)


@pytest.fixture(scope="session")
def lc_build(lc_tree: Path, tmp_path_factory: pytest.TempPathFactory) -> Build:
    before = _snapshot(lc_tree)
    out = tmp_path_factory.mktemp("llamacpp-build")
    result = subprocess.run(
        [str(BUILD_SCRIPT), "--source", str(lc_tree), "--out", str(out), "--commit", PIN],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert _snapshot(lc_tree) == before, "the build wrote into the llama.cpp tree"
    models = tmp_path_factory.mktemp("llamacpp-model")
    for weight_type in CHECKPOINTS.values():
        _write_gguf(models / f"{weight_type}.gguf", weight_type)
    return Build(tree=lc_tree, out=out, models=models)


# --------------------------------------------------------------------------------------------------
# running the driver
# --------------------------------------------------------------------------------------------------


def _write_manifest(path: Path, ids: Sequence[int]) -> Path:
    path.write_text(json.dumps({"schema_version": "test", "ids": list(ids)}))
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

    @property
    def resolved(self) -> dict[str, Any]:
        return self.driver["resolved"]

    def requests(self) -> list[dict[str, Any]]:
        path = self.out / "requests.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# ADR-030 item 1: what the adapter passes for an FP32 cell (ADR-009: matched f32 KV).
FP32_OPTIONS = (
    "--flash-attn", "on", "--cache-type-k", "f32", "--cache-type-v", "f32",
    "--load-mode", "none", "--repack", "1",
)  # fmt: skip
# A Q8 cell: native f16 KV (ADR-009).
Q8_OPTIONS = (
    "--flash-attn", "on", "--cache-type-k", "f16", "--cache-type-v", "f16",
    "--load-mode", "none", "--repack", "1",
)  # fmt: skip
CELL_OPTIONS = {"fp32": FP32_OPTIONS, "q8": Q8_OPTIONS}


def _args(
    build: Build,
    tmp: Path,
    checkpoint: str = "fp32",
    *,
    ids: Sequence[int] = PROMPT_IDS,
    sha: str | None = None,
    overrides: Mapping[str, str] | None = None,
    extra: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    manifest = _write_manifest(tmp / "manifest.json", ids)
    values = {
        "--run-id": RUN_ID,
        "--model": str(build.model(checkpoint)),
        "--manifest": str(manifest),
        "--manifest-sha256": sha or prompt_sha256(ids, INPUT),
        "--input-tokens": str(INPUT),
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
    argv = [str(build.program)]
    for name, value in values.items():
        argv += [name, value]
    return argv + list(CELL_OPTIONS[checkpoint] if extra is None else extra), values


def _run(argv: list[str], out: Path, *, control_pipe: bool = True) -> Run:
    log_dir = out.parent
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_", "OMP_"))}
    with open(log_dir / "stderr.log", "w") as stderr, open(log_dir / "stdout.log", "w") as stdout:
        if not control_pipe:
            code = subprocess.run(
                argv, env=env, stdout=stdout, stderr=stderr, timeout=300
            ).returncode
            log = None
            at_done = None
        else:
            pipe = ControlPipe()
            try:
                process = subprocess.Popen(
                    argv + ["--control-pipe", str(pipe.directory)],
                    env=env,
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
    build: Build, tmp: Path, checkpoint: str = "fp32", *, control_pipe: bool = True, **kwargs: Any
) -> Run:
    argv, values = _args(build, tmp, checkpoint, **kwargs)
    return _run(argv, Path(values["--output-dir"]), control_pipe=control_pipe)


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
        run_id=RUN_ID,
        manifest_sha256=prompt_sha256(ids, INPUT),
    )


# --------------------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------------------


def test_build_script_writes_the_programs_and_the_build_facts(lc_build: Build) -> None:
    for program in (PROGRAM, "llama-bench", "llama-simple"):
        assert os.access(lc_build.out / program, os.X_OK)
    facts = json.loads((lc_build.out / "build-facts.json").read_text())
    assert {
        "commit",
        "compiler",
        "compiler_version",
        "flags",
        "isa",
        "openmp",
        "options",
        "warnings",
        "programs",
    } <= set(facts)
    assert facts["commit"] == PIN and facts["options"]["commit_source"] == "--commit"
    assert facts["programs"] == {
        "llamacpp_driver": "llamacpp_driver",
        "llama-bench": "llama-bench",
        "llama-simple": "llama-simple",
    }
    assert facts["openmp"] is False
    assert isinstance(facts["flags"], list) and "-O3" in facts["flags"]
    assert "-DGGML_USE_OPENMP" not in facts["flags"]
    options = facts["options"]
    resolved = options["cmake_resolved"]
    assert resolved["GGML_OPENMP"] == "OFF" and resolved["GGML_NATIVE"] == "ON"
    assert resolved["BUILD_SHARED_LIBS"] == "OFF" and resolved["GGML_BACKEND_DL"] == "OFF"
    assert resolved["LLAMA_BUILD_COMMIT"] == PIN
    expected_mode = "local" if platform.system() == "Darwin" else "cluster"
    assert options["mode"] == expected_mode
    if expected_mode == "local":
        assert resolved["GGML_METAL"] == "OFF" and resolved["GGML_BLAS"] == "OFF"
        assert resolved["GGML_ACCELERATE"] == "OFF"
        assert options["compiler_policy"] == "not-applicable"
    assert isinstance(options["isa_macros"], dict) and facts["isa"]
    if not options["amx_compiled"]:
        assert any(w["code"] == "amx_not_compiled" for w in facts["warnings"])
        assert options["amx_instructions_in_driver"] is None
    assert all({"code", "message", "fields"} == set(w) for w in facts["warnings"])
    assert not any(w["code"] == "compiler_warnings" for w in facts["warnings"]), (
        "the driver or drivers/common is not -Wall -Wextra clean"
    )
    compiles = options["compile"]
    assert compiles["llamacpp_driver.cpp"] and compiles["bench.c"] and compiles["amx.cpp"]


def test_build_script_refuses_a_tree_that_is_not_llamacpp(tmp_path: Path) -> None:
    result = subprocess.run(
        [str(BUILD_SCRIPT), "--source", str(tmp_path), "--out", str(tmp_path / "out")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 2 and "not a llama.cpp tree" in result.stderr


@pytest.mark.parametrize(
    "extra",
    [["--mode", "gpu"], ["--commit", "abc"], ["--mode", "local", "--skip-compiler-check"]],
    ids=["mode", "commit", "skip-check-local"],
)
def test_build_script_usage_errors_exit_2(lc_tree: Path, tmp_path: Path, extra: list[str]) -> None:
    result = subprocess.run(
        [str(BUILD_SCRIPT), "--source", str(lc_tree), "--out", str(tmp_path / "out"), *extra],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 2, result.stderr


def test_require_amx_exits_3_without_amx_kernels(lc_tree: Path, tmp_path: Path) -> None:
    """On a build host whose compiler flags give no __AMX_INT8__ (anything but an AMX node with
    GGML_NATIVE), --require-amx stops after configure with exit 3 and builds nothing."""
    probe = subprocess.run(
        [
            str(BUILD_SCRIPT),
            "--source",
            str(lc_tree),
            "--out",
            str(tmp_path / "out"),
            "--require-amx",
        ],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    macros = json.loads((tmp_path / "out" / "cmake-build" / "isa-macros.json").read_text())[
        "macros"
    ]
    if macros["__AMX_INT8__"] and macros["__AVX512VNNI__"]:
        pytest.skip("this build host compiles the AMX kernels (checked on the cluster, R-04)")
    assert probe.returncode == 3, probe.stderr
    assert "__AMX_INT8__" in probe.stderr
    assert not (tmp_path / "out" / PROGRAM).exists()


def test_cluster_mode_refuses_a_compiler_that_is_not_gcc_14(lc_tree: Path, tmp_path: Path) -> None:
    config = tmp_path / "out" / "cmake-build" / "llamacpp-config.json"
    result = subprocess.run(
        [
            str(BUILD_SCRIPT),
            "--source",
            str(lc_tree),
            "--out",
            str(tmp_path / "out"),
            "--mode",
            "cluster",
        ],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    compilers = json.loads(config.read_text())
    ids = {(compilers["c_compiler_id"], compilers["c_compiler_version"].split(".")[0])}
    ids.add((compilers["cxx_compiler_id"], compilers["cxx_compiler_version"].split(".")[0]))
    if all(name == "GNU" and int(major) >= 14 for name, major in ids):
        pytest.skip(
            "the default compiler here is GCC >= 14: the policy passes (the build is not repeated)"
        )
    assert result.returncode == 1, result.stderr
    assert "requires GCC 14 or newer" in result.stderr
    assert not (tmp_path / "out" / PROGRAM).exists()


# --------------------------------------------------------------------------------------------------
# the contract
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("checkpoint", ["fp32", "q8"])
def test_driver_output_validates_through_the_control_pipe(
    lc_build: Build, tmp_path: Path, checkpoint: str
) -> None:
    run = _driver(lc_build, tmp_path, checkpoint)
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
        "greedy output differs between requests (KV cache not empty at a request start?)"
    )
    assert all(len(SPECIALS) <= t < VOCAB for r in requests for t in r["token_ids"])

    driver = run.driver
    assert driver["driver"] == {
        "name": PROGRAM,
        "version": "1.0",
        "source": "drivers/llamacpp_driver.cpp",
        "contract": "1.1",
    }
    assert driver["argv"][0].endswith(PROGRAM)
    resolved = run.resolved
    kv = "f32" if checkpoint == "fp32" else "f16"
    assert resolved["threads"] == 4 and resolved["context_cap"] == 128
    assert resolved["kv_dtype"] == kv == resolved["kv_type_k"] == resolved["kv_type_v"]
    assert f"K ({kv})" in resolved["kv_cache_log"] and f"V ({kv})" in resolved["kv_cache_log"]
    assert resolved["vocab_size"] == VOCAB
    assert resolved["prefill_batch"] == 128  # n_batch: libllama's 2048 capped at n_ctx (the cap)
    assert resolved["n_ctx_allocated"] == 256 and resolved["n_ctx_padded"] is True
    assert resolved["flash_attention"] == "on" and resolved["load_mode"] == "none"
    assert resolved["load_mode_effective"] == "none" and resolved["repack"] is True
    assert resolved["prefill_ubatch"] == 128 and resolved["prefill_ubatch_requested"] is None
    assert resolved["prompt_batches_prebuilt"] == 1
    assert resolved["model_buffers_mib"] and resolved["kv_buffers_mib"]
    requested = resolved["requested"]
    assert requested["flash_attn"] == {"value": "on", "source": "option"}
    assert requested["cache_type_k"] == {"value": kv, "source": "option"}
    assert requested["prefill_ubatch"]["source"] == "libllama default"
    if platform.system() == "Linux":
        assert resolved["threadpool"]["strict_cpu"] is True
        assert len(resolved["threadpool"]["cpumask"]) >= 4
    else:
        assert resolved["threadpool"]["strict_cpu"] is False
        assert any("no sched_getaffinity" in n for n in driver["notes"])
    engine = driver["engine"]
    assert engine["name"] == "llama.cpp" and engine["commit"] == PIN
    assert engine["model"]["n_vocab"] == VOCAB and engine["model"]["n_layer"] == LAYERS
    assert engine["system_info"]
    files = run.out / "engine"
    assert "load_tensors" in (files / "llama.log").read_text()
    assert "model buffer size" in (files / "llama_buffers.txt").read_text()
    assert (files / "system_info.txt").read_text().strip() == engine["system_info"].strip()


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        (
            [
                "--flash-attn", "off", "--cache-type-k", "f16", "--cache-type-v", "f16",
                "--load-mode", "mmap", "--repack", "0", "--prefill-ubatch", "8",
            ],
            {
                "flash_attention": "off", "kv_dtype": "f16", "load_mode": "mmap",
                "load_mode_effective": "mmap", "repack": False, "prefill_ubatch": 8,
                "prefill_ubatch_requested": 8, "prefill_batch": 16,
            },
        ),
        (
            ["--cache-type-k", "f32", "--cache-type-v", "f16"],
            {"kv_dtype": None, "kv_type_k": "f32", "kv_type_v": "f16", "prefill_batch": 16},
        ),
        (
            [],
            {
                "flash_attention": "on", "kv_dtype": "f16", "load_mode": "auto",
                "load_mode_effective": "mmap", "repack": True, "prefill_batch": 16,
            },
        ),
    ],
    ids=["off-mmap-norepack-ub8", "mixed-kv", "libllama-defaults"],
)  # fmt: skip
def test_engine_options_are_echoed_in_driver_json(
    lc_build: Build, tmp_path: Path, extra: list[str], expected: dict[str, Any]
) -> None:
    run = _driver(lc_build, tmp_path, extra=[*extra, "--prefill-batch", "16"], control_pipe=False)
    assert run.code == 0, run.stderr
    assert _validate(run) == []
    resolved = run.resolved
    for key, value in expected.items():
        assert resolved[key] == value, key
    assert resolved["prefill_batch_requested"] == 16
    assert resolved["prompt_batches_prebuilt"] == 2  # 32 prompt tokens in chunks of 16
    requested = resolved["requested"]
    given = {extra[i] for i in range(0, len(extra), 2)}
    for option, key in [
        ("--flash-attn", "flash_attn"),
        ("--cache-type-k", "cache_type_k"),
        ("--load-mode", "load_mode"),
        ("--repack", "repack"),
    ]:
        assert requested[key]["source"] == ("option" if option in given else "libllama default")
    if not extra:  # auto flash attention is resolved by llama.cpp's probe and logged
        assert requested["flash_attn"] == {"value": "auto", "source": "libllama default"}


def test_prefill_in_several_batches_and_markers_follow_the_prewarm(
    lc_build: Build, tmp_path: Path
) -> None:
    run = _driver(
        lc_build,
        tmp_path,
        overrides={"--prewarm-seconds": "0.3"},
        extra=[*FP32_OPTIONS, "--prefill-ubatch", "4"],
        control_pipe=False,
    )
    assert run.code == 0, run.stderr
    assert _validate(run) == []
    markers = read_trace(run.out).markers
    process = {m["name"]: m["t_ns"] for m in markers if m["request_index"] is None}
    assert list(process) == ["load_start", "load_end", "prewarm_start", "prewarm_end"]
    assert process["prewarm_end"] - process["prewarm_start"] >= 300_000_000
    prewarm = run.resolved["prewarm"]
    assert prewarm["passes"] >= 2 and prewarm["tokens_per_pass"] == INPUT
    assert run.resolved["prefill_ubatch"] == 4
    for request in run.requests():
        index = request["request_index"]
        mine = {m["name"]: m["t_ns"] for m in markers if m["request_index"] == index}
        assert mine["prefill_start"] == request["t_submit_ns"]
        assert mine["first_token"] == request["t_first_token_ns"] == request["t_token_ns"][0]
        assert mine["decode_end"] == request["t_done_ns"] == request["t_token_ns"][-1]
        assert mine["request_start"] <= request["t_submit_ns"]


@pytest.mark.parametrize("batch", ["8", "32"])
def test_prompt_batches_cover_the_prompt_in_order(
    lc_build: Build, tmp_path: Path, batch: str
) -> None:
    run = _driver(
        lc_build,
        tmp_path,
        overrides={"--prewarm-seconds": "0.05"},
        extra=[*FP32_OPTIONS, "--prefill-batch", batch],
        control_pipe=False,
    )
    assert run.code == 0, run.stderr
    assert _validate(run) == []
    assert run.resolved["prefill_batch"] == int(batch)
    assert run.resolved["prompt_batches_prebuilt"] == INPUT // int(batch)
    assert len({tuple(r["token_ids"]) for r in run.requests()}) == 1


# --------------------------------------------------------------------------------------------------
# cross-checks with llama.cpp's own tools from the same build
# --------------------------------------------------------------------------------------------------


def _simple_tokens(build: Build, checkpoint: str, count: int) -> list[int]:
    """`llama-simple` (llama.cpp@2924a0e:examples/simple/simple.cpp): tokenizes its text prompt
    (one id per character here, BOS added), decodes the prompt in one batch, then greedy
    (`llama_sampler_init_greedy`) with libllama's defaults: f16 KV, flash attention auto, n_ubatch
    512. It prints `<s>`, the prompt and every generated piece, and stops at EOG."""
    result = subprocess.run(
        [str(build.out / "llama-simple"), "-m", str(build.model(checkpoint)), "-n", str(count),
         PROMPT_TEXT[: INPUT - 1]],
        capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr[-2000:]
    prefix = "<s>" + PROMPT_TEXT[: INPUT - 1]
    assert result.stdout.startswith(prefix), result.stdout[:200]
    generated = result.stdout[len(prefix) :].rstrip("\n")
    return [char_id(ch) for ch in generated]


@pytest.mark.parametrize("checkpoint", ["fp32", "q8"])
def test_greedy_tokens_equal_llama_simple(lc_build: Build, tmp_path: Path, checkpoint: str) -> None:
    # The same engine settings as llama-simple: libllama's defaults except the driver's explicit
    # values that equal them (f16 KV, auto flash attention, load mode auto, repack on).
    run = _driver(
        lc_build,
        tmp_path,
        checkpoint,
        extra=["--flash-attn", "auto", "--cache-type-k", "f16", "--cache-type-v", "f16"],
        control_pipe=False,
    )
    assert run.code == 0, run.stderr
    driver_tokens = run.requests()[-1]["token_ids"]
    simple = _simple_tokens(lc_build, checkpoint, 12)
    assert len(simple) == 12, "llama-simple stopped early (EOG)"
    assert simple == driver_tokens, (
        "".join(id_char(t) for t in simple),
        "".join(id_char(t) for t in driver_tokens),
    )


def test_llama_bench_cross_check_runs(lc_build: Build) -> None:
    """ADR-005: llama-bench with the driver's settings (-ctk/-ctv f32 is accepted at the pin,
    phase0/engine-facts.md §2) writes one JSON line per test. Its timings are not compared."""
    result = subprocess.run(
        [str(lc_build.out / "llama-bench"), "-m", str(lc_build.model("fp32")),
         "-p", "16", "-n", "4", "-d", "8", "-fa", "on", "-ctk", "f32", "-ctv", "f32",
         "-lm", "none", "--repack", "1", "-t", "4", "-r", "1", "-o", "jsonl"],
        capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr[-2000:]
    lines = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    assert [(r["n_prompt"], r["n_gen"], r["n_depth"]) for r in lines] == [(16, 0, 8), (0, 4, 8)]
    for record in lines:
        assert record["build_commit"] == PIN
        assert record["type_k"] == "f32" and record["type_v"] == "f32"
        assert record["flash_attn"] == 1 and record["load_mode"] == "none"
        assert record["repack"] is True and record["n_threads"] == 4


# --------------------------------------------------------------------------------------------------
# refusals and exit codes
# --------------------------------------------------------------------------------------------------


def _assert_files_kept(run: Run) -> None:
    clock = json.loads((run.out / "clock.json").read_text())
    assert (
        clock["end"] is not None and clock["end"]["monotonic_ns"] >= clock["start"]["monotonic_ns"]
    )
    assert run.driver["schema_version"] == "1.0"


def test_prompt_hash_mismatch_exits_3_before_loading(lc_build: Build, tmp_path: Path) -> None:
    run = _driver(lc_build, tmp_path, sha="0" * 64, control_pipe=False)
    assert run.code == 3
    assert "manifest sha256 mismatch" in run.stderr
    _assert_files_kept(run)
    assert not (run.out / "markers.jsonl").exists()  # refused before load_start
    assert run.requests() == []
    assert any("sha256 mismatch" in note for note in run.driver["notes"])
    assert run.driver["resolved"]["requested"]["flash_attn"]["value"] == "on"


@pytest.mark.parametrize(
    ("ids", "message"),
    [
        (PROMPT_IDS[:20], "fewer than --input-tokens"),
        ([BOS, *PROMPT_IDS[1:31], VOCAB], "outside the vocabulary"),
    ],
    ids=["prompt-longer-than-manifest", "id-outside-vocabulary"],
)
def test_input_errors_exit_3(lc_build: Build, tmp_path: Path, ids: list[int], message: str) -> None:
    sha = prompt_sha256(ids, min(INPUT, len(ids)))
    run = _driver(lc_build, tmp_path, ids=ids, sha=sha, control_pipe=False)
    assert run.code == 3, run.stderr
    assert message in run.stderr
    _assert_files_kept(run)


@pytest.mark.parametrize(
    "text",
    ['{"ids": [1, -1]}', '{"ids": [1.5]}', '{"ids": [1, 2', "[1, 2, 3]", '{"other": []}'],
)
def test_malformed_manifests_exit_3(lc_build: Build, tmp_path: Path, text: str) -> None:
    argv, values = _args(lc_build, tmp_path)
    (tmp_path / "manifest.json").write_text(text)
    run = _run(argv, Path(values["--output-dir"]), control_pipe=False)
    assert run.code == 3, run.stderr


def test_unreadable_model_exits_3(lc_build: Build, tmp_path: Path) -> None:
    run = _driver(
        lc_build,
        tmp_path,
        overrides={"--model": str(tmp_path / "missing.gguf")},
        control_pipe=False,
    )
    assert run.code == 3 and "model unreadable" in run.stderr


@pytest.mark.parametrize(
    ("overrides", "extra"),
    [
        ({"--context-cap": "40"}, None),  # 32 + 12 > 40
        ({"--perf-cycle": "mem,bogus"}, None),
        ({"--output-tokens": "0"}, None),
        ({}, ["--flash-attn", "yes"]),
        ({}, ["--flash-attn", "on", "--flash-attn", "on"]),
        ({}, ["--cache-type-k", "q9_0"]),
        ({}, ["--cache-type-v", "F32"]),
        ({}, ["--load-mode", "no-mmap"]),
        ({}, ["--repack", "2"]),
        ({}, ["--prefill-ubatch", "0"]),
        ({}, ["--prefill-ubatch", "-4"]),
        ({}, ["--numa", "distribute"]),
        ({}, ["--flash-attn"]),
    ],
    ids=[
        "over-cap",
        "perf-cycle",
        "zero-output",
        "flash-attn-value",
        "flash-attn-twice",
        "cache-type-k",
        "cache-type-v-case",
        "load-mode",
        "repack",
        "ubatch-zero",
        "ubatch-negative",
        "unknown-option",
        "missing-value",
    ],
)
def test_usage_errors_exit_2(
    lc_build: Build,
    tmp_path: Path,
    overrides: dict[str, str],
    extra: list[str] | None,
) -> None:
    argv, values = _args(lc_build, tmp_path, overrides=overrides, extra=extra)
    run = _run(argv, Path(values["--output-dir"]), control_pipe=False)
    assert run.code == 2, run.stderr


def test_a_file_that_is_not_gguf_exits_4(lc_build: Build, tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.gguf"
    bogus.write_bytes(b"not a gguf file" * 64)
    run = _driver(lc_build, tmp_path, overrides={"--model": str(bogus)}, control_pipe=False)
    assert run.code == 4, run.stderr
    _assert_files_kept(run)
    assert any("llama_model_load_from_file failed" in n for n in run.driver["notes"])
    markers = read_jsonl(run.out / "markers.jsonl")
    assert [m["name"] for m in markers] == ["load_start"]
    assert (run.out / "engine" / "llama.log").read_text()


def test_quantized_v_cache_without_flash_attention_exits_4(lc_build: Build, tmp_path: Path) -> None:
    """llama.cpp refuses a quantized V cache with flash attention off
    (llama.cpp@2924a0e:src/llama-context.cpp:4535-4544): context creation fails, exit 4."""
    run = _driver(
        lc_build,
        tmp_path,
        extra=["--flash-attn", "off", "--cache-type-k", "f16", "--cache-type-v", "q8_0"],
        control_pipe=False,
    )
    assert run.code == 4, run.stderr
    assert any("llama_init_from_model failed" in n for n in run.driver["notes"])
    assert run.driver["resolved"]["kv_type_v"] == "q8_0"


@pytest.mark.skipif(platform.system() != "Linux", reason="sched_getaffinity is Linux only")
def test_more_threads_than_allowed_cpus_exits_2(lc_build: Build, tmp_path: Path) -> None:
    allowed = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    run = _driver(lc_build, tmp_path, overrides={"--threads": str(allowed + 1)}, control_pipe=False)
    assert run.code == 2 and "may run on" in run.stderr


@pytest.mark.parametrize(
    "answer", [b"go 7\n", b"nonsense\n", None], ids=["wrong-index", "wrong-line", "eof"]
)
def test_control_pipe_errors_exit_5(lc_build: Build, tmp_path: Path, answer: bytes | None) -> None:
    argv, values = _args(lc_build, tmp_path)
    pipe = ControlPipe()
    try:
        process = subprocess.Popen(
            argv + ["--control-pipe", str(pipe.directory)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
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
    lc_build: Build, tmp_path: Path, answer: bytes | None, code: int
) -> None:
    """Contract 1.1 (drivers/common/bench.c): after `done 4` the driver waits; end of file ends
    the wait normally (noted in driver.json), any line but `bye` is exit 5."""
    argv, values = _args(lc_build, tmp_path)
    pipe = ControlPipe()
    try:
        process = subprocess.Popen(
            argv + ["--control-pipe", str(pipe.directory)],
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
