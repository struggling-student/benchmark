"""The engine adapter contract (brief §4.2).

Lifecycle of one cell, driven by the harness:

    prepare_cell(cell, paths)          check inputs, create the run directory
    command(cell, placement, paths)    -> Command: driver argv + env + cwd (drivers/README.md)
    launch(command, paths)             -> Popen: start the driver; stdout/stderr go to engine/
    collect(paths)                     -> CollectedTrace: read and validate the driver's files
    teardown(process)                  make sure the driver is gone; returns its exit code

`dry_run(cell, placement)` returns the exact `Command` without touching the file system or starting
anything.

Nothing in this module is engine-specific. Adapters (`llamacpp.py`, `vllm.py`, `tinyllama.py`,
`fake.py`) implement `command()` and may extend the other steps. The common driver arguments are
built here, once, so every driver gets the same CLI.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from ..config import Artifact, Cell, EngineConfig, ModelConfig, Protocol, Shape
from ..trace import (
    CLOCK_FILE,
    MARKERS_FILE,
    REQUESTS_FILE,
    Problem,
    read_json,
    read_jsonl,
    validate_trace,
)
from ..types import RankPlacement, ResolvedPlacement

__all__ = [
    "CellPlan",
    "CollectedTrace",
    "Command",
    "Engine",
    "EngineError",
    "RankPlacement",
    "ResolvedPlacement",
    "RunPaths",
]

DRIVER_INFO_FILE = "driver.json"


class EngineError(RuntimeError):
    """An adapter cannot prepare, build a command for, or run a cell."""


@dataclass(frozen=True, slots=True)
class CellPlan:
    """One cell with everything resolved that an adapter needs (built by the harness from the
    configs)."""

    cell: Cell
    run_id: str
    engine: EngineConfig
    model: ModelConfig
    shape: Shape
    protocol: Protocol
    manifest_sha256: str  # sha256 of the little-endian uint32 bytes of ids[:input_tokens] (ADR-015)

    def __post_init__(self) -> None:
        if self.cell.engine != self.engine.key or self.cell.model != self.model.key:
            raise ValueError("cell does not match the engine or model config")
        if (self.cell.input_tokens, self.cell.output_tokens) != (
            self.shape.input_tokens,
            self.shape.output_tokens,
        ):
            raise ValueError("cell does not match the shape")

    @property
    def artifact(self) -> Artifact | None:
        """The model artifact this engine family loads; `None` for the fake engine (no model)."""
        if self.engine.family == "fake":
            return None
        return self.model.artifact(self.cell.checkpoint, self.engine.family)

    @property
    def kv_dtype(self) -> str:
        return self.engine.kv_dtype(self.cell.checkpoint)

    @property
    def context_cap(self) -> int:
        return self.cell.context_cap


@dataclass(frozen=True, slots=True)
class RunPaths:
    """Where one run reads its inputs and writes its outputs (layout: docs/results-format.md)."""

    run_dir: Path
    model_path: Path
    manifest_path: Path
    control_pipe: Path | None = None

    @property
    def engine_dir(self) -> Path:
        return self.run_dir / "engine"

    @property
    def requests(self) -> Path:
        return self.run_dir / REQUESTS_FILE

    @property
    def markers(self) -> Path:
        return self.run_dir / MARKERS_FILE

    @property
    def clock(self) -> Path:
        return self.run_dir / CLOCK_FILE

    @classmethod
    def placeholder(cls, run_id: str) -> RunPaths:
        """Symbolic paths for a dry run before any directory exists."""
        return cls(
            run_dir=Path("<results>") / run_id,
            model_path=Path("<model-artifact>"),
            manifest_path=Path("<manifest>"),
        )


@dataclass(frozen=True, slots=True)
class Command:
    """What to execute. `env` holds only the variables the adapter sets; they are added to the
    parent environment at launch and recorded verbatim in run.yaml."""

    argv: tuple[str, ...]
    env: Mapping[str, str]
    cwd: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "argv", tuple(str(arg) for arg in self.argv))
        object.__setattr__(self, "env", dict(self.env))
        if not self.argv:
            raise ValueError("argv must not be empty")

    def render(self) -> str:
        """One shell line, for dry runs and logs."""
        env = " ".join(f"{name}={shlex.quote(value)}" for name, value in sorted(self.env.items()))
        line = shlex.join(self.argv)
        prefix = f"cd {shlex.quote(str(self.cwd))} && "
        return prefix + (f"env {env} {line}" if env else line)

    def to_dict(self) -> dict[str, Any]:
        return {
            "argv": list(self.argv),
            "env": dict(sorted(self.env.items())),
            "cwd": str(self.cwd),
        }


@dataclass(frozen=True, slots=True)
class CollectedTrace:
    """The driver's outputs, parsed, with every validation problem (empty = trace valid)."""

    requests: list[Any]
    markers: list[Any]
    clock: Any
    driver_info: Any
    problems: list[Problem] = field(default_factory=list)


class Engine(ABC):
    """Base class of every engine adapter. Subclasses set `family` and implement `command()`."""

    family: ClassVar[str]

    def __init__(self, config: EngineConfig) -> None:
        if config.family != self.family:
            raise EngineError(
                f"{type(self).__name__} handles family {self.family!r}, config is {config.family!r}"
            )
        self.config = config

    # -- what the engine can run
    # ---------------------------------------------------------------------------------------------

    @classmethod
    def refusal(
        cls,
        config: EngineConfig,
        tier: str,
        checkpoint: str,
        *,
        hybrid_policy: str | None = None,
        tp_unit: str | None = None,
    ) -> tuple[str, str] | None:
        """Why `config` cannot run a cell of this placement (tier, `hybrid_policy` of ADR-050,
        `tp_unit` of ADR-046) and checkpoint class, as
        `(skip code, message)`, e.g. `("placement:hybrid_unsupported", "...")`; `None` when it can.
        The planner turns a refusal into a skipped cell (`bench.estimate`), `refuse_cell` into an
        `EngineError` at command time. Default: every tier and class."""
        del config, tier, checkpoint, hybrid_policy, tp_unit
        return None

    def refuse_cell(self, cell: CellPlan, placement: ResolvedPlacement) -> None:
        """Raise `EngineError` when `refusal` refuses this cell."""
        refused = self.refusal(
            self.config,
            placement.tier,
            cell.cell.checkpoint,
            hybrid_policy=(
                "interleave"
                if placement.tier == "hybrid" and placement.policy == "interleave"
                else None
            ),
            tp_unit=placement.tp_unit,
        )
        if refused is not None:
            raise EngineError(f"{cell.run_id}: {refused[0]}: {refused[1]}")

    # -- provenance
    # ---------------------------------------------------------------------------------------------

    def model_path(self, cell: CellPlan) -> Path | None:
        """The prepared model this cell loads (ADR-026). `None`: the engine brings its own test
        inputs (the fake engine). Raises `ArtifactError` when the artifact is missing."""
        del cell
        return None

    def build_block(self, cell: CellPlan) -> dict[str, Any] | None:
        """The results-format §7.1 `engine.build` block, or `None` when there is no build."""
        del cell
        return None

    def amx_expected(self, cell: CellPlan) -> dict[str, bool]:
        """ADR-012 per phase; adapters refine it from their settings (ADR-030)."""
        return dict(cell.cell.amx_expected)

    def describe(self) -> dict[str, Any]:
        """Provenance for run.yaml: the engine config as loaded plus the adapter that ran it. Build
        facts (compiler, flags, binary hashes) are added by `bench build` (WP-3.6)."""
        info = self.config.describe()
        info["adapter"] = f"{type(self).__module__}.{type(self).__qualname__}"
        return info

    # -- lifecycle
    # ----------------------------------------------------------------------------------------------

    def prepare_cell(self, cell: CellPlan, paths: RunPaths) -> None:
        """Check that the inputs exist and create the run and engine directories."""
        for label, path in (
            ("model artifact", paths.model_path),
            ("manifest", paths.manifest_path),
        ):
            if not path.exists():
                raise EngineError(f"{cell.run_id}: {label} not found: {path}")
        paths.engine_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def command(self, cell: CellPlan, placement: ResolvedPlacement, paths: RunPaths) -> Command:
        """The driver command for this cell. Start from `driver_arguments()`; add the engine's own
        flags, its environment and any placement wrapper (numactl, apptainer)."""

    def launch(self, command: Command, paths: RunPaths) -> subprocess.Popen[bytes]:
        """Start the driver. Its stdout and stderr go to `engine/stdout.log` and
        `engine/stderr.log`."""
        paths.engine_dir.mkdir(parents=True, exist_ok=True)
        with (
            open(paths.engine_dir / "stdout.log", "wb") as out,
            open(paths.engine_dir / "stderr.log", "wb") as err,
        ):
            return subprocess.Popen(
                list(command.argv),
                cwd=command.cwd,
                env={**os.environ, **command.env},
                stdout=out,
                stderr=err,
            )

    def collect(self, paths: RunPaths, *, cell: CellPlan | None = None) -> CollectedTrace:
        """Read the driver's outputs and validate them (against the cell's W, R, run id and manifest
        when given). A missing file is a problem, not an exception."""
        problems: list[Problem] = []
        loaded: dict[str, Any] = {}
        for name, path, reader in (
            ("requests", paths.requests, read_jsonl),
            ("markers", paths.markers, read_jsonl),
            ("clock", paths.clock, read_json),
            ("driver_info", paths.engine_dir / DRIVER_INFO_FILE, read_json),
        ):
            try:
                loaded[name] = reader(path)
            except FileNotFoundError:
                loaded[name] = None
                problems.append(Problem("missing_file", f"{path.name} was not written"))
            except ValueError as exc:
                loaded[name] = None
                problems.append(Problem("unreadable_file", str(exc)))
        if (
            loaded["requests"] is not None
            and loaded["markers"] is not None
            and loaded["clock"] is not None
        ):
            expected: dict[str, Any] = {}
            if cell is not None:
                expected = {
                    "warmup_requests": cell.protocol.warmup_requests,
                    "measured_requests": cell.protocol.measured_requests,
                    "run_id": cell.run_id,
                    "manifest_sha256": cell.manifest_sha256,
                }
            problems.extend(
                validate_trace(loaded["requests"], loaded["markers"], loaded["clock"], **expected)
            )
        return CollectedTrace(
            requests=loaded["requests"] or [],
            markers=loaded["markers"] or [],
            clock=loaded["clock"],
            driver_info=loaded["driver_info"],
            problems=problems,
        )

    def teardown(
        self, process: subprocess.Popen[bytes] | None, *, grace_seconds: float = 30.0
    ) -> int | None:
        """Wait for the driver to exit; terminate, then kill, if it outlives the grace period."""
        if process is None:
            return None
        try:
            return process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                return process.wait(timeout=grace_seconds)
            except subprocess.TimeoutExpired:
                process.kill()
                return process.wait()

    def dry_run(
        self, cell: CellPlan, placement: ResolvedPlacement, paths: RunPaths | None = None
    ) -> Command:
        """The exact command and environment, without running anything or touching the file
        system."""
        return self.command(cell, placement, paths or RunPaths.placeholder(cell.run_id))

    # -- helpers shared by every adapter
    # --------------------------------------------------------------------------

    def threads_per_rank(self, placement: ResolvedPlacement) -> int:
        """Threads per rank from the engine's `thread_policy` and the resolved CPUs (never a literal
        count)."""
        counts = {len(rank.cpus) for rank in placement.ranks}
        if len(counts) != 1:
            raise EngineError(
                f"ranks have different CPU counts {sorted(counts)}; thread count is ambiguous"
            )
        cpus = counts.pop()
        policy = self.config.settings["thread_policy"]
        threads = cpus - 1 if policy == "all-cores-but-one" else cpus
        if threads < 1:
            raise EngineError(f"thread_policy {policy!r} leaves no thread on {cpus} CPU(s)")
        return threads

    def driver_arguments(
        self, cell: CellPlan, placement: ResolvedPlacement, paths: RunPaths
    ) -> list[str]:
        """The common driver CLI of drivers/README.md, in a fixed order."""
        protocol = cell.protocol
        args = [
            "--run-id", cell.run_id,
            "--model", str(paths.model_path),
            "--manifest", str(paths.manifest_path),
            "--manifest-sha256", cell.manifest_sha256,
            "--input-tokens", str(cell.shape.input_tokens),
            "--output-tokens", str(cell.shape.output_tokens),
            "--context-cap", str(cell.context_cap),
            "--warmup-requests", str(protocol.warmup_requests),
            "--measured-requests", str(protocol.measured_requests),
            "--prewarm-seconds", str(protocol.prewarm_seconds),
            "--perf-cycle", ",".join(protocol.perf_cycle),
            "--threads", str(self.threads_per_rank(placement)),
            "--output-dir", str(paths.run_dir),
        ]  # fmt: skip
        prefill_batch = self.config.settings.get("prefill_batch")
        if prefill_batch is not None:
            args += ["--prefill-batch", str(prefill_batch)]
        if paths.control_pipe is not None:
            args += ["--control-pipe", str(paths.control_pipe)]
        return args
