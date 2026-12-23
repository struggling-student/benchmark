"""The llama.cpp adapter (WP-3.6; ADR-005, ADR-009, ADR-011 and its amendment, ADR-012).

It builds the command of `llamacpp_driver` (drivers/README.md, WP-3.2):

    numactl --physcpubind=<cpus> --membind|--interleave=<nodes> \\
        <build>/llamacpp_driver <common driver arguments> <engine options>

- **Placement** (ADR-011): no `--numa`, no `OMP_*` variables (the build has `GGML_OPENMP=OFF`).
  The process is wrapped in `numactl` with the explicit CPU list and the memory policy of the
  resolved placement (`bench.placement.numactl_args`); the thread count is the number of CPUs
  used, and the driver sets the strict threadpool cpumask itself. Weights are loaded with
  `-lm none` (anonymous memory): the instability investigation
  (`docs/history/investigations/llamacpp-placement-instability.md` §4-§6) found first-touch NUMA
  placement and mmap-from-Lustre to be the two causes of 20x run-to-run spread.
- **Engine options** appended after the common driver arguments, one value each, always present
  except `--prefill-ubatch`: `--flash-attn on|off|auto`, `--cache-type-k T`, `--cache-type-v T`,
  `--load-mode M`, `--repack 0|1`, `--prefill-ubatch N`. The names follow llama.cpp's own short
  options (`-fa`, `-ctk`, `-ctv`, `-lm`, `--repack`, `-ub`; `docs/refactor/phase0/engine-facts.md`
  §3); the driver (WP-3.2) must accept exactly these and echo the values it used in
  `engine/driver.json` `resolved`.
- **KV dtype** (ADR-009): `engine.kv_dtype(checkpoint)`, applied to both K and V.
- **Program and model** come from the stores of ADR-026: `artifacts.load_build` and
  `artifacts.load_model_artifact(..., "llamacpp")` (file `gguf`).

`dry_run` works with no build and no model present: the program is then the symbolic
`<build:llamacpp/NAME>`.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .. import artifacts, build
from ..config import EngineConfig
from ..launch import thp_prefix
from ..placement import PlacementError, numactl_args
from ..types import ResolvedPlacement
from .base import CellPlan, Command, Engine, EngineError, RunPaths

__all__ = ["ENGINE", "LlamaCppEngine"]

MODEL_FILE = "gguf"  # ADR-026: file name the adapter looks up in artifact.json


class LlamaCppEngine(Engine):
    """Adapter for `llamacpp_driver` (stock llama.cpp, pin in `configs/engines/llamacpp.yaml`)."""

    family = "llamacpp"
    rank_mode = "single"  # one process: the union of the placement's ranks

    def __init__(self, config: EngineConfig) -> None:
        super().__init__(config)
        self._dry = False

    # -- inputs
    # ---------------------------------------------------------------------------------------------

    def program_name(self, cell: CellPlan) -> str:
        return self.config.driver.programs[cell.cell.checkpoint]

    def model_path(self, cell: CellPlan) -> Path:
        """The prepared GGUF of this cell (`bench prepare`, WP-3.5)."""
        return artifacts.load_model_artifact(
            cell.model.key, cell.cell.checkpoint, self.family
        ).file(MODEL_FILE)

    def program_path(self, cell: CellPlan) -> Path | str:
        path, _ = build.locate_program(
            self.config, self.program_name(cell), allow_missing=self._dry
        )
        return path

    def build_block(self, cell: CellPlan) -> dict[str, Any] | None:
        """The `engine.build` block of `run.yaml` for this cell, or `None` if not built."""
        return build.build_block(self.config, self.program_name(cell))

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        try:
            record = artifacts.load_build(self.config).record
        except artifacts.ArtifactMissing:
            info["build"] = None
        else:
            info["build"] = record.get("build")
        return info

    # -- placement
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
        """An engine-planned `hybrid` is refused: llama.cpp is placed by one `numactl` memory policy
        and has no way to put some arenas in HBM and others in DDR (only TinyLlama.c plans both
        tiers). Page interleave over both tiers runs (ADR-050). One rank per memory domain is
        refused: llama.cpp has no CPU tensor parallelism, it is one process."""
        del config, checkpoint
        if tp_unit == "domain":
            return (
                "placement:domain_ranks_unsupported",
                "llama.cpp is one process without CPU tensor parallelism; it cannot run one rank "
                "per memory domain (use the -sock placement)",
            )
        if tier == "hybrid" and hybrid_policy is None:
            return (
                "placement:hybrid_unsupported",
                "llama.cpp has no hybrid HBM+DDR placement (one numactl memory policy per "
                "process); only TinyLlama.c runs the hybrid tier",
            )
        return None

    def placement_wrapper(self, cell: CellPlan, placement: ResolvedPlacement) -> list[str]:
        """`numactl` with the explicit CPU list and the memory policy (ADR-011 and amendment)."""
        del cell
        try:
            return ["numactl", *numactl_args(placement.union())]
        except PlacementError as exc:
            raise EngineError(f"cannot build the numactl wrapper: {exc}") from exc

    def amx_expected(self, cell: CellPlan) -> dict[str, bool]:
        """ADR-012 per phase. AMX is used only for Q8_0 matmuls with at least 2 rows, through the
        repacked extra buffer, so `repack: false` removes it (engine-facts §1a, §1d)."""
        expected = dict(cell.cell.amx_expected)
        if not self.config.settings["repack"]:
            expected["prefill"] = False
        return expected

    # -- command
    # ---------------------------------------------------------------------------------------------

    def engine_arguments(self, cell: CellPlan) -> list[str]:
        settings = self.config.settings
        kv = cell.kv_dtype
        args = [
            "--flash-attn", str(settings["flash_attention"]),
            "--cache-type-k", kv,
            "--cache-type-v", kv,
            "--load-mode", str(settings["load_mode"]),
            "--repack", "1" if settings["repack"] else "0",
        ]  # fmt: skip
        if settings["prefill_ubatch"] is not None:
            args += ["--prefill-ubatch", str(settings["prefill_ubatch"])]
        return args

    def command(self, cell: CellPlan, placement: ResolvedPlacement, paths: RunPaths) -> Command:
        self.refuse_cell(cell, placement)
        single = placement.union()
        argv = [
            *thp_prefix(single),
            *self.placement_wrapper(cell, single),
            str(self.program_path(cell)),
            *self.driver_arguments(cell, single, paths),
            *self.engine_arguments(cell),
        ]
        return Command(argv=argv, env=dict(self.config.env), cwd=paths.run_dir)

    # -- lifecycle
    # ---------------------------------------------------------------------------------------------

    def dry_run(
        self, cell: CellPlan, placement: ResolvedPlacement, paths: RunPaths | None = None
    ) -> Command:
        self._dry = True
        try:
            return super().dry_run(cell, placement, paths)
        finally:
            self._dry = False

    def prepare_cell(self, cell: CellPlan, paths: RunPaths) -> None:
        if shutil.which("numactl") is None:
            raise EngineError(f"{cell.run_id}: numactl not found; llama.cpp placement needs it")
        program = self.program_path(cell)
        if not Path(program).is_file():
            raise EngineError(f"{cell.run_id}: driver program not found: {program}")
        super().prepare_cell(cell, paths)


ENGINE = LlamaCppEngine
