"""The TinyLlama.c adapter (WP-3.6; ADR-006, ADR-009, ADR-010, ADR-012, ADR-013).

It builds the command of `tinyllama_driver_fp32` / `tinyllama_driver_q8` (drivers/README.md,
WP-3.1), which links the engine's own sources at the pin (ADR-006):

    numactl --physcpubind=<cpus> <build>/tinyllama_driver_<class> <common driver arguments>

with the engine's own `LLAMA_*` environment as the execution and placement controls
(`TinyLlama.c@c5c73e3:docs/configuration.md`, cited as `TL-config:<line>`):

- `LLAMA_SOCKETS`: the placement's socket count. Explicit, "for controlled comparisons"
  (TL-config:140); unset it is 2 on an HBM node (TL-config:94).
- `LLAMA_PLACEMENT`: `hbm-only` for the `hbm` tier ("binds all planned data to socket-local
  HBM"), `ddr` for the `ddr` tier ("binds the same arenas to DDR"; TL-config:138-140), `hybrid`
  for the `hybrid` tier (the engine's planner splits the arenas over the socket's HBM and DDR;
  TL-config:143-168).
- `LLAMA_PLACEMENT_STRICT`: the `placement_strict` setting. Page placement is verified and a wrong
  page fails the run; `hbm-only` and `hybrid` require it (TL-config:97, 141).
- `LLAMA_KERNELS`: the `kernels` setting, the instruction set (TL-config:57).
- `LLAMA_PREFILL_BATCH`: the `prefill_batch` setting, only when set (TL-config:73); the driver also
  receives `--prefill-batch`.

`LLAMA_HYBRID_*` variables are the engine config's (`env`), never derived: the `tinyllama-rows`
variant sets `LLAMA_HYBRID_SPLIT=rows`, which the engine accepts only with `LLAMA_PLACEMENT=hybrid`
and a Q8 checkpoint (TL-config:153-165), so `refusal` skips its other cells.

**Is TinyLlama.c wrapped in numactl?** Only for the CPU set, never for memory. The engine reads the
topology and the process's allowed CPUs itself: "Teams pin one worker per allowed physical core and
verify the affinity" (`docs/architecture.md:191`), "A job bound to one socket (`numactl
--cpunodebind`, a one-socket allocation) therefore keeps one [socket]" (`architecture.md:64`),
`LLAMA_THREADS` defaults to "every allowed CPU" (TL-config:92). So `--physcpubind=<explicit list>`
is how the harness chooses the socket and keeps reserved cores free (`bench.placement.numactl_args`
first element). Memory is bound by the engine: every region is one `mmap` bound to one node with
`mbind` before first touch, verified page by page, and a bind failure is fatal
(`architecture.md:158-162`; TL-config:138-141). A `--membind` or `--interleave` policy underneath
would add nothing and could hide a TinyLlama.c planning failure, so none is set.

**Threads are per socket.** At the pin `LLAMA_THREADS` is the team size of each socket ("team
size (default: ... each socket's allowed physical cores with two sockets)", TL-config:92); one value
serves every socket, and with a planned placement a value above one socket's allowed CPUs is fatal
(`src/kernels/kernels_simd.c:295-332`). The adapter therefore resolves its placement with one
rank per socket (`rank_mode = "per-socket"`), passes `--threads` = the CPUs of one socket (the
driver sets `LLAMA_THREADS` from it, ADR-027) and refuses a placement whose sockets have unequal
CPU counts. The process itself is still one, wrapped with the union of the sockets' CPUs.

**Rank units (ADR-046).** A placement that names its rank unit (`tp_unit`, the `snc4-*` keys)
resolves to the ranks the engine will start: one per socket, or one per memory domain
(`domains_per_socket` per socket). For such a placement the adapter also sets `LLAMA_TP_UNIT`,
`LLAMA_DOMAINS_PER_SOCKET` (domain ranks only) and `LLAMA_THREADS` (the CPUs of one rank, equal to
`--threads`, which the driver accepts), so every knob of the arm is in the recorded command
environment; `--threads` is the CPUs of one rank as before. Only an engine config with
`settings.tp_unit_knobs: true` (a pin that knows both variables, `tinyllama-snc4`) may run such a
placement; any other is refused (`engine:tp_unit_unsupported`). A placement without `tp_unit`
gets exactly the variables above, whatever the engine config.

Deliberately not set (all recorded in `docs/engines/tinyllama.md`): `LLAMA_BENCH_PREWARM_SECONDS`
(only with the CLI's `--benchmark`, TL-config:110, which the driver does not use; the driver does
its own prewarm from `--prewarm-seconds`, ADR-013, C10), `LLAMA_THREADS` (the driver receives
`--threads`, per socket; set as well only for a placement with a rank unit), `LLAMA_TOPOLOGY`
(auto), `LLAMA_PRECISION` (FP32 stays FP32).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .. import artifacts, build
from ..config import EngineConfig
from ..launch import thp_prefix
from ..placement import PlacementError, physcpubind_arg
from ..trace import Problem
from ..types import ResolvedPlacement
from .base import (
    DRIVER_INFO_FILE,
    CellPlan,
    CollectedTrace,
    Command,
    Engine,
    EngineError,
    RunPaths,
)

__all__ = ["ENGINE", "TinyLlamaEngine"]

MODEL_FILE = "checkpoint"  # ADR-026: the v3 export, or the gs32 repack for Q8
PLACEMENT_BY_TIER = {"hbm": "hbm-only", "ddr": "ddr", "hybrid": "hybrid"}
#: Tiers whose LLAMA_PLACEMENT requires LLAMA_PLACEMENT_STRICT=1 (TL-config:97).
STRICT_TIERS = ("hbm", "hybrid")


class TinyLlamaEngine(Engine):
    """Adapter for the TinyLlama.c drivers (stock engine at the pin of tinyllama.yaml)."""

    family = "tinyllama"
    # One process, but one worker team per socket (the engine's own tensor parallelism): the
    # per-socket ranks give the team size, `union()` the process's CPU set.
    rank_mode = "per-socket"

    def __init__(self, config: EngineConfig) -> None:
        super().__init__(config)
        self._dry = False
        reserved = sorted(name for name in self.environment_names() if name in config.env)
        if reserved:
            raise EngineError(
                f"engine config {config.key!r}: env sets {', '.join(reserved)}, "
                "which the adapter derives from the settings and the placement"
            )

    # -- inputs
    # ---------------------------------------------------------------------------------------------

    @staticmethod
    def environment_names() -> tuple[str, ...]:
        return (
            "LLAMA_SOCKETS",
            "LLAMA_PLACEMENT",
            "LLAMA_PLACEMENT_STRICT",
            "LLAMA_KERNELS",
            "LLAMA_PREFILL_BATCH",
            "LLAMA_TP_UNIT",  # ADR-046: from the placement's tp_unit
            "LLAMA_DOMAINS_PER_SOCKET",
            "LLAMA_KV_DTYPE",  # ADR-049: these four from the settings, in Q8 cells only
            "LLAMA_Q8_DECODE",
            "LLAMA_HYBRID_PACKED",
            "LLAMA_HYBRID_WEIGHTS_HBM_LAYERS",
        )

    def program_name(self, cell: CellPlan) -> str:
        return self.config.driver.programs[cell.cell.checkpoint]

    def model_path(self, cell: CellPlan) -> Path:
        """The prepared TinyLlama.c checkpoint of this cell (`bench prepare`, WP-3.5)."""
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

    # -- placement and environment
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
        """`hbm-only` and `hybrid` need strict placement (TL-config:97); `LLAMA_HYBRID_SPLIT=rows`
        needs `LLAMA_PLACEMENT=hybrid` and a Q8 checkpoint (TL-config:153-165). Page interleave
        over both tiers (ADR-050) is refused: the engine plans and binds its own memory.
        `LLAMA_HYBRID_PACKED=split` needs packed decode (ADR-051)."""
        del tp_unit
        if hybrid_policy is not None:
            return (
                "placement:hybrid_is_engine_planned",
                "TinyLlama.c plans both tiers itself; use the hybrid-* placements",
            )
        if tier in STRICT_TIERS and not config.settings["placement_strict"]:
            return (
                "engine:placement_not_strict",
                f"LLAMA_PLACEMENT={PLACEMENT_BY_TIER[tier]} requires placement_strict "
                "(TL-config:97)",
            )
        if (
            tier == "hybrid"
            and checkpoint == "q8"
            and config.settings.get("hybrid_packed") == "split"
            and config.settings.get("q8_decode") != "packed"
        ):
            return (
                "engine:split_needs_packed_decode",
                f"{config.key}: LLAMA_HYBRID_PACKED=split needs LLAMA_Q8_DECODE=packed (ADR-051)",
            )
        if config.env.get("LLAMA_HYBRID_SPLIT") == "rows":
            if tier != "hybrid":
                return (
                    "placement:rows_needs_hybrid",
                    f"{config.key}: LLAMA_HYBRID_SPLIT=rows runs only with LLAMA_PLACEMENT=hybrid "
                    f"(tier {tier!r} given)",
                )
            if checkpoint != "q8":
                return (
                    "engine:rows_needs_q8",
                    f"{config.key}: LLAMA_HYBRID_SPLIT=rows needs a Q8 checkpoint "
                    f"({checkpoint} given)",
                )
            settings = config.settings
            if settings.get("q8_decode") == "packed":
                return (
                    "engine:rows_ignored_by_packed_decode",
                    f"{config.key}: with LLAMA_Q8_DECODE=packed decode ignores the row split, so "
                    "the cell would not measure this variant (ADR-049)",
                )
            if settings.get("hybrid_weights_hbm_layers") is not None:
                return (
                    "engine:rows_refuses_weight_layers",
                    f"{config.key}: LLAMA_HYBRID_SPLIT=rows refuses "
                    "LLAMA_HYBRID_WEIGHTS_HBM_LAYERS (ADR-049)",
                )
        return None

    @staticmethod
    def q8_environment(config: EngineConfig, tier: str) -> dict[str, str]:
        """The variables of a Q8 cell's settings (ADR-049); an FP32 cell never gets them. F32 KV and
        null settings set nothing: the engine's default runs, and `collect` checks the KV type."""
        settings = config.settings
        env = {}
        if settings["kv_dtype"]["q8"] != "f32":
            env["LLAMA_KV_DTYPE"] = str(settings["kv_dtype"]["q8"])
        if settings.get("q8_decode") is not None:
            env["LLAMA_Q8_DECODE"] = str(settings["q8_decode"])
        if tier == "hybrid":
            if settings.get("hybrid_packed") is not None:
                env["LLAMA_HYBRID_PACKED"] = str(settings["hybrid_packed"])
            if settings.get("hybrid_weights_hbm_layers") is not None:
                env["LLAMA_HYBRID_WEIGHTS_HBM_LAYERS"] = str(settings["hybrid_weights_hbm_layers"])
        return env

    def threads_per_rank(self, placement: ResolvedPlacement) -> int:
        """`--threads` = the team size of ONE socket (`LLAMA_THREADS`, TL-config:92), never the
        CPUs of all sockets: a planned placement refuses a team larger than one socket's allowed
        CPUs (`TinyLlama.c@c5c73e3:src/kernels/kernels_simd.c:295-332`). Needs one rank per
        socket; sockets with unequal CPU counts are refused, because one `LLAMA_THREADS` serves
        every socket. With domain ranks (ADR-046) the team is one memory domain's CPUs and the
        placement has `domains_per_socket` ranks per socket."""
        ranks = placement.ranks
        per_socket = placement.domains_per_socket if placement.tp_unit == "domain" else 1
        expected = placement.sockets * (per_socket or 1)
        if len(ranks) != expected:
            raise EngineError(
                f"TinyLlama.c sets LLAMA_THREADS per rank (TL-config:92), but the placement has "
                f"{len(ranks)} rank(s) where {expected} are expected for {placement.sockets} "
                "socket(s): resolve it with one rank per socket, or per memory domain "
                "(ranks='per-socket')"
            )
        counts = [len(rank.cpus) for rank in ranks]
        if len(set(counts)) != 1:
            raise EngineError(
                f"the sockets of this placement have unequal CPU counts {counts}: TinyLlama.c "
                "takes one LLAMA_THREADS for every socket (TL-config:92) and a planned placement "
                "refuses a team larger than a socket's allowed CPUs (src/kernels/kernels_simd.c)"
            )
        return super().threads_per_rank(placement)

    def placement_wrapper(self, cell: CellPlan, placement: ResolvedPlacement) -> list[str]:
        """`numactl --physcpubind=<explicit list>` only: the engine binds its own memory."""
        del cell
        try:
            return ["numactl", physcpubind_arg(placement.union())]
        except PlacementError as exc:
            raise EngineError(f"cannot build the numactl wrapper: {exc}") from exc

    def environment(self, cell: CellPlan, placement: ResolvedPlacement) -> dict[str, str]:
        """The `LLAMA_*` variables of this cell (config `env` first, then the derived ones). A
        placement with a rank unit (ADR-046) adds `LLAMA_TP_UNIT`, `LLAMA_DOMAINS_PER_SOCKET` and
        `LLAMA_THREADS`; it needs the per-rank placement, not its union."""
        settings = self.config.settings
        single = placement.union()
        strict = bool(settings["placement_strict"])
        self.refuse_cell(cell, single)
        env = dict(self.config.env)
        if cell.cell.checkpoint == "q8":
            env.update(self.q8_environment(self.config, single.tier))
        env["LLAMA_SOCKETS"] = str(single.sockets)
        env["LLAMA_PLACEMENT"] = PLACEMENT_BY_TIER[single.tier]
        env["LLAMA_PLACEMENT_STRICT"] = "1" if strict else "0"
        env["LLAMA_KERNELS"] = str(settings["kernels"])
        if settings["prefill_batch"] is not None:
            env["LLAMA_PREFILL_BATCH"] = str(settings["prefill_batch"])
        if single.tp_unit is not None:
            if not settings.get("tp_unit_knobs", False):
                raise EngineError(
                    f"{cell.run_id}: engine:tp_unit_unsupported: placement "
                    f"{single.treatment or cell.cell.placement} asks for rank unit "
                    f"{single.tp_unit!r}, and engine config {self.config.key!r} does not declare "
                    "settings.tp_unit_knobs (its pin may not know LLAMA_TP_UNIT and "
                    "LLAMA_DOMAINS_PER_SOCKET)"
                )
            env["LLAMA_TP_UNIT"] = single.tp_unit
            if single.domains_per_socket is not None:
                env["LLAMA_DOMAINS_PER_SOCKET"] = str(single.domains_per_socket)
            env["LLAMA_THREADS"] = str(self.threads_per_rank(placement))
        return env

    def placement_notes(self, placement: ResolvedPlacement) -> list[str]:
        """Things the engine's documentation does not cover for this placement (never an error)."""
        single = placement.union()
        notes = []
        if single.tp_unit is not None:
            count = len(placement.ranks)
            unit = "memory domain" if single.tp_unit == "domain" else "socket"
            notes.append(
                f"rank unit {single.tp_unit} (ADR-046): {count} rank(s), one per {unit}; the "
                "started ranks, their CPUs and bound nodes are checked against the engine's "
                "placement report (thread_count)"
            )
        elif len(single.cpu_nodes) > single.sockets:
            if self.config.settings.get("tp_unit_knobs", False):
                notes.append(
                    "sub-NUMA clustering: the placement names no rank unit, so LLAMA_TP_UNIT and "
                    "LLAMA_DOMAINS_PER_SOCKET are unset and the engine's defaults apply"
                )
            else:
                notes.append(
                    "sub-NUMA clustering: TinyLlama.c documents Flat/Quadrant nodes only "
                    "(TL-config:138); LLAMA_PLACEMENT on SNC4 is not verified"
                )
        if not self.config.settings["placement_strict"]:
            notes.append("LLAMA_PLACEMENT_STRICT=0: legacy fallback, placement is not enforced")
        if single.tier == "hybrid":
            split = self.config.env.get("LLAMA_HYBRID_SPLIT", "engine default")
            notes.append(
                f"hybrid: the engine's planner splits the arenas over HBM and DDR "
                f"(LLAMA_HYBRID_SPLIT={split}); the harness binds only the CPU set"
            )
        return notes

    def amx_expected(self, cell: CellPlan) -> dict[str, bool]:
        """ADR-012 per phase. `auto` and `amx` take AMX-INT8 for batched W8A8 prefill; `scalar` and
        `avx512` never do; a prefill batch of 1 runs no batched GEMM (TL-config:57, 73)."""
        expected = dict(cell.cell.amx_expected)
        settings = self.config.settings
        if settings["kernels"] not in ("auto", "amx") or settings["prefill_batch"] == 1:
            expected["prefill"] = False
        if cell.cell.checkpoint == "q8" and cell.kv_dtype == "bf16":
            expected["decode"] = True  # decode attention reads the BF16 cache with AMX (ADR-049)
        return expected

    # -- command
    # ---------------------------------------------------------------------------------------------

    def command(self, cell: CellPlan, placement: ResolvedPlacement, paths: RunPaths) -> Command:
        """One process on the union of the sockets' CPUs; `--threads` from the per-socket ranks
        (`threads_per_rank`)."""
        single = placement.union()
        argv = [
            *thp_prefix(single),
            *self.placement_wrapper(cell, single),
            str(self.program_path(cell)),
            *self.driver_arguments(cell, placement, paths),
        ]
        return Command(argv=argv, env=self.environment(cell, placement), cwd=paths.run_dir)

    # -- results
    # ---------------------------------------------------------------------------------------------

    def collect(self, paths: RunPaths, *, cell: CellPlan | None = None) -> CollectedTrace:
        """Base validation plus ADR-049: the KV type and the decode weights the engine says it used
        must be the ones the cell asked for. Null counts as a difference for anything but F32 KV:
        an engine that cannot name the setting does not have it."""
        collected = super().collect(paths, cell=cell)
        info = collected.driver_info
        if cell is None or not isinstance(info, dict):
            return collected
        resolved = info.get("resolved") or {}
        checks = [("kv_dtype", cell.kv_dtype, "f32")]
        wanted = self.config.settings.get("q8_decode")
        if cell.cell.checkpoint == "q8" and wanted is not None:
            checks.append(("q8_decode", wanted, None))
        for name, asked, implied in checks:
            used = resolved.get(name)
            if used != asked and not (used is None and asked == implied):
                collected.problems.append(
                    Problem(
                        f"{name}_mismatch",
                        f"the cell asks for {name} {asked}, the engine ran "
                        f"{used or 'something it does not report'} "
                        f"({DRIVER_INFO_FILE} resolved.{name})",
                    )
                )
        return collected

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
            raise EngineError(f"{cell.run_id}: numactl not found; the CPU set is bound with it")
        program = self.program_path(cell)
        if not Path(program).is_file():
            raise EngineError(f"{cell.run_id}: driver program not found: {program}")
        super().prepare_cell(cell, paths)


ENGINE = TinyLlamaEngine
