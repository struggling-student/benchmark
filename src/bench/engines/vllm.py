"""The vLLM CPU adapter (WP-3.3): command, environment and provenance for `drivers/vllm_driver.py`.

vLLM runs from the pinned official CPU image through Apptainer (ADR-002; the image digest is the
build key, ADR-026). The adapter builds, for one cell:

    apptainer exec --cleanenv --env ... --bind ... <vllm.sif> python3 <driver> <common options>
        --tensor-parallel-size N --dtype D --vllm-mode M --expect-env NAME=VALUE ...

- **Ranks.** One tensor-parallel rank per socket (`placement.ranks`, `rank_mode = "per-socket"`), or
  one per memory domain on a placement with `tp_unit: domain` (SNC4, ADR-046/050).
  No `numactl` wrapper: vLLM binds threads itself (`VLLM_CPU_OMP_THREADS_BIND`, one list per rank
  from `placement.vllm_threads_bind`) and rebinds its own memory (`init_cpu_memory_env`), which
  overrides any wrapper (docs/refactor/phase0/engine-facts.md section 11). `placement_wrapper`
  therefore returns an empty list and says so in `run.yaml`.
- **Environment** (all recorded verbatim in `run.yaml` `command.env` and checked inside the driver
  with `--expect-env`): `VLLM_ENABLE_V1_MULTIPROCESSING=1` (from the engine config),
  `VLLM_CPU_OMP_THREADS_BIND`, `VLLM_CPU_KVCACHE_SPACE` (GiB per rank, sized per cell, see
  `kv_cache_gib`), offline and no-telemetry switches, and for the patched variant
  `BENCH_VLLM_MEMORY_NODES`. `OMP_PROC_BIND` and `OMP_PLACES` are never set (ADR-004).
- **Variants.** `vllm` is stock; `vllm-hbm` is patched (ADR-007) and is labelled so in every record.
  The patch is `bench.engines.vllm_patch` (WP-3.4, ADR-035, see `PatchMount`); without that module
  a real launch of a patched variant raises `EngineError` ("patch not available yet (WP-3.4)"). The
  driver gets `--expect-module-sha256` and refuses to run if Python does not import the patched
  file; a dry run shows where the patched file will be mounted.
- **Dry run** needs no build and no model: missing records become placeholders, and the command is
  built by `_placeholder_wrapper`, which mirrors `launch.apptainer_command` when the runtime or
  the image file is missing (a test keeps the two identical).

Nothing here is cluster-validated (brief §12 rule 2); `docs/engines/vllm.md` lists what is verified
and what is not.
"""

from __future__ import annotations

import importlib
import math
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..artifacts import ArtifactError, ArtifactMissing, load_build, load_model_artifact
from ..config import REPO_ROOT, EngineConfig
from ..launch import Bind, LaunchError, apptainer_command, thp_prefix
from ..placement import memory_nodes_per_rank, vllm_threads_bind
from ..trace import Problem
from ..types import ResolvedPlacement
from .base import DRIVER_INFO_FILE, CellPlan, CollectedTrace, Command, Engine, EngineError, RunPaths

__all__ = [
    "ENGINE",
    "IMAGE_PYTHON",
    "KV_HEADROOM",
    "PATCH_MODULE",
    "PatchMount",
    "VllmEngine",
]

GIB = 1024**3
DRIVER_RELATIVE = "drivers/vllm_driver.py"
# The interpreter inside the image. NOT VERIFIED: the image's layout has not been inspected
# (VALIDATION V-VLLM-1, R-06: `apptainer exec <sif> which python3`).
IMAGE_PYTHON = "python3"
# KV bytes sizing rule chosen by WP-3.3 (ADR-028): the exact KV bytes of `context_cap` tokens per
# rank, plus this fraction, rounded up to whole GiB (VLLM_CPU_KVCACHE_SPACE is an integer in GiB,
# `vllm/envs.py:946-951`). Not verified on the cluster: the check is that the engine log reports
# room for at least `context_cap` tokens and does not refuse the cell.
KV_HEADROOM = 0.10
_KV_BYTES = {"f32": 4, "f16": 2, "bf16": 2}
_DTYPE_KV = {"float32": "f32", "bfloat16": "bf16", "float16": "f16"}
PATCH_MODULE = "bench.engines.vllm_patch"
# The vLLM module the patch replaces (`patches/vllm-cpu-worker-hbm.patch`, ADR-007/035).
PATCHED_MODULE = "vllm.v1.worker.cpu_worker"
# Dry runs show this placeholder for the mount target. The real target is
# `bench.engines.vllm_patch.IMAGE_CPU_WORKER` (from the pin's Dockerfile; NOT VERIFIED, V-VLLM-8).
PATCH_TARGET_PLACEHOLDER = "<image site-packages>/vllm/v1/worker/cpu_worker.py"
PATCH_SOURCE_PLACEHOLDER = "<patched cpu_worker.py>"
IMAGE_PLACEHOLDER = "<vllm-image.sif>"
#: Prefixes of the `comm` of vLLM's worker processes (`VLLM::Worker_TP0`, ...): the placement shares
#: are taken over these. The frontend and `VLLM::EngineCore` float over all CPUs and hold a couple
#: of GB wherever they run.
WORKER_COMMS = ("VLLM::Worker",)
HOME_PLACEHOLDER = "<container-home>"  # the node-local home exists only in a real run
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",  # weights and tokenizer come from the local snapshot only
    "VLLM_NO_USAGE_STATS": "1",  # vllm/envs.py:892
    "VLLM_DO_NOT_TRACK": "1",  # vllm/envs.py:893
}


@dataclass(frozen=True, slots=True)
class PatchMount:
    """What the patch work package (WP-3.4) hands the adapter for a patched variant.

    `binds` mount the patched files over the image's (read-only, host path -> in-image path);
    `records` are the `run.yaml` `engine.patches` entries: `{path, sha256, applied_file_sha256}`.
    The contract is the function `bench.engines.vllm_patch.build_mount(config: EngineConfig,
    work_dir: Path) -> PatchMount`.
    """

    binds: tuple[Bind, ...]
    records: tuple[dict[str, Any], ...] = field(default=())


def _is_placeholder(path: Path) -> bool:
    return str(path).startswith("<")


def _placeholder_wrapper(
    image: str,
    command: Sequence[str],
    binds: Sequence[Bind],
    env: dict[str, str],
    home: str,
) -> list[str]:
    """`launch.apptainer_command` for a dry run where the runtime or the image file is missing."""
    wrapped = ["apptainer", "exec", "--cleanenv", "--home", home]
    for name, value in sorted(env.items()):
        wrapped.extend(("--env", f"{name}={value}"))
    for bind in binds:
        wrapped.extend(("--bind", bind.render()))
    return [*wrapped, image, *command]


class VllmEngine(Engine):
    """Adapter for `drivers/vllm_driver.py` (family `vllm`: keys `vllm` and `vllm-hbm`)."""

    family = "vllm"
    rank_mode = "per-socket"  # one tensor-parallel rank per socket (brief 6.3)

    def __init__(self, config: EngineConfig) -> None:
        super().__init__(config)
        self.patch_records: tuple[dict[str, Any], ...] = ()
        self._home: Path | None = None  # the container's home of the current run (node-local temp)

    # -- the container's home
    # -------------------------------------------------------------------------------------------

    def _container_home(self, plan: CellPlan, *, dry_run: bool) -> Path | str:
        """A fresh, writable, node-local home for the container (removed at teardown).

        Inside `--cleanenv` the container's HOME is the user's real home, and vLLM, Triton and
        torch write caches below it. On CRESCO8 that is an AFS home with dangling links, and the
        engine failed to start (`[Errno 2] ... ~/.triton/cache`, 2026-12-01). It is not inside the
        run directory: compile caches would exceed the 20 MB size budget (ADR-019). A dry run
        prints a placeholder and creates nothing."""
        if dry_run:
            return HOME_PLACEHOLDER
        if self._home is None:
            self._home = Path(tempfile.mkdtemp(prefix=f"bench-home-{plan.run_id}-"))
        return self._home

    def teardown(self, process: Any, *, grace_seconds: float = 30.0) -> int | None:
        try:
            return super().teardown(process, grace_seconds=grace_seconds)
        finally:
            if self._home is not None:
                shutil.rmtree(self._home, ignore_errors=True)
                self._home = None

    # -- provenance
    # -------------------------------------------------------------------------------------------

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info["transport"] = f"{self.config.settings['mode']}: AsyncLLM (ADR-004)"
        info["container"] = "apptainer"
        info["notes"] = [
            "no numactl wrapper: vLLM binds threads (VLLM_CPU_OMP_THREADS_BIND) and memory itself",
        ]
        if not self.config.patched:
            info["notes"].append(
                "stock variant: on Flat nodes memory lands on the DDR node of each rank's first "
                "core whatever the placement asks (ADR-007); the placement's mem_nodes are not "
                "applied by this engine"
            )
        return info

    def placement_wrapper(self, plan: CellPlan, placement: ResolvedPlacement) -> list[str]:
        """No host wrapper (see module docstring); recorded as `placement.wrapper: []`."""
        del plan, placement
        return []

    # -- inputs
    # -------------------------------------------------------------------------------------------

    def resolve_model_path(self, plan: CellPlan) -> Path:
        """The snapshot directory vLLM loads: `snapshot_dir` of the prepared artifact (ADR-026)."""
        artifact = load_model_artifact(plan.model.key, plan.cell.checkpoint, self.family)
        snapshot = artifact.record.get("snapshot_dir")
        if not isinstance(snapshot, str) or not snapshot or ".." in Path(snapshot).parts:
            raise ArtifactError(
                f"{artifact.directory}: `snapshot_dir` must be a relative directory name"
            )
        return artifact.directory / snapshot

    def model_path(self, cell: CellPlan) -> Path:
        return self.resolve_model_path(cell)

    def build_block(self, cell: CellPlan) -> dict[str, Any] | None:
        """`engine.build`: the build facts plus the sha256 of the SIF (what runs is the image)."""
        del cell
        from .. import build

        return build.build_block(self.config, "image")

    def image_path(self) -> Path:
        """The SIF built from the pinned image (`build.json` program `image`, ADR-026)."""
        build = load_build(self.config)
        return build.program("image")[0]

    def kv_cache_gib(self, plan: CellPlan, ranks: int) -> tuple[int | None, str | None]:
        """`VLLM_CPU_KVCACHE_SPACE` in GiB per rank (the KV bytes of one worker,
        `vllm/config/cache.py:386`). Returns `(None, reason)` when an architecture fact is null.

        An explicit `settings.kv_cache_bytes` wins (rounded up to whole GiB); otherwise the rule is
        `ceil((1 + KV_HEADROOM) * 2 * layers * kv_heads/ranks * head_dim * dtype_bytes *
        context_cap / GiB)`, at least 1 GiB.
        """
        explicit = self.config.settings.get("kv_cache_bytes")
        if explicit is not None:
            return max(1, math.ceil(explicit / GIB)), None
        model = plan.model
        facts = {name: model.fact(name) for name in ("layers", "kv_heads", "head_dim")}
        missing = [name for name, value in facts.items() if value is None]
        if missing:
            return None, f"{model.key}: architecture fact(s) {', '.join(missing)} are null"
        if facts["kv_heads"] % ranks:
            raise EngineError(
                f"{model.key}: {facts['kv_heads']} KV heads cannot be split over {ranks} ranks"
            )
        dtype_bytes = _KV_BYTES[plan.kv_dtype]
        per_rank = (
            2 * facts["layers"] * (facts["kv_heads"] // ranks) * facts["head_dim"] * dtype_bytes
        ) * plan.context_cap
        return max(1, math.ceil(per_rank * (1 + KV_HEADROOM) / GIB)), None

    # -- command
    # -------------------------------------------------------------------------------------------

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
        """An engine-planned `hybrid` is refused for both variants: vLLM cannot put some arenas in
        HBM and others in DDR (only TinyLlama.c plans both tiers). Page interleave over both tiers
        (ADR-050) runs on the patched variant, whose rank takes a node list; stock vLLM binds to
        the node of its first core whatever the placement asks (ADR-007), so it is refused."""
        del checkpoint, tp_unit
        if tier == "hybrid" and hybrid_policy is not None:
            if config.patched:
                return None
            return (
                "placement:hybrid_needs_patch",
                f"stock vLLM ({config.key}) binds each rank to the DDR node of its first core and "
                "cannot interleave over HBM and DDR; use the patched variant",
            )
        if tier == "hybrid":
            return (
                "placement:hybrid_unsupported",
                f"vLLM ({config.key}) has no hybrid HBM+DDR placement; only TinyLlama.c runs the "
                "hybrid tier",
            )
        return None

    def _check_cell(self, plan: CellPlan, placement: ResolvedPlacement) -> int:
        """Validate the cell for this engine; return the tensor-parallel size."""
        self.refuse_cell(plan, placement)
        ranks = len(placement.ranks)
        per_socket = placement.domains_per_socket or 1  # ADR-046/050: one rank per memory domain
        if ranks != placement.sockets * per_socket:
            raise EngineError(
                f"{plan.run_id}: vLLM runs one rank per "
                f"{'memory domain' if placement.tp_unit == 'domain' else 'socket'}; the placement "
                f"has {ranks} rank(s) for {placement.sockets * per_socket} (resolve it with "
                "ranks='per-socket')"
            )
        dtype = self.config.settings["dtype"][plan.cell.checkpoint]
        implied = _DTYPE_KV.get(dtype)
        if implied is not None and implied != plan.kv_dtype:
            raise EngineError(
                f"{plan.run_id}: dtype {dtype!r} gives a {implied} KV cache (vllm/utils/"
                f"torch_utils.py:539-545) but the engine config asks for {plan.kv_dtype}"
            )
        if self.config.settings["mode"] == "server" and plan.protocol.perf_cycle != ("none",):
            raise EngineError("server mode is a cross-check and runs without perf groups")
        return ranks

    def _environment(
        self, plan: CellPlan, placement: ResolvedPlacement, *, dry_run: bool
    ) -> dict[str, str]:
        env = dict(self.config.env)
        env.update(OFFLINE_ENV)
        env["VLLM_CPU_OMP_THREADS_BIND"] = vllm_threads_bind(placement)
        gib, reason = self.kv_cache_gib(plan, len(placement.ranks))
        if gib is None:
            if not dry_run:
                raise EngineError(f"{plan.run_id}: cannot size the KV cache: {reason}")
            env["VLLM_CPU_KVCACHE_SPACE"] = f"<unsized: {reason}>"
        else:
            env["VLLM_CPU_KVCACHE_SPACE"] = str(gib)
        if self.config.patched:
            env["BENCH_VLLM_MEMORY_NODES"] = memory_nodes_per_rank(placement)
        for name in ("OMP_PROC_BIND", "OMP_PLACES"):  # ADR-004; the config loader rejects them too
            if name in env:
                raise EngineError(f"{name} must never be set for vLLM")
        return env

    def _placeholder_patch(self) -> PatchMount:
        """What a dry run shows: where the patched file will be mounted (WP-3.4 fills it in)."""
        return PatchMount(
            binds=(Bind(Path(PATCH_SOURCE_PLACEHOLDER), Path(PATCH_TARGET_PLACEHOLDER), True),),
            records=tuple({"path": name, "sha256": None} for name in self.config.patches),
        )

    def _patch_module(self) -> Any:
        """The WP-3.4 module, or a clear error while it does not exist."""
        try:
            return importlib.import_module(PATCH_MODULE)
        except ModuleNotFoundError as exc:
            if exc.name != PATCH_MODULE:
                raise
            raise EngineError(
                f"{self.config.key}: patch not available yet (WP-3.4): {PATCH_MODULE} does not "
                "exist, so the patched cpu_worker.py cannot be mounted"
            ) from None

    def _mount_real_patch(self, paths: RunPaths) -> PatchMount:
        module = self._patch_module()
        build_mount = getattr(module, "build_mount", None)
        if not callable(build_mount):
            raise EngineError(f"{PATCH_MODULE} has no build_mount(config, work_dir)")
        mount = build_mount(self.config, paths.engine_dir)
        if not isinstance(mount, PatchMount):
            raise EngineError(f"{PATCH_MODULE}.build_mount must return a PatchMount")
        return mount

    def prepare_cell(self, cell: CellPlan, paths: RunPaths) -> None:
        if self.config.patched:
            self._patch_module()
        super().prepare_cell(cell, paths)
        try:
            image = self.image_path()
        except ArtifactMissing as exc:
            raise EngineError(f"{cell.run_id}: {exc}") from exc
        if not image.is_file():
            raise EngineError(f"{cell.run_id}: the built image is missing: {image}")

    def command(self, cell: CellPlan, placement: ResolvedPlacement, paths: RunPaths) -> Command:
        return self._command(cell, placement, paths, dry_run=False)

    def dry_run(
        self, cell: CellPlan, placement: ResolvedPlacement, paths: RunPaths | None = None
    ) -> Command:
        return self._command(
            cell, placement, paths or RunPaths.placeholder(cell.run_id), dry_run=True
        )

    def _command(
        self, plan: CellPlan, placement: ResolvedPlacement, paths: RunPaths, *, dry_run: bool
    ) -> Command:
        ranks = self._check_cell(plan, placement)
        env = self._environment(plan, placement, dry_run=dry_run)

        # The patch first: a patched variant must fail with the WP-3.4 message before anything else.
        patch: PatchMount | None = None
        if self.config.patched:
            patch = self._placeholder_patch() if dry_run else self._mount_real_patch(paths)
            self.patch_records = patch.records

        # Inputs: records when present; placeholders in a dry run (never invented values).
        model_path = paths.model_path
        if dry_run and _is_placeholder(model_path):
            try:
                model_path = self.resolve_model_path(plan)
            except ArtifactError:
                pass  # keep the placeholder
        image: str | None
        try:
            image = str(self.image_path())
        except ArtifactError as exc:
            if not dry_run:
                raise EngineError(f"{plan.run_id}: {exc}") from exc
            image = None

        driver = REPO_ROOT / DRIVER_RELATIVE
        driver_args = self.driver_arguments(
            plan,
            placement,
            RunPaths(paths.run_dir, model_path, paths.manifest_path, paths.control_pipe),
        )
        inner = [
            IMAGE_PYTHON,
            str(driver),
            *driver_args,
            "--vllm-mode", self.config.settings["mode"],
            "--tensor-parallel-size", str(ranks),
            "--dtype", self.config.settings["dtype"][plan.cell.checkpoint],
            "--max-num-seqs", str(self.config.settings["max_num_seqs"]),
        ]  # fmt: skip
        for name, value in sorted(env.items()):
            inner += ["--expect-env", f"{name}={value}"]
        if patch is not None:  # the driver verifies that Python imports the patched file (ADR-035)
            for record in patch.records:
                if record.get("applied_file_sha256"):
                    inner += [
                        "--expect-module-sha256",
                        f"{PATCHED_MODULE}={record['applied_file_sha256']}",
                    ]

        binds = self._binds(driver, model_path, paths)
        if patch is not None:
            binds.extend(patch.binds)
        home = self._container_home(plan, dry_run=dry_run)

        if (
            image is not None
            and Path(image).is_file()
            and (shutil.which("apptainer") or shutil.which("singularity"))
        ):
            try:
                argv = apptainer_command(image, inner, binds=binds, env=env, home=home)
            except LaunchError as exc:
                raise EngineError(f"{plan.run_id}: {exc}") from exc
        elif dry_run:
            argv = _placeholder_wrapper(image or IMAGE_PLACEHOLDER, inner, binds, env, str(home))
        else:
            try:
                argv = apptainer_command(
                    image or IMAGE_PLACEHOLDER, inner, binds=binds, env=env, home=home
                )
            except LaunchError as exc:
                raise EngineError(f"{plan.run_id}: {exc}") from exc
        return Command(argv=[*thp_prefix(placement), *argv], env=env, cwd=REPO_ROOT)

    @staticmethod
    def _binds(driver: Path, model_path: Path, paths: RunPaths) -> list[Bind]:
        """Same-path bind mounts: the driver's directory, the snapshot and the manifest read-only,
        the run directory and the control pipe read-write. Duplicates collapse."""
        wanted = [
            (driver.parent, True),
            (model_path, True),
            (
                Path("<manifest-dir>")
                if _is_placeholder(paths.manifest_path)
                else paths.manifest_path.parent,
                True,
            ),
            (paths.run_dir, False),
        ]
        if paths.control_pipe is not None:
            wanted.append((paths.control_pipe, False))
        binds: list[Bind] = []
        seen: set[Path] = set()
        for path, read_only in wanted:
            if path in seen:
                continue
            seen.add(path)
            binds.append(Bind(path, path, read_only))
        return binds

    # -- results
    # -------------------------------------------------------------------------------------------

    def collect(self, paths: RunPaths, *, cell: CellPlan | None = None) -> CollectedTrace:
        """Base validation plus the KV-dtype check of ADR-009: the dtype the engine reports must be
        the one the cell asked for (`null` = not reported, no problem)."""
        collected = super().collect(paths, cell=cell)
        info = collected.driver_info
        if cell is not None and isinstance(info, dict):
            reported = (info.get("resolved") or {}).get("kv_dtype")
            if reported is not None and reported != cell.kv_dtype:
                collected.problems.append(
                    Problem(
                        "kv_dtype_mismatch",
                        f"the engine reports a {reported} KV cache, the cell asks for "
                        f"{cell.kv_dtype} ({DRIVER_INFO_FILE} resolved.kv_dtype)",
                    )
                )
        return collected


ENGINE = VllmEngine
