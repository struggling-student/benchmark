"""The vLLM HBM patch (WP-3.4, ADR-007, ADR-035): apply, hash, mount, and tell which variant ran.

Stock vLLM v0.34.0 binds every CPU worker's memory to the NUMA node of the worker's first core
(`vllm/v1/worker/cpu_worker.py:41-74`), which is DDR on Xeon Max Flat nodes, and overrides any
`numactl` policy (docs/refactor/phase0/engine-facts.md section 11). The labelled variant `vllm-hbm`
replaces that file with a patched copy:

- `patches/vendor/v0.34.0/vllm/v1/worker/cpu_worker.py` is the stock file at the pin (sha256
  checked against `VENDORED_SHA256` before anything is applied);
- `patches/vllm-cpu-worker-hbm.patch` is the unified diff against it (the source of truth);
- the patched worker reads `BENCH_VLLM_MEMORY_NODES` (one comma list of node ids per rank, `|`
  between ranks; the adapter computes it with `bench.placement.memory_nodes_per_rank`), uses the
  rank's list in `init_cpu_memory_env` (several nodes interleave) and the same set in
  `determine_available_memory`. Unset = stock. Malformed = it raises.

`build_mount(config, work_dir)` applies the diff with the strict applier below, checks the result
against `PATCHED_SHA256`, writes it under `work_dir` and returns the read-only bind over the
image's file plus the `run.yaml` `engine.patches` record.

The applier is pure Python on purpose: exact context at the exact line numbers (no fuzz, no
offset, unlike GNU `patch` defaults or `git apply` offsets), no dependency on a `git`/`patch`
binary on compute nodes, and the same code runs in the tests. The tests cross-check it with
`git apply` when git is installed.

`parse_memory_nodes` / `memory_nodes_for_rank` restate the patched worker's parsing rules (the
worker runs inside the image and cannot import `bench`); `tests/test_vllm_patch.py` runs both
against one table of cases. `detect_variant` reads measured per-process bytes by node (the shape
of `placement.json` `measured.*.per_process[]`, WP-4.3) and names the variant whose signature the
memory shows.

Nothing here is cluster-validated (brief §12 rule 2): the in-image path of `cpu_worker.py` and the
real NUMA behaviour are V-VLLM-2, V-VLLM-8 and V-VLLM-9 in docs/refactor/VALIDATION.md.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from ..config import REPO_ROOT, EngineConfig
from ..launch import Bind
from ..types import RankPlacement, ResolvedPlacement
from .base import EngineError
from .vllm import PatchMount

__all__ = [
    "IMAGE_CPU_WORKER",
    "IMAGE_CPU_WORKER_ENV",
    "MEMORY_NODES_ENV",
    "PATCHED_FILE_NAME",
    "PATCHED_SHA256",
    "PATCH_RELATIVE",
    "PatchError",
    "UPSTREAM_COMMIT",
    "VARIANT_HBM",
    "VARIANT_STOCK",
    "VARIANT_UNDETERMINED",
    "VENDORED_RELATIVE",
    "VENDORED_SHA256",
    "VariantCheck",
    "apply_unified_diff",
    "build_mount",
    "detect_variant",
    "image_cpu_worker",
    "memory_nodes_for_rank",
    "parse_memory_nodes",
    "patched_source",
]

MEMORY_NODES_ENV = "BENCH_VLLM_MEMORY_NODES"
UPSTREAM_COMMIT = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"  # v0.34.0, ADR-002
UPSTREAM_FILE = "vllm/v1/worker/cpu_worker.py"
PATCH_RELATIVE = "patches/vllm-cpu-worker-hbm.patch"
VENDORED_RELATIVE = f"patches/vendor/v0.34.0/{UPSTREAM_FILE}"
# sha256 of the stock file at UPSTREAM_COMMIT. Its git blob id,
# f1985c44eab940d0b093eb5b5dc4965b105d3b2e, is the blob of `vllm/v1/worker/cpu_worker.py` in that
# commit's tree (patches/README.md).
VENDORED_SHA256 = "be7dbdefd462412a9017871c4b47dee4de825f3618ba6547eae024e218744213"
# sha256 of the vendored file after the patch; `git apply` of the patch gives the same bytes.
PATCHED_SHA256 = "af8951026c7d97f912f486e977ef353b4546ec208fc7afb04f99675c4a8d17cc"
PATCHED_FILE_NAME = "cpu_worker.py"
PATCH_WORK_SUBDIR = "vllm-hbm-patch"

# Where the image keeps vLLM's `cpu_worker.py`. NOT VERIFIED: the image was never inspected
# (V-VLLM-8). Derived from the pin's `docker/Dockerfile.cpu`: `ARG PYTHON_VERSION=3.12` (line 87),
# `VIRTUAL_ENV="/opt/venv"` (line 125), `uv venv --python ${PYTHON_VERSION} ... ${VIRTUAL_ENV}`
# (line 127), and the release stage `vllm-openai` installs the wheel into that venv (lines
# 472-479). Whether the published image was built with these defaults is not known. The check:
# `apptainer exec <sif> python3 -c "import importlib.util as u;
# print(u.find_spec('vllm').submodule_search_locations[0])"` must print the directory that
# contains `v1/worker/cpu_worker.py` here. `IMAGE_CPU_WORKER_ENV` overrides it without a code
# change.
IMAGE_CPU_WORKER = "/opt/venv/lib/python3.12/site-packages/vllm/v1/worker/cpu_worker.py"
IMAGE_CPU_WORKER_ENV = "BENCH_VLLM_IMAGE_CPU_WORKER"

VARIANT_STOCK = "stock"
VARIANT_HBM = "hbm-patched"
VARIANT_UNDETERMINED = "undetermined"

_HUNK = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_NO_NEWLINE = "\\ No newline at end of file"


class PatchError(EngineError):
    """The patch cannot be applied, verified or mounted."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------------------------------
# BENCH_VLLM_MEMORY_NODES (same rules as `_bench_parse_memory_nodes` / `_bench_select_memory_nodes`
# in the patched worker; one shared test table keeps them equal)


def parse_memory_nodes(value: str) -> tuple[tuple[int, ...], ...]:
    """One tuple of NUMA node ids per rank. Raises `ValueError` on anything else.

    Rules: not empty; ranks separated by `|`; each rank a non-empty comma list of ASCII decimal
    node ids (no spaces, signs, ranges or empty items); no node twice within a rank.
    """

    if not value:
        raise ValueError(f"{MEMORY_NODES_ENV} is set but empty")
    ranks: list[tuple[int, ...]] = []
    for index, part in enumerate(value.split("|")):
        items = part.split(",")
        if not all(item.isascii() and item.isdigit() for item in items):
            raise ValueError(
                f"{MEMORY_NODES_ENV}={value!r}: the list of rank {index} ({part!r}) is not a "
                "comma list of NUMA node ids"
            )
        nodes = tuple(int(item) for item in items)
        if len(set(nodes)) != len(nodes):
            raise ValueError(
                f"{MEMORY_NODES_ENV}={value!r}: the list of rank {index} ({part!r}) repeats a node"
            )
        ranks.append(nodes)
    return tuple(ranks)


def memory_nodes_for_rank(
    value: str | None,
    local_rank: int,
    local_world_size: int,
    *,
    data_parallel_size: int = 1,
    visible_nodes: Sequence[int] | None = None,
) -> tuple[int, ...] | None:
    """The node list of `local_rank`, or `None` when the variable is unset (stock behaviour).

    Raises `ValueError` for a malformed value, data parallelism, a rank count that differs from
    `local_world_size` (as vLLM's own `VLLM_CPU_OMP_THREADS_BIND` check does,
    `vllm/utils/ompmultiprocessing.py:164`), a rank without a list, or (when `visible_nodes` is
    given) a node the process cannot allocate on.
    """

    if value is None:
        return None
    ranks = parse_memory_nodes(value)
    if data_parallel_size != 1:
        raise ValueError(
            f"{MEMORY_NODES_ENV} supports data_parallel_size 1 only, got {data_parallel_size}"
        )
    if len(ranks) != local_world_size:
        raise ValueError(
            f"{MEMORY_NODES_ENV}={value!r} has {len(ranks)} rank list(s); the local world size "
            f"is {local_world_size}"
        )
    if not 0 <= local_rank < len(ranks):
        raise ValueError(f"{MEMORY_NODES_ENV}={value!r} has no list for local rank {local_rank}")
    nodes = ranks[local_rank]
    if visible_nodes is not None:
        hidden = [node for node in nodes if node not in visible_nodes]
        if hidden:
            raise ValueError(
                f"{MEMORY_NODES_ENV}: node(s) {hidden} of local rank {local_rank} are not "
                f"visible memory nodes {list(visible_nodes)}"
            )
    return nodes


# --------------------------------------------------------------------------------------------------
# Strict unified-diff applier


@dataclass(frozen=True, slots=True)
class _Hunk:
    old_start: int
    old_lines: tuple[str, ...]
    new_lines: tuple[str, ...]


def _parse_diff(diff: str, target: str) -> list[_Hunk]:
    """Hunks of the one file `target` (`--- a/<target>` / `+++ b/<target>`). Leading text before
    the first `--- ` line is ignored (the patch's comment header, as `git apply` does)."""

    lines = diff.splitlines(keepends=True)
    index = 0
    while index < len(lines) and not lines[index].startswith("--- "):
        index += 1
    if index + 1 >= len(lines):
        raise PatchError("the patch has no file header (`--- a/...` / `+++ b/...`)")
    if not lines[index + 1].startswith("+++ "):
        raise PatchError("the patch's `--- ` line is not followed by `+++ `")
    old_name = lines[index].removeprefix("--- ").rstrip("\n").split("\t")[0]
    new_name = lines[index + 1].removeprefix("+++ ").rstrip("\n").split("\t")[0]
    if old_name != f"a/{target}" or new_name != f"b/{target}":
        raise PatchError(f"the patch touches {old_name} -> {new_name}, expected a/{target}")
    index = index + 1 + 1  # past the `---` and `+++` lines
    hunks: list[_Hunk] = []
    while index < len(lines):
        line = lines[index]
        if line.startswith("--- "):
            raise PatchError("the patch touches more than one file")
        match = _HUNK.match(line)
        if match is None:
            raise PatchError(f"patch line {index + 1}: expected a hunk header, got {line!r}")
        old_start = int(match["old_start"])
        old_count = int(match["old_count"] or "1")
        new_count = int(match["new_count"] or "1")
        index += 1
        old: list[str] = []
        new: list[str] = []
        while len(old) < old_count or len(new) < new_count:
            if index >= len(lines):
                raise PatchError("the patch ends inside a hunk")
            body = lines[index]
            tag, text = body[:1], body[1:]
            if tag == " ":
                old.append(text)
                new.append(text)
            elif tag == "-":
                old.append(text)
            elif tag == "+":
                new.append(text)
            else:
                raise PatchError(f"patch line {index + 1}: unexpected hunk line {body!r}")
            index += 1
            if index < len(lines) and lines[index].rstrip("\n") == _NO_NEWLINE:
                for side in (old, new) if tag == " " else (old,) if tag == "-" else (new,):
                    side[-1] = side[-1].rstrip("\n")
                index += 1
        if len(old) != old_count or len(new) != new_count:
            raise PatchError(f"hunk at old line {old_start}: line counts do not match its header")
        hunks.append(_Hunk(old_start, tuple(old), tuple(new)))
    if not hunks:
        raise PatchError("the patch has no hunk")
    return hunks


def apply_unified_diff(original: str, diff: str, target: str = UPSTREAM_FILE) -> str:
    """Apply a one-file unified diff exactly: every hunk's old lines must match the original at
    the line number its header names (no fuzz, no offset), hunks in order and not overlapping."""

    source = original.splitlines(keepends=True)
    result: list[str] = []
    cursor = 0  # 0-based index of the next original line not yet copied
    for hunk in _parse_diff(diff, target):
        start = hunk.old_start - 1 if hunk.old_lines else hunk.old_start
        if start < cursor:
            raise PatchError(f"hunk at old line {hunk.old_start} overlaps the previous hunk")
        actual = tuple(source[start : start + len(hunk.old_lines)])
        if actual != hunk.old_lines:
            raise PatchError(
                f"hunk at old line {hunk.old_start} does not match {target} (the file is not the "
                "one the patch was made against)"
            )
        result.extend(source[cursor:start])
        result.extend(hunk.new_lines)
        cursor = start + len(hunk.old_lines)
    result.extend(source[cursor:])
    return "".join(result)


def patched_source(repo_root: Path = REPO_ROOT) -> tuple[bytes, dict[str, Any]]:
    """The patched `cpu_worker.py` bytes and its `engine.patches` record.

    Refuses (PatchError) a vendored file whose sha256 is not `VENDORED_SHA256` and a result whose
    sha256 is not `PATCHED_SHA256` (the patch file changed without updating the constant and
    patches/README.md).
    """

    vendored_path = repo_root / VENDORED_RELATIVE
    patch_path = repo_root / PATCH_RELATIVE
    try:
        vendored = vendored_path.read_bytes()
        patch = patch_path.read_bytes()
    except OSError as exc:
        raise PatchError(f"cannot read the patch inputs: {exc}") from exc
    vendored_sha = _sha256_bytes(vendored)
    if vendored_sha != VENDORED_SHA256:
        raise PatchError(
            f"{VENDORED_RELATIVE}: sha256 {vendored_sha} is not the vendored v0.34.0 file "
            f"({VENDORED_SHA256}); refusing to apply the patch"
        )
    try:
        text = apply_unified_diff(vendored.decode("utf-8"), patch.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise PatchError(f"the patch inputs are not UTF-8: {exc}") from exc
    applied = text.encode("utf-8")
    applied_sha = _sha256_bytes(applied)
    if applied_sha != PATCHED_SHA256:
        raise PatchError(
            f"the patched file's sha256 {applied_sha} is not the recorded {PATCHED_SHA256}: "
            f"{PATCH_RELATIVE} changed; regenerate and record it (patches/README.md)"
        )
    record = {
        "path": PATCH_RELATIVE,
        "sha256": _sha256_bytes(patch),
        "applied_file_sha256": applied_sha,
    }
    return applied, record


def image_cpu_worker(environ: Mapping[str, str] | None = None) -> str:
    """The in-image path the patched file is mounted over (NOT VERIFIED, see `IMAGE_CPU_WORKER`).

    `BENCH_VLLM_IMAGE_CPU_WORKER` overrides the constant; it must be an absolute path without `..`
    that ends in `vllm/v1/worker/cpu_worker.py`.
    """

    env = os.environ if environ is None else environ
    value = env.get(IMAGE_CPU_WORKER_ENV)
    if value is None:
        return IMAGE_CPU_WORKER
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or not value.endswith(f"/{UPSTREAM_FILE}"):
        raise PatchError(
            f"{IMAGE_CPU_WORKER_ENV}={value!r} must be an absolute in-image path ending in "
            f"/{UPSTREAM_FILE}"
        )
    return value


def build_mount(config: EngineConfig, work_dir: Path) -> PatchMount:
    """Apply the patch, write the patched file under `work_dir` and return its read-only mount.

    `config` must be a patched `vllm` variant at `UPSTREAM_COMMIT` whose only patch is
    `PATCH_RELATIVE`. An existing file at the destination is accepted only when it holds the same
    bytes (never overwritten, brief §12 rule 6).
    """

    if config.family != "vllm" or not config.patched:
        raise PatchError(f"{config.key}: only a patched vllm variant gets the HBM patch")
    if tuple(config.patches) != (PATCH_RELATIVE,):
        raise PatchError(
            f"{config.key}: patches {list(config.patches)} are not [{PATCH_RELATIVE!r}], the only "
            "patch this module applies"
        )
    if config.pin.commit != UPSTREAM_COMMIT:
        raise PatchError(
            f"{config.key}: pin commit {config.pin.commit} is not {UPSTREAM_COMMIT}, the commit "
            "the vendored cpu_worker.py comes from"
        )
    target = image_cpu_worker()
    applied, record = patched_source()
    destination = Path(work_dir) / PATCH_WORK_SUBDIR / PATCHED_FILE_NAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != applied:
            raise PatchError(f"{destination} exists with other content; refusing to overwrite it")
    else:
        destination.write_bytes(applied)
    return PatchMount(
        binds=(Bind(destination, Path(target), True),),
        records=(record,),
    )


# --------------------------------------------------------------------------------------------------
# Which variant ran: the memory's signature


@dataclass(frozen=True, slots=True)
class VariantCheck:
    """The variant whose placement signature the measured memory shows.

    `variant` is `stock` (each rank's bytes on its cores' own nodes), `hbm-patched` (on the
    requested memory nodes) or `undetermined`; `reasons` say why; `ranks` hold the per-rank
    numbers the decision used.
    """

    variant: str
    reasons: tuple[str, ...]
    ranks: tuple[dict[str, Any], ...] = field(default=())
    min_share: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "reasons": list(self.reasons),
            "min_share": self.min_share,
            "ranks": [dict(rank) for rank in self.ranks],
        }


def _requested_ranks(
    requested: ResolvedPlacement | Sequence[RankPlacement | Mapping[str, Any]],
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """(cpu_nodes, mem_nodes) per rank from a ResolvedPlacement, RankPlacements or their dicts."""

    ranks = requested.ranks if isinstance(requested, ResolvedPlacement) else tuple(requested)
    out = []
    for rank in ranks:
        if isinstance(rank, RankPlacement):
            out.append((tuple(rank.cpu_nodes), tuple(rank.mem_nodes)))
        else:
            out.append(
                (tuple(int(n) for n in rank["cpu_nodes"]), tuple(int(n) for n in rank["mem_nodes"]))
            )
    if not out:
        raise ValueError("the requested placement has no rank")
    return out


def _bytes_by_node(process: Mapping[str, Any]) -> dict[int, int] | None:
    raw = process.get("bytes_by_node")
    if raw is None:
        return None
    return {int(node): int(size) for node, size in raw.items()}  # JSON keys are strings


def detect_variant(
    requested: ResolvedPlacement | Sequence[RankPlacement | Mapping[str, Any]],
    per_process: Sequence[Mapping[str, Any]],
    *,
    min_share: float,
) -> VariantCheck:
    """Name the variant whose signature the measured memory shows.

    - `requested`: the per-rank node sets (`cpu_nodes`, `mem_nodes`), e.g. `placement.json`
      `requested.ranks` or the `ResolvedPlacement`.
    - `per_process`: entries shaped like `placement.json` `measured.<moment>.per_process[]`
      (WP-4.3): `role`, `rank` (int or null), `bytes_by_node` (node -> bytes; string keys
      accepted). The `main` process (the driver, where vLLM's worker code does not run) is left
      out, and so is a process with `scored: false` (a helper: the monitor found the workers).
      A process with `rank: null` counts for the only rank of a one-rank placement and is
      left out (and named) otherwise.
    - `min_share`: the share of a rank's bytes that must lie on one signature's nodes, in
      (0.5, 1]. There is no default: no threshold has been calibrated (V-VLLM-9 measures the
      real shares). Above 0.5 the two signatures cannot both match, because the node sets are
      disjoint.

    Per rank: `hbm-patched` when the share on the rank's `mem_nodes` reaches `min_share`,
    `stock` when the share on its `cpu_nodes` does (stock binds to the node of the first core,
    one of them), else `undetermined`. When `mem_nodes` and `cpu_nodes` overlap (a `ddr`
    placement), the variants leave the same signature and the rank is `undetermined`. The result
    is the common variant of all ranks, else `undetermined`.
    """

    if isinstance(min_share, bool) or not isinstance(min_share, (int, float)):
        raise ValueError(f"min_share must be a number, got {min_share!r}")
    if not 0.5 < min_share <= 1:
        raise ValueError(f"min_share must be in (0.5, 1], got {min_share}")
    ranks = _requested_ranks(requested)
    per_rank: list[dict[int, int]] = [{} for _ in ranks]
    processes: list[list[int | None]] = [[] for _ in ranks]
    reasons: list[str] = []
    for process in per_process:
        pid = process.get("pid")
        if process.get("role") == "main":
            reasons.append(f"pid {pid}: the main (driver) process is not a worker; left out")
            continue
        if process.get("scored") is False:  # the monitor found the workers and this is not one
            reasons.append(f"pid {pid}: not a worker process (not scored by the monitor); left out")
            continue
        by_node = _bytes_by_node(process)
        if by_node is None:
            reasons.append(f"pid {pid}: no bytes by node; left out")
            continue
        rank = process.get("rank")
        if rank is None:
            if len(ranks) != 1:
                reasons.append(f"pid {pid}: not attributed to a rank of {len(ranks)}; left out")
                continue
            rank = 0
        if not isinstance(rank, int) or not 0 <= rank < len(ranks):
            reasons.append(f"pid {pid}: rank {rank!r} is not a requested rank; left out")
            continue
        for node, size in by_node.items():
            per_rank[rank][node] = per_rank[rank].get(node, 0) + size
        processes[rank].append(pid)

    verdicts: list[str] = []
    details: list[dict[str, Any]] = []
    for index, ((cpu_nodes, mem_nodes), by_node) in enumerate(zip(ranks, per_rank, strict=True)):
        total = sum(by_node.values())
        on_mem = sum(size for node, size in by_node.items() if node in mem_nodes)
        on_cpu = sum(size for node, size in by_node.items() if node in cpu_nodes)
        detail: dict[str, Any] = {
            "rank": index,
            "cpu_nodes": list(cpu_nodes),
            "mem_nodes": list(mem_nodes),
            "pids": processes[index],
            "bytes_total": total,
            "bytes_by_node": dict(sorted(by_node.items())),
            "share_on_mem_nodes": on_mem / total if total else None,
            "share_on_cpu_nodes": on_cpu / total if total else None,
        }
        overlap = sorted(set(cpu_nodes) & set(mem_nodes))
        if overlap:
            verdict = VARIANT_UNDETERMINED
            reasons.append(
                f"rank {index}: the requested memory nodes {list(mem_nodes)} include the cores' "
                f"nodes {overlap}; stock and hbm-patched leave the same signature"
            )
        elif not total:
            verdict = VARIANT_UNDETERMINED
            reasons.append(f"rank {index}: no measured bytes")
        elif on_mem / total >= min_share:
            verdict = VARIANT_HBM
            reasons.append(
                f"rank {index}: {on_mem / total:.4f} of {total} bytes on the requested nodes "
                f"{list(mem_nodes)} (>= {min_share})"
            )
        elif on_cpu / total >= min_share:
            verdict = VARIANT_STOCK
            reasons.append(
                f"rank {index}: {on_cpu / total:.4f} of {total} bytes on the cores' nodes "
                f"{list(cpu_nodes)} (>= {min_share})"
            )
        else:
            verdict = VARIANT_UNDETERMINED
            reasons.append(
                f"rank {index}: neither signature reaches {min_share} (requested nodes "
                f"{on_mem / total:.4f}, cores' nodes {on_cpu / total:.4f})"
            )
        detail["signature"] = verdict
        details.append(detail)
        verdicts.append(verdict)

    distinct = set(verdicts)
    if len(distinct) == 1:
        variant = verdicts[0]
    else:
        variant = VARIANT_UNDETERMINED
        reasons.append(f"the ranks disagree: {verdicts}")
    return VariantCheck(variant, tuple(reasons), tuple(details), float(min_share))
