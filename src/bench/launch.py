"""Command wrappers for launching an engine: Apptainer (containers) and a `numactl` prefix.

What is kept from the old provider layer (Docker, native-binary resolution and every GPU option are
gone): the Apptainer argv (`--cleanenv`, explicit `--env`, `--bind` mounts, the llama.cpp
`LD_LIBRARY_PATH=/app` fix) and the `numactl` prefix. The memory and CPU binding itself comes from
`bench.placement`; nothing here chooses a node or a core.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .placement import numactl_args
from .types import RankPlacement, ResolvedPlacement

__all__ = [
    "Bind",
    "LaunchError",
    "apptainer_command",
    "check_image",
    "container_path",
    "host_env",
    "numactl_prefix",
    "thp_prefix",
]

logger = logging.getLogger(__name__)

_OCI_DIGEST = re.compile(r"@sha256:[0-9a-fA-F]{64}$")
# llama.cpp's OCI images keep their executables and shared libraries together in /app. Docker
# supplies the image environment; Apptainer `--cleanenv` can drop that search path.
_LLAMACPP_TOOLS = frozenset({"llama-bench", "llama-quantize", "llama-server"})


class LaunchError(RuntimeError):
    """A wrapper cannot be built: a missing tool, an unpinned or missing image."""


@dataclass(frozen=True, slots=True)
class Bind:
    """One bind mount of a container."""

    source: Path
    destination: Path
    read_only: bool = True

    def render(self) -> str:
        return f"{self.source}:{self.destination}:{'ro' if self.read_only else 'rw'}"


def numactl_prefix(placement: ResolvedPlacement | RankPlacement) -> list[str]:
    """`numactl --physcpubind=... --membind|--interleave=...` for one process.

    Raises `LaunchError` when `numactl` is not installed, and `PlacementError` for a multi-rank
    placement (use `ResolvedPlacement.union()` or one rank).
    """
    numactl = shutil.which("numactl")
    if numactl is None:
        raise LaunchError("a placement wrapper requires the numactl executable")
    prefix = [numactl, *numactl_args(placement)]
    logger.debug("NUMA wrapper: %s", prefix)
    return prefix


def thp_prefix(placement: ResolvedPlacement) -> list[str]:
    """The outermost wrapper of a placement with `thp: never` (ADR-048): `python -I nothp.py`, the
    same for every engine. Empty for every other placement."""
    if placement.thp is None:
        return []
    return [sys.executable, "-I", str(Path(__file__).with_name("nothp.py"))]


def check_image(image: str) -> str:
    """Validate a container image reference and return it.

    An OCI reference (`docker://...`) must pin an `@sha256` digest; anything else must be an
    existing image file (`.sif`).
    """
    if image.startswith("docker://"):
        if _OCI_DIGEST.search(image) is None:
            raise LaunchError(f"OCI image references must pin an @sha256 digest: {image}")
    elif not Path(image).expanduser().is_file():
        raise LaunchError(f"Apptainer image not found: {image}")
    return image


def container_path(command: Sequence[str]) -> list[str]:
    """Map a bare llama.cpp tool name to its location inside the image (`/app/<tool>`)."""
    mapped = list(command)
    if mapped and mapped[0] in _LLAMACPP_TOOLS:
        mapped[0] = f"/app/{mapped[0]}"
    return mapped


def apptainer_command(
    image: str,
    command: Sequence[str],
    *,
    binds: Iterable[Bind] = (),
    env: Mapping[str, str] | None = None,
    llamacpp: bool = False,
    prefix: Sequence[str] = (),
    home: Path | str | None = None,
) -> list[str]:
    """`[prefix] apptainer exec --cleanenv [--home DIR] [--env ...] [--bind ...] IMAGE COMMAND...`.

    `prefix` (a `numactl_prefix`) goes outside the container so the binding applies to the whole
    process tree. Only the variables in `env` reach the container (`--cleanenv`). `llamacpp` adds
    `LD_LIBRARY_PATH=/app` and maps the tool name to `/app/<tool>`. `home` is the container's home
    directory (a writable host path, mounted at the same path): without it the container uses the
    user's real home, which may be a network file system or hold dangling links.
    """
    runtime = shutil.which("apptainer") or shutil.which("singularity")
    if runtime is None:
        raise LaunchError("apptainer/singularity executable is unavailable")
    check_image(image)
    wrapped = [runtime, "exec", "--cleanenv"]
    if home is not None:
        wrapped.extend(("--home", str(home)))
    variables = dict(env or {})
    if llamacpp:
        variables.setdefault("LD_LIBRARY_PATH", "/app")
    for name, value in sorted(variables.items()):
        wrapped.extend(("--env", f"{name}={value}"))
    for bind in binds:
        wrapped.extend(("--bind", bind.render()))
    inner = container_path(command) if llamacpp else list(command)
    return [*prefix, *wrapped, image, *inner]


def host_env(names: Iterable[str]) -> dict[str, str]:
    """The named variables that are set in this process (an explicit allow-list for `env=`)."""
    return {name: os.environ[name] for name in names if name in os.environ}
