"""Apptainer wrapping and the numactl prefix (what is kept of the old provider layer)."""

from __future__ import annotations

from pathlib import Path

import pytest

from bench import launch
from bench.launch import Bind, LaunchError, apptainer_command, check_image, numactl_prefix
from bench.placement import PlacementError
from bench.types import RankPlacement, ResolvedPlacement

DIGEST = "docker://ghcr.io/ggml-org/llama.cpp:server@sha256:" + "a" * 64


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launch.shutil, "which", lambda name: f"/usr/bin/{name}")


def _rank() -> RankPlacement:
    return RankPlacement(cpus=(0, 1, 2), cpu_nodes=(0,), mem_nodes=(2,), socket=0)


def test_numactl_prefix_binds_cpus_and_memory(tools: None) -> None:
    assert numactl_prefix(_rank()) == ["/usr/bin/numactl", "--physcpubind=0-2", "--membind=2"]
    placement = ResolvedPlacement(tier="hbm", sockets=1, ranks=(_rank(),), policy="membind")
    assert numactl_prefix(placement)[1:] == ["--physcpubind=0-2", "--membind=2"]


def test_numactl_prefix_interleaves_over_several_nodes(tools: None) -> None:
    rank = RankPlacement(cpus=(0, 1), cpu_nodes=(0,), mem_nodes=(2, 3), socket=0)
    assert numactl_prefix(rank)[2] == "--interleave=2,3"


def test_numactl_wraps_one_process_only(tools: None) -> None:
    two = ResolvedPlacement(
        tier="ddr",
        sockets=2,
        policy="interleave",
        ranks=(_rank(), RankPlacement(cpus=(8, 9), cpu_nodes=(1,), mem_nodes=(3,), socket=1)),
    )
    with pytest.raises(PlacementError):
        numactl_prefix(two)
    assert numactl_prefix(two.union())  # the single-process view works


def test_numactl_missing_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launch.shutil, "which", lambda name: None)
    with pytest.raises(LaunchError, match="numactl"):
        numactl_prefix(_rank())


def test_images_must_be_pinned_or_exist(tmp_path: Path) -> None:
    assert check_image(DIGEST) == DIGEST
    with pytest.raises(LaunchError, match="@sha256"):
        check_image("docker://ghcr.io/ggml-org/llama.cpp:server")
    with pytest.raises(LaunchError, match="not found"):
        check_image(str(tmp_path / "missing.sif"))
    image = tmp_path / "engine.sif"
    image.write_bytes(b"sif")
    assert check_image(str(image)) == str(image)


def test_apptainer_command_cleans_the_environment_and_binds_explicitly(
    tools: None, tmp_path: Path
) -> None:
    argv = apptainer_command(
        DIGEST,
        ["python3", "convert.py"],
        binds=[Bind(tmp_path, tmp_path, read_only=False), Bind(Path("/cache"), Path("/cache"))],
        env={"OMP_NUM_THREADS": "4"},
        prefix=["/usr/bin/numactl", "--membind=0"],
    )
    assert argv[:5] == [
        "/usr/bin/numactl",
        "--membind=0",
        "/usr/bin/apptainer",
        "exec",
        "--cleanenv",
    ]
    assert argv[argv.index("--env") + 1] == "OMP_NUM_THREADS=4"
    binds = [argv[i + 1] for i, a in enumerate(argv) if a == "--bind"]
    assert binds == [f"{tmp_path}:{tmp_path}:rw", "/cache:/cache:ro"]
    assert argv[-3:] == [DIGEST, "python3", "convert.py"]


def test_apptainer_command_passes_a_home_directory_only_when_asked(
    tools: None, tmp_path: Path
) -> None:
    default = apptainer_command(DIGEST, ["python3"])
    assert "--home" not in default
    argv = apptainer_command(DIGEST, ["python3"], home=tmp_path / "home")
    assert argv[argv.index("--home") + 1] == str(tmp_path / "home")
    assert argv.index("--home") < argv.index(DIGEST)  # an option of `apptainer exec`


def test_llamacpp_tools_live_in_app_with_their_library_path(tools: None) -> None:
    argv = apptainer_command(DIGEST, ["llama-quantize", "in", "out", "Q8_0"], llamacpp=True)
    assert "LD_LIBRARY_PATH=/app" in argv
    assert argv[-4:] == ["/app/llama-quantize", "in", "out", "Q8_0"]


def test_apptainer_missing_runtime_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launch.shutil, "which", lambda name: None)
    with pytest.raises(LaunchError, match="apptainer"):
        apptainer_command(DIGEST, ["x"])
