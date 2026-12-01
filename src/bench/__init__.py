"""Three-engine CPU inference benchmark: llama.cpp, vLLM CPU and TinyLlama.c."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("bench")
except PackageNotFoundError:  # pragma: no cover - useful when imported from a checkout
    __version__ = "0+unknown"

__all__ = ["__version__"]
