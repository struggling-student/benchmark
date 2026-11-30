"""Long-prompt (RULER single-needle NIAH) token-ID manifests (WP-2.3, ADR-015, ADR-023, ADR-025).

Run from the repository root:  PYTHONPATH=src:tools python -m long_prompt build|verify|check-ruler
"""

from .build import (
    LongPromptError,
    assemble_prompt,
    build_manifest,
    build_stream,
    check_ruler_files,
    verify_long_manifest,
    verify_long_stream,
)

__all__ = [
    "LongPromptError",
    "assemble_prompt",
    "build_manifest",
    "build_stream",
    "check_ruler_files",
    "verify_long_manifest",
    "verify_long_stream",
]
