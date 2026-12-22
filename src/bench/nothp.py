"""Run a command with transparent huge pages disabled for it and all its descendants (ADR-048).

    python nothp.py COMMAND [ARGUMENT...]

`prctl(PR_SET_THP_DISABLE, 1)` sets a flag of the calling process that fork(2) children inherit and
execve(2) preserves (prctl(2)), so it reaches the engine through `numactl` and through Apptainer.
With the flag set the kernel backs anonymous memory with base pages whatever
`/sys/kernel/mm/transparent_hugepage/enabled` and `madvise(MADV_HUGEPAGE)` say. It needs no
privilege. `/proc/<pid>/status` shows it as `THP_enabled: 0`, and `AnonHugePages` in
`/proc/<pid>/smaps_rollup` shows the effect; the process monitor records both.

The file is run by path and uses only the standard library. The flag is read back before the
command starts: when it cannot be set (not Linux, a refusing kernel) nothing runs (exit 125).
"""

from __future__ import annotations

import ctypes
import os
import sys

PR_SET_THP_DISABLE = 41
PR_GET_THP_DISABLE = 42


def disable() -> str | None:
    """Set the flag; the reason when it could not be set."""
    if not sys.platform.startswith("linux"):
        return f"no prctl(PR_SET_THP_DISABLE) on {sys.platform}"
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    arguments = [ctypes.c_ulong(value) for value in (1, 0, 0, 0)]
    if prctl(PR_SET_THP_DISABLE, *arguments) != 0:
        return f"prctl(PR_SET_THP_DISABLE): {os.strerror(ctypes.get_errno())}"
    if prctl(PR_GET_THP_DISABLE, *[ctypes.c_ulong(0)] * 4) != 1:
        return "prctl(PR_GET_THP_DISABLE) does not read back 1"
    return None


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: nothp.py COMMAND [ARGUMENT...]", file=sys.stderr)
        return 125
    problem = disable()
    if problem is not None:
        print(f"nothp: {problem}; not running {argv[0]}", file=sys.stderr)
        return 125
    try:
        os.execvp(argv[0], argv)
    except OSError as exc:
        print(f"nothp: cannot run {argv[0]}: {exc}", file=sys.stderr)
        return 127


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
