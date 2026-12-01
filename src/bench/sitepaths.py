"""Site paths in the harness's own records (STATUS follow-up (a), review F4).

`run.yaml` describes the launched command, the environment, the manifest and the engine with
absolute paths: the checkout, the cache with models and builds, the results root, the temporary
control-pipe directory, the home directory. Committed campaigns (brief §7, ADR-019) must not carry
those site values (CLAUDE.md rule 5), but the record must stay exact. So every occurrence of a
known root is written as a `${NAME}` token, and the record lists which tokens it uses
(`environment.path_tokens`); a reader with the same roots expands them back (`expand`).

Rules:

- A root replaces a path only at a component boundary: `/home/u` matches `/home/u` and
  `/home/u/x`, never `/home/user`; it may sit inside a larger string (`PYTHONPATH=/a:/b`,
  `--model=/x`).
- The longest root wins, so `${RUN_DIR}` is used inside the results root and `${BENCH_CACHE}`
  inside the home directory.
- Each root is also matched by its resolved form (macOS `/tmp` is `/private/tmp`).
- `/` and relative roots are ignored: they would match everything or nothing.
- Only strings are changed; keys, numbers and booleans are kept.

Driver-written files (`engine/driver.json`, `requests.jsonl`, ...) and raw kernel evidence
(`placement/numa_maps-*`) are kept byte-exact and are not covered here (`docs/results-format.md`
§7.1 says where site paths can still appear).
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

__all__ = ["Root", "collect_roots", "expand", "redact"]

#: Characters that may precede a path inside a larger string.
_BEFORE = r"(?<![^\s:=,;'\"(\[])"
#: What may follow the root: the end, a path separator, or a separator of a larger string.
_AFTER = r"(?=$|/|[\s:,;'\")\]])"


class Root:
    """One absolute directory written as `${name}`."""

    __slots__ = ("name", "path", "pattern")

    def __init__(self, name: str, path: str, regex: str | None = None) -> None:
        self.name = name
        self.path = path
        self.pattern = re.compile(_BEFORE + (regex or re.escape(path)) + _AFTER)

    @classmethod
    def matching(cls, name: str, regex: str) -> Root:
        """A root given by a pattern instead of a path, for directories whose exact name is not
        known afterwards (the control-pipe directory `.../bench-control-XXXX` of a past run)."""
        return cls(name, regex, regex)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Root({self.name!r}, {self.path!r})"


def collect_roots(
    named: Iterable[tuple[str, str | os.PathLike[str] | None]],
    environ: Mapping[str, str] | None = None,
    env_names: Iterable[str] = (),
) -> list[Root]:
    """Roots from `(name, path)` pairs plus every variable of `environ` named in `env_names` whose
    value is an absolute path (the variable's own name becomes the token). Longest path first;
    each root also under its resolved form."""
    pairs: list[tuple[str, str]] = []
    for name, path in named:
        if path:
            pairs.append((name, str(path)))
    environ = os.environ if environ is None else environ
    for name in env_names:
        value = environ.get(name)
        if value:
            pairs.append((name, value))
    roots: dict[str, Root] = {}
    for name, path in pairs:
        given = _clean(path)
        if given is None:  # checked before realpath, which would anchor a relative value at the cwd
            continue
        for form in {given, _clean(os.path.realpath(given))}:
            if form and form not in roots:
                roots[form] = Root(name, form)
    return sorted(roots.values(), key=lambda root: len(root.path), reverse=True)


def _clean(path: str) -> str | None:
    text = os.path.normpath(os.path.expanduser(path))
    if not os.path.isabs(text) or text == os.sep:
        return None
    return text


def redact(value: Any, roots: list[Root], used: set[str] | None = None) -> Any:
    """`value` with every root in every string written as `${NAME}`; the names used are added to
    `used`. Mappings and lists are copied, never changed in place."""
    if isinstance(value, str):
        for root in roots:
            value, count = root.pattern.subn(lambda _m, n=root.name: "${" + n + "}", value)
            if count and used is not None:
                used.add(root.name)
        return value
    if isinstance(value, Mapping):
        return {key: redact(item, roots, used) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item, roots, used) for item in value]
    return value


def expand(value: str, roots: Mapping[str, str | Path]) -> str:
    """The inverse for a reader: `${NAME}` → `roots[NAME]`. Unknown tokens are kept."""
    return re.sub(
        r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}",
        lambda m: str(roots[m.group(1)]) if m.group(1) in roots else m.group(0),
        value,
    )
