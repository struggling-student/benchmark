"""bench.sitepaths: site roots written as `${NAME}` in harness records (STATUS follow-up (a))."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from bench.sitepaths import collect_roots, expand, redact


def roots(*pairs: tuple[str, str], environ: dict[str, str] | None = None, names=()) -> list:
    return collect_roots(list(pairs), environ=environ or {}, env_names=names)


def test_a_root_is_replaced_only_at_a_component_boundary() -> None:
    r = roots(("HOME", "/home/u"))
    assert redact("/home/u", r) == "${HOME}"
    assert redact("/home/u/x/y", r) == "${HOME}/x/y"
    assert redact("/home/user/x", r) == "/home/user/x"  # another directory
    assert redact("/srv/home/u/x", r) == "/srv/home/u/x"  # not at the start of a path


def test_a_root_inside_a_larger_string() -> None:
    r = roots(("REPO", "/w/bench"))
    assert redact("/w/bench/src:/w/bench/drivers", r) == "${REPO}/src:${REPO}/drivers"
    assert redact("--model=/w/bench/m.gguf", r) == "--model=${REPO}/m.gguf"
    assert redact("['/w/bench/a', '/w/bench']", r) == "['${REPO}/a', '${REPO}']"


def test_the_longest_root_wins() -> None:
    r = roots(
        ("HOME", "/home/u"), ("RUN_DIR", "/home/u/results/pilot/run-1"), ("REPO", "/home/u/b")
    )
    assert redact("/home/u/results/pilot/run-1/engine/x", r) == "${RUN_DIR}/engine/x"
    assert redact("/home/u/b/.venv/bin/python", r) == "${REPO}/.venv/bin/python"
    assert redact("/home/u/other", r) == "${HOME}/other"


def test_environment_roots_take_the_variable_name_and_skip_non_paths() -> None:
    environ = {"BENCH_CACHE": "/scratch/c", "BENCH_SLURM_PARTITION": "hbm", "HF_HOME": "rel/x"}
    r = roots(environ=environ, names=["BENCH_CACHE", "BENCH_SLURM_PARTITION", "HF_HOME", "UNSET"])
    assert [(x.name, x.path) for x in r] == [("BENCH_CACHE", "/scratch/c")]
    assert redact("/scratch/c/models/m", r) == "${BENCH_CACHE}/models/m"
    assert redact("hbm", r) == "hbm"


def test_the_root_directory_is_never_a_root() -> None:
    assert roots(("HOME", "/"), ("X", "")) == []


def test_a_root_also_matches_its_resolved_form(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    r = roots(("CACHE", str(link)))
    assert redact(f"{link}/a", r) == "${CACHE}/a"
    assert redact(f"{os.path.realpath(real)}/a", r) == "${CACHE}/a"


def test_structures_are_copied_and_only_strings_change() -> None:
    r = roots(("HOME", "/home/u"))
    record = {"a": ["/home/u/x", 3, True, None], "/home/u": {"k": "/home/u"}}
    used: set[str] = set()
    out = redact(record, r, used)
    assert out == {"a": ["${HOME}/x", 3, True, None], "/home/u": {"k": "${HOME}"}}  # keys kept
    assert record["a"][0] == "/home/u/x" and used == {"HOME"}


def test_expand_is_the_inverse_and_keeps_unknown_tokens() -> None:
    r = roots(("HOME", "/home/u"), ("RUN_DIR", "/home/u/r/1"))
    text = "--out /home/u/r/1/engine --cache /home/u/.cache ${OTHER}"
    redacted = redact(text, r)
    assert redacted == "--out ${RUN_DIR}/engine --cache ${HOME}/.cache ${OTHER}"
    assert expand(redacted, {"HOME": "/home/u", "RUN_DIR": "/home/u/r/1"}) == text
    assert expand(redacted, {}) == redacted  # unknown tokens are kept


@pytest.mark.parametrize("value", ["", "plain", "/home/uu", "x/home/u"])
def test_strings_without_a_root_are_unchanged(value: str) -> None:
    assert redact(value, roots(("HOME", "/home/u"))) == value
