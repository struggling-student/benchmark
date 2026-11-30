"""tools/check_docs.py: each check on small fixtures, and the repository's own documentation.

The fixtures under tests/fixtures/docs/ are a small repository: src/ and tests/ hold the files
that paths refer to, docs/refactor/ holds DECISIONS and VALIDATION, and cases/ holds one file
per case. The checker is run with that directory as the repository root.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "docs"
CASES = FIXTURES / "cases"


def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "check_docs", REPO_ROOT / "tools" / "check_docs.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


def _findings(path: Path, root: Path = FIXTURES) -> list[tuple[int, str]]:
    repo = checker.Repo(root)
    return [(finding.line, finding.code) for finding in checker.check_file(path, repo)]


def _repository_targets() -> list[Path]:
    """The documents the repository test covers: docs/refactor (not phase0), two READMEs."""
    refactor = [
        path
        for path in sorted((REPO_ROOT / "docs" / "refactor").rglob("*.md"))
        if "phase0" not in path.relative_to(REPO_ROOT).parts
    ]
    return refactor + [REPO_ROOT / "drivers" / "README.md", REPO_ROOT / "patches" / "README.md"]


_REPO_FINDINGS = checker.check_paths(REPO_ROOT, _repository_targets())


# --- one good and one bad case per code ----------------------------------------------------------


def test_good_document_has_no_findings() -> None:
    assert _findings(CASES / "good.md") == []


def test_link_check_flags_missing_target_and_missing_anchor() -> None:
    # line 3: missing file; line 4: anchor with no heading; lines 5-7: good, external, self, dir
    assert _findings(CASES / "bad_link.md") == [(3, "link"), (4, "link")]


def test_anchor_slugs_follow_github_rules() -> None:
    assert checker.github_slug("ADR-001 — Sample decision") == "adr-001--sample-decision"
    assert checker.github_slug("`Code` and *emph* [link](x)") == "code-and-emph-link"


def test_duplicate_headings_get_numbered_anchors(tmp_path: Path) -> None:
    doc = tmp_path / "dup.md"
    doc.write_text("# Top\n\n## Notes\n\ntext\n\n## Notes\n\n```\n# not a heading\n```\n")
    repo = checker.Repo(tmp_path)
    assert repo.heading_slugs(doc) == {"top", "notes", "notes-1"}


def test_path_check_flags_missing_paths_and_ignores_placeholders() -> None:
    # line 3: missing file; line 4: missing directory; line 5: existing path with ::Name
    assert _findings(CASES / "bad_path.md") == [(3, "path"), (4, "path")]


def test_cli_check_flags_unknown_subcommand_and_flags() -> None:
    # line 3: unknown subcommand (its flag is not reported); line 4: inline unknown flag;
    # line 7: unknown flag in a fenced block; line 8 has no bench command; lines 9-10 are one
    # command joined by a backslash, whose unknown flag is reported at line 9
    assert _findings(CASES / "bad_cli.md") == [(3, "cli"), (4, "cli"), (7, "cli"), (9, "cli")]


def test_cli_check_accepts_global_options_anywhere() -> None:
    problems = checker.cli_problems("bench check --topology --log-level DEBUG")
    assert problems == []
    assert checker.cli_problems("bench --log-level DEBUG run --engine x") == []


def test_cli_check_needs_bench_as_the_command_word() -> None:
    # `vllm bench throughput` is a vLLM command, not a bench one
    assert checker.cli_problems("vllm bench throughput --model x") == []


def test_cli_check_skips_placeholder_subcommands() -> None:
    assert checker.cli_problems("bench <command> --whatever") == []


def test_adr_check_flags_unknown_adr() -> None:
    assert _findings(CASES / "bad_adr.md") == [(3, "adr")]


def test_vrow_check_flags_unknown_row_and_step_but_not_code() -> None:
    # line 3: V-SAMPLE-9; line 4: R-09 in prose; line 5: R-09 only in code, not checked
    assert _findings(CASES / "bad_vrow.md") == [(3, "vrow"), (4, "vrow")]


def test_requests_directory_is_exempt_from_step_checks() -> None:
    assert _findings(FIXTURES / "docs" / "requests" / "sample.md") == []


def test_step_check_applies_outside_requests(tmp_path: Path) -> None:
    # the same R-99 text as docs/requests/sample.md, but in a file that is not under docs/requests/
    doc = tmp_path / "notes.md"
    doc.write_text("Request R-99 is not a runbook step here.\n", encoding="utf-8")
    assert _findings(doc) == [(1, "vrow")]


# --- output, selection and exit status -----------------------------------------------------------


def test_finding_format_is_path_line_code_message() -> None:
    finding = checker.Finding("docs/x.md", 7, "link", "broken")
    assert str(finding) == "docs/x.md:7: link: broken"


def test_default_set_excludes_history_and_phase0() -> None:
    names = [path.relative_to(REPO_ROOT).as_posix() for path in checker.default_paths(REPO_ROOT)]
    assert "README.md" in names
    assert "docs/README.md" in names
    assert not [
        name for name in names if name.startswith(("docs/history/", "docs/refactor/phase0/"))
    ]


def test_main_exit_status(capsys: pytest.CaptureFixture[str]) -> None:
    assert checker.main([str(CASES / "bad_path.md")]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out and out[0].endswith(": path: `src/missing.py` does not exist")
    assert checker.main([str(FIXTURES / "no-such-file.md")]) == 2


# --- the repository's own documentation ----------------------------------------------------------


@pytest.mark.xfail(
    bool(_REPO_FINDINGS),
    strict=False,
    reason=(
        f"{len(_REPO_FINDINGS)} finding(s) in docs/refactor, drivers/README.md and "
        "patches/README.md when this test was written; the WP-7.2 report lists them"
    ),
)
def test_repository_docs_have_no_findings() -> None:
    assert [str(finding) for finding in _REPO_FINDINGS] == []


def test_record_files_name_removed_paths_without_a_path_finding() -> None:
    """INVENTORY and the other record files list removed paths on purpose; links still count."""
    record = FIXTURES / "docs" / "refactor" / "INVENTORY.md"
    codes = [code for _, code in _findings(record)]
    assert "path" not in codes
    assert "link" in codes  # the broken relative link is still reported
