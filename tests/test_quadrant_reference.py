"""The command and environment of reference Quadrant cells stay byte-identical.

The cells below are TinyLlama.c cells of the `q8-threads` and `explore-q8` campaigns, the
reference the SNC4 cells are compared with. Each is prepared the way `bench campaign` prepares it
(`bench.campaign.prepare_cell`) on a full-size synthetic Flat/Quadrant node (2 x 56 cores) and
rendered as its resolved placement, wrapper, argv, environment and working directory, with a fixed
run id. The golden file `tests/fixtures/quadrant-reference/commands.txt` was rendered on develop
`89b291f`, before the SNC4 placements and the `tinyllama-snc4` engine keys existed (ADR-046), and
must not change with them. Regenerate only for an intended change of the Quadrant command, and
review the diff:

    BENCH_UPDATE_GOLDEN=1 .venv/bin/python -m pytest tests/test_quadrant_reference.py -q
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from bench import campaign
from bench.config import REPO_ROOT, expand_campaign, load_campaign
from bench.topology import discover

sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "topology"))
import make_fixtures  # noqa: E402

GOLDEN = Path(__file__).parent / "fixtures" / "quadrant-reference" / "commands.txt"
UPDATE = bool(os.environ.get("BENCH_UPDATE_GOLDEN"))
STARTED = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
#: (campaign key, cell id): one cell per reference protocol, tier, socket count and engine key.
REFERENCE = (
    ("q8-threads", "tinyllama_llama-3.1-8b_q8_hbm-1s_decode-128x512"),
    ("q8-threads", "tinyllama_llama-3.1-8b_q8_hbm-2s_decode-128x512"),
    ("q8-threads", "tinyllama_llama-3.1-8b_q8_ddr-1s_decode-128x512"),
    ("q8-threads", "tinyllama_llama-3.1-8b_q8_hbm-1s-c28_decode-128x512"),
    ("explore-q8", "tinyllama_llama-3.1-8b_q8_hbm-1s_depth-8192x128"),
    ("explore-q8", "tinyllama_llama-3.1-8b_q8_hbm-2s_shapes-8192x1024"),
    ("explore-q8", "tinyllama_llama-3.1-8b_q8_ddr-2s_depth-32768x128"),
    ("explore-q8", "tinyllama_llama-3.1-8b_q8_ddr-1s_prefill-sweep-512x1"),
    ("explore-q8", "tinyllama_llama-3.1-70b_q8_hybrid-1s_decode-128x128"),
    ("explore-q8", "tinyllama_llama-3.1-70b_q8_hybrid-2s_prefill-sweep-8192x1"),
    ("explore-q8", "tinyllama_llama-3.1-70b_q8_ddr-2s_depth-8192x128"),
    ("explore-q8", "tinyllama-rows_llama-3.1-70b_q8_hybrid-2s_decode-128x128"),
)


@pytest.fixture(autouse=True)
def empty_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Placeholders for the program and the model, whatever is built or prepared here."""
    monkeypatch.setenv("BENCH_BUILD_ROOT", str(tmp_path / "builds"))
    monkeypatch.setenv("BENCH_MODEL_ROOT", str(tmp_path / "models"))


def render(topology_root: Path) -> str:
    topology = discover(topology_root)
    lines = [
        "# reference Quadrant cells, full-size synthetic Flat/Quadrant node "
        "(tests/test_quadrant_reference.py)"
    ]
    cells: dict[str, dict] = {}
    for key, cell_id in REFERENCE:
        config = load_campaign(key)
        if key not in cells:
            cells[key] = {c.cell_id: c for c in expand_campaign(config)}
        prepared = campaign.prepare_cell(cells[key][cell_id], config.protocol, topology)
        plan = prepared.plan(prepared.cell.run_id(STARTED))
        command = prepared.engine.dry_run(plan, prepared.placement)
        notes = prepared.engine.placement_notes(prepared.placement)
        lines += [
            f"## {key} {cell_id}",
            f"placement: {json.dumps(prepared.placement.to_dict(), sort_keys=True)}",
            f"wrapper: {json.dumps(prepared.engine.placement_wrapper(plan, prepared.placement))}",
            f"notes: {json.dumps(notes)}",
            f"argv: {json.dumps(list(command.argv))}",
            f"env: {json.dumps(dict(sorted(command.env.items())))}",
            f"cwd: {command.cwd}",
            f"render: {command.render()}",
        ]
    return "\n".join(lines).replace(str(REPO_ROOT), "<repo>") + "\n"


def test_reference_quadrant_commands_are_unchanged(tmp_path: Path) -> None:
    root = tmp_path / "quadrant"
    make_fixtures.write(make_fixtures.full_size_quadrant(), root)
    actual = render(root)
    if UPDATE:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(actual, encoding="utf-8")
    assert GOLDEN.is_file(), f"{GOLDEN} missing: BENCH_UPDATE_GOLDEN=1 regenerates it"
    assert actual == GOLDEN.read_text(encoding="utf-8")
