"""Measured calibration of a CPU type (ADR-043): which factors apply on which node."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from bench import calibration as cal
from bench.topology import discover, virtual

FIXTURES = Path(__file__).parent / "fixtures" / "topology"


def _flat():
    return discover(FIXTURES / "quadrant-flat")


def test_the_shipped_file_is_valid_and_every_value_has_a_source() -> None:
    path = cal.calibration_dir() / "xeon-max-9480.yaml"
    raw = cal.load_calibration(path)
    for name in cal.CALIBRATED:
        assert raw["factors"][name]["source"].strip()
    assert raw["factors"]["ref_ghz"]["value"] == 1.9
    assert raw["factors"]["roofline_gbps"]["value"] == {"hbm": 552.99, "ddr": 261.38}


def test_a_flat_xeon_max_node_gets_both_factors_and_no_warning() -> None:
    topology = _flat()
    assert topology.cpu_model and "CPU Max 9480" in topology.cpu_model
    out, notes = cal.resolve(topology)
    assert out["roofline_gbps"]["value"] == {"hbm": 552.99, "ddr": 261.38}
    assert out["ref_ghz"]["value"] == 1.9
    assert "hw-bench" in out["roofline_gbps"]["source"]
    assert notes == []


def test_a_node_of_another_cpu_gets_nothing_and_a_reason() -> None:
    out, notes = cal.resolve(virtual(1, 4))
    assert out["roofline_gbps"] == {"value": None, "source": None}
    assert out["ref_ghz"] == {"value": None, "source": None}
    (note,) = notes
    assert note["code"] == "calibration_missing"
    assert note["fields"] == ["calibration.roofline_gbps", "calibration.ref_ghz"]
    assert "no calibration file" in note["message"]


def test_cache_mode_keeps_ref_ghz_but_not_the_roofline() -> None:
    topology = discover(FIXTURES / "cache")
    assert topology.hbm_mode == "cache"
    out, notes = cal.resolve(topology)
    assert out["ref_ghz"]["value"] == 1.9
    assert out["roofline_gbps"]["value"] is None
    (note,) = notes
    assert note["fields"] == ["calibration.roofline_gbps"]
    assert "hbm_mode" in note["message"] and "cache" in note["message"]


def test_an_snc4_node_keeps_ref_ghz_but_not_the_quadrant_roofline() -> None:
    """ADR-046: the ceilings were measured on Quadrant; no SNC4 ceiling exists yet."""
    topology = discover(FIXTURES / "snc4-flat")
    assert (topology.hbm_mode, topology.snc_per_socket) == ("flat", 4)
    out, notes = cal.resolve(topology)
    assert out["ref_ghz"]["value"] == 1.9
    assert out["roofline_gbps"] == {"value": None, "source": None}
    (note,) = notes
    assert note["code"] == "calibration_missing"
    assert note["fields"] == ["calibration.roofline_gbps"]
    assert "snc_per_socket 1" in note["message"] and "has 4" in note["message"]


def test_the_shipped_roofline_requires_quadrant() -> None:
    raw = cal.load_calibration(cal.calibration_dir() / "xeon-max-9480.yaml")
    assert raw["factors"]["roofline_gbps"]["requires"] == {"hbm_mode": "flat", "snc_per_socket": 1}
    assert raw["factors"]["ref_ghz"]["requires"] == {}


def test_a_factor_without_a_source_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "kind": "node-calibration",
                "match": {"cpu_model": "x"},
                "factors": {"ref_ghz": {"value": 1.9, "source": " "}},
            }
        )
    )
    with pytest.raises(cal.CalibrationError, match="no source"):
        cal.load_calibration(path)


def test_a_malformed_file_degrades_to_null_with_the_reason(tmp_path: Path) -> None:
    (tmp_path / "configs" / "calibration").mkdir(parents=True)
    (tmp_path / "configs" / "calibration" / "bad.yaml").write_text("kind: other\n")
    out, notes = cal.resolve(_flat(), root=tmp_path)
    assert out["roofline_gbps"]["value"] is None
    assert "not a calibration file" in notes[0]["message"]
