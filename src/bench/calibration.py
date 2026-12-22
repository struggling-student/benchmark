"""Measured calibration factors of a CPU type (ADR-043).

`configs/calibration/<key>.yaml` holds the factors that cannot be read off the run itself:
`roofline_gbps` (the per-socket read ceiling of each memory tier) and `ref_ghz` (the
reference-cycle rate). `resolve` picks the file whose `match.cpu_model` is found in the topology's
CPU model and keeps a factor only when its `requires` conditions hold on this node. A factor that
does not apply, or a node with no file, stays `null` and the reason goes in a `calibration_missing`
warning (brief §12 rule 1: nothing is guessed). Nothing here is measured at run time.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from .config import REPO_ROOT
from .topology import Topology

log = logging.getLogger(__name__)

__all__ = ["CALIBRATED", "CalibrationError", "calibration_dir", "load_calibration", "resolve"]

#: The factors this module fills (the keys of `run.yaml` `calibration` that are not byte factors).
CALIBRATED = ("roofline_gbps", "ref_ghz")


class CalibrationError(ValueError):
    """A calibration file that cannot be read or is malformed."""


def calibration_dir(root: Path | None = None) -> Path:
    return (root or REPO_ROOT) / "configs" / "calibration"


def load_calibration(path: Path) -> dict[str, Any]:
    """Read and check one calibration file."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CalibrationError(f"{path}: cannot read: {exc.strerror or exc}") from exc
    except yaml.YAMLError as exc:
        raise CalibrationError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("kind") != "node-calibration":
        raise CalibrationError(f"{path}: not a calibration file (kind: node-calibration expected)")
    match = raw.get("match")
    if not isinstance(match, dict) or not isinstance(match.get("cpu_model"), str):
        raise CalibrationError(f"{path}: match.cpu_model must be a string")
    factors = raw.get("factors")
    if not isinstance(factors, dict):
        raise CalibrationError(f"{path}: factors must be a mapping")
    for name, entry in factors.items():
        if not isinstance(entry, dict) or "value" not in entry:
            raise CalibrationError(f"{path}: factor {name!r} needs a value")
        source = entry.get("source")
        if not isinstance(source, str) or not source.strip():
            raise CalibrationError(f"{path}: factor {name!r} has no source (a value needs one)")
        if not isinstance(entry.get("requires", {}), dict):
            raise CalibrationError(f"{path}: factor {name!r}: requires must be a mapping")
    return raw


def _unmet(requires: Mapping[str, Any], topology: Topology) -> str | None:
    """The first condition of `requires` that this node fails, as a sentence, or `None`.

    `snc_per_socket` (ADR-046) is the clustering: CPU nodes per socket (`Topology.snc_per_socket`),
    so a ceiling measured on Quadrant (one) never applies on an SNC4 node (four), or on a node
    whose clustering is unknown."""
    for name, wanted in requires.items():
        if name == "hbm_mode":
            if topology.hbm_mode != wanted:
                return f"needs hbm_mode {wanted!r}, this node is {topology.hbm_mode!r}"
        elif name == "snc_per_socket":
            if topology.snc_per_socket != wanted:
                return (
                    f"needs snc_per_socket {wanted!r} (clustering), this node has "
                    f"{topology.snc_per_socket!r}"
                )
        else:
            return f"unknown condition {name!r}"
    return None


def resolve(
    topology: Topology, root: Path | None = None
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """`({factor: {value, source}}, warnings)` for the factors of `CALIBRATED`. Every factor is
    present; one that cannot be applied has `value: None, source: None` and is named in one
    `calibration_missing` warning with the reason for each."""
    out: dict[str, dict[str, Any]] = {n: {"value": None, "source": None} for n in CALIBRATED}
    reasons: dict[str, str] = {}
    model = topology.cpu_model or ""
    chosen: dict[str, Any] | None = None
    directory = calibration_dir(root)
    for path in sorted(directory.glob("*.yaml")) if directory.is_dir() else []:
        try:
            candidate = load_calibration(path)
        except CalibrationError as exc:
            log.warning("%s", exc)
            reasons = {n: str(exc) for n in CALIBRATED}
            continue
        if candidate["match"]["cpu_model"] in model:
            chosen = candidate
            break
    if chosen is None:
        unknown = f"no calibration file for CPU model {model or 'unknown'!r}"
        why = reasons.get(CALIBRATED[0]) or unknown
        reasons = {n: why for n in CALIBRATED}
    else:
        for name in CALIBRATED:
            entry = chosen["factors"].get(name)
            if entry is None:
                reasons[name] = f"{chosen.get('key', 'calibration')} has no {name}"
                continue
            problem = _unmet(entry.get("requires", {}), topology)
            if problem is not None:
                reasons[name] = problem
                continue
            out[name] = {"value": entry["value"], "source": entry["source"].strip()}
    notes: list[dict[str, Any]] = []
    if reasons:
        fields = [f"calibration.{n}" for n in CALIBRATED if n in reasons]
        detail = "; ".join(f"{n}: {reasons[n]}" for n in CALIBRATED if n in reasons)
        notes.append(
            {
                "code": "calibration_missing",
                "message": f"no calibration applies ({detail})",
                "fields": fields,
            }
        )
    return out, notes
