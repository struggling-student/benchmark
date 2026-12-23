"""Validity checks and cross-engine agreement (brief §4.6, docs/results-format.md §9 and §6.2).

Everything here is a pure function over the files of a run directory (and a few numbers the caller
already computed): no result is written by `evaluate_run`, no result is ever deleted. The store
gathers the inputs, calls `evaluate_run`, and writes `checks`, `status`, `reasons` and `warnings`
into `summary.json` and the `status`/`reasons` columns of `index.csv` (`index_status`).

Rules followed throughout (brief §12 rule 1):

- A check that cannot be decided is `skipped` and always adds a Warning that names the reason. It
  never passes silently and never crashes on a missing file.
- A `fail` makes the run `invalid` with a Reason `{"check", "message"}`; `warn` adds a Warning only.
- No threshold is invented. `placement_match` needs `placement_threshold` (None = skipped with the
  warning `placement_threshold_unset`; the measured share is still reported as `value`).
"""

from __future__ import annotations

import contextlib
import csv
import fcntl
import io
import logging
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

import yaml

from bench.engines.vllm_patch import VARIANT_UNDETERMINED, detect_variant
from bench.topology import format_cpulist
from bench.trace import Problem, read_json, read_jsonl, validate_trace

logger = logging.getLogger(__name__)

__all__ = [
    "AGREEMENT_COLUMNS",
    "AGREEMENT_FILE",
    "CHECK_NAMES",
    "SIZE_BUDGET_BYTES",
    "AgreementReport",
    "CheckResult",
    "ChecksError",
    "cv_flag",
    "campaign_lock",
    "evaluate_run",
    "first_divergence",
    "index_status",
    "write_agreement",
]

SCHEMA_VERSION = "1.0"
SIZE_BUDGET_BYTES = 20 * 1024 * 1024  # ADR-019, brief §7
AGREEMENT_FILE = "agreement.csv"
AGREEMENT_COLUMNS = (
    "schema_version",
    "model",
    "checkpoint",
    "suite",
    "shape_id",
    "run_id_a",
    "run_id_b",
    "engine_a",
    "engine_b",
    "compared_tokens",
    "first_divergence",
    "status",
)

# results-format.md §9, in that order.
CHECK_NAMES = (
    "driver_exit",
    "trace_valid",
    "output_length",
    "merged_stream_items",
    "prompt_length",
    "manifest_hash",
    "request_count",
    "prewarm",
    "placement_match",
    "thread_count",
    "amx_prefill",
    "amx_unexpected",
    "amx_build",
    "no_multiplexing",
    "prefix_cache_off",
    "cv",
    "size_budget",
)

PASS, FAIL, WARN, SKIPPED = "pass", "fail", "warn", "skipped"

RUN_FILE = "run.yaml"
REQUESTS_FILE = "requests.jsonl"
MARKERS_FILE = "markers.jsonl"
CLOCK_FILE = "clock.json"
SUMMARY_FILE = "summary.json"
PLACEMENT_FILE = "placement.json"
DRIVER_FILE = "engine/driver.json"
#: TinyLlama.c's own report (schema 2): its `ranks` records are read for a placement that names its
#: rank unit (ADR-046), never otherwise.
ENGINE_REPORT_FILE = "engine/placement_report.json"
CV_METRICS = ("ttft_s", "decode_tps")
AMX_PHASES = ("prefill", "decode")


#: The least share of the engine's bytes that each tier must hold on an interleaved `hybrid`
#: placement (ADR-050).
MIN_INTERLEAVED_TIER_SHARE = 0.10


class ChecksError(RuntimeError):
    """A misuse or a file that must not be touched (e.g. an `agreement.csv` with another header)."""


# --------------------------------------------------------------------------------------------------
# Result objects
# --------------------------------------------------------------------------------------------------


def _warning(code: str, message: str, fields: Sequence[str] = ()) -> dict[str, Any]:
    return {"code": code, "message": message, "fields": list(fields)}


def _check(result: str, detail: str | None = None, value: Any = None) -> dict[str, Any]:
    return {"result": result, "detail": detail, "value": value}


@dataclass(slots=True)
class CheckResult:
    """The outcome of `evaluate_run`.

    `checks` is the `checks` object of `summary.json` (every name of `CHECK_NAMES`); `status` is
    `valid` or `invalid`; `reasons` are the Reasons of the failed checks; `warnings` are the
    Warnings of skipped and `warn` checks plus the ones found on the way (results-format §4.1).
    `variant_detected` is the vLLM variant the memory shows (`stock`, `hbm-patched`,
    `undetermined`), `None` when it was not decided; `variant_check` is its detail. `threads` is
    the thread facts of a TinyLlama.c run (`_thread_facts`).
    """

    checks: dict[str, dict[str, Any]]
    status: str
    reasons: list[dict[str, str]]
    warnings: list[dict[str, Any]]
    variant_detected: str | None = None
    variant_check: dict[str, Any] | None = None
    #: The `threads` object of `summary.json` (`None` for engines other than TinyLlama.c).
    threads: dict[str, Any] | None = None

    @property
    def valid(self) -> bool:
        return self.status == "valid"

    def to_summary_fields(self) -> dict[str, Any]:
        """The `summary.json` fields this module decides (warnings are to be appended to the run's
        own)."""
        return {
            "status": self.status,
            "reasons": [dict(r) for r in self.reasons],
            "checks": {name: dict(check) for name, check in self.checks.items()},
        }


def index_status(result: CheckResult) -> tuple[str, str | None]:
    """`(status, reasons)` for the `index.csv` columns of the same names: `valid` or `invalid`, and
    the `;`-separated names of the failed checks (`None` when valid; the writer prints empty)."""
    names: list[str] = []
    for reason in result.reasons:
        if reason["check"] not in names:
            names.append(reason["check"])
    return result.status, (";".join(names) or None)


def cv_flag(result: CheckResult) -> bool | None:
    """The `cv_flag` column of `index.csv`: `True` when a CV is above the threshold, `None` when the
    `cv` check was skipped."""
    check = result.checks.get("cv")
    if check is None or check["result"] == SKIPPED:
        return None
    return check["result"] == WARN


# --------------------------------------------------------------------------------------------------
# Reading the run directory
# --------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class _Inputs:
    """What could be read of a run directory; a missing or broken file is a `None` and a note."""

    run: dict[str, Any] | None = None
    requests: list[Any] | None = None
    markers: list[Any] | None = None
    clock: Any = None
    placement: dict[str, Any] | None = None
    driver: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    errors: dict[str, str] = field(default_factory=dict)


def _read(inputs: _Inputs, name: str, load: Any) -> Any:
    try:
        return load()
    except FileNotFoundError:
        inputs.errors[name] = f"{name} does not exist"
    except (OSError, ValueError, yaml.YAMLError) as exc:  # json.JSONDecodeError is a ValueError
        inputs.errors[name] = f"{name} is unreadable: {exc}"
    return None


def _mapping(inputs: _Inputs, name: str, value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        inputs.errors[name] = f"{name} is not an object"
        return None
    return value


def _load(run_dir: Path) -> _Inputs:
    inputs = _Inputs()

    def yaml_file(path: Path) -> Any:
        with open(path, encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    inputs.run = _mapping(
        inputs, RUN_FILE, _read(inputs, RUN_FILE, lambda: yaml_file(run_dir / RUN_FILE))
    )
    inputs.requests = _read(inputs, REQUESTS_FILE, lambda: read_jsonl(run_dir / REQUESTS_FILE))
    inputs.markers = _read(inputs, MARKERS_FILE, lambda: read_jsonl(run_dir / MARKERS_FILE))
    inputs.clock = _read(inputs, CLOCK_FILE, lambda: read_json(run_dir / CLOCK_FILE))
    inputs.placement = _mapping(
        inputs,
        PLACEMENT_FILE,
        _read(inputs, PLACEMENT_FILE, lambda: read_json(run_dir / PLACEMENT_FILE)),
    )
    inputs.driver = _mapping(
        inputs, DRIVER_FILE, _read(inputs, DRIVER_FILE, lambda: read_json(run_dir / DRIVER_FILE))
    )
    inputs.summary = _mapping(
        inputs, SUMMARY_FILE, _read(inputs, SUMMARY_FILE, lambda: read_json(run_dir / SUMMARY_FILE))
    )
    return inputs


def _get(mapping: Any, *path: str) -> Any:
    """`mapping[a][b]...`, `None` as soon as a step is missing or not a mapping."""
    for key in path:
        if not isinstance(mapping, Mapping):
            return None
        mapping = mapping.get(key)
    return mapping


def _directory_size(directory: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(directory):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# --------------------------------------------------------------------------------------------------
# Individual checks. Each returns the check dict and appends Warnings to `warnings`.
# --------------------------------------------------------------------------------------------------


class _Ctx:
    """Shared state of one evaluation."""

    def __init__(self, run_dir: Path, inputs: _Inputs) -> None:
        self.run_dir = run_dir
        self.inputs = inputs
        self.warnings: list[dict[str, Any]] = []

    def skip(self, name: str, code: str, message: str) -> dict[str, Any]:
        """A skipped check always carries a warning that names why (results-format §9)."""
        self.warnings.append(_warning(code, f"{name}: {message}", [f"checks.{name}"]))
        return _check(SKIPPED, message)

    @property
    def run(self) -> dict[str, Any]:
        return self.inputs.run or {}

    def cell(self, key: str) -> Any:
        return _get(self.run, "cell", key)

    def need_run(self, name: str, *keys: str) -> str | None:
        """A message when `run.yaml` is missing or lacks one of `keys` (dotted), else None."""
        if self.inputs.run is None:
            return self.inputs.errors.get(RUN_FILE, "run.yaml is unavailable")
        for key in keys:
            if _get(self.run, *key.split(".")) is None:
                return f"run.yaml has no {key}"
        return None

    def requests(self) -> list[dict[str, Any]]:
        return [r for r in (self.inputs.requests or []) if isinstance(r, dict)]


def _check_driver_exit(ctx: _Ctx, exit_code: int | None, signal_name: str | None) -> dict[str, Any]:
    if signal_name is not None:
        return _check(FAIL, f"the driver was killed by {signal_name}", signal_name)
    if exit_code is None:
        return _check(FAIL, "the driver did not run or its exit status is unknown")
    if exit_code != 0:
        return _check(
            FAIL, f"the driver exited with code {exit_code} (drivers/README.md §5)", exit_code
        )
    return _check(PASS, value=0)


def _check_trace_valid(ctx: _Ctx) -> tuple[dict[str, Any], list[Problem]]:
    inputs = ctx.inputs
    missing = [
        name
        for name, value in (
            (REQUESTS_FILE, inputs.requests),
            (MARKERS_FILE, inputs.markers),
            (CLOCK_FILE, inputs.clock),
            (RUN_FILE, inputs.run),
        )
        if value is None
    ]
    if missing:
        detail = "; ".join(inputs.errors.get(name, f"{name} is unavailable") for name in missing)
        # No trace or no resolved configuration is no evidence: invalid, not skipped.
        return _check(FAIL, detail, missing), []
    problems = validate_trace(
        inputs.requests or [],
        inputs.markers or [],
        inputs.clock,
        warmup_requests=_get(ctx.run, "protocol", "warmup_requests"),
        measured_requests=_get(ctx.run, "protocol", "measured_requests"),
        run_id=ctx.run.get("run_id"),
        manifest_sha256=_get(ctx.run, "workload", "manifest", "prompt_sha256"),
    )
    if problems:
        return _check(
            FAIL, "; ".join(str(p) for p in problems), [p.code for p in problems]
        ), problems
    return _check(PASS), problems


def _per_request(
    ctx: _Ctx, name: str, *needs: str, predicate: Any, describe: str
) -> dict[str, Any]:
    """Shared body of the per-request checks: `predicate(request)` is True for a bad request."""
    if ctx.inputs.requests is None:
        return ctx.skip(name, "trace_unavailable", ctx.inputs.errors.get(REQUESTS_FILE, "no trace"))
    why = ctx.need_run(name, *needs)
    if why is not None:
        return ctx.skip(name, "run_yaml_unavailable", why)
    requests = ctx.requests()
    bad = [r.get("request_index") for r in requests if predicate(r)]
    malformed = len(ctx.inputs.requests) - len(requests)
    if bad or malformed:
        parts = []
        if bad:
            parts.append(f"{describe} in request(s) {bad}")
        if malformed:
            parts.append(f"{malformed} line(s) of requests.jsonl are not objects")
        return _check(FAIL, "; ".join(parts), bad)
    return _check(PASS, value=len(requests))


def _check_output_length(ctx: _Ctx) -> dict[str, Any]:
    expected = ctx.cell("output_tokens")

    def bad(request: dict[str, Any]) -> bool:
        ids = request.get("token_ids")
        return not isinstance(ids, list) or len(ids) != expected

    return _per_request(
        ctx,
        "output_length",
        "cell.output_tokens",
        predicate=bad,
        describe=f"len(token_ids) != output_tokens ({expected})",
    )


def _check_merged_stream_items(ctx: _Ctx) -> dict[str, Any]:
    def bad(request: dict[str, Any]) -> bool:
        stamps, ids = request.get("t_token_ns"), request.get("token_ids")
        return not isinstance(stamps, list) or not isinstance(ids, list) or len(stamps) < len(ids)

    return _per_request(
        ctx, "merged_stream_items", predicate=bad, describe="fewer stamps than tokens (ADR-004)"
    )


def _check_prompt_length(ctx: _Ctx) -> dict[str, Any]:
    expected = ctx.cell("input_tokens")
    return _per_request(
        ctx,
        "prompt_length",
        "cell.input_tokens",
        predicate=lambda r: r.get("prompt_tokens") != expected,
        describe=f"prompt_tokens != input_tokens ({expected})",
    )


def _check_manifest_hash(ctx: _Ctx) -> dict[str, Any]:
    expected = _get(ctx.run, "workload", "manifest", "prompt_sha256")
    return _per_request(
        ctx,
        "manifest_hash",
        "workload.manifest.prompt_sha256",
        predicate=lambda r: r.get("manifest_sha256") != expected,
        describe="manifest_sha256 differs from workload.manifest.prompt_sha256",
    )


def _check_request_count(ctx: _Ctx) -> dict[str, Any]:
    name = "request_count"
    if ctx.inputs.requests is None:
        return ctx.skip(name, "trace_unavailable", ctx.inputs.errors.get(REQUESTS_FILE, "no trace"))
    why = ctx.need_run(name, "protocol.warmup_requests", "protocol.measured_requests")
    if why is not None:
        return ctx.skip(name, "run_yaml_unavailable", why)
    warmup = _get(ctx.run, "protocol", "warmup_requests")
    measured = _get(ctx.run, "protocol", "measured_requests")
    kinds = [r.get("kind") for r in ctx.requests()]
    found = {"warmup": kinds.count("warmup"), "measured": kinds.count("measured")}
    if found != {"warmup": warmup, "measured": measured} or len(kinds) != len(ctx.inputs.requests):
        return _check(
            FAIL,
            f"{found['warmup']} warm-up and {found['measured']} measured requests, "
            f"{warmup} and {measured} expected",
            found,
        )
    return _check(PASS, value=found)


# -- prewarm (R-2, F5) -----------------------------------------------------------------------------


def _check_prewarm(ctx: _Ctx) -> dict[str, Any]:
    """The measured prewarm (`prewarm_end - prewarm_start` in markers.jsonl, ADR-013) must reach the
    protocol's `prewarm_seconds` (run.yaml). Real engines only: the fake engine computes nothing,
    so it is `not_applicable`. Markers without both prewarm markers are `skipped`. The brief's 30 s
    minimum stays a config-load warning (`bench.config`); this check compares with the protocol
    the run was given."""
    name = "prewarm"
    family = _get(ctx.run, "engine", "family") or str(ctx.cell("engine") or "")
    if not family:
        return ctx.skip(
            name, "run_yaml_unavailable", ctx.inputs.errors.get(RUN_FILE, "engine unknown")
        )
    if family == "fake":
        return ctx.skip(name, "not_applicable", "the fake engine computes nothing (ADR-022)")
    why = ctx.need_run(name, "protocol.prewarm_seconds")
    if why is not None:
        return ctx.skip(name, "run_yaml_unavailable", why)
    wanted = _get(ctx.run, "protocol", "prewarm_seconds")
    if not _is_number(wanted):
        return ctx.skip(name, "run_yaml_unavailable", "protocol.prewarm_seconds is not a number")
    if ctx.inputs.markers is None:
        return ctx.skip(
            name, "trace_unavailable", ctx.inputs.errors.get(MARKERS_FILE, "no markers")
        )
    stamps: dict[str, list[Any]] = {"prewarm_start": [], "prewarm_end": []}
    for marker in ctx.inputs.markers:
        if isinstance(marker, Mapping) and marker.get("name") in stamps:
            stamps[marker["name"]].append(marker.get("t_ns"))
    start, end = stamps["prewarm_start"], stamps["prewarm_end"]
    if len(start) != 1 or len(end) != 1 or not all(_is_number(t) for t in (*start, *end)):
        return ctx.skip(
            name,
            "trace_unavailable",
            "markers.jsonl lacks exactly one prewarm_start and one prewarm_end with t_ns",
        )
    measured = (end[0] - start[0]) / 1e9
    if measured < wanted:
        return _check(
            FAIL,
            f"measured prewarm {measured:.3f} s is below protocol.prewarm_seconds {wanted} "
            "(ADR-013)",
            measured,
        )
    return _check(PASS, f"measured prewarm >= protocol.prewarm_seconds {wanted}", measured)


# -- placement -------------------------------------------------------------------------------------


def _moments(measured: Any) -> dict[str, Mapping[str, Any]]:
    """The measured blocks of `placement.json`: `after_load` / `after_run` (WP-4.3), or the flat
    block of results-format §7.8 under the name `measured`."""
    if not isinstance(measured, Mapping):
        return {}
    if "after_load" in measured or "after_run" in measured:
        return {
            when: block
            for when in ("after_load", "after_run")
            if isinstance(block := measured.get(when), Mapping)
        }
    return {"measured": measured}


def _requested_ranks(ctx: _Ctx) -> list[Mapping[str, Any]] | None:
    candidates = (
        _get(ctx.inputs.placement, "requested", "resolved", "ranks"),
        _get(ctx.inputs.placement, "requested", "ranks"),
        _get(ctx.run, "placement", "resolved", "ranks"),
    )
    for ranks in candidates:
        if isinstance(ranks, list) and ranks and all(isinstance(r, Mapping) for r in ranks):
            return ranks
    return None


def _check_variant(
    ctx: _Ctx, moments: Mapping[str, Mapping[str, Any]], min_share: float | None
) -> tuple[str | None, dict[str, Any] | None]:
    """vLLM only: name the variant the memory shows with `detect_variant` and warn when it differs
    from the labelled one. Returns `(variant_detected, detail)`; (None, None) when not decided."""
    family = _get(ctx.run, "engine", "family") or str(ctx.cell("engine") or "")
    if not str(family).startswith("vllm"):
        return None, None
    labelled = _get(ctx.run, "engine", "variant")
    fields = ["variant_detected"]
    if min_share is None or not 0.5 < min_share <= 1:
        ctx.warnings.append(
            _warning(
                "variant_detection_unavailable",
                "detect_variant needs a share in (0.5, 1] and none is calibrated yet "
                "(placement_threshold is unset or outside that range; V-VLLM-9)",
                fields,
            )
        )
        return None, None
    ranks = _requested_ranks(ctx)
    source = next((w for w in ("after_load", "after_run") if w in moments), None)
    per_process = _get(moments.get(source, {}), "per_process") if source else None
    if ranks is None or not isinstance(per_process, list):
        ctx.warnings.append(
            _warning(
                "variant_detection_unavailable",
                "no requested ranks or no per-process memory evidence to name the variant",
                fields,
            )
        )
        return None, None
    try:
        verdict = detect_variant(ranks, per_process, min_share=min_share)
    except (ValueError, KeyError, TypeError) as exc:
        ctx.warnings.append(
            _warning("variant_detection_unavailable", f"detect_variant failed: {exc}", fields)
        )
        return None, None
    detail = {**verdict.to_dict(), "moment": source, "labelled": labelled}
    if verdict.variant == VARIANT_UNDETERMINED:
        ctx.warnings.append(
            _warning(
                "variant_undetermined",
                "the memory placement matches neither variant's signature: "
                + "; ".join(verdict.reasons),
                fields,
            )
        )
    elif labelled is not None and verdict.variant != labelled:
        ctx.warnings.append(
            _warning(
                "variant_mismatch",
                f"the run is labelled {labelled!r} but its memory shows the {verdict.variant!r} "
                "signature",
                fields,
            )
        )
    return verdict.variant, detail


def _hybrid_interleaved(ctx: _Ctx) -> bool:
    """A `hybrid` placement whose pages the kernel interleaves (ADR-050), not an engine plan."""
    policies = (
        _get(ctx.run, "placement", "resolved", "policy"),
        _get(ctx.inputs.placement, "requested", "policy"),
        _get(ctx.inputs.placement, "requested", "resolved", "policy"),
    )
    return "interleave" in policies


def _check_interleaved(
    ctx: _Ctx, moments: Mapping[str, Mapping[str, Any]], threshold: float | None
) -> dict[str, Any]:
    """Both tiers were really used (ADR-050): in every moment the scored processes have at least
    `MIN_INTERLEAVED_TIER_SHARE` of their bytes on HBM and on DDR, and at least `threshold` of them
    on their rank's nodes. The floor is low on purpose: the split is 1:1 only while both tiers have
    free pages. It catches an engine that ended on one tier."""
    name = "placement_match"
    shares: dict[str, dict[str, float]] = {}
    for when, block in moments.items():
        tiers = {"hbm": 0, "ddr": 0}
        total = 0
        for process in block.get("per_process") or ():
            if not isinstance(process, Mapping) or process.get("scored") is False:
                continue
            total += sum((process.get("bytes_by_node") or {}).values())
            for tier in tiers:
                tiers[tier] += (process.get("bytes_by_tier") or {}).get(tier) or 0
        on_nodes = block.get("share_on_requested_nodes")
        if total and _is_number(on_nodes):
            shares[when] = {
                "hbm": tiers["hbm"] / total,
                "ddr": tiers["ddr"] / total,
                "requested_nodes": on_nodes,
            }
    if not shares:
        return ctx.skip(
            name,
            "placement_report_unavailable",
            "placement.json has no measured bytes by tier (no evidence)",
        )
    problems = [
        f"{when}: only {share[tier]:.3f} of the bytes on {tier.upper()}"
        for when, share in shares.items()
        for tier in ("hbm", "ddr")
        if share[tier] < MIN_INTERLEAVED_TIER_SHARE
    ]
    if threshold is not None:
        problems += [
            f"{when}: {share['requested_nodes']:.3f} of the bytes on the requested nodes, below "
            f"{threshold}"
            for when, share in shares.items()
            if share["requested_nodes"] < threshold
        ]
    if problems:
        return _check(FAIL, "interleave over HBM and DDR: " + "; ".join(problems), shares)
    return _check(PASS, "bytes on both tiers and on the requested nodes", shares)


def _check_placement(
    ctx: _Ctx, threshold: float | None
) -> tuple[dict[str, Any], str | None, dict[str, Any] | None]:
    name = "placement_match"
    placement = ctx.inputs.placement
    if placement is None:
        return (
            ctx.skip(
                name,
                "placement_report_unavailable",
                ctx.inputs.errors.get(PLACEMENT_FILE, "no placement.json"),
            ),
            None,
            None,
        )
    moments = _moments(placement.get("measured"))
    tier = (
        _get(ctx.run, "placement", "tier")
        or _get(placement, "requested", "tier")
        or _get(placement, "requested", "resolved", "tier")
    )
    if tier == "hybrid" and _hybrid_interleaved(ctx):
        return _check_interleaved(ctx, moments, threshold), None, None
    if tier == "hybrid":
        # No single requested tier: the per-tier bytes stay in placement.json; the guard is the
        # engine's own strict page verification (LLAMA_PLACEMENT_STRICT=1, a wrong page fails it).
        return (
            ctx.skip(
                name,
                "placement_match_hybrid",
                "a hybrid placement asks for HBM and DDR at once, so there is no single requested "
                "tier to score; measured bytes per tier are in placement.json, and TinyLlama.c's "
                "strict page verification (LLAMA_PLACEMENT_STRICT=1) checks its own plan",
            ),
            None,
            None,
        )
    shares = {
        when: block["share_on_requested_tier"]
        for when, block in moments.items()
        if _is_number(block.get("share_on_requested_tier"))
    }
    variant, variant_detail = _check_variant(ctx, moments, threshold)
    if not shares:
        return (
            ctx.skip(
                name,
                "placement_report_unavailable",
                "placement.json has no measured share on the requested tier (no evidence)",
            ),
            variant,
            variant_detail,
        )
    if threshold is None:
        message = (
            "no placement threshold is set (it is chosen from cluster data, R-09); "
            f"measured share on the requested tier: {shares}"
        )
        ctx.warnings.append(
            _warning("placement_threshold_unset", f"{name}: {message}", ["checks.placement_match"])
        )
        return _check(SKIPPED, message, shares), variant, variant_detail
    low = {when: share for when, share in shares.items() if share < threshold}
    if low:
        return (
            _check(
                FAIL,
                f"share on the requested tier {low} is below the threshold {threshold}",
                shares,
            ),
            variant,
            variant_detail,
        )
    return _check(PASS, f"every measured share is >= {threshold}", shares), variant, variant_detail


# -- threads ---------------------------------------------------------------------------------------


def _thread_facts(ctx: _Ctx) -> dict[str, Any] | None:
    """The `threads` object of `summary.json`, TinyLlama.c runs only (`None` for other engines):
    the team size the placement asks for per rank (`--threads`: the CPUs of one rank) and the one
    the engine started (`engine/driver.json` `resolved.threads`, `null` when the teams differ or the
    file is missing), with the rank count and both totals."""
    family = _get(ctx.run, "engine", "family") or str(ctx.cell("engine") or "")
    if not str(family).startswith("tinyllama"):
        return None
    ranks = _requested_ranks(ctx)
    counts = {len(r["cpus"]) for r in ranks or [] if isinstance(r.get("cpus"), list)}
    requested = counts.pop() if len(counts) == 1 else None
    started = _get(ctx.inputs.driver, "resolved", "threads")
    if not isinstance(started, int) or isinstance(started, bool) or started < 1:
        started = None
    count = len(ranks) if ranks else None
    facts: dict[str, Any] = {
        "requested_per_rank": requested,
        "started_per_rank": started,
        "ranks": count,
        "requested_total": requested * count if requested and count else None,
        "started_total": started * count if started and count else None,
    }
    unit = _requested_unit(ctx)
    if unit is not None:  # ADR-046: only placements that name their rank unit
        facts.update(_layout_facts(ctx, ranks or [], unit))
    return facts


def _requested_unit(ctx: _Ctx) -> str | None:
    """The `tp_unit` the placement asked for (placement.json first, then run.yaml), or None."""
    for resolved in (
        _get(ctx.inputs.placement, "requested", "resolved"),
        _get(ctx.run, "placement", "resolved"),
    ):
        if isinstance(resolved, Mapping) and isinstance(resolved.get("tp_unit"), str):
            return resolved["tp_unit"]
    return None


def _int_list(value: Any) -> list[int] | None:
    if not isinstance(value, list) or not all(
        isinstance(v, int) and not isinstance(v, bool) for v in value
    ):
        return None
    return value


def _layout_facts(ctx: _Ctx, requested: Sequence[Mapping[str, Any]], unit: str) -> dict[str, Any]:
    """The started rank layout against the requested one (ADR-046), from the engine's own report
    (`engine/placement_report.json` `ranks`: `threads`, `cpus`, `domain`, `bound_nodes`) and
    the driver's team count (`engine/driver.json` `resolved.teams`). Rank i of the report is
    compared with requested rank i (both socket-major, domains in node order). Every mismatch
    is one line of `layout_problems`; `thread_count` fails on any."""
    problems: list[str] = []
    report: Any = None
    try:
        report = read_json(ctx.run_dir / ENGINE_REPORT_FILE)
    except FileNotFoundError:
        problems.append(f"{ENGINE_REPORT_FILE} does not exist")
    except (OSError, ValueError) as exc:
        problems.append(f"{ENGINE_REPORT_FILE} is unreadable: {exc}")
    started = report.get("ranks") if isinstance(report, Mapping) else None
    if report is not None and not (
        isinstance(started, list) and all(isinstance(r, Mapping) for r in started)
    ):
        problems.append(f"{ENGINE_REPORT_FILE} has no ranks records")
        started = None
    teams = _get(ctx.inputs.driver, "resolved", "teams")
    team_count = len(teams) if isinstance(teams, list) else None
    if started is not None and len(started) != len(requested):
        problems.append(f"the engine started {len(started)} rank(s), {len(requested)} requested")
    if team_count is not None and team_count != len(requested):
        problems.append(
            f"the driver reports {team_count} team(s), {len(requested)} ranks requested"
        )
    layout = []
    for index, (want, got) in enumerate(zip(requested, started or [], strict=False)):
        cpus, bound = _int_list(got.get("cpus")), _int_list(got.get("bound_nodes"))
        want_cpus = set(want.get("cpus") or ())
        want_nodes = set(want.get("mem_nodes") or ())
        threads = got.get("threads")
        layout.append(
            {
                "rank": index,
                "domain": got.get("domain"),
                "threads": threads,
                "cpus": format_cpulist(cpus) if cpus is not None else None,
                "bound_nodes": bound,
            }
        )
        if threads != len(want_cpus):
            problems.append(f"rank {index}: {threads} threads started, {len(want_cpus)} requested")
        if cpus is None or set(cpus) != want_cpus:
            problems.append(
                f"rank {index}: CPUs {layout[-1]['cpus']} started, "
                f"{format_cpulist(sorted(want_cpus))} requested"
            )
        if (got.get("domain") is None) != (unit == "socket"):
            problems.append(
                f"rank {index}: domain {got.get('domain')!r} for a {unit!r} rank "
                "(a domain rank has a domain index, a socket rank none)"
            )
        if not bound or not set(bound) <= want_nodes:
            problems.append(
                f"rank {index}: bound nodes {bound} not a non-empty subset of the requested "
                f"memory nodes {sorted(want_nodes)}"
            )
    return {
        "tp_unit": unit,
        "started_ranks": len(started) if started is not None else None,
        "driver_teams": team_count,
        "rank_layout": layout,
        "layout_problems": problems,
    }


def _check_thread_count(ctx: _Ctx, facts: dict[str, Any] | None) -> dict[str, Any]:
    """TinyLlama.c: the team size the engine started must equal the one the placement requested.
    It fails too when either cannot be determined. Other engines: `skipped` (`not_applicable`)."""
    name = "thread_count"
    if facts is None:
        return ctx.skip(name, "not_applicable", "only TinyLlama.c has a thread count per team")
    requested, started = facts["requested_per_rank"], facts["started_per_rank"]
    if requested is None or started is None:
        missing = [
            what
            for what, value in (("requested", requested), ("started", started))
            if value is None
        ]
        return _check(
            FAIL,
            f"the {' and '.join(missing)} threads per rank cannot be determined "
            "(placement.json or run.yaml ranks, engine/driver.json resolved.threads)",
            facts,
        )
    if requested != started:
        return _check(
            FAIL,
            f"the engine started {started} threads per rank, the placement requested {requested}",
            facts,
        )
    if "layout_problems" in facts:  # a placement with a rank unit (ADR-046)
        if facts["layout_problems"]:
            return _check(
                FAIL,
                "the started rank layout differs from the requested one: "
                + "; ".join(facts["layout_problems"]),
                facts,
            )
        return _check(
            PASS,
            f"{started} threads per rank and {facts['ranks']} {facts['tp_unit']} rank(s) with "
            "the requested CPUs and bound nodes, as requested",
            facts,
        )
    return _check(PASS, f"{started} threads per rank, as requested", facts)


# -- perf ------------------------------------------------------------------------------------------


def _perf_available(perf: Mapping[str, Any] | None) -> bool:
    return bool(perf) and perf.get("available") is True


def _amx_cycles(amx: Mapping[str, Any] | None, phase: str) -> float | None:
    value = amx.get(phase) if isinstance(amx, Mapping) else None
    return float(value) if _is_number(value) else None


def _amx_unknown_reason(perf: Mapping[str, Any] | None, phases: Sequence[str]) -> tuple[str, str]:
    if not _perf_available(perf):
        why = _get(perf, "reason")
        return "perf_unavailable", "perf is unavailable" + (f" ({why})" if why else "")
    return (
        "event_unavailable",
        f"no amx_busy_cycles for {', '.join(phases)} (event or perf group missing)",
    )


def _check_amx(
    ctx: _Ctx, perf: Mapping[str, Any] | None, amx: Mapping[str, Any] | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    expected = ctx.inputs.run and _get(ctx.run, "amx_expected")
    if not isinstance(expected, Mapping) or not all(
        isinstance(expected.get(p), bool) for p in AMX_PHASES
    ):
        why = "run.yaml has no amx_expected {prefill, decode}"
        if ctx.inputs.run is None:
            why = ctx.inputs.errors.get(RUN_FILE, "run.yaml is unavailable")
        return (
            ctx.skip("amx_prefill", "run_yaml_unavailable", why),
            ctx.skip("amx_unexpected", "run_yaml_unavailable", why),
        )

    # amx_prefill: required only where expected
    if expected["prefill"]:
        cycles = _amx_cycles(amx, "prefill")
        if cycles is None:
            code, why = _amx_unknown_reason(perf, ["prefill"])
            prefill = ctx.skip("amx_prefill", code, why)
        elif cycles > 0:
            prefill = _check(PASS, "AMX busy in prefill, as expected", cycles)
        else:
            prefill = _check(
                FAIL, "amx_expected.prefill is true but amx_busy_cycles in prefill is 0", cycles
            )
    else:
        prefill = _check(
            PASS, "AMX is not expected in prefill; nothing required", _amx_cycles(amx, "prefill")
        )

    # amx_unexpected: warn where not expected and busy
    watched = [p for p in AMX_PHASES if not expected[p]]
    if not watched:
        return prefill, _check(PASS, "AMX is expected in every phase; nothing to report")
    known = {p: _amx_cycles(amx, p) for p in watched}
    decode_note, below = _decode_outside_prefill(amx, known)
    measured = {p: c for p, c in known.items() if c is not None}
    if not measured:
        if below:
            why = (
                "decode has no perf interval that does not overlap prefill (the decode window "
                "lies inside intervals it shares with prefill; review F6)"
            )
            return prefill, ctx.skip("amx_unexpected", "window_below_resolution", why)
        code, why = _amx_unknown_reason(perf, watched)
        return prefill, ctx.skip("amx_unexpected", code, why)
    busy = {p: c for p, c in measured.items() if c > 0}
    unknown = [p for p in watched if p not in measured]
    note = f" (not measured: {', '.join(unknown)})" if unknown else ""
    note += decode_note
    if busy:
        message = f"AMX busy where it is not expected (ADR-012): {busy}{note}"
        ctx.warnings.append(
            _warning("amx_unexpected", message, [f"phases.{p}.total.amx_busy_cycles" for p in busy])
        )
        return prefill, _check(WARN, message, measured)
    return prefill, _check(PASS, f"AMX idle in {', '.join(measured)}{note}", measured)


# -- AMX build (review F14) ------------------------------------------------------------------------

# The `isa` sentences the two native build scripts write into build-facts.json (and so into
# run.yaml `engine.build.isa`): scripts/build-tinyllama.sh and scripts/build-llamacpp.sh. Only a
# fallback when the structured `amx_compiled` fact is not in `engine.build`;
# tests/test_checks.py checks that the scripts still contain them.
ISA_AMX_COMPILED = (
    "AVX-512 and AMX (AMX-INT8, AMX-BF16) kernels compiled",  # build-tinyllama.sh
    "AMX-INT8 kernels compiled",  # build-llamacpp.sh
)
ISA_AMX_NOT_COMPILED = (
    "no AMX",  # both scripts: "AVX-512 kernels compiled, no AMX"
    "no AVX-512 or AMX",  # both scripts: scalar or non-x86 builds
)


def _amx_compiled(build: Mapping[str, Any]) -> tuple[bool | None, str]:
    """What the recorded build facts say about AMX kernels: `(True|False|None, source)`."""
    for path in (("amx_compiled",), ("options", "amx_compiled")):
        value = _get(build, *path)
        if isinstance(value, bool):
            return value, "engine.build." + ".".join(path)
    isa = build.get("isa")
    if isinstance(isa, str):
        if any(phrase in isa for phrase in ISA_AMX_NOT_COMPILED):
            return False, f"engine.build.isa: {isa!r}"
        if any(phrase in isa for phrase in ISA_AMX_COMPILED):
            return True, f"engine.build.isa: {isa!r}"
    return None, "engine.build has no amx_compiled fact and its isa does not say"


def _check_amx_build(ctx: _Ctx) -> dict[str, Any]:
    """Brief §2.3: a cell that expects AMX in any phase (run.yaml `amx_expected`, ADR-012) must
    run a build with AMX kernels. Fails when the recorded build facts say AMX was not compiled
    in; skipped with a warning when they do not say (vLLM images record `isa: null`) or no build
    is recorded. Independent of perf, so it also decides runs without counters."""
    name = "amx_build"
    expected = _get(ctx.run, "amx_expected")
    if not isinstance(expected, Mapping) or not all(
        isinstance(expected.get(p), bool) for p in AMX_PHASES
    ):
        why = "run.yaml has no amx_expected {prefill, decode}"
        if ctx.inputs.run is None:
            why = ctx.inputs.errors.get(RUN_FILE, "run.yaml is unavailable")
        return ctx.skip(name, "run_yaml_unavailable", why)
    phases = [p for p in AMX_PHASES if expected[p]]
    if not phases:
        return _check(PASS, "AMX is not expected in any phase; no AMX build is required")
    if _get(ctx.run, "engine", "family") == "fake":
        return ctx.skip(name, "not_applicable", "the fake engine has no build")
    build = _get(ctx.run, "engine", "build")
    if not isinstance(build, Mapping):
        return ctx.skip(
            name,
            "build_not_recorded",
            "run.yaml engine.build is null: whether AMX was compiled in is unknown",
        )
    compiled, source = _amx_compiled(build)
    if compiled is None:
        return ctx.skip(name, "build_amx_unknown", source)
    value = {"amx_compiled": compiled, "source": source, "phases": phases}
    if not compiled:
        return _check(
            FAIL,
            f"amx_expected is true in {', '.join(phases)} but the build has no AMX kernels "
            f"({source}); rebuild with `bench build --require-amx` (brief §2.3)",
            value,
        )
    return _check(PASS, f"the build has AMX kernels ({source})", value)


def _decode_outside_prefill(
    amx: Mapping[str, Any] | None, known: dict[str, float | None]
) -> tuple[str, bool]:
    """Decode AMX counted only from intervals that do not overlap prefill (review F6).

    A perf interval that straddles `first_token` is split between prefill and decode by time, so
    AMX spent in prefill leaks into decode. When `amx` carries `decode_outside_prefill`
    (`bench.metrics`), it replaces `known["decode"]`. Returns the text for the check's detail and
    whether decode had no such interval at all."""
    if "decode" not in known or not isinstance(amx, Mapping) or "decode_outside_prefill" not in amx:
        if "decode" in known and known["decode"] is not None:
            return (
                "; decode includes perf intervals shared with prefill, prorated by time "
                "(no decode_outside_prefill given)",
                False,
            )
        return "", False
    all_intervals = known["decode"]
    known["decode"] = _amx_cycles(amx, "decode_outside_prefill")
    if known["decode"] is None:
        if all_intervals is None:
            return "", False
        return "; decode has no perf interval that does not overlap prefill", True
    return (
        "; decode counts only perf intervals that do not overlap prefill "
        f"(with the shared intervals, prorated by time: {all_intervals})",
        False,
    )


def _check_multiplexing(
    ctx: _Ctx,
    perf: Mapping[str, Any] | None,
    running_pct_by_event: Mapping[str, float] | None,
    allowed: float,
) -> dict[str, Any]:
    name = "no_multiplexing"
    if not _perf_available(perf):
        why = _get(perf, "reason")
        return ctx.skip(
            name, "perf_unavailable", "perf is unavailable" + (f" ({why})" if why else "")
        )
    lowest = perf.get("min_running_pct") if perf else None
    if not _is_number(lowest):
        return ctx.skip(name, "running_pct_unavailable", "perf.min_running_pct is not recorded")
    if lowest < allowed:
        offenders = (
            {e: p for e, p in running_pct_by_event.items() if _is_number(p) and p < allowed}
            if running_pct_by_event
            else None
        )
        text = f"an event ran {lowest}% of an interval (brief §4.5: no multiplexing)"
        if offenders:
            text += f"; events: {offenders}"
        return _check(FAIL, text, lowest)
    return _check(PASS, value=lowest)


# -- vLLM prefix cache -----------------------------------------------------------------------------


def _check_prefix_cache(ctx: _Ctx) -> dict[str, Any]:
    name = "prefix_cache_off"
    family = _get(ctx.run, "engine", "family") or str(ctx.cell("engine") or "")
    if not str(family).startswith("vllm"):
        if not family:
            return ctx.skip(
                name, "run_yaml_unavailable", ctx.inputs.errors.get(RUN_FILE, "engine unknown")
            )
        return ctx.skip(name, "not_applicable", f"applies to vLLM only (engine family {family!r})")
    if ctx.inputs.requests is None:
        return ctx.skip(name, "trace_unavailable", ctx.inputs.errors.get(REQUESTS_FILE, "no trace"))
    hits = [
        r.get("request_index")
        for r in ctx.requests()
        if any(
            isinstance(n, str) and n.startswith("prefix_cache_hit") for n in (r.get("notes") or [])
        )
    ]
    enabled = _get(ctx.inputs.driver, "resolved", "enable_prefix_caching")
    if enabled is None:
        enabled = _get(ctx.run, "engine", "resolved", "enable_prefix_caching")
    if hits:
        return _check(FAIL, f"vLLM reports a prefix-cache hit in request(s) {hits}", hits)
    if enabled not in (False, None):
        return _check(FAIL, "the engine reports prefix caching enabled", enabled)
    if enabled is None:
        ctx.warnings.append(
            _warning(
                "prefix_cache_setting_unverified",
                "enable_prefix_caching is not recorded in engine/driver.json; only the per-request "
                "prefix_cache_hit notes were checked",
                ["checks.prefix_cache_off"],
            )
        )
        return _check(PASS, "no prefix-cache hit reported; the setting itself is not recorded")
    return _check(PASS)


# -- cv and size -----------------------------------------------------------------------------------


def _check_cv(
    ctx: _Ctx, cv: Mapping[str, float | None] | None, threshold: float | None
) -> dict[str, Any]:
    name = "cv"
    if cv is None:
        return ctx.skip(name, "metrics_not_computed", "no CVs were provided (computed by WP-5.1)")
    if threshold is None:
        threshold = _get(ctx.run, "protocol", "cv_threshold")
    if not _is_number(threshold):
        return ctx.skip(
            name, "cv_threshold_unset", "no cv_threshold (run.yaml protocol or argument)"
        )
    values = {m: cv.get(m) for m in CV_METRICS}
    known = {m: v for m, v in values.items() if _is_number(v)}
    if not known:
        return ctx.skip(
            name,
            "metrics_not_computed",
            f"no CV for {', '.join(CV_METRICS)} (fewer than 2 requests or n/a)",
        )
    above = {m: v for m, v in known.items() if v > threshold}
    missing = [m for m in CV_METRICS if m not in known]
    note = f" (no value for {', '.join(missing)})" if missing else ""
    if above:
        message = f"CV above {threshold}: {above}{note}"
        ctx.warnings.append(
            _warning("cv_above_threshold", message, [f"metrics.{m}.cv" for m in above])
        )
        return _check(WARN, message, known)
    return _check(PASS, f"CV <= {threshold}{note}", known)


def _check_size(ctx: _Ctx, size_bytes: int) -> dict[str, Any]:
    if size_bytes > SIZE_BUDGET_BYTES:
        message = f"run directory is {size_bytes} bytes (budget {SIZE_BUDGET_BYTES}, ADR-019)"
        ctx.warnings.append(_warning("size_budget", message, ["size_bytes"]))
        return _check(WARN, message, size_bytes)
    return _check(PASS, value=size_bytes)


# --------------------------------------------------------------------------------------------------
# The entry point
# --------------------------------------------------------------------------------------------------


def evaluate_run(
    run_dir: str | Path,
    *,
    driver_exit_code: int | None = None,
    driver_signal: str | None = None,
    perf: Mapping[str, Any] | None = None,
    amx_busy_cycles: Mapping[str, float | None] | None = None,
    running_pct_by_event: Mapping[str, float] | None = None,
    cv: Mapping[str, float | None] | None = None,
    cv_threshold: float | None = None,
    size_bytes: int | None = None,
    placement_threshold: float | None = None,
    allowed_running_pct: float = 100.0,
) -> CheckResult:
    """Run every check of results-format §9 on the run directory `run_dir`.

    Read from the directory: `run.yaml`, `requests.jsonl`, `markers.jsonl`, `clock.json`,
    `placement.json`, `engine/driver.json`. Passed in (the store or WP-5.1 has them in memory):

    - `driver_exit_code`, `driver_signal`: how the driver ended. Both `None` falls back to
      `summary.json` (`driver_exit_code`, `driver_signal`) if one exists; if still unknown the check
      fails, as the store does.
    - `perf`: the `perf` object of `summary.json` (`available`, `min_running_pct`, optional
      `reason`); falls back to `summary.json`. `running_pct_by_event` only names offenders.
    - `amx_busy_cycles`: `{prefill: float|None, decode: float|None}`, the per-phase
      `EXE.AMX_BUSY` totals from WP-5.1 (`None` = not measured).
    - `cv`: `{ttft_s: cv, decode_tps: cv}` from WP-5.1; `cv_threshold` overrides run.yaml
      `protocol.cv_threshold`.
    - `size_bytes`: directory size (computed here if omitted).
    - `placement_threshold`: the share on the requested tier below which `placement_match` fails
      (0 < t <= 1). None = run.yaml `protocol.placement_threshold` (the campaign's value, R-2);
      still None = the check is skipped with `placement_threshold_unset`. It is also the
      `min_share` of `detect_variant` for vLLM runs when it lies in (0.5, 1].
    - `allowed_running_pct`: events must run at least this much of an interval (100, brief §4.5).

    Never raises on missing or malformed run files: each becomes a skipped (with a warning) or a
    failed check. Writes nothing.
    """
    root = Path(run_dir)
    inputs = _load(root)
    if placement_threshold is None:  # the campaign protocol's value, recorded in run.yaml (R-2)
        placement_threshold = _get(inputs.run, "protocol", "placement_threshold")
    if placement_threshold is not None and (
        isinstance(placement_threshold, bool)
        or not _is_number(placement_threshold)
        or not 0 < placement_threshold <= 1
    ):
        raise ValueError(f"placement_threshold must be in (0, 1], got {placement_threshold!r}")
    ctx = _Ctx(root, inputs)
    summary = inputs.summary or {}
    if driver_exit_code is None and driver_signal is None:
        driver_exit_code = summary.get("driver_exit_code")
        driver_signal = summary.get("driver_signal")
    if perf is None:
        perf = summary.get("perf") if isinstance(summary.get("perf"), dict) else None
    if size_bytes is None:
        size_bytes = _directory_size(root) if root.is_dir() else 0

    checks: dict[str, dict[str, Any]] = {}
    checks["driver_exit"] = _check_driver_exit(ctx, driver_exit_code, driver_signal)
    checks["trace_valid"], _problems = _check_trace_valid(ctx)
    checks["output_length"] = _check_output_length(ctx)
    checks["merged_stream_items"] = _check_merged_stream_items(ctx)
    checks["prompt_length"] = _check_prompt_length(ctx)
    checks["manifest_hash"] = _check_manifest_hash(ctx)
    checks["request_count"] = _check_request_count(ctx)
    checks["prewarm"] = _check_prewarm(ctx)
    checks["placement_match"], variant, variant_detail = _check_placement(ctx, placement_threshold)
    thread_facts = _thread_facts(ctx)
    checks["thread_count"] = _check_thread_count(ctx, thread_facts)
    checks["amx_prefill"], checks["amx_unexpected"] = _check_amx(ctx, perf, amx_busy_cycles)
    checks["amx_build"] = _check_amx_build(ctx)
    checks["no_multiplexing"] = _check_multiplexing(
        ctx, perf, running_pct_by_event, allowed_running_pct
    )
    checks["prefix_cache_off"] = _check_prefix_cache(ctx)
    checks["cv"] = _check_cv(ctx, cv, cv_threshold)
    checks["size_budget"] = _check_size(ctx, size_bytes)
    checks = {name: checks[name] for name in CHECK_NAMES}

    reasons = [
        {"check": name, "message": check["detail"] or f"{name} failed"}
        for name, check in checks.items()
        if check["result"] == FAIL
    ]
    return CheckResult(
        checks=checks,
        status="invalid" if reasons else "valid",
        reasons=reasons,
        warnings=ctx.warnings,
        variant_detected=variant,
        variant_check=variant_detail,
        threads=thread_facts,
    )


# --------------------------------------------------------------------------------------------------
# Cross-engine agreement (brief §4.6, results-format §6.2)
# --------------------------------------------------------------------------------------------------


def first_divergence(tokens_a: Sequence[int], tokens_b: Sequence[int]) -> int | None:
    """0-based index of the first position where the two token lists differ; `None` when they are
    identical. Lists of different length that agree on the shorter one diverge at its length."""
    for index, (a, b) in enumerate(zip(tokens_a, tokens_b, strict=False)):
        if a != b:
            return index
    if len(tokens_a) != len(tokens_b):
        return min(len(tokens_a), len(tokens_b))
    return None


@dataclass(frozen=True, slots=True)
class _AgreementRun:
    run_id: str
    engine: str
    model: str
    checkpoint: str
    suite: str
    shape_id: str
    tokens: tuple[int, ...]

    @property
    def group(self) -> tuple[str, str, str, str]:
        return (self.model, self.checkpoint, self.suite, self.shape_id)


@dataclass(slots=True)
class AgreementReport:
    """What `write_agreement` did: the rows appended now, the pairs that were already in the file,
    and Warnings (a run left out and why)."""

    appended: list[dict[str, Any]] = field(default_factory=list)
    existing: int = 0
    warnings: list[dict[str, Any]] = field(default_factory=list)


def _agreement_run(run_dir: Path, warnings: list[dict[str, Any]]) -> _AgreementRun | None:
    def skip(why: str) -> None:
        warnings.append(_warning("agreement_run_skipped", f"{run_dir.name}: {why}", []))

    try:
        summary = read_json(run_dir / SUMMARY_FILE)
    except (OSError, ValueError):
        return skip("no readable summary.json (validity unknown)")
    if not isinstance(summary, dict) or summary.get("status") != "valid":
        return None  # invalid runs are left out of agreement by design, silently
    try:
        with open(run_dir / RUN_FILE, encoding="utf-8") as handle:
            run = yaml.safe_load(handle)
        requests = read_jsonl(run_dir / REQUESTS_FILE)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return skip(f"unreadable run.yaml or requests.jsonl: {exc}")
    cell = _get(run, "cell") or {}
    fields = (
        run.get("run_id") if isinstance(run, dict) else None,
        cell.get("engine"),
        cell.get("model"),
        cell.get("checkpoint"),
        cell.get("suite"),
        cell.get("shape_id"),
    )
    if not all(isinstance(f, str) and f for f in fields):
        return skip("run.yaml lacks run_id or cell.engine/model/checkpoint/suite/shape_id")
    measured = next(
        (r for r in requests if isinstance(r, dict) and r.get("kind") == "measured"), None
    )
    ids = measured.get("token_ids") if measured else None
    if not isinstance(ids, list) or not ids or not all(isinstance(t, int) for t in ids):
        return skip("no measured request with token_ids")
    return _AgreementRun(*fields, tokens=tuple(ids))  # type: ignore[arg-type]


def _agreement_status(
    checkpoint: str, divergence: int | None, compared: int, short_fp32_before: int | None
) -> str:
    if divergence is None:
        return "agree"
    if checkpoint == "fp32":
        limit = compared if short_fp32_before is None else short_fp32_before
        if divergence < limit:
            return "short_fp32_agreement"
    return "diverged"


def _existing_pairs(path: Path) -> set[frozenset[str]]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != list(AGREEMENT_COLUMNS):
            raise ChecksError(f"{path}: header differs from schema {SCHEMA_VERSION}; not appending")
        columns = {name: i for i, name in enumerate(header)}
        return {
            frozenset((row[columns["run_id_a"]], row[columns["run_id_b"]]))
            for row in reader
            if len(row) == len(header)
        }


def _format(value: Any) -> str:
    return "" if value is None else str(value)


def write_agreement(
    campaign_dir: str | Path, *, short_fp32_before: int | None = None
) -> AgreementReport:
    """Append the cross-engine agreement of a campaign to `<campaign_dir>/agreement.csv`.

    Pairs every two `valid` runs (by `summary.json` status) with different engine keys, the same
    model, checkpoint class, suite and shape, on the tokens of the first measured request of each.
    Status: `agree` (identical); `short_fp32_agreement` (an FP32 pair that diverges before
    `short_fp32_before`, a warning to investigate, brief §4.6); else `diverged` (always so for Q8,
    where it is only reported). `short_fp32_before=None` (default) means every FP32 divergence is
    short: "short" has no sourced number.

    Append-only: the header is written once, existing rows are never rewritten or removed, and a
    pair already in the file (either order) is not added again, so re-running is harmless. Returns
    the rows appended.

    Concurrent callers (Slurm jobs of one campaign finishing the same pair at once) are serialised
    with an exclusive `flock` on the campaign directory around the whole read-then-append, so a
    pair is appended once (ADR-039). The directory itself is locked, so no lock file is left in the
    results.
    """
    root = Path(campaign_dir)
    with campaign_lock(root):
        return _write_agreement(root, short_fp32_before)


@contextlib.contextmanager
def campaign_lock(root: Path) -> Iterator[None]:
    """Hold an exclusive advisory lock on the campaign directory. A directory that does not exist
    has nothing to protect; a file system without `flock` support (some network mounts) is logged
    and the call goes on unlocked, which only matters for truly simultaneous finishes."""
    if not root.is_dir():
        yield
        return
    descriptor = os.open(root, os.O_RDONLY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
        except OSError as exc:
            logger.warning(
                "%s: cannot lock the campaign directory (%s); appending unlocked", root, exc
            )
        yield
    finally:
        os.close(descriptor)  # closing the descriptor releases the lock


def _write_agreement(root: Path, short_fp32_before: int | None) -> AgreementReport:
    report = AgreementReport()
    runs: list[_AgreementRun] = []
    for entry in sorted(root.iterdir()) if root.is_dir() else []:
        if entry.is_dir() and (entry / RUN_FILE).exists():
            run = _agreement_run(entry, report.warnings)
            if run is not None:
                runs.append(run)

    path = root / AGREEMENT_FILE
    seen = _existing_pairs(path)
    report.existing = len(seen)
    rows: list[dict[str, Any]] = []
    by_group: dict[tuple[str, str, str, str], list[_AgreementRun]] = {}
    for run in runs:
        by_group.setdefault(run.group, []).append(run)
    for group in sorted(by_group):
        ordered = sorted(by_group[group], key=lambda r: (r.engine, r.run_id))
        for a, b in combinations(ordered, 2):
            pair = frozenset((a.run_id, b.run_id))
            if a.engine == b.engine or pair in seen:
                continue
            compared = min(len(a.tokens), len(b.tokens))
            divergence = first_divergence(a.tokens, b.tokens)
            rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "model": a.model,
                    "checkpoint": a.checkpoint,
                    "suite": a.suite,
                    "shape_id": a.shape_id,
                    "run_id_a": a.run_id,
                    "run_id_b": b.run_id,
                    "engine_a": a.engine,
                    "engine_b": b.engine,
                    "compared_tokens": compared,
                    "first_divergence": divergence,
                    "status": _agreement_status(
                        a.checkpoint, divergence, compared, short_fp32_before
                    ),
                }
            )
            seen.add(pair)
    if rows:
        _append_rows(path, rows)
    report.appended = rows
    return report


def _append_rows(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        if os.fstat(descriptor).st_size == 0:
            writer.writerow(AGREEMENT_COLUMNS)
        for row in rows:
            writer.writerow([_format(row.get(name)) for name in AGREEMENT_COLUMNS])
        os.write(descriptor, buffer.getvalue().encode("utf-8"))
    finally:
        os.close(descriptor)
