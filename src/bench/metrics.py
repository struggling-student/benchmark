"""Metrics from the trace and the sliced counter series (WP-5.1).

Normative: brief §4.4 (metrics from the trace), §4.5 (hardware and power per phase);
`docs/results-format.md` §4.1 (Warning), §4.3 (Stat), §7.2 (`requests.jsonl`), §7.5
(`summary.json`), §8 (metric definitions). Choices the format leaves open are ADR-037
(proposed). Phase windows and interval slicing are `bench.monitor.markers` (WP-4.1, ADR-032);
energy is `bench.monitor.rapl` (WP-4.2, ADR-033). Nothing here re-implements them.

Everything is a pure function over files and dicts: no engine, no store, and no file is written
(results are never rewritten by this module, CLAUDE.md rule 4; the store writes what it returns).

**Per request** (`request_metrics`, results-format §8.1). Stamps are ns of `CLOCK_MONOTONIC`. With
`N = len(token_ids)` generated tokens and `P = prompt_tokens`:

- `ttft_s = t_first_token − t_submit`; `prefill_tps = P / ttft_s`; `e2e_s = t_done − t_submit`.
- `decode_tps = (N − 1) / (t_done − t_first_token)`, `tpot_s = 1 / decode_tps`; both `null` with
  `not_applicable` when `N = 1`.
- Gaps `g_i = t_token[i] − t_token[i−1]`, `i = 1 … N−1`. A gap whose two stamps are not both
  measured (a `null` stamp) is left out, never interpolated (`stamp_missing`). When the trace has
  fewer stamps than tokens (merged stream items, ADR-004) no stamp can be attributed to a token, so
  every gap-based metric is `null` (`merged_stream_items`); `ttft_s`, `decode_tps`, `e2e_s` still
  follow their definitions, which use `t_first_token`/`t_done` only (the run is `invalid` anyway,
  WP-5.2 check `merged_stream_items`).
- `itl_p50_s`, `itl_p90_s`, `itl_p99_s`: percentiles with linear interpolation between closest
  ranks (Hyndman & Fan 1996 type 7, numpy's default `linear`; ADR-037). `itl_stdev_s` is the sample
  standard deviation (n − 1, like Stat §4.3); `itl_cv = itl_stdev_s / itl_mean_s`.
- `itl_first_k_mean_s`: mean of the gaps `i = 1 … k`; defined when the trace has at least `k` gaps.
  `itl_steady_mean_s`: mean of the gaps `i > k`; defined when it has more than `k`.
- `decode_tps_by_depth`: the token `t_token[i]` sits at context position `P + i` (results-format
  §8.1). Decode tokens are `i ≥ 1` (token 0 comes out of prefill). Bucket `b` covers positions
  `[b·B, (b+1)·B)` with `B = depth_bucket_tokens` (`position_end` is exclusive). For each bucket
  that holds decode tokens: `tokens` = how many, `tps = tokens / Σ g_i` over those tokens; `tps`
  is `null` if any of those gaps is not measured.

**Aggregation** (`aggregate`, §8.2): every scalar above as a Stat over the measured requests
(never warm-ups), pooled and per perf group. `cv_values` exposes the CV of `ttft_s` and
`decode_tps` against the protocol's `cv_threshold` for WP-5.2's `cv` check; `aggregate` itself
only adds the `cv_above_threshold` warning (above = strictly greater).

**Per phase** (`phase_metrics`, §8.3): `load`, `prefill`, `decode`, each with `per_socket` and
`total`. perf fields come from `markers.derive_window` over the request's own perf rows (rows whose
`request_index` is that request; load: rows with no `request_index`), memory fields from `mem`
requests, compute fields from `compute` requests. Energy comes from the powercap series
(`power.csv.gz`, `rapl.PowerSeries`), never from perf's RAPL events, which stay a cross-check
(manager decision, `docs/refactor/STATUS.md` I-2); idle-subtracted values use the campaign's idle
series. Prefill and decode fields are Stats over the requests; `load` holds single values.
"""

from __future__ import annotations

import csv
import gzip
import io
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from .monitor.markers import (
    Interval,
    PhaseWindows,
    Window,
    derive_window,
    load_phase_windows,
    warning,
)
from .monitor.rapl import PowerSeries
from .trace import REQUESTS_FILE, read_jsonl

__all__ = [
    "AGGREGATED_METRICS",
    "DEFAULT_DEPTH_BUCKET_TOKENS",
    "DEFAULT_ITL_FIRST_K",
    "PERCENTILE_METHOD",
    "MetricParameters",
    "MetricsResult",
    "aggregate",
    "compute_summary_metrics",
    "cv_values",
    "inputs_from_run_yaml",
    "nominal_bytes_per_token",
    "percentile",
    "phase_metrics",
    "read_perf_series",
    "request_metrics",
    "requests_metrics",
    "stat",
]

# --------------------------------------------------------------------------------------------------
# Parameters (results-format §7.5 `summary.parameters`)
# --------------------------------------------------------------------------------------------------

#: Bucket width of `decode_tps_by_depth`, in context positions. Source: brief §4.4, "for example
#: every 256 positions".
DEFAULT_DEPTH_BUCKET_TOKENS = 256
#: Gaps counted as "first-k" in the ITL split. NOT from a measurement or a cited source: no value
#: is given by the brief, the format, the ADRs or the prior art. A choice recorded in ADR-037
#: (proposed): small enough that the steady part exists for every decode shape of ADR-015 with
#: more than 9 output tokens. To be revisited with cluster data (VALIDATION V-MET-2).
DEFAULT_ITL_FIRST_K = 8
#: Percentile method of the `itl_p*` metrics (ADR-037).
PERCENTILE_METHOD = "linear interpolation between closest ranks (Hyndman & Fan type 7)"


@dataclass(frozen=True, slots=True)
class MetricParameters:
    itl_first_k: int = DEFAULT_ITL_FIRST_K
    depth_bucket_tokens: int = DEFAULT_DEPTH_BUCKET_TOKENS

    def __post_init__(self) -> None:
        for name in ("itl_first_k", "depth_bucket_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")

    def to_dict(self) -> dict[str, int]:
        return {"itl_first_k": self.itl_first_k, "depth_bucket_tokens": self.depth_bucket_tokens}


# --------------------------------------------------------------------------------------------------
# Small statistics
# --------------------------------------------------------------------------------------------------


def percentile(values: Sequence[float], p: float) -> float:
    """The `p`-quantile (0 ≤ p ≤ 1) by linear interpolation between closest ranks: with the values
    sorted `x[0] ≤ … ≤ x[n−1]` and `h = (n − 1)·p`, `x[⌊h⌋] + (h − ⌊h⌋)·(x[⌊h⌋+1] − x[⌊h⌋])`
    (Hyndman & Fan 1996, type 7; numpy `method="linear"`)."""
    if not values:
        raise ValueError("percentile of no values")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}")
    ordered = sorted(values)
    h = (len(ordered) - 1) * p
    low = math.floor(h)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (h - low) * (ordered[high] - ordered[low])


def stat(values: Iterable[float | None]) -> dict[str, Any]:
    """results-format §4.3 Stat over the non-null values: `n`, `median`, `min`, `max`, `mean`
    (`null` when n = 0), `stdev` (sample, n − 1; `null` when n < 2), `cv` (`stdev / mean`; `null`
    when n < 2 or mean = 0)."""
    data = [float(v) for v in values if v is not None]
    n = len(data)
    if n == 0:
        return {
            "n": 0,
            "median": None,
            "min": None,
            "max": None,
            "mean": None,
            "stdev": None,
            "cv": None,
        }
    mean = statistics.fmean(data)
    stdev = statistics.stdev(data) if n >= 2 else None
    cv = stdev / mean if stdev is not None and mean != 0 else None
    return {
        "n": n,
        "median": statistics.median(data),
        "min": min(data),
        "max": max(data),
        "mean": mean,
        "stdev": stdev,
        "cv": cv,
    }


class _Notes:
    """Warnings keyed by (code, message): fields and request indexes are merged, so one reason
    that applies to many requests or fields gives one §4.1 Warning."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], tuple[list[str], list[int]]] = {}

    def add(
        self, code: str, message: str, fields: Iterable[str] = (), request: int | None = None
    ) -> None:
        names, requests = self._items.setdefault((code, message), ([], []))
        for name in fields:
            if name not in names:
                names.append(name)
        if request is not None and request not in requests:
            requests.append(request)

    def extend(self, records: Iterable[Mapping[str, Any]]) -> None:
        for record in records:
            self.add(record["code"], record["message"], record.get("fields", ()))

    def to_list(self) -> list[dict[str, Any]]:
        out = []
        for (code, message), (names, requests) in self._items.items():
            if requests:
                label = "request" if len(requests) == 1 else "requests"
                message = f"{message} ({label} {', '.join(str(r) for r in sorted(requests))})"
            out.append(warning(code, message, names))
        return out


# --------------------------------------------------------------------------------------------------
# Per request (results-format §8.1)
# --------------------------------------------------------------------------------------------------

#: The §8.1 scalar metrics, in output order; each is aggregated as a Stat in §8.2.
AGGREGATED_METRICS = (
    "ttft_s",
    "prefill_tps",
    "decode_tps",
    "tpot_s",
    "e2e_s",
    "itl_p50_s",
    "itl_p90_s",
    "itl_p99_s",
    "itl_max_s",
    "itl_mean_s",
    "itl_stdev_s",
    "itl_cv",
    "itl_first_k_mean_s",
    "itl_steady_mean_s",
)
_ITL_METRICS = AGGREGATED_METRICS[5:]
_NS = 1e9


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _seconds(start: int | None, end: int | None) -> float | None:
    return None if start is None or end is None else (end - start) / _NS


def request_metrics(
    record: Mapping[str, Any], parameters: MetricParameters | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """§8.1 metrics of one `requests.jsonl` record and the warnings that explain its `null`s.

    The record is read as it is, not validated (`bench.trace.validate_request` and WP-5.2 do that):
    a missing or malformed stamp gives `null` for what depends on it, never a substitute value.
    Warning fields are `requests.<request_index>.metrics.<name>`.
    """
    notes = _Notes()
    out = _request_metrics(record, parameters or MetricParameters(), notes)
    return out, notes.to_list()


def _request_metrics(
    record: Mapping[str, Any], params: MetricParameters, notes: _Notes
) -> dict[str, Any]:
    index = _int_or_none(record.get("request_index"))
    where = f"requests.{index}.metrics"
    out: dict[str, Any] = {name: None for name in AGGREGATED_METRICS}
    out["decode_tps_by_depth"] = None

    def null(code: str, message: str, *names: str) -> None:
        notes.add(code, message, [f"{where}.{n}" for n in names], index)

    submit = _int_or_none(record.get("t_submit_ns"))
    first = _int_or_none(record.get("t_first_token_ns"))
    done = _int_or_none(record.get("t_done_ns"))
    prompt = _int_or_none(record.get("prompt_tokens"))
    tokens = record.get("token_ids")
    stamps_raw = record.get("t_token_ns")
    n_tokens = len(tokens) if isinstance(tokens, list) else None
    stamps: list[int | None] | None = (
        [_int_or_none(s) for s in stamps_raw] if isinstance(stamps_raw, list) else None
    )

    # ttft, prefill, e2e
    out["ttft_s"] = _seconds(submit, first)
    if out["ttft_s"] is None:
        null(
            "stamp_missing",
            "t_submit_ns or t_first_token_ns is not an integer",
            "ttft_s",
            "prefill_tps",
        )
    elif prompt is None:
        null("trace_invalid", "prompt_tokens is not an integer", "prefill_tps")
    elif out["ttft_s"] <= 0:
        null("zero_duration", "t_first_token_ns equals t_submit_ns", "prefill_tps")
    else:
        out["prefill_tps"] = prompt / out["ttft_s"]
    out["e2e_s"] = _seconds(submit, done)
    if out["e2e_s"] is None:
        null("stamp_missing", "t_submit_ns or t_done_ns is not an integer", "e2e_s")

    if n_tokens is None:
        null(
            "trace_invalid",
            "token_ids is not a list",
            "decode_tps",
            "tpot_s",
            "decode_tps_by_depth",
            *_ITL_METRICS,
        )
        return out

    # decode
    if n_tokens <= 1:
        null(
            "not_applicable",
            "output_tokens = 1: no decode step",
            "decode_tps",
            "tpot_s",
            "decode_tps_by_depth",
            *_ITL_METRICS,
        )
        return out
    decode_s = _seconds(first, done)
    if decode_s is None:
        null(
            "stamp_missing",
            "t_first_token_ns or t_done_ns is not an integer",
            "decode_tps",
            "tpot_s",
        )
    elif decode_s <= 0:
        null("zero_duration", "t_done_ns equals t_first_token_ns", "decode_tps", "tpot_s")
    else:
        out["decode_tps"] = (n_tokens - 1) / decode_s
        out["tpot_s"] = 1.0 / out["decode_tps"]

    # gaps
    if stamps is None:
        null("trace_invalid", "t_token_ns is not a list", "decode_tps_by_depth", *_ITL_METRICS)
        return out
    if len(stamps) != n_tokens:
        null(
            "merged_stream_items",
            f"{len(stamps)} stamps for {n_tokens} tokens: a stamp cannot be attributed to a "
            "token, so no inter-token gap is known (ADR-004)",
            "decode_tps_by_depth",
            *_ITL_METRICS,
        )
        return out
    gaps: list[float | None] = []  # gaps[i - 1] = g_i
    for i in range(1, n_tokens):
        a, b = stamps[i - 1], stamps[i]
        gaps.append(None if a is None or b is None else (b - a) / _NS)
    measured = [g for g in gaps if g is not None]
    missing = len(gaps) - len(measured)
    if missing:
        null(
            "stamp_missing",
            f"{missing} of {len(gaps)} inter-token gaps have a null stamp; they are left out",
            *_ITL_METRICS,
        )
    _itl(out, gaps, measured, params.itl_first_k, null)
    out["decode_tps_by_depth"] = _depth_buckets(prompt, gaps, params.depth_bucket_tokens, null)
    return out


def _itl(
    out: dict[str, Any], gaps: list[float | None], measured: list[float], k: int, null: Any
) -> None:
    if not measured:
        null("stamp_missing", "no inter-token gap has both stamps", *_ITL_METRICS)
        return
    out["itl_p50_s"] = percentile(measured, 0.50)
    out["itl_p90_s"] = percentile(measured, 0.90)
    out["itl_p99_s"] = percentile(measured, 0.99)
    out["itl_max_s"] = max(measured)
    out["itl_mean_s"] = statistics.fmean(measured)
    if len(measured) >= 2:
        out["itl_stdev_s"] = statistics.stdev(measured)
        if out["itl_mean_s"] > 0:
            out["itl_cv"] = out["itl_stdev_s"] / out["itl_mean_s"]
        else:
            null("zero_duration", "the mean inter-token gap is 0", "itl_cv")
    else:
        null(
            "not_applicable",
            "one inter-token gap: no sample standard deviation",
            "itl_stdev_s",
            "itl_cv",
        )
    if len(gaps) < k:
        null(
            "not_applicable",
            f"fewer than itl_first_k = {k} inter-token gaps",
            "itl_first_k_mean_s",
            "itl_steady_mean_s",
        )
        return
    head = [g for g in gaps[:k] if g is not None]
    tail = [g for g in gaps[k:] if g is not None]
    if head:
        out["itl_first_k_mean_s"] = statistics.fmean(head)
    else:
        null("stamp_missing", "none of the first-k gaps is measured", "itl_first_k_mean_s")
    if len(gaps) == k:
        null(
            "not_applicable",
            f"exactly itl_first_k = {k} inter-token gaps: no steady part",
            "itl_steady_mean_s",
        )
    elif tail:
        out["itl_steady_mean_s"] = statistics.fmean(tail)
    else:
        null("stamp_missing", "none of the steady gaps is measured", "itl_steady_mean_s")


def _depth_buckets(
    prompt: int | None, gaps: list[float | None], width: int, null: Any
) -> list[dict[str, Any]] | None:
    if prompt is None:
        null("trace_invalid", "prompt_tokens is not an integer", "decode_tps_by_depth")
        return None
    buckets: dict[int, list[float | None]] = {}
    for i, gap in enumerate(gaps, start=1):
        buckets.setdefault((prompt + i) // width, []).append(gap)
    out = []
    for b in sorted(buckets):
        piece = buckets[b]
        start, end = b * width, (b + 1) * width
        tps = None
        if any(g is None for g in piece):
            null(
                "stamp_missing",
                f"bucket [{start}, {end}) has an inter-token gap with a null stamp",
                "decode_tps_by_depth",
            )
        elif sum(piece) <= 0:  # type: ignore[arg-type]
            null(
                "zero_duration", f"bucket [{start}, {end}) has zero duration", "decode_tps_by_depth"
            )
        else:
            tps = len(piece) / sum(piece)  # type: ignore[arg-type]
        out.append({"position_start": start, "position_end": end, "tokens": len(piece), "tps": tps})
    return out


def requests_metrics(
    records: Iterable[Mapping[str, Any]], parameters: MetricParameters | None = None
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """`request_metrics` for every record (warm-ups too: their line gets `metrics` as well), keyed
    by `request_index`, plus the merged warnings."""
    params = parameters or MetricParameters()
    out: dict[int, dict[str, Any]] = {}
    notes = _Notes()
    for position, record in enumerate(records):
        index = _int_or_none(record.get("request_index"))
        out[position if index is None else index] = _request_metrics(record, params, notes)
    return out, notes.to_list()


# --------------------------------------------------------------------------------------------------
# Aggregation (results-format §8.2)
# --------------------------------------------------------------------------------------------------


def _measured(records: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in records if r.get("kind") == "measured"]


def _cv_threshold(protocol: Any) -> float:
    value = (
        protocol.get("cv_threshold")
        if isinstance(protocol, Mapping)
        else getattr(protocol, "cv_threshold", None)
    )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"protocol has no numeric cv_threshold: {value!r}")
    return float(value)


def aggregate(
    records: Sequence[Mapping[str, Any]],
    per_request: Mapping[int, Mapping[str, Any]],
    cv_threshold: float,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """§8.2: (`metrics`, `metrics_by_perf_group`, warnings). Warm-ups are never included. A Stat
    with `n = 0` gets a warning naming it; the CV flag is `cv_above_threshold`."""
    notes = _Notes()
    measured = _measured(records)
    indexes = [r.get("request_index") for r in measured]
    rows = [per_request.get(i, {}) for i in indexes]
    metrics = {name: stat(row.get(name) for row in rows) for name in AGGREGATED_METRICS}
    for name, value in metrics.items():
        if value["n"] == 0:
            notes.add(
                "no_values",
                "no measured request has a value (see the request warnings)",
                [f"metrics.{name}"],
            )
    by_group: dict[str, Any] = {}
    for group in sorted({str(r.get("perf_group")) for r in measured}):
        group_rows = [
            per_request.get(r.get("request_index"), {})
            for r in measured
            if str(r.get("perf_group")) == group
        ]
        by_group[group] = {
            name: stat(row.get(name) for row in group_rows) for name in AGGREGATED_METRICS
        }
        for name, value in by_group[group].items():
            if value["n"] == 0:
                notes.add(
                    "no_values",
                    f"no measured request of perf group {group} has a value "
                    "(see the request warnings)",
                    [f"metrics_by_perf_group.{group}.{name}"],
                )
    if not measured:
        notes.add("no_values", "no measured request in requests.jsonl", ["metrics"])
    flags = cv_values(metrics, cv_threshold)
    for name in flags["above"]:
        notes.add(
            "cv_above_threshold",
            f"CV of {name} is {flags[name]:.4f}, above cv_threshold {cv_threshold} (brief §4.4)",
            [f"metrics.{name}.cv"],
        )
    return metrics, by_group, notes.to_list()


def cv_values(metrics: Mapping[str, Any], cv_threshold: float) -> dict[str, Any]:
    """The input of WP-5.2's `cv` check (results-format §9; this module does not implement checks):
    `{"threshold", "ttft_s", "decode_tps", "above": [names]}`. A CV is above when it is strictly
    greater than the threshold; a `null` CV is never above."""
    out: dict[str, Any] = {"threshold": cv_threshold, "above": []}
    for name in ("ttft_s", "decode_tps"):
        value = (metrics.get(name) or {}).get("cv")
        out[name] = value
        if value is not None and value > cv_threshold:
            out["above"].append(name)
    return out


# --------------------------------------------------------------------------------------------------
# Nominal bytes per decoded token (results-format §8.3)
# --------------------------------------------------------------------------------------------------

#: Bytes per element of the unquantized storage formats: IEEE 754 binary32 / binary16 and bfloat16
#: (16 bits). Definitions of the formats, not measurements.
_PLAIN_BYTES = {"f32": 4, "f16": 2, "bf16": 2}
#: Block-quantized int8 formats whose block is `group_size` int8 values plus one scale. Q8_0 is 32
#: int8 + one f16 scale = 34 bytes (`LC:ggml/src/ggml-common.h:251-255`, phase0/engine-facts.md §5);
#: TinyLlama.c stores the same blocks with an f32 scale (`scale_storage_dtype`, ADR-010). Group size
#: and scale dtype are read from the artifact, never assumed.
_GROUPED_INT8 = ("q8_0",)
_FACTS = (
    "layers",
    "hidden",
    "heads",
    "kv_heads",
    "head_dim",
    "intermediate",
    "vocab",
    "tied_embeddings",
)


def _fact_value(facts: Mapping[str, Any], name: str) -> tuple[Any, str | None]:
    entry = facts.get(name)
    if entry is None:
        return None, f"model fact {name} is missing"
    value = entry.get("value") if isinstance(entry, Mapping) else getattr(entry, "value", None)
    source = entry.get("source") if isinstance(entry, Mapping) else getattr(entry, "source", None)
    if value is None:
        return None, f"model fact {name} is null"
    if not isinstance(source, str) or not source.strip():
        return None, f"model fact {name} has no source"
    return value, None


def _element_bytes(fmt: str | None, checkpoint: Mapping[str, Any]) -> tuple[Fraction | None, str]:
    if fmt in _PLAIN_BYTES:
        return Fraction(_PLAIN_BYTES[fmt]), ""
    if fmt in _GROUPED_INT8:
        group = checkpoint.get("group_size")
        scale = checkpoint.get("scale_storage_dtype") or checkpoint.get("scale_dtype")
        if not isinstance(group, int) or isinstance(group, bool) or group < 1:
            return None, f"{fmt}: checkpoint.group_size is not known"
        if scale not in _PLAIN_BYTES:
            return None, f"{fmt}: scale dtype {scale!r} is not known"
        return Fraction(group + _PLAIN_BYTES[scale], group), ""
    return None, f"bytes per element of format {fmt!r} are not known (no sourced rule)"


def nominal_bytes_per_token(
    model_facts: Mapping[str, Any],
    checkpoint: Mapping[str, Any] | None,
    kv_dtype: str | None,
    prompt_tokens: int,
    output_tokens: int,
) -> tuple[int | None, str | None]:
    """Streamed weight bytes + KV bytes at the mean decode position (results-format §8.3; ADR-037).

    Weights: the seven matrices of every layer (q, k, v, o, gate, up, down) in `weight_format` plus
    the LM head (`vocab × hidden`; the embedding table when tied) in `lm_head_format`
    (`embedding_format` when tied). Norm vectors are not counted (their storage dtype is not
    recorded per artifact; 0.013% of the 8B Q8_0 total) and the input embedding is a row gather,
    not a stream. KV: `2 · layers · kv_heads · head_dim · bytes(kv_dtype)` per position, times the
    mean context length of the decode steps, `prompt_tokens + output_tokens / 2` (decode step `i`
    reads `prompt_tokens + i` positions, `i = 1 … N−1`). Returns `(None, reason)` when a fact, a
    format or `kv_dtype` is unknown, and for `output_tokens = 1` (no decode step).
    """
    if output_tokens <= 1:
        return None, "output_tokens = 1: no decode step"
    values: dict[str, Any] = {}
    for name in _FACTS:
        value, reason = _fact_value(model_facts, name)
        if reason:
            return None, reason
        values[name] = value
    if checkpoint is None:
        return None, "checkpoint formats are not known"
    weight, why = _element_bytes(checkpoint.get("weight_format"), checkpoint)
    if weight is None:
        return None, f"weight_format {why}"
    head_name = "embedding_format" if values["tied_embeddings"] else "lm_head_format"
    head, why = _element_bytes(checkpoint.get(head_name), checkpoint)
    if head is None:
        return None, f"{head_name} {why}"
    if kv_dtype not in _PLAIN_BYTES:
        return None, f"kv_dtype {kv_dtype!r} is not known"
    hidden, layers = values["hidden"], values["layers"]
    q_dim = values["heads"] * values["head_dim"]
    kv_dim = values["kv_heads"] * values["head_dim"]
    per_layer = 2 * hidden * q_dim + 2 * hidden * kv_dim + 3 * hidden * values["intermediate"]
    weights = per_layer * layers * weight + values["vocab"] * hidden * head
    kv_per_position = 2 * layers * kv_dim * _PLAIN_BYTES[kv_dtype]
    kv = kv_per_position * (prompt_tokens + Fraction(output_tokens, 2))
    return round(weights + kv), None


# --------------------------------------------------------------------------------------------------
# Per phase (results-format §8.3)
# --------------------------------------------------------------------------------------------------

#: Fields from the `compute` perf group.
COMPUTE_FIELDS = (
    "cycles",
    "ref_cycles",
    "instructions",
    "ipc",
    "ghz_effective",
    "amx_busy_cycles",
    "amx_busy_share",
    "llc_misses",
)
#: Fields from the `mem` perf group (load: no per-token fields).
MEM_WINDOW_FIELDS = (
    "ddr_read_bytes",
    "ddr_write_bytes",
    "hbm_read_bytes",
    "hbm_write_bytes",
    "ddr_read_gbps",
    "ddr_write_gbps",
    "hbm_read_gbps",
    "hbm_write_gbps",
    "upi_rx_bytes",
    "upi_tx_bytes",
    "roofline_fraction",
)
MEM_TOKEN_FIELDS = (
    "bytes_read_per_token",
    "nominal_bytes_per_token",
    "bytes_ratio",
    "upi_bytes_per_token",
)
#: Fields from the powercap series.
POWER_FIELDS = ("energy_pkg_j", "energy_dram_j", "power_pkg_w", "power_dram_w")
TOKEN_ENERGY = {
    "prefill": ("j_per_prompt_token", "j_per_prompt_token_net"),
    "decode": ("j_per_output_token", "j_per_output_token_net"),
}
#: perf event behind each count field (for warnings on fields derived from it).
_COUNT_FIELD = {
    "ddr_read_bytes": "ddr_cas_rd",
    "ddr_write_bytes": "ddr_cas_wr",
    "hbm_read_bytes": "hbm_cas_rd",
    "hbm_write_bytes": "hbm_cas_wr",
    "upi_rx_bytes": "upi_rx_flits",
    "upi_tx_bytes": "upi_tx_flits",
}
_RAW_TO_FIELD = {raw: name for name, raw in _COUNT_FIELD.items()}
_PERF_FIELDS = (*COMPUTE_FIELDS, *MEM_WINDOW_FIELDS)


def _phase_fields(phase: str) -> tuple[str, ...]:
    fields: tuple[str, ...] = ("duration_s", *COMPUTE_FIELDS, *MEM_WINDOW_FIELDS)
    if phase != "load":
        fields += MEM_TOKEN_FIELDS
    fields += POWER_FIELDS
    return fields + TOKEN_ENERGY.get(phase, ())


def _field_group(name: str) -> str | None:
    """The perf group that measures `name`; `None` for fields every request has."""
    if name in COMPUTE_FIELDS:
        return "compute"
    if name in MEM_WINDOW_FIELDS or name in MEM_TOKEN_FIELDS:
        return "mem" if name != "nominal_bytes_per_token" else None
    return None


def read_perf_series(path: str | Path) -> list[Interval]:
    """Read a results-format §7.6 `perf/<group>.csv.gz` into `markers.Interval`s (empty cell =
    `null`). Raises `OSError` / `ValueError` on an unreadable file."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        text = stream.read()
    reader = csv.DictReader(io.StringIO(text, newline=""))
    missing = [
        c
        for c in ("t_start_ns", "t_end_ns", "event", "value")
        if c not in (reader.fieldnames or [])
    ]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")

    def opt_int(text: str | None) -> int | None:
        return None if text in (None, "") else int(text)

    def opt_float(text: str | None) -> float | None:
        return None if text in (None, "") else float(text)

    return [
        Interval(
            t_start_ns=int(row["t_start_ns"]),
            t_end_ns=int(row["t_end_ns"]),
            socket=opt_int(row.get("socket")),
            event=row["event"],
            value=opt_float(row.get("value")),
            running_pct=opt_float(row.get("running_pct")),
            request_index=opt_int(row.get("request_index")),
            raw_event=row.get("raw_event") or "",
            unit=row.get("unit") or "",
        )
        for row in reader
    ]


def _unavailable_events(perf: Mapping[str, Any] | None) -> dict[str, str]:
    """Normalized event → reason, from `summary.perf.events` (`PerfMonitor` summary)."""
    out: dict[str, str] = {}
    events = (perf or {}).get("events") or {}
    for group in events.values():
        for name, status in (group or {}).items():
            if isinstance(status, Mapping) and status.get("available") is False:
                out[name] = status.get("reason") or "not available"
    return out


def _factor(calibration: Mapping[str, Any], name: str) -> Any:
    entry = calibration.get(name)
    return entry.get("value") if isinstance(entry, Mapping) else entry


def _roofline(calibration: Mapping[str, Any], tier: str | None) -> float | None:
    """`calibration.roofline_gbps.value[tier]`: GB/s per socket of that tier (ADR-037 shape)."""
    value = _factor(calibration, "roofline_gbps")
    if not isinstance(value, Mapping) or tier is None:
        return None
    rate = value.get(tier)
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate <= 0:
        return None
    return float(rate)


@dataclass
class _Context:
    run_dir: Path
    calibration: Mapping[str, Any]
    sockets: list[int]
    tier: str | None
    placement_sockets: int | None
    perf_available: bool
    perf_reason: str
    perf_rows: list[Interval]
    unavailable: dict[str, str]
    load_groups: list[str]
    power: PowerSeries | None
    power_reason: str
    idle: PowerSeries | None
    idle_reason: str
    nominal: int | None
    nominal_reason: str | None
    notes: _Notes = field(default_factory=_Notes)


def _window_values(
    ctx: _Context,
    phase: str,
    window: Window,
    group: str | None,
    request: int | None,
    prompt_tokens: int | None,
    output_tokens: int | None,
) -> dict[str, Any]:
    """`{"per_socket": {socket: {field: value}}, "total": {field: value}}` of one window."""
    names = _phase_fields(phase)
    per = {s: {n: None for n in names} for s in ctx.sockets}
    total = {n: None for n in names}
    scopes = [*(("per_socket", s, per[s]) for s in ctx.sockets), ("total", None, total)]

    def path(scope: str, socket: int | None, name: str) -> str:
        where = "total" if scope == "total" else f"per_socket.{socket}"
        return f"phases.{phase}.{where}.{name}"

    def note(
        code: str, message: str, names_: Iterable[str], scope_filter: str | None = None
    ) -> None:
        paths = [
            path(sc, s, n)
            for sc, s, _ in scopes
            for n in names_
            if scope_filter is None or sc == scope_filter
        ]
        ctx.notes.add(code, message, paths, request)

    for _, _, values in scopes:
        values["duration_s"] = window.duration_s

    # perf
    if group in ("mem", "compute") or phase == "load":
        _perf_values(ctx, phase, window, group, request, per, total, path)

    # tokens of the phase
    tokens = None
    if phase == "prefill":
        tokens = prompt_tokens
    elif phase == "decode" and output_tokens is not None:
        tokens = output_tokens - 1
    per_token = [n for n in names if n in MEM_TOKEN_FIELDS or n in TOKEN_ENERGY.get(phase, ())]
    if phase != "load" and (tokens is None or tokens < 1):
        why = (
            "output_tokens = 1: no decode token"
            if phase == "decode"
            else "the phase has no token count"
        )
        note("not_applicable", why, per_token)
        tokens = None

    # memory per-token fields
    if phase != "load" and (group == "mem"):
        for sc, s, values in scopes:
            reads = (values["ddr_read_bytes"], values["hbm_read_bytes"])
            if tokens is not None:
                if None in reads:
                    ctx.notes.add(
                        "derived_missing",
                        "needs ddr_read_bytes and hbm_read_bytes",
                        [path(sc, s, "bytes_read_per_token")],
                        request,
                    )
                else:
                    values["bytes_read_per_token"] = (reads[0] + reads[1]) / tokens
                upi = (values["upi_rx_bytes"], values["upi_tx_bytes"])
                if None in upi:
                    ctx.notes.add(
                        "derived_missing",
                        "needs upi_rx_bytes and upi_tx_bytes",
                        [path(sc, s, "upi_bytes_per_token")],
                        request,
                    )
                else:
                    values["upi_bytes_per_token"] = (upi[0] + upi[1]) / tokens
    if phase == "decode" and tokens is not None:
        note(
            "not_applicable",
            "the nominal is a whole-model quantity; per socket it is not defined",
            ("nominal_bytes_per_token", "bytes_ratio"),
            "per_socket",
        )
        total["nominal_bytes_per_token"] = ctx.nominal
        if ctx.nominal is None:
            ctx.notes.add(
                "nominal_unknown",
                ctx.nominal_reason or "unknown",
                [
                    path("total", None, "nominal_bytes_per_token"),
                    path("total", None, "bytes_ratio"),
                ],
                request,
            )
        elif group == "mem" and total["bytes_read_per_token"] is not None:
            total["bytes_ratio"] = total["bytes_read_per_token"] / ctx.nominal
        elif group == "mem":
            ctx.notes.add(
                "derived_missing",
                "needs bytes_read_per_token",
                [path("total", None, "bytes_ratio")],
                request,
            )
    elif phase == "prefill":
        note(
            "not_applicable",
            "the nominal bytes per token are defined for decode only (ADR-037)",
            ("nominal_bytes_per_token", "bytes_ratio"),
        )

    # energy
    _power_values(ctx, phase, window, request, tokens, per, total, path)
    return {"per_socket": per, "total": total}


def _perf_values(
    ctx: _Context,
    phase: str,
    window: Window,
    group: str | None,
    request: int | None,
    per: dict[int, dict[str, Any]],
    total: dict[str, Any],
    path: Any,
) -> None:
    if not ctx.perf_available:
        return  # one perf_unavailable warning for the whole run (phase_metrics)
    rows = [r for r in ctx.perf_rows if r.request_index == request]
    measured_groups = ctx.load_groups if phase == "load" else [group]
    record = derive_window(
        window,
        rows,
        sockets=ctx.sockets,
        calibration=ctx.calibration,
        unavailable=ctx.unavailable,
        group=group if phase != "load" else "+".join(measured_groups) or None,
    )
    wanted = {n for n in _PERF_FIELDS if _field_group(n) in measured_groups}
    by_socket = {entry["socket"]: entry for entry in record["per_socket"]}
    for s, values in per.items():
        source = by_socket.get(s, {})
        for name in wanted:
            values[name] = source.get(name)
    for name in wanted:
        total[name] = record["total"].get(name)
    tier_rate = _roofline(ctx.calibration, ctx.tier)
    if "roofline_fraction" in wanted:
        read_field = f"{ctx.tier}_read_gbps" if ctx.tier in ("hbm", "ddr") else None
        scopes = [
            *((f"per_socket.{s}", per[s], 1) for s in per),
            ("total", total, ctx.placement_sockets),
        ]
        for where, values, count in scopes:
            target = f"phases.{phase}.{where}.roofline_fraction"
            achieved = values.get(read_field) if read_field else None
            if tier_rate is None:
                ctx.notes.add(
                    "calibration_missing",
                    f"calibration.roofline_gbps for tier {ctx.tier!r} is not known",
                    [target],
                    request,
                )
            elif read_field is None or count is None:
                ctx.notes.add(
                    "derived_missing",
                    "placement tier or socket count is not known",
                    [target],
                    request,
                )
            elif achieved is None:
                ctx.notes.add("derived_missing", f"needs {read_field}", [target], request)
            else:
                values["roofline_fraction"] = achieved / (tier_rate * count)
    for item in record["warnings"]:
        fields = []
        for name in item["fields"]:
            parts = name.split(".")
            last = _RAW_TO_FIELD.get(parts[-1], parts[-1])
            if last in wanted:
                fields.append(f"phases.{phase}.{'.'.join(parts[:-1] + [last])}")
            elif parts[-1] == "per_socket":
                fields.append(f"phases.{phase}.per_socket")
        if fields:
            ctx.notes.add(item["code"], item["message"], fields, request)
    if phase == "load":
        missing = [n for n in _PERF_FIELDS if n not in wanted]
        if missing:
            label = ", ".join(measured_groups) or "no"
            ctx.notes.add(
                "not_measured",
                f"the load window is counted by the {label} perf group only (ADR-032)",
                [
                    f"phases.load.{w}.{n}"
                    for w in (*(f"per_socket.{s}" for s in per), "total")
                    for n in missing
                ],
            )


def _power_values(
    ctx: _Context,
    phase: str,
    window: Window,
    request: int | None,
    tokens: int | None,
    per: dict[int, dict[str, Any]],
    total: dict[str, Any],
    path: Any,
) -> None:
    """powercap energy of one window per socket and in total (ADR-033 window arithmetic)."""
    if ctx.power is None:
        return  # one rapl_unavailable warning for the whole run (_run_level_notes)
    names = TOKEN_ENERGY.get(phase, ())
    per_token = bool(names) and tokens is not None
    duration = window.duration_s
    empty = duration <= 0
    sums: dict[str, float | None] = {"pkg": 0.0, "dram": 0.0, "pkg_net": 0.0, "dram_net": 0.0}
    for s, values in per.items():
        got: dict[str, float | None] = {}
        for key, domain in (("pkg", "package"), ("dram", "dram")):
            result = ctx.power.window_power(
                s, domain, window.start_ns, window.end_ns, idle=ctx.idle if per_token else None
            )
            got[key], got[f"{key}_net"] = result.energy_j, result.energy_net_j
            values[f"energy_{key}_j"] = result.energy_j
            values[f"power_{key}_w"] = result.avg_w
            if result.energy_j is None:
                explained = [f"energy_{key}_j", f"power_{key}_w", *(names if per_token else ())]
                ctx.notes.add(
                    "not_applicable" if empty else "rapl_unavailable",
                    f"{domain}: {result.reason}",
                    [path("per_socket", s, n) for n in explained],
                    request,
                )
            elif per_token and result.energy_net_j is None:
                ctx.notes.add(
                    "idle_baseline_unavailable",
                    f"{domain}: {result.net_reason or ctx.idle_reason}",
                    [path("per_socket", s, names[1])],
                    request,
                )
        if per_token:
            values[names[0]] = _sum_per(got["pkg"], got["dram"], tokens)
            values[names[1]] = _sum_per(got["pkg_net"], got["dram_net"], tokens)
        for key, current in sums.items():
            sums[key] = None if current is None or got[key] is None else current + got[key]
    if not per:
        sums = dict.fromkeys(sums)
    for key in ("pkg", "dram"):
        energy = sums[key]
        total[f"energy_{key}_j"] = energy
        total[f"power_{key}_w"] = None if energy is None or empty else energy / duration
    if per_token:
        total[names[0]] = _sum_per(sums["pkg"], sums["dram"], tokens)
        total[names[1]] = _sum_per(sums["pkg_net"], sums["dram_net"], tokens)
    missing = [n for n in (*POWER_FIELDS, *(names if per_token else ())) if total[n] is None]
    if missing:
        why = (
            "the window is empty (zero length)"
            if empty
            else "needs the package and DRAM values of every socket"
        )
        ctx.notes.add(
            "not_applicable" if empty else "derived_missing",
            why,
            [path("total", None, n) for n in missing],
            request,
        )


def _sum_per(a: float | None, b: float | None, tokens: int | None) -> float | None:
    return None if a is None or b is None or not tokens else (a + b) / tokens


def exact_sum(values: Iterable[float | None]) -> int | float | None:
    """Sum of the non-null counts, exact for integers (a `mean × n` of a Stat is not: it rounds
    above 2**53); `None` when there is no value. Integral floats are counted as integers."""
    total: int | float = 0
    seen = False
    for value in values:
        if value is None:
            continue
        seen = True
        total += int(value) if isinstance(value, float) and value.is_integer() else value
    return total if seen else None


def _stats_of(
    samples: list[tuple[str | None, dict[str, Any]]], phase: str, sockets: list[int]
) -> dict[str, Any]:
    """Per-request window values → Stats, each field over the requests whose group measures it."""
    names = _phase_fields(phase)

    def pick(values_of: Any, name: str) -> list[Any]:
        group = _field_group(name)
        return [values_of(v).get(name) for g, v in samples if group is None or g == group]

    per_socket = []
    for s in sockets:
        entry: dict[str, Any] = {"socket": s}
        for name in names:
            entry[name] = stat(pick(lambda v, s=s: v["per_socket"][s], name))
        per_socket.append(entry)
    total = {name: stat(pick(lambda v: v["total"], name)) for name in names}
    return {"per_socket": per_socket, "total": total}


def phase_metrics(
    run_dir: str | Path,
    records: Sequence[Mapping[str, Any]],
    *,
    calibration: Mapping[str, Any],
    model_facts: Mapping[str, Any] | None = None,
    checkpoint: Mapping[str, Any] | None = None,
    kv_dtype: str | None = None,
    placement: Mapping[str, Any] | None = None,
    sockets: Sequence[int] | None = None,
    perf: Mapping[str, Any] | None = None,
    idle_dir: str | Path | None = None,
    windows: PhaseWindows | None = None,
    amx_totals: dict[str, int | float | None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """results-format §8.3 `phases` and its warnings. Inputs: see `compute_summary_metrics`.
    `amx_totals`, when given, is filled with `{"prefill": …, "decode": …}`: the exact sum of the
    per-request `total.amx_busy_cycles` (see `exact_sum`), `None` where no request measured it."""
    root = Path(run_dir)
    notes = _Notes()
    phases_windows = windows if windows is not None else load_phase_windows(root)
    notes.extend(phases_windows.warnings)

    perf_available, perf_reason, rows, load_groups = _perf_inputs(root, perf, notes)
    power, power_reason = _power_series(root / "power.csv.gz", "power.csv.gz")
    idle, idle_reason = (None, "no idle baseline directory was given (campaign idle/)")
    if idle_dir is not None:
        idle, idle_reason = _power_series(Path(idle_dir) / "power.csv.gz", "idle power.csv.gz")
    socket_list = (
        sorted(set(sockets))
        if sockets
        else sorted(
            {r.socket for r in rows if r.socket is not None} | set(power.sockets() if power else [])
        )
    )
    measured = _measured(records)
    shape = measured[0] if measured else (records[0] if records else {})
    prompt = _int_or_none(shape.get("prompt_tokens"))
    output = len(shape["token_ids"]) if isinstance(shape.get("token_ids"), list) else None
    nominal, nominal_reason = (None, "no measured request to take the shape from")
    if prompt is not None and output is not None:
        nominal, nominal_reason = nominal_bytes_per_token(
            model_facts or {}, checkpoint, kv_dtype, prompt, output
        )
    ctx = _Context(
        run_dir=root,
        calibration=calibration,
        sockets=socket_list,
        tier=(placement or {}).get("tier"),
        placement_sockets=_int_or_none((placement or {}).get("sockets")),
        perf_available=perf_available,
        perf_reason=perf_reason,
        perf_rows=rows,
        unavailable=_unavailable_events(perf),
        load_groups=load_groups,
        power=power,
        power_reason=power_reason,
        idle=idle,
        idle_reason=idle_reason,
        nominal=nominal,
        nominal_reason=nominal_reason,
        notes=notes,
    )
    if not socket_list:
        notes.add(
            "perf_no_data", "no socket to report (no topology, no perf or power rows)", ["phases"]
        )

    out: dict[str, Any] = {}
    load = phases_windows.load
    if load is None:
        out["load"] = None
        notes.add("window_missing", "no load window (markers)", ["phases.load"])
    else:
        values = _window_values(ctx, "load", load, None, None, None, None)
        out["load"] = {
            "per_socket": [{"socket": s, **values["per_socket"][s]} for s in socket_list],
            "total": values["total"],
        }
    for phase in ("prefill", "decode"):
        samples = []
        for record in measured:
            index = _int_or_none(record.get("request_index"))
            window = phases_windows.of_request(index).get(phase) if index is not None else None
            if window is None:
                notes.add(
                    "window_missing",
                    f"no {phase} window in markers.jsonl",
                    [f"phases.{phase}"],
                    index,
                )
                continue
            tokens = record.get("token_ids")
            samples.append(
                (
                    record.get("perf_group"),
                    _window_values(
                        ctx,
                        phase,
                        window,
                        record.get("perf_group"),
                        index,
                        _int_or_none(record.get("prompt_tokens")),
                        len(tokens) if isinstance(tokens, list) else None,
                    ),
                )
            )
        out[phase] = _stats_of(samples, phase, socket_list)
        if amx_totals is not None:
            amx_totals[phase] = exact_sum(
                v["total"].get("amx_busy_cycles") for g, v in samples if g == "compute"
            )
        groups = {g for g, _ in samples}
        for group in ("mem", "compute"):
            if ctx.perf_available and group not in groups:
                names = [n for n in _phase_fields(phase) if _field_group(n) == group]
                notes.add(
                    "not_measured",
                    f"no measured request ran the {group} perf group",
                    [f"phases.{phase}.total.{n}" for n in names],
                )
    _run_level_notes(ctx, out)
    return out, notes.to_list()


def _run_level_notes(ctx: _Context, out: Mapping[str, Any]) -> None:
    phases = [p for p in ("load", "prefill", "decode") if out.get(p) is not None]
    wheres = [*(f"per_socket.{s}" for s in ctx.sockets), "total"]
    if not ctx.perf_available:
        ctx.notes.add(
            "perf_unavailable",
            ctx.perf_reason,
            [
                f"phases.{p}.{w}.{n}"
                for p in phases
                for w in wheres
                for n in (
                    *_PERF_FIELDS,
                    "bytes_read_per_token",
                    "bytes_ratio",
                    "upi_bytes_per_token",
                )
                if n in _phase_fields(p)
            ],
        )
    if ctx.power is None:
        ctx.notes.add(
            "rapl_unavailable",
            ctx.power_reason,
            [
                f"phases.{p}.{w}.{n}"
                for p in phases
                for w in wheres
                for n in (*POWER_FIELDS, *TOKEN_ENERGY.get(p, ()))
            ],
        )


def _perf_inputs(
    root: Path, perf: Mapping[str, Any] | None, notes: _Notes
) -> tuple[bool, str, list[Interval], list[str]]:
    """(available, reason, rows of both groups, groups with load-session rows)."""
    if perf is not None and perf.get("available") is False:
        return False, f"perf unavailable: {perf.get('reason') or 'no reason recorded'}", [], []
    rows: list[Interval] = []
    load_groups: list[str] = []
    found = False
    for group in ("mem", "compute"):
        path = root / "perf" / f"{group}.csv.gz"
        if not path.exists():
            continue
        found = True
        try:
            series = read_perf_series(path)
        except (OSError, ValueError, KeyError) as exc:
            notes.add("perf_series_unreadable", f"perf/{path.name}: {exc}", ["phases"])
            continue
        rows.extend(series)
        if any(r.request_index is None for r in series):
            load_groups.append(group)
    if not found:
        return False, "no perf series in perf/ (perf was not collected)", [], []
    return True, "", rows, load_groups


def _power_series(path: Path, label: str) -> tuple[PowerSeries | None, str]:
    if not path.exists():
        return None, f"no {label} ({path.name} was not written: RAPL unavailable or not sampled)"
    try:
        return PowerSeries.from_csv_gz(path), ""
    except (OSError, ValueError, KeyError) as exc:
        return None, f"{label} unreadable: {exc}"


# --------------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------------


@dataclass
class MetricsResult:
    """Everything WP-5.1 computes for one run. `requests_metrics` goes into each `requests.jsonl`
    line as `metrics` (keyed by `request_index`); the rest into `summary.json` (`to_summary`)."""

    requests_metrics: dict[int, dict[str, Any]]
    metrics: dict[str, Any]
    metrics_by_perf_group: dict[str, Any]
    phases: dict[str, Any]
    parameters: dict[str, int]
    load_s: float | None
    cv: dict[str, Any]
    warnings: list[dict[str, Any]]
    #: Exact per-phase sum of `amx_busy_cycles` over the measured requests that measured it
    #: (`None`: no request did). Not part of `summary.json`; the input of WP-5.2's AMX check.
    amx_busy_cycles: dict[str, int | float | None] = field(
        default_factory=lambda: {"prefill": None, "decode": None}
    )

    def to_summary(self) -> dict[str, Any]:
        """The `summary.json` fields this module owns (results-format §7.5). `warnings` are to be
        appended to `summary.warnings`; `cv` is the input of WP-5.2's `cv` check."""
        return {
            "parameters": self.parameters,
            "load_s": self.load_s,
            "metrics": self.metrics,
            "metrics_by_perf_group": self.metrics_by_perf_group,
            "phases": self.phases,
        }


def compute_summary_metrics(
    run_dir: str | Path,
    protocol: Any,
    model_facts: Mapping[str, Any] | None,
    calibration: Mapping[str, Any],
    idle_dir: str | Path | None = None,
    *,
    checkpoint: Mapping[str, Any] | None = None,
    kv_dtype: str | None = None,
    placement: Mapping[str, Any] | None = None,
    sockets: Sequence[int] | None = None,
    perf: Mapping[str, Any] | None = None,
    parameters: MetricParameters | None = None,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> MetricsResult:
    """All WP-5.1 metrics of one finished run directory. Reads `requests.jsonl`, `markers.jsonl`,
    `clock.json`, `perf/{mem,compute}.csv.gz`, `power.csv.gz` and `<idle_dir>/power.csv.gz`; writes
    nothing.

    - `protocol`: `bench.config.Protocol` or the `run.yaml` `protocol` mapping (`cv_threshold`).
    - `model_facts`: `run.yaml` `model.architecture` (`{name: {value, source}}`) or
      `ModelConfig.architecture` (`Fact`s).
    - `calibration`: `run.yaml` `calibration` (`{name: {value, source}}`); `roofline_gbps.value` is
      `{tier: GB/s per socket}` (ADR-037). Unknown factors give `null` + `calibration_missing`.
    - `idle_dir`: the campaign's `idle/` directory (its `power.csv.gz`); `None` → `_net` fields
      null.
    - `checkpoint`: `run.yaml` `checkpoint`; `kv_dtype`: `run.yaml` `engine.kv_dtype`.
    - `placement`: `run.yaml` `placement` (`tier`, `sockets`) for `roofline_fraction`.
    - `sockets`: the node's sockets (`Topology.sockets`); `None` → sockets seen in the series.
    - `perf`: `summary["perf"]` from `PerfMonitor` (`available`, `reason`, `events`); `None` →
      perf is available iff `perf/mem.csv.gz` or `perf/compute.csv.gz` exists.
    - `records`: the parsed `requests.jsonl` lines, if the caller has them already.
    """
    root = Path(run_dir)
    params = parameters or MetricParameters()
    if records is None:
        records = read_jsonl(root / REQUESTS_FILE)
    per_request, request_notes = requests_metrics(records, params)
    threshold = _cv_threshold(protocol)
    metrics, by_group, aggregate_notes = aggregate(records, per_request, threshold)
    windows = load_phase_windows(root)
    amx_totals: dict[str, int | float | None] = {}
    phases, phase_notes = phase_metrics(
        root,
        records,
        calibration=calibration,
        model_facts=model_facts,
        checkpoint=checkpoint,
        kv_dtype=kv_dtype,
        placement=placement,
        sockets=sockets,
        perf=perf,
        idle_dir=idle_dir,
        windows=windows,
        amx_totals=amx_totals,
    )
    load = windows.load
    return MetricsResult(
        requests_metrics=per_request,
        metrics=metrics,
        metrics_by_perf_group=by_group,
        phases=phases,
        parameters=params.to_dict(),
        load_s=load.duration_s if load is not None else None,
        cv=cv_values(metrics, threshold),
        warnings=[*request_notes, *aggregate_notes, *phase_notes],
        amx_busy_cycles={p: amx_totals.get(p) for p in ("prefill", "decode")},
    )


def inputs_from_run_yaml(run_yaml: Mapping[str, Any]) -> dict[str, Any]:
    """The keyword arguments of `compute_summary_metrics` that a run's `run.yaml` holds:
    `protocol`, `model_facts`, `calibration`, `checkpoint`, `kv_dtype`, `placement`, `sockets`."""
    topology = run_yaml.get("topology") or {}
    sockets = [s.get("socket") for s in topology.get("sockets") or [] if isinstance(s, Mapping)]
    return {
        "protocol": run_yaml.get("protocol") or {},
        "model_facts": (run_yaml.get("model") or {}).get("architecture") or {},
        "calibration": run_yaml.get("calibration") or {},
        "checkpoint": run_yaml.get("checkpoint"),
        "kv_dtype": (run_yaml.get("engine") or {}).get("kv_dtype"),
        "placement": run_yaml.get("placement"),
        "sockets": [s for s in sockets if isinstance(s, int)] or None,
    }
