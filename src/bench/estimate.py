"""Capacity and cost estimator for the planner (WP-2.2; ADR-017, ADR-024).

Everything here is a pure function over config objects, except `load_node_profile`, which reads
`configs/nodes/<key>.yaml`. Nothing is guessed: an unknown input gives `None` and a warning that
names the reason (brief §12 rule 1). Every constant carries its source or the label "assumption".

Citation shorthand: **P0** = `docs/refactor/phase0/workloads-capacity-cost.md`; **X8** / **X70** =
`TL@6647545:docs/results/xengine-{8b,70b}.md` (line numbers as cited in P0); **ADR-n** =
`docs/refactor/DECISIONS.md`.

The wall-clock model is P0 §5 and its band is "upper-ish estimate, +-35%" (`ESTIMATE_BAND`). It is
an estimate from prior-art rates, never a measurement; the pilot's measured loads and rates replace
it. Local runs prove function, never performance.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .config import (
    REPO_ROOT,
    Artifact,
    CampaignConfig,
    Cell,
    EngineConfig,
    ModelConfig,
    PlacementConfig,
    Protocol,
    expand_campaign,
    load_engine,
    load_model,
    load_placement,
)
from .topology import Topology

log = logging.getLogger(__name__)

GIB = 1024**3
GB = 1e9

#: P0 §5: "Treat every total below as an upper-ish estimate, +-35%".
ESTIMATE_BAND = 0.35
ESTIMATE_LABEL = f"estimate (±{round(ESTIMATE_BAND * 100)}%)"

DEFAULT_NODE_PROFILE = "xeon-max-9480-2s"

# --- capacity constants (ADR-017) -----------------------------------------------------------------

#: ADR-017 / P0 §4: workspace = max(2 GiB, 8% of resident weights). Assumption calibrated on the 70B
#: RSS figures X70:38 and X70:65.
WORKSPACE_MIN_BYTES = 2 * GIB
WORKSPACE_FRACTION = 0.08
#: TinyLlama.c Q8 keeps a packed (AMX) copy of the layer weights next to the file bytes:
#: about 1.06 x layer weights (X70:143: 83.0 GB per socket strict HBM vs 43.25 GB without the copy).
TL_Q8_PACKED_COPY_FACTOR = 1.06
#: TinyLlama.c plans each tier by itself (ADR-051). Its HBM budget per socket is 56 GiB in both node
#: modes: the Quadrant default, and four times 7/8 of a 16 GiB node on SNC4
#: (`TinyLlama.c@4339eb0:docs/configuration.md`, LLAMA_HBM_BUDGET_GIB).
TL_HBM_BUDGET_GIB = 56.0
#: The part of the packed copies that must be in HBM, by `hybrid_packed`: all of it, or what is left
#: at the largest DDR share (`TinyLlama.c@4339eb0:src/model/tp.c`, MAX_DDR_PPM).
TL_PACKED_HBM_SHARE = {"hbm": 1.0, "split": 0.1}
#: llama.cpp Q8_0 resident = file x 8.91/7.97 = x1.118 (AMX repack buffer 8.91 GB for 7.97 GB of
#: streamed weights; X8:233, interpretation).
LLAMACPP_Q8_RESIDENT_FACTOR = 8.91 / 7.97
#: llama.cpp Q8_0 reads 1.094 x the nominal bytes per decoded token (X8 table 8.72/7.97).
LLAMACPP_Q8_STREAM_FACTOR = 8.72 / 7.97

# Bytes per element of a storage format. q8_0 = 32 int8 + one f16 scale per block = 34/32.
_FORMAT_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32}
_KV_BYTES = {"f32": 4, "f16": 2, "bf16": 2}
#: P0 §4 / BRIEF §2.2: the engine-native KV dtype, used only by `kv_policy="native"`.
NATIVE_KV_DTYPE = {"tinyllama": "f32", "llamacpp": "f16", "vllm": "bf16"}
KV_POLICIES = ("config", "native")

# --- wall-clock constants (P0 §5) -----------------------------------------------------------------

#: Fraction of the roofline reached in decode, measured 8B Q8, X8 §2 table (lines 212-226).
#: Key: (family, tier, sockets). vLLM HBM = the patched `vllm-hbm`, DDR = stock.
DECODE_EFFICIENCY: dict[tuple[str, str, int], float] = {
    ("tinyllama", "hbm", 1): 0.73,
    ("tinyllama", "hbm", 2): 0.64,
    ("tinyllama", "ddr", 1): 0.89,
    ("tinyllama", "ddr", 2): 0.81,
    ("llamacpp", "hbm", 1): 0.64,
    ("llamacpp", "hbm", 2): 0.19,
    ("llamacpp", "ddr", 1): 0.84,
    ("llamacpp", "ddr", 2): 0.49,
    ("vllm", "hbm", 1): 0.58,
    ("vllm", "hbm", 2): 0.42,
    ("vllm", "ddr", 1): 0.76,
    ("vllm", "ddr", 2): 0.61,
}
#: TTFT in seconds at 2048 and 8192 prompt tokens, 8B Q8 / W8A8, X8 §1 (lines 147-165).
TTFT_8B: dict[tuple[str, str, int], tuple[float, float]] = {
    ("tinyllama", "hbm", 1): (2.258, 14.75),
    ("tinyllama", "ddr", 1): (2.526, 15.91),
    ("tinyllama", "hbm", 2): (1.366, 8.10),
    ("tinyllama", "ddr", 2): (1.494, 8.80),
    ("llamacpp", "hbm", 1): (4.562, 29.82),
    ("llamacpp", "ddr", 1): (4.599, 29.93),
    ("llamacpp", "hbm", 2): (3.814, 21.45),
    ("llamacpp", "ddr", 2): (3.189, 17.92),
    ("vllm", "hbm", 1): (0.618, 2.73),
    ("vllm", "ddr", 1): (0.740, 3.13),
    ("vllm", "hbm", 2): (0.369, 1.38),
    ("vllm", "ddr", 2): (0.456, 1.68),
}
_TTFT_POINTS = (2048, 8192)
#: FP32 / Q8 prefill-rate ratio from 70B DDR-2S 547-token requests (X70:29-34 FP32 TTFT 13.625 s and
#: 22.704 s; X70:46-47 Q8 TTFT 2.689 s and 5.928 s). TinyLlama.c 0.20, llama.cpp 0.26.
FP32_PREFILL_RATIO: dict[str, float] = {
    "tinyllama": 2.689 / 13.625,
    "llamacpp": 5.928 / 22.704,
}
#: vLLM FP32 70B: 547 tokens in 10.018 s (X70); its Q8-class 70B rate is not measured, so it is
#: derived from the 8B vLLM 2S DDR rate (4491 tok/s at 2048, P0 §5) divided by the 70B/8B
#: layer-parameter ratio (assumption).
VLLM_FP32_70B_TOKENS_PER_S = 547 / 10.018
VLLM_Q8_8B_2S_DDR_TOKENS_PER_S = 4491.0
#: Load = 3 s per GiB of checkpoint + a fixed start-up (20 s; 60 s for vLLM). Assumption: upper
#: bound
#: from X70:138 (70B Q8 job 5929406, 6 min 1 s in total). No load time is recorded in X8/X70.
LOAD_SECONDS_PER_GIB = 3.0
STARTUP_SECONDS = {"tinyllama": 20.0, "llamacpp": 20.0, "vllm": 60.0}
#: The 30 s that P0 `cell_s` adds per cell is the prewarm (BRIEF §3, CFG:110); here it is the
#: protocol's `prewarm_seconds` (ADR-013).

RATE_SOURCES: dict[str, str] = {
    "decode_efficiency": "X8 §2 table (8B Q8 decode, fraction of roofline); P0 §5",
    "roofline": "node profile (hw-bench triad); P0 §5",
    "prefill": "fit a*n + b*n^2 to X8 §1 TTFT at 2048/8192 tokens (8B Q8); scaled by layer params "
    "(a) and layers*hidden (b); FP32 divides a by the X70 FP32/Q8 prefill ratio; P0 §5",
    "load": "assumption: 3 s/GiB + 20 s (60 s vLLM), upper bound from X70:138; P0 §5",
    "prewarm": "protocol.prewarm_seconds (ADR-013)",
    "requests": "protocol.warmup_requests + measured_requests (ADR-016)",
    "kv": "ADR-009 KV dtype of the engine config; P0 §2",
    "capacity": "ADR-017; P0 §4",
}


class EstimateError(ValueError):
    """The planner refuses the input (a campaign with the `fake` engine, a bad node profile)."""


# --- node profile and budgets (ADR-017, ADR-024) --------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProfileValue:
    value: float | None
    label: str
    source: str


@dataclass(frozen=True, slots=True)
class NodeProfile:
    """A planning profile (`configs/nodes/<key>.yaml`). Every number has a label and a source."""

    key: str
    sockets: ProfileValue
    cores_per_socket: ProfileValue
    hbm_nominal_gb_per_socket: ProfileValue
    hbm_usable_gib_per_socket: ProfileValue
    ddr_nominal_gib_per_socket: ProfileValue
    ddr_usable_gib_per_socket: ProfileValue
    hbm_bandwidth_gb_s_per_socket: ProfileValue
    ddr_bandwidth_gb_s_per_socket: ProfileValue
    source_path: Path
    warnings: tuple[str, ...]


_PROFILE_FIELDS = (
    "sockets",
    "cores_per_socket",
    "hbm_nominal_gb_per_socket",
    "hbm_usable_gib_per_socket",
    "ddr_nominal_gib_per_socket",
    "ddr_usable_gib_per_socket",
    "hbm_bandwidth_gb_s_per_socket",
    "ddr_bandwidth_gb_s_per_socket",
)
_PROFILE_LABELS = ("brief", "measured", "derived", "assumption")


def node_profile_path(key: str, root: Path | None = None) -> Path:
    return (root or REPO_ROOT) / "configs" / "nodes" / f"{key}.yaml"


def load_node_profile(
    ref: str | Path = DEFAULT_NODE_PROFILE, root: Path | None = None
) -> NodeProfile:
    """Read a node profile by key or path. A value without a source, or a missing value, is `None`
    with a warning; a malformed file raises `EstimateError`."""
    is_path = isinstance(ref, Path) or "/" in ref or ref.endswith(".yaml")
    path = Path(ref) if is_path else node_profile_path(ref, root)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise EstimateError(f"{path}: cannot read the node profile: {exc.strerror or exc}") from exc
    except yaml.YAMLError as exc:
        raise EstimateError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("kind") != "node-profile":
        raise EstimateError(f"{path}: not a node profile (kind: node-profile expected)")
    warnings: list[str] = []
    values: dict[str, ProfileValue] = {}
    for name in _PROFILE_FIELDS:
        entry = raw.get(name)
        number = entry.get("value") if isinstance(entry, dict) else None
        label = entry.get("label") if isinstance(entry, dict) else None
        source = entry.get("source") if isinstance(entry, dict) else None
        if isinstance(number, bool) or not isinstance(number, (int, float)) or number <= 0:
            warnings.append(f"{name}: missing or not a positive number; value unknown")
            number = None
        if not isinstance(source, str) or not source.strip():
            warnings.append(f"{name}: no source; value ignored")
            number, source = None, "none"
        if label not in _PROFILE_LABELS:
            warnings.append(f"{name}: label must be one of {_PROFILE_LABELS}; value ignored")
            number, label = None, str(label)
        values[name] = ProfileValue(number, label, source)
    for text in warnings:
        log.warning("%s: %s", path, text)
    return NodeProfile(
        key=str(raw.get("key", path.stem)),
        source_path=path,
        warnings=tuple(warnings),
        **values,  # type: ignore[arg-type]
    )


@dataclass(frozen=True, slots=True)
class Budget:
    """Usable memory per socket for each tier; `None` = unknown (capacity cannot be judged)."""

    hbm_gib_per_socket: float | None
    ddr_gib_per_socket: float | None
    sockets: int | None
    source: str
    warnings: tuple[str, ...] = ()

    def tier_gib(self, tier: str) -> float | None:
        """Usable GiB per socket of `tier`; `hybrid` (HBM and DDR of the same socket at once) is the
        sum of both, `None` when either is unknown (no HBM: a Cache-mode node)."""
        if tier == "hybrid":
            if self.hbm_gib_per_socket is None or self.ddr_gib_per_socket is None:
                return None
            return self.hbm_gib_per_socket + self.ddr_gib_per_socket
        return self.hbm_gib_per_socket if tier == "hbm" else self.ddr_gib_per_socket


def budget_from_profile(profile: NodeProfile) -> Budget:
    sockets = profile.sockets.value
    return Budget(
        hbm_gib_per_socket=profile.hbm_usable_gib_per_socket.value,
        ddr_gib_per_socket=profile.ddr_usable_gib_per_socket.value,
        sockets=int(sockets) if sockets else None,
        source=f"node profile {profile.key} (planning only, ADR-024)",
        warnings=profile.warnings,
    )


def budget_from_topology(topology: Topology) -> Budget:
    """Budgets from the real machine (ADR-024: topology wins at run time): per socket, the summed
    `MemTotal` of its paired HBM nodes and of its CPU nodes; the smallest socket decides. A missing
    `MemTotal` or no HBM node gives `None` for that tier plus a warning."""
    warnings: list[str] = []
    hbm: list[float] = []
    ddr: list[float] = []
    for socket in topology.sockets:
        for kind, node_ids, out in (
            ("HBM", topology.memory_nodes_of_socket(socket), hbm),
            ("DDR", topology.cpu_nodes_of_socket(socket), ddr),
        ):
            if not node_ids:
                warnings.append(f"socket {socket}: no {kind} node discovered")
                continue
            sizes = [topology.node(n).mem_total_kib for n in node_ids]
            if any(size is None for size in sizes):
                warnings.append(f"socket {socket}: {kind} MemTotal unreadable")
                continue
            out.append(sum(s for s in sizes if s is not None) * 1024 / GIB)
    sockets = len(topology.sockets)
    return Budget(
        hbm_gib_per_socket=min(hbm) if hbm and len(hbm) == sockets else None,
        ddr_gib_per_socket=min(ddr) if ddr and len(ddr) == sockets else None,
        sockets=sockets or None,
        source=f"topology ({topology.source}) MemTotal",
        warnings=tuple(warnings),
    )


# --- architecture, bytes --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Arch:
    layers: int
    hidden: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    tied: bool
    max_positions: int


#: Reference architectures for the rate model (public config.json, P0 §1): the prefill fit is on
#: the 8B, the FP32 vLLM ratio uses the 70B. A test pins them to `configs/models/`.
REF_8B = Arch(32, 4096, 8, 128, 14336, 128256, False, 131072)
REF_70B = Arch(80, 8192, 8, 128, 28672, 128256, False, 131072)


def arch_of(model: ModelConfig, warnings: list[str]) -> Arch | None:
    """The architecture of a model config; `None` plus a warning if a fact is `null`."""
    names = {
        "layers": "layers",
        "hidden": "hidden",
        "kv_heads": "kv_heads",
        "head_dim": "head_dim",
        "intermediate": "intermediate",
        "vocab": "vocab",
        "tied": "tied_embeddings",
        "max_positions": "max_position_embeddings",
    }
    found: dict[str, Any] = {}
    for field_name, fact in names.items():
        value = model.fact(fact)
        if value is None:
            warnings.append(f"{model.key}: architecture fact {fact} is null; cannot estimate")
            return None
        found[field_name] = value
    return Arch(**found)


def layer_param_count(a: Arch) -> int:
    """Elements of the seven linear matrices of all layers (q, k, v, o, gate, up, down)."""
    kv = a.kv_heads * a.head_dim
    per_layer = 2 * a.hidden * a.hidden + 2 * a.hidden * kv + 3 * a.hidden * a.intermediate
    return per_layer * a.layers


def _out_channels(a: Arch) -> int:
    kv = a.kv_heads * a.head_dim
    return (a.hidden + kv + kv + a.hidden + a.intermediate + a.intermediate + a.hidden) * a.layers


def norm_param_count(a: Arch) -> int:
    return (2 * a.layers + 1) * a.hidden


def kv_bytes_per_token(a: Arch, kv_dtype: str) -> int:
    """`2 * layers * kv_heads * head_dim * bytes` (K and V; P0 §2)."""
    return 2 * a.layers * a.kv_heads * a.head_dim * _KV_BYTES[kv_dtype]


@dataclass(frozen=True, slots=True)
class WeightBytes:
    file_bytes: float  # the checkpoint on disk / in memory as loaded
    streamed_bytes: float  # read per decoded token (lm_head always streamed)
    resident_bytes: float  # weights resident in memory, with the engine's repack copy


def weight_bytes(
    a: Arch, family: str, artifact: Artifact, warnings: list[str], who: str
) -> WeightBytes | None:
    """File, streamed-per-token and resident bytes of one (engine, checkpoint) artifact (P0 §4).
    `None` plus a warning when a storage format is unknown."""
    layers = layer_param_count(a)
    emb = a.vocab * a.hidden
    head = 0 if a.tied else emb
    norms = 4.0 * norm_param_count(a)
    fmt = artifact.weight_format
    emb_bytes = _FORMAT_BYTES.get(artifact.embedding_format or "")
    head_fmt = (artifact.embedding_format if a.tied else artifact.lm_head_format) or ""
    head_bytes = _FORMAT_BYTES.get(head_fmt)
    if emb_bytes is None or head_bytes is None:
        warnings.append(
            f"{who}: embedding_format/lm_head_format {artifact.embedding_format!r}/"
            f"{artifact.lm_head_format!r} unknown; weights not estimated"
        )
        return None
    if fmt in ("f32", "q8_0"):
        layer_bytes = layers * _FORMAT_BYTES[fmt]
        stream_layers = layer_bytes
    elif fmt == "int8-w8a8-per-channel":
        # int8 layer linears + one f32 scale per output channel (assumption, P0 §1/§4).
        layer_bytes = layers * 1.0 + 4.0 * _out_channels(a)
        stream_layers = layer_bytes
    else:
        warnings.append(f"{who}: weight_format {fmt!r} unknown; weights not estimated")
        return None
    file_bytes = layer_bytes + emb * emb_bytes + head * head_bytes + norms
    streamed = stream_layers + emb * head_bytes + norms  # the logits matmul reads vocab*hidden
    resident = file_bytes
    if fmt == "q8_0" and family == "tinyllama":
        resident += TL_Q8_PACKED_COPY_FACTOR * _FORMAT_BYTES["q8_0"] * layers
    if fmt == "q8_0" and family == "llamacpp":
        resident *= LLAMACPP_Q8_RESIDENT_FACTOR
        streamed *= LLAMACPP_Q8_STREAM_FACTOR
    return WeightBytes(file_bytes, streamed, resident)


def workspace_bytes(resident_weights: float) -> float:
    return max(float(WORKSPACE_MIN_BYTES), WORKSPACE_FRACTION * resident_weights)


def kv_dtype_for(engine: EngineConfig, checkpoint: str, kv_policy: str = "config") -> str:
    """ADR-009 KV dtype from the engine config (`config`), or the engine-native dtype for every
    checkpoint (`native`, the Phase 0 table's convention)."""
    if kv_policy == "native":
        return NATIVE_KV_DTYPE[engine.family]
    if kv_policy != "config":
        raise ValueError(f"kv_policy must be one of {KV_POLICIES}, got {kv_policy!r}")
    return engine.kv_dtype(checkpoint)


# --- capacity -------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Capacity:
    """ADR-017 verdict for one cell. `fits` is `None` when an input is unknown (see `reason`)."""

    fits: bool | None
    tier: str
    sockets: int
    context_cap: int
    kv_dtype: str
    weights_gib: float | None  # resident, with the engine's repack copy
    kv_gib: float | None
    workspace_gib: float | None
    needed_gib: float | None  # total over all sockets
    needed_gib_per_socket: float | None
    budget_gib_per_socket: float | None
    max_context: int | None
    reason: str | None  # "capacity: ..." for a skip, a warning text when `fits` is None

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}


def _unknown(tier: str, sockets: int, cap: int, kv: str, why: str) -> Capacity:
    return Capacity(None, tier, sockets, cap, kv, None, None, None, None, None, None, None, why)


def _packed_hbm_need(
    a: Arch, engine: EngineConfig, checkpoint: str, placement: PlacementConfig, artifact: Artifact
) -> tuple[float, bool] | None:
    """What TinyLlama.c must hold in HBM when it plans both tiers with packed copies (ADR-051):
    (bytes over all sockets without the KV cache, whether every layer's KV must be there too).
    `None` when nothing is forced into HBM. `hbm` moves KV layers and the classifier to DDR before
    it refuses; `split` keeps both in HBM. The engine's work buffers (about 1 GiB) are left out, so
    this is a lower bound: it never skips a cell that the engine would run."""
    if engine.family != "tinyllama" or checkpoint != "q8" or artifact.weight_format != "q8_0":
        return None
    if placement.tier != "hybrid" or placement.hybrid_policy is not None:
        return None
    mode = engine.settings.get("hybrid_packed")
    if mode not in TL_PACKED_HBM_SHARE:
        return None
    packed = TL_Q8_PACKED_COPY_FACTOR * _FORMAT_BYTES["q8_0"] * layer_param_count(a)
    need = TL_PACKED_HBM_SHARE[mode] * packed
    if mode == "split" and not a.tied:
        need += a.vocab * a.hidden * _FORMAT_BYTES.get(artifact.lm_head_format or "", 0.0)
    return need, mode == "split"


def capacity(
    model: ModelConfig,
    engine: EngineConfig,
    checkpoint: str,
    placement: PlacementConfig,
    context_cap: int,
    budget: Budget,
    *,
    kv_policy: str = "config",
) -> Capacity:
    """Resident weights + KV at `context_cap` + workspace against the usable memory of the
    tier (per socket x sockets; TP and interleave both split evenly, P0 §4). Per socket for `*-2s`.
    A `hybrid` cell of TinyLlama.c must also fit its packed copies in HBM (`_packed_hbm_need`).
    Unknown inputs give `fits=None` with the reason, never a guess."""
    warnings: list[str] = []
    kv_dtype = kv_dtype_for(engine, checkpoint, kv_policy)
    arch = arch_of(model, warnings)
    if arch is None:
        return _unknown(placement.tier, placement.sockets, context_cap, kv_dtype, warnings[-1])
    wb = weight_bytes(
        arch,
        engine.family,
        model.artifact(checkpoint, engine.family),
        warnings,
        f"{model.key}/{checkpoint}/{engine.family}",
    )
    if wb is None:
        return _unknown(placement.tier, placement.sockets, context_cap, kv_dtype, warnings[-1])
    per_socket = budget.tier_gib(placement.tier)
    sockets = placement.sockets
    if per_socket is None:
        return _unknown(
            placement.tier,
            sockets,
            context_cap,
            kv_dtype,
            f"usable {placement.tier.upper()} per socket unknown ({budget.source}); "
            "capacity not verified",
        )
    if budget.sockets is not None and sockets > budget.sockets:
        return _unknown(
            placement.tier,
            sockets,
            context_cap,
            kv_dtype,
            f"placement needs {sockets} sockets, {budget.source} has {budget.sockets}",
        )
    kv_per_token = kv_bytes_per_token(arch, kv_dtype)
    workspace = workspace_bytes(wb.resident_bytes)
    kv = kv_per_token * context_cap
    needed = wb.resident_bytes + kv + workspace
    total_budget = per_socket * GIB * sockets
    free = total_budget - wb.resident_bytes - workspace
    max_ctx = 0 if free < 0 else min(arch.max_positions, int(free // kv_per_token) // 128 * 128)
    fits = needed <= total_budget and context_cap <= arch.max_positions
    reason = None
    if not fits:
        reason = (
            f"capacity: needs {needed / GIB / sockets:.1f} GiB per socket "
            f"(weights {wb.resident_bytes / GIB:.1f} + KV {kv / GIB:.1f} {kv_dtype} at "
            f"{context_cap} "
            f"+ workspace {workspace / GIB:.1f} GiB, {needed / GIB:.1f} GiB over {sockets} "
            f"socket{'s' if sockets > 1 else ''}), {placement.tier.upper()} budget "
            f"{per_socket:.1f} GiB per socket"
        )
    packed = _packed_hbm_need(
        arch, engine, checkpoint, placement, model.artifact(checkpoint, engine.family)
    )
    if packed is not None and budget.hbm_gib_per_socket is not None:
        fixed, kv_in_hbm = packed
        hbm = min(budget.hbm_gib_per_socket, TL_HBM_BUDGET_GIB)
        hbm_free = hbm * GIB * sockets - fixed
        if hbm_free < 0:
            max_ctx = 0
        elif kv_in_hbm:
            max_ctx = min(max_ctx, int(hbm_free // kv_per_token) // 128 * 128)
        hbm_need = fixed + (kv if kv_in_hbm else 0)
        if fits and hbm_need > hbm * GIB * sockets:
            fits = False
            reason = (
                f"capacity: TinyLlama.c needs {hbm_need / GIB / sockets:.1f} GiB of HBM per socket "
                f"for the packed weights{' and the KV cache' if kv_in_hbm else ''} "
                f"(hybrid_packed: {engine.settings['hybrid_packed']}), "
                f"HBM budget {hbm:.1f} GiB per socket"
            )
    return Capacity(
        fits=fits,
        tier=placement.tier,
        sockets=sockets,
        context_cap=context_cap,
        kv_dtype=kv_dtype,
        weights_gib=wb.resident_bytes / GIB,
        kv_gib=kv / GIB,
        workspace_gib=workspace / GIB,
        needed_gib=needed / GIB,
        needed_gib_per_socket=needed / GIB / sockets,
        budget_gib_per_socket=per_socket,
        max_context=max_ctx,
        reason=reason,
    )


def max_context(
    model: ModelConfig,
    engine: EngineConfig,
    checkpoint: str,
    placement: PlacementConfig,
    budget: Budget,
    *,
    kv_policy: str = "config",
) -> int | None:
    """Largest context (a multiple of 128, at most `max_position_embeddings`) that fits; 0 when
    the weights alone do not fit; `None` when unknown. Reproduces the P0 §4 table."""
    return capacity(
        model, engine, checkpoint, placement, 128, budget, kv_policy=kv_policy
    ).max_context


# --- wall clock -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CellTime:
    """P0 §5: `load + prewarm + (W + R) x (prefill + (output - 1) / decode_rate)`."""

    load_s: float
    prewarm_s: float
    prefill_s: float
    decode_tokens_per_s: float
    decode_s: float
    request_s: float
    requests: int
    total_s: float
    band: float
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}


def _prefill_fit(family: str, tier: str, sockets: int) -> tuple[float, float]:
    """Seconds per token (`a`) and per token squared (`b`) fitted to the 8B TTFT at 2048/8192."""
    t1, t2 = TTFT_8B[(family, tier, sockets)]
    n1, n2 = _TTFT_POINTS
    b = (t2 / n2 - t1 / n1) / (n2 - n1)
    a = t1 / n1 - b * n1
    if b < 0:
        a, b = t2 / n2, 0.0
    return a, b


def _fp32_prefill_ratio(family: str) -> float:
    if family == "vllm":
        scale = layer_param_count(REF_70B) / layer_param_count(REF_8B)
        return VLLM_FP32_70B_TOKENS_PER_S / (VLLM_Q8_8B_2S_DDR_TOKENS_PER_S / scale)
    return FP32_PREFILL_RATIO[family]


def prefill_seconds(
    arch: Arch, family: str, checkpoint: str, tier: str, sockets: int, n: int
) -> float:
    a, b = _prefill_fit(family, tier, sockets)
    a *= layer_param_count(arch) / layer_param_count(REF_8B)
    b *= arch.layers * arch.hidden / (REF_8B.layers * REF_8B.hidden)
    if checkpoint == "fp32":
        a /= _fp32_prefill_ratio(family)
    return a * n + b * n * n


def decode_tokens_per_s(
    arch: Arch,
    wb: WeightBytes,
    kv_dtype: str,
    efficiency: float,
    roofline_gb_s: float,
    sockets: int,
    context_mid: float,
) -> float:
    """`eff x roofline x sockets / (streamed weights + KV bytes per token x context)` (P0 §5)."""
    bandwidth = efficiency * roofline_gb_s * sockets * GB
    return bandwidth / (wb.streamed_bytes + kv_bytes_per_token(arch, kv_dtype) * context_mid)


def load_seconds(family: str, checkpoint_gib: float) -> float:
    return LOAD_SECONDS_PER_GIB * checkpoint_gib + STARTUP_SECONDS[family]


def cell_time(
    model: ModelConfig,
    engine: EngineConfig,
    cell: Cell,
    placement: PlacementConfig,
    profile: NodeProfile,
    protocol: Protocol,
    warnings: list[str],
    *,
    kv_policy: str = "config",
) -> CellTime | None:
    """Wall-clock estimate of one cell (one process per cell, ADR-021). `None` plus a warning when
    an input or a rate is unknown. Always an estimate with `ESTIMATE_BAND`."""
    family, tier, sockets = engine.family, placement.tier, placement.sockets
    who = f"{cell.cell_id}"
    notes: list[str] = []
    if family not in STARTUP_SECONDS:
        warnings.append(f"{who}: no rate model for engine family {family!r}; time unknown")
        return None
    arch = arch_of(model, warnings)
    if arch is None:
        return None
    wb = weight_bytes(arch, family, model.artifact(cell.checkpoint, family), warnings, who)
    if wb is None:
        return None
    rate_tier = tier
    if tier == "hybrid":
        # No measured rate exists for the hybrid tier in this harness. Its DDR rates of the same
        # (family, sockets) are the conservative bound (hybrid reads part of the bytes from HBM):
        # a scheduling estimate, never a result.
        rate_tier = "ddr"
        notes.append(
            "hybrid is estimated with the DDR rates of the same engine family and socket count "
            "(no measured hybrid rate; conservative scheduling estimate)"
        )
    if family == "vllm" and tier == "hbm" and not engine.patched:
        # P0 §5: stock vLLM asked for HBM behaves like its DDR cell (24.7 tok/s, X8:184).
        rate_tier = "ddr"
        notes.append(
            "stock vLLM on an HBM placement is estimated with its DDR rates (P0 §5, X8:184)"
        )
    roofline = (
        profile.hbm_bandwidth_gb_s_per_socket
        if rate_tier == "hbm"
        else profile.ddr_bandwidth_gb_s_per_socket
    ).value
    efficiency = DECODE_EFFICIENCY.get((family, rate_tier, sockets))
    if roofline is None or efficiency is None or (family, rate_tier, sockets) not in TTFT_8B:
        warnings.append(
            f"{who}: no measured rate for {family}/{rate_tier}/{sockets} socket(s); time unknown"
        )
        return None
    kv_dtype = kv_dtype_for(engine, cell.checkpoint, kv_policy)
    prefill = prefill_seconds(arch, family, cell.checkpoint, rate_tier, sockets, cell.input_tokens)
    rate = decode_tokens_per_s(
        arch,
        wb,
        kv_dtype,
        efficiency,
        roofline,
        sockets,
        cell.input_tokens + cell.output_tokens / 2,
    )
    decode = (cell.output_tokens - 1) / rate if cell.output_tokens > 1 else 0.0
    requests = protocol.warmup_requests + protocol.measured_requests
    request = prefill + decode
    load = load_seconds(family, wb.file_bytes / GIB)
    prewarm = float(protocol.prewarm_seconds)
    return CellTime(
        load_s=load,
        prewarm_s=prewarm,
        prefill_s=prefill,
        decode_tokens_per_s=rate,
        decode_s=decode,
        request_s=request,
        requests=requests,
        total_s=load + prewarm + requests * request,
        band=ESTIMATE_BAND,
        notes=tuple(notes),
    )


# --- campaign planning ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PlannedCell:
    """One planned cell. `refusal` is the engine adapter's `(code, message)` when the engine cannot
    run this tier or checkpoint class (`Engine.refusal`, e.g. `placement:hybrid_unsupported`);
    such a cell is skipped like a capacity skip, with that code."""

    cell: Cell
    capacity: Capacity
    time: CellTime | None
    refusal: tuple[str, str] | None = None

    @property
    def refused(self) -> bool:
        return self.refusal is not None

    @property
    def skipped(self) -> bool:
        return self.refused or self.capacity.fits is False

    @property
    def skip_code(self) -> str | None:
        """The `index.csv` `skip_reason` code: the refusal's code, or `capacity`."""
        if self.refusal is not None:
            return self.refusal[0]
        return "capacity" if self.skipped else None

    @property
    def skip_reason(self) -> str | None:
        if self.refusal is not None:
            return f"{self.refusal[0]}: {self.refusal[1]}"
        return self.capacity.reason if self.skipped else None

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.cell.to_dict(),
            "status": "skip" if self.skipped else "run",
            "skip_code": self.skip_code,
            "skip_reason": self.skip_reason,
            "capacity": self.capacity.to_dict(),
            "time": None if self.time is None else self.time.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CampaignPlan:
    campaign: str
    tier: str
    protocol: Protocol
    node: str
    budget_source: str
    kv_policy: str
    cells: tuple[PlannedCell, ...]
    warnings: tuple[str, ...] = field(default=())

    @property
    def to_run(self) -> tuple[PlannedCell, ...]:
        return tuple(p for p in self.cells if not p.skipped)

    @property
    def skipped(self) -> tuple[PlannedCell, ...]:
        return tuple(p for p in self.cells if p.skipped)

    @property
    def unknown_time(self) -> tuple[PlannedCell, ...]:
        return tuple(p for p in self.to_run if p.time is None)

    @property
    def estimated_seconds(self) -> float:
        """Sum over the cells to run whose time is known (sequential, one node)."""
        return sum(p.time.total_s for p in self.to_run if p.time is not None)

    @property
    def estimated_node_hours(self) -> float:
        return self.estimated_seconds / 3600

    def totals(self) -> dict[str, Any]:
        return {
            "cells": len(self.cells),
            "to_run": len(self.to_run),
            "skipped": len(self.skipped),
            "refused": sum(1 for p in self.skipped if p.refused),
            "unknown_time": len(self.unknown_time),
            "estimated_seconds": self.estimated_seconds,
            "estimated_node_hours": self.estimated_node_hours,
            "band": ESTIMATE_BAND,
            "label": ESTIMATE_LABEL,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "campaign": self.campaign,
            "tier": self.tier,
            "protocol": self.protocol.to_dict(),
            "node": self.node,
            "budget_source": self.budget_source,
            "kv_policy": self.kv_policy,
            "totals": self.totals(),
            "rate_sources": dict(RATE_SOURCES),
            "cells": [p.to_dict() for p in self.cells],
            "warnings": list(self.warnings),
        }


def reject_fake_engine(campaign: CampaignConfig, root: Path | None = None) -> None:
    """ADR-022: the `fake` engine family is for tests and local checks only."""
    for index, block in enumerate(campaign.matrix):
        for key in block.engines:
            if load_engine(key, root).family == "fake":
                raise EstimateError(
                    f"{campaign.source_path}: matrix[{index}] uses engine {key!r} (family fake); "
                    "the fake engine is for tests only and is rejected in campaigns (ADR-022)"
                )


def engine_refusal(
    engine: EngineConfig, placement: PlacementConfig, checkpoint: str
) -> tuple[str, str] | None:
    """The adapter's refusal of this placement and checkpoint class (`Engine.refusal`), `None` when
    it runs them or when the family has no adapter (nothing to refuse with)."""
    try:
        module = importlib.import_module(f"bench.engines.{engine.family}")
    except ModuleNotFoundError as exc:
        if exc.name != f"bench.engines.{engine.family}":
            raise
        return None
    refused: tuple[str, str] | None = module.ENGINE.refusal(
        engine,
        placement.tier,
        checkpoint,
        hybrid_policy=placement.hybrid_policy,
        tp_unit=placement.tp_unit,
    )
    return refused


def plan_cells(
    cells: Iterable[Cell],
    protocol: Protocol,
    budget: Budget,
    profile: NodeProfile,
    *,
    kv_policy: str = "config",
    root: Path | None = None,
) -> tuple[tuple[PlannedCell, ...], tuple[str, ...]]:
    engines: dict[str, EngineConfig] = {}
    models: dict[str, ModelConfig] = {}
    placements: dict[str, PlacementConfig] = {}
    warnings: list[str] = []
    planned: list[PlannedCell] = []
    for cell in cells:
        engine = engines.get(cell.engine) or engines.setdefault(
            cell.engine, load_engine(cell.engine, root)
        )
        if engine.family == "fake":
            raise EstimateError(f"cell {cell.cell_id}: the fake engine cannot be planned (ADR-022)")
        model = models.get(cell.model) or models.setdefault(
            cell.model, load_model(cell.model, root)
        )
        placement = placements.get(cell.placement) or placements.setdefault(
            cell.placement, load_placement(cell.placement, root)
        )
        cap = capacity(
            model, engine, cell.checkpoint, placement, cell.context_cap, budget, kv_policy=kv_policy
        )
        refused = engine_refusal(engine, placement, cell.checkpoint)
        if cap.fits is None and cap.reason and refused is None:
            warnings.append(f"{cell.cell_id}: {cap.reason}")
        time = None
        if cap.fits is not False and refused is None:
            time = cell_time(
                model, engine, cell, placement, profile, protocol, warnings, kv_policy=kv_policy
            )
        planned.append(PlannedCell(cell, cap, time, refused))
    return tuple(planned), tuple(dict.fromkeys(warnings))


def plan_campaign(
    campaign: CampaignConfig,
    *,
    profile: NodeProfile | None = None,
    budget: Budget | None = None,
    kv_policy: str = "config",
    root: Path | None = None,
) -> CampaignPlan:
    """Expand a campaign, judge capacity per cell and estimate the wall clock. Raises
    `EstimateError` for a campaign with the `fake` engine (ADR-022)."""
    reject_fake_engine(campaign, root)
    profile = profile or load_node_profile(DEFAULT_NODE_PROFILE, root)
    budget = budget or budget_from_profile(profile)
    cells = expand_campaign(campaign, root)
    planned, warnings = plan_cells(
        cells, campaign.protocol, budget, profile, kv_policy=kv_policy, root=root
    )
    all_warnings = tuple(dict.fromkeys((*budget.warnings, *profile.warnings, *warnings)))
    return CampaignPlan(
        campaign=campaign.key,
        tier=campaign.tier,
        protocol=campaign.protocol,
        node=profile.key,
        budget_source=budget.source,
        kv_policy=kv_policy,
        cells=planned,
        warnings=all_warnings,
    )


__all__ = [
    "Budget",
    "CampaignPlan",
    "Capacity",
    "CellTime",
    "EstimateError",
    "NodeProfile",
    "PlannedCell",
    "budget_from_profile",
    "budget_from_topology",
    "capacity",
    "cell_time",
    "engine_refusal",
    "load_node_profile",
    "max_context",
    "plan_campaign",
]
