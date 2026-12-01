#!/usr/bin/env python3
"""Repack a llama.cpp Q8_0 GGUF of a Llama 3 model into a TinyLlama.c v3 Q8 checkpoint (ADR-010).

No requantisation. The int8 values of every 32-element Q8_0 block are copied byte for byte; the
FP16 block scale is widened to FP32, which is exact. The result is a v3 file with precision 1
(Q8_0) and group size 32, so TinyLlama.c computes with the same weights as llama.cpp.

    repack_q8.py MODEL.gguf REFERENCE_V3_FP32.bin OUTPUT.bin

REFERENCE_V3_FP32.bin is the FP32 export of the same snapshot made by TinyLlama.c `tools/export.py
--version 3`; only its 256-byte header is read. The header carries everything the GGUF cannot (RoPE
scaling, norm epsilon, BOS/EOS/EOT/EOM ids, model name), written by TinyLlama.c's own exporter, so
nothing is re-derived here. Dimensions in the header are checked against every GGUF tensor shape;
tied and untied embeddings are told apart by the header's shared-classifier flag and the presence of
`output.weight` in the GGUF.

Layout facts (TinyLlama.c at c5c73e36f074addc08d705da7635101cda19c785):
- Header: 256 bytes, `docs/architecture.md:410-425` (section 11.3), written by
  `tools/export.py:107-142` (`version3_header`): `<9I` at 0 (magic 0x616b3432, version, dim,
  hidden_dim, n_layers, n_heads, n_kv_heads, vocab, max_seq_len), then at 36 precision (0 FP32,
  1 Q8_0), shared classifier, group size.
- Q8 payload order: `tools/export.py:284-302` and `docs/architecture.md:430-433`: attention norms of
  all layers, FFN norms of all layers, final norm (FP32); then token embedding, Wq, Wk, Wv, Wo,
  W1, W2, W3 (each over all layers), then the classifier only if it is not shared. Each matrix
  is its flat int8 bytes followed by its FP32 scales, one per group of `group_size` elements.
- Row order: `tools/export.py:563-571,588-591` undoes the Hugging Face Q/K permutation, and
  llama.cpp's converter does too (`LlamaModel.undo_permute = True`, `conversion/llama.py:35` at
  b12864). This script does not permute; that the two agree is a property of the converters, to
  be confirmed by the agreement check on the cluster (VALIDATION V-TL-2).

Needs `gguf` (pip, or llama.cpp's `gguf-py` on PYTHONPATH) and numpy. Refuses to overwrite OUTPUT;
a failed run leaves nothing behind (written as OUTPUT.partial, renamed at the end).
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = 0x616B3432
HEADER_BYTES = 256
GROUP = 32
BLOCK_BYTES = 34  # f16 scale + 32 int8 (ggml-common.h block_q8_0)
CHUNK_BLOCKS = 1 << 20
_BLOCK = np.dtype([("scale", "<f2"), ("q", "i1", (GROUP,))])
_LAYER = re.compile(r"blk\.(\d+)\.")


class RepackError(RuntimeError):
    """The GGUF cannot be repacked exactly; nothing is written."""


def parse_header(raw: bytes) -> dict[str, Any]:
    """The fields of a v3 FP32 header that the repack uses or checks (see the module docstring)."""
    if len(raw) != HEADER_BYTES:
        raise RepackError(f"reference header is {len(raw)} bytes, expected {HEADER_BYTES}")
    magic, version, dim, hidden, layers, heads, kv_heads, vocab, max_seq = struct.unpack_from(
        "<9I", raw, 0
    )
    precision, shared, group_size = struct.unpack_from("<3I", raw, 36)
    if magic != MAGIC or version != 3:
        raise RepackError(
            f"reference is not a TinyLlama.c v3 file (magic {magic:#x}, version {version})"
        )
    if precision != 0 or group_size != 0:
        raise RepackError(
            f"reference must be the FP32 v3 export (precision {precision}, group size {group_size})"
        )
    if shared not in (0, 1):
        raise RepackError(f"shared classifier flag is {shared}")
    if any(v <= 0 for v in (dim, hidden, layers, heads, kv_heads, vocab)) or dim % heads:
        raise RepackError("reference header holds an invalid architecture")
    if any(raw[228:]):
        raise RepackError("reference header has nonzero reserved bytes")
    return {
        "dim": dim,
        "hidden": hidden,
        "layers": layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "vocab": vocab,
        "max_seq_len": max_seq,
        "shared": shared,
    }


def q8_header(raw: bytes) -> bytes:
    """The FP32 header with precision 1 and group size 32; every other byte is kept."""
    patched = bytearray(raw)
    struct.pack_into("<I", patched, 36, 1)
    struct.pack_into("<I", patched, 44, GROUP)
    return bytes(patched)


def expected_tensors(h: dict[str, Any]) -> tuple[list[str], list[tuple[str, int, int]]]:
    """Norm names (FP32) and (name, rows, columns) of the Q8_0 matrices, both in file order."""
    dim, hidden, n = h["dim"], h["hidden"], range(h["layers"])
    kv = dim // h["heads"] * h["kv_heads"]
    norms = [f"blk.{i}.{role}.weight" for role in ("attn_norm", "ffn_norm") for i in n]
    norms.append("output_norm.weight")
    roles = [
        ("attn_q", dim, dim),
        ("attn_k", kv, dim),
        ("attn_v", kv, dim),
        ("attn_output", dim, dim),
        ("ffn_gate", hidden, dim),  # W1
        ("ffn_down", dim, hidden),  # W2
        ("ffn_up", hidden, dim),  # W3
    ]
    weights = [("token_embd.weight", h["vocab"], dim)]
    weights += [(f"blk.{i}.{role}.weight", r, c) for role, r, c in roles for i in n]
    if not h["shared"]:
        weights.append(("output.weight", h["vocab"], dim))
    return norms, weights


def expected_size(h: dict[str, Any]) -> int:
    norms, weights = expected_tensors(h)
    total = HEADER_BYTES + 4 * h["dim"] * len(norms)
    for _, rows, cols in weights:
        total += rows * cols + 4 * (rows * cols // GROUP)
    return total


def _check_shape(tensor: Any, rows: int, cols: int) -> None:
    # gguf-py reports shapes in ggml order: (columns, rows).
    if tuple(int(x) for x in tensor.shape) != (cols, rows):
        raise RepackError(
            f"{tensor.name}: GGUF shape {tuple(tensor.shape)} does not match the header "
            f"(expected {(cols, rows)} in ggml order)"
        )


def repack(gguf_path: Path, reference: Path, output: Path, log: Any = None) -> dict[str, Any]:
    from gguf import GGMLQuantizationType, GGUFReader

    with reference.open("rb") as stream:
        raw = stream.read(HEADER_BYTES)
    h = parse_header(raw)
    tensors = {t.name: t for t in GGUFReader(gguf_path).tensors}
    norms, weights = expected_tensors(h)
    indexes = {int(m.group(1)) for name in tensors if (m := _LAYER.match(name))}
    if indexes != set(range(h["layers"])):
        raise RepackError(
            f"GGUF has layers {sorted(indexes)[:3]}..{max(indexes, default=-1)}; "
            f"the header says {h['layers']}"
        )
    has_output = "output.weight" in tensors
    if has_output == bool(h["shared"]):
        raise RepackError(
            f"header says shared classifier = {h['shared']} but the GGUF "
            f"{'has' if has_output else 'has no'} output.weight"
        )
    for name in (*norms, *(w[0] for w in weights)):
        if name not in tensors:
            raise RepackError(f"GGUF has no tensor {name}")

    for name in norms:  # every check that needs no payload pass, before anything is written
        tensor = tensors[name]
        if tensor.tensor_type != GGMLQuantizationType.F32 or tuple(tensor.shape) != (h["dim"],):
            raise RepackError(
                f"{name}: expected an F32 vector of {h['dim']}, found {tensor.tensor_type.name}"
            )
    for name, rows, cols in weights:
        tensor = tensors[name]
        if tensor.tensor_type != GGMLQuantizationType.Q8_0:
            raise RepackError(f"{name}: expected Q8_0, found {tensor.tensor_type.name}")
        if cols % GROUP:
            raise RepackError(f"{name}: {cols} columns is not a multiple of {GROUP}")
        _check_shape(tensor, rows, cols)
        if int(np.asarray(tensor.data).size) != rows * cols // GROUP * BLOCK_BYTES:
            raise RepackError(f"{name}: not {rows * cols // GROUP} Q8_0 blocks")

    scales_total = 0
    partial = output.with_name(output.name + ".partial")
    if output.exists():
        raise FileExistsError(f"{output} exists: never overwritten")
    try:
        with partial.open("xb") as out:
            out.write(q8_header(raw))
            for name in norms:
                out.write(np.ascontiguousarray(tensors[name].data, dtype="<f4").tobytes())
            for index, (name, _, _) in enumerate(weights):
                records = np.asarray(tensors[name].data).reshape(-1).view(_BLOCK)
                scales = []
                for start in range(0, len(records), CHUNK_BLOCKS):
                    chunk = records[start : start + CHUNK_BLOCKS]
                    values = np.ascontiguousarray(chunk["q"])
                    if values.min() < -127:
                        raise RepackError(
                            f"{name}: int8 value -128 is outside TinyLlama.c's [-127, 127]"
                        )
                    out.write(values.tobytes())
                    scales.append(chunk["scale"].astype("<f4"))  # f16 -> f32 is exact
                flat = np.concatenate(scales)
                scales_total += flat.size
                out.write(flat.tobytes())
                if log is not None and index % 20 == 0:
                    log(f"{name} -> offset {out.tell()}")
        size = partial.stat().st_size
        if size != expected_size(h):
            raise RepackError(f"wrote {size} bytes, expected {expected_size(h)}")
        partial.rename(output)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return {
        "bytes": size,
        "matrices": len(weights),
        "scales": scales_total,
        "shared_classifier": h["shared"],
        "architecture": {k: v for k, v in h.items() if k != "shared"},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("gguf", type=Path, help="llama.cpp Q8_0 GGUF of the model")
    parser.add_argument("reference", type=Path, help="TinyLlama.c v3 FP32 export (header only)")
    parser.add_argument("output", type=Path, help="v3 Q8 checkpoint to write (must not exist)")
    args = parser.parse_args(argv)
    try:
        summary = repack(args.gguf, args.reference, args.output, log=lambda m: print(m, flush=True))
    except (RepackError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
