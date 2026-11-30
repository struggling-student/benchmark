"""tools/repack_q8.py on synthetic GGUF files (no real weights, no network).

The expected output is parsed independently of the tool: from the quantized arrays the test itself
wrote into the GGUF and from the TinyLlama.c v3 Q8 layout (docs/architecture.md section 11.3 at
c5c73e3)."""

from __future__ import annotations

import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")
from gguf.quants import quantize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import repack_q8  # noqa: E402

Q8 = gguf.GGMLQuantizationType.Q8_0
F32 = gguf.GGMLQuantizationType.F32


@dataclass(frozen=True)
class Arch:
    dim: int = 64
    hidden: int = 128
    layers: int = 2
    heads: int = 4
    kv_heads: int = 2
    vocab: int = 96
    max_seq: int = 256

    @property
    def kv(self) -> int:
        return self.dim // self.heads * self.kv_heads


def v3_fp32_header(arch: Arch, shared: bool, name: str = "test/synthetic") -> bytes:
    """A 256-byte v3 FP32 header laid out as tools/export.py:107-142 writes it."""
    header = bytearray(256)
    struct.pack_into(
        "<9I",
        header,
        0,
        0x616B3432,
        3,
        arch.dim,
        arch.hidden,
        arch.layers,
        arch.heads,
        arch.kv_heads,
        arch.vocab,
        arch.max_seq,
    )
    struct.pack_into(
        "<3I2fI3f3I4i",
        header,
        36,
        0,
        int(shared),
        0,
        1e-5,
        500000.0,
        1,
        8.0,
        1.0,
        4.0,
        8192,
        arch.max_seq,
        arch.dim // arch.heads,
        1,
        2,
        3,
        -1,
    )
    header[100 : 100 + len(name)] = name.encode()
    return bytes(header)


def matrices(arch: Arch, tied: bool) -> list[tuple[str, int, int]]:
    roles = [
        ("attn_q", arch.dim, arch.dim),
        ("attn_k", arch.kv, arch.dim),
        ("attn_v", arch.kv, arch.dim),
        ("attn_output", arch.dim, arch.dim),
        ("ffn_gate", arch.hidden, arch.dim),
        ("ffn_down", arch.dim, arch.hidden),
        ("ffn_up", arch.hidden, arch.dim),
    ]
    out = [("token_embd.weight", arch.vocab, arch.dim)]
    out += [
        (f"blk.{i}.{r}.weight", rows, cols) for r, rows, cols in roles for i in range(arch.layers)
    ]
    if not tied:
        out.append(("output.weight", arch.vocab, arch.dim))
    return out


def build_gguf(
    path: Path, arch: Arch = Arch(), *, tied: bool = False, seed: int = 0, mutate=None
) -> dict[str, np.ndarray]:
    """Write a GGUF the way llama.cpp's converter lays a Q8_0 Llama out. Returns name -> the raw
    (rows, cols/32*34) uint8 Q8_0 array that was written (or the F32 array of a norm)."""
    rng = np.random.default_rng(seed)
    writer = gguf.GGUFWriter(path, "llama")
    writer.add_block_count(arch.layers)
    arrays: dict[str, np.ndarray] = {}
    norms = [f"blk.{i}.{r}.weight" for r in ("attn_norm", "ffn_norm") for i in range(arch.layers)]
    for name in [*norms, "output_norm.weight"]:
        arrays[name] = rng.normal(1.0, 0.1, arch.dim).astype(np.float32)
        writer.add_tensor(name, arrays[name])
    for index, (name, rows, cols) in enumerate(matrices(arch, tied)):
        values = rng.normal(0.0, 0.02 * (index + 1), (rows, cols)).astype(np.float32)
        values[0, :32] = 0.0  # an all-zero block: zero scale, zero values
        raw = quantize(values, Q8)
        if mutate is not None:
            raw = mutate(name, raw)
        arrays[name] = raw
        writer.add_tensor(name, raw, raw_dtype=Q8)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return arrays


def parse_q8(data: bytes, arch: Arch, tied: bool) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Independent parse of the v3 Q8 payload: name -> (int8 values, float32 scales)."""
    offset = 256
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    norm_names = [
        f"blk.{i}.{r}.weight" for r in ("attn_norm", "ffn_norm") for i in range(arch.layers)
    ]
    for name in [*norm_names, "output_norm.weight"]:
        out[name] = (np.frombuffer(data, "<f4", arch.dim, offset), np.empty(0))
        offset += 4 * arch.dim
    for name, rows, cols in matrices(arch, tied):
        count = rows * cols
        values = np.frombuffer(data, np.int8, count, offset)
        offset += count
        scales = np.frombuffer(data, "<f4", count // 32, offset)
        offset += 4 * (count // 32)
        out[name] = (values, scales)
    assert offset == len(data), "payload size is exact: no padding, no trailing bytes"
    return out


@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
def test_int8_blocks_are_byte_identical_and_scales_exact(tmp_path: Path, tied: bool) -> None:
    arch = Arch()
    model = tmp_path / "model-q8_0.gguf"
    arrays = build_gguf(model, arch, tied=tied)
    reference = tmp_path / "fp32.bin"
    header = v3_fp32_header(arch, shared=tied)
    reference.write_bytes(header + b"\0" * 1000)  # only the header is read
    out = tmp_path / "q8.bin"

    summary = repack_q8.repack(model, reference, out)

    data = out.read_bytes()
    assert summary["shared_classifier"] == int(tied) and summary["bytes"] == len(data)
    parsed = parse_q8(data, arch, tied)
    assert ("output.weight" in parsed) is (not tied)
    for name, _, _ in matrices(arch, tied):
        blocks = arrays[name].reshape(-1, 34)  # 2 bytes f16 scale + 32 int8, as ggml-common.h
        want_q = blocks[:, 2:].copy().view(np.int8).reshape(-1)
        want_scale = blocks[:, :2].copy().view("<f2").reshape(-1)
        got_q, got_scale = parsed[name]
        assert got_q.tobytes() == want_q.tobytes(), name
        assert got_scale.dtype == np.dtype("<f4")
        # f16 -> f32 is exact: same real numbers, not merely close.
        assert (got_scale == want_scale.astype(np.float64)).all(), name
        assert got_scale.tobytes() == want_scale.astype("<f4").tobytes(), name
    for name in [n for n in arrays if "norm" in n]:
        assert parsed[name][0].tobytes() == arrays[name].astype("<f4").tobytes()
    assert parsed["token_embd.weight"][1][0] == 0.0  # the all-zero group stays zero


def test_header_is_the_reference_with_precision_and_group_size_patched(tmp_path: Path) -> None:
    arch = Arch()
    model = tmp_path / "m.gguf"
    build_gguf(model, arch, tied=False)
    header = v3_fp32_header(arch, shared=False)
    reference = tmp_path / "fp32.bin"
    reference.write_bytes(header)
    out = tmp_path / "q8.bin"
    repack_q8.repack(model, reference, out)
    got = out.read_bytes()[:256]
    assert struct.unpack_from("<3I", got, 36) == (1, 0, 32)  # Q8_0, own classifier, group size 32
    changed = [i for i in range(256) if got[i] != header[i]]
    assert changed == [36, 44]  # precision 0 -> 1 and group size 0 -> 32, nothing else


def test_expected_size_matches_the_layout_arithmetic() -> None:
    arch = Arch()
    for tied in (False, True):
        h = {
            "dim": arch.dim,
            "hidden": arch.hidden,
            "layers": arch.layers,
            "heads": arch.heads,
            "kv_heads": arch.kv_heads,
            "vocab": arch.vocab,
            "shared": int(tied),
        }
        n = sum(r * c for _, r, c in matrices(arch, tied))
        norms = 4 * arch.dim * (2 * arch.layers + 1)
        assert repack_q8.expected_size(h) == 256 + norms + n + 4 * (n // 32)


# --- refusals: nothing is guessed, nothing is overwritten ----------------------------------------


def _repack(tmp_path: Path, arch: Arch, *, tied: bool, shared: bool, mutate=None, header=None):
    model = tmp_path / "m.gguf"
    build_gguf(model, arch, tied=tied, mutate=mutate)
    reference = tmp_path / "fp32.bin"
    reference.write_bytes(header if header is not None else v3_fp32_header(arch, shared=shared))
    return repack_q8.repack(model, reference, tmp_path / "q8.bin")


def test_refuses_int8_minus_128(tmp_path: Path) -> None:
    def poison(name: str, raw: np.ndarray) -> np.ndarray:
        if name == "blk.1.ffn_up.weight":
            raw = raw.copy()
            raw[3, 2 + 5] = 0x80  # int8 -128 inside a block
        return raw

    with pytest.raises(repack_q8.RepackError, match="-128"):
        _repack(tmp_path, Arch(), tied=False, shared=False, mutate=poison)


@pytest.mark.parametrize(("tied", "shared"), [(True, False), (False, True)])
def test_refuses_classifier_flag_that_disagrees_with_the_gguf(
    tmp_path: Path, tied: bool, shared: bool
) -> None:
    with pytest.raises(repack_q8.RepackError, match="shared classifier"):
        _repack(tmp_path, Arch(), tied=tied, shared=shared)


def test_refuses_dimensions_that_disagree_with_the_header(tmp_path: Path) -> None:
    header = v3_fp32_header(Arch(hidden=256), shared=False)
    with pytest.raises(repack_q8.RepackError, match="shape"):
        _repack(tmp_path, Arch(), tied=False, shared=False, header=header)


def test_refuses_a_different_layer_count(tmp_path: Path) -> None:
    header = v3_fp32_header(Arch(layers=3), shared=False)
    with pytest.raises(repack_q8.RepackError, match="layers"):
        _repack(tmp_path, Arch(), tied=False, shared=False, header=header)


def test_refuses_a_weight_that_is_not_q8_0(tmp_path: Path) -> None:
    arch = Arch()
    model = tmp_path / "m.gguf"
    writer = gguf.GGUFWriter(model, "llama")
    for name in [f"blk.{i}.{r}.weight" for r in ("attn_norm", "ffn_norm") for i in range(2)]:
        writer.add_tensor(name, np.ones(arch.dim, np.float32))
    writer.add_tensor("output_norm.weight", np.ones(arch.dim, np.float32))
    for name, rows, cols in matrices(arch, tied=False):
        writer.add_tensor(name, np.ones((rows, cols), np.float16))  # F16, not Q8_0
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reference = tmp_path / "fp32.bin"
    reference.write_bytes(v3_fp32_header(arch, shared=False))
    with pytest.raises(repack_q8.RepackError, match="expected Q8_0, found F16"):
        repack_q8.repack(model, reference, tmp_path / "q8.bin")


def test_refuses_a_reference_that_is_not_a_v3_fp32_export() -> None:
    good = v3_fp32_header(Arch(), shared=False)
    with pytest.raises(repack_q8.RepackError, match="FP32"):
        repack_q8.parse_header(repack_q8.q8_header(good))  # already Q8
    bad = bytearray(good)
    struct.pack_into("<I", bad, 4, 2)
    with pytest.raises(repack_q8.RepackError, match="v3"):
        repack_q8.parse_header(bytes(bad))
    with pytest.raises(repack_q8.RepackError, match="256"):
        repack_q8.parse_header(good[:100])


def test_never_overwrites_the_output(tmp_path: Path) -> None:
    arch = Arch()
    model = tmp_path / "m.gguf"
    build_gguf(model, arch, tied=False)
    reference = tmp_path / "fp32.bin"
    reference.write_bytes(v3_fp32_header(arch, shared=False))
    out = tmp_path / "q8.bin"
    out.write_bytes(b"precious")
    with pytest.raises(FileExistsError):
        repack_q8.repack(model, reference, out)
    assert out.read_bytes() == b"precious"


def test_command_line_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    arch = Arch()
    model = tmp_path / "m.gguf"
    build_gguf(model, arch, tied=True)
    reference = tmp_path / "fp32.bin"
    reference.write_bytes(v3_fp32_header(arch, shared=True))
    out = tmp_path / "q8.bin"
    assert repack_q8.main([str(model), str(reference), str(out)]) == 0
    assert '"shared_classifier": 1' in capsys.readouterr().out
    assert repack_q8.main([str(model), str(reference), str(out)]) == 2  # exists
    assert "error:" in capsys.readouterr().err
