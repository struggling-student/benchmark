"""Config schema 1.0 (bench.config)."""

from __future__ import annotations

import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from bench import config as c

ROOT = Path(__file__).parents[1]


def _copy_configs(tmp_path: Path) -> Path:
    shutil.copytree(
        ROOT / "configs", tmp_path / "configs", ignore=shutil.ignore_patterns("cluster")
    )
    return tmp_path


def _edit(path: Path, change) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


@pytest.mark.parametrize("kind", sorted(c.KIND_DIRS))
def test_every_shipped_config_loads(kind: str) -> None:
    keys = c.config_keys(kind)
    assert keys, f"no {kind} configs shipped"
    for key in keys:
        loaded = c.load_config(kind, key)
        assert loaded.key == key
        # Loading by path gives the same object.
        assert c.load_config(None, c.config_path(kind, key)) == loaded


def test_shipped_keys_are_the_brief_tree() -> None:
    assert c.config_keys("model") == ["llama-3.1-70b", "llama-3.1-8b", "llama-3.2-1b"]
    assert c.config_keys("engine") == [
        "fake",
        "llamacpp",
        "tinyllama",
        "tinyllama-rows",
        "tinyllama-snc4",
        "tinyllama-snc4-rows",
        "vllm",
        "vllm-hbm",
    ]
    assert c.config_keys("workload") == [
        "decode",
        "depth",
        "long-prompt",
        "prefill-sweep",
        "shapes",
        "smoke",
    ]
    assert c.config_keys("placement") == [
        "ddr-1s",
        "ddr-1s-c14",
        "ddr-1s-c28",
        "ddr-1s-c42",
        "ddr-2s",
        "hbm-1s",
        "hbm-1s-c14",
        "hbm-1s-c28",
        "hbm-1s-c42",
        "hbm-1s-c55",
        "hbm-1s-nothp",
        "hbm-1s-r1d",
        "hbm-1s-r1d-nothp",
        "hbm-2s",
        "hbm-2s-c28",
        "hbm-2s-c42",
        "hbm-2s-c55",
        "hbm-2s-nothp",
        "hbm-2s-r1d",
        "hbm-2s-r1d-nothp",
        "hybrid-1s",
        "hybrid-2s",
        "hybrid-2s-c28",
        "mixed-1s",
        "mixed-1s-r1d",
        "mixed-2s",
        "mixed-2s-r1d",
        "snc4-ddr-1s-dom",
        "snc4-ddr-1s-sock",
        "snc4-ddr-2s-dom",
        "snc4-ddr-2s-sock",
        "snc4-hbm-1s-dom",
        "snc4-hbm-1s-dom-d2",
        "snc4-hbm-1s-dom-nothp",
        "snc4-hbm-1s-dom-r1d",
        "snc4-hbm-1s-dom-r1d-nothp",
        "snc4-hbm-1s-sock",
        "snc4-hbm-1s-sock-r1d",
        "snc4-hbm-2s-dom",
        "snc4-hbm-2s-dom-nothp",
        "snc4-hbm-2s-dom-r1d",
        "snc4-hbm-2s-dom-r1d-nothp",
        "snc4-hbm-2s-sock",
        "snc4-hbm-2s-sock-r1d",
        "snc4-hybrid-1s-dom",
        "snc4-hybrid-1s-sock",
        "snc4-hybrid-2s-dom",
        "snc4-hybrid-2s-sock",
        "snc4-mixed-1s-dom",
        "snc4-mixed-1s-dom-r1d",
        "snc4-mixed-1s-sock",
        "snc4-mixed-1s-sock-r1d",
        "snc4-mixed-2s-dom",
        "snc4-mixed-2s-dom-r1d",
        "snc4-mixed-2s-sock",
        "snc4-mixed-2s-sock-r1d",
    ]
    assert c.config_keys("campaign") == [
        "2026-12-snc4-quadrant",
        "2026-12-snc4-quadrant-r5",
        "core",
        "explore-fp32",
        "explore-q8",
        "full",
        "full-snc4",
        "pilot",
        "q8-threads",
        "q8-threads-drift",
        "smoke",
    ]


@pytest.mark.parametrize(
    ("kind", "key", "change", "path"),
    [
        ("model", "llama-3.2-1b", lambda d: d.update(hf_revision="x"), "hf_revision"),
        (
            "model",
            "llama-3.2-1b",
            lambda d: d["architecture"]["layers"].update(note="x"),
            "architecture.layers.note",
        ),
        (
            "model",
            "llama-3.1-8b",
            lambda d: d["checkpoints"]["q8"]["vllm"].update(weight_formt="x"),
            "checkpoints.q8.vllm.weight_formt",
        ),
        ("engine", "llamacpp", lambda d: d["pin"].update(branch="master"), "pin.branch"),
        (
            "engine",
            "vllm",
            lambda d: d["settings"]["kv_dtype"].update(bf16="bf16"),
            "settings.kv_dtype.bf16",
        ),
        ("workload", "smoke", lambda d: d["shapes"][1].update(depth=0), "shapes[1].depth"),
        ("placement", "hbm-1s", lambda d: d.update(nodes=[2]), "nodes"),
        ("campaign", "pilot", lambda d: d["protocol"].update(repeats=5), "protocol.repeats"),
        (
            "campaign",
            "pilot",
            lambda d: d["matrix"][0]["suites"][0].update(shape=["32x8"]),
            "matrix[0].suites[0].shape",
        ),
    ],
)
def test_unknown_field_is_rejected_with_its_path(tmp_path: Path, kind, key, change, path) -> None:
    root = _copy_configs(tmp_path)
    _edit(c.config_path(kind, key, root), change)
    with pytest.raises(c.ConfigError) as info:
        c.load_config(kind, key, root)
    assert info.value.path == path
    assert "unknown field" in str(info.value)


def test_header_rules(tmp_path: Path) -> None:
    root = _copy_configs(tmp_path)
    path = c.config_path("placement", "hbm-2s", root)
    _edit(path, lambda d: d.update(schema_version=1.0))
    with pytest.raises(c.ConfigError, match='must be the string "1.0"'):
        c.load_placement("hbm-2s", root)
    _edit(path, lambda d: d.update(schema_version="1.0", kind="engine"))
    with pytest.raises(c.ConfigError, match="kind"):
        c.load_placement("hbm-2s", root)
    _edit(path, lambda d: d.update(kind="placement", key="hbm-two"))
    with pytest.raises(c.ConfigError, match="file name stem"):
        c.load_placement("hbm-2s", root)


def test_context_cap_is_computed_never_written(tmp_path: Path) -> None:
    assert c.context_cap(32, 8) == 128
    assert c.context_cap(128, 1) == 256
    assert c.context_cap(127, 1) == 128
    assert c.context_cap(32768, 128) == 32896
    assert c.context_cap(130944, 128) == 131072
    depth = c.load_workload("depth")
    assert [s.context_cap for s in depth.shapes] == [2176, 8320, 32896]
    assert [s.depth for s in depth.shapes] == [2048, 8192, 32768]
    assert c.load_workload("decode").shapes[0].depth is None

    root = _copy_configs(tmp_path)
    _edit(
        c.config_path("workload", "smoke", root), lambda d: d["shapes"][0].update(context_cap=128)
    )
    with pytest.raises(c.ConfigError, match="computed") as info:
        c.load_workload("smoke", root)
    assert info.value.path == "shapes[0].context_cap"


def test_suite_shapes_match_adr_015() -> None:
    def labels(key: str) -> list[str]:
        return [s.label for s in c.load_workload(key).shapes]

    assert labels("smoke") == ["32x8", "128x16"]
    assert labels("prefill-sweep") == [
        f"{n}x1" for n in (128, 512, 1024, 2048, 4096, 8192, 16384, 32768)
    ]
    assert labels("decode") == ["128x128", "128x512", "128x2048"]
    assert labels("depth") == ["2048x128", "8192x128", "32768x128"]
    shapes_in_order = "1024x1024 1024x8192 8192x1024 1500x13 1020x129 2048x128 128x2048 5000x500"
    assert labels("shapes") == shapes_in_order.split()
    long_prompt = c.load_workload("long-prompt")
    assert [s.label for s in long_prompt.select()] == ["16384x128", "32768x128", "65536x128"]
    assert long_prompt.shape("130944x128").optional
    shapes = c.load_workload("shapes")
    for shape in shapes.shapes:
        if shape.label in ("2048x128", "128x2048", "5000x500"):
            assert "not verified" in shape.source


def test_workload_manifest_names_a_stream() -> None:
    smoke = c.load_workload("smoke")
    assert smoke.manifest == c.ManifestRef(stream="natural-v1")
    long_prompt = c.load_workload("long-prompt")
    assert long_prompt.manifest.stream == "long-prompt-v1"
    # WP-2.3 built long-prompt-v1: no "not built" warning.
    assert not any("long-prompt-v1" in w and "not built" in w for w in long_prompt.warnings)


def test_workload_manifest_is_strict(tmp_path: Path) -> None:
    root = tmp_path
    (root / "configs" / "workloads").mkdir(parents=True)
    base = (
        'schema_version: "1.0"\nkind: workload\nkey: tiny\ndescription: "t"\n{manifest}\n'
        "shapes:\n  - {{id: 8x8, input_tokens: 8, output_tokens: 8, tag: balanced, source: s}}\n"
    )
    target = root / "configs" / "workloads" / "tiny.yaml"
    for manifest in ("manifest: {path: null, sha256: null}", "manifest: {stream: x, extra: 1}"):
        target.write_text(base.format(manifest=manifest), encoding="utf-8")
        with pytest.raises(c.ConfigError):
            c.load_workload("tiny", root)
    target.write_text(base.format(manifest="manifest: {stream: null}"), encoding="utf-8")
    suite = c.load_workload("tiny", root)
    assert suite.manifest.stream is None
    assert any("stream is null" in warning for warning in suite.warnings)
    target.write_text(base.format(manifest="manifest: {stream: unbuilt}"), encoding="utf-8")
    assert any("not built" in w for w in c.load_workload("tiny", root).warnings)


def test_model_facts_and_revisions() -> None:
    small = c.load_model("llama-3.2-1b")
    # recorded by the first real `bench prepare --record-revision` (CRESCO8, 2026-12-01)
    assert small.revision == "9213176726f574b556790deb65791e0c5aa438b6"
    assert not any("revision is null" in w for w in small.warnings)
    assert small.warnings == ()
    medium = c.load_model("llama-3.1-8b")  # recorded by the same preparation, 2026-12-01
    assert medium.revision == "0e9e39f249a16976918f6564b8830bc894c89659"
    assert medium.warnings == ()
    assert small.fact("tied_embeddings") is True
    assert small.fact("head_dim") == 64
    assert all(fact.source for fact in small.architecture.values())

    big = c.load_model("llama-3.1-70b")
    assert big.revision == "d50656ee28e2c2906d317cbbb6fcb55eb4055a84"
    assert big.warnings == ()
    assert big.fact("layers") == 80
    assert big.architecture["head_dim"].source.startswith("derived")

    vllm_q8 = c.load_model("llama-3.1-8b").artifact("q8", "vllm")
    assert vllm_q8.weight_format == "int8-w8a8-per-channel"
    assert vllm_q8.base_revision == "unstated"
    assert vllm_q8.source_revision == "024e24cbe4153670f747383ea3265d0fb197c727"
    tl_q8 = c.load_model("llama-3.1-8b").artifact("q8", "tinyllama")
    assert (tl_q8.weight_format, tl_q8.group_size, tl_q8.scale_dtype) == ("q8_0", 32, "f16")


def test_null_revision_loads_with_a_warning(tmp_path: Path) -> None:
    """A gated model that has not been prepared yet has `revision: null` and a warning (ADR-008).
    Uses a private copy, so the test does not depend on which revisions the repository pins."""
    root = _copy_configs(tmp_path)
    path = root / "configs" / "models" / "llama-3.1-8b.yaml"
    path.write_text(  # the model, tokenizer and five source revisions must agree
        re.sub(
            r"0e9e39f249a16976918f6564b8830bc894c89659[ \t]*# recorded by[^\n]*",
            "null",
            path.read_text(encoding="utf-8"),
        ),
        encoding="utf-8",
    )
    model = c.load_model("llama-3.1-8b", root)
    assert model.revision is None
    assert any("revision is null" in w for w in model.warnings)


def test_artifact_from_another_repo_needs_base_revision(tmp_path: Path) -> None:
    root = _copy_configs(tmp_path)
    _edit(
        c.config_path("model", "llama-3.1-8b", root),
        lambda d: d["checkpoints"]["q8"]["vllm"].pop("base_revision"),
    )
    with pytest.raises(c.ConfigError) as info:
        c.load_model("llama-3.1-8b", root)
    assert info.value.path == "checkpoints.q8.vllm.base_revision"


def test_engine_rules(tmp_path: Path) -> None:
    hbm = c.load_engine("vllm-hbm")
    assert (hbm.variant, hbm.patched, hbm.patches) == (
        "hbm-patched",
        True,
        ("patches/vllm-cpu-worker-hbm.patch",),
    )
    stock = c.load_engine("vllm")
    assert (stock.variant, stock.patched) == ("stock", False)
    assert stock.kv_dtype("fp32") == "f32" and stock.kv_dtype("q8") == "bf16"
    assert c.load_engine("llamacpp").kv_dtype("q8") == "f16"
    assert c.load_engine("tinyllama").kv_dtype("fp32") == "f32"
    assert c.load_engine("tinyllama").kv_dtype("q8") in ("f32", "bf16")  # ADR-049
    assert c.load_engine("llamacpp").settings["flash_attention"] == "on"

    root = _copy_configs(tmp_path)
    cases = [
        ("vllm", lambda d: d["settings"].update(prefix_caching=True), "settings.prefix_caching"),
        ("vllm", lambda d: d["env"].update(OMP_PROC_BIND="close"), "env.OMP_PROC_BIND"),
        ("llamacpp", lambda d: d["env"].update(HF_TOKEN="x"), "env.HF_TOKEN"),
        (
            "llamacpp",
            lambda d: d["settings"]["kv_dtype"].update(fp32="f16"),
            "settings.kv_dtype.fp32",
        ),
        ("tinyllama", lambda d: d["settings"]["kv_dtype"].update(q8="f16"), "settings.kv_dtype.q8"),
        ("vllm-hbm", lambda d: d.update(variant="stock"), "variant"),
        ("vllm", lambda d: d.update(patched=True), "patches"),
        ("llamacpp", lambda d: d["pin"].update(commit="b12864"), "pin.commit"),
        ("llamacpp", lambda d: d["settings"].pop("load_mode"), "settings.load_mode"),
    ]
    for key, change, path in cases:
        original = c.config_path("engine", key, root).read_text(encoding="utf-8")
        _edit(c.config_path("engine", key, root), change)
        with pytest.raises(c.ConfigError) as info:
            c.load_engine(key, root)
        assert info.value.path == path, (key, path, str(info.value))
        c.config_path("engine", key, root).write_text(original, encoding="utf-8")


def test_every_tinyllama_config_takes_the_one_pin(tmp_path: Path) -> None:
    """ADR-047: the commit is written once, in tinyllama.yaml; changing it there moves all four."""
    root = _copy_configs(tmp_path)
    keys = [k for k in c.config_keys("engine", root) if k.startswith("tinyllama")]
    assert len(keys) == 4
    new = "0123456789abcdef0123456789abcdef01234567"
    _edit(c.config_path("engine", "tinyllama", root), lambda d: d["pin"].update(commit=new))
    assert {c.load_engine(k, root).pin.commit for k in keys} == {new}
    assert c.load_engine("tinyllama-rows", root).describe()["pin"]["commit"] == new


def test_pin_same_as_is_refused_when_it_does_not_name_a_pin(tmp_path: Path) -> None:
    root = _copy_configs(tmp_path)
    rows = c.config_path("engine", "tinyllama-rows", root)
    for target in ("tinyllama-snc4", "llamacpp", "nothing"):  # a chain, another family, no file
        _edit(rows, lambda d, t=target: d.update(pin={"same_as": t}))
        with pytest.raises(c.ConfigError) as info:
            c.load_engine("tinyllama-rows", root)
        assert info.value.path == "pin.same_as", str(info.value)


def test_unknown_engine_setting_is_kept_and_warned(tmp_path: Path) -> None:
    root = _copy_configs(tmp_path)
    _edit(
        c.config_path("engine", "tinyllama", root),
        lambda d: d["settings"].update(attention="tiled"),
    )
    engine = c.load_engine("tinyllama", root)
    assert engine.settings["attention"] == "tiled"
    assert any("settings.attention" in w for w in engine.warnings)


def test_placements_have_no_node_ids() -> None:
    for key in c.config_keys("placement"):
        placement = c.load_placement(key)
        # `<tier>-<n>s[-cN]`, or `snc4-<tier>-<n>s-<arm>[-dN]` (ADR-046)
        tier, sockets = key.removeprefix("snc4-").split("-")[:2]
        if tier == "mixed":  # HBM and DDR by page interleave (ADR-050)
            assert placement.hybrid_policy == "interleave"
            tier = "hybrid"
        else:
            assert placement.hybrid_policy is None
        assert (placement.tier, f"{placement.sockets}s") == (tier, sockets)
        assert placement.socket == (0 if placement.sockets == 1 else None)
    text = "".join(p.read_text() for p in (ROOT / "configs/placements").glob("*.yaml"))
    assert not re.search(r"node", re.sub(r"#.*", "", text))


def test_two_socket_placement_rejects_socket(tmp_path: Path) -> None:
    root = _copy_configs(tmp_path)
    _edit(c.config_path("placement", "ddr-2s", root), lambda d: d.update(socket=1))
    with pytest.raises(c.ConfigError) as info:
        c.load_placement("ddr-2s", root)
    assert info.value.path == "socket"


def test_pilot_campaign_expands_to_24_cells() -> None:
    campaign = c.load_campaign("pilot")
    assert campaign.protocol == c.Protocol(placement_threshold=0.70)  # ADR-042
    assert [campaign.protocol.perf_group(k) for k in range(7)] == [
        None, "mem", "compute", "none", "mem", "compute", "none"
    ]  # fmt: skip
    cells = c.expand_campaign(campaign)
    assert len(cells) == 24
    assert len({cell.cell_id for cell in cells}) == 24
    assert sum(cell.model == "llama-3.2-1b" for cell in cells) == 12
    assert {cell.engine for cell in cells if cell.placement == "hbm-1s"} == {
        "llamacpp",
        "tinyllama",
        "vllm-hbm",
    }
    assert {cell.engine for cell in cells if cell.placement == "ddr-1s"} == {
        "llamacpp",
        "tinyllama",
        "vllm",
    }


def test_campaign_rejects_unknown_shape_and_duplicates(tmp_path: Path) -> None:
    root = _copy_configs(tmp_path)
    path = c.config_path("campaign", "pilot", root)
    _edit(path, lambda d: d["matrix"][1]["suites"][0].update(shapes=["128x129"]))
    with pytest.raises(c.ConfigError, match="no shape"):
        c.expand_campaign(c.load_campaign("pilot", root), root)
    _edit(path, lambda d: d["matrix"][1]["suites"][0].update(shapes=["128x128"]))
    _edit(path, lambda d: d["matrix"].append(d["matrix"][0]))
    with pytest.raises(c.ConfigError, match="listed twice"):
        c.expand_campaign(c.load_campaign("pilot", root), root)


def test_cell_id_and_run_id_format() -> None:
    cell = c.Cell(
        engine="vllm-hbm",
        model="llama-3.1-8b",
        checkpoint="q8",
        placement="hbm-2s",
        suite="prefill-sweep",
        shape_id="2048x1",
        input_tokens=2048,
        output_tokens=1,
    )
    assert cell.cell_id == "vllm-hbm_llama-3.1-8b_q8_hbm-2s_prefill-sweep-2048x1"
    assert cell.context_cap == 2176
    assert cell.amx_expected == {"prefill": True, "decode": False}
    started = datetime(2026, 12, 1, 9, 5, 7, tzinfo=timezone(timedelta(hours=1)))
    run_id = cell.run_id(started)
    assert run_id == "vllm-hbm_llama-3.1-8b_q8_hbm-2s_prefill-sweep-2048x1_20261201T080507Z"
    parts = c.parse_run_id(run_id)
    names = ("engine", "model", "checkpoint", "placement", "suite")
    expected = ["vllm-hbm", "llama-3.1-8b", "q8", "hbm-2s", "prefill-sweep"]
    assert [parts[name] for name in names] == expected
    assert (parts["input"], parts["output"], parts["suffix"]) == (2048, 1, None)
    assert parts["started"] == started
    assert c.parse_run_id(run_id + "-2")["suffix"] == 2
    for bad in (run_id + "-1", run_id.replace("Z", ""), run_id.replace("_q8_", "_q4_")):
        with pytest.raises(ValueError):
            c.parse_run_id(bad)
    with pytest.raises(ValueError, match="timezone"):
        cell.run_id(datetime(2026, 12, 1))
    with pytest.raises(ValueError):
        c.Cell("vllm_hbm", "m", "q8", "p", "s", "x", 1, 1)
    fp32 = c.Cell("llamacpp", "llama-3.2-1b", "fp32", "ddr-1s", "smoke", "32x8", 32, 8)
    assert fp32.amx_expected == {"prefill": False, "decode": False}


# --- R-2 (F2): the campaign protocol's optional placement_threshold ---


def test_shipped_campaigns_set_the_placement_threshold_and_the_default_stays_null() -> None:
    """ADR-042 (2026-12-01): 0.70 in every shipped campaign, from the first cluster shares.
    A run with no campaign uses `Protocol()`, whose threshold stays null: nothing is invented
    for ad-hoc runs."""
    for key in c.config_keys("campaign"):
        protocol = c.load_campaign(key).protocol
        assert protocol.placement_threshold == 0.70
        assert protocol.to_dict()["placement_threshold"] == 0.70
    assert c.Protocol().placement_threshold is None


@pytest.mark.parametrize("value", [0.9, 1, None])
def test_placement_threshold_accepts_a_share_or_null(tmp_path: Path, value) -> None:
    root = _copy_configs(tmp_path)
    path = c.config_path("campaign", "pilot", root)
    _edit(path, lambda d: d["protocol"].update(placement_threshold=value))
    protocol = c.load_campaign("pilot", root).protocol
    assert protocol.placement_threshold == value


@pytest.mark.parametrize("value", [0, -0.1, 1.5, True, "0.9", float("nan")])
def test_placement_threshold_outside_0_1_is_refused(tmp_path: Path, value) -> None:
    root = _copy_configs(tmp_path)
    path = c.config_path("campaign", "pilot", root)
    _edit(path, lambda d: d["protocol"].update(placement_threshold=value))
    with pytest.raises(c.ConfigError, match="placement_threshold"):
        c.load_campaign("pilot", root)
