# ruff: noqa: E501
"""`bench prepare` (WP-3.5): no network, no weights, no real conversion.

Mocked: the Hugging Face Hub (`FakeHub` below: listing, snapshot, single file), and the conversion
subprocesses (`bench.prepare._run`: the fake writes a synthetic GGUF / v3 header where
`convert_hf_to_gguf.py` and `tools/export.py` would, and runs the real `tools/repack_q8.py` in
process). Everything else is real: config loading, revision recording, snapshot validation, tokenizer
hash check, hashing, staging, artifact.json and its read-back through `bench.artifacts`."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")

from bench import artifacts, config, prepare  # noqa: E402
from bench.cli import main  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import repack_q8  # noqa: E402
from test_repack_q8 import Arch, build_gguf, v3_fp32_header  # noqa: E402

NOW = datetime(2026, 12, 1, 9, 30, tzinfo=timezone.utc)
ARCH = Arch()
TOKENIZER = b'{"stand-in": "tokenizer.json"}'
TOKENIZER_SHA = hashlib.sha256(TOKENIZER).hexdigest()
SECRET = "hf_THIS_MUST_NEVER_APPEAR_ANYWHERE"

BASE70 = ("NousResearch/Meta-Llama-3.1-70B-Instruct", "d50656ee28e2c2906d317cbbb6fcb55eb4055a84")
W8A8_70 = (
    "RedHatAI/Meta-Llama-3.1-70B-Instruct-quantized.w8a8",
    "17eefeb14e604293718630e3622875e255864d68",
)
GATED_1B = "meta-llama/Llama-3.2-1B-Instruct"
MAIN_1B = "b" * 40
W8A8_1B = (
    "RedHatAI/Llama-3.2-1B-Instruct-quantized.w8a8",
    "9c406c48910469db92b4d14df533b242717c7061",
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot_files(tag: str, tokenizer: bytes = TOKENIZER) -> dict[str, bytes]:
    return {
        "config.json": b'{"model_type": "llama"}',
        "tokenizer.json": tokenizer,
        "model-00001-of-00002.safetensors": (tag + "-weights-1").encode() * 50,
        "model-00002-of-00002.safetensors": (tag + "-weights-2").encode() * 70,
        "original/consolidated.00.pth": b"never downloaded",
    }


class FakeHub:
    """The Hub as `bench.prepare.Hub` sees it. Records every call and the token it was given."""

    def __init__(
        self, tmp: Path, repos: dict[tuple[str, str], dict[str, bytes]], main_sha: str = MAIN_1B
    ):
        self.cache = tmp / "hf"
        self.repos = repos
        self.main_sha = main_sha
        self.calls: list[tuple[str, ...]] = []
        self.tokens: list[str | None] = []
        self.drop: set[str] = set()  # listed but not downloaded
        self.shorten: set[str] = set()  # downloaded one byte short
        self.lfs_lie: set[str] = set()  # the listing carries a wrong LFS sha256

    def resolve(self, repo: str, revision: str, token: str | None) -> str:
        self.calls.append(("resolve", repo, revision))
        self.tokens.append(token)
        return self.main_sha

    def _files(self, repo: str, revision: str) -> dict[str, bytes]:
        try:
            return self.repos[(repo, revision)]
        except KeyError:
            raise prepare.PrepareError(f"unknown repo {repo}@{revision}") from None

    def listing(self, repo: str, revision: str, token: str | None) -> dict[str, prepare.RepoFile]:
        self.calls.append(("listing", repo, revision))
        self.tokens.append(token)
        out = {}
        for name, data in self._files(repo, revision).items():
            lfs = sha(data) if name.endswith(".safetensors") else None
            if name in self.lfs_lie:
                lfs = "0" * 64
            out[name] = prepare.RepoFile(len(data), lfs)
        return out

    def _write(self, repo: str, revision: str, names: list[str]) -> Path:
        root = self.cache / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
        files = self._files(repo, revision)
        for name in names:
            if name in self.drop:
                continue
            data = files[name][:-1] if name in self.shorten else files[name]
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(data)
        return root

    def snapshot(self, repo: str, revision: str, token: str | None) -> Path:
        self.calls.append(("snapshot", repo, revision))
        self.tokens.append(token)
        wanted = [n for n in self._files(repo, revision) if not n.startswith("original/")]
        return self._write(repo, revision, wanted)

    def file(self, repo: str, revision: str, name: str, token: str | None) -> Path:
        self.calls.append(("file", repo, revision, name))
        self.tokens.append(token)
        return self._write(repo, revision, [name]) / name

    def kinds(self) -> list[str]:
        return [c[0] for c in self.calls]


@pytest.fixture
def configs(tmp_path: Path) -> Path:
    """A writable copy of configs/ (record-revision edits it), with the 1B back in its state before
    the first `bench prepare`: the repository pins the revision that the first real preparation
    recorded (2026-12-01), and these tests are about that first preparation."""
    shutil.copytree(
        ROOT / "configs", tmp_path / "cfg" / "configs", ignore=shutil.ignore_patterns("cluster")
    )
    model = tmp_path / "cfg" / "configs" / "models" / "llama-3.2-1b.yaml"
    model.write_text(
        re.sub(
            r"9213176726f574b556790deb65791e0c5aa438b6[ \t]*# recorded by[^\n]*",
            "null",
            model.read_text(encoding="utf-8"),
        ),
        encoding="utf-8",
    )
    return tmp_path / "cfg"


@pytest.fixture
def manifests(tmp_path: Path) -> Path:
    return write_index(
        tmp_path / "manifests", {"llama-3.1-70b": TOKENIZER_SHA, "llama-3.2-1b": TOKENIZER_SHA}
    )


def write_index(root: Path, hashes: dict[str, str]) -> Path:
    (root / "natural-v1").mkdir(parents=True, exist_ok=True)
    models = {
        k: {"manifest": "x.json", "tokenizer": {"json_sha256": v, "official": False}}
        for k, v in hashes.items()
    }
    (root / "natural-v1" / "index.json").write_text(
        json.dumps({"models": models}), encoding="utf-8"
    )
    return root


@pytest.fixture
def hub70(tmp_path: Path) -> FakeHub:
    return FakeHub(
        tmp_path,
        {
            BASE70: snapshot_files("base70"),
            W8A8_70: snapshot_files("w8a8-70", tokenizer=b'{"other": "tokenizer"}'),
        },
    )


@pytest.fixture
def trees(tmp_path: Path) -> tuple[Path, Path]:
    llamacpp, tinyllama = tmp_path / "llama.cpp", tmp_path / "TinyLlama.c"
    (tinyllama / "tools").mkdir(parents=True)
    llamacpp.mkdir()
    (llamacpp / "convert_hf_to_gguf.py").write_text("# stand-in\n")
    (tinyllama / "tools" / "export.py").write_text("# stand-in\n")
    return llamacpp, tinyllama


@pytest.fixture
def commands(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], dict[str, str]]]:
    """Replace the conversion subprocess; record (argv, env) of every call."""
    seen: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(command, log, env=None):  # noqa: ANN001
        seen.append((list(command), dict(env or {})))
        script = Path(command[1]).name
        if script == "convert_hf_to_gguf.py":
            out = Path(command[command.index("--outfile") + 1])
            outtype = command[command.index("--outtype") + 1]
            if outtype == "q8_0":
                build_gguf(out, ARCH, tied=False)
            else:
                writer = gguf.GGUFWriter(out, "llama")
                writer.add_tensor("output_norm.weight", __import__("numpy").ones(4, "float32"))
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
        elif script == "export.py":
            Path(command[2]).write_bytes(v3_fp32_header(ARCH, shared=False) + b"\0" * 64)
        elif script == "repack_q8.py":
            assert repack_q8.main(command[2:]) == 0
        else:  # pragma: no cover
            raise AssertionError(command)

    monkeypatch.setattr(prepare, "_run", fake_run)
    return seen


def run(
    configs,
    tmp_path,
    hub,
    trees,
    manifests,
    checkpoint="fp32",
    engines=None,
    model="llama-3.1-70b",
    **kw,
):
    llamacpp, tinyllama = trees
    kw.setdefault("record", False)
    return prepare.prepare(
        model,
        checkpoint,
        engines,
        llamacpp_source=llamacpp,
        tinyllama_source=tinyllama,
        config_root=configs,
        store=tmp_path / "models",
        manifests_root=manifests,
        hub=hub,
        now=NOW,
        **kw,
    )


# --- gated repositories and credentials ---------------------------------------------------------


def test_gated_repo_without_token_says_needs_hf_token_and_leaves_nothing(
    configs, tmp_path, trees, manifests, monkeypatch
):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    hub = FakeHub(tmp_path, {})
    with pytest.raises(prepare.NeedsToken, match="needs HF_TOKEN"):
        run(configs, tmp_path, hub, trees, manifests, model="llama-3.2-1b")
    assert hub.calls == []  # no network at all
    assert not (tmp_path / "models").exists()  # no partial artifact, no directory
    assert not (tmp_path / "hf").exists()


def test_empty_token_counts_as_absent(configs, tmp_path, trees, manifests, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "")
    with pytest.raises(prepare.NeedsToken):
        run(configs, tmp_path, FakeHub(tmp_path, {}), trees, manifests, model="llama-3.2-1b")


def test_only_the_official_namespace_is_gated():
    assert prepare.is_gated("meta-llama/Llama-3.1-8B-Instruct")
    assert not prepare.is_gated("NousResearch/Meta-Llama-3.1-70B-Instruct")
    assert not prepare.is_gated("RedHatAI/Llama-3.2-1B-Instruct-quantized.w8a8")


def test_cli_prepare_reports_needs_hf_token(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("BENCH_CACHE", str(tmp_path / "cache"))
    argv = ["prepare", "llama-3.2-1b", "--checkpoint", "fp32", "--engine", "vllm"]
    assert main(argv) == 2
    assert "needs HF_TOKEN" in capsys.readouterr().err
    assert not (tmp_path / "cache" / "models").exists()


def test_token_reaches_the_hub_but_is_never_written_logged_or_passed_on(
    configs, tmp_path, trees, manifests, monkeypatch, commands, caplog, capsys
):
    monkeypatch.setenv("HF_TOKEN", SECRET)
    hub = FakeHub(
        tmp_path, {(GATED_1B, MAIN_1B): snapshot_files("1b"), W8A8_1B: snapshot_files("w", b"x")}
    )
    caplog.set_level(logging.DEBUG)
    run(
        configs,
        tmp_path,
        hub,
        trees,
        manifests,
        model="llama-3.2-1b",
        record=True,
        engines=["llamacpp", "vllm"],
    )
    assert set(hub.tokens) == {SECRET}  # used for the gated repo
    for argv, env in commands:
        assert SECRET not in " ".join(argv) and SECRET not in env.values()
        assert "HF_TOKEN" not in env and env["HF_HUB_OFFLINE"] == "1"
    out = capsys.readouterr()
    assert SECRET not in out.out + out.err + caplog.text
    for path in (tmp_path / "models").rglob("*"):
        if path.is_file() and path.stat().st_size < 10_000:
            assert SECRET.encode() not in path.read_bytes(), path
    assert SECRET not in (configs / "configs/models/llama-3.2-1b.yaml").read_text()


# --- revisions -----------------------------------------------------------------------------------


def test_null_revision_fails_prepare_and_names_the_flag(
    configs, tmp_path, trees, manifests, monkeypatch
):
    monkeypatch.setenv("HF_TOKEN", SECRET)
    hub = FakeHub(tmp_path, {})
    before = (configs / "configs/models/llama-3.2-1b.yaml").read_text()
    with pytest.raises(prepare.PrepareError, match="--record-revision") as err:
        run(configs, tmp_path, hub, trees, manifests, model="llama-3.2-1b")
    assert MAIN_1B in str(err.value)  # what main is now, so the user can judge
    assert hub.kinds() == ["resolve"]  # nothing downloaded
    assert (configs / "configs/models/llama-3.2-1b.yaml").read_text() == before
    assert not (tmp_path / "models").exists()


def test_record_revision_writes_only_the_revision_lines_and_the_result_loads(
    configs, tmp_path, trees, manifests, monkeypatch, commands
):
    monkeypatch.setenv("HF_TOKEN", SECRET)
    path = configs / "configs/models/llama-3.2-1b.yaml"
    before = path.read_text().splitlines()
    hub = FakeHub(tmp_path, {(GATED_1B, MAIN_1B): snapshot_files("1b")})
    results = run(
        configs,
        tmp_path,
        hub,
        trees,
        manifests,
        model="llama-3.2-1b",
        record=True,
        engines=["llamacpp"],
    )
    assert [r[:2] for r in results] == [("llamacpp", "prepared")]
    after = path.read_text().splitlines()
    changed = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
    assert len(before) == len(after) and len(changed) == 7  # model, tokenizer, 5 own-repo artifacts
    assert all(MAIN_1B in b and "null" in a for a, b in changed)
    model = config.load_model("llama-3.2-1b", configs)
    assert model.revision == model.tokenizer.revision == MAIN_1B
    assert model.artifact("q8", "llamacpp").source_revision == MAIN_1B
    # the RedHatAI W8A8 pin and the hand-written comments are untouched
    assert model.artifact("q8", "vllm").source_revision == W8A8_1B[1]
    assert "# Llama 3.2 1B Instruct: local development" in after[0]
    # a second call needs no flag any more
    run(configs, tmp_path, hub, trees, manifests, model="llama-3.2-1b", engines=["llamacpp"])


def test_record_revision_is_not_written_when_the_tokenizer_is_refused(
    configs, tmp_path, trees, monkeypatch
):
    monkeypatch.setenv("HF_TOKEN", SECRET)
    path = configs / "configs/models/llama-3.2-1b.yaml"
    before = path.read_text()
    bad = write_index(tmp_path / "other", {"llama-3.2-1b": "f" * 64})
    hub = FakeHub(tmp_path, {(GATED_1B, MAIN_1B): snapshot_files("1b")})
    with pytest.raises(prepare.TokenizerMismatch):
        run(configs, tmp_path, hub, trees, bad, model="llama-3.2-1b", record=True)
    assert path.read_text() == before
    assert "snapshot" not in hub.kinds()


def test_record_revision_with_a_pinned_revision_changes_nothing(
    configs, tmp_path, trees, manifests, hub70, commands
):
    path = configs / "configs/models/llama-3.1-70b.yaml"
    before = path.read_text()
    run(configs, tmp_path, hub70, trees, manifests, engines=["llamacpp"], record=True)
    assert path.read_text() == before
    assert "resolve" not in hub70.kinds()


def test_record_revision_text_leaves_other_repos_and_comments_alone():
    text = (
        "revision: null   # gated\n"
        "hf_id: a/b\n"
        "tokenizer:\n  hf_id: a/b\n  revision: null\n"
        "checkpoints:\n  q8:\n    x:\n      source_repo: a/b\n      source_revision: null\n"
        "    y:\n      source_repo: c/d\n      source_revision: null   # not ours\n"
    )
    new, changed = prepare.record_revision_text(text, "a/b", "c" * 40, "2026-12-01")
    assert changed == 3
    assert new.count("null") == 1 and "# not ours" in new


# --- snapshot completeness -----------------------------------------------------------------------


def _expect(configs, tmp_path, hub, trees, manifests, **kw):
    return run(configs, tmp_path, hub, trees, manifests, engines=["vllm"], **kw)


def test_incomplete_snapshot_is_refused_and_leaves_no_artifact(
    configs, tmp_path, trees, manifests, hub70
):
    hub70.drop.add("model-00002-of-00002.safetensors")
    with pytest.raises(prepare.PrepareError, match="incomplete snapshot.*model-00002.*missing"):
        _expect(configs, tmp_path, hub70, trees, manifests)
    assert not list((tmp_path / "models").rglob("artifact.json"))
    assert not any(p.name.startswith(".") for p in (tmp_path / "models").rglob("*"))


def test_truncated_file_is_refused(configs, tmp_path, trees, manifests, hub70):
    hub70.shorten.add("model-00001-of-00002.safetensors")
    with pytest.raises(prepare.PrepareError, match="model-00001.*bytes, the Hub lists"):
        _expect(configs, tmp_path, hub70, trees, manifests)


def test_original_consolidated_weights_are_not_required(configs, tmp_path, trees, manifests, hub70):
    (status,) = [r[1] for r in _expect(configs, tmp_path, hub70, trees, manifests)]
    assert status == "prepared"
    art = artifacts.load_model_artifact("llama-3.1-70b", "fp32", "vllm", tmp_path / "models")
    assert not any(k.startswith("original/") for k in art.record["files"])


def test_validate_snapshot_reports_every_problem(tmp_path):
    (tmp_path / "a").write_bytes(b"123")
    listing = {
        "a": prepare.RepoFile(4, None),
        "b": prepare.RepoFile(1, None),
        "original/x": prepare.RepoFile(9, None),
    }
    with pytest.raises(prepare.PrepareError) as err:
        prepare.validate_snapshot(tmp_path, listing)
    assert "a: 3 bytes" in str(err.value) and "b: missing" in str(err.value)
    assert "original" not in str(err.value)


# --- tokenizer hash (VALIDATION V-WL-2) ------------------------------------------------------------


def test_tokenizer_mismatch_refuses_before_any_weights_are_downloaded(
    configs, tmp_path, trees, hub70
):
    bad = write_index(tmp_path / "other", {"llama-3.1-70b": "a" * 64})
    with pytest.raises(prepare.TokenizerMismatch) as err:
        run(configs, tmp_path, hub70, trees, bad, engines=["llamacpp"])
    text = str(err.value)
    assert TOKENIZER_SHA in text and "a" * 64 in text and "finding" in text
    assert hub70.kinds() == ["file"]  # only tokenizer.json was fetched
    assert not (tmp_path / "models").exists()


def test_unknown_model_in_the_indexes_is_a_warning_not_a_refusal(
    configs, tmp_path, trees, hub70, commands
):
    empty = write_index(tmp_path / "other", {})
    run(configs, tmp_path, hub70, trees, empty, engines=["llamacpp"])
    art = artifacts.load_model_artifact("llama-3.1-70b", "fp32", "llamacpp", tmp_path / "models")
    assert "tokenizer_unverified" in [w["code"] for w in art.record["warnings"]]


def test_every_manifest_stream_must_agree(tmp_path):
    root = write_index(tmp_path / "m", {"k": TOKENIZER_SHA})
    (root / "other-v1").mkdir()
    (root / "other-v1" / "index.json").write_text(
        json.dumps({"models": {"k": {"tokenizer": {"json_sha256": "e" * 64, "official": True}}}})
    )
    with pytest.raises(prepare.TokenizerMismatch, match="other-v1"):
        prepare.check_tokenizer("k", TOKENIZER_SHA, root)


def test_shipped_indexes_record_the_three_models():
    for key in ("llama-3.1-70b", "llama-3.1-8b", "llama-3.2-1b"):
        assert prepare.tokenizer_expectations(key), key


# --- llama.cpp -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("checkpoint", "outtype"), [("fp32", "f32"), ("q8", "q8_0")])
def test_gguf_is_converted_straight_from_the_snapshot(
    configs, tmp_path, trees, manifests, hub70, commands, checkpoint, outtype
):
    run(configs, tmp_path, hub70, trees, manifests, checkpoint=checkpoint, engines=["llamacpp"])
    (argv, _) = commands[0]
    assert len(commands) == 1  # no F16/BF16 intermediate, no llama-quantize
    assert argv[argv.index("--outtype") + 1] == outtype
    assert all(a not in ("f16", "bf16") for a in argv) and "llama-quantize" not in " ".join(argv)
    snapshot = Path(argv[2])
    assert snapshot.parent.name == "snapshots" and snapshot.name == BASE70[1]
    assert argv[1] == str(trees[0].resolve() / "convert_hf_to_gguf.py")
    art = artifacts.load_model_artifact(
        "llama-3.1-70b", checkpoint, "llamacpp", tmp_path / "models"
    )
    gguf_file = art.file("gguf")
    assert gguf_file.name == f"llama-3.1-70b-{outtype}.gguf" and gguf_file.is_file()
    record = art.record
    assert record["files"]["gguf"]["sha256"] == sha(gguf_file.read_bytes())
    assert record["files"]["gguf"]["bytes"] == gguf_file.stat().st_size
    assert record["tools"]["convert_hf_to_gguf.py"]["outtype"] == outtype
    expected_types = {"F32": 1} if checkpoint == "fp32" else None
    if expected_types:
        assert record["gguf_tensor_types"] == expected_types
    else:
        assert set(record["gguf_tensor_types"]) == {"F32", "Q8_0"}


def test_artifact_json_carries_the_checkpoint_fields_of_the_model_config(
    configs, tmp_path, trees, manifests, hub70, commands
):
    run(configs, tmp_path, hub70, trees, manifests, checkpoint="q8", engines=["llamacpp"])
    art = artifacts.load_model_artifact("llama-3.1-70b", "q8", "llamacpp", tmp_path / "models")
    record = art.record
    wanted = config.load_model("llama-3.1-70b", configs).artifact("q8", "llamacpp")
    for name in prepare._CHECKPOINT_FIELDS:
        assert record[name] == getattr(wanted, name), name
    assert record["schema"] == "bench.artifact/1" and record["model"] == "llama-3.1-70b"
    assert record["class"] == "q8" and record["family"] == "llamacpp"
    assert record["model_revision"] == BASE70[1] == record["source_revision"]
    assert record["tokenizer_json_sha256"] == TOKENIZER_SHA
    assert record["prepared_utc"] == "2026-12-01T09:30:00Z"
    assert (
        record["warnings"][0]["code"] == "source_commit_unverified"
    )  # the stand-in tree has no .git
    assert (art.directory / "artifact.json").read_text().endswith("}\n")


def test_source_tree_commit_must_match_the_pin(
    configs, tmp_path, trees, manifests, hub70, commands
):
    llamacpp, _ = trees
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-C", str(llamacpp)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    with pytest.raises(prepare.PrepareError, match="source tree is at .*the pin is 2924a0e2"):
        run(configs, tmp_path, hub70, trees, manifests, engines=["llamacpp"])
    assert commands == []


def test_missing_source_tree_is_named_before_any_network_call(configs, tmp_path, manifests, hub70):
    with pytest.raises(prepare.PrepareError, match="--llamacpp-source"):
        prepare.prepare(
            "llama-3.1-70b", "fp32", ["llamacpp"], config_root=configs, store=tmp_path / "m",
            manifests_root=manifests, hub=hub70, now=NOW,
        )  # fmt: skip
    assert hub70.calls == []


# --- TinyLlama.c ---------------------------------------------------------------------------------


def test_tinyllama_fp32_uses_the_pinned_export_tool_on_the_snapshot(
    configs, tmp_path, trees, manifests, hub70, commands
):
    run(configs, tmp_path, hub70, trees, manifests, engines=["tinyllama"])
    argv = commands[0][0]
    assert (
        argv[1].endswith("tools/export.py") and argv[3] == "--hf" and argv[5:] == ["--version", "3"]
    )
    assert (
        Path(argv[4]).parent.name == "snapshots"
    )  # the cache layout names the model in the header
    art = artifacts.load_model_artifact("llama-3.1-70b", "fp32", "tinyllama", tmp_path / "models")
    assert art.file("checkpoint").name == "llama-3.1-70b-fp32-v3.bin"
    assert art.record["artifact"] == "tinyllama-v3" and art.record["weight_format"] == "f32"


def test_tinyllama_q8_is_the_repack_of_the_llamacpp_q8_gguf(
    configs, tmp_path, trees, manifests, hub70, commands
):
    # fp32 first (its header is reused), then both Q8 families in one call: llama.cpp is built first.
    run(configs, tmp_path, hub70, trees, manifests, engines=["tinyllama"])
    results = run(
        configs,
        tmp_path,
        hub70,
        trees,
        manifests,
        checkpoint="q8",
        engines=["llamacpp", "tinyllama"],
    )
    assert [r[0] for r in results] == ["llamacpp", "tinyllama"]
    store = tmp_path / "models"
    gguf_art = artifacts.load_model_artifact("llama-3.1-70b", "q8", "llamacpp", store)
    fp32_art = artifacts.load_model_artifact("llama-3.1-70b", "fp32", "tinyllama", store)
    art = artifacts.load_model_artifact("llama-3.1-70b", "q8", "tinyllama", store)
    record = art.record
    assert (record["weight_format"], record["group_size"], record["scale_dtype"]) == (
        "q8_0",
        32,
        "f16",
    )
    assert record["scale_storage_dtype"] == "f32"
    assert record["derived_from"]["gguf"]["sha256"] == gguf_art.record["files"]["gguf"]["sha256"]
    assert (
        record["derived_from"]["header"]["sha256"]
        == fp32_art.record["files"]["checkpoint"]["sha256"]
    )
    assert record["tools"]["repack_q8.py"]["sha256"] == sha(
        (ROOT / "tools/repack_q8.py").read_bytes()
    )
    out = art.file("checkpoint").read_bytes()
    assert (
        len(out) == record["files"]["checkpoint"]["bytes"]
        and sha(out) == record["files"]["checkpoint"]["sha256"]
    )
    # byte-level facts of the repack, on top of tests/test_repack_q8.py
    blocks = {}
    reader = gguf.GGUFReader(gguf_art.file("gguf"))
    for t in reader.tensors:
        if t.name == "blk.1.ffn_up.weight":
            blocks = t.data.reshape(-1, 34)
    assert (
        out[256 + 4 * ARCH.dim * 5 :].count(blocks[:, 2:].tobytes()) >= 1
    )  # int8 blocks appear verbatim
    assert out[36:48] == (1).to_bytes(4, "little") + (0).to_bytes(4, "little") + (32).to_bytes(
        4, "little"
    )
    assert (
        out[:36] == v3_fp32_header(ARCH, False)[:36]
        and out[48:256] == v3_fp32_header(ARCH, False)[48:]
    )
    assert len(out) == repack_q8.expected_size(
        {"dim": 64, "hidden": 128, "layers": 2, "heads": 4, "kv_heads": 2, "vocab": 96, "shared": 0}
    )


def test_tinyllama_q8_without_its_inputs_stops_before_the_network(
    configs, tmp_path, trees, manifests, hub70, commands
):
    with pytest.raises(
        prepare.PrepareError, match="tinyllama q8 needs the tinyllama fp32 artifact"
    ):
        run(
            configs,
            tmp_path,
            hub70,
            trees,
            manifests,
            checkpoint="q8",
            engines=["llamacpp", "tinyllama"],
        )
    assert hub70.calls == []
    run(configs, tmp_path, hub70, trees, manifests, engines=["tinyllama"])
    hub70.calls.clear()
    with pytest.raises(prepare.PrepareError, match="llamacpp q8 artifact"):
        run(configs, tmp_path, hub70, trees, manifests, checkpoint="q8", engines=["tinyllama"])
    assert hub70.calls == []


# --- vLLM ----------------------------------------------------------------------------------------


def test_vllm_fp32_is_the_pinned_snapshot_one_entry_per_file(
    configs, tmp_path, trees, manifests, hub70
):
    run(configs, tmp_path, hub70, trees, manifests, engines=["vllm"])
    art = artifacts.load_model_artifact("llama-3.1-70b", "fp32", "vllm", tmp_path / "models")
    record = art.record
    assert record["snapshot_dir"] == "snapshot"
    assert set(record["files"]) == {"config.json", "tokenizer.json", "model-00001-of-00002.safetensors",
                                    "model-00002-of-00002.safetensors"}  # fmt: skip
    base = snapshot_files("base70")
    for name, entry in record["files"].items():
        assert entry["path"] == f"snapshot/{name}" and entry["bytes"] == len(base[name])
        assert entry["sha256"] == sha(base[name])
        assert (art.directory / "snapshot" / name).read_bytes() == base[name]
    assert record["source_repo"] == BASE70[0] and record["source_revision"] == BASE70[1]
    assert record["weight_format"] == "f32" and record["artifact"] == "hf-snapshot"


def test_vllm_q8_is_the_w8a8_snapshot_at_its_recorded_revision(
    configs, tmp_path, trees, manifests, hub70
):
    run(configs, tmp_path, hub70, trees, manifests, checkpoint="q8", engines=["vllm"])
    record = artifacts.load_model_artifact(
        "llama-3.1-70b", "q8", "vllm", tmp_path / "models"
    ).record
    assert record["source_repo"] == W8A8_70[0] and record["source_revision"] == W8A8_70[1]
    assert record["model_revision"] == BASE70[1] and record["base_revision"] == "unstated"
    assert record["weight_format"] == "int8-w8a8-per-channel"
    assert record["tokenizer_json_sha256"] == TOKENIZER_SHA  # the base model's, which was verified
    assert [c[1:3] for c in hub70.calls if c[0] == "snapshot"] == [
        W8A8_70
    ]  # the base is not downloaded
    assert "tokenizer_differs" in [w["code"] for w in record["warnings"]]
    assert record["files"]["tokenizer.json"]["sha256"] == sha(b'{"other": "tokenizer"}')


def test_a_wrong_lfs_hash_is_refused(configs, tmp_path, trees, manifests, hub70):
    hub70.lfs_lie.add("model-00001-of-00002.safetensors")
    with pytest.raises(prepare.PrepareError, match="differs from the Hub's LFS id"):
        run(configs, tmp_path, hub70, trees, manifests, engines=["vllm"])
    assert not list((tmp_path / "models").rglob("artifact.json"))


# --- never overwrite; no partial artifacts ---------------------------------------------------------


def test_second_run_verifies_and_skips(configs, tmp_path, trees, manifests, hub70, commands):
    first = run(configs, tmp_path, hub70, trees, manifests, engines=["llamacpp"])
    assert first[0][1] == "prepared" and len(commands) == 1
    second = run(configs, tmp_path, hub70, trees, manifests, engines=["llamacpp"])
    assert second[0][1] == "up-to-date" and len(commands) == 1  # the converter did not run again


def test_a_modified_artifact_is_refused_and_untouched(
    configs, tmp_path, trees, manifests, hub70, commands
):
    run(configs, tmp_path, hub70, trees, manifests, engines=["llamacpp"])
    art = artifacts.load_model_artifact("llama-3.1-70b", "fp32", "llamacpp", tmp_path / "models")
    art.file("gguf").write_bytes(b"tampered")
    with pytest.raises(prepare.PrepareError, match="gguf: size changed.*never overwritten"):
        run(configs, tmp_path, hub70, trees, manifests, engines=["llamacpp"])
    assert art.file("gguf").read_bytes() == b"tampered" and len(commands) == 1


def test_move_aside_keeps_the_old_artifact_under_a_stamped_name(
    configs, tmp_path, trees, manifests, hub70, commands
):
    run(configs, tmp_path, hub70, trees, manifests, engines=["llamacpp"])
    art = artifacts.load_model_artifact("llama-3.1-70b", "fp32", "llamacpp", tmp_path / "models")
    old = art.file("gguf").read_bytes()
    art.file("gguf").write_bytes(b"tampered")
    results = run(configs, tmp_path, hub70, trees, manifests, engines=["llamacpp"], move_aside=True)
    assert results[0][1] == "prepared" and len(commands) == 2
    parked = art.directory.with_name("llamacpp.20261201T093000Z")
    assert (parked / next(iter(parked.glob("*.gguf"))).name).read_bytes() == b"tampered"
    assert (
        artifacts.load_model_artifact("llama-3.1-70b", "fp32", "llamacpp", tmp_path / "models")
        .file("gguf")
        .read_bytes()
        == old
    )


def test_a_directory_without_artifact_json_is_unproven_and_refused(
    configs, tmp_path, trees, manifests, hub70, commands
):
    target = artifacts.model_dir("llama-3.1-70b", "fp32", "llamacpp", tmp_path / "models")
    target.mkdir(parents=True)
    (target / "stray.gguf").write_bytes(b"?")
    with pytest.raises(prepare.PrepareError, match="unproven"):
        run(configs, tmp_path, hub70, trees, manifests, engines=["llamacpp"])
    assert (target / "stray.gguf").exists() and commands == []


def test_a_failed_conversion_leaves_no_partial_artifact(
    configs, tmp_path, trees, manifests, hub70, monkeypatch
):
    def broken(command, log, env=None):  # noqa: ANN001
        Path(command[command.index("--outfile") + 1]).write_bytes(b"half")
        raise prepare.PrepareError("convert_hf_to_gguf.py failed with exit 1")

    monkeypatch.setattr(prepare, "_run", broken)
    with pytest.raises(prepare.PrepareError, match="failed with exit 1"):
        run(configs, tmp_path, hub70, trees, manifests, engines=["llamacpp"])
    leftovers = [
        p for p in (tmp_path / "models").rglob("*") if p.is_file() or p.name.startswith(".")
    ]
    assert leftovers == []
    with pytest.raises(
        artifacts.ArtifactMissing, match="bench prepare llama-3.1-70b --checkpoint fp32"
    ):
        artifacts.load_model_artifact("llama-3.1-70b", "fp32", "llamacpp", tmp_path / "models")


# --- the shipped configs -------------------------------------------------------------------------


@pytest.mark.parametrize("key", config.config_keys("model"))
def test_every_shipped_model_can_be_planned(key):
    model = config.load_model(key)
    for checkpoint in config.CHECKPOINT_CLASSES:
        repos = prepare._needed_repos(model, checkpoint, prepare.FAMILY_ORDER)
        assert repos[0] == model.hf_id
        for family in prepare.FAMILY_ORDER:
            art = model.artifact(checkpoint, family)
            assert art.source_repo in {model.hf_id, repos[-1]}
    assert prepare.is_gated(model.hf_id) is (model.mirror_of is None)
