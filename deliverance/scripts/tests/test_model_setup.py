"""CPU-only tests for model_setup.py and the strict-load guard in offline_inference.py.

    source .venv/bin/activate
    python -m pytest -q deliverance/scripts/tests/test_model_setup.py
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
import model_setup as ms  # noqa: E402

REPO_DESCRIPTORS = os.path.join(ms.REPO_DIR, "deliverance", "models")


def write_descriptor(root, repo, **overrides):
    fields = {"hf_repo": repo, "converter": "bridge", "architecture": "FooForCausalLM",
              "tokenizer_type": "HuggingFaceTokenizer", "megatron_args": ["--num-layers", "2"]}
    fields.update(overrides)
    path = os.path.join(root, *repo.split("/")) + ".toml"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = [f"{k} = {json.dumps(v)}" for k, v in fields.items()]
    open(path, "w").write("\n".join(lines) + "\n")
    return path


def make_legacy(ckpt, tp, pp, ep):
    it = os.path.join(ckpt, "iter_0000001")
    for shard in ms.legacy_shards(tp, pp, ep):
        os.makedirs(os.path.join(it, shard))
        open(os.path.join(it, shard, "model_optim_rng.pt"), "w").write("x")
    open(os.path.join(ckpt, "latest_checkpointed_iteration.txt"), "w").write("1\n")


def make_distributed(ckpt, step="0"):
    it = os.path.join(ckpt, f"iter_{int(step):07d}")
    os.makedirs(it)
    open(os.path.join(it, "metadata.json"), "w").write("{}")
    open(os.path.join(ckpt, "latest_checkpointed_iteration.txt"), "w").write(step)


@pytest.fixture
def descriptors(tmp_path, monkeypatch):
    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setattr(ms, "DESCRIPTOR_DIR", str(root))
    return str(root)


# --- descriptors ---


@pytest.mark.parametrize("repo", ["mistralai/Mixtral-8x7B-v0.1", "Qwen/Qwen3-30B-A3B"])
def test_repo_descriptors_are_valid(repo):
    d = ms.find_descriptor(repo, REPO_DESCRIPTORS)
    assert d is not None and d.hf_repo == repo


def test_launcher_owned_and_training_flags_rejected(descriptors):
    for flag in ("--moe-token-dispatcher-type", "--bf16", "--sequence-parallel"):
        path = write_descriptor(descriptors, "org/m", megatron_args=[flag, "x"])
        with pytest.raises(ms.SetupError, match=flag):
            ms.load_descriptor(path)


def test_bad_converter_and_unknown_key(descriptors):
    with pytest.raises(ms.SetupError, match="converter must be one of"):
        ms.load_descriptor(write_descriptor(descriptors, "org/a", converter="modelopt"))
    with pytest.raises(ms.SetupError, match="unknown keys"):
        ms.load_descriptor(write_descriptor(descriptors, "org/b", extra="x"))


def test_descriptor_repo_must_match_path(descriptors):
    write_descriptor(descriptors, "org/a", hf_repo="org/other")
    with pytest.raises(ms.SetupError, match="expected 'org/a'"):
        ms.find_descriptor("org/a", descriptors)


# --- checkpoints ---


def test_checkpoint_name_per_converter():
    assert ms.checkpoint_name("Qwen/Qwen3-30B-A3B", "bridge", 1, 1, 8) == "qwen3-30b-a3b"
    assert (ms.checkpoint_name("mistralai/Mixtral-8x7B-v0.1", "tools_checkpoint", 1, 1, 8)
            == "mixtral-8x7b-v0.1-tp1-pp1-ep8")


def test_inspect_formats(tmp_path):
    make_legacy(str(tmp_path / "leg"), 1, 1, 8)
    assert ms.inspect_checkpoint(str(tmp_path / "leg"), 1, 1, 8) == "legacy"
    with pytest.raises(ms.SetupError, match="layout does not match TP=2 PP=1 EP=8"):
        ms.inspect_checkpoint(str(tmp_path / "leg"), 2, 1, 8)
    with pytest.raises(ms.SetupError, match="has 8 shard directories but .* expects 4"):
        ms.inspect_checkpoint(str(tmp_path / "leg"), 1, 1, 4)
    make_distributed(str(tmp_path / "dist"))  # Bridge saves at iteration 0
    assert ms.inspect_checkpoint(str(tmp_path / "dist"), 4, 1, 2) == "distributed"


def test_old_and_missing_sidecar(tmp_path):
    ckpt = str(tmp_path)
    assert ms.read_sidecar(ckpt)["converter"] is None
    json.dump({"tokenizer_type": "Llama2Tokenizer", "tokenizer_model": "/t"},
              open(os.path.join(ckpt, ms.OLD_SIDECAR), "w"))
    s = ms.read_sidecar(ckpt)
    assert s["converter"] == "tools_checkpoint" and s["megatron_args"] == []


# --- ensure ---


def test_ensure_bridge_checkpoint_uses_sidecar_args(tmp_path, descriptors):
    root = tmp_path / "ckpts"
    ckpt = root / "m"
    make_distributed(str(ckpt))
    tok = tmp_path / "tok"
    tok.mkdir()
    json.dump({"converter": "bridge", "megatron_args": ["--qk-layernorm"],
               "tokenizer_type": "HuggingFaceTokenizer", "tokenizer_model": str(tok)},
              open(ckpt / ms.SIDECAR, "w"))
    write_descriptor(descriptors, "org/M", megatron_args=["--qk-layernorm"])
    r = ms.ensure("org/M", 1, 1, 8, str(root), "/nonexistent")
    assert r["checkpoint"] == str(ckpt) and r["source"] == "hf"
    assert r["megatron_args"] == ["--qk-layernorm"]
    assert r["use_checkpoint_args"] is False and r["dist_ckpt_strictness"] == "raise_all"
    assert r["tokenizer_model"] == str(tok)


def test_ensure_legacy_uses_checkpoint_args(tmp_path):
    make_legacy(str(tmp_path / "leg"), 1, 1, 8)
    r = ms.ensure(str(tmp_path / "leg"), 1, 1, 8, str(tmp_path), "/nonexistent")
    assert r["format"] == "legacy" and r["use_checkpoint_args"] is True
    assert r["megatron_args"] == [] and r["source"] == "path"


def test_ensure_hf_without_descriptor(tmp_path, descriptors):
    with pytest.raises(ms.SetupError, match="no descriptor for org/none"):
        ms.ensure("org/none", 1, 1, 8, str(tmp_path), "/nonexistent")


def test_ensure_dry_run_plans_download_and_conversion(tmp_path, descriptors, monkeypatch,
                                                      capsys):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(ms, "cached_snapshot", lambda repo, include: None)
    write_descriptor(descriptors, "org/M")
    root = tmp_path / "ckpts"
    root.mkdir()
    r = ms.ensure("org/M", 1, 1, 8, str(root), "/venv", dry_run=True)
    err = capsys.readouterr().err
    assert "Download: hf download org/M" in err
    assert "convert_bridge.py <hub snapshot of org/M>" in err and str(root / "m.incoming") in err
    assert r["format"] is None and r["megatron_args"] == ["--num-layers", "2"]
    assert not (root / "m").exists()


def test_check_config_rejects_wrong_architecture(tmp_path, descriptors):
    d = ms.load_descriptor(write_descriptor(descriptors, "org/M"))
    cfg = tmp_path / "config.json"
    json.dump({"architectures": ["BarForCausalLM"]}, open(cfg, "w"))
    with pytest.raises(ms.SetupError, match="do not include 'FooForCausalLM'"):
        ms.check_config(d, str(cfg), 8, "/nonexistent")


def test_missing_files(tmp_path):
    hf = str(tmp_path)
    assert set(ms.missing_files(hf, "Llama2Tokenizer")) == {
        "config.json", "model.safetensors.index.json", "tokenizer.model"}
    for f in ("config.json", "tokenizer.json"):
        open(os.path.join(hf, f), "w").write("{}")
    json.dump({"weight_map": {"a": "s1.safetensors"}},
              open(os.path.join(hf, "model.safetensors.index.json"), "w"))
    assert ms.missing_files(hf, "HuggingFaceTokenizer") == ["s1.safetensors"]


# --- strict-load guard (offline_inference.py) ---


def test_guard_strict_load():
    import offline_inference as oi

    def clean():
        print("loaded")
        return 7

    def fell_back():
        print("load_return: _IncompatibleKeys(missing_keys=['x'])")

    assert oi.guard_strict_load(clean)() == 7
    with pytest.raises(RuntimeError, match="fell back to non-strict"):
        oi.guard_strict_load(fell_back)()
