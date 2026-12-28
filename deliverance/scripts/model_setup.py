"""Resolve --model to a Megatron checkpoint, downloading and converting it first if needed.

Called by run_moe_inference.sh; it can also run alone (from <MEGATRON_ROOT>, .venv active):

    python deliverance/scripts/model_setup.py ensure --model Qwen/Qwen3-30B-A3B --dry-run

--model is resolved in this order:
  1. a path to a Megatron checkpoint directory;
  2. a checkpoint name under the checkpoint root;
  3. a Hugging Face repo ID (org/name). Its descriptor, deliverance/models/<org>/<name>.toml,
     names the converter and the Megatron architecture args. If the checkpoint does not exist,
     the model is downloaded into the HF hub cache and converted:
       - converter "tools_checkpoint": tools/checkpoint/convert.py (Mixtral only) into a legacy
         checkpoint <root>/<name>-tp<T>-pp<P>-ep<E>; runs in this Python (.venv);
       - converter "bridge": Megatron-Bridge (deliverance/scripts/convert_bridge.py) into a
         torch_dist checkpoint <root>/<name>; runs in the Bridge venv
         ($DELIVERANCE_BRIDGE_VENV, default /depot/deliverance/venvs/bridge).
     Conversion writes <ckpt>.incoming, verifies it, writes the sidecar deliverance_model.json
     (source, tokenizer, frozen Megatron args), then renames it into place.

The result (checkpoint, format, tokenizer, Megatron args, load settings) is written as JSON to
--emit-json for the launcher. Progress and errors go to stderr; errors exit with status 2.
See deliverance/docs/moe-inference.md.
"""

import argparse
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
DESCRIPTOR_DIR = os.environ.get(
    "DELIVERANCE_MODEL_DESCRIPTORS", os.path.join(REPO_DIR, "deliverance", "models")
)
DEFAULT_CKPT_ROOT = "/depot/shared/megatron-checkpoints"
DEFAULT_BRIDGE_VENV = "/depot/deliverance/venvs/bridge"
UPSTREAM_PRESETS = "examples/post_training/modelopt/conf/"
SIDECAR = "deliverance_model.json"
OLD_SIDECAR = "deliverance_source.json"  # written by the former prepare_checkpoint.sh
CONVERTERS = ("tools_checkpoint", "bridge")
HF_ID = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
DEFAULT_HF_INCLUDE = ["*.json", "*.safetensors", "tokenizer.model", "*.txt"]

# Set by run_moe_inference.sh (or not meaningful for inference); a descriptor must not set them,
# so runs of different models stay comparable.
LAUNCHER_OWNED = {
    "--load", "--use-checkpoint-args", "--dist-ckpt-strictness",
    "--tensor-model-parallel-size", "--pipeline-model-parallel-size",
    "--expert-model-parallel-size", "--micro-batch-size", "--moe-token-dispatcher-type",
    "--transformer-impl", "--bf16", "--fp16", "--tokenizer-type", "--tokenizer-model",
}
TRAINING_ONLY = {
    "--save-interval", "--sequence-parallel", "--moe-aux-loss-coeff",
    "--moe-router-load-balancing-type",
}


class SetupError(Exception):
    """A problem the user has to fix; reported as 'Error: ...' with exit status 2."""


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# --- Descriptors -----------------------------------------------------------------------------


@dataclass
class Descriptor:
    path: str
    hf_repo: str
    converter: str
    architecture: str
    tokenizer_type: str
    megatron_args: list = field(default_factory=list)
    hf_include: list = field(default_factory=lambda: list(DEFAULT_HF_INCLUDE))


def load_descriptor(path: str) -> Descriptor:
    """Read and validate one descriptor file."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    known = {"hf_repo", "converter", "architecture", "tokenizer_type", "megatron_args",
             "hf_include"}
    unknown = sorted(set(data) - known)
    if unknown:
        raise SetupError(f"{path}: unknown keys {unknown}")
    for key in ("hf_repo", "converter", "architecture", "tokenizer_type"):
        if not isinstance(data.get(key), str) or not data[key]:
            raise SetupError(f"{path}: '{key}' must be a non-empty string")
    if data["converter"] not in CONVERTERS:
        raise SetupError(
            f"{path}: converter must be one of {CONVERTERS}, got {data['converter']!r}")
    for key in ("megatron_args", "hf_include"):
        value = data.get(key, [])
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise SetupError(f"{path}: '{key}' must be a list of strings")
    args = data.get("megatron_args", [])
    flags = {a.split("=", 1)[0] for a in args if a.startswith("--")}
    for name, banned in (("launcher-owned", LAUNCHER_OWNED), ("training-only", TRAINING_ONLY)):
        clash = sorted(flags & banned)
        if clash:
            raise SetupError(f"{path}: megatron_args must not set {name} flags {clash}")
    return Descriptor(path=path, megatron_args=args,
                      hf_include=data.get("hf_include", list(DEFAULT_HF_INCLUDE)),
                      **{k: data[k] for k in ("hf_repo", "converter", "architecture",
                                              "tokenizer_type")})


def available_descriptors(root: str = None) -> list:
    root = root or DESCRIPTOR_DIR
    found = []
    for dirpath, _, files in os.walk(root):
        found += [os.path.relpath(os.path.join(dirpath, f), root)[: -len(".toml")]
                  for f in files if f.endswith(".toml")]
    return sorted(found)


def find_descriptor(hf_repo: str, root: str = None):
    """The descriptor for an HF repo ID, or None."""
    root = root or DESCRIPTOR_DIR
    path = os.path.join(root, *hf_repo.split("/")) + ".toml"
    if not os.path.isfile(path):
        return None
    descriptor = load_descriptor(path)
    if descriptor.hf_repo != hf_repo:
        raise SetupError(f"{path}: hf_repo is {descriptor.hf_repo!r}, expected {hf_repo!r}")
    return descriptor


# --- Checkpoints -----------------------------------------------------------------------------


def checkpoint_name(hf_repo: str, converter: str, tp: int, pp: int, ep: int) -> str:
    """torch_dist reshards at load time, so only legacy checkpoints carry their layout."""
    name = hf_repo.split("/")[1].lower()
    return f"{name}-tp{tp}-pp{pp}-ep{ep}" if converter == "tools_checkpoint" else name


def legacy_shards(tp: int, pp: int, ep: int) -> list:
    """Shard directory names, Megatron's mp_rank_TT[_PPP][_EEE] convention."""
    shards = []
    for t in range(tp):
        for p in range(pp):
            for e in range(ep):
                shard = f"mp_rank_{t:02d}"
                shard += f"_{p:03d}" if pp > 1 else ""
                shard += f"_{e:03d}" if ep > 1 else ""
                shards.append(shard)
    return shards


def iteration_dir(ckpt: str) -> str:
    tracker = os.path.join(ckpt, "latest_checkpointed_iteration.txt")
    if not os.path.isfile(tracker):
        raise SetupError(f"checkpoint tracker not found: {tracker}")
    step = open(tracker).read().strip()
    if step == "release":
        path = os.path.join(ckpt, "release")
    elif step.isdigit():
        path = os.path.join(ckpt, f"iter_{int(step):07d}")
    else:
        raise SetupError(f"invalid checkpoint iteration in {tracker}: {step}")
    if not os.path.isdir(path):
        raise SetupError(f"checkpoint iteration directory not found: {path}")
    return path


def inspect_checkpoint(ckpt: str, tp: int, pp: int, ep: int) -> str:
    """'distributed' or 'legacy', from directory names only (no weights are read).

    A legacy checkpoint cannot be resharded while loading, so its shards must match tp/pp/ep.
    """
    it = iteration_dir(ckpt)
    if os.path.isfile(os.path.join(it, "metadata.json")) or os.path.isfile(
        os.path.join(it, ".metadata")
    ):
        return "distributed"
    found = sorted(d for d in os.listdir(it)
                   if d.startswith("mp_rank_") and os.path.isdir(os.path.join(it, d)))
    if not found:
        raise SetupError(f"checkpoint format not recognized in {it}")
    expected = legacy_shards(tp, pp, ep)
    for shard in expected:
        weights = os.path.join(it, shard, "model_optim_rng.pt")
        if not (os.path.isfile(weights) and os.path.getsize(weights) > 0):
            raise SetupError(
                f"checkpoint layout does not match TP={tp} PP={pp} EP={ep}: missing {shard} "
                f"({len(found)} shard directories present); legacy checkpoints cannot be "
                "resharded while loading"
            )
    if len(found) != len(expected):
        raise SetupError(f"checkpoint has {len(found)} shard directories but TP={tp} PP={pp} "
                         f"EP={ep} expects {len(expected)}")
    return "legacy"


def read_sidecar(ckpt: str) -> dict:
    """Converter, tokenizer and frozen Megatron args recorded with a checkpoint.

    deliverance_model.json is current; deliverance_source.json (former prepare_checkpoint.sh)
    is read as a tools_checkpoint conversion with no extra args. Without either, the
    checkpoint's own args are all there is.
    """
    path = os.path.join(ckpt, SIDECAR)
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    old = os.path.join(ckpt, OLD_SIDECAR)
    if os.path.isfile(old):
        with open(old) as f:
            data = json.load(f)
        return {"converter": "tools_checkpoint", "megatron_args": [],
                "tokenizer_type": data.get("tokenizer_type"),
                "tokenizer_model": data.get("tokenizer_model"), "hf_repo": data.get("hf_repo")}
    return {"converter": None, "megatron_args": [], "tokenizer_type": None,
            "tokenizer_model": None}


def write_sidecar(ckpt: str, descriptor: Descriptor, hf_dir: str, fmt: str, layout) -> None:
    parent = os.path.basename(os.path.dirname(hf_dir))
    data = {
        "hf_repo": descriptor.hf_repo,
        # Hub-cache snapshots live in snapshots/<commit>.
        "hf_revision": os.path.basename(hf_dir) if parent == "snapshots" else None,
        "hf_dir": hf_dir,
        "converter": descriptor.converter,
        "format": fmt,
        "layout": layout,
        "tokenizer_type": descriptor.tokenizer_type,
        "tokenizer_model": tokenizer_model_path(hf_dir, descriptor.tokenizer_type),
        "megatron_args": descriptor.megatron_args,
        "descriptor": os.path.relpath(descriptor.path, REPO_DIR),
    }
    with open(os.path.join(ckpt, SIDECAR), "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


# --- Hugging Face ----------------------------------------------------------------------------


def tokenizer_model_path(hf_dir: str, tokenizer_type: str) -> str:
    """SentencePiece tokenizers point at tokenizer.model; HuggingFaceTokenizer at the snapshot."""
    if tokenizer_type == "HuggingFaceTokenizer":
        return hf_dir
    return os.path.join(hf_dir, "tokenizer.model")


def missing_files(hf_dir: str, tokenizer_type: str) -> list:
    """Files the conversion needs that are not in hf_dir (empty when complete)."""
    missing = [f for f in ("config.json",) if not os.path.isfile(os.path.join(hf_dir, f))]
    index = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        missing += [s for s in shards if not os.path.isfile(os.path.join(hf_dir, s))]
    elif not os.path.isfile(os.path.join(hf_dir, "model.safetensors")):
        missing.append("model.safetensors.index.json")
    if tokenizer_type == "HuggingFaceTokenizer":
        if not any(os.path.isfile(os.path.join(hf_dir, f))
                   for f in ("tokenizer.json", "tokenizer_config.json")):
            missing.append("tokenizer.json")
    elif not os.path.isfile(os.path.join(hf_dir, "tokenizer.model")):
        missing.append("tokenizer.model")
    return missing


def cached_snapshot(hf_repo: str, include: list):
    """The cached snapshot directory of the repo, or None. Never touches the network."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return snapshot_download(hf_repo, allow_patterns=include, local_files_only=True)
    except LocalEntryNotFoundError:
        return None


def fetch_config(hf_repo: str) -> str:
    """Download config.json alone (the check before the full download); returns its path."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(hf_repo, "config.json")


def bridge_python(venv: str, *args: str) -> list:
    """A command running Python in the Bridge venv. Its activate script exports the cuDNN
    LD_LIBRARY_PATH that TransformerEngine needs."""
    return ["bash", "-c", 'source "$1/bin/activate" && shift && exec python "$@"', "_", venv,
            *args]


def check_config(descriptor: Descriptor, config_path: str, ep: int, bridge_venv: str) -> None:
    """Fail before the full download if the model does not match its descriptor or converter."""
    with open(config_path) as f:
        config = json.load(f)
    architectures = config.get("architectures") or []
    if descriptor.architecture not in architectures:
        raise SetupError(f"{descriptor.hf_repo}: config.json architectures {architectures} do not "
                         f"include {descriptor.architecture!r} from {descriptor.path}")
    if descriptor.converter == "tools_checkpoint":
        if config.get("model_type") != "mixtral":
            raise SetupError(f"model_type {config.get('model_type')!r} is not supported by "
                             "tools_checkpoint; only mixtral has an HF loader in tools/checkpoint")
        experts = config.get("num_local_experts", 0)
        if experts % ep:
            raise SetupError(f"EP={ep} does not divide {experts} experts")
    else:
        check = ("import sys; from megatron.bridge import AutoBridge; "
                 "sys.exit(0 if AutoBridge.can_handle(sys.argv[1]) else 3)")
        result = subprocess.run(
            bridge_python(bridge_venv, "-c", check, os.path.dirname(config_path)),
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if result.returncode == 3:
            raise SetupError(f"Megatron-Bridge cannot convert {descriptor.architecture} "
                             f"({descriptor.hf_repo})")
        if result.returncode != 0:
            raise SetupError(
                f"Bridge support check failed in {bridge_venv}:\n{result.stderr[-2000:]}")


# --- Conversion ------------------------------------------------------------------------------


def convert_command(descriptor: Descriptor, hf_dir: str, out: str, tp: int, pp: int, ep: int,
                    bridge_venv: str) -> list:
    if descriptor.converter == "tools_checkpoint":
        return [
            sys.executable, "tools/checkpoint/convert.py", "--model-type", "GPT",
            "--loader", "mixtral_hf", "--saver", "core", "--load-dir", hf_dir,
            "--save-dir", out, "--tokenizer-model", os.path.join(hf_dir, "tokenizer.model"),
            "--target-tensor-parallel-size", str(tp), "--target-pipeline-parallel-size", str(pp),
            "--target-expert-parallel-size", str(ep),
        ]
    return bridge_python(bridge_venv, os.path.join(REPO_DIR, "deliverance", "scripts",
                                                   "convert_bridge.py"), hf_dir, out)


def check_tools_checkpoint_env() -> None:
    # The Mixtral loader indexes per-expert w1/w2/w3 modules, which transformers 5 fused.
    try:
        version = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError as e:
        raise SetupError(f"transformers is not installed in {sys.executable}") from e
    match = re.match(r"4\.(\d+)\.", version)
    if not match or int(match.group(1)) < 36:
        raise SetupError(f"transformers {version} found; the Mixtral loader needs 4.x >= 4.36 "
                         "(4.57.6 is known good)")


def verify_conversion(descriptor: Descriptor, out: str, tp: int, pp: int, ep: int) -> str:
    """The converters do not always report failure (convert.py ignores the saver's exit
    status), so check the result before publishing it. Returns the format."""
    fmt = inspect_checkpoint(out, tp, pp, ep)
    want = "legacy" if descriptor.converter == "tools_checkpoint" else "distributed"
    if fmt != want:
        raise SetupError(f"{descriptor.converter} produced a {fmt} checkpoint in {out}, "
                         f"expected {want}")
    return fmt


def prepare(descriptor: Descriptor, ckpt: str, tp: int, pp: int, ep: int, bridge_venv: str,
            dry_run: bool):
    """Download (if not cached) and convert into ckpt. Returns the HF snapshot dir, or a
    placeholder on a dry run that would still download."""
    incoming = ckpt + ".incoming"
    if os.path.exists(incoming):
        raise SetupError(f"partial conversion found: {incoming} (inspect and remove it first)")
    root = os.path.dirname(ckpt)
    if not os.path.isdir(root):
        raise SetupError(f"checkpoint root not found: {root}")
    if not os.access(root, os.W_OK):
        raise SetupError(f"checkpoint root is not writable: {root} "
                         "(set DELIVERANCE_CKPT_ROOT or fix permissions)")
    if descriptor.converter == "tools_checkpoint":
        check_tools_checkpoint_env()

    hf_dir = cached_snapshot(descriptor.hf_repo, descriptor.hf_include)
    complete = hf_dir is not None and not missing_files(hf_dir, descriptor.tokenizer_type)
    download = ["hf", "download", descriptor.hf_repo, "--include", *descriptor.hf_include]
    if dry_run:
        if not complete:
            log("Download: " + " ".join(download))
        load_dir = hf_dir if complete else f"<hub snapshot of {descriptor.hf_repo}>"
        cmd = convert_command(descriptor, load_dir, incoming, tp, pp, ep, bridge_venv)
        log("Convert: " + " ".join(cmd))
        return load_dir

    os.umask(0o002)  # the HF cache and checkpoint root are shared with the depotUser group
    if complete:
        log(f"HF model: {hf_dir} (cached, skipping download)")
        check_config(descriptor, os.path.join(hf_dir, "config.json"), ep, bridge_venv)
    else:
        check_config(descriptor, fetch_config(descriptor.hf_repo), ep, bridge_venv)
        log(f"Downloading {descriptor.hf_repo} into the HF hub cache")
        subprocess.run(download, check=True)
        hf_dir = cached_snapshot(descriptor.hf_repo, descriptor.hf_include)
        if hf_dir is None:
            raise SetupError(f"download finished but {descriptor.hf_repo} is not in the hub cache")
        missing = missing_files(hf_dir, descriptor.tokenizer_type)
        if missing:
            raise SetupError(f"download finished but files are missing in {hf_dir}: {missing}")

    cmd = convert_command(descriptor, hf_dir, incoming, tp, pp, ep, bridge_venv)
    log(f"Converting with {descriptor.converter}: " + " ".join(cmd))
    env = dict(os.environ, PYTHONPATH=REPO_DIR + os.pathsep + os.environ.get("PYTHONPATH", ""))
    subprocess.run(cmd, check=True, cwd=REPO_DIR, env=env)
    fmt = verify_conversion(descriptor, incoming, tp, pp, ep)
    layout = {"tp": tp, "pp": pp, "ep": ep} if fmt == "legacy" else None
    write_sidecar(incoming, descriptor, hf_dir, fmt, layout)
    os.rename(incoming, ckpt)
    log(f"Converted: {ckpt}")
    return hf_dir


# --- ensure ----------------------------------------------------------------------------------


def ensure(model: str, tp: int, pp: int, ep: int, ckpt_root: str, bridge_venv: str,
           tokenizer_model=None, tokenizer_type=None, dry_run: bool = False) -> dict:
    """Resolve model to a checkpoint, preparing it when needed; returns the launch settings."""
    descriptor = None
    if os.path.isdir(model):
        ckpt, source = model, "path"
    elif os.path.isdir(os.path.join(ckpt_root, model)):
        ckpt, source = os.path.join(ckpt_root, model), "name"
    elif HF_ID.match(model):
        source = "hf"
        descriptor = find_descriptor(model)
        converters = [descriptor.converter] if descriptor else CONVERTERS
        candidates = [os.path.join(ckpt_root, checkpoint_name(model, c, tp, pp, ep))
                      for c in converters]
        ckpt = next((c for c in candidates if os.path.isdir(c)), candidates[0])
        if not os.path.isdir(ckpt) and descriptor is None:
            raise SetupError(
                f"no descriptor for {model}: add deliverance/models/{model}.toml (available: "
                f"{', '.join(available_descriptors()) or 'none'}; Megatron args for many models "
                f"are in {UPSTREAM_PRESETS})")
    else:
        raise SetupError(f"model not found: {model} (not a directory, not under {ckpt_root}, "
                         "not an org/name HF repo ID)")

    prepared = os.path.isdir(ckpt)
    if prepared:
        if os.path.isfile(os.path.join(ckpt, "config.json")) and any(
            f.endswith(".safetensors") for f in os.listdir(ckpt)
        ):
            raise SetupError(f"{ckpt} contains Hugging Face weights, not a Megatron checkpoint. "
                             "Pass the HF repo ID instead to convert it.")
        ckpt = os.path.realpath(ckpt)
    else:
        log(f"Checkpoint {ckpt} does not exist; preparing it from {model}")
        hf_dir = prepare(descriptor, ckpt, tp, pp, ep, bridge_venv, dry_run)
        prepared = not dry_run

    if prepared:
        fmt = inspect_checkpoint(ckpt, tp, pp, ep)
        sidecar = read_sidecar(ckpt)
        if descriptor and sidecar.get("megatron_args") != descriptor.megatron_args and \
                sidecar.get("converter") == descriptor.converter:
            log(f"Warning: {descriptor.path} megatron_args differ from the copy frozen in "
                f"{ckpt}/{SIDECAR} at conversion; using the frozen copy")
    else:  # dry run of a conversion: report what the converted checkpoint would use
        fmt = None
        sidecar = {"converter": descriptor.converter, "megatron_args": descriptor.megatron_args,
                   "tokenizer_type": descriptor.tokenizer_type,
                   "tokenizer_model": tokenizer_model_path(hf_dir, descriptor.tokenizer_type)}

    if tokenizer_model:
        tok_type, tok_model = tokenizer_type or "Llama2Tokenizer", tokenizer_model
    elif tokenizer_type:
        raise SetupError("--tokenizer-type requires --tokenizer-model")
    else:
        tok_type, tok_model = sidecar.get("tokenizer_type"), sidecar.get("tokenizer_model")
    if tok_model and not tok_model.startswith("<"):
        if not os.path.exists(tok_model):
            raise SetupError(f"tokenizer model not found: {tok_model}")
        # abspath, not realpath: keep the readable hub snapshot path, not blobs/<hash>.
        tok_model = os.path.abspath(tok_model)

    megatron_args = list(sidecar.get("megatron_args") or [])
    return {
        "checkpoint": ckpt,
        "source": source,
        "format": fmt,
        "converter": sidecar.get("converter"),
        "tokenizer_type": tok_type,
        "tokenizer_model": tok_model,
        "megatron_args": megatron_args,
        # Without explicit args, the checkpoint's own (legacy and Megatron-saved torch_dist)
        # are all there is. Bridge checkpoints store none, so their args come from the sidecar.
        "use_checkpoint_args": not megatron_args,
        # torch_dist: any missing or extra tensor is an error, so no parameter is left at its
        # random initial value. Legacy loads ignore this flag; offline_inference.py guards them.
        "dist_ckpt_strictness": "log_unexpected" if fmt == "legacy" else "raise_all",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ensure", help="resolve --model, preparing the checkpoint if needed")
    p.add_argument("--model", required=True)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--ep", type=int, help="Expert group size. Defaults to the local data-parallel size.")
    p.add_argument("--ckpt-root", default=os.environ.get(
        "DELIVERANCE_CKPT_ROOT", os.environ.get("DELIVERANCE_MODEL_ROOT", DEFAULT_CKPT_ROOT)))
    p.add_argument("--bridge-venv",
                   default=os.environ.get("DELIVERANCE_BRIDGE_VENV", DEFAULT_BRIDGE_VENV))
    p.add_argument("--tokenizer-model")
    p.add_argument("--tokenizer-type")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--emit-json", help="write the launch settings here (default: stdout)")
    args = parser.parse_args(argv)
    if args.ep is None:
        gpus = os.environ.get("GPUS")
        if not gpus:
            import torch
            gpus = str(torch.cuda.device_count())
        if not gpus.isdecimal() or min(args.tp, args.pp) < 1 or int(gpus) < args.tp * args.pp:
            parser.error("Specify --ep when preparing a checkpoint offline")
        args.ep = int(gpus) // (args.tp * args.pp)

    try:
        result = ensure(args.model, args.tp, args.pp, args.ep, args.ckpt_root, args.bridge_venv,
                        args.tokenizer_model, args.tokenizer_type, args.dry_run)
    except SetupError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as e:
        print(f"Error: command failed with status {e.returncode}: {e.cmd}", file=sys.stderr)
        return 2
    text = json.dumps(result, indent=2)
    if args.emit_json:
        with open(args.emit_json, "w") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
