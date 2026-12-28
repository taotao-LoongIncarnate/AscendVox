"""Import local CosyVoice 2 fine-tunes into an independent, verified SDK directory."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.graph import fingerprint
from models.cosyvoice2.inventory import (Asset, BLANK, Inventory, PARTS, _MAX_MIB, _SPEAKERS,
                                         _encoding, _json, _require, inspect_model)
from models.cosyvoice2.text import SPECIAL
from models.cosyvoice2.weights import (EMBED, HEAD, PROJECTIONS, _check, _finite, _read,
                                       _unwrap, load_speakers, load_state)
from tools.cv2_fetch import Failure, _install, _parent

_INDEX = ".safetensors.index.json"
_LIMITS = {**_MAX_MIB, "hifigan": 1024, "grpo": 3072, "lora": 512}
_TEXT = 151643
_PADDED_TEXT = 151936
_DIM = 896
_FIRST = _TEXT + len(SPECIAL)
_CODES = 6561
_SPEECH = _CODES + 3
_END = _FIRST + _SPEECH
_TOTAL = _END + 2
_WRAPPERS = {
    ("cosyvoice.llm.llm", "Qwen2LM"): "llm.model.model.",
    ("cosyvoice.llm.llm", "Qwen2Encoder"): "model.model.",
    ("transformers.models.qwen2.modeling_qwen2", "Qwen2ForCausalLM"): "model.",
    ("transformers.models.qwen2.modeling_qwen2", "Qwen2Model"): "",
}


def _local(path):
    """Never treat a symlink as a model, checkpoint or output directory."""
    path = Path(path).expanduser().absolute()
    canonical = Path(os.path.abspath(path))
    _require(path.anchor == "/" and canonical != Path("/") and canonical == path.resolve()
             and not path.is_symlink(), "expected an independent local path without symlinks")
    return canonical


def _index(path):
    obj = _json(path.read_bytes())
    mapping = obj.get("weight_map")
    meta = obj.get("metadata", {})
    _require(obj.keys() <= {"weight_map", "metadata"} and type(mapping) is dict
             and 0 < len(mapping) <= 4096 and type(meta) is dict and meta.keys() <= {"total_size"},
             "invalid safetensors index")
    if "total_size" in meta:
        _require(type(meta["total_size"]) is int and meta["total_size"] > 0, "invalid tensor byte count")
    groups = defaultdict(set)
    for key, name in mapping.items():
        _require(0 < len(key) <= 512 and isinstance(name, str) and ".." not in name
                 and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}\.safetensors", name),
                 "invalid shard name or tensor name")
        groups[name].add(key)
    _require(len(groups) <= 64, "too many safetensors shards")
    return dict(groups), meta.get("total_size")


class Source:
    """Pin all input files, including every indexed shard, before reading tensors."""
    def __init__(self, role, path):
        self.role = role
        self.root = path if role in ("grpo", "lora") else path.parent
        self.assets = {}
        if role in ("grpo", "lora"):
            names = {p.name for p in self.root.iterdir()}
            _require(not any(name.endswith((".py", ".bin", ".pt", ".gguf")) for name in names),
                     "export a separate local safetensors directory without code or other checkpoints")
            if role == "grpo":
                _require("adapter_config.json" not in names, "unexpected adapter next to GRPO weights")
                for name in ("config.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
                    self.pin(name, 8 << 20)
                for name in ("added_tokens.json", "tokenizer.json"):
                    if name in names:
                        self.pin(name, 32 << 20)
                prefix = "model"
            else:
                self.pin("adapter_config.json", 1 << 20)
                prefix = "adapter_model"
            choices = names.intersection({prefix + ".safetensors", prefix + _INDEX})
            _require(len(choices) == 1, "expected one safetensors export or shard index")
            primary = choices.pop()
        else:
            primary = path.name
        self.total = None
        if primary.endswith(_INDEX):
            self.pin(primary, 2 << 20)
            self.groups, self.total = _index(self.root / primary)
        else:
            _require(primary.endswith((".pt", ".safetensors")), "unsupported checkpoint extension")
            self.groups = {primary: None}
        if role in ("grpo", "lora"):
            tables = {k for k in names if k.endswith((".safetensors", _INDEX))}
            _require(tables == set(self.groups) | {primary}, "conflicting or unindexed weight files")
        remain = _LIMITS[role] << 20
        for name in sorted(self.groups):
            self.pin(name, remain)
            remain -= self.assets[name].size
            _require(_encoding(self.root / name, role) is None, "expected a floating-point checkpoint")
        self.inventory = Inventory(self.root, tuple(self.assets.values()), 25, None)
        self.verify()

    def pin(self, name, limit):
        self.assets[name] = Asset.pin(self.root, name, limit)

    @property
    def hashes(self):
        return {name: asset.sha256 for name, asset in self.assets.items()}

    def verify(self):
        for name in self.assets:
            self.inventory.path(name)

    def json(self, name):
        return _json(self.inventory.path(name).read_bytes())

    def read(self):
        state = {}
        for name, keys in self.groups.items():
            chunk = _read(self.inventory, name)
            _require(keys is None or keys == chunk.keys(), "index and shard keys disagree")
            state.update(chunk)
        if self.total is not None:
            _require(self.total == sum(t.numel() * t.element_size() for t in state.values()),
                     "index and tensor byte counts disagree")
        return state


def _native(source, part):
    """Upstream torch_ddp adds epoch and step. The GAN also saves a discriminator."""
    import torch

    state = _unwrap(source.read(), part)
    info = {}
    if source.role == "hifigan":
        gen = {k.removeprefix("generator."): v for k, v in state.items() if k.startswith("generator.")}
        disc = [v for k, v in state.items() if k.startswith("discriminator.")]
        _require(gen and disc and len(gen) + len(disc) == len(state) and all(
            isinstance(v, torch.Tensor) and v.device.type == "cpu" and v.layout == torch.strided
            and v.is_contiguous() and v.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and v.numel() and _finite(v) for v in disc), "expected only GAN generator and discriminator")
        state = gen
        info["excluded_discriminator_tensors"] = len(disc)
    return _check(state, part, None), info


def _merges(path):
    pairs = path.read_text(encoding="utf8").splitlines()
    return pairs[1:] if pairs and pairs[0].startswith("#version:") else pairs


def _grpo_vocab(source, base):
    """Verify the upstream GRPO vocabulary without constructing a customer tokenizer."""
    cfg = source.json("config.json")
    blank = _json(base.path(BLANK + "config.json").read_bytes())
    fields = ("architectures", "model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
              "num_attention_heads", "num_key_value_heads", "max_position_embeddings",
              "hidden_act", "rope_theta", "rms_norm_eps", "bos_token_id")
    size = cfg.get("vocab_size")
    _require(all(cfg.get(k) == blank[k] for k in fields)
             and cfg.get("tie_word_embeddings") is False and cfg.get("eos_token_id") == _FIRST + _CODES
             and type(size) is int and size in (_TOTAL, (_TOTAL + 127) // 128 * 128)
             and cfg.get("head_dim", 64) == 64 and cfg.get("attention_bias", True) is True
             and not any(cfg.get(k) for k in ("auto_map", "trust_remote_code", "rope_scaling",
                                               "use_sliding_window", "quantization_config", "peft_type")),
             "unexpected GRPO Qwen2 architecture or speech range")
    vocab = source.json("vocab.json")
    pairs = _merges(source.inventory.path("merges.txt"))
    _require(vocab == _json(base.path(BLANK + "vocab.json").read_bytes())
             and all(type(x) is int for x in vocab.values()) and pairs == _merges(base.path(BLANK + "merges.txt")),
             "GRPO and base text vocabularies differ")
    controls = list(SPECIAL) + [f"<|s_{i}|>" for i in range(_CODES)]
    controls.extend(("<|eos1|>", "<|eos2|>", "<|eos3|>", "<|sos|>", "<|task_id|>"))
    expected = {s: i for i, s in enumerate(controls, _TEXT)}
    tok = source.json("tokenizer_config.json")
    added = tok.get("added_tokens_decoder")
    _require(tok.get("tokenizer_class") in ("Qwen2Tokenizer", "Qwen2TokenizerFast")
             and not any(tok.get(k) for k in ("auto_map", "trust_remote_code", "split_special_tokens",
                                              "add_prefix_space", "tokenizer_file", "merges_file", "vocab_file"))
             and type(added) is dict and len(added) == len(expected), "invalid GRPO tokenizer")
    for s, i in expected.items():
        entry = added.get(str(i))
        _require(type(entry) is dict and entry.get("content") == s
                 and not any(entry.get(k) for k in ("lstrip", "rstrip", "single_word")),
                 "misaligned GRPO speech or control token")
    if "added_tokens.json" in source.assets:
        extra = source.json("added_tokens.json")
        _require(expected == extra and all(type(i) is int for i in extra.values()), "conflicting GRPO tokens")
    if "tokenizer.json" in source.assets:
        fast = source.json("tokenizer.json")
        model, extra = fast.get("model"), fast.get("added_tokens")
        _require(type(model) is dict and model.get("type") == "BPE" and model.get("vocab") == vocab
                 and model.get("merges") in (pairs, [p.split(" ") for p in pairs])
                 and type(extra) is list and len(extra) == len(expected) and all(
                     type(row) is dict and type(row.get("id")) is int and type(row.get("content")) is str
                     for row in extra) and {r["content"]: r["id"] for r in extra} == expected,
                 "inconsistent GRPO fast tokenizer")
    return size


def _grpo(source, base):
    """Invert examples/grpo/cosyvoice2 layout, preserving any active speech bias."""
    import torch

    size = _grpo_vocab(source, base)
    state = source.read()
    embed, head = state.pop("model.embed_tokens.weight", None), state.pop("lm_head.weight", None)
    bias = state.pop("lm_head.bias", None)
    _require(all(x is not None and x.shape == (size, _DIM) and _finite(x) for x in (embed, head)),
             "invalid GRPO embedding or untied head")
    if bias is None:
        active = head.new_zeros(_SPEECH)
    else:
        _require(bias.shape == (size,) and _finite(bias[_FIRST:_END])
                 and torch.isneginf(bias[:_FIRST]).all() and torch.isneginf(bias[_END:]).all(),
                 "expected a finite speech bias and masked non-speech rows")
        active = bias[_FIRST:_END].clone()
    # 151936 padded text embeddings overlap the first 273 speech embeddings.
    # Detach every exported slice, including the task tokens and speech head.
    result = {"llm.model." + k: v for k, v in state.items()}
    result[EMBED] = result[HEAD] = embed[:_PADDED_TEXT].clone()
    result["speech_embedding.weight"] = embed[_FIRST:_END].clone()
    result["llm_embedding.weight"] = embed[_END:_TOTAL].clone()
    result["llm_decoder.weight"] = head[_FIRST:_END].clone()
    result["llm_decoder.bias"] = active
    return _check(result, "llm", None), dict(speech_start=_FIRST, bias="zero" if bias is None else "speech")


def _prefixes(cfg):
    # PEFT exports this descriptor for task_type=None. Compare data only.
    declaration = cfg.get("auto_mapping")
    if declaration is None:
        return tuple(_WRAPPERS.values())
    for (library, cls), prefix in _WRAPPERS.items():
        if declaration == {"parent_library": library, "base_model_class": cls}:
            return (prefix,)
    raise ValueError("unexpected PEFT base class")


def _lora_scale(rank, alpha, rs):
    return alpha / (math.sqrt(rank) if rs else rank)


def _lora_spec(cfg, base_id):
    """Validate the base, target set and default scaling before reading tensors."""
    targets = cfg.get("target_modules")
    rank, alpha = cfg.get("r"), cfg.get("lora_alpha")
    allowed = {k.split(".")[-2] for k in PROJECTIONS}
    _require(cfg.get("peft_type") == "LORA" and cfg.get("bias") == "none"
             and type(targets) is list and targets
             and all(isinstance(t, str) and t in allowed for t in targets)
             and len(set(targets)) == len(targets), "invalid PEFT LoRA specification")
    _require(type(cfg.get("use_rslora", False)) is bool and type(cfg.get("use_dora", False)) is bool
             and (type(cfg.get("init_lora_weights", True)) is bool or cfg["init_lora_weights"] == "gaussian")
             and cfg.get("layers_pattern") in (None, "layers"), "unsupported LoRA initialization or scaling")
    fields = {"peft_type", "r", "target_modules", "lora_alpha", "lora_dropout", "bias", "use_rslora",
              "use_dora", "rank_pattern", "alpha_pattern",
              "init_lora_weights", "layers_to_transform", "layers_pattern", "task_type", "inference_mode",
              "peft_version", "revision", "base_model_name_or_path", "ascendvox_base_id"}
    # PEFT 0.15 serializes the default Megatron module name even when the
    # extension is disabled. Never import that name or accept an active config.
    _require(cfg.get("megatron_core") in (None, "megatron.core"), "unsupported Megatron extension")
    # PEFT 0.17+ includes the default group size in ordinary floating adapters.
    _require(cfg.get("use_qalora", False) is False and cfg.get("qalora_group_size", 16) == 16,
             "unsupported QALoRA configuration")
    fields.update(("megatron_core", "auto_mapping", "qalora_group_size"))
    _require(all(k in fields or v is None or v is False or v == {} or v == [] for k, v in cfg.items()),
             "unsupported PEFT option, export merged weights")
    declared = cfg.get("base_model_name_or_path")
    _require(cfg.get("ascendvox_base_id", base_id) == base_id and (declared is None
             or isinstance(declared, str) and (not declared.startswith("cv2-") or declared == base_id)),
             "conflicting adapter base identity")
    layers = cfg.get("layers_to_transform")
    if layers is None:
        layers = list(range(24))
    elif type(layers) is int:
        layers = [layers]
    _require(type(layers) is list and layers and all(type(i) is int and 0 <= i < 24 for i in layers)
             and len(set(layers)) == len(layers), "invalid LoRA layer selection")
    names = [k for k in PROJECTIONS if int(k.split(".")[4]) in layers and k.split(".")[-2] in targets]
    _require(len(names) == len(layers) * len(targets), "unmapped LoRA targets")
    ranks, alphas = cfg.get("rank_pattern", {}), cfg.get("alpha_pattern", {})
    for field, patterns in (("rank_pattern", ranks), ("alpha_pattern", alphas)):
        _require(type(patterns) is dict and len(patterns) <= len(names)
                 and all(re.fullmatch(r"\^?\w+(?:\\?\.\w+)*\$?", k, re.ASCII) for k in patterns),
                 f"expected literal projection names or paths in {field}")
    _require(all(type(x) is int and 1 <= x <= 256 for x in (rank, *ranks.values()))
             and all(type(x) in (int, float) and 0 < x <= 65536 for x in (alpha, *alphas.values())),
             "invalid LoRA rank or alpha")
    return rank, _lora_scale(rank, alpha, cfg.get("use_rslora")), names


def _lora_overrides(modules, patterns, field):
    """PEFT matches the original module path, before adding base_model.model."""
    result = {}
    for pattern, value in patterns.items():
        path = pattern.replace(r"\.", ".").removesuffix("$")
        matches = [k for k, module in modules.items()
                   if path in (module, "^" + module) or module.endswith("." + path)]
        _require(matches, f"no target projection matches a {field} entry")
        # save_pretrained sorts JSON keys, so conflicting matches can lose
        # their training-time priority even when the matrix shapes agree.
        for key in matches:
            _require(result.setdefault(key, value) == value, f"conflicting {field} entries")
    return result


def _lora_keys(prefixes, names, tensors, dora):
    """Require the same wrapper and PEFT naming convention for all projections."""
    # save_pretrained strips both .default and the magnitude vector's .weight.
    formats = ((".lora_A.weight", ".lora_B.weight", ".lora_magnitude_vector"),
               (".lora_A.default.weight", ".lora_B.default.weight", ".lora_magnitude_vector.default.weight"))
    for prefix in prefixes:
        modules = {k: prefix + k.removeprefix("llm.model.model.").removesuffix(".weight") for k in names}
        for wrapped in ("base_model.model.", ""):
            for suffixes in formats:
                factors = suffixes if dora else suffixes[:2]
                mapping = {k: tuple(wrapped + module + f for f in factors) for k, module in modules.items()}
                if {key for group in mapping.values() for key in group} == tensors:
                    return modules, mapping
    raise ValueError("unexpected or missing LoRA factors or DoRA magnitudes")


def _merge_lora(source, base_id, state):
    import torch

    cfg = source.json("adapter_config.json")
    default_rank, default_scale, names = _lora_spec(cfg, base_id)
    prefixes = _prefixes(cfg)
    adapters = source.read()
    modules, keys = _lora_keys(prefixes, names, adapters.keys(), cfg.get("use_dora"))
    ranks = _lora_overrides(modules, cfg.get("rank_pattern", {}), "rank_pattern")
    alphas = _lora_overrides(modules, cfg.get("alpha_pattern", {}), "alpha_pattern")
    groups = Counter()
    count = 0
    for key, factors in keys.items():
        a, b = adapters[factors[0]], adapters[factors[1]]
        weight = state[key]
        out, inp = weight.shape
        rank = ranks.get(key, default_rank)
        alpha = alphas.get(key, cfg["lora_alpha"])
        scale = _lora_scale(rank, alpha, cfg.get("use_rslora"))
        _require(a.shape == (rank, inp) and b.shape == (out, rank) and _finite(a) and _finite(b),
                 "bad LoRA rank, projection shape or value")
        merged = torch.addmm(weight.float(), b.float(), a.float(), alpha=scale)
        if cfg.get("use_dora"):
            magnitude = adapters[factors[2]]
            _require(magnitude.shape == (out,) and _finite(magnitude), "invalid DoRA magnitude vector")
            norm = torch.linalg.vector_norm(merged, dim=1)
            _require(_finite(norm) and norm.min().item() > 0, "invalid DoRA direction norm")
            merged.mul_((magnitude.float() / norm)[:, None])
        merged = merged.to(weight.dtype)
        _require(_finite(merged), "LoRA merge overflow")
        count += int(not torch.equal(weight, merged))
        groups[rank, alpha, scale] += 1
        state[key] = merged
    info = dict(projections=len(keys), changed=count, use_dora=cfg.get("use_dora", False),
                use_rslora=cfg.get("use_rslora", False))
    if ranks or alphas:
        info["groups"] = [dict(rank=r, alpha=a, scale=s, projections=n)
                          for (r, a, s), n in sorted(groups.items())]
    else:
        info.update(rank=default_rank, scale=default_scale)
    return _check(state, "llm", None), info


def _write(state, part, root):
    """Store only changed components, dropping the verified alias of the text embedding."""
    import torch
    from safetensors.torch import save_file

    if part == "llm":
        del state[HEAD]
    name = part + ".safetensors"
    path = root / name
    save_file(state, path, metadata={"format": "pt"})
    path.chmod(0o600)
    asset = Asset.pin(root, name, _MAX_MIB[part] << 20)
    actual = _read(Inventory(root, (asset,), 25, None), name)
    _require(actual.keys() == state.keys() and all(v.dtype == actual[k].dtype and torch.equal(v, actual[k])
                                                    for k, v in state.items()), "output failed tensor readback")
    return asset


def _build(base, sources, build, include_speakers):
    replacements = {base.component(part) for part in sources}
    hashes = {}
    stats = {}
    speakers = "absent"
    for asset in base.files:
        if asset.name in replacements:
            continue
        if asset.name == _SPEAKERS:
            if not include_speakers:
                speakers = "excluded"
                continue
            load_speakers(base)
            speakers = "included"
        dest = build / asset.name
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copyfile(base.path(asset.name), dest)
        dest.chmod(0o600)
        hashes[asset.name] = asset.sha256

    for part, source in sources.items():
        # Validate the original ABI, even when the entire component will be replaced.
        original = load_state(base, part)
        if source.role == "lora":
            state, info = _merge_lora(source, base.model_id, original)
        elif source.role == "grpo":
            state, info = _grpo(source, base)
        else:
            state, info = _native(source, part)
        del original
        asset = _write(state, part, build)
        del state
        hashes[asset.name] = asset.sha256
        stats[part] = dict(source=source.role, shards=len(source.groups),
                           sha256=asset.sha256, bytes=asset.size, **info)

    result = inspect_model(build, trusted_frontends=dict(base.trusted_frontends))
    _require(hashes == {asset.name: asset.sha256 for asset in result.files}
             and result.config == base.config and not result.quantization, "output identity changed")
    for part in PARTS:
        load_state(result, part)
    if speakers == "included":
        load_speakers(result)
    base.verify()
    for source in sources.values():
        source.verify()
    return dict(base=base.model_id, output=result.model_id, speakers=speakers, replacements=stats)


def import_checkpoints(model_dir, output, *, base_id, llm=None, flow=None, hift=None, hifigan=None,
                       grpo=None, lora=None, input_id=None, trusted_frontends=None, include_speakers=False):
    """Bind local replacement checkpoints to a caller-pinned floating-point model."""
    inputs = dict(llm=llm, flow=flow, hift=hift, hifigan=hifigan, grpo=grpo, lora=lora)
    _require(type(include_speakers) is bool and any(x is not None for x in inputs.values())
             and sum(x is not None for x in (llm, grpo, lora)) <= 1
             and (hift is None or hifigan is None), "specify one source per replaced component")
    target, root = _local(output), _local(model_dir)
    _require(not target.is_relative_to(ROOT) and not target.is_relative_to(root)
             and target.parent.is_dir() and not os.path.lexists(target),
             "expected a new output outside the source tree and model, with an existing parent")
    base = inspect_model(root, trusted_frontends=trusted_frontends)
    _require(base.model_id == base_id and not base.quantization, "wrong or quantized base model")
    sources = {}
    for role, path in inputs.items():
        if path is None:
            continue
        path = _local(path)
        directory = path if role in ("grpo", "lora") else path.parent
        _require(not target.is_relative_to(directory) and not path.is_relative_to(root),
                 "keep the base, import inputs and output separate")
        part = {"hifigan": "hift", "grpo": "llm", "lora": "llm"}.get(role, role)
        sources[part] = Source(role, path)
    identity = fingerprint({src.role: src.hashes for src in sources.values()})
    _require(input_id is None or identity == input_id, "wrong import input identity")
    with _parent(target) as parent, tempfile.TemporaryDirectory(dir=target.parent, prefix=".cv2-") as tmp:
        build = Path(tmp, "model")
        build.mkdir(mode=0o700)
        import torch
        with torch.no_grad():
            report = _build(base, sources, build, include_speakers)
        with _parent(build) as work:
            try:
                _install(work, build.name, parent, target.name)
            except Failure as exc:
                raise ValueError("cannot publish to this filesystem without replacement") from exc
    return dict(report, input_id=identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="complete, reviewed floating-point base")
    parser.add_argument("--base-id", required=True, help="model_id from the training record")
    parser.add_argument("--output", required=True, type=Path, help="new sibling of input directories")
    parser.add_argument("--input-id", help="verify hashes of all replacement inputs against an earlier import")
    llm = parser.add_mutually_exclusive_group()
    llm.add_argument("--llm", type=Path, help="full CV2 LLM checkpoint or safetensors index")
    llm.add_argument("--grpo", type=Path, help="merged HF CosyVoice 2 GRPO directory")
    llm.add_argument("--lora", type=Path, help="PEFT Qwen2 LoRA, rsLoRA or DoRA directory")
    parser.add_argument("--flow", type=Path, help="full Flow checkpoint or safetensors index")
    hift = parser.add_mutually_exclusive_group()
    hift.add_argument("--hift", type=Path, help="HiFT generator checkpoint or safetensors index")
    hift.add_argument("--hifigan", type=Path, help="full generator and discriminator training snapshot")
    parser.add_argument("--include-speakers", action="store_true", help="copy the base's private speaker table")
    parser.add_argument("--campplus-sha256")
    parser.add_argument("--speech-tokenizer-sha256")
    args = vars(parser.parse_args())
    trust = {"campplus.onnx": args.pop("campplus_sha256"),
             "speech_tokenizer_v2.onnx": args.pop("speech_tokenizer_sha256")}
    try:
        result = import_checkpoints(**args, trusted_frontends={k: v for k, v in trust.items() if v is not None})
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, ImportError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Cannot import CosyVoice 2: {exc}\n")


if __name__ == "__main__":
    main()
