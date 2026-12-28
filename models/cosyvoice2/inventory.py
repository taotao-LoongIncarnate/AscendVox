"""Local CosyVoice 2 ABI and artifact identities. No network, model code or torch imports."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import zipfile

from core.contract import ModelRef
from core.graph import fingerprint


PARTS = ("llm", "flow", "hift")
QUANTIZATION = "qwen2-int8-row"
BLANK = "CosyVoice-BlankEN/"
_REQUIRED = ("cosyvoice2.yaml", BLANK + "config.json", BLANK + "vocab.json",
             BLANK + "merges.txt", BLANK + "tokenizer_config.json")
_OPTIONAL = ("config.json", "configuration.json", BLANK + "generation_config.json",
             BLANK + "added_tokens.json", BLANK + "special_tokens_map.json", BLANK + "tokenizer.json")
_FRONTEND = ("speech_tokenizer_v2.onnx", "campplus.onnx")
_SPEAKERS = "spk2info.pt"
_REFERENCE = "FunAudioLLM/CosyVoice2-0.5B@eec1ae6c79877dbd9379285cf8789c9e0879293d"
_REFERENCE_ID = "cv2-69953e5dfbdd4a2f7057bfc5ecf6e45ebc3647c93c1068b99a9d98823b0cec5c"
_ONNX = {
    "campplus.onnx": "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73",
    "speech_tokenizer_v2.onnx": "d43342aa12163a80bf07bffb94c9de2e120a8df2f9917cd2f642e7f4219c6f71",
}
_MAX_MIB = {"llm": 3072, "flow": 768, "hift": 192, "campplus.onnx": 128,
            "speech_tokenizer_v2.onnx": 768, _SPEAKERS: 256}
# GPT-2/Qwen byte-to-Unicode mapping. The other 68 bytes use U+0100 through U+0143.
_BYTES = frozenset(map(chr, (*range(33, 127), *range(161, 173), *range(174, 256), *range(256, 324))))


# A tuning run constructs a fresh engine for every candidate. Scope verified
# inventories to that run only. All loads still check file membership and
# identity. The selected plan requires one final uncached verification.
_trial_inventories = ContextVar("cv2_trial_inventories", default=None)


@contextmanager
def _trial_inspection():
    inventories = {}
    token = _trial_inventories.set(inventories)
    try:
        yield
    finally:
        _trial_inventories.reset(token)
        inventories.clear()


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _unique(items):
    result = dict(items)
    _require(len(items) == len(result), "duplicate configuration key")
    return result


def _json(data):
    def invalid(_):
        raise ValueError("invalid JSON number")

    try:
        obj = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique, parse_constant=invalid)
    except RecursionError as exc:
        raise ValueError("invalid JSON nesting") from exc
    _require(isinstance(obj, dict), "expected JSON object")
    return obj


def _architecture(chunk):
    """Inference parameters consumed by the fixed 0.5B network, independent of training recipes."""
    def factory(tag, **fields):
        return {"@": tag, **fields}

    enc = factory("!new:cosyvoice.transformer.upsample_encoder.UpsampleConformerEncoder",
                  output_size=512, attention_heads=8, linear_units=2048, num_blocks=6,
                  normalize_before=True, input_layer="linear", pos_enc_layer_type="rel_pos_espnet",
                  selfattention_layer_type="rel_selfattn", input_size=512, use_cnn_module=False,
                  macaron_style=False, static_chunk_size=chunk)
    cfm = factory("!new:omegaconf.DictConfig",
                  content=dict(sigma_min=1e-6, solver="euler", t_scheduler="cosine", inference_cfg_rate=0.7))
    estimator = factory("!new:cosyvoice.flow.decoder.CausalConditionalDecoder",
                        in_channels=320, out_channels=80, channels=[256], attention_head_dim=64,
                        n_blocks=4, num_mid_blocks=12, num_heads=8, act_fn="gelu",
                        static_chunk_size=chunk * 2, num_decoding_left_chunks=-1)
    dec = factory("!new:cosyvoice.flow.flow_matching.CausalConditionalCFM",
                  in_channels=240, n_spks=1, spk_emb_dim=80, cfm_params=cfm, estimator=estimator)
    return dict(
        sample_rate=24000, token_frame_rate=25, token_mel_ratio=2, llm_input_size=896,
        llm_output_size=896, spk_embed_dim=192, chunk_size=chunk, num_decoding_left_chunks=-1,
        llm=factory("!new:cosyvoice.llm.llm.Qwen2LM",
                    llm_input_size=896, llm_output_size=896, speech_token_size=6561, mix_ratio=[5, 15],
                    llm=factory("!new:cosyvoice.llm.llm.Qwen2Encoder", pretrain_path="<qwen_pretrain_path>"),
                    sampling=factory("!name:cosyvoice.utils.common.ras_sampling",
                                     top_p=0.8, top_k=25, win_size=10, tau_r=0.1)),
        flow=factory("!new:cosyvoice.flow.flow.CausalMaskedDiffWithXvec", input_size=512,
                     output_size=80, spk_embed_dim=192, output_type="mel", vocab_size=6561,
                     input_frame_rate=25, token_mel_ratio=2, pre_lookahead_len=3, encoder=enc, decoder=dec),
        hift=factory("!new:cosyvoice.hifigan.generator.HiFTGenerator", in_channels=80, base_channels=512,
                     nb_harmonics=8, sampling_rate=24000, nsf_alpha=0.1, nsf_sigma=0.003,
                     nsf_voiced_threshold=10, upsample_rates=[8, 5, 3], upsample_kernel_sizes=[16, 11, 7],
                     istft_params=dict(n_fft=16, hop_len=4), resblock_kernel_sizes=[3, 7, 11],
                     resblock_dilation_sizes=[[1, 3, 5]] * 3, source_resblock_kernel_sizes=[7, 7, 11],
                     source_resblock_dilation_sizes=[[1, 3, 5]] * 3, lrelu_slope=0.1, audio_limit=0.99,
                     f0_predictor=factory("!new:cosyvoice.hifigan.f0_predictor.ConvRNNF0Predictor",
                                          num_class=1, in_channels=80, cond_channels=512)),
        feat_extractor=factory("!name:matcha.utils.audio.mel_spectrogram", n_fft=1920,
                               num_mels=80, sampling_rate=24000, hop_size=480, win_size=1920,
                               fmin=0, fmax=8000, center=False),
        get_tokenizer=factory("!name:cosyvoice.tokenizer.tokenizer.get_qwen_tokenizer",
                              token_path="<qwen_pretrain_path>", skip_special_tokens=True),
        allowed_special="all")


def _settings(data):
    # Compose nodes only. Never import a class or evaluate a !ref expression from customer YAML.
    import yaml

    seen = set()
    seeds = {"!apply:" + name for name in ("random.seed", "numpy.random.seed",
                                           "torch.manual_seed", "torch.cuda.manual_seed_all")}

    def read(node, depth=0):
        _require(depth < 40 and id(node) not in seen and len(seen) < 20000,
                 "unexpected YAML alias, size or depth")
        seen.add(id(node))
        if isinstance(node, yaml.ScalarNode):
            if not node.value and node.tag.startswith(("!name:", "!new:")):
                return {"@": node.tag}
            _require(node.tag in ("tag:yaml.org,2002:str", "!ref"), "unexpected scalar tag")
            return node.value
        if isinstance(node, yaml.SequenceNode):
            _require(node.tag == "tag:yaml.org,2002:seq" or node.tag in seeds, "unexpected sequence tag")
            return [read(child, depth + 1) for child in node.value]
        _require(isinstance(node, yaml.MappingNode), "expected YAML map")
        entries = []
        for key, value in node.value:
            _require(isinstance(key, yaml.ScalarNode) and key.value != "@", "invalid YAML key")
            entries.append((read(key, depth + 1), read(value, depth + 1)))
        obj = _unique(entries)
        if node.tag != "tag:yaml.org,2002:map":
            _require(node.tag.startswith(("!name:", "!new:")), "unexpected mapping tag")
            obj["@"] = node.tag
        return obj

    try:
        raw = read(yaml.compose(data.decode("utf-8-sig"), Loader=yaml.BaseLoader))
        chunk = int(raw["chunk_size"])
    except (yaml.YAMLError, KeyError, RecursionError, TypeError, ValueError) as exc:
        raise ValueError("invalid or unsupported cosyvoice2.yaml") from exc
    _require(1 <= chunk <= 256, "chunk_size outside 1..256")
    expected = _architecture(chunk)
    refs = {"<" + key + ">": str(v) for key, v in expected.items() if type(v) is int}
    refs["<chunk_size> * <token_mel_ratio>"] = str(chunk * 2)
    training = {"length_normalized_loss", "lsm_weight", "only_mask_loss", "training_cfg_rate",
                "reg_loss_type", "dropout", "dropout_rate", "positional_dropout_rate", "attention_dropout_rate"}

    def check(node, want, path):
        error = "unsupported cosyvoice2.yaml field " + path
        if isinstance(want, dict):
            _require(isinstance(node, dict) and (not path or not (node.keys() - want.keys() - training)), error)
            for key, value in want.items():
                check(node.get(key), value, (path + "." if path else "") + key)
        elif isinstance(want, list):
            _require(isinstance(node, list) and len(node) == len(want), error)
            for item, target in zip(node, want):
                check(item, target, path)
        else:
            _require(isinstance(node, str), error)
            value = refs.get(node, node) if "." in path else node
            if isinstance(want, float):
                try:
                    _require(float(value) == want, error)
                except ValueError as exc:
                    raise ValueError(error) from exc
            elif isinstance(want, bool):
                _require(value.lower() == str(want).lower(), error)
            else:
                _require(value == str(want), error)

    check(raw, expected, "")
    return chunk


def _metadata(root, names):
    from .text import SPECIAL

    tokenizer = {}
    for name in names:
        if not name.endswith(".json") or name == BLANK + "vocab.json":
            continue
        cfg = _json((root / name).read_bytes())
        _require(not any(cfg.get(key) for key in
                         ("auto_map", "trust_remote_code", "quantization_config", "compression_config",
                          "peft_type", "quantization_method", "custom_pipelines", "configuration_files",
                          "fast_tokenizer_files", "tokenizer_file", "vocab_file", "merges_file",
                          "added_tokens_file", "special_tokens_map_file", "tokenizer_config_file")),
                 "external code, paths, adapter or unsupported quantization in " + name)
        if name.startswith(BLANK):
            tokenizer[name[len(BLANK):]] = cfg
        if name == BLANK + "config.json":
            spec = dict(model_type="qwen2", hidden_size=896, intermediate_size=4864, vocab_size=151936,
                        num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2,
                        max_position_embeddings=32768, hidden_act="silu", tie_word_embeddings=True,
                        rms_norm_eps=1e-6, rope_theta=1000000.0, bos_token_id=151643, eos_token_id=151645)
            for key, val in spec.items():
                _require(cfg.get(key) == val and (type(val) is float or type(cfg[key]) is type(val)),
                         "unsupported Qwen2 " + key)
            _require(not cfg.get("rope_scaling") and not cfg.get("use_sliding_window") and
                     cfg.get("head_dim", 64) == 64 and cfg.get("attention_bias", True) is True and
                     cfg.get("architectures") == ["Qwen2ForCausalLM"], "unsupported Qwen2 architecture")
        elif name == BLANK + "tokenizer_config.json":
            _require(cfg.get("tokenizer_class") in ("Qwen2Tokenizer", "Qwen2TokenizerFast")
                     and not cfg.get("add_prefix_space") and not cfg.get("split_special_tokens"),
                     "unsupported Qwen2 tokenizer")
            added = cfg.get("added_tokens_decoder")
            _require(isinstance(added, dict) and 3 <= len(added) <= len(SPECIAL), "invalid special tokens")
            for i, token in enumerate(SPECIAL[:len(added)], 151643):
                item = added.get(str(i))
                _require(isinstance(item, dict) and item.get("content") == token and item.get("special") is True
                         and not any(item.get(k) for k in ("lstrip", "rstrip", "normalized", "single_word")),
                         "misaligned Qwen2 special token")
        if name in (BLANK + "tokenizer_config.json", BLANK + "special_tokens_map.json"):
            special = cfg.get("additional_special_tokens", [])
            _require(isinstance(special, list) and all(
                (t.get("content") if isinstance(t, dict) else t) in SPECIAL for t in special),
                "unsupported additional control token")
    vocab = _json((root / BLANK / "vocab.json").read_bytes())
    _require(len(vocab) == 151643 and all(k and type(i) is int for k, i in vocab.items())
             and _BYTES <= vocab.keys() and vocab.keys().isdisjoint(SPECIAL)
             and set(vocab.values()) == set(range(151643)), "invalid Qwen2 vocabulary")
    added = tokenizer["tokenizer_config.json"]["added_tokens_decoder"]
    extra = {item["content"]: int(key) for key, item in added.items()}
    _require(len(extra) == len(added) and all(extra.get(k) == v and type(v) is int
             for k, v in tokenizer.get("added_tokens.json", {}).items()), "inconsistent added tokens")
    merges = (root / BLANK / "merges.txt").read_text(encoding="utf-8").splitlines()
    if merges and merges[0].startswith("#version:"):
        del merges[0]
    _require(0 < len(merges) <= len(vocab) and len(merges) == len(set(merges)), "missing or duplicate BPE merges")
    for pair in merges:
        left, _, right = pair.partition(" ")
        _require(left in vocab and right in vocab and left + right in vocab, "invalid BPE merge")
    if "tokenizer.json" in tokenizer:
        fast = tokenizer["tokenizer.json"]
        bpe = fast.get("model")
        _require(isinstance(bpe, dict) and bpe.get("type") == "BPE" and bpe.get("vocab") == vocab and
                 bpe.get("merges") in (merges, [m.split(" ") for m in merges]), "inconsistent fast tokenizer")
        tokens = fast.get("added_tokens")
        _require(isinstance(tokens, list) and len(tokens) == len(extra) and
                 all(isinstance(item, dict) and isinstance(item.get("content"), str)
                     and extra.get(item["content"]) == item.get("id") and type(item.get("id")) is int
                     for item in tokens) and len({item["id"] for item in tokens}) == len(tokens),
                 "inconsistent fast special tokens")
    return _settings((root / "cosyvoice2.yaml").read_bytes())


def _stamp(path):
    meta = path.lstat()
    _require(stat.S_ISREG(meta.st_mode) and 0 < meta.st_size and path.resolve(strict=True) == path,
             "expected a nonempty, unlinked local file: " + path.name)
    return (meta.st_size, meta.st_dev, meta.st_ino, meta.st_mtime_ns, meta.st_ctime_ns)


def _trusted(name, digest):
    _require(isinstance(name, str) and name in _ONNX and isinstance(digest, str)
             and re.fullmatch("[a-f0-9]{64}", digest),
             "expected a named local frontend and its lowercase SHA-256")
    return digest


def frontend_bytes(path, name, trusted_sha256=None):
    """Verify the exact in-memory bytes destined for ORT, without resolving external model data."""
    pin = _trusted(name, _ONNX.get(name) if trusted_sha256 is None else trusted_sha256)
    path = Path(path).absolute()
    limit = _MAX_MIB[name] << 20
    size = _stamp(path)[0]
    _require(size <= limit, "oversized frontend: " + name)
    with path.open("rb") as f:
        data = f.read(size + 1)
    _require(len(data) == size and hashlib.sha256(data).hexdigest() == pin, "untrusted frontend: " + name)
    return data


@dataclass(frozen=True)
class Asset:
    name: str
    stamp: tuple[int, ...]
    sha256: str

    @property
    def size(self):
        return self.stamp[0]

    @classmethod
    def pin(cls, root, name, limit):
        path = root / name
        stamp = _stamp(path)
        _require(stamp[0] <= limit, "oversized artifact: " + name)
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        _require(stamp == _stamp(path), "file changed during hashing: " + name)
        return cls(name, stamp, digest)


@dataclass(frozen=True)
class Inventory:
    root: Path
    files: tuple[Asset, ...]
    chunk_size: int
    quantization: str | None
    trusted_frontends: tuple[tuple[str, str], ...] = ()
    sample_rate = 24000
    token_frame_rate = 25
    token_mel_ratio = 2
    pre_lookahead_len = 3

    def _identity(self, config):
        return fingerprint({a.name: a.sha256 for a in self.files
                            if (a.name in _REQUIRED + _OPTIONAL) == config})

    @property
    def weights(self):
        return self._identity(False)

    @property
    def config(self):
        return self._identity(True)

    @property
    def model_id(self):
        return "cv2-" + fingerprint([self.weights, self.config])

    def model_ref(self, device, precision, calibration=""):
        return ModelRef("cosyvoice2", self.model_id, self.weights, self.config, device, precision, calibration)

    def summary(self):
        return dict(family="cosyvoice2", architecture="Qwen2-0.5B", model_id=self.model_id,
                    reference_match=_REFERENCE if self.model_id == _REFERENCE_ID else None,
                    custom_frontends=[k for k, v in self.trusted_frontends if v != _ONNX[k]],
                    weights=self.weights, config=self.config, quantization=self.quantization,
                    sample_rate=self.sample_rate, token_frame_rate=self.token_frame_rate,
                    token_mel_ratio=self.token_mel_ratio, chunk_size=self.chunk_size,
                    pre_lookahead_len=self.pre_lookahead_len, files={
                        a.name: {"bytes": a.size, "sha256": a.sha256} for a in self.files})

    def path(self, name):
        for asset in self.files:
            if asset.name == name:
                path = self.root / name
                try:
                    _require(asset.stamp == _stamp(path), "artifact changed: " + name)
                except OSError as exc:
                    raise ValueError("artifact inaccessible: " + name) from exc
                return path
        raise ValueError("artifact not in inventory")

    def component(self, part):
        _require(part in PARTS, "unknown component")
        return next(a.name for a in self.files if a.name in (part + ".pt", part + ".safetensors"))

    def frontend_bytes(self, name):
        return frontend_bytes(self.path(name), name, dict(self.trusted_frontends).get(name))

    def verify(self):
        _require(inspect_model(self.root, trusted_frontends=dict(self.trusted_frontends)) == self,
                 "model changed since inspection")


class _ZipMetadata(io.BufferedReader):
    """Cap central-directory reads before zipfile materializes its name table."""
    def read(self, size=-1):
        n = os.fstat(self.fileno()).st_size - self.tell() if size < 0 else size
        _require(0 <= n <= 2 << 20, "oversized ZIP directory")
        return super().read(size)


def _encoding(path, part):
    if path.suffix == ".pt":
        # Reject TorchScript, legacy pickles and compressed archives before calling torch.
        try:
            with _ZipMetadata(io.FileIO(path, "rb")) as source, zipfile.ZipFile(source) as archive:
                records = archive.infolist()
                names = [item.filename.partition("/")[2] for item in records]
                _require(0 < len(names) <= 16384 and len(set(names)) == len(names)
                         and names.count("data.pkl") == 1 and "version" in names
                         and len({item.filename.partition("/")[0] for item in records}) == 1
                         and sum(item.file_size for item in records) <= path.stat().st_size,
                         "expected torch.save tensor checkpoint")
                for item, name in zip(records, names):
                    _require(len(item.filename) <= 512 and item.compress_type == zipfile.ZIP_STORED
                             and item.file_size == item.compress_size and not item.flag_bits & 1,
                             "invalid or compressed tensor archive")
                    if name == "data.pkl":
                        _require(0 < item.file_size <= 2 << 20, "oversized tensor metadata")
                    elif not re.fullmatch(r"data/[0-9]{1,8}", name):
                        _require(name in {"byteorder", "version", ".format_version", ".storage_alignment",
                                          ".data/serialization_id"} and item.file_size <= 4096,
                                 "expected torch.save tensor checkpoint")
        except zipfile.BadZipFile as exc:
            raise ValueError("expected a torch.save ZIP checkpoint") from exc
        return None  # tensor types are checked during restricted loading
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        _require(0 < length <= 16 << 20 and length % 8 == 0, "invalid safetensors header")
        header = _json(f.read(length))
    meta = header.pop("__metadata__", {})
    _require(isinstance(meta, dict) and meta.get("format", "pt") == "pt" and
             all(isinstance(v, str) for v in meta.values()) and 0 < len(header) <= 16384 and
             all(isinstance(item, dict) and isinstance(item.get("dtype"), str)
                 for item in header.values()), "invalid safetensors metadata")
    encoding = meta.get("ascendvox_quantization")
    _require(encoding is None or (encoding == QUANTIZATION and part == "llm"), "unknown quantization")
    kinds = {item["dtype"] for item in header.values()}
    _require(kinds <= {"F32", "F16", "BF16", "I8"} and ("I8" in kinds) == bool(encoding),
             "unsupported tensor type or undeclared quantization")
    return encoding


def inspect_model(model_dir, *, trusted_frontends=None) -> Inventory:
    """Pin exactly one local variant. A subsequent strict load is required for inference."""
    _require(isinstance(model_dir, (str, os.PathLike)) and bool(model_dir), "expected local model directory")
    if trusted_frontends is None:
        trusted_frontends = {}
    _require(isinstance(trusted_frontends, dict), "expected a frontend digest mapping")
    trust = {k: _trusted(k, v) for k, v in trusted_frontends.items()}
    try:
        root = Path(model_dir).expanduser().resolve(strict=True)
        _require(root.is_dir() and (root / BLANK).is_dir() and not (root / BLANK).is_symlink(),
                 "expected CosyVoice 2 with a local CosyVoice-BlankEN directory")
        names = {p.name for p in root.iterdir()}
        _require(not any(p.name.startswith(("adapter_", "tokenizer.", "chat_template", "additional_chat_templates"))
                         or p.suffix == ".py" for p in (root / BLANK).iterdir() if p.name != "tokenizer.json"),
                 "unsupported tokenizer override or adapter")
        _require(not names.intersection({"cosyvoice.yaml", "cosyvoice3.yaml"}) and not any(
            n.startswith(("adapter_", "quantize", "quant_")) or n.endswith((".gguf", ".bin", ".py",
                         ".safetensors.index.json")) for n in names), "mixed family, adapter, code or quantization")
        parts = {}
        for part in PARTS:
            match = names.intersection({part + ".pt", part + ".safetensors"})
            _require(len(match) == 1, "expected exactly one .pt or .safetensors for " + part)
            parts[part] = match.pop()
        _require(not any(n.endswith((".pt", ".safetensors")) and n not in (*parts.values(), _SPEAKERS)
                         for n in names), "unexpected checkpoint or adapter")
        configs = _REQUIRED + tuple(n for n in _OPTIONAL if os.path.lexists(root / n))
        trial = _trial_inventories.get()
        trust_items = tuple(sorted(trust.items()))
        if trial is not None and (root, trust_items) in trial:
            previous = trial[root, trust_items]
            expected = configs + _FRONTEND + tuple(parts.values()) + ((_SPEAKERS,) if _SPEAKERS in names else ())
            _require(expected == tuple(a.name for a in previous.files), "model files changed during tuning")
            for asset in previous.files:
                previous.path(asset.name)
            return previous
        files = [Asset.pin(root, n, (1 if n == "cosyvoice2.yaml" else 32) << 20) for n in configs]
        chunk = _metadata(root, configs)
        for name in _FRONTEND:
            asset = Asset.pin(root, name, _MAX_MIB[name] << 20)
            _require(asset.sha256 == trust.get(name, _ONNX[name]), "untrusted frontend: " + name)
            files.append(asset)
        for part, name in parts.items():
            files.append(Asset.pin(root, name, _MAX_MIB[part] << 20))
        encoding = {part: _encoding(root / n, part) for part, n in parts.items()}
        if _SPEAKERS in names:
            files.append(Asset.pin(root, _SPEAKERS, _MAX_MIB[_SPEAKERS] << 20))
            _encoding(root / _SPEAKERS, "speakers")
        inv = Inventory(root, tuple(files), chunk, encoding["llm"], trust_items)
        for asset in inv.files:
            inv.path(asset.name)
        if trial is not None:
            trial[root, trust_items] = inv
        return inv
    except (OSError, RuntimeError) as exc:
        raise ValueError("missing or unreadable local CosyVoice 2 artifact: " +
                         Path(getattr(exc, "filename", None) or ".").name) from exc
