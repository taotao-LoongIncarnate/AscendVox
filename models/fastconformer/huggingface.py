"""Local Transformers FastConformer exports, decoded with NeMo conventions.

No remote code or pickle fallback. Derive the safetensors inventory from the
same meta modules as the NeMo loader, then verify sizes before materialization.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from core.graph import fingerprint

from .source import Bundle, _members


_MODELS = {
    "parakeet_ctc": ("ParakeetForCTC", "ctc", False),
    "parakeet_rnnt": ("ParakeetForRNNT", "rnnt", False),
    "parakeet_tdt": ("ParakeetForTDT", "tdt", False),
    "nemotron_asr_streaming": ("NemotronAsrStreamingForRNNT", "rnnt", True),
    "nemotron3_5_asr": ("Nemotron3_5AsrForRNNT", "rnnt", True),
}
_MODULE = "nemo.collections.asr.modules."
_TYPES = {"F32": ("float32", 4), "F16": ("float16", 2), "BF16": ("bfloat16", 2), "I64": ("int64", 8)}


def _json(data):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    def reject(value):
        raise ValueError("non-finite JSON value")

    obj = json.loads(data.decode("utf8"), object_pairs_hook=unique, parse_constant=reject)
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj


class _Metaspace:
    """Decode the classifier's ordered BPE inventory, excluding added blank/pad slots."""

    def __init__(self, files, *, companion=False):
        data = files["tokenizer.json"]
        model, decoder = data["model"], data["decoder"]
        if (model["type"] != "BPE" or model.get("continuing_subword_prefix")
                or model.get("end_of_word_suffix") or decoder["type"] != "Metaspace"
                or decoder.get("replacement", "▁") != "▁" or decoder.get("prepend_scheme", "always") != "always"
                or decoder.get("add_prefix_space", True) is not True):
            raise ValueError("expected a BPE tokenizer with a sentence-initial Metaspace decoder")
        vocab = model["vocab"]
        if (not isinstance(vocab, dict) or not vocab or any(not k or type(i) is not int for k, i in vocab.items())
                or sorted(vocab.values()) != list(range(len(vocab))) or files.get("vocab.json", vocab) != vocab):
            raise ValueError("expected a contiguous and consistent BPE vocabulary")
        if not companion and any(re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", k) for k in vocab):
            raise ValueError("byte fallback pieces require a matching SentencePiece export")
        self.pieces = tuple(sorted(vocab, key=vocab.get))
        self.unk = vocab[model["unk_token"]]
        added = {}
        for item in data.get("added_tokens", []):
            i, piece = item["id"], item["content"]
            if (type(i) is not int or i < 0 or i in added or not isinstance(piece, str)
                    or (i < len(vocab) and self.pieces[i] != piece) or vocab.get(piece, i) != i):
                raise ValueError("added token conflicts with classifier vocabulary")
            added[i] = piece
        if len(set(added.values())) != len(added):
            raise ValueError("duplicate added token")
        tok = files.get("tokenizer_config.json", {})
        for i, item in tok.get("added_tokens_decoder", {}).items():
            if added.get(int(i)) != item["content"]:
                raise ValueError("conflicting added-token metadata")
        for meta in (tok, files.get("special_tokens_map.json", {})):
            unk = meta.get("unk_token", model["unk_token"])
            if (unk.get("content") if isinstance(unk, dict) else unk) != model["unk_token"]:
                raise ValueError("inconsistent unknown token")

    def __len__(self):
        return len(self.pieces)

    def id_to_piece(self, index):
        if not 0 <= index < len(self.pieces):
            raise ValueError("token outside the classifier vocabulary")
        return self.pieces[index]

    def decode_ids(self, ids):
        text = "".join(" ⁇ " if i == self.unk else self.id_to_piece(i) for i in ids)
        return text.removeprefix("▁").replace("▁", " ")


def _sentencepiece(raw, tokenizer):
    # The JSON decoder does not preserve all SentencePiece whitespace settings.
    import sentencepiece as sp

    try:
        model = sp.SentencePieceProcessor(model_proto=raw)
    except RuntimeError as exc:
        raise ValueError("invalid companion SentencePiece model") from exc
    if (len(model) != len(tokenizer) or model.unk_id() != tokenizer.unk
            or any(model.id_to_piece(i) != piece for i, piece in enumerate(tokenizer.pieces))):
        raise ValueError("companion SentencePiece labels differ from tokenizer.json")
    return model


def _config(files, tokenizer):
    h = files["config.json"]
    architecture, kind, causal = _MODELS[h["model_type"]]
    if (h.get("architectures", [architecture]) != [architecture] or h.get("quantization_config") is not None
            or h.get("auto_map") or type(h["vocab_size"]) is not int or h["vocab_size"] != len(tokenizer) + 1):
        raise ValueError("unsupported Transformers architecture, quantization or vocabulary size")
    proc = files.get("processor_config.json", {})
    p = proc.get("feature_extractor", files.get("preprocessor_config.json"))
    expected = "NemotronAsrStreamingFeatureExtractor" if causal else "ParakeetFeatureExtractor"
    if (p is None or files.get("preprocessor_config.json", p) != p or p["feature_extractor_type"] != expected
            or p.get("padding_side", "right") != "right" or p.get("padding_value", 0) != 0
            or proc.get("decoder_type") not in (None, kind)):
        raise ValueError("missing or inconsistent feature extractor")
    rate, n_fft, bins = p["sampling_rate"], p["n_fft"], p["feature_size"]
    coeff = p.get("preemphasis", .97)
    filter_dtype = p.get("mel_filters_dtype", "float32")
    if (type(n_fft) is not int or type(bins) is not int or type(rate) is not int
            or not 0 < n_fft <= 65536 or not 0 < bins <= 4096 or n_fft * bins > (16 << 20)
            or not 0 < rate <= 768000 or filter_dtype not in ("float32", "float16", "bfloat16")
            or (coeff is not None and (type(coeff) not in (float, int) or not math.isfinite(coeff)))):
        raise ValueError("invalid audio feature geometry")
    e = h["encoder_config"]
    width, heads, inner = e["hidden_size"], e["num_attention_heads"], e["intermediate_size"]
    bias = e.get("attention_bias", True)
    if (e["model_type"] != ("nemotron_asr_streaming_encoder" if causal else "parakeet_encoder")
            or e["num_mel_bins"] != bins or e.get("convolution_bias", True) is not bias
            or e.get("hidden_act", "silu") != "silu" or e.get("subsampler_hidden_act", "relu") != "relu"
            or e.get("subsampling_conv_kernel_size", 3) != 3 or e.get("subsampling_conv_stride", 2) != 2
            or any(type(n) is not int or n <= 0 for n in (width, heads, inner))
            or e.get("num_key_value_heads", heads) != heads or inner % width
            or e.get("head_dim", width // heads) * heads != width):
        raise ValueError("unsupported FastConformer dimensions, activation, bias or subsampling")
    encoder = dict(_target_=_MODULE + "ConformerEncoder", feat_in=bins, d_model=width,
                   n_layers=e["num_hidden_layers"], n_heads=heads, ff_expansion_factor=inner // width,
                   subsampling="dw_striding", subsampling_factor=e["subsampling_factor"],
                   subsampling_conv_channels=e["subsampling_conv_channels"], self_attention_model="rel_pos",
                   conv_kernel_size=e["conv_kernel_size"], use_bias=bias, xscaling=e.get("scale_input", True))
    if causal:
        default = e["default_num_lookahead_tokens"]
        lookahead = e["supported_num_lookahead_tokens"]
        if (default not in lookahead or len(set(lookahead)) != len(lookahead)
                or proc.get("default_num_lookahead_tokens", default) != default
                or proc.get("supported_num_lookahead_tokens", lookahead) != lookahead):
            raise ValueError("conflicting Nemotron lookahead options")
        rights = [default] + [v for v in lookahead if v != default]
        encoder.update(causal_downsampling=True, conv_norm_type="layer_norm", conv_context_size="causal",
                       att_context_style="chunked_limited", att_context_size=[[e["sliding_window"] - 1, r]
                                                                           for r in rights])
    pre = dict(_target_=_MODULE + "AudioToMelSpectrogramPreprocessor", sample_rate=rate, features=bins,
               n_window_size=p["win_length"], n_window_stride=p["hop_length"], n_fft=n_fft,
               normalize="NA" if causal else "per_feature", window="hann", preemph=coeff, pad_to=0,
               mel_filters_dtype=filter_dtype)
    vocab = dict(vocabulary=list(tokenizer.pieces), num_classes=len(tokenizer))
    cfg = dict(sample_rate=rate, preprocessor=pre, encoder=encoder, tokenizer={"type": "bpe"})
    gen = files.get("generation_config.json", {})
    if (gen.get("do_sample") or gen.get("num_beams", 1) != 1
            or any(gen.get(k) for k in ("bad_words_ids", "forced_decoder_ids", "begin_suppress_tokens"))):
        raise ValueError("only unconstrained greedy decoding is supported")
    if kind == "ctc":
        if (type(h["pad_token_id"]) is not int or h["pad_token_id"] != len(tokenizer)
                or h.get("blank_token_id", len(tokenizer)) != len(tokenizer) or gen.get("suppress_tokens")):
            raise ValueError("CTC requires an unconstrained last blank class")
        return dict(cfg, target="EncDecCTCModelBPE", decoding={"strategy": "greedy"},
                    decoder=dict(_target_=_MODULE + "ConvASRDecoder", feat_in=width, **vocab))

    hidden, layers = h["decoder_hidden_size"], h["num_decoder_layers"]
    durations = h.get("durations", [])
    if (type(h["blank_token_id"]) is not int or h["blank_token_id"] != len(tokenizer)
            or gen.get("decoder_start_token_id", len(tokenizer)) != len(tokenizer)
            or h.get("decoder_start_token_id", len(tokenizer)) != len(tokenizer)
            or not isinstance(durations, list) or bool(durations) != (kind == "tdt")
            or type(layers) is not int or not 0 < layers <= 256 or type(hidden) is not int or not 0 < hidden <= 32768
            or (gen.get("suppress_tokens") and gen["suppress_tokens"] != list(
                range(h["vocab_size"], h["vocab_size"] + len(durations))))):
        raise ValueError("unsupported transducer dimensions, class layout or generation options")
    pred = dict(pred_hidden=hidden, pred_rnn_layers=layers)
    # Retain NeMo's dropout slot in joint_net. It is an identity at inference.
    net = dict(encoder_hidden=width, pred_hidden=hidden, joint_hidden=hidden, activation=h.get("hidden_act", "relu"),
               dropout=True)
    cfg.update(target="EncDecRNNTBPEModel",
               decoder=dict(_target_=_MODULE + "RNNTDecoder", vocab_size=len(tokenizer), prednet=pred),
               joint=dict(_target_=_MODULE + "RNNTJoint", jointnet=net, num_extra_outputs=len(durations), **vocab),
               decoding=dict(strategy="greedy_batch", model_type=kind, durations=durations,
                             greedy={"max_symbols": h.get("max_symbols_per_step", 10)}))
    if h["model_type"] == "nemotron3_5_asr":
        codes = proc["prompt_dictionary"]
        if (codes["auto"] != h["default_prompt_id"] or proc.get("num_prompts", h["num_prompts"]) != h["num_prompts"]
                or h["prompt_intermediate_size"] != 2 * width):
            raise ValueError("inconsistent Nemotron prompt configuration")
        cfg.update(target="EncDecRNNTBPEModelWithPrompt", num_prompts=h["num_prompts"],
                   model_defaults=dict(enc_hidden=width, prompt_dictionary=codes))
    return cfg


def _features(spec, filter_dtype="float32"):
    """Rebuild the two FP32 NeMo buffers absent from Transformers state_dicts."""
    import numpy as np
    import torch

    # Slaney's piecewise-linear/log Mel scale and area-normalized triangles.
    step = np.log(6.4) / 27
    high = spec.rate / 2
    upper = high / (200 / 3) if high < 1000 else 15 + np.log(high / 1000) / step
    mel = np.linspace(0, upper, spec.features + 2)
    hz = mel * (200 / 3)
    hz[mel >= 15] = 1000 * np.exp(step * (mel[mel >= 15] - 15))
    freq = np.fft.rfftfreq(spec.fft, d=1 / spec.rate)
    weights = np.empty((spec.features, len(freq)), dtype=np.float32)
    for i, row in enumerate(weights):
        a, b, c = hz[i:i + 3]
        # Negate the left ramp after subtraction to preserve the exported
        # negative zero at a bin that is exactly on the lower boundary.
        # NEON and x86 maximum can choose different operands for a +/-0 tie.
        # Clip strictly negative values and keep the ramp's own boundary bit.
        ramp = np.minimum(-(a - freq) / (b - a), (c - freq) / (c - b))
        row[:] = np.where(ramp < 0, 0.0, ramp)
    # Round the triangles before scaling, as in the exported NeMo filterbank.
    weights *= (2 / (hz[2:] - hz[:-2]))[:, None]
    window = torch.hann_window(spec.window, periodic=False, dtype=torch.float32, device="cpu")
    # Some streaming processors round both constants while computing FP32 features.
    dtype = getattr(torch, filter_dtype)
    return {"preprocessor.featurizer.window": window.to(dtype).float(),
            "preprocessor.featurizer.fb": torch.from_numpy(weights[None]).to(dtype).float()}


_PREFIX = {
    "decoder.decoder_layers.0.": "ctc_head.",
    "decoder.prediction.embed.": "decoder.embedding.",
    "decoder.prediction.dec_rnn.lstm.": "decoder.lstm.",
    "joint.enc.": "encoder_projector.",
    "joint.pred.": "decoder.decoder_projector.",
    "joint.joint_net.2.": "joint.head.",
    "prompt_kernel.0.": "prompt_projector.linear_1.",
    "prompt_kernel.2.": "prompt_projector.linear_2.",
    "encoder.pre_encode.out.": "encoder.subsampling.linear.",
}

_ATTN = {
    "pos_bias_u": "bias_u", "pos_bias_v": "bias_v", "linear_pos": "relative_k_proj",
    "linear_q": "q_proj", "linear_k": "k_proj", "linear_v": "v_proj", "linear_out": "o_proj",
}


def _hf_name(key, causal):
    """Names change, but the projection, attention and IFGO weights keep their layout."""
    for prefix, hf in _PREFIX.items():
        if key.startswith(prefix):
            return hf + key[len(prefix):]
    if key.startswith("encoder.pre_encode.conv."):
        i, param = key.removeprefix("encoder.pre_encode.conv.").split(".")
        stage = "layers." + i
        if causal:
            stage = "conv_in"
            if int(i):
                level, branch = divmod(int(i) - 2, 3)
                op = ("depthwise_conv", "pointwise_conv")[branch]
                stage = f"layers.{level}.{op}"
        return f"encoder.subsampling.{stage}.{param}"
    if key.startswith("encoder.layers."):
        parts = key.replace(".conv.batch_norm.", ".conv.norm.").split(".")
        if parts[3] == "self_attn":
            parts[4] = _ATTN[parts[4]]
        return ".".join(parts)
    raise ValueError("no known Transformers counterpart for " + key)


def _inventory(bundle):
    from .network import Architecture, build_parts

    arch = Architecture.read(bundle)
    _, modules = build_parts(bundle, arch)
    schema = {}
    for prefix, module in modules.items():
        if prefix == "preprocessor.featurizer.":
            continue
        for local, tensor in module.state_dict().items():
            key = prefix + local if prefix.endswith(".") else local
            name = _hf_name(key, arch.encoder.causal)
            if name in schema:
                raise ValueError("ambiguous Transformers name " + name)
            schema[name] = key, tensor
    return arch.frontend, schema


def _header(fp, size, schema):
    """Validate all offsets against the file and the inferred module shapes."""
    prefix = fp.read(8)
    n = int.from_bytes(prefix, "little")
    if len(prefix) != 8 or not 2 <= n <= min(size - 8, 16 << 20):
        raise ValueError("invalid safetensors header size")
    raw = fp.read(n)
    if len(raw) != n or not raw.startswith(b"{"):
        raise ValueError("truncated or invalid safetensors header")
    entries = _json(raw)
    meta = entries.pop("__metadata__", {})
    if not entries or not isinstance(meta, dict) or any(not isinstance(v, str) for v in meta.values()):
        raise ValueError("empty shard or invalid safetensors metadata")
    order = []
    for name, record in entries.items():
        if name not in schema:
            raise ValueError("unexpected Transformers tensor " + name)
        _, tensor = schema[name]
        dtype, shape = record["dtype"], record["shape"]
        offsets = record["data_offsets"]
        if (dtype not in _TYPES or (dtype != "I64") != tensor.is_floating_point()
                or shape != list(tensor.shape) or any(type(d) is not int for d in shape)
                or not isinstance(offsets, list) or len(offsets) != 2 or any(type(i) is not int for i in offsets)
                or offsets[1] - offsets[0] != tensor.numel() * _TYPES[dtype][1]):
            raise ValueError("incorrect safetensors dtype, shape or byte range for " + name)
        order.append((*offsets, name, dtype))
    order.sort()
    last = 0
    for start, end, _, _ in order:
        if start != last:
            raise ValueError("overlap or gap in safetensors data")
        last = end
    if last != size - n - 8:
        raise ValueError("truncated or trailing safetensors data")
    return prefix + raw, order


def _weights(member, names, index, schema, tensors):
    import torch

    shards = sorted(name for name in names if name.endswith(".safetensors"))
    if not shards or len(shards) > 256 or (index is None and len(shards) != 1):
        raise ValueError("expected one safetensors file or an indexed set of shards")
    owners = dict.fromkeys(schema, shards[0]) if index is None else index["weight_map"]
    if not isinstance(owners, dict) or owners.keys() != schema.keys() or set(owners.values()) != set(shards):
        raise ValueError("safetensors index does not match expected tensors and local shards")
    seen, hashes, state = set(), [], {}
    total, payload = 0, 0
    for shard in shards:
        fp, size = member(shard, (32 << 30) - total)
        header, order = _header(fp, size, schema)
        digest = hashlib.sha256(header)
        total += size
        payload += size - len(header)
        for start, end, name, dtype in order:
            if name in seen or owners[name] != shard:
                raise ValueError("duplicate tensor or incorrect shard assignment for " + name)
            seen.add(name)
            if tensors:
                key, tensor = schema[name]
                storage = bytearray(end - start)
                if fp.readinto(storage) != len(storage):
                    raise ValueError("truncated tensor " + name)
                digest.update(storage)
                state[key] = torch.frombuffer(storage, dtype=getattr(torch, _TYPES[dtype][0])).view(tensor.shape)
        if not tensors:
            while chunk := fp.read(4 << 20):
                digest.update(chunk)
        hashes.append((shard, digest.hexdigest()))
    if seen != schema.keys():
        raise ValueError("missing Transformers tensor " + min(schema.keys() - seen))
    if index is None:
        return hashes[0][1], total, state
    if index.get("metadata", {}).get("total_size", payload) != payload:
        raise ValueError("inconsistent shard index total_size")
    return fingerprint(["hf-shards-v1", index, hashes]), total, state


def _metadata(member, names, container):
    files, meta, vocab = {}, {}, {}
    for name in ("config.json", "processor_config.json", "preprocessor_config.json", "generation_config.json",
                 "tokenizer.json", "tokenizer_config.json", "vocab.json", "special_tokens_map.json"):
        if name in names:
            raw = member(name, 64 << 20)[0].read()
            files[name] = _json(raw)
            group = vocab if name.startswith(("tokenizer", "vocab", "special_tokens")) else meta
            group[name] = hashlib.sha256(raw).hexdigest()
    companions = names.intersection(("tokenizer.model", "spiece.model"))
    if len(companions) > 1:
        raise ValueError("ambiguous SentencePiece companions")
    tokenizer = _Metaspace(files, companion=bool(companions))
    cfg = _config(files, tokenizer)
    if companions:
        name = companions.pop()
        raw = member(name, 64 << 20)[0].read()
        vocab[name] = hashlib.sha256(raw).hexdigest()
        tokenizer = _sentencepiece(raw, tokenizer)
    bundle = Bundle(cfg, tokenizer, "", fingerprint(["hf-nemo-v1", meta]),
                    fingerprint(["hf-metaspace-v1", vocab]), container, None, 0, "huggingface")
    return bundle


def load_hf(source, *, tensors=True, expected_id=None):
    """Verify a local safetensors directory and return a NeMo-layout Bundle."""
    path = Path(source).expanduser().resolve(strict=True)
    if not path.is_dir() or sys.byteorder != "little":
        raise ValueError("expected a local Transformers directory on a little-endian host")
    with _members(path) as (member, container):
        names = {p.name for p in path.iterdir()}
        indices = [name for name in names if name.endswith(".safetensors.index.json")]
        if len(indices) > 1:
            raise ValueError("ambiguous safetensors index")
        index = _json(member(indices[0], 16 << 20)[0].read()) if indices else None
        try:
            bundle = _metadata(member, names, container)
            frontend, schema = _inventory(bundle)
            weights, size, state = _weights(member, names, index, schema, tensors)
        except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
            raise ValueError("incomplete or unsupported Transformers export") from exc
        result = replace(bundle, weights=weights, tensor_bytes=size)
        if expected_id is not None and result.model_id != expected_id:
            raise ValueError("unexpected model identity")
        if tensors:
            state.update(_features(frontend, bundle.config["preprocessor"]["mel_filters_dtype"]))
            result = replace(result, state=state)
        return result
