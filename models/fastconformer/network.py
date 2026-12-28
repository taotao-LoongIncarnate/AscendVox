"""One verified NeMo export, including all of its declared prediction heads."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from .encoder import EncoderSpec, FastConformer
from .frontend import FeatureSpec, Frontend
from .source import TextCodec, load_source


@dataclass(frozen=True)
class Architecture:
    family: str
    heads: tuple[str, ...]
    encoder: EncoderSpec
    frontend: FeatureSpec
    vocabulary: int
    prompts: int

    @classmethod
    def read(cls, bundle):
        cfg = bundle.config
        try:
            encoder = EncoderSpec.read(cfg)
            frontend = FeatureSpec.read(cfg)
            target = cfg.get("target", cfg.get("_target_", "")).split(".")[-1]
            prompts = 0
            if target == "EncDecMultiTaskModel" and cfg.get("prompt_format") in ("canary2", "canary"):
                family, heads = "canary", ("canary",)
            elif target == "EncDecCTCModelBPE" and "joint" not in cfg:
                family, heads = "parakeet", ("ctc",)
            elif target in ("EncDecRNNTBPEModel", "EncDecHybridRNNTCTCBPEModel", "EncDecRNNTBPEModelWithPrompt"):
                family = "nemotron" if encoder.causal else "parakeet"
                if not (cfg["decoder"]["_target_"].endswith(".RNNTDecoder")
                        and cfg["joint"]["_target_"].endswith(".RNNTJoint")
                        and cfg["joint"]["jointnet"]["encoder_hidden"] == encoder.width):
                    raise ValueError("incompatible transducer or projection")
                decoding = cfg.get("decoding", {})
                kind = decoding.get("model_type", "tdt" if decoding.get("durations") else "rnnt")
                if kind not in ("tdt", "rnnt"):
                    raise ValueError("unexpected transducer type")
                heads = (kind, "aux_ctc") if target == "EncDecHybridRNNTCTCBPEModel" else (kind,)
                if target == "EncDecRNNTBPEModelWithPrompt":
                    prompts = cfg["num_prompts"]
                    codes = cfg["model_defaults"]["prompt_dictionary"]
                    if (not encoder.causal or type(prompts) is not int or not 0 < prompts <= 65536
                            or cfg["model_defaults"]["enc_hidden"] != encoder.width
                            or "auto" not in codes or any(type(i) is not int or not 0 <= i < prompts
                                                         for i in codes.values())):
                        raise ValueError("invalid Nemotron language projection")
            else:
                raise ValueError("unknown NeMo ASR architecture")
            if "ctc" in heads or "aux_ctc" in heads:
                dec = (cfg if "ctc" in heads else cfg["aux_ctc"])["decoder"]
                if (not dec["_target_"].endswith(".ConvASRDecoder")
                        or (dec.get("feat_in") or encoder.width) != encoder.width):
                    raise ValueError("invalid CTC projection")
            if cfg["tokenizer"]["type"] not in (("bpe", "agg") if family == "canary" else ("bpe",)):
                raise ValueError("unsupported tokenizer")
            return cls(family, heads, encoder, frontend, len(bundle.tokenizer), prompts)
        except (KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ValueError("incomplete or invalid NeMo ASR configuration") from exc


def build_parts(bundle, arch, *, languages=None):
    """Meta modules validate the complete inventory before allocating a device."""
    cfg = bundle.config
    if arch.family == "canary":
        from models.canary import PromptCodec, build_decoder
        codec = PromptCodec(cfg, bundle.tokenizer, languages=languages)
    else:
        from models.transducer.decoding import build_decoder
        if languages is not None:
            raise ValueError("only Canary has a configurable language inventory")
        codec = TextCodec(cfg, bundle.tokenizer)
    with torch.device("meta"):
        pre = Frontend(arch.frontend)
        enc = FastConformer(arch.encoder)
        modules = {"preprocessor.featurizer.": pre, "encoder.": enc}
        for head in arch.heads:
            if head == "canary":
                decoder = build_decoder(cfg, codec=codec)
            else:
                decoder = build_decoder(cfg, head)
                if decoder.blank != arch.vocabulary:
                    raise ValueError("decoder blank does not follow all tokenizer entries")
            # Decoder state keys are already absolute. A tuple keeps a hybrid
            # checkpoint's two heads distinct while validating the full file.
            modules[head] = decoder
        if arch.prompts:
            d = arch.encoder.width
            modules["prompt_kernel."] = nn.Sequential(nn.Linear(d + arch.prompts, 2*d), nn.ReLU(),
                                                       nn.Linear(2*d, d))
    return codec, modules


def _load_all(modules, state):
    required = set()
    prepared = []
    for name, module in modules.items():
        local = {}
        for key, expected in module.state_dict().items():
            full = name + key if name.endswith(".") else key
            actual = state.get(full)
            if (full in required or actual is None or actual.shape != expected.shape
                    or (expected.is_floating_point() and actual.dtype not in
                        (torch.float16, torch.float32, torch.bfloat16))
                    or (not expected.is_floating_point() and actual.dtype != expected.dtype)):
                raise ValueError("missing, incompatible or ambiguous NeMo tensor: " + full)
            required.add(full)
            local[key] = actual
        prepared.append((module, local))
    extra = state.keys() - required
    if extra:
        raise ValueError("undeclared NeMo tensors: " + ", ".join(sorted(extra)[:3]))
    for module, local in prepared:
        module.load_state_dict(local, strict=True, assign=True)
        module.requires_grad_(False).eval()


@dataclass
class Network:
    arch: Architecture
    codec: Any
    frontend: Frontend
    encoder: FastConformer
    head: nn.Module
    kind: str
    prompt: nn.Module | None
    languages: dict[str, int]

    def language(self, name):
        if not self.languages:
            if name is not None:
                raise ValueError("this model does not accept a language prompt")
            return None
        name = "auto" if name is None else name
        if not isinstance(name, str) or not name:
            raise ValueError("expected one language code")
        if name in self.languages:
            return self.languages[name]
        matches = [v for key, v in self.languages.items() if key.startswith(name + "-")]
        if len(matches) != 1:
            raise ValueError("unknown or ambiguous language prompt")
        return matches[0]

    def condition(self, x, ids):
        if self.prompt is None:
            return x
        features = x.new_zeros(len(x), self.arch.prompts)
        features.scatter_(1, torch.tensor(ids, device=x.device)[:, None], 1.)
        return self.prompt(torch.cat((x, features[:, None, :].expand(-1, x.size(1), -1)), dim=-1))


def construct(bundle, arch, *, head=None, languages=None, context=None):
    if head is None:
        head = arch.heads[0]
    if head not in arch.heads:
        raise ValueError("requested prediction head is not present")
    codec, modules = build_parts(bundle, arch, languages=languages)
    if bundle.state is None:
        raise ValueError("model inspection did not load weights")
    _load_all(modules, bundle.state)
    enc = modules["encoder."]
    if context is not None:
        if not arch.encoder.causal or tuple(context) not in arch.encoder.contexts:
            raise ValueError("context is not declared by this streaming model")
        enc.context = tuple(context)
    network = Network(arch, codec, modules["preprocessor.featurizer."].float(), enc,
                      modules[head], head, modules.get("prompt_kernel."),
                      bundle.config["model_defaults"]["prompt_dictionary"] if arch.prompts else {})
    return network


def inspect_model(source, *, family=None, analyze=False, expected_id=None):
    bundle = load_source(source, tensors=analyze, expected_id=expected_id)
    arch = Architecture.read(bundle)
    if family is not None and family != arch.family:
        raise ValueError("checkpoint belongs to " + arch.family)
    _, modules = build_parts(bundle, arch)
    if analyze:
        _load_all(modules, bundle.state)
    return {**asdict(arch), "format": bundle.source_format, "model_id": bundle.model_id,
            "weights": bundle.weights, "config": bundle.metadata, "tokenizer": bundle.vocabulary,
            "archive": bundle.container, "checkpoint_bytes": bundle.tensor_bytes,
            "weights_verified": bool(analyze), "device_verified": False,
            "check": "tensor_inventory" if analyze else "metadata_and_hashes",
            "tensor_count": len(bundle.state) if analyze else None}
