"""Validate NeMo's Canary2 contract before loading the Transformer."""

from dataclasses import dataclass
from hashlib import sha256
import re

from .aggregate import Aggregate


# The official v2 tokenizer contains language controls beyond the trained pairs.
# A caller may give a different language inventory for a fine-tuned checkpoint.
LANGUAGES = tuple("bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split())


@dataclass(frozen=True)
class DecoderSpec:
    encoder_size: int
    hidden_size: int
    inner_size: int
    num_layers: int
    num_heads: int
    vocab_size: int
    max_sequence_length: int
    search: str
    max_generation_delta: int


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"Canary requires a positive integer for {name}")
    return value


def decoder_spec(cfg):
    """Read declared dimensions and search policy, without instantiating config targets."""
    try:
        tokenizer = cfg["tokenizer"]
        kind = tokenizer["custom_tokenizer"]["_target_"].split(".")[-1]
        if (cfg["prompt_format"], tokenizer["type"], kind) not in (
                ("canary2", "bpe", "CanaryBPETokenizer"),
                ("canary2", "agg", "CanaryTokenizer"),
                ("canary", "agg", "CanaryTokenizer")):
            raise ValueError("unsupported Canary prompt and tokenizer combination")
        decoder = cfg["transf_decoder"]
        params = decoder["config_dict"]
        head = cfg["head"]
        defaults = cfg["model_defaults"]
        encoder = _positive(cfg["encoder"]["d_model"], "encoder width")
        hidden = _positive(params["hidden_size"], "decoder width")
        heads = _positive(params["num_attention_heads"], "attention heads")
        if (hidden % heads or hidden != defaults["lm_dec_hidden"] or hidden != head["hidden_size"]
                or defaults["asr_enc_hidden"] != encoder):
            raise ValueError("inconsistent Canary hidden sizes or attention head count")
        if (cfg.get("transf_encoder", {}).get("num_layers", 0) != 0 or decoder.get("encoder")
                or decoder.get("pre_ln_final_layer_norm", True) is not True
                or params.get("pre_ln") is not True or params.get("hidden_act", "relu") != "relu"
                or params.get("num_token_types", 2) != 0 or params.get("learn_positional_encodings", False)
                or any(params.get(k) is not None for k in ("embedding", "norm", "self_attn", "cross_attn", "feed_forward"))
                or head["_target_"].split(".")[-1] != "TokenClassifier" or head.get("num_layers", 1) != 1):
            raise ValueError("expected the pre-normalized Canary2 Transformer and one tied output projection")
        vocabulary = _positive(head["num_classes"], "classifier rows")
        if vocabulary % 8 or params.get("vocab_size") not in (None, "None", vocabulary):
            raise ValueError("Canary decoder vocabulary must match the padded classifier")
        decoding = cfg["decoding"]
        strategy = decoding["strategy"]
        search = "greedy" if strategy == "greedy_batch" else strategy
        if search not in ("greedy", "beam"):
            raise ValueError("unsupported Canary search")
        options = decoding.get(search, {})
        # NeMo can serialize the full default BoostingTreeModelConfig on a fine-tune.
        # It activates a fusion model only when one of its actual inputs is present.
        tree = options.get("boosting_tree")
        biasing = tree is not None and (
            not isinstance(tree, dict) or tree.get("model_path") is not None
            or tree.get("key_phrases_file") is not None or tree.get("key_phrases_list")
            or tree.get("key_phrase_items_list"))
        if (search == "beam" and (_positive(options.get("beam_size", 1), "beam size") != 1
                                  or options.get("search_type", "default") != "default"
                                  or options.get("return_best_hypothesis", True) is not True)
                or _positive(options.get("n_samples", 1), "sample count") != 1
                or options.get("temperature") is not None
                or options.get("ngram_lm_model") is not None or biasing):
            raise ValueError("Canary supports only deterministic greedy or beam size 1 without external models")
        delta = options.get("max_generation_delta", -1)
        if type(delta) is not int or delta < -1:
            raise ValueError("invalid Canary generation delta")
        return DecoderSpec(
            encoder, hidden, _positive(params["inner_size"], "inner width"),
            _positive(params["num_layers"], "decoder layers"), heads, vocabulary,
            _positive(params.get("max_sequence_length", 512), "position limit"), search, delta,
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("incomplete Canary decoder configuration") from exc


@dataclass(frozen=True)
class Prompt:
    ids: tuple[int, ...]
    eos: int
    pad: int
    vocab_size: int
    tokenizer: str
    is_translation: bool = False


def _language(value):
    if not isinstance(value, str):
        raise ValueError("expected a Canary language code")
    code = value[2:-2] if value.startswith("<|") and value.endswith("|>") else value
    if not re.fullmatch(r"[a-z]{2,3}(?:-[A-Za-z0-9]+)*", code):
        raise ValueError("invalid Canary language code")
    return code


def _punctuation(value):
    if value is True or value in ("<|pnc|>", "yes", "pnc", "true", "True", "1"):
        return "<|pnc|>"
    if value is False or value in ("<|nopnc|>", "no", "nopnc", "false", "False", "0"):
        return "<|nopnc|>"
    raise ValueError("expected a boolean or a recognized Canary pnc setting")


class PromptCodec:
    """Encode a whole Canary2 prompt with the actual SentencePiece normalization rules."""

    def __init__(self, cfg, processor, *, languages=None):
        self.spec = decoder_spec(cfg)
        self._sp = processor
        self._legacy = cfg["prompt_format"] == "canary"
        self._aggregate = isinstance(processor, Aggregate)
        if (self._aggregate != (cfg["tokenizer"]["type"] == "agg")
                or self._aggregate and processor.order != tuple(cfg["tokenizer"].get("langs", {}))):
            raise ValueError("Canary tokenizer type or order does not match configuration")
        self.tokenizer = (processor.identity if self._aggregate else
                          sha256(processor.serialized_model_proto()).hexdigest())
        self.vocab_size = processor.get_piece_size()
        if (self.vocab_size + 7) // 8 * 8 != self.spec.vocab_size:
            raise ValueError("Canary tokenizer size differs from classifier rows")
        self.eos = self._control("<|endoftext|>")
        self.pad = self._control("<pad>")
        if cfg.get("loss", {}).get("pad_id", self.pad) != self.pad:
            raise ValueError("inconsistent Canary pad ID")
        if languages is None:
            languages = cfg.get("languages")
        self._official = languages is None
        if self._official:
            languages = (processor.languages if self._aggregate else
                         tuple(lang for lang in LANGUAGES if self._known(f"<|{lang}|>")))
        elif not isinstance(languages, (tuple, list)):
            raise ValueError("give a sequence of trained Canary languages")
        self.languages = tuple(_language(lang) for lang in languages)
        if not self.languages or len(self.languages) != len(set(self.languages)):
            raise ValueError("expected unique trained Canary language codes")
        for lang in self.languages:
            self._control(f"<|{lang}|>")
            if self._aggregate and lang not in processor.languages:
                raise ValueError("Canary language lacks its own BPE tokenizer")
        self._control("<|startoftranscript|>")
        try:
            defaults = [row["slots"] for row in cfg.get("prompt_defaults") or () if row["role"] == "user"]
            if self._legacy and not defaults:
                defaults = [dict(source_lang="en", target_lang="en", pnc=True)]
            if len(defaults) != 1:
                raise ValueError("expected one set of Canary user prompt defaults")
            slots = defaults[0]
            self._source = _language(slots["source_lang"])
            self._target = _language(slots["target_lang"])
            self._pnc = _punctuation(slots["pnc"])
            self._context = slots.get("decodercontext", "")
            self._control(self._pnc)
            if self._legacy:
                self._control("<|transcribe|>")
                self._control("<|translate|>")
                return
            for key, token in (("emotion", "<|emo:undefined|>"), ("itn", "<|noitn|>"),
                               ("timestamp", "<|notimestamp|>"), ("diarize", "<|nodiarize|>")):
                if slots.get(key) != token:
                    raise ValueError(f"unsupported Canary {key} default")
                self._control(token)
            self._control("<|startofcontext|>")
        except (KeyError, TypeError) as exc:
            raise ValueError("incomplete Canary user prompt defaults") from exc

    def _known(self, token):
        index = self._sp.piece_to_id(token)
        return 0 <= index < self.vocab_size and self._sp.id_to_piece(index) == token

    def _control(self, token):
        if not self._known(token):
            raise ValueError(f"missing Canary control token {token}")
        return self._sp.piece_to_id(token)

    def batch(self, size, source_lang=None, target_lang=None, pnc=None):
        """Broadcast scalar settings, retaining the caller's row order for sequences."""
        _positive(size, "prompt batch size")
        settings = (source_lang, target_lang, pnc)
        if not any(isinstance(item, (tuple, list)) for item in settings):
            return (self.prompt(*settings),) * size
        columns = tuple(item if isinstance(item, (tuple, list)) else (item,) * size for item in settings)
        if any(len(column) != size for column in columns):
            raise ValueError("expected one Canary prompt setting per input")
        prompts = tuple(self.prompt(*row) for row in zip(*columns, strict=True))
        if any(len(prompt.ids) != len(prompts[0].ids) for prompt in prompts):
            raise ValueError("group Canary prompts by encoded length")
        return prompts

    def prompt(self, source_lang=None, target_lang=None, pnc=None, *, decodercontext=None):
        """Build one ASR or translation request. A source alone means same-language ASR."""
        source = self._source if source_lang is None else _language(source_lang)
        if target_lang is None:
            target = self._target if source_lang is None else source
        else:
            target = _language(target_lang)
        if source not in self.languages or target not in self.languages:
            raise ValueError("language outside the declared Canary training set")
        if self._official and source != target and "en" not in (source, target):
            raise ValueError("official Canary translation requires English on one side")
        context = self._context if decodercontext is None else decodercontext
        if not isinstance(context, str) or "<|" in context or "<pad>" in context:
            raise ValueError("expected plain Canary decoder context")
        punctuation = self._pnc if pnc is None else _punctuation(pnc)
        if self._legacy:
            if context:
                raise ValueError("Canary v1 does not support decoder context")
            task = "<|transcribe|>" if source == target else "<|translate|>"
            ids = tuple(self._control(t) for t in (
                "<|startoftranscript|>", f"<|{source}|>", task, f"<|{target}|>", punctuation))
        else:
            controls = ("<|startoftranscript|>", "<|emo:undefined|>", f"<|{source}|>", f"<|{target}|>",
                        punctuation, "<|noitn|>", "<|notimestamp|>", "<|nodiarize|>")
            suffix = tuple(self._control(token) for token in controls)
            start = self._control("<|startofcontext|>")
            if self._aggregate:
                ids = (start,) + self._sp.context(context, target) + suffix
            else:
                # Encoding controls one by one would drop the optional SentencePiece separator.
                ids = tuple(self._sp.encode("<|startofcontext|>" + context + "".join(controls)))
            if len(ids) < len(suffix) + 1 or ids[-len(suffix):] != suffix or ids.count(start) != 1:
                raise ValueError("invalid Canary prompt encoding")
        if self.pad in ids or self.eos in ids or len(ids) >= self.spec.max_sequence_length:
            raise ValueError("invalid or oversized Canary prompt encoding")
        return Prompt(ids, self.eos, self.pad, self.vocab_size, self.tokenizer, is_translation=source != target)

    def decode(self, ids):
        seq = list(ids)
        if any(type(i) is not int or i < 0 or i >= self.vocab_size for i in seq):
            raise ValueError("Canary prediction is outside the actual tokenizer")
        return self._sp.decode_ids(seq)
