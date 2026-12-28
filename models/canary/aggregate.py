"""Read the ordered, disjoint BPE ranges used by Canary and Canary Flash."""

from hashlib import sha256


class Aggregate:
    """Only special controls have global names. Text IDs retain their language offsets."""

    def __init__(self, processors, identity):
        self.identity = identity
        self.order = tuple(processors)
        self.languages = tuple(lang for lang in processors if lang != "spl_tokens")
        self._processors = processors
        self._offsets = {}
        self._pieces = []
        for lang, processor in processors.items():
            self._offsets[lang] = len(self._pieces)
            self._pieces.extend(processor.id_to_piece(i) for i in range(processor.get_piece_size()))

    def __len__(self):
        return len(self._pieces)

    def get_piece_size(self):
        return len(self)

    def piece_to_id(self, token):
        return self._offsets["spl_tokens"] + self._processors["spl_tokens"].piece_to_id(token)

    def id_to_piece(self, index):
        return self._pieces[index]

    def context(self, text, lang):
        return tuple(self._offsets[lang] + idx for idx in self._processors[lang].encode(text))

    def decode_ids(self, indexes):
        # NeMo AggregateTokenizer joins raw pieces, retaining the initial space.
        return "".join(self._pieces[i] for i in indexes).replace("▁", " ")


def load_aggregate(cfg, member):
    """Parse only referenced SentencePiece models. Bind both language order and raw bytes."""
    from sentencepiece import SentencePieceProcessor

    groups = cfg["tokenizer"].get("langs")
    if not isinstance(groups, dict) or len(groups) < 2 or "spl_tokens" not in groups:
        raise ValueError("missing Canary language or control tokenizer")
    remaining = 64 << 20
    processors = {}
    identity = sha256(b"canary-aggregate-v1")
    for lang, entry in groups.items():
        if (not isinstance(lang, str) or not lang or not isinstance(entry, dict)
                or entry.get("type") != "bpe" or not isinstance(entry.get("model_path"), str)):
            raise ValueError("expected a BPE model for each Canary tokenizer")
        stream, size = member(entry["model_path"].removeprefix("nemo:"), remaining)
        raw = stream.read()
        if len(raw) != size or not 0 < size <= remaining:
            raise ValueError("invalid Canary tokenizer size")
        remaining -= size
        for part in (lang.encode(), raw):
            identity.update(len(part).to_bytes(8, "big"))
            identity.update(part)
        processors[lang] = SentencePieceProcessor(model_proto=raw)
    key = identity.hexdigest()
    return Aggregate(processors, key), key
