"""Bounded Qwen2 byte BPE. Re-export the standard frontend for SDK callers."""
import unicodedata

from .reading import CONTROLS, SPECIAL, TEXT_LANGUAGES, ZH, _SCAN, _bypass, _normalize, _validate, normalize

# Qwen2 pre-tokenization, matching transformers 4.51.3 Qwen2Converter.
PATTERN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
BREAKS = "。！？；：、.!?;:"
_CLOSE = '"”’」』》）)]'
_MAX_TAG = max(map(len, SPECIAL))
_PAIRS = {"<strong>": "</strong>", "<laughter>": "</laughter>"}


def _control_at(text, boundary):
    for tag in CONTROLS.finditer(text, max(0, boundary - _MAX_TAG), boundary + _MAX_TAG):
        if tag.start() < boundary < tag.end():
            return tag


def _joined(part, end):
    """Common clusters in mixed-script text, including adjacent flag pairs."""
    c = part[end]
    if (unicodedata.category(c).startswith("M") or "\u200d" in part[end-1:end+1]
            or "\U0001f3fb" <= c <= "\U0001f3ff"):
        return True
    if "\U0001f1e6" <= c <= "\U0001f1ff":
        i = end
        while i and "\U0001f1e6" <= part[i-1] <= "\U0001f1ff":
            i -= 1
        return (end - i) % 2 == 1
    return False


def _scope_cut(part, end, encode, limit):
    """Prefer intact emphasis/laughter scopes over the soft balancing target."""
    if not any(tag in part for tag in _PAIRS):
        return end
    stack, spans = [], []
    for match in CONTROLS.finditer(part):
        tag = match.group()
        if tag in _PAIRS:
            stack.append((match.start(), _PAIRS[tag]))
        elif stack and tag == stack[-1][1]:
            left, _ = stack.pop()
            if left < end < match.end():
                spans.append((left, match.end()))
    # Outermost first. If a leading scope is itself over budget, retain
    # ordinary chunking and still protect any smaller nested scope that fits.
    for left, right in reversed(spans):
        if len(encode(part[:right])) <= limit:
            return right
        if left:
            return left
    return end


def _cut(part, budget):
    """Prefer sentence and word boundaries, never the interior of a control."""
    end = budget
    space = 0
    for i in range(budget - 1, budget // 2 - 1, -1):
        c = part[i]
        if c in BREAKS + "\r\n":
            if (c in ".:?" and i and part[i-1].isascii() and part[i+1].isascii()
                    and not part[i+1].isspace() and part[i+1] not in _CLOSE):
                continue
            j = i + 1
            while j < budget and part[j] in _CLOSE:
                j += 1
            if part[j] not in _CLOSE:
                end = j
                break
        if not space and (c.isspace() or c in "，,"):
            if c != "," or not part[i+1].isdigit():
                space = i + 1
    else:
        end = space or budget
    if part[end-1].isascii():
        for word in _SCAN.finditer(part):
            if word.start() >= end:
                break
            if max(1, budget // 2) <= word.start() < end < word.end():
                end = word.start()
                break
    while end and _joined(part, end):
        end -= 1
    tag = _control_at(part, end)
    return tag.start() if tag else end


class Text:
    lexicon = None

    def __init__(self, inventory, *, lexicon=None):
        self.lexicon = lexicon
        from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers

        vocab, merges = (str(inventory.path("CosyVoice-BlankEN/" + name)) for name in ("vocab.json", "merges.txt"))
        self.bpe = Tokenizer(models.BPE.from_file(vocab, merges))
        self.bpe.normalizer = normalizers.NFC()
        self.bpe.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        self.bpe.add_special_tokens(list(SPECIAL))
        if any(self.bpe.token_to_id(s) != 151643 + i for i, s in enumerate(SPECIAL)):
            raise ValueError("incompatible CosyVoice 2 special tokens")

    def encode(self, text):
        _validate(text)
        return self.bpe.encode(text).ids

    def segments(self, text, frontend=True, limit=80, *, language="auto"):
        _validate(text)
        if language not in TEXT_LANGUAGES or not frontend and language != "auto":
            raise ValueError("invalid target normalization language")
        if type(limit) is not int or not 1 <= limit <= 256:
            raise ValueError("invalid segment token budget")
        lexicon = self.lexicon if frontend else None
        frontend = frontend and not _bypass(text, language)
        if frontend:
            text = _normalize(text, language)
            if text and text[-1] not in BREAKS + _CLOSE:
                zh = language == "zh" or language == "auto" and ZH.search(text)
                text += "。" if zh else "."
        if lexicon is not None:
            text = lexicon.apply(text)
        if not any(c.isalnum() for c in text):
            raise ValueError("text has no pronounceable content")
        # Work on bounded windows even for punctuation-free or pathological
        # inputs. Token offsets are hints only: re-encoding a prefix may merge
        # differently, and several byte tokens may share a Unicode character.
        start = 0
        while start < len(text):
            stop = start + max(limit * 8, _MAX_TAG * 2)
            # A highly compressible prefix can reach the character window
            # before filling the token budget. BPE must see the complete tag.
            overlap = _control_at(text, stop) if stop < len(text) else None
            part = text[start:overlap.end() if overlap else stop]
            tokenizer = getattr(self, "bpe", None)
            encoded = tokenizer.encode(part) if tokenizer else None
            ids = encoded.ids if encoded else self.encode(part)
            if len(ids) <= limit and start + len(part) == len(text):
                if ids and (not frontend or any(c.isalnum() for c in part)):
                    yield ids
                break
            target = limit
            if start + len(part) == len(text) and len(ids) <= limit + limit // 4:
                target = (len(ids) + 1) // 2
            if encoded and len(ids) > target:
                budget = min(len(part) - 1, encoded.offsets[target][0])
            elif len(ids) <= limit:
                budget = len(part) - _MAX_TAG
            else:
                budget = min(len(part) - 1, target)
            while True:
                end = _cut(part, budget) if budget else 0
                if not end and target < limit:
                    # Balancing the short tail is optional. A control or a
                    # joined glyph may fit the real limit but not half a tail.
                    target = limit
                    budget = min(len(part) - 1, encoded.offsets[limit][0] if encoded else limit)
                    continue
                if not end:
                    raise ValueError("text segment cannot fit the token limit")
                end = _scope_cut(part, end, self.encode, limit)
                chunk = self.encode(part[:end])
                if chunk and len(chunk) <= limit:
                    break
                budget = end - 1
            if not frontend or any(c.isalnum() for c in part[:end]):
                yield chunk
            start += end

    def incremental(self, chunks, limit=256):
        """Keep the original generator's BPE boundaries and never read ahead."""
        count = 0
        for index, part in enumerate(chunks):
            if index >= 4096 or not isinstance(part, str) or len(part) > 4096:
                raise ValueError("expected bounded text fragments")
            for token in self.encode(part):
                count += 1
                if count > limit:
                    raise ValueError("stream exceeds one utterance; split at a sentence boundary")
                yield token
        if not count:
            raise ValueError("empty text stream")
