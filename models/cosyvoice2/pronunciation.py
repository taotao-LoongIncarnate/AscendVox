"""Optional local spelling hints for CosyVoice 2 synthesis targets."""
from dataclasses import dataclass, field
from hashlib import sha256 as digest
from pathlib import Path
import re
from types import MappingProxyType
import unicodedata

from .requests import decode_request
from .reading import _IDENTIFIER, _LABEL, _MONEY, _SCAN, _SMALL, _TENS, _validate


_MAX_BYTES = 1 << 20
_PROTECTED = re.compile(r"<[^<>]*>|\[[^\[\]]*\]|" + "|".join(sorted(
    {re.escape(zh) for zh, _, _ in _MONEY.values() if len(zh) > 1})))
_LETTERS = re.compile(r"[A-Z](?: [A-Z]){0,3}\b")
_SEPARATORS = re.compile(r"[- '’]")
_RESERVED = {code.casefold() for code in _MONEY}
_RESERVED.update((*_SMALL, *_TENS, "hundred", "thousand", "million", "billion", "penny"))
for _zh, _major, _minor in _MONEY.values():
    _RESERVED.add(_zh)
    for _name in (_major, _minor):
        _RESERVED.update((_name.replace("*", ""), _name.replace("*", "s")))


def _valid(phrase, limit):
    if not isinstance(phrase, str) or not 1 <= len(phrase) <= limit:
        return False
    for word in _SEPARATORS.split(phrase):
        if not word or not word[0].isalpha() or word.casefold() in _RESERVED:
            return False
        if any(c.isnumeric() or not (c.isalpha() or unicodedata.category(c).startswith("M")) for c in word):
            return False
    return True


def _protected(text):
    # Keep controls, links and numeric fields outside the replacement pass.
    # A code may already have been expanded to individual letters and digits.
    mask = bytearray(len(text))
    for m in _PROTECTED.finditer(text):
        mask[m.start():m.end()] = b"\1" * len(m[0])
    for m in _SCAN.finditer(text):
        i, end = m.span()
        left = text[max(0, i-80):i]
        label = _IDENTIFIER.search(left) or _LABEL.search(left)
        if label:
            letters = _LETTERS.match(text, i)
            if letters:
                end = max(end, letters.end())
            i -= len(label[0])
        elif not m["opaque"] and not any(c.isdecimal() for c in m[0]):
            continue
        mask[i:end] = b"\1" * (end - i)
    return mask


def _word(c):
    # Allow an exact name inside unspaced East Asian text.
    return (c.isalnum() and not unicodedata.name(c, "").startswith(("CJK ", "HIRAGANA ", "KATAKANA ", "HANGUL "))
            or unicodedata.category(c).startswith("M"))


def _boundary(text, i):
    if i == 0 or i == len(text):
        return True
    a, b = text[i-1], text[i]
    if a in "_@#/\\+=" or b in "_@#/\\+=" or "Sc" in (unicodedata.category(a), unicodedata.category(b)):
        return False
    if _word(a) and _word(b):
        return False
    joiners = ".-'’"
    return not (a in joiners and i >= 2 and _word(text[i-2])
                or b in joiners and i+1 < len(text) and _word(text[i+1]))


@dataclass(frozen=True)
class Lexicon:
    sha256: str
    _values: MappingProxyType = field(repr=False)
    _widths: MappingProxyType = field(repr=False)
    _prefixes: frozenset = field(repr=False)

    def _possible(self, text, start):
        # In the middle of a name English can pause only at a space. Mandarin
        # fragments end in punctuation, which cannot occur inside a name.
        size = len(text)
        for i in range(start, size):
            widths = self._widths.get(text[i])
            if not widths or not _boundary(text, i):
                continue
            if size - i < widths[0] and text[i:] in self._prefixes:
                return True
            if any(i + n <= size and text[i:i+n] in self._values and _boundary(text, i+n) for n in widths):
                return True
        return False

    def spoken_chunks(self, chunks):
        """Apply to normalized fragments, including names that span several words.

        A fragment from stream_text ends at a word or a pause. Ordinary
        prefixes can go straight to the LM. Starting at a possible name,
        keep the rest of this clause for longest-match and label protection.
        """
        clause = ""
        emitted = 0
        for part in chunks:
            start = len(clause)
            clause += part
            if emitted == start and not self._possible(clause, start):
                emitted = len(clause)
                yield part
            # A period in an identifier label can still change its protection
            # when the next field arrives. Brackets can span several pauses.
            if (clause and clause[-1] in "。！？；，、.!?;,"
                    and not re.search(r"(?i)(?<![A-Za-z])(?:no|ver)\.$", clause)
                    and clause.rfind("<") <= clause.rfind(">")
                    and clause.rfind("[") <= clause.rfind("]")):
                if emitted < len(clause):
                    yield self.apply(clause)[emitted:]
                clause = ""
                emitted = 0
        if emitted < len(clause):
            yield self.apply(clause)[emitted:]

    def apply(self, text):
        """Match the longest eligible literal at each position, never rescanning output."""
        _validate(text)
        if "<|" in text and "|>" in text:
            return text
        mask = _protected(text)
        parts = []
        start, size = 0, len(text)
        for i, c in enumerate(text):
            if i < start or mask[i] or c not in self._widths or not _boundary(text, i):
                continue
            for length in self._widths[c]:
                end = i + length
                if end > len(text):
                    continue
                value = self._values.get(text[i:end])
                if value is not None and _boundary(text, end) and mask.find(1, i, end) < 0:
                    size += len(value) - length
                    if size > 1_000_000:
                        raise ValueError("pronunciation output exceeds the text limit")
                    parts.extend((text[start:i], value))
                    start = end
                    break
        if not parts:
            return text
        parts.append(text[start:])
        return "".join(parts)


def load_lexicon(path, sha256=None):
    """Load a UTF-8 JSON string map once, optionally checking the exact file digest."""
    try:
        source = Path(path)
        if not source.is_file():
            raise ValueError("expected a local pronunciation file")
        with source.open("rb") as f:
            raw = f.read(_MAX_BYTES + 1)
    except (TypeError, OSError):
        raise ValueError("cannot read pronunciation file") from None
    if len(raw) > _MAX_BYTES:
        raise ValueError("pronunciation file exceeds 1 MiB")
    pin = digest(raw).hexdigest()
    if sha256 is not None and sha256 != pin:
        raise ValueError("pronunciation SHA-256 mismatch")
    entries = decode_request(raw)
    if not isinstance(entries, dict) or not 1 <= len(entries) <= 4096:
        raise ValueError("expected a pronunciation object with 1..4096 entries")
    widths = {}
    for name, reading in entries.items():
        if not _valid(name, 96) or not _valid(reading, 160):
            raise ValueError("invalid pronunciation entry")
        widths.setdefault(name[0], set()).add(len(name))
    index = {k: tuple(sorted(v, reverse=True)) for k, v in widths.items()}
    prefixes = frozenset(name[:i] for name in entries for i, c in enumerate(name) if c == " ")
    return Lexicon(pin, MappingProxyType(entries), MappingProxyType(index), prefixes)


def optional_lexicon(path, sha256=None):
    """Resolve a deployment option shared by synthesis, calibration and tuning."""
    if path is None:
        if sha256 is not None:
            raise ValueError("lexicon_sha256 requires a lexicon")
        return None
    return load_lexicon(path, sha256)
