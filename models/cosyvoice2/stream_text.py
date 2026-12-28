"""Incremental, explicit English and Mandarin reading conventions."""
import re

from .reading import _LOCAL_PREFIX, _MOBILE, _MONEY, normalize


def _cuts(text, start, language):
    """A decimal point alone cannot finish a number, nor a space a dial string."""
    for i in range(start, len(text)):
        value = text[i]
        if value in "。！？；":
            yield i + 1
        elif language == "zh":
            # A final comma becomes a stop in the full frontend. Wait for a
            # following non-space character before treating it as a pause.
            if not value.isspace() and value not in "，、,":
                end = i
                while end and text[end - 1].isspace():
                    end -= 1
                if end and text[end - 1] in "，、":
                    yield end
        elif i and value.isspace() and not text[i - 1].isspace():
            # Keep the space with the next English word, as in Qwen BPE.
            # Numeric groups, currency prefixes, signs and units must stay
            # together until both the value and its context are known.
            end = i
            while end and not text[end - 1].isspace():
                end -= 1
            word = text[end:i]
            if language in _MOBILE and re.fullmatch(_LOCAL_PREFIX, word):
                continue
            if word[-1] in ".!?,;" or (word.isascii() and word.isalpha() and word not in _MONEY):
                yield i


def fragments(chunks, language):
    """Yield only committed text, preserving label context for OTPs and phone numbers.

    Keep up to one utterance of original text so that the ordinary frontend
    still sees labels even after their acoustic prefixes have been emitted.
    The caller continues to enforce the token budget when consuming results.
    """
    if language not in ("en", "zh") and language not in _MOBILE:
        raise ValueError("expected explicit reading language")
    raw = sent = ""
    committed = 0
    for index, piece in enumerate(chunks):
        if index >= 4096 or not isinstance(piece, str) or len(piece) + len(raw) > 4096:
            raise ValueError("expected one bounded text stream")
        start = len(raw)
        raw += piece
        if "<|" in raw:
            raise ValueError("use auto for a stream with control tokens")
        for end in _cuts(raw, start, language):
            fresh = raw[committed:end]
            if language != "zh" and not any("0" <= c <= "9" for c in fresh):
                # English substitutions only affect tokens containing a digit.
                # Ordinary words need no repeated scan of the utterance so far.
                spoken = sent + (fresh if sent else fresh.lstrip())
            elif language == "zh" and raw[end - 1] in "，、":
                prefix = raw[:end]
                body = prefix.rstrip("，、,")
                spoken = normalize(body, language=language) + prefix[len(body):]
            else:
                spoken = normalize(raw[:end], language=language)
            committed = end
            if not spoken.startswith(sent):
                raise ValueError("ambiguous speech boundary")
            if len(spoken) > len(sent):
                yield spoken[len(sent):]
                sent = spoken
    final = normalize(raw, language=language)
    if not final.startswith(sent):
        raise ValueError("ambiguous speech boundary")
    if len(final) > len(sent):
        yield final[len(sent):]
