"""Whisper control tokens, text boundaries and optional non-speech masks."""
from __future__ import annotations

from functools import cached_property
import re
import string

from .shape import require
from .timestamps import timestamp_labels


def unicode_pieces(tokens, decode, full, *, keep_empty=False):
    """Group incomplete UTF-8 byte tokens until the decoded prefix is stable."""
    left, prefix = 0, ""
    for right in range(1, len(tokens) + 1):
        candidate = decode(tokens[:right])
        if (candidate == prefix and not keep_empty) or not (
                candidate.startswith(prefix) and full.startswith(candidate)):
            continue
        yield left, right, candidate[len(prefix):]
        left, prefix = right, candidate


class Tokenizer:
    """Interpret a loaded tokenizers.Tokenizer using its own Whisper vocabulary."""
    def __init__(self, tokenizer, multilingual, task=None, language=None):
        require(type(multilingual) is bool, "multilingual must be boolean")
        self.tokenizer = tokenizer
        self.multilingual = multilingual
        role = tokenizer.token_to_id
        self.sot = role("<|startoftranscript|>")
        self.eot = role("<|endoftext|>")
        self.sot_prev = role("<|startofprev|>")
        self.sot_lm = role("<|startoflm|>")
        self.no_timestamps = role("<|notimestamps|>")
        self.no_speech = role("<|nospeech|>")
        if self.no_speech is None:
            self.no_speech = role("<|nocaptions|>")
        self.transcribe = role("<|transcribe|>")
        self.translate = role("<|translate|>")
        self.timestamp_begin = role("<|0.00|>")
        require(None not in (self.sot, self.eot, self.sot_prev, self.no_timestamps,
                             self.no_speech, self.timestamp_begin), "unsupported Whisper tokenizer")
        if multilingual:
            require(task in ("transcribe", "translate"), "choose transcribe or translate")
            require(isinstance(language, str) and re.fullmatch(r"[a-z]{2,3}", language),
                    "explicit Whisper language code required")
            self.task = self.transcribe if task == "transcribe" else self.translate
            self.language = role(f"<|{language}|>")
            require(self.language is not None and self.task is not None, "unknown task or language")
            self.language_code = language
        else:
            require(task in (None, "transcribe") and language in (None, "en"),
                    "English-only models require English transcription")
            self.task = self.language = None
            self.language_code = "en"

    @property
    def sot_sequence(self):
        return [i for i in (self.sot, self.language, self.task) if i is not None]

    @cached_property
    def _times(self):
        # Extensions can separate timestamp IDs from one another and from EOT.
        return {i: s for s in timestamp_labels() if (i := self.tokenizer.token_to_id(s)) is not None}

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, tokens):
        text = [i for i in tokens if i not in self._times]
        return self.tokenizer.decode(text, skip_special_tokens=True)

    def decode_with_timestamps(self, tokens):
        chunks, current = [], []
        for token in tokens:
            if token in self._times:
                if current:
                    chunks.append(self.decode(current))
                    current.clear()
                chunks.append(self._times[token])
            else:
                current.append(token)
        if current:
            chunks.append(self.decode(current))
        return "".join(chunks)

    @cached_property
    def non_speech_tokens(self):
        """Resolve punctuation from this vocabulary, independent of model masks."""
        # Speaker tags, delimiters and repeated brackets frequently occur as
        # dedicated pieces. Basic sentence punctuation remains available.
        common = set(string.punctuation) - set("!$%&',-.?")
        common.update("「」『』")
        common.update(c * 2 for c in "<>-()[]{}♪")
        common.update(c * 3 for c in "<>-()♪")
        common.update(("-[", "-(", "('", '("'))
        notation = set("♩♪♫♬♭♮♯")
        blocked = set()
        for pattern in (" -", " '"):
            ids = self.encode(pattern)
            if ids:
                blocked.add(ids[0])
        for pattern in common | notation:
            for value in (pattern, " " + pattern):
                ids = self.encode(value)
                if ids and (len(ids) == 1 or pattern in notation):
                    blocked.add(ids[0])
        return tuple(sorted(blocked))

    def split_tokens_on_unicode(self, tokens):
        tokens = list(tokens)
        full = self.decode_with_timestamps(tokens)
        words, groups = [], []
        for left, right, text in unicode_pieces(tokens, self.decode_with_timestamps, full, keep_empty=True):
            groups.append(tokens[left:right])
            words.append(text)
        return words, groups

    def split_tokens_on_spaces(self, tokens):
        words, groups = [], []
        for piece, ids in zip(*self.split_tokens_on_unicode(tokens), strict=True):
            if (not words or piece.startswith(" ") or piece.strip() in string.punctuation
                    or ids[0] in self._times):
                groups.append(ids)
                words.append(piece)
            else:
                groups[-1].extend(ids)
                words[-1] += piece
        return words, groups

    def split_to_word_tokens(self, tokens):
        if self.language_code in {"zh", "ja", "th", "lo", "my", "yue", "km"}:
            return self.split_tokens_on_unicode(tokens)
        return self.split_tokens_on_spaces(tokens)


def get_suppressed_tokens(tokenizer, suppress_tokens):
    """Return a new mask. Never append Whisper controls to the caller's list."""
    ids = set(suppress_tokens) if suppress_tokens is not None else set()
    require(all(type(i) is int and i >= -1 for i in ids), "invalid suppression token")
    if -1 in ids:
        ids.remove(-1)
        ids.update(tokenizer.non_speech_tokens)
    ids.update(i for i in (tokenizer.transcribe, tokenizer.translate, tokenizer.sot,
                           tokenizer.sot_prev, tokenizer.sot_lm, tokenizer.no_speech) if i is not None)
    return tuple(sorted(ids))
