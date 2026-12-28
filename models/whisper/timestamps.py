"""Opt-in, monotonic 20 ms timestamp pairs for Whisper eager search."""
from __future__ import annotations

import math

from .shape import require


def timestamp_labels():
    for i in range(1501):
        yield f"<|{i//50}.{2*(i%50):02}|>"


class TimestampGrid:
    """Map explicit tokenizer entries, including non-contiguous or shifted IDs."""
    hop = 320

    def __init__(self, owner):
        try:
            self.ids = [owner.vocab[label] for label in timestamp_labels()]
        except KeyError as e:
            raise ValueError("model has an incomplete timestamp alphabet") from e
        self.index = {token: i for i, token in enumerate(self.ids)}
        require(len(self.index) == 1501 and owner.eos not in self.index, "ambiguous timestamp IDs")

    def text(self, tokens):
        return [k for k in tokens if k not in self.index]

    def split(self, tokens, samples):
        """Return half-open sample times with lexical and raw generated IDs."""
        start, previous = None, 0
        for i, token in enumerate(tokens):
            if token not in self.index:
                require(start is not None, "text before timestamp start")
                continue
            at = min(samples, self.index[token] * self.hop)
            if start is None:
                require(previous <= at < samples, "invalid timestamp start")
                start, first = at, i
            else:
                require(start < at and first + 1 < i, "empty or reversed timestamp interval")
                yield start, at, tokens[first + 1:i], tokens[first:i+1]
                start, previous = None, at
        require(start is None, "incomplete timestamp pair")


class TimestampRules:
    """Constrain each path using its own complete history and real audio extent."""
    def __init__(self, owner, grid, samples, initial_seconds, prefixed=None):
        self.grid = grid
        self.initial = round(initial_seconds * 50)
        self.prefixed = prefixed if prefixed is not None else [False] * len(samples)
        self.last = [math.ceil(n / grid.hop) for n in samples]
        self.ids = owner.torch.tensor(grid.ids, device=owner.device, dtype=owner.torch.long)
        self.eos = owner.eos

    def mask(self, logits, paths, sources):
        for row, ((tokens, _), source) in enumerate(zip(paths, sources, strict=True)):
            marks = [self.grid.index[k] for k in tokens if k in self.grid.index]
            if self.prefixed[source]:
                marks.insert(0, 0)  # The forced prefix already opens time zero.
            last = self.last[source]
            values = logits[row]
            if not marks or len(marks) % 2 == 0:
                # Start the next segment or finish after a complete pair.
                lo = marks[-1] if marks else 0
                hi = last if marks else min(last, self.initial + 1)
                allowed = self.ids[lo:hi]
                start_scores = values.index_select(0, allowed)
                eos_score = values[self.eos].clone() if marks else None
                values.fill_(-math.inf)
                values.index_copy_(0, allowed, start_scores)
                if eos_score is not None:
                    values[self.eos] = eos_score
            else:
                # Opening time must be followed by text. Once there is text,
                # compare the mass of all legal closing times to the best word.
                values[self.eos] = -math.inf
                valid = self.ids[marks[-1] + 1:last + 1]
                end_scores = values.index_select(0, valid)
                values.index_fill_(0, self.ids, -math.inf)
                if tokens and tokens[-1] not in self.grid.index:
                    values.masked_fill_(end_scores.logsumexp(0) > values.max(), -math.inf)
                    values.index_copy_(0, valid, end_scores)
