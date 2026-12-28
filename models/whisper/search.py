"""Eager Whisper search. Every path belongs to exactly one input row."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
import math

from .shape import require


class TokenLimitError(RuntimeError):
    """A decoder row reached its output budget without completing EOS."""


@dataclass(frozen=True)
class Hypothesis:
    tokens: list[int]
    avg_logprob: float
    no_speech_prob: float
    temperature: float
    retry_no_repeat_ngram_size: int = 0


def _banned(tokens, n):
    """Which next tokens would repeat an n-gram in this hypothesis?"""
    if n == 1:
        return set(tokens)
    if n < 1 or len(tokens) < n:
        return set()
    prefix = tokens[-(n - 1):]
    return {tokens[j + n - 1] for j in range(len(tokens) - n + 1)
            if tokens[j:j + n - 1] == prefix}


def _penalize(logits, paths, penalty, ngram):
    if penalty == 1 and ngram == 0:
        return
    for row, (tokens, _) in enumerate(paths):
        if penalty != 1 and tokens:
            repeated = list(set(tokens))
            values = logits[row, repeated]
            logits[row, repeated] = (values.clamp(max=0) * penalty
                                     + values.clamp(min=0) / penalty)
        banned = _banned(tokens, ngram)
        if banned:
            logits[row, list(banned)] = -math.inf


def _advance(owner, cache, hidden, sources, parents):
    """Keep self KV in beam order. Cross KV is immutable within an input.

    A row expansion, completion or compaction can change input ownership. In
    those cases both caches and encoder states must follow the parent indices.
    """
    if cache is None:
        raise RuntimeError("Whisper decoder did not return incremental caches")
    if parents == list(range(len(sources))):
        return hidden, sources
    target = [sources[p] for p in parents]
    indices = owner.torch.tensor(parents, device=owner.device, dtype=owner.torch.long)
    if sources == target and hasattr(cache, "self_attention_cache"):
        cache.self_attention_cache.reorder_cache(indices)
        return hidden, target
    cache.reorder_cache(indices)
    return hidden.index_select(0, indices), target


def _groups(sources):
    start = 0
    for source, rows in groupby(sources):
        count = sum(1 for _ in rows)
        yield source, start, count
        start += count


def _candidates(t, logits, paths, groups, width, temperature, step):
    """Rank per input, never across the combined batch."""
    logp = logits.log_softmax(-1)
    scores = logp + logp.new_tensor([p[1] for p in paths])[:, None]
    vocab = logits.shape[1]
    if temperature:
        # One prefill per recording, then independent continuing samples.
        drawn = t.multinomial((logits / temperature).softmax(-1), width if not step else 1,
                              replacement=True)
        values = scores.gather(1, drawn).cpu().tolist()
        tokens = drawn.cpu().tolist()
        for _, start, count in groups:
            yield [(value, j, token) for j in range(start, start + count)
                   for value, token in zip(values[j], tokens[j], strict=True)]
        return
    if width == 1:
        values, tokens = scores.max(dim=-1)
        for j, (value, token) in enumerate(zip(values.cpu().tolist(), tokens.cpu().tolist(), strict=True)):
            yield [(value, j, token)]
        return
    k = min(2 * width, vocab)
    if all(count == groups[0][2] for _, _, count in groups):
        values, indices = scores.reshape(len(groups), -1).topk(k)
    else:
        chunks = [scores[start:start + count].flatten().topk(k) for _, start, count in groups]
        values, indices = (t.stack(items) for items in zip(*chunks))
    for (_, start, _), group_scores, ids in zip(groups, values.cpu().tolist(),
                                              indices.cpu().tolist(), strict=True):
        yield [(v, start + idx // vocab, idx % vocab) for v, idx in zip(group_scores, ids, strict=True)]


def _select(ranked, paths, finished, eos, width, step, limit, penalty):
    """Resolve one source. Both cache implementations use this EOS and tie policy."""
    require(math.isfinite(ranked[0][0]), "invalid or fully masked decoder scores")
    ongoing = []
    for rank, (value, parent, token) in enumerate(ranked):
        if not math.isfinite(value):
            break
        previous = paths[parent][0]
        if token == eos:
            if rank < width:
                length = len(previous) + 1
                finished.append((value / length**penalty,
                                 previous, value / length))
        elif step < limit:
            ongoing.append((parent, token, previous + [token], value))
            if len(ongoing) == width:
                break
    return ongoing


def search(owner, hs, prompts, options, suppress, first, temperature, time_rules=None,
           defer_incomplete=False):
    """Return one complete hypothesis per row or fail if that row lacks EOS.

    The caller has checked device, model and budgets. Prompts of unequal
    lengths are split before entry, so no padding can shift SOT or positions.
    During multi-temperature search only, a missing EOS is reported as
    None so the caller can retry that row without losing completed peers.
    """
    # Scope selection is local to this execution context and this verified owner.
    from .scored_decoder import current
    accelerated = current(owner)
    if accelerated is not None and accelerated.accept(hs, prompts, options, suppress, first, temperature, time_rules):
        return accelerated.decode(hs, prompts, options, defer_incomplete)
    t = owner.torch
    rows = len(prompts)
    width = options.best_of if temperature else options.beam_size
    limit = options.max_new_tokens
    require(rows == hs.shape[0] and 1 <= rows * width <= 16, "invalid decoder batch")
    require(len({len(p) for p in prompts}) == 1, "unequal prompt lengths")
    sos = owner.vocab["<|startoftranscript|>"]
    require(all(p.count(sos) == 1 for p in prompts), "invalid decoder prompt")
    silence_id = owner.vocab.get("<|nospeech|>", owner.vocab.get("<|nocaptions|>"))
    require(silence_id is not None, "no supported silence token")
    inputs = t.tensor(prompts, device=owner.device, dtype=t.long)
    permanent = t.tensor(suppress, device=owner.device, dtype=t.long)
    initial = t.tensor(first, device=owner.device, dtype=t.long)
    sources = list(range(rows))
    paths = [([], 0.) for _ in sources]
    finished = [[] for _ in sources]
    enough = width if temperature else math.ceil(width * options.patience)
    cache = None
    for step in range(limit + 1):
        result = owner.model.model.decoder(input_ids=inputs, encoder_hidden_states=hs,
                                            past_key_values=cache, use_cache=True, return_dict=True)
        layer = result.last_hidden_state
        if not step:
            positions = [p.index(sos) for p in prompts]
            at_sot = layer[list(range(rows)), positions]
            silence = owner.model.proj_out(at_sot).float().softmax(-1)[:, silence_id].cpu().tolist()
            require(all(map(math.isfinite, silence)), "nonfinite silence logits")
        logits = owner.model.proj_out(layer[:, -1]).float()
        logits.index_fill_(1, permanent, -math.inf)
        if not step:
            logits.index_fill_(1, initial, -math.inf)
        _penalize(logits, paths, options.repetition_penalty, options.no_repeat_ngram_size)
        if time_rules is not None:
            time_rules.mask(logits, paths, sources)

        groups = list(_groups(sources))
        candidates = _candidates(t, logits, paths, groups, width, temperature, step)
        keep, parents, next_ids = [], [], []
        for (source, _, _), ranked in zip(groups, candidates, strict=True):
            ongoing = _select(ranked, paths, finished[source], owner.eos, width, step, limit,
                              options.length_penalty)
            if len(finished[source]) < enough:
                for parent, token, seq, score in ongoing:
                    parents.append(parent)
                    next_ids.append(token)
                    keep.append((seq, score))
            if not defer_incomplete and not ongoing and not finished[source]:
                raise TokenLimitError(f"decoder row {source} reached the token limit before EOS")
        if not keep:
            break
        cache = result.past_key_values
        hs, sources = _advance(owner, cache, hs, sources, parents)
        inputs = t.tensor(next_ids, device=owner.device, dtype=t.long).reshape(-1, 1)
        paths = keep
    answers = []
    for i, complete in enumerate(finished):
        if not complete:
            if not defer_incomplete:
                raise TokenLimitError(f"decoder row {i} reached the token limit before EOS")
            answers.append(None)
            continue
        _, chosen, avg = max(complete, key=lambda row: row[0])
        answers.append(Hypothesis(chosen, avg, silence[i], temperature))
    return answers
