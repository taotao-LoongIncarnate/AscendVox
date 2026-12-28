"""Scoped, deterministic Whisper beam search with fixed-address decoder storage.

One source per call. Parent choices are dynamic, cross-attention has one
immutable source and the device step has a fixed physical width. Only the
ranked candidates travel back to the host for the shared finish policy.
"""
from __future__ import annotations

import math

from .scored_decoder import Session, _scored_type, acceleration
from .search import Hypothesis, _select
from .shape import require


def _reorder(cache, parents):
    """Gather before overwriting. Different children can have the same parent."""
    for layer in cache.self_attention_cache.layers:
        for plane in (layer.keys, layer.values):
            plane.copy_(plane.index_select(0, parents))


def _beam_type():
    class Beam(_scored_type()):
        def __init__(self, engine, hs, prefix, session):
            super().__init__(engine, hs, prefix, session)
            self.vocab_size = self.proj.weight.shape[0]
            # Pack score and ID into one FP32 readback. Each integer through
            # 2**24 is exactly representable, including flattened beam IDs.
            require(self.vocab_size * self.b <= 2**24, "beam indices exceed FP32 integer range")
            self.k = min(2*self.b, self.vocab_size)
            self.ranked = hs.new_empty((2, self.k), dtype=self.t.float32)
            self.command = hs.new_empty((3, self.b), dtype=self.t.float32)
            self.ports = self.pointers()
            self.stats.update(candidate_reads=0, reordered_rows=0, padded_rows=0)

        def pointers(self):
            return self.command.data_ptr(), self.ranked.data_ptr()

        def prefill(self, hs, prompts):
            """Evaluate SOT and the entire prompt exactly once, as in dynamic search.

            Retaining the single-row projection matters for the silence filter.
            Expand the computed prefix and cross KV *after* the projection.
            """
            self.phase = "prefill"
            self.pos.fill_(self.p)
            ids = self.t.tensor(prompts[:1], device=self.device, dtype=self.t.long)
            initial = self.decoder(input_ids=ids, encoder_hidden_states=hs[:1],
                                   past_key_values=None, use_cache=True, return_dict=True)
            scores = self.project(initial.last_hidden_state)
            cache = initial.past_key_values
            for src, dst, span in (
                (cache.self_attention_cache, self.cache.self_attention_cache, self.p),
                (cache.cross_attention_cache, self.cache.cross_attention_cache, hs.shape[1]),
            ):
                for i, (origin, target) in enumerate(zip(src.layers, dst.layers, strict=True)):
                    key, value = origin.keys, origin.values
                    require(key.shape == value.shape and key.shape[0] == 1 and key.shape[2] == span,
                            "unexpected prefill KV shape")
                    if target.is_initialized and dst is self.cache.self_attention_cache:
                        # No stale NaNs in masked positions, even for short prompts.
                        target.keys.zero_()
                        target.values.zero_()
                    target.update(key.expand(self.b, -1, -1, -1), value.expand(self.b, -1, -1, -1))
                    if dst is self.cache.cross_attention_cache:
                        self.cache.is_updated[i] = True
            pointers = self.addresses()
            if self.kv_ptrs is None:
                self.kv_ptrs = pointers
            require(self.kv_ptrs == pointers, "beam KV storage moved")
            self.choose(scores, first=True)
            self.stats["prefill_calls"] += 1

        def choose(self, scores, first=False):
            scores.index_fill_(1, self.suppress, -math.inf)
            if first:
                scores.index_fill_(1, self.first, -math.inf)
                summed = scores.log_softmax(-1)
            else:
                summed = scores.log_softmax(-1) + self.command[2, :, None]
            values, indices = summed.reshape(1, -1).topk(self.k)
            self.ranked[0].copy_(values[0])
            self.ranked[1].copy_(indices[0].float())

        def step(self):
            parent = self.command[0].long()
            _reorder(self.cache, parent)
            self.input.copy_(self.command[1, :, None].long())
            mask = self.mask.index_select(0, self.pos).view(1, 1, 1, self.length)
            scores = self.forward(self.input, self.cross_marker, self.pos, mask)
            self.choose(scores)
            self.pos.add_(1)

        def advance(self, ongoing):
            # All rows refer to the same source. Rows with no remaining live
            # parent have a legal history but negative infinite total score.
            missing = self.b - len(ongoing)
            parents = [v[0] for v in ongoing]
            ids = [v[1] for v in ongoing]
            totals = [v[3] for v in ongoing]
            require(0 <= missing < self.b and self.pointers() == self.ports,
                    "invalid beam width or moved graph inputs")
            if self.a.decoder_mode == "graph" and self.graph is None:
                # This happens only on the first branch after prefill. Rehearse
                # with identity parents so repeated steps cannot permute a seed.
                self.command.copy_(self.t.tensor([list(range(self.b)), [ids[0]]*self.b, [0.]*self.b],
                                                 dtype=self.t.float32, device="cpu"))
                self.capture()
            command = [parents + [0]*missing, ids + [ids[0]]*missing, totals + [-math.inf]*missing]
            self.command.copy_(self.t.tensor(command, dtype=self.t.float32, device="cpu"))
            if self.a.decoder_mode == "graph":
                self.phase = "replay"
                self.graph.replay()
                self.stats["replays"] += 1
            else:
                self.phase = "fixed_step"
                self.step()
            self.stats["steps"] += 1
            self.stats["padded_rows"] += missing
            self.stats["reordered_rows"] += sum(i != p for i, p in enumerate(parents))

        def candidates(self, live):
            scores, flat = self.ranked.cpu().tolist()
            self.stats["candidate_reads"] += 1
            candidates = []
            for value, index in zip(scores, flat, strict=True):
                require((math.isfinite(value) or value == -math.inf) and index.is_integer()
                        and 0 <= index < self.vocab_size*self.b, "invalid or fully masked decoder scores")
                parent, token = divmod(int(index), self.vocab_size)
                require(parent < live or value == -math.inf, "inactive beam parent selected")
                candidates.append((value, parent, token))
            return candidates

    return Beam


class BeamSession(Session):
    kind = "beam"

    def _admit(self, b, options, temperature):
        width = options.beam_size
        if temperature or width == 1:
            return width, "sampling_or_greedy"
        return width, "multiple_sources" if b != 1 else None

    def _inputs(self, hs, prompts, options):
        width = options.beam_size
        return hs.expand(width, -1, -1), prompts * width

    def _create(self, hs):
        return _beam_type()(self.engine, hs, self.prefix, self)

    def _run(self, slot, hs, prompts, options):
        width, limit = slot.b, options.max_new_tokens
        needed = math.ceil(width * options.patience)
        finished, paths = [], [([], 0.)]
        require(slot.pointers() == slot.ports, "beam graph inputs moved")
        slot.prefill(hs, prompts)
        for step in range(limit+1):
            ranked = slot.candidates(len(paths))
            ongoing = _select(ranked, paths, finished, self.owner.eos, width, step, limit,
                              options.length_penalty)
            if not ongoing or len(finished) >= needed:
                break
            paths = [(seq, value) for _, _, seq, value in ongoing]
            slot.advance(ongoing)
        silence = slot.silence[0].item()
        require(math.isfinite(silence) and slot.pointers() == slot.ports,
                "invalid silence logits or moved beam graph inputs")
        if not finished:
            return [None]
        _, chosen, avg = max(finished, key=lambda row: row[0])
        return [Hypothesis(chosen, avg, silence, 0.)]


def beam_acceleration(model, mode, max_slots, strict):
    return acceleration(model, mode, max_slots, 1, strict, factory=BeamSession)
