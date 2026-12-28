"""Opt-in first visible prefix on the existing EOS check, with zero extra model calls.
Import with ready.py visible on sys.path. Public entry point: transcribe().
"""
from __future__ import annotations
import ready

_MISSING = object()


class Events(ready.Completed):
    def __init__(self, engine, order, callbacks):
        self.engine = engine
        self.first, self.final = callbacks
        self.seen = set()
        self.tick = 0
        super().__init__(len(order), engine.eos, order, self.end)

    def decode(self, tokens):
        return self.engine.tok.decode(list(tokens), skip_special_tokens=True).strip()

    def visible(self, index, tokens, *, terminal=False):
        if index in self.seen or not tokens:
            return
        # Whisper byte-level BPE can end mid-codepoint. Suppress ill-formed
        # suffixes and avoid emitting a replacement character as first text.
        text = self.decode(tokens)
        if terminal:
            if "\ufffd" in text:
                return
        else:
            text = text.partition("\ufffd")[0].rstrip()
        if text:
            self.seen.add(index)
            self.first(index, text, self.tick)

    def end(self, index, tokens):
        self.visible(index, tokens, terminal=True)
        self.final(index, self.decode(tokens), len(tokens))

    def append(self, owners, steps):
        self.tick += len(steps)
        flags = super().append(owners, steps)
        for key, done in zip(owners, flags, strict=True):
            if not done:
                self.visible(self.order[key], self.rows[key])
        return flags


def install(adaptive):
    """Install once at process startup, after ready.install if both are used."""
    cls = adaptive.AdaptiveStep
    if getattr(cls, "_visible_installed", False):
        return
    fallback = cls.run

    def run(self, hs, prompts):
        engine = self.engine
        callbacks = getattr(engine, "_visible_callbacks", None)
        if callbacks is None or getattr(engine, "original", False):
            return fallback(self, hs, prompts)
        if self.p != 4 or len(prompts) != self.b or any(len(p) != 4 for p in prompts):
            raise ValueError("expected one 4-token prompt per row")
        order = list(range(self.b))
        if self.a.placement == "duration" and self.b > min(self.a.buckets, default=self.b):
            if len(engine.lengths) != self.b:
                raise RuntimeError("placement/width mismatch")
            order.sort(key=lambda i: -engine.lengths[i])
        expected = callbacks[2]
        if [expected[i] for i in order] != [tuple(row) for row in prompts]:
            raise RuntimeError("language prompt or placement mismatch before prefill")
        if [len(item.pcm) for item in callbacks[3]] != engine.lengths:
            raise RuntimeError("audio placement mismatch before prefill")
        collector = Events(engine, order, callbacks[:2])
        self.prefill(hs, prompts)
        if self.targets:
            self.prepare_graphs(hs)
        now = self
        owners = list(range(self.b))
        n, last, used = 1, 0, self.b
        while True:
            if n % self.a.check_every == 0 or n >= self.a.max_tokens:
                self.phase = "visible_eos"
                self.stats["eos_checks"] += 1
                values = now.tokens[self.p - 1 + last:self.p - 1 + n].cpu().tolist()
                last = n
                flags = collector.append(owners, values)
                if all(flags) or n >= self.a.max_tokens:
                    break
                if self.targets and now.b > min(self.targets):
                    target, src, dst = adaptive.shrink(flags, self.targets)
                    if target < now.b:
                        new = self.child(hs, target)
                        take = self.transition(now, new, src, dst, len(flags) - sum(flags))
                        owners = [owners[k] for k in take]
                        now = new
            if self.a.decoder_mode == "graph":
                if now.graph is None:
                    if not (now is self and n == 1):
                        raise RuntimeError("unexpected late graph capture")
                    now.capture()
                self.phase = "visible_replay"
                now.graph.replay()
                now.stats["replays"] += 1
            else:
                now.step()
            now.stats["steps"] += 1
            n += 1
            used += now.b
        result = collector.result()
        if not all(done or len(row) == self.a.max_tokens for row, done in result):
            raise RuntimeError("incomplete row during compaction")
        self.stats["executed_positions"] += used
        self.stats["initial_positions"] += n * self.b
        self.stats["batches_completed"] += 1
        return result

    cls.run = run
    cls._visible_installed = True


def transcribe(adaptive, engine, batch, on_first, on_final, trace):
    """on_first(index,text,check_step), on_final(index,text,token_count).
    Single-threaded owner. Callbacks should enqueue events, never block the model.
    """
    if not getattr(adaptive.AdaptiveStep, "_visible_installed", False):
        raise RuntimeError("install first_visible after all other decoder patches")
    if not isinstance(engine, adaptive.AdaptiveBackend) or engine.original:
        raise ValueError("requires an optimized AdaptiveBackend")
    if engine.args.decoder_mode not in ("fixed", "graph"):
        raise ValueError("original/reference decoding does not emit step events")
    previous = getattr(engine, "_visible_callbacks", _MISSING)
    if previous is not _MISSING or getattr(engine, "early_ready", False) or getattr(engine, "on_final", None) is not None:
        raise RuntimeError("engine already in use")
    if not callable(on_first) or not callable(on_final):
        raise TypeError("both callbacks must be callable")
    prefixes, finals = {}, {}

    def first(i, text, tick):
        if not 0 <= i < len(batch) or i in prefixes or i in finals:
            raise RuntimeError("invalid or duplicate first event")
        prefixes[i] = text
        on_first(i, text, tick)

    def final(i, text, count):
        if not 0 <= i < len(batch) or i in finals:
            raise RuntimeError("invalid or duplicate final event")
        if i in prefixes and not text.startswith(prefixes[i]):
            raise RuntimeError("prefix and EOS text mismatch")
        finals[i] = (text, count)
        on_final(i, text, count)

    # Reject auto-detected rows before any early response can be sent.
    expected = []
    for item in batch:
        language = "<|" + item.lang + "|>"
        p = tuple(engine.vocab[s] for s in ("<|startoftranscript|>", language, "<|transcribe|>", "<|notimestamps|>"))
        if engine.tok.id_to_token(p[1]) != language:
            raise RuntimeError("vocabulary and tokenizer disagree")
        expected.append(p)
    engine._visible_callbacks = first, final, expected, tuple(batch)
    try:
        trace.enter = perf_counter()
        preds, timings = engine.infer(batch)
    finally:
        del engine._visible_callbacks
    if len(preds) != len(batch):
        raise RuntimeError("unexpected row count")
    for i, row in enumerate(preds):
        if row["auto_language"] or tuple(row["prompt"]) != expected[i] or row["language_token"] != "<|" + batch[i].lang + "|>":
            raise RuntimeError("final language or placement mismatch")
        if bool(row["eos"]) != (i in finals):
            raise RuntimeError("EOS/callback mismatch")
        if i in finals and finals[i] != (row["text"], len(row["tokens"])):
            raise RuntimeError("final text mismatch")
        if i in prefixes and not row["text"].startswith(prefixes[i]):
            raise RuntimeError("first prefix diverged from final text")
    return preds, timings

"""Per-batch markers for a single-owner, known-language, greedy Whisper service.
Included in first_visible.py by build.py. No audio, transcript or user identifiers
are stored in timing fields. First is the host prefix, never a client timestamp.
"""
from time import perf_counter


class BatchTrace:
    def __init__(self, adaptive, dispatch, real):
        self.adaptive = adaptive
        self.dispatch = dispatch
        self.real = real
        self.enter = None
        self.marks = [{} for _ in range(real)]

    def stages(self, i):
        if not 0 <= i < self.real or self.enter is None:
            raise RuntimeError("no visible timing for this row")
        return dict(first=None, first_step=None, final=None,
                    engine_offset=round((self.enter-self.dispatch)*1000, 3)) | self.marks[i]

    def infer(self, engine, items, send):
        if self.enter is not None or not 1 <= self.real <= len(items):
            raise RuntimeError("invalid visible batch lifecycle")
        if len({id(x) for x in items[:self.real]}) != self.real:
            raise RuntimeError("duplicate request object")
        if len({x.id for x in items[:self.real]}) != self.real:
            raise RuntimeError("duplicate request ID")
        def first(i, text, tick):
            stamp = perf_counter()
            if i < self.real:
                self.marks[i].update(first=round((stamp-self.enter)*1000,3),
                                     first_step=tick, first_chars=len(text))
        def final(i, text, count):
            stamp = perf_counter()
            if i < self.real:
                self.marks[i].update(final=round((stamp-self.enter)*1000,3))
                if send is not None:
                    send(i,text,count)
        return transcribe(self.adaptive,engine,items,first,final,self)
