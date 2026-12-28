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
        self.flow790 = getattr(getattr(engine, 'pipe18', None), 'arm783', '') in ('flow','pulse','post','plus','stage','lane','mix','rush')
        self.emit790 = [] if self.flow790 else None
        self.next790 = None
        # Completed dispatches to end(). Keeping our own bound method as an
        # attribute creates a cycle retaining the batch PCM until cyclic GC.
        super().__init__(len(order), engine.eos, order, None)

    def decode(self, tokens):
        return self.engine.tok.decode(list(tokens), skip_special_tokens=True).strip()

    def visible(self, index, tokens, *, terminal=False, text=None):
        if index in self.seen or not tokens:
            return
        # Whisper byte-level BPE can end mid-codepoint. Suppress ill-formed
        # suffixes and avoid emitting a replacement character as first text.
        if text is None:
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
        if self.flow790:
            # Completed.append supplies an immutable, logical token tuple.
            self.emit790.append((index, tokens))
            return
        self.complete790(index, tokens)

    def complete790(self, index, tokens):
        text = self.decode(tokens)
        self.visible(index, tokens, terminal=True, text=text)
        self.engine._visible_callbacks[3][index].tokens9=tuple(tokens)
        self.final(index, text, len(tokens))

    def append(self, owners, steps):
        self.tick += len(steps)
        flags = super().append(owners, steps)
        if self.flow790:
            assert self.next790 is None
            # Transition replaces owners; the CPU rows won't change before flush.
            self.next790 = (owners, flags)
            return flags
        for key, done in zip(owners, flags, strict=True):
            if not done:
                self.visible(self.order[key], self.rows[key])
        return flags

    def flush790(self):
        for index, tokens in self.emit790:
            self.complete790(index, tokens)
        self.emit790.clear()
        owners, flags = self.next790
        self.next790 = None
        for key, done in zip(owners, flags, strict=True):
            if not done:
                self.visible(self.order[key], self.rows[key])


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
        self._accepted_span9=0
        drafts=[callbacks[3][i].draft9 for i in order]
        spec=hasattr(self,'spec9_floor') and sum(map(len,drafts))>=self.spec9_floor
        w10=callbacks[3][0].w10
        cube19=callbacks[3][0].cube19
        wide22=callbacks[3][0].wide22
        assert all(job.wide22==wide22 for job in callbacks[3])
        assert not wide22 or cube19
        counts22=engine.host['cube19']['wide22']
        assert all(job.cube19==cube19 for job in callbacks[3])
        assert not cube19 or (w10 and engine.pipe18.mode=='fast')
        assert all(j.w10==w10 for j in callbacks[3])
        wide13=callbacks[3][0].fast9
        self.fast9_active=True
        self.pre16_active=True
        self.g17_active=wide13
        for job in callbacks[3]:
            assert job.fast9==wide13
            job.chosen9='pre16' if self.pre16_active and spec in getattr(self,'extra16',{}) else getattr(self,'fast9_choice',{}).get(spec,'base')
        ahead=engine.pipe18.front.lead801.claim(self,callbacks[3],order,prompts,drafts,hs,spec)
        if ahead is not None:
            if self.targets:self.prepare_graphs(hs)
            accepted=ahead
        elif spec:
            # Only fully warmed roots may borrow the existing self/cross caches.
            if self.targets:self.prepare_graphs(hs)
            accepted=self.prefill9(hs,prompts,drafts)
        else:
            self.prefill(hs,prompts)
            if self.targets:self.prepare_graphs(hs)
        collector.limit9=self.a.max_tokens
        now = self
        owners = list(range(self.b))
        n, last, used = 1, 0, self.b
        state19=callbacks[3][0].state19
        assert all(j.state19==state19 for j in callbacks[3])
        self.compact19=bool(state19&1)
        poll19=bool(state19&2)
        signals=engine.pipe18.meta
        pipe783=engine.pipe18
        try18=(self.b>1 or pipe783.allow_one) and pipe783.mode=="fast"
        tested783=17
        flow790=collector.flow790
        # State19's existing pinned CPU buffer is owned by the current cohort.
        # Pre-fill still uses the original blocking read of both offsets & IDs.
        post803=pipe783.arm783 in ('post','mix','rush')
        if post803:
            if not (flow790 and poll19 and w10 and cube19 and wide22 and
                    self.a.decoder_mode=='graph' and self.compact19):
                raise RuntimeError('X803 requires the W_flow/EOS1 graph stack')
            stream803=engine.acc.current_stream()
            reads803=0
        pulse790=pipe783.arm783=='pulse' 
        while True:
            if n >= 1:  # EOS1
                self.phase = "visible_eos"
                self.stats["eos_checks"] += 1
                block=now.tokens[self.p - 1 + last:self.p - 1 + n]
                if spec and last==0:
                    # Piggyback accepted counts on the normal EOS copy.
                    if poll19:
                        now.host2.copy_(now.id2)
                        both19=now.host2.tolist()
                        hits=both19[:now.b]
                        values=[both19[16:]]
                        signals['poll19']+=1
                    else:hits,*values=self.t.cat((accepted[None],block),0).cpu().tolist()
                    self._accepted_span9=max(hits)
                    for key,hit in enumerate(hits):
                        if not 0<=hit<=len(drafts[key]):raise RuntimeError("bad accepted count")
                        item=callbacks[3][order[key]]
                        item.accepted9=hit
                        item.spec9=True
                        collector.rows[key].extend(drafts[key][:hit])
                else:
                    if poll19:
                        if post803 and last:
                            # Owner stream only; no wait on the successor stream.
                            # From post until this point no graph can modify id1.
                            stream803.synchronize()
                            reads803+=1
                        else:
                            now.host1.copy_(now.id1)
                        values=[now.host1.tolist()]
                        signals['poll19']+=1
                    else:values=block.cpu().tolist()
                last = n
                flags = collector.append(owners, values)
                if all(flags) or n >= self.a.max_tokens:
                    if flow790:collector.flush790()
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
                if w10 and now.b in engine._wide22:
                    counts22['eligible'][now.b]+=1
                    if wide22:
                        now.graph19.replay()
                        if post803:now.host1.copy_(now.id1,non_blocking=True)
                        if flow790:collector.flush790()
                        counts22['replays'][now.b]+=1
                        for idx22 in owners:callbacks[3][order[idx22]].steps22+=1
                    else:
                        now.graph.replay()
                        if post803:now.host1.copy_(now.id1,non_blocking=True)
                        if flow790:collector.flush790()
                elif w10 and now.b<=8:
                    if cube19:
                        now.graph19.replay()
                        if post803:now.host1.copy_(now.id1,non_blocking=True)
                        if flow790:collector.flush790()
                        engine.host['cube19']['candidate']+=len(owners)
                        engine.host['cube19']['q21']['replays'][now.b]+=1
                    else:
                        now.graph10.replay()
                        if post803:now.host1.copy_(now.id1,non_blocking=True)
                        if flow790:collector.flush790()
                        engine.host['cube19']['baseline']+=len(owners)
                    engine.host['w8gemv10']['runtime_replays']+=1
                    for owner12 in owners:callbacks[3][order[owner12]].steps10+=1
                else:
                    now.graph.replay()
                    if post803:now.host1.copy_(now.id1,non_blocking=True)
                    if flow790:collector.flush790()
                now.stats["replays"] += 1
                if try18 and now.b<=pipe783.max_live and now.b<tested783:
                    tested783=now.b
                    pipe783.offer(n,self.b,now.b)
                    try18=(now.b>1 or pulse790) and pipe783.pending is None
                elif pulse790 and try18 and now.b<=pipe783.max_live and len(pipe783.c.queue)>=16:
                    pipe783.offer(n,self.b,now.b)
                    try18=pipe783.pending is None
            else:
                now.step()
                if flow790:collector.flush790()
            now.stats["steps"] += 1
            n += 1
            used += now.b
        assert collector.next790 is None and not collector.emit790
        if post803:
            assert reads803==n-1
            signals['post803']+=reads803
            signals['post803_batches']+=1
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
