"""Cache-aware chunked Nemotron inference. No overlap transcription or prefix re-encoding."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import sys

import torch
from torch.nn import functional as F

from models.fastconformer.frontend import FeatureStream, waveform


class SubsampleStream:
    """Carry the exact stride phase at every causal convolution.

    A stage consumes two new input frames per output. Its initial two zeros
    and terminal one zero are inserted once over the lifetime of the stream.
    """
    def __init__(self, module):
        if not module.spec.causal:
            raise ValueError("a noncausal subsampler cannot use stream caches")
        self.module = module
        self.tail = [None] * (module.spec.factor.bit_length() - 1)

    def push(self, features, *, final):
        module = self.module
        x = features[:, None]
        for i, history in enumerate(self.tail):
            k = 0 if i == 0 else 3*i - 1
            if history is not None:
                z = torch.cat((history, x), dim=2)
            else:
                z = F.pad(x, (0, 0, 2, 0))
            n = (z.shape[2] - 1 + int(final)) // 2
            if not final:
                self.tail[i] = z[:, :, n * 2:].clone()
            if n:
                z = F.pad(z, (2, 1, 0, int(final)))
                x = module.conv[k](z)
                if i:
                    x = module.conv[k+1](x)
                x = x.relu()
            else:
                x = x.new_empty(x.shape[0], module.spec.channels, 0, x.shape[3] // 2 + 1)
        return module.out(x.transpose(1, 2).flatten(2))


def _history_shape(encoder):
    spec = encoder.spec
    if encoder.layers[0].conv.temporal is not None:
        return spec.kernel - 1, spec.width
    return spec.width, spec.kernel - 1


def initial_cache(encoder, rows):
    spec = encoder.spec
    left = encoder.context[0]
    base = encoder.pre_encode.out.weight
    valid = torch.zeros((rows, left), device=base.device, dtype=torch.bool)
    shape = (rows, spec.heads, left, spec.width // spec.heads)
    return (valid, *((base.new_zeros(shape), base.new_zeros(shape),
                      base.new_zeros(rows, *_history_shape(encoder))) for _ in range(spec.layers)))


def combine(caches):
    if len(caches) == 1:
        return caches[0]
    return (torch.cat([c[0] for c in caches]),
            *(tuple(torch.cat(x) for x in zip(*layer, strict=True))
              for layer in zip(*(c[1:] for c in caches), strict=True)))


def split(cache):
    if len(cache[0]) == 1:
        return [cache]
    return [(cache[0][i:i+1].clone(), *(tuple(x[i:i+1].clone() for x in layer) for layer in cache[1:]))
            for i in range(len(cache[0]))]


def _cache_shape(encoder):
    spec, left = encoder.spec, encoder.context[0]
    per_layer = spec.width * (2*left + spec.kernel - 1)
    return left, spec.layers * per_layer


def pack_cache(cache):
    """Coalesce the many per-layer cache tensors before crossing a graph boundary."""
    return cache[0], torch.cat([x.flatten(1) for layer in cache[1:] for x in layer], dim=1)


def unpack_cache(encoder, visible, data):
    """Views of the static graph inputs. A session must never retain these."""
    batch = data.size(0)
    spec, left = encoder.spec, encoder.context[0]
    kv = left * spec.width
    span = 2*kv + spec.width * (spec.kernel - 1)
    shape = (batch, spec.heads, left, spec.width // spec.heads)
    layers = data.view(batch, spec.layers, span)
    result = [visible]
    for i in range(spec.layers):
        x = layers[:, i, :]
        result.append((x[:, :kv].view(shape), x[:, kv:2*kv].view(shape),
                       x[:, 2*kv:].view(batch, *_history_shape(encoder))))
    return tuple(result)


def _cached_graph(engine, group, inputs, lengths, positions, counts):
    """Graph only new chunks. Preserve individual ownership after every replay."""
    encoder = engine.network.encoder
    left, size = _cache_shape(encoder)
    rows = []
    for s in group:
        if s.cache is None:
            rows.append((lengths.new_zeros((1, left), dtype=torch.bool), inputs.new_zeros((1, size))))
        else:
            rows.append(s.cache)
    visible, data = rows[0] if len(rows) == 1 else (torch.cat(v) for v in zip(*rows, strict=True))

    def step(x, n, mask, state):
        cache = unpack_cache(encoder, mask, state)
        y, updated = encoder.blocks(x, n, positions, cache=cache)
        return y, *pack_cache(updated)

    key = (group[0].plan.graph_key, encoder.context)
    y, mask, state = engine.graphs.run(engine.ref, "stream_encoder", key, step,
                                       (inputs, lengths, visible, data), counts)
    # A single clone of the batch would keep the other rows alive when a
    # slow client stalls. Split before cloning so ownership and TTL coincide.
    snapshots = [(mask[i:i+1].clone(), state[i:i+1].clone()) for i in range(len(rows))]
    counts["stream_cache_rows"] += len(rows)
    counts["stream_cache_bytes"] += mask.numel() + state.numel() * state.element_size()
    return y, snapshots


@dataclass(frozen=True)
class Update:
    text: str
    final: bool
    new_ids: tuple[int, ...]
    new_frames: tuple[int, ...]
    samples: int
    encoded_frames: int
    execution: object


class Session:
    """One owner-bound stream. Partial text is the complete decoded prefix."""
    def __init__(self, owner, plan):
        self.owner = owner
        self.plan = plan
        self.closed = False
        net = owner.network
        self.features = FeatureStream(net.frontend)
        self.packet_sizes = owner.stream_packet_sizes()
        self.subsample = SubsampleStream(net.encoder.pre_encode)
        self.pending = None
        self.cache = None
        self.predictor = None
        self.language = net.language(None)
        self.ids = []
        self.samples = self.frames = 0
        self._byte = b""
        self._text = None
        self._buffer = None
        self._used = 0

    def set_language(self, name):
        with self.owner.lock:
            if self.closed or self.samples or self._byte:
                raise RuntimeError("a language prompt must be fixed before the first audio")
            self.language = self.owner.network.language(name)

    def push(self, audio, *, final=False):
        return process(self.owner, [(self, audio, final)])[0]

    def finish(self):
        return self.push(b"", final=True)

    def cancel(self):
        with self.owner.lock:
            self.closed = True
            self.features = self.subsample = self.pending = self.cache = self.predictor = None
            self._byte = b""
            self._buffer = self._text = None
            self._used = 0
            self.ids.clear()

    close = cancel

    def __enter__(self):
        if self.closed:
            raise RuntimeError("stream ended")
        return self

    def __exit__(self, *exc):
        self.cancel()

    def _input(self, audio, final):
        if isinstance(audio, (bytes, bytearray, memoryview)):
            raw = self._byte + bytes(audio)
            tail = raw[len(raw) & ~1:]
            if tail and final:
                raise ValueError("incomplete last PCM16 sample")
            raw = raw[:len(raw) & ~1]
            if sys.byteorder != "little":
                raise ValueError("PCM16LE streaming requires a little-endian host")
            values = (torch.frombuffer(bytearray(raw), dtype=torch.int16).float() / 32768
                      if raw else torch.empty(0))
        else:
            if self._byte:
                raise ValueError("finish the split PCM16 sample before changing format")
            values = waveform(audio, self.owner.sample_rate)
            tail = b""
        if final and self.samples + values.numel() < self.features.frontend.spec.hop:
            raise ValueError("audio shorter than one Mel frame")
        return values, tail

    def _accept(self, values, tail, final, chunk, counts):
        self.samples += values.numel()
        self._byte = tail
        if not self.owner.coalesce_stream:
            return values
        # A centered Mel frame m needs m * hop + fft/2 samples. The
        # cascade of left-padded stride-two layers produces ceil(M/factor)
        # nonterminal frames. Defer work only until the very packet that
        # can release a complete new chunk. Always drain on the final call.
        spec = self.features.frontend.spec
        factor = self.subsample.module.spec.factor
        next_ready = (self.frames + chunk - 1) * factor * spec.hop + spec.fft // 2
        capacity = min(65536, chunk * factor * spec.hop + spec.fft // 2)
        end = self._used + values.numel()
        if not final and self.samples < next_ready and end <= capacity:
            if values.numel():
                if self._buffer is None:
                    self._buffer = torch.empty(capacity, dtype=torch.float32, device="cpu")
                # A caller may reuse or mutate their packet immediately.
                self._buffer[self._used:end].copy_(values)
                self._used = end
            counts["deferred_packets"] += 1
            return None
        if self._used:
            values = torch.cat((self._buffer[:self._used], values))
            self._used = 0
        return values


def _ingest_ready(engine, ready, counts):
    """Share one transfer and causal convolution stack across compatible streams.

    Equal packet lengths alone do not imply the same downsampling phase. Only
    batch rows with the same number of new Mel frames, retained samples at
    every stride and terminal padding. Never add a fake frame to form a batch.
    """
    groups = {}
    for s, (values, final) in ready.items():
        counts["frontend_calls"] += 1
        x = s.features.push(values, final=final)
        if not (x.shape[1] or final):
            continue
        counts["new_mel_frames"] += x.shape[1]
        if engine.batch_subsample:
            phase = tuple(-1 if h is None else h.size(2) for h in s.subsample.tail)
            key = (x.size(1), phase, final)
        else:
            key = s
        groups.setdefault(key, []).append((s, x, final))

    for rows in groups.values():
        count = len(rows)
        s, features, final = rows[0]
        sub = s.subsample
        if count > 1:
            features = torch.cat([x for _, x, _ in rows])
            sub = SubsampleStream(sub.module)
            for i, h in enumerate(s.subsample.tail):
                if h is not None:
                    sub.tail[i] = torch.cat([r.subsample.tail[i] for r, _, _ in rows])
        part = sub.push(features.to(engine.device, dtype=engine.dtype), final=final)
        counts["subsample_batches"] += 1
        counts["subsample_rows"] += count
        for i, (r, _, _) in enumerate(rows):
            if count > 1 and not final:
                # Retain only this stream's stride history, even if its peers stall.
                r.subsample.tail = [t[i:i+1].clone() for t in sub.tail]
            value = part if count == 1 else part[i:i+1]
            r.pending = value if r.pending is None else torch.cat((r.pending, value), dim=1)


def _advance(engine, group, chunk, counts):
    net = engine.network
    enc = net.encoder
    batch = len(group)
    sizes = [min(chunk, s.pending.size(1)) for s in group]
    lengths = torch.tensor(sizes, device=engine.device)
    inputs = torch.cat([F.pad(s.pending[:, :n], (0, 0, 0, chunk-n)) for s, n in zip(group, sizes)])
    left = enc.context[0]
    positions = engine.positions(left + chunk, counts)
    plan = group[0].plan
    if plan.profile == "graph":
        encoded, snapshots = _cached_graph(engine, group, inputs, lengths, positions, counts)
    else:
        caches = [s.cache if s.cache is not None else initial_cache(enc, 1) for s in group]
        encoded, updated = enc.blocks(inputs, lengths, positions, cache=combine(caches))
        snapshots = split(updated)
    states = [s.predictor for s in group]
    state = None
    opts = {"strategy": engine.decoder, "block_size": engine.block_size}
    if any(v is not None for v in states):
        if any(v is None for v in states):
            _, blank, init = net.head(encoded[:1, :0], lengths.new_zeros(1), **opts)
            counts.update(init)
            states = [blank if v is None else v for v in states]
        state = states[0] if batch == 1 else net.head.merge_states(states)
    options = dict(languages=tuple(s.language for s in group))
    rows, state = engine.decode(encoded, lengths, options, plan, counts, state=state)
    counts["stream_batches"] += 1
    if engine.causal_depthwise:
        counts["ascendc_causal9"] += enc.spec.layers
    counts["stream_rows"] += batch
    counts["new_encoder_frames"] += sum(sizes)
    counts["padded_encoder_frames"] += batch * chunk - sum(sizes)
    states = [state] if batch == 1 else net.head.split_state(state)
    for s, n, cache, predictor in zip(group, sizes, snapshots, states, strict=True):
        s.cache, s.predictor = cache, predictor
        s.frames += n
        s.pending = s.pending[:, n:]
    return rows


@torch.inference_mode()
def process(engine, entries):
    """Batch ready chunks across arbitrarily interleaved, independent sessions."""
    with engine.lock:
        if engine.closed:
            raise RuntimeError("model closed")
        sessions = [s for s, _, _ in entries]
        if (not 1 <= len(entries) <= engine.max_batch or len(set(sessions)) != len(entries)
                or any(not isinstance(s, Session) or s.owner is not engine or s.closed
                       or type(final) is not bool for s, _, final in entries)):
            raise ValueError("expected unique, active streams of this model")
        if len({s.plan.profile for s in sessions}) != 1:
            raise ValueError("mixed streaming execution profiles")
        checked = [s._input(audio, final) for s, audio, final in entries]
        counts = Counter()
        frames = {s: [] for s in sessions}
        starts = {s: len(s.ids) for s in sessions}
        chunk = engine.network.encoder.context[1] + 1
        try:
            ready = {}
            for (s, _, final), (values, tail) in zip(entries, checked):
                values = s._accept(values, tail, final, chunk, counts)
                if values is not None:
                    ready[s] = (values, final)
            if ready:
                with engine.device_context():
                    _ingest_ready(engine, ready, counts)
                    while group := [s for s, (_, final) in ready.items() if s.pending is not None
                                     and s.pending.size(1) >= (1 if final else chunk)]:
                        for s, result in zip(group, _advance(engine, group, chunk, counts), strict=True):
                            s.ids.extend(result.ids)
                            frames[s].extend(result.frames)
                    for s, (_, final) in ready.items():
                        if not final and s.pending is not None:
                            # A small uncommitted suffix must not retain the whole call.
                            s.pending = s.pending.clone()
            receipt = engine.execution(sessions[0].plan, counts)
            output = []
            for s, _, final in entries:
                if s._text is None or len(s.ids) != starts[s]:
                    s._text = engine.network.codec.decode(s.ids)
                output.append(Update(s._text, final, tuple(s.ids[starts[s]:]),
                                     tuple(frames[s]), s.samples, s.frames, receipt))
                if final:
                    s.close()
            return output
        except BaseException:
            # No participant may continue with half-committed caches.
            for s in sessions:
                s.cancel()
            raise
