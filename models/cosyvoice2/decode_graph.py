"""Instance-owned, fixed-address Qwen decode on an Ascend stream.

Decode replays at fixed capacities. Optional prefill graphs use exact lengths.
Every physical row has its own position, key mask, and KV address.
"""
from collections import deque
from contextlib import closing, contextmanager
from threading import Condition, Lock
from weakref import ref

import torch
from torch.nn import functional as F

from core.batching.streams import check_cancelled
from .llm import Cache, EOS, SPEECH_LIMIT, _norm


CAPACITIES = (512, 4096)
CAPTURE = Lock()


def _check_columns(snapshot, columns):
    """An unchanged replay/eager comparison alone cannot detect a shared scatter bug."""
    if snapshot.shape[2] != len(columns) or not torch.isfinite(snapshot).all():
        raise RuntimeError("invalid captured KV")
    for lane, column in enumerate(columns):
        row = snapshot[:, :, lane]
        if (not 0 <= column < row.shape[-2] or torch.count_nonzero(row[..., :column, :])
                or torch.count_nonzero(row[..., column + 1:, :])):
            raise RuntimeError("graph wrote outside requested KV position")


class PrefillGraph:
    """One exact Qwen span. Optional left context comes from a private live stream."""
    def __init__(self, model, width, *, offset=0):
        self.offset = offset
        self.cache = model.cache(width + offset)
        self.inputs = model.tasks.new_empty((1, width, model.geometry.dim))
        self.graph = self.output = None

    @torch.inference_mode()
    def capture(self, model, stream):
        offset, width = self.offset, self.inputs.shape[1]
        if self.graph is not None or self.inputs.device.type != "npu":
            raise ValueError("invalid prefill graph capture")
        with CAPTURE, torch.npu.stream(stream):
            mask = torch.ones((width, self.cache.capacity), device=self.inputs.device, dtype=torch.bool)
            mask.triu_(offset + 1)
            self.inputs[0].copy_(model.speech.weight[:width])
            if offset:
                self.cache.storage.zero_()
                self.cache.size = offset
            model(self.inputs, self.cache, prefill_mask=mask)
            self.cache.size = offset
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                output = model(self.inputs, self.cache, prefill_mask=mask)
            # Validate fresh data and the full visible prefix against the
            # ordinary model before allowing this length into the dispatcher.
            self.cache.size = 0
            if offset:
                model(model.speech.weight[:offset].unsqueeze(0), self.cache)
            self.inputs[0].copy_(model.speech.weight[width:2*width])
            expected = model(self.inputs, self.cache).cpu()
            expected_kv = self.cache.storage.cpu()
            self.cache.storage[..., offset:, :].zero_()
            graph.replay()
            if (not torch.equal(expected, output.cpu()) or not torch.equal(expected_kv, self.cache.storage.cpu())
                    or not torch.isfinite(expected).all() or not torch.isfinite(expected_kv).all()):
                graph.reset()
                raise RuntimeError("Qwen prefill graph differs from eager execution")
            self.graph, self.output, self.mask = graph, output, mask

    def replay(self, model, inputs):
        if self.graph is None or inputs.shape != self.inputs.shape:
            raise ValueError("inactive or incompatible prefill graph")
        self.cache.slots.verify(model.owner, self.cache.storage, self.cache.binding)
        self.inputs.copy_(inputs)
        self.graph.replay()
        # A subsequent lane may reuse these addresses in the same admission.
        return self.output.clone(), self.cache

    def append(self, model, inputs, cache):
        """Caller holds the graph lock until scores and new KV have been copied."""
        start, end = self.offset, self.cache.capacity
        cache.slots.verify(model.owner, cache.storage, cache.binding)
        if cache.size != start or cache.capacity < end or cache.pads is not None or cache.storage.shape[2] != 1:
            raise ValueError("invalid incremental prefill cache")
        if start:
            self.cache.storage[..., :start, :].copy_(cache.storage[..., :start, :])
        scores, updated = self.replay(model, inputs)
        cache.storage[..., start:end, :].copy_(updated.storage[..., start:end, :])
        result = scores.float().cpu()
        cache.size = end
        return result

    def close(self):
        if self.graph is not None:
            self.graph.reset()
        self.graph = self.output = self.mask = None
        self.cache.invalidate()


def _validated_capacities(capacities):
    sizes = tuple(capacities)
    if (not sizes or any(type(n) is not int or not 1 <= n <= 32768 for n in sizes)
            or tuple(sorted(set(sizes))) != sizes):
        raise ValueError("invalid graph sizes")
    return sizes


class DecodeGraph:
    """One single-writer slot, borrowed by the batch producer under its lock."""
    def __init__(self, model, width, capacities=CAPACITIES, *, token_input=False, adaptive=False):
        if type(width) is not int or not 1 <= width <= 32:
            raise ValueError("invalid graph sizes")
        capacities = self.capacities = _validated_capacities(capacities)
        self.owner = model.owner
        self.width = width
        self.slot = model.cache(capacities[-1], [0] * width)
        self.slot.storage.zero_()
        self.inputs = model.tasks.new_zeros((width, 1, model.geometry.dim))
        # Token-only decode has a separate, contiguous allocation for short sequences.
        # The interleaved text path accepts arbitrary embeddings and retains its own slot.
        self.compact = self.feed = self.upload = self.download = None
        if token_input:
            if len(capacities) > 1:
                self.compact = model.cache(capacities[0], [0] * width)
                self.compact.storage.zero_()
            self.feed = model.tasks.new_zeros((2, width), dtype=torch.int32)
            self.pos = self.feed[0]
            if self.feed.device.type == "npu":
                self.upload = torch.empty((2, width), dtype=torch.int32, pin_memory=True)
                self.host = self.upload.numpy()
                self.download = torch.empty((width, EOS + 3), dtype=model.tasks.dtype, pin_memory=True)
        else:
            self.pos = torch.zeros(width, dtype=torch.int32, device=model.tasks.device)
        self.pads = torch.zeros_like(self.pos)
        self.steps = torch.arange(capacities[-1], dtype=torch.int32, device=model.tasks.device)
        self.graphs = {}
        self.prefills = {}
        self.record = None
        self.current = None
        self.closed = False
        # Extra token graphs have private KV but share the owner's exact-length prefills.
        self.narrow = tuple(DecodeGraph(model, n, capacities, token_input=True)
                            for n in (1, 2, 4) if adaptive and n < width)

    def physical(self, limit):
        return self.compact if self.compact is not None and limit <= self.compact.capacity else self.slot

    def _run(self, model, limit):
        positions = self.pos - self.pads
        cos, sin = (F.embedding(positions, v)[:, None, None] for v in (model.cos, model.sin))
        steps = self.steps[:limit]
        mask = (steps <= self.pos[:, None]) & (steps >= self.pads[:, None])
        args = self.pos, limit, cos, sin, mask[:, None, None, :]
        # CANN interprets True as excluded. Build one mask shared by all 24 layers.
        blocked = ~args[-1] if getattr(model, "fast_decode", False) else None
        x = self.inputs if self.feed is None else model.speech(self.feed[1]).unsqueeze(1)
        for layer, storage in zip(model.layers, self.physical(limit).storage):
            x = layer(x, storage, args) if blocked is None else layer(x, storage, args, blocked=blocked)
        return model.head(_norm(x[:, 0], model.norm, model.fused))

    @torch.inference_mode()
    def capture(self, model, stream):
        self.slot.slots.verify(model.owner, self.slot.storage, self.slot.binding)
        if self.closed or self.graphs or self.current is not None or self.inputs.device.type != "npu":
            raise ValueError("invalid NPU graph capture")
        # Capture before starting any serving workers. The graph may not
        # contain device-to-host copies, random draws, or a CPU position.
        with CAPTURE, torch.npu.stream(stream):
            for limit in self.capacities:
                physical = self.physical(limit)
                physical.slots.verify(model.owner, physical.storage, physical.binding)
                self._run(model, limit)
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    output = self._run(model, limit)
                self.graphs[limit] = graph, output
                # Change both input and offset. Compare the full output
                # vocabulary with the same fixed extent before accepting it.
                if self.feed is None:
                    self.inputs.copy_(model.speech.weight[1:self.width+1].unsqueeze(1))
                else:
                    self.feed[1].copy_(model._ids(list(range(1, self.width + 1))))
                columns = [min(limit - 1, 2 + i) for i in range(self.width)]
                self.pos.copy_(model._ids(columns))
                if limit > 1 and self.width > 1:
                    self.pads[1::2].fill_(1)
                # Keep an identical pre-step image for both paths. Check the
                # written KV columns too, including lane-specific scatter.
                extent = max(columns) + 1
                region = physical.storage[..., :extent, :]
                region.zero_()
                for lane, column in enumerate(columns):
                    region[:, :, lane, :, column, :].fill_(float("nan"))
                graph.replay()
                actual = output.cpu()
                actual_kv = region.cpu()
                _check_columns(actual_kv, columns)
                region.zero_()
                reference = self._run(model, limit).cpu()
                if (not torch.isfinite(actual).all() or not torch.equal(actual, reference)
                        or not torch.equal(actual_kv, region.cpu())):
                    raise RuntimeError("NPU graph replay verification failed")
                self.pos.zero_()
                self.pads.zero_()
                self.inputs.zero_()
                if self.feed is not None:
                    self.feed.zero_()
                physical.storage.zero_()
            stream.synchronize()
        for slot in self.narrow:
            slot.capture(model, stream)

    @torch.inference_mode()
    def start(self, model, capacity, pads):
        """Start a new request. Invalidates even a partially consumed previous view."""
        self.slot.slots.verify(model.owner, self.slot.storage, self.slot.binding)
        count = len(pads)
        if self.closed or count > self.width or capacity > self.slot.capacity:
            raise ValueError("unsupported decode graph batch or capacity")
        if self.inputs.device.type == "npu" and len(self.graphs) != len(self.capacities):
            raise RuntimeError("decode graphs not captured")
        view = self.slot.storage[:, :, :count]
        cache = Cache(model.owner, model.geometry, capacity, pads, model.tasks, storage=view)
        if self.current is not None:
            self.current.invalidate()
        if self.feed is None:
            self.inputs.zero_()
            self.slot.storage.zero_()
        self.pads.zero_()
        if cache.pads is not None:
            self.pads[:count].copy_(cache.pads)
        self.current = cache
        return cache

    def step(self, model, inputs, cache):
        self.slot.slots.verify(model.owner, self.slot.storage, self.slot.binding)
        if self.feed is not None or cache is not self.current or self.closed:
            raise ValueError("inactive graph view")
        cache.slots.verify(model.owner, cache.storage, cache.binding)
        n = cache.storage.shape[2]
        if self.closed or not 0 < cache.size < cache.capacity or inputs.shape != (n, 1, self.inputs.shape[-1]):
            raise ValueError("invalid decode graph step")
        limit = next(c for c in self.capacities if c > cache.size)
        self.inputs[:n].copy_(inputs)
        self.pos.fill_(cache.size)
        output = self._replay(model, limit)
        cache.size += 1
        return output[:n]

    def token_scores(self, model, positions, ids, limit):
        if self.feed is None:
            pos, tokens = model._ids([positions, ids]).unbind(0)
            self.pos.copy_(pos)
            self.inputs.copy_(model.speech(tokens).unsqueeze(1))
            return self._replay(model, limit).float().cpu()
        if self.upload is None:
            self.feed.copy_(model._ids([positions, ids]))
            return self._replay(model, limit).float().cpu()
        # One producer owns both host buffers. Complete the transfer before CPU
        # sampling or allowing another step to reuse the position and ID block.
        self.host[:] = (positions, ids)
        self.feed.copy_(self.upload, non_blocking=True)
        self.download.copy_(self._replay(model, limit), non_blocking=True)
        torch.npu.current_stream(self.feed.device).synchronize()
        return self.download.float()

    def _replay(self, model, limit):
        if self.inputs.device.type == "cpu":
            # Numerical reference for testing the exact masks and slot writes.
            output = self._run(model, limit)
        else:
            graph, output = self.graphs[limit]
            graph.replay()
        return output

    def close(self):
        self.closed = True
        for slot in self.narrow:
            slot.close()
        for graph in self.prefills.values():
            graph.close()
        self.prefills.clear()
        self.record = None
        if self.current is not None:
            self.current.invalidate()
        self.current = None
        for graph, _ in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self.slot.invalidate()
        if self.compact is not None:
            self.compact.invalidate()
        self.host = self.upload = self.download = None


class ContinuousDecode:
    """One decoder owner. A new request can occupy a just-freed physical lane.

    Prefill only the incoming rows. Each lane addresses its KV using its own
    absolute, zero-based position, also when the initial batch is fixed.
    """
    def __init__(self, model, decoder):
        self.model, self.decoder = model, decoder
        self.cache = decoder.start(model, decoder.slot.capacity, (0,) * decoder.width)
        self.kv, self.active = decoder.slot, decoder
        self.rows = range(decoder.width)
        self.state = {}

    def _place(self, arrivals):
        """Keep logical lane IDs stable across physical graph changes.

        After sampling, history[-1] is still waiting to be decoded. Only the
        preceding columns are live. Copy them on the decoder stream before
        replaying the next token. New arrivals install their own KV later.
        """
        count = len(self.state) + len(arrivals)
        target = next((s for s in self.decoder.narrow if count <= s.width), self.decoder)
        if target is not self.active:
            rows = {lane: i for i, lane in enumerate(self.state)}
            lengths = {i: width + len(history) - 1
                       for i, (width, _, _, history) in self.state.items()}
            kv = target.physical(max(lengths.values(), default=0) + 1)
            kv.slots.verify(self.model.owner, kv.storage, kv.binding)
            for lane, length in lengths.items():
                dst = kv.storage[:, :, rows[lane]]
                dst[..., :length, :].copy_(self.kv.storage[:, :, self.rows[lane], :, :length, :])
                dst[..., length:, :].zero_()
            self.active, self.kv, self.rows = target, kv, rows
        if arrivals:
            assigned = {lane: self.rows[lane] for lane in self.state}
            used = set(assigned.values())
            vacant = (i for i in range(target.width) if i not in used)
            assigned.update((lane, next(vacant)) for lane in arrivals)
            self.rows = assigned

    def _select_storage(self, needed):
        """Move the shared prefix once at a size boundary, never once per layer per token."""
        target = self.active.physical(needed)
        if target is self.kv:
            return
        target.slots.verify(self.model.owner, target.storage, target.binding)
        n = min(self.kv.capacity, target.capacity)
        if self.state:
            target.storage[..., :n, :].copy_(self.kv.storage[..., :n, :])
            if n < target.capacity:
                target.storage[..., n:, :].zero_()
        self.kv = target

    def close(self):
        self.state.clear()
        if self.decoder.current is self.cache:
            self.cache.invalidate()
            self.decoder.current = None

    @classmethod
    def batch(cls, model, decoder, rows):
        """Fixed membership, independent positions, no replacement after EOS."""
        admitted = dict(enumerate(rows))
        lanes = list(admitted)
        with closing(cls(model, decoder)) as run:
            while lanes:
                result = run.step(lanes, admitted)
                admitted = {}
                lanes = list(run.state)
                if lanes or any(isinstance(v, BaseException) for v in result.values()):
                    yield [result.get(i) for i in range(len(rows))]

    def _prefill(self, rows):
        slot, lm = self.decoder, self.model
        # In low precision, padding changes both attention and projection
        # rounding. Keep the real prefix length, then decode all lanes jointly.
        groups = {}
        for lane, row in rows.items():
            width = 2 + sum(len(seq) for seq in row[:3])
            groups.setdefault(width, []).append(lane)
        # A long arrival may require promotion after the current lanes have
        # replayed. Never shrink around an existing long row just for prefill.
        if not self.state or max(groups) > self.kv.capacity:
            self._select_storage(max(groups))
        # A new token-only batch has no live KV. Clear only its actual storage.
        fresh = not self.state and slot.feed is not None
        if fresh:
            self.kv.storage.zero_()
        order, scores = [], []
        for width, group in groups.items():
            check_cancelled()
            graph = slot.prefills.get(width) if len(group) <= 4 else None
            for lanes in ([[i] for i in group] if graph else [group]):
                inputs = torch.stack([lm.prefix(*rows[lane][:3]) for lane in lanes])
                if graph:
                    scores_for_group, temp = graph.replay(lm, inputs)
                else:
                    temp = lm.cache(width, [0] * len(lanes))
                    scores_for_group = lm(inputs, temp)
                if slot.record is not None:
                    slot.record("prefill", f"graph/{width}" if graph else f"direct/{len(lanes)}")
                scores.append(scores_for_group)
                order.extend(lanes)
                for index, lane in enumerate(lanes):
                    target = self.kv.storage[:, :, self.rows[lane]]
                    # A masked NaN can leak through a matmul after reassignment.
                    if not fresh:
                        target[..., width:, :].zero_()
                    target[..., :width, :].copy_(temp.storage[:, :, index])
                    text, _, _, rng = rows[lane]
                    self.state[lane] = (width, len(text), rng, [])
        # Synchronize once for all admissions, even if every length differed.
        joined = scores[0] if len(scores) == 1 else torch.cat(scores)
        return dict(zip(order, joined.float().cpu(), strict=True))

    def _decode(self):
        slot, lm = self.active, self.model
        positions = [0] * slot.width
        ids = [0] * slot.width
        for lane, (length, _, _, history) in self.state.items():
            row = self.rows[lane]
            positions[row] = length + len(history) - 1
            ids[row] = history[-1]
        if max(positions) >= self.cache.capacity:
            raise ValueError("continuous decode context exhausted")
        limit = next(c for c in slot.capacities if c > max(positions))
        # Inactive lanes write column zero. Do this before installing any new
        # prefix so an inactive write cannot overwrite an incoming request.
        self._select_storage(limit)
        scores = slot.token_scores(lm, positions, ids, limit)
        return {i: scores[self.rows[i]] for i in self.state}

    @torch.inference_mode()
    def step(self, lanes, admitted):
        check_cancelled()
        slot, lm = self.decoder, self.model
        slot.slot.slots.verify(lm.owner, slot.slot.storage, slot.slot.binding)
        self.cache.slots.verify(lm.owner, self.cache.storage, self.cache.binding)
        if self.kv is not slot.slot:
            self.kv.slots.verify(lm.owner, self.kv.storage, self.kv.binding)
        if (slot.current is not self.cache or slot.closed or not lanes or len(set(lanes)) != len(lanes)
                or any(type(i) is not int or not 0 <= i < slot.width for i in lanes)
                or type(admitted) is not dict or any(type(i) is not int for i in admitted)
                or not admitted.keys() <= set(lanes) or not (set(lanes) - admitted.keys()) <= self.state.keys()):
            raise ValueError("invalid continuous decode lanes")
        self.state = {i: self.state[i] for i in lanes if i not in admitted}
        results, arrivals = {}, {}
        for lane, row in admitted.items():
            if (type(row) not in (tuple, list) or len(row) != 4
                    or not all(type(v) in (tuple, list) for v in row[:3])
                    or not isinstance(row[3], torch.Generator) or row[3].device.type != "cpu"):
                results[lane] = ValueError("invalid continuous decode request")
                continue
            text, prefix, speech, _ = row
            need = 2 + len(prefix) + len(speech) + len(text) * (1 + SPEECH_LIMIT)
            if not text or need > self.cache.capacity:
                results[lane] = ValueError("invalid continuous decode length")
            elif (any(type(t) is not int or not 0 <= t < lm.geometry.vocab for ids in (text, prefix) for t in ids)
                  or any(type(t) is not int or not 0 <= t < EOS for t in speech)):
                results[lane] = ValueError("invalid continuous decode token")
            else:
                arrivals[lane] = row
        if slot.narrow:
            self._place(arrivals)
        scores = self._decode() if self.state else {}
        if arrivals:
            check_cancelled()
            scores.update(self._prefill(arrivals))
        check_cancelled()
        for lane, logits in scores.items():
            _, length, rng, history = self.state[lane]
            try:
                token = lm.advance(logits, history, rng, length)
            except (ValueError, RuntimeError) as exc:
                token = exc.with_traceback(None)
            if type(token) is not int:
                del self.state[lane]
            results[lane] = token
        return results


class _ReadySteps:
    """Combine pending single-token calls without waiting to fill a batch.

    A caller does one replay on behalf of up to width ready sessions. Requests
    that are waiting on text, audio or a network consumer never hold a lane.
    The single-user graph and all longer contexts keep their own KV storage.
    """
    def __init__(self, model, width, extent):
        self.graph = DecodeGraph(model, width, (extent,))
        self.extent = extent
        self.condition = Condition()
        self.active = 0
        self.pending = deque()
        self.busy = False
        self.residents = [None] * width
        self.ages = [0] * width
        self.tick = 0
        self.upload = None
        if model.tasks.device.type == "npu":
            self.upload = torch.empty(width, dtype=torch.int32, pin_memory=True)
            self.positions = self.upload.numpy()
            self.download = torch.empty((width, EOS + 3), dtype=model.tasks.dtype, pin_memory=True)

    def step(self, model, inputs, cache, single):
        stream = torch.npu.current_stream(inputs.device) if self.upload is not None else None
        item = _Step(inputs, cache, stream)
        with self.condition:
            self.pending.append(item)
            self.condition.wait_for(lambda: item.result is not None or
                                    (not self.busy and self.pending[0] is item))
            if item.result is not None:
                return item.take()
            self.busy = True
            rows = [self.pending.popleft() for _ in range(min(len(self.pending), self.graph.width))]
        try:
            if len(rows) == 1:
                results = [single(model, inputs, cache)]
            else:
                results = self._batch(model, rows)
        except BaseException as error:
            self.residents = [None] * self.graph.width
            results = [error] * len(rows)
        with self.condition:
            for row, scores in zip(rows, results):
                row.result = scores
            self.busy = False
            self.condition.notify_all()
        return item.take()

    def _batch(self, model, rows):
        graph = self.graph
        graph.slot.slots.verify(model.owner, graph.slot.storage, graph.slot.binding)
        if self.upload is not None:
            current = torch.npu.current_stream(graph.inputs.device)
            for row in rows:
                if row.stream != current:
                    current.wait_stream(row.stream)
        # Reserve every hit before assigning misses. A new speaker must never
        # overwrite a lane about to be reused by another member of this batch.
        live = {entry[0](): i for i, entry in enumerate(self.residents) if entry is not None}
        keep = {live[r.cache] for r in rows if r.cache in live}
        free = sorted((i for i in range(graph.width) if i not in keep), key=self.ages.__getitem__, reverse=True)
        self.tick += 1
        # An unused lane writes only its last column. The last column cannot
        # belong to the saved prefix of any future step in this bucket.
        positions = [self.extent - 1] * graph.width
        lanes = []
        for row in rows:
            cache = row.cache
            lane = live[cache] if cache in live else free.pop()
            lanes.append(lane)
            self.ages[lane] = self.tick
            positions[lane] = cache.size
            graph.inputs[lane:lane + 1].copy_(row.inputs)
            slot = graph.slot.storage[:, :, lane:lane + 1]
            previous = self.residents[lane]
            if previous and previous[0]() is cache and previous[1] <= cache.size:
                start = previous[1]
            else:
                slot[..., cache.size:, :].zero_()
                start = 0
            if start < cache.size:
                # Prefill and intervening serial steps update the private KV.
                slot[..., start:cache.size, :].copy_(cache.storage[..., start:cache.size, :])
            self.residents[lane] = (ref(cache), cache.size + 1)
        if self.upload is None:
            graph.pos.copy_(model._ids(positions))
        else:
            self.positions[:] = positions
            graph.pos.copy_(self.upload, non_blocking=True)
        output = graph._replay(model, self.extent)
        for row, lane in zip(rows, lanes):
            cache = row.cache
            cache.storage[..., cache.size, :].copy_(graph.slot.storage[:, :, lane:lane + 1, :, cache.size, :])
        if self.upload is not None:
            self.download.copy_(output, non_blocking=True)
            current.synchronize()
            output = self.download.to(dtype=torch.float32, copy=True)
        for row in rows:
            row.cache.size += 1
        return [output[i:i + 1].float() for i in lanes]


class _Step:
    def __init__(self, inputs, cache, stream):
        self.inputs, self.cache, self.stream = inputs, cache, stream
        self.result = None

    def take(self):
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


class IncrementalGraph:
    """Interleave independent text streams without holding a slot across a yield.

    Each caller owns its complete cache. Each graph has one contiguous row
    sized to its attention extent. Switching two short requests never clears
    the long row, and a long request can retain its prefix between short ones.
    """
    def __init__(self, model, capacities=(512, 2048, 8192), *, ready_width=1):
        self.capacities = _validated_capacities(capacities)
        self.decoders = {n: DecodeGraph(model, 1, (n,)) for n in self.capacities}
        self.lock = Lock()
        self.residents = {}
        self.prefills = {}
        self.prefill_lock = Lock()
        self.ready = _ReadySteps(model, ready_width, self.capacities[0]) if ready_width != 1 else None

    @contextmanager
    def session(self):
        if self.ready is None:
            yield self
            return
        with self.ready.condition:
            self.ready.active += 1
        try:
            yield self
        finally:
            with self.ready.condition:
                self.ready.active -= 1

    def capture(self, model, stream, *, live_text=False):
        for decoder in self.decoders.values():
            decoder.capture(model, stream)
        if self.ready is not None:
            self.ready.graph.capture(model, stream)
            if live_text:
                # SOS plus five text tokens, then groups of five text and
                # fifteen speech tokens. Tails include the final task id.
                shapes = [(0, 6)] + [(n, w) for n in (21, 41, 61, 81) for w in range(2, 7)]
                for offset, width in shapes + [(101, 5), (121, 5)]:
                    graph = PrefillGraph(model, width, offset=offset)
                    graph.capture(model, stream)
                    self.prefills[offset, width] = graph

    def prefill(self, model, inputs, cache):
        graph = self.prefills.get((cache.size, inputs.shape[1]))
        if graph is None:
            return model(inputs, cache).float().cpu()
        with self.prefill_lock:
            return graph.append(model, inputs, cache)

    def start(self, model, capacity, pads):
        if list(pads) != [0] or capacity > self.capacities[-1]:
            raise ValueError("invalid incremental graph request")
        return model.cache(capacity, pads)

    def step(self, model, inputs, cache):
        cache.slots.verify(model.owner, cache.storage, cache.binding)
        if (cache.pads is not None or cache.storage.shape[2] != 1
                or not 0 < cache.size < cache.capacity <= self.capacities[-1]):
            raise ValueError("incompatible incremental cache")
        if self.ready is not None and self.ready.active > 1 and cache.size < self.ready.extent:
            if inputs.shape != (1, 1, model.geometry.dim):
                raise ValueError("invalid incremental input")
            return self.ready.step(model, inputs, cache, self._single)
        return self._single(model, inputs, cache)

    def _single(self, model, inputs, cache):
        with self.lock:
            offset = cache.size
            limit = next(n for n in self.capacities if n > offset)
            decoder = self.decoders[limit]
            view, owner = decoder.current, self.residents.get(limit)
            if owner is None or owner() is not cache or view.size > offset:
                # Includes the first step after a bucket change. The private
                # cache also contains all multi-token text prefills.
                self.residents.pop(limit, None)
                view = decoder.start(model, limit, (0,))
                self.residents[limit] = ref(cache)
            if view.size < offset:
                part = slice(view.size, offset)
                view.storage[..., part, :].copy_(cache.storage[..., part, :])
                view.size = offset
            result = decoder.step(model, inputs, view)
            cache.storage[..., offset, :].copy_(view.storage[..., offset, :])
            # Complete all reads from the shared slot before yielding the lock.
            scores = result.float().cpu()
            cache.size += 1
            return scores

    def close(self):
        with self.lock:
            self.residents.clear()
            with self.prefill_lock:
                for prefill in self.prefills.values():
                    prefill.close()
                self.prefills.clear()
            if self.ready is not None:
                self.ready.graph.close()
            for decoder in self.decoders.values():
                decoder.close()
