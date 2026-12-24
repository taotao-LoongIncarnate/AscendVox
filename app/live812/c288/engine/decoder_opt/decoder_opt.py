"""Independent Whisper fixed-KV decoder for Transformers 4.57.6.

Copy beside the asr_adaptation directory. The original scheduler and scorer
are used unchanged. All checkpoints and audio are local. See --help.
"""
from __future__ import annotations
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SRC = HERE / "asr_adaptation"
if not SRC.is_dir():
    SRC = HERE.parent / "l20_ready/app/asr_adaptation"
sys.path.insert(0, str(SRC))

def require(cond, text):
    if not cond:
        raise ValueError(text)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# Load the original engine before importing torch so release environments
# without the correct accelerator plugin can still display CLI instructions.
from whisper_backend import Backend
from whisper_bench import bench, parser, validate
from runner import read_items

def make_cache(torch, layers, capacity, source_frames, write):
    from transformers.cache_utils import Cache, EncoderDecoderCache, StaticLayer

    class Slot(StaticLayer):
        """Persistent address. Cross-KV is overwritten at every new utterance."""
        def __init__(self, length, cross=False):
            super().__init__(length)
            self.cross = cross

        def update(self, key_states, value_states, cache_kwargs=None):
            n = key_states.shape[2]
            if not self.is_initialized:
                # Prefix passes arrive before any side stream or graph capture.
                self.max_batch_size, self.num_heads, _, self.head_dim = key_states.shape
                self.dtype, self.device = key_states.dtype, key_states.device
                shape = (self.max_batch_size, self.num_heads, self.max_cache_len, self.head_dim)
                self.keys = key_states.new_zeros(shape)
                self.values = value_states.new_zeros(shape)
                self.is_initialized = True
            if self.cross:
                require(n == self.max_cache_len, "Cross KV not initialized by current encoder")
                self.keys.copy_(key_states)
                self.values.copy_(value_states)
                return self.keys, self.values
            if n > 1:
                # Prefill keeps the original prompt shape and attention work.
                self.keys[:, :, :n].copy_(key_states)
                self.values[:, :, :n].copy_(value_states)
                return key_states, value_states
            pos = cache_kwargs["cache_position"]
            if write == "index_copy":
                self.keys.index_copy_(2, pos, key_states)
                self.values.index_copy_(2, pos, value_states)
            else:
                ix = pos.view(1, 1, 1, 1).expand_as(key_states)
                self.keys.scatter_(2, ix, key_states)
                self.values.scatter_(2, ix, value_states)
            return self.keys, self.values

    return EncoderDecoderCache(Cache(layers=[Slot(capacity) for _ in range(layers)]),
                               Cache(layers=[Slot(source_frames, True) for _ in range(layers)]))

class FixedStep:
    """One fixed (batch, audio length, prompt length) lifetime, many utterances."""
    def __init__(self, engine, hs, prefix_len):
        t, a = engine.torch, engine.args
        self.t, self.engine, self.a = t, engine, a
        self.b, frames, dim = hs.shape
        self.p = prefix_len
        self.decoder = engine.model.model.decoder
        self.proj = engine.model.proj_out
        self.length = self.p + a.max_tokens
        require(not engine.model.training and not self.decoder.training, "Evaluation mode required")
        require(self.p >= 2 and self.length <= self.decoder.max_target_positions,
                "Prompt must contain at least two tokens and fit the model context")
        self.cache = make_cache(t, len(self.decoder.layers), self.length, frames, a.kv_write)
        self.device = hs.device
        self.eos = t.tensor(engine.eos, device=self.device, dtype=t.long)
        self.suppress = t.tensor(engine.suppress, dtype=t.long, device=self.device)
        self.first = t.tensor(engine.first, dtype=t.long, device=self.device)
        self.pos = t.full((1,), self.p, dtype=t.long, device=self.device)
        self.prefix_pos = t.arange(self.p, device=self.device)
        self.input = t.zeros((self.b, 1), dtype=t.long, device=self.device)
        self.done = t.zeros(self.b, device=self.device, dtype=t.bool)
        self.tokens = t.empty((self.length, self.b), device=self.device, dtype=t.long)
        # The incremental call needs a non-None encoder argument. HF will only
        # read the stable cross-KV addresses; the original hs can be freed.
        self.cross_marker = hs.new_zeros((self.b, 1, dim))
        mask = hs.new_full((self.length, self.length), t.finfo(hs.dtype).min).triu_(1)
        self.mask = mask
        self.prefix_mask = mask[:self.p, :self.p].contiguous().view(1, 1, self.p, self.p)
        self.graph = None
        self.stream = None
        self.phase = "initialized"
        self.stats = dict(batch=self.b, frames=frames, prompt=self.p, capacity=self.length,
                          prefill_calls=0, steps=0, captures=0, replays=0, capture_ms=0.0,
                          kv_bytes=4*self.b*dim*len(self.decoder.layers)*(frames+self.length)*hs.element_size()//2)
        self.kv_ptrs = None

    def addresses(self):
        return tuple(v.data_ptr() for sub in (self.cache.self_attention_cache, self.cache.cross_attention_cache)
                     for layer in sub.layers for v in (layer.keys, layer.values))

    def forward(self, inp, encoder, positions, additive_mask):
        out = self.decoder(input_ids=inp, encoder_hidden_states=encoder,
                           attention_mask=additive_mask, position_ids=positions[None].expand(self.b, -1),
                           cache_position=positions, past_key_values=self.cache,
                           use_cache=True, return_dict=True)
        return self.proj(out.last_hidden_state[:, -1, :])

    def choose(self, scores, first=False):
        scores.index_fill_(1, self.suppress, float("-inf"))
        if first:
            scores.index_fill_(1, self.first, float("-inf"))
        next_id = self.t.where(self.done, self.eos, scores.argmax(1))
        self.done.logical_or_(next_id == self.eos)
        self.input.copy_(next_id[:, None])
        return next_id

    def prefill(self, hs, prompts):
        self.phase = "prefill"
        self.done.zero_()
        self.pos.fill_(self.p)
        for i, layer in enumerate(self.cache.self_attention_cache.layers):
            self.cache.is_updated[i] = False
            if layer.is_initialized:
                # Even a stale NaN would survive an additive mask. No stale
                # values may carry over across utterances sharing this bucket.
                layer.keys.zero_()
                layer.values.zero_()
        inp = self.t.tensor(prompts, device=self.device, dtype=self.t.long)
        scores = self.forward(inp, hs, self.prefix_pos, self.prefix_mask)
        require(all(self.cache.is_updated.get(i, False) for i in range(len(self.decoder.layers))),
                "Missing cross KV; incremental replay would be unsafe")
        ptrs = self.addresses()
        if self.kv_ptrs is None:
            self.kv_ptrs = ptrs
        require(ptrs == self.kv_ptrs, "KV storage moved since graph capture")
        self.tokens[self.p-1].copy_(self.choose(scores, first=True))
        self.stats["prefill_calls"] += 1
        return scores

    def step(self):
        # Capture contains exactly one decoder call, both suppressions required
        # after prefill, token history and the on-device position update.
        # No .item(), .cpu(), variable-length indexing or host condition on pos.
        attn_mask = self.mask.index_select(0, self.pos).view(1, 1, 1, self.length)
        scores = self.forward(self.input, self.cross_marker, self.pos, attn_mask)
        nxt = self.choose(scores)
        if self.a.kv_write == "index_copy":
            self.tokens.index_copy_(0, self.pos, nxt[None])
        else:
            self.tokens.scatter_(0, self.pos.view(1, 1).expand(1, self.b), nxt[None])
        self.pos.add_(1)
        return scores

    def capture(self):
        self.phase = "capture_setup"
        acc = self.engine.acc
        device = self.device.type
        require(device in ("cuda", "npu"), "Decoder graphs require CUDA or torch_npu")
        cls = getattr(acc, "CUDAGraph" if device == "cuda" else "NPUGraph", None)
        require(cls and hasattr(acc, "graph") and hasattr(acc, "Stream"), "Missing graph API on "+device)
        self.engine.sync()
        start = time.perf_counter()
        initial_id, initial_done = self.input.clone(), self.done.clone()
        def reset_seed():
            self.input.copy_(initial_id)
            self.done.copy_(initial_done)
            self.pos.fill_(self.p)
        g = cls()
        self.stream = acc.Stream()
        self.stream.wait_stream(acc.current_stream())
        self.phase = "capture_warmup"
        with acc.stream(self.stream):
            for _ in range(3):
                reset_seed()
                self.step()
            reset_seed()
        acc.current_stream().wait_stream(self.stream)
        self.engine.sync()
        self.phase = "capture_record"
        with acc.graph(g, stream=self.stream):
            self.step()
        self.engine.sync()
        # Recording may or may not execute kernels. Restore the prefill token,
        # EOS state and pos. The next replay overwrites exactly KV slot p.
        reset_seed()
        self.engine.sync()
        self.graph = g
        self.stats["captures"] += 1
        self.stats["capture_ms"] += 1000*(time.perf_counter()-start)

    def run(self, hs, prompts):
        self.prefill(hs, prompts)
        n = 1
        while True:
            if n % self.a.check_every == 0 and bool(self.done.all().item()):
                break
            if n >= self.a.max_tokens:
                break
            if self.a.decoder_mode == "graph":
                if self.graph is None:
                    self.capture()
                self.phase = "replay"
                self.graph.replay()
                self.stats["replays"] += 1
            else:
                self.phase = "fixed_step"
                self.step()
            self.stats["steps"] += 1
            n += 1
        self.phase = "readback"
        rows = self.tokens[self.p-1:self.p-1+n].T.contiguous().cpu().tolist()
        eos = self.engine.eos
        return [(r[:r.index(eos)], True) if eos in r else (r, False) for r in rows]

class OptimizedBackend(Backend):
    def __init__(self, args):
        super().__init__(args)
        self.slots = {}
        self.original = False
        self.current = None
        if args.encoder_sdpa:
            for layer in self.enc.layers:
                att = layer.self_attn
                att.config = copy.copy(att.config)
                att.config._attn_implementation = "sdpa"
            require(all(x.self_attn.config._attn_implementation == "eager"
                        and x.encoder_attn.config._attn_implementation == "eager"
                        for x in self.model.model.decoder.layers), "Decoder attention changed")

    def decode(self, hs, prompts):
        if self.original or self.args.decoder_mode == "reference":
            return super().decode(hs, prompts)
        require(hs.device.type == self.device and hs.dtype == self.dtype and hs.shape[0] == len(prompts),
                "Unexpected device/dtype/batch")
        key = (tuple(hs.shape), len(prompts[0]))
        require(all(len(p)==key[1] for p in prompts), "Prompt lengths differ")
        if key not in self.slots:
            require(len(self.slots) < self.args.decoder_slots,
                    "Decoder slot cap reached. Increase --decoder-slots after checking memory.")
            self.slots[key] = FixedStep(self, hs, key[1])
        self.current = self.slots[key]
        try:
            return self.current.run(hs, prompts)
        except Exception as exc:
            raise RuntimeError(f"decoder phase={self.current.phase} batch={key} "
                               f"device={self.device} write={self.args.kv_write}: {exc}") from exc

def parity(engine, args):
    count = args.decoder_check
    if count == 0:
        return None
    items = read_items(args.manifest, only_ids=args.ids)
    random.Random(args.seed).shuffle(items)
    require(1 <= count <= len(items), "Check count exceeds available audio")
    rows = []
    bs = min(args.batch_size, args.concurrency)
    for i in range(0, count, bs):
        batch = items[i:min(count, i+bs)]
        engine.original = True
        reference, _ = engine.infer(batch)
        engine.original = False
        variant, _ = engine.infer(batch)
        for item, orig, test in zip(batch, reference, variant, strict=True):
            aa, bb = orig["tokens"], test["tokens"]
            mismatch = next((j for j, (a, b) in enumerate(zip(aa, bb)) if a!=b),
                            min(len(aa), len(bb)) if len(aa)!=len(bb) else None)
            rows.append(dict(id=item.id, sha256=item.audio_sha256, baseline_len=len(aa),
                             candidate_len=len(bb), baseline_eos=orig["eos"], candidate_eos=test["eos"],
                             first_difference=mismatch,
                             prompt_equal=orig["prompt"]==test["prompt"],
                             exact=orig==test))
    return dict(checked=len(rows), matched=sum(x["exact"] for x in rows), rows=rows,
                shapes=[x.stats for x in engine.slots.values()])
