"""Per-owner Whisper encoder graph. Inputs and replay outputs stay on this device."""
from __future__ import annotations

from contextlib import contextmanager
from threading import get_ident
from types import SimpleNamespace

from core.memory import check_reserve
from .shape import require
from .short_window import DFT_FRAMES, convolution_positions


def _storage(tensors):
    return tuple((id(v), v.data_ptr(), v.device, v.dtype, tuple(v.shape), v.stride(),
                  None if v.is_inference() else v._version) for v in tensors)


def _identity(encoder):
    """A graph cannot follow a new module, a storage move or a changed tensor layout."""
    modules = tuple((id(m), m.training, id(vars(m).get("forward"))) for m in encoder.modules())
    return modules, _storage(encoder.parameters()), _storage(encoder.buffers())


class ShortEncoder:
    """One owner's selected embeddings and read-only FP16 key bias for every width."""

    def __init__(self, engine, work, geom, ops, positions, log_mass, *, short_dft=False):
        self.t, self.enc, self.ops = engine.torch, engine.enc, ops
        self.heads, rows = geom.encoder_attention_heads, work.spec["rows"]
        t, embedding = self.t, self.enc.embed_positions.weight
        require(not self.enc.training and embedding.device.type == engine.device and embedding.dtype == t.float16
                and tuple(embedding.shape) == (geom.max_source_positions, geom.d_model)
                and positions.device.type == log_mass.device.type == "cpu"
                and positions.dtype == t.long and log_mass.dtype == t.float16
                and positions.shape == log_mass.shape == (rows,) and t.isfinite(log_mass).all()
                and (positions.diff() > 0).all() and positions[0] == 0 and positions[-1] == len(embedding)-1,
                "invalid short encoder positions or bias")
        # Keep these tensors versioned, even if installed inside inference_mode.
        with t.inference_mode(False), t.no_grad():
            self.index = positions.clone().to(embedding.device)
            self.pe = embedding.index_select(0, self.index).unsqueeze(0).contiguous()
            self.short_dft = short_dft
            if short_dft:
                require(all(c.kernel_size == (3,) and c.stride == (stride,) and c.padding == (1,)
                            and c.dilation == (1,) for c, stride in ((self.enc.conv1, 1), (self.enc.conv2, 2))),
                        "unexpected short convolution geometry")
                self.index = convolution_positions(positions).to(embedding.device)
            bias = log_mass.clone().to(embedding.device).view(1, 1, 1, rows)
            self.pse = bias.expand(work.width, self.heads, 1, rows).contiguous()

    def signature(self):
        return _storage((self.index, self.pe, self.pse))

    def npu_fusion_attention(self, q, k, v, heads, layout, **options):
        require(heads == self.heads and layout == "BSH" and 1 <= len(q) <= len(self.pse),
                "unexpected short encoder attention")
        return self.ops.npu_fusion_attention(q, k, v, heads, layout, pse=self.pse[:len(q)],
                                             atten_mask=None, gen_mask_parallel=False, sync=True, **options)

    def encode(self, x):
        if self.short_dft:
            x = x[:, :, :DFT_FRAMES].contiguous()
        gelu = self.t.nn.functional.gelu
        features = gelu(self.enc.conv2(gelu(self.enc.conv1(x)))).transpose(1, 2)
        z = features.index_select(1, self.index) + self.pe
        for layer in self.enc.layers:
            z = layer(z, None, layer_head_mask=None, output_attentions=False)[0]
        return self.enc.layer_norm(z)


class Bank:
    """Each observed width owns one graph, static tensors and a stream until the owner exits."""
    def __init__(self, engine, work, geom, short=None):
        self.engine, self.work, self.geom = engine, work, geom
        self.short = short
        self.signature = self._signature()
        self.owner = get_ident()
        self.original = short.encode if short is not None else engine.run_encoder
        self.slots = {}
        self.busy = self.failed = False

    def _signature(self):
        return _identity(self.engine.enc), self.short.signature() if self.short is not None else None

    def _run(self, x):
        # Exercise the installed attention for every layer during both ordinary
        # validation and capture. Logical user batches are counted only on replay.
        tracker = self.work
        require(tracker.live == x.shape[0] and not tracker.position, "encoder hook state changed")
        result = self.original(x)
        require(tracker.position == self.geom.encoder_layers
                and tuple(result.shape) == (len(x), tracker.spec["rows"], self.geom.d_model)
                and result.device == x.device and result.dtype == x.dtype, "incomplete encoder capture")
        tracker.position = 0
        return result

    def _verify(self, slot, value, reference):
        t = self.engine.torch
        slot.x.copy_(value)
        slot.y.fill_(float("nan"))
        slot.graph.replay()
        self.engine.sync()
        require(t.isfinite(slot.y).all().item() and t.equal(slot.y, reference),
                "encoder replay differs from ordinary fused attention")

    def _build(self, x):
        owner, b = self.engine, len(x)
        t, acc = owner.torch, owner.acc
        # Keep the original conservative reservation for both convolution shapes.
        output = 2 * b * self.geom.max_source_positions * self.geom.d_model
        check_reserve(acc, b, (768 << 20) + 6 * output + 4 * x.numel())
        require(t.isfinite(x).all().item(), "nonfinite encoder capture input")
        slot = SimpleNamespace(graph=acc.NPUGraph(), stream=acc.Stream(), x=x.contiguous().clone())
        # The second input must differ even when the client first sends silence.
        probe = t.full_like(slot.x, .25)
        if t.equal(probe, x):
            probe.fill_(-.25)
        slot.stream.wait_stream(acc.current_stream())
        with acc.stream(slot.stream):
            self._run(slot.x)
            alternate = self._run(probe).clone()
            baseline = self._run(slot.x).clone()
        acc.current_stream().wait_stream(slot.stream)
        owner.sync()
        require(not t.equal(baseline, alternate), "encoder did not distinguish its capture inputs")
        with acc.graph(slot.graph, stream=slot.stream):
            slot.y = self._run(slot.x)
        owner.sync()
        slot.pointers = (slot.x.data_ptr(), slot.y.data_ptr())
        prior = {ptr for old in self.slots.values() for ptr in old.pointers}
        require(len(set(slot.pointers)) == 2 and not prior.intersection(slot.pointers),
                "encoder graph aliases another live input or output")
        self._verify(slot, probe, alternate)
        self._verify(slot, x, baseline)
        require(self.signature == self._signature(), "encoder changed during graph capture")
        self.work.captures[str(b)] += 1
        self.work.checks[str(b)] += 2
        return slot

    def __call__(self, x):
        t, tracker = self.engine.torch, self.work
        require(get_ident() == self.owner and not self.failed and not self.busy,
                "encoder graph unavailable outside its owner")
        require(x.device.type == "npu" and x.dtype == t.float16
                and t.is_inference_mode_enabled() and not t.is_autocast_enabled("npu")
                and 1 <= tracker.live <= tracker.width and tracker.position == 0
                and tuple(x.shape) == (tracker.live, self.geom.num_mel_bins, 3000)
                and not self.engine.enc.training and self._signature() == self.signature,
                "encoder graph owner, inputs or precision changed")
        b = len(x)
        self.busy = True
        try:
            if b not in self.slots:
                self.slots[b] = self._build(x)
            slot = self.slots[b]
            require(x.device == slot.x.device and slot.pointers == (slot.x.data_ptr(), slot.y.data_ptr()),
                    "encoder graph storage moved")
            slot.x.copy_(x)
            slot.graph.replay()
            tracker.replays[str(b)] += 1
            tracker.position = self.geom.encoder_layers
            # A caller retaining this result cannot observe the next input.
            return slot.y.clone()
        except BaseException:
            self.failed = True
            raise
        finally:
            self.busy = False


@contextmanager
def capture(engine, work, geom, short=None):
    from .encoder_attention import GRAPH_MODES, SHORT
    require(engine.device == "npu" and "run_encoder" not in vars(engine)
            and not engine.enc.training and work.spec["mode"] in GRAPH_MODES
            and (short is not None) == (work.spec["mode"] == SHORT),
            "encoder graph requires an unmodified 910B3 owner")
    bank = Bank(engine, work, geom, short)
    engine.run_encoder = bank
    try:
        yield
    finally:
        try:
            engine.sync()
        finally:
            del engine.run_encoder
            bank.failed = True
            bank.slots.clear()
