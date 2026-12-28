"""Whisper encoder attention trials. Each registration owns its views and packed tensors."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, nullcontext
from types import MethodType, SimpleNamespace

from kernels.projection import PackedQKV
from .shape import identity, require
from .short_window import (FRAMES as SHORT_ROWS, REPRESENTATIVES, check_short_window,
                           short_tensors, uses_short_dft)

SHORT = "short-graph"
GRAPH_MODES = ("fused-graph", "packed-graph", SHORT)
ND_MODES = ("fused-nd", "packed-nd", *GRAPH_MODES)
MODES = ("fused", "packed", *ND_MODES, "flash")
FLASH = "torch_npu.npu_fusion_attention"
KERNELS = {"cpu":"torch.scaled_dot_product_attention", "910B3":"torch_npu.npu_fused_infer_attention_score"}


def trial(g, device, mode):
    require(mode in MODES, "invalid encoder attention type")
    why = []
    if device not in KERNELS or mode != "packed" and device != "910B3":
        why.append("unsupported_device")
    if (g.max_source_positions != 1500 or g.enc_head != 64 or g.num_mel_bins not in (80,128)
            or not 1 <= g.encoder_layers <= 32 or not 1 <= g.encoder_attention_heads <= 20
            or g.d_model != 64*g.encoder_attention_heads):
        why.append("unsupported_attention_layout")
    if device == "910B3" and g.family() == "custom":
        why.append("requires_standard_whisper_encoder")
    packed = 6*g.d_model*(g.d_model+1)*g.encoder_layers if mode.startswith("packed") else 0
    layout = dict(format_request="allow_internal_format=False") if mode in ND_MODES else {}
    return dict(**layout, engine="eager", operator="encoder_self_attention", device=device, dtype="float16",
                kernel=FLASH if mode in ("flash", SHORT) else KERNELS.get(device), mode=mode,
                heads=g.encoder_attention_heads, head_size=g.enc_head,
                rows=SHORT_ROWS if mode == SHORT else g.max_source_positions,
                layers=g.encoder_layers, hidden=g.d_model,
                packed_bytes=packed, eligible=not why, blocked_by=why, device_verified=False)


def _check_window(plan, mode):
    require(("short_window" in plan) == (mode == SHORT), "short window and encoder mode must match")
    if mode == SHORT:
        check_short_window(plan)
        if "encoder_trial" in plan:
            spec = plan["encoder_trial"]
            require(spec["rows"] == plan["short_window"]["rows"] and spec["kernel"] == FLASH,
                    "unexpected short encoder operator")


def _trial(plan, g, mode):
    # _check_window has verified the model-specific profile and all cache axes.
    spec = trial(g, plan["device"], mode)
    if mode == SHORT:
        spec["rows"] = plan["short_window"]["rows"]
    return spec


def bind(plan, g, mode):
    _check_window(plan, mode)
    if mode is None:
        return
    spec = _trial(plan, g, mode)
    require(spec["eligible"], "unsupported attention configuration: "+",".join(spec["blocked_by"]))
    require(plan["engine"] == "eager" and plan["dtype"] == "float16"
            and plan["operators"]["attention"] == [spec["heads"],spec["head_size"]]
            and plan["graphs"]["encoder_layers"] == spec["layers"]
            and plan["graphs"]["encoder_output"][1:] == [spec["rows"],spec["hidden"]],
            "encoder candidate requires a matching FP16 eager plan")
    plan["encoder_trial"] = spec
    plan["graph_key"] = identity({k:v for k,v in plan.items() if k!="graph_key"})


def configure_process(plan):
    """Set a graph-compatible layout only for a new, single-model CLI process.

    torch-npu 2.9 can select the uncapturable aclop Conv2D with internal formats.
    The 2.9 config is write-only. Record the request independently of any
    graph execution. Only graph modes require capture, probes and replay.
    """
    spec = plan.get("encoder_trial", {})
    if spec.get("mode") not in ND_MODES:
        return
    require(plan["engine"] == "eager" and plan["device"] == "910B3"
            and spec.get("format_request") == "allow_internal_format=False",
            "unexpected encoder format request")
    import torch
    import torch_npu
    _request_nd(torch.npu)


def _request_nd(npu):
    cfg = npu.config
    # Python 3.11 gives SimpleNamespace a distinct generic setter. Neither
    # that nor object's setter proves a backend actually consumes this flag.
    require(type(cfg).__setattr__ not in (object.__setattr__, SimpleNamespace.__setattr__) or
            callable(getattr(getattr(type(cfg),"allow_internal_format",None),"__set__",None)),
            "no NPU internal format setter")
    cfg.allow_internal_format = False


# Process-wide, write-only torch_npu option. Never flip it back on close.
# Ownership is serialized by the runtime loader lock, including ordinary SDK owners.
_sdk_layout = None


def claim_sdk_layout(plan, layout):
    """Claim one SDK policy before device setup. Do not infer a readback from a setter."""
    global _sdk_layout
    requested = layout if layout is not None else "unchanged"
    require(plan["device"] == "910B3" and plan["engine"] == "eager"
            and (layout is None or (layout == "nd" and plan["dtype"] == "float16"))
            and "encoder_trial" not in plan and "sdk_npu_layout" not in plan,
            "invalid SDK NPU layout")
    require(_sdk_layout in (None, requested), "use a new process to change the SDK NPU layout")
    if layout is not None:
        if _sdk_layout is None:
            import torch
            import torch_npu
            require(torch.npu.is_initialized() is False,
                    "npu_layout='nd' requires a fresh process before NPU initialization")
            # A failing setter may already have changed part of the process state.
            _sdk_layout = "failed"
            _request_nd(torch.npu)
        plan["sdk_npu_layout"] = dict(layout="nd", format_request="allow_internal_format=False")
        plan["graph_key"] = identity({k:v for k,v in plan.items() if k != "graph_key"})
    _sdk_layout = requested


class Work:
    def __init__(self,spec,width):
        self.spec = spec
        self.width = width
        self.position = 0
        self.batches = Counter()
        self.captures = Counter()
        self.checks = Counter()
        self.replays = Counter()
        self.live = 0
        self.nbytes = 0

    def start(self,width):
        require(0 < width <= self.width and self.live == self.position == 0,
                "overlapping encoder invocations")
        self.live = width

    def finish(self):
        require(self.live and self.position == self.spec["layers"],"encoder attention path was bypassed")
        self.batches[str(self.live)] += 1
        self.position = self.live = 0

    def mark_warm(self):
        require(self.live == self.position == 0 and
                self.batches == {str(i): 1 for i in range(1,self.width+1)},
                "incomplete encoder warmup")
        proof = self.evidence()
        self.batches.clear()
        self.captures.clear()
        self.checks.clear()
        self.replays.clear()
        return proof

    def evidence(self):
        capture = {}
        if self.spec["mode"] in ND_MODES:
            capture["format_request"] = self.spec["format_request"]
        if self.spec["mode"] in GRAPH_MODES:
            capture["graph"] = dict(captures=dict(self.captures),
                                    checks=dict(self.checks), replays=dict(self.replays))
        return dict(**capture, kernel=self.spec["kernel"], mode=self.spec["mode"], layers=self.spec["layers"],
                    packed_bytes=self.nbytes, batches=dict(self.batches),
                    calls=sum(self.batches.values())*self.spec["layers"],
                    physical_rows=sum(int(w)*n for w,n in self.batches.items()))


def validate_work(plan,summary):
    spec = plan.get("encoder_trial")
    _check_window(plan, spec["mode"] if spec else None)
    if spec is None:
        require("encoder_work" not in summary,"unplanned encoder trial")
        return
    width = plan["batch_size"]
    if "warmup" in summary:
        warmup = summary["warmup"]
        require("online_warmup" in plan and type(warmup) is dict and "warmup" not in warmup
                and warmup.get("physical_widths") == {str(i):1 for i in range(1,width+1)},
                "unexpected encoder warmup")
        validate_work(plan,warmup)
    work = Work(spec,width)
    work.nbytes = spec["packed_bytes"]
    for key,n in summary["physical_widths"].items():
        require(key in map(str,range(1,width+1)) and type(n) is int and n>0,"wrong encoder work width")
        work.batches[key] = n
        if spec["mode"] in GRAPH_MODES:
            work.replays[key] = n
            # The warmup itself has no nested warmup record. All physical
            # widths already own a validated graph in a warmed live owner.
            if "warmup" not in summary:
                work.captures[key] = 1
                work.checks[key] = 2
    require(plan["encoder_attention"] == spec["kernel"] and spec["eligible"] is True
            and summary["calls"] == work.evidence()["physical_rows"]
            and identity(summary.get("encoder_work")) == identity(work.evidence()),
            "encoder trial execution did not match plan")


@contextmanager
def install(plan,engine,geometry, *, scoped=False):
    """Patch only this process-local encoder. Always release on errors or normal stop."""
    spec = plan.get("encoder_trial")
    _check_window(plan, spec["mode"] if spec else None)
    if spec is None:
        yield None
        return
    require(spec == _trial(plan, geometry, spec["mode"]) and spec["eligible"]
            and plan["engine"] == "eager" and plan["encoder_attention"] == spec["kernel"]
            and type(plan["batch_size"]) is int and 1 <= plan["batch_size"] <= 32, "invalid attention plan")
    torch = engine.torch
    device = "cpu" if plan["device"] == "cpu" else "npu"
    require(engine.device == device and engine.dtype == torch.float16,"wrong attention placement")
    if device == "npu":
        import torch_npu as ops
        kernel = "npu_fusion_attention" if spec["kernel"] == FLASH else "npu_fused_infer_attention_score"
        require(callable(getattr(ops,kernel,None)),"missing "+kernel+" operator")
    else:
        ops = None
    # Backend setup adds the verified fullserve157 installation to the module search path.
    from attention175 import implementation
    heads,head = spec["heads"],spec["head_size"]
    modules = [block.self_attn for block in engine.enc.layers]
    require(len(modules)==len(set(modules))==spec["layers"]
            and all(not m.is_causal and not m.training and not m.is_decoder and "forward" not in vars(m)
                    and m.num_heads==heads and m.head_dim==head and m.scaling==head**-0.5 for m in modules),
            "expected independent unmasked encoder modules")
    tracker = Work(spec,plan["batch_size"])
    tile = SimpleNamespace(rows=spec["rows"],heads=heads,head_size=head,hidden=spec["hidden"])

    short = None
    if spec["mode"] == SHORT:
        from .encoder_graph import ShortEncoder
        short = ShortEncoder(engine, tracker, geometry, ops, *short_tensors(torch, plan),
                             short_dft=uses_short_dft(plan))
        # Use the same FA scaling, projections and mask restrictions as the
        # full-window owner. Only the key bias and encoder positions differ.
        ops = short

    def hook(index,mod):
        project = None
        if spec["mode"].startswith("packed"):
            project = PackedQKV(mod,torch,spec["hidden"],device)
            tracker.nbytes += project.nbytes
        route = "S" if device=="cpu" else "FA" if spec["kernel"]==FLASH else "B"
        invoke = implementation(route,ops,torch,tile=tile,
                                widths=range(1,tracker.width+1),projection=project)
        def call(m,hidden_states,*args,**kwargs):
            require(tracker.live == hidden_states.shape[0] and tracker.position == index
                    and hidden_states.device.type == device, "unexpected attention layer, batch or device")
            result = invoke(m,hidden_states,*args,**kwargs)
            tracker.position += 1
            return result
        return MethodType(call,mod)
    @contextmanager
    def hooks():
        active = []
        try:
            for index, mod in enumerate(modules):
                require("forward" not in vars(mod), "encoder already has an attention override")
                mod.forward = hook(index, mod)
                active.append(mod)
            yield
        finally:
            for mod in active:
                del mod.forward

    if scoped:
        # Bank validates the untouched owner before and after capture. Only
        # its warmup and capture calls need Python hooks, under the SDK gate.
        require(short is not None, "scoped attention requires short-graph")
        original = short.encode

        def encode(x):
            with hooks():
                return original(x)

        short.encode = encode
    try:
        with nullcontext() if scoped else hooks():
            require(tracker.nbytes == spec["packed_bytes"],"wrong packed projection size")
            engine.sync()
            if spec["mode"] in GRAPH_MODES:
                from .encoder_graph import capture
                with capture(engine, tracker, geometry, short):
                    yield tracker
            else:
                yield tracker
    finally:
        if scoped:
            del short.encode


def fit_short_positions(engine, pcm, geometry, *, representatives=REPRESENTATIVES):
    """Observe every full-window encoder layer once. No hooks survive calibration."""
    from contextlib import ExitStack
    from . import acoustic
    # Teacher uses the full 1500 positions and every encoder layer, with the
    # independent 3000-frame frontend. Hooks never survive into graph capture.
    import torch_npu
    from _full157.whisper_backend import cpu_features
    from attention175 import implementation
    t=engine.torch
    layers=engine.enc.layers
    heads=geometry.encoder_attention_heads
    sketch=acoustic.PositionFit(t, heads, len(layers), samples=4, representatives=representatives)
    tile=SimpleNamespace(rows=1500, heads=heads, head_size=64, hidden=64*heads)
    packet={}

    def remember(index, name):
        def save(module, inputs, result):
            packet[index,name]=result.detach()
        return save

    def observe(index):
        def capture(module, inputs):
            sketch.record(index, *[packet.pop((index, k)) for k in 'qkv'], inputs[0])
        return capture

    with t.inference_mode(), ExitStack() as stack:
        require(not engine.fe.short_dft and len(pcm)==4, 'calibration requires four full-window inputs')
        x=cpu_features(engine.fe, engine.np, pcm).input_features.to(engine.device, dtype=engine.dtype)
        for i, layer in enumerate(layers):
            block=layer.self_attn
            require('forward' not in vars(block), 'unexpected attention owner')
            for k in 'qkv':
                stack.callback(getattr(block,k+'_proj').register_forward_hook(remember(i,k)).remove)
            stack.callback(block.out_proj.register_forward_pre_hook(observe(i)).remove)
            invoke=implementation('B', torch_npu, t, tile=tile, widths=(4,))
            block.forward=MethodType(invoke,block)
            stack.callback(delattr,block,'forward')
        hidden=engine.run_encoder(x)
        engine.sync()
        require(not packet and hidden.shape==(4,1500,64*heads) and t.isfinite(hidden).all().item(),
                'teacher encoder incomplete')
    return sketch.solve()
