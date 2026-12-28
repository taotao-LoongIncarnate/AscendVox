"""Runtime contracts for a specific loaded FastConformer, never a global model."""
from dataclasses import dataclass

from core.contract import Candidate, Need
from core.runtime import Unsupported
from kernels import Catalog, Kernel

from . import routes


@dataclass(frozen=True)
class Batch:
    audio: tuple
    language: str | tuple | list | None = None
    source_lang: str | tuple | list | None = None
    target_lang: str | tuple | list | None = None
    pnc: bool | tuple | list | None = None
    max_new_tokens: int | None = None
    frame_multiple: int | None = None

    def column(self, value):
        if isinstance(value, (list, tuple)):
            if len(value) != len(self.audio):
                raise ValueError("expected one setting per recording")
            return value
        return (value,) * len(self.audio)

    def validate(self):
        for setting in (self.language, self.source_lang, self.target_lang, self.pnc):
            if isinstance(setting, (list, tuple)):
                self.column(setting)

    def select(self, group, frame_multiple=None):
        def subset(value):
            if isinstance(value, (list, tuple)):
                return tuple(value[i] for i in group)
            return value
        return Batch(subset(self.audio), subset(self.language), subset(self.source_lang),
                     subset(self.target_lang), subset(self.pnc), self.max_new_tokens, frame_multiple)

    def task(self):
        pairs = zip(self.column(self.source_lang), self.column(self.target_lang), strict=True)
        return "translate" if any(t is not None and s != t for s, t in pairs) else "transcribe"


def catalog(ref, layout, max_batch, graph, depthwise=False, decision=False, dft=False, gate=False,
            decision_input=False, causal_depthwise=False, fuse_norm=False, fusion_attention=False):
    widths = tuple(range(1, max_batch + 1))
    entries = [Kernel("fastconformer.encoder", "torch.rel_pos", ref.device, ref.precision, layout, widths)]
    if graph:
        entries.append(Kernel("fastconformer.graph", "torch_npu.NPUGraph", ref.device, ref.precision,
                              layout, widths))
    if depthwise:
        entries.append(Kernel("depthwise.silu", "ascendc.dw9", ref.device, ref.precision,
                              layout, widths))
    if causal_depthwise:
        entries.append(Kernel("depthwise.causal", "ascendc.causal9", ref.device, ref.precision,
                              layout, widths))
    if decision:
        entries.append(Kernel("transducer.gather", "ascendc.gather_joint", ref.device, ref.precision,
                              layout, widths))
        chosen = "ascendc.decision_input" if decision_input else "ascendc.decision"
        entries.append(Kernel("transducer.greedy", chosen, ref.device, ref.precision,
                              layout, widths))
    if gate:
        entries.append(Kernel("transducer.gate", "ascendc.lstm_gate", ref.device, ref.precision, layout, widths))
    if dft:
        entries.append(Kernel("features.dft", "torch.real_dft_fp32", ref.device, ref.precision, layout, widths))
    if fuse_norm:
        entries.append(Kernel("residual.norm", "torch_npu.npu_add_layer_norm", ref.device, ref.precision,
                              layout, widths))
    if fusion_attention:
        entries.append(Kernel("attention.relative", "torch_npu.npu_fusion_attention", ref.device, ref.precision,
                              layout, widths))
    return Catalog(entries)


class Adapter:
    def __init__(self, engine):
        self.engine = engine
        self.family = engine.ref.family
        self.routes = routes(self.family)
        self.capabilities = {op: ("graph", "packed", "eager") for op in self.routes.values()}

    def task_for(self, request, payload):
        if request.operation == "online":
            return "transcribe", "stream"
        if not isinstance(payload, Batch) or not payload.audio or len(payload.audio) != request.width:
            raise Unsupported("expected one nonempty audio batch at the requested width")
        if request.operation == "transcribe" and request.width != 1:
            raise Unsupported("single transcription accepts one recording")
        return payload.task(), "single" if request.operation == "transcribe" else "batch"

    def candidates(self, request, payload):
        engine = self.engine
        if engine.closed or request.model != engine.ref:
            raise Unsupported("closed session or mismatched FastConformer identity")
        if request.operation == "online":
            if request.width != 1 or payload is not None:
                raise Unsupported("open an independent stream without a prefilled payload")
        else:
            engine.options(payload)
        need = Need("fastconformer.encoder", engine.layout, request.width)
        needs = (need,)
        if engine.matrix is not None:
            if request.operation == "online":
                raise Unsupported("the offline DFT cannot replace incremental feature history")
            needs += (Need("features.dft", engine.layout, request.width),)
        if engine.profile == "eager":
            return (Candidate("eager", needs),)
        if engine.fuse_norm:
            needs += (Need("residual.norm", engine.layout, request.width),)
        if engine.fusion_attention:
            needs += (Need("attention.relative", engine.layout, request.width),)
        if engine.depthwise:
            needs += (Need("depthwise.silu", engine.layout, request.width),)
        if engine.causal_depthwise:
            needs += (Need("depthwise.causal", engine.layout, request.width),)
        if engine.decision:
            needs += (Need("transducer.gather", engine.layout, request.width),)
            needs += (Need("transducer.greedy", engine.layout, request.width),)
        if engine.gate:
            needs += (Need("transducer.gate", engine.layout, request.width),)
        reason = ()
        if not engine.graph_capable:
            reason = ("a graph-capable torch-npu installation is required",)
        elif engine.profile == "packed":
            reason = ("packed execution selected at open",)
        elif engine.disabled:
            reason = (engine.disabled,)
        graph = Need("fastconformer.graph", engine.layout, request.width)
        return (Candidate("graph", (*needs, graph), reason), Candidate("packed", needs))

    def invoke(self, plan, payload):
        if plan.request.operation == "online":
            return self.engine.stream(plan)
        return self.engine.infer(plan, payload)
