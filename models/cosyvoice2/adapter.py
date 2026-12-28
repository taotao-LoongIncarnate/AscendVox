"""Registry boundary. Planning is cheap and never imports PyTorch."""
from dataclasses import dataclass
from typing import Any

from core.contract import Candidate, Need
from core.runtime import Unsupported
from kernels import Catalog, Kernel

from . import FAMILY, ROUTES
from .limits import flow_widths


@dataclass(frozen=True)
class Synthesis:
    text: Any
    prompt: Any
    mode: str
    seed: int
    speed: float = 1.0
    instruction: tuple[int, ...] = ()
    text_frontend: bool = True
    source: tuple[int, ...] = ()
    text_language: str = "auto"


def catalog(device, precision, max_batch, fused, *, graph=False, flow_graphs=False, w8a8=False,
            flow_batch_size=1, flow_graph_precision="fp32", flow_encoder_graph=False, fast_decode=False,
            hift_graphs=False, prefill_graphs=False, hift_widths=()):
    widths = tuple(range(1, max_batch + 1))
    entries = [Kernel("cv2.gqa", "torch.grouped_kv", device, precision, (14, 2, 64), widths),
               Kernel("cv2.flow", "torch.cfm_cfg", device, precision, (80, 256, 8, 64), (1,)),
               Kernel("cv2.hift", "torch.real_dft", device, precision, (16, 4),
                      tuple(range(1, flow_batch_size + 1)))]
    if fused:
        entries.extend((Kernel("cv2.rms_norm", "torch_npu.npu_rms_norm", device, precision, (896,), widths),
                        Kernel("cv2.swiglu", "torch_npu.npu_swiglu", device, precision, (4864,), widths)))
    if graph:
        entries.append(Kernel("cv2.decode", "torch_npu.NPUGraph", device, precision, (24, 2, 64), widths))
        if fast_decode:
            entries.extend((Kernel("cv2.rope", "torch_npu.npu_rotary_mul", device, precision, (16, 64), widths),
                            Kernel("cv2.decode_attention", "torch_npu.npu_fused_infer_attention_score",
                                   device, precision, (14, 2, 64), widths),
                            Kernel("cv2.add_norm", "torch_npu.npu_add_rms_norm", device, precision, (896,), widths)))
    if prefill_graphs:
        entries.append(Kernel("cv2.prefill", "torch_npu.NPUGraph.npu_fusion_attention",
                              device, precision, (14, 2, 64), (1,)))
    if hift_graphs:
        entries.append(Kernel("cv2.hift_graph", "torch_npu.NPUGraph.hift.fp32", device, precision,
                              (16, 4, 480), hift_widths or tuple(sorted({1, flow_batch_size}))))
    if flow_graphs:
        acoustic = flow_widths(flow_batch_size, flow_graph_precision, fast_decode)
        entries.append(Kernel("cv2.cfm_step", "torch_npu.NPUGraph.cfm." + flow_graph_precision,
                              device, precision, (2, 80, 256, 8, 64), acoustic))
        if flow_encoder_graph:
            entries.append(Kernel("cv2.flow_encoder", "torch_npu.NPUGraph.encoder.fp32",
                                  device, precision, (512, 8, 64, 80), acoustic))
        if flow_graph_precision == "fp16":
            entries.append(Kernel("cv2.cfm_attention", "torch_npu.npu_fused_infer_attention_score",
                                  device, precision, (8, 64), acoustic))
    if w8a8:
        entries.extend((Kernel("cv2.dynamic_quant", "torch_npu.npu_dynamic_quant", device, precision,
                               (896, 4864), widths),
                        Kernel("cv2.quant_matmul", "torch_npu.npu_quant_matmul", device, precision,
                               (896, 4864), widths)))
    return Catalog(entries)


class CosyVoice2Adapter:
    family = FAMILY
    capabilities = {"online": ("graph", "fused", "eager"), "offline": ("graph", "fused", "eager")}

    routes = ROUTES

    @staticmethod
    def task_for(request, payload):
        if not isinstance(payload, Synthesis):
            raise ValueError("expected CosyVoice 2 synthesis request")
        task = "voice_conversion" if payload.mode == "vc" else "synthesize"
        return task, "stream" if request.operation == "online" else "single"

    def __init__(self, model, engine, *, offline_only=False):
        if model.family != FAMILY:
            raise ValueError("wrong model family")
        self.model = model
        self.engine = engine
        self.offline_only = offline_only

    def candidates(self, request, payload):
        if request.model != self.model or self.engine.model != self.model:
            raise Unsupported("model does not match loaded CosyVoice 2 instance")
        if not isinstance(payload, Synthesis):
            raise ValueError("expected CosyVoice 2 synthesis request")
        if self.offline_only and (request.operation != "offline"
                                  or (not payload.source and not isinstance(payload.text, str))):
            raise Unsupported("offline_pipeline requires stream=False and complete input")
        if request.width != self.engine.max_batch:
            raise Unsupported("wrong decoder batch capacity")
        needs = (Need("cv2.gqa", (14, 2, 64), request.width),
                 Need("cv2.flow", (80, 256, 8, 64), 1),
                 Need("cv2.hift", (16, 4), getattr(self.engine, "flow_batch_size", 1)))
        if getattr(self.engine, "w8a8", False):
            needs += (Need("cv2.dynamic_quant", (896, 4864), request.width),
                      Need("cv2.quant_matmul", (896, 4864), request.width))
        extra = (Need("cv2.rms_norm", (896,), request.width), Need("cv2.swiglu", (4864,), request.width))
        decode = (Need("cv2.decode", (24, 2, 64), request.width),)
        if getattr(self.engine, "fast_decode", False):
            decode += (Need("cv2.rope", (16, 64), request.width),
                       Need("cv2.decode_attention", (14, 2, 64), request.width),
                       Need("cv2.add_norm", (896,), request.width))
        if getattr(self.engine, "prefill_lengths", ()):
            decode += (Need("cv2.prefill", (14, 2, 64), 1),)
        if getattr(self.engine, "hift_graphs", ()):
            sizes = sorted({b for b, _ in self.engine.hift_graphs})
            decode += tuple(Need("cv2.hift_graph", (16, 4, 480), width) for width in sizes)
        if getattr(self.engine, "flow_graphs", ()):
            width = self.engine.flow_batch_size
            decode += (Need("cv2.cfm_step", (2, 80, 256, 8, 64), width),)
            if getattr(self.engine, "flow_encoder_graph", False):
                decode += (Need("cv2.flow_encoder", (512, 8, 64, 80), width),)
            if self.engine.flow_graph_precision == "fp16":
                decode += (Need("cv2.cfm_attention", (8, 64), width),)
        return tuple(Candidate(name, ops, () if name == self.engine.profile else (self.engine.reason,))
                     for name, ops in (("graph", needs + extra + decode),
                                       ("fused", needs + extra), ("eager", needs)))

    def invoke(self, plan, payload):
        if plan.profile != self.engine.profile or plan.request.model != self.engine.model:
            raise Unsupported("loaded executor or identity changed")
        return self.engine.run(payload, stream=plan.request.operation == "online")
