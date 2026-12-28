"""Fixed-size single-step flow graphs with explicit padding and guidance.

The solver takes one prepared condition per row, trimmed to its true length.
The estimator uses left-padded causal convolutions and per-time-step norms,
so masking future keys in every attention is sufficient for a valid prefix.
"""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from core.batching.streams import check_cancelled
from .decode_graph import CAPTURE
from .flow import FlowAttention, multistep_update
from .flow_prefix import History, step_size
from .limits import frame_buckets, graph_options


class MatrixConv(nn.Module):
    """Graphable non-strided one-dimensional convolution without an ACL-conv call."""
    def __init__(self, conv):
        super().__init__()
        if (conv.stride != (1,) or conv.dilation != (1,) or conv.padding != (0,)
                or conv.groups != 1 or conv.kernel_size not in ((1,), (3,), (4,), (5,)) or conv.bias is None):
            raise ValueError("unexpected acoustic convolution")
        self.kernel = conv.kernel_size[0]
        weight = conv.weight.detach().transpose(1, 2).reshape(conv.out_channels, -1)
        self.register_buffer("weight", weight.contiguous())
        self.register_buffer("bias", conv.bias.detach())

    def _project(self, z):
        if self.kernel > 1:
            n = z.shape[1] + 1 - self.kernel
            z = torch.cat([z[:, i:i+n] for i in range(self.kernel)], -1)
        return F.linear(z, self.weight, self.bias)

    def forward(self, x):
        return self._project(x.transpose(1, 2)).transpose(1, 2).contiguous()

    def frames_first(self, x):
        """CFM only. Inputs are [batch, frames, channels] without left padding."""
        if self.kernel == 1:
            # The original strided linear rounds the matrix product before
            # adding bias. Contiguous inputs would otherwise fuse the bias.
            return F.linear(x, self.weight) + self.bias
        if self.kernel != 3:
            raise ValueError("expected a causal CFM projection")
        return self._project(F.pad(x, (0, 0, 2, 0)))


def _attention(q, k, v, mask):
    # FP32 SDPA can fork an unjoined auxiliary stream during capture.
    scores = (q @ k.transpose(-2, -1)).masked_fill(~mask, -torch.inf)
    return (scores * 0.125).softmax(-1) @ v


def _infer_attention(q, k, v, forbidden):
    import torch_npu
    # Keep the head dimension packed throughout this path. Each projection
    # then needs just a contiguous slice, without any head/sequence transpose.
    return torch_npu.npu_fused_infer_attention_score(
        q.contiguous(), k.contiguous(), v.contiguous(), num_heads=8, input_layout="BSH",
        atten_mask=forbidden, scale=0.125)[0]


def graph_estimator(flow, precision="fp32"):
    """Keep the variable-length FP32 estimator intact for out-of-range inputs."""
    if precision not in ("fp32", "fp16"):
        raise ValueError("invalid flow graph precision")
    estimator = deepcopy(flow.estimator)
    estimator.frames_first = precision == "fp16"
    for name, layer in list(estimator.named_modules()):
        if isinstance(layer, nn.Conv1d):
            estimator.set_submodule(name, MatrixConv(layer))
        elif isinstance(layer, FlowAttention):
            if precision == "fp16":
                layer.packed_attention = _infer_attention
            else:
                layer.attention = _attention
    return estimator.eval().to(dtype=torch.float16 if precision == "fp16" else torch.float32)


class FlowGraph:
    """A reusable batch of CFG pairs. Single writer under the engine's vocoder lock."""
    def __init__(self, flow, extent, *, compute=None, width=1, precision="fp32", encoder=None,
                 prefix_frames=0):
        graph_options([extent], width, precision)
        self.width = width
        self.encoder_graph = None
        if encoder is not None:
            from .encoder_graph import EncoderGraph
            self.encoder_graph = EncoderGraph(flow, encoder, extent, width)
        self.half = precision == "fp16"
        if self.half and compute is None:
            raise ValueError("fp16 requires the inference attention estimator")
        self.dtype = torch.float16 if self.half else flow.noise.dtype
        self.extent = extent
        self.estimator = flow.estimator
        self.compute = compute if compute is not None else self.estimator
        self.times = flow.times
        self.deltas = flow.noise.new_tensor(flow.deltas).unbind()
        self.time = torch.zeros_like(flow.times[0], dtype=self.dtype)
        multistep = getattr(flow, "multistep", False)
        self.dt = flow.noise.new_zeros(3 if multistep else 1)
        if prefix_frames and (not 0 < prefix_frames < extent or prefix_frames % (2 * flow.chunk_size)):
            raise ValueError("invalid graph prefix length")
        self.prefix_frames = prefix_frames
        self.history = (flow.noise.new_zeros((2 * width, step_size(prefix_frames)), dtype=self.dtype)
                        if prefix_frames else None)
        queries = extent - prefix_frames
        self.x = flow.noise.new_zeros((width, 80, queries))
        self.velocity = torch.zeros_like(self.x) if multistep else None
        self.context = flow.noise.new_zeros((2 * width, 240, queries), dtype=self.dtype)
        shape = (queries, extent) if width == 1 and not self.half else (2 * width, 1, queries, extent)
        self.mask = torch.ones(shape, dtype=torch.bool, device=flow.noise.device)
        self.first_unguided = getattr(flow, "first_unguided", False)
        self.origin = torch.zeros_like(self.x) if getattr(flow, "midpoint", False) else None
        self.graph = self.first_graph = None
        self.closed = False

    def _step(self, single=False):
        # Conditional and unconditional rows occupy separate halves of the
        # batch. The first FSU evaluation needs only the first half.
        inputs = (self.x if single else torch.cat((self.x, self.x))).to(self.dtype)
        context = self.context[:self.width] if single else self.context
        valid = self.mask[:self.width] if single and self.mask.ndim == 4 else self.mask
        # Ascend inference attention masks forbidden keys, SDPA masks visible ones.
        mask = ~valid if self.half else valid
        if self.history is None:
            output = self.compute(inputs, context, self.time, mask).float()
        else:
            data = self.history[:self.width] if single else self.history
            previous = History(self.prefix_frames, data)
            output = self.compute(inputs, context, self.time, mask, history=previous).float()
        if single:
            self.x.add_(self.dt * output)
        elif self.velocity is not None:
            updated, velocity = multistep_update(self.x, output, self.dt.split(1), self.velocity)
            self.x.copy_(updated)
            self.velocity.copy_(velocity)
        else:
            positive, negative = output.chunk(2)
            delta = self.dt * (1.7 * positive - 0.7 * negative)
            if self.origin is None:
                self.x.add_(delta)
            else:
                self.x.copy_(self.origin + delta)

    @torch.inference_mode()
    def capture(self, stream):
        if self.graph is not None or self.closed or self.x.device.type != "npu":
            raise ValueError("invalid flow graph capture")
        if self.encoder_graph is not None:
            self.encoder_graph.capture(stream)
        with CAPTURE, torch.npu.stream(stream):
            for single in ((True, False) if self.first_unguided else (False,)):
                graph = self._capture_step(stream, single)
                if single:
                    self.first_graph = graph
                else:
                    self.graph = graph

    def _capture_step(self, stream, single):
        self._step(single)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            self._step(single)
        index = 1 if self.velocity is not None or (self.first_unguided and not single) else 0
        self.time.copy_(self.times[index])
        self.dt.copy_(self.deltas[index])
        self.mask[..., -1].fill_(False)
        if self.width > 1:
            self.mask[1::2, :, :, -4:].fill_(False)
        # Exercise both CFG halves with distinct, non-zero conditions.
        lanes = torch.linspace(-.2, .2, 2 * self.width)[:, None, None]
        self.context.copy_(lanes.to(self.context).expand_as(self.context))
        if self.history is not None:
            self.history.copy_(lanes[..., 0].to(self.history).expand_as(self.history))
        if self.origin is not None:
            self.origin.fill_(0.25)
        self.x.fill_(0.1)
        if self.velocity is not None:
            self.velocity.fill_(-.15)
        graph.replay()
        actual = self.x.cpu()
        self.x.fill_(0.1)
        if self.velocity is not None:
            self.velocity.fill_(-.15)
        self._step(single)
        expected = self.x.cpu()
        if not torch.isfinite(actual).all() or not torch.equal(actual, expected):
            graph.reset()
            raise RuntimeError("flow graph replay verification failed")
        return graph

    def solve(self, flow, x, context, mask):
        return self.solve_many(flow, [(x, context, mask)])[0]

    def solve_many(self, flow, rows, *, prefixes=None):
        if (self.closed or self.estimator is not flow.estimator or self.times is not flow.times
                or not 1 <= len(rows) <= self.width):
            raise ValueError("incompatible flow graph binding")
        if self.x.device.type == "npu" and self.graph is None:
            raise RuntimeError("flow graph not captured")
        cut = self.prefix_frames
        if cut:
            shape = (len(self.times), 2, self.history.shape[1])
            if (not prefixes or len(prefixes) != len(rows)
                    or any(p.shape != shape or p.dtype != self.dtype for p in prefixes)):
                raise ValueError("incompatible graph prompt cache")
            if len(rows) < self.width:
                self.history.zero_()
        elif prefixes is not None:
            raise ValueError("ordinary flow graph does not take a prefix")
        self.context.zero_()
        self.x.zero_()
        # Unused lanes see all-zero inputs and at least one visible key.
        self.mask.fill_(True)
        for i, (x, context, mask) in enumerate(rows):
            n = x.shape[-1]
            if (x.shape != (1, 80, n) or not 1 <= n <= self.extent
                    or context.shape != (2, 240, n) or (mask is not None and mask.shape != (n, n))):
                raise ValueError("incompatible flow graph input")
            # cat(x, x) orders all conditional rows before all unconditional ones.
            if cut and (mask is None or n <= cut):
                raise ValueError("prompt replay requires a non-final suffix")
            self.context[i::self.width, :, :n-cut].copy_(context[..., cut:])
            self.x[i:i+1, :, :n-cut].copy_(x[..., cut:])
            valid = self.mask if self.mask.ndim == 2 else self.mask[i::self.width, 0]
            if mask is not None:
                valid[..., :n-cut, :n].copy_(mask[..., cut:, :])
            if n != self.extent:
                valid[..., n:].fill_(False)
        if self.origin is not None:
            self.origin.copy_(self.x)
        if self.velocity is not None:
            self.velocity.zero_()
        for step, (time, delta) in enumerate(zip(self.times, self.deltas, strict=True)):
            check_cancelled()
            if cut:
                for i, prefix in enumerate(prefixes):
                    self.history[i::self.width].copy_(prefix[step])
            self.time.copy_(time)
            self.dt.copy_(delta)
            single = self.first_unguided and step == 0
            if self.graph is None:
                self._step(single)
            elif single:
                self.first_graph.replay()
            else:
                self.graph.replay()
        # Downstream clients may keep the previous chunk for the cross-fade.
        return [self.x[i:i+1, :, :x.shape[-1]-cut].clone() for i, (x, _, _) in enumerate(rows)]

    def close(self):
        self.closed = True
        if self.encoder_graph is not None:
            self.encoder_graph.close()
        if self.first_graph is not None:
            self.first_graph.reset()
            self.first_graph = None
        if self.graph is not None:
            self.graph.reset()
            self.graph = None
