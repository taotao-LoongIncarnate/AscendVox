"""Fixed-width 25 Hz acoustic encoder with independent chunk and end masks.

Unlike the causal solver, this encoder has a three-token lookahead convolution.
Each lane declares the last real embedding separately from its last committed
token. Right padding never supplies a learned embedding to the convolution.
"""
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from core.batching.streams import check_cancelled
from .decode_graph import CAPTURE
from .flow import chunk_mask
from .flow_graph import MatrixConv, graph_options


class _Positions(nn.Module):
    """The linear relative-position projection is independent of text and time."""
    def __init__(self, project, table):
        super().__init__()
        self.register_buffer("table", project(table).detach().contiguous(), persistent=False)

    def forward(self, positions):
        offset = (len(self.table) - len(positions)) // 2
        if offset < 0:
            raise ValueError("relative positions outside encoder graph")
        return self.table[offset:offset + len(positions)]


@dataclass(frozen=True)
class _Weights:
    owner: nn.Module
    encoder: nn.Module
    frames: int


@torch.no_grad()
def graph_encoder(flow, max_frames):
    """Build once on the target device. All buckets share these read-only weights."""
    graph_options([max_frames], 1, "fp32")
    enc = deepcopy(flow.encoder).eval()
    middle = enc.relative.shape[0] // 2
    if max_frames > middle + 1 or enc.relative.dtype != torch.float32:
        raise ValueError("encoder graph requires an adequate FP32 position table")
    table = enc.relative[middle+1-max_frames:middle+max_frames]
    for name, layer in list(enc.named_modules()):
        if isinstance(layer, nn.Conv1d):
            enc.set_submodule(name, MatrixConv(layer))
        elif name.endswith(".pos") and isinstance(layer, nn.Linear):
            enc.set_submodule(name, _Positions(layer, table))
    return _Weights(flow.encoder, enc, max_frames)


class EncoderGraph:
    """One exclusively owned fixed-address encoder slot per acoustic graph."""
    def __init__(self, flow, weights, extent, width):
        graph_options([extent], width, "fp32")
        if not isinstance(weights, _Weights) or weights.owner is not flow.encoder or extent > weights.frames:
            raise ValueError("wrong encoder graph weights")
        self.weights = weights
        self.width = width
        # A genuine prefix always has an even number of output frames.
        self.length = extent // 2
        self.chunk = flow.chunk_size
        d = weights.encoder.relative.device
        self.inputs = torch.zeros((width, self.length + 3), dtype=torch.int32, device=d)
        self.valid = torch.ones((*self.inputs.shape, 1), dtype=torch.bool, device=d)
        sizes = (self.length, self.length * 2)
        self.masks = [torch.ones((width, 1, n, n), dtype=torch.bool, device=d) for n in sizes]
        self.chunks = [chunk_mask(n, self.chunk * (i + 1), d) for i, n in enumerate(sizes)]
        self.graph = self.output = None
        self.closed = False

    def _run(self):
        return self.weights.encoder(self.inputs, True, self.chunk, valid=self.valid, masks=self.masks)[0]

    @torch.inference_mode()
    def capture(self, stream):
        if self.closed or self.graph is not None or self.inputs.device.type != "npu":
            raise ValueError("invalid encoder graph capture")
        with CAPTURE, torch.npu.stream(stream):
            self._run()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                output = self._run()
            # Validate a different set of tokens and a mixture of full and
            # partial prefixes. Tests against an independent encoder run outside
            # startup, including padding-invariance and reordered voice checks.
            self.inputs.fill_(1)
            self.valid[::2, -3:].zero_()
            for i, mask in enumerate(self.masks):
                mask[::2, :, :, -(i + 1):].fill_(False)
                if self.width > 1 and self.chunks[i] is not None:
                    mask[1::2, 0].copy_(self.chunks[i])
            graph.replay()
            actual = output.cpu()
            reference = self._run().cpu()
            if not torch.isfinite(actual).all() or not torch.equal(actual, reference):
                graph.reset()
                raise RuntimeError("encoder graph replay verification failed")
            self.graph, self.output = graph, output

    def _fill(self, index, ids, final):
        n = ids.shape[1]
        length = n if final else n - 3
        if (ids.shape != (1, n) or not 1 <= length <= self.length
                or ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("invalid acoustic prefix")
        self.inputs[index, :n].copy_(ids[0])
        # For final rows this implements the original three zeros in feature
        # space. For earlier rows all three real future tokens remain visible.
        self.valid[index, n:].zero_()
        for i, mask in enumerate(self.masks):
            if not final and self.chunks[i] is not None:
                mask[index, 0].copy_(self.chunks[i])
            mask[index, :, :, length * (i + 1):].fill_(False)
        return 2 * length

    @torch.inference_mode()
    def prepare_many(self, flow, rows):
        if (self.closed or self.weights.owner is not flow.encoder or self.chunk != flow.chunk_size
                or not 1 <= len(rows) <= self.width):
            raise ValueError("incompatible encoder slot")
        if self.inputs.device.type == "npu" and self.graph is None:
            raise RuntimeError("encoder graph not captured")
        check_cancelled()
        self.inputs.zero_()
        self.valid.fill_(True)
        for mask in self.masks:
            mask.fill_(True)
        counts = []
        for i, (tokens, prompt, mel, _, final) in enumerate(rows):
            flow.validate_prefix(tokens, prompt, mel, final=final)
            counts.append(self._fill(i, torch.cat((prompt, tokens), 1), final))
        if self.graph is None:
            mu = self._run()
        else:
            self.graph.replay()
            mu = self.output
        # conditions() concatenates into new storage. Do not return a view of
        # this slot's mutable mask or activations to the caller.
        results = []
        for i, (_, _, mel, speaker, final) in enumerate(rows):
            frames = counts[i]
            mask = None if final or frames <= 2 * self.chunk else self.chunks[1][:frames, :frames].clone()
            results.append(flow.conditions(mu[i:i+1, :, :frames], mask, mel, speaker))
        return results

    def close(self):
        self.closed = True
        if self.graph is not None:
            self.graph.reset()
            self.graph = self.output = None
