"""Inference-only parameter binding, without initializing a second model.

A State is consumed exactly once. Fusions happen on CPU before dispatch so
there is no per-token concatenation, nor a training-time dependency.
"""
import torch
from torch import nn


class State:
    def __init__(self, tensors):
        self.tensors = dict(tensors)

    def take(self, key, shape):
        try:
            tensor = self.tensors.pop(key)
        except KeyError:
            raise ValueError(f"missing tensor {key}") from None
        if tuple(tensor.shape) != shape or not tensor.is_floating_point():
            raise ValueError(f"wrong tensor shape or type for {key}")
        return tensor.detach()

    def finish(self):
        if self.tensors:
            raise ValueError(f"unconsumed tensors: {len(self.tensors)}")

    def bind(self, key, layer):
        # Bind CPU tensors, including any views backed by mmap. Never mutate them.
        params = {k: self.take(f"{key}.{k}", tuple(v.shape)) for k, v in layer.named_parameters()}
        layer.load_state_dict(params, strict=True, assign=True)
        return layer.requires_grad_(False)

    def linear(self, key, dim, out, bias=True):
        return self.bind(key, nn.Linear(dim, out, bias=bias, device="meta"))

    def norm(self, key, dim, eps=1e-5):
        return self.bind(key, nn.LayerNorm(dim, eps=eps, device="meta"))

    def packed(self, prefix, dim, parts, bias=True):
        """Fuse projections with the same input, preserving output order."""
        out = sum(width for _, width in parts)
        layer = nn.Linear(dim, out, bias=bias, device="meta")
        params = {}
        for name in ("weight", "bias") if bias else ("weight",):
            tail = (dim,) if name == "weight" else ()
            params[name] = torch.cat([self.take(f"{prefix}.{k}.{name}", (n, *tail)) for k, n in parts])
        layer.load_state_dict(params, strict=True, assign=True)
        return layer.requires_grad_(False)

    def conv(self, key, dim, out, size, **kwargs):
        return self.bind(key, nn.Conv1d(dim, out, size, device="meta", **kwargs))
