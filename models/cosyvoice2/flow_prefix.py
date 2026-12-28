"""Per-voice immutable CFM history for a fully visible, prompt-only chunk.

The encoder looks three tokens ahead. Every causal convolution needs two
samples to its left. Each of the 56 attention layers needs the old keys and
values. Store its normalized inputs instead and project just K/V on replay.
"""
import torch
from torch.nn import functional as F

from core.batching.streams import check_cancelled
from .flow import chunk_mask, multistep_update


def step_size(frames):
    """Scalar entries per CFG row. 14 residual blocks, 3 other causal convolutions."""
    conv = 320 + 12 * 256 + 512 + 14 * 256 + 3 * 256
    return 2 * conv + 56 * 256 * frames


class History:
    """One estimator call. Tensor slices follow the same order in capture and replay."""
    def __init__(self, frames, data=None):
        self.frames, self.data = frames, data
        self.parts = []
        self.start = 0

    def _read(self, rows, cols):
        start = self.start
        self.start += rows * cols
        return self.data[:, start:self.start].reshape(self.data.shape[0], rows, cols)

    def pad(self, x):
        if self.data is None:
            self.parts.append(x[..., -2:].flatten(1))
            return F.pad(x, (2, 0))
        return torch.cat((self._read(x.shape[1], 2), x), -1)

    def project(self, layer, x):
        q, k, v = layer(x).chunk(3, -1)
        if self.data is None:
            self.parts.append(x.flatten(1))
            return q, k, v
        previous = self._read(self.frames, x.shape[-1])
        keys, values = F.linear(previous, layer.weight[q.shape[-1]:]).chunk(2, -1)
        return q, torch.cat((keys, k), 1), torch.cat((values, v), 1)

    def pack(self, rows=2):
        packed = torch.cat(self.parts, dim=1)
        if packed.shape != (rows, step_size(self.frames)):
            raise RuntimeError("unexpected flow prefix layout")
        return packed


@torch.inference_mode()
def prepare_prompt(flow, prompt, frames, *, compute=None, dtype=torch.float32):
    """Use only prompt tokens. Never save hidden states from customer text."""
    n = frames // 2
    if frames <= 0 or frames % (2 * flow.chunk_size) or n + 3 > len(prompt.speech):
        raise ValueError("need complete flow chunks and three prompt tokens of lookahead")
    estimate = flow.estimator if compute is None else compute
    token = torch.tensor([prompt.speech[:n+3]], device=flow.noise.device, dtype=torch.int32)
    mu, _ = flow.encoder(token, True, flow.chunk_size)
    mask = chunk_mask(frames, 2 * flow.chunk_size, token.device)
    x, condition, _ = flow.conditions(mu, mask, prompt.mel[:, :frames].to(mu), prompt.embedding.to(mu))
    condition = condition.to(dtype)
    if compute is not None:
        if mask is None:
            mask = torch.ones((frames, frames), dtype=torch.bool, device=token.device)
        if dtype == torch.float16:
            mask = (~mask)[None, None].expand(2, 1, -1, -1).contiguous()
    table = condition.new_empty(len(flow.deltas), 2, step_size(frames))
    previous = 0.
    for index, (time, dt) in enumerate(zip(flow.times, flow.deltas, strict=True)):
        check_cancelled()
        history = History(frames)
        if index == 0 and flow.first_unguided:
            initial_mask = mask[:1] if mask is not None and mask.ndim == 4 else mask
            velocity = estimate(x.to(dtype), condition[:1], time.to(dtype), initial_mask, history=history)
            table[index, :1].copy_(history.pack(1))
            table[index, 1].zero_()
            x = x + dt * velocity.float()
        else:
            pair = torch.cat((x, x)).to(dtype)
            output = estimate(pair, condition, time.to(dtype), mask, history=history)
            table[index].copy_(history.pack())
            if getattr(flow, "multistep", False):
                x, previous = multistep_update(x, output.float(), dt, previous)
            else:
                positive, negative = output.float().chunk(2)
                x = x + dt * (1.7 * positive - 0.7 * negative)
    if not torch.isfinite(table).all():
        raise RuntimeError("invalid flow prompt values")
    return table
