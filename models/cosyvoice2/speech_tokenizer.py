"""Resident Ascend FP32 speech tokenizer for direct CosyVoice 2 requests.

Decode the parameters of one pinned ONNX export. No ONNX package, external
tensor files or additional copy of the weights is needed at deployment.
The host path remains the source for persistent voice packs.
"""
from math import prod
from threading import Lock

import torch
from torch.nn import functional as F

from .frontend import AcousticFrontend, SpeakerEncoder, _whisper
from .inventory import frontend_bytes

# Raw FLOAT tensors in speech_tokenizer_v2.onnx. These offsets only apply to
# this exact export, including the two constant RoPE tables. Each of the six
# blocks has 15 regular tensors plus a separately stored depthwise filter.
PIN = "d43342aa12163a80bf07bffb94c9de2e120a8df2f9917cd2f642e7f4219c6f71"
BLOCK_BYTES = 78_705_167
FILTER_BYTES = 158_770
HIDDEN, HEADS, DIM = 1280, 20, 64


def _gelu(x):
    # Match the exported Erf expression. The device's default GELU can
    # change the nearest ternary code even for FP32 inputs.
    return (.5 * x) * (1 + torch.erf(x / 1.4142135623730951))


def _heads(x):
    return x.view(-1, HEADS, DIM).transpose(0, 1)


def _rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return (x * cos + torch.cat((-right, left), -1) * sin) * (DIM ** -.25)


class SpeechTokenizer:
    """Six noncausal attention blocks with depthwise memory and 8-trit FSQ."""

    @torch.inference_mode()
    def __init__(self, inventory, device):
        self.device = device
        # Independently pin the in-memory bytes before interpreting any
        # offsets. Trusting a custom ONNX session does not imply this layout.
        blob = memoryview(frontend_bytes(inventory.path("speech_tokenizer_v2.onnx"),
                                         "speech_tokenizer_v2.onnx", PIN))

        def get(offset, *shape):
            # The source is immutable and protobuf offsets may be unaligned.
            # Copy one matrix at a time into aligned, writable host storage.
            raw = bytearray(blob[offset:offset + 4 * prod(shape)])
            return torch.frombuffer(raw, dtype=torch.float32).view(*shape).to(device)

        self.cos, self.sin = (get(offset, 750, DIM) for offset in (17708, 543254))
        self.stem = [(get(weight, HIDDEN, channels, 3).flatten(1), get(bias, HIDDEN))
                     for weight, bias, channels in ((2173634, 4139742, 128), (4144899, 23805727, HIDDEN))]
        self.layers = []
        for i in range(6):
            base = BLOCK_BYTES * i

            def mat(offset, rows=HIDDEN, cols=HIDDEN):
                return get(base + offset, rows, cols)

            def vec(offset, size=HIDDEN):
                return get(base + offset, size)

            self.layers.append((
                get(1220962 + FILTER_BYTES * i, HIDDEN, 31),
                vec(23810889), vec(23816051),
                torch.cat((mat(23826355), mat(30379992), mat(36938776)), 1),
                torch.cat((vec(23821198), torch.zeros(HIDDEN, device=device, dtype=torch.float32), vec(36933619))),
                mat(43497560), vec(43492403),
                vec(50051202), vec(50056364),
                mat(50082030, HIDDEN, 5120), vec(50061513, 5120), mat(76301614, 5120, HIDDEN), vec(76296457)))
        self.projection = get(496041883, HIDDEN, 8)
        self.bias = get(2173567, 8)
        self.radix = torch.tensor([3 ** i for i in range(8)], dtype=torch.float32, device=device)

    @torch.inference_mode()
    def __call__(self, features):
        if (features.ndim != 2 or features.shape[1] != 128 or not 1 <= features.shape[0] <= 3000
                or features.dtype != torch.float32):
            raise ValueError("expected 1..3000 unpadded 128-bin frames")
        x = features.to(self.device)
        # Both front convolutions have width three, stride two and one
        # zero on each side. The 3-sample windows follow the ONNX C,K order.
        for weight, bias in self.stem:
            window = F.pad(x, (0, 0, 1, 1)).unfold(0, 3, 2)
            x = _gelu(F.linear(window.contiguous().flatten(1), weight, bias))
        n = x.shape[0]
        cos, sin = self.cos[:n], self.sin[:n]
        for mem, aw, ab, qkvw, qkvb, ow, ob, fw, fb, up, ub, down, db in self.layers:
            hidden = F.layer_norm(x, (HIDDEN,), aw, ab)
            q, k, v = torch.addmm(qkvb, hidden, qkvw).chunk(3, -1)
            windows = F.pad(v, (0, 0, 15, 15)).unfold(0, 31, 1)
            memory = (windows * mem).sum(-1) + v
            q = _rotate(_heads(q), cos, sin)
            k = _rotate(_heads(k), cos, sin)
            attention = (q @ k.transpose(1, 2)).softmax(-1)
            y = (attention @ _heads(v)).transpose(0, 1).contiguous().view(n, HIDDEN)
            x = x + (torch.addmm(ob, y, ow) + memory)
            hidden = F.layer_norm(x, (HIDDEN,), fw, fb)
            x = x + torch.addmm(db, _gelu(torch.addmm(ub, hidden, up)), down)
        logits = torch.addmm(self.bias, x, self.projection)
        trits = (.999 * logits.tanh()).round() + 1
        return (trits @ self.radix).int().cpu()


class NpuPrompts(AcousticFrontend):
    """Keep WAV and spectral transforms on the host. Use only pinned Ascend weights."""

    def __init__(self, inventory, device, *, device_speaker):
        self.device = device
        self.device_speaker = device_speaker
        self.lock = Lock()
        self.stream = torch.npu.Stream(device=device)
        with torch.npu.stream(self.stream):
            self.tokenizer = SpeechTokenizer(inventory, device)
            self.tokenizer(torch.zeros((320, 128), dtype=torch.float32))
            if device_speaker:
                from .campplus import Speaker
                self.speaker = Speaker(inventory, device, self.lock, self.stream)
            else:
                pin = dict(inventory.trusted_frontends).get("campplus.onnx")
                self.speaker = SpeakerEncoder(inventory.path("campplus.onnx"), trusted_sha256=pin)

    def close(self):
        if self.device_speaker:
            self.speaker.close()

    def _speech(self, wav16):
        features = _whisper(wav16)[0].T.contiguous()
        # Concurrent callers only share read-only weights. Bound scratch
        # space to one recording. The CPU copy completes before releasing.
        with self.lock:
            torch.npu.set_device(self.device)
            with torch.npu.stream(self.stream):
                ids = tuple(self.tokenizer(features).tolist())
        if not 1 <= len(ids) <= 750 or any(i < 0 or i >= 6561 for i in ids):
            raise ValueError("invalid speech tokenizer output")
        return ids
