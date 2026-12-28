"""FP32 CAMPPlus speaker embedding for the pinned CosyVoice 2 frontend.

The original 2-D convolutions reduce frequency only. The first TDNN halves
time. Subsequent gates use non-overlapping 100-frame windows, including
zeros at the end of the final window. Global means and the final sample
standard deviation use only the real frames.
"""
from math import prod

import torch
from torch.nn import functional as F

from .inventory import frontend_bytes

PIN = "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73"
BUCKETS = (400, 800, 1600, 3000)


def _parameters(inventory):
    # This exact export contains 617 contiguous TensorProto initializers.
    # Read only their shape varints and the packed FLOAT tail. A custom
    # ONNX digest is never accepted for this layout.
    blob = memoryview(frontend_bytes(inventory.path("campplus.onnx"), "campplus.onnx", PIN))
    offset = 637830

    def integer():
        nonlocal offset
        value = shift = 0
        while True:
            octet = blob[offset]
            offset += 1
            value |= (octet & 127) << shift
            if octet < 128:
                return value
            shift += 7

    for _ in range(617):
        if blob[offset] != 42:
            raise ValueError("unexpected CAMPPlus tensor record")
        offset += 1
        length = integer()
        end = offset + length
        shape = []
        while blob[offset] == 8:
            offset += 1
            shape.append(integer())
        raw = bytearray(blob[end - 4 * prod(shape):end])
        yield torch.frombuffer(raw, dtype=torch.float32).view(*shape)
        offset = end


class CampPlus:
    """One set of read-only weights shared by the speaker graphs."""

    @torch.inference_mode()
    def __init__(self, inventory, device):
        self.device = device
        w = list(_parameters(inventory))

        def norm(i):
            gain, bias, mean, variance = w[i:i + 4]
            scale = gain * (variance + 1e-5).rsqrt()
            return scale.to(device), (bias - mean * scale).to(device)

        def linear(i, bias=True):
            return w[i].flatten(1).to(device), w[i + 1].to(device) if bias else None

        self.head = [linear(i) for i in range(485, 509, 2)]
        self.reduce = linear(509)
        self.blocks = []
        # For each dense layer, the pointwise projection was already
        # folded with the following BN and stored after the other filters.
        for depth, dilation, index, base in ((12, 1, 0, 511), (24, 2, 113, 535), (16, 2, 334, 583)):
            layers = []
            for j in range(depth):
                k = index + j * 9
                layers.append((norm(k), linear(base + 2 * j), linear(k + 4, False), linear(k + 5), linear(k + 7)))
            end = index + depth * 9
            transition = linear(end + 4, False) if index != 334 else linear(615)
            self.blocks.append((dilation, layers, norm(end), transition))
        self.project = linear(482, False)
        self.mean = w[483].to(device)
        self.invstd = (w[484] + 1e-5).rsqrt().to(device)

    def _image(self, features, valid):
        # Explicit matrix products avoid device-dependent convolution
        # rounding. Mask after each convolution with a temporal neighbour.
        x = features.T[None, None].contiguous()
        mask = valid.T[None, None]

        def project(x, i, stride=1):
            weight, bias = self.head[i]
            if i in (3, 8):  # Residual 1x1, stride (2, 1)
                columns = x[:, :, ::stride, :].contiguous().flatten(2)[0]
            else:
                columns = F.unfold(x, kernel_size=(3, 3), padding=(1, 1), stride=(stride, 1))[0]
            return torch.addmm(bias[:, None], weight, columns).view(1, 32, -1, x.shape[-1])

        def activate(y):
            return y.relu_().mul_(mask)

        x = activate(project(x, 0))
        for i in (1, 6):
            skip = project(x, i + 2, 2)
            x = activate(project(activate(project(x, i, 2)), i + 1) + skip)
            x = activate(project(activate(project(x, i + 3)), i + 4) + x)
        x = activate(project(x, 11, 2))
        return x[0].flatten(0, 1).T.contiguous()

    def embedding(self, features, valid):
        x = self._image(features, valid)
        x = F.pad(x, (0, 0, 2, 2)).unfold(0, 5, 2).contiguous().flatten(1)
        x = F.linear(x, *self.reduce).relu_()
        mask = valid[::2].contiguous()
        length = mask.sum().reshape(1)
        scale = length.reciprocal()
        windows = x.shape[0] // 100
        for dilation, layers, (gain, bias), transition in self.blocks:
            for (a, b), stem, depth, gate1, gate2 in layers:
                y = F.linear(torch.addcmul(b, x, a).relu_(), *stem).relu_().mul_(mask)
                padded = F.pad(y, (0, 0, dilation, dilation))
                context = padded.unfold(0, 2 * dilation + 1, 1)[..., ::dilation]
                local = F.linear(context.contiguous().flatten(1), *depth)
                segment = y.view(windows, 100, 128).mean(1)
                pooled = segment + y.sum(0) * scale
                gate = F.linear(F.linear(pooled, *gate1).relu_(), *gate2).sigmoid_()
                extra = local.view(windows, 100, 32).mul_(gate[:, None]).view(-1, 32)
                x = torch.cat((x, extra), 1)
            x = F.linear(torch.addcmul(bias, x, gain).relu_(), *transition)
        x = x.relu_().mul_(mask)
        mean = x.sum(0) * scale
        std = (((x - mean).mul_(mask).square().sum(0)) / (length - 1)).sqrt()
        vector = F.linear(torch.cat((mean, std))[None], *self.project)
        return (vector - self.mean) * self.invstd


class SpeakerGraph:
    """Each replay overwrites all input frames and the valid-length mask."""

    @torch.inference_mode()
    def __init__(self, model, frames, stream):
        self.model = model
        self.features = torch.zeros((frames, 80), dtype=torch.float32, device=model.device)
        self.valid = torch.ones((frames, 1), dtype=torch.float32, device=model.device)
        self.graph = None
        if stream is not None:
            from .decode_graph import CAPTURE

            with CAPTURE, torch.npu.stream(stream):
                model.embedding(self.features, self.valid)
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    self.out = model.embedding(self.features, self.valid)
                graph.replay()
                stream.synchronize()
                self.graph = graph

    @torch.inference_mode()
    def __call__(self, features):
        n = len(features)
        self.features[:n].copy_(features)
        self.valid[:n].fill_(1.)
        if n < len(self.features):
            self.features[n:].zero_()
            self.valid[n:].zero_()
        if self.graph is None:
            return self.model.embedding(self.features, self.valid).cpu()
        self.graph.replay()
        return self.out.cpu()

    def close(self):
        if self.graph is not None:
            self.graph.reset()
            self.graph = None


def fbank(speech):
    from torchaudio.compliance.kaldi import fbank as kaldi_fbank
    x = kaldi_fbank(speech, num_mel_bins=80, dither=0, sample_frequency=16000)
    return (x - x.mean(0, keepdim=True)).contiguous()


class Speaker:
    """Serialize short-lived voice extraction on the tokenizer's stream."""

    def __init__(self, inventory, device, lock, stream):
        model = CampPlus(inventory, device)
        self.device, self.lock, self.stream = device, lock, stream
        self.graphs = {n: SpeakerGraph(model, n, stream) for n in BUCKETS}

    def encode(self, speech):
        features = fbank(speech)
        if not 4 <= len(features) <= BUCKETS[-1]:
            raise ValueError("invalid speaker feature count")
        with self.lock:
            if not self.graphs:
                raise RuntimeError("model closed")
            torch.npu.set_device(self.device)
            with torch.npu.stream(self.stream):
                n = next(n for n in BUCKETS if n >= len(features))
                vector = self.graphs[n](features)
        if not torch.isfinite(vector).all() or not vector.norm() > 0:
            raise ValueError("invalid speaker embedding")
        return vector

    def close(self):
        with self.lock:
            for graph in self.graphs.values():
                graph.close()
            self.graphs.clear()
