"""Build opt-in Ascend C temporal kernels and bind a trusted local build.

The compiler is used only by the explicit build command. Inference never
searches a model directory for executable code. Keep host binaries private.
"""
from __future__ import annotations

import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

ARCH = "dav-2201"
# Reviewed independently from deployment/refresh.py.
SOURCE = "790d7790ccdfb4083684c79089bc9c36ae9a61f4f825156fb04121c0761f8b3b"
CAUSAL_SOURCE = "4686927314c8ec8fef1927a3612120d4fed1a145e5a0a2d8a5c20b5d4a0daa1b"
DECISION = "38c0f79cb728ef0c31f8d2a17a94b23e8f00d93bd1d22a063ea27e34411b04b9"
DECISION_INPUT = "492d445d6f3cd53a8520a8ad095825b3e0e28843968c18defed3fe828b5f1d96"
HEADERS = {"decision_core.h": "9f0c0a137e6272a28c0d3b98617b90eb0d4791b6ab29df74c92a64f12bf57c44",
           "depthwise9_core.h": "c9fe12ae2e351632bc493ea9a84b15aa88d16d574e9096179db8e8d9844131ea"}
LIB = "libdepthwise9.so"
CAUSAL = "libcausal9.so"
CHOICE = "libdecision.so"
PAIRED = "libdecision_input.so"
GATHER = "libgather_joint.so"
GATHER_SOURCE = "744d30d86b32655cd1a49279c0848bdfaf8945d4ac91672e0385ec792fc8e772"
GATE = "liblstm_gate.so"
GATE_SOURCE = "490926e834e15612dde153cb49dd8419f1e547652fe14421c463d7a1ffcdc3d2"
REVIEWED = {LIB: ("depthwise9.asc", SOURCE, "dw9_launch"), CHOICE: ("decision.asc", DECISION, "decision_launch"),
            CAUSAL: ("causal9.asc", CAUSAL_SOURCE, "causal9_launch"),
            PAIRED: ("decision_input.asc", DECISION_INPUT, "decision_input_launch"),
            GATHER: ("gather_joint.asc", GATHER_SOURCE, "gather_joint_launch"),
            GATE: ("lstm_gate.asc", GATE_SOURCE, "lstm_gate_launch")}


def _pins():
    return {**HEADERS, **{src: pin for src, pin, _ in REVIEWED.values()}}


def _read(path, limit):
    if (not path.is_file() or path.resolve(strict=True) != path
            or not 0 < path.stat().st_size <= limit):
        raise ValueError(f"invalid kernel file {path.name}")
    return path.read_bytes()


def _digest(path):
    return sha256(_read(path, 64 << 20)).hexdigest()


def build(output):
    """Compile a reviewed source on a CANN development host. Needs no device."""
    sources = {}
    for src, pin in _pins().items():
        data = _read(Path(__file__).resolve().parent / "fusion" / src, 1 << 20)
        if sha256(data).hexdigest() != pin:
            raise ValueError("review source before building " + src)
        sources[src] = data
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("select a new directory for the kernel build")
    compiler, home = shutil.which("bisheng"), os.environ.get("ASCEND_HOME_PATH")
    if not compiler or not home or not (Path(home) / "lib64").is_dir():
        raise ValueError("source the CANN development environment first")
    version = subprocess.check_output([compiler, "--version"], text=True, timeout=30).strip().splitlines()[0]
    with TemporaryDirectory(dir=output.parent) as name:
        tmp = Path(name)
        kit = tmp / "kit"
        kit.mkdir(mode=0o700)
        for header in HEADERS:
            (tmp / header).write_bytes(sources[header])
        for lib, (src, pin, entry) in REVIEWED.items():
            (tmp / src).write_bytes(sources[src])
            cmd = [compiler, str(tmp / src), "--npu-arch=" + ARCH, "-O2", "-fPIC", "-shared", "-o",
                   str(kit / lib), "-L" + str(Path(home) / "lib64"), "-lascendcl", "-lruntime", "-lstdc++"]
            proc = subprocess.run(cmd, cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, timeout=300)
            if proc.returncode or re.search(r"\[ERROR\]|PlugIn Err|Unknown kernelInfo|error:", proc.stdout, re.I):
                raise RuntimeError(src + " compilation failed\n" + proc.stdout[-2000:])
            exports = subprocess.check_output(["nm", "-D", str(kit / lib)], text=True, timeout=30)
            if not re.search(r"\sT\s+" + re.escape(entry) + "$", exports, re.M):
                raise RuntimeError("missing temporal kernel entry point " + entry)
        manifest = _manifest(kit, version)
        (kit / "kernels.json").write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="ascii")
        kernel_id = verify(kit)
        if output.exists() or output.is_symlink():
            raise FileExistsError("kernel destination already exists")
        kit.rename(output)
    return kernel_id


def _manifest(folder, compiler):
    return dict(version=6, arch=ARCH, compiler=compiler, sources=_pins(),
                binaries={lib: _digest(folder / lib) for lib in REVIEWED})


def verify(folder, expected_id=None):
    """Integrity check for a trusted build. A checksum is not a code signature."""
    folder = Path(folder).absolute()
    raw = _read(folder / "kernels.json", 4096)
    identity = sha256(raw).hexdigest()
    if expected_id is not None and identity != expected_id:
        raise ValueError("unexpected kernel identity")
    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("compiler"), str)
            or not manifest["compiler"]
            or manifest != _manifest(folder, manifest["compiler"])
            or raw != (json.dumps(manifest, sort_keys=True) + "\n").encode("ascii")):
        raise ValueError("kernel build or source mismatch")
    return identity


class Temporal:
    """Device-local depthwise + SiLU and greedy transducer decisions."""

    def __init__(self, torch, folder, device, expected_id=None):
        folder = Path(folder).absolute()
        self.kernel_id = verify(folder, expected_id)
        if device.type != "npu" or torch.npu.get_device_name(device.index) != "Ascend910B3":
            raise ValueError("this kernel build currently targets Ascend910B3")
        self.torch, self.device = torch, device
        self.library = ctypes.CDLL(str(folder / LIB))
        self.launch = self.library.dw9_launch
        self.launch.restype = ctypes.c_int
        self.launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
        self.causal = ctypes.CDLL(str(folder / CAUSAL))
        self.forward = self.causal.causal9_launch
        self.forward.restype = ctypes.c_int
        self.forward.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4
        self.choice = ctypes.CDLL(str(folder / CHOICE))
        self.step = self.choice.decision_launch
        self.step.restype = ctypes.c_int
        self.step.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 5
        self.paired = ctypes.CDLL(str(folder / PAIRED))
        self.pair = self.paired.decision_input_launch
        self.pair.restype = ctypes.c_int
        self.pair.argtypes = [ctypes.c_void_p] * 14 + [ctypes.c_int] * 6
        self.join = ctypes.CDLL(str(folder / GATHER))
        self.select = self.join.gather_joint_launch
        self.select.restype = ctypes.c_int
        self.select.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3
        self.lstm = ctypes.CDLL(str(folder / GATE))
        self.commit = self.lstm.lstm_gate_launch
        self.commit.restype = ctypes.c_int
        self.commit.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2

    @staticmethod
    def accepts_gate(head):
        if getattr(head, "kind", None) not in ("tdt", "rnnt"):
            return False
        rnn = head.decoder.prediction.dec_rnn.lstm
        return not rnn.proj_size and 16 <= rnn.hidden_size <= 32768 and rnn.hidden_size % 16 == 0

    def gate(self, head, gates, old_h, old_c, emit, out_h, out_c):
        """Write both next states. The launcher also rejects aliased output buffers."""
        torch = self.torch
        if not self.accepts_gate(head) or not torch.is_inference_mode_enabled() or old_h.ndim != 2:
            raise ValueError("unsupported masked LSTM gates")
        b, h = old_h.shape
        tensors = gates, old_h, old_c, emit, out_h, out_c
        if (not 1 <= b <= 1024 or h != head.decoder.prediction.dec_rnn.lstm.hidden_size
                or any(t.device != self.device or not t.is_contiguous() for t in tensors)
                or gates.shape != (b, 4*h) or gates.dtype != torch.float16
                or emit.shape != (b,) or emit.dtype != torch.bool
                or any(t.shape != (b, h) or t.dtype != torch.float16 for t in (old_h, old_c, out_h, out_c))):
            raise ValueError("expected dense IFoG inputs and states on the owning NPU")
        stream = torch.npu.current_stream(self.device)
        code = self.commit(stream.npu_stream, *(t.data_ptr() for t in tensors), b, h)
        if code:
            raise RuntimeError(f"invalid masked LSTM geometry or storage ({code})")

    def gather(self, head, enc, time, lengths, pred):
        """Pick the current frame and add its predictor before joint activation."""
        torch = self.torch
        if not self.accepts_head(head) or not torch.is_inference_mode_enabled() or enc.ndim != 3:
            raise ValueError("unsupported transducer gather")
        b, frames, channels = enc.shape
        inputs = (enc, time, lengths, pred)
        if (not 1 <= b <= 1024 or not 1 <= frames <= 1048576 or not 1 <= channels <= 32768
                or enc.numel() > 1 << 30 or pred.shape != (b, channels)
                or enc.dtype != torch.float16 or pred.dtype != torch.float16
                or any(v.device != self.device or not v.is_contiguous() for v in inputs)
                or any(v.dtype != torch.long or v.shape != (b,) for v in (time, lengths))):
            raise ValueError("expected dense gather inputs on the owning NPU")
        active = torch.empty_like(time, dtype=torch.bool)
        fused = torch.empty_like(pred)
        stream = torch.npu.current_stream(self.device)
        code = self.select(stream.npu_stream, *(v.data_ptr() for v in (*inputs, active, fused)),
                           b, frames, channels)
        if code:
            raise RuntimeError(f"invalid transducer gather geometry ({code})")
        return active, fused

    @staticmethod
    def accepts_head(head):
        return (getattr(head, "kind", None) in ("tdt", "rnnt") and 1 <= head.blank < 16384
                and len(head.durations) <= 128 and 1 <= head.limit <= 65536)

    @classmethod
    def accepts_input(cls, head):
        if not cls.accepts_head(head):
            return False
        weight = head.decoder.prediction.embed.weight
        return (weight.ndim == 2 and weight.shape[0] == head.blank + 1
                and 16 <= weight.shape[1] <= 16384 and weight.shape[1] % 16 == 0)

    def decide_input(self, head, logits, active, time, streak, lookup, h0):
        """Pair the selected embedding with the current layer-zero recurrent state."""
        if not self.accepts_input(head) or not head.gates_packed or h0 is None:
            raise ValueError("unsupported decision and packed predictor input")
        return self._decide(head, logits, active, time, streak, lookup, h0)

    def decide(self, head, logits, active, time, streak, lookup):
        return self._decide(head, logits, active, time, streak, lookup, None)

    def _decide(self, head, logits, active, time, streak, lookup, h0):
        torch = self.torch
        if not self.accepts_head(head) or not torch.is_inference_mode_enabled() or time.ndim != 1:
            raise ValueError("unsupported greedy decision contract")
        n = time.shape[0]
        k = len(head.durations)
        inputs = (logits, active, time, streak, lookup)
        if (not 1 <= n <= 1024 or any(v.device != self.device or not v.is_contiguous() for v in inputs)
                or logits.dtype != torch.float16 or logits.shape != (n, head.blank + 1 + k)
                or active.dtype != torch.bool or active.shape != (n,)
                or any(v.dtype != torch.long or v.shape != (n,) for v in (time, streak))
                or lookup.dtype != torch.long or lookup.shape != ((k,) if head._lookup else (n,))):
            raise ValueError("expected dense decision inputs on the owning NPU")
        outputs = (torch.empty_like(time), torch.empty_like(active), torch.empty_like(time),
                   torch.empty_like(streak), time.new_empty((n, 4)))
        stream = torch.npu.current_stream(self.device)
        launch = self.step
        geometry = n, head.blank + 1, k, head.limit, int(head._lookup)
        if h0 is not None:
            embedding = head.decoder.prediction.embed.weight
            hidden = embedding.shape[1]
            if (h0.shape != (n, hidden) or any(
                    v.device != self.device or not v.is_contiguous() or v.dtype != torch.float16
                    for v in (embedding, h0))):
                raise ValueError("expected dense FP16 embeddings and state on the owning NPU")
            inputs += embedding, h0
            outputs += (h0.new_empty((n, 2 * hidden)),)
            launch = self.pair
            geometry += (hidden,)
        code = launch(stream.npu_stream, *(v.data_ptr() for v in (*inputs, *outputs)), *geometry)
        if code:
            raise RuntimeError(f"invalid greedy decision geometry ({code})")
        return outputs

    @staticmethod
    def compatible(channels, kernel, causal, normalized):
        return (128 <= channels <= 32768 and channels % 128 == 0 and kernel == 9
                and not causal and not normalized)

    @staticmethod
    def supports_causal(spec):
        return (spec.causal and spec.layer_norm and spec.kernel == 9
                and 128 <= spec.width <= 32768 and spec.width % 128 == 0)

    def pack(self, conv, *, causal=False):
        weight, bias = conv.weight, conv.bias
        d = weight.size(0)
        if bias is None and causal:
            bias = weight.new_zeros(d)
        if (not self.compatible(d, conv.kernel_size[0], False, False)
                or tuple(weight.shape) != (d, 1, 9) or bias is None or tuple(bias.shape) != (d,)
                or conv.dilation != (1,) or conv.stride != (1,) or conv.padding != ((0,) if causal else (4,))
                or conv.groups != d or conv.training
                or any(v.dtype != self.torch.float16 or v.device != self.device for v in (weight, bias))):
            raise ValueError("incompatible temporal convolution")
        return self.torch.cat((weight[:, 0].T, bias[None]), dim=0).contiguous()

    def _check(self, x, weights):
        if (not self.torch.is_inference_mode_enabled() or x.ndim != 3 or weights.shape != (10, x.shape[2])
                or any(t.device != self.device or t.dtype != self.torch.float16
                       or not t.is_contiguous() for t in (x, weights))):
            raise ValueError("expected contiguous FP16 temporal inputs on the owning NPU")

    def apply(self, x, weights):
        self._check(x, weights)
        stream = self.torch.npu.current_stream(self.device)
        out = self.torch.empty_like(x)
        code = self.launch(stream.npu_stream, x.data_ptr(), weights.data_ptr(), out.data_ptr(), *x.shape)
        if code:
            raise RuntimeError(f"invalid depthwise9 geometry or storage ({code})")
        return out

    def apply_causal(self, x, weights, history):
        """Return pre-normalization activations and a new, independently owned input history."""
        self._check(x, weights)
        b, _, d = x.shape
        prev = nxt = updated = None
        stride = 0
        if history is not None:
            stride = history.stride(0) if history.ndim == 3 else 0
            if (history.shape != (b, 8, d) or history.stride()[1:] != (d, 1)
                    or history.device != self.device or history.dtype != self.torch.float16
                    or not 8*d <= stride <= 1 << 30 or stride % 16):
                raise ValueError("expected FP16 causal history with contiguous time and channel axes")
            updated = x.new_empty((b, 8, d))
            prev, nxt = history.data_ptr(), updated.data_ptr()
        stream = self.torch.npu.current_stream(self.device)
        out = self.torch.empty_like(x)
        code = self.forward(stream.npu_stream, x.data_ptr(), weights.data_ptr(), prev, out.data_ptr(),
                            nxt, *x.shape, stride)
        if code:
            raise RuntimeError(f"invalid causal9 geometry or storage ({code})")
        return out, updated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    print(build(parser.parse_args().output))
