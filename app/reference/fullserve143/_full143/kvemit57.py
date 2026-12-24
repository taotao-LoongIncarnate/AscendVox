"""Single-stream KV emit binding for 910B2. Six pre-existing, independent tensors.

Bind once before capture. Keep Bind, cache owners and scratch owners alive until
the last replay is synchronized and graphs are released. No per-replay Python.
"""
from pathlib import Path
import ctypes as ct

HERE = Path(__file__).resolve().parent
H, CAP, D = 20, 260, 64


def _need(ok, why):
    if not ok:
        raise ValueError("kvemit57: " + why)


def _metadata(stream, current, tensors, p, device, fp16, get_format):
    """Host metadata only. Do not read or synchronize device contents."""
    _need(type(p) is int and 5 <= p < CAP, "p outside 5..259")
    _need(type(stream) is int and 0 < stream < 2**64 and stream == current, "wrong stream")
    _need(len(tensors) == 6, "six tensors required")
    ranges, bases = [], set()
    for t, length in zip(tensors, (CAP, CAP, 1, 1, p, p)):
        _need(t.device == device and t.dtype == fp16 and tuple(t.shape) == (1,H,length,D),
              "expected B1 FP16 20 heads on owner device")
        # Native key/value projection may transpose a length-1 dimension.
        _need(t.is_contiguous() and not t.is_neg() and not t.is_conj(), "non-dense or lazy view")
        _need(int(get_format(t)) in (0, 2), "physical format must be NCHW/ND")
        addr = t.data_ptr()
        base = t.untyped_storage().data_ptr()
        end = addr + 2 * H * length * D
        _need(0 < base <= addr and addr % 32 == 0 and end < 2**64, "unaligned/null address")
        _need(base not in bases and all(end <= lo or addr >= hi for lo, hi in ranges), "alias")
        ranges.append((addr, end))
        bases.add(base)
    return tuple(lo for lo, _ in ranges)


class Bind:
    """Use only from a caller owning a fixed graph position and current NPU stream."""
    def __init__(self, path=None):
        import torch
        import torch_npu
        self.t = torch
        self.format = torch_npu.get_npu_format
        self.lib = ct.CDLL(str((HERE/'libkvemit57.so' if path is None else Path(path)).resolve(strict=True)))
        self.launch = self.lib.kvemit57_launch
        self.launch.argtypes = [ct.c_void_p]*7 + [ct.c_int]
        self.launch.restype = ct.c_int

    def __call__(self, stream, cache_k, cache_v, new_k, new_v, out_k, out_v, p):
        t = self.t
        arrays = (cache_k, cache_v, new_k, new_v, out_k, out_v)
        device = t.device("npu", t.npu.current_device())
        ptrs = _metadata(stream, t.npu.current_stream().npu_stream, arrays, p,
                         device, t.float16, self.format)
        rc = self.launch(stream, *ptrs, p)
        if rc != 0:
            raise RuntimeError(("kvemit57_launch failed", rc, p))
        return out_k, out_v
