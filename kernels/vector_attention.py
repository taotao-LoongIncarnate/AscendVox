"""Build one process-local pair of Ascend C attention kernels for a D64 owner."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

SOURCE = Path(__file__).resolve().parent / "attention" / "decode64.asc"
SELF, CROSS = "av_self64", "av_cross288"
MASK = "one_position_prefix_only"


def cross_kernel(rows):
    if type(rows) is not int or rows not in (288, 256):
        raise ValueError("unsupported vector cross-attention width")
    return CROSS if rows == 288 else "av_cross256"


class VectorAttention:
    """Only the fixed decoder calls these functions during graph capture.

    Packing is [B,1,3*H*64], cache is [B,H,S,64]. Prompt and step rows use
    a common device position. A completed row still writes EOS until its
    physical batch completes. No future cache slot is ever read.
    """
    def __init__(self, torch, work, *, get_npu_format, cross_rows=288):
        name = cross_kernel(cross_rows)
        self.cross_rows = cross_rows
        self.get_npu_format = get_npu_format
        self.torch = torch
        lib = Path(os.environ["ASCEND_HOME_PATH"]).resolve(strict=True) / "lib64"
        with TemporaryDirectory(prefix=".vector-", dir=work) as folder:
            dst = Path(folder).resolve() / "decode64.so"
            # No reusable binaries or user-controlled include paths from the model.
            command = ["bisheng", str(SOURCE), "--npu-arch=dav-2201", "-O2", "-fPIC",
                       "-shared", "-o", str(dst), "-L"+str(lib), "-lascendcl", "-lruntime", "-lstdc++"]
            if cross_rows == 256:
                command.insert(1, "-DAV_CROSS_256=1")
            subprocess.run(command, cwd=folder, check=True, stdout=subprocess.DEVNULL)
            try:
                self.library = ctypes.CDLL(str(dst))
            except OSError as error:
                raise OSError(
                    "Cannot load freshly compiled decode64.so. Check that bisheng uses the same "
                    f"glibc and libstdc++ target as the Python process. {error}"
                ) from error
        self.self_op = self.library.av_self64
        self.cross_op = getattr(self.library, name)
        for fn, n in ((self.self_op, 3), (self.cross_op, 2)):
            fn.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*n
            fn.restype = ctypes.c_int

    def _call(self, own, x, keys, values, aux):
        t = self.torch
        b, h, n, d = keys.shape
        if not (d == 64 and 1 <= h <= 32 and 1 <= b <= 64 and keys.shape == values.shape
                and x.device.type == "npu" and x.dtype == keys.dtype == values.dtype == t.float16
                and all(i.is_contiguous() and i.device == x.device for i in (x, keys, values, aux))
                and t.is_inference_mode_enabled()):
            raise ValueError("vector attention expects contiguous FP16 BNSD cache on one NPU")
        y = x.new_empty((b, 1, h*d))
        if own:
            if not (16 <= n <= 272 and x.shape == (b, 1, h*3*d) and aux.shape == (1,) and aux.dtype == t.long):
                raise ValueError("invalid vector self attention input")
            op, args, sizes = self.self_op, (x, y, keys, values, aux), (b, n, h)
        else:
            if not (n == self.cross_rows and x.shape == y.shape and aux.shape == (n,) and aux.dtype == t.float32):
                raise ValueError("invalid weighted vector cross attention input")
            op, args, sizes = self.cross_op, (x, keys, values, aux, y), (b, h)
        # A physically tiled buffer can still report a contiguous torch view.
        # The Ascend C kernels take raw pointers and require an ND base format.
        for tensor in args:
            fmt = self.get_npu_format(tensor)
            if int(getattr(fmt, "value", fmt)) not in (0,2):
                raise ValueError("vector attention requires untiled base-format inputs")
        if x.device.index != t.npu.current_device():
            raise ValueError("unexpected vector attention device")
        stream = t.npu.current_stream().npu_stream
        if op(stream, *(v.data_ptr() for v in args), *sizes):
            raise RuntimeError("Ascend C rejected the attention launch")
        return y

    def self_attention(self, packed, cache, pos):
        return self._call(True, packed, cache.keys, cache.values, pos)

    def cross_attention(self, query, cache, bias):
        return self._call(False, query, cache.keys, cache.values, bias)
