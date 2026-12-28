"""Synthetic CV2 weight-only diagnostics. CPU by default. Never read a model or register a kernel."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import re
import sys
import unittest

try:
    import torch
except ImportError:
    torch = None


# SDK DecoderLayer fuses the three attention projections and the two MLP inputs.
SHAPES = {"qkv": (896, 1152, True), "out": (896, 896, False),
          "ff": (896, 9728, False), "down": (4864, 896, False)}


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", choices=("cpu", "npu:0"), default="cpu")
    parser.add_argument("--graph", action="store_true", help="also capture and replay on a dedicated NPU stream")
    parser.add_argument("--precision", choices=("bf16", "fp16"), help="default: both")
    parser.add_argument("--bits", type=int, choices=(4, 8), help="default: both")
    parser.add_argument("--group-size", type=int, choices=(0, 32, 64, 128), help="0 per channel; default: 0,64,128")
    parser.add_argument("--projection", choices=tuple(SHAPES), help="default: all four Qwen shapes")
    parser.add_argument("--rows", type=int, choices=(1, 10), help="1 decode row or 10 flattened rows; default: both")
    parser.add_argument("--layout", choices=("auto", "kn", "nk"), default="auto",
                        help="physical order before packing; auto uses NK per channel and KN per group")
    parser.add_argument("--negative-scales", action="store_true", help="probe alternating scale signs")
    parser.add_argument("--symmetric", action="store_true", help="pass no antiquantization offset for every case")
    args, other = parser.parse_known_args(argv)
    if args.graph and args.device == "cpu":
        parser.error("--graph requires an explicit --device npu:0")
    if args.device != "cpu" and torch is None:
        parser.error("the requested NPU diagnostic requires PyTorch")
    return args, other


OPTS, EXTRA = options(sys.argv[1:] if __name__ == "__main__" else [])


class ProbeFailure(ValueError):
    """Fixed diagnostic reason, never vendor exception text."""


@dataclass
class Fixture:
    bits: int
    group: int
    unsigned: torch.Tensor
    zero: torch.Tensor
    signed: torch.Tensor
    offset: torch.Tensor | None
    scale: torch.Tensor
    bias: torch.Tensor | None


def fixture(k, n, bias, bits, group, dtype, *, negative=False, symmetric=False):
    if (bits not in (4, 8) or dtype not in (torch.bfloat16, torch.float16) or not 0 < n <= 65535
            or not 0 < k <= 65535 or n % 8 or k % 8 or group not in (0, 32, 64, 128)
            or group and (group >= k or k % group)):
        raise ValueError("unsupported probe geometry")
    rng = torch.Generator(device="cpu").manual_seed(986 + bits + k + 2 * n + group)
    center = 1 << (bits - 1)
    shape = (k // (group or k), n)
    unsigned = torch.randint(0, 2 * center, (k, n), dtype=torch.uint8, generator=rng)
    unsigned[0, :4] = torch.tensor([0, center - 1, center, 2 * center - 1], dtype=torch.uint8)
    signed = unsigned.short().sub_(center).to(torch.int8)
    zero = torch.randint(center - 3, center + 4, shape, dtype=torch.int16, generator=rng)
    if symmetric or (not group and bits == 8):
        zero.fill_(center)
        offset = None
    else:
        offset = (center - zero).to(dtype)
    # Exactly representable dyadic inputs isolate indexing and packing errors from quantization search.
    scale = torch.randint(0, 3, shape, generator=rng).float().sub_(9 if bits == 4 else 12).exp2_().to(dtype)
    if negative:
        scale[:, 1::2].neg_()
    b = None
    if bias:
        bias_dtype = torch.float32 if dtype == torch.bfloat16 else dtype
        b = (torch.randint(-8, 9, (n,), generator=rng).float() / 32).to(bias_dtype)
    return Fixture(bits, group, unsigned, zero, signed, offset, scale, b)


def inputs(k, rows, group, dtype):
    rng = torch.Generator(device="cpu").manual_seed(67 + k + rows)
    x = (torch.randint(-4, 5, (rows, k), generator=rng).float() / 4).to(dtype)
    boundary = torch.zeros_like(x)
    indices = [group, group - 1, k - 1, 0] if group else [k - 1, 0, 7, 8]
    for i in range(rows):
        boundary[i, indices[i % 4]] = 1 if i % 2 == 0 else -1
    return x, boundary, torch.zeros_like(x)


def unsigned_reference(case, x):
    """Dequantize only a stripe at a time, with the original unsigned codes and zero points."""
    k, n = case.unsigned.shape
    y = torch.zeros((x.shape[0], n), dtype=torch.float32)
    step = case.group or 128
    for start in range(0, k, step):
        g = start // (case.group or k)
        w = case.unsigned[start:start+step].float()
        w.sub_(case.zero[g]).mul_(case.scale[g])
        y.addmm_(x[:, start:start+step].float(), w)
    if case.bias is not None:
        y.add_(case.bias)
    return y


def signed_reference(case, x):
    """Independently evaluate each signed dot product with the offset outside the reduction."""
    k, n = case.signed.shape
    y = torch.zeros((x.shape[0], n), dtype=torch.float32)
    width = case.group or k
    for g, start in enumerate(range(0, k, width)):
        block = x[:, start:start+width].float()
        dot = torch.zeros_like(y)
        for i in range(0, width, 128):
            stop = min(i + 128, width)
            dot.addmm_(block[:, i:stop], case.signed[start+i:start+stop].float())
        if case.offset is not None:
            dot.add_(block.sum(dim=1, keepdim=True) * case.offset[g])
        y.addcmul_(dot, case.scale[g])
    if case.bias is not None:
        y.add_(case.bias)
    return y


def weight_input(codes, bits, transpose, pack):
    """Pass unpacked *signed* codes to the device packer, outside graph capture."""
    source = codes.t().contiguous() if transpose else codes.contiguous()
    if bits == 4:
        packed = pack(source.int())
        if (packed.dtype != torch.int32 or packed.device != source.device or not packed.is_contiguous()
                or packed.shape != (source.size(0), source.size(1) // 8)):
            raise ProbeFailure("unexpected_int4pack_output")
        source = packed
    return source.t() if transpose else source


def compare(actual, expected, dtype, *, zero=False):
    if actual.shape != expected.shape or actual.dtype != dtype or not torch.isfinite(actual).all().item():
        raise ProbeFailure("bad_shape_dtype_or_finiteness")
    if zero and not torch.equal(actual, expected.to(dtype)):
        raise ProbeFailure("nonzero_residual_or_wrong_bias")
    error = actual.float() - expected
    relative = (error.norm() / expected.norm().clamp_min(1e-12)).item()
    peak = (error.abs().max() / expected.abs().max().clamp_min(1e-12)).item()
    limit = .015 if dtype == torch.bfloat16 else .003
    if max(relative, peak) > limit:
        raise ProbeFailure("numerical_mismatch")
    return relative, peak, error.abs().max().item()


def prepare_operator(case, api, device, transpose):
    """ND tensors only. All transforms and transfers precede warm-up and graph capture."""
    pack = api.npu_convert_weight_to_int4pack if case.bits == 4 else None
    weight = weight_input(case.signed.to(device), case.bits, transpose, pack)
    scale = case.scale.to(device)
    offset = None if case.offset is None else case.offset.to(device)
    bias = None if case.bias is None else case.bias.to(device)
    op = api.npu_weight_quant_batchmatmul

    def run(static):
        return op(static, weight, scale, offset, None, None, bias, case.group, 0)

    return run


def device_outputs(run, stream, device, batches, trace, graph_mode):
    trace["phase"] = "warmup"
    static = batches[0].to(device)
    for _ in range(2):
        run(static)
    stream.synchronize()
    graph = None
    outputs = []
    try:
        if graph_mode:
            trace["phase"] = "capture"
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                fixed = run(static)
        for tag, x in zip(("dense", "boundary", "zero"), batches, strict=True):
            trace.update(phase="eager", input=tag)
            static.copy_(x)
            eager = run(static)
            if eager.device != device:
                raise ProbeFailure("unexpected_device")
            observed = eager.cpu()
            if graph_mode:
                trace["phase"] = "replay"
                graph.replay()
                replayed = fixed.cpu()
                if replayed.dtype != observed.dtype or not torch.equal(replayed, observed):
                    raise ProbeFailure("graph_differs_from_eager")
            outputs.append(observed)
        return outputs
    finally:
        if graph is not None:
            stream.synchronize()
            graph.reset()


def matrix(opts, trace, *, api=None, stream=None, device=None):
    maxima = (0., 0., 0.)
    count = 0
    bits_list = (opts.bits,) if opts.bits else (4, 8)
    groups = (opts.group_size,) if opts.group_size is not None else (0, 64, 128)
    precisions = (opts.precision,) if opts.precision else ("bf16", "fp16")
    roles = (opts.projection,) if opts.projection else tuple(SHAPES)
    rows_list = (opts.rows,) if opts.rows else (1, 10)
    if (opts.device == "cpu") != (api is None):
        raise ValueError("device_mode_mismatch")
    for bits in bits_list:
        for group in groups:
            transpose = group == 0 if opts.layout == "auto" else opts.layout == "nk"
            for precision in precisions:
                dtype = torch.bfloat16 if precision == "bf16" else torch.float16
                for projection in roles:
                    k, n, bias = SHAPES[projection]
                    trace.clear()
                    trace.update(bits=bits, group_size=group, precision=precision, projection=projection,
                                 layout="nk" if transpose else "kn", phase="fixture")
                    case = fixture(k, n, bias, bits, group, dtype, negative=opts.negative_scales,
                                   symmetric=opts.symmetric)
                    trace.update(offset=case.offset is not None, bias=bias)
                    if api is not None:
                        trace["phase"] = "prepare_weight"
                        run = prepare_operator(case, api, device, transpose)
                        stream.synchronize()
                    for rows in rows_list:
                        trace.pop("input", None)
                        trace.update(phase="cpu_reference", rows=rows)
                        batches = inputs(k, rows, group, dtype)
                        joined = torch.cat(batches)
                        expected = unsigned_reference(case, joined)
                        signed = signed_reference(case, joined)
                        if not torch.equal(signed, expected):
                            raise ProbeFailure("signed_translation_mismatch")
                        if api is None:
                            outputs = signed.to(dtype).split(rows)
                        else:
                            outputs = device_outputs(run, stream, device, batches, trace, opts.graph)
                        for i, (actual, ref) in enumerate(zip(outputs, expected.split(rows), strict=True)):
                            trace.update(phase="compare", input=("dense", "boundary", "zero")[i])
                            metrics = compare(actual, ref, dtype, zero=i == 2)
                            maxima = tuple(max(a, b) for a, b in zip(maxima, metrics, strict=True))
                        count += 1
                    if api is not None:
                        del run
                    del case
    return dict(execution="cpu_signed_algebra" if api is None else "npu_weight_quant_batchmatmul",
                bits=bits_list, groups=groups, precisions=precisions, projections=roles, rows=rows_list,
                layout=opts.layout, negative_scales=opts.negative_scales, symmetric=opts.symmetric,
                cases=count, comparisons=3 * count,
                graph_replays=3 * count if opts.graph else 0,
                max_relative_l2=maxima[0], max_error_over_peak=maxima[1], max_absolute=maxima[2])


def probe(opts, trace):
    with torch.inference_mode():
        if opts.device == "cpu":
            return matrix(opts, trace)
        trace["phase"] = "initialize_npu"
        import torch_npu
        device = torch.device(opts.device)
        torch.npu.set_device(device)
        stream = torch.npu.Stream(device=device)
        with torch.npu.stream(stream):
            return matrix(opts, trace, api=torch_npu, stream=stream, device=device)


@unittest.skipUnless(torch, "requires CPU PyTorch")
class WeightOnly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_two_groups_by_hand(self):
        case = fixture(64, 8, True, 4, 32, torch.bfloat16)
        idx = [0, 31, 32, 63]
        x = torch.zeros((1, 64), dtype=torch.bfloat16)
        x[0, idx] = torch.tensor([2, -1, 4, -1], dtype=x.dtype)
        case.unsigned[idx, 0] = torch.tensor([0, 15, 9, 3], dtype=torch.uint8)
        case.signed[idx, 0] = torch.tensor([-8, 7, 1, -5], dtype=torch.int8)
        case.zero[:, 0] = torch.tensor([5, 11])
        case.offset[:, 0] = torch.tensor([3, -3])
        case.scale[:, 0] = torch.tensor([.5, .25])
        case.bias[0] = .125
        # 2*(-5)*.5 - 10*.5 + 4*(-2)*.25 - (-8)*.25 + .125
        self.assertEqual(unsigned_reference(case, x)[0, 0].item(), -9.875)
        self.assertEqual(signed_reference(case, x)[0, 0].item(), -9.875)
        case.offset.neg_()
        self.assertEqual(signed_reference(case, x)[0, 0].item(), -8.375)

    def test_physical_packing_axes_and_bias_contract(self):
        for bits, dtype, group in ((4, torch.float16, 32), (4, torch.bfloat16, 0), (8, torch.bfloat16, 0)):
            case = fixture(64, 16, True, bits, group, dtype, negative=True)
            for transpose in (False, True):
                seen = []

                def pack(raw):
                    self.assertEqual(raw.dtype, torch.int32)
                    self.assertTrue(raw.is_contiguous())
                    self.assertTrue(torch.equal(raw, case.signed.t() if transpose else case.signed))
                    seen.append("pack")
                    # Shape stub only. No claim about CANN's physical interleaving on CPU.
                    return torch.empty((raw.size(0), raw.size(1) // 8), dtype=torch.int32)

                def call(x, w, scale, offset, qscale, qoffset, bias, size, inner):
                    self.assertEqual((size, inner, qscale, qoffset), (group, 0, None, None))
                    expected = (8, 16) if transpose else (64, 2)
                    self.assertEqual(w.shape, expected if bits == 4 else (64, 16))
                    self.assertEqual(w.is_contiguous(), not transpose)
                    self.assertEqual(scale.shape, (64 // (group or 64), 16))
                    self.assertEqual(scale.dtype, x.dtype)
                    self.assertEqual(bias.dtype, torch.float32 if dtype == torch.bfloat16 else torch.float16)
                    if bits == 8:
                        self.assertIsNone(offset)
                    else:
                        self.assertEqual(offset.shape, scale.shape)
                        self.assertEqual(offset.dtype, scale.dtype)
                    seen.append("op")

                api = type("Probe", (), {"npu_convert_weight_to_int4pack": pack, "npu_weight_quant_batchmatmul": call})
                run = prepare_operator(case, api, torch.device("cpu"), transpose)
                run(torch.ones((1, 64), dtype=dtype))
                run(torch.zeros((1, 64), dtype=dtype))
                self.assertEqual(seen, (["pack"] if bits == 4 else []) + ["op", "op"])

    def test_invalid_shapes_and_corrupt_results(self):
        for k, n, group in ((64, 16, 64), (64, 16, 16), (96, 16, 64), (128, 15, 32)):
            self.assertRaises(ValueError, fixture, k, n, False, 4, group, torch.float16)
        x = torch.ones((1, 8))
        for invalid in (x, x.half()[:, :1], x.half() * float("nan"), torch.zeros_like(x).half()):
            self.assertRaises(ValueError, compare, invalid, x, torch.float16)
        self.assertRaises(ValueError, compare, x.half(), torch.zeros_like(x), torch.float16, zero=True)

    def test_symmetric_without_offset(self):
        for bits in (4, 8):
            case = fixture(128, 16, False, bits, 32, torch.float16, symmetric=True)
            self.assertIsNone(case.offset)
            self.assertIsNone(case.bias)
            for x in inputs(128, 10, 32, torch.float16):
                self.assertTrue(torch.equal(unsigned_reference(case, x), signed_reference(case, x)))

    def test_projection_matrix(self):
        trace = {}
        try:
            report = probe(OPTS, trace)
        except Exception as exc:
            # Error text can include local installation paths and environment details.
            code = re.search(r"error code is\s*([0-9]{5,9})\b", str(exc))
            reason = str(exc) if isinstance(exc, ProbeFailure) else type(exc).__name__
            trace.update(failure=reason, acl_code=code[1] if code else None)
            raise AssertionError(json.dumps(trace, allow_nan=False)) from None
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *EXTRA], verbosity=2)
