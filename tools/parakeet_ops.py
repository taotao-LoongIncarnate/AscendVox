"""Verify and time a locally built temporal operator, on an idle Ascend 910B3.

For research use on a dedicated card. Device-event timings exclude transfers,
model execution, compiler work, graph capture, warmup and host synchronization.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SHAPES = ((2, 1, 128), (1, 2, 256), (3, 31, 384), (2, 32, 512), (3, 33, 1024), (3, 34, 768),
          (2, 35, 1024), (1, 64, 1024), (4, 192, 1024), (16, 192, 1024), (8, 384, 1024))
GATHER = ((1, 1, 1), (3, 7, 15), (10, 13, 17), (43, 32, 160), (1, 224, 640), (8, 224, 640),
          (32, 224, 640), (4, 2, 4151), (21, 3, 8192))
DECISION = ((1, 8192, 5, False), (8, 8192, 5, False), (32, 8192, 5, True), (41, 1024, 0, False),
            (15, 8225, 5, False), (4, 13087, 0, False), (50, 1023, 5, True), (7, 40, 3, False))


def measure(torch, fn, stream, *, unroll=8, repeat=8, rounds=7):
    npu = torch.npu
    expected = fn()
    stream.synchronize()
    graph = npu.NPUGraph()
    with npu.graph(graph, stream=stream):
        for _ in range(unroll):
            out = fn()
    try:
        for _ in range(4):
            graph.replay()
        stream.synchronize()
        if not torch.equal(expected, out):
            raise ValueError("graph replay differs from direct execution")
        a, b = (npu.Event(enable_timing=True) for _ in range(2))
        times = []
        for _ in range(rounds):
            a.record(stream)
            for _ in range(repeat):
                graph.replay()
            b.record(stream)
            stream.synchronize()
            times.append(a.elapsed_time(b) * 1000 / (repeat * unroll))
        return dict(median_us=median(times), min_us=min(times), max_us=max(times), samples_us=times)
    finally:
        stream.synchronize()
        graph.reset()


def trial(torch, operator, shape):
    f = torch.nn.functional
    batch, frames, channels = shape
    x = torch.randn(shape).half()
    weights = (torch.randn(10, channels) * .3).half()
    if batch > 1:
        x[0].zero_()
        x[-1].mul_(2.)
    kernel = weights[:9].T.contiguous()[:, None]
    bias = weights[9].contiguous()
    ref = f.conv1d(x.float().transpose(1, 2), kernel.float(), bias.float(), groups=channels, padding=4)
    ref = f.silu(ref.half().float()).half().transpose(1, 2)
    data, packed, taps, offset = (v.to(operator.device) for v in (x, weights, kernel, bias))

    def native():
        z = f.conv1d(data.transpose(1, 2), taps, offset, groups=channels, padding=4)
        return f.silu(z.transpose(1, 2))

    def fused():
        return operator.apply(data, packed)

    got = fused().cpu()
    torch.testing.assert_close(got, ref, rtol=.002, atol=.001)
    diffs = (got.float() - ref.float()).abs()
    item = dict(shape=shape, cpu_max=float(diffs.max()), cpu_mae=float(diffs.mean()),
                changed=int(diffs.ne(0).sum()))
    if frames >= 64:
        direct = native().cpu()
        torch.testing.assert_close(got, direct, rtol=.002, atol=.001)
        item["npu_max"] = float((got.float() - direct.float()).abs().max())
        stream = torch.npu.Stream(device=operator.device)
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            item["native"] = measure(torch, native, stream)
            item["fused"] = measure(torch, fused, stream)
            item["speedup"] = item["native"]["median_us"] / item["fused"]["median_us"]
    return item


CAUSAL = ((1, 1, 128), (3, 2, 256), (2, 7, 384), (3, 8, 128), (2, 31, 512),
          (2, 32, 1024), (3, 33, 1024), (2, 65, 768), (1, 1, 1024), (4, 4, 1024),
          (4, 14, 1024), (16, 14, 1024), (8, 28, 1024))


def causal_trial(torch, operator, shape):
    """A view into a multi-layer snapshot with padding on both sides of the history."""
    f = torch.nn.functional
    batch, frames, channels = shape
    x = torch.randn(shape).half()
    base = torch.randn(batch, 17, channels).half()
    weights = (torch.randn(10, channels) * .3).half()
    if frames % 2 == 0:
        weights[-1].zero_()
    w = weights[:9].T.contiguous()[:, None]
    bias = weights[-1]
    data, packed, state, taps, offset = (v.to(operator.device) for v in (x, weights, base, w, bias))
    history = state[:, 5:13]

    def native():
        z = torch.cat((history.transpose(1, 2), data.transpose(1, 2)), dim=2)
        return f.conv1d(z, taps, offset, groups=channels).transpose(1, 2), z[:, :, -8:].contiguous()

    def fused():
        return operator.apply_causal(data, packed, history)

    item = dict(shape=shape)
    for cached in (False, True):
        prefix = base[:, 5:13] if cached else torch.zeros_like(base[:, :8])
        joined = torch.cat((prefix, x), dim=1)
        expected = f.conv1d(joined.transpose(1, 2).float(), w.float(), bias.float(), groups=channels)
        actual, saved = fused() if cached else operator.apply_causal(data, packed, None)
        if cached:
            torch.testing.assert_close(saved.cpu(), joined[:, -8:], rtol=0, atol=0)
        elif saved is not None:
            raise ValueError("unexpected causal history on an offline request")
        expected = expected.half().transpose(1, 2)
        torch.testing.assert_close(actual.cpu(), expected, rtol=.002, atol=.001)
        item["cached_max" if cached else "whole_max"] = float((actual.cpu().float() - expected).abs().max())
    torch.testing.assert_close(state.cpu(), base, atol=0, rtol=0)
    item["exact_history"] = True
    if channels == 1024:
        direct, saved = native()
        torch.testing.assert_close(actual.cpu(), direct.cpu(), rtol=.002, atol=.001)
        torch.testing.assert_close(saved.cpu().transpose(1, 2), joined[:, -8:], rtol=0, atol=0)
        item.update(timed(torch, operator, native=lambda: native()[0], fused=lambda: fused()[0]))
    return item


def timed(torch, operator, **functions):
    stream = torch.npu.Stream(device=operator.device)
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        return {k: measure(torch, f, stream) for k, f in functions.items()}


GATES = ((1, 16), (2, 112), (3, 144), (9, 528), (33, 1040), (65, 1024), (2, 32768),
         (1, 640), (4, 640), (8, 640), (32, 640))


def activation_scan(torch, operator):
    """Separate FP16 sigmoid and tanh with exact identities in the unused gates."""
    rnn = SimpleNamespace(proj_size=0, hidden_size=1024)
    pred = SimpleNamespace(dec_rnn=SimpleNamespace(lstm=rnn))
    head = SimpleNamespace(kind="tdt", decoder=SimpleNamespace(prediction=pred))
    all_values = torch.arange(65536).short().view(torch.float16).reshape(64, 1024)
    finite = all_values.isfinite()
    x = all_values.masked_fill(~finite, 0).to(operator.device)
    zero, one = torch.zeros_like(x), torch.full_like(x, 60000)
    emit = torch.ones(len(x), dtype=torch.bool, device=operator.device)
    results = {}
    for name, gates, ref in [("sigmoid", (x, zero, zero, one), x.sigmoid()),
                             ("tanh", (one, zero, zero, x), x.tanh())]:
        after_h, after_c = torch.empty_like(x), torch.empty_like(x)
        operator.gate(head, torch.cat(gates, dim=1), zero, zero, emit, after_h, after_c)
        diff = (after_c.cpu().float()-ref.cpu().float()).abs()[finite]
        changed = all_values[finite][diff != 0].float()
        results[name] = dict(elements=len(diff), changed=len(changed), max_abs=float(diff.max()),
                             first=changed[:8].tolist(),
                             extent=[float(changed.min()), float(changed.max())] if len(changed) else None)
    return results


def gate_trial(torch, operator, shape):
    b, width = shape
    rnn = SimpleNamespace(proj_size=0, hidden_size=width)
    pred = SimpleNamespace(dec_rnn=SimpleNamespace(lstm=rnn))
    head = SimpleNamespace(kind="rnnt", decoder=SimpleNamespace(prediction=pred))
    affine = (torch.randn(b, 4*width)*3).half()
    affine[0, :4] = torch.tensor([-60000., -12., 12., 60000.])
    mask = torch.arange(b) % 3 != 1
    affine[~mask] = float("nan")
    old_h, old_c = torch.randn(2, b, width).half()
    x, h, c, emit = (v.to(operator.device) for v in (affine, old_h, old_c, mask))

    def native():
        ifo, g = x.split((3*width, width), dim=-1)
        i, f, o = ifo.sigmoid().chunk(3, dim=-1)
        cell = f*c + i*g.tanh()
        state = o*cell.tanh()
        return torch.where(emit[:, None], state, h), torch.where(emit[:, None], cell, c)

    def fused():
        a, z = torch.empty_like(h), torch.empty_like(c)
        operator.gate(head, x, h, c, emit, a, z)
        return a, z

    item = dict(shape=shape, elements=2*b*width, changed=0, max_abs=0.)
    for got, ref, old in zip(fused(), native(), (old_h, old_c), strict=True):
        cpu, target = got.cpu(), ref.cpu()
        torch.testing.assert_close(cpu[~mask], old[~mask], rtol=0, atol=0)
        torch.testing.assert_close(cpu, target, rtol=.002, atol=.002)
        item["changed"] += int(cpu.ne(target).sum())
        item["max_abs"] = max(item["max_abs"], float((cpu.float()-target.float()).abs().max()))
    for data, orig in zip((x, h, c, emit), (affine, old_h, old_c, mask), strict=True):
        torch.testing.assert_close(data.cpu(), orig, equal_nan=True, rtol=0, atol=0)
    if width == 640:
        item.update(timed(torch, operator, native=lambda: native()[0], fused=lambda: fused()[0]))
    return item


def gather_trial(torch, operator, shape):
    batch, frames, channels = shape
    head = SimpleNamespace(kind="tdt", blank=8192, durations=(0, 1, 2, 3, 4), limit=10)
    source = torch.randn(shape, dtype=torch.float16)
    pred = torch.randn(batch, channels, dtype=torch.float16)
    n = torch.randint(0, frames+1, (batch,))
    now = torch.randint(0, frames+2, (batch,))
    if batch > 2:
        now[0] = 1 << 34
        n[1] = 0
    now[-1], n[-1] = frames-1, frames
    active = now < n
    expected = source[torch.arange(batch), torch.where(active, now, 0)] + pred
    x, t, length, p = (v.to(operator.device) for v in (source, now, n, pred))
    offsets = torch.arange(batch, device=operator.device)*frames

    def expanded():
        index = torch.where(t < length, t, 0)[:, None, None].expand(-1, 1, channels)
        return x.gather(1, index).squeeze(1) + p

    def flat():
        index = torch.where(t < length, t, 0) + offsets
        return x.flatten(0, 1).index_select(0, index) + p

    def fused():
        return operator.gather(head, x, t, length, p)[1]

    if not torch.equal(operator.gather(head, x, t, length, p)[0].cpu(), active):
        raise ValueError("gather activity differs")
    for method in (expanded, flat, fused):
        torch.testing.assert_close(method().cpu(), expected, rtol=0, atol=0)
    row = dict(shape=shape, exact=True)
    if frames == 224:
        row.update(timed(torch, operator, expanded=expanded, flat=flat, fused=fused))
    return row


def decision_trial(torch, operator, shape):
    from models.transducer.decoding import _Transducer
    batch, blank, bins, lookup = shape
    table = (0, 1, 2, 4, 7) if lookup else tuple(range(bins))
    head = SimpleNamespace(kind="tdt" if bins else "rnnt", blank=blank, durations=table,
                           limit=3, _lookup=lookup)
    scores = torch.randn(batch, blank+1+bins).half()
    for i in range(batch):
        if i % 5 == 1:
            scores[i].zero_()
        elif i % 5 == 2:
            scores[i, [min(blank-1, 2+i*13), blank]] = 8
        elif i % 5 == 3:
            scores[i, blank] = 8
        if bins and not i % 3:
            scores[i, blank+1] = 9
    time = torch.arange(batch) * 9
    values = (scores, torch.rand(batch) > .16, time, torch.arange(batch) % 4,
              torch.tensor(table) if lookup else time)
    inputs = tuple(v.to(operator.device) for v in values)

    def native():
        return _Transducer._decision(head, *inputs)

    def fused():
        return operator.decide(head, *inputs)

    expected = _Transducer._decision(head, *values)
    for method in (native, fused):
        for x, y in zip(method(), expected, strict=True):
            torch.testing.assert_close(x.cpu(), y, atol=0, rtol=0)
    row = dict(shape=shape, exact=True)
    hidden = 640 if blank == 8192 else {1024: 16, 8225: 528, 40: 16384}.get(blank, 128)
    embedding = torch.randn(blank + 1, hidden).half()
    previous = torch.randn(batch, hidden).half()
    table_weight = embedding.to(operator.device)
    h0 = previous.to(operator.device)
    head.gates_packed = True
    head.decoder = SimpleNamespace(prediction=SimpleNamespace(embed=SimpleNamespace(weight=table_weight)))

    def separate():
        return torch.cat((torch.nn.functional.embedding(fused()[0], table_weight), h0), dim=1)

    def paired():
        return operator.decide_input(head, *inputs, h0)

    pair = torch.cat((embedding[expected[0]], previous), dim=1)
    for x, y in zip(paired(), (*expected, pair), strict=True):
        torch.testing.assert_close(x.cpu(), y, atol=0, rtol=0)
    torch.testing.assert_close(separate().cpu(), pair, atol=0, rtol=0)
    row.update(paired_exact=True, hidden=hidden)
    if blank == 8192:
        row.update(timed(torch, operator, native=lambda: native()[-1], fused=lambda: fused()[-1],
                         separate=separate, paired=lambda: paired()[-1]))
    if batch >= 7:
        scores[0, blank//2] = float("nan")
        scores[1, 0] = float("inf")
        scores[2, 1] = -float("inf")
        scores[3, :blank+1] = -float("inf")
        if bins:
            scores[4, -2] = float("nan")
            scores[5, -2] = float("inf")
            scores[6, -1] = -float("inf")
        values[1][:7] = True
        inputs = tuple(v.to(operator.device) for v in values)
        invalid = _Transducer._decision(head, *values)[-1][:7, 0] == -2
        if not torch.equal(fused()[-1][:7, 0].cpu() == -2, invalid):
            raise ValueError("nonfinite decision differs from reference")
        if not torch.equal(paired()[-2][:7, 0].cpu() == -2, invalid):
            raise ValueError("nonfinite paired decision differs from reference")
        row["invalid_checked"] = 7
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--kernel-dir", required=True, type=Path)
    parser.add_argument("--expected-kernel-id")
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()
    import torch
    import torch_npu
    from kernels.temporal import Temporal
    from sdk.nvidia_speech import _base_format

    device = torch.device(args.device)
    if device.type != "npu" or device.index is None:
        parser.error("provide an indexed Ascend device")
    torch.set_num_threads(2)
    torch.manual_seed(1455)
    with torch.inference_mode(), _base_format(device):
        operator = Temporal(torch, args.kernel_dir, device, args.expected_kernel_id)
        result = dict(device=torch.npu.get_device_name(device.index), torch=torch.__version__,
                      torch_npu=torch_npu.__version__, kernel_id=operator.kernel_id,
                      precision="float16", scope="isolated_device_kernel_only",
                      results=[trial(torch, operator, shape) for shape in SHAPES],
                      gather=[gather_trial(torch, operator, shape) for shape in GATHER],
                      gates=[gate_trial(torch, operator, shape) for shape in GATES],
                      activation_scan=activation_scan(torch, operator),
                      decision=[decision_trial(torch, operator, shape) for shape in DECISION],
                      causal=[causal_trial(torch, operator, shape) for shape in CAUSAL])
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
