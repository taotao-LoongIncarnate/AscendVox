"""Measure HiFT harmonic noise input choices outside the serving process.

With no model, only time host-side random draws using synthetic mixer weights.
With --model-dir use the real 24 kHz vocoder. Pass --device npu:0 only on an
idle device. Optional --reference files provide real local mel features.
This probe stores aggregate measurements only. It does not change the SDK.
"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--reference", type=Path, action="append", default=[])
    p.add_argument("--device", default="cpu")
    p.add_argument("--frames", type=int, nargs="+", default=[44, 108, 208])
    p.add_argument("--widths", type=int, nargs="+", default=[1, 2])
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    npu = args.device != "cpu"
    if (npu or args.reference) and not args.model_dir:
        p.error("NPU and reference runs require --model-dir")
    if args.repeat < 1 or args.threads < 1:
        p.error("positive repeat and threads required")
    root = args.stage / "app" if args.stage else Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.resolve(strict=True)))
    import torch
    from models.cosyvoice2.hift import HiFT, HiFTGraph, HOP
    from models.cosyvoice2.limits import HIFT_BATCH_FRAMES, OVERLAP
    cases = [(b, n) for n in args.frames for b in args.widths]
    if any(n <= OVERLAP or b < 1 or b * n > HIFT_BATCH_FRAMES for b, n in cases):
        p.error("positive widths, more than eight frames and at most 1024 frames per batch")
    if npu and not (args.device.startswith("npu:") and args.device[4:].isdecimal()):
        p.error("use cpu or npu:N")
    args.output.mkdir(mode=0o700)
    torch.set_num_threads(args.threads)
    stream = None
    if npu:
        from sdk.cosyvoice2 import use_npu_base_format
        use_npu_base_format(args.device)
    device = torch.device(args.device)
    if npu:
        torch.npu.set_device(device)
        stream = torch.npu.Stream(device=device)

    def now():
        if npu:
            stream.synchronize()
        return perf_counter_ns() / 1e6

    def random(seed):
        return torch.Generator(device="cpu").manual_seed(seed)

    def load():
        model = None
        records = []
        identity = None
        if args.model_dir:
            from models.cosyvoice2.inventory import inspect_model
            from models.cosyvoice2.weights import load_state
            inv = inspect_model(args.model_dir)
            state = load_state(inv, "hift")
            model = HiFT({k: v.float() for k, v in state.items()}).eval()
            inv.verify()
            identity = inv.weights
            weight = model.harmonics.weight.detach().reshape(9).double()
            if args.reference:
                from models.cosyvoice2.frontend import _matcha, _read, _resample
                for path in args.reference:
                    wav, rate = _read(path)
                    records.append(_matcha(_resample(wav, rate, 24000))[0].T.contiguous())
        else:
            weight = torch.tensor([.39, -.61, .2, .51, -.9, .17, .11, -.37, .82], dtype=torch.float64)
        norm = weight.norm()
        if not torch.isfinite(norm):
            raise ValueError("invalid harmonic mixer")
        unit = (weight / norm if norm else torch.zeros_like(weight)).float()
        if model is not None:
            model.to(device)
        return model, records, identity, unit

    class Source:
        """Feed prepared inputs to the existing fixed-shape graph implementation."""

        def __init__(self, model, directions):
            self.model = model
            self.fourier, self.multiples = model.fourier, model.multiples
            self._render = model._render
            self.directions = directions

        def _draw(self, rows, samples, noise):
            expected = 1 if self.directions is not None else 9
            if noise.shape != (rows, samples, expected):
                raise ValueError("wrong number of noise inputs")
            return noise

        def _excite(self, mel, noise):
            if self.directions is not None:
                noise = noise * self.directions
            return self.model._excite(mel, noise)

    def draw(mode, samples, generators, unit):
        def one(rng):
            if mode in ("dense", "scalar"):
                return torch.randn(1, samples, 9 if mode == "dense" else 1, generator=rng)
            noise = HiFT._noise(1, samples, rng)
            if mode == "projected":
                return (noise * unit).sum(dim=-1, keepdim=True)
            return noise

        if len(generators) == 1:
            return one(generators[0])
        return torch.cat([one(g) for g in generators])

    def compare(x, y):
        diff = x - y
        ref = x.flatten(1).norm(dim=-1)
        error = diff.flatten(1).norm(dim=-1)
        # 20 ms windows. Include silence, with a floor only for zero vectors.
        def features(a):
            frames = a.reshape(a.size(0), -1, HOP)
            return torch.fft.rfft(frames * torch.hann_window(HOP)).abs().flatten(1)
        similarity = torch.nn.functional.cosine_similarity(features(x), features(y), dim=-1)
        return dict(max_abs=float(diff.abs().max()), rms=float(diff.square().mean().sqrt()),
                    min_magnitude_cosine=float(similarity.min()),
                    max_relative_l2=float((error / ref.clamp_min(1e-8)).max()))

    def inputs(records, width, frames):
        g = random(9103 + frames)
        if records:
            mels = []
            for i in range(width):
                mel = records[i % len(records)]
                start = (i * 13 + 9) % mel.size(1)
                mels.append(mel[:, (start + torch.arange(frames)) % mel.size(1)])
            mel = torch.stack(mels)
        else:
            mel = torch.randn(width, 80, frames, generator=g) * 1.75 - 5
        previous = [torch.randn(1, 1, OVERLAP * HOP, generator=g).mul_(.05).to(device)
                    if i % 2 else None for i in range(width)]
        return mel.to(device), previous

    def measure(model, records, unit, width, frames):
        samples = frames * HOP
        modes = ("standard", "projected", "dense", "scalar")
        slots = {}
        if model is not None:
            mel, previous = inputs(records, width, frames)
        try:
            if model is not None:
                for channels in (9, 1):
                    direction = unit.to(device) if channels == 1 else None
                    slot = HiFTGraph(Source(model, direction), width, frames)
                    slots[channels] = slot
                    if channels == 1:
                        slot.noise = slot.noise.new_zeros((width, samples, 1))
                    if npu:
                        slot.capture(stream)
            stats = {m: [] for m in modes}
            # A balanced rotation exposes each route to all four positions.
            # Round -1 warms both physical graphs and is excluded.
            for j in range(-1, args.repeat):
                offset = j % len(modes)
                values = {}
                for mode in modes[offset:] + modes[:offset]:
                    generators = [random(190003 + 193 * j + i) for i in range(width)]
                    start = now()
                    noise = draw(mode, samples, generators, unit)
                    prepared = perf_counter_ns() / 1e6
                    if model is not None:
                        slot = slots[noise.size(-1)]
                        wave, source = slot(mel, noise, previous)
                        wave = wave.cpu()
                    end = now()
                    record = dict(draw_ms=prepared - start, total_ms=end - start,
                                  input_bytes=noise.numel() * noise.element_size())
                    if model is not None:
                        # Keep source readback and metrics outside the timed interval.
                        source = source.cpu().clone()
                        if (wave.shape != (width, samples) or source.shape != (width, 1, samples)
                                or not torch.isfinite(wave).all() or not torch.isfinite(source).all()):
                            raise RuntimeError("invalid vocoder output")
                        for i, tail in enumerate(previous):
                            if tail is not None and not torch.equal(source[i, :, :OVERLAP * HOP], tail.cpu()[0]):
                                raise RuntimeError("history changed")
                        values[mode] = wave.clone(), source
                        record["vocoder_and_io_ms"] = end - prepared
                    if j >= 0:
                        stats[mode].append(record)
                if j >= 0 and model is not None:
                    for mode in modes[1:]:
                        for name, ref, actual in zip(("wave", "source"), values["standard"],
                                                     values[mode], strict=True):
                            stats[mode][-1][name] = compare(ref, actual)
            result = {}
            for mode, rows in stats.items():
                base = stats["standard"]
                result[mode] = dict(median_ms=median(r["total_ms"] for r in rows),
                                    paired_saving_ms=median(b["total_ms"] - r["total_ms"]
                                                            for b, r in zip(base, rows, strict=True)),
                                    trials=rows)
            return result
        finally:
            if npu:
                stream.synchronize()
            for slot in slots.values():
                slot.close()

    with torch.inference_mode(), (torch.npu.stream(stream) if npu else nullcontext()):
        model, records, identity, unit = load()
        with (args.output / "measurements.jsonl").open("x", encoding="utf8") as out:
            for width, frames in cases:
                results = measure(model, records, unit, width, frames)
                item = dict(width=width, frames=frames, device=str(device), torch=torch.__version__,
                            threads=args.threads, weights=identity, reference_count=len(records),
                            graph=npu, draws_only=model is None, results=results)
                print(json.dumps(item, allow_nan=False), file=out, flush=True)
                print(width, frames, {k: round(v["median_ms"], 3) for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    main()
