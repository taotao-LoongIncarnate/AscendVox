"""Try exact per-order HiFT noise reuse. Default is a synthetic host probe only.

For the card experiment supply the model, an approved voice pack plus its
digest, a trusted offline JSONL order, --device npu:N and a new --output.
No data, RNG states or caches move between runs. Generated WAVs stay in the
private output directory so that matched signals can be assessed afterwards.
--direct compares the original sampler to scalar and dense Gaussian draws.
These candidates preserve neither the original RNG state nor exact samples.
"""
import argparse
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import Lock


class SharedDraws:
    """One private worker pool view. Calls never wait on a task queued behind them."""

    def __init__(self, pool, function, limit, policy):
        self.pool, self.draw, self.limit, self.policy = pool, function, limit, policy
        self.rows = OrderedDict()
        self.served = OrderedDict()
        self.lock = Lock()
        self.used = self.peak = self.tries = self.hits = self.saved = self.waits = 0

    def submit(self, fn, rows, samples, rng):
        if fn is not self.draw or rows != 1 or rng.device.type != "cpu" or samples * 36 > self.limit:
            return self.pool.submit(fn, rows, samples, rng)
        return self.pool.submit(self.sample, samples, rng)

    def sample(self, samples, rng):
        # Equality includes the complete generator state, including any
        # cached normal variate. Seed or text equality alone is insufficient.
        key = (samples, rng.get_state().numpy().tobytes())
        size = samples * 9 * 4
        with self.lock:
            self.tries += 1
            entry = self.rows.get(key)
            leader = entry is None
            if leader:
                while self.used + size > self.limit:
                    first = next(iter(self.served or self.rows))
                    self.served.pop(first, None)
                    del self.rows[first]
                    self.used -= first[0] * 36
                entry = self.rows[key] = Future()
                self.used += size
                self.peak = max(self.peak, self.used)
            else:
                self.rows.move_to_end(key)
                if self.policy == "served":
                    self.served[key] = True
                    self.served.move_to_end(key)
                self.waits += int(not entry.done())
        if leader:
            try:
                block = self.draw(1, samples, rng)
                if block.numel() * block.element_size() != size:
                    raise ValueError("expected a nine-channel FP32 noise block")
                final = rng.get_state()
            except BaseException:
                with self.lock:
                    if self.rows.get(key) is entry:
                        del self.rows[key]
                        self.served.pop(key, None)
                        self.used -= size
                entry.set_result(None)
                raise
            entry.set_result((block, final))
            return block
        pair = entry.result()
        if pair is None:
            return self.draw(1, samples, rng)
        block, final = pair
        rng.set_state(final)
        with self.lock:
            self.hits += 1
            self.saved += size
        # Only HiFT reads this tensor. Each row has separate phase, pitch,
        # previous excitation, voice conditioning, waveform and generator.
        return block

    def summary(self):
        with self.lock:
            return dict(policy=self.policy, lookups=self.tries, hits=self.hits, in_flight=self.waits,
                        skipped_draw_bytes=self.saved, peak_payload=self.peak, limit=self.limit)


class DirectDraws:
    """Test only. Changes the sequence of random numbers, including for fixed seeds."""

    def __init__(self, pool, draw, model, policy):
        import torch
        self.pool, self.reference, self.model = pool, draw, model
        self.policy = policy
        self.width = 1 if policy == "scalar" else 9
        self.rows = self.transferred = self.prefetched = 0
        self.lock = Lock()
        weight = model.harmonics.weight.detach().reshape(9).cpu().double()
        norm = weight.norm()
        if not torch.isfinite(norm):
            raise ValueError("invalid harmonic mixer")
        # The linear mixer observes only the projection onto its weight.
        # Isotropic Gaussian noise has one unit normal in that direction.
        unit = weight / norm if norm else torch.zeros_like(weight)
        self.unit = unit.float().to(model.multiples.device)

    def draw(self, samples, generator):
        import torch
        return torch.randn(1, samples, self.width, generator=generator)

    def submit(self, fn, rows, samples, rng):
        if fn is not self.reference or rows != 1:
            raise ValueError("expected an independent HiFT stream")
        with self.lock:
            self.prefetched += 1
        return self.pool.submit(self.draw, samples, rng)

    def source(self, mel, rng):
        import torch
        from models.cosyvoice2.hift import HOP
        samples = mel.shape[-1] * HOP

        def one(g):
            block = g.result() if isinstance(g, Future) else self.draw(samples, g)
            if block.shape != (1, samples, self.width):
                raise ValueError("prefetch and mel shape mismatch")
            return block

        if isinstance(rng, (tuple, list)):
            if len(rng) != len(mel):
                raise ValueError("expected one generator per row")
            raw = torch.cat([one(g) for g in rng])
        elif len(mel) == 1:
            raw = one(rng)
        else:
            raise ValueError("expected a batch of independent requests")
        self.transferred += raw.numel() * raw.element_size()
        self.rows += len(mel)
        data = raw.to(mel.device)
        return self.model._excite(mel, data * self.unit if self.width == 1 else data)

    def summary(self):
        return dict(policy=self.policy, rows=self.rows, bytes=self.transferred, prefetched=self.prefetched)


def host_probe(torch, draw):
    def streams():
        return [torch.Generator().manual_seed(s) for s in (91, 91, 82, 82, 91, 91, 82, 82)]

    output = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for policy in ("lru", "served"):
            reference, actual = streams(), streams()
            # The first round is identical by seed. The second divides
            # each seed across lengths. The third has matching lengths
            # after different prior draws. The last forces eviction.
            cache = SharedDraws(pool, draw, 1 << 20, policy)
            for lengths in ([16] * 8, [10, 10, 10, 10, 17, 17, 17, 17], [12] * 8, [44] * 8):
                jobs = [cache.submit(draw, 1, frames * 480, rng)
                        for frames, rng in zip(lengths, actual, strict=True)]
                for future, frames, base, rng in zip(jobs, lengths, reference, actual, strict=True):
                    expected = draw(1, frames * 480, base)
                    if not (torch.equal(future.result(), expected) and torch.equal(base.get_state(), rng.get_state())):
                        raise RuntimeError("noise or post-draw state changed")
            row = cache.summary()
            if not row["hits"] or row["peak_payload"] > row["limit"]:
                raise RuntimeError("cache not exercised")
            output.append(row)
    return output


@contextmanager
def binding(engine, draw, mib, policy):
    # Only an isolated benchmark engine can be bound, between two orders.
    pool = engine._noise_pool
    if pool is None:
        raise ValueError("expected the offline pipeline")
    if policy in ("dense", "scalar"):
        from unittest.mock import patch
        if engine.hift_graphs:
            raise ValueError("direct draw probe needs the offline vocoder")
        variant = DirectDraws(pool, draw, engine.hift, policy)
        with (patch.object(engine.hift, "source", variant.source),
              patch.object(engine, "_noise_pool", variant)):
            yield variant
        return
    cache = None
    if policy != "standard":
        cache = SharedDraws(pool, draw, mib << 20, policy)
        engine._noise_pool = cache
    try:
        yield cache
    finally:
        engine._noise_pool = pool


def measure(args, torch, draw):
    from offline.tts import run_orders
    from sdk.cosyvoice2 import CosyVoice2, use_npu_base_format
    args.output.mkdir(mode=0o700)
    use_npu_base_format(args.device)
    options = dict(device=args.device, precision="bf16", profile="graph", fast_decode=True,
                   continuous=True, batch_wait_ms=1, max_batch=8, flow_batch_size=4,
                   flow_steps=4, flow_schedule="multistep", flow_graph_precision="fp16",
                   flow_graph_frames=(224, 320, 448, 832, 1088, 1792), flow_encoder_graph=True,
                   prefill_graph_lengths=tuple(range(14, 26)), offline_pipeline=True)
    with CosyVoice2(args.model_dir, **options) as cv, (args.output / "results.jsonl").open("x") as log:
        cv.load_voice_pack(args.voice_pack, sha256=args.pack_sha256)
        # Use the same validated order interface for warm-up. Retain only
        # the WAVs from timed rounds. No partially selected rows are run.
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=args.output) as warm:
            first = run_orders(cv, args.order, Path(warm) / "warm", workers=args.workers,
                               reuse_speech_tokens=True)
            if first["failed"] or not first["completed"]:
                raise RuntimeError("warm-up did not complete")
        previous = None
        modes = ["standard", "scalar", "dense"] if args.direct else ["standard", "lru", "served"]
        for i, policy in enumerate(modes + modes[::-1]):
            target = args.output / f"trial-{i}-{policy}"
            cv.execution_counts(reset=True)
            with binding(cv.model, draw, args.mib, policy) as cache:
                report = run_orders(cv, args.order, target, workers=args.workers, reuse_speech_tokens=True)
                if report["failed"] or report["completed"] != first["completed"]:
                    raise RuntimeError("incomplete measured order")
                stats = None if cache is None else cache.summary()
            files = [(r["frames"], sha256((target / r["file"]).read_bytes()).digest()) for r in report["rows"]]
            if previous is None:
                previous = files
            aligned = sum(a[0] == b[0] for a, b in zip(previous, files, strict=True))
            exact = sum(a == b for a, b in zip(previous, files, strict=True))
            result = dict(trial=i, policy=policy, workers=args.workers, config=options,
                          seconds=report["wall_s"], audio_s=report["audio_s"],
                          speed=report["audio_s_per_s"], completed=len(files), failed=report["failed"],
                          same_duration=aligned, identical=exact, cache=stats,
                          tokens=report["speech_tokens"], counters=cv.execution_counts())
            print(json.dumps(result, allow_nan=False), file=log, flush=True)
            print(i, policy, result["seconds"], result["speed"], exact, stats, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--voice-pack", type=Path)
    p.add_argument("--pack-sha256")
    p.add_argument("--order", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--mib", type=int, default=64)
    p.add_argument("--direct", action="store_true", help="compare RNG alternatives on the card")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    card = args.device.startswith("npu:") and args.device[4:].isdecimal()
    required = (args.model_dir, args.voice_pack, args.pack_sha256, args.order, args.output)
    if not ((args.device == "cpu" and not args.direct and not any(required)) or (card and all(required))):
        p.error("use the default host probe or supply every device input and a new output directory")
    if not 1 <= args.workers <= 32 or not 1 <= args.mib <= 1024:
        p.error("expected 1–32 workers and a cache of 1–1024 MiB")
    root = args.stage / "app" if args.stage else Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.resolve(strict=True)))
    import torch
    from models.cosyvoice2.hift import HiFT
    torch.set_num_threads(4)
    print(json.dumps(host_probe(torch, HiFT._noise)))
    if card:
        measure(args, torch, HiFT._noise)


if __name__ == "__main__":
    main()
