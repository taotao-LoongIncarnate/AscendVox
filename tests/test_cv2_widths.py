"""Measure physical Flow widths with seeded features on one idle Ascend card.

Pass --model-dir and a fresh --output directory. Each row reports one real
batch size and graph width at a fixed mel extent. Capture and the first
execution are excluded from the five alternating timing passes. The error
columns compare each active row to the same row in a full four-request graph.

Repeat --pair-frames SMALL LARGE to time an interleaved four-row offline
batch against two serial pairs. This mode scores the generated suffix only.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--frames", type=int, nargs="+", default=[224, 320, 448, 832, 1088, 1792])
    parser.add_argument("--pair-frames", nargs=2, type=int, action="append", metavar=("SMALL", "LARGE"),
                        help="compare a full batch to two equal-width pairs using these frame buckets")
    parser.add_argument("--steps", type=int, choices=(4, 6, 10), default=4)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.pair_frames and any(a > b or a % 2 or b % 2 or a not in args.frames or b not in args.frames
                                for a, b in args.pair_frames):
        parser.error("need two even sizes from --frames with SMALL <= LARGE")
    root = args.stage / "app" if args.stage else Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.resolve(strict=True)))
    import torch
    from models.cosyvoice2.encoder_graph import graph_encoder
    from models.cosyvoice2.flow import Flow
    from models.cosyvoice2.flow_graph import FlowGraph, graph_estimator
    from models.cosyvoice2.inventory import inspect_model
    from models.cosyvoice2.weights import load_state
    from models.cosyvoice2.limits import frame_buckets
    from sdk.cosyvoice2 import use_npu_base_format

    grid = frame_buckets(args.frames)
    args.output.mkdir(mode=0o700)
    torch.set_num_threads(4)
    use_npu_base_format(args.device)
    device = torch.device(args.device)
    stream = torch.npu.Stream(device=device)
    rng = torch.Generator().manual_seed(917)
    inventory = inspect_model(args.model_dir)

    def now():
        torch.npu.synchronize(device)
        return time.perf_counter_ns() / 1e6

    with torch.inference_mode(), (args.output/"measurements.jsonl").open("x") as out:
        data = load_state(inventory, "flow")
        flow = Flow({k: v.float() for k, v in data.items()}, chunk_size=inventory.chunk_size,
                    steps=args.steps, schedule={4: "multistep", 6: "fitted", 10: "cosine"}[args.steps]).eval()
        del data
        compute = graph_estimator(flow, "fp16").to(device)
        flow.to(device)
        inventory.verify()
        encoder = graph_encoder(flow, max(grid))

        def inputs(frames, final):
            prompt = min(87, frames // 4)
            count = frames // 2 - prompt + (0 if final else 3)
            return (torch.randint(6561, (1, count), dtype=torch.int32, generator=rng).to(device),
                    torch.randint(6561, (1, prompt), dtype=torch.int32, generator=rng).to(device),
                    torch.randn(1, prompt * 2, 80, generator=rng).to(device),
                    torch.randn(1, 192, generator=rng).to(device), final)

        def measure(extent):
            rows = [inputs(extent - shift, final) for shift, final in ((0, False), (12, True), (4, False), (8, True))]

            slots = {}

            def solve(width, used):
                graph = slots[width]
                conditions = graph.encoder_graph.prepare_many(flow, rows[:used])
                return graph.solve_many(flow, conditions)

            measurements = {(1, 1): [], (2, 2): [], (4, 2): [], (4, 3): [], (4, 4): []}
            try:
                start = now()
                for width in (1, 2, 4):
                    graph = FlowGraph(flow, extent, compute=compute, width=width, precision="fp16", encoder=encoder)
                    torch.npu.synchronize(device)
                    graph.capture(stream)
                    slots[width] = graph
                capture_ms = now() - start
                values = {}
                for i in range(args.repeat + 1):
                    for key in (measurements if i % 2 else reversed(measurements)):
                        t0 = now()
                        y = solve(*key)
                        dt = now() - t0
                        if i:
                            measurements[key].append(dt)
                        else:
                            values[key] = [v.cpu() for v in y]
                for (width, used), costs in measurements.items():
                    pairs = list(zip(values[width, used], values[4, 4][:used], strict=True))
                    if not all(torch.isfinite(x).all() for pair in pairs for x in pair):
                        raise RuntimeError("nonfinite flows")
                    row = dict(
                        frames=extent, slots=width, real=used, steps=args.steps, repeat=args.repeat,
                        capture_ms=round(capture_ms, 3), allocated_mib=round(torch.npu.memory_allocated() / 2**20, 2),
                        median_ms=round(statistics.median(costs), 3), samples_ms=[round(x, 3) for x in costs],
                        peak=max(float((x - y).abs().amax()) for x, y in pairs),
                        rms=max(float((x - y).square().mean().sqrt()) for x, y in pairs))
                    print(json.dumps(row), file=out, flush=True)
                    print("result", extent, width, used, row["median_ms"], row["rms"], flush=True)
            finally:
                torch.npu.synchronize()
                for g in slots.values():
                    g.close()

        def measure_pairs(pairs):
            # Retain each captured shape once. The equal-size control reuses
            # a single two-row graph for both calls, exercising output ownership.
            slots = {}
            full = ((0, 1, 2, 3),)
            split = ((0, 2), (1, 3))

            def slot(width, extent):
                if (width, extent) not in slots:
                    g = FlowGraph(flow, extent, compute=compute, width=width, precision="fp16", encoder=encoder)
                    torch.npu.synchronize(device)
                    g.capture(stream)
                    slots[width, extent] = g
                return slots[width, extent]

            def render(route, rows):
                result = [None] * 4
                for graph, ids in route:
                    prepared = graph.encoder_graph.prepare_many(flow, [rows[i] for i in ids])
                    for i, mel in zip(ids, graph.solve_many(flow, prepared), strict=True):
                        result[i] = mel
                return result

            try:
                for small, large in pairs:
                    rows = [inputs(n, True) for n in (small - 12, large, small, large - 8)]
                    routes = (
                        [(slot(4, large), full[0])],
                        [(slot(2, small), split[0]), (slot(2, large), split[1])],
                    )
                    # Warm both paths before recording a single timing. Keep
                    # speech frames in request order, dropping the prompt.
                    values = []
                    for route in routes:
                        y = render(route, rows)
                        values.append([mel[..., row[2].shape[1]:].cpu()
                                       for mel, row in zip(y, rows, strict=True)])
                    errors = [x - y for x, y in zip(*values, strict=True)]
                    if not all(torch.isfinite(diff).all() for diff in errors):
                        raise RuntimeError("nonfinite paired flow")
                    costs = [[], []]
                    for i in range(args.repeat):
                        for idx in ((0, 1) if i % 2 == 0 else (1, 0)):
                            begin = now()
                            result = render(routes[idx], rows)
                            costs[idx].append(now() - begin)
                            del result
                    result = dict(small=small, large=large, steps=args.steps, repeat=args.repeat,
                                  four_ms=statistics.median(costs[0]), split_ms=statistics.median(costs[1]),
                                  paired_saving_ms=statistics.median(x - y for x, y in zip(*costs, strict=True)),
                                  samples_ms=costs, peak=max(float(d.abs().max()) for d in errors),
                                  rms=max(float(d.square().mean().sqrt()) for d in errors))
                    print(json.dumps(result, allow_nan=False), file=out, flush=True)
                    print("pair", small, large, round(result["paired_saving_ms"], 3), result["rms"], flush=True)
            finally:
                torch.npu.synchronize(device)
                for graph in slots.values():
                    graph.close()

        if args.pair_frames:
            measure_pairs(args.pair_frames)
        else:
            for extent in grid:
                measure(extent)


if __name__ == "__main__":
    main()
