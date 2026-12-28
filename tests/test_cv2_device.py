"""Opt-in flow equivalence and ragged-batch checks. No prompt data or audio is saved."""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter


def compare(x, reference, single):
    import torch
    if (not x.numel() or x.shape != reference.shape or x.shape != single.shape
            or not all(torch.isfinite(out).all() for out in (x, reference, single))):
        raise RuntimeError("invalid batched, reference or single-lane output")
    diff = x - reference
    values = (diff.abs().max().item(), diff.square().mean().sqrt().item(),
              (x - single).square().mean().sqrt().item(),
              torch.nn.functional.cosine_similarity(x.flatten(), reference.flatten(), dim=0).item())
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("nonfinite acoustic metric")
    return values


def run(options):
    root = Path(options.stage).resolve(strict=True) / "app" if options.stage else Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import torch
    from models.cosyvoice2.engine import _resolve
    from models.cosyvoice2.encoder_graph import graph_encoder
    from models.cosyvoice2.flow import Flow
    from models.cosyvoice2.flow_graph import FlowGraph, graph_estimator
    from models.cosyvoice2.inventory import inspect_model
    from models.cosyvoice2.weights import load_state

    device, _, _, _ = _resolve(options.device, "auto", "auto" if options.device == "cpu" else "graph")
    is_npu = device.type == "npu"
    if options.precision == "fp16" and not is_npu:
        raise ValueError("FP16 inference attention requires Ascend")
    inventory = inspect_model(options.model_dir)
    gen = torch.Generator().manual_seed(20261226)
    with torch.inference_mode():
        flow = Flow({k: v.float() for k, v in load_state(inventory, "flow").items()},
                    chunk_size=inventory.chunk_size, steps=options.steps).eval()
        compute = graph_estimator(flow, options.precision).to(device)
        flow.to(device)
        inventory.verify()
        stream = torch.npu.Stream(device=device) if is_npu else None
        extent = 512 if is_npu else 64
        sizes = ([(87, 41, False), (27, 143, True), (0, 256, True), (34, 128, False)] if is_npu else
                 [(8, 23, False), (6, 19, True), (0, 32, True), (9, 10, False)])
        encoder = graph_encoder(flow, extent) if options.encoder_graph else None
        batch = FlowGraph(flow, extent, width=4, compute=compute, precision=options.precision, encoder=encoder)
        single = FlowGraph(flow, extent, width=1, compute=compute, precision=options.precision, encoder=encoder)
        try:
            if is_npu:
                for graph in (single, batch):
                    torch.npu.synchronize(device)
                    graph.capture(stream)
            cases, reference, inputs = [], [], []
            for p, n, final in sizes:
                args = (torch.randint(6561, (1, n), dtype=torch.int32, generator=gen),
                        torch.randint(6561, (1, p), dtype=torch.int32, generator=gen),
                        torch.randn(1, p * 2, 80, generator=gen), torch.randn(1, 192, generator=gen))
                device_args = tuple(t.to(device) for t in args)
                inputs.append((*device_args, final))
                row = flow.prepare(*device_args, final=final)
                cases.append(row)
                reference.append(flow.solve(*row).cpu())
            max_context_rmse = 0.
            def prepare(slot, order):
                nonlocal max_context_rmse
                if slot.encoder_graph is None:
                    return [cases[i] for i in order]
                prepared = slot.encoder_graph.prepare_many(flow, [inputs[i] for i in order])
                for i, (noise, context, mask) in zip(order, prepared, strict=True):
                    x, expected, visible = cases[i]
                    if not torch.equal(noise, x) or (mask is None) != (visible is None) or (
                            mask is not None and not torch.equal(mask, visible)):
                        raise RuntimeError("wrong acoustic mask or noise alignment")
                    if context.shape != expected.shape:
                        raise RuntimeError("wrong acoustic context shape")
                    diff = (context[0, :80] - expected[0, :80]).cpu()
                    if (not torch.isfinite(diff).all() or not torch.equal(context[:, 80:], expected[:, 80:])
                            or not torch.equal(context[1], expected[1])):
                        raise RuntimeError("wrong speaker, prompt or guidance pairing")
                    rmse = diff.square().mean().sqrt().item()
                    if not math.isfinite(rmse):
                        raise RuntimeError("nonfinite encoder error")
                    max_context_rmse = max(max_context_rmse, rmse)
                return prepared
            one = [single.solve(flow, *prepare(single, [i])[0]).cpu() for i in range(len(cases))]
            worst = {"max_abs": 0., "max_rmse": 0., "max_solo_rmse": 0., "min_cos": 1.}
            timings, comparisons = [], 0
            for order in ((0, 1, 2, 3), (2, 0), (3,), (1, 3, 0), (3, 2, 1, 0)):
                rows = prepare(batch, order)
                start = perf_counter()
                outputs = [x.cpu() for x in batch.solve_many(flow, rows)]
                timings.append([len(order), round(1000 * (perf_counter() - start), 3)])
                for idx, x in zip(order, outputs, strict=True):
                    absolute, rmse, solo, cos = compare(x, reference[idx], one[idx])
                    worst["max_abs"] = max(worst["max_abs"], absolute)
                    worst["max_rmse"] = max(worst["max_rmse"], rmse)
                    worst["max_solo_rmse"] = max(worst["max_solo_rmse"], solo)
                    worst["min_cos"] = min(worst["min_cos"], cos)
                    comparisons += 1
            limit = .02 if options.precision == "fp16" else .005 if is_npu else 2e-5
            ok = worst["max_rmse"] <= limit and worst["max_solo_rmse"] <= limit and worst["min_cos"] >= .999
            ok = ok and max_context_rmse <= (.0002 if is_npu else 2e-5)
            print(json.dumps(dict(passed=ok, encoder_graph=options.encoder_graph, max_context_rmse=max_context_rmse,
                                  device=str(device), precision=options.precision, steps=options.steps,
                                  comparisons=comparisons, extent=extent, solver_width_and_ms=timings,
                                  max_allowed_rmse=limit, **worst), allow_nan=False))
            return int(not ok)
        finally:
            if is_npu:
                torch.npu.synchronize(device)
            batch.close()
            single.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage")
    parser.add_argument("--encoder-graph", action="store_true")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--device", required=True, help="cpu or npu:<index>")
    parser.add_argument("--precision", default="fp32", choices=("fp32", "fp16"))
    parser.add_argument("--steps", type=int, default=10, choices=range(1, 33))
    raise SystemExit(run(parser.parse_args()))
