"""Check FP32 CAMPPlus embeddings against the official CPU ONNX export.

Run on an idle card with --device npu:0 or on CPU. No per-speaker features,
audio or recording names are stored. The first clip drives the duration sweep.
"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import statistics
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--length-sweep", action="store_true")
    args = parser.parse_args()
    root = args.stage / "app" if args.stage else Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.resolve(strict=True)))
    import torch
    from torch.nn import functional as F
    from models.cosyvoice2.campplus import BUCKETS, CampPlus, SpeakerGraph, fbank
    from models.cosyvoice2.frontend import _read, _resample, _session
    from models.cosyvoice2.inventory import inspect_model
    from sdk.cosyvoice2 import use_npu_base_format

    torch.set_num_threads(1)
    if args.device != "cpu":
        use_npu_base_format(args.device)
    device = torch.device(args.device)
    inv = inspect_model(args.model_dir)

    def inputs():
        for i, path in enumerate(args.reference):
            wav = _resample(*_read(path), 16000)
            yield wav
            if not i and args.length_sweep:
                # Span both sides of full and partial segment windows.
                sizes = (1600, 2801, 10023, 20450, 30811, 31920, 32217, 33811, 40322,
                         50112, 63117, 64000, 64744, 79302, 129301, 192002, 480000)
                loop = wav.repeat(1, 1 + 483000 // wav.shape[1])
                for j, n in enumerate(sizes):
                    start = j * 137
                    yield loop[:, start:start + n] * (.45 + j * .01)

    def clock():
        return time.perf_counter_ns() * 1e-6

    session = _session(inv.frontend_bytes("campplus.onnx"))
    name = session.get_inputs()[0].name
    rows, host_ms, device_ms = [], [], []
    with torch.inference_mode():
        for wav in inputs():
            x = fbank(wav)
            start = clock()
            expected = session.run(None, {name: x[None].numpy()})[0]
            host_ms.append(clock() - start)
            rows.append((x, torch.from_numpy(expected).double()))
        del session
        stream = torch.npu.Stream(device=device) if device.type == "npu" else None
        with torch.npu.stream(stream) if stream is not None else nullcontext():
            model = CampPlus(inv, device)
            graphs = {}
            scores, errors = [], []
            try:
                for x, expected in rows:
                    extent = next(n for n in BUCKETS if n >= len(x))
                    if extent not in graphs:
                        graphs[extent] = SpeakerGraph(model, extent, stream)
                        graphs[extent](x)
                    start = clock()
                    actual = graphs[extent](x)
                    device_ms.append(clock() - start)
                    if actual.shape != expected.shape or actual.shape != (1, 192):
                        raise ValueError("speaker embedding must have shape [1, 192]")
                    actual = actual.double()
                    scores.append(float(F.cosine_similarity(actual, expected)))
                    errors.append(float((actual - expected).square().mean().sqrt()))
            finally:
                for graph in graphs.values():
                    graph.close()
    print(json.dumps(dict(device=str(device), inputs=len(rows), capacities=sorted(graphs),
                          min_cosine=min(scores), max_rmse=max(errors),
                          ort_median_ms=round(statistics.median(host_ms), 3),
                          torch_median_ms=round(statistics.median(device_ms), 3)), allow_nan=False))
    return int(min(scores) < .99999 or max(errors) > 1e-3)


if __name__ == "__main__":
    sys.exit(main())
