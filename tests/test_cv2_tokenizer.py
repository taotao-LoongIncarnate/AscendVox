"""Compare the resident speech tokenizer with CPU ORT on approved audio.

Example from the inference environment:
python -B tests/test_cv2_tokenizer.py --model-dir /models/cv2 --device npu:0 \
    --length-sweep --reference /work/reference.wav
Only aggregate counts and timing leave this process.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, help="use the assembled runtime")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--length-sweep", action="store_true",
                        help="vary length and level of the first clip, including 0.1 and 30 seconds")
    args = parser.parse_args()
    root = args.stage / "app" if args.stage else Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.resolve(strict=True)))

    import numpy as np
    import torch
    from models.cosyvoice2.frontend import _read, _resample, _session, _whisper
    from models.cosyvoice2.inventory import inspect_model
    from models.cosyvoice2.speech_tokenizer import SpeechTokenizer
    from sdk.cosyvoice2 import use_npu_base_format

    torch.set_num_threads(1)
    if args.device != "cpu":
        use_npu_base_format(args.device)
    device = torch.device(args.device)
    inv = inspect_model(args.model_dir)
    session = _session(inv.frontend_bytes("speech_tokenizer_v2.onnx"))
    x, n = session.get_inputs()

    def audio():
        for i, path in enumerate(args.reference):
            wav = _resample(*_read(path), 16000)
            yield wav
            if not i and args.length_sweep:
                # Cover each remainder at the two stride-two front convolutions.
                frames = (10, 11, 12, 13, 14, 49, 100, 159, 226, 319, 320, 321, 347,
                          348, 349, 500, 701, 1000, 1573, 2207, 2999, 3000)
                loop = wav.repeat(1, 1 + 481000 // wav.shape[1])
                for j, count in enumerate(frames):
                    start = j * 37
                    yield loop[:, start:start + count * 160] * (.45 + j * .02)

    def clock():
        return time.perf_counter_ns() * 1e-6

    rows = []
    host_ms, device_ms = [], []
    with torch.inference_mode():
        for wav in audio():
            features = _whisper(wav)
            inputs = {x.name: features.numpy(), n.name: np.array([features.shape[-1]], dtype=np.int32)}
            start = clock()
            expected = session.run(None, inputs)[0].reshape(-1)
            host_ms.append(clock() - start)
            rows.append((features[0].T.contiguous(), torch.from_numpy(expected)))
        del session
        run = SpeechTokenizer(inv, device)
        run(rows[0][0])
        mismatches = different = total = 0
        for features, expected in rows:
            start = clock()
            actual = run(features)
            device_ms.append(clock() - start)
            if actual.shape != expected.shape:
                raise RuntimeError("unexpected token count")
            errors = int((actual != expected).sum())
            mismatches += errors
            different += int(errors != 0)
            total += expected.numel()
    print(json.dumps(dict(device=str(device), inputs=len(rows), different_inputs=different,
                          tokens=total, different_tokens=mismatches,
                          ort_median_ms=round(statistics.median(host_ms), 3),
                          torch_median_ms=round(statistics.median(device_ms), 3))))
    return int(mismatches != 0)


if __name__ == "__main__":
    sys.exit(main())
