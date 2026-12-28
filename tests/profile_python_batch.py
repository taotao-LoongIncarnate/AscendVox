"""Paired CPU comparison on deterministic synthetic weights, no ASR speed claims."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from whisper_fixture import audio_at, checkpoint


def measure(fn, rows, repeats):
    def block(batch):
        start = perf_counter_ns()
        out = [fn(batch) for _ in range(repeats)]
        elapsed = (perf_counter_ns() - start) / 1e9
        if out != [[[400]] * rows] * repeats:
            raise RuntimeError("unexpected tokens or missing rows")
        return elapsed
    block(1)
    block(rows)
    report = {}
    for sequence in ("ABBA", "BAAB"):
        report[sequence] = [block(1 if x == "A" else rows) for x in sequence]
    return report


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--beam-size", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.beam_size, args.repeats) < 1 or args.rows < 2 or args.beam_size * args.rows > 16:
        parser.error("use positive lengths and at most 16 live beam hypotheses")
    root = args.stage or Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "app"))
    import numpy as np
    import torch
    from faster_whisper import WhisperModel, BatchedInferencePipeline, decode_audio
    from models.whisper.transcription import _encode_many, _masks, _decode

    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="python-profile-") as scratch:
        folder = Path(scratch)
        checkpoint(folder / "export")
        audio_at(folder / "audio", args.rows)
        clips = [decode_audio(folder / f"audio/sample-{i}.wav") for i in range(args.rows)]
        boundaries = np.cumsum([0] + [len(clip) for clip in clips])
        segments = [{"start": a / 16000, "end": b / 16000} for a, b in zip(boundaries, boundaries[1:])]
        audio = np.concatenate(clips)
        with WhisperModel(folder / "export", device="cpu", registry=folder / "models", cpu_threads=1) as model:
            report = dict(platform="CPU", threads=torch.get_num_threads(), weights="synthetic",
                          model_id=model.model_id, rows=args.rows, beam_size=args.beam_size,
                          audio_seconds_per_pass=len(audio) / 16000, passes_per_block=args.repeats,
                          versions={name: version(name) for name in ("torch", "numpy", "transformers")},
                          A=1, B=args.rows, unit="seconds", checks="one fixed test token and EOS per row")
            api = BatchedInferencePipeline(model)
            kwargs = dict(language="en", without_timestamps=True, clip_timestamps=segments, vad_filter=False,
                          temperature=0., beam_size=args.beam_size, max_new_tokens=8)
            _, info = api.transcribe(audio, **kwargs)
            opts = info.transcription_options
            owner = model._owner
            mask, first = _masks(owner, model._ctx.spec, opts, None)
            pcm = [(clip * 32768).astype("<i2").tobytes() for clip in clips]
            with torch.inference_mode():
                hs = _encode_many(owner, pcm)

                def decode(width):
                    rows = []
                    for i in range(0, len(clips), width):
                        result = _decode(owner, hs[i:i+width], [owner.whisper_prompts["en"]] * width,
                                         opts, mask, first, None, [len(x) for x in clips[i:i+width]])
                        rows.extend(x.tokens for x in result)
                    return rows

                report["preencoded"] = measure(decode, args.rows, args.repeats)
            del hs

            def transcribe(width):
                output, _ = api.transcribe(audio, batch_size=width, **kwargs)
                return [row.tokens for row in output]

            report["from_array"] = measure(transcribe, args.rows, args.repeats)
            print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    run()
