"""Compare local sample boundaries in two interpreters. No transcript or model downloads."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import wave

PROFILES = {
    "defaults": {},
    "cli": {"min_silence_duration_ms": 600, "speech_pad_ms": 180},
    "capped": {"min_silence_duration_ms": 200, "speech_pad_ms": 100, "max_speech_duration_s": 5},
    "batched": {"min_silence_duration_ms": 160},
}


def recordings(manifests, concat_count):
    for path in manifests:
        root = path.resolve(strict=True).parent
        head = []
        with path.open(encoding="utf-8") as rows:
            for line in rows:
                relative = Path(json.loads(line)["path"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("manifest paths must be relative to the input directory")
                source = (root / relative).resolve(strict=True)
                if not source.is_relative_to(root) or not source.is_file():
                    raise ValueError("use regular WAV files inside the manifest directory")
                with wave.open(str(source), "rb") as w:
                    n = w.getnframes()
                    if ((w.getframerate(), w.getsampwidth(), w.getnchannels()) != (16000, 2, 1)
                            or not 0 < n <= 480000):
                        raise ValueError("expected 16 kHz PCM16 mono recordings of at most 30 seconds")
                    data = w.readframes(n)
                    if len(data) != 2 * n:
                        raise ValueError("short audio file")
                if len(head) < concat_count:
                    head.append(data)
                yield "clips", data
        if len(head) > 1:
            yield "concatenated", bytes(16000).join(head)


def check_clock(samples, spans):
    """Round-trip compressed slices and both sides of every splice at sample precision."""
    import numpy as np
    from faster_whisper.vad import collect_chunks, SpeechTimestampsMap
    arrays, metadata = collect_chunks(samples, spans, max_duration=5.)
    mapped = SpeechTimestampsMap(spans, 16000, time_precision=8)
    pos = 0
    for part, meta in zip(arrays, metadata, strict=True):
        if (len(part) > 5 * 16000 or meta["offset"] != pos / 16000
                or meta["duration"] != len(part) / 16000):
            raise ValueError("invalid speech group duration")
        cursor = 0
        for segment in meta["segments"]:
            a, b = segment["start"], segment["end"]
            if (not np.array_equal(part[cursor:cursor+b-a], samples[a:b])
                    or round(mapped.get_original_time(pos/16000) * 16000) != a
                    or round(mapped.get_original_time((pos+b-a)/16000, is_end=True) * 16000) != b):
                raise ValueError("manual speech mapping lost the original sample clock")
            pos += b - a
            cursor += b - a
        if cursor != len(part):
            raise ValueError("speech metadata missing intervals")
    if pos != sum(s["end"] - s["start"] for s in spans):
        raise ValueError("speech groups lost audio")


def stream(data, params):
    from audio.vad import StreamSegmenter
    # Interleave preview and commit. The preview must never consume the recurrent state.
    detector = StreamSegmenter(30., True, params)
    step = 2 * 5879
    spans = []
    for start in range(0, len(data), step):
        samples = data[start:start+step]
        for offset, raw in detector.push(samples, final=start+step >= len(data)):
            stop = offset + len(raw) // 2
            if (raw != data[2*offset:2*stop] or not offset < stop <= offset+detector.cap
                    or spans and offset < spans[-1]["end"]):
                raise ValueError("stream altered or reordered PCM")
            spans.append(dict(start=offset, end=stop))
        if detector.samples != min(len(data), start+step)//2 or detector.pending > detector.buffer_limit:
            raise ValueError("invalid stream clock or buffer size")
        if detector.pending:
            detector.preview()
    if detector.pending:
        raise ValueError("incomplete stream flush")
    return spans


def measure(args):
    import numpy as np
    from importlib.metadata import version
    import faster_whisper
    from faster_whisper.vad import get_speech_timestamps
    if args.reference:
        if faster_whisper.__version__ != "1.2.1":
            raise ValueError("expected faster-whisper 1.2.1")
        model = Path(faster_whisper.__file__).resolve().parent / "assets/silero_vad_v6.onnx"
        settings = {}
    else:
        app = args.stage.resolve(strict=True) / "app"
        if (faster_whisper.__version__ != "0+ascendvox"
                or Path(faster_whisper.__file__).resolve() != app / "faster_whisper/__init__.py"):
            raise ValueError("different compatibility package loaded")
        from audio import silero
        library = app if (app / "core/contract.py").is_file() else app.parent
        if Path(silero.__file__).resolve() != library / "audio/silero.py":
            raise ValueError("different VAD code loaded")
        model = args.silero_model
        settings = {"silero_model": model}
    if not model.is_file() or model.is_symlink() or model.stat().st_size != 1245151:
        raise ValueError("expected the local pinned Silero file")
    pin = sha256(model.read_bytes()).hexdigest()
    if pin != "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2":
        raise ValueError("Silero checksum mismatch")
    results = []
    for kind, data in recordings(args.manifest, args.concat_count):
        samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
        outputs = {}
        for profile, params in PROFILES.items():
            spans = get_speech_timestamps(samples, **settings, **params)
            if not args.reference:
                check_clock(samples, spans)
                if profile == "capped" and stream(data, dict(**params, **settings)) != spans:
                    raise ValueError(f"streaming mismatch on input {len(results)}")
            outputs[profile] = dict(count=len(spans), speech_samples=sum(q["end"]-q["start"] for q in spans),
                                    boundaries=sha256(json.dumps(spans, sort_keys=True).encode()).hexdigest())
        results.append(dict(source=sha256(data).hexdigest(), kind=kind, samples=len(samples), outputs=outputs))
    return dict(model_sha256=pin, onnxruntime=version("onnxruntime"), numpy=np.__version__, results=results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", action="append", required=True, type=Path)
    cli.add_argument("--concat-count", type=int, default=12,
                     help="concatenate up to this many initial clips per manifest, from 2 to 80")
    cli.add_argument("--reference-python", type=Path)
    cli.add_argument("--silero-model", type=Path)
    cli.add_argument("--reference", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--stage", type=Path, default=Path(__file__).resolve().parents[1])
    args = cli.parse_args()
    if not 2 <= args.concat_count <= 80:
        cli.error("--concat-count must be between 2 and 80")
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if args.reference:
        print(json.dumps(measure(args)))
        return
    if not args.reference_python or not args.silero_model:
        cli.error("--reference-python and --silero-model are required")
    command = [str(args.reference_python), "-IB", str(Path(__file__).resolve()), "--reference",
               "--concat-count", str(args.concat_count)]
    for manifest in args.manifest:
        command += ["--manifest", str(manifest.resolve(strict=True))]
    reference = json.loads(subprocess.check_output(command))
    sys.path.insert(0, str(args.stage.resolve(strict=True) / "app"))
    measured = measure(args)
    if not measured["results"]:
        raise ValueError("empty trial")
    mismatches = [i for i, (a, b) in enumerate(zip(reference["results"], measured["results"], strict=True))
                  if a != b]
    totals = {}
    for kind in ("clips", "concatenated"):
        rows = [r for r in measured["results"] if r["kind"] == kind]
        totals[kind] = dict(inputs=len(rows), samples=sum(r["samples"] for r in rows),
                            distinct_pcm=len({r["source"] for r in rows}),
                            spans={p:sum(r["outputs"][p]["count"] for r in rows) for p in PROFILES})
    print(json.dumps(dict(onnxruntime=measured["onnxruntime"], numpy=measured["numpy"],
                          model_sha256=measured["model_sha256"], profiles=PROFILES, mismatches=mismatches,
                          totals=totals, digest=sha256(json.dumps(measured, sort_keys=True).encode()).hexdigest())))
    if measured != reference:
        raise SystemExit("VAD clocks, input binding or installation differ")


if __name__ == "__main__":
    main()
