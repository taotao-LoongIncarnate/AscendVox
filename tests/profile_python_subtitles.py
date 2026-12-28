"""Bounded output diagnostic. Single-use synthetic cues with no neural inference."""
import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import tracemalloc


def recordings(count):
    # Cues are distant enough to expose clock formatting beyond 24 hours.
    for i in range(count):
        yield dict(start=i * 2 + .001, end=i * 2 + 1.999,
                   text=" 语音 & caption <v> " + str(i))


def measure(iterator, count, kind):
    digest = hashlib.sha256()
    expected = count + int(kind == "vtt")
    emitted, size, maximum = 0, 0, 0
    gc.collect()
    tracemalloc.start()
    try:
        for i, chunk in enumerate(iterator(recordings(count), kind), 1):
            data = chunk.encode("utf-8")
            if kind == "vtt" and i == 1:
                if data != b"WEBVTT\n\n":
                    raise AssertionError("invalid WebVTT header")
            else:
                number = i - int(kind == "vtt")
                if not (chunk.startswith(str(number) + "\n") and chunk.endswith("\n\n")
                        and chunk.count("-->") == 1 and "&amp;" in chunk and "&lt;v&gt;" in chunk):
                    raise AssertionError("invalid streamed cue")
            digest.update(data)
            maximum = max(maximum, len(data))
            emitted += 1
            size += len(data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if emitted != expected:
        raise AssertionError("stream lost or duplicated a cue")
    return dict(kind=kind, cues=count, timeline_seconds=count * 2, bytes_written=size,
                max_chunk_bytes=maximum, python_peak_bytes=peak, sha256=digest.hexdigest())


def file_outputs(save, count, expected):
    @dataclass
    class Cue:
        start: float
        end: float
        text: str

    @dataclass
    class Info:
        language: str
        duration: float

    with TemporaryDirectory() as path:
        gc.collect()
        tracemalloc.start()
        try:
            rows = (Cue(**row) for row in recordings(count))
            result = save(Path(path), "fixture", Info("en", count * 2.), rows, "both")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        if result["segments"] != count:
            raise AssertionError("CLI transcript lost segments")
        for kind, digest in expected.items():
            with open(result["subtitles"][kind], "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise AssertionError("stream and CLI output differ")
        return dict(kind="files", cues=count, python_peak_bytes=peak, identical=True,
                    bytes_written=sum(file.stat().st_size for file in Path(path).iterdir()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--cues", type=int, nargs="+", default=(1800, 43200))
    parser.add_argument("--include-files", action="store_true")
    args = parser.parse_args()
    if min(args.cues) <= 0:
        parser.error("choose positive cue counts")
    root = (args.stage or Path(__file__).resolve().parents[1]).resolve(strict=True)
    sys.path.insert(0, str(root / "app" if (root / "app/audio").exists() else root))
    from audio.subtitles import iter_subtitles
    for count in args.cues:
        expected = {}
        for kind in ("srt", "vtt"):
            report = measure(iter_subtitles, count, kind)
            expected[kind] = report["sha256"]
            print(json.dumps(report), flush=True)
        if args.include_files:
            sys.path.insert(0, str(root / "app"))
            from transcribe_file import _save
            print(json.dumps(file_outputs(_save, count, expected)), flush=True)


if __name__ == "__main__":
    main()
