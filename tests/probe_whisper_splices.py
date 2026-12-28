"""Check VAD splice restoration on real registered-model outputs without exporting text."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from measure_whisper_stream import Settings, materialize
from evaluation.wer import words
from models.whisper.shape import require
from whisper_eval.long_form import distance
from whisper_eval.sdk_stream import RATE, bounds


def check_group(rows, spans, inputs, assigned):
    """Reconstruct expected bounds directly from the PCM slices, independent of the map."""
    from faster_whisper.transcribe import restore_speech_timestamps

    groups = []
    packed = 0
    previous_end = None
    for part in spans:
        begin, source = packed, part["start"]
        if source == previous_end:
            begin, _, source = groups.pop()
        packed += part["end"] - part["start"]
        previous_end = part["end"]
        groups.append((begin, packed, source))
    legacy = restore_speech_timestamps(rows, spans, RATE)
    exact = restore_speech_timestamps(rows, spans, RATE, sample_exact=True)
    outside = crossed = maximum = total = adjusted = 0
    index = 0
    edge = -1
    for raw, old, new in zip(rows, legacy, exact, strict=True):
        require(raw.words and replace(new, start=raw.start, end=raw.end, seek=raw.seek,
                                      words=raw.words) == raw, "segment content changed")
        require(raw.seek == 0 and new.seek == groups[0][2]*100//RATE
                and new.start == new.words[0].start and new.end == new.words[-1].end,
                "segment time differs from the restored word clock")
        for w, baseline, current in zip(raw.words, old.words, new.words, strict=True):
            require(replace(current, start=w.start, end=w.end) == w, "word content changed")
            a, b = round(w.start*RATE), round(w.end*RATE)
            while index+1 < len(groups) and a+b >= 2*groups[index][1]:
                index += 1
            lo, hi, offset = groups[index]
            left, right = offset+max(0, a-lo), offset+min(hi-lo, b-lo)
            require(edge <= left <= right and (current.start, current.end) == (left/RATE, right/RATE),
                    "a restored word crosses excluded samples or changes order")
            edge = right
            over = max(0, offset-round(baseline.start*RATE), round(baseline.end*RATE)-offset-(hi-lo))
            outside += bool(over)
            maximum = max(maximum, over)
            crossed += a < lo or b > hi
            adjusted += (baseline.start, baseline.end) != (current.start, current.end)
            assigned[bisect_right(inputs, (left+right)//2)-1].extend(words(w.word))
            total += 1
    return total, crossed, outside, maximum, adjusted


def check(model, pcm, clips, language, labels, settings):
    import numpy as np
    from faster_whisper.vad import collect_chunks, get_speech_timestamps

    samples = np.frombuffer(pcm, dtype="<i2")
    starts, _ = bounds(settings, clips)
    spans = get_speech_timestamps(samples, min_silence_duration_ms=settings.min_silence_ms,
                                  speech_pad_ms=settings.speech_pad_ms)
    require(spans, "no speech detected")
    chunks, metadata = collect_chunks(samples, spans, RATE, max_duration=30.)
    assigned = [[] for _ in starts]
    count = crossing = outside = worst = changed = packed = 0
    for data, group in zip(chunks, metadata, strict=True):
        require(group["offset"] == packed/RATE and group["duration"] == len(data)/RATE
                and 0 < len(data) <= 30*RATE, "wrong compressed clock")
        cursor = 0
        for part in group["segments"]:
            source = samples[part["start"]:part["end"]]
            require(np.array_equal(source, data[cursor:cursor+len(source)]), "PCM mismatch")
            cursor += len(source)
        require(cursor == len(data), "unaccounted samples")
        packed += len(data)
        items, _ = model.transcribe(data, language=language, beam_size=1, temperature=0.,
                                    word_timestamps=True, without_timestamps=True, vad_filter=False,
                                    condition_on_previous_text=False, feature_padding="faster_whisper")
        n, c, o, x, d = check_group(list(items), group["segments"], starts, assigned)
        count += n
        crossing += c
        outside += o
        worst = max(worst, x)
        changed += d
    require(count and packed == sum(s["end"]-s["start"] for s in spans), "missing data")
    quality = {}
    for name, transform in (("words", list), ("chars", "".join)):
        ref = transform(s for row in labels for s in row)
        hyp = transform(s for row in assigned for s in row)
        require(max(len(ref), len(hyp)) <= 100000, "use a smaller regression input")
        quality[name] = dict(reference=len(ref), hypothesis=len(hyp), continuous_errors=distance(ref, hyp),
                             timed_errors=sum(distance(transform(r), transform(h))
                                              for r, h in zip(labels, assigned, strict=True)))
    return dict(samples=len(samples), packed_samples=packed, source_clips=len(labels),
                covered_clips=sum(bool(row) for row in assigned), intervals=len(spans), groups=len(chunks),
                word_objects=count, crossing_words=crossing, changed_intervals=changed,
                legacy_outside=outside, legacy_max_outside_samples=worst, exact_outside=0, quality=quality,
                gap_ms=settings.gap_ms, speech_pad_ms=settings.speech_pad_ms, min_silence_ms=settings.min_silence_ms,
                model_id=model.model_id, pcm_sha256=sha256(pcm).hexdigest())


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("registered", "manifest", "references"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--expect-id", required=True)
    cli.add_argument("--gap-ms", type=int, default=1500)
    cli.add_argument("--min-silence-ms", type=int, default=600)
    cli.add_argument("--speech-pad-ms", type=int, default=180)
    args = cli.parse_args()
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    try:
        settings = Settings("projected", "cpu", "float32", "wer", "acoustic", gap_ms=args.gap_ms,
                            min_silence_ms=args.min_silence_ms, speech_pad_ms=args.speech_pad_ms)
        require((args.registered / "model.json").is_file(), "registered model required")
        pcm, clips, language, labels, pin = materialize(args.manifest, args.references, settings)
        from faster_whisper import WhisperModel
        with WhisperModel(args.registered, expected_id=args.expect_id, device="cpu", compute_type="float32",
                          cpu_threads=1, local_files_only=True) as model:
            result = check(model, pcm, clips, language, labels, settings)
            result["references_sha256"] = pin
    except Exception as exc:
        print(json.dumps(dict(result="rejected", category=type(exc).__name__)), file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0 if result["source_clips"] == result["covered_clips"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
