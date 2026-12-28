"""Local speech diagnostics with aggregate results only. No data is downloaded."""
import argparse
from importlib.metadata import version
from itertools import chain
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

RATE = 16000
CASES = ("plain", "detect", "packed", "tokens", "vad", "stream", "long", "vad_tokens")


def load(path, decode_audio):
    """Read the local language/path/reference JSONL convention."""
    root = path.resolve(strict=True).parent
    audio, labels, refs = [], set(), []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        source = (root / row["path"]).resolve(strict=True)
        if not source.is_relative_to(root):
            raise ValueError("input must be local to the manifest")
        labels.add(row["language"])
        audio.append(decode_audio(source))
        refs.append(row["reference"])
    if not audio or len(labels) != 1 or not all(len(x) for x in audio):
        raise ValueError("provide nonempty utterances in one language")
    return audio, refs, labels.pop()


def combine(audio):
    offsets, chunks = [], []
    end = 0
    for clip in audio:
        if chunks:
            silence = np.zeros(round(2.5 * RATE), dtype=np.float32)
            chunks.append(silence)
            end += len(silence)
        offsets.append({"start": end / RATE, "end": (end + len(clip)) / RATE})
        chunks.append(clip)
        end += len(clip)
    return np.concatenate(chunks), offsets


def check(rows, samples, require_words):
    if not rows:
        raise RuntimeError("no speech decoded")
    last = count = zero = 0
    longest = 0.
    for n, row in enumerate(rows):
        if row.id != n + 1 or not last - 1e-6 <= row.start <= row.end <= samples / RATE + 1e-6:
            raise RuntimeError("invalid segment timeline")
        last = row.end
        if not require_words:
            continue
        if not row.words or "".join(w.word for w in row.words) != row.text:
            raise RuntimeError("incomplete alignment")
        prev = row.start
        for w in row.words:
            if not prev - 1e-6 <= w.start <= w.end <= row.end + 1e-6 or not 0 <= w.probability <= 1:
                raise RuntimeError("invalid word timeline")
            count += 1
            zero += w.end == w.start
            longest = max(longest, w.end - w.start)
            prev = w.end
    return count, zero, longest


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="registered directory")
    parser.add_argument("--manifest", type=Path, required=True, help="local language/path/reference JSONL")
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--feature-padding", choices=("waveform", "faster_whisper"), default="waveform")
    parser.add_argument("--compute-type", choices=("default", "float16", "float32"), default="default")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--raise-errors", action="store_true", help="stop with a local traceback")
    args = parser.parse_args()
    root = args.stage or Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "app"))
    from faster_whisper import BatchedInferencePipeline, WhisperModel, decode_audio
    from evaluation.wer import words, distance

    clips, refs, language = load(args.manifest, decode_audio)
    combined, offsets = combine(clips)
    target = [words(x) for x in refs]
    ref_total = sum(map(len, target))
    if not ref_total:
        raise ValueError("need nonempty word references")
    flags = dict(beam_size=args.beam_size, max_new_tokens=256, condition_on_previous_text=False,
                 temperature=0., no_speech_threshold=None, feature_padding=args.feature_padding)
    failed, plain, offline = 0, None, None
    with WhisperModel(args.model, device="cpu", cpu_threads=1, compute_type=args.compute_type) as model:
        api = BatchedInferencePipeline(model)
        print(json.dumps(dict(model_id=model.model_id, device="cpu", threads=1, language=language,
              compute_type=args.compute_type,
              clips=len(clips), reference_words=ref_total, input_seconds=sum(map(len, clips)) / RATE,
              concatenated_seconds=len(combined) / RATE, flags=flags, batch_size=args.batch_size,
              versions={p: version(p) for p in ("torch", "numpy", "transformers")})), flush=True)
        list(model.transcribe(clips[0], language=language, without_timestamps=True, **flags)[0])
        for case in args.cases:
            individual = case in ("plain", "detect", "tokens")
            align = case not in ("plain", "detect")
            duration = sum(map(len, clips)) / RATE if individual else len(combined) / RATE
            start = perf_counter()
            try:
                report = dict(case=case, duration=duration)
                groups, counts = [], []
                if individual:
                    detected = []
                    for clip in clips:
                        if case == "detect":
                            code, prob, ranking = model.detect_language(audio=clip, feature_padding=args.feature_padding)
                            if (code, prob) != ranking[0]:
                                raise RuntimeError("inconsistent language ranking")
                            detected.append(code == language)
                        rows, info = model.transcribe(clip, language=None if case == "detect" else language,
                            without_timestamps=not align, word_timestamps=align,
                            timestamp_mode="tokens" if align else "window", **flags)
                        groups.append(list(rows))
                        counts.append(check(groups[-1], len(clip), align))
                        if case == "detect" and info.language != code:
                            raise RuntimeError("language result disagrees with transcription")
                    if case == "detect":
                        report["detected_correct"] = sum(detected)
                else:
                    args_ = dict(language=language, word_timestamps=True, **flags)
                    if case == "stream":
                        chunks = (combined[i:i + 1600] for i in range(0, len(combined), 1600))
                        rows = model.transcribe_stream(chunks, vad_filter=True, **args_)
                    elif case == "packed":
                        rows, _ = api.transcribe(combined, batch_size=args.batch_size,
                                                 clip_timestamps=offsets, vad_filter=False, **args_)
                    else:
                        rows, info = model.transcribe(combined, vad_filter=case != "long",
                            timestamp_mode="tokens" if case == "vad_tokens" else "window", **args_)
                        report["duration_after_vad"] = info.duration_after_vad
                    groups = [list(rows)]
                    counts.append(check(groups[0], len(combined), align))
                elapsed = perf_counter() - start
                utterances = [words(" ".join(row.text for row in group)) for group in groups]
                gold = target if individual else [list(chain.from_iterable(target))]
                per_group = [distance(a, b) for a, b in zip(gold, utterances, strict=True)]
                errors = sum(per_group)
                if individual and len(per_group) <= 32:
                    report["errors_per_clip"] = per_group
                if case == "plain":
                    plain = [row.tokens for group in groups for row in group]
                elif case == "packed" and plain is not None:
                    report["same_tokens_as_plain"] = [r.tokens for r in groups[0]] == plain
                if case == "vad":
                    offline = groups[0]
                if case == "stream" and offline is not None:
                    from faster_whisper.utils import iter_subtitles, render_subtitles
                    report["same_subtitles_as_vad"] = {
                        kind: "".join(iter_subtitles(iter(groups[0]), kind)) == render_subtitles(offline, kind)
                        for kind in ("srt", "vtt")}
                    report["same_segments_as_vad"] = groups[0] == offline
                    report["same_text_and_tokens_as_vad"] = (
                        [(r.text, r.tokens) for r in groups[0]] == [(r.text, r.tokens) for r in offline])
                    if len(groups[0]) == len(offline):
                        report["max_boundary_error_seconds"] = max(
                            max(abs(x.start - y.start), abs(x.end - y.end))
                            for x, y in zip(groups[0], offline, strict=True))
                report.update(elapsed=elapsed, audio_per_second=duration / elapsed,
                              segments=sum(map(len, groups)), errors=errors, wer=errors / ref_total,
                              aligned_words=sum(c[0] for c in counts),
                              zero_length_words=sum(c[1] for c in counts),
                              max_word_seconds=max(c[2] for c in counts))
            except Exception as e:
                if args.raise_errors:
                    raise
                failed += 1
                report = dict(case=case, error=type(e).__name__, elapsed=perf_counter() - start)
            print(json.dumps(report, allow_nan=False), flush=True)
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(run())
