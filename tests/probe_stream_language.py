"""CPU diagnostic for preview suppression and language carry-over across short hard cuts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch
import wave

import numpy as np


def inputs(manifest, root):
    seen = set()
    with manifest.open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            path = (manifest.parent / item["path"]).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("audio must be a file under the given audio root")
            with wave.open(str(path), "rb") as audio:
                if ((audio.getframerate(), audio.getsampwidth(), audio.getnchannels()) != (16000, 2, 1)
                        or not 64000 < audio.getnframes() <= 480000):
                    raise ValueError("expected over 4 and at most 30 seconds of mono 16 kHz PCM16")
                raw = audio.readframes(audio.getnframes())
                if len(raw) != 2 * audio.getnframes():
                    raise ValueError("truncated waveform")
            digest = sha256(raw).hexdigest()
            if digest in seen:
                raise ValueError("duplicate PCM")
            seen.add(digest)
            yield item["language"], digest, raw
    if not seen:
        raise ValueError("empty manifest")


def run(model, raw, language, threshold, preview):
    """Observe which calls request language detection and which generators run."""
    original = model.transcribe
    events = []

    def observe(audio, **opts):
        rows, info = original(audio, **opts)
        if not len(audio):
            return rows, info
        hint = opts.get("language")
        event = dict(samples=len(audio), hint=hint, detected=info.language if hint is None else None,
                     probability=info.language_probability if hint is None else None, decoded=False, rows=0)
        events.append(event)

        def consume():
            event["decoded"] = True
            for row in rows:
                if row.language != info.language:
                    raise ValueError("segment language mismatch")
                event["rows"] += 1
                yield row
        return consume(), info

    def status(rows):
        if not rows:
            return "empty"
        return "correct" if all(row.language == language for row in rows) else "wrong"

    with patch.object(model, "transcribe", side_effect=observe), model.stream(
            vad_filter=False, condition_on_previous_text=False, language_lock_threshold=threshold,
            feature_padding="faster_whisper", beam_size=1, max_new_tokens=256, without_timestamps=True,
            chunk_length=30 if preview else 2, preview_interval=1 if preview else None) as stream:
        offset = commits = 0
        steps = ([(str(k), 32000*k) for k in (1, 2, 4)] + [("whole", len(raw))] if preview else
                 [(str(i // 64000), min(i + 64000, len(raw))) for i in range(0, len(raw), 64000)])
        results = dict.fromkeys((k for k, _ in steps), "unavailable")
        for key, end in steps:
            final = end == len(raw)
            try:
                update = stream.feed(raw[offset:end], final=final)
            except RuntimeError as e:
                if "reached the token limit before EOS" not in str(e):
                    raise
                # A failed stream is closed. Preserve earlier calls and count
                # all unattempted windows, never report the partial turn as OK.
                results[key] = "missing_eos"
                break
            if (update.samples * 2 != end or update.final != final or
                    final and update.preview or preview and not final and update.committed):
                raise ValueError("stream accounting mismatch")
            for row in update.committed:
                commits += 1
                if row.id != commits or (not preview and row.start < offset / 32000) or row.end > end / 32000:
                    raise ValueError("duplicate, missing or out-of-window result")
            results[key] = status(update.preview if preview and not final else update.committed)
            offset = end
    return dict(events=events, results=results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--expect-id", required=True)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--audio-root", type=Path)
    ap.add_argument("--stage", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--threshold", type=float, required=True)
    args = ap.parse_args()
    manifest = args.manifest.resolve(strict=True)
    root = args.audio_root.resolve(strict=True) if args.audio_root else manifest.parent
    sys.path.insert(0, str(args.stage.resolve(strict=True) / "app"))
    from faster_whisper import WhisperModel
    totals, reports = {}, []
    with WhisperModel(args.model.resolve(strict=True), expected_id=args.expect_id, cpu_threads=1,
                      device="cpu", compute_type="float32") as model:
        if len(model.supported_languages) < 2:
            raise ValueError("need multiple registered languages")
        for language, digest, pcm in inputs(manifest, root):
            if language not in model.supported_languages:
                raise ValueError("unregistered expected language")
            report = dict(pcm_sha256=digest, language=language)
            for mode, preview in (("preview", True), ("cuts", False)):
                for arm, threshold in (("default", None), ("guarded", args.threshold)):
                    key = mode + "_" + arm
                    row = report[key] = run(model, pcm, language, threshold, preview)
                    print(len(reports), key, row["results"], file=sys.stderr, flush=True)
                    for k, status in row["results"].items():
                        bucket = k if preview else ("first" if k == "0" else "later")
                        totals.setdefault(key, {}).setdefault(bucket, Counter())[status] += 1
            reports.append(report)
    payload = dict(model_id=args.expect_id, compute_type="float32", feature_padding="faster_whisper",
                   threshold=args.threshold, totals=totals, clips=reports)
    print(json.dumps(payload, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
