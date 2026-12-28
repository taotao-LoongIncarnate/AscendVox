"""Inspect upstream first-pass and resumed output on the same local SDK windows.

Use a separate isolated interpreter with upstream faster-whisper 1.2.1.
This CPU diagnostic collects no timing or transcripts. The one-resume
summary is a selection from the native run, not an implementation of the
SDK acoustic guard or a measurement of hypothetical speed.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def score(rows, labels, starts):
    from evaluation.wer import distance, words
    from models.whisper.shape import require
    from whisper_eval.sdk_stream import RATE

    assigned = [[] for _ in labels]
    for offset, stop, segment in rows:
        # Keep the normal word-level check. In a non-space language several
        # aligned Unicode groups can also form a single normalized token.
        groups = [words(w.word) for w in segment.words]
        expected = words(segment.text)
        require([unit for group in groups for unit in group] == expected
                or words("".join(w.word for w in segment.words)) == expected,
                "word grouping changed normalized text")
        for word, units in zip(segment.words, groups, strict=True):
            left = offset + round(word.start * RATE)
            right = offset + round(word.end * RATE)
            require(offset <= left <= right <= stop, "upstream word outside window")
            group = bisect_right(starts, (left + right)//2) - 1
            assigned[group].extend(units)
    result = dict(segments=len(rows), covered=sum(bool(row) for row in assigned))
    for key, flatten in (("words", list), ("chars", "".join)):
        ref = flatten(x for clip in labels for x in clip)
        hyp = flatten(x for clip in assigned for x in clip)
        require((len(ref)+1)*(len(hyp)+1) <= 8_000_000, "use a shorter probe")
        result[key] = dict(reference=len(ref), hypothesis=len(hyp), continuous_errors=distance(ref, hyp),
                           errors=sum(distance(flatten(a), flatten(b)) for a, b in zip(labels, assigned, strict=True)))
    return result


def inspect_windows(model, windows, language, suppress, cfg, remaining, *, no_speech=None):
    import numpy as np
    from models.whisper.shape import require
    from whisper_eval.sdk_stream import RATE

    first, native, selected = [], [], []
    max_tail = 0
    for start, data in windows:
        samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
        end = start + len(samples)
        rows, _ = model.transcribe(samples, language=language, beam_size=cfg.beam_size,
                                   temperature=0., word_timestamps=True, without_timestamps=True,
                                   condition_on_previous_text=False, no_speech_threshold=no_speech,
                                   log_prob_threshold=-1.,
                                   vad_filter=False, max_new_tokens=cfg.max_new_tokens,
                                   suppress_tokens=suppress[:])
        last_seek, second_seek = 0, None
        for index, row in enumerate(rows):
            require(index < 128 and last_seek <= row.seek and row.seek*160 < len(samples),
                    "unexpected upstream seek or row count")
            last_seek = row.seek
            entry = (start, end, row)
            native.append(entry)
            if not row.seek:
                first.append(entry)
                selected.append(entry)
                last = row.words[-1].end if row.words else row.end
                max_tail = max(max_tail, len(samples)-round(last*RATE))
            elif len(samples) - row.seek*160 >= remaining*16:
                if second_seek is None:
                    second_seek = row.seek
                if second_seek == row.seek:
                    selected.append(entry)
    return dict(first=first, native=native, one_resume=selected), max_tail / 16


def check(args, phase):
    if not (__debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode):
        raise ValueError("use python -IB")
    # Import the upstream distribution before adding any local SDK paths.
    import faster_whisper
    sys.path.insert(0, str(ROOT / "tools"))
    import measure_whisper_stream as measure
    from audio.vad import StreamSegmenter
    from models.whisper.registry import verify
    from whisper_eval.plan import check_ct, identity, load, require, source
    from whisper_eval.sdk_stream import LEGACY, Settings, bounds, plan_for
    from whisper_eval.worker import ct_stamps, load_backend

    sys.path.remove(str(ROOT / "app"))
    require(faster_whisper.__version__ == "1.2.1", "unexpected reference")
    phase[0] = "receipt"
    report = measure.audit(args.output)
    plan = load(args.output / "plan.json")
    trace = load(args.output / "trace.json", 128 << 20)
    cfg = Settings(**plan["settings"])
    require(report["quality"] and not cfg.retry_tail_ms and cfg.device == "cpu" and cfg.compute_type == "float32"
            and report["plan_sha256"] == identity(plan) and report["trace_sha256"] == identity(trace)
            and 96 <= args.remaining_ms < cfg.window_ms, "use a completed CPU FP32 control without retries")
    phase[0] = "input"
    pcm, clips, language, labels, pin = measure.materialize(args.manifest, args.references, cfg)
    expected = plan_for(cfg, clips, language, args.expect_id, sha256(pcm).hexdigest(), pin)
    if plan["schema"] == LEGACY:
        expected["schema"] = LEGACY
    require(plan == expected, "input, labels or registration changed")
    starts, _ = bounds(cfg, clips)
    options = cfg.options(language, args.silero_model)
    segmenter = StreamSegmenter(options["chunk_length"], options["vad_filter"], options["vad_parameters"],
                                pause_lookback_ms=cfg.pause_lookback_ms, early_pause=cfg.early_pause)
    windows = list(segmenter.push(pcm, final=True))
    require([(a, a+len(b)//2) for a, b in windows] ==
            [tuple(r[1:3]) for e in trace["events"] for r in e["commits"]],
            "all outer windows must have a matching control segment")

    phase[0] = "lineage"
    card, _ = verify(args.registered, args.expect_id)
    origin = source(card)
    conversion = check_ct(args.converted, origin)
    binding = dict(origin=origin, conversion=conversion, clips=[dict(language=language)])
    request = dict(provider="faster-whisper", device="cpu", compute_type="float32", cpu_threads=1, workers=1)
    stamps = ct_stamps(args.converted, binding)
    model, evidence = load_backend(binding, request, args.converted, None, None)
    phase[0] = "reference"
    # The native option applies to both the first pass and all resumes.
    threshold = .6 if args.upstream_silence else None
    routes, maximum = inspect_windows(model, windows, language, origin["suppress"], cfg, args.remaining_ms,
                                      no_speech=threshold)
    require(stamps == ct_stamps(args.converted, binding) and conversion == check_ct(args.converted, origin),
            "conversion changed during replay")
    phase[0] = "edit_counts"
    return dict(windows=len(windows), clips=len(clips), remaining_ms=args.remaining_ms,
                no_speech_threshold=threshold, log_prob_threshold=-1.,
                max_unassigned_ms=maximum, runtime=evidence["runtime"], compute=evidence["arithmetic"],
                conversion_sha256=evidence["conversion_sha256"], plan_sha256=report["plan_sha256"],
                reference={k: score(rows, labels, starts) for k, rows in routes.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("registered", "converted", "manifest", "references", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--expect-id", required=True)
    parser.add_argument("--silero-model", type=Path)
    parser.add_argument("--remaining-ms", type=int, default=2000)
    parser.add_argument("--upstream-silence", action="store_true",
                        help="apply faster-whisper's default 0.6 silence threshold to every pass")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false")
    phase = ["runtime"]
    try:
        result = check(args, phase)
    except Exception as exc:
        print(json.dumps(dict(result="rejected", phase=phase[0], category=type(exc).__name__)), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
