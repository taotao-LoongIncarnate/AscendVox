"""Repeat one local stream receipt, then compare every final field with previews disabled.

Only aggregate counts leave memory. The original schedule decides which
previews to allow. This probe is for correctness and collects no timings.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import measure_whisper_stream as measure
from evaluation.wer import distance, words
from models.whisper.shape import digest, identity, load, require
from whisper_eval import sdk_stream
from whisper_eval.sdk_stream import MS, NS, RATE, Settings, bounds


def check_edits(rows, settings, clips, labels, quality):
    """Independent scalar edit distance on both continuous and timed units."""
    starts, _ = bounds(settings, clips)
    heard = [[] for _ in starts]
    for row in rows:
        for word in row.words:
            midpoint = (round(word.start*RATE) + round(word.end*RATE)) // 2
            heard[bisect_right(starts, midpoint)-1].extend(words(word.word))
    stats = {}
    for key, flatten in (("words", list), ("chars", "".join)):
        left = flatten(term for clip in labels for term in clip)
        right = flatten(term for clip in heard for term in clip)
        require((len(left)+1)*(len(right)+1) <= 8_000_000, "use a shorter probe")
        edits = dict(reference=len(left), hypothesis=len(right), continuous_errors=distance(left, right),
                     errors=sum(distance(flatten(a), flatten(b)) for a, b in zip(labels, heard, strict=True)))
        require(all(quality[key][name] == value for name, value in edits.items()), "edit counts changed")
        stats[key] = edits
    return stats


def observe(model, pcm, cfg, trace, options):
    """Replay the exact packet boundaries and preview admission decisions."""
    fixed = []
    previous = rounds = spent = reuses = previews = 0
    raw = memoryview(pcm)
    with model.stream(**options) as session:
        for event in trace["events"]:
            end = event["samples"]
            delay = event["start_ns"] - end * NS
            allow = cfg.preview_queue_ms is None or delay <= cfg.preview_queue_ms * MS
            update = (session.flush(end_sample=end) if event["flush"]
                      else session.feed(raw[2*previous:2*end], start_sample=previous, allow_preview=allow))
            rounds += event["fresh"]
            spent += event["exhausted"]
            reuses += event.get("reused", False)
            previews += event["fresh"] and event.get("endpoint") is not None
            pending = list(session.pending_endpoint) if session.pending_endpoint is not None else None
            stamps = [[row.id, round(row.start*RATE), round(row.end*RATE)] for row in update.committed]
            require(stamps == [row[:3] for row in event["commits"]]
                    and update.samples == end and update.final == event["flush"]
                    and pending == event.get("endpoint") and session.pending_samples == event["pending"]
                    and [list(v) for v in update.tail_retries] == event.get("tail_retries", [])
                    and [list(v) for v in update.tail_checks] == event.get("tail_checks", [])
                    and rounds == session.preview_rounds and spent == session.preview_exhaustions
                    and reuses == session.endpoint_reuses and previews == session.endpoint_previews,
                    "stream schedule diverged")
            fixed.extend(update.committed)
            previous = end
    # Commit-only public API, using its own internal packet sizes.
    plain = dict(options, preview_interval=None, first_preview_interval=None, endpoint_preview_delay=None,
                 require_offsets=False, max_preview_tokens=None, max_feed_samples=None)
    expected = list(model.transcribe_stream(raw, **plain))
    require(fixed and fixed == expected, "different final segments")
    return fixed


def check(args, phase):
    report = measure.audit(args.output)
    plan = load(args.output / "plan.json")
    trace = load(args.output / "trace.json", 128 << 20)
    cfg = Settings(**plan["settings"])
    require(identity(plan) == report["plan_sha256"] and identity(trace) == report["trace_sha256"]
            and cfg.device == args.device and (cfg.endpoint_preview_ms or cfg.retry_tail_ms) and report["quality"],
            "use a complete endpoint or tail run on the specified device")
    phase[0] = "input"
    pcm, clips, language, labels, pin = measure.materialize(args.manifest, args.references, cfg)
    require(plan == sdk_stream.plan_for(cfg, clips, language, args.expect_id, sha256(pcm).hexdigest(), pin)
            and (args.registered / "model.json").is_file(), "recording or model mismatch")
    options = cfg.options(language, args.silero_model)
    phase[0] = "runtime"
    import faster_whisper
    from models.whisper import streaming
    from audio import vad
    bound = trace["binding"]
    require(Path(faster_whisper.__file__).resolve() == ROOT / "app/faster_whisper/__init__.py"
            and bound["tool_sha256"] == identity([digest(name) for name in
                (measure.__file__, sdk_stream.__file__, streaming.__file__, vad.__file__, ROOT / "app/SHA256SUMS")]),
            "repeat with the original runtime")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "binding"
        with faster_whisper.WhisperModel(args.registered, expected_id=args.expect_id, run_dir=path,
                                         device=args.device, compute_type=cfg.compute_type, cpu_threads=1,
                                         local_files_only=True) as model:
            loaded = load(path / "loaded.json")
            require(all(loaded[k] == bound[k] for k in ("device", "dtype", "model_id", "cache_key", "probe_sha256")),
                    "runtime configuration changed")
            phase[0] = "schedule_and_finals"
            rows = observe(model, pcm, cfg, trace, options)
    phase[0] = "edits"
    quality = check_edits(rows, cfg, clips, labels, report["quality"])
    return dict(device=args.device, samples=len(pcm)//2, clips=len(clips), segments=len(rows),
                word_objects=sum(len(row.words) for row in rows), identical_finals=True, quality=quality,
                candidates=report.get("endpoint_previews", 0), reused=report.get("endpoint_reuses", 0),
                retries=report.get("tail_retries", 0), additions=report.get("tail_additions", 0),
                endpoint_requested=bool(cfg.endpoint_preview_ms),
                within_limits=report["within_requested_limits"])


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("registered", "manifest", "references", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--expect-id", required=True)
    cli.add_argument("--device", choices=("cpu", "910B3"), required=True)
    cli.add_argument("--silero-model", type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    phase = ["receipt"]
    try:
        result = check(args, phase)
    except Exception as exc:
        print(json.dumps(dict(result="rejected", phase=phase[0], category=type(exc).__name__)), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    exercised = result["reused"] if result["endpoint_requested"] else result["retries"]
    return 0 if result["within_limits"] and exercised else 1


if __name__ == "__main__":
    raise SystemExit(main())
