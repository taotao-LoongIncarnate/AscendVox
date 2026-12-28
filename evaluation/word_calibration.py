"""Fit and verify a per-model internal word-boundary lag on independent labels.

Postprocessing only. No model inference, network or default profile activation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
from statistics import median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.word_timestamps import (
    Measurement, SOURCES, STRUCTURAL, _decode, _key, _prediction, hypothesis, reference, visit,
)

ALGORITHM = "whisper-interior-word-lag.v1"
RATE = 16000
DIGEST = re.compile(r"[a-f0-9]{64}")


class Rejected(Exception):
    """A safe diagnostic message with no transcript, labels or caller paths."""


def check(ok, reason):
    if not ok:
        raise Rejected(reason)


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return sha256(encode(value)).hexdigest()


def shift_boundaries(row, frames):
    """Move only contiguous internal boundaries, preserving endpoints and order."""
    if len(row) <= 1 or not frames:
        return row
    if (any(w["start"] >= w["end"] for w in row)
            or any(a["end"] != b["start"] for a, b in zip(row, row[1:]))):
        return row
    cuts = [round(row[0]["start"] * RATE)] + [round(w["end"] * RATE) for w in row]
    if any(a >= b for a, b in zip(cuts, cuts[1:])):
        return row
    adjusted = cuts[:]
    step = RATE // 50
    if frames > 0:
        for i in range(1, len(row)):
            minimum = min(step, cuts[i] - cuts[i-1])
            adjusted[i] = max(adjusted[i-1] + minimum, cuts[i] - step * frames)
    else:
        for i in range(len(row) - 1, 0, -1):
            minimum = min(step, cuts[i+1] - cuts[i])
            adjusted[i] = min(adjusted[i+1] - minimum, cuts[i] - step * frames)
    return [dict(w, start=adjusted[i] / RATE if i else w["start"],
                 end=adjusted[i+1] / RATE if i < len(row) - 1 else w["end"])
            for i, w in enumerate(row)]


def binding(document, loaded):
    """Bind the calibration to actual model readback and decoding settings."""
    check("word_timing" not in document, "input has already been adjusted")
    model_id = document["model_id"]
    check(isinstance(model_id, str) and re.fullmatch(r"(wsp|lv3)-[0-9a-f]{64}", model_id)
          and loaded["model_id"] == model_id, "registered model and receipt mismatch")
    check(loaded["device"] in ("cpu", "npu") and loaded["dtype"] in ("float16", "float32")
          and all(DIGEST.fullmatch(loaded[k]) for k in ("cache_key", "probe_sha256")),
          "missing runtime key, precision or readback identity")
    counts = ("parameters_checked", "probes", "encoder_layers", "decoder_layers", "projection")
    check(all(type(loaded[k]) is int and loaded[k] > 0 for k in counts)
          and loaded["probes"] <= loaded["parameters_checked"], "invalid model load receipt")
    info = document["info"]
    lang = info["language"]
    opts = info["transcription_options"]
    check(re.fullmatch("[a-z]{2,3}", lang) and opts["language"] in (None, lang)
          and all(row["language"] == lang for row in document["segments"]),
          "provide one language per profile")
    check(opts["word_timestamps"] is True and opts["task"] in ("transcribe", "translate")
          and opts["feature_padding"] in ("waveform", "faster_whisper")
          and opts["timestamp_mode"] in ("window", "tokens"),
          "expected word timestamps and explicit frontend settings")
    validate_clock(document)
    return dict(model_id=model_id, language=lang, task=opts["task"], timestamp_mode=opts["timestamp_mode"],
                feature_padding=opts["feature_padding"], device=loaded["device"], dtype=loaded["dtype"],
                runtime_key=loaded["cache_key"], readback=loaded["probe_sha256"],
                options_sha256=digest([opts, info["vad_options"]]), receipt_sha256=digest(loaded))


def validate_clock(document):
    """Require strict intervals. Never repair a damaged or overlapping source."""
    duration = document["info"]["duration"]
    check(type(duration) in (float, int) and math.isfinite(duration) and duration >= 0,
          "invalid transcript duration")
    last = 0.
    for segment in document["segments"]:
        check(last <= segment["start"] < segment["end"] <= duration and segment["words"],
              "invalid segment clock or missing words")
        previous = segment["start"]
        for word in segment["words"]:
            check(previous <= word["start"] < word["end"] <= segment["end"],
                  "invalid or overlapping word clock")
            previous = word["end"]
        last = segment["end"]


def adjusted(document, frames):
    """Return new segment and word mappings without mutating the transcript."""
    rows = [dict(row, words=shift_boundaries(row["words"], frames)) for row in document["segments"]]
    updated = dict(document, segments=rows)
    validate_clock(updated)
    return updated


def interior(document):
    # Match the lexical indices used by the independent word timing gate.
    eligible = []
    for segment in document["segments"]:
        words = segment.get("words") or []
        contiguous = all(a["end"] == b["start"] for a, b in zip(words, words[1:]))
        for i, word in enumerate(words):
            if _key(word["word"]):
                eligible.append((contiguous and i > 0, contiguous and i + 1 < len(words)))
    return eligible


def reason_codes(dev, before, after, frames, interior_count):
    causes = []
    if any(dev["counts"][key] for key in STRUCTURAL):
        causes.append("invalid_development_times")
    if not interior_count:
        causes.append("no_reliable_interior_boundaries")
    if not frames:
        causes.append("zero_quantized_lag")
    if not after["metric_pass"]:
        causes.append("holdout_threshold_failed")
    if after["coverage"] <= before["coverage"]:
        causes.append("no_holdout_coverage_gain")
    for side in ("onset_absolute_ms", "offset_absolute_ms"):
        if not before[side] or not after[side] or after[side]["p95"] > before[side]["p95"]:
            causes.append(side + "_p95_not_verified")
    return causes


def calibrate(development, holdout, source, tolerance_ms, min_coverage, max_cells=8_000_000,
              expected_id=None):
    """Estimate once. Never inspect holdout timings to select the lag."""
    check(source in SOURCES, "unrecognized reference source")
    dev, before, after = (Measurement(tolerance_ms, min_coverage, max_cells, expected_id)
                          for _ in range(3))
    frozen = None
    seen = set()
    residuals = []
    frames = None
    evidence = [sha256(), sha256()]
    paired = Counter(improved=0, unchanged=0, worse=0)

    def consume(label, pair):
        nonlocal frozen
        check(pair is not None, "missing transcript or sibling loaded.json")
        document, loaded = pair
        current = binding(document, loaded)
        if frozen is None:
            frozen = current
            check(expected_id is None or current["model_id"] == expected_id, "unexpected registered model")
        check(frozen == current, "mixed model, precision, device, language or decoding settings")
        keys, times = reference(label)
        positions = [[round(t * RATE) for t in pair] for pair in times]
        fingerprints = {
            ("id", label["request_id"]),
            ("labels", digest([round(label["duration"] * RATE), keys, positions])),
            ("transcript", digest(document)),
        }
        if "audio_sha256" in label:
            check(DIGEST.fullmatch(label["audio_sha256"]), "invalid audio SHA-256")
            fingerprints.add(("audio", label["audio_sha256"]))
        check(seen.isdisjoint(fingerprints), "duplicate recording or development/holdout overlap")
        seen.update(fingerprints)
        evidence[int(frames is not None)].update(encode([label, document, loaded]) + b"\n")
        if frames is None:
            edges = interior(document)

            def observe(j, truth, observed):
                for i, allowed in enumerate(edges[j]):
                    if allowed:
                        residuals.append((observed[i] - truth[i]) * 1000)

            dev.add(label, document, observe=observe)
        else:
            x = before.counts["within_tolerance"]
            y = after.counts["within_tolerance"]
            before.add(label, document)
            after.add(label, adjusted(document, frames))
            gain = (after.counts["within_tolerance"] - y) - (before.counts["within_tolerance"] - x)
            paired["improved" if gain > 0 else "worse" if gain < 0 else "unchanged"] += 1

    visit(development, consume, receipt=True)
    signed_ms = median(residuals) if residuals else 0.
    frames = round(signed_ms / 20)
    check(abs(frames) < 1500, "lag estimate exceeds a Whisper context window")
    visit(holdout, consume, receipt=True)
    train, initial, corrected = (m.summary(source) for m in (dev, before, after))
    causes = reason_codes(train, initial, corrected, frames, len(residuals))
    return dict(algorithm=ALGORITHM, binding=frozen, sample_rate=RATE, frame_samples=RATE//50,
                reference_source=source, development=train, holdout_before=initial, holdout_after=corrected,
                paired_recordings=dict(paired),
                development_sha256=evidence[0].hexdigest(), holdout_sha256=evidence[1].hexdigest(),
                interior_observations=len(residuals), signed_median_ms=signed_ms, lag_frames=frames,
                approved=not causes, rejection_reasons=causes)


def apply(profile, document, receipt):
    settings = profile["calibration"]
    check(digest(settings) == profile["fingerprint"], "calibration fingerprint mismatch")
    check(settings["algorithm"] == ALGORITHM and settings["frame_samples"] == RATE//50
          and settings["sample_rate"] == RATE and settings["reference_source"] in SOURCES,
          "unsupported timestamp correction version")
    frames = settings["lag_frames"]
    check(type(frames) is int and 0 < abs(frames) < 1500
          and frames == round(settings["signed_median_ms"] / 20), "invalid lag")
    check(settings["approved"] is True and not settings["rejection_reasons"]
          and not reason_codes(settings["development"], settings["holdout_before"],
                               settings["holdout_after"], frames, settings["interior_observations"]),
          "profile has no passing independent validation")
    check(binding(document, receipt) == settings["binding"], "profile and input runtime settings differ")
    result = adjusted(document, frames)
    counts = Counter()
    hypothesis(result, result["info"]["duration"], counts)
    check(not any(counts[k] for k in STRUCTURAL), "invalid transcript timeline")
    result["word_timing"] = dict(algorithm=ALGORITHM, fingerprint=profile["fingerprint"],
                                 lag_frames=frames, reference_source=settings["reference_source"],
                                 original_sha256=digest(document))
    return result


def _local_json(path):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as stream:
        check(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "expected a regular profile")
        return _decode(stream.read())


def save(path, value):
    blob = encode(value) + b"\n"
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as dst:
        dst.write(blob)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", allow_abbrev=False)
    fit.add_argument("--development", type=Path, required=True)
    fit.add_argument("--holdout", type=Path, required=True)
    fit.add_argument("--reference-source", choices=SOURCES, required=True)
    fit.add_argument("--tolerance-ms", type=float, required=True)
    fit.add_argument("--min-coverage", type=float, required=True)
    fit.add_argument("--max-cells", type=int, default=8_000_000)
    fit.add_argument("--expect-id")
    fit.add_argument("--profile", type=Path, required=True)
    use = commands.add_parser("apply", allow_abbrev=False)
    use.add_argument("--profile", type=Path, required=True)
    use.add_argument("--expect-fingerprint")
    use.add_argument("--transcript", type=Path, required=True)
    use.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "fit":
            report = calibrate(args.development, args.holdout, args.reference_source, args.tolerance_ms,
                               args.min_coverage, args.max_cells, args.expect_id)
            result = dict(calibration=report, fingerprint=digest(report))
            if report["approved"]:
                save(args.profile, result)
            print(encode(result).decode())
            return 0 if report["approved"] else 1
        profile = _local_json(args.profile)
        check(args.expect_fingerprint is None or args.expect_fingerprint == profile["fingerprint"],
              "unexpected calibration fingerprint")
        path = args.transcript
        folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            pair = _prediction(folder, path.name, receipt=True)
        finally:
            os.close(folder)
        check(pair is not None, "missing transcript or sibling loaded.json")
        result = apply(profile, *pair)
        save(args.output, result)
        print(encode(result["word_timing"]).decode())
        return 0
    except Rejected as exc:
        print(json.dumps(dict(error=str(exc))))
    except FileExistsError:
        print(json.dumps(dict(error="output already exists")))
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, OSError):
        print(json.dumps(dict(error="invalid calibration, manifest, runtime receipt, transcript or path")))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
