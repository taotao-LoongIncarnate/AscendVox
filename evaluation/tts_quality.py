"""Evaluate local 24 kHz WAVs with optional paired ASR transcripts and speaker embeddings."""
import argparse
from array import array
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys
import wave

from .wer import distance, words

RATE = 24000
FULL = 32768
QUIET_POWER = FULL**2 * 10**(-45/10)  # 20 ms RMS below -45 dBFS


def waveform(path, seams=()):
    """Inspect joins at supplied sample offsets, not arbitrary HTTP read boundaries."""
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("expected 24 kHz mono signed 16-bit WAV")
        n = wav.getnframes()
        if not n or any(type(i) is not int or i <= 0 or i >= n for i in seams) or list(seams) != sorted(set(seams)):
            raise ValueError("empty audio or invalid seam offsets")
        offset = clipped = longest = quiet = power = peak = step = k = total = 0
        leading = previous = None
        while offset < n:
            size = min(RATE // 50, n - offset)
            data = wav.readframes(size)
            if len(data) != size * 2:
                raise ValueError("truncated WAV")
            x = array("h", data)
            if sys.byteorder != "little":
                x.byteswap()
            while k < len(seams) and seams[k] < offset + size:
                j = seams[k] - offset
                step = max(step, abs(x[j] - (x[j-1] if j else previous)))
                k += 1
            previous = x[-1]
            peak = max(peak, max(x), -min(x))
            total += sum(x)
            clipped += x.count(-FULL) + x.count(FULL-1)
            energy = sum(v*v for v in x)
            power += energy
            if energy < size * QUIET_POWER:
                quiet += size
            else:
                if leading is None:
                    leading = quiet
                else:
                    longest = max(longest, quiet)
                quiet = 0
            offset += size
    return {
        "audio_s": n / RATE, "peak": peak / FULL, "rms": math.sqrt(power/n) / FULL,
        "quiet": leading is None, "constant": power*n == total*total,
        "abs_dc": abs(total) / (n*FULL), "clip_fraction": clipped/n,
        "leading_ms": (n if leading is None else leading) * 1000/RATE,
        "trailing_ms": quiet * 1000/RATE, "pause_ms": longest * 1000/RATE,
        "seams": k, "seam_step": step/FULL if k else None,
    }


def cosine(a, b):
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b) or not a:
        raise ValueError("missing or unequal embedding dimensions")
    if any(type(x) not in (int, float) or not math.isfinite(x) for seq in (a, b) for x in seq):
        raise ValueError("invalid embedding")
    x, y = math.hypot(*a), math.hypot(*b)
    if x == 0 or y == 0 or not math.isfinite(x + y):
        raise ValueError("invalid embedding norm")
    return max(-1.0, min(1.0, math.fsum((i/x)*(j/y) for i, j in zip(a, b))))


def tokens(text, unit):
    if not isinstance(text, str) or unit not in ("char", "word"):
        raise ValueError("expected a transcript and a char or word unit")
    normalized = words(text)
    return normalized if unit == "word" else "".join(normalized)


def observation(root, row, sample, encoder):
    wav = root / sample["wav"]
    metrics = waveform(wav, sample.get("seams", []))
    if "reference" in row or "hypothesis" in sample:
        ref = tokens(row.get("reference"), row.get("unit"))
        hyp = tokens(sample.get("hypothesis"), row.get("unit"))
        if not ref:
            raise ValueError("empty normalized reference")
        metrics.update(units=len(ref), errors=distance(ref, hyp))
    if encoder is not None:
        if "embedding" in sample:
            raise ValueError("cannot mix supplied and computed embeddings")
        metrics["cosine"] = cosine(row["prompt_embedding"], encoder(str(wav)))
    elif "prompt_embedding" in row or "embedding" in sample:
        metrics["cosine"] = cosine(row.get("prompt_embedding"), sample.get("embedding"))
    return metrics


def totals(samples):
    result = {"clips": len(samples), "audio_s": sum(r["audio_s"] for r in samples),
              "quiet_clips": sum(r["quiet"] for r in samples),
              "constant_clips": sum(r["constant"] for r in samples),
              "mean_rms": sum(r["rms"] for r in samples)/len(samples),
              "seams": sum(r["seams"] for r in samples),
              "max_seam_step": max((r["seam_step"] for r in samples if r["seams"]), default=None)}
    for key in ("peak", "abs_dc", "clip_fraction", "leading_ms", "trailing_ms", "pause_ms"):
        result["max_" + key] = max(r[key] for r in samples)
    if "units" in samples[0]:
        result["units"] = sum(r["units"] for r in samples)
        result["errors"] = sum(r["errors"] for r in samples)
        result["error_rate"] = result["errors"] / result["units"]
    if "cosine" in samples[0]:
        result["mean_cosine"] = sum(r["cosine"] for r in samples)/len(samples)
        result["min_cosine"] = min(r["cosine"] for r in samples)
    return result


def evaluate(path, *, encoder=None, max_error_rate=None, max_regression_pp=None, min_cosine=None,
             max_clip_fraction=None, max_pause_ms=None, max_seam_step=None):
    for limit, lower, upper in (
            (max_error_rate, 0, math.inf), (max_regression_pp, -math.inf, math.inf),
            (min_cosine, -1, 1), (max_clip_fraction, 0, 1),
            (max_pause_ms, 0, math.inf), (max_seam_step, 0, 2)):
        if limit is not None and (not math.isfinite(limit) or not lower <= limit <= upper):
            raise ValueError("invalid quality threshold")
    groups = defaultdict(lambda: defaultdict(list))
    seen, shape = set(), None
    if encoder is not None:
        prompt = lru_cache(maxsize=64)(encoder)
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
            name, lang = row["id"], row["language"]
            if name in seen or not all(isinstance(v, str) and v.strip() for v in (name, lang)):
                raise ValueError("duplicate or invalid ID/language")
            seen.add(name)
            if encoder is not None:
                if "prompt_embedding" in row:
                    raise ValueError("cannot mix supplied and computed embeddings")
                row["prompt_embedding"] = prompt(str(path.parent / row["prompt_wav"]))
            elif "prompt_wav" in row:
                raise ValueError("prompt WAV requires a speaker encoder")
            profile = ("baseline" in row, "reference" in row, len(row.get("prompt_embedding", [])))
            if shape is not None and shape != profile:
                raise ValueError("incomplete pairing, transcript set or embedding set")
            shape = profile
            unit = row.get("unit")
            if ("reference" in row) != (unit is not None):
                raise ValueError("supply reference and unit together")
            if max_seam_step is not None and "seams" not in row["candidate"]:
                raise ValueError("missing candidate seam offsets")
            group = groups[lang, unit]
            for source in (("candidate", "baseline") if shape[0] else ("candidate",)):
                group[source].append(observation(path.parent, row, row[source], encoder))
        except (KeyError, ValueError, TypeError, AttributeError, OSError, EOFError, wave.Error, OverflowError) as err:
            raise ValueError(f"invalid metadata or audio on line {i} ({type(err).__name__})") from err
    if not seen:
        raise ValueError("empty manifest")
    results = []
    for (lang, unit), sources in groups.items():
        row = {"language": lang, "unit": unit, **{k: totals(v) for k, v in sources.items()}}
        candidate = row["candidate"]
        if "baseline" in row and "error_rate" in candidate:
            row["regression_pp"] = 100 * (candidate["error_rate"] - row["baseline"]["error_rate"])
        failures = [prefix + key for source, prefix in (("candidate", ""), ("baseline", "baseline_"))
                    for key in ("quiet_clips", "constant_clips") if row.get(source, {}).get(key)]
        for key, limit in (
                ("error_rate", max_error_rate), ("regression_pp", max_regression_pp),
                ("min_cosine", min_cosine), ("max_clip_fraction", max_clip_fraction),
                ("max_pause_ms", max_pause_ms), ("max_seam_step", max_seam_step)):
            if limit is None:
                continue
            value = row.get(key, candidate.get(key))
            if value is None:
                raise ValueError("missing evidence: " + key)
            if (value < limit if key == "min_cosine" else value > limit):
                failures.append(key)
        results.append(dict(row, failed_checks=failures))
    return {"clips": len(seen), "groups": results}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--speaker-onnx", type=Path, help="local CampPlus model for same-frontend diagnostics")
    for name in ("max-error-rate", "max-regression-pp", "min-cosine",
                 "max-clip-fraction", "max-pause-ms", "max-seam-step"):
        p.add_argument("--" + name, type=float)
    args = vars(p.parse_args(argv))
    manifest = args.pop("manifest")
    model = args.pop("speaker_onnx")
    encoder = None
    try:
        if model is not None:
            from models.cosyvoice2.frontend import SpeakerEncoder
            with model.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            encoder = SpeakerEncoder(str(model))
        report = evaluate(manifest, encoder=encoder, **args)
        if encoder is not None:
            report["frontend_speaker_sha256"] = digest
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        p.error(str(exc))
    print(json.dumps(dict(report, thresholds=args), indent=2, ensure_ascii=False, allow_nan=False))
    return int(any(group["failed_checks"] for group in report["groups"]))


if __name__ == "__main__":
    raise SystemExit(main())
