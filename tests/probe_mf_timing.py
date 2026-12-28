"""CPU word boundary diagnostics on caller-provided FalaBrasil MF TextGrids.

Only read the two published archives pinned below. Do not download, unpack to
disk, train on, or distribute audio, speaker text or reference alignments.
"""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tarfile
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from check_word_timestamps import Measurement, percentiles, words
from calibrate_word_timestamps import shift_boundaries

REVISION = "0e4a0ae1762f3e461fc9f753216d9116d74bdc20"
ARCHIVES = {
    "female": (13774432, "a8d2b270ef94c8ee6fabb24c93f0aff94ec5c27cb28d000a0fbcb2c7d81660fd"),
    "male": (14374848, "551b9134977a819a60209ea4e42450b585176b2e63ce0efe27e8fd07d3b86d1e"),
}
RATE = 16000
SOURCE = "falabrasil_mf_word_tier_checked_against_manual_phones"


def tiers(data):
    """Read only the interval tiers and syntax of this pinned release."""
    result = {}
    for block in re.split(r"\n\s*item \[\d+\]:", data)[1:]:
        name = re.search(r'name = "([^"]+)"', block).group(1)
        if name not in ("words", "phones", "ortho"):
            continue
        n = int(re.search(r"intervals: size = (\d+)", block).group(1))
        intervals = re.findall(r'intervals \[\d+\]:\s*xmin = (\S+)\s*xmax = (\S+)\s*text = "([^"]*)"', block)
        if len(intervals) != n or name in result:
            return None
        result[name] = [(float(a), float(b), s.strip()) for a, b, s in intervals]
    return result


def inspect_clip(parts, counts):
    with wave.open(BytesIO(parts["wav"]), "rb") as f:
        if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (RATE, 2, 1):
            raise ValueError("unexpected MF audio geometry")
        n = f.getnframes()
        pcm = f.readframes(n)
        if len(pcm) != n * 2 or not 640 <= n <= RATE * 30:
            raise ValueError("invalid MF audio")
    grid = tiers(parts["TextGrid"].decode("utf-8"))
    counts["clips"] += 1
    if grid is None:
        counts["invalid_tier"] += 1
        return None
    text = parts["txt"].decode("utf-8")
    flags = set()
    for key in ("words", "phones"):
        last = 0.
        for a, b, _ in grid[key]:
            if not (last == a < b and b * RATE <= n + 1):
                flags.add("invalid_clock")
            last = b
        if abs(last * RATE - n) > 1:
            flags.add("invalid_clock")
        if key == "words" and round(last * RATE) != n:
            counts["subsample_clock_delta"] += 1
    phone_edges = {0.} | {b for _, b, _ in grid["phones"]}
    labels = []
    for a, b, token in grid["words"]:
        counts["word_tier_intervals"] += 1
        counts["exact_phone_ends"] += b in phone_edges
        if a not in phone_edges or b not in phone_edges:
            flags.add("different_phone_edge")
        if not token:
            flags.add("empty_label")
        if token == "_":
            continue
        if not token.isalpha():
            flags.add("nonlexical_label")
        counts["lexical_ends_after_last_sample"] += b * RATE > n
        labels.append(dict(word=token.casefold(), start=a, end=min(b, n / RATE)))
    expected = [w["word"] for w in labels]
    if not labels or words(text) != expected or words(" ".join(s for _, _, s in grid["ortho"])) != expected:
        flags.add("inconsistent_text")
    counts.update(flags)
    if not flags:
        counts["eligible_clips"] += 1
        counts["lexical_clip_edges"] += labels[0]["start"] == 0 and abs(labels[-1]["end"] - n / RATE) <= 1 / RATE
        return dict(duration=n / RATE, words=labels), pcm


def corpus(folder, split, pairs):
    counts = Counter()
    valid = {}
    for tag, (length, digest) in ARCHIVES.items():
        path = folder / (tag + ".tar.gz")
        with path.open("rb") as stream:
            data = stream.read(length + 1)
        if len(data) != length or sha256(data).hexdigest() != digest:
            raise ValueError("MF archive differs from the pinned release")
        entries = {}
        with tarfile.open(fileobj=BytesIO(data), mode="r|gz") as archive:
            for member in archive:
                match = re.fullmatch(tag[0].upper() + r"-(\d{3})\.(wav|txt|TextGrid)", member.name)
                if not match:
                    continue
                parts = entries.setdefault(int(match.group(1)), {})
                kind = match.group(2)
                if not member.isfile() or kind in parts:
                    raise ValueError("expected regular unique MF files")
                parts[kind] = archive.extractfile(member).read()
        for key, parts in entries.items():
            item = inspect_clip(parts, counts)
            if item:
                valid.setdefault(key, {})[tag] = item
    chosen = []
    for number, recordings in sorted(valid.items()):
        if recordings.keys() != ARCHIVES.keys():
            continue
        (first, _), (second, _) = recordings.values()
        if [w["word"] for w in first["words"]] != [w["word"] for w in second["words"]]:
            counts["unmatched_pair_text"] += 1
            continue
        counts["eligible_pairs"] += 1
        if number % 2 == int(split == "development"):
            chosen.append(number)
    if not 1 <= pairs <= len(chosen):
        raise ValueError(f"provide 1 to {len(chosen)} pairs for this split")
    subset = chosen[:pairs]
    samples = [r for k in subset for r in valid[k].values()]
    stats = dict(dataset="falabrasil/mf", revision=REVISION, audit=dict(counts),
                 split=split, pairs=pairs, eligible_in_split=len(chosen),
                 sentence_ids_sha256=sha256(json.dumps(subset).encode()).hexdigest(),
                 reference_words=sum(len(item["words"]) for item, _ in samples))
    return stats, samples


def lag_frames(dev, model_id):
    """Freeze the median signed interior error on disjoint development data."""
    if (dev.get("dataset") != "falabrasil/mf" or dev.get("revision") != REVISION
            or dev.get("split") != "development" or dev.get("model_id") != model_id
            or dev.get("device") != "cpu" or dev.get("compute_type") != "float32"):
        raise ValueError("use a development report from the same dataset, model and precision")
    subtitle = dev["results"]["subtitle"]
    if (subtitle["reported_reference_source"] != SOURCE or not subtitle["interior_boundaries"]["total"]
            or subtitle["counts"]["valid_timed_matches"] != dev["reference_words"]):
        raise ValueError("incomplete timing evidence for calibration")
    median = subtitle["median_signed_ms"]["interior"]
    if type(median) not in (float, int) or not math.isfinite(median) or abs(median) > 30000:
        raise ValueError("invalid lag estimate")
    return round(median / 20)


def run(samples, model_path, transcribe, dev=None):
    import numpy as np
    from faster_whisper import WhisperModel
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer
    from models.whisper.alignment import align

    forced = ["raw", "subtitle"] + (["adjusted"] if dev else [])
    arms = forced + (["transcribe"] if transcribe else [])
    if dev and transcribe:
        arms.append("transcribe_adjusted")
    metrics = {key: Measurement(80., .9, 8_000_000) for key in arms}
    signed = {key: {k: [] for k in ("first", "interior", "last")} for key in forced}
    with WhisperModel(model_path, device="cpu", cpu_threads=1, compute_type="float32",
                      local_files_only=True) as model:
        lag = lag_frames(dev, model.model_id) if dev is not None else None
        tok = Tokenizer(model.hf_tokenizer, model.is_multilingual, "transcribe", "pt")
        for ref, pcm in samples:
            audio = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
            frames = len(audio) // 160
            state = model.encode(pad_or_trim(model.feature_extractor(audio)[:, :frames]))
            fixed = " " + " ".join(w["word"] for w in ref["words"])
            ids = tok.encode(fixed)
            raw, = model.find_alignment(tok, [ids], state, frames)
            standard = align(model._check(), pcm, "pt", ids, encoded=state)
            info = dict(duration=ref["duration"])
            candidates = dict(raw=raw, subtitle=standard)
            if dev:
                candidates["adjusted"] = shift_boundaries(standard, lag)
            for key, row in candidates.items():
                if [w["word"].strip() for w in row] != [w["word"] for w in ref["words"]]:
                    raise ValueError("forced alignment lost lexical boundaries")
                segment = dict(start=0., end=ref["duration"], text=fixed, words=row)
                metrics[key].add(ref, dict(info=info, segments=[segment]))
                for j, (word, truth) in enumerate(zip(row, ref["words"])):
                    for side in ("start", "end"):
                        edge = j + int(side == "end")
                        group = "first" if not edge else "last" if edge == len(row) else "interior"
                        signed[key][group].append((word[side] - truth[side]) * 1000)
            if transcribe:
                rows, meta = model.transcribe(audio, language="pt", beam_size=1, temperature=0.,
                                              max_new_tokens=256, condition_on_previous_text=False,
                                              word_timestamps=True, without_timestamps=True,
                                              vad_filter=False, feature_padding="faster_whisper")
                pred = dict(info=dict(duration=meta.duration), segments=[asdict(s) for s in rows])
                metrics["transcribe"].add(ref, pred)
                if dev:
                    for segment in pred["segments"]:
                        if segment["words"]:
                            segment["words"] = shift_boundaries(segment["words"], lag)
                    metrics["transcribe_adjusted"].add(ref, pred)
        reports = {key: item.summary(SOURCE) for key, item in metrics.items()}
        for key, buckets in signed.items():
            reports[key]["median_signed_ms"] = {name: round(statistics.median(values), 3)
                                                for name, values in buckets.items() if values}
            # The lexical annotations span the whole file. Report internal
            # starts and ends separately from these two trivially known edges.
            interior = [abs(x) for x in buckets["interior"]]
            reports[key]["interior_boundaries"] = dict(
                total=len(interior), within_80_ms=sum(x <= 80 for x in interior),
                absolute_ms=percentiles(interior))
        return dict(model_id=model.model_id, device="cpu", compute_type="float32",
                    calibration_pairs=dev["pairs"] if dev else None, frozen_lag_frames=lag, results=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "holdout"), required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--registered", type=Path)
    parser.add_argument("--transcribe", action="store_true")
    parser.add_argument("--calibration", type=Path, help="apply a frozen development report only on holdout")
    args = parser.parse_args()
    if args.transcribe and not args.registered:
        parser.error("provide a registered multilingual model for transcription")
    dev = None
    if args.calibration:
        if args.split != "holdout" or not args.registered:
            parser.error("calibration requires --registered and --split holdout")
        dev = json.loads(args.calibration.read_text(encoding="utf-8"))
    stats, samples = corpus(args.archives.resolve(strict=True), args.split, args.pairs)
    if args.registered:
        sys.path.insert(0, str(((args.stage or ROOT) / "app").resolve(strict=True)))
        stats.update(run(samples, args.registered.resolve(strict=True), args.transcribe, dev))
    print(json.dumps(stats, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
