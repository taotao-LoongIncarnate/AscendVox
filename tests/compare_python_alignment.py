"""Local forced alignment diagnostics using identical PCM, text IDs and encoded inputs."""
import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def probe(model_path, manifest, local):
    # This routine runs inside the original isolated interpreter too. Do not
    # exchange PCM, full references, transcripts or model tensors in reports.
    import hashlib
    import json
    from pathlib import Path
    import wave

    import faster_whisper
    from faster_whisper import WhisperModel
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer
    import numpy as np

    if local:
        from models.whisper.alignment import align
    elif faster_whisper.__version__ != "1.2.1":
        raise ValueError("expected faster-whisper 1.2.1")
    model = WhisperModel(model_path, device="cpu", compute_type="float32",
                         local_files_only=True, cpu_threads=1)
    results = []
    root = Path(manifest).parent
    with open(manifest, encoding="utf-8") as lines:
        for line in lines:
            item = json.loads(line)
            source = (root / item["path"]).resolve(strict=True)
            if not source.is_relative_to(root) or not source.is_file():
                raise ValueError("use only a local file under the manifest directory")
            with wave.open(str(source), "rb") as f:
                if ((f.getframerate(), f.getsampwidth(), f.getnchannels()) != (16000, 2, 1)
                        or not 640 <= f.getnframes() <= 480000 - 1280 * 16):
                    raise ValueError("need 40 to 28720 ms of 16 kHz mono PCM16")
                pcm = np.frombuffer(f.readframes(f.getnframes()), "<i2")
                if len(pcm) != f.getnframes():
                    raise ValueError("truncated PCM")
            lang = item["language"]
            multilingual = model.is_multilingual if local else model.model.is_multilingual
            tokenizer = Tokenizer(model.hf_tokenizer, multilingual, "transcribe", lang)
            fixed = " " + item["reference"].strip().lower()
            if not fixed.strip():
                raise ValueError("provide a nonempty lexical reference")
            tokens = tokenizer.encode(fixed)
            shifts = []
            for lead in (240, 880, 617):
                padded = np.pad(pcm, (lead * 16, (1280 - lead) * 16))
                n = len(padded) // 160
                mel = pad_or_trim(model.feature_extractor(padded.astype(np.float32) / 32768)[:, :n])
                digest = hashlib.sha256(mel.tobytes() + np.asarray(tokens, "<i8").tobytes()).hexdigest()
                state = model.encode(mel)
                raw, = model.find_alignment(tokenizer, [tokens], state, n)
                if sum((r["tokens"] for r in raw), []) != tokens:
                    raise ValueError("raw path omitted text IDs")

                def summarize(words):
                    surfaces = [w["word"] for w in words]
                    if "".join(surfaces) != fixed:
                        raise ValueError("alignment did not reconstruct the supplied words")
                    key = hashlib.sha256(json.dumps(surfaces).encode()).hexdigest()
                    times = [[round(float(w[b]) * 1000) - lead for b in ("start", "end")] +
                             [float(w["probability"])] for w in words]
                    return key, times

                record = dict(digest=digest, raw=summarize(raw))
                if local:
                    words = align(model._check(), padded.tobytes(), lang, tokens, encoded=state)
                    record["subtitle"] = summarize(words)
                shifts.append(record)
            results.append(shifts)
    if not results:
        raise ValueError("empty manifest")
    return results


def errors(boundaries):
    a = np.abs(boundaries)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite time delta")
    p50, p95, largest = np.percentile(a, [50, 95, 100], method="inverted_cdf")
    return dict(boundaries=a.size, exact=int((a == 0).sum()), over_80_ms=int((a > 80).sum()),
                median_ms=float(p50), p95_ms=float(p95), max_ms=float(largest))


def compare(ref, local):
    if len(ref) != len(local):
        raise ValueError("different number of clips")
    for a, b in zip(ref, local):
        if len(a) != 3 or len(b) != 3:
            raise ValueError("missing a time shift")
        for left, right in zip(a, b):
            if left["digest"] != right["digest"] or left["raw"][0] != right["raw"][0]:
                raise ValueError("Mel, text token or raw word groups differ between implementations")

    def values(rows, key):
        batch = []
        for shifts in rows:
            if len({shift[key][0] for shift in shifts}) != 1:
                raise ValueError("different lexical units across shifts")
            batch.append(np.asarray([r[key][1] for r in shifts], dtype=np.float64))
        result = np.concatenate(batch, axis=1)
        if (result.ndim != 3 or result.shape[-1] != 3 or not np.isfinite(result).all()
                or (result[:, :, 0] > result[:, :, 1]).any()
                or (result[:, :, 2] < 0).any() or (result[:, :, 2] > 1).any()):
            raise ValueError("invalid alignment values")
        return result

    def stability(data):
        times = data[:, :, :2]
        return dict(words=data.shape[1], zero_durations=int((times[:, :, 0] == times[:, :, 1]).sum()),
                    shift_640_ms=errors(times[1] - times[0]), shift_377_ms=errors(times[2] - times[0]))

    upstream = values(ref, "raw")
    raw = values(local, "raw")
    delta = raw - upstream
    return dict(clips=len(ref), matched_inputs=3 * len(ref), evidence="automatic_relative_shift",
                upstream=stability(upstream), raw=stability(raw), subtitle=stability(values(local, "subtitle")),
                raw_vs_upstream=errors(delta[:, :, :2]), max_probability_delta=float(abs(delta[:, :, 2]).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-python", type=Path, required=True)
    parser.add_argument("--upstream-model", type=Path, required=True)
    parser.add_argument("--registered", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--stage", type=Path)
    args = parser.parse_args()
    root = args.stage or Path(__file__).resolve().parents[1]
    manifest = str(args.manifest.resolve(strict=True))
    ct2 = args.upstream_model.resolve(strict=True)
    registered = args.registered.resolve(strict=True)
    if not ct2.is_dir() or not registered.is_dir():
        parser.error("choose trusted local model directories")
    program = ("import sys,json\n" + inspect.getsource(probe) +
               "\nprint(json.dumps(probe(*sys.argv[1:], local=False), allow_nan=False))")
    expected = json.loads(subprocess.check_output(
        [str(args.upstream_python.absolute()), "-B", "-I", "-c", program, str(ct2), manifest]))
    sys.path.insert(0, str((root / "app").resolve(strict=True)))
    result = compare(expected, probe(str(registered), manifest, local=True))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
