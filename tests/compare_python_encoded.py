"""CPU differential for public feature-level APIs on two caller-supplied utterances."""
import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys


def probe(path, manifest, expected_id=None):
    import dataclasses
    from hashlib import sha256
    import json
    from pathlib import Path
    import wave

    import faster_whisper
    from faster_whisper import BatchedInferencePipeline, WhisperModel
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer
    from faster_whisper.transcribe import get_suppressed_tokens
    import numpy as np

    def signature(tokens):
        return sha256(np.asarray(tokens, "<i8").tobytes()).hexdigest()

    def fingerprint(text):
        return sha256(text.encode("utf-8")).hexdigest()

    scopes = dict(expected_id=expected_id) if expected_id else {}
    if not expected_id and faster_whisper.__version__ != "1.2.1":
        raise ValueError("expected faster-whisper 1.2.1")
    model = WhisperModel(path, device="cpu", compute_type="float32", local_files_only=True,
                         cpu_threads=1, **scopes)
    root = Path(manifest).parent
    raw = []
    with open(manifest, encoding="utf-8") as lines:
        for _ in range(2):
            ref = json.loads(next(lines))
            source = (root / ref["path"]).resolve(strict=True)
            if not source.is_relative_to(root) or not source.is_file():
                raise ValueError("WAV files must be inside the manifest directory")
            with wave.open(str(source), "rb") as audio:
                n = audio.getnframes()
                if ((audio.getframerate(), audio.getsampwidth(), audio.getnchannels()) != (16000, 2, 1)
                        or not 320 <= n <= 480000):
                    raise ValueError("expected 20 ms to 30 s of mono 16 kHz PCM16")
                data = audio.readframes(n)
                if len(data) != 2 * n:
                    raise ValueError("truncated WAV")
            raw.append((ref["language"], data))
    if raw[0][0] != raw[1][0] or raw[0][1] == raw[1][1]:
        raise ValueError("use two different recordings in the same language")
    language = raw[0][0]
    multi = model.is_multilingual if expected_id else model.model.is_multilingual
    tok = Tokenizer(model.hf_tokenizer, multi, "transcribe", language)
    mask = list(get_suppressed_tokens(tok, [-1]))
    _, info = model.transcribe(np.zeros(640, np.float32), language=language, task="transcribe",
                               vad_filter=False, without_timestamps=True, word_timestamps=False,
                               beam_size=1, temperature=0., max_new_tokens=256, no_speech_threshold=None,
                               condition_on_previous_text=False, suppress_blank=True, suppress_tokens=mask)
    options = info.transcription_options
    features, metadata, reports, frames = [], [], [], []
    for i, (_, data) in enumerate(raw):
        samples = np.frombuffer(data, "<i2").astype(np.float32) / 32768.
        x = model.feature_extractor(samples)
        n = len(samples) // 160
        if x.shape[1] != n + 1:
            raise ValueError("expected exactly one guard frame")
        features.append(pad_or_trim(x[:, :n]))
        frames.append(n)
        metadata.append(dict(offset=.25+31*i, duration=len(samples)/16000))
        state = model.encode(features[-1])
        report = dict(samples=len(samples), pcm=sha256(data).hexdigest(),
                      mel=sha256(x.astype("<f4").tobytes()).hexdigest())
        for label, hotwords in (("plain", None), ("hints", "Whisper NPU")):
            prompt = model.get_prompt(tok, [], without_timestamps=True, hotwords=hotwords)
            result, avg, temp, ratio = model.generate_with_fallback(state, prompt, tok, options)
            tokens, = result.sequences_ids
            report[label] = dict(prompt=signature(prompt), tokens=signature(tokens), count=len(tokens),
                                 text=fingerprint(tok.decode(tokens)), compression_ratio=ratio,
                                 avg_logprob=avg, temperature=temp, score=result.scores[0],
                                 no_speech_prob=result.no_speech_prob,
                                 pieces=fingerprint(json.dumps(result.sequences)),
                                 logits=type(result.logits).__name__)
        row, = model.generate_segments(x, tok, dataclasses.replace(options), False, encoder_output=state)
        report["segments"] = dict(tokens=signature(row.tokens), text=fingerprint(row.text),
                                  seek=row.seek, start=row.start, end=row.end)
        reports.append(report)

    pipeline = BatchedInferencePipeline(model)
    x = np.stack(features)
    states, batch = pipeline.generate_segment_batched(x, tok, options)
    outputs = pipeline.forward(x, tok, metadata, options)
    segments = []
    for item, (rendered,), report, meta in zip(batch, outputs, reports, metadata, strict=True):
        for key, row in (("batch", item), ("forward", rendered)):
            record = dict(tokens=signature(row["tokens"]), avg_logprob=row["avg_logprob"],
                          no_speech_prob=row["no_speech_prob"])
            if key == "forward":
                record.update(text=fingerprint(row["text"]), seek=row["seek"],
                              start=row["start"], end=row["end"])
            report[key] = record
        segments.append([dict(start=meta["offset"], end=meta["offset"]+meta["duration"],
                              tokens=item["tokens"], seek=round(meta["offset"]*100))])
    model.add_word_timestamps(segments, tok, states, frames, options.prepend_punctuations,
                              options.append_punctuations, 0.)
    for (row,), report in zip(segments, reports, strict=True):
        report["words"] = [[fingerprint(w["word"]), w["start"], w["end"], w["probability"]]
                           for w in row["words"]]
    if expected_id:
        model.close()
    return reports


def compare(left, right):
    mismatches, delta = [], {}
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        for key in ("samples", "pcm", "mel"):
            if a[key] != b[key]:
                mismatches.append([i, key])
        for api in ("plain", "hints", "batch", "forward", "segments"):
            for key, old in a[api].items():
                new = b[api][key]
                if key in ("avg_logprob", "score", "no_speech_prob"):
                    delta[key] = max(delta.get(key, 0.), abs(old - new))
                elif old != new:
                    mismatches.append([i, api, key])
        if len(a["words"]) != len(b["words"]):
            mismatches.append([i, "word_count"])
            continue
        for k, (ref, got) in enumerate(zip(a["words"], b["words"], strict=True)):
            if ref[:3] != got[:3]:
                mismatches.append([i, "word", k])
            delta["word_probability"] = max(delta.get("word_probability", 0.), abs(ref[3] - got[3]))
    return dict(differences=mismatches, max_abs_delta=delta, samples=sum(a["samples"] for a in left),
                words=sum(len(a["words"]) for a in left), recordings=len(left))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--upstream-python", type=Path, required=True)
    p.add_argument("--original-model", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--expect-id", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    args = p.parse_args()
    manifest = str(args.manifest.resolve(strict=True))
    code = ("import sys,json\n" + inspect.getsource(probe) +
            "\nprint(json.dumps(probe(*sys.argv[1:]), allow_nan=False))")
    left = json.loads(subprocess.check_output([str(args.upstream_python.absolute()), "-I", "-B", "-c", code,
                                               str(args.original_model.resolve(strict=True)), manifest]))
    sys.path.insert(0, str((args.stage / "app").resolve(strict=True)))
    right = json.loads(json.dumps(probe(str(args.model.resolve(strict=True)), manifest, args.expect_id),
                                  allow_nan=False))
    print(json.dumps(compare(left, right), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
