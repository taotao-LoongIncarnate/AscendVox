"""Challenge a retry guard with labelled speech at several levels.

Each full clip stands in for a candidate, bypassing VAD and the tail trigger.
This tests rejection of genuine speech at fixed boundaries. The output
contains aggregate counts and the settings needed to reproduce them.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import measure_whisper_stream as measure
from evaluation.wer import distance, words
from models.whisper.search import TokenLimitError
from models.whisper.shape import digest, identity, load, require
from whisper_eval import sdk_stream
from whisper_eval.sdk_stream import RATE, Settings, plan_for


def probe(model, cfg, limits, language, data, db):
    import numpy as np
    from models.whisper.transcription import _silent

    pcm, clips, _, labels, _, clusters = data
    scale = 10. ** (-db / 20)
    signal = np.frombuffer(pcm, dtype="<i2")
    start = failed = empty = filtered = useful_lost = reference = before = after = 0
    affected = set()
    for i, ((n, _, _), ref) in enumerate(zip(clips, labels, strict=True)):
        samples = np.rint(signal[start:start+n].astype(np.float64)*scale).astype("<i2")
        start += n
        try:
            rows = list(model.transcribe(
                samples, language=language, beam_size=cfg.beam_size, temperature=0.,
                word_timestamps=True, without_timestamps=True, timestamp_mode="alignment",
                feature_padding="faster_whisper", condition_on_previous_text=False,
                vad_filter=False, no_speech_threshold=None, log_prob_threshold=limits.log_prob_threshold)[0])
        except TokenLimitError:
            failed += 1
            continue
        require(len(rows) <= 1, "expected at most one candidate")
        hyp = words(rows[0].text) if rows else []
        if cfg.metric == "cer":
            ref, hyp = "".join(ref), "".join(hyp)
        require((len(ref)+1)*(len(hyp)+1) <= 8_000_000, "shorten reference clips")
        edits = distance(ref, hyp)
        empty += not hyp
        reference += len(ref)
        before += edits
        if rows:
            require(0 <= rows[0].no_speech_prob <= 1 and math.isfinite(rows[0].avg_logprob),
                    "invalid retry scores")
        if rows and _silent(rows[0], limits):
            filtered += 1
            useful_lost += edits < len(ref)
            if clusters is not None:
                affected.add(clusters[i])
            edits = len(ref)
        after += edits
    require(start == len(signal), "unexpected audio gap")
    return dict(attenuation_db=db, exhausted=failed, empty=empty, scored=len(clips)-failed,
                reference=reference, errors_before=before, errors_after=after,
                filtered=filtered, useful_lost=useful_lost,
                clusters_filtered=None if clusters is None else len(affected))


def run(args, phase):
    cfg = Settings("projected", args.device, "float32" if args.device == "cpu" else "float16",
                   args.metric, "off", gap_ms=0, preview_ms=0, beam_size=args.beam_size, retry_tail_ms=2000,
                   retry_no_speech_threshold=args.retry_no_speech_threshold)
    require((args.registered / "model.json").is_file(), "use an existing registration")
    data = measure.materialize(args.manifest, args.references, cfg, with_clusters=True)
    pcm, clips, language, _, pin, clusters = data
    require(all(n <= 30*RATE for n, _, _ in clips), "use clips of at most 30 seconds")
    plan = plan_for(cfg, clips, language, args.expect_id, sha256(pcm).hexdigest(), pin)
    phase[0] = "runtime"
    import faster_whisper
    require(Path(faster_whisper.__file__).resolve() == ROOT / "app/faster_whisper/__init__.py",
            "use the local SDK")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "binding"
        with faster_whisper.WhisperModel(args.registered, expected_id=args.expect_id, run_dir=path,
                                         device=cfg.device, compute_type=cfg.compute_type, cpu_threads=1,
                                         local_files_only=True) as model:
            loaded = load(path / "loaded.json")
            observed = "cpu" if cfg.device == "cpu" else "npu"
            require(model.model_id == args.expect_id == loaded["model_id"] and model.device == observed
                    and loaded["device"] == observed and loaded["dtype"] == cfg.compute_type,
                    "requested model or device unavailable")
            with model.stream(**cfg.options(language, None)) as stream:
                limits = stream.retry_thresholds
            phase[0] = "speech"
            levels = [probe(model, cfg, limits, language, data, db) for db in (0, 18, 36)]
    code = identity([digest(name) for name in
                     (__file__, measure.__file__, sdk_stream.__file__, ROOT / "app/SHA256SUMS")])
    return dict(plan_sha256=identity(plan), tool_sha256=code, model_id=args.expect_id,
                runtime=loaded["cache_key"], device=observed, dtype=cfg.compute_type,
                metric=cfg.metric, language=language, beam_size=cfg.beam_size, thresholds=limits._asdict(), clips=len(clips),
                clusters=None if clusters is None else len(set(clusters)), levels=levels)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("registered", "manifest", "references"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--expect-id", required=True)
    cli.add_argument("--device", choices=("cpu", "910B3"), required=True)
    cli.add_argument("--metric", choices=("cer", "wer"), required=True)
    cli.add_argument("--beam-size", type=int, default=1)
    cli.add_argument("--retry-no-speech-threshold", type=float, required=True)
    args = cli.parse_args()
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    phase = ["input"]
    try:
        result = run(args, phase)
    except Exception as exc:
        print(json.dumps(dict(result="rejected", phase=phase[0], category=type(exc).__name__)), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return int(any(row["filtered"] or row["empty"] or row["exhausted"] for row in result["levels"]))


if __name__ == "__main__":
    raise SystemExit(main())
