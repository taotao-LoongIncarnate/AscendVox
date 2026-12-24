"""Run from the packaged environment. All inputs stay on the local machine."""
from pathlib import Path
from argparse import ArgumentParser
import json
from faster_whisper import WhisperModel, BatchedInferencePipeline

def main():
    p = ArgumentParser()
    p.add_argument("audio", type=Path)
    p.add_argument("--model", type=Path, default=Path("/models/customer"))
    p.add_argument("--expected-id", help="Exact lv3-... identity of a previously registered model")
    p.add_argument("--registry", type=Path, default=Path("/state/models"))
    p.add_argument("--language", help="Default is automatic language identification")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--beam-size", type=int, default=3)
    p.add_argument("--device", default="npu", choices=["npu", "cpu"])
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    model_args = {"expected_id": args.expected_id} if args.expected_id else {}
    with WhisperModel(str(args.model), device=args.device, compute_type="float16",
                      registry=args.registry, **model_args) as m:
        runner = BatchedInferencePipeline(model=m) if args.batch_size > 1 else m
        segments, info = runner.transcribe(
            str(args.audio), language=args.language, beam_size=args.beam_size,
            batch_size=args.batch_size, word_timestamps=True,
            vad_filter=True, vad_parameters=dict(min_silence_duration_ms=600, speech_pad_ms=180),
            condition_on_previous_text=False)
        print(json.dumps(dict(language=info.language, language_probability=info.language_probability,
                              seconds=info.duration, voiced_seconds=info.duration_after_vad),
                         ensure_ascii=False))
        for s in segments:
            print(json.dumps(dict(id=s.id, start=s.start, end=s.end, text=s.text,
                                  words=[dict(word=w.word, start=w.start, end=w.end,
                                              probability=w.probability) for w in s.words or []]),
                             ensure_ascii=False))

if __name__ == "__main__":
    main()
