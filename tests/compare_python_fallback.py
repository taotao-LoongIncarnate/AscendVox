"""Replay identical completed candidates through both fallback policies without networks."""
import argparse
from collections import Counter
import inspect
import json
from pathlib import Path
import subprocess
import sys


def replay(local=False):
    from random import Random
    from types import SimpleNamespace as NS
    import faster_whisper
    if local:
        import models.whisper.transcription as tx
        from models.whisper.search import Hypothesis
    elif faster_whisper.__version__ != "1.2.1":
        raise ValueError("expected faster-whisper 1.2.1")

    def decode(tokens, **kwargs):
        return " test" if tokens[0] % 2 else " repeated" * 20

    def submit(temperature):
        calls.append(temperature)
        return candidates[len(calls) - 1]

    def generate(*unused, **kw):
        token, avg, silence = submit(kw.get("sampling_temperature", 0.))
        # A completed one-token result has a unit length penalty denominator.
        return [NS(sequences_ids=[[token]], scores=[avg * 2], no_speech_prob=silence)]

    def beam(owner, states, prompts, opts, mask, first, temperature, rules, defer_incomplete):
        token, avg, silence = submit(temperature)
        return [Hypothesis([token], avg, silence, temperature)]

    tokenizer = NS(decode=decode)
    decoder = NS(max_length=448, time_precision=.02, logger=NS(debug=lambda *args: None),
                 model=NS(generate=generate), tok=tokenizer)
    settings = NS(temperatures=(0., .2, .6, 1.), max_initial_timestamp=1., beam_size=1,
                  patience=1., best_of=1, max_new_tokens=5, length_penalty=1.,
                  repetition_penalty=1., no_repeat_ngram_size=0, suppress_blank=True, suppress_tokens=[])
    rng = Random(820)
    out = []
    if local:
        original, tx._beam = tx._beam, beam
    try:
        for _ in range(2048):
            calls = []
            # Each retry sees exactly the same posterior at the SOT token.
            silence = rng.choice((.4, .6, .8))
            candidates = [(2*i + rng.choice((1, 2)), rng.choice((-2., -1.25, -1., -.5)), silence)
                          for i in range(4)]
            settings.log_prob_threshold = rng.choice((-1., -1., None))
            settings.compression_ratio_threshold = rng.choice((2.4, 2.4, None))
            settings.no_speech_threshold = rng.choice((.6, None))
            if local:
                row, = tx._decode(decoder, [None], [[99]], settings, [], [], None, [16000])
                token, avg, temp, silence = row.tokens[0], row.avg_logprob, row.temperature, row.no_speech_prob
                skipped = tx._silent(row, settings)
            else:
                result, avg, temp, _ = faster_whisper.WhisperModel.generate_with_fallback(
                    decoder, None, [99], tokenizer, settings)
                token = result.sequences_ids[0][0]
                silence = result.no_speech_prob
                skipped = (settings.no_speech_threshold is not None and silence > settings.no_speech_threshold
                           and (settings.log_prob_threshold is None or avg <= settings.log_prob_threshold))
            out.append(dict(calls=calls, winner=token, logprob=avg, temperature=temp,
                            skip=skipped, reset=temp > .5))
    finally:
        if local:
            tx._beam = original
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--upstream-python", type=Path, required=True)
    args = p.parse_args()
    code = "import json\n" + inspect.getsource(replay) + "\nprint(json.dumps(replay()))"
    expected = json.loads(subprocess.check_output(
        [str(args.upstream_python.absolute()), "-I", "-B", "-c", code]))
    sys.path.insert(0, str((args.stage / "app").resolve(strict=True)))
    actual = replay(True)
    differences = Counter()
    for left, right in zip(expected, actual, strict=True):
        if left != right:
            differences["cases"] += 1
            differences.update(k for k, v in left.items() if v != right[k])
    print(json.dumps(dict(cases=len(expected), differences=differences)))
    if differences:
        raise RuntimeError("fallback policy differs from faster-whisper")


if __name__ == "__main__":
    main()
