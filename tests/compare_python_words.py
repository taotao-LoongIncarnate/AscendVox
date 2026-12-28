"""Exercise raw timing helpers against faster-whisper 1.2.1 without inference."""
import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys


def probe():
    from copy import deepcopy
    from hashlib import sha256
    import json
    from random import Random
    from threading import RLock
    from types import SimpleNamespace as NS

    from faster_whisper.transcribe import WhisperModel, merge_punctuations

    def signature(obj):
        def clean(d):
            if isinstance(d, list):
                return [clean(x) for x in d]
            if isinstance(d, dict):
                return {k: clean(v) for k, v in d.items()}
            if isinstance(d, (float, int)):
                return float(round(d, 8))
            return d
        return sha256(json.dumps(clean(obj), sort_keys=True).encode()).hexdigest()

    rng = Random(614)
    vocabulary = [" this", " is", " a", " test", " 界", "您", "", " ", ",", "!", ".", "？", "。", " (", " “", " ?"]
    opener, closer = "‘“¿([{-", "'.。,，!！?？:：”)]}、"
    words = []
    for count in range(20):
        for _ in range(10):
            raw = [dict(word=rng.choice(vocabulary), tokens=[k], probability=.8, start=k/2, end=(k+1)/2)
                   for k in range(count)]
            merge_punctuations(raw, opener, closer)
            words.append(signature(raw))

    batch = []
    tokenizer = NS(eot=500)
    owner = NS(vocab=range(65536), lexical_tokens=())
    model = NS(frames_per_second=100, _gate=RLock(), _check=lambda: owner,
               _tokenizer_options=lambda *args: ("en", "transcribe"))
    for trial in range(501):
        paths, inputs, windows = [], [], []
        for r in range(0 if trial == 0 else rng.randint(1, 4)):
            seek = 3000 * r + rng.choice((0, 1, 15, 160, 233))
            t = 0.
            path, expected, group = [], [], []
            for _ in range(rng.randint(1, 4)):
                start = seek / 100 + t
                pieces = []
                for _ in range(rng.randint(0, 7)):
                    text = rng.choice(vocabulary)
                    step = rng.choice((0, 2, 4, 20, 42, 74, 124, 300))
                    stop = round(t + step / 100, 2)
                    ids = [rng.randrange(400) for _ in range(rng.randint(1, 3))]
                    path.append(dict(word=text, tokens=ids, probability=.8, start=t, end=stop))
                    pieces.extend(ids)
                    t = stop
                expected.extend(pieces)
                end = max(start, seek / 100 + t + rng.choice((-1.1, 0., .6)))
                group.append(dict(seek=seek, start=start, end=end, tokens=[510, *pieces, 600]))
            paths.append(path)
            inputs.append(expected)
            windows.append(group)
        states = object()
        valid_frames = [3000] * len(windows)

        def fake(tok, tokens, encoder_output, num_frames):
            if tok is not tokenizer or tokens != inputs or encoder_output is not states or num_frames != valid_frames:
                raise RuntimeError("alignment received a different request")
            return deepcopy(paths)

        model.find_alignment = fake
        latest = WhisperModel.add_word_timestamps(
            model, windows, tokenizer, states, valid_frames, opener, closer, rng.choice((0., .72, 5.5)))
        batch.append(signature([windows, latest]))
    return dict(merge_punctuations=words, add_word_timestamps=batch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path)
    p.add_argument("--upstream-python", type=Path, required=True)
    args = p.parse_args()
    code = ("import json,faster_whisper\nassert faster_whisper.__version__ == '1.2.1'\n" +
            inspect.getsource(probe) + "\nprint(json.dumps(probe()))")
    expected = json.loads(subprocess.check_output(
        [str(args.upstream_python.absolute()), "-I", "-B", "-c", code]))
    root = args.stage or Path(__file__).resolve().parents[1]
    sys.path.insert(0, str((root / "app").resolve(strict=True)))
    actual = probe()
    differences = {name: [i for i, (a, b) in enumerate(zip(expected[name], actual[name], strict=True)) if a != b]
                   for name in expected}
    print(json.dumps(dict(cases={name: len(x) for name, x in expected.items()}, differences=differences)))
    if any(differences.values()):
        raise RuntimeError("raw timing helpers differ from upstream")


if __name__ == "__main__":
    main()
