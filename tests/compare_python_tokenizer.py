"""Compare local tokenizer, suppression and prompt utilities on a caller-supplied HF tokenizer."""
import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys


def probe(path, languages, english_only, local):
    from threading import RLock
    from types import SimpleNamespace
    from tokenizers import Tokenizer as HF
    from faster_whisper import WhisperModel
    from faster_whisper.tokenizer import Tokenizer
    from faster_whisper.transcribe import get_suppressed_tokens

    # No audio, model weights, inference, network access or checkpoint code.
    hf = HF.from_file(path)
    model = object.__new__(WhisperModel)
    model.max_length = 448
    if local:
        owner = SimpleNamespace(vocab=hf.get_vocab(), eos=hf.token_to_id("<|endoftext|>"),
                                gen={"is_multilingual": not english_only}, tok=hf, lexical_tokens=set())
        model._closed, model._gate, model._owner = False, RLock(), owner
        model.is_multilingual, model._languages = not english_only, tuple(languages)
        model.hf_tokenizer, model._ctx = hf, SimpleNamespace(spec={})

    report = {}
    for lang in languages:
        for task in (["transcribe"] if english_only else ["transcribe", "translate"]):
            t = Tokenizer(hf, not english_only, task, lang)
            role_names = ("sot", "sot_lm", "sot_prev", "eot", "translate", "transcribe", "no_speech",
                          "no_timestamps", "timestamp_begin", "sot_sequence", "language_code", "language", "task")
            key = f"{lang}_{task}"
            report[key + "_roles"] = [getattr(t, name) for name in role_names]
            report[key + "_symbols"] = t.non_speech_tokens
            for n, extra in enumerate(([-1], [], [100, 105], [-1, 100])):
                report[key + f"_mask_{n}"] = get_suppressed_tokens(t, extra)
            for n, text in enumerate((" Hello, world!", " 时间轴。日本語", " مرحبا بالعالم", " Résumé 🙂.")):
                ids = t.encode(text)
                marked = [hf.token_to_id("<|0.00|>"), *ids, hf.token_to_id("<|1.00|>")]
                report[key + f"_text_{n}"] = [ids, t.decode(marked), t.decode_with_timestamps(marked)]
                report[key + f"_split_{n}"] = [t.split_to_word_tokens(ids + [t.eot]),
                    t.split_tokens_on_unicode(ids), t.split_tokens_on_spaces(ids)]
            prompt_cases = ((None, None), ("go", None), (None, "hi"), ("go", "hi"),
                            (" prompt"*240, None), (" prompt"*223, "ignored"),
                            (None, " hint"*240), (None, " 中文, English."))
            for n, (prefix, hints) in enumerate(prompt_cases):
                for timing in (False, True):
                    for previous in ([], t.encode(" hello")):
                        report[key + f"_prompt_{n}_{timing}_{bool(previous)}"] = model.get_prompt(
                            t, previous, without_timestamps=timing, prefix=prefix, hotwords=hints)
    return report


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-python", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--languages", nargs="+", default=["en", "zh"])
    parser.add_argument("--english-only", action="store_true")
    args = parser.parse_args()
    root = args.stage or Path(__file__).resolve().parents[1]
    sys.path.insert(0, str((root / "app").resolve(strict=True)))
    path = args.tokenizer.resolve(strict=True)
    if path.name != "tokenizer.json" or not path.is_file():
        parser.error("provide a trusted local tokenizer.json")
    inputs = [str(path), ["en"] if args.english_only else args.languages, args.english_only]
    program = ("import json,sys,faster_whisper\nassert faster_whisper.__version__ == '1.2.1'\n"
               + inspect.getsource(probe)
               + "\nprint(json.dumps(probe(*json.load(sys.stdin), local=False)))")
    expected = json.loads(subprocess.check_output(
        [str(args.upstream_python.absolute()), "-B", "-I", "-c", program], input=json.dumps(inputs).encode()))
    actual = json.loads(json.dumps(probe(*inputs, local=True)))
    errors = [name for name in sorted(set(actual) | set(expected)) if expected.get(name) != actual.get(name)]
    print(json.dumps(dict(languages=inputs[1], english_only=args.english_only,
                          comparisons=len(expected), differences=errors)))
    if errors:
        raise RuntimeError("tokenizer utilities differ from upstream")


if __name__ == "__main__":
    run()
