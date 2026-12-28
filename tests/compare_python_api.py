"""Inventory the Python migration surface against an isolated faster-whisper 1.2.1."""
import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys


def snapshot():
    import dataclasses
    import inspect
    import math

    import faster_whisper as fw
    from faster_whisper import audio, feature_extractor, tokenizer, transcribe, utils, vad
    from faster_whisper import WhisperModel as W, BatchedInferencePipeline as B

    def options(call):
        names, keyword, defaults, variable = [], [], {}, []
        for key, value in inspect.signature(call).parameters.items():
            if key == "self":
                continue
            if value.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                variable.append(key)
                continue
            if value.kind == inspect.Parameter.KEYWORD_ONLY:
                keyword.append(key)
            else:
                names.append(key)
            if value.default is not inspect.Parameter.empty:
                default = value.default
                if isinstance(default, float) and not math.isfinite(default):
                    default = str(default)
                defaults[key] = default
        return dict(names=names, keyword=keyword, defaults=defaults, variable=variable)

    calls = {
        "WhisperModel": W, "WhisperModel.transcribe": W.transcribe,
        "WhisperModel.detect_language": W.detect_language, "WhisperModel.encode": W.encode,
        "WhisperModel.get_prompt": W.get_prompt, "WhisperModel.find_alignment": W.find_alignment,
        "WhisperModel.add_word_timestamps": W.add_word_timestamps,
        "WhisperModel.generate_with_fallback": W.generate_with_fallback,
        "WhisperModel.generate_segments": W.generate_segments,
        "merge_punctuations": transcribe.merge_punctuations,
        "Tokenizer": tokenizer.Tokenizer,
        "get_suppressed_tokens": transcribe.get_suppressed_tokens,
        "BatchedInferencePipeline": B, "BatchedInferencePipeline.transcribe": B.transcribe,
        "BatchedInferencePipeline.generate_segment_batched": B.generate_segment_batched,
        "BatchedInferencePipeline.forward": B.forward,
        "decode_audio": fw.decode_audio, "audio.pad_or_trim": audio.pad_or_trim,
        "FeatureExtractor": feature_extractor.FeatureExtractor,
        "FeatureExtractor.__call__": feature_extractor.FeatureExtractor.__call__,
        "get_compression_ratio": transcribe.get_compression_ratio,
        "restore_speech_timestamps": transcribe.restore_speech_timestamps,
        "VadOptions": vad.VadOptions, "get_speech_timestamps": vad.get_speech_timestamps,
        "collect_chunks": vad.collect_chunks, "SpeechTimestampsMap": vad.SpeechTimestampsMap,
        "SpeechTimestampsMap.get_chunk_index": vad.SpeechTimestampsMap.get_chunk_index,
        "SpeechTimestampsMap.get_original_time": vad.SpeechTimestampsMap.get_original_time,
        "utils.get_end": utils.get_end, "utils.get_logger": utils.get_logger,
    }
    for name in ("encode", "decode", "decode_with_timestamps", "split_tokens_on_unicode",
                 "split_tokens_on_spaces", "split_to_word_tokens"):
        calls["Tokenizer." + name] = getattr(tokenizer.Tokenizer, name)
    utility = getattr(fw, "format_timestamp", audio.__dict__.get("format_timestamp"))
    if utility is not None:
        calls["format_timestamp"] = utility
    for name in ("available_models", "download_model"):
        if hasattr(fw, name):
            calls[name] = getattr(fw, name)

    def public(cls):
        return [k for k, fn in inspect.getmembers(cls, callable) if not k.startswith("_")]

    records = (transcribe.Word, transcribe.Segment, transcribe.TranscriptionOptions,
               transcribe.TranscriptionInfo, vad.VadOptions)
    return dict(version=fw.__version__, exports=sorted(fw.__all__), available=dir(fw),
                methods=dict(WhisperModel=public(W), BatchedInferencePipeline=public(B)),
                calls={key: options(call) for key, call in calls.items()},
                fields={cls.__name__: [field.name for field in dataclasses.fields(cls)] for cls in records})


def inventory(ours, ref):
    def missing(a, b):
        return sorted(set(a) - set(b))

    out = dict(upstream=ref["version"], local=ours["version"],
               missing_exports=missing(ref["exports"], ours["available"]),
               missing_star_exports=missing(ref["exports"], ours["exports"]),
               missing_methods={name: missing(keys, ours["methods"][name])
                                for name, keys in ref["methods"].items()},
               missing_fields={name: missing(keys, ours["fields"][name])
                               for name, keys in ref["fields"].items()},
               missing_calls=missing(ref["calls"], ours["calls"]), calls={})
    for name, expected in ref["calls"].items():
        if name not in ours["calls"]:
            continue
        actual = ours["calls"][name]
        declared = expected["names"] + expected["keyword"]
        implemented = actual["names"] + actual["keyword"]
        diffs = {}
        for key in declared:
            want, have = [entry["defaults"].get(key, "<required>") for entry in (expected, actual)]
            if want != have:
                diffs[key] = dict(upstream=want, local=have)
        out["calls"][name] = dict(named=len(declared), missing=missing(declared, implemented),
                                  extras=missing(implemented, declared), defaults=diffs,
                                  positional=actual["names"][:len(expected["names"])] == expected["names"],
                                  missing_variadic=missing(expected["variable"], actual["variable"]))
    return out


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-python", required=True, type=Path)
    parser.add_argument("--stage", type=Path)
    args = parser.parse_args()
    root = args.stage or Path(__file__).resolve().parents[1]
    sys.path.insert(0, str((root / "app").resolve(strict=True)))
    code = "import json\n" + inspect.getsource(snapshot) + "\nprint(json.dumps(snapshot(), allow_nan=False))"
    ref = json.loads(subprocess.check_output([str(args.upstream_python.absolute()), "-B", "-I", "-c", code]))
    if ref["version"] != "1.2.1":
        raise ValueError("need upstream faster-whisper 1.2.1")
    # Compare immutable tuple defaults by contents against upstream list defaults.
    report = inventory(json.loads(json.dumps(snapshot(), allow_nan=False)), ref)
    print(json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False))
    known = {"WhisperModel": ["local_files_only"],
             "WhisperModel.transcribe": ["no_speech_threshold", "temperature"],
             "BatchedInferencePipeline.transcribe": ["condition_on_previous_text", "no_speech_threshold",
                                                       "temperature"]}
    for name, actual in report["calls"].items():
        if actual["missing"] or not actual["positional"] or sorted(actual["defaults"]) != known.get(name, []):
            raise RuntimeError(f"unreviewed signature difference for {name}")
    if any(report["missing_fields"].values()) or report["missing_calls"]:
        raise RuntimeError("missing transcription result fields or public calls")


if __name__ == "__main__":
    run()
