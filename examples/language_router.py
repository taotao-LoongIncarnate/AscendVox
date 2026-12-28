"""Fit, detect or transcribe. Closed set only: each WAV must contain one of the two languages."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import re


def recordings(manifest, pair, counts):
    """Yield local files one at a time. Resolve relative names beside the JSONL."""
    with manifest.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            row = json.loads(line)
            if (not isinstance(row, dict) or set(row) != {"path", "language"}
                    or not isinstance(row["path"], str) or row["language"] not in pair):
                raise ValueError(f"Expected path and a language in --pair on line {number}")
            path = manifest.parent / row["path"]
            if path.suffix.lower() != ".wav" or not path.is_file():
                raise ValueError(f"Expected a local WAV on line {number}")
            counts[row["language"]] += 1
            yield row["language"], str(path)


def directory_recordings(root, pair):
    """Check both label directories before loading the model. The SDK verifies the PCM."""
    if len(set(pair)) != 2 or not all(re.fullmatch("[a-z]{2,3}", lang) for lang in pair):
        raise ValueError("Use two distinct registered language codes, e.g. --pair ha yo")
    rows = []
    for lang in pair:
        folder = root / lang
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f"Expected a local {lang}/ directory under --directory")
        files = []
        for path in folder.iterdir():
            if path.suffix.lower() != ".wav":
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected regular WAV files in {lang}/")
            files.append(path)
            if len(rows) + len(files) > 4096:
                raise ValueError("Use at most 4096 recordings across the two languages")
        if len(files) < 8:
            raise ValueError(f"Supply at least eight distinct WAV files in {lang}/")
        rows.extend((lang, str(path)) for path in sorted(files))
    return rows


def fit(model, args, rows=None):
    counts = Counter()
    if rows is None:
        rows = recordings(args.manifest, args.pair, counts)
    else:
        counts.update(lang for lang, _ in rows)
    pin = model.fit_language_pair(args.pair, rows, args.profile, closed_set=True,
                                  feature_padding="faster_whisper")
    return dict(mode="fit", pair=args.pair, recordings=counts, profile_sha256=pin)


def load_router(model, args):
    return model.language_pair(args.profile, sha256=args.profile_sha256, closed_set=True)


def transcribe(model, args):
    router = load_router(model, args)
    # The router performs one open detection, then passes the selected language
    # explicitly to the decoder on the same waveform. Never pass a test label.
    rows, info, decision = router.transcribe(
        str(args.audio), task="transcribe", beam_size=1, temperature=0.,
        condition_on_previous_text=False, without_timestamps=True)
    parts = [segment.text for segment in rows]  # Consume the lazy decoder before claiming success.
    text = "".join(parts)
    result = dict(mode="transcribe", decision=asdict(decision), decoder_language=info.language,
                  segments=len(parts), has_text=bool(text.strip()))
    if args.show_text:
        result["text"] = text
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--registered", type=Path, required=True, help="local registered model directory")
    common.add_argument("--expect-id", required=True, help="trusted full model ID from register")
    common.add_argument("--profile", type=Path, required=True, help="private profile outside the installation")
    fit_args = modes.add_parser("fit", parents=[common], allow_abbrev=False)
    fit_args.add_argument("--pair", nargs=2, metavar=("FIRST", "SECOND"), required=True)
    inputs = fit_args.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path, help="UTF-8 JSONL with path and language")
    inputs.add_argument("--directory", type=Path, help="one WAV folder per code, e.g. train/ha and train/yo")
    sample = argparse.ArgumentParser(add_help=False, parents=[common])
    sample.add_argument("--profile-sha256", required=True, help="trusted SHA256 returned by fit")
    sample.add_argument("--audio", type=Path, required=True, help="one local WAV with speech in the pair")
    modes.add_parser("detect", parents=[sample], allow_abbrev=False, help="choose the prompt without transcription")
    decode_args = modes.add_parser("transcribe", parents=[sample], allow_abbrev=False)
    decode_args.add_argument("--show-text", action="store_true", help="print the transcript to local stdout")
    args = parser.parse_args()

    if args.registered.name != args.expect_id or not (args.registered / "model.json").is_file():
        parser.error("use the registered directory and full ID returned by register")
    rows = None
    if args.mode == "fit":
        if not args.profile.parent.is_dir() or args.profile.exists() or args.profile.is_symlink():
            parser.error("choose a new profile in an existing private directory")
        if args.directory is not None:
            try:
                rows = directory_recordings(args.directory, args.pair)
            except (OSError, ValueError) as exc:
                parser.error(str(exc))
    elif args.audio.suffix.lower() != ".wav" or not args.audio.is_file():
        parser.error("--audio must point to a local WAV")

    import faster_whisper as fw
    if fw.__version__ != "0+ascendvox":
        raise RuntimeError("run through the packaged AscendVox Python launcher")
    app = Path(fw.__file__).resolve().parents[1]
    if args.profile.resolve().is_relative_to(app):
        parser.error("keep the profile outside the application")
    # Leaving run_dir unset gives each invocation a fresh, temporary SDK workspace.
    with fw.WhisperModel(str(args.registered), expected_id=args.expect_id,
                         device="npu", compute_type="float16", npu_layout="nd",
                         cpu_threads=1, local_files_only=True) as model:
        if args.mode == "fit":
            result = fit(model, args, rows)
        elif args.mode == "detect":
            decision = load_router(model, args).detect_language(str(args.audio))
            result = dict(mode="detect", decision=asdict(decision))
        else:
            result = transcribe(model, args)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    main()
