"""Transcribe a local audio file and write the original segment and word timeline."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

from model_shape import canonical


def _temperatures(raw):
    return tuple(float(t) for t in raw.split(","))


def _optional_float(raw):
    return None if raw.lower() == "none" else float(raw)


def _suppression(raw):
    return tuple(int(t) for t in raw.split(",")) if raw else ()


def _publish(staged, path):
    """Make completed data visible without replacing existing user files."""
    staged.flush()
    try:
        os.link(staged.name, path)
    except OSError as exc:
        if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM, errno.EXDEV):
            raise
        # Filesystems without hard links still support exclusive creation.
        staged.seek(0)
        with path.open("xb") as output:
            try:
                shutil.copyfileobj(staged, output)
                output.flush()
            except BaseException:
                # Remove only the incomplete exclusive file this call opened.
                if os.path.samestat(os.fstat(output.fileno()), path.lstat()):
                    path.unlink()
                raise


def _host_outputs(stack, folder, kinds):
    """Only fill the Docker caller's private, empty, pre-created files."""
    mode = folder.lstat()
    if (not stat.S_ISDIR(mode.st_mode) or stat.S_IMODE(mode.st_mode) != 0o700
            or folder.resolve(strict=True) != folder.absolute() or mode.st_uid != folder.parent.stat().st_uid):
        raise ValueError("expected a private host export directory")
    outputs = {}
    for kind in kinds:
        file = folder / f"transcript.{kind}"
        fd = os.open(file, os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        # Open without O_TRUNC. Validate every output before writing the first.
        outputs[file] = stack.enter_context(os.fdopen(fd, "wb"))
        st = os.fstat(fd)
        if (not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode) != 0o600
                or st.st_uid != mode.st_uid or st.st_nlink != 1 or st.st_size):
            raise ValueError("expected an empty private host export file")
    return outputs


def _save(run, model_id, info, rows, subtitles, *, emit_files=False, multilingual=False):
    """Spool rows once. Publish the full JSON even if a caption is invalid."""
    from audio.subtitles import iter_subtitles

    folder = run.parent / ".transcript-export" if emit_files else run
    output = folder / "transcript.json"
    formats = ("srt", "vtt") if subtitles == "both" else (subtitles,) if subtitles else ()
    with ExitStack() as stack:
        data = stack.enter_context(tempfile.NamedTemporaryFile(dir=run))
        cues = stack.enter_context(tempfile.TemporaryFile(dir=run)) if formats else None
        if callable(getattr(rows, "close", None)):
            stack.callback(rows.close)
        exports = _host_outputs(stack, folder, ("json", *formats)) if emit_files else {}
        pins = {}

        def publish(staged, path):
            if not emit_files:
                return _publish(staged, path)
            staged.seek(0)
            digest = hashlib.sha256()
            for chunk in iter(lambda: staged.read(1 << 20), b""):
                exports[path].write(chunk)
                digest.update(chunk)
            pins[path.suffix[1:]] = digest.hexdigest()

        # Preserve the previous canonical encoding and key order byte for byte.
        data.write(b'{"info":' + canonical(asdict(info)) +
                   b',"model_id":' + canonical(model_id) + b',"segments":[')
        count = 0
        languages = {}
        for row in rows:
            if multilingual:
                # A window can select a different prompt from the file-level hint.
                languages[row.language] = languages.get(row.language, 0) + 1
            if count:
                data.write(b",")
            data.write(canonical(asdict(row)))
            if cues is not None:
                cues.write(canonical(dict(start=row.start, end=row.end, text=row.text)) + b"\n")
            count += 1
        data.write(b"]}\n")
        publish(data, output)
        summary = dict(model_id=model_id, language=info.language, duration=info.duration,
                       segments=count, output=str(output))
        if multilingual:
            summary["segment_language_counts"] = languages
        if formats:
            pending = {}
            for kind in formats:
                cues.seek(0)
                dst = stack.enter_context(tempfile.NamedTemporaryFile(dir=run))
                for part in iter_subtitles(map(json.loads, cues), kind):
                    dst.write(part.encode("utf-8"))
                pending[kind] = dst
            summary["subtitles"] = {}
            for kind, dst in pending.items():
                caption = folder / f"transcript.{kind}"
                publish(dst, caption)
                summary["subtitles"][kind] = str(caption)
        if emit_files:
            summary["files_sha256"] = pins
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="asr.py transcribe", allow_abbrev=False)
    k = p.add_mutually_exclusive_group(required=True)
    k.add_argument("--registered", type=Path)
    k.add_argument("--source", type=Path)
    p.add_argument("--registry", type=Path)
    p.add_argument("--expect-id")
    p.add_argument("--device", choices=["cpu", "910B3", "auto"], default="910B3")
    p.add_argument("--compute-type", choices=("default", "auto", "float16", "float32"), default="default",
                   help="float32 requires explicit --device cpu or --device 910B3 without calibration")
    p.add_argument("--cpu-threads", type=int, default=0, help="CPU threads per model, 0 uses the SDK default")
    p.add_argument("--run", required=True, type=Path, help="new run directory for transcript and load receipts")
    p.add_argument("--subtitles", choices=("srt", "vtt", "both"),
                   help="write subtitle files next to transcript.json using original audio times")
    p.add_argument("--emit-files", action="store_true",
                   help="Docker host only: fill pre-created files in the sibling .transcript-export directory")
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--silero-model", type=Path,
                   help="use local Silero v6 ONNX from faster-whisper 1.2.1 instead of acoustic VAD")
    p.add_argument("--vad-threshold", type=float)
    p.add_argument("--vad-neg-threshold", type=float)
    p.add_argument("--min-speech-ms", type=int)
    p.add_argument("--max-speech-seconds", type=float)
    p.add_argument("--min-silence-ms", type=int, default=600)
    p.add_argument("--speech-pad-ms", type=int, default=180)

    api = p.add_argument_group("Whisper transcription")
    names = []

    def option(*args, **kwargs):
        names.append(api.add_argument(*args, **kwargs).dest)

    option("--language", help="omit to detect from model logits")
    option("--language-detection-segments", type=int, default=1)
    option("--language-detection-threshold", type=_optional_float, default=.5,
           help="posterior threshold or none to average windows")
    option("--multilingual", action="store_true",
           help="identify each window even with --language and report segment_language_counts")
    option("--task", choices=["transcribe", "translate"], default="transcribe")
    option("--vad-filter", action=argparse.BooleanOptionalAction, default=True)
    option("--clip-timestamps", default="0",
                     help="start,end,... in original seconds, overrides acoustic VAD and conflicts with --silero-model")
    option("--chunk-length", type=float, default=30.)
    option("--word-timestamps", action="store_true")
    option("--feature-padding", choices=["waveform", "faster_whisper"], default="waveform",
           help="pad PCM before extraction or zero-pad log-Mel features")
    option("--timestamp-mode", choices=["window", "tokens"], help="default window, or decode time tokens")
    option("--without-timestamps", action="store_true", default=None)
    option("--max-initial-timestamp", type=float, default=1., help="changing this enables time tokens")
    option("--prepend-punctuations", help="attach these marks to the next word")
    option("--append-punctuations", help="attach these marks to the previous word")
    option("--hallucination-silence-threshold", type=float, help="requires --word-timestamps")
    option("--no-context", action="store_false", dest="condition_on_previous_text")
    option("--initial-prompt")
    option("--repeat-initial-prompt", action="store_true", help="apply the hint to each independent window")
    option("--prefix")
    option("--hotwords")
    option("--suppress-tokens", type=_suppression, default=(-1,),
                     help="comma-separated IDs, include -1 for the model suppression list")
    option("--suppress-blank", action=argparse.BooleanOptionalAction, default=True)
    option("--batch-size", type=int, default=1, help="1..16, use --no-context to batch decoding")
    option("--beam-size", type=int, default=1)
    option("--best-of", type=int, default=5)
    option("--temperature", type=_temperatures, default=(0.,),
                     help="one temperature or comma-separated fallback temperatures")
    option("--patience", type=float, default=1.)
    option("--length-penalty", type=float, default=1.)
    option("--repetition-penalty", type=float, default=1.)
    option("--no-repeat-ngram-size", type=int, default=0)
    option("--retry-no-repeat-ngram-size", type=int, default=0,
           help="only retry an incomplete greedy window once with repeated n-grams blocked")
    option("--max-new-tokens", type=int)
    option("--no-speech-threshold", type=_optional_float)
    option("--log-prob-threshold", type=_optional_float, default=-1., help="threshold or none to disable")
    option("--compression-ratio-threshold", type=_optional_float, default=2.4,
           help="threshold or none to disable")
    option("--prompt-reset-on-temperature", type=float, default=.5)
    option("--log-progress", action="store_true")
    args = p.parse_args(argv)
    if args.compute_type == "float32" and args.device == "auto":
        p.error("--compute-type float32 requires explicit --device cpu or --device 910B3")
    if args.repeat_initial_prompt and args.condition_on_previous_text:
        p.error("--repeat-initial-prompt requires --no-context")
    if ((args.without_timestamps and args.timestamp_mode == "tokens")
            or (args.max_initial_timestamp != 1. and
                (args.without_timestamps or args.timestamp_mode == "window"))):
        p.error("incompatible timestamp options")
    custom_vad = dict(silero_model=args.silero_model, threshold=args.vad_threshold, neg_threshold=args.vad_neg_threshold,
                      min_speech_duration_ms=args.min_speech_ms, max_speech_duration_s=args.max_speech_seconds)
    custom_vad = {k: v for k, v in custom_vad.items() if v is not None}
    if custom_vad and not args.vad_filter:
        p.error("VAD parameters require --vad-filter")
    if args.silero_model is not None and args.clip_timestamps.strip() not in ("", "0"):
        p.error("explicit --clip-timestamps cannot be combined with --silero-model")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")

    options = {name: getattr(args, name) for name in names}
    for name in ("timestamp_mode", "without_timestamps", "prepend_punctuations", "append_punctuations"):
        if options[name] is None:
            del options[name]
    if args.vad_filter:
        options["vad_parameters"] = dict(min_silence_duration_ms=args.min_silence_ms,
                                         speech_pad_ms=args.speech_pad_ms, **custom_vad)
    if args.silero_model is not None:
        # Verify both the requested segmentation and the local graph before
        # registering or loading a Whisper model. The CPU session is reusable.
        try:
            from audio.vad import StreamSegmenter
            StreamSegmenter(args.chunk_length, True, options["vad_parameters"])
        except (ValueError, RuntimeError, ImportError) as exc:
            p.error(str(exc))

    from faster_whisper import WhisperModel
    path = args.audio.resolve(strict=True)
    if args.registered and not (args.registered / "model.json").is_file():
        p.error("--registered must name a registered model")
    with WhisperModel(args.registered or args.source, device=args.device, registry=args.registry,
                      compute_type=args.compute_type, cpu_threads=args.cpu_threads,
                      expected_id=args.expect_id, run_dir=args.run) as model:
        rows, info = model.transcribe(path, **options)
        summary = _save(args.run, model.model_id, info, rows, args.subtitles,
                        emit_files=args.emit_files, multilingual=args.multilingual)
    print(json.dumps(summary, ensure_ascii=False))
    return 0
