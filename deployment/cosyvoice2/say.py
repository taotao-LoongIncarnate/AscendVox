"""Synthesize UTF-8 text from stdin or a file using the wheel beside this script."""
import argparse
import json
import os
from pathlib import Path
import sys


def read(path):
    if path:
        with path.open("rb") as stream:
            data = stream.read(65537)
    else:
        data = sys.stdin.buffer.read(65537)
    if len(data) > 65536:
        raise ValueError("Input exceeds 64 KiB.")
    return data.decode("utf-8-sig").strip()


def preview_order(path, preview):
    """Emit model-free readings in order, without copying voice names or file paths."""
    from ascendvox_tts._requests import decode_request, validate_request
    with path.open("rb") as source:
        index = 0
        while line := source.readline(65539):
            index += 1
            try:
                if len(line.removesuffix(b"\n").removesuffix(b"\r")) > 65536:
                    raise ValueError("oversized row")
                row = decode_request(line)
                opts = validate_request(row, (row.get("voice"),) if isinstance(row, dict) else ())
                if opts["stream"]:
                    raise ValueError("streaming row")
                language = opts.get("text_language", "auto")
                reading = preview(opts["text"], text_language=language)
            except ValueError:
                raise SystemExit(f"Invalid offline order at line {index}.") from None
            result = dict(line=index, text_language=language, reading=reading)
            print(json.dumps(result, ensure_ascii=False))
        if not index:
            raise SystemExit("Empty offline order.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    endpoint = parser.add_mutually_exclusive_group()
    endpoint.add_argument("--port", type=int, default=8787, help="local service port")
    endpoint.add_argument("--url", help="trusted HTTPS service URL, requires --token-file")
    parser.add_argument("--token-file", type=Path, help="local credentials (default the launcher's private token)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--voice", help="registered speaker, default demo")
    source.add_argument("--reference", type=Path, help="send one approved WAV to a --cosyvoice-api service")
    parser.add_argument("--transcript-file", type=Path, help="matching UTF-8 transcript for a zero-shot upload")
    parser.add_argument("--source-wav", type=Path, help="authorized source speech for --mode vc")
    parser.add_argument("--mode", choices=("cross_lingual", "zero_shot", "instruct2", "sft", "vc"),
                        default="cross_lingual")
    parser.add_argument("--instruction-file", type=Path, help="UTF-8 instruction for instruct2")
    parser.add_argument("--text-language", choices=("auto", "en", "zh", "en-GH", "en-NG"), default="auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--file", type=Path, help="UTF-8 text on disk, otherwise read stdin")
    parser.add_argument("--codec", choices=("wav", "mulaw", "alaw", "pcm_s16le", "opus"), default="wav",
                        help="24 kHz mono WAV, Ogg Opus or raw 8 kHz telephony bytes")
    result = parser.add_mutually_exclusive_group(required=True)
    result.add_argument("--output", type=Path, help="new file in an existing directory")
    result.add_argument("--preview", action="store_true", help="print the standard reading locally, without synthesis")
    result.add_argument("--preview-order", type=Path, metavar="ORDER.jsonl",
                        help="print local readings as JSONL, using each offline row's language")
    result.add_argument("--output-dir", type=Path, help="new directory for an order submitted to the running service")
    parser.add_argument("--batch", type=Path, action="append", metavar="ORDER.jsonl",
                        help="submit a local JSONL order, repeat for multiple files")
    parser.add_argument("--workers", type=int, help="parallel batch calls, from 1 to 32 (default 2)")
    parser.add_argument("--price-per-hour", type=float, help="cost estimate for dedicated service use")
    args = parser.parse_args()
    if bool(args.batch) != bool(args.output_dir):
        parser.error("Use --batch with --output-dir.")
    if args.batch:
        if (args.file or args.reference or args.voice is not None or args.seed is not None or args.codec != "wav"
                or args.text_language != "auto" or args.mode != "cross_lingual"):
            parser.error("Use each order row's text, language, mode and registered voice. Output is WAV.")
    elif args.workers is not None or args.price_per_hour is not None:
        parser.error("Use --workers and --price-per-hour with --batch.")
    if args.url is not None and (not args.url or args.token_file is None):
        parser.error("Use --url with an explicit --token-file.")
    if bool(args.instruction_file) != (args.mode == "instruct2"):
        parser.error("Use --instruction-file with --mode instruct2.")
    if args.reference and args.mode == "sft":
        parser.error("Use --reference with zero_shot, cross_lingual, instruct2 or vc.")
    if args.mode == "vc":
        if not args.reference or not args.source_wav or args.file or args.text_language != "auto":
            parser.error("Use --mode vc with --source-wav and --reference, without text options.")
    elif args.source_wav:
        parser.error("Use --source-wav only with --mode vc.")
    if bool(args.transcript_file) != bool(args.reference and args.mode == "zero_shot"):
        parser.error("Use --transcript-file with a zero-shot reference upload.")
    if args.preview_order and (args.file or args.text_language != "auto"):
        parser.error("Use the text and language in the order file.")
    if not args.output and args.mode == "vc":
        parser.error("Voice conversion needs --output.")
    if not args.batch and not args.preview_order and not args.source_wav and not args.file and sys.stdin.isatty():
        parser.error("Pipe UTF-8 text to this command or use --file.")
    wheels = list(Path(__file__).resolve().parent.glob("ascendvox_tts-*-py3-none-any.whl"))
    if len(wheels) != 1:
        parser.error("Keep one verified AscendVox client wheel next to say.py.")
    sys.path.insert(0, str(wheels[0]))
    from ascendvox_tts import TTSClient, TTSClientError, preview_text
    from ascendvox_tts._files import _new_file

    if args.preview_order:
        return preview_order(args.preview_order, preview_text)
    if args.preview:
        print(preview_text(read(args.file), text_language=args.text_language))
        return

    token = args.token_file or Path.home() / ".local/share/ascendvox/cv2/token"
    url = args.url or f"http://127.0.0.1:{args.port}"
    try:
        client = TTSClient(url, token_file=token)
        if args.batch:
            from ascendvox_tts.tts_order import render_html
            out = args.output_dir.absolute()
            report = client.save_batch(args.batch, out, workers=2 if args.workers is None else args.workers,
                                       price_per_hour=args.price_per_hour)
            template = Path(__file__).resolve().parents[1] / "ORDER.html"
            if template.is_file():
                render_html(out, report, json.loads((out / "summary.json").read_bytes()), template)
            print(f"Saved {report['completed']}/{report['scheduled']} WAVs in {report['wall_s']:.2f} s")
            if report["failed"]:
                raise SystemExit("Check report.json and retry failed rows in a new directory.")
            return
        kwargs = dict(mode=args.mode, text_language=args.text_language, seed=args.seed)
        if args.reference:
            with args.reference.open("rb") as source:
                kwargs["wav"] = source.read((4 << 20) + 1)
            if args.transcript_file:
                kwargs["prompt_text"] = read(args.transcript_file)
        else:
            kwargs["voice"] = args.voice if args.voice is not None else "demo"
        if args.instruction_file:
            kwargs["instruct_text"] = read(args.instruction_file)
        text = None if args.source_wav else read(args.file)
        target = args.output.absolute()
        if args.source_wav:
            with args.source_wav.open("rb") as source:
                raw = source.read((4 << 20) + 1)
        if args.codec == "wav":
            if args.source_wav:
                frames = client.save_converted_wav(raw, kwargs["wav"], target, seed=args.seed)
            else:
                save = client.save_reference_wav if args.reference else client.save_wav
                frames = save(text, target, **kwargs)
            rate = client.sample_rate
        else:
            if args.source_wav:
                audio = client.convert_voice(raw, kwargs["wav"], seed=args.seed, codec=args.codec)
            elif args.reference:
                audio = client.synthesize_reference(text, codec=args.codec, **kwargs)
            elif args.codec == "opus":
                audio = client.opus(text, **kwargs)
            else:
                audio = client.telephony(text, codec=args.codec, **kwargs)
            with _new_file(target) as out, audio:
                for packet in audio:
                    out.write(packet)
            frames, rate = audio.frames, audio.sample_rate
    except TTSClientError as error:
        parser.error(f"Synthesis failed ({error}). Check the service, token file and voice.")
    print(f"Saved {frames / rate:.2f} seconds · {rate} Hz · {args.codec}")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError) as exc:
        sys.exit("Check the UTF-8 input, permissions and new output path. " + type(exc).__name__)
