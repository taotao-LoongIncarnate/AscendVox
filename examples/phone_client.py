"""Check one raw 8 kHz utterance offline. Optionally send it to a local DirectKit service."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if __name__ == "__main__":
    package = next(p for p in (HERE, ROOT / "app", ROOT) if (p / "audio/telephony.py").is_file())
    sys.path[:0] = [str(HERE), str(package)]
from audio.telephony import PhoneDecoder
from short_pool import ClientError, ShortPool


def publish(**fields):
    print(json.dumps(fields, ensure_ascii=False, allow_nan=False), flush=True)


def stream(fp, codec, session, show_text, *, backend="auto"):
    """One producer. A read can block. Use an upstream queue for a real capture device."""
    phone = PhoneDecoder(codec, backend=backend)
    u = session.utterance() if session else None
    width = 2 if codec == "s16le" else 1
    had_error = False
    next_preview = 16000
    # Packet size is 20 ms. A partial final packet is allowed.
    while True:
        payload = fp.read(160 * width)
        final = not payload
        if not phone.samples_in and payload.startswith((b"RIFF", b"RIFX", b"RF64", b"OggS", b"fLaC")):
            raise ValueError("Expect raw audio payloads only. Decode containers separately.")
        if phone.samples_in + len(payload) // width > 32000 or (final and phone.samples_in < 8000):
            raise ValueError("Use one utterance of 1 to 4 seconds.")
        pcm = phone.feed(payload, final=final)
        if not pcm and not final:
            continue
        event = dict(final=final, input_samples_8k=phone.samples_in, output_samples_16k=phone.samples_out)
        if u:
            t0 = time.monotonic_ns()
            try:
                text = u.feed(pcm, final=final)
            except ClientError as exc:
                if final or exc.code != "no_eos":
                    raise
                publish(**event, ok=False, error=exc.code, status=exc.status, prefix_samples_16k=next_preview)
                next_preview += 16000
                had_error = True
                continue
            if text is not None:
                event.update(ok=True, has_text=bool(text.strip()), call_ms=round((time.monotonic_ns()-t0)/1e6, 3),
                             prefix_samples_16k=phone.samples_out if final else next_preview)
                if show_text:
                    event["text"] = text
                next_preview += 16000
            else:
                continue
        elif not final:
            continue
        if final:
            event.update(ok=True, codec=codec, backend=phone.backend, clipped=phone.clipped,
                         sent=bool(u), preview_error=had_error)
        publish(**event)
        if final:
            return int(had_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("file", help="one raw file or - for a buffered binary pipe")
    parser.add_argument("--codec", choices=("pcma", "pcmu", "s16le"), required=True)
    parser.add_argument("--start", type=Path, help="trusted DirectKit start.sh for local status")
    parser.add_argument("--expect-id", help="full registered model identity")
    parser.add_argument("--language", help="known language of the utterance")
    parser.add_argument("--show-text", action="store_true", help="include private text on this terminal")
    args = parser.parse_args()
    send = (args.start is not None, args.expect_id is not None, args.language is not None)
    if any(send) != all(send) or (args.show_text and not all(send)):
        parser.error("sending requires --start, --expect-id and --language")
    try:
        source = Path(args.file) if args.file != "-" else None
        if source is not None:
            second = 16000 if args.codec == "s16le" else 8000
            size = source.stat().st_size
            if not second <= size <= 4*second or (args.codec == "s16le" and size % 2):
                raise ValueError("Use a raw 1 to 4 second mono file with complete samples.")
        with (source.open("rb") if source is not None else nullcontext(sys.stdin.buffer)) as fp:
            session = (ShortPool(args.start, args.expect_id).session(args.language)
                       if all(send) else nullcontext())
            with session as target:
                return stream(fp, args.codec, target, args.show_text)
    except ClientError as exc:
        publish(ok=False, error=exc.code, status=exc.status)
        return 1
    except (OSError, KeyError, TypeError, ValueError, StopIteration, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{type(exc).__name__}. Check the raw mono input, 8 kHz codec, length and service.\n")


if __name__ == "__main__":
    raise SystemExit(main())
