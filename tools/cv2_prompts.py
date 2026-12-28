"""Prepare a private, offline listening page for reusable IVR and service prompts."""
import argparse
import base64
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import struct
import sys
import wave

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio.preview import expand_g711
from models.cosyvoice2.requests import decode_request, validate_request
from sdk._files import _new_file
from sdk.tts_client import TTSClient, TTSClientError
from tools.cv2_levels import phone_files


RATE, LIMIT, TOTAL = 24000, 60, 600
TEMPLATE = Path(__file__).with_suffix(".html")


def _wav(pcm, rate):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes(pcm)
    return buf.getvalue()


def _audio(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing_wave")
    with wave.open(str(path)) as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, RATE):
            raise ValueError("expected_mono_24khz_pcm16")
        count = source.getnframes()
        if not 0 < count <= RATE * LIMIT:
            raise ValueError("prompt_duration")
        pcm = source.readframes(count)
    if len(pcm) != count * 2:
        raise ValueError("incomplete_wave")
    return pcm


def formats(pcm):
    """Resample one approved take once. Give each telephone file whole 20 ms frames."""
    if not 0 < len(pcm) <= RATE * LIMIT * 2 or len(pcm) % 2 or not any(pcm):
        raise ValueError("invalid_prompt_audio")
    converted, pad = phone_files(pcm, complete_frames=True)
    call = converted.pop("pcm_s16le")
    return {"source": _wav(pcm, RATE), "phone": _wav(call, 8000), **converted}, pad


def _requests(path, local):
    items = []
    ids = set()
    with path.open("rb") as f:
        for i, line in enumerate(f):
            if len(line) > 65536 or i >= 256:
                raise ValueError("split_prompt_list")
            row = decode_request(line)
            if not isinstance(row, dict):
                raise ValueError("expected_one_request_per_line")
            name = row.pop("id", f"{i:06d}")
            if (not isinstance(name, str) or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name)
                    or name.lower() in ids):
                raise ValueError("expected_unique_prompt_id")
            ids.add(name.lower())
            if local:
                row.setdefault("voice", "local")
            request = validate_request(row, [row.get("voice")])
            if not request["instruct_text"]:
                request.pop("instruct_text")
            items.append((name, request))
    if not items:
        raise ValueError("empty_prompt_list")
    return items


def _b64(data):
    return base64.b64encode(data).decode("ascii")


def _page(items, lang):
    tables = {codec: [expand_g711(i, codec) for i in range(256)] for codec in ("mulaw", "alaw")}
    data = json.dumps(dict(items=items, tables=tables), ensure_ascii=True, separators=(",", ":"))
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    html = TEMPLATE.read_text(encoding="utf-8")
    for tag in ("script", "style"):
        part = html.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
        html = html.replace("@" + tag.upper() + "@", "sha256-" + _b64(sha256(part.encode()).digest()))
    return html.replace("@LANG@", lang).replace("@DATA@", data).encode("utf-8")


def prepare(requests, output, *, audio_dir=None, client=None, lang="en"):
    if (audio_dir is None) == (client is None) or lang not in ("zh", "en"):
        raise ValueError("choose_local_audio_or_service")
    if audio_dir is not None and not audio_dir.is_dir():
        raise ValueError("missing_audio_directory")
    if output.exists() or output.is_symlink():
        raise ValueError("choose_new_output")
    rows = _requests(requests, audio_dir is not None)
    items, frames, errors = [], 0, 0
    for i, (name, req) in enumerate(rows):
        info = dict(id=name, text=req["text"])
        items.append(info)
        try:
            if audio_dir is not None:
                pcm = _audio(audio_dir / (name + ".wav"))
            else:
                with client.synthesize(**req) as audio:
                    pcm = b"".join(audio)
            files, pad = formats(pcm)
        except (OSError, EOFError, ValueError, wave.Error, TTSClientError, struct.error):
            errors += 1
            print(f"Prompt {i + 1} unavailable. Check audio or service.", file=sys.stderr)
            continue
        count = len(pcm) // 2
        frames += count
        if frames > TOTAL * RATE:
            raise ValueError("split_prompt_audio")
        info.update(samples=count, pad=pad, files={key: _b64(data) for key, data in files.items()},
                    hashes={key: sha256(data).hexdigest() for key, data in files.items()})
    if not frames:
        raise ValueError("no_audio")
    with _new_file(output) as f:
        f.write(_page(items, lang))
    return len(rows) - errors, errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--requests", type=Path, required=True, help="UTF-8 JSONL, optional id per prompt")
    sources = ap.add_mutually_exclusive_group(required=True)
    sources.add_argument("--audio-dir", type=Path, help="use existing 24 kHz mono PCM16 id.wav files")
    sources.add_argument("--port", type=int, help="generate one take per row via a running local service")
    ap.add_argument("--token-file", type=Path, help="service credentials, defaults to the launcher's private file")
    ap.add_argument("--lang", choices=("en", "zh"), default="en")
    ap.add_argument("--output", type=Path, required=True, help="new private .html file")
    args = ap.parse_args(argv)
    os.umask(0o077)
    if args.audio_dir is not None and args.token_file:
        ap.error("Use --token-file only with --port.")
    if args.port is not None and not 1 <= args.port <= 65535:
        ap.error("Choose a valid loopback port.")
    try:
        client = None
        if args.port:
            token = args.token_file or Path.home() / ".local/share/ascendvox/cv2/token"
            client = TTSClient(f"http://127.0.0.1:{args.port}", token_file=token, max_audio_seconds=LIMIT)
        ready, skipped = prepare(args.requests, args.output, audio_dir=args.audio_dir, client=client, lang=args.lang)
        print(f"Private listening page ready. {ready} available, {skipped} skipped.")
        return 1 if skipped else 0
    except (ValueError, OSError, TTSClientError) as exc:
        reason = str(exc) if type(exc) is ValueError and re.fullmatch("[a-z0-9_]+", str(exc)) else "check_files_or_service"
        print("prompts: " + reason, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
