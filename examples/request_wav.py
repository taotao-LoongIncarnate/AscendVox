#!/usr/bin/env python3
"""Check one WAV offline, or post it to a trusted local RC3 Direct/Docker service."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import secrets
import sys
import wave


def audio(path):
    try:
        with wave.open(str(path), "rb") as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getcomptype()) != (16000, 1, 2, "NONE"):
                raise ValueError("Export a mono 16 kHz PCM16 WAV before sending.")
            frames = f.getnframes()
            if not 1 <= frames <= 480000:
                raise ValueError("Use one nonempty utterance of at most 30 seconds.")
            data = f.readframes(frames)
            if len(data) != frames * 2:
                raise ValueError("The WAV is incomplete. Re-export the original.")
    except (OSError, EOFError, wave.Error):
        raise ValueError("Cannot read the file as a local PCM WAV.") from None
    return data


def request(data, port, model, language):
    request_id = "trial-" + secrets.token_hex(12)
    headers = {"Content-Type": "application/octet-stream", "X-Request-Id": request_id,
               "X-Model-Id": model, "X-Language": language}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=40)
    try:
        conn.request("POST", "/v1/transcribe", data, headers)
        reply = conn.getresponse()
        if reply.status != 200:
            raise ValueError(f"HTTP {reply.status}. No final accepted. Check the model, input and service.")
        body = reply.read((4 << 20) + 1)
    except (OSError, http.client.HTTPException):
        raise ValueError("No confirmed response. Check local service status before retrying.") from None
    finally:
        conn.close()
    if len(body) > 4 << 20:
        raise ValueError("Unexpected response size. No final accepted.")
    try:
        result = json.loads(body)
    except (UnicodeError, ValueError, RecursionError):
        raise ValueError("Invalid JSON reply. No final accepted.") from None
    if not (isinstance(result, dict) and result.get("ok") is True and result.get("eos") is True
            and result.get("error") is None and result.get("truncated", False) is False
            and result.get("model_id") == model and result.get("request_id") == request_id
            and result.get("language") == language and result.get("pcm_sha256") == hashlib.sha256(data).hexdigest()
            and isinstance(result.get("text"), str)):
        raise ValueError("Incomplete or mismatched reply. No final accepted.")
    return result["text"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--port", type=int, help="send to this local port, otherwise only check the WAV")
    parser.add_argument("--model-id", help="full ID from the trusted service record")
    parser.add_argument("--language", help="registered language code such as en")
    parser.add_argument("--show-text", action="store_true", help="include the private transcript in local output")
    args = parser.parse_args()
    if args.port is None:
        if args.model_id is not None or args.language is not None or args.show_text:
            parser.error("Sending requires a trusted --port, --model-id and --language.")
    elif not (1 <= args.port <= 65535 and re.fullmatch(r"(wsp|lv3)-[0-9a-f]{64}", args.model_id or "")
              and re.fullmatch(r"[a-z]{2,3}", args.language or "")):
        parser.error("Check the port, full registered model ID and language.")
    data = audio(args.wav)
    summary = {"wav_checked": True, "seconds": len(data) / 32000, "sent": False}
    if args.port is not None:
        text = request(data, args.port, args.model_id, args.language)
        summary.update(sent=True, final_verified=True, nonempty=bool(text.strip()))
        if args.show_text:
            summary["text"] = text
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        sys.exit(2)
