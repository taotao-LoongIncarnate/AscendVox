"""Shared, side-effect-free synthesis options for registered and request-local voices."""
from io import BytesIO
import json

from .reading import TEXT_LANGUAGES

_FIELDS = {"text", "voice", "mode", "instruct_text", "speed", "seed", "stream", "text_language"}
_MODES = ("zero_shot", "cross_lingual", "instruct2", "sft")


def instruction_prefix(value, frontend=True):
    """Separate a plain-language direction from its target in the Qwen prefix.

    Preserve explicit upstream control sequences and the raw SDK path.
    Never insert the marker into the target or the registered prompt.
    """
    marker = "<|endofprompt|>"
    return value if not frontend or marker in value else value.rstrip() + marker


def _string(value, name, limit=None):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError("invalid_" + name)
    if limit is not None and len(value) > limit:
        raise ValueError(name + "_too_long")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise ValueError("invalid_" + name) from None
    return value


def _controls(stream, speed, seed):
    if type(stream) is not bool:
        raise ValueError("invalid_stream")
    if type(speed) not in (int, float) or not 0.5 <= speed <= 2 or (stream and speed != 1):
        raise ValueError("invalid_speed")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
        raise ValueError("invalid_seed")
    return dict(stream=stream, speed=float(speed), seed=seed)


def _synthesis(row, max_chars):
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("invalid_max_chars")
    if not isinstance(row, dict) or row.keys() - _FIELDS:
        raise ValueError("invalid_fields")
    text = _string(row.get("text"), "text", max_chars)
    mode = row.get("mode", "zero_shot")
    if mode not in _MODES:
        raise ValueError("invalid_mode")
    instruction = ""
    if mode == "instruct2":
        instruction = _string(row.get("instruct_text"), "instruct", 1024)
    elif "instruct_text" in row:
        raise ValueError("unexpected_instruct")
    controls = _controls(row.get("stream", False), row.get("speed", 1.), row.get("seed"))
    language = row.get("text_language", "auto")
    if language not in TEXT_LANGUAGES:
        raise ValueError("invalid_text_language")
    args = dict(text=text, mode=mode, instruct_text=instruction, **controls)
    if language != "auto":
        args["text_language"] = language
    return args


def validate_preview(row, *, max_chars=4096):
    """Accept exactly the complete text and the optional reading convention."""
    if not isinstance(row, dict) or row.keys() - {"text", "text_language"}:
        raise ValueError("invalid_fields")
    args = _synthesis(row, max_chars)
    return dict(text=args["text"], text_language=args.get("text_language", "auto"))


def validate_request(row, voices, *, max_chars=4096):
    """Only a registered voice is accepted for JSON synthesis, streams and offline jobs."""
    args = _synthesis(row, max_chars)
    voice = _string(row.get("voice"), "voice")
    if voice not in voices:
        raise ValueError("unknown_voice")
    return dict(args, voice=voice)


def validate_upload(row, wav, transcript, *, max_chars=4096):
    """Bind a WAV to one request without ever treating a filename as an audio source."""
    args = _synthesis(row, max_chars)
    if "voice" in row or args["mode"] == "sft":
        raise ValueError("unexpected_voice")
    audio = _wav(wav)
    if args["mode"] == "zero_shot":
        _string(transcript, "prompt_text", max_chars)
    elif transcript is not None:
        raise ValueError("unexpected_prompt_text")
    return dict(args, voice="", prompt_wav=audio, prompt_text=transcript or "")


def _wav(wav):
    if (not isinstance(wav, bytes) or not 44 <= len(wav) <= 4 << 20
            or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE"):
        raise ValueError("invalid_wav")
    return BytesIO(wav)


def validate_conversion(source_wav, prompt_wav, *, stream=False, speed=1., seed=None):
    """Request-local source content and target voice, never local paths or a text request."""
    opts = _controls(stream, speed, seed)
    return dict(text="", mode="vc", voice="", source_wav=_wav(source_wav), prompt_wav=_wav(prompt_wav),
                **opts)


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate_key")
    return obj


def _invalid(value):
    raise ValueError("invalid_constant")


def decode_request(data):
    """Decode UTF-8 JSON without silently choosing one copy of a duplicated field."""
    try:
        if isinstance(data, (bytes, bytearray)):
            data = data.decode("utf-8")
        return json.loads(data, object_pairs_hook=_unique, parse_constant=_invalid)
    except (ValueError, TypeError, RecursionError):
        raise ValueError("invalid_json") from None


def parse_request(data, voices, *, max_chars=4096):
    return validate_request(decode_request(data), voices, max_chars=max_chars)
