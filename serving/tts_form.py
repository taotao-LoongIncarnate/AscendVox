"""Small form adapter for CosyVoice 2's upstream HTTP inference calls.

The audio field stays in memory. Normal synthesis validation, queue admission,
deadlines, backpressure and PCM streaming remain owned by serving.tts.
"""
import re
from urllib.parse import parse_qsl

from serving.multipart import parts
from models.cosyvoice2.requests import validate_conversion, validate_request, validate_upload

ROUTES = {"/inference_" + name: name for name in ("sft", "zero_shot", "cross_lingual", "instruct2", "vc")}
MAX_BODY = (4 << 20) + 65536
MAX_CONVERSION = (8 << 20) + 65536
TYPES = ("application/x-www-form-urlencoded", "multipart/form-data")


def decode_form(mode, headers, body, voices, *, max_chars):
    if headers.get_content_type() == TYPES[0]:
        if len(body) > 65536:
            raise ValueError("large URL form")
        pairs = parse_qsl(body.decode("utf-8"), keep_blank_values=True, errors="strict",
                          strict_parsing=True, max_num_fields=12)
    else:
        pairs = parts(headers, body, ("prompt_wav", "source_wav"))
    fields = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in fields:
            raise ValueError("invalid form field")
        fields[key] = value
    stream = fields.pop("stream", "false").lower()
    if stream not in ("true", "false", "1", "0"):
        raise ValueError("invalid stream flag")
    row = dict(mode=mode, text=fields.pop("tts_text", None), stream=stream in ("true", "1"),
               speed=float(fields.pop("speed", "1")))
    if "text_language" in fields:
        row["text_language"] = fields.pop("text_language")
    if "seed" in fields:
        seed = fields.pop("seed")
        if not re.fullmatch("[0-9]{1,19}", seed):
            raise ValueError("invalid seed")
        row["seed"] = int(seed)
    if mode == "vc":
        if row["text"] is not None or "text_language" in row or fields.keys() != {"source_wav", "prompt_wav"}:
            raise ValueError("expected only source and reference WAVs with generation options")
        return validate_conversion(fields["source_wav"], fields["prompt_wav"], stream=row["stream"],
                                   speed=row["speed"], seed=row.get("seed"))
    if "instruct_text" in fields:
        row["instruct_text"] = fields.pop("instruct_text")
    # SACT uses temperature=1 and sends an unused speaker label on zero-shot.
    if float(fields.pop("temperature", "1")) != 1:
        raise ValueError("only the model temperature is supported")
    speaker = fields.pop("spk_id", None)
    if mode == "sft" and not fields:
        return validate_request(dict(row, voice=speaker), voices, max_chars=max_chars)
    if (mode == "sft" or (mode != "zero_shot" and speaker is not None)
            or fields.keys() - {"prompt_wav", "prompt_text"}):
        raise ValueError("unexpected form fields")
    return validate_upload(row, fields.get("prompt_wav"), fields.get("prompt_text"), max_chars=max_chars)
