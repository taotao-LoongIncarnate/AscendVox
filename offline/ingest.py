"""Read PCM/WAV headers and validate order rows without model imports."""
import json
import re
import wave
from pathlib import Path


def pcm_pin(item):
    if "pcm_sha256" not in item:
        return None
    pin=item["pcm_sha256"]
    if not isinstance(pin,str) or not re.fullmatch("[0-9a-fA-F]{64}",pin):
        raise ValueError("invalid_pcm_sha256")
    return pin.lower()


def header(path, fetch=False):
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as src:
            if (src.getnchannels(), src.getsampwidth(), src.getframerate(), src.getcomptype()) != (1, 2, 16000, "NONE"):
                raise ValueError("wav_format")
            n = src.getnframes()
            pcm = src.readframes(n+1) if fetch and n <= 480000 else None
    elif path.suffix.lower() == ".pcm":
        size = path.stat().st_size
        if size % 2:
            raise ValueError("partial_sample")
        n = size // 2
        pcm = None
        if fetch and n <= 480000:
            with path.open("rb") as stream:
                pcm = stream.read(n*2+1)
    else:
        raise ValueError("unsupported_extension")
    if not 1 <= n <= 480000:
        raise ValueError("outside_1_to_480000_samples")
    if fetch and len(pcm) != n*2:
        raise ValueError("truncated_audio")
    return n, pcm


def ingest(manifest, languages):
    rows, tasks = [], []
    with manifest.open("rb") as f:
        for i, line in enumerate(f):
            r = dict(index=i, request_id=None, language=None, samples=0, ok=False,
                     error="not_submitted", text="", tokens=[], eos=False)
            rows.append(r)
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("invalid_row")
                rid, lang, name = (item[k] for k in ("request_id", "language", "path"))
                if not all(isinstance(v, str) and v for v in (rid, lang, name)):
                    raise ValueError("invalid_fields")
                r.update(request_id=rid, language=lang)
                pin=pcm_pin(item)
                if pin is not None:
                    r["pcm_sha256"]=pin
                path = manifest.parent / name
                r["samples"] = header(path)[0]
                if lang not in languages:
                    raise ValueError("unsupported_language")
                tasks.append((r, path))
            except (OSError, EOFError, KeyError, TypeError, wave.Error, ValueError) as exc:
                r["error"] = str(exc) if type(exc) is ValueError else type(exc).__name__
    if not rows:
        raise ValueError("empty_order")
    return rows, tasks
