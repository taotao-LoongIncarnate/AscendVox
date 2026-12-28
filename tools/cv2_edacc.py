"""Build a fixed, small English ASR control with paired synthesis orders.

Run in a private directory. The public EdAcc recordings are reference audio
only. They are never used as voice prompts or sent to a synthesis service.
"""
import argparse
from hashlib import sha256
import io
import json
import os
import re
from pathlib import Path
import sys
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cosyvoice2.requests import validate_request
from tools.cv2_west_africa import _lines, _save

REV = "d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66"
# 'Ghanain' is the original spelling in the release's accent column.
SUBSETS = {
    "ng": ("Nigerian English", (1536, 1539, 1540, 1543, 1549, 1554, 1556)),
    "gh": ("Ghanain English", (4825, 4829, 4831, 4833, 4867)),
}
SOURCE = "https://datasets-server.huggingface.co"


def _public(accent, keep):
    query = urlencode(dict(dataset="edinburghcstr/edacc", config="default", split="test",
                           where='"accent"=' + "'" + accent + "'", offset=0, length=50))
    with urlopen(f"{SOURCE}/filter?{query}", timeout=30) as response:
        if response.headers.get("x-revision") != REV:
            raise ValueError("EdAcc revision changed")
        rows = {r["row_idx"]: r["row"] for r in json.loads(response.read(4 << 20))["rows"]}
    for idx in keep:
        row = rows.get(idx)
        if not row or row["accent"] != accent:
            raise ValueError("EdAcc test rows changed")
        url = next((v["src"] for v in row["audio"] if v["type"] == "audio/wav"), "")
        location = urlsplit(url)
        if location.scheme != "https" or location.netloc != urlsplit(SOURCE).netloc:
            raise ValueError("expected public EdAcc WAV")
        with urlopen(url, timeout=30) as response:
            raw = response.read(6 << 20)
        yield idx, row["text"], raw


def _convert(raw):
    import numpy as np
    import torch
    from torchaudio.functional import resample
    with wave.open(io.BytesIO(raw), "rb") as src:
        rate = src.getframerate()
        n = src.getnframes()
        if src.getnchannels() != 1 or src.getsampwidth() != 2 or not 1.6 <= n / rate <= 14:
            raise ValueError("unexpected EdAcc WAV format")
        pcm = src.readframes(n)
        if len(pcm) != 2 * n:
            raise ValueError("incomplete EdAcc WAV")
    x = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype("float32"))
    if rate != 24000:
        x = resample(x, rate, 24000)
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setparams((1, 2, 24000, 0, "NONE", ""))
        dst.writeframes(x.round().clamp(-32768, 32767).numpy().astype("<i2").tobytes())
    return out.getvalue()


def _sentence_case(phrase):
    """Only for EdAcc transcripts. Preserve the first person pronoun."""
    if not phrase.isupper():
        return phrase
    text = re.sub(r"\bi\b", "I", phrase.lower())
    return text[:1].upper() + text[1:]


def export(output, voice, *, fetch=_public, sentence_case=False):
    import torch
    torch.set_num_threads(1)
    if ROOT in (output.resolve(), *output.resolve().parents):
        raise ValueError("choose an external private output directory")
    orders, pins, inventory = [], {}, []
    for code, (accent, ids) in SUBSETS.items():
        manifest = []
        for idx, phrase, raw in fetch(accent, ids):
            i = len(orders)
            name = f"{code}{idx}"
            prompt = _sentence_case(phrase) if sentence_case else phrase
            args = dict(voice=voice, mode="cross_lingual", text=prompt, seed=1111+i, stream=False)
            validate_request(args, {voice})
            orders.append(args)
            wav = _convert(raw)
            inventory.append((name, wav))
            manifest.append(dict(id=name, language="en", reference=phrase, baseline=dict(wav=name+".wav"),
                                 candidate=dict(wav=f"audio/{i:06d}.wav")))
        pins[code+".pairs.jsonl"] = _lines(manifest)
        pins[code+".natural.jsonl"] = _lines([dict(id=r["id"], language="en", reference=r["reference"],
                                                  candidate=r["baseline"]) for r in manifest])
    output.mkdir(mode=0o700)
    pins["offline.jsonl"] = _lines(orders)
    files = {name: _save(output, name, raw) for name, raw in pins.items()}
    files.update({name+".wav": _save(output, name+".wav", data) for name, data in inventory})
    receipt = dict(schema="cv2-edacc-v1", revision=REV, files=files, sentence_case=sentence_case,
                   source="https://doi.org/10.7488/ds/7914", license="https://creativecommons.org/licenses/by-sa/4.0/",
                   attribution="Sanabria, Markl, Carmantini, Klejch, Bell & Bogoychev (2025). "
                               "The Edinburgh International Accents of English Corpus. University of Edinburgh.",
                   changes="Selected test excerpts, resampled to 24 kHz mono PCM16 and paired with local TTS orders.")
    if sentence_case:
        receipt["changes"] += " Converted uppercase synthesis inputs to sentence case. References are unchanged."
    return dict(rows=len(orders), sha256=_save(output, "index.json", _lines([receipt])),
                orders_sha256=files["offline.jsonl"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voice", required=True)
    parser.add_argument("--fetch", required=True, action="store_true", help="retrieve the 12 EdAcc test recordings")
    parser.add_argument("--sentence-case", action="store_true",
                        help="convert uppercase TTS inputs to sentence case, retain the original ASR references")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        receipt = export(args.output, args.voice, sentence_case=args.sentence_case)
    except (OSError, URLError, ValueError, wave.Error) as exc:
        parser.exit(2, f"EdAcc preparation failed ({type(exc).__name__})\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
