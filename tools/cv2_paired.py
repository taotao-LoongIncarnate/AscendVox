"""Make local 24 kHz reference WAVs and matching text-only synthesis orders."""
from io import BytesIO
import os
import wave

from models.cosyvoice2.requests import validate_request
from tools import cv2_listen as files
from tools.cv2_cases import _new_directory
from tools.cv2_fetch import _directory
from tools.cv2_west_africa import _lines


def resample_mono(raw, rate):
    from math import gcd
    import numpy as np
    from scipy.signal import resample_poly

    if raw.startswith(b"fLaC"):
        import soundfile
        with soundfile.SoundFile(BytesIO(raw)) as stream:
            if (stream.channels, stream.subtype, stream.samplerate) != (1, "PCM_16", rate):
                raise ValueError("unexpected FLAC format")
            pcm = stream.read(dtype="int16")
    else:
        with wave.open(BytesIO(raw), "rb") as wav:
            if wav.getparams()[:3] != (1, 2, rate):
                raise ValueError("unexpected WAV format")
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    divisor = gcd(rate, 24000)
    y = resample_poly(pcm.astype(np.float32), 24000 // divisor, rate // divisor)
    data = BytesIO()
    with wave.open(data, "wb") as out:
        out.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        out.writeframes(np.clip(np.rint(y), -32768, 32767).astype("<i2").tobytes())
    return data.getvalue()


def write_pairs(output, voice, rows, receipt, *, rate, language, text_language, phonemes=None):
    """Keep the ASR language distinct from the TTS frontend selection."""
    requests, natural, pairs = [], [], []
    with _new_directory(output) as root:
        os.mkdir("natural", 0o700, dir_fd=root)
        with _directory("natural", root, private=True) as dest:
            for i, (key, text, recording) in enumerate(rows):
                name = f"{i:06d}.wav"
                req = dict(text=text, voice=voice, seed=1111+4*i, stream=False, mode="cross_lingual",
                           text_language=text_language, speed=1.)
                validate_request(req, [voice])
                requests.append(req)
                files.write(dest, name, resample_mono(recording, rate))
                base = dict(wav="natural/"+name)
                row = dict(id=key, language=language, reference=text, unit="word")
                natural.append(dict(row, candidate=base))
                pairs.append(dict(row, baseline=base, candidate=dict(wav="audio/"+name)))
        bundle = {"offline.jsonl": requests, "stream.jsonl": [dict(r, stream=True) for r in requests],
                  "natural.jsonl": natural, "pairs.jsonl": pairs}
        if phonemes is not None:
            bundle["ipa.jsonl"] = [dict(id=r["id"], ipa=phonemes[r["id"]]) for r in pairs]
        report = dict(receipt, controls=len(requests), quality_approved=False, files={})
        for name, records in bundle.items():
            data = _lines(records)
            files.write(root, name, data)
            report["files"][name] = files.digest(data)
        files.write(root, "index.json", _lines([report]))
    return report
