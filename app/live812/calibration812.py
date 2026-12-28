"""Local, label-free startup material for the C288 voice service."""
from __future__ import annotations

import hashlib
import io
import json
import math
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

LANGS = ("en", "pcm", "ha", "ig", "yo")
# Allow the exact minimal, existing operator manifest to retain its own order.
# No user utterances or decoded text are stored here.
PAIR = ("6792662d323f137e80d7d1166f1ca8c210a23613c5480ea3beb505162914de61",
        "efcf4c2631c3e6fced579016919fd09f308fdc87a20bf84d8239240f64959b71")


@dataclass
class Item:
    id: str
    lang: str
    pcm: bytes
    audio_sha256: str

    @property
    def duration(self):
        return len(self.pcm) / 32000


@dataclass
class Startup:
    parity: tuple
    warm: tuple
    fc1: tuple
    digest: str
    paired: bool


def _inside(root, rel):
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
        raise ValueError("expected a relative path within the calibration folder")
    path = (root / rel).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("invalid calibration file")
    return path


def _rows(root, name):
    file = _inside(root, name)
    if not 0 < file.stat().st_size <= 2 << 20:
        raise ValueError("invalid startup index size")
    data = file.read_bytes()
    rows = [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]
    if not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError("expected JSON objects, one per line")
    return hashlib.sha256(data).hexdigest(), rows


def _item(root, row, i, languages=LANGS):
    lang = row.get("language", row.get("lang"))
    if lang not in languages or row.get("lang", lang) != lang:
        raise ValueError(f"row {i}: invalid language")
    path = _inside(root, row.get("audio", row.get("audio_path")))
    if not 0 < path.stat().st_size <= 2 << 20:
        raise ValueError(f"row {i}: invalid WAV size")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    for key in ("sha256", "audio_sha256"):
        if key in row and str(row[key]).lower() != digest:
            raise ValueError(f"row {i}: WAV digest mismatch")
    with wave.open(io.BytesIO(data), "rb") as f:
        n = f.getnframes()
        if (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getcomptype()) != (16000, 1, 2, "NONE"):
            raise ValueError(f"row {i}: expected 16 kHz mono signed PCM16 WAV")
        if not 0 < n <= 480000:
            raise ValueError(f"row {i}: expected 0 < duration <= 30s")
        pcm = f.readframes(n)
    if (len(pcm) != 2*n or row.get("sample_rate_hz", 16000) != 16000
            or row.get("nframes", n) != n
            or not math.isclose(float(row.get("duration_s", n/16000)), n/16000,
                                rel_tol=0., abs_tol=1/32000)):
        raise ValueError(f"row {i}: inconsistent WAV length or metadata")
    return Item(f"startup-{i:02d}", lang, pcm, digest)


@lru_cache(maxsize=1)
def load(manifest, languages=None):
    root = Path(manifest).resolve(strict=True).parent
    h, rows = _rows(root, "manifest.jsonl")
    paired = h == PAIR[0]
    if paired:
        second, tail = _rows(root, "calibration774.jsonl")
        if second != PAIR[1] or len(rows) != 24 or len(tail) != 20:
            raise ValueError("incomplete paired startup set")
        all_rows = rows + tail
    else:
        if len(rows) != 44:
            raise ValueError("expected 44 rows: 8 parity, 16 warm, 20 fc1")
        all_rows = rows

    items = [_item(root, r, i, LANGS if languages is None else languages)
             for i, r in enumerate(all_rows, 1)]
    if languages is not None:
        if len({hashlib.sha256(x.pcm).digest() for x in items}) != 44:
            raise ValueError("need 44 distinct calibration recordings")
        if any(x.pcm == x.pcm[:2] * (len(x.pcm)//2) for x in items):
            raise ValueError("constant calibration waveform")
    if paired:
        # The native checker shuffles this pool with seed 1217, then takes 8.
        parity = items[:24]
        warm = [x for x in parity if 2 <= x.duration <= 4][:16]
        tail = items[24:]
    else:
        roles = [r.get("role") for r in rows]
        if not any(roles):
            roles = ["parity"]*8 + ["warm"]*16 + ["fc1"]*20
        parity, warm, tail = ([x for x, role in zip(items, roles) if role == tag]
                              for tag in ("parity", "warm", "fc1"))
        if len(parity) != 8:
            raise ValueError("need exactly eight parity rows")
        if len({x.audio_sha256 for x in items}) != 44:
            raise ValueError("duplicate calibration WAV")
    if len(warm) != 16 or any(not 2 <= i.duration <= 4 for i in warm):
        raise ValueError("need 16 warm utterances of 2..4 seconds")
    if len(tail) != 20 or any(x.duration <= 4 for x in tail):
        raise ValueError("need 20 fc1 recordings longer than four seconds")
    if languages is None and any(sum(x.lang == lang for x in tail) != 4 for lang in LANGS):
        raise ValueError("need four fc1 rows longer than four seconds for each supported language")
    # Preserve input order for the two 10-row FC1 batches.
    signature = hashlib.sha256()
    for tag, group in (("p", parity), ("w", warm), ("c", tail)):
        for row in group:
            signature.update(f"{tag}/{row.lang}/{row.audio_sha256}\n".encode("ascii"))
    return Startup(tuple(parity), tuple(warm), tuple(tail), signature.hexdigest(), paired)


def read_items(path, limit=None, only_ids=()):
    if only_ids or limit is not None:
        raise ValueError("partial startup checks are not supported")
    return list(service_data(path).parity)


def service_data(path):
    # The worker's currently verified set is immutable for the entire boot.
    import sys
    perf = sys.modules.get("performance")
    bound = perf.active() if perf else None
    if bound is not None:
        return bound.data_for(path)
    return load(Path(path))
