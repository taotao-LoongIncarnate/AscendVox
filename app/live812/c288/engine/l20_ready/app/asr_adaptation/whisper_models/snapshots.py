from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path


BASE = Path(__file__).resolve().parent
LOCK = json.loads((BASE / "models.lock.json").read_text(encoding="utf-8"))
DEFAULTS = {}
def _matches(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    if "lfs" in item:
        h, expected = hashlib.sha256(), item["lfs"]["sha256"]
    else:
        h = hashlib.sha1(b"blob " + str(item["size"]).encode("ascii") + b"\0")
        expected = item["blobId"]
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == expected

def _check_extra(folder, snap):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    for p in folder.iterdir():
        if (p.name not in snap["files"] and p.name != "revision.json" and
                p.suffix.lower() in {".safetensors", ".bin", ".pt", ".json", ".py", ".model"}):
            raise ValueError(f"Unexpected model or configuration file: {p}")
    rev = folder / "revision.json"
    if rev.exists() and json.loads(rev.read_text(encoding="utf-8-sig")) != snap:
        raise ValueError(f"Different revision manifest: {rev}")


def inspect_weights(folder):
    """Report checkpoint structure and actual storage precision using the safetensors header."""
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    with (folder / "model.safetensors").open("rb") as fh:
        size = int.from_bytes(fh.read(8), "little")
        if not 2 < size < 16 << 20:
            raise ValueError("Unexpected safetensors header size")
        header = json.loads(fh.read(size))
    header.pop("__metadata__", None)
    counts = Counter(t["dtype"] for t in header.values())
    return {"tensor_count": dict(counts),
            "stored_elements": sum(math.prod(t["shape"]) for t in header.values()),
            "encoder_layers": cfg["encoder_layers"],
            "decoder_layers": cfg["decoder_layers"], "vocab_size": cfg["vocab_size"],
            "mel_bins": cfg["num_mel_bins"]}


def verify_snapshot(model, folder=None):
    folder = Path(folder) if folder is not None else DEFAULTS[model]
    snap = LOCK[model]
    _check_extra(folder, snap)
    for name, item in snap["files"].items():
        if not _matches(folder / name, item):
            raise ValueError(f"Missing or modified file: {folder / name}")
    return _report(folder, model, snap)


def _report(folder, model, snap):
    return {"model": model, "repo": snap["repo"], "revision": snap["revision"],
            "weights_sha256": snap["files"]["model.safetensors"]["lfs"]["sha256"],
            "file_count": len(snap["files"]), **inspect_weights(folder)}
