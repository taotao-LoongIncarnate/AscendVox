"""Install or verify locked multilingual Whisper snapshots. No torch import."""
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
WORK = BASE.parent.parent / "work"
DEFAULTS = {name: WORK / "whisper_1217" / "models" / name for name in LOCK}
DEFAULTS["naijavox"] = WORK / "asr_implementation" / "model"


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


def _get(folder, snap, name, item):
    final = folder / name
    if final.exists():
        if not _matches(final, item):
            raise ValueError(f"Unexpected existing file, use a clean target directory: {final}")
        return
    import requests
    part = folder / (name + ".part")
    url = f"https://huggingface.co/{snap['repo']}/resolve/{snap['revision']}/{name}"
    size = item["size"]
    for i in range(6):
        start = part.stat().st_size if part.is_file() else 0
        if start >= size:
            break
        headers = {"Accept-Encoding": "identity"}
        if start:
            headers["Range"] = f"bytes={start}-"
        try:
            with requests.get(url, headers=headers, params={"download": "true", "attempt": i},
                              stream=True, timeout=(20, 75)) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    if r.headers.get("Content-Range") != f"bytes {start}-{size-1}/{size}":
                        raise OSError("Server returned an unexpected range")
                elif r.status_code != 200 or start:
                    raise OSError("Server did not honor resume request")
                with part.open("ab" if start else "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        if fh.tell() + len(chunk) > size:
                            raise ValueError(f"Unexpected file length: {part}")
                        fh.write(chunk)
                if part.stat().st_size == size:
                    break
        except OSError as exc:
            if i == 5:
                raise OSError(f"{name}: {type(exc).__name__}, resume by rerunning fetch") from None
            time.sleep(i + 1)
    if not _matches(part, item):
        raise ValueError(f"Invalid partial download, inspect and move it before a clean retry: {part}")
    os.replace(part, final)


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


def fetch_snapshot(model, folder=None):
    folder = Path(folder) if folder is not None else DEFAULTS[model]
    snap = LOCK[model]
    folder.mkdir(exist_ok=True, parents=True)
    _check_extra(folder, snap)
    # Complete the small metadata before starting a multi-GB checkpoint.
    for name, item in sorted(snap["files"].items(), key=lambda kv: kv[1]["size"]):
        _get(folder, snap, name, item)
    rev = folder / "revision.json"
    if not rev.exists():
        rev.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
    return _report(folder, model, snap)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["fetch", "verify"])
    ap.add_argument("--model", choices=[*LOCK, "all"], default="all")
    ap.add_argument("--dest", type=Path, help="Single model's directory, or parent directory for all models")
    args = ap.parse_args()
    func = verify_snapshot if args.action == "verify" else fetch_snapshot
    for name in LOCK if args.model == "all" else [args.model]:
        path = args.dest
        if args.model == "all" and path is not None:
            path = path / name
        print(json.dumps(func(name, path), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
