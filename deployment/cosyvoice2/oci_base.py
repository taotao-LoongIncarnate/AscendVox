"""Stream the pinned public Linux ARM64 CANN layers into a resumable tar prefix."""
from pathlib import Path
from hashlib import sha256
from http.client import IncompleteRead
import json
import os
import sys
import tarfile
import tempfile
import time
import urllib.error

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deployment.image import ascend_base
from deployment.cosyvoice2.verify import require

PIN = json.loads((ROOT / "deployment/image/cann-arm64.json").read_bytes())
REF = PIN["ref"]
BASE = PIN["image"]
RANGE = 64 << 20


def blob(digest):
    require(len(digest) == 71 and digest.startswith("sha256:")
            and set(digest[7:]) <= set("0123456789abcdef"), "bad digest")
    return "blobs/sha256/" + digest[7:]


def header(descriptor):
    info = tarfile.TarInfo(blob(descriptor["digest"]))
    info.size = descriptor["size"]
    return info.tobuf(tarfile.USTAR_FORMAT)


def check_config(data):
    config = json.loads(data)
    require(len(data) == BASE["config"]["size"]
            and "sha256:" + sha256(data).hexdigest() == BASE["config"]["digest"]
            and config["architecture"] == "arm64" and config["os"] == "linux"
            and len(config["rootfs"]["diff_ids"]) == len(BASE["layers"]), "wrong CANN config")
    return config


def fetch_config(path):
    if path.exists():
        require(path.is_file() and not path.is_symlink(), "invalid CANN config path")
        return check_config(path.read_bytes())
    require(REF == ascend_base.REF, "CANN lock mismatch")
    with ascend_base.request("manifests/" + REF) as r:
        data = r.read(1 << 20)
    require("sha256:" + sha256(data).hexdigest() == REF and json.loads(data) == BASE,
            "wrong CANN manifest")
    with ascend_base.request("blobs/" + BASE["config"]["digest"]) as r:
        data = r.read(1 << 20)
    config = check_config(data)
    with path.open("xb") as out:
        out.write(data)
    return config


def read_range(desc, start, end):
    with ascend_base.request("blobs/" + desc["digest"], Range=f"bytes={start}-{end}") as response:
        expected = f"bytes {start}-{end}/{desc['size']}"
        require((response.status == 206 and response.headers.get("Content-Range") == expected)
                or (response.status == 200 and start == 0 and end == desc["size"] - 1),
                "unexpected registry byte range")
        data = response.read(end - start + 2)
        if len(data) != end - start + 1:
            raise OSError("short registry response")
        return data


def append_layer(out, desc):
    """Resume only a canonical header and verify the complete layer after resuming."""
    preamble = header(desc)
    prior = out.read(len(preamble))
    if prior:
        require(prior == preamble, "invalid partial tar header")
    else:
        out.write(preamble)
    h = sha256()
    size, pos = desc["size"], 0
    while pos < size:
        block = out.read(min(1 << 20, size - pos))
        if not block:
            break
        h.update(block)
        pos += len(block)
    while pos < size:
        end = min(size, pos + RANGE) - 1
        for attempt in range(4):
            try:
                data = read_range(desc, pos, end)
                break
            except (OSError, IncompleteRead) as exc:
                if (isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 500, 502, 503, 504)
                        or attempt == 3):
                    raise
                time.sleep(1 << attempt)
        out.write(data)
        out.flush()
        h.update(data)
        pos += len(data)
        if size > RANGE and pos % (4 * RANGE) == 0:
            print("Downloaded MiB", pos >> 20, "of", size >> 20, flush=True)
    require("sha256:" + h.hexdigest() == desc["digest"], "CANN layer mismatch")
    padding = bytes(-size % tarfile.BLOCKSIZE)
    prior = out.read(len(padding))
    require(prior == padding[:len(prior)], "invalid tar padding")
    out.write(padding[len(prior):])


def cached_base(work, cache):
    """Read Whisper-compatible CANN blobs once without network or writes to the cache."""
    cache = cache.absolute()
    require(cache.is_dir() and cache.resolve(strict=True) == cache and REF == ascend_base.REF,
            "invalid CANN cache or lock")
    require(not work.is_relative_to(cache) and not cache.is_relative_to(work),
            "use separate cache and build directories")
    for name in ("base.tar", "base.partial", "cann.config"):
        require(not os.path.lexists(work / name), "use a clean workspace for offline CANN assembly")

    def entry(desc):
        path = cache / blob(desc["digest"]).split("/")[-1]
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == desc["size"],
                "missing, linked or incomplete CANN blob: " + path.name)
        return path

    data = entry(BASE["config"]).read_bytes()
    config = check_config(data)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        prefix = Path(tmp) / "base.tar"
        with prefix.open("xb") as out:
            for desc in BASE["layers"]:
                out.write(header(desc))
                h = sha256()
                remaining = desc["size"]
                with entry(desc).open("rb") as source:
                    while remaining:
                        block = source.read(min(remaining, 1 << 20))
                        require(block, "short cached layer")
                        h.update(block)
                        out.write(block)
                        remaining -= len(block)
                    require(not source.read(1) and "sha256:" + h.hexdigest() == desc["digest"],
                            "cached CANN layer mismatch")
                out.write(bytes(-desc["size"] % tarfile.BLOCKSIZE))
            out.write(bytes(2 * tarfile.BLOCKSIZE))
        meta = Path(tmp) / "cann.config"
        meta.write_bytes(data)
        os.link(meta, work / meta.name)
        os.link(prefix, work / prefix.name)
    return config


def prepare(work, *, cache=None):
    """Create an ordinary tar of compressed layers once, with no unpacked copy."""
    work = work.resolve()
    require(not work.is_relative_to(ROOT), "build outside the checkout")
    if cache is not None:
        return cached_base(work, cache)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    config = fetch_config(work / "cann.config")
    prefix = work / "base.tar"
    if prefix.exists():
        require(prefix.is_file() and not prefix.is_symlink(), "bad existing base")
        return config
    partial = work / "base.partial"
    if partial.exists():
        require(partial.is_file() and not partial.is_symlink() and partial.stat().st_nlink == 1,
                "invalid CANN download path")
    with partial.open("r+b" if partial.exists() else "x+b") as out:
        for i, desc in enumerate(BASE["layers"], 1):
            append_layer(out, desc)
            print("Verified CANN layer", i, flush=True)
        require(not out.read(1), "unexpected trailing bytes")
        out.write(bytes(2 * tarfile.BLOCKSIZE))
    partial.rename(prefix)
    return config


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) != 2:
        raise SystemExit("usage: oci_base.py NEW_WORK_DIRECTORY")
    try:
        prepare(Path(sys.argv[1]))
    except (OSError, ValueError, IncompleteRead) as exc:
        raise SystemExit(f"base unavailable ({type(exc).__name__}, {getattr(exc, 'code', '-')})")
