"""Fetch only pinned public GitHub release files. Never execute, install or unpack them."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import tempfile
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/taotao-LoongIncarnate/AscendVox/releases/download"
VERSION = "v0.1.0.dev1"
PYTHON_BASE = "https://github.com/astral-sh/python-build-standalone/releases/download"


def release(tag=VERSION):
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+(?:\.dev[0-9]+)?", tag):
        raise ValueError("invalid release tag")
    data = json.loads((ROOT / "deployment/releases" / (tag + ".json")).read_bytes())
    field, size = ("ledger", 64) if tag == "v0.1.0.dev2" else ("commit", 40)
    if data["tag"] != tag or not re.fullmatch("[0-9a-f]{%d}" % size, data[field]):
        raise ValueError("wrong release record")
    return data


class GitHub(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != "https" or target.netloc not in {
                "github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"}:
            raise ValueError("unexpected release redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(record, key, directory, *, offline=False):
    return download_asset(BASE, record.get("tag"), record["assets"][key], directory, offline=offline)


def download_asset(base, tag, asset, directory, *, offline=False):
    if base not in (BASE, PYTHON_BASE):
        raise ValueError("invalid release origin")
    name, size, pin = (asset[k] for k in ("name", "bytes", "sha256"))
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+_-]+\.(?:whl|tar\.(?:gz|zst))", name)
            or not re.fullmatch("[0-9a-f]{64}", pin) or not 0 < size <= 128 * 1024**2):
        raise ValueError("invalid release asset")
    target = directory / name
    if target.is_symlink():
        raise ValueError("linked asset: " + name)
    if target.exists() or offline:
        if not target.is_file() or target.stat().st_size != size:
            raise ValueError("missing asset or wrong length: " + name)
        with target.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != pin:
                raise ValueError("wrong SHA256: " + name)
        return target
    if not isinstance(tag, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]+", tag):
        raise ValueError("invalid release tag")
    directory.mkdir(parents=True, exist_ok=True)
    url = base + "/" + tag + "/" + quote(name)
    with tempfile.NamedTemporaryFile(dir=directory) as out:
        digest = sha256()
        with build_opener(GitHub()).open(url, timeout=90) as response:
            while block := response.read(128 * 1024):
                if out.tell() + len(block) > size:
                    raise ValueError("oversized release asset")
                out.write(block)
                digest.update(block)
        if out.tell() != size or digest.hexdigest() != pin:
            raise ValueError("release failed integrity check: " + name)
        out.flush()
        target.hardlink_to(out.name)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("items", nargs="+", help="model name(s) or source")
    parser.add_argument("--tag", default=VERSION)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--offline", action="store_true", help="only check previously downloaded files")
    args = parser.parse_args()
    try:
        record = release(args.tag)
        if set(args.items) - record["assets"].keys():
            parser.error("select from " + ", ".join(record["assets"]))
        for item in args.items:
            print(fetch(record, item, args.directory.resolve(), offline=args.offline))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
