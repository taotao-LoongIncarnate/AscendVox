"""Fetch or verify just the public files used by a quickstart. Never import a checkpoint."""
import argparse
import fcntl
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
import re
import sys
import time
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

HERE = Path(__file__).resolve().parent
INDEX = json.loads((HERE / "checkpoints.json").read_bytes())


class Hub(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        if url.scheme != "https" or not (url.netloc == "huggingface.co" or
                                         url.netloc.endswith((".hf.co", ".huggingface.co"))):
            raise ValueError("unexpected model host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def names(spec):
    if (not re.fullmatch("[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+", spec["repo"])
            or not re.fullmatch("[a-f0-9]{40}", spec["revision"]) or not spec["files"]):
        raise ValueError("invalid revision")
    for name, details in spec["files"].items():
        p = PurePosixPath(name)
        if (p.is_absolute() or ".." in p.parts or p.as_posix() != name or not p.parts
                or not re.fullmatch("[a-zA-Z0-9/_.-]+", name)
                or not re.fullmatch("[a-f0-9]{64}", details["sha256"])
                or not 0 < details["bytes"] <= 4 << 30):
            raise ValueError("invalid pinned checkpoint file")
    return sorted(spec["files"], key=lambda name: spec["files"][name]["bytes"])


def verify(path, row):
    if not path.is_file() or path.resolve() != path or path.stat().st_size != row["bytes"]:
        raise ValueError("missing, linked or wrong length: " + path.name)
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError("wrong SHA256: " + path.name)


def receive(url, path, row):
    """Resume only a matching byte range. A failed hash never publishes the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.resolve() != path:
        raise ValueError("linked checkpoint path")
    if path.exists() and path.stat().st_size == row["bytes"]:
        verify(path, row)
        return
    limit = row["bytes"]
    for trial in range(3):
        offset = path.stat().st_size if path.exists() else 0
        if offset > limit:
            raise ValueError("oversized checkpoint file")
        req = Request(url, headers={"Accept-Encoding": "identity"})
        if offset:
            req.add_header("Range", f"bytes={offset}-")
        try:
            with build_opener(Hub()).open(req, timeout=120) as src:
                if src.status == 200:
                    offset = 0
                elif src.status != 206 or src.headers.get("Content-Range") != f"bytes {offset}-{limit-1}/{limit}":
                    raise ValueError("invalid resume range")
                with path.open("ab" if offset else "wb") as out:
                    while chunk := src.read(1024 * 1024):
                        if out.tell() + len(chunk) > limit:
                            raise ValueError("unexpected checkpoint length")
                        out.write(chunk)
            if path.stat().st_size == limit:
                verify(path, row)
                return
        except OSError:
            if trial == 2:
                raise
        time.sleep(trial + 1)
    raise ValueError("incomplete download, rerun to resume")


def check_directory(root, spec, *, partial=False):
    if root.resolve() != root or not root.is_dir():
        raise ValueError("use a regular local checkpoint directory")
    files = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("unexpected link or special file")
        if path.is_file():
            files.add(path.relative_to(root).as_posix())
    expected = set(names(spec))
    if not files <= expected or (not partial and files != expected):
        raise ValueError("use a dedicated folder with only the pinned files")


def obtain(spec, folder, *, download=False):
    files = names(spec)
    if folder.is_symlink():
        raise ValueError("linked destination")
    folder = folder.resolve()
    if download and not folder.exists():
        if folder.is_relative_to(HERE.parent):
            raise ValueError("keep checkpoints outside the source tree")
        folder.parent.mkdir(parents=True, exist_ok=True)
        stage = folder.with_name("." + folder.name + ".partial")
        stage.mkdir(mode=0o700, exist_ok=True)
        check_directory(stage, spec, partial=True)
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/"
        # Serialize writers without adding an untracked file to a model directory.
        import os
        fd = os.open(stage, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for i, name in enumerate(files, 1):
                print(f"[{i}/{len(files)}] {name}", file=sys.stderr)
                receive(url + quote(name), stage / name, spec["files"][name])
            check_directory(stage, spec)
            if folder.exists() or folder.is_symlink():
                raise ValueError("destination appeared during download")
            stage.rename(folder)
        finally:
            os.close(fd)
    else:
        check_directory(folder, spec)
        for name in files:
            verify(folder / name, spec["files"][name])
    return folder / files[0] if len(files) == 1 and files[0].endswith(".nemo") else folder


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("family", choices=sorted(INDEX))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--download", type=Path, help="after reviewing the model terms, use a dedicated directory")
    action.add_argument("--verify", type=Path, help="check an existing pinned directory without network access")
    args = parser.parse_args()
    spec = INDEX[args.family]
    if not args.download and not args.verify:
        print(json.dumps(dict(license=spec["license"], model_card=f"https://huggingface.co/{spec['repo']}",
                              revision=spec["revision"], bytes=sum(v["bytes"] for v in spec["files"].values())),
                         indent=2))
        return
    try:
        print(obtain(spec, args.download or args.verify, download=bool(args.download)))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
