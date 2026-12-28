"""Assemble an optional offline Linux ARM64 launcher from two digest-pinned downloads."""
from contextlib import contextmanager
import gzip
from hashlib import file_digest
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile

from deployment.cosyvoice2.verify import require


VERSION = "3.11.18"
BUILD = "20261110"
PREFIX = f"cpython-{VERSION}+{BUILD}-aarch64-unknown-linux-gnu-"
RUNTIME = PREFIX + "install_only_stripped.tar.gz"
NOTICES = PREFIX + "pgo+lto-full.tar.zst"
PINS = {RUNTIME: "7e71f26a003949b57757e287f4f4b6689da07e7a229f5bbee7919c19ed77155d",
        NOTICES: "b9a98d4803820dbf24a0a36cff59b05ef791e67338675eb61073221e427e722c"}
BINARY = "host/bin/python3.11"
STDLIB = "lib/python3.11/"
EXECUTABLES = (BINARY, "host/bin/python3", "host/bin/python", "start.sh")


def _selected(name):
    if name in ("bin/python3.11", "lib/libpython3.11.so.1.0", "lib/libpython3.so"):
        return True
    if name.startswith("include/python3.11/"):
        return True
    if not name.startswith(STDLIB):
        return False
    relative = name.removeprefix(STDLIB)
    # Keep a dedicated inference interpreter. No installer, GUI, or Berkeley DB module.
    return not relative.startswith(("site-packages/", "ensurepip/", "idlelib/", "tkinter/", "turtledemo/",
                                    "venv/", "lib-dynload/_dbm.", "lib-dynload/_tkinter."))


def _collect(result, stream, *, notices):
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        for item in archive:
            if not item.isfile() or not item.name.startswith("python/"):
                continue
            name = item.name.removeprefix("python/")
            if notices:
                if not re.fullmatch(r"licenses/LICENSE\.[a-zA-Z0-9_.+-]+\.txt", name):
                    continue
            elif not _selected(name):
                continue
            key = "host/" + name
            require(re.fullmatch(r"[a-zA-Z0-9_./+-]+", name) and ".." not in PurePosixPath(name).parts
                    and key not in result and 0 <= item.size < 32 << 20, "invalid Python member")
            with archive.extractfile(item) as content:
                result[key] = content.read()


@contextmanager
def _checked(folder, name):
    path = folder / name
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 96 << 20,
            "missing or invalid portable Python archive")
    with path.open("rb") as stream:
        require(file_digest(stream, "sha256").hexdigest() == PINS[name], "portable Python archive mismatch")
        stream.seek(0)
        yield stream


def files(folder):
    """Return only regular files with the original relocation layout and component notices."""
    result = {}
    with _checked(folder, RUNTIME) as archive, gzip.GzipFile(fileobj=archive) as stream:
        _collect(result, stream, notices=False)
    # Python 3.11 does not decode Zstandard. Only the release builder needs zstd.
    with _checked(folder, NOTICES) as archive, subprocess.Popen(
            ["zstd", "-qdc"], stdin=archive, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        _collect(result, proc.stdout, notices=True)
        proc.stdout.read()
        require(proc.wait() == 0, "cannot read portable Python notices")
    require({BINARY, "host/lib/python3.11/os.py", "host/lib/python3.11/LICENSE.txt",
             "host/licenses/LICENSE.cpython.txt", "host/licenses/LICENSE.openssl-3.txt"} <= result.keys(),
            "incomplete Python distribution")
    for name in ("python3", "python"):
        result["host/bin/" + name] = b'#!/usr/bin/env bash\nexec "$(dirname -- "$0")/python3.11" "$@"\n'
    notice = Path(__file__).with_name("HOST-PYTHON.md").read_bytes()
    result["host/README.md"] = notice
    result["host/upstream.sha256"] = "".join(f"{v}  {k}\n" for k, v in PINS.items()).encode("ascii")
    return result
