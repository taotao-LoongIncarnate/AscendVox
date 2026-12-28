"""Fetch or verify the pinned CosyVoice 2 inference snapshot. Linux, Python 3.11+."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import stat
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request


REVISION = "eec1ae6c79877dbd9379285cf8789c9e0879293d"
MODELSCOPE_REVISION = "6e3aa301f53582fa2de88625f89a29cb80d0fba1"
MODEL_ID = "cv2-69953e5dfbdd4a2f7057bfc5ecf6e45ebc3647c93c1068b99a9d98823b0cec5c"
SOURCES = {
    "huggingface": f"https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B/resolve/{REVISION}/",
    "modelscope": f"https://modelscope.cn/models/iic/CosyVoice2-0.5B/resolve/{MODELSCOPE_REVISION}/",
}
# SHA-256 of the file content, including non-LFS metadata.
_PINS = """\
168aa1bd401abc3bc262ba15ba4e499627a8b4e006e9d050b47c22de20660185 659 CosyVoice-BlankEN/config.json
e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6 242 CosyVoice-BlankEN/generation_config.json
ac8ff86a72bee70828fbc1119bc4398c6f3a9a6e490d7b0dbe917be025478bd0 1402109 CosyVoice-BlankEN/merges.txt
482bd979881423375ca5414e4e0d94cd7c5349dbb17fffd46b4d36d71e62a1bc 1287 CosyVoice-BlankEN/tokenizer_config.json
ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910 2776833 CosyVoice-BlankEN/vocab.json
a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73 28303423 campplus.onnx
44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a 2 config.json
c502b6328c67638b401df8dd05de89e9e8d1cff9cd0ada10dfbdbe13556c20de 47 configuration.json
0af2c0d010c477187c39f3e8fd5f1ae2e4e6f90ad03ba37c10ed6c6a87b05959 7330 cosyvoice2.yaml
ff4c2f867674411e0a08cee702996df13fa67c1cd864c06108da88d16d088541 450575567 flow.pt
3386cc880324d4e98e05987b99107f49e40ed925b8ecc87c1f4939432d429879 83390254 hift.pt
b144ef55b51ce8cfb79a73c90dbba0bdaba4e451c0ebcfab20f769264f84a608 2023316821 llm.pt
d43342aa12163a80bf07bffb94c9de2e120a8df2f9917cd2f642e7f4219c6f71 496082973 speech_tokenizer_v2.onnx
"""
FILES = {name: (int(size), digest) for digest, size, name in (line.split() for line in _PINS.splitlines())}
README = (12073, "7b00725016d3fe143fc13cef1df27615df6ba9cd98c6716c5b98bbc54aefd525")
BLANK = "CosyVoice-BlankEN"
BLOCK = 1 << 20
RESERVE = 16 << 20


class Failure(Exception):
    """Only constant messages and pinned names may reach the terminal."""


class Retry(Exception):
    """Recoverable transfer failure."""


def require(condition, message):
    if not condition:
        raise Failure(message)


class Redirects(HTTPRedirectHandler):
    """No downgrade, userinfo, arbitrary redirect hosts or attached credentials."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        dest = urlsplit(newurl)
        host = dest.hostname or ""
        if (dest.scheme != "https" or dest.netloc not in (host, host + ":443")
                or not (host in ("huggingface.co", "modelscope.cn")
                        or host.endswith((".hf.co", ".huggingface.co", ".modelscope.cn")))):
            raise Failure("refused download redirect")
        safe = {k: v for k, v in req.header_items() if k.lower() in {"accept-encoding", "range", "user-agent"}}
        return Request(newurl, headers=safe, unverifiable=True)


def _range(response, offset, size):
    """Check the response before changing any bytes, even if a server ignored Range."""
    h = response.headers
    if (h.get("Content-Encoding", "identity").lower() != "identity"
            or h.get("Transfer-Encoding", "chunked").lower() != "chunked"
            or any(len(h.get_all(k, [])) > 1 for k in
                   ("Content-Length", "Content-Range", "Content-Encoding", "Transfer-Encoding"))
            or ("Content-Length" in h and "Transfer-Encoding" in h)):
        raise Retry("unsupported HTTP framing")
    if response.status == 206:
        match = re.fullmatch(r"bytes ([0-9]{1,12})-([0-9]{1,12})/([0-9]{1,12})", h.get("Content-Range", ""))
        if not match or int(match[1]) != offset or int(match[3]) != size or int(match[2]) != size - 1:
            raise Retry("unexpected byte range")
    elif response.status == 200 and "Content-Range" not in h:
        offset = 0
    else:
        raise Retry("unexpected HTTP status")
    if h.get("Content-Length", str(size - offset)) != str(size - offset):
        raise Retry("unexpected response size")
    return offset


def _transfer(opener, source, name, stream, size, timeout):
    offset = stream.seek(0, os.SEEK_END)
    require(0 <= offset < size, "staging file changed before download")
    if name == "config.json" and source == "modelscope":
        # The iic mirror omits the empty root configuration. Its exact two
        # bytes are public metadata, still checked against the HF digest.
        stream.seek(0)
        stream.write(b"{}")
        return
    headers = {"Accept-Encoding": "identity", "User-Agent": "AscendVox-CosyVoice2/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = Request(SOURCES[source] + name, headers=headers)
    with opener.open(request, timeout=timeout) as response:
        offset = _range(response, offset, size)
        stream.seek(offset)
        if not offset:
            stream.truncate()
        remaining = size - offset
        while remaining:
            data = response.read(min(BLOCK, remaining))
            if not data:
                raise Retry("incomplete response")
            stream.write(data)
            remaining -= len(data)
        if response.read(1):
            stream.seek(0)
            stream.truncate()
            raise Retry("excess response bytes")


def _matches(stream, spec):
    stream.flush()
    before = os.fstat(stream.fileno())
    if before.st_size != spec[0]:
        return False
    stream.seek(0)
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = os.fstat(stream.fileno())
    return digest == spec[1] and before.st_ctime_ns == after.st_ctime_ns


def _download(opener, name, stream, sources, retries, timeout):
    spec = FILES[name]
    for attempt in range(retries + 1):
        for source in sources:
            try:
                if stream.seek(0, os.SEEK_END) == spec[0]:
                    if _matches(stream, spec):
                        return
                    # Only a partial download inside our own locked staging
                    # directory may be restarted, never an installed file.
                    stream.seek(0)
                    stream.truncate()
                _transfer(opener, source, name, stream, spec[0], timeout)
                if _matches(stream, spec):
                    os.fsync(stream.fileno())
                    return source
                reason = "SHA-256 mismatch"
            except HTTPError as exc:
                reason = f"HTTP {exc.code}"
                exc.close()
            except Retry as exc:
                reason = str(exc)
            except (HTTPException, OSError, ValueError):
                # Network exceptions may contain signed storage URLs.
                reason = "network or filesystem error"
            print(f"{name} {source} attempt {attempt + 1} failed ({reason})", file=sys.stderr)
        if attempt != retries:
            time.sleep(min(2**attempt, 8))
    raise Failure("could not verify " + name)


@contextmanager
def _directory(path, parent=None, *, private=False):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        if private:
            meta = os.fstat(fd)
            require(meta.st_uid == os.geteuid() and stat.S_IMODE(meta.st_mode) == 0o700,
                    "unexpected staging directory ownership or permissions")
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _asset(root, name, *, write=False):
    folder, _, leaf = name.rpartition("/")
    flags = os.O_NOFOLLOW | os.O_NONBLOCK
    with _directory(folder or ".", root, private=write) as directory:
        if _exists(directory, leaf):
            old = os.stat(leaf, dir_fd=directory, follow_symlinks=False)
            require(stat.S_ISREG(old.st_mode) and old.st_nlink == 1, "expected a regular file without links")
            flags |= os.O_RDWR if write else os.O_RDONLY
        else:
            old = None
            require(write, "missing model file")
            flags |= os.O_RDWR | os.O_CREAT | os.O_EXCL
        fd = os.open(leaf, flags, 0o600, dir_fd=directory)
        try:
            meta = os.fstat(fd)
            require(stat.S_ISREG(meta.st_mode) and meta.st_nlink == 1
                    and (old is None or os.path.samestat(old, meta)), "asset changed while opening")
            if write:
                require(meta.st_uid == os.geteuid() and stat.S_IMODE(meta.st_mode) == 0o600,
                        "unexpected staging file ownership or permissions")
            with os.fdopen(fd, "r+b" if write else "rb", closefd=False) as stream:
                yield stream
            now = os.stat(leaf, dir_fd=directory, follow_symlinks=False)
            require(os.path.samestat(meta, now) and now.st_nlink == 1, "asset changed during transfer")
        finally:
            os.close(fd)


def _inventory(root, *, staging=False):
    actual = set(os.listdir(root))
    require(BLANK in actual, "incomplete model layout")
    with _directory(BLANK, root, private=staging) as sub:
        actual.remove(BLANK)
        actual.update(BLANK + "/" + name for name in os.listdir(sub))
    if not staging and "README.md" in actual:
        with _asset(root, "README.md") as md:
            require(_matches(md, README), "unexpected README.md")
        actual.remove("README.md")
    require(actual <= FILES.keys(), "unexpected files in model directory")
    if not staging:
        require(actual == FILES.keys(), "missing model files")
    return actual


def _verify(root):
    for name in sorted(_inventory(root)):
        with _asset(root, name) as stream:
            require(_matches(stream, FILES[name]), "wrong size or SHA-256 for " + name)


def _available(root):
    space = os.fstatvfs(root)
    return space.f_bavail * space.f_frsize


def _fill(root, sources, retries, timeout):
    remaining = sum(size for size, _ in FILES.values())
    for name in _inventory(root, staging=True):
        with _asset(root, name, write=True) as stream:
            size = os.fstat(stream.fileno()).st_size
            require(size <= FILES[name][0], "oversized staging file")
            remaining -= size
    require(_available(root) >= remaining + RESERVE, f"need at least {remaining + RESERVE} free bytes")
    opener = build_opener(Redirects())
    for index, name in enumerate(sorted(FILES, key=lambda n: FILES[n][0]), 1):
        print(f"[{index}/{len(FILES)}] {name}", file=sys.stderr, flush=True)
        with _asset(root, name, write=True) as stream:
            used = _download(opener, name, stream, sources, retries, timeout)
            if used is not None and used != sources[0]:
                # Avoid paying the same blocked-origin timeout for every file.
                sources = (used,) + tuple(src for src in sources if src != used)
    _verify(root)


def _exists(parent, name):
    try:
        os.stat(name, dir_fd=parent, follow_symlinks=False)
        return True
    except FileNotFoundError:
        return False


@contextmanager
def _parent(path):
    """Walk each ancestor without following a link, retaining a stable parent FD."""
    flags = os.O_DIRECTORY | os.O_PATH | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in path.parent.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _install(work, payload, parent, name):
    # Plain os.rename can silently replace an empty directory created by a
    # concurrent writer. Use the Linux RENAME_NOREPLACE flag or fail closed.
    import ctypes

    try:
        rename = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError:
        raise Failure("Linux renameat2 is required for atomic publication") from None
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(work, os.fsencode(payload), parent, os.fsencode(name), 1) != 0:
        raise Failure("cannot publish without replacement, check destination and filesystem")


def _publish(parent, name, sources, retries, timeout):
    # A private sibling directory keeps all partial files off the published path.
    stage = f".{name}.cv2-download"
    create = not _exists(parent, stage)
    if create:
        os.mkdir(stage, 0o700, dir_fd=parent)
    with _directory(stage, parent, private=True) as work:
        try:
            fcntl.flock(work, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Failure("another fetch is running") from None
        meta = os.fstat(work)
        key = f"{MODEL_ID}/{meta.st_dev}/{meta.st_ino}/{name}".encode()
        payload = "files-" + hashlib.sha256(key).hexdigest()
        if create:
            os.mkdir(payload, 0o700, dir_fd=work)
            with _directory(payload, work) as root:
                os.mkdir(BLANK, 0o700, dir_fd=root)
        require(os.listdir(work) == [payload], "unrecognized staging directory")
        with _directory(payload, work, private=True) as root:
            _fill(root, sources, retries, timeout)
            require(not _exists(parent, name), "destination appeared during transfer")
            require(os.path.samestat(os.fstat(root), os.stat(payload, dir_fd=work, follow_symlinks=False)),
                    "staging directory changed")
            _install(work, payload, parent, name)
        if os.path.samestat(meta, os.stat(stage, dir_fd=parent, follow_symlinks=False)):
            os.rmdir(stage, dir_fd=parent)


def run(path, *, fetch=False, source="huggingface", retries=2, timeout=120):
    target = Path(path).expanduser().absolute()
    require(target.anchor == "/" and target.name and ".." not in target.parts,
            "use an existing direct parent, without symlinks or '..'")
    require(type(fetch) is bool and source in (*SOURCES, "auto") and type(retries) is int
            and 0 <= retries <= 5 and type(timeout) is int and 1 <= timeout <= 600,
            "invalid fetch settings")
    sources = tuple(SOURCES) if source == "auto" else (source,)
    with _parent(target) as parent:
        if _exists(parent, target.name) or not fetch:
            with _directory(target.name, parent) as root:
                _verify(root)
            action = "verified"
        else:
            repo = Path(__file__).resolve().parent.parent
            require(not ((repo / "models/cosyvoice2").is_dir() and target.is_relative_to(repo)),
                    "download outside the source tree")
            _publish(parent, target.name, sources, retries, timeout)
            action = "published"
    return dict(action=action, model_id=MODEL_ID, revision=REVISION, files=len(FILES),
                bytes=sum(size for size, _ in FILES.values()))


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Never echo unknown arguments, even if the caller accidentally pasted a URL.
        self.exit(2, "Invalid arguments. Use --help for usage.\n")


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "verify"):
        cmd = commands.add_parser(name, allow_abbrev=False)
        cmd.add_argument("--model-dir", required=True)
        if name == "fetch":
            cmd.add_argument("--source", choices=(*SOURCES, "auto"), default="huggingface")
            cmd.add_argument("--retries", type=int, default=2, help="extra rounds, 0..5")
            cmd.add_argument("--timeout", type=int, default=120, help="socket timeout in seconds, 1..600")
    args = parser.parse_args(argv)
    if not args.model_dir or (args.command == "fetch" and not (0 <= args.retries <= 5 and 1 <= args.timeout <= 600)):
        parser.error("invalid arguments")
    options = vars(args)
    command = options.pop("command")
    target = options.pop("model_dir")
    try:
        result = run(target, fetch=command == "fetch", **options)
    except Failure as exc:
        parser.exit(1, f"Snapshot rejected ({exc}).\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Run fetch again to resume.\n")
    except Exception:
        parser.exit(1, "Cannot access the snapshot. Check path, permissions, storage and network.\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
