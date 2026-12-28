"""Fetch exactly the locked Linux ARM64 wheels for the small online kit."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest, sha256
from html import unescape
from http.client import HTTPException
from pathlib import Path
import re
import tempfile
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


PYPI = ("https://pypi.org/simple/",)
CHINA = ("https://mirrors.huaweicloud.com/repository/pypi/simple/",
         "https://pypi.tuna.tsinghua.edu.cn/simple/")
SOURCES = {"auto": PYPI + CHINA, "china": CHINA, "pypi": PYPI}
HOSTS = {"pypi.org", "files.pythonhosted.org", "mirrors.huaweicloud.com", "repo.huaweicloud.com",
         "pypi.tuna.tsinghua.edu.cn", "mirrors.tuna.tsinghua.edu.cn"}


def allowed(url):
    parts = urlsplit(url)
    return parts.scheme == "https" and parts.netloc in HOSTS


class Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed(newurl):
            raise ValueError("Unexpected mirror redirect.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, timeout):
    request = Request(url, headers={"User-Agent": "AscendVox/1", "Accept-Encoding": "identity"})
    return build_opener(Redirect()).open(request, timeout=timeout)


def locate(base, filename):
    project = re.sub(r"[-_.]+", "-", filename.split("-")[0]).lower()
    with fetch(base + project + "/", 15) as response:
        url = response.geturl()
        data = response.read(16 << 20).decode("utf-8", "replace")
    for ref in re.findall(r"""href\s*=\s*["']([^"']+)""", data, re.I):
        if filename.split("-")[0].lower() not in ref.lower():
            continue
        link = urljoin(url, unescape(ref)).split("#")[0]
        if allowed(link) and unquote(urlsplit(link).path.rsplit("/", 1)[-1]) == filename:
            return link
    raise ValueError("Wheel missing on this index.")


def matches(path, pin):
    if not path.is_file() or path.is_symlink():
        return False
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == pin


def acquire(path, pin, mirrors):
    if matches(path, pin):
        return
    if path.exists() or path.is_symlink():
        raise ValueError(f"Corrupt cached wheel. Remove {path} and retry.")
    for base in mirrors:
        try:
            link = locate(base, path.name)
            with fetch(link, 90) as src, tempfile.NamedTemporaryFile(dir=path.parent) as dst:
                digest = sha256()
                while block := src.read(1 << 20):
                    if dst.tell() + len(block) > 256 << 20:
                        raise ValueError("Oversized wheel.")
                    dst.write(block)
                    digest.update(block)
                if digest.hexdigest() == pin:
                    dst.flush()
                    # Keep the completed file across a restart. The temporary name is removed on close.
                    path.hardlink_to(dst.name)
                    return
        except (OSError, HTTPException, ValueError):
            continue
    raise RuntimeError(f"No verified copy of {path.name}. Check network and free space, "
                       "retry with --wheel-source pypi or china, or use --wheel-dir.")


def prepare(lock, state, source, local=None):
    pins = {}
    for line in lock.read_text("ascii").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  wheels/([a-zA-Z0-9_.+-]+\.whl)", line)
        if not match or match[2] in pins:
            raise ValueError("Invalid wheel lock.")
        pins[match[2]] = match[1]
    if not pins:
        raise ValueError("Empty wheel lock.")
    folder = local or state / ("wheels-" + sha256(lock.read_bytes()).hexdigest()[:16])
    if local is None:
        folder.mkdir(mode=0o700, exist_ok=True)
        with ThreadPoolExecutor(max_workers=3) as workers:
            jobs = [workers.submit(acquire, folder / name, pin, SOURCES[source]) for name, pin in pins.items()]
            try:
                for count, job in enumerate(as_completed(jobs), 1):
                    job.result()
                    if count % 10 == 0 or count == len(jobs):
                        print(f"Verified {count}/{len(jobs)} ARM64 wheels", flush=True)
            except BaseException:
                for job in jobs:
                    job.cancel()
                raise
    elif not all(matches(folder / name, pin) for name, pin in pins.items()):
        raise ValueError("Missing or mismatched ARM64 wheel in --wheel-dir.")
    if {path.name for path in folder.glob("*.whl")} != set(pins):
        raise ValueError("Expected exactly the ARM64 wheels listed in runtime/wheels.sha256.")
    return folder
