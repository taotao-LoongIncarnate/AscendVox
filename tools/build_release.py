"""Package the pinned runtime or rebuild its ARM64 Docker archive from verified upstream files."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
IMAGE = ROOT / "deployment" / "image"
INVENTORY = "fb5d74a150400d52e95892acde65fd4aa56fb19e9db1a2022f0cd209891d4c98"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest():
    base = ROOT / "app"
    listing = base / "SHA256SUMS"
    check(sha(listing) == INVENTORY, "unexpected runtime manifest")
    members = {"SHA256SUMS": INVENTORY}
    for line in listing.read_text("ascii").splitlines():
        digest, name = line.split("  ", 1)
        check(name not in members, "duplicate runtime path")
        members[name] = digest
    check(len(members) == 480, "incomplete runtime")
    return members


def source_name(name):
    """Research tree mapping. A staged build tree already uses the runtime paths."""
    listing = ROOT / "deployment/layout.json"
    if listing.is_file():
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from deployment.profiles import read_layout
        names = read_layout(listing)
        if name in names:
            path = Path(names[name])
            check(not path.is_absolute() and ".." not in path.parts, "invalid source mapping")
            return path.as_posix()
    return "app/" + name


def source_file(name):
    # Windows reserves AUX. Two identical metadata trees are stored once in Git.
    if "/aux/" in name:
        return ROOT / "model-assets" / name.split("/aux/", 1)[1]
    return ROOT / source_name(name)


def materialize(archive, target):
    """Restore only pinned regular files into a new native runtime directory."""
    members = manifest()
    target.mkdir()
    with tarfile.open(archive, "r:gz") as bundle:
        for item in bundle:
            check(item.isfile() and item.name in members, "unlisted application member")
            data = bundle.extractfile(item).read()
            check(hashlib.sha256(data).hexdigest() == members.pop(item.name), "invalid application file")
            path = target / item.name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as datafile:
                datafile.write(data)
            path.chmod(0o755 if item.name.endswith(".sh") else 0o644)
    check(not members, "missing application members")


def application(path):
    """Use only listed files. Compiled objects, local checkpoints and user data are never swept in."""
    members = manifest()
    with path.open("xb") as dst, gzip.GzipFile(fileobj=dst, filename="", mode="wb", mtime=0,
                                               compresslevel=6) as gz, tarfile.open(
            fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as out:
        for name, pin in sorted(members.items()):
            source = source_file(name)
            check(source.resolve(strict=True) == source, f"linked input {name}")
            data = source.read_bytes()
            check(hashlib.sha256(data).hexdigest() == pin, f"modified runtime file {name}")
            member = tarfile.TarInfo(name)
            member.size = len(data)
            member.mode = 0o755 if name.endswith(".sh") else 0o644
            out.addfile(member, io.BytesIO(data))
    print("Runtime", len(members), "files", sha(path), flush=True)


def valid(path, size, digest):
    return path.is_file() and not path.is_symlink() and path.stat().st_size == size and sha(path) == digest


def get_wheel(name, spec, dest):
    url = "https://pypi.org/pypi/{}/{}/json".format(name, spec["version"])
    with urllib.request.urlopen(url, timeout=45) as response:
        files = json.load(response)["urls"]
    matches = [x for x in files if x["filename"] == spec["filename"]
               and x["digests"]["sha256"] == spec["sha256"]]
    check(len(matches) == 1, "missing verified wheel for " + name)
    url = matches[0]["url"]
    parsed = urllib.parse.urlsplit(url)
    check(parsed.scheme == "https" and parsed.hostname == "files.pythonhosted.org", "unexpected wheel host")
    print("Downloading", dest.name, flush=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as directory:
        tmp = Path(directory) / dest.name
        with urllib.request.urlopen(url, timeout=180) as res, tmp.open("xb") as out:
            shutil.copyfileobj(res, out, length=1024 * 1024)
        check(valid(tmp, spec["bytes"], spec["sha256"]), "wheel digest mismatch")
        tmp.replace(dest)


def inputs(cache, wheels, download):
    import ascend_base
    pins = json.loads((IMAGE / "cann-arm64.json").read_bytes())
    check(pins["ref"] == ascend_base.REF, "unexpected base image")
    base = pins["image"]
    if download:
        cache.mkdir(parents=True, exist_ok=True)
        wheels.mkdir(parents=True, exist_ok=True)
        ascend_base.download(cache, base)
    for layer in [base["config"], *base["layers"]]:
        key = layer["digest"].split(":", 1)[1]
        check(valid(cache / key, layer["size"], key), "missing or invalid CANN blob " + key)
    deps = json.loads((IMAGE / "dependencies.json").read_bytes())
    check(len(deps) == 38, "incomplete wheel lock")
    for name, spec in deps.items():
        filename = spec["filename"]
        check(filename.endswith(".whl") and Path(filename).name == filename, "invalid wheel name")
        dest = wheels / filename
        if download and not valid(dest, spec["bytes"], spec["sha256"]):
            get_wheel(name, spec, dest)
        check(valid(dest, spec["bytes"], spec["sha256"]), "missing or invalid wheel " + dest.name)


def docker(work, dist, args):
    sys.path.insert(0, str(IMAGE))
    import dependencies
    import build_image
    inputs(args.cache, args.wheels, args.download)
    dependencies.build(work, args.wheels)
    build_image.build(dist, work, args.cache, source_file)
    for name in ("verify_release.py", "verify_container.sh"):
        shutil.copyfile(TOOLS / name, dist / name)
    (dist / "examples").mkdir()
    for name in ("short_client.py", "transcribe_local.py"):
        shutil.copyfile(ROOT / "examples" / name, dist / "examples" / name)
    built = json.loads((dist / "image.json").read_bytes())
    check(built["app_sha256"] == sha(work / "app.tgz"), "embedded runtime mismatch")
    print("Docker archive SHA256", built["archive_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", action="store_true", help="also create a Docker-loadable Linux/arm64 image")
    parser.add_argument("--download", action="store_true", help="fetch the pinned public CANN image and PyPI wheels")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "cann")
    parser.add_argument("--wheels", type=Path, default=ROOT / ".cache" / "wheels")
    parser.add_argument("--output", type=Path, default=ROOT / "dist", help="new output directory")
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 11):
        parser.error("use Python 3.11+ with assertions enabled")
    if args.download and not args.image:
        parser.error("--download requires --image")
    target = args.output.resolve()
    if target.exists() or target.is_relative_to(ROOT / "app"):
        parser.error("use a fresh output directory outside app/")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        out = work / "release"
        out.mkdir()
        application(work / "app.tgz")
        if args.image:
            docker(work, out, args)
        else:
            shutil.copyfile(work / "app.tgz", out / "app.tgz")
            materialize(out / "app.tgz", out / "app")
            (out / "app.sha256").write_bytes((sha(out / "app.tgz") + "  app.tgz\n").encode())
        lines = [sha(p) + "  " + p.relative_to(out).as_posix() for p in sorted(out.rglob("*")) if p.is_file()]
        (out / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode())
        out.rename(target)
    print("Created", target)


if __name__ == "__main__":
    main()
