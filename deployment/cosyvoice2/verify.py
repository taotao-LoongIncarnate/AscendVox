"""Verify a complete AscendVox TTS release with only the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

ARCHIVE = "ascendvox-cosyvoice2-arm64.tar"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def listing(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 1 << 20,
            "invalid manifest")
    pins = {}
    for line in path.read_text("ascii").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  ([a-zA-Z0-9_./+-]+)", line)
        require(match, "invalid manifest line")
        pin, name = match.groups()
        rel = PurePosixPath(name)
        require(rel.parts and not rel.is_absolute() and ".." not in rel.parts
                and name == rel.as_posix() and name not in pins, "unsafe or duplicate path")
        pins[name] = pin
    require(pins, "empty manifest")
    return pins


def verify(folder, expected=None, *, wheels=False, image_id=False):
    require(not folder.is_symlink() and folder.is_dir(), "invalid package")
    base = folder.resolve(strict=True)
    manifest = base / "SHA256SUMS"
    pins = listing(manifest)
    require("SHA256SUMS" not in pins, "recursive manifest")
    identity = digest(manifest)
    require(expected is None or identity == expected, "release ID mismatch")
    files = set(pins) | {"SHA256SUMS"}
    dirs = {str(d) for name in pins for d in PurePosixPath(name).parents if str(d) != "."}

    def visit(path):
        for item in path.iterdir():
            name = item.relative_to(base).as_posix()
            require(not item.is_symlink(), "linked package path")
            if item.is_dir():
                require(name in dirs, "unexpected directory")
                visit(item)
            else:
                require(name in files and item.is_file() and item.stat().st_nlink == 1,
                        "unexpected file")
                files.remove(name)
                if name != "SHA256SUMS":
                    require(digest(item) == pins[name], "content mismatch: " + name)

    visit(base)
    require(not files, "incomplete release")
    if image_id or "image.json" in pins:
        require(not wheels and set(pins) == {ARCHIVE, "image.json", "verify.py", "deploy.sh",
                                             "README.md", "licenses/Apache-2.0.txt",
                                             "licenses/Matcha-MIT.txt", "licenses/CosyVoice-NOTICE.md"},
                "unexpected image release files")
        info = json.loads((base / "image.json").read_bytes())
        require(isinstance(info, dict) and info.get("platform") == "linux/arm64"
                and info.get("archive_sha256") == pins[ARCHIVE]
                and re.fullmatch("sha256:[a-f0-9]{64}", str(info.get("config"))),
                "invalid image metadata")
        return info["config"] if image_id else identity
    app = {k: v for k, v in pins.items() if k.startswith("app/") or k == "entrypoint.sh"}
    require(app == listing(base / "runtime.sha256"), "runtime mismatch")
    actual = {k: v for k, v in pins.items() if k.startswith("wheels/")}
    if wheels or actual:
        require(actual == listing(base / "wheels.sha256"), "missing or mismatched ARM64 wheels")
    return identity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    parser.add_argument("--expect", help="trusted SHA-256 of SHA256SUMS")
    parser.add_argument("--wheels", action="store_true", help="require a complete wheel set")
    parser.add_argument("--image-id", action="store_true", help="require a prebuilt image and output its ID")
    args = parser.parse_args()
    try:
        print(verify(args.package, args.expect, wheels=args.wheels, image_id=args.image_id))
    except (OSError, ValueError) as exc:
        parser.error(str(exc) if isinstance(exc, ValueError) else "unreadable release")
