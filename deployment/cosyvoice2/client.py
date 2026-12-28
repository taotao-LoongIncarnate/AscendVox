"""Build a deterministic, standalone TTS client wheel from an authenticated code or wheel release."""
import argparse
import ast
from base64 import urlsafe_b64encode
from hashlib import sha256
import io
import os
from pathlib import Path
import re
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deployment.cosyvoice2 import package
from deployment.cosyvoice2.verify import digest, listing, require, verify
from tools.cv2_fetch import Failure, _install, _parent

VERSION = "0.15.0"
NAME = "ascendvox_tts"
DIST = f"{NAME}-{VERSION}.dist-info"
FILENAME = f"{NAME}-{VERSION}-py3-none-any.whl"
_MODULES = {
    "sdk/tts_client.py": "__init__.py",
    "sdk/_files.py": "_files.py",
    "sdk/tts_frames.py": "tts_frames.py",
    "offline/tts_order.py": "tts_order.py",
    "audio/keypad.py": "keypad.py",
    "audio/_phone_encoder.py": "telephony.py",
    "tools/cv2_duplex_client.py": "_duplex.py",
    "models/cosyvoice2/reading.py": "reading.py",
    "models/cosyvoice2/requests.py": "_requests.py",
}
_RELATIVE = {
    "from audio.keypad import SpokenKeypad, SpokenAmount": "from .keypad import SpokenKeypad, SpokenAmount",
    "from models.cosyvoice2.reading import preview_text": "from .reading import preview_text",
    "from models.cosyvoice2.requests import decode_request, validate_conversion, validate_preview, validate_request, validate_upload":
        "from ._requests import decode_request, validate_conversion, validate_preview, validate_request, validate_upload",
    "from offline import tts_order as _orders": "from . import tts_order as _orders",
    "from tools import cv2_duplex_client as _duplex": "from . import _duplex",
}


def _relocate(data):
    """Rewrite the registered top-level imports. Preserve every other byte."""
    lines = data.decode("utf-8").splitlines(keepends=True)
    imports = {node.lineno - 1 for node in ast.parse(data).body if isinstance(node, ast.ImportFrom)}
    for old, new in _RELATIVE.items():
        matches = [i for i in imports if lines[i] == old + "\n"]
        require(len(matches) == 1, "unexpected SDK client imports")
        lines[matches[0]] = new + "\n"
    return "".join(lines).encode("utf-8")


def _check_imports(name, data):
    tree = ast.parse(data)
    local = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = {item.name.split(".")[0] for item in node.names}
            require(roots <= sys.stdlib_module_names, "non-standard client dependency")
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                local.append(ast.get_source_segment(data.decode("utf-8"), node))
            else:
                require(node.module.split(".")[0] in sys.stdlib_module_names, "non-standard client dependency")
    allowed = {
        "__init__.py": [*_RELATIVE.values(), "from ._files import _new_file", "from .tts_frames import telephony_frames"],
        "_requests.py": ["from .reading import TEXT_LANGUAGES"],
        "keypad.py": ["from .telephony import CODECS, TelephonyEncoder"],
    }.get(name, [])
    require(sorted(local) == sorted(allowed), "unexpected package-relative import")


def _sources(folder, expected):
    require(type(expected) is str and re.fullmatch("[0-9a-f]{64}", expected), "external release SHA-256 required")
    # Verify every artifact, including any bundled dependency wheels. Import
    # neither the package's copy of the verifier nor code from the supplied tree.
    verify(folder, expected)
    pins = listing(folder / "SHA256SUMS")
    require(sha256(package.rows(pins)).hexdigest() == expected, "changed or noncanonical release manifest")
    minimum = ({"app/" + name for name in package.MINIMUM} | set(package.SUPPORT)
               | {"licenses/" + name for name in package.LICENSES}
               | {"requirements.lock", "wheels.sha256", "runtime.sha256"})
    require(minimum <= pins.keys(), "expected a complete CosyVoice 2 runtime package")
    registered = package.manifest()
    modules = {}
    for source, name in _MODULES.items():
        rel = "app/" + source
        data = package.read(folder / rel)
        require(sha256(data).hexdigest() == pins[rel] == registered[source], "unreviewed or changed client source")
        if name == "__init__.py":
            data = _relocate(data)
        _check_imports(name, data)
        modules[NAME + "/" + name] = data
    return modules


def _wheel(modules):
    files = dict(sorted(modules.items()))
    files[DIST + "/METADATA"] = (
        "Metadata-Version: 2.1\nName: ascendvox-tts\n"
        f"Version: {VERSION}\nSummary: Standard-library AscendVox TTS HTTP client\n"
        "Requires-Python: >=3.11\n\n"
    ).encode("ascii")
    files[DIST + "/WHEEL"] = (
        b"Wheel-Version: 1.0\nGenerator: AscendVox\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    )
    record = DIST + "/RECORD"
    rows = []
    for path, content in files.items():
        pin = urlsafe_b64encode(sha256(content).digest()).rstrip(b"=").decode("ascii")
        rows.append(f"{path},sha256={pin},{len(content)}\n")
    files[record] = ("".join(rows) + record + ",,\n").encode("ascii")

    # ZIP_STORED avoids zlib-version variance for this small source-only distribution.
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as wheel:
        for path, content in files.items():
            info = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            wheel.writestr(info, content)
    return output.getvalue()


def build(folder, output, *, expected):
    """Write exactly one wheel in a new sibling directory. Return its SHA-256."""
    source, target = Path(folder).absolute(), Path(output).absolute()
    require(source.resolve(strict=True) == source and source.is_dir(), "invalid release path")
    require(target.resolve() == target and not os.path.lexists(target) and target.parent.is_dir()
            and not target.is_relative_to(source) and not target.is_relative_to(ROOT),
            "expected a new output outside the release and checkout with an existing parent")
    data = _wheel(_sources(source, expected))
    pin = sha256(data).hexdigest()
    with _parent(target) as parent, tempfile.TemporaryDirectory(dir=target.parent, prefix=".cv2-client-") as tmp:
        payload = Path(tmp) / "client"
        payload.mkdir(mode=0o700)
        wheel = payload / FILENAME
        with wheel.open("xb") as f:
            f.write(data)
        wheel.chmod(0o600)
        require(digest(wheel) == pin, "wheel readback failed")
        with _parent(payload) as work:
            try:
                _install(work, payload.name, parent, target.name)
            except Failure as exc:
                raise ValueError("cannot publish the wheel without replacement") from exc
    return pin


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="complete verified runtime, with or without wheels")
    parser.add_argument("--expect", required=True, help="trusted external SHA-256 of the release SHA256SUMS")
    parser.add_argument("--output", type=Path, required=True, help="new directory for a single client wheel")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        print(build(args.package, args.output, expected=args.expect))
    except (ValueError, OSError, KeyError, SyntaxError, RuntimeError):
        parser.error("cannot verify the package or publish the client wheel")
