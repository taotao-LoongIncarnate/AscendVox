"""Read the isolated upstream environment without loading any model or allocating test tensors."""
from __future__ import annotations

import base64
import ctypes
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import platform
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "deployment/nvidia/upstream-linux-py312.in"
PRIMARY = ("faster-whisper", "ctranslate2", "tokenizers", "av", "numpy", "onnxruntime")


class Invalid(Exception):
    """Only fixed error codes may be exported."""

    def __init__(self, code, components=()):
        super().__init__(code)
        self.components = sorted(components)


def must(value, code):
    if not value:
        raise Invalid(code)


def package_name(s):
    return re.sub(r"[-_.]+", "-", s).lower()


def pins():
    entries = {}
    for row in PINS.read_text(encoding="ascii").splitlines():
        if row and not row.startswith("#"):
            name, version = row.split("==")
            must(re.fullmatch(r"[a-z0-9-]+", name) and re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", version)
                 and name not in entries, "invalid_pin_file")
            entries[name] = version
    must(all(name in entries for name in PRIMARY), "invalid_pin_file")
    return entries


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def installed_file(dist, file):
    """A RECORD check detects local damage. RECORD itself is not a trusted wheel hash."""
    path = Path(dist.locate_file(file))
    must(path.is_file() and not path.is_symlink() and file.hash and file.hash.mode == "sha256"
         and file.size == path.stat().st_size, "missing_or_unpinned_file")
    digest = file_hash(path)
    encoded = base64.urlsafe_b64encode(bytes.fromhex(digest)).rstrip(b"=").decode("ascii")
    must(encoded == file.hash.value, "installed_file_differs")
    return digest


def packages():
    must(sys.flags.isolated and sys.platform == "linux" and platform.machine() == "x86_64"
         and sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12), "unsupported_interpreter")
    need = pins()
    found, mismatched = {}, []
    for dist in metadata.distributions():
        key = package_name(dist.name)
        if key in need:
            if key in found:
                raise Invalid("ambiguous_package", [key])
            if need[key] != dist.version:
                mismatched.append(key)
            found[key] = dist
    if set(found) != set(need):
        raise Invalid("missing_package", set(need) - set(found))
    if mismatched:
        raise Invalid("wrong_package_version", mismatched)
    hashes = {}
    for key in PRIMARY:
        name = key.replace("-", "_")
        dist = found[key]
        files = {str(f): f for f in dist.files or ()}
        main = name + "/__init__.py"
        spec = util.find_spec(name)
        must(main in files and spec and spec.origin
             and Path(spec.origin).resolve() == Path(dist.locate_file(main)).resolve()
             and not Path(spec.origin).resolve().is_relative_to(ROOT / "app"), "shadowed_package")
        hashes[key] = installed_file(dist, files[main])
        if key == "faster-whisper":
            for module in ("audio", "feature_extractor", "transcribe", "tokenizer"):
                member = f"{name}/{module}.py"
                must(member in files, "missing_upstream_module")
                hashes[module] = installed_file(dist, files[member])
        if key in ("ctranslate2", "tokenizers"):
            prefix = name + ("/_ext." if key == "ctranslate2" else "/tokenizers.")
            extensions = [v for f, v in files.items() if f.startswith(prefix) and f.endswith(".so")]
            must(len(extensions) == 1, "missing_or_ambiguous_extension")
            hashes[key + "_extension"] = installed_file(dist, extensions[0])
    return dict(packages=need, files_sha256=hashes, python=platform.python_version(),
                machine="x86_64", pin_file_sha256=file_hash(PINS))


def libraries():
    """Version queries only. No handles, streams, model loads or kernels."""
    try:
        blas = ctypes.CDLL("libcublas.so.12")
        ctypes.CDLL("libcublasLt.so.12")
        cudnn = ctypes.CDLL("libcudnn.so.9")
        cudnn.cudnnGetVersion.restype = ctypes.c_size_t
        version = cudnn.cudnnGetVersion()
        major = ctypes.c_int()
        status = blas.cublasGetProperty(0, ctypes.byref(major))
    except (OSError, AttributeError) as exc:
        raise Invalid("cuda_libraries_unavailable") from exc
    must(status == 0 and major.value == 12 and 90000 <= version < 100000, "unsupported_cuda_libraries")
    return dict(cublas_major=major.value, cudnn_version=version)


def read_cuda(app, compute):
    libs = libraries()
    # Import the upstream distribution before making AscendVox packages visible.
    import ctranslate2 as ct
    import faster_whisper as fw

    for mod, key in ((ct, "ctranslate2"), (fw, "faster-whisper")):
        package = metadata.distribution(key)
        expected = package.locate_file(mod.__name__ + "/__init__.py")
        must(mod.__version__ == package.version and Path(mod.__file__).resolve() == Path(expected).resolve(),
             "shadowed_package")
    sys.path[:0] = [str(ROOT / "tools"), str(app if (app / "core").is_dir() else app.parent)]
    from whisper_eval.placement import cuda_inventory, validate
    try:
        card = cuda_inventory(ct)
    except (OSError, RuntimeError, ValueError, AttributeError) as exc:
        raise Invalid("single_cuda_device_unconfirmed") from exc
    must(card["driver_api"] >= 12000 and compute in card["supported_compute_types"], "unsupported_cuda_compute")
    validate(dict(device="cuda", compute_type=compute, arithmetic=compute, cuda=card))
    return dict(cuda=card, libraries=libs, compute_type=compute)


def main(app, compute):
    # Suppress all package diagnostics, including writes from native libraries.
    output = os.dup(1)
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    try:
        data = packages()
        if compute:
            data.update(read_cuda(app, compute))
        result = dict(ok=True, data=data)
    except Invalid as exc:
        result = dict(ok=False, code=str(exc), components=exc.components)
    except Exception:
        result = dict(ok=False, code="inventory_error", components=[])
    with os.fdopen(output, "wb") as reply:
        reply.write(json.dumps(result, allow_nan=False, sort_keys=True).encode("ascii"))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    # Invoked only as a local subprocess of nvidia_preflight.py.
    if len(sys.argv) != 3 or not sys.flags.isolated or not __debug__:
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1]), sys.argv[2]))
