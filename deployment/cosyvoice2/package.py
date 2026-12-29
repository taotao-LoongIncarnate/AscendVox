"""Export a verified CosyVoice 2 runtime. Never install or execute target wheels here."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import urllib.request
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMAGE = ROOT / "deployment/image"
sys.path.insert(0, str(ROOT))
from deployment.cosyvoice2.verify import digest, listing, require, verify
from deployment.profiles import read_layout

SOURCES_SHA256 = "f885653381f28d98f5022699e64c81c42aee89212c999f705f576e6357e167a0"


def manifest():
    path = HERE / "sources.sha256"
    require(digest(path) == SOURCES_SHA256, "unexpected TTS source manifest")
    return listing(path)


FIXED = set("""
ascendvox/__init__.py ascendvox/__main__.py ascendvox/cli.py ascendvox/registry.py
ascendvox/_diagnostics.py ascendvox/_cosyvoice2.py ascendvox/_worker.py deployment/field/probe.py
audio/decode.py audio/subtitles.py audio/vad.py kernels/spectral.py serving/multipart.py
kernels/__init__.py models/__init__.py audio/__init__.py audio/telephony.py audio/_phone_decoder.py audio/_phone_encoder.py audio/keypad.py audio/preview.py audio/opus.py
sdk/__init__.py sdk/_files.py sdk/cosyvoice2.py sdk/tts_client.py sdk/tts_frames.py
serving/__init__.py serving/admission.py serving/tts.py serving/tts_form.py serving/tts_stream.py tools/cv2_studio.html
offline/__init__.py offline/tts.py offline/tts_order.py
evaluation/__init__.py evaluation/tts.py evaluation/tts_quality.py evaluation/wer.py
benchmarks/__init__.py benchmarks/tts.py tools/cv2_convert.py tools/cv2_calibrate.py tools/cv2_tune.py tools/cv2_fetch.py tools/cv2_import.py tools/__init__.py tools/cv2_dequant.py tools/cv2_voices.py tools/cv2_gguf.py tools/cv2_mlx.py tools/cv2_prepare.py tools/cv2_duplex_client.py tools/cv2_optimize.py
""".split())
MINIMUM = FIXED | {
    "core/__init__.py", "core/runtime.py", "core/contract.py", "core/scheduler/__init__.py",
    "core/batching/__init__.py", "core/batching/streams.py", "core/graph/__init__.py",
} | {"models/cosyvoice2/" + x + ".py" for x in
     ("__init__ adapter campplus decode_graph encoder_graph engine flow flow_graph flow_prefix frontend hift inventory layers "
      "limits llm onset quantization reading requests speech_tokenizer stream_text text tuning voice_pack weights").split()}
# Keep the CANN graph compiler prerequisites from the common ARM64 environment.
BASE = set("""torch torch-npu numpy safetensors tokenizers pyyaml
              flatbuffers packaging protobuf sympy scipy decorator cloudpickle ml-dtypes
              psutil attrs absl-py einops six""".split())
EXTRA = set("""cffi coloredlogs humanfriendly inflect more-itertools onnxruntime pycparser
               soundfile torchaudio typeguard""".split())
SUPPORT = ("verify.py", "deploy.sh", "entrypoint.sh", "Dockerfile", "README.md", ".dockerignore")
LICENSES = ("Apache-2.0.txt", "Matcha-MIT.txt", "CosyVoice-NOTICE.md")


def rows(pins):
    return "".join(f"{pin}  {name}\n" for name, pin in sorted(pins.items())).encode("ascii")


def read(path):
    require(path.is_file() and path.resolve(strict=True) == path
            and path.stat().st_size <= 8 * 1024**2, "invalid source: " + path.name)
    return path.read_bytes()


def sources(root, pins):
    layout = read_layout(root / "deployment/layout.json")
    names = FIXED | {k for k in layout if re.fullmatch(
        r"(?:(?:core/(?:[a-z][a-z0-9_]*/)*|models/cosyvoice2/)(?:__init__|[a-z][a-z0-9_]*)"
        r"|evaluation/tts_[a-z0-9_]+)\.py", k)}
    require(MINIMUM <= names, "incomplete TTS layout")
    require(names == pins.keys(), "TTS layout and source inventory differ")
    result = {}
    for name in sorted(names):
        require(layout.get(name) == name and name in pins, "unregistered module: " + name)
        data = read(root / name)
        require(hashlib.sha256(data).hexdigest() == pins[name], "source mismatch: " + name)
        result["app/" + name] = data
    return result


def wheel(filename):
    require(filename.endswith(".whl") and filename.count("-") == 4, "invalid wheel name")
    name, version, python, abi, platform = filename[:-4].split("-")
    require(re.fullmatch(r"[a-zA-Z0-9_]+", name) and re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", version),
            "unexpected distribution")
    require((python == abi == "cp311")
            or (abi == "abi3" and re.fullmatch(r"cp3(?:[6-9]|1[01])", python))
            or (abi == "none" and python in ("py3", "py2.py3")), "wrong Python ABI")
    require((platform == "any" and abi == "none")
            or all(re.fullmatch(r"manylinux(?:2014|_2_(?:1[7-9]|2[0-9]|3[0-5]))_aarch64", p)
                   for p in platform.split(".")), "wrong target platform")
    return name.lower().replace("_", "-"), version


def dependencies():
    info = json.loads(read(IMAGE / "dependencies.json"))
    versions = set(line.lower() for line in read(IMAGE / "wheels.in").decode().splitlines()
                   if line and not line.startswith("#"))
    common = set(read(IMAGE / "requirements.lock").decode().splitlines())
    pins, todo, done = listing(HERE / "extra-wheels.sha256"), list(BASE), set()
    require({wheel(k)[0] for k in pins} == EXTRA and len(pins) == len(EXTRA), "invalid TTS wheel lock")
    while todo:
        name = todo.pop()
        if name in done:
            continue
        d = info[name]
        filename, pin = d["filename"], d["sha256"]
        spec = name + "==" + d["version"]
        require(wheel(filename) == (name, d["version"]) and spec in versions
                and f"{spec} --hash=sha256:{pin}" in common and filename not in pins,
                "common wheel lock mismatch: " + name)
        pins[filename] = pin
        done.add(name)
        for requirement in d["requires"]:
            todo.append(re.match(r"[\w.-]+", requirement)[0].lower().replace("_", "-"))
    return pins


def requirements(pins):
    lines = []
    for filename, pin in pins.items():
        name, version = wheel(filename)
        lines.append(f"{name}=={version} --hash=sha256:{pin}\n")
    return "".join(sorted(lines)).encode("ascii")


def download(filename, pin, dst):
    name, version = wheel(filename)
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=45) as r:
        release = json.load(r)
    candidates = [item for item in release["urls"] if item["filename"] == filename
                  and item["digests"]["sha256"] == pin and not item["yanked"]]
    require(len(candidates) == 1, "locked wheel unavailable: " + name)
    url = candidates[0]["url"]
    require(urlsplit(url).scheme == "https" and urlsplit(url).netloc == "files.pythonhosted.org",
            "unexpected wheel host")
    with urllib.request.urlopen(url, timeout=90) as r, dst.open("xb") as out:
        shutil.copyfileobj(r, out, 1024 * 1024)


def materialize(folder, pins, caches, fetch):
    folder.mkdir()

    def copy(filename):
        target, pin = folder / filename, pins[filename]
        for cache in caches:
            source = cache / filename
            if source.exists() or source.is_symlink():
                require(source.is_file() and not source.is_symlink(), "invalid wheel source")
                with source.open("rb") as f, target.open("xb") as out:
                    shutil.copyfileobj(f, out, 1024 * 1024)
                break
        else:
            require(fetch, "missing wheel: " + filename)
            download(filename, pin, target)
        require(digest(target) == pin, "wheel mismatch: " + filename)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(copy, sorted(pins)))


def build(output, caches=(), fetch=False):
    require(not output.exists() and not output.is_symlink(), "output must be new")
    target = output.resolve()
    require(not target.is_relative_to(ROOT), "export outside the checkout")
    runtime = sources(ROOT, manifest())
    wheels = dependencies()
    base = json.loads(read(IMAGE / "cann-arm64.json"))
    payload = {name: read(HERE / name) for name in SUPPORT}
    image = "FROM swr.cn-south-1.myhuaweicloud.com/ascendhub/cann@" + base["ref"] + " AS cann"
    require(payload["Dockerfile"].splitlines()[0] == image.encode(), "wrong CANN base")
    for name in LICENSES:
        payload["licenses/" + name] = read(ROOT / "licenses" / name)
    payload.update(runtime)
    payload["requirements.lock"] = requirements(wheels)
    wheel_pins = {"wheels/" + name: pin for name, pin in wheels.items()}
    payload["wheels.sha256"] = rows(wheel_pins)
    payload["runtime.sha256"] = rows({k: hashlib.sha256(payload[k]).hexdigest()
                                      for k in {*runtime, "entrypoint.sh"}})
    sums = {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()}
    if caches or fetch:
        sums.update(wheel_pins)
    payload["SHA256SUMS"] = rows(sums)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        folder = Path(temp) / "release"
        folder.mkdir(mode=0o700)
        for name, data in payload.items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if caches or fetch:
            materialize(folder / "wheels", wheels, caches, fetch)
        identity = verify(folder, wheels=bool(caches or fetch))
        require(not target.exists() and not target.is_symlink(), "output already exists")
        folder.rename(target)
    return identity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory outside the source tree")
    parser.add_argument("--wheelhouse", action="append", type=Path, default=[], help="local wheel directory")
    parser.add_argument("--download", action="store_true", help="fetch missing pinned wheels from PyPI")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        print(build(args.output, args.wheelhouse, args.download))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc) if isinstance(exc, ValueError) else "unavailable local or PyPI input")
