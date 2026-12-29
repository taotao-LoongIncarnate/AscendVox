"""Print hash-locked SDK requirements or audit an offline target wheelhouse.

No driver, framework or model imports. Wheel METADATA is evaluated for the
target, so cross-checking ARM on an x86 host does not pull in CUDA packages.
"""
import argparse
from email.parser import BytesParser
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.sdk_manifest import descriptor, extras, local, require, selection, unique

# Toolkit Python support used by CANN 8.5.1. Install into the private Python
# environment before activating the vendor's additional Python search paths.
CANN = set("""flatbuffers packaging protobuf sympy scipy decorator cloudpickle ml-dtypes
              psutil attrs absl-py einops six tornado""".split())
TARGETS = {"cpu": ("x86_64", "3.12"), "ascend": ("aarch64", "3.11")}


def normalized(spec):
    name = re.match(r"[A-Za-z0-9_.-]+", spec)
    require(name is not None, "invalid distribution")
    return re.sub("[-_.]+", "-", name[0]).lower()


def profile(family, target):
    _, spec = descriptor(ROOT, family)
    values = extras({family: spec}, family)
    require(target in values, "missing stack for " + family)
    return values[target]


def arm_pins(family):
    """Reuse the reviewed ARM image lock and only the extensions this model needs."""
    data = json.loads(local(ROOT, "deployment/image/dependencies.json").read_bytes(), object_pairs_hook=unique)
    common = set(local(ROOT, "deployment/image/requirements.lock").read_text().splitlines())
    roots = {normalized(dep) for dep in profile(family, "ascend")}
    files = ["arm64/toolkit.sha256"]
    if "sentencepiece" in roots:
        files.append("arm64/speech.sha256")
    if "torchaudio" in roots:
        files.append("cosyvoice2/extra-wheels.sha256")
    pins = {}
    for path in files:
        for line in local(ROOT, "deployment/" + path).read_text().splitlines():
            match = re.fullmatch(r"([a-f0-9]{64})  ([\w.]+)-([0-9.]+)-[\w.]+-[\w.]+-[\w.]+\.whl", line)
            require(match is not None, "invalid ARM wheel pin")
            digest, name, version = match.groups()
            key = normalized(name)
            require(key not in pins and key not in data, "duplicate ARM wheel pin")
            pins[key] = (version, digest)
    todo = list(roots | CANN)
    while todo:
        key = todo.pop()
        if key in pins:
            continue
        item = data[key]
        version, digest = item["version"], item["sha256"]
        require(f"{key}=={version} --hash=sha256:{digest}" in common, "image lock drift: " + key)
        pins[key] = (version, digest)
        todo.extend(normalized(dep) for dep in item["requires"])
    return pins


def pins_for(families, target):
    result = {}
    for family in families:
        if target == "cpu":
            from deployment.cpu.prepare import requirements
            pins = requirements(family)
        else:
            require(target == "ascend", "unsupported target")
            pins = arm_pins(family)
        for name, pin in pins.items():
            require(result.setdefault(name, pin) == pin, f"conflicting {name} pins, use separate environments")
        for spec in profile(family, target):
            name = normalized(spec)
            require(name in pins and "==" in spec and spec.split("==")[1] == pins[name][0].split("+")[0],
                    f"{family} profile disagrees with lock: {spec}")
    return result


def lock(pins):
    return "".join(f"{name}=={version} --hash=sha256:{digest}\n"
                   for name, (version, digest) in sorted(pins.items()))


def audit(folder, target, pins):
    """Check exact wheel bytes, ELF header, Python ABI and transitive dependency closure."""
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.tags import compatible_tags, cpython_tags
    from packaging.utils import parse_wheel_filename

    arch, py = TARGETS[target]
    # Both supported profiles use a glibc >= 2.28 baseline.
    platforms = [f"manylinux_2_{n}_{arch}" for n in range(28, 16, -1)] + ["manylinux2014_" + arch]
    version = tuple(map(int, py.split(".")))
    cp = "cp" + py.replace(".", "")
    tags = set(cpython_tags(version, [cp], platforms)) | set(compatible_tags(version, cp, platforms))
    env = dict(default_environment(), platform_machine=arch, platform_system="Linux", sys_platform="linux",
               implementation_name="cpython", platform_python_implementation="CPython", os_name="posix",
               python_version=py, python_full_version=py + ".0", implementation_version=py + ".0", extra="")
    observed, binaries = set(), 0
    for path in sorted(folder.glob("*.whl")):
        name, ver, _, actual_tags = parse_wheel_filename(path.name)
        if name not in pins:
            continue
        require(path.is_file() and not path.is_symlink() and name not in observed, "ambiguous wheel: " + name)
        require(str(ver) == pins[name][0] and tags & actual_tags, "wrong ABI or version: " + name)
        with path.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == pins[name][1], "wrong hash: " + name)
        observed.add(name)
        with zipfile.ZipFile(path) as wheel:
            meta, = [f for f in wheel.namelist() if f.count("/") == 1 and f.endswith(".dist-info/METADATA")]
            fields = BytesParser().parsebytes(wheel.read(meta))
            require(normalized(fields["Name"]) == name and fields["Version"] == str(ver), "wrong metadata: " + name)
            require(env["python_full_version"] in SpecifierSet(fields.get("Requires-Python", "")),
                    "unsupported Python version: " + name)
            for row in fields.get_all("Requires-Dist", []):
                req = Requirement(row)
                if req.marker and not req.marker.evaluate(env):
                    continue
                dep = normalized(req.name)
                require(not req.url and not req.extras and dep in pins and pins[dep][0] in req.specifier,
                        f"missing or incompatible dependency of {name}: {row}")
            for item in wheel.infolist():
                if item.is_dir() or item.file_size < 20:
                    continue
                with wheel.open(item) as stream:
                    header = stream.read(20)
                if header.startswith(b"\x7fELF"):
                    expected = 183 if arch == "aarch64" else 62
                    require(header[4:6] == b"\x02\x01" and int.from_bytes(header[18:20], "little") == expected,
                            f"wrong ELF architecture: {name}")
                    binaries += 1
    require(observed == pins.keys(), "missing wheels: " + ", ".join(sorted(pins.keys() - observed)))
    return dict(architecture=arch, python=py, wheels=len(observed), elf=binaries, dependencies="resolved")


def download(folder, target, pins):
    """Prepare a new, verified wheelhouse. No builds or execution of target packages."""
    require(not folder.exists() and not folder.is_symlink(), "select a new wheelhouse")
    folder = folder.resolve()
    require(not folder.is_relative_to(ROOT), "keep dependencies outside the checkout")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as name:
        dest = Path(name) / "wheels"
        if target == "cpu":
            from deployment.cpu.prepare import download as cpu_wheels
            cpu_wheels(pins, dest)
        else:
            deps = dest.parent / "requirements.lock"
            deps.write_text(lock(pins), encoding="ascii")
            tags = [f"manylinux_2_{n}_aarch64" for n in range(28, 16, -1)] + ["manylinux2014_aarch64"]
            subprocess.run([sys.executable, "-Im", "pip", "--isolated", "--disable-pip-version-check",
                            "download", "--index-url", "https://pypi.org/simple", "--only-binary=:all:",
                            "--no-deps", "--require-hashes", "--implementation", "cp", "--python-version", "3.11",
                            "--abi", "cp311", "--abi", "abi3", "--abi", "none",
                            *(v for tag in tags for v in ("--platform", tag)),
                            "--dest", dest, "-r", deps], check=True, stdout=sys.stderr)
        result = audit(dest, target, pins)
        dest.rename(folder)
        return result


def host(target, pins):
    arch, py = TARGETS[target]
    require(sys.platform == "linux" and platform.machine() == arch and platform.python_version_tuple()[:2]
            == tuple(py.split(".")) and sys.implementation.name == "cpython", f"requires Linux {arch}, CPython {py}")
    require(sys.prefix != sys.base_prefix, "use a dedicated virtual environment")
    errors = []
    for name, (version, _) in sorted(pins.items()):
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = "missing"
        if installed != version:
            errors.append(f"{name}: {installed}, need {version}")
    require(not errors, "stack drift\n" + "\n".join(errors))
    return dict(architecture=arch, python=py, versions_checked=len(pins), device_verified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("models", help="one model or a comma-separated list with a compatible stack")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", type=Path, help="verify offline wheels, requires packaging")
    mode.add_argument("--download", type=Path, help="fetch and audit locked wheels in a new external directory")
    mode.add_argument("--host", action="store_true", help="check versions in a dedicated target venv")
    args = parser.parse_args()
    try:
        names = selection({}, {"models": args.models})["models"]
        pins = pins_for(names, args.target)
        if args.host:
            print(json.dumps(host(args.target, pins), sort_keys=True))
        elif args.download:
            print(json.dumps(download(args.download, args.target, pins), sort_keys=True))
        elif args.audit:
            print(json.dumps(audit(args.audit, args.target, pins), sort_keys=True))
        else:
            print(lock(pins), end="")
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
