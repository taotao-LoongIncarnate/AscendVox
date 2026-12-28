"""Build deterministic ARM64 tar layers. No target wheel is installed or imported."""
import gzip
from hashlib import sha256
import io
from pathlib import PurePosixPath
import tarfile

from deployment.cosyvoice2 import package
from deployment.cosyvoice2.arm_wheels import SITE, wheel_files
from deployment.cosyvoice2.verify import digest, listing, require

ROOT = "opt/ascendvox/"
MEDIA = "application/vnd.oci.image."


def add(archive, name, data, execute=False):
    rel = PurePosixPath(name)
    require(rel.parts and rel.as_posix() == name and not rel.is_absolute()
            and ".." not in rel.parts and "\\" not in name and "\0" not in name, "unsafe layer path")
    member = tarfile.TarInfo(name)
    member.size = len(data)
    member.mode = 0o755 if execute else 0o644
    archive.addfile(member, io.BytesIO(data))


def check_requirements(folder):
    # Use the same CPython and aarch64 marker evaluation as the shared image builder.
    from deployment.image.dependencies import Requirement, canonicalize_name, metadata
    expected = package.dependencies()
    require(listing(folder / "wheels.sha256") == {"wheels/" + k: v for k, v in expected.items()}
            and (folder / "requirements.lock").read_bytes() == package.requirements(expected),
            "unrecognized ARM64 wheel lock")
    table = dict(metadata(folder / "wheels" / k) for k in sorted(expected))
    require(len(table) == len(expected), "duplicate distribution")
    for name, info in table.items():
        require(info["sha256"] == expected[info["filename"]], "wheel digest mismatch")
        for requirement in info["requires"]:
            dep = Requirement(requirement)
            actual = table[canonicalize_name(dep.name)]["version"]
            require(dep.specifier.contains(actual), "unresolved wheel dependency: " + name)
    return sorted(expected)


def dependencies(archive, folder):
    require(__debug__, "use Python with assertions enabled")
    names = check_requirements(folder)
    used, binaries = set(), 0
    for name in names:
        for key, data, elf, execute in wheel_files(folder / "wheels" / name, used):
            add(archive, key, data, execute)
            binaries += elf
    for name in ("requirements.lock", "wheels.sha256"):
        add(archive, ROOT + name, (folder / name).read_bytes())
    return {"wheels": len(names), "files": len(used) + 2, "aarch64_elf": binaries}


def application(archive, folder):
    runtime = listing(folder / "runtime.sha256")
    require({"entrypoint.sh", "app/sdk/cosyvoice2.py"} <= runtime.keys(), "missing entry point")
    files = sorted(runtime) + ["runtime.sha256"] + ["licenses/" + n for n in package.LICENSES]
    for name in files:
        require(name not in runtime or name in {"entrypoint.sh", "app/tools/cv2_studio.html"}
                or (name.startswith("app/") and name.endswith(".py")), "unexpected runtime member")
        data = package.read(folder / name)
        require(name not in runtime or sha256(data).hexdigest() == runtime[name], "runtime mismatch")
        add(archive, ROOT + name, data, name == "entrypoint.sh")
    return {"files": len(files), "runtime_sha256": digest(folder / "runtime.sha256")}


def layer(destination, source, writer):
    with destination.open("xb") as raw, \
            gzip.GzipFile(fileobj=raw, mode="wb", filename="", compresslevel=2, mtime=0) as encoded, \
            tarfile.open(fileobj=encoded, mode="w|", bufsize=128 << 10) as archive:
        metrics = writer(archive, source)
    with gzip.open(destination) as plain:
        diff = sha256()
        for chunk in iter(lambda: plain.read(1 << 20), b""):
            diff.update(chunk)
    return {"mediaType": MEDIA + "layer.v1.tar+gzip", "size": destination.stat().st_size,
            "digest": "sha256:" + digest(destination)}, "sha256:" + diff.hexdigest(), metrics
