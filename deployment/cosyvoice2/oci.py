"""Assemble a Docker-loadable OCI image without a daemon or ARM64 execution."""
import argparse
import copy
import gzip
from hashlib import sha256
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from deployment.cosyvoice2 import oci_base as cann, oci_layers as layers, package
from deployment.cosyvoice2.verify import ARCHIVE, digest, require, verify

OCI = layers.MEDIA
ENTRY = ["/bin/bash", "/opt/ascendvox/entrypoint.sh"]
FORMAT = {"imageLayoutVersion": "1.0.0"}
TARGET = {"architecture": "arm64", "os": "linux"}


def raw(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def descriptor(data, kind):
    return {"size": len(data), "mediaType": OCI + kind, "digest": "sha256:" + sha256(data).hexdigest()}


def base_layers():
    return [dict(d, mediaType=OCI + "layer.v1.tar+gzip") for d in cann.BASE["layers"]]


def configure(original, release, diffs):
    obj = copy.deepcopy(original)
    obj.pop("created", None)
    obj["rootfs"]["diff_ids"].extend(diffs)
    obj["history"].extend({"created_by": "AscendVox CosyVoice 2 " + name}
                          for name in ("ARM64 wheels", "application"))
    config = obj["config"]
    env = dict(item.split("=", 1) for item in config["Env"])
    env.update(LANG="C.UTF-8", PYTHONUTF8="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    config.update(Env=[f"{k}={v}" for k, v in env.items()], Entrypoint=ENTRY, Cmd=["--help"],
                  WorkingDir="/" + layers.ROOT.rstrip("/"), StopSignal="SIGTERM",
                  Labels={"org.opencontainers.image.title": "AscendVox CosyVoice 2",
                          "org.opencontainers.image.base.digest": cann.REF,
                          "io.ascendvox.release": release})
    return obj


def write_tail(path, base, release, additions):
    """Emit everything after CANN as a separate tar. The CANN prefix has no end blocks."""
    tag = "ascendvox-cv2:" + release
    with tarfile.open(path, "x:", format=tarfile.USTAR_FORMAT) as archive:
        refs, diffs = base_layers(), []
        for file, (reference, diff, _) in additions:
            item = tarfile.TarInfo(cann.blob(reference["digest"]))
            item.size = reference["size"]
            with file.open("rb") as stream:
                archive.addfile(item, stream)
            refs.append(reference)
            diffs.append(diff)
        encoded = raw(configure(base, release, diffs))
        config = descriptor(encoded, "config.v1+json")
        layers.add(archive, cann.blob(config["digest"]), encoded)
        manifest = raw({"schemaVersion": 2, "config": config, "layers": refs,
                        "mediaType": OCI + "manifest.v1+json"})
        image = descriptor(manifest, "manifest.v1+json")
        layers.add(archive, cann.blob(image["digest"]), manifest)
        image.update(platform=TARGET, annotations={"org.opencontainers.image.ref.name": tag,
                                                   "io.containerd.image.name": "docker.io/library/" + tag})
        layers.add(archive, "oci-layout", raw(FORMAT))
        layers.add(archive, "index.json", raw({"schemaVersion": 2, "manifests": [image]}))
        layers.add(archive, "manifest.json", raw([{"Config": cann.blob(config["digest"]),
                                                  "RepoTags": [tag],
                                                  "Layers": [cann.blob(d["digest"]) for d in refs]}]))


class _Reader:
    def __init__(self, stream):
        self.stream, self.h = stream, sha256()

    def read(self, size):
        block = self.stream.read(size)
        self.h.update(block)
        return block


def validate(path):
    """Verify Docker and OCI views, compressed blobs and every uncompressed diff ID."""
    with tarfile.open(path, "r:") as image:
        names = image.getnames()
        require(len(set(names)) == len(names) and all(m.isfile() for m in image), "invalid image paths")

        def read_json(name, reference=None):
            require(image.getmember(name).size <= 4 << 20, "oversized image metadata")
            with image.extractfile(name) as f:
                data = f.read()
            if reference:
                require(len(data) == reference["size"]
                        and "sha256:" + sha256(data).hexdigest() == reference["digest"],
                        "invalid image metadata digest")
            return json.loads(data)

        require(read_json("oci-layout") == FORMAT, "invalid OCI layout")
        index = read_json("index.json")
        top, = index["manifests"]
        require(index["schemaVersion"] == 2 and top["platform"] == TARGET
                and top["mediaType"] == OCI + "manifest.v1+json", "invalid OCI index")
        manifest = read_json(cann.blob(top["digest"]), top)
        conf = manifest["config"]
        config = read_json(cann.blob(conf["digest"]), conf)
        refs = manifest["layers"]
        release = config["config"]["Labels"]["io.ascendvox.release"]
        tag = "ascendvox-cv2:" + release
        require(manifest["schemaVersion"] == 2 and manifest["mediaType"] == top["mediaType"]
                and conf["mediaType"] == OCI + "config.v1+json"
                and config["architecture"] == "arm64" and config["os"] == "linux"
                and config["config"]["Entrypoint"] == ENTRY
                and config["config"]["Labels"]["org.opencontainers.image.base.digest"] == cann.REF
                and top["annotations"]["org.opencontainers.image.ref.name"] == tag
                and refs[:-2] == base_layers() and len(refs) == len(config["rootfs"]["diff_ids"]),
                "unexpected image configuration")
        legacy = read_json("manifest.json")
        require(legacy == [{"Config": cann.blob(conf["digest"]), "RepoTags": [tag],
                            "Layers": [cann.blob(r["digest"]) for r in refs]}], "Docker manifest mismatch")
        expected = {"oci-layout", "index.json", "manifest.json", cann.blob(top["digest"]),
                    cann.blob(conf["digest"]), *legacy[0]["Layers"]}
        require(set(names) == expected, "unexpected archive contents")
        for ref, diff in zip(refs, config["rootfs"]["diff_ids"]):
            key = cann.blob(ref["digest"])
            require(ref["mediaType"] == OCI + "layer.v1.tar+gzip"
                    and image.getmember(key).size == ref["size"], "unexpected image layer")
            with image.extractfile(key) as compressed:
                reader = _Reader(compressed)
                actual = sha256()
                with gzip.GzipFile(fileobj=reader, mode="rb") as plain:
                    for block in iter(lambda: plain.read(1 << 20), b""):
                        actual.update(block)
                require("sha256:" + reader.h.hexdigest() == ref["digest"]
                        and "sha256:" + actual.hexdigest() == diff, "image layer checksum mismatch")
    return {"config": conf["digest"], "manifest": top["digest"], "tag": tag, "release": release,
            "base": cann.REF, "platform": "linux/arm64", "archive_sha256": digest(path),
            "archive_bytes": path.stat().st_size}


def prefix_length(path):
    """Check the exact immutable prefix before changing any suffix."""
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1, "bad base archive")
    with path.open("rb") as f:
        for desc in cann.BASE["layers"]:
            require(f.read(512) == cann.header(desc), "noncanonical base prefix")
            h, left = sha256(), desc["size"]
            while left:
                chunk = f.read(min(left, 1 << 20))
                require(chunk, "short base archive")
                h.update(chunk)
                left -= len(chunk)
            require("sha256:" + h.hexdigest() == desc["digest"], "base digest mismatch")
            pad = bytes(-desc["size"] % 512)
            require(f.read(len(pad)) == pad, "bad base padding")
        return f.tell()


def replace_tail(path, offset, tail):
    with path.open("r+b") as dst, tail.open("rb") as src:
        dst.seek(offset)
        shutil.copyfileobj(src, dst, 1 << 20)
        dst.truncate()
        dst.flush()
        os.fsync(dst.fileno())


def publish(work, source, tail, metrics, replacing):
    """Re-use a single large prefix. Keep the prior suffix until verification succeeds."""
    target = out = work / "image"
    offset = prefix_length(source)
    if not replacing:
        require(not target.exists() and not target.is_symlink(), "existing image directory")
        require(source.stat().st_size == offset + 1024, "unexpected base archive size")
    backup = work / "previous.tail"
    require(not backup.exists(), "unfinished export: preserve previous.tail before recovery")
    old = {}
    if replacing:
        old = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file() and p != source}
    with source.open("rb") as f, backup.open("xb") as dst:
        f.seek(offset)
        shutil.copyfileobj(f, dst, 1 << 20)
        dst.flush()
        os.fsync(dst.fileno())
    try:
        replace_tail(source, offset, tail)
        info = validate(source)
        info.update(metrics)
        if not replacing:
            out = Path(tempfile.mkdtemp(prefix=".image-", dir=work))
            (out / "licenses").mkdir()
        for name in ("verify.py", "deploy.sh", "README.md"):
            (out / name).write_bytes(package.read(package.HERE / name))
        for name in package.LICENSES:
            (out / "licenses" / name).write_bytes(package.read(package.ROOT / "licenses" / name))
        (out / "image.json").write_bytes(raw(info) + b"\n")
        pins = {name: digest(out / name) for name in
                ("deploy.sh", "verify.py", "README.md", "image.json", *("licenses/" + n for n in package.LICENSES))}
        pins[ARCHIVE] = info["archive_sha256"]
        (out / "SHA256SUMS").write_bytes(package.rows(pins))
        if not replacing:
            source.rename(out / ARCHIVE)
        identity = verify(out)
        if not replacing:
            require(not target.exists() and not target.is_symlink(), "output path changed")
            out.rename(target)
    except BaseException:
        if out != target:
            if not source.exists() and (out / ARCHIVE).is_file():
                (out / ARCHIVE).rename(source)
            if out.exists():
                shutil.rmtree(out)
        replace_tail(source, offset, backup)
        for name, data in old.items():
            (out / name).write_bytes(data)
        backup.unlink()
        raise
    backup.unlink()
    return identity


def build(work, folder, expected, replace=None, *, base_cache=None):
    require(not (replace and base_cache is not None), "replacement already has a verified CANN base")
    require(not folder.is_symlink() and not work.is_symlink(), "linked package or workspace")
    work, folder = work.resolve(), folder.resolve()
    require(not work.is_relative_to(package.ROOT) and not work.is_relative_to(folder),
            "use a dedicated external workspace")
    release = verify(folder, expected, wheels=True)
    if replace:
        verify(work / "image", replace, image_id=True)
        source = work / "image" / ARCHIVE
        base = cann.check_config(package.read(work / "cann.config"))
    else:
        require(not (work / "image").exists(), "use a new workspace or specify the prior release digest")
        base = cann.prepare(work, cache=base_cache)
        source = work / "base.tar"
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        scratch = Path(tmp)
        deps = scratch / "dependencies.gz"
        app = scratch / "app.gz"
        dependencies = layers.layer(deps, folder, layers.dependencies)
        runtime = layers.layer(app, folder, layers.application)
        require(verify(folder, expected, wheels=True) == release, "source release changed")
        tail = scratch / "tail.tar"
        write_tail(tail, base, release, [(deps, dependencies), (app, runtime)])
        return publish(work, source, tail, {"dependencies": dependencies[2], "application": runtime[2]},
                       replacing=bool(replace))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("build")
    create.add_argument("--work", type=Path, required=True)
    create.add_argument("--package", type=Path, required=True)
    create.add_argument("--expect", required=True, help="trusted ID of the complete wheel package")
    create.add_argument("--replace", help="replace the local scratch image with this exact release ID")
    create.add_argument("--base-cache", type=Path,
                        help="offline build from the verified CANN blob directory used by build_release.py")
    inspect = commands.add_parser("verify")
    inspect.add_argument("image", type=Path)
    inspect.add_argument("--expect", required=True, help="trusted ID of the prebuilt image directory")
    opts = parser.parse_args()
    try:
        if opts.command == "build":
            print(build(opts.work, opts.package, opts.expect, opts.replace, base_cache=opts.base_cache))
        else:
            expected = verify(opts.image, opts.expect, image_id=True)
            info = validate(opts.image / ARCHIVE)
            require(info["config"] == expected, "wrong image ID")
            print(expected)
    except (OSError, ValueError, KeyError, TypeError, AssertionError, ImportError,
            IncompleteRead, tarfile.TarError) as exc:
        parser.error(str(exc) if isinstance(exc, ValueError) else f"OCI error: {type(exc).__name__}")


if __name__ == "__main__":
    main()
