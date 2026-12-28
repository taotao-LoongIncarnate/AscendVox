"""Build or run an offline update for pinned, uncompressed release tarballs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
from zipfile import BadZipFile, ZipFile, ZipInfo, ZIP_DEFLATED


def _copy(stream, count, write):
    while count:
        data = stream.read(min(count, 1 << 20))
        if not data:
            raise ValueError("truncated update or source archive")
        write(data)
        count -= len(data)


def _digest(stream):
    digest = sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def _index(path):
    # Index only the release builder's tarballs. Recipients never parse or extract the source.
    archive = sha256()
    spans = []
    with path.open("rb") as data, tarfile.open(path, "r:") as members:
        for entry in members:
            if not entry.isfile() or entry.size < 8192:
                continue
            if entry.issparse() or entry.offset_data < data.tell():
                raise ValueError("use a regular release tar without sparse files")
            _copy(data, entry.offset_data - data.tell(), archive.update)
            member = sha256()

            def hash_both(block):
                archive.update(block)
                member.update(block)

            _copy(data, entry.size, hash_both)
            spans.append((entry.offset_data, entry.size, member.digest()))
        _copy(data, path.stat().st_size - data.tell(), archive.update)
    return archive.hexdigest(), spans


def _entry(name):
    info = ZipInfo(name)
    info.compress_type = ZIP_DEFLATED
    return info


def _plan(out, index, source, target):
    old, previous = _index(source)
    new, updated = _index(target)
    by_hash = {(size, key): offset for offset, size, key in previous}
    spans = [(pos, by_hash[size, key], size) for pos, size, key in updated if (size, key) in by_hash]
    if old == new or not spans:
        raise ValueError("expected two different releases with shared files")
    name = f"delta/{index}"
    size = target.stat().st_size
    with target.open("rb") as data, out.open(_entry(name), "w", force_zip64=True) as payload:
        for pos, _, length in spans:
            _copy(data, pos - data.tell(), payload.write)
            data.seek(length, os.SEEK_CUR)
        _copy(data, size - data.tell(), payload.write)
    return old, dict(payload=name, source=source.name, target=target.name, sha256=new,
                     spans=spans, size=size)


def _publish(path, produce):
    # Never replace a prior download or expose a partial archive.
    with tempfile.NamedTemporaryFile(dir=path.parent) as temporary:
        result = produce(temporary)
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, path)
        return result


def build(pairs, output):
    def write(file):
        plans = {}
        with ZipFile(file, "w") as out:
            out.writestr(_entry("__main__.py"), Path(__file__).read_bytes())
            for index, (source, target) in enumerate(pairs):
                old, recipe = _plan(out, index, source, target)
                if old in plans:
                    raise ValueError("duplicate base release")
                plans[old] = recipe
            out.writestr(_entry("releases.json"), json.dumps(plans, sort_keys=True))
        file.seek(0)
        return _digest(file)
    return _publish(output, write)


def apply(bundle, base, output=None, check=False):
    with ZipFile(bundle) as archive, base.open("rb") as source:
        plans = json.loads(archive.read("releases.json"))
        plan = plans.get(_digest(source))
        if plan is None:
            raise ValueError("unrecognised source, use the original " +
                             " or ".join(p["source"] for p in plans.values()))
        destination = output or base.with_name(plan["target"])
        if not check and (destination.exists() or destination.is_symlink()):
            raise ValueError("choose an unused output path with --output")

        def restore(stream):
            digest = sha256()

            def write(block):
                digest.update(block)
                if stream is not None:
                    stream.write(block)

            cursor = 0
            with archive.open(plan["payload"]) as patch:
                for pos, start, length in plan["spans"]:
                    _copy(patch, pos - cursor, write)
                    source.seek(start)
                    _copy(source, length, write)
                    cursor = pos + length
                _copy(patch, plan["size"] - cursor, write)
                if patch.read(1) or digest.hexdigest() != plan["sha256"]:
                    raise ValueError("reconstructed release checksum mismatch")
            return digest.hexdigest()

        return (restore(None), plan["target"]) if check else (_publish(destination, restore), destination)


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    building = Path(__file__).name != "__main__.py"
    if building:
        ap.add_argument("--pair", type=Path, nargs=2, action="append", required=True, metavar=("OLD", "NEW"))
        ap.add_argument("--output", type=Path, required=True, help="new .pyz to ship with a trusted SHA-256")
    else:
        ap.add_argument("source", type=Path, help="original downloaded tar file")
        mode = ap.add_mutually_exclusive_group()
        mode.add_argument("--output", type=Path, help="new file (default: release name beside source)")
        mode.add_argument("--check", action="store_true", help="verify reconstruction without saving the tar")
    args = ap.parse_args()
    try:
        if building:
            print(build(args.pair, args.output), args.output, sep="  ")
        else:
            print(*apply(sys.argv[0], args.source, args.output, args.check), sep="  ")
    except (BadZipFile, OSError, tarfile.TarError, ValueError) as error:
        ap.error(str(error))


if __name__ == "__main__":
    main()
