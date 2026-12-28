"""Read the locked ARM64 inference wheels identically on a native host and in OCI layers."""
import base64
import csv
from hashlib import sha256
import io
from pathlib import PurePosixPath
import stat
import zipfile

SITE = "opt/ascendvox/site/"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def wheel_files(wheel, used, *, prefix=SITE):
    """Validate RECORD, reject links, check ELF ABI and apply the wheel data scheme."""
    with zipfile.ZipFile(wheel) as src:
        records = [n for n in src.namelist() if n.endswith(".dist-info/RECORD")]
        require(len(records) == 1, "invalid wheel RECORD")
        record = records[0]
        table = list(csv.reader(io.StringIO(src.read(record).decode("utf-8"))))
        notes = {path: (pin, size) for path, pin, size in table}
        require(len(notes) == len(table) and notes.get(record) == ("", ""), "duplicate wheel record")
        for item in sorted(src.infolist(), key=lambda x: x.filename):
            if item.is_dir():
                continue
            key = item.filename
            mode = item.external_attr >> 16
            require(key in notes and not stat.S_ISLNK(mode) and item.file_size < 1 << 30,
                    "unregistered, linked or oversized wheel member")
            pin, length = notes.pop(key)
            data = src.read(item)
            if key != record:
                actual = base64.urlsafe_b64encode(sha256(data).digest()).rstrip(b"=").decode("ascii")
                require(pin == "sha256=" + actual and length == str(len(data)), "wheel RECORD mismatch")
            elf = data.startswith(b"\x7fELF")
            if elf:
                require(data[4:6] == b"\x02\x01" and data[18:20] == b"\xb7\0", "expected AArch64 ELF")
            if key.split("/", 1)[0].endswith(".data"):
                destination = key.split("/", 1)[1]
                require(destination.startswith("data/share/"), "unsupported wheel install scheme")
                key = destination[5:]
            rel = PurePosixPath(key)
            require(rel.parts and rel.as_posix() == key and not rel.is_absolute() and
                    ".." not in rel.parts and "\\" not in key and "\0" not in key, "unsafe wheel path")
            name = prefix + key
            require(name not in used, "wheel path collision")
            used.add(name)
            yield name, data, elf, bool(mode & 0o111) or elf
        require(not notes, "missing wheel members")


def install(source, target):
    """Populate one new private import tree. The launcher already verified the wheel lock."""
    target.mkdir(mode=0o700)
    used = set()
    wheels = sorted(source.glob("*.whl"))
    require(wheels, "missing dependency wheels")
    for wheel in wheels:
        for name, data, _, execute in wheel_files(wheel, used, prefix=""):
            path = target / name
            path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
            with path.open("xb") as stream:
                stream.write(data)
            path.chmod(0o700 if execute else 0o600)
