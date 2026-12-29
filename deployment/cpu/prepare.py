"""Create a minimal offline SDK build context for Linux x86-64 CPython 3.12."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INDEX = {"torch": "https://download.pytorch.org/whl/cpu", "pypi": "https://pypi.org/simple"}
LOCKS = {"whisper": "whisper", "cosyvoice2": "cosyvoice2",
         "parakeet": "parakeet", "nemotron": "parakeet", "canary": "parakeet"}


def require(condition, why):
    if not condition:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def requirements(family):
    require(family in LOCKS, "unknown family")
    rows = {}
    for line in (HERE / (LOCKS[family] + ".lock")).read_text("ascii").splitlines():
        item = re.fullmatch(r"([a-z0-9-]+)==([0-9.]+(?:\+cpu)?) --hash=sha256:([a-f0-9]{64})", line)
        require(item is not None, "incorrect dependency pin")
        name, version, pin = item.groups()
        require(name not in rows and name != "ascendvox", "duplicate or untrusted SDK pin")
        rows[name] = (version, pin)
    require("torch" in rows and rows["torch"][0].endswith("+cpu"), "CPU PyTorch required")
    return rows


def line(name, version, pin):
    return f"{name}=={version} --hash=sha256:{pin}\n"


def download(rows, target):
    require(sys.platform == "linux" and platform.machine() == "x86_64" and sys.version_info[:2] == (3, 12),
            "download on Linux x86-64 with CPython 3.12 or supply a wheelhouse")
    target.mkdir()
    for source, index in INDEX.items():
        selected = sorted(name for name in rows if (name in {"torch", "torchaudio"}) == (source == "torch"))
        path = target.parent / (source + ".lock")
        path.write_text("".join(line(name, *rows[name]) for name in selected), encoding="ascii")
        subprocess.run([sys.executable, "-I", "-m", "pip", "--isolated", "download", "--no-deps",
                        "--disable-pip-version-check", "--only-binary=:all:", "--index-url", index,
                        "--require-hashes", "--dest", str(target), "-r", str(path)], check=True, stdout=sys.stderr)


def copy_verified(src, folder, pin):
    require(src.is_file() and src.resolve(strict=True) == src, "not a regular local wheel: " + src.name)
    dest = folder / src.name
    require(not dest.exists(), "duplicate wheel: " + src.name)
    shutil.copyfile(src, dest)
    require(digest(dest) == pin, "unexpected wheel digest: " + src.name)


def check_family(wheel, family, version):
    """Avoid downloading dependencies for the wrong model bundle or a bare core."""
    marker = "ascendvox/_build.json"
    try:
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
            require(names.count(marker) == 1 and archive.getinfo(marker).file_size <= 1024**2,
                    "expected one SDK build record")
            build = json.loads(archive.read(marker))
            require(isinstance(build, dict) and build.get("schema") in (1, 2) and build.get("version") == version
                    and isinstance(build.get("bundled"), list) and family in build["bundled"]
                    and names.count(f"ascendvox/_providers/{family}.json") == 1
                    and names.count(f"ascendvox/_{family}.py") == 1, "wheel does not bundle " + family)
    except zipfile.BadZipFile as exc:
        raise ValueError("invalid SDK wheel") from exc


def prepare(family, sdk, pin, output, wheelhouse=None):
    rows = requirements(family)
    sdk = sdk.absolute()
    item = re.fullmatch(r"ascendvox-(\d+\.\d+\.\d+(?:\.dev\d+)?\+[a-z0-9]+(?:\.[a-z0-9]+)*)-py3-none-any\.whl",
                        sdk.name)
    require(item and re.fullmatch("[0-9a-f]{64}", pin), "provide a pinned AscendVox wheel")
    output = output.absolute()
    require(not output.exists() and not output.is_symlink()
            and output.parent.resolve(strict=True) == output.parent and ".." not in output.parts
            and not output.is_relative_to(ROOT), "choose a new output directory outside the source tree")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)
        context = path / "context"
        wheels = context / "wheels"
        wheels.mkdir(parents=True)
        package = context / "sdk"
        package.mkdir()
        copy_verified(sdk, package, pin)
        check_family(package / sdk.name, family, item[1])
        if wheelhouse is None:
            wheelhouse = path / "downloads"
            download(rows, wheelhouse)
        else:
            wheelhouse = wheelhouse.absolute()
        # Iterate a dedicated wheelhouse, select only exact names, versions
        # and pinned bytes. Ignore unlisted wheels and all other user files.
        for name, (version, expected) in sorted(rows.items()):
            prefix = name.replace("-", "_") + "-" + version + "-"
            matches = list(wheelhouse.glob(prefix + "*.whl"))
            require(len(matches) == 1, "need exactly one wheel for " + name)
            copy_verified(matches[0], wheels, expected)
        contents = "".join(line(name, *rows[name]) for name in sorted(rows))
        (wheels / "requirements.lock").write_text(contents, encoding="ascii")
        (package / "requirements.lock").write_text(line(f"ascendvox[{family}]", item[1], pin), encoding="ascii")
        (package / "family").write_text(family + "\n", encoding="ascii")
        shutil.copyfile(HERE / "Dockerfile", context / "Dockerfile")
        require(not output.exists() and not output.is_symlink(), "output already exists")
        context.rename(output)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("family", choices=sorted(LOCKS))
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wheelhouse", type=Path)
    source.add_argument("--download", action="store_true", help="fetch locked public wheels with pip")
    args = parser.parse_args()
    try:
        count = prepare(args.family, args.sdk, args.sha256, args.output, args.wheelhouse)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(f"Prepared a CPU build context with {count} checked dependencies and the verified SDK")
