"""Prepare the optional four-port Direct kit offline, with independent state."""
import hashlib
import os
import runpy
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory


NAME = "AscendVox-Direct-2026.12.27-rc3"
INSTALLER = "5bbda0e79bdcecaa5c913552ce66c6835ea8329e3090cc07e9135ad8bedc9b3a"
UPDATE = "d1b9b4d5c07c40867f814e5f81a7054a4141fef337fb5c563b6a99792fbdfaf9"
BUILD = "direct-lab-05fa4798c5c7"
PINS = {
    "SHA256SUMS": "87ef43dfbb9174e9c6301e986aebfa2ed652383185d741c19af9446b0ed569dc",
    "start.sh": "ff2ca42738650bb8c588328d901bd072a8127d2f775dbb0ab3cb4d8a3c2cfdac",
    "avctl.py": "e3769aa618415f3f8a48d368baf766b099404a469ed1936bdcfd7ea37338c82f",
}
SELECT_UPDATE = "3a78bedcbcbf60314a7aaaa1ec4a184e3f45d9b4cb8ea4b5d6b0ecfb8a346325"
SELECT_BUILD = "direct-lab-39ba471786ff"
SELECT_PINS = {
    "SHA256SUMS": "712516aba275e6d3ef7230bdbc941767f4b9c7b7deae69213c10e8c7d767c8ab",
    "start.sh": PINS["start.sh"],
    "avctl.py": "09a66f8a75f377a6b8885cd29a4c29a8ccc31524a2a9eda212cf8b68be42b121",
}
CAPACITY_UPDATE = "6ef1091c28a4a07a34c18df2e00c4fc3ee70c74d5617a76beb5c615d96dd66b3"
CAPACITY_BUILD = "direct-lab-3104347af75c"
CAPACITY_PINS = {
    "SHA256SUMS": "333d5f222918a5100098fc5baf9f57b6fd941d16da79700fcef1e8fc7cb58b52",
    "start.sh": PINS["start.sh"],
    "avctl.py": "5a14f8af84b8cb2dcb5bce5337bb9b86b1bea731b2cb0f1d3c6236e2edc09f70",
}
TURBO_UPDATE = "44778c9e3edc475d661fbaaf50d726eef82c7e545a63c39e0c48cfe412137411"
TURBO_BUILD = "direct-lab-908055b26f3b"
TURBO_PINS = {
    "SHA256SUMS": "2a5ca065bf222a6c3a14427ab290275b269073128e547cc696a160f4c56de7b7",
    "start.sh": PINS["start.sh"],
    "avctl.py": "39b6db688cc2d441fdf854f7ed94b1d66b5c485081e8132d941a0dffcb25f55e",
}
PCM16_UPDATE = "9a0804a618d26ed3eb010e17acf8bdf886f2230b23344b74bb8c4111b1e93422"
PCM16_BUILD = "direct-lab-774d33b8697f"
PCM16_PINS = {
    "SHA256SUMS": "d8de7c2d1c0306b6de9ce94477ae72ce8904890969d7e597eab31af0114d39f2",
    "start.sh": PINS["start.sh"],
    "avctl.py": "d2164e3016c3eb0ee0889bfaef23710f02435d25cc2f2f3e8f8d29bc608030d3",
}

DISTIL_UPDATE = "4a306b887ff7945cc6527317fcfb730c0bb22e6afe3182eba6b96c7883d0d58a"
DISTIL_BUILD = "direct-lab-e68f93fa0345"
DISTIL_PINS = {
    "SHA256SUMS": "7b7a655b7e5833580c074f5336188c0c56c0f1830268b371d4c9b8468ba831dc",
    "start.sh": PINS["start.sh"],
    "avctl.py": "2658247412eb67381bfd7441239eb8bf44dc31e159e50fa0205008e5e6041bfb",
}

FAMILY_UPDATE = "cfcc8306fed058e09f6f31f11fa4834a37cf9b453eae225354610e74c26996be"
FAMILY_BUILD = "direct-lab-a40b69a38c51"
FAMILY_PINS = {
    "SHA256SUMS": "ddc65c794342d3c3c5b30a6de7df6f546510cb3ab7693b7eaee6ecbfd61da08b",
    "start.sh": PINS["start.sh"],
    "avctl.py": "b1434ef5e07d20714a1e97a580b1e8a6c39b63ea4d7d2da7d40068b83a9692db",
}

PINNED_UPDATE = "1063416f767abf9985ab05a1783f49da7ed0470ee173c3fe738ba7f86994815c"
PINNED_BUILD = "direct-lab-23f2b5bfa08a"
PINNED_PINS = {
    "SHA256SUMS": "cba8cf084539107fda6ae65ac784172a35874ab8095684a073419a0731d5128e",
    "start.sh": PINS["start.sh"],
    "avctl.py": "c42963743341fc0626f407893ea9e0ec3f7d85e659e131c7d0f63253fb256fe7",
}

QUEUE_UPDATE = "99db125926928621955f0b403f78a59cb34272ef3821f22e3c87128dead2e9cf"
QUEUE_BUILD = "direct-lab-edbef099276f"
QUEUE_PINS = {
    "SHA256SUMS": "9fc810133f1f44beceabbc819008f50be30021f97694d33a1161b7d5a38215af",
    "start.sh": PINS["start.sh"],
    "avctl.py": "da0cb7d1969952de6d72e018641416ed093cdd30316a4609e1c08f737ed20a44",
}

# One archive can support several graph choices. Build, launcher and control
# commands all use this table, including when two releases share a graph name.
KITS = {
    "queue": (QUEUE_BUILD, QUEUE_UPDATE, QUEUE_PINS),
    "pinned": (PINNED_BUILD, PINNED_UPDATE, PINNED_PINS),
    "distil": (DISTIL_BUILD, DISTIL_UPDATE, DISTIL_PINS),
    "wide": (BUILD, UPDATE, PINS),
    "select": (SELECT_BUILD, SELECT_UPDATE, SELECT_PINS),
    "capacity": (CAPACITY_BUILD, CAPACITY_UPDATE, CAPACITY_PINS),
    "turbo": (TURBO_BUILD, TURBO_UPDATE, TURBO_PINS),
    "pcm16": (PCM16_BUILD, PCM16_UPDATE, PCM16_PINS),
    "family": (FAMILY_BUILD, FAMILY_UPDATE, FAMILY_PINS),
}
FAMILY_GRAPHS = runpy.run_path(str(Path(__file__).with_name("recommend_short.py")))["FAMILY_GRAPHS"]
MODES = {
    "direct-queue": ("queue", {"ASCENDVOX_TINY_GRAPH":"select-pcm16-pin"}),
    "direct-pinned": ("pinned", {"ASCENDVOX_TINY_GRAPH":"select-pcm16-pin"}),
    "direct-distil-pcm": ("distil", {"ASCENDVOX_TINY_GRAPH":"distil-select-pcm16"}),
    "direct-wide": ("wide", {}),
    "direct-turbo": ("wide", {"ASCENDVOX_TURBO_GRAPH":"both"}),
    "direct-tiny": ("wide", {"ASCENDVOX_TINY_GRAPH":"live-pcm"}),
    "direct-select": ("select", {"ASCENDVOX_TINY_GRAPH":"select-pcm"}),
    "direct-capacity": ("capacity", {"ASCENDVOX_TINY_GRAPH":"select-pcm"}),
    "direct-turbo-pcm": ("turbo", {"ASCENDVOX_TURBO_GRAPH":"both-pcm"}),
    "direct-pcm16": ("pcm16", {"ASCENDVOX_TINY_GRAPH":"select-pcm16"}),
    **{mode: ("family", {"ASCENDVOX_TINY_GRAPH": graph})
       for graph, (_, _, mode) in FAMILY_GRAPHS.items()},
}
ARCHIVES = {mode: name+".pyz" for mode,(name,_) in MODES.items()}


def verify(file, digest):
    with file.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError("Unexpected Direct file / 介质摘要不符 " + file.name)


def install(installer, update, destination, digest=UPDATE):
    verify(update, digest)
    verify(installer, INSTALLER)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        base = Path(scratch) / "DirectKit.tar"
        with installer.open("rb") as source:
            source.seek(3312)
            with tarfile.open(fileobj=source, mode="r:") as release, base.open("xb") as out:
                with release.extractfile(NAME + "/DirectKit.tar") as stream:
                    shutil.copyfileobj(stream, out, 1 << 20)
        subprocess.run([sys.executable, "-IBS", update, "--base", base, "--output", destination],
                       check=True, stdout=sys.stderr, stdin=subprocess.DEVNULL)


def prepare(root, command, mode):
    share = Path.home() / ".local/share"
    kits = Path(os.environ.get("ASCENDVOX_KIT_HOME", share / "ascendvox-kits")).expanduser()
    home = Path(os.environ.get("ASCENDVOX_HOME", share / "ascendvox")).expanduser()
    if not kits.is_absolute() or not home.is_absolute():
        raise ValueError("Use absolute paths for Direct data and kits / 请用绝对目录")
    build, digest, pins = KITS[MODES[mode][0]]
    directory = kits / build
    if not directory.exists():
        if command in ("status", "stop", "request"):
            raise ValueError("No wide service in this account / 当前目录没有已安装的四端口扩展")
        print("Preparing four-port extension / 首次离线复建四端口扩展", file=sys.stderr)
        install(root / "Direct" / (NAME + ".run"), root / "Optimize" / ARCHIVES[mode], directory, digest)
    kit = directory / "DirectKit"
    for file, digest in pins.items():
        verify(kit / file, digest)
    # An extended service never shares its owner or control lock with RC3.
    return kit / "start.sh", home / build, pins["SHA256SUMS"]


def main():
    os.umask(0o077)
    args = sys.argv[1:]
    mode = args.pop(0) if args and args[0] in MODES else "direct-wide"
    args = args or ["help"]
    entry, state, inventory = prepare(Path(__file__).resolve().parents[2], args[0], mode)
    os.environ.update(ASCENDVOX_RELEASE_SHA256=inventory, ASCENDVOX_HOME=str(state))
    os.environ.pop("ASCENDVOX_TURBO_GRAPH", None)
    os.environ.pop("ASCENDVOX_TINY_GRAPH", None)
    if args[0] in ("benchmark-short","up") or (args[0] == "batch" and "--short-window" in args):
        os.environ.update(MODES[mode][1])
    os.execvp("bash", ["bash", str(entry), *args])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit("Four-port Direct extension / 四端口扩展启动失败 " + str(exc))
