"""Seal a verified ARM64 runtime and optional image metadata into a customer kit."""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from deployment.cosyvoice2 import api, client, evaluate, guides, host_python, package
from tools.cv2_naija import LOCK as NAIJA_LOCK
from deployment.cosyvoice2.verify import ARCHIVE, digest, listing, require, verify
from sdk._files import _new_file

BASE = "AscendVox-CosyVoice2"
ASSESSMENT = (*evaluate.COMMANDS, "naija", "khaya", "paired", "waxal_control", "repeats")
TEMPLATES = ("report", "prompts", "listen", "listen_review", "dictation", "dictation_review", "market_listen", "market_review")


def inventory(folder):
    components = []
    for filename, pin in listing(folder / "wheels.sha256").items():
        name, version = package.wheel(Path(filename).name)
        components.append(dict(type="library", name=name, version=version, purl=f"pkg:pypi/{name}@{version}",
                               hashes=[{"alg": "SHA-256", "content": pin}]))
    return json.dumps(dict(bomFormat="CycloneDX", specVersion="1.5", version=1, components=components),
                      sort_keys=True, indent=2).encode("ascii") + b"\n"


def extras(folder, release, work, image, image_id):
    items = {"runtime.sha256": (release + "\n").encode("ascii"),
             "wheels.cdx.json": inventory(folder)}
    for name in ("run.py", "arm_wheels.py", "evaluate.py", "diagnose.py", "start.sh", "START.html", "VOICE.html", "ORDER.html",
                 "START-HERE.md", "OPERATIONS.md"):
        items[name] = guides.render(name) if name.endswith(".md") else package.read(package.HERE / name)
    for market, sentence in (("ng", "Adé, your refund is ₦20.05."), ("gh", "Ama, your refund is GH₵35.50.")):
        request = dict(voice="demo", text=sentence, mode="cross_lingual", text_language="en", seed=1111, stream=True)
        items[f"examples/{market}.json"] = (json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")
    menu = (("payments", "For payments, press one."),
            ("support", "To speak to an agent, press two."),
            ("repeat", "To hear these options again, press nine."))
    items["examples/ivr.jsonl"] = "".join(
        json.dumps(dict(id=label, voice="demo", text=line, mode="cross_lingual", text_language="en",
                        seed=1111, stream=True)) + "\n" for label, line in menu).encode("utf-8")
    orders = [line for _, line in menu] + [
        "Your order is ready for collection in Accra.",
        "Adé, your refund is ₦20.05.",
        "Please meet the driver outside the hospital in Lagos.",
        "Ama, your refund is GH₵35.50.",
        "Your booking in Kumasi is confirmed.",
    ]
    items["examples/batch.jsonl"] = "".join(
        json.dumps(dict(voice="demo", text=line, mode="cross_lingual", text_language="en",
                        seed=1111, stream=False), ensure_ascii=False) + "\n" for line in orders).encode("utf-8")
    regional = (
        ("en-GH", "Ama, collect GHc 20.05 on 02/03/2027."),
        ("en-NG", "Adé, your refund is NGN 2.5k."),
        ("en-GH", "The fee for Accra is ghs 1.01."),
        ("en-NG", "Collect your order in Lagos on 09/04/2027."),
        ("en-GH", "Your appointment in Kumasi is on 29-02-2028."),
        ("en-NG", "Your service fee is ngn 200.50."),
        ("en-GH", "Your payment was received. Ref: GH-0407."),
        ("en-NG", "Please check the order number NG-0319."),
    )
    items["examples/markets.jsonl"] = "".join(
        json.dumps(dict(voice="demo", text=line, mode="cross_lingual", text_language=language,
                        seed=1111 + index, stream=False), ensure_ascii=False) + "\n"
        for index, (language, line) in enumerate(regional)).encode("utf-8")
    for suffix, files in (("py", ASSESSMENT), ("html", TEMPLATES)):
        for name in files:
            filename = f"cv2_{name}.{suffix}"
            items["assessment/" + filename] = package.read(package.ROOT / "tools" / filename)
    reference = json.loads(package.read(NAIJA_LOCK))["naijavox"]
    items["assessment/naijavox.lock.json"] = json.dumps({"naijavox": reference}, sort_keys=True).encode("ascii")
    out = work / "client"
    expected = client.build(folder, out, expected=release)
    wheel = package.read(out / client.FILENAME)
    require(sha256(wheel).hexdigest() == expected, "client wheel changed")
    items["client/" + client.FILENAME] = wheel
    items["client/say.py"] = package.read(package.HERE / "say.py")
    items["client/openapi.json"] = api.render(client.VERSION)
    items["client/README.md"] = guides.render("CLIENT.md")
    require(bool(image) == bool(image_id), "supply both image directory and trusted image digest")
    if image:
        verify(image, image_id, image_id=True)
        meta = json.loads(package.read(image / "image.json"))
        require(meta["release"] == release, "wrong image release")
        for name in ("deploy.sh", "verify.py"):
            require(package.read(image / name) == package.read(folder / name), "different image launcher")
        for name in [*listing(image / "SHA256SUMS"), "SHA256SUMS"]:
            if name != ARCHIVE:
                items["image/" + name] = package.read(image / name)
        items["image.sha256"] = (image_id + "\n").encode("ascii")
    return items


def add(archive, name, data):
    info = tarfile.TarInfo(BASE + "/" + name)
    info.mode = 0o700 if name in host_python.EXECUTABLES else 0o600
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))
    return sha256(data).hexdigest()


def build(folder, output, *, expected, image=None, image_id=None, python_archives=None, online=False):
    folder = folder.resolve(strict=True)
    output = output.absolute()
    require(output.resolve() == output and not output.is_relative_to(folder)
            and (not image or not output.is_relative_to(image.resolve())), "use a separate archive path")
    if online:
        require(not image and not (folder / "wheels").exists(),
                "Use a code-only package and no Docker image for the online kit.")
    release = verify(folder, expected, wheels=not online)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        items = extras(folder, release, Path(tmp), image, image_id)
        if online:
            items["airgap.py"] = package.read(package.HERE / "airgap.py")
            items["wheelhouse.py"] = package.read(package.HERE / "wheelhouse.py")
            items["START-HERE.md"] = guides.render("ONLINE.md")
            items["START.html"] = items["START.html"].replace(b'data-edition="full"', b'data-edition="online"')
        if python_archives:
            items.update(host_python.files(python_archives))
        pins = listing(folder / "SHA256SUMS")
        pins["SHA256SUMS"] = release
        index = {}
        encoding = dict(mode="w:xz", preset=3) if online else dict(mode="w:")
        with _new_file(output) as f, tarfile.open(fileobj=f, format=tarfile.GNU_FORMAT, **encoding) as archive:
            for name, content in sorted(items.items()):
                index[name] = add(archive, name, content)
            # Avoid an intermediate copy of the dependency tree.
            for name, expected_pin in sorted(pins.items()):
                key = "runtime/" + name
                index[key] = add(archive, key, (folder / name).read_bytes())
                require(index[key] == expected_pin, "runtime changed during packaging")
            add(archive, "SHA256SUMS", package.rows(index))
    return digest(output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--expect", required=True, help="trusted package SHA-256")
    ap.add_argument("--image", type=Path, help="include the matching launcher without the large image tar")
    ap.add_argument("--expect-image", help="trusted image directory SHA-256")
    ap.add_argument("--python-archives", type=Path, help="directory with both pinned CPython 3.11 ARM64 archives")
    ap.add_argument("--online", action="store_true", help="small .tar.xz with on-demand pinned ARM64 wheels")
    ap.add_argument("--output", type=Path, required=True, help="new archive outside the project")
    args = ap.parse_args()
    os.umask(0o077)
    try:
        print(build(args.package, args.output, expected=args.expect, image=args.image,
                    image_id=args.expect_image, python_archives=args.python_archives, online=args.online))
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        ap.error(str(exc))
