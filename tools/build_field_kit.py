"""Build one offline self-test zipapp from a pinned AscendVox application archive."""
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import wave
import zipfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_release import ROOT, INVENTORY, check, manifest, sha, source_file

# Digest of the *uncompressed* layer rebuilt from the 38 pinned wheels.
# The gzip stream may differ between zlib versions.
ARM_DIFF_ID = "c0ca26554a2452b882f3294ecada183d92bfe473fc1ec3efe2ee49b4a087a323"


def put(out, name, data):
    entry = zipfile.ZipInfo(name)
    entry.create_system = 3
    entry.external_attr = 0o100600 << 16
    entry.compress_type = zipfile.ZIP_DEFLATED
    out.writestr(entry, data)


DEMO_REPO = "Systran/faster-whisper-tiny.en"
UTTERANCES = (
    ("slt", "Please turn on the light in the kitchen."),
    ("rms", "The next train will arrive at the station soon."),
    ("slt", "Open the door and let the dog outside."),
    ("rms", "I will call you again tomorrow morning."),
)


def speech(voice, text):
    """Build only these fixed, artificial English diagnostic phrases."""
    check((voice,text) in UTTERANCES, "unexpected diagnostic input")
    source = f"flite=text='{text}':voice={voice}"
    cmd = ["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",source,
           "-ar","16000","-ac","1","-f","s16le","-"]
    pcm = subprocess.run(cmd, check=True, timeout=45, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE).stdout
    check(16000 < len(pcm) < 320000 and not len(pcm)%2 and any(pcm), "invalid speech synthesis")
    pcm = bytes(4000)+pcm+bytes(8000)
    out = io.BytesIO()
    with wave.open(out,"wb") as stream:
        stream.setparams((1,2,16000,0,"NONE","NONE"))
        stream.writeframes(pcm)
    return out.getvalue(),hashlib.sha256(pcm).hexdigest(),len(pcm)//2


def add_demo(add, folder, lock):
    # Never package an arbitrary directory, user recording, model card or custom code.
    entry=lock["models"][DEMO_REPO]
    check(entry["license"]=="mit" and set(entry["files"])==
          {"model.bin","vocabulary.txt","tokenizer.json","config.json"}, "invalid public diagnostic source")
    check(folder.is_dir() and not folder.is_symlink()
          and {p.name for p in folder.iterdir()}==set(entry["files"]), "use the exact public tiny.en export")
    for name,expected in sorted(entry["files"].items()):
        path=folder/name
        check(path.is_file() and not path.is_symlink() and path.stat().st_size==expected["bytes"],
              "wrong public checkpoint size")
        data=path.read_bytes()
        check(hashlib.sha256(data).hexdigest()==expected["sha256"], "wrong public checkpoint digest")
        add("demo/model/"+name,data)
    manifest_rows=[]
    refs=[]
    for index,(voice,text) in enumerate(UTTERANCES):
        audio,pin,samples=speech(voice,text)
        path=f"sample-{index}.wav"
        key=f"demo-{index}"
        add("demo/"+path,audio)
        manifest_rows.append(json.dumps(dict(request_id=key,language="en",path=path,pcm_sha256=pin)))
        refs.append(dict(request_id=key,reference=text,pcm_sha256=pin,samples=samples))
    add("demo/order.jsonl",("\n".join(manifest_rows)+"\n").encode())
    add("demo/source.json",json.dumps(dict(repo=DEMO_REPO,revision=entry["revision"],license="mit",
        weight_sha256=entry["files"]["model.bin"]["sha256"],speech="flite",references=refs),
        sort_keys=True).encode())
    for name in ("licenses/Flite.txt","deployment/field/DEMO.md","deployment/field/demo.py"):
        add(name,(ROOT/name).read_bytes())


def add_validation(add, files, release):
    from build_validation import collect, inventory
    inputs = collect(release.resolve(strict=True))
    app = {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items() if name.startswith("app/")}
    check(app and app == {name: pin for name, pin in files.items() if name.startswith("app/")},
          "validation and field application differ")
    add("validation/SHA256SUMS", inventory(inputs))
    for path, data in sorted(inputs.items()):
        if not path.startswith("app/"):
            add("validation/" + path, data)


def build(release, output, deps=None, demo_model=None, *, validation=False):
    expected = manifest()
    lock_name="models/whisper/public_checkpoints.json"
    if demo_model:
        lock=source_file(lock_name).read_bytes()
        check(hashlib.sha256(lock).hexdigest()==expected[lock_name],"unverified checkpoint lock")
    files = {}
    layer = None
    if deps:
        layer = deps/"dependencies.tar.gz"
        report = json.loads((deps/"deps-audit.json").read_bytes())
        check(not layer.is_symlink() and layer.is_file() and sha(layer) == report["sha256"]
              and layer.stat().st_size == report["bytes"], "corrupt dependency layer")
        check(report["packages"] == 38 and report["arm64_elf"] > 0, "unexpected ARM64 dependencies")
        with gzip.open(layer, "rb") as src:
            check(hashlib.file_digest(src, "sha256").hexdigest() == report["diff_id"] == ARM_DIFF_ID,
                  "untrusted dependency contents")
        for name in ("dependencies.json","requirements.lock"):
            check((deps/name).read_bytes() == (ROOT/"deployment/image"/name).read_bytes(), "wheel lock mismatch")
    with zipfile.ZipFile(output, "x", allowZip64=True) as out:
        def add(name, data):
            check(name not in files, "duplicate field kit path")
            files[name] = hashlib.sha256(data).hexdigest()
            put(out, name, data)
        with tarfile.open(release/"app.tgz", "r:gz") as bundle:
            for m in bundle:
                check(m.isfile() and 0 <= m.size <= 32 << 20 and m.name in expected, "unknown application input")
                data = bundle.extractfile(m).read()
                check(hashlib.sha256(data).hexdigest() == expected.pop(m.name), "unverified application input")
                add("app/"+m.name, data)
        check(not expected, "incomplete application archive")
        if validation:
            add_validation(add, files, release)
        if demo_model:
            add_demo(add,demo_model,json.loads(lock))
        for name in ("NOTICE.md","licenses/Apache-2.0.txt","licenses/OpenAI-MIT.txt",
                     "tests/whisper_fixture.py","deployment/field/probe.py"):
            add(name, (ROOT/name).read_bytes())
        check(files["deployment/field/probe.py"] == files["app/deployment/field/probe.py"],
              "standalone probe differs from the runtime")
        if layer:
            # Copy data only. Never import wheel code on the build host.
            item = zipfile.ZipInfo("dependencies.tar.gz")
            item.create_system = 3
            item.external_attr = 0o100600 << 16
            digest = hashlib.sha256()
            with layer.open("rb") as src, out.open(item, "w") as dst:
                while block := src.read(4<<20):
                    digest.update(block)
                    dst.write(block)
            check(digest.hexdigest()==report["sha256"],"dependency layer changed during build")
            files[item.filename] = report["sha256"]
            for name in ("requirements.lock", "dependencies.json", "deps-audit.json"):
                add(name, (deps/name).read_bytes())
        pins = json.dumps(files, sort_keys=True, separators=(",",":")).encode()
        put(out,"manifest.json",pins)
        main = (ROOT/"deployment/field/run.py").read_bytes()
        put(out,"__main__.py",main.replace(b"@MANIFEST@",hashlib.sha256(pins).hexdigest().encode())
            .replace(b"@INVENTORY@",INVENTORY.encode()))


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--release", type=Path, required=True, help="output directory of tools/build_release.py")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arm-layer", type=Path, help="verified dependencies.py output, ARM64 Python 3.11 only")
    p.add_argument("--demo-model", type=Path, help="bundle the locked public tiny.en CT2 export and four generated clips")
    p.add_argument("--with-validation", action="store_true", help="include the labeled acceptance tools and guides")
    a = p.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as temp:
        kit = Path(temp)/"field.pyz"
        build(a.release, kit, a.arm_layer, a.demo_model, validation=a.with_validation)
        os.link(kit, a.output)
    print(sha(a.output), " ", a.output.name, sep="")


if __name__ == "__main__":
    main()
