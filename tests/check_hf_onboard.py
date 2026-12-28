"""Optional offline RC3 Tiny.en round trip. Requires tokenizers and NumPy on the CPU host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from unittest.mock import patch
import zipfile

from test_auto_model import MODEL, arguments, export


KIT = "56c53d719bc7200195e1e744f9618861259c5a1824485007c49705b1755594f8"
ID = "wsp-e1cd7d592e6f4d4b71dd7b4490e74b3abdcaeca176b5f3003dbc7e9b651bf03b"
WEIGHTS = "2768544af1d70cf909474cdc1e8270cb67f0886cd50e0af77e75382f5dbda994"


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def extract(kit, root):
    """Only unpack the pinned release's Python sources and its bundled Tiny.en export."""
    with kit.open("rb") as src:
        if hashlib.file_digest(src,"sha256").hexdigest() != KIT:
            raise ValueError("expected the archived 2026.12.27-rc3 DirectKit.tar")
        src.seek(0)
        with tarfile.open(fileobj=src) as tar, tar.extractfile("DirectKit/AscendVox-910B3-ARM64.pyz") as pyz, \
                zipfile.ZipFile(pyz) as files:
            for name in files.namelist():
                if name.startswith("demo/model/") or (name.startswith("app/") and name.endswith(".py")):
                    path = root/name
                    if not path.resolve().is_relative_to(root):
                        raise ValueError("invalid archive path")
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with path.open("xb") as out, files.open(name) as data:
                        shutil.copyfileobj(data,out)


def original_app(root, registry):
    """Mimic only the outer launcher's argument/receipt shape. Run the kit CLI for both checks."""
    def invoke(a, label, cmd):
        wrapped = cmd[:2]==["register","--model"]
        if wrapped:
            args = ["register","--registry",registry,"--source",*cmd[2:]]
        elif cmd[:2]==["app","--"] and cmd[2] in ("register","inspect","merge-adapter"):
            args = cmd[2:]
        else:
            raise AssertionError("unexpected command")
        result = subprocess.run([sys.executable,"-B",root/"app/asr.py",*args],capture_output=True,text=True)
        if result.returncode:
            raise ValueError(result.stderr.strip())
        reply = json.loads(result.stdout)
        if wrapped:
            reply.update(ok=True, registered=reply["root"])
        return 0,reply
    return invoke


def split_source(source):
    raw = source.read_bytes()
    start = 8+struct.unpack("<Q",raw[:8])[0]
    table = json.loads(raw[8:start])
    table.pop("__metadata__",None)
    payload = memoryview(raw)[start:]
    return {k:(v["shape"],payload[slice(*v["data_offsets"])]) for k,v in table.items()}


def run(kit, root):
    extract(kit,root)
    done = []
    def check(name, source, *args, rejection=None, previous=None):
        home = root/((previous or name)+"-direct")
        home.mkdir(mode=0o700,exist_ok=True)
        registry = home/"models"
        before = set(registry.glob("*"))
        commands = []
        direct = original_app(root,registry)
        def invoke(a,label,cmd):
            commands.append(label)
            return direct(a,label,cmd)
        def trial(folder, pin=True):
            opts = arguments(source,folder,*(["--expect-base-id",ID] if pin else []),*args,register=True)
            with patch.dict(os.environ,{"ASCENDVOX_HOME":str(home)}):
                start = time.perf_counter()
                result = MODEL["onboard"](opts,invoke)
                return result, round(time.perf_counter()-start,3)
        out = root/name
        try:
            reply, elapsed = trial(out)
        except ValueError as error:
            if not rejection or rejection not in str(error):
                raise
            if (list(out.glob(".hf-*")) or list((out/"registry").glob("*"))
                    or set(registry.glob("*")) != before or commands != ["register"]):
                raise AssertionError("failed import left staged data or a registration")
            done.append(dict(case=name,rejected=rejection))
            return
        if rejection:
            raise AssertionError("mismatched input accepted")
        if (reply["model_id"]!=ID or reply["weights_sha256"]!=WEIGHTS or reply["languages"]!=["en"]
                or reply["device_verified"] or not reply["weights_verified"] or list(out.glob(".hf-*"))):
            raise AssertionError("failed registration equivalence")
        snapshot = Path(reply["registered"])/"snapshot"
        digests = {p.name:sha(p) for p in snapshot.iterdir()}
        if done and digests != done[0]["files"]:
            raise AssertionError("different canonical weights, vocabulary or metadata")
        row = dict(case=name,source_format=reply["source"]["source_format"],files=digests,first_seconds=elapsed)
        if "--ct2-tokenizer" not in args:
            again, seconds = trial(root/(name+"-again"))
            if (commands!=["register","inspect","inspect"] or not again["source"]["base_registration_reused"]
                    or again["registered"]!=reply["registered"] or again["weights_sha256"]!=WEIGHTS
                    or again["source"].get("hf_assembly",{}).get("copied_bytes",0)!=0):
                raise AssertionError("expected a verified reuse without re-registration or staging")
            row.update(repeat_seconds=seconds,repeat_commands=commands[2:])
        if name=="canonical":
            entry, = (home/"source-index-v1").glob("*.json")
            entry.unlink()
            recovered, seconds = trial(root/"unindexed",pin=False)
            if (commands[-2:]!=["check-source","inspect"] or not entry.is_file()
                    or not recovered["source"]["base_registration_recovered"]
                    or recovered["registered"]!=reply["registered"] or recovered["weights_sha256"]!=WEIGHTS):
                raise AssertionError("failed to recover the original verified snapshot without publishing")
            row.update(recovery_seconds=seconds,recovery_commands=commands[-2:])
        if assembly := reply["source"].get("hf_assembly"):
            row.update({key:assembly[key] for key in ("hardlinked_weight_files","copied_bytes","max_temporary_bytes")})
        done.append(row)
        return snapshot

    ct = root/"demo/model"
    snap = check("ct2",ct)
    weights = snap/"model.safetensors"
    check("canonical",snap,"--expect-sha256",WEIGHTS)
    tokenizer = root/"external"/"tokenizer.json"
    tokenizer.parent.mkdir()
    (ct/"tokenizer.json").rename(tokenizer)
    check("ct2-external",ct,"--ct2-tokenizer",tokenizer,"--expect-tokenizer-sha256",sha(tokenizer),
          "--expect-sha256",sha(ct/"model.bin"))
    tensors = split_source(weights)
    for label,parts,torch in (("single",1,False),("safe",3,False),("torch",2,True)):
        folder = root/f"{label}-input"
        meta = root/f"{label}-meta"
        folder.mkdir()
        meta.mkdir()
        export(folder,tensors,parts,torch)
        for path in snap.iterdir():
            if path!=weights:
                shutil.copy(path,folder if path.name=="config.json" else meta)
        for state in ("training_args.bin","optimizer.pt","trainer_state.json","rng_state.pth"):
            (folder/state).write_bytes(b"training data must never be parsed")
        args = ["--metadata",meta]
        if parts==1:
            check("wrong-digest",folder,*args,"--expect-sha256","0"*64,rejection="SHA256 mismatch")
            args.extend(["--expect-sha256",sha(folder/weights.name)])
        check(label,folder,*args)
        if label=="safe":
            shard = next(folder.glob("*.safetensors"))
            with shard.open("r+b") as f:
                f.seek(-2,2)
                byte = f.read(1)[0]
                f.seek(-2,2)
                f.write(bytes([byte^1]))
            check("wrong-id",folder,*args,rejection="different model requested",previous=label)
            home = root/"safe-direct"
            with patch.dict(os.environ,{"ASCENDVOX_HOME":str(home)}):
                opts = arguments(folder,root/"changed-input",*args,register=True)
                changed = MODEL["onboard"](opts,original_app(root,home/"models"))
            if (changed["model_id"]==ID or changed["weights_sha256"]==WEIGHTS
                    or changed["source"]["base_registration_reused"]):
                raise AssertionError("different input reused the old registration")
            done.append(dict(case="changed-unpinned",new_registration=True))
    print(json.dumps(dict(model_id=ID,canonical_files=done[0]["files"],device_verified=False,
                          cases=[{k:v for k,v in row.items() if k!="files"} for row in done]),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct-kit",required=True,type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="rc3-entry-") as tmp:
        run(args.direct_kit,Path(tmp).resolve())
