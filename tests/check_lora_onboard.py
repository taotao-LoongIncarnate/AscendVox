"""Real RC3 CPU merges on bundled Tiny.en with deterministic synthetic PEFT-format adapters."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time
from unittest.mock import patch

from check_hf_onboard import ID, MODEL, WEIGHTS, arguments, extract, original_app, sha, split_source
from test_auto_model import TARGET, lora_export


def require(value, message):
    if not value:
        raise AssertionError(message)


def adapter_id(folder):
    files = {p.name:sha(p) for p in folder.glob("adapter_*")}
    canonical = json.dumps(files,sort_keys=True,separators=(",",":")).encode()
    return "lora-"+hashlib.sha256(canonical).hexdigest()


def check_values(reply, factors, alpha):
    """Independently form the two rank-one terms, then compare every tensor and sidecar."""
    import numpy as np
    adapter = reply["adapter"]
    source = Path(adapter["base_registered"])/"snapshot"
    merged = Path(reply["registered"])/"snapshot"
    for file in source.iterdir():
        if file.name != "model.safetensors":
            require(sha(file)==sha(merged/file.name),"metadata changed")
    before, after = [split_source(root/"model.safetensors") for root in (source,merged)]
    require(before.keys()==after.keys() and len(before)==167,"unexpected Tiny.en tensor inventory")
    for key,(shape,data) in before.items():
        dims,actual = after[key]
        require(shape==dims,"wrong output shape")
        if key!=TARGET+".weight":
            require(hashlib.sha256(data).digest()==hashlib.sha256(actual).digest(),"non-target changed")
            continue
        a,b = [np.frombuffer(buf,dtype="<f2").reshape(dims).astype("<f4") for dims,buf in factors]
        base = np.frombuffer(data,dtype="<f2").reshape(shape)
        delta = np.zeros(shape,dtype="<f4")
        for i in range(2):
            delta += np.outer(b[:,i],a[i])
        expected = (base.astype("<f4")+delta*np.float32(alpha/2)).astype("<f2")
        require(expected.tobytes()==actual,"merged values differ from independent reference")
        numeric = int(np.count_nonzero(expected!=base))
        bits = int(np.count_nonzero(expected.view("<u2")!=base.view("<u2")))
        require(numeric==adapter["numeric_changes"] and bits-numeric==adapter["signed_zero_changes"],
                "wrong change counts")


@contextmanager
def readonly(folder):
    """Protect every file in the disposable base registry, including its parent directory."""
    modes = {p:p.stat().st_mode & 0o777 for p in (folder,*folder.rglob("*"))}
    def files():
        return {p:(p.stat().st_ino,p.stat().st_mtime_ns,sha(p) if p.is_file() else None)
                for p in (folder,*folder.rglob("*"))}
    before = files()
    try:
        for p in modes:
            p.chmod(0o500 if p.is_dir() else 0o400)
        yield
        require(files()==before,"base registry modified")
    finally:
        for p,mode in modes.items():
            p.chmod(mode)


def alter_one_value(path):
    with path.open("r+b") as f:
        size = struct.unpack("<Q",f.read(8))[0]
        table = json.loads(f.read(size))
        offset = table["model.decoder.layer_norm.weight"]["data_offsets"][0]
        f.seek(8+size+offset)
        bit = f.read(1)[0]^1
        f.seek(-1,1)
        f.write(bytes([bit]))


def run(kit,root):
    extract(kit,root)
    home = root/"direct"
    home.mkdir(mode=0o700)
    cli = original_app(root,home/"models")
    adapter,raw = root/"peft",root/"demo/model"
    calls,rows = [],[]
    def invoke(a,label,cmd):
        calls.append(label)
        return cli(a,label,cmd)

    def trial(name, model, *, folder=adapter, base=ID, expect=None, reused=False, reject=None):
        calls.clear()
        args = ["--adapter",folder] if folder else []
        if expect:
            args += ["--expect-adapter-id",expect]
        opts = arguments(model,root/name,"--expect-base-id",base,*args,register=True)
        start = time.perf_counter()
        try:
            reply = MODEL["onboard"](opts,invoke)
        except ValueError as exc:
            if not reject or reject not in str(exc):
                raise
            rows.append(dict(case=name,rejected=reject,commands=list(calls)))
            return
        elapsed = round(time.perf_counter()-start,3)
        require(not reject and reply["weights_verified"] and not reply["device_verified"],"incorrect acceptance")
        if folder:
            rec = reply["adapter"]
            require(rec["base_id"]==base and rec["adapter_id"]==adapter_id(folder)
                    and rec["registration_reused"] is reused and rec["training_base_provenance_verified"] is False
                    and Path(reply["registered"])==home/"adapted-models"/reply["model_id"],
                    "wrong adapter or registry")
            expected = ["check-adapter",*([] if reused else ["merge-adapter"]),"inspect"]
            require(calls==(["register"] if name=="first" else [])+expected,"unexpected command sequence")
        else:
            require(calls==["inspect"] and reply["model_id"]==base,"using a merged model must not merge again")
        rows.append(dict(case=name,seconds=elapsed,commands=list(calls),model_id=reply["model_id"]))
        return reply

    def make(**kwargs):
        return lora_export(adapter,384,declared="openai/whisper-tiny.en",**kwargs)

    with patch.dict(os.environ,{"ASCENDVOX_HOME":str(home),"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}):
        factors = make()
        first = trial("first",raw)
        pin = first["adapter"]["adapter_id"]
        check_values(first,factors,2)
        base = Path(first["adapter"]["base_registered"])
        require(sha(base/"snapshot/model.safetensors")==WEIGHTS,"wrong Tiny.en base")
        merged = Path(first["registered"])
        file = merged/"snapshot/model.safetensors"
        original = file.stat()
        with readonly(home/"models"):
            with readonly(home/"adapted-models"):
                again = trial("repeat",raw,expect=pin,reused=True)
            require(again["registered"]==str(merged),"repeated merge created another location")
            trial("merged-only",merged,folder=None,base=first["model_id"])
            trial("double-merge",merged,base=first["model_id"],reject="already includes an adapter")
            other = make(direction=-1)
            trial("wrong-adapter",base,expect=pin,reject="different adapter requested")
            trainer = root/"checkpoint-1000"
            shutil.copytree(adapter,trainer)
            for name in ("training_args.bin","trainer_state.json","optimizer.pt","scheduler.pt","rng_state_0.pth"):
                (trainer/name).write_bytes(b"ignored training state")
            second = trial("other-adapter",base,folder=trainer)
            check_values(second,other,2)
            require(second["model_id"]!=first["model_id"],"different deltas reused a registration")
            clean = trial("clean-export",base,reused=True)
            require(clean["model_id"]==second["model_id"] and not list((root/"other-adapter").glob(".lora-*")),
                    "training artifacts affected the registered model or staging cleanup")
            scaled = make(alpha=4)
            third = trial("other-alpha",base)
            check_values(third,scaled,4)
            require(third["model_id"] not in (first["model_id"],second["model_id"]),"ignored configuration")
            zero = make(direction=0)
            noop = trial("zero-delta",base)
            check_values(noop,zero,2)
            replay = trial("zero-repeat",base,reused=True)
            require(replay["adapter"]["numeric_changes"]==0 and replay["adapter"]["warnings"]
                    ==noop["adapter"]["warnings"] and noop["adapter"]["warnings"],"lost no-effect warning")
            make()
            back = trial("switch-back",base,expect=pin,reused=True)
            require(back["model_id"]==first["model_id"],"wrong restored adapter")
            zipdir = root/"torch"
            lora_export(zipdir,384,torch=True,declared="openai/whisper-tiny.en")
            torch = trial("torch-zip",base,folder=zipdir)
            require(torch["adapter"]["adapter_id"]!=pin and torch["model_id"]==first["model_id"],
                    "container identity confused with model identity")
            trial("torch-repeat",base,folder=zipdir,reused=True)
            require((file.stat().st_ino,file.stat().st_mtime_ns)==(original.st_ino,original.st_mtime_ns),
                    "original merged file was rewritten")

            alternate = root/"different-weights"
            shutil.copytree(base/"snapshot",alternate,copy_function=shutil.copyfile)
            alter_one_value(alternate/"model.safetensors")
            alternate_home = root/"other-registry"
            enrolled = MODEL["onboard"](arguments(alternate,root/"enroll-other",register=True),
                                        original_app(root,alternate_home))
            other_base = Path(enrolled["registered"])
            require(enrolled["model_id"]!=ID,"same-geometry mutation failed")
            with readonly(alternate_home):
                trial("wrong-base",other_base,reject="different base model ID")
                alt = trial("other-base",other_base,base=enrolled["model_id"],expect=pin)
                check_values(alt,factors,2)
                require(alt["model_id"]!=first["model_id"],"wrong base reused")
                trial("other-base-repeat",other_base,base=enrolled["model_id"],expect=pin,reused=True)
            alter_one_value(file)
            trial("tampered-merge",base,expect=pin,reject="registered model modified")
    print(json.dumps(dict(base_id=ID,adapter_id=pin,tensors=167,changed=first["adapter"]["numeric_changes"],
                          merged_bytes=original.st_size,device_verified=False,cases=rows),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct-kit",required=True,type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="rc3-lora-") as tmp:
        run(args.direct_kit,Path(tmp).resolve())
