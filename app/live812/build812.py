"""Build local CANN libraries from the exact packaged sources. No device or inputs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import av_paths
from models.whisper.operators import LIVE
V = "c288/engine/b2_round2/v11/"
SPECS = (
    (V+"sa.asc", V+"sa.so", ("decode_launch", "pre16_launch", "xca288_launch", "movek9_launch")),
    (V+"smallln.asc", V+"libsmallln.so", ("smallln_launch",)),
    (V+"cube19.asc", V+"libcube19.so", ("cube19_launch",)),
    (V+"qnorm20.asc", V+"libqnorm20.so", ("qln20_launch",)),
    (V+"gq19.asc", V+"libgq19.so", ("gq19_launch",)),
    ("attn778.asc", "p778/lib778.so", ("launch778",)),
    ("attn802.asc", "build802/lib802.so", ("launch802",)),
)
if tuple(item[0] for item in SPECS) != tuple(target.removeprefix("live812/") for _, _, target in LIVE):
    raise ValueError("operator build plan differs from the adapter catalog")
GATES = {"p778/gate778.json": "778", "build802/gate802.json": "802"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sources():
    marker = ROOT/"sources812.sha256"
    for line in marker.read_text(encoding="ascii").splitlines():
        h, name = line.split("  ", 1)
        p = ROOT/name
        if p.is_symlink() or not p.resolve().is_relative_to(ROOT) or sha(p) != h:
            raise ValueError(f"live812 source mismatch: {name}")
    return sha(marker)


def validate():
    source = sources()
    receipt = json.loads((ROOT/"built812.json").read_bytes())
    if receipt["sources"] != source or receipt["arch"] != "dav-2201":
        raise ValueError("live812 build does not belong to this release")
    for rel in [lib for _, lib, _ in SPECS] + list(GATES):
        if (ROOT/rel).is_symlink() or receipt["outputs"].get(rel) != sha(ROOT/rel):
            raise ValueError("live812 missing or altered output: "+rel)
    for src, lib, _ in SPECS[-2:]:
        path = Path(lib)
        key = "gate"+path.stem[3:]+".json"
        proof = json.loads((ROOT/path.with_name(key)).read_bytes())
        if (proof["source"], proof["library"]) != (sha(ROOT/src), sha(ROOT/lib)):
            raise ValueError("attention kernel receipt mismatch")
    return receipt


def build():
    import fcntl
    with (ROOT/".build812.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = sources()
        if (ROOT/"built812.json").is_file():
            validate()
            print("live812 verified existing build", source)
            return
        lib = Path(os.environ["ASCEND_HOME_PATH"]).resolve(strict=True)/"lib64"
        if not lib.is_dir():
            raise RuntimeError("CANN lib64 is missing")
        out = {}
        with tempfile.TemporaryDirectory(prefix=".build-", dir=ROOT) as tmp:
            work = Path(tmp)
            for src, name, exports in SPECS:
                print("Compiling", src, flush=True)
                dst = work/name
                dst.parent.mkdir(exist_ok=True, parents=True)
                proc = subprocess.run(["bisheng", str(ROOT/src), "--npu-arch=dav-2201",
                    "-O2", "-fPIC", "-shared", "-o", str(dst), "-L"+str(lib),
                    "-lascendcl", "-lruntime", "-lstdc++"], cwd=work,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if proc.stdout:
                    print(proc.stdout.decode(errors="replace"), flush=True)
                proc.check_returncode()
                syms = subprocess.check_output(["nm", "-D", str(dst)], cwd=work, text=True)
                for sym in exports:
                    if not re.search(r"\bT\s+" + re.escape(sym) + r"$", syms, re.M):
                        raise RuntimeError(f"{src}: missing link symbol {sym}")
                gate = str(Path(name).with_name("gate"+Path(name).stem[3:]+".json"))
                if gate in GATES:
                    (dst.parent/"compile.log").write_bytes(proc.stdout)
                    subprocess.run([sys.executable, "-B", str(ROOT/("gate"+GATES[gate]+".py")),
                                    str(dst.parent)], cwd=work, check=True)
                    out[gate] = sha(work/gate)
                out[name] = sha(dst)
            for key in out:
                dest = ROOT/key
                dest.parent.mkdir(parents=True, exist_ok=True)
                (work/key).replace(dest)
            receipt = dict(arch="dav-2201", sources=source, outputs=out)
            marker = work/"built812.json"
            marker.write_text(json.dumps(receipt, sort_keys=True, indent=2)+"\n", encoding="ascii")
            marker.replace(ROOT/marker.name)
        validate()
        print("live812 compiled and checked", source)


if __name__ == "__main__":
    build()
