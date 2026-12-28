"""Render the registered C256 standalone pair from the original RC3 DirectKit.

python3.11 -IBS render_c256.py /path/to/DirectKit.tar /new/output [--service /path/to/serve_short144.py]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import render_latency as base
from c256_patch import c256_rewrite
from c256_pins import MATERIAL, PINS, APP, RELEASE, SOURCES

VARIANT = "pipe20-vec40-wide16-c256"
SERVICES = {
    "1f39250ea5b1f72aae1666fd4960d960f612da3a40086460c984bbb83752c0d1",
    "5267759950244120fb837b1c689d83c528689c003c8d300e9388e15bd467f020",
    "9ec54ec579efb2b526b10b1fc0be0ed3debc3d518c399b9992afda6b9f97b4cb",
}
SETTINGS = "live812/settings812.json"
MANIFEST = "live812/sources812.sha256"


def source(name):
    p = HERE/name
    data = p.read_bytes()
    if p.is_symlink() or base.digest(data)!=MATERIAL[name]:
        raise ValueError("unreviewed C256 source: "+name)
    return data.decode()


def render(service=None):
    once = base.once
    helper = base.template(base.HELPER)
    # Keep both original releases and their original recipes byte-for-byte
    # usable. The new recipe is available only for the exact RC3 build.
    module = f'''C256 = {VARIANT!r}
VARIANTS[C256] = dict(app={APP!r},sources={SOURCES!r},release={RELEASE!r},edits={{}})
BUILTIN_APPS[C256] = VARIANTS[C256]["app"]
C256_PINS = {PINS!r}
C256_SUPPORT = {source("c256_device.py")!r}

{source("c256_patch.py")}

{source("c256_proof.py")}
'''
    helper = once(helper,"class Invalid(Exception):",module+"\nclass Invalid(Exception):")
    helper = once(helper,"def recipe(base,variant):", '''def recipe(base,variant):
    check(variant!=C256 or base==BUILTIN_PIPE,"variant_unavailable_for_build")''')
    helper = once(helper,"if variant==WIDE else","if variant in (WIDE,C256) else")
    helper = once(helper,'if variant in ("pipe20-vec40",WIDE):','if variant in ("pipe20-vec40",WIDE,C256):')
    helper = once(helper,"if variant==WIDE:\n        # Only these","if variant in (WIDE,C256):\n        # Only these")
    helper = once(helper,'    def listing(rows,prefix=""):', '''    if variant==C256:
        sources={k:material(app,k).read_bytes().decode("utf-8") for k in C256_PINS}
        revised=c256_rewrite(sources,C256_SUPPORT)
        check(revised.keys()==C256_PINS.keys(),"wrong_c256_inventory")
        for name,text in revised.items():
            change(name,text.encode("utf-8"),*C256_PINS[name])
    def listing(rows,prefix=""):''')
    helper = once(helper,"    return compiled\n","    if variant==C256:c256_gates(live)\n    return compiled\n")
    helper = once(helper,'att["sa.asc"]==wide["sa_asc_sha256"]==SHARED["sa.asc"][1]',
                  'att["sa.asc"]==wide["sa_asc_sha256"]==(C256_PINS["live812/"+V+"sa.asc"][1] if variant==C256 else SHARED["sa.asc"][1])')
    helper = once(helper,"    if variant==WIDE:\n        # One initial",'''    if variant==C256:c256_record(report,build)
    if variant in (WIDE,C256):
        # One initial''')
    helper = once(helper,"    for port in (None,*pair):",'''    if variant==C256:c256_fit(reg,fit,loaded,local["c256"])
    for port in (None,*pair):''')
    helper = once(helper,'''        if not a.check and not a.native_run:
            check({k:v for k,v in files.items() if k!="sources"}==''','''        if a.variant==C256:
            c256_plan(files,control if not a.check and not a.native_run else None)
        elif not a.check and not a.native_run:
            check({k:v for k,v in files.items() if k!="sources"}==''')
    helper = once(helper,"    raw=review(replay,owner,plan,rc,stats)",'''    if a.variant==C256:
        state["c256"]=c256_record(final_health,compiled)
    raw=review(replay,owner,plan,rc,stats)''')
    helper = once(helper,"def lane_summary(frozen,audit,raw):","def lane_summary(frozen,audit,raw,c256=None):")
    helper = once(helper,"    starts={}\n    groups=",'''    if c256 is not None:
        record,health=c256
        with (audit/"events.jsonl").open("rb") as stream:
            record.update(c256_trace(events,map(json.loads,stream),raw,health))
    starts={}
    groups=''')
    helper = once(helper,"lane_summary=lane_summary(frozen,audit,raw)",'''lane_summary=lane_summary(frozen,audit,raw,
                    (state["c256"],final_health) if a.variant==C256 else None)''')
    path = service or HERE/base.SERVICE
    data = path.read_bytes()
    if path.is_symlink() or base.digest(data) not in SERVICES:
        raise ValueError("unreviewed standalone service")
    srv = once(data.decode(),base.TEMPLATES[base.HELPER],base.digest(helper.encode()))
    srv = once(srv,'choices=("pipe20-vec40", "pipe20-vec40-wide16")',
               f'choices=("pipe20-vec40", "pipe20-vec40-wide16", "{VARIANT}")')
    srv = once(srv,'        plan = verify_plan(lib, files, a.expect_id, data["sha256"], target)', '''        if a.variant == lib.C256:
            lib.c256_plan(files)
        plan = verify_plan(lib, files, a.expect_id, data["sha256"], target)''')
    srv = once(srv,'                state.update(graph_replays=', '''                if a.variant == lib.C256:
                    state["c256"] = lib.c256_record(end, compiled)
                state.update(graph_replays=''')
    pair = {base.HELPER:helper.encode(),base.SERVICE:srv.encode()}
    for name,code in pair.items():
        compile(code,name,"exec")
    return pair


def verify(kit):
    def inventory(raw,prefix):
        lines = [line.split("  ",1) for line in raw.decode("ascii").splitlines()]
        for pin,name in lines:
            path = prefix+name
            if path in revised and base.digest(original[path])!=pin:
                raise ValueError("mismatched base source: "+path)
        return "".join((base.digest(revised[prefix+k]) if prefix+k in revised else h)+"  "+k+"\n"
                       for h,k in lines).encode("ascii")
    with kit.open("rb") as data:
        if hashlib.file_digest(data,"sha256").hexdigest()!=base.KIT:
            raise ValueError("unreviewed DirectKit")
        data.seek(0)
        with tarfile.open(fileobj=data,mode="r:") as tar, zipfile.ZipFile(
                tar.extractfile("DirectKit/AscendVox-910B3-ARM64.pyz")) as archive:
            original = {k:archive.read("app/"+k) for k in (*PINS,SETTINGS,MANIFEST,"release.json","SHA256SUMS")}
    text = c256_rewrite({k:original[k].decode() for k in PINS},source("c256_device.py"))
    revised = {k:v.encode() for k,v in text.items()}
    if {k:(base.digest(original[k]),base.digest(v)) for k,v in revised.items()}!=PINS:
        raise ValueError("unexpected C256 edits")
    for name,code in revised.items():
        if name.endswith(".py"):
            compile(code,name,"exec")
    settings = json.loads(original[SETTINGS])
    settings.update(Q21_WIDTHS=",".join(map(str,range(1,17))),WIDE22=",".join(map(str,range(9,17))))
    revised[SETTINGS] = (json.dumps(settings,indent=2,sort_keys=True)+"\n").encode()
    revised[MANIFEST] = inventory(original[MANIFEST],"live812/")
    revised["release.json"] = base.once(original["release.json"],base.digest(original[MANIFEST]).encode(),SOURCES.encode())
    if (base.digest(revised[MANIFEST]),base.digest(revised["release.json"]),
            base.digest(inventory(original["SHA256SUMS"],"")))!=(SOURCES,RELEASE,APP):
        raise ValueError("unreviewed C256 assembly")


def main(kit,output,service=None):
    verify(kit)
    pair = render(service)
    output.mkdir(mode=0o700)
    for name,code in pair.items():
        with (output/name).open("xb") as stream:
            stream.write(code)
        print(base.digest(code),"  ",name,sep="")


if __name__=="__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--service",type=Path)
    opts = parser.parse_args()
    main(opts.kit,opts.output,opts.service)
