"""Build the standalone RC3 FP16 projection experiment for Direct.

python3.11 -IBS render_fp23.py /path/to/DirectKit.tar /new/output [--service /path/to/serve_short144.py]
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import tarfile
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import render_latency as base

VARIANT = "pipe20-vec40-wide16-fp23"
POLICY = "0cf0334f6abf11fcebfd36eec310712625bd634c529484239ab477f270793bc0"
SERVICES = {
    "1f39250ea5b1f72aae1666fd4960d960f612da3a40086460c984bbb83752c0d1",
    "5267759950244120fb837b1c689d83c528689c003c8d300e9388e15bd467f020",
    "9ec54ec579efb2b526b10b1fc0be0ed3debc3d518c399b9992afda6b9f97b4cb",
}
EXTRA = "live812/c288/engine/b2_round2/v11/extra.py"
BEFORE = "07b5d1a54950d7d0ecc7125d34eb930b659eb924f4c0352cc94a658617dec0c4"
AFTER = "3bb1d394ef16919e16fb75cca566d2f30f1b701027bad3a43c3c27fbf59d328e"
SOURCES = "48ab76138fe798d0ace2f18d3e0d5e8c30a4040504bbe2f187079ad4a8e67385"
RELEASE = "47750e4d651f1e86b9c9b37bf8115dee83f6c27be1c3a4d70e3dfebe204ae213"
APP = "c3a68c914d5f570c033958a72a7003473c76270be3d7e1588b6b65b7a61b991a"


def edits():
    source = (HERE/"fp23.py").read_bytes()
    if base.digest(source)!=POLICY:
        raise ValueError("unreviewed projection policy")
    return (
        ("def install(engine,variant):",source.decode()+"\n\ndef install(engine,variant):"),
        ("    att21=qbank21.Chain(engine,decoder,stats19)",
         "    att21=qbank21.Chain(engine,decoder,stats19)\n"
         "    fp23=FP23(engine,decoder,quant19,nzroot12,stats19,tn,_nzlinear)"),
        ("        sa12=alt12['mode'] if alt12 else 0",
         "        if trial21:projections12=fp23.rows(self)\n"
         "        sa12=alt12['mode'] if alt12 else 0"),
        ("        return self.proj(x[:,0,:])",
         "        if trial21:return fp23.output(self,x[:,0,:])\n"
         "        return self.proj(x[:,0,:])"),
    )


PROOF = '''
def fp23_record(report):
    cube=report["cube19"]
    plan=cube["fp23"]
    counts=cube["q21"]["replays"]+cube["wide22"]["replays"][9:]
    # One root per width, plus children for every smaller configured bucket.
    expected=[0]+[(17-b if b in (1,2,3,4,5,6,8,10,12) else 1) for b in range(1,17)]
    widths=plan["widths"]
    check(plan["captures"]==expected and sum(expected)==cube["captures"]==109 and
          set(widths)=={str(b) for b in range(1,17)} and 0<plan["vocab"]<=plan["padded"]
          and plan["padded"]-plan["vocab"]<320 and plan["padded"]%320==0,
          "incomplete_fp23_capture")
    choices={}
    outq=head=changed=0
    for b in range(1,17):
        record=widths[str(b)]
        check(record["checked"] is True,"unchecked_fp23_width")
        chosen={}
        for part in ("outq","head"):
            info=record[part]
            options=info["options"]
            ref=options["base"]
            check(ref["exact"] is True,"invalid_fp23_control")
            if part=="head":
                check(set(options)==({"base","align","kn","nz"} if b<=8 else {"base","align","kn"}),
                      "unknown_fp23_head")
            else:
                check(len(options)==2 and set(options)<={"base","nd","nd2","nz","nz_kn"},
                      "unknown_fp23_outq")
            eligible=[(row["us"],name) for name,row in options.items() if name!="base" and
                      row["exact"] is True and 4<=row["wins"]<=5 and row["us"] is not None
                      and ref["us"] is not None and 0<row["us"]<.96*ref["us"]]
            pick=min(eligible)[1] if eligible else "base"
            match=info["warm_equal"]
            active=pick if match is True else "base"
            check(info["picked"]==pick and info["active"]==active and
                  (match is None if pick=="base" else type(match) is bool),"invalid_fp23_decision")
            chosen[part]=active
        choices[str(b)]=chosen
        if chosen["outq"]!="base":outq+=counts[b]
        if chosen["head"]!="base":head+=counts[b]
        if any(v!="base" for v in chosen.values()):changed+=counts[b]
    return dict(widths=choices,prepare_ms=plan["prepare_ms"],kept_bytes=plan["kept_bytes"],vocab=plan["vocab"],
                padded=plan["padded"],outq_steps=outq,head_steps=head,changed_steps=changed,
                total_steps=sum(counts),observed=changed>0)
'''


def render(service=None):
    # Reuse the isolated, RC3-only recipe and all identity, replay and drain
    # checks. Only the extra.py edit is present, with the original FIFO and D2H.
    source = base.render()[base.HELPER].decode()
    for old,new in ((base.QUEUE,EXTRA), (repr(base.EDITS),repr(edits())), (base.PROOF,PROOF),
                    (base.BEFORE,BEFORE), (base.AFTER,AFTER), (base.SOURCES,SOURCES),
                    (base.RELEASE,RELEASE), (base.APP,APP)):
        source = base.once(source,old,new)
    helper = source.replace("AGE36","FP23").replace("age36","fp23").encode()
    path = service or HERE/base.SERVICE
    data = path.read_bytes()
    if path.is_symlink() or base.digest(data) not in SERVICES:
        raise ValueError("unreviewed standalone service")
    srv = base.once(data.decode(),base.TEMPLATES[base.HELPER],base.digest(helper))
    srv = base.once(srv,'choices=("pipe20-vec40", "pipe20-vec40-wide16")',
                    f'choices=("pipe20-vec40", "pipe20-vec40-wide16", "{VARIANT}")')
    srv = base.once(srv,'                state.update(graph_replays=', '''                if a.variant == lib.FP23:
                    state["fp23"] = lib.fp23_record(end)
                state.update(graph_replays=''')
    files = {base.HELPER:helper, base.SERVICE:srv.encode()}
    for name,code in files.items():
        compile(code,name,"exec")
    return files


def main(kit,output,service):
    with kit.open("rb") as data:
        if hashlib.file_digest(data,"sha256").hexdigest()!=base.KIT:
            raise ValueError("unreviewed DirectKit")
        data.seek(0)
        with tarfile.open(fileobj=data,mode="r:") as tar, zipfile.ZipFile(
                tar.extractfile("DirectKit/AscendVox-910B3-ARM64.pyz")) as z:
            raw = z.read("app/"+EXTRA)
        if base.digest(raw)!=BEFORE:
            raise ValueError("unreviewed decoder")
        for old,new in edits():
            raw = base.once(raw,old.encode(),new.encode())
        if base.digest(raw)!=AFTER:
            raise ValueError("unexpected decoder assembly")
        compile(raw,EXTRA,"exec")
    files = render(service)
    output.mkdir(mode=0o700)
    for name,code in files.items():
        with (output/name).open("xb") as stream:
            stream.write(code)
        print(base.digest(code),"  ",name,sep="")


if __name__=="__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--service",type=Path)
    options = parser.parse_args()
    main(options.kit,options.output,options.service)
