"""Render RC3 wide16 with owner-stream EOS readback, without queue changes.

python3.11 -IBS render_post803.py /path/to/DirectKit.tar /new/output
"""
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_latency as base
import render_native

VARIANT = "pipe20-vec40-wide16-post803"
DECODER = "live812/c288/engine/b2_serve/first_visible.py"
BEFORE = "054a31db1f13d93265de3e0db2e6fd3d398702dbe1991c17595f7ec17b8bac48"
AFTER = "42d6db75b6b61ebcd78e4a6f003c7819a0bafdbe9f329b94b0eb946f42f686d7"
SOURCES = "7895ae38b340b7d2f85fba36d07d772a0d4ee0419b10cb8ea10d24150b6fddd7"
RELEASE = "d5ba7b43ddfce5aef796dc93c61bfdf5f59d3c14c4eedec34a1440e9ae93579d"
APP = "6547ec5767770b43c7453e597dbaa78bd480587f6a872883ee8a8ec22c3e9e44"
EDITS = (("post803=pipe783.arm783 in ('post','mix','rush')",
          "post803=pipe783.arm783 in ('post','mix','rush') or (pipe783.arm783=='stage' and pipe783.mode=='fast')"),)

PROOF = '''
def post803_record(report):
    # Exactly one blocking prefill poll per batch. Every other readback
    # must correspond to one graph replay, including after a width change.
    meta=report["over18"]
    count,batches=meta["post803"],meta["post803_batches"]
    check(type(count) is type(batches) is int and count>=0
          and batches==report["stats"].get("batches",0)
          and count+batches==meta["poll19"],"incomplete_post803_readback")
    return dict(batches=batches,incremental=count,polls=meta["poll19"])
'''


def render():
    # Substitute the single edited file, receipt and pins in the previous
    # standalone pair. The original queue must remain byte-for-byte intact.
    files = base.render()
    helper = files[base.HELPER].decode()
    for old,new in ((base.QUEUE,DECODER), (repr(base.EDITS),repr(EDITS)), (base.PROOF,PROOF),
                    (base.BEFORE,BEFORE), (base.AFTER,AFTER), (base.SOURCES,SOURCES),
                    (base.RELEASE,RELEASE), (base.APP,APP)):
        helper = base.once(helper,old,new)
    def renamed(text):
        return text.replace("AGE36","POST803").replace("age36","post803").encode()
    raw = renamed(helper)
    service = base.once(files[base.SERVICE].decode(),base.digest(files[base.HELPER]),base.digest(raw))
    result = {base.HELPER:raw, base.SERVICE:renamed(service)}
    for name,data in result.items():
        compile(data,name,"exec")
    return result


def main(kit, output):
    render_native.verify(kit)
    files = render()
    output.mkdir(mode=0o700)
    for name,data in files.items():
        with (output/name).open("xb") as stream:
            stream.write(data)
        print(base.digest(data),"  ",name,sep="")


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)!=3:
        raise SystemExit(__doc__)
    main(*map(Path,sys.argv[1:]))
