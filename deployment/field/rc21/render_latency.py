"""Render the opt-in age36 Direct replay and service tools.

python3.11 -IBS render_latency.py /path/to/DirectKit.tar /new/output

Only the isolated RC3 application copy may use the additional scheduling
policy. Both original templates and the original wide variant stay usable.
"""
from pathlib import Path
import hashlib
import os
import sys
import tarfile
import zipfile

HERE = Path(__file__).resolve().parent
HELPER = "native_short144_b3.py"
SERVICE = "serve_short144.py"
TEMPLATES = {
    HELPER: "3a22d168c81b01792e34c411cf9b3b395baa12c441355832211315c95f72aa91",
    SERVICE: "9ec54ec579efb2b526b10b1fc0be0ed3debc3d518c399b9992afda6b9f97b4cb",
}
KIT = "56c53d719bc7200195e1e744f9618861259c5a1824485007c49705b1755594f8"
VARIANT = "pipe20-vec40-wide16-age36"
QUEUE = "live812/c288/engine/b2_serve/runtime18.py"
BEFORE = "13a83b798caf5b19a17e37e9b4e88da9a78cc0f30bdcd43634b671e5caf39863"
AFTER = "663a2296eac86fa815afd46d9b22c1525383f6814058cbddf10a2da0b5df4c03"
SOURCES = "1fb14fbfcef4a093e0c76ca94e20141c07f3217525fe4b17441413e67a159ff6"
RELEASE = "611ccba34973226d7c2669f380d550348fa6cd5fce2847cdccf3a3dc4dcafa72"
APP = "7b467250c09ddd58b1910c69f87fa9eadf0bf613f84a285b1a43518312a438f2"

# Only a real FIFO prefix can qualify. Avoid pulling a partial batch forward
# if it would collide with the decoder's current KV root. Existing stage
# scheduling (including all B1 and B12+ offers) remains intact otherwise.
EDITS = (
    ("self.meta=dict(post803=0,", "self.meta=dict(age36=[0,0,0],post803=0,"),
    ("""            if live>1 and width<floor:return
            t=now()
            age=t-c.queue[0].start
""", """            early36=live>1 and width<floor
            if early36 and not (self.arm783=='stage' and live<=4 and 9<=width<=11 and
                                (source_width,width) in self.front.lead801.active):return
            t=now()
            age=t-c.queue[0].start
            if early36 and age<.036:return
"""),
    ("""        self.meta['primed']+=1
""", """        self.meta['primed']+=1
        if early36:self.meta['age36'][width-9]+=1
"""),
)

PROOF = '''
def age36_record(report):
    # Valid both at startup and after a complete drain. No minimum activity
    # requirement for an unloaded service or a four-request smoke test.
    meta=report["over18"]
    counts=meta.get("age36")
    check(type(counts) is list and len(counts)==3
          and all(type(n) is int and n>=0 for n in counts)
          and all(type(meta[k]) is int for k in ("primed","taken","rows"))
          and sum(counts)<=meta["primed"]==meta["taken"]<=report["stats"].get("batches",0)
          and sum(w*n for w,n in enumerate(counts,9))<=meta["rows"]<=16*meta["primed"],
          "wrong_age36_counters")
    return dict(widths=[9,10,11],counts=counts,advanced=sum(counts),
                prefetched=meta["primed"],prefetched_rows=meta["rows"])
'''


def digest(data):
    return hashlib.sha256(data).hexdigest()


def once(source, before, after):
    if source.count(before) != 1:
        raise ValueError("unexpected source context")
    return source.replace(before, after)


def template(name):
    path = HERE / name
    data = path.read_bytes()
    if path.is_symlink() or digest(data) != TEMPLATES[name]:
        raise ValueError("unreviewed Direct template " + name)
    return data.decode("utf-8")


def render():
    src = template(HELPER)
    srv = template(SERVICE)
    src = once(src, "class Invalid(Exception):", f'''AGE36 = {VARIANT!r}
VARIANTS[AGE36] = dict(app={APP!r},sources={SOURCES!r},release={RELEASE!r},edits={{}})
BUILTIN_APPS[AGE36] = VARIANTS[AGE36]["app"]
{PROOF}

class Invalid(Exception):''')
    src = once(src, "def recipe(base,variant):", '''def recipe(base,variant):
    check(variant!=AGE36 or base==BUILTIN_PIPE,"variant_unavailable_for_build")''')
    src = once(src, "if variant==WIDE else", "if variant in (WIDE,AGE36) else")
    src = once(src, 'if variant in ("pipe20-vec40",WIDE):', 'if variant in ("pipe20-vec40",WIDE,AGE36):')
    src = once(src, "if variant==WIDE:\n        # One initial",
               "if variant==AGE36:age36_record(report)\n    if variant in (WIDE,AGE36):\n        # One initial")
    src = once(src, "if variant==WIDE:\n        # Only these", "if variant in (WIDE,AGE36):\n        # Only these")
    src = once(src, '    def listing(rows,prefix=""):', f'''    if variant==AGE36:
        name={QUEUE!r}
        code=material(app,name).read_text(encoding="utf-8")
        for before,after in {EDITS!r}:
            check(code.count(before)==1,"wrong_age36_context")
            code=code.replace(before,after)
        change(name,code.encode("utf-8"),{BEFORE!r},{AFTER!r})
    def listing(rows,prefix=""):''')
    src = once(src, "    raw=review(replay,owner,plan,rc,stats)", '''    if a.variant==AGE36:
        state["age36"]=age36_record(final_health)
    raw=review(replay,owner,plan,rc,stats)''')
    srv = once(srv, TEMPLATES[HELPER], digest(src.encode("utf-8")))
    srv = once(srv, 'choices=("pipe20-vec40", "pipe20-vec40-wide16")',
               f'choices=("pipe20-vec40", "pipe20-vec40-wide16", "{VARIANT}")')
    srv = once(srv, '                state.update(graph_replays=', '''                if a.variant == lib.AGE36:
                    state["age36"] = lib.age36_record(end)
                state.update(graph_replays=''')
    files = {HELPER: src.encode("utf-8"), SERVICE: srv.encode("utf-8")}
    for name, data in files.items():
        compile(data, name, "exec")
    return files


def main(kit, output):
    with kit.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != KIT:
            raise ValueError("unreviewed DirectKit")
        data.seek(0)
        with tarfile.open(fileobj=data, mode="r:") as tar, zipfile.ZipFile(
                tar.extractfile("DirectKit/AscendVox-910B3-ARM64.pyz")) as z:
            code = z.read("app/" + QUEUE)
            if digest(code) != BEFORE:
                raise ValueError("unreviewed scheduling code")
            for before, after in EDITS:
                code = once(code, before.encode(), after.encode())
            if digest(code) != AFTER:
                raise ValueError("unexpected scheduling digest")
            compile(code, QUEUE, "exec")
    files = render()
    output.mkdir(mode=0o700)
    for name, data in files.items():
        with (output / name).open("xb") as stream:
            stream.write(data)
        print(digest(data), "  ", name, sep="")


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*map(Path, sys.argv[1:]))
