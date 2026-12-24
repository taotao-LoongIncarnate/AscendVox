"""Build a deterministic preinstalled site layer without executing foreign binary code."""
from __future__ import annotations
from pathlib import Path, PurePosixPath
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version
import base64,csv,email.parser,gzip,hashlib,io,json,re,shlex,stat,struct,tarfile,zipfile
import configparser

ROOT=Path(__file__).resolve().parent
SITE="opt/whisper/site/"
BIN="opt/whisper/bin/"
OUT=None
WHEELS=None
ENV=dict(python_version="3.11",python_full_version="3.11.14",platform_machine="aarch64",
         sys_platform="linux",platform_system="Linux",os_name="posix",extra="",
         implementation_name="cpython",platform_python_implementation="CPython")
def h(s):return hashlib.sha256(s).hexdigest()
def hf(p):
    with p.open("rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()
def raw(o):return (json.dumps(o,sort_keys=True,indent=2,ensure_ascii=False)+"\n").encode()
def safe(n):
    p=PurePosixPath(n)
    assert n and str(p)==n and not p.is_absolute() and '..' not in p.parts and '\\'not in n
    return n
def add(t,path,b,mode=0o644):
    item=tarfile.TarInfo(safe(path))
    item.size=len(b)
    item.mode=mode
    t.addfile(item,io.BytesIO(b))
def metadata(src):
    with zipfile.ZipFile(src) as z:
        name,ver,_,tags=parse_wheel_filename(src.name)
        assert any(x.interpreter in ("cp311","py3","py311") or
                   (x.interpreter.startswith('cp3')and x.abi=="abi3" and int(x.interpreter[2:])<=311) for x in tags)
        assert any(x.platform=='any' or x.platform.endswith('_aarch64')for x in tags)
        info=[k for k in z.namelist()if k.endswith(".dist-info/METADATA")]
        assert len(info)==1
        base=info[0].rsplit("/",1)[0]
        m=email.parser.BytesParser().parsebytes(z.read(info[0]))
        assert name==canonicalize_name(m["Name"]) and ver==Version(m["Version"])
        deps=[]
        for line in m.get_all('Requires-Dist',[]):
            req=Requirement(line)
            if req.marker and not req.marker.evaluate(ENV):continue
            deps.append(str(req))
        if m.get('Requires-Python'):
            from packaging.specifiers import SpecifierSet
            assert SpecifierSet(m['Requires-Python']).contains(ENV['python_full_version'])
        return name,dict(filename=src.name,version=m['Version'],sha256=hf(src),bytes=src.stat().st_size,
                         license=str(m.get("License-Expression")or m.get("License")or "see dist-info").splitlines()[0][:200],
                         base=base,requires=deps)
def validate_elf(buf,name):
    if not buf.startswith(b'\x7fELF'):return False
    arch=struct.unpack_from("<H",buf,18)[0]
    assert buf[4]==2 and buf[5]==1 and arch==183,(name,arch)
    return True

def build(out, wheels):
    global OUT, WHEELS
    OUT, WHEELS=out, wheels
    packages=dict(metadata(p)for p in sorted((WHEELS/item["filename"] for item in json.loads((ROOT/"dependencies.json").read_bytes()).values())))
    for line in (ROOT/"wheels.in").read_text().splitlines():
        if not line.strip() or line.startswith("#"):continue
        req=Requirement(line)
        assert req.specifier.contains(packages[canonicalize_name(req.name)]["version"])
    for name,m in packages.items():
        for item in m["requires"]:
            req=Requirement(item)
            assert req.specifier.contains(packages[canonicalize_name(req.name)]["version"]),(name,item)
    used=set()
    native=[]
    lines=[]
    layer=OUT/"dependencies.tar.gz"
    with layer.open("wb") as dest,gzip.GzipFile(fileobj=dest,mode="wb",mtime=0,filename="",compresslevel=2) as gz,tarfile.open(fileobj=gz,mode="w|",bufsize=1<<20)as t:
        def emit(path,body,mode=0o644):
            assert path not in used,path
            used.add(path)
            add(t,path,body,mode)
        for k,d in packages.items():
            with zipfile.ZipFile(WHEELS/d["filename"]) as z:
                base=d["base"]+"/"
                notes={r[0]:tuple(r[1:]) for r in csv.reader(io.StringIO(z.read(base+'RECORD').decode('utf-8')))}
                found=set()
                for m in sorted(z.infolist(),key=lambda v:v.filename):
                    if m.is_dir():continue
                    name=safe(m.filename)
                    assert not stat.S_ISLNK(m.external_attr>>16) and name not in found
                    found.add(name)
                    b=z.read(m)
                    if name!=base+'RECORD':
                        assert notes[name]==("sha256="+base64.urlsafe_b64encode(hashlib.sha256(b).digest()).decode().rstrip("="),str(len(b))),name
                    if '.data/' in name.split('/',1)[0]+'/':
                        section,sub=name.split('.data/',1)[1].split('/',1)
                        assert section=="data" and sub.startswith('share/'),name
                        dest="opt/whisper/"+sub
                    else:
                        dest=SITE+name
                    isa=validate_elf(b,name)
                    if isa:native.append(name)
                    emit(dest,b,0o755 if isa or (m.external_attr>>16)&0o111 else 0o644)
                assert all(name in found for name in notes), (k,set(notes)-found)
                if base+'entry_points.txt' in found:
                    config=configparser.ConfigParser(interpolation=None)
                    config.optionxform=str
                    config.read_string(z.read(base+'entry_points.txt').decode('utf8'))
                    if "console_scripts" in config:
                        for script,target in config['console_scripts'].items():
                            module,fn=target.split(' [',1)[0].strip().split(':')
                            assert re.fullmatch(r'[\w.]+',module) and re.fullmatch(r'[\w.]+',fn)
                            text=f'#!/usr/local/python3.11.14/bin/python3.11\nimport sys\nfrom {module} import {fn.split(".")[0]}\nif __name__ == "__main__":\n    sys.exit({fn}())\n'
                            emit(BIN+script,text.encode(),0o755)
                lines.append(f"{k}=={d['version']} --hash=sha256:{d['sha256']}\n")
        # Isolated Python (-I) still loads system site .pth entries.
        emit("usr/local/python3.11.14/lib/python3.11/site-packages/ascendvox.pth",b"/opt/whisper/site\n")
        emit("opt/whisper/dependencies.json",raw(packages))
        emit("opt/whisper/requirements.lock","".join(lines).encode())
    with gzip.open(layer)as f:diff=hashlib.file_digest(f,'sha256').hexdigest()
    report=dict(sha256=hf(layer),diff_id=diff,bytes=layer.stat().st_size,files=len(used),packages=len(packages),arm64_elf=len(native))
    (OUT/"deps-audit.json").write_bytes(raw(report))
    (OUT/"dependencies.json").write_bytes(raw(packages))
    (OUT/"requirements.lock").write_text(''.join(lines),encoding='utf-8',newline='\n')
    print(report)
