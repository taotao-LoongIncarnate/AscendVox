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
# Keep distribution metadata available to the package doctor. A CPU-only
# container has no host driver or libascend_hal.so, so Transformers must
# also see no importable torch_npu package in this mode.
OPTIONAL="_ascend/"
PTH=(b"/opt/whisper/site\n"
     b'import os,sys; sys.path.extend([] if os.environ.get("ASCENDVOX_CPU_ONLY")=="1" else ["/opt/whisper/site/_ascend"])\n')
BIN="opt/whisper/bin/"
# The field kit checks the same uncompressed byte stream with the standard
# library alone. deployment/check_layer.py enforces agreement between the pins.
ARM_DIFF_ID="c0ca26554a2452b882f3294ecada183d92bfe473fc1ec3efe2ee49b4a087a323"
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

def installed_name(package, name):
    if package=="torch-npu" and name.startswith(("torch_npu/","torch_npu.libs/")):
        return OPTIONAL+name
    return name

def install_record(package, data):
    # RECORD paths are relative to the directory containing .dist-info.
    # Keep every original file hash and byte count while relocating the code.
    rows=csv.reader(io.StringIO(data.decode("utf8")))
    result=io.StringIO(newline="")
    writer=csv.writer(result)
    for path,pin,size in rows:
        writer.writerow((installed_name(package,path),pin,size))
    return result.getvalue().encode("utf8")

def verified_description(expected_name, pin, observed_name, observed):
    """Verify the artifact and its dependency edges before using the locked rendering."""
    if (observed_name != expected_name or set(observed) != set(pin)
            or any(observed[k] != pin[k] for k in ("filename","version","base","bytes","sha256"))
            or [Requirement(r) for r in observed["requires"]] != [Requirement(r) for r in pin["requires"]]):
        raise ValueError("wheel disagrees with the ARM64 lock: " + expected_name)
    # email.parser can strip the leading blank line of a folded License header.
    # The wheel digest covers the full original METADATA and license files. Keep
    # the lock's display text and spelling of equivalent PEP 508 requirements.
    return dict(pin)


def verified_packages(wheels):
    payload=(ROOT/"dependencies.json").read_bytes()
    pins=json.loads(payload)
    if len(pins)!=38 or raw(pins)!=payload:
        raise ValueError("incomplete or noncanonical ARM64 lock")
    packages={}
    for name,pin in sorted(pins.items(),key=lambda pair:pair[1]["filename"]):
        filename=pin["filename"]
        path=wheels/filename
        if (not filename.endswith(".whl") or Path(filename).name!=filename or path.is_symlink()
                or not path.is_file() or path.stat().st_size!=pin["bytes"] or hf(path)!=pin["sha256"]):
            raise ValueError("missing or invalid ARM64 wheel: " + name)
        packages[name]=verified_description(name,pin,*metadata(path))
    return packages


def build(out, wheels):
    global OUT, WHEELS
    if not __debug__:
        raise ValueError("enable assertions for ARM64 wheel verification")
    OUT, WHEELS=out, wheels
    packages=verified_packages(WHEELS)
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
                    elif k=="torch-npu":
                        b=install_record(k,b)
                    if '.data/' in name.split('/',1)[0]+'/':
                        section,sub=name.split('.data/',1)[1].split('/',1)
                        assert section=="data" and sub.startswith('share/'),name
                        dest="opt/whisper/"+sub
                    else:
                        dest=SITE+installed_name(k,name)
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
        emit("usr/local/python3.11.14/lib/python3.11/site-packages/ascendvox.pth",PTH)
        emit("opt/whisper/dependencies.json",raw(packages))
        requirements="".join(lines).encode()
        if requirements!=(ROOT/"requirements.lock").read_bytes():
            raise ValueError("wheel requirements differ from the ARM64 lock")
        emit("opt/whisper/requirements.lock",requirements)
    with gzip.open(layer)as f:diff=hashlib.file_digest(f,'sha256').hexdigest()
    if diff!=ARM_DIFF_ID:
        raise ValueError("rebuilt ARM64 dependency contents differ from the field kit pin")
    report=dict(sha256=hf(layer),diff_id=diff,bytes=layer.stat().st_size,files=len(used),packages=len(packages),arm64_elf=len(native))
    (OUT/"deps-audit.json").write_bytes(raw(report))
    (OUT/"dependencies.json").write_bytes(raw(packages))
    (OUT/"requirements.lock").write_bytes(requirements)
    print(report)


def main():
    """Keep the same verified layer for the field kit without assembling a Docker image."""
    import argparse
    import tempfile

    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--wheels",type=Path,required=True,help="local cache of all pinned ARM64 wheels")
    parser.add_argument("--output",type=Path,required=True,help="new output directory outside the wheel cache")
    args=parser.parse_args()
    if not __debug__ or not args.wheels.is_dir():
        parser.error("use an existing local wheel cache and enable assertions")
    target=args.output.absolute()
    if target.exists() or target.is_symlink() or target.resolve().is_relative_to(args.wheels.resolve()):
        parser.error("use a new output directory outside the wheel cache")
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        folder=Path(temp)/"verified"
        folder.mkdir(mode=0o700)
        build(folder,args.wheels)
        if target.exists() or target.is_symlink():
            parser.error("output directory already exists")
        folder.rename(target)


if __name__=="__main__":
    main()
