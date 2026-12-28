"""Check distribution contents without running inference or opening a service."""
import argparse,importlib.metadata as md,os,sys,json,platform,shutil
from pathlib import Path
from model_shape import require,digest,load
from kernel_layout import installed

ROOT=Path(__file__).resolve().parent
STACK={"torch":"2.9.0","torch-npu":"2.9.0","transformers":"4.57.6","tokenizers":"0.22.2","safetensors":"0.7.0"}

def inventory(d,manifest):
    seen=set()
    for row in (d/manifest).read_text('ascii').splitlines():
        pin,name=row.split("  ",1)
        p=d/name
        require(p.resolve(strict=True)==p and p.is_relative_to(d) and p not in seen
                and p.is_file() and digest(p)==pin,"file mismatch: "+name)
        seen.add(p)
    require(len(seen)>0,"empty integrity inventory")
    return len(seen)

def verify():
    require(sys.version_info >= (3,11) and __debug__ and sys.dont_write_bytecode,
            "use python -B >=3.11 with assertion checks")
    count=inventory(ROOT,"SHA256SUMS")
    sys.path[:0]=[str(ROOT/'kit'),str(ROOT/'kit/app/fullserve157')]
    import test_model,backend183
    kit=test_model.package()
    backend183.verify()
    live=inventory(ROOT/"live812","sources812.sha256")
    from dispatch752 import DIGEST
    require(digest(ROOT/"addon752.tgz")==DIGEST,"offline capsule changed")
    import fast807
    require(fast807.DEFAULT=="DHI","unexpected offline path")
    info=load(ROOT/'release.json')['registration']
    require(info["sources812"]==digest(ROOT/"live812/sources812.sha256"),"short profile changed")
    return dict(inventory=count,kit=kit,live=live,offline=fast807.DEFAULT,short=info["short_profile"],
                integrity=digest(ROOT/"SHA256SUMS"),geometry=installed(ROOT)["layout"])

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,prog="asr.py doctor")
    p.add_argument('--target',action='store_true',help='require the Linux aarch64 target stack')
    p.add_argument('--resources',action='store_true',help='print non-identifying host limits and unverified device hint')
    p.add_argument('--npu',action='store_true',help='also run a small FP16 multiply on the one visible device')
    a=p.parse_args(argv)
    result=verify()
    result.update(system=sys.platform,cpu=platform.machine(),python=platform.python_version())
    if a.resources:
        from device_runtime import describe
        result["resources"]=describe()
    if a.target or a.npu:
        require(sys.platform.startswith("linux") and platform.machine()=="aarch64"
                and sys.version_info[:2]==(3,11),"target is Linux aarch64 Python 3.11")
        versions={name:md.version(name).split("+")[0]for name in STACK}
        require(versions==STACK,"version mismatch: "+str(versions))
        result["stack"]=versions
        tools=("nm","readelf","gcc","g++","bash","sha256sum","timeout","bisheng")
        result["tools"]={name:shutil.which(name) for name in tools}
        require(all(result["tools"].values()),"toolchain unavailable")
        cann=os.environ.get('ASCEND_HOME_PATH')
        require(cann and (Path(cann)/'lib64').is_dir(),"source CANN environment")
        result['cann']=str(Path(cann).resolve())
        if a.npu:
            sys.path.insert(0,str(ROOT/'kit/app/fullserve157'))
            from _full157.whisper_backend import check_host
            result['npu']=check_host('910B3')
    print(json.dumps(dict(ok=True,**result),ensure_ascii=False))
    return 0
if __name__=='__main__':raise SystemExit(main())
