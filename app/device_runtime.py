"""Resolve an explicitly requested target or verify a single visible Ascend device."""
from __future__ import annotations
from importlib.util import find_spec
import os
from pathlib import Path
import re
import sys

import av_paths
from core.hardware import default_threads, host_resources
from model_shape import require, digest

ROOT=Path(__file__).resolve().parent


def mounted(devices=Path("/dev")):
    return any(re.fullmatch(r"davinci[0-9]+",p.name) for p in devices.glob("davinci*"))


def card_name(name):
    # Use the trusted loader's exact SoC predicate everywhere.
    path=str(ROOT/"kit/app/fullserve157")
    sys.path.insert(0,path)
    try:
        from _full157.whisper_backend import check_card
        check_card("910B3",name)
    finally:
        sys.path.remove(path)
    return "910B3"


def accelerator():
    try:
        import torch
        import torch_npu
        return torch.npu,torch_npu
    except (ImportError,AttributeError,OSError,RuntimeError) as exc:
        raise RuntimeError("cannot load the Ascend stack, check torch-npu, CANN set_env.sh and driver libraries") from exc


def resolve_device(requested,*,files_only=False):
    if requested=="cpu":
        return "cpu","explicit_cpu"
    if requested in ("910B3","npu","npu:0","ascend"):
        return "910B3","explicit_910B3"
    require(requested=="auto","device must be cpu, auto or npu for this Ascend build")
    if sys.platform!="linux":
        return "cpu","platform_without_ascend"
    visible=mounted()
    if find_spec("torch_npu") is None:
        require(not visible,"Ascend device exposed but torch-npu missing, install the matched stack or request CPU explicitly")
        return "cpu","torch_npu_absent"
    if files_only:
        return "910B3","torch_npu_installed_unverified"
    acc,_=accelerator()
    if not acc.is_available():
        require(not visible,"visible Ascend device unavailable, check driver access, CANN and device mapping")
        return "cpu","no_visible_npu"
    require(acc.device_count()==1,"expose one Ascend device per process for automatic selection")
    return card_name(acc.get_device_name(0)),"single_compatible_npu"


def npu_resources():
    acc,tn=accelerator()
    require(acc.is_available() and acc.device_count()==1,"expose exactly one available Ascend device")
    acc.set_device(0)
    card=card_name(acc.get_device_name(0))
    prop=acc.get_device_properties(0)
    size=int(getattr(prop,"total_memory",0) or 0)
    if size<=0 and callable(getattr(acc,"mem_get_info",None)):
        _,size=map(int,acc.mem_get_info())
    require(size>0,"unknown Ascend memory capacity")
    out=dict(card=card,total_bytes=size)
    version=str(getattr(getattr(tn,"version",None),"cann",""))
    if re.fullmatch(r"[0-9][A-Za-z0-9_.+-]{0,47}",version):
        out["cann"]=version
    for key,base,rel in (
        ("driver_info_sha256",Path("/usr/local/Ascend/driver"),"version.info"),
        ("toolkit_info_sha256",Path(os.environ.get("ASCEND_HOME_PATH") or "/usr/local/Ascend/ascend-toolkit/latest"),
         "version.cfg"),
    ):
        path=base/rel
        if base.is_absolute() and path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=1<<20:
            out[key]=digest(path)
    return out


def resolve_cli(args,*,files_only=False):
    """Publish an automatic decision separately so commands keep their JSON on stdout."""
    if getattr(args,"device",None)=="auto":
        args.device,reason=resolve_device("auto",files_only=files_only)
        print("ASCENDVOX_DEVICE",args.device,reason,file=sys.stderr,flush=True)
        return reason
    return None


def describe():
    limits=host_resources()
    device,reason=resolve_device("auto",files_only=True)
    return dict(host=limits,default_cpu_threads=default_threads(limits),
                candidate=device,reason=reason,device_verified=False)
