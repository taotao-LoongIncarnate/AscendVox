"""Local Ascend preflight. Print only an allowlisted JSON report, never credentials or raw logs."""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


PACKAGES = ("torch", "torch-npu", "transformers", "tokenizers", "safetensors", "numpy", "av")
CARD = re.compile(r"(?<!\d)(910B[1-4]|910[A-C]|310P[0-9]?)(?![0-9A-Za-z])", re.I)


def version(name):
    try:
        v = metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
    return v if re.fullmatch(r"[0-9]+[.0-9A-Za-z+_-]{0,48}", v) else None


def inventory():
    present = {}
    for name in ("npu-smi","python3.11","bisheng","gcc","g++","ffmpeg"):
        present[name] = bool(shutil.which(name))
    env_scripts = [Path("/usr/local/Ascend")/rel for rel in
                   ("ascend-toolkit/set_env.sh","cann/set_env.sh","nnal/atb/set_env.sh")]
    info = dict(schema=1, os=sys.platform, arch=platform.machine(), python=platform.python_version(),
                packages={n:version(n) for n in PACKAGES}, tools=present,
                davinci_devices=sum(bool(re.fullmatch("davinci[0-9]+",p.name))
                                    for p in Path("/dev").glob("davinci*")),
                cann_environment=bool(os.environ.get("ASCEND_HOME_PATH")),
                toolkit_env_available=any(p.is_file() for p in env_scripts[:2]),
                atb_env_available=env_scripts[2].is_file())
    if present["npu-smi"]:
        try:
            smi = subprocess.run(["npu-smi","info"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, timeout=12, check=False)
            info.update(smi_exit=smi.returncode, cards=sorted(set(CARD.findall(
                        smi.stdout[:262144].decode("ascii","ignore")))))
        except (OSError,subprocess.TimeoutExpired):
            info["smi_exit"] = None
    return info


def fp16_matmul(torch, device):
    """Use logical accelerator zero and check every value after explicit synchronization."""
    shape = (32, 32)
    with torch.inference_mode():
        x = torch.ones(shape, dtype=torch.float16, device=device + ":0")
        out = x @ x
        getattr(torch, device).synchronize()
        if (out.device.type != device or out.device.index != 0 or out.dtype != torch.float16
                or tuple(out.shape) != shape):
            return False
        host = out.cpu()
        return (host.device.type == "cpu" and host.dtype == torch.float16 and tuple(host.shape) == shape
                and bool((host == shape[1]).all()))


def arithmetic():
    import torch
    import torch_npu  # noqa: F401
    npu = torch.npu
    if not npu.is_available() or npu.device_count()!=1:
        return dict(status="need_one_visible_device", device_count=npu.device_count())
    npu.set_device(0)
    match = CARD.search(str(npu.get_device_name(0)))
    card = match[1].upper() if match else "unrecognized"
    ok = fp16_matmul(torch, "npu")
    return dict(status="pass" if ok else "matmul_failed", device_count=1, card=card,
                memory_mib=int(npu.get_device_properties(0).total_memory)//1048576, fp16_matmul=ok)


def probe():
    info = inventory()
    if not info["packages"]["torch-npu"] or not info["packages"]["torch"]:
        info["status"] = "missing_torch_npu_stack"
        return info
    try:
        command = [sys.executable,"-B",str(Path(__file__).resolve()),"--worker"]
        run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             stdin=subprocess.DEVNULL, timeout=100,check=False)
        if run.returncode:
            info.update(status="device_probe_failed", exit_code=run.returncode)
        else:
            reports = [line[7:] for line in run.stdout.splitlines() if line.startswith(b"RESULT ")]
            if len(reports)!=1:
                raise ValueError("invalid probe evidence")
            result = json.loads(reports[0])
            allowed = {"status", "device_count", "fp16_matmul", "card", "memory_mib", "error"}
            if not isinstance(result, dict) or set(result) - allowed or result.get("status") not in (
                    "pass", "matmul_failed", "device_probe_failed", "need_one_visible_device"):
                raise ValueError("invalid probe status")
            if result["status"] == "pass" and (result.get("fp16_matmul") is not True
                    or type(result.get("device_count")) is not int or result["device_count"] != 1):
                raise ValueError("incomplete matmul evidence")
            info.update(result)
    except subprocess.TimeoutExpired:
        info["status"] = "timeout"
    except (OSError,ValueError):
        info["status"] = "device_probe_failed"
    return info


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    if p.parse_args().worker:
        try:
            result = arithmetic()
        except Exception as exc:
            result = dict(status="device_probe_failed", error=type(exc).__name__)
        print("RESULT "+json.dumps(result),flush=True)
    else:
        report = probe()
        print(json.dumps(report,sort_keys=True),flush=True)
        raise SystemExit(0 if report.get("status")=="pass" else 1)
