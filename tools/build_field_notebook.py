"""Create a locally runnable Jupyter notebook pinned to one or two offline zipapps."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import zipfile

RUNNER = '''import hashlib, json, os, platform, shutil, signal, subprocess, sys, uuid
from pathlib import Path

def verify_file(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(4 << 20), b""):
            h.update(part)
    if h.hexdigest() != expected:
        raise ValueError("离线包摘要不匹配，请重新上传")

def run_local():
    arch = platform.machine()
    machine = "arm64" if arch == "aarch64" else "host"
    choices = [k for k in (machine, "host") if k in KITS and Path(KITS[k][0]).is_file()]
    if not choices:
        print("请在笔记本同目录上传与当前架构兼容的离线包。当前架构", arch)
        print("可用文件", [n for k, (n,pin) in KITS.items() if k in (machine,"host")])
        return
    name, pin = KITS[choices[0]]
    kit = Path(name).resolve(strict=True)
    print("正在校验",name,flush=True)
    verify_file(kit,pin)
    python = sys.executable if sys.version_info[:2] == (3,11) else shutil.which("python3.11")
    if not python:
        print("需要 Python 3.11。请切换内核或使用已配套 Python 3.11 的镜像。")
        return
    root = Path.cwd() / ("ascendvox-" + uuid.uuid4().hex[:16])
    print("本地结果目录",root.name,flush=True)
    cmd = [python,"-B",str(kit),"--device",DEVICE,"--output",str(root)]
    if DEVICE=="910B3" and not os.environ.get("ASCEND_HOME_PATH"):
        scripts = [Path("/usr/local/Ascend")/d/"set_env.sh" for d in ("cann","ascend-toolkit")]
        script = next((p for p in scripts if p.is_file()),None)
        if script is not None:
            print("载入本机 CANN 环境",script,flush=True)
            cmd = ["/bin/bash","--noprofile","--norc","-c",
                   'source "$1" >/dev/null 2>&1 || exit 75; shift; exec "$@"',"ascendvox",str(script),*cmd]
    process = subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT,text=True,errors="replace",start_new_session=True)
    try:
        for line in process.stdout:
            if line.startswith("Checking "):
                print("正在检查",line[9:].strip(),flush=True)
        code = process.wait()
    except BaseException:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            process.wait(timeout=30)
        raise
    report = root / "report.json"
    if not report.is_file():
        print("未生成报告。请核对本机 CANN 初始化、Python 版本、可写空间和离线包。退出码",code)
        return
    result = json.loads(report.read_text(encoding="utf8"))
    ok = (code==0 and result.get("ok") is True and result.get("device_verified") is True
          and result.get("requested")==DEVICE and result.get("equal") is True
          and result.get("stopped_cleanly") is True and result.get("online")==8 and result.get("offline")==4)
    print("端到端检查通过" if ok else "检查未通过，请保留本地报告并检查失败步骤")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    if not ok:
        print("失败步骤",result.get("step"),"进程退出码",code)

run_local()
'''


def inspect(path, arm):
    if path.is_symlink() or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,126}\.pyz",path.name):
        raise ValueError("expected a standalone .pyz file")
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if not {"__main__.py","manifest.json","app/SHA256SUMS"}<=set(names) or len(set(names))!=len(names):
            raise ValueError("incomplete kit")
        pins=z.read("manifest.json")
        main=z.read("__main__.py")
        if hashlib.sha256(pins).hexdigest().encode() not in main or ("dependencies.tar.gz" in names)!=arm:
            raise ValueError("kit type or manifest mismatch")
        inventory=json.loads(pins)
        if sorted(names)!=sorted([*inventory,"manifest.json","__main__.py"]):
            raise ValueError("inconsistent kit")
        for name,pin in inventory.items():
            with z.open(name) as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=pin:
                    raise ValueError("changed kit member")
    with path.open("rb") as f:
        return [path.name,hashlib.file_digest(f,"sha256").hexdigest()]


def notebook(kits, device):
    if not kits or device not in ("cpu","910B3"):
        raise ValueError("specify an offline package and a valid device")
    files="\n".join("- "+("含 ARM64 依赖" if key=="arm64" else "使用本机依赖")+"的 "+name
                    for key,(name,_) in kits.items())
    intro=("# AscendVox 离线验收 · "+device+"\n\n"
           "上传下列与目标环境匹配的一个文件，保留原文件名，与本笔记本放在同一目录，然后运行全部单元格。"
           "使用 Linux 和 Python 3.11。默认只检查一个可见设备，首次运行可能需要几分钟。\n\n"+files+"\n\n"
           "程序先核验文件，再启动本地离线订单和两个回环监听器，完成后关闭。"
           "使用系统 CANN 安装中的环境脚本，不安装软件，不上传结果。"
           "只需查看最后的汇总。不要发送日志、口令或本地录音。"
           "此检查无法证明性能上限或真实场景识别质量。\n")
    source="KITS = "+repr(kits)+"\nDEVICE = "+repr(device)+"\n"+RUNNER
    return dict(nbformat=4,nbformat_minor=5,
                metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3")),
                cells=[dict(cell_type="markdown",id="start",metadata={},source=intro.splitlines(True)),
                       dict(cell_type="code",id="offline",metadata={},execution_count=None,outputs=[],
                            source=source.splitlines(True))])


def main():
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--kit",type=Path)
    cli.add_argument("--arm-kit",type=Path)
    cli.add_argument("--device",choices=("cpu","910B3"),default="910B3")
    cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args()
    os.umask(0o077)
    kits={key:inspect(path,key=="arm64") for key,path in (("host",a.kit),("arm64",a.arm_kit)) if path}
    if len({v[0] for v in kits.values()})!=len(kits):
        cli.error("use distinct file names")
    data=notebook(kits,a.device)
    with a.output.open("x",encoding="utf8") as out:
        json.dump(data,out,ensure_ascii=False,indent=1)
        out.write("\n")


if __name__=="__main__":
    main()
