#!/usr/bin/env bash
# AscendVox @RELEASE_ID@. Check this launcher's own SHA256 from a trusted source before running it.
set -euo pipefail
umask 077
if [[ $# == 0 || $1 == --help || $1 == help ]]; then
    cat <<'HELP'
AscendVox @RELEASE_ID@ · Offline installation / 离线部署
  bash ascendvox.sh plan [--json]                Suggest a local mode / 只读部署建议
  bash ascendvox.sh transcribe /srv/models/whisper /srv/audio/call.wav --language en
  bash ascendvox.sh direct demo                  Install and test Tiny.en / 单卡直通演示
  bash ascendvox.sh direct transcribe --model /srv/models/model /srv/audio/call.wav
  bash ascendvox.sh direct verify                Check the Direct kit / 校验直通包
  bash ascendvox.sh direct help                  Local commands / 查看本地命令
  bash ascendvox.sh direct tune-short --help       Tune on labelled audio / 自有录音选型
  bash ascendvox.sh direct score --help            Score batch output / 离线分组评分
  bash ascendvox.sh direct benchmark-short --help   Replay concurrent speech / 短句并发回放
  bash ascendvox.sh direct recommend-short --help   Compare recorded runs / 按质量和时延选择配置
  bash ascendvox.sh direct short-pool --help       Submit clips to local workers / 本机短句分流
  bash ascendvox.sh docker verify                Inspect image layers / 离线深验镜像
  bash ascendvox.sh docker transcribe /srv/models/model /srv/audio/call.wav
  bash ascendvox.sh docker up /srv/models/model  Select card, check, import and start / 选卡、自检、导入和启动
  bash ascendvox.sh docker up /srv/models/model --short-window  Graded C288 / 1–4 秒短窗
  bash ascendvox.sh docker prepare-short /srv/models/model --manifest /srv/audio/cal.jsonl
  bash ascendvox.sh docker status                Check service status / 查看服务状态
  bash ascendvox.sh docker stop                  Drain this service / 排空本工具启动的服务
Keep this script next to the matching DirectKit.tar or DockerKit.tar for the first run.
Use ASCENDVOX_KIT_HOME for the kits and ASCENDVOX_HOME for runtime data.
首次运行请将本脚本与同版 DirectKit.tar 或 DockerKit.tar 放在同一目录。
ASCENDVOX_KIT_HOME 指定解包目录，ASCENDVOX_HOME 指定运行数据目录。
HELP
    exit 0
fi
if [[ ( $1 == plan || $1 == transcribe ) && ( ${2:-} == --help || ${2:-} == -h ) ]];then
    cat <<'OPTIONS'
  bash ascendvox.sh plan [--json]
  bash ascendvox.sh transcribe MODEL AUDIO [--language en] [--word-timestamps] [--no-vad]
Both paths must be absolute. Automatic selection prefers Direct for a suitable single card.
用绝对路径指定本地模型和音频。满足条件的单卡环境优先使用直通版。
Select direct or docker explicitly for mode-specific options. 可用 direct 或 docker 显式指定部署方式。
OPTIONS
    exit 0
fi
if [[ $1 != plan && $1 != transcribe && ( $1 != direct && $1 != docker || $# -lt 2 ) ]]; then
    echo 'Run bash ascendvox.sh help for supported modes and commands. 请指定 direct 或 docker 以及要执行的命令。查看帮助请用 bash ascendvox.sh help。' >&2
    exit 2
fi
py=python3
if [[ $1 != docker && -n ${ASCENDVOX_PYTHON:-} ]];then
    py=$ASCENDVOX_PYTHON
elif [[ $1 != docker ]] && command -v python3.11 >/dev/null;then
    py=python3.11
elif [[ $1 != docker && -x /usr/local/python3.11.14/bin/python3 ]];then
    # Match start.sh on card images whose system Python predates 3.10.
    py=/usr/local/python3.11.14/bin/python3
fi
if ! command -v "$py" >/dev/null; then
    echo 'Python unavailable. For Direct, set ASCENDVOX_PYTHON to the absolute path of CPython 3.11. 直通版请指定 CPython 3.11 绝对路径，容器版需 python3。' >&2
    exit 2
fi
exec "$py" -IBS - "$0" "$@" 3<&0 <<'PYTHON'
from pathlib import Path, PurePosixPath
import fcntl, hashlib, os, re, stat, sys, tarfile, tempfile

REL="@RELEASE_ID@"
KIT={
    "direct":("DirectKit","start.sh","@DIRECT_ARCHIVE@","@DIRECT_INVENTORY@"),
    "docker":("DockerKit","docker.sh","@DOCKER_ARCHIVE@","@DOCKER_INVENTORY@")
}

def require(ok,message):
    if not ok:
        raise ValueError(message)

def digest(stream,out=None):
    h=hashlib.sha256()
    for b in iter(lambda:stream.read(1<<20),b""):
        h.update(b)
        if out is not None:
            out.write(b)
    return h.hexdigest()

def pin(path):
    require(path.resolve()==path and path.is_file(),"Missing or linked file. 交付文件丢失或包含符号链接。")
    with path.open("rb") as f:
        return digest(f)

def private(path):
    require(path.is_absolute() and path.resolve()==path,"Use an absolute path without symlinks. 请使用不含链接的绝对解包路径。")
    path.mkdir(mode=0o700,parents=True,exist_ok=True)
    mode=path.lstat()
    require(stat.S_ISDIR(mode.st_mode) and mode.st_uid==os.geteuid() and not mode.st_mode&0o077,
            "Use a new private kit directory with mode 700. 解包目录必须由当前用户独占，建议使用新目录并设为 700。")
    return path

def expected(root,inventory):
    file=root/"SHA256SUMS"
    require(pin(file)==inventory,"Inventory changed. Use a fresh kit directory. 清单摘要不符，请保留原件并换用新目录。")
    result={}
    for line in file.read_text("ascii").splitlines():
        value,sep,rel=line.partition("  ")
        path=PurePosixPath(rel)
        require(sep and rel not in result and re.fullmatch(r"[0-9a-f]{64}",value)
                and not path.is_absolute() and path.parts and str(path)==rel
                and ".." not in path.parts, "Invalid inventory path or digest. 清单路径或摘要无效。")
        result[rel]=value
    return result

def install(root,source,kind,archive,inventory):
    require(source.resolve()==source and source.is_file(),f"Place {kind}.tar alongside the launcher. 请将 {kind}.tar 放在启动脚本旁，再重试。")
    with source.open("rb") as fd,tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        require(digest(fd)==archive, "Check archive version and digest. 归档与启动脚本不匹配，请核对下载文件和版本。")
        fd.seek(0)
        target=Path(tmp)/kind
        target.mkdir(mode=0o700)
        seen={}
        with tarfile.open(fileobj=fd,mode="r:") as t:
            for item in t:
                p=PurePosixPath(item.name)
                require(item.isreg() and len(p.parts)>1 and p.parts[0]==kind and ".." not in p.parts
                        and not p.is_absolute() and str(p)==item.name,"Unsupported archive entry. 不支持的归档内容。")
                f=target.joinpath(*p.parts[1:])
                f.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
                with t.extractfile(item) as member,f.open("xb") as out:
                    seen[f.relative_to(target).as_posix()]=digest(member,out)
                f.chmod(0o700 if f.suffix==".sh" else 0o600)
        require(seen.pop("SHA256SUMS",None)==inventory and seen==expected(target,inventory),
                "Files do not match inventory. 解包清单与文件不符。")
        require(not root.exists() and not root.is_symlink(),"Kit directory already exists. 目标已存在，请核对解包位置。")
        target.rename(root)

def recommendations(env,entry,inventory,*,linux_arm,boards,python,toolkit,docker_python,docker_binary,driver):
    """Find usable candidates. Card scheduling stays with the selected command."""
    common=[]
    if not linux_arm:
        common.append("Use Linux ARM64 / 需要 Linux ARM64")
    elif boards is None:
        common.append("Check the driver and npu-smi info / 请检查驱动和 npu-smi info")
    elif not any(model=="910B3" and health=="OK" for model,health in boards):
        common.append("No healthy 910B3 visible / 未见健康的 910B3")
    choices={name:list(common) for name in KIT}
    for mode,(kit,*_) in KIT.items():
        if not entry[mode]:
            choices[mode].append(f"Provide {kit}.tar beside this script / 请将 {kit}.tar 放在脚本旁")
        if env.get("ASCENDVOX_RELEASE_SHA256",inventory[mode])!=inventory[mode]:
            choices[mode].append("Different inventory pin / 已固定另一份清单")
    if boards and len(boards)>1:
        choices["direct"].append("Map only one card / 直通需只映射单卡")
    if not python:
        choices["direct"].append("Set ASCENDVOX_PYTHON to CPython 3.11 with venv / 指定含 venv 的 CPython 3.11")
    if not toolkit:
        choices["direct"].append("Load CANN 8.5.1 set_env.sh / 请加载 CANN 8.5.1 环境")
    if not docker_python:
        choices["docker"].append("Provide python3 3.10+ / 需要 python3 3.10 以上版本")
    if not docker_binary or not driver:
        choices["docker"].append("Check Docker CLI and host Ascend driver / 请检查本机 Docker 命令与昇腾驱动")
    mode=next((key for key in ("direct","docker") if not choices[key]),None)
    return dict(release=REL,suggested_mode=mode,missing=choices,kit_present=entry,linux_arm64=linux_arm,
                visible_cards=None if boards is None else len(boards),idle_checked=False,
                inventory_verified=False,daemon_checked=False)


def plan(origin):
    import shutil, subprocess
    base=Path(os.environ.get("ASCENDVOX_KIT_HOME",Path.home()/".local/share/ascendvox-kits"))
    arm=sys.platform=="linux" and os.uname().machine=="aarch64"
    found={m:(base/REL/k/entry).is_file() or (origin/(k+".tar")).is_file()
           for m,(k,entry,_,_) in KIT.items()}
    boards=None
    if arm and shutil.which("npu-smi"):
        try:
            # Match Direct's driver search order in fresh SSH shells. Only
            # npu-smi needs these paths here, not the launcher or Docker CLI.
            smi_env=os.environ.copy()
            lib="/usr/local/Ascend/driver/lib64"
            paths=[lib+"/common",lib+"/driver",lib]
            if smi_env.get("LD_LIBRARY_PATH"):
                paths.append(smi_env["LD_LIBRARY_PATH"])
            smi_env["LD_LIBRARY_PATH"]=os.pathsep.join(paths)
            # Keep all process information private. Display only a device count.
            check=subprocess.run(["npu-smi","info"],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL,timeout=15,env=smi_env)
            if check.returncode==0 and len(check.stdout)<1<<20:
                raw=check.stdout.decode("ascii","ignore")
                boards=[(m,h) for m,h in re.findall(r"^\|\s*\d+\s+(\S+)\s*\|\s*(\S+)\s*\|",raw,re.M)
                        if not m.isdigit()]
        except (OSError,subprocess.TimeoutExpired):
            pass
    def python3():
        try:
            return subprocess.run(["python3","-IBS","-c","import sys;sys.exit(sys.version_info<(3,10))"],
                    stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                    timeout=10).returncode==0
        except (OSError,subprocess.TimeoutExpired):
            return False
    import importlib.util
    direct=sys.version_info[:2]==(3,11) and sys.implementation.name=="cpython" and importlib.util.find_spec("venv") is not None
    cann=bool(os.environ.get("ASCEND_HOME_PATH")) or any(
        Path("/usr/local/Ascend",kind,"set_env.sh").is_file() for kind in ("ascend-toolkit","cann"))
    return recommendations(os.environ,found,{m:item[3] for m,item in KIT.items()},linux_arm=arm,
        boards=boards,python=direct,toolkit=cann,docker_python=python3(),
        docker_binary=shutil.which("docker") is not None,driver=Path("/usr/local/Ascend/driver").is_dir())


def choose(origin,argv):
    import json
    automatic=argv[1]=="transcribe"
    if automatic:
        require(len(argv)>=4 and all(Path(v).is_absolute() for v in argv[2:4]),
                "Use transcribe MODEL AUDIO [options], with absolute paths. 请给出模型、录音绝对路径。")
    else:
        require(argv[2:] in ([],["--json"]),"Use plan or plan --json / 用法为 plan 或 plan --json")
    info=plan(origin)
    mode=info["suggested_mode"]
    if not automatic:
        if argv[2:]:
            print(json.dumps(info,ensure_ascii=False))
        else:
            print("AscendVox",REL,"· Suggested mode / 建议方式",mode or "—")
            for key,reasons in info["missing"].items():
                print(key,"·"," · ".join(reasons) or "Candidate / 可选")
            print("The selected command checks availability and integrity before use."
                  " 执行时另行核验文件和设备空闲状态。")
            if mode:
                print("bash ascendvox.sh transcribe /srv/models/whisper /srv/audio/call.wav")
        return None
    if not mode:
        for key,reasons in info["missing"].items():
            print(key,"·"," · ".join(reasons),file=sys.stderr)
        raise ValueError("No matching route. Run plan for details. 请先运行 plan。")
    print("Selected / 已选择",mode,file=sys.stderr,flush=True)
    return [argv[0],mode,"transcribe"]+(["--model"] if mode=="direct" else [])+argv[2:]



def main():
    argv=sys.argv[1:]
    origin=Path(argv[0]).resolve(strict=True).parent
    mode=argv[1]
    require(sys.version_info>=(3,10),"Launcher requires Python 3.10+. 启动脚本需要 Python 3.10 以上版本。")
    if mode in ("plan","transcribe"):
        argv=choose(origin,argv)
        if argv is None:
            return
        mode=argv[1]
    kind,entry,archive,inventory=KIT[mode]
    require(os.environ.get("ASCENDVOX_RELEASE_SHA256",inventory)==inventory,
            "Wrong ASCENDVOX_RELEASE_SHA256 for this kit. 环境中指定了另一归档的清单摘要，请核对版本和入口。")
    base=private(Path(os.environ.get("ASCENDVOX_KIT_HOME",Path.home()/".local/share/ascendvox-kits")))
    root=private(base/REL)/kind
    lock=os.open(root.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not root.exists():
            print(f"Checking and unpacking {kind}.tar / 正在校验并解包。",file=sys.stderr,flush=True)
            install(root,origin/(kind+".tar"),kind,archive,inventory)
        private(root)
        pins=expected(root,inventory)
        for file in (entry,"avctl.py") if mode=="direct" else (entry,):
            require(pin(root/file)==pins[file],"Entry point changed. 启动程序发生变化，拒绝执行。")
    finally:
        os.close(lock)
    print(f"Entry verified / 已核验入口 {root}",file=sys.stderr,flush=True)
    os.environ["ASCENDVOX_RELEASE_SHA256"]=inventory
    os.dup2(3,0)
    os.close(3)
    os.execvp("bash",["bash",str(root/entry),*argv[2:]])

try:
    main()
except (OSError,ValueError,KeyError,EOFError,tarfile.TarError) as err:
    reason=str(err) if type(err) is ValueError else "Check archive, directory permissions and disk space. 请检查交付包、解包目录权限和可用磁盘空间。"
    print("AscendVox startup failed / 无法启动。"+reason,file=sys.stderr)
    sys.exit(2)
PYTHON
