"""AscendVox offline installer and local service manager for a single visible 910B3."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import signal
import shutil
import subprocess as sp
import sys
import tempfile
import time
import wave
import tarfile
import zipfile
import zipimport

ROOT = Path(__file__).resolve().parent
KIT = "AscendVox-910B3-ARM64.pyz"
VERSION = "ascendvox-customer-v1"
SHA = re.compile("[a-f0-9]{64}")
MODEL = re.compile(r"(wsp|lv3)-[0-9a-f]{64}")
TIMEOUT = 1200
LAB_PORTS = (288, 320, 384, 448, 512)
LOCAL_TOOLS = {
    "recommend-short": ("tools/recommend_short.py", "按质量与逐路时延比较已有短句压测结果，无需设备"),
    "tune-short": ("tools/tune_short.py", "对照普通与短窗识别，按标注质量和耗时选择离线配置"),
    "score": ("tools/regional_score.py", "按标注分组统计 batch 词错率、字错率与漏识，无需设备"),
    "short-pool": ("examples/short_pool.py", "把多条短录音分给本机服务，可按整秒提交预览"),
}


class Problem(Exception):
    """A diagnostic with no customer content or environment values."""


def check(ok, why):
    if not ok:
        raise Problem(why)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unique(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "JSON 字段重复。请核对文件。")
    return result


def read(path, limit=4 << 20, *, expected=None):
    check(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit,
          "找不到完整的运行记录。请检查输出目录及启动日志。")
    raw = path.read_bytes()
    if expected is not None:
        check(hashlib.sha256(raw).hexdigest()==expected,"文件摘要不符。请核对原始调优报告。")
    data = json.loads(raw, object_pairs_hook=unique)
    check(isinstance(data, dict), "运行记录格式错误。")
    return data


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def show(**data):
    print(json.dumps(data, ensure_ascii=False, sort_keys=True), flush=True)


def release(base, required=()):
    listing = base / "SHA256SUMS"
    check(listing.is_file() and not listing.is_symlink() and listing.stat().st_size <= 2 << 20,
          "缺少发行清单。请完整解包到新目录。")
    pin = os.environ.get("ASCENDVOX_RELEASE_SHA256")
    check(pin is None or pin == sha(listing), "发行清单与提供的可信摘要不符。请重新取得原包。")
    files = {}
    for line in listing.read_text(encoding="utf-8").splitlines():
        value, name = line.split("  ", 1)
        check(SHA.fullmatch(value) and name not in files and name != "SHA256SUMS"
              and "\\" not in name and ":" not in name
              and all(s not in ("", ".", "..") for s in name.split("/")), "发行清单格式错误。")
        files[name] = value
    check({KIT,"start.sh","avctl.py","RELEASE.json",*required} <= files.keys(), "缺少离线版程序文件。")
    for name, value in files.items():
        path = base / name
        check(path.is_file() and path.resolve() == path and sha(path) == value,
              "发行文件校验失败。请重新取得原包并核对 SHA256SUMS。")
    r = read(base / "RELEASE.json")
    check(r["schema"] == VERSION and r["arm_kit_sha256"] == files[KIT]
          and SHA.fullmatch(r["app_inventory_sha256"]) and SHA.fullmatch(r["app_archive_sha256"])
          and re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,63}", r["release_id"])
          and all(re.fullmatch("[0-9a-f]{40}",r[k]) for k in ("commit","tree")),
          "发行版本信息不完整或与归档不匹配。")
    return r


def private(root):
    check(root.is_absolute() and root != Path("/") and root.resolve() == root and ".." not in root.parts
          and ":" not in str(root) and str(root).splitlines() == [str(root)] and str(root).strip() == str(root),
          "ASCENDVOX_HOME 需要独立的绝对路径，不能有冒号、换行或符号链接。")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    s = root.stat()
    check(s.st_uid == os.getuid() and s.st_mode & 0o077 == 0 and root.is_dir() and not root.is_symlink(),
          "请指定当前用户专属的目录，权限为 700。不会修改已有权限。")
    return root


@contextmanager
def lock(home):
    fd = os.open(home / "control.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Problem("本目录有命令正在执行。请等待该命令完成。") from None
        yield fd
    finally:
        os.close(fd)


class BusyCard(Problem):
    """A healthy, identifiable single card which has not returned to idle."""

    def __init__(self, slot):
        super().__init__("设备仍在忙或显存占用已达 20%。请检查 npu-smi info 或本服务 status，不会停止其他任务。")
        self.slot = slot


def card_from(text):
    cards = re.findall(r"^\|\s*(\d+)\s+(\S+)\s*\|\s*(\S+)\s*\|", text, re.M)
    # Chip + numeric device rows identify the bus, never a second NPU.
    cards = [row for row in cards if not row[1].isdigit()]
    check(len(cards) == 1 and cards[0][1] == "910B3" and cards[0][2] == "OK",
          "请只映射一张健康的 910B3。多卡宿主机请选 Docker 版。")
    slot = cards[0][0]
    matches = re.findall(r"^\|\s*No running processes found in NPU (\d+)\s*\|\s*$", text, re.M)
    loads = re.findall(r"^\|\s*\d+(?:\s+\d+)?\s*\|\s*[\da-fA-F:]+[.]\d+\s*\|"
                       r"\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)\s*\|\s*$", text, re.M)
    processes = re.findall(r"^\|\s*(\d+)\s+\d+\s*\|\s*\d+\s*\|", text, re.M)
    check(len(loads)==1 and (
          (matches == [slot] and not processes)
          or (not matches and set(processes) == {slot})),
          "无法确认设备空闲。请检查 npu-smi info 或本服务 status，不会停止其他任务。")
    compute,used,total=map(int,loads[0])
    check(0 <= compute <= 100 and 0 <= used <= total and total > 0, "npu-smi 负载或显存读数异常。")
    if processes or compute or 5*used >= total:
        raise BusyCard(int(slot))
    return int(slot)


def available():
    check(sys.version_info[:2] == (3,11) and sys.implementation.name == "cpython"
          and sys.platform == "linux" and os.uname().machine == "aarch64",
          "直通版需要 Linux ARM64 与 CPython 3.11。")
    check(os.environ.get("ASCEND_HOME_PATH"), "未加载 CANN。请先加载对应的 set_env.sh。")
    check(shutil.which("npu-smi"), "找不到 npu-smi。请检查驱动及容器映射。")
    # Driver counters can outlive a just-finished install or serial baseline.
    deadline=time.monotonic()+6
    expected=None
    for attempt in range(6):
        result=sp.run(["npu-smi","info"], stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.DEVNULL, timeout=20)
        check(result.returncode == 0 and len(result.stdout) < 1 << 20, "npu-smi info 失败。请检查驱动和设备。")
        try:
            slot=card_from(result.stdout.decode("ascii","ignore"))
        except BusyCard as busy:
            check(expected in (None,busy.slot), "等待期间设备映射改变。请重新确认。")
            if attempt == 5 or time.monotonic()+1 > deadline:
                raise
            expected=busy.slot
            time.sleep(1)
        else:
            check(expected in (None,slot), "等待期间设备映射改变。请重新确认。")
            return slot


def field_code(base):
    # Only entered after checking the complete kit against the release.
    archive = base / KIT
    code = zipimport.zipimporter(str(archive)).get_code("__main__")
    module = {"__name__":"ascendvox_field","__file__":str(archive)}
    exec(code, module)
    return module


def fresh(base, label):
    private(base)
    return Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S")+"-"+label+"-",dir=base))


def control(home, name):
    return home / (name+".json")


def site_key(info):
    return info["arm_kit_sha256"]


def check_python(installation):
    check(str(Path(sys.executable).resolve()) == installation["interpreter"]
          and sha(Path(sys.executable).resolve())==installation["interpreter_sha256"]
          and str(Path(os.environ["ASCEND_HOME_PATH"]).resolve()) == installation["cann"],
          "解释器或 CANN 路径已变化。请运行 install --fresh 重新建立独立环境。")


def inventory(root):
    # Validate actual payload on each invocation. Only the owned program and
    # dependency paths are included, never user models, inputs or execution logs.
    import stat
    total = hashlib.sha256()
    for name in ("app","validation","opt","demo","deployment","python"):
        folder = root/name
        check(folder.is_dir() and not folder.is_symlink(), "安装不完整，请使用 install --fresh。")
        for f in sorted(folder.rglob("*")):
            info=f.lstat()
            if stat.S_ISDIR(info.st_mode):
                continue
            if stat.S_ISLNK(info.st_mode):
                check(name == "python", "安装中出现了未受信的符号链接。")
                value = "link="+os.readlink(f)
            else:
                check(stat.S_ISREG(info.st_mode), "检测到不支持的安装文件类型。")
                value = sha(f)
            total.update(json.dumps([str(f.relative_to(root)),stat.S_IMODE(info.st_mode),value],ensure_ascii=True).encode()+b"\n")
    return total.hexdigest()


def child_env():
    env = os.environ.copy()
    for key in ("ASCENDVOX_CPU_ONLY","TORCH_DEVICE_BACKEND_AUTOLOAD","PYTHONOPTIMIZE","PYTHONPATH",
                "PYTHONHOME","PYTHONUSERBASE","PYTHONPYCACHEPREFIX","PYTHONSAFEPATH",
                "ASCENDVOX_EAGER_FRONTEND","WHISPER_REGISTRY","VIRTUAL_ENV","WHISPER_BOOTLOG",
                "ASCENDVOX_DUAL_SHORT_CONNECTIONS"):
        env.pop(key,None)
    env.update(PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false",
               HF_DATASETS_OFFLINE="1", ASCENDVOX_OFFLINE="1")
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        env[key] = "1"
    return env


def command(python, app, env, run, label, args, *, json_output=True, timeout=TIMEOUT):
    log=run/(label+".log")
    with log.open("xb") as fd, (run/(label+".err")).open("xb") as err:
        rc = sp.run([str(python),"-Bu",str(app / "asr.py"),*map(str,args)],cwd=run,env=env,
                    timeout=timeout, stdin=sp.DEVNULL,stdout=fd,stderr=err).returncode
    check(rc==0, f"{label} 执行失败（退出 {rc}）。请在本机检查 {log} 和同名 .err 文件。")
    if json_output:
        return read(log)


def app_check(python, app, env, run, release_info, npu):
    data=command(python,app,env,run,"doctor",["doctor",*(["--npu"] if npu else [])])
    check(data["ok"] is True and data["integrity"]==release_info["app_inventory_sha256"],
          "程序清单或设备检查失败。请确认 CANN 和驱动兼容。")
    return data


def installation(home, base, info, run, force=False):
    """Create a unique private environment. Only a fully verified install becomes reusable."""
    code = field_code(base)
    key = site_key(info)
    index=private(home / "installs")/(key+".json")
    store=private(home / "versions")
    env=child_env()
    if not index.exists() or force:
        check(shutil.disk_usage(store).free >= (3 << 30), "安装至少需要 3 GiB 可写空间，模型与结果另计。")
        folder=fresh(store,key[:16])
        print(f"正在安装 {info['release_id']}，依赖来自已校验的离线包。",file=sys.stderr,flush=True)
        check(code["unpack"](base/KIT,folder), "缺少 ARM64 离线依赖。")
        check((folder/"validation/tools/accept_whisper.py").is_file()
              and (folder/"demo/source.json").is_file(), "此发行包缺少演示模型或验收工具。")
        python = code["acceptance_python"](folder,"910B3",env)
        (folder/"dependencies.tar.gz").unlink()
        shutil.copytree(folder/"app",folder/"validation/app",copy_function=os.link)
        record=dict(folder=folder.name, release=info["release_id"], kit=key,
                    interpreter=str(Path(sys.executable).resolve()),
                    interpreter_sha256=sha(Path(sys.executable).resolve()),
                    cann=str(Path(os.environ["ASCEND_HOME_PATH"]).resolve()),
                    installed=time.time_ns())
        app_check(python,folder/"app",env,run,info,True)
        record["payload"]=inventory(folder)
        save(index,record)
    else:
        record=read(index)
        name=record["folder"]
        check(record["kit"]==key and type(name) is str and re.fullmatch("[a-z0-9_-]+",name)
              and (store/name).resolve()==store/name, "安装回执无效。请运行 install --fresh。")
        check_python(record)
        folder=private(store/name)
        check(record["payload"]==inventory(folder), "安装文件已变化。请运行 install --fresh 修复并保留旧目录。")
        env["LD_LIBRARY_PATH"]=code["libraries"](folder/"opt/whisper/site",env)
    env.update(WHISPER_REGISTRY=str(private(home/"models")))
    return folder,env


def local_asset(path):
    p=path.expanduser().absolute()
    check(p.exists() and not p.is_symlink() and p.resolve(strict=True)==p,
          "模型或元数据路径不存在或包含链接。请给出原始本地路径。")
    return p


def registration(args, root, env, run):
    demo = getattr(args,"demo",False) or args.action=="demo"
    python, app = root/"python/bin/python",root/"app"
    if getattr(args,"registered",None) is not None:
        path=local_asset(args.registered)
        check(MODEL.fullmatch(path.name) and (path/"model.json").is_file(),
              "请传入 register 返回的完整模型目录。")
        expected=getattr(args,"expect_id",None)
        check(expected is None or expected==path.name,"注册模型编号与 --expect-id 不符。")
        return path
    folder = root/"demo/model" if demo else local_asset(args.model)
    command_args=["register","--registry",env["WHISPER_REGISTRY"],"--source",folder]
    if demo:
        command_args+=["--expect-sha256",read(root/"demo/source.json")["weight_sha256"]]
    languages=getattr(args,"languages",None)
    pin=getattr(args,"expect_sha256",None)
    if languages is not None:
        command_args+=["--languages",*languages]
    if pin is not None:
        command_args+=["--expect-sha256",pin]
    if getattr(args,"metadata",None):
        check(not demo,"演示使用包内的词表与配置。")
        command_args+=["--metadata",local_asset(args.metadata)]
    if getattr(args,"expect_id",None):
        command_args+=["--expect-id",args.expect_id]
    result=command(python,app,env,run,"register",command_args)
    check(languages is None or result.get("languages")==sorted(languages),"注册回执与所选语种不符。")
    check(pin is None or result.get("verified_source_sha256")==pin,"注册回执与源权重摘要不符。")
    path=Path(result["root"])
    check(MODEL.fullmatch(result["model_id"]) and path.name == result["model_id"]
          and (not getattr(args,"expect_id",None) or args.expect_id==path.name)
          and path.resolve(strict=True) == Path(env["WHISPER_REGISTRY"])/path.name,
          "请检查注册目录、词表与模型标识。")
    return path


def diagnostic(root,env,run,model):
    verify = run/"verification"
    python = root/"python/bin/python"
    command(python,root/"app",env,run,"demo",
            ["verify-model","--registered",model,"--expect-id",model.name,"--device","910B3",
             "--engine","eager","--manifest",root/"demo/order.jsonl","--run",verify,
             "--timeout",str(TIMEOUT)],json_output=False,timeout=3*TIMEOUT)
    r=read(verify/"acceptance.json")
    check(r["device"]=="910B3" and r["model_id"]==model.name and r["engine"]=="eager"
          and r["offline"]==4 and r["online"]==8 and r["equal"] is True and not r["differences"]
          and r["stopped_cleanly"] is True,"单卡离线与两个端口的验证未通过。请保留运行记录。")
    grading = dict(env, PYTHONPATH=str(root/"app"))
    with (run/"speech.json").open("xb") as out, (run/"speech.err").open("xb") as err:
        sp.run([python,"-B",root/"deployment/field/demo.py",root/"demo/source.json",
                verify/"batch/outputs/000.jsonl"],stdin=sp.DEVNULL,stdout=out,stderr=err,env=grading,
               cwd=run,timeout=60,check=True)
    evidence=read(run/"speech.json")
    check(evidence["passed"] is True,"四条演示录音的词错误率未达到自检门槛。")
    return dict(offline=4,online=8,model_id=model.name,wer=evidence["wer"],example=str(root/"demo/sample-0.wav"))


def live_path(home,record):
    name=record["run"]
    check(isinstance(name,str) and re.fullmatch(r"[0-9]{8}-[0-9]{6}-up-[a-z0-9_-]{8}",name),
          "服务目录与本工具生成的运行编号不符。请人工核对本地记录。")
    check(re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{16}-[a-z0-9_-]{8}",record["install"])
          and MODEL.fullmatch(record["model"]) and type(record["pid"]) is int and record["pid"]>0,
          "服务身份记录无效。请检查启动目录。")
    run=home/"runs"/name
    live=run/"live"
    check(live.resolve()==live and run.is_dir() and run.stat().st_uid==os.getuid(),
          "服务目录已更换或无法访问。")
    check(read(run/"owner.json")==record, "启动记录不一致，不会控制此服务。")
    return live


def verify_owner(home,record,*,need_health=True,second=False):
    live=live_path(home,record)
    item=record
    if second:
        live=live.with_name("live-2")
        item=record["peer"]
        check(live.resolve()==live and type(item) is dict and type(item["pid"]) is int
              and item["pid"]>0 and item["pid"]!=record["pid"],"第二个进程的身份或路径异常。")
    ready=read(live/"ready.json")
    check(ready["mode"]=="eager" and ready["pid"]==item["pid"] and ready["model"]==record["model"]
          and ready["execution_plan"]["device"]=="910B3"
          and ready["execution_plan"]["model_id"]==record["model"]
          and sha(live/"ready.json")==item["ready_sha256"],"服务身份已变化，不会操作此服务。")
    if need_health:
        check(not (live/"exit.json").exists(), "进程已退出。请用 stop 排空其余服务。")
        script=home/"versions"/record["install"]/"app/service_health.py"
        check(script.resolve()==script and sha(script)==record["health_sha256"],"健康检查程序已变化。")
        with zipfile.ZipFile(ROOT/KIT) as archive:
            pins=json.loads(archive.read("manifest.json"),object_pairs_hook=unique)
        check(pins["app/service_health.py"]==record["health_sha256"],
              "服务健康检查与发行文件不匹配。")
        test=sp.run([sys.executable,"-IBS",script,live/"ready.json"], stdin=sp.DEVNULL,stdout=sp.DEVNULL,
                    stderr=sp.DEVNULL,timeout=10)
        check(test.returncode==0, "双端口健康核验失败。请检查本次启动目录内的服务日志。")
    return live,ready


def owners(home,record,*,need_health):
    pair=[verify_owner(home,record,need_health=need_health)]
    if "peer" in record:
        pair.append(verify_owner(home,record,need_health=need_health,second=True))
        a,b=(ready for _,ready in pair)
        check(all(a[k]==b[k] for k in ("execution_plan","languages","batch_size","batch_wait_ms","queue_capacity"))
              and len(a["ports"])==len(b["ports"])==2 and len(set(a["ports"]+b["ports"]))==4,
              "两个进程的执行计划、语种或监听端口不一致。")
    return pair


def exits(members):
    results=[]
    for live,ready in members:
        path=live/"exit.json"
        final=None
        if path.exists() or path.is_symlink():
            final=read(path)
            check(all(final[k]==ready[k] for k in ("pid","model","ports")),
                  "服务退出身份不符，请人工核对运行记录。")
        results.append(final)
    return results


def active(home):
    pointer=control(home,"active-service")
    if not pointer.exists():
        return None
    value=read(pointer)
    done=exits(owners(home,value,need_health=False))
    if all(done):
        if any(final.get("stopped_cleanly") is not True for final in done):
            print("上次服务异常退出，已保留现场日志。",file=sys.stderr)
        return None
    return value


def missing_owner(pid):
    # A null signal performs a PID existence check only. Any uncertainty blocks recovery.
    check(type(pid) is int and 0<pid<=2147483647,"服务进程记录无效。")
    try:
        os.kill(pid,0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def recover(home,record,expected):
    members=owners(home,record,need_health=False)
    live=members[0][0]
    check(expected.expanduser().absolute()==live, "需要提供上次 up 返回的完整 run 路径。")
    def absent():
        return not all(exits(members)) and all(missing_owner(r["pid"]) for _,r in members)
    check(absent(), "仍有进程在运行或身份不确定。请使用 status 或 stop。")
    available()
    pointer=control(home,"active-service")
    check(read(pointer)==record and owners(home,record,need_health=False)==members and absent(),
          "服务状态已改变，请重新核对。")
    archived=live.parent/"abandoned-service.json"
    check(not archived.exists() and not archived.is_symlink(), "已有隔离记录。")
    # Keep the last owner, logs and ready record. No signal or stop marker.
    os.rename(pointer,archived)
    return dict(state="recovered",archived=str(archived),clean_exit_verified=False)


def stop(home,record):
    members=owners(home,record,need_health=False)
    live=members[0][0]
    done=exits(members)
    flags=[folder/"STOP" for folder,_ in members]
    check(all(not p.is_symlink() and (not p.exists() or p.is_file()) for p in flags),
          "拒绝通过链接或异常文件发出停机请求。")
    # Stop every surviving owner before waiting, even if its peer crashed.
    for flag,(_,ready),final in zip(flags,members,done,strict=True):
        if final is None and not missing_owner(ready["pid"]) and not flag.exists():
            with flag.open("xb"):
                pass
    end=time.monotonic()+180
    while time.monotonic()<end:
        done=exits(members)
        if all(final or missing_owner(r["pid"]) for (_,r),final in zip(members,done,strict=True)):
            # A worker can exit between reading its receipt and probing its PID.
            if not all(done):
                done=exits(members)
            check(all(done),f"进程已消失但缺退出回执。请核对设备后使用 recover --run {live}。")
            check(all(final.get("stopped_cleanly") is True for final in done),
                  "未能确认全部进程正常排空，请检查 exit.json。")
            return dict(state="stopped",model_id=record["model"],run=str(live))
        time.sleep(.25)
    raise Problem("排空等待超时。请检查该次服务日志，没有强制结束进程。")


def cancel_launch(run,second=False):
    # If the child has not entered its exclusive mkdir yet, reserve the name
    # first. It must then fail at mkdir. Otherwise the server sees STOP.
    live=run/("live-2" if second else "live")
    check(live.resolve()==live and run.stat().st_uid==os.getuid(),
          "本次运行目录已变化，无法安全取消。")
    live.mkdir(mode=0o700,exist_ok=True)
    check(not live.is_symlink() and live.is_dir() and live.stat().st_uid==os.getuid(),
          "服务目录已变化，无法安全取消。")
    flag=live/"STOP"
    if not flag.exists():
        with flag.open("xb"):
            pass


SHORT_FLAGS=["--encoder-attention","short-graph","--decoder-mode","vector-graph","--eos-interval","4"]


def short_profile(path, model_id, *, expected=None, calibration=None, with_frames=False):
    check(path.is_file() and path.resolve()==path and 0<path.stat().st_size<=4<<20,
          "请提供完整的本地短窗校准文件，路径不能包含链接。")
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    check(expected is None or digest==expected,"短窗校准文件已更改。请核对保存的 SHA256。")
    data=json.loads(raw.decode("utf-8"),object_pairs_hook=unique)
    json.dumps(data,allow_nan=False)  # Reject non-finite fitted values even when the file digest matches.
    check(type(data) is dict and data.get("model_id")==model_id and data.get("method")=="position_fit4_v1"
          and type(data.get("teacher_rows")) is int and data["teacher_rows"]==4
          and type(data.get("calibration_sha256")) is str and SHA.fullmatch(data["calibration_sha256"])
          and (calibration is None or data["calibration_sha256"]==calibration),
          "短窗校准文件与注册模型、方法或前四条录音不符。")
    frames={"whisper-c288-v1":288,"whisper-c256-v1":256,"whisper-c256-lab-v1":256}.get(data.get("schema"))
    check(frames is not None and all(type(data.get(k)) is list and len(data[k])==frames-212
                                     for k in ("positions","mass")),
          "短窗校准版本与代表位置数量不符。")
    return (digest,frames) if with_frames else digest


def short_flags(args,model):
    flags=[*SHORT_FLAGS]
    if getattr(args,"short_repeat_guard",False):
        flags.append("--short-repeat-guard")
    if args.short_profile is None:
        args.short_frames=288
        return [*flags,"--short-positions","graded"]
    path=args.short_profile.expanduser().absolute()
    digest,args.short_frames=short_profile(path,model.name,expected=args.short_profile_sha256,with_frames=True)
    return [*flags,"--short-profile",str(path),"--short-profile-sha256",digest]


def check_short_plan(plan,digest=None,guard=False,frames=288):
    window=plan.get("short_window",{})
    check(type(window) is dict and plan.get("eager_frontend")=="npu-dft" and plan.get("dtype")=="float16"
          and plan.get("encoder_trial",{}).get("mode")=="short-graph"
          and plan["encoder_trial"].get("format_request")=="allow_internal_format=False"
          and plan.get("decoder_trial",{}).get("mode")=="vector-graph" and plan.get("eos_interval")==4
          and window.get("method")==("position_fit4_v1" if digest else "graded_5_2_v1")
          and plan.get("short_repeat_guard")==("periodic_suffix_20_v1" if guard else None)
          and window.get("profile_sha256")==digest
          and (frames==288 or (frames==256 and digest)) and window.get("rows")==frames
          and window.get("npu_dft_frames")==448
          and (window.get("min_samples"),window.get("max_samples"))==(16000,64000),
          "实际短窗配置与请求不符。")


def short_driver(args):
    """Preflight extended listeners, before claiming a card. Never change the host limit."""
    cap=args.connections_per_port
    if cap<=128:
        return "threads"
    import resource
    limit,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    # Each worker owns two listeners with four control slots each.
    if cap in LAB_PORTS:
        check(hard==resource.RLIM_INFINITY or hard>=2*(cap+4)+32,
              f"进程文件数硬上限 {hard} 不足以支持两个实验端口。")
        check(limit==resource.RLIM_INFINITY or limit>=cap+32,
              f"回放进程可用文件数 {limit} 不足以逐路保持连接。")
        return "quad-asyncio"
    check(limit==resource.RLIM_INFINITY or limit>=2*(cap+4)+16,
          f"每进程可打开文件数 {limit} 不足以支持两个扩展端口，请降低每端口连接数。")
    lanes=getattr(args,"lanes",0)
    # Keep the measured 1024-lane split on high-limit hosts as well.
    split=lanes==1024 or (limit!=resource.RLIM_INFINITY and lanes+16>limit)
    return "dual-threads" if split else "threads"


def confirm_launch(args,ready):
    ports=ready["ports"]
    plan=ready["execution_plan"]
    check(ready["batch_size"]==args.batch_size and ready["queue_capacity"]==args.queue_capacity
          and ready["batch_wait_ms"]==args.batch_wait_ms and plan.get("online_warmup")=="silence_all_widths_v1"
          and type(ports) is list and len(ports)==2 and all(type(p) is int and 0<p<=65535 for p in ports)
          and ports[0]!=ports[1] and (args.ports==[0,0] or args.ports==ports),
          "服务批处理、预热或监听端口与请求不符。")
    cap=args.connections_per_port
    check(ready.get("wide_listener_limit")==(cap+4 if cap>64 else None),
          "实际端口连接上限与启动参数不符。")
    if cap>128:
        import resource
        soft=resource.prlimit(ready["pid"],resource.RLIMIT_NOFILE)[0]
        used=len(os.listdir(f'/proc/{ready["pid"]}/fd'))
        check(soft==resource.RLIM_INFINITY or used+2*(cap+4)+8<=soft,
              f"服务预热后文件描述符余量不足，已用 {used}，上限 {soft}。请降低每端口连接数。")
    check(cap not in LAB_PORTS or ready.get("listener_transport")=="asyncio-http-v1",
          "实验端口没有启用逐路异步监听。")
    check(plan.get("preview_boost_ms")==getattr(args,"preview_boost_ms",None),
          "首段预览优先级与启动参数不符。")
    check(plan.get("early_eos")==getattr(args,"early_eos",None),
          "提前返回模式与启动参数不符。")
    if args.short_window:
        check_short_plan(plan,args.short_profile_sha256,getattr(args,"short_repeat_guard",False),
                         getattr(args,"short_frames",288))
    elif args.fast:
        check(plan["eager_frontend"]=="npu-dft" and plan["encoder_attention"]=="torch_npu.npu_fused_infer_attention_score"
              and plan.get("encoder_trial",{}).get("mode")=="fused-nd"
              and plan.get("decoder_trial",{}).get("mode")=="prefill-graph" and plan.get("eos_interval")==4,
              "实际加速路径与请求不符。")


def launch(home,info,root,env,run,model,args):
    opts=["online","--registered",str(model),"--expect-id",model.name,"--device","910B3","--engine","eager",
          "--batch-size",str(args.batch_size),"--queue-capacity",str(args.queue_capacity),
          "--batch-wait-ms",str(args.batch_wait_ms),"--warmup","--ports",*map(str,args.ports)]
    if args.short_window:
        opts+=short_flags(args,model)
        if args.connections_per_port>64:
            env=dict(env,ASCENDVOX_DUAL_SHORT_CONNECTIONS=str(args.connections_per_port))
        if getattr(args,"preview_boost_ms",None):
            opts+=["--preview-boost-ms",str(args.preview_boost_ms)]
        if getattr(args,"early_eos",None):
            opts+=["--early-eos",args.early_eos]
        env=dict(env, ASCENDVOX_EAGER_FRONTEND="npu-dft")
    elif args.fast:
        opts+=["--encoder-attention","fused-nd","--decoder-mode","prefill-graph","--eos-interval","4"]
        env=dict(env, ASCENDVOX_EAGER_FRONTEND="npu-dft")
    # One idle-card check immediately before starting the whole group.
    available()
    lives=[run/"live",run/"live-2"][:args.workers]
    children=[]
    committed=False
    previous={}
    def interrupt(*_):
        raise Problem("服务启动被中断。请检查本次运行记录。")
    try:
        if args.workers==2:
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                previous[sig]=signal.signal(sig,interrupt)
        for index,live in enumerate(lives):
            log=run/("service-2.log" if index else "service.log")
            with log.open("xb") as handle:
                children.append(sp.Popen([root/"python/bin/python","-Bu",root/"app/asr.py",*opts,"--run",str(live)],
                        cwd=run,env=env,stdout=handle,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True))
        deadline=time.monotonic()+TIMEOUT
        while not all((live/"ready.json").is_file() for live in lives):
            check(all(p.poll() is None for p in children),f"进程启动失败。请检查 {run} 中的服务日志。")
            check(time.monotonic()<deadline,f"等待服务超时。请检查 {run} 中的服务日志。")
            time.sleep(.35)
        receipts=[dict(pid=p.pid,ready_sha256=sha(live/"ready.json"))
                  for p,live in zip(children,lives,strict=True)]
        item=dict(**receipts[0],run=run.name,model=model.name,release=info["release_id"],
                  install=root.name,kit=site_key(info),fast=args.fast,short_window=args.short_window,
                  health_sha256=sha(root/"app/service_health.py"))
        if args.workers==2:
            item["peer"]=receipts[1]
        save(run/"owner.json",item)
        members=owners(home,item,need_health=True)
        for _,ready in members:
            confirm_launch(args,ready)
        check(all(p.poll() is None for p in children),"服务已退出。")
        save(control(home,"active-service"),item)
        committed=True
        return dict(state="ready",listeners=["http://127.0.0.1:"+str(p) for _,r in members for p in r["ports"]],
                    run=str(lives[0]),model_id=model.name,batch_size=args.batch_size,fast=args.fast,
                    short_window=args.short_window,**group_info(members))
    finally:
        for sig,handler in previous.items():
            signal.signal(sig,handler)
        if not committed:
            # Cover an interrupted Popen even when no child handle was returned.
            for i in range(len(lives)):
                if i>=len(children) or children[i].poll() is None:
                    try:
                        cancel_launch(run,second=i==1)
                    except (OSError,Problem):
                        print(f"无法安全取消 {lives[i]}，请核对运行记录。",file=sys.stderr)
            end=time.monotonic()+180
            for proc in children:
                try:
                    proc.wait(timeout=max(0,end-time.monotonic()))
                except sp.TimeoutExpired:
                    print(f"仍在等本次服务退出，请检查 {run}。",file=sys.stderr)


def group_info(members):
    info=dict(workers=2,runs=[str(live) for live,_ in members]) if len(members)==2 else {}
    if any("wide_listener_limit" in ready for _,ready in members):
        limit=members[0][1].get("wide_listener_limit")
        check(len(members)==2 and type(limit) is int and limit-4 in (128,192,256,*LAB_PORTS)
              and all(ready.get("wide_listener_limit")==limit and
              "short_window" in ready["execution_plan"] for _,ready in members),
              "两个短窗进程的端口连接上限不一致。")
        info.update(connections_per_port=limit-4,wide_listener_limit=limit)
        if limit-4 in LAB_PORTS:
            check(all(ready.get("listener_transport")=="asyncio-http-v1" for _,ready in members),
                  "两个进程没有使用同一实验监听方式。")
            info.update(listener_transport="asyncio-http-v1")
    boosts={ready["execution_plan"].get("preview_boost_ms") for _,ready in members}
    check(len(boosts)==1,"各进程的首段预览优先级不一致。")
    boost=boosts.pop()
    if boost:
        info["preview_boost_ms"]=boost
    modes={ready["execution_plan"].get("early_eos") for _,ready in members}
    check(len(modes)==1,"各进程的提前返回模式不一致。")
    mode=modes.pop()
    if mode:
        info["early_eos"]=mode
    window=members[0][1]["execution_plan"].get("short_window")
    if isinstance(window,dict) and window.get("profile_sha256"):
        info["short_profile_sha256"]=window["profile_sha256"]
    if members[0][1]["execution_plan"].get("short_repeat_guard"):
        info["short_repeat_guard"]=members[0][1]["execution_plan"]["short_repeat_guard"]
    return info


def from_listener(home, record, audio, language, side):
    from contextlib import closing
    members=owners(home,record,need_health=True)
    check(0<=side<2*len(members),"监听编号超出当前服务的端口范围。请查看 status。")
    _,ready=members[side//2]
    check(language in ready["languages"], "服务没有注册此语言。")
    with wave.open(str(audio),"rb") as f:
        check((f.getnchannels(),f.getframerate(),f.getsampwidth(),f.getcomptype()) == (1,16000,2,"NONE")
              and 0 < f.getnframes() <= 480000, "在线请求需要单声道、16 kHz、16 位 PCM WAV，最长 30 秒。")
        if record.get("short_window"):
            check(16000<=f.getnframes()<=64000,"本服务仅接受 1–4 秒短音频。其他时长请使用普通服务。")
        raw=f.readframes(f.getnframes())
        check(len(raw)==2*f.getnframes(),"WAV 有缺失样本。")
    rid="local-"+secrets.token_hex(12)
    with closing(http.client.HTTPConnection("127.0.0.1",ready["ports"][side%2],timeout=60)) as connection:
        connection.request("POST","/v1/transcribe",raw,headers={"Content-Type":"application/octet-stream",
                           "X-Request-Id":rid,"X-Language":language,"X-Model-Id":record["model"]})
        response=connection.getresponse()
        check(response.status==200,f"识别请求失败，HTTP {response.status}。请检查模型、语言、时长和服务负载。")
        data=response.read((4<<20)+1)
        check(0 < len(data) <= 4<<20,"响应过大或为空。")
    result=json.loads(data,object_pairs_hook=unique)
    check(type(result) is dict and result.get("model_id")==record["model"],"响应中的模型 ID 缺失或已变化。请核对本版本和服务。")
    check(result["request_id"]==rid and result["language"]==language and result["ok"] is True
          and result["eos"] is True and result["mode"]=="eager" and type(result["text"]) is str
          and result["error"] is None and type(result["tokens"]) is list
          and result["pcm_sha256"]==hashlib.sha256(raw).hexdigest(),"响应身份或音频校验失败。")
    return dict(model_id=result["model_id"],language=language,listener=side,text=result["text"])


def matched_file(path, expected, limit):
    check(isinstance(expected,str) and re.fullmatch("[0-9a-f]{64}",expected)
          and path.is_file() and path.resolve()==path and 0<path.stat().st_size<=limit,
          "验收文件或摘要缺失，请使用本机原始验收目录和独立保存的 SHA256。")
    raw=path.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==expected,"验收文件已更改。请勿复用。")
    data=json.loads(raw,object_pairs_hook=unique)
    check(type(data) is dict, "验收记录格式错误。")
    return data


def accepted_batch(root, model_id, receipt, digest):
    receipt=receipt.expanduser().absolute()
    check(receipt.name=="acceptance.json","请指定验收目录中的 acceptance.json。")
    a=matched_file(receipt,digest,8<<20)
    check(a["schema"]=="whisper-local-acceptance-v1" and a["device"]=="910B3"
          and a["profile"] in ("tune","tune-extended") and a["model_id"]==model_id
          and a["ok"] is True and a["issues"]==[] and a["cpu_functional_only"] is False
          and a["text_verified"] is True
          and a["app_sha256"]==sha(root/"app/SHA256SUMS")
          and a["bundle_sha256"]==sha(root/"validation/SHA256SUMS"),
          "只允许同一套件、同一模型在 910B3 上通过标注验收的自动搜索结果。")
    report=matched_file(receipt.parent/"review/comparison.json",a["comparison_sha256"],128<<20)
    candidate=report["candidate"]
    binding=candidate["binding"]
    selection=candidate["invocation"]["selection"]
    counts=selection["raw_tuning"]
    checked=a["tuning_text"]
    check(type(checked) is dict and type(counts) is dict
          and all(type(checked.get(k)) is int and type(counts.get(source)) is int
                  and checked[k]==counts[source]>0
                  for k,source in (("matched","calls"),("orders","orders"),("owners","owners"))),
          "验收回执与原始调优进程、订单或文本复核数量不一致。")
    frontend=a["frontend"]
    check(report["plan_id"]==a["plan_id"] and report["issues"]==[]
          and report["quality"]["passes_frozen_limits"] is True
          and report["quality"]["baseline_violations"]==[] and report["quality"]["violations"]==[]
          and report["text_verification"]["status"]=="verified"
          and binding["model_id"]==model_id and binding["device"]=="npu"
          and binding["route"]=="registered_eager" and binding["eager_frontend"]==frontend
          and frontend in ("full","compact","compact-stft","npu-dft")
          and selection["pcm_overlap"] is False and int(selection["batch_size"])==binding["batch_size"]
          and binding["batch_size"]==a["candidate"]["batch_size"],
          "验收条件不匹配。请核对冻结计划、调优回执和独立验收集。")
    path=receipt.parent/"tuning/selection.json"
    # The engine checks the exact bytes again, recomputes the selected operator
    # and validates the runtime binding before processing the new order.
    matched_file(path,selection["sha256"],4<<20)
    return frontend,path,selection


def short_languages(model):
    card=read(model/"model.json",32<<20)
    check(card["model_id"]==model.name and type(card["spec"]["prompts"]) is dict,"请检查注册模型与语种。")
    return card["spec"]["prompts"]


def bind_order(app, manifest, destination, *, short_languages=None, calibration=False):
    """Pin each decoded input before starting the owner, without duplicating audio."""
    import runpy
    manifest=manifest.expanduser().absolute()
    check(manifest.is_file() and manifest.resolve()==manifest, "请提供原始录音清单。")
    # This is the verified install's standard-library-only ingress reader.
    reader=runpy.run_path(str(app/"offline/ingest.py"))
    signed=[]
    seen=set()
    before=sha(manifest)
    with manifest.open("rb") as f,destination.open("x",encoding="utf-8") as out:
        for i,line in enumerate(f):
            item=json.loads(line,object_pairs_hook=unique)
            check(type(item) is dict and all(type(item.get(key)) is str and item[key]
                  for key in ("request_id","language","path")), f"第 {i+1} 行缺少编号、语种或文件名。")
            rid,lang=item["request_id"],item["language"]
            check(rid not in seen,f"第 {i+1} 行请求编号重复。")
            seen.add(rid)
            path=manifest.parent/item["path"]
            if short_languages is not None:
                check(lang in short_languages,f"第 {i+1} 行需要明确指定已注册的语种。")
            try:
                n,pcm=reader["header"](path,True)
            except (ValueError,EOFError,wave.Error) as exc:
                if short_languages is None:
                    raise
                raise Problem(f"第 {i+1} 行请用 1–4 秒的 16 kHz 单声道 PCM16 WAV。"
                              "普通 batch 最长 30 秒，更长录音请用 transcribe。") from exc
            if short_languages is not None:
                check(16000<=n<=64000,f"第 {i+1} 行不在 1–4 秒内。请更换录音或改用普通 batch。")
            digest=hashlib.sha256(pcm).hexdigest()
            check(reader["pcm_pin"](item) in (None,digest), f"第 {i+1} 行音频不符合原始摘要。")
            signed.append((i,rid,lang,n,digest))
            row=dict(request_id=rid,language=lang,path=str(path),pcm_sha256=digest)
            out.write(json.dumps(row,ensure_ascii=False)+"\n")
            if calibration and len(signed)==4:
                break
    if calibration:
        check(len({row[-1] for row in signed})==4,"校准需要前四行分别提供不同的 1–4 秒 PCM 音频。")
    check(signed and sha(manifest)==before, "清单为空或已变更。")
    return signed


def prepare_short(args,root,env,run,model):
    pinned=run/"pinned.jsonl"
    languages=short_languages(model)
    source=args.manifest
    selection={}
    if args.calibration_selection=="representative":
        # Use the same verified selector as tune-short. Re-open the chosen four
        # through the installed runtime to enforce their PCM pins before fitting.
        import runpy
        select=runpy.run_path(str(ROOT/LOCAL_TOOLS["tune-short"][0]))["representative_order"]
        source=run/"selected.jsonl"
        try:
            order=args.manifest.expanduser().absolute()
            check(order.is_file() and order.resolve()==order,"请提供原始录音清单。")
            _,_,selection["calibration_selection"]=select(order,source,languages=languages)
        except (OSError,ValueError,TypeError,EOFError,wave.Error) as exc:
            raise Problem("无法自动选样。请核对校准清单、注册语种和音频，需至少四段不同且非全零的 1–4 秒录音。") from exc
    signed=bind_order(root/"app",source,pinned,short_languages=languages,calibration=True)
    calibration=hashlib.sha256("".join(row[-1] for row in signed).encode("ascii")).hexdigest()
    folder=run/"fit"
    frames=getattr(args,"short_frames",288)
    choice=["--short-frames","256"] if frames==256 else []
    command(root/"python/bin/python",root/"app",env,run,"prepare-short",
            ["prepare-short","--registered",model,"--expect-id",model.name,*choice,"--manifest",pinned,"--run",folder],
            json_output=False)
    path=folder/"short-profile.json"
    digest,actual=short_profile(path,model.name,calibration=calibration,with_frames=True)
    check(actual==frames,"拟合文件的编码长度与请求不一致。")
    return dict(model_id=model.name,run=str(folder),short_frames=frames,short_profile=str(path),short_profile_sha256=digest,
                calibration_sha256=calibration,teacher_rows=4,**selection)


def confirm_short_batch(folder, summary, count, digest=None, limit=8, guard=False, frames=288):
    # The engine validates each capture before clean shutdown. Bind that work
    # to this order, including the actual width of the unpadded last batch.
    meta=read(folder/"metadata.json",32<<20)
    plan=summary["execution_plan"]
    width=min(count,limit)
    full,tail=divmod(count,width)
    repeats=len(summary["orders"])
    expected={str(width):full*repeats}
    if tail:
        expected[str(tail)]=repeats
    count*=repeats
    order=summary["orders"][0]
    check_short_plan(plan,digest,guard,frames)
    check(meta["model"]==summary["model"] and meta["execution_plan"]==plan
          and summary["plain_eager"] is True and plan["engine"]=="eager" and plan["dtype"]=="float16"
          and plan["batch_request"]==plan["batch_size"]==order["depth"]==width
          and order["policy"]==("serial" if width==1 else "duration"),
          "实际短窗配置或批宽不符。请检查本机运行记录。")
    encoder=summary["encoder_work"]
    decoder=summary["fixed_decoder"]
    work=summary["decoder_work"]
    check(summary["physical_widths"]==expected and all(type(n) is int for n in summary["physical_widths"].values())
          and summary["frontend"]==dict(mode="npu-dft",rows=count,compact_rows=count,prepared_rows=0,
                                        computed_frames=448*count)
          and encoder["mode"]=="short-graph" and encoder["physical_rows"]==count
          and encoder["format_request"]==plan["encoder_trial"]["format_request"]
          and encoder["batches"]==encoder["graph"]["replays"]==expected
          and decoder["mode"]=="vector-graph" and decoder["failed"] is False
          and {k:s["live"]["prefix_replays"] for k,s in decoder["slots"].items()}==expected
          and work["interval"]==4 and work["rows"]==count and work["batches"]==sum(expected.values())
          and work["decoder_steps"]==4*work["host_eos_checks"]>0
          and work["decoder_steps"]==work["batches"]+sum(s["live"]["replays"] for s in decoder["slots"].values())
          and work["row_steps"]==count+sum(int(k)*s["live"]["replays"] for k,s in decoder["slots"].items()),
          "短窗实际计算量、物理批宽或尾批回放与订单不符。")
    return expected


def confirm_repeats(folder, summary, signed, first_digest, empty, tokens):
    """Reconcile the physical batches of every repeat, including partial tails."""
    width=summary["execution_plan"]["batch_size"]
    start,ready,exit_ns=(summary[k] for k in ("start_ns","ready_ns","exit_ns"))
    check(all(type(t) is int for t in (start,ready,exit_ns,width)) and 0<start<=ready<=exit_ns and width>0,
          "重复下单的加载时钟或物理批宽异常。")
    indices=list(range(len(signed)))
    if width>1:
        indices.sort(key=lambda i:-signed[i][3])
    physical,outputs,elapsed={},[],[]
    prior=ready
    for i,order in enumerate(summary["orders"]):
        file=folder/"outputs"/f"{i:03d}.jsonl"
        # Identical complete JSONL binds the same PCM, row count, tokens and text.
        check(file.is_file() and file.resolve()==file and sha(file)==first_digest,
              f"第 {i+1} 单输出缺失或与首单不一致，请核对原始回执。")
        trace=read(file.with_suffix(".trace.json"),128<<20)
        rows=trace["rows"]
        begin,scheduled,last,finish=(order[k] for k in ("begin","scheduled","last_received","finish"))
        check(trace["summary"]==order and trace["fields"]==["index","submit","accepted","start","end","collect","code"]
              and order["number"]==i and order["depth"]==width and order["policy"]==("serial" if width==1 else "duration")
              and order["empty"]==empty and order["tokens"]==tokens and len(rows)==len(indices)
              and all(type(t) is int for t in (begin,scheduled,last,finish,order["number"],order["depth"]))
              and prior<=begin<=scheduled<=last<=finish<=exit_ns and begin<finish
              and order["elapsed_s"]==(finish-begin)/1e9, f"第 {i+1} 单计数、宽度或时间不符。")
        previous=scheduled
        for offset in range(0,len(rows),width):
            batch=rows[offset:offset+width]
            for idx,r in enumerate(batch,offset):
                check(isinstance(r,list) and len(r)==7 and all(type(t) is int for t in r)
                      and r[0]==indices[idx] and r[6]==200 and r[2:5]==batch[0][2:5]
                      and previous<=r[1]<=r[2]<=r[3]<=r[4]<=r[5]<=last,
                      f"第 {i+1} 单物理批次或行时钟异常。")
            previous=max(row[5] for row in batch)
            key=str(len(batch))
            physical[key]=physical.get(key,0)+1
        prior=finish
        outputs.append(str(file))
        elapsed.append(order["elapsed_s"])
    cold=(summary["orders"][0]["finish"]-start)/1e9
    check(summary["physical_widths"]==physical and all(type(n) is int for n in summary["physical_widths"].values())
          and summary["orders"][0]["cold_s"]==cold, "重复下单的物理尾批或首单时钟不符。")
    return dict(repeat_orders=len(outputs),outputs=outputs,output_sha256=first_digest,order_elapsed_s=elapsed,
                calls=summary["calls"],physical_widths=physical,load_s=(ready-start)/1e9,cold_first_order_s=cold)


def confirm_batch(folder, model_id, frontend, selected, signed, *, short_window=False,
                  short_profile_sha256=None, short_batch_size=8, short_repeat_guard=False, repeat_orders=1,
                  short_frames=288):
    summary=read(folder/"summary.json",32<<20)
    plan=summary["execution_plan"]
    check(summary["model"]==model_id==plan["model_id"] and summary["engine"]=="eager"
          and plan["device"]=="910B3" and plan["eager_frontend"]==frontend
          and summary["stopped_cleanly"] is True and len(summary["orders"])==repeat_orders,
          "实际运行设备、模型或批处理策略异常。请检查本地运行记录。")
    if selected is not None:
        meta=read(folder/"metadata.json",32<<20)
        check(meta["cache_key"]==selected["cache_key"] and plan["batch_size"]==int(selected["batch_size"]),
              "实际运行与验收时的计算配置不一致。")
    for order in summary["orders"]:
        check(order["all_complete"] is True and order["failed"]==order["no_eos"]==0
              and order["count"]*repeat_orders==summary["calls"]>0
              and order["sample_count"]==order["success_samples"]>0,
              "存在漏单或未完成的解码，请检查本机结果。")
    check(len(signed)*repeat_orders==summary["calls"],"结果数量与输入清单不符。")
    path=folder/"outputs/000.jsonl"
    count=samples=empty=tokens=0
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for expected,raw in zip(signed,f,strict=True):
            row=json.loads(raw,object_pairs_hook=unique)
            check(isinstance(row,dict) and type(row["index"]) is int and row["index"]==count
                  and (row["index"],row["request_id"],row["language"],row["samples"],row["pcm_sha256"])==expected
                  and row["ok"] is True and row["eos"] is True
                  and row["error"] is None and type(row["text"]) is str and type(row["samples"]) is int
                  and row["samples"]>0, "结果顺序错误或有请求未完成。")
            if repeat_orders>1:
                check(type(row["tokens"]) is list and all(type(t) is int for t in row["tokens"]),
                      "重复下单缺少逐条词元记录。")
                digest.update(raw)
                tokens+=len(row["tokens"])
                empty+=not row["text"].strip()
            count+=1
            samples+=row["samples"]
    check(all(count==o["count"] and samples==o["sample_count"] for o in summary["orders"]),
          "结果数量或音频长度与回执不符。")
    result=dict(model_id=model_id,run=str(folder),output=str(path),count=count,frontend=frontend,
                batch_size=plan["batch_size"],tuned=selected is not None)
    if repeat_orders>1:
        result.update(confirm_repeats(folder,summary,signed,digest.hexdigest(),empty,tokens))
    if short_window:
        widths=confirm_short_batch(folder,summary,count,short_profile_sha256,short_batch_size,short_repeat_guard,short_frames)
        result["short_frames"]=short_frames
        result.update(short_window=True,physical_widths=widths)
        if short_repeat_guard:
            result["short_repeat_guard"]=plan["short_repeat_guard"]
        if short_profile_sha256:
            result["short_profile_sha256"]=short_profile_sha256
    return result


def benchmark_inputs(manifest, rows, labels):
    """Replays use distinct 2–4 s WAVs. Validate metadata before capturing any service graphs."""
    expected={rid:(lang,pin) for _,rid,lang,_,pin in rows}
    with manifest.open(encoding="utf-8") as pinned:
        wav=all(Path(json.loads(line)["path"]).suffix.lower()==".wav" for line in pinned)
    check(wav and all(32000<=n<=64000 for _,_,_,n,_ in rows) and len({r[-1] for r in rows})==len(rows),
          "请为短句压测提供 2–4 秒且音频内容互异的单声道 PCM16 WAV。")
    if labels is None:
        return None
    digest=hashlib.sha256()
    with labels.open("rb") as source:
        for n,line in enumerate(source,1):
            digest.update(line)
            row=json.loads(line,object_pairs_hook=unique)
            key=row.get("request_id") if type(row) is dict else None
            check(type(key) is str and key in expected and type(row.get("reference")) is str
                  and row["reference"].strip(), f"第 {n} 条标注为空、重复或与清单编号不符。")
            lang,pin=expected.pop(key)
            check(row.get("language",lang)==lang and row.get("pcm_sha256",pin)==pin,
                  f"第 {n} 条标注与清单的语种或音频摘要不符。")
    check(not expected,"请给每条测试录音提供标注，或省略 --references。")
    return digest.hexdigest()


def bench_result(run, model_id, args, label_pin, rc):
    report=read(run/"audit.json")
    folder=run/"replay"
    data=read(folder/"summary.json",32<<20)
    plan=data["plan"]
    engine=plan["engine"]
    check(plan["model_sha256"]==hashlib.sha256(json.dumps(model_id).encode()).hexdigest()
          # bind_queue omits the optional wait from the execution plan at zero.
          # The owner receipt always includes the actual wait, checked in confirm_launch.
          and (engine["batch_size"],engine.get("batch_wait_ms",0),engine["queue_capacity"])==
              (args.batch_size,args.batch_wait_ms,args.queue_capacity),
          "实际模型或压测参数与请求不符。")
    check(all(report[k] is True for k in ("clock_and_counts","same_client","same_protocol_build",
          "same_runtime_build","dedicated_counts_verified")) and report["driver_failed"] is False
          and report["summary_sha256"]==sha(folder/"summary.json")
          and (plan["lanes"],plan["seconds"],plan["owners"],plan["seed"],plan["labels_sha256"])==
              (args.lanes,args.seconds,args.workers,args.seed,label_pin)
          and rc==int(bool(report["failed"])),"短句压测回执不完整。请检查本次运行目录。")
    mode=getattr(args,"early_eos",None)
    boost=getattr(args,"preview_boost_ms",None)
    check(engine.get("preview_boost_ms")==report.get("preview_boost_ms")==boost
          and (not boost or report["preview_counts_verified"] is True),
          "首段预览优先级未完成核对。")
    early=report.get("early_eos")
    check(engine.get("early_eos")==mode and (early is None)==(mode is None),
          "回放与指定的提前返回模式不一致。")
    if mode:
        shutdown=data["shutdown"]
        check(early["mode"]==mode and early["verified"] is True and len(shutdown)==args.workers,
              "提前返回未完成排空复核。")
        for live,record in zip([run/"live",run/"live-2"][:args.workers],shutdown,strict=True):
            item=record["early_eos"]
            ready=json.dumps(read(live/"ready.json"),sort_keys=True,ensure_ascii=False,
                             separators=(",",":"),allow_nan=False).encode()
            check(item["mode"]==mode and hashlib.sha256(ready).hexdigest()==item["ready_sha256"]
                  and sha(live/"exit.json")==item["exit_sha256"],
                  "提前返回记录与本次服务不一致。")
    passed=(not report["failed"] and report["paired_pass"]==report["paired_total"] and
            report["physical_pass"]==report["physical_total"])
    lanes=report["per_lane"]
    met=passed and lanes["timing_pass"]==lanes["visible_timing_pass"]==args.lanes
    total=data["total"]
    result=dict(run=str(run),model_id=model_id,lanes=args.lanes,seconds=args.seconds,workers=args.workers,
                batch_size=args.batch_size,batch_wait_ms=args.batch_wait_ms,seed=args.seed,
                window_targets_met=passed,latency_targets_met=met,
                short_profile_sha256=args.short_profile_sha256,short_repeat_guard=args.short_repeat_guard,
                summary=str(folder/"summary.json"),audit=str(run/"audit.json"),
                quality=data["quality"]["overall"],queue=total["queue"],backend=total["backend"],
                expired_previews=total["expired_previews"],audio_x=data["eligible_audio_seconds_per_s"],
                **report)
    cap=args.connections_per_port
    check(plan.get("wide_listener_limit")==(cap+4 if cap>64 else None)
          and plan.get("connections_per_port")==(cap if cap>128 else None)
          and (cap not in LAB_PORTS or report.get("port_clocks_verified") is True)
          and plan["driver"]==getattr(args,"replay_driver","threads"),
          "回放客户端或端口连接上限与压测参数不符。")
    if cap>64:
        result.update(connections_per_port=cap,wide_listener_limit=cap+4,driver=plan["driver"],
                      all_on_time=met and lanes["all_on_time"]==args.lanes)
    if cap in LAB_PORTS:
        for index,(live,record) in enumerate(zip((run/"live",run/"live-2"),data["shutdown"],strict=True)):
            ready=read(live/"ready.json")
            receipt=read(live/"exit.json",expected=record["exit_sha256"])
            pinned=json.dumps(ready,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
            check(hashlib.sha256(pinned).hexdigest()==plan["ready_sha256"][index]
                  and receipt["pid"]==ready["pid"] and receipt["ports"]==ready["ports"]
                  and receipt["peak_connections"]==record["peak_connections"]
                  and receipt["listener_transport"]==plan["listener_transport"]=="asyncio-http-v1"
                  and receipt["wide_listener_limit"]==cap+4,"实际物理端口连接统计与压测回执不符。")
        result.update(listener_transport=plan["listener_transport"],send_lag=total["send_lag"])
    save(run/"benchmark.json",result)
    return result


def benchmark_short(args,home,info,root,env,run,model):
    """Measure the installed Direct runtime on this order with dedicated fresh processes."""
    validation=root/"validation"
    replay=validation/"tools/replay_whisper_prefix.py"
    audit=validation/"tools/audit_whisper_prefix.py"
    check(replay.is_file() and audit.is_file(),"本包缺少前缀回放工具。")
    labels=local_asset(args.references) if args.references else None
    pinned=run/"pinned.jsonl"
    rows=bind_order(root/"app",args.manifest,pinned,short_languages=short_languages(model))
    label_pin=benchmark_inputs(pinned,rows,labels)
    # Form the serial baseline with exactly the same positions and repeat policy.
    python=root/"python/bin/python"
    serial=run/"batch"
    flags=["offline","--registered",model,"--expect-id",model.name,"--device","910B3",
           "--manifest",pinned,"--run",serial,"--engine","eager","--batch-size","1",*short_flags(args,model)]
    command(python,root/"app",dict(env,ASCENDVOX_EAGER_FRONTEND="npu-dft"),run,"batch",flags,
            json_output=False,timeout=None)
    confirm_batch(serial,model.name,"npu-dft",None,rows,short_window=True,short_batch_size=1,
                  short_profile_sha256=args.short_profile_sha256,short_repeat_guard=args.short_repeat_guard,
                  short_frames=args.short_frames)
    dest=run/"replay"
    client=[python,"-IBS",replay,"--driver",args.replay_driver,"--expect-id",model.name,"--manifest",pinned,
            "--reference",serial,"--output",dest,"--lanes",str(args.lanes),"--seconds",str(args.seconds),
            "--seed",str(args.seed),"--stop"]
    if args.connections_per_port>64:
        client+=["--connections-per-port",str(args.connections_per_port)]
    if labels:
        client+=["--labels",labels]
    for owner in [run/"live",run/"live-2"][:args.workers]:
        client+=["--owner",owner]
    def invoke(argv,log):
        with (run/log).open("xb") as out,(run/(log+".err")).open("xb") as err:
            return sp.run(argv,cwd=run,env=env,stdin=sp.DEVNULL,stdout=out,stderr=err).returncode

    handlers={}
    def interrupt(*_):
        raise Problem(f"压测中断。请检查 {run} 中的回执。")
    try:
        for sig in (signal.SIGINT,signal.SIGHUP,signal.SIGTERM):
            handlers[sig]=signal.signal(sig,interrupt)
        launch(home,info,root,env,run,model,args)
        try:
            rc=invoke(client,"replay.log")
        finally:
            # If replay failed before drain, only finish this call's own recorded group.
            stop(home,read(run/"owner.json"))
    finally:
        for sig,handler in handlers.items():
            signal.signal(sig,handler)
    check(rc in (0,1),f"压测客户程序异常退出（{rc}）。请查看 {run}/replay.log.err。")
    check(invoke([python,"-IBS",audit,dest],"audit.json")==0,f"时钟或负载复核失败。请查看 {run}/audit.json.err。")
    return bench_result(run,model.name,args,label_pin,rc)



def tuned_order(args, release_id):
    """Apply an approved local offline choice without interpreting any command text."""
    check(args.tuning_report is not None and SHA.fullmatch(args.tuning_sha256 or ""),
          "请同时提供 --tuning-report 和调优时保存的 --tuning-sha256。")
    check(args.registered and args.expect_id and args.registered.name==args.expect_id,
          "复用短窗调优结果需要 --registered 和 --expect-id。")
    check(not args.short_window and args.acceptance is None and args.acceptance_sha256 is None
          and not args.short_repeat_guard and args.short_batch_size is None
          and args.short_profile is None and args.short_profile_sha256 is None,
          "复用调优报告时请省略手动短窗参数和验收回执。")
    data=read(args.tuning_report.expanduser(), 32 << 20, expected=args.tuning_sha256)
    name=data.get("selected")
    check(data.get("schema")=="ascendvox-tune-short-v1" and data.get("model_id")==args.expect_id
          and isinstance(name,str) and isinstance(data.get("arms"),dict),
          "没有可用的离线配置，或调优报告属于其他模型。")
    arm=data["arms"].get(name)
    check(isinstance(arm,dict) and arm.get("eligible") is True and arm.get("exit_code")==0
          and arm.get("release_id")==release_id,"调优配置未通过或发行版本不一致。")
    route=arm.get("route",name)
    if route=="ordinary" and name=="ordinary":
        return name
    width=arm.get("width",arm.get("batch_size"))
    check(route in ("graded","fitted") and type(width) is int and 1<=width<=32
          and name in (route,f"{route}-b{width}"),"调优报告中的短窗配置无效。")
    if route=="fitted":
        prep=data.get("prepare")
        check(isinstance(prep,dict) and prep.get("release_id")==release_id
              and isinstance(prep.get("short_profile"),str) and Path(prep["short_profile"]).is_absolute()
              and SHA.fullmatch(prep.get("short_profile_sha256") or "")
              and arm.get("profile_sha256")==prep["short_profile_sha256"],"调优报告缺少匹配的校准文件。")
        args.short_profile=Path(prep["short_profile"])
        args.short_profile_sha256=prep["short_profile_sha256"]
    args.short_window=True
    args.short_batch_size=width
    return name


def batch(args,root,env,run,model):
    pinned=run/"pinned.jsonl"
    repeats=getattr(args,"repeat_orders",1)
    flags=["offline","--registered",model,"--expect-id",model.name,"--device","910B3",
           *(["--manifest",pinned]*repeats),"--run",run/"batch"]
    frontend,selected="full",None
    if args.short_window:
        options=short_flags(args,model)
        signed=bind_order(root/"app",args.manifest,pinned,short_languages=short_languages(model))
        frontend="npu-dft"
        flags+=["--engine","eager","--batch-size",str(min(args.short_batch_size or 8,len(signed))),*options]
    elif args.acceptance is not None:
        frontend,path,selected=accepted_batch(root,model.name,args.acceptance,args.acceptance_sha256)
        flags+=["--selection",path,"--selection-sha256",selected["sha256"]]
    else:
        flags+=["--engine","eager","--batch-size","auto"]
    if not args.short_window:
        signed=bind_order(root/"app",args.manifest,pinned)
    command(root/"python/bin/python", root/"app", dict(env, ASCENDVOX_EAGER_FRONTEND=frontend),
            run,"batch",flags,json_output=False,timeout=None)
    return confirm_batch(run/"batch",model.name,frontend,selected,signed,short_window=args.short_window,
                         short_profile_sha256=args.short_profile_sha256,
                         short_frames=getattr(args,"short_frames",288),
                         short_batch_size=args.short_batch_size or 8,short_repeat_guard=args.short_repeat_guard,
                         repeat_orders=repeats)


def transcribe(args,root,env,run,model):
    out=run/"transcript"
    flags=["transcribe","--registered",model,"--expect-id",model.name,"--audio",
           args.audio.expanduser().resolve(strict=True),"--device","910B3","--run",out,
           "--beam-size",str(args.beam_size),"--temperature","0",
           "--task",args.task,"--feature-padding",args.feature_padding,
           "--batch-size",str(args.batch_size)]
    if args.no_context:
        flags+=["--no-context"]
    if args.timestamp_mode:
        flags+=["--timestamp-mode",args.timestamp_mode]
    if args.subtitles!="none":
        flags+=["--subtitles",args.subtitles]
    if args.language is not None:
        flags+=["--language",args.language]
    flags+=["--vad-filter" if args.vad else "--no-vad-filter"]
    if args.word_timestamps:
        flags+=["--word-timestamps"]
    command(root/"python/bin/python",root/"app",env,run,"transcribe",flags,json_output=False,timeout=None)
    names=["json"]+(["srt","vtt"] if args.subtitles=="both" else [] if args.subtitles=="none" else [args.subtitles])
    files={n:str(out/("transcript."+n)) for n in names}
    check(all(Path(p).is_file() for p in files.values()), "未生成全部输出文件，请保留本机日志。")
    return dict(model_id=model.name,files=files,task=args.task,feature_padding=args.feature_padding,
                batch_size=args.batch_size,condition_on_previous_text=not args.no_context)


class UniqueOption(argparse.Action):
    """Never silently use the last of two competing model identities."""

    def __call__(self, parser, namespace, values, option_string=None):
        seen = getattr(namespace, "_provided", set())
        if self.dest in seen:
            parser.error(f"参数 {option_string} 只能提供一次。")
        seen.add(self.dest)
        namespace._provided=seen
        setattr(namespace,self.dest,values)


def parser():
    p=argparse.ArgumentParser(prog="bash start.sh", allow_abbrev=False,
        description="AscendVox 本机离线部署。只在一张可见 910B3 上工作，不下载、不写系统目录。",
        epilog="首次运行请用 bash start.sh demo。通过 ASCENDVOX_HOME 选择独占数据目录。")
    commands=p.add_subparsers(dest="action",metavar="命令")
    def cmd(name,help):
        return commands.add_parser(name,help=help,description=help,allow_abbrev=False)
    cmd("verify","校验全部交付文件，离线执行，不使用加速卡")
    for name, (_, description) in LOCAL_TOOLS.items():
        cmd(name,description)
    cmd("history","查看已安装的版本及复用编号")
    cmd("doctor","安装或复用本版本，核对程序并在 NPU 上执行 FP16 自检")
    cmd("install","首次安装并验证。已有完整版本时复用").add_argument("--fresh",action="store_true",
                                                                    help="保留旧目录并新建安装")
    cmd("demo","自动安装并用内置 Tiny.en 验证 4 条离线与两个端口共 8 条实际请求")
    def model(c,register=False):
        source=c.add_mutually_exclusive_group(required=True)
        source.add_argument("--model",action=UniqueOption,type=Path,metavar="路径",help="本地原始权重目录或单文件")
        if not register:
            source.add_argument("--registered",action=UniqueOption,type=Path,metavar="目录",help="register 返回的注册目录")
        source.add_argument("--demo",action="store_true",help="明确选用内置英语示例")
        c.add_argument("--expect-id",action=UniqueOption,metavar="ID",help="要求模型标识完全相同")
        c.add_argument("--metadata",action=UniqueOption,type=Path,help="单独提供本地词表和模型配置")
    reg=cmd("register","校验并注册权重，返回模型标识和目录")
    model(reg,True)
    def source_flags(c):
        c.add_argument("--languages",action=UniqueOption,nargs="+",metavar="代码",
                         help="配合 --model 选择注册语种，例如 en ha ig pcm yo。默认使用词表的全部语种")
        c.add_argument("--expect-sha256",action=UniqueOption,metavar="SHA256",
                         help="配合 --model 核对单个源权重文件的 SHA256")
    source_flags(reg)
    b=cmd("batch","按清单批量识别，自动选宽或复用本机通过验收的调优结果")
    prep=cmd("prepare-short","用四条互异的 1–4 秒录音生成本模型的短窗校准文件")
    prep.add_argument("--calibration-selection",choices=("first","representative"),default="first",
                      action=UniqueOption,help="默认用前四条，representative 按时长、音量等特征自动选四条")
    prep.add_argument("--short-frames",type=int,choices=(288,256),default=288,action=UniqueOption,
                      help="编码位置数，默认 288。试用 256 时请独立评估质量")
    for c in (b,prep):
        model(c)
        c.add_argument("--manifest",required=True,action=UniqueOption,type=Path,help="16 kHz 单声道 PCM16 WAV 的 JSONL 录音清单")
    b.add_argument("--repeat-orders",action=UniqueOption,type=int,choices=range(1,6),default=1,metavar="1..5",
                   help="同一进程重复相同订单，默认 1 次。多次时须逐单复现首单输出并核验尾批")
    b.add_argument("--short-window",action="store_true",help="试验短窗，每条 1–4 秒并指定语种，不能同时复用验收结果")
    b.add_argument("--short-batch-size",action=UniqueOption,type=int,choices=range(1,33),metavar="1..32",
                   help="短窗离线每批最多处理几条，默认 8。尾批按实际条数运行")
    b.add_argument("--acceptance",action=UniqueOption,type=Path,help="已通过调优和质量验收的 acceptance.json")
    b.add_argument("--acceptance-sha256",action=UniqueOption,metavar="SHA256",help="独立保管的验收回执摘要")
    b.add_argument("--tuning-report",action=UniqueOption,type=Path,help="复用同版 tune-short 的 report.json 处理新订单")
    b.add_argument("--tuning-sha256",action=UniqueOption,metavar="SHA256",help="调优时返回的 report_sha256")
    t=cmd("transcribe","转写音频文件，输出 JSON，可选 SRT、VTT 和词时间")
    model(t)
    source_flags(t)
    t.add_argument("audio",type=Path,metavar="音频")
    t.add_argument("--language",action=UniqueOption,help="例如 zh、en。省略时自动识别")
    t.add_argument("--task",choices=("transcribe","translate"),action=UniqueOption,default="transcribe",
                   help="转写原语种或翻译成英语（多语模型）")
    t.add_argument("--feature-padding",choices=("waveform","faster_whisper"),action=UniqueOption,default="waveform",
                   help="默认补齐波形。迁移原版时可试用 faster_whisper 的特征补齐")
    t.add_argument("--batch-size",type=int,choices=range(1,17),action=UniqueOption,default=1,metavar="1..16",
                   help="同一文件的独立分段批宽，超过 1 需 --no-context")
    t.add_argument("--no-context",action="store_true",help="不将上段文本传入下段")
    t.add_argument("--timestamp-mode",choices=("window","tokens"),action=UniqueOption,
                   help="分段窗口或时间词元")
    t.add_argument("--word-timestamps",action="store_true",help="输出词时间")
    t.add_argument("--beam-size",type=int,default=1,help="解码束宽，默认 1")
    t.add_argument("--subtitles",choices=("srt","vtt","both","none"),default="both",help="默认同时输出两种字幕")
    t.add_argument("--vad",action=argparse.BooleanOptionalAction,default=True,help="默认启用声学端点检测")
    up=cmd("up","启动本机服务，每个进程核验两个回环监听端口")
    model(up)
    up.add_argument("--workers",action=UniqueOption,type=int,choices=(1,2),default=1,
                    help="单卡进程数，默认 1。双进程仅用自动端口，需预留两份模型及缓存空间")
    up.add_argument("--ports",action=UniqueOption,nargs=2,type=int,default=[0,0],metavar=("端口A","端口B"),help="默认自动选择")
    up.add_argument("--batch-size",action=UniqueOption,type=int,default=1,help="批宽 1 至 20，默认逐条")
    up.add_argument("--queue-capacity",action=UniqueOption,type=int,default=48,help="每个进程的两个端口合计待处理行数，20 到 64")
    up.add_argument("--batch-wait-ms",action=UniqueOption,type=int,default=0,help="等待拼批的毫秒数，0 到 20")
    speed=up.add_mutually_exclusive_group()
    speed.add_argument("--short-window",action="store_true",help="实验短窗在线服务，仅接受 1–4 秒单条音频")
    speed.add_argument("--fast",action="store_true",help="启用 NPU DFT、融合编码与预填充图。需要单独评估质量")
    bench=cmd("benchmark-short","短句在线压测。自动跑串行对照、专用服务、并发回放、排空和时钟复核")
    bench.add_argument("--registered",required=True,action=UniqueOption,type=Path,help="已注册目录")
    bench.add_argument("--expect-id",required=True,action=UniqueOption,help="注册模型的完整 ID")
    bench.add_argument("--manifest",required=True,action=UniqueOption,type=Path,help="2–4 秒独立 WAV 的 JSONL 清单")
    bench.add_argument("--references",type=Path,action=UniqueOption,help="可选，逐条 request_id 与 reference 标注")
    bench.add_argument("--lanes",type=int,action=UniqueOption,default=8,help="活跃路数，均分到各端口，默认 8")
    bench.add_argument("--workers",type=int,action=UniqueOption,choices=(1,2),default=1,help="同卡进程数，默认 1")
    bench.add_argument("--batch-size",action=UniqueOption,type=int,default=4,help="每进程批宽 1 到 20，默认 4")
    bench.add_argument("--batch-wait-ms",action=UniqueOption,type=int,default=1,help="等待拼批 0 到 20 毫秒，默认 1")
    bench.add_argument("--queue-capacity",action=UniqueOption,type=int,default=48,help="每进程队列容量 20 到 64")
    bench.add_argument("--seconds",type=int,action=UniqueOption,default=30,help="30 至 1800 秒，须为 30 的倍数")
    bench.add_argument("--seed",type=int,action=UniqueOption,default=1217,help="连续发言排程种子，默认 1217")
    bench.set_defaults(ports=[0,0],fast=False,short_window=True)
    for c in (up,bench):
        c.add_argument("--connections-per-port",action=UniqueOption,type=int,choices=(64,128,192,256,*LAB_PORTS),default=64,
                       help="每端口业务连接数，默认 64。扩展档仅限双进程短窗。288 至 512 的实验档按每个物理端口独立回放")
        c.add_argument("--preview-boost-ms",type=int,action=UniqueOption,choices=range(1,25),metavar="1..24",
                       help="短窗队列内优先处理带 X-First-Preview: 1 的首段预览，默认按到达顺序")
        c.add_argument("--early-eos",action=UniqueOption,choices=("shadow","dispatch"),
                       help="短窗实验功能。shadow 只观察，dispatch 提前交付已结束的行。需要批宽 2 至 20")
    for c in (b,up,bench):
        c.add_argument("--short-repeat-guard",action="store_true",help="短窗试用循环抑制，可能改变正常重复语音")
        c.add_argument("--short-profile",action=UniqueOption,type=Path,help="使用 prepare-short 的校准文件，batch 或 up 需加 --short-window")
        c.add_argument("--short-profile-sha256",action=UniqueOption,metavar="SHA256",help="独立保存的短窗校准文件摘要")
    cmd("status","复核全部监听端口的服务身份")
    cmd("stop","仅请求本工具启动的服务排空，不向进程发送终止信号")
    cmd("recover","仅隔离指定已消失服务的遗留回执，须核实设备空闲").add_argument(
        "--run",action=UniqueOption,type=Path,required=True,help="上一次 up 返回的完整 run 路径")
    send=cmd("request","向已核验的本地服务发送一条录音，文字只在本地显示")
    send.add_argument("audio",type=Path,metavar="WAV",nargs="?",help="单声道 16 kHz PCM16，最多 30 秒")
    send.add_argument("--language",action=UniqueOption,default="en")
    send.add_argument("--expect-id",action=UniqueOption,metavar="ID",help="要求当前服务使用指定的完整模型 ID")
    send.add_argument("--listener",action=UniqueOption,type=int,choices=(0,1,2,3),default=0,help="单进程为 0、1，双进程可选 2、3")
    for name,help in (("accept","运行带标注验收，参数跟在 -- 后"),
                      ("app","运行原生 CLI，参数跟在 -- 后"),
                      ("python","在独立环境执行本地 Python 脚本，参数跟在 -- 后"),
                      ("online-check","运行专用并发验收，参数跟在 -- 后")):
        command=cmd(name,help)
        if name=="app":
            command.add_argument("--frontend",choices=("full","compact","compact-stft","npu-dft"),
                                 action=UniqueOption,help="仅供 offline 和 tune-batch 明确选择特征前端")
        command.add_argument("args",nargs=argparse.REMAINDER,metavar="参数")
    return p


def offline_cli(extra,frontend=None):
    check(frontend is None or extra and extra[0] in ("offline","tune-batch"),
          "--frontend 仅支持 offline 和 tune-batch。")
    check(not extra or extra[0] not in ("up","online","python","prepare"),
          "在线服务请用 up，本地脚本请用 python。")
    if extra and extra[0]=="fetch":
        check(all(a.split("=",1)[0]!="--download" for a in extra[1:]),
              "此入口仅允许离线获取。请使用 --from-hub-cache 或本地原始模型。")


def dispatch(args, home, info, base, lock_fd=None):
    action=args.action
    if action=="history":
        records=[read(p) for p in (home/"installs").glob("*.json")]
        return dict(installations=[{"release":r["release"],"kit":r["kit"],"folder":r["folder"]}
                                   for r in sorted(records,key=lambda r:r["installed"])])
    current=active(home)
    if action in ("status","stop","request","recover"):
        if not current:
            check(action not in ("request","recover"), "没有正在运行的服务或遗留回执。")
            return dict(state="stopped")
        check(current["kit"]==site_key(info), "服务来自另一版。请用该版本的 start.sh 管理。")
        if action=="recover":
            return recover(home,current,args.run)
        if action=="stop":
            return stop(home,current)
        if action=="request":
            check(args.expect_id is None or (MODEL.fullmatch(args.expect_id) and args.expect_id==current["model"]),
                  "--expect-id 与当前服务的模型 ID 不符。请核对注册回执和 status。")
            audio=args.audio
            if audio is None:
                live=live_path(home,current)
                install=home/"versions"/current["install"]
                audio=install/"demo/sample-0.wav"
                check(args.language=="en" and sha(audio)==read(live.parent/"demo-hash.json")["sample"],
                      "默认示例仅用于英文。")
            return from_listener(home,current,audio,args.language,args.listener)
        members=owners(home,current,need_health=True)
        live,ready=members[0]
        ports=[port for _,r in members for port in r["ports"]]
        return dict(state="ready",model_id=current["model"],ports=ports,run=str(live),
                    batch_size=ready["batch_size"],fast=current["fast"],short_window=current.get("short_window",False),
                    **group_info(members))
    check(current is None,"当前目录已有在线服务。请先查看 status，需要切换时用原版 stop。")
    if action in ("up","batch"):
        check(args.short_window or (not args.short_repeat_guard and getattr(args,"short_batch_size",None) is None),
              "--short-repeat-guard 和 --short-batch-size 需要同时指定 --short-window。")
    if action in ("up","batch","benchmark-short") and (args.short_profile is not None or args.short_profile_sha256 is not None):
        check(args.short_window and args.short_profile is not None and SHA.fullmatch(args.short_profile_sha256 or ""),
              "复用校准需要同时提供 --short-profile 与 --short-profile-sha256。batch 和 up 还需 --short-window。")
    if action=="benchmark-short":
        check(0<args.lanes<=2*args.connections_per_port*args.workers and args.lanes%(2*args.workers)==0,
              f"请将压测路数均分到每个端口，每端口最多 {args.connections_per_port} 路。")
        check(30<=args.seconds<=1800 and args.seconds%30==0,"压测时长必须是 30–1800 之间的 30 的倍数。")
    if action in ("up","benchmark-short"):
        check(args.connections_per_port==64 or (args.short_window and args.workers==2),
              "--connections-per-port 超过 64 仅限 --workers 2 的短窗服务或压测。")
        args.replay_driver=short_driver(args)
        check(not args.preview_boost_ms or (args.short_window and 2<=args.batch_size<=20),
              "--preview-boost-ms 需要短窗服务及 --batch-size 2 至 20。")
        check(not args.early_eos or (args.short_window and 2<=args.batch_size<=20),
              "--early-eos 只用于短窗服务和压测。请指定 --short-window 和 --batch-size 2 至 20。")
        check(args.workers==1 or args.ports==[0,0],"双进程仅支持自动端口，请省略 --ports。")
        check(20<=args.queue_capacity<=64 and 0<=args.batch_wait_ms<=20,
              "队列容量为 20 到 64，拼批等待为 0 到 20 毫秒。")
        check(1 <= args.batch_size <=20 and all(0<=p<=65535 for p in args.ports)
              and (args.ports==[0,0] or 0 not in args.ports and len(set(args.ports))==2),
              "端口必须均为 0 或两个不同的有效端口。批宽范围为 1 到 20。")
    if action=="transcribe":
        check(args.language is None or re.fullmatch("[a-z]{2,3}",args.language),
              "--language 需要两到三位小写语种代码，自动识别时省略。")
        check(args.batch_size==1 or args.no_context,
              "分段并行需同时传入 --no-context。如需上文提示，请使用默认 --batch-size 1。")
    if action=="batch":
        choice=None
        if args.tuning_report is not None or args.tuning_sha256 is not None:
            choice=tuned_order(args,info["release_id"])
        check(not args.short_window or (args.acceptance is None and args.acceptance_sha256 is None),
              "--short-window 不能与 --acceptance 或 --acceptance-sha256 一起使用。")
        check((args.acceptance is None and args.acceptance_sha256 is None) or
              (args.acceptance is not None and SHA.fullmatch(args.acceptance_sha256 or "")),
              "请同时提供 --acceptance 和 --acceptance-sha256，或同时省略以自动选宽。")
    if action in ("register","transcribe"):
        if args.languages is not None:
            check(args.model and len(set(args.languages))==len(args.languages)
                  and all(re.fullmatch("[a-z]{2,3}",code) for code in args.languages),
                  "--languages 仅用于 --model。请用空格分隔不重复的小写语种代码。")
            if action=="transcribe" and args.language is not None:
                check(args.language in args.languages,"--language 必须包含在 --languages 指定的注册语种中。")
        if args.expect_sha256 is not None:
            check(args.model and SHA.fullmatch(args.expect_sha256),
                  "--expect-sha256 仅用于 --model。请提供单个源权重的 64 位小写十六进制摘要。")
    if getattr(args,"metadata",None):
        check(getattr(args,"model",None),"--metadata 只用于原始权重。")
    if getattr(args,"expect_id",None) is not None:
        check(MODEL.fullmatch(args.expect_id), "请给出完整的模型 ID。")
    card=available()
    run=fresh(home/"runs","up" if action=="benchmark-short" else action)
    print(f"物理卡 {card}，运行记录保存在 {run}",file=sys.stderr,flush=True)
    root,env=installation(home,base,info,run,getattr(args,"fresh",False))
    python=root/"python/bin/python"
    app=root/"app"
    if action in ("install","doctor"):
        if not (run/"doctor.log").exists():
            app_check(python,app,env,run,info,True)
        return dict(state="verified",device="910B3",physical_card=card,installed=str(root),run=str(run),
                    validation=str(root/"validation"),interpreter=str(python))
    if action in ("app","python","accept","online-check"):
        extra=args.args[1:] if args.args[:1]==["--"] else args.args
        if action=="app":
            offline_cli(extra,args.frontend)
            if args.frontend is not None:
                env["ASCENDVOX_EAGER_FRONTEND"]=args.frontend
            argv=[python,"-Bu",app/"asr.py"]
        elif action=="python":
            check(extra and Path(extra[0]).is_file(),"请提供要在独立环境中执行的本地 Python 文件。")
            env["PYTHONPATH"]=str(app)
            # Avoid shadowing the SDK with an unrelated checkout or script.
            extra=[str(Path(extra[0]).absolute()),*extra[1:]]
            argv=[python,"-PBu","--"]
        else:
            program=root/"validation/tools"/("accept_whisper.py" if action=="accept" else "check_online_release.py")
            check(program.is_file(),"本版未装配此验收程序。")
            check(not any(a.split("=",1)[0]=="--app" for a in extra),"验收只使用离线包内的程序。")
            argv=[python,"-IBu",program]
        # A tuning/acceptance run may create more than one owner. Keep the
        # command lock across exec even while no NPU context is open.
        check(lock_fd is not None,"缺少控制目录锁。")
        os.set_inheritable(lock_fd,True)
        os.execve(python,[*map(str,argv),*extra],env)
    model=registration(args,root,env,run)
    if action=="benchmark-short":
        return benchmark_short(args,home,info,root,env,run,model)
    if action=="register":
        result=dict(model_id=model.name,registered=str(model))
        if args.languages is not None:
            result["languages"]=sorted(args.languages)
        if args.expect_sha256 is not None:
            result["verified_source_sha256"]=args.expect_sha256
        return result
    if action=="demo":
        return dict(run=str(run),**diagnostic(root,env,run,model))
    if action=="up":
        save(run/"demo-hash.json",dict(sample=sha(root/"demo/sample-0.wav")))
        return launch(home,info,root,env,run,model,args)
    if action=="prepare-short":
        return prepare_short(args,root,env,run,model)
    if action=="batch":
        result=batch(args,root,env,run,model)
        if choice:
            result.update(tuned=True,tuning_choice=choice,tuning_sha256=args.tuning_sha256)
        return result
    return transcribe(args,root,env,run,model)


def main(argv=None):
    os.umask(0o077)
    p=parser()
    if argv is None:
        argv=sys.argv[1:]
    if not argv or argv==["help"]:
        p.print_help()
        return 0
    local=argv[0] if argv[0] in LOCAL_TOOLS else None
    args=p.parse_args(argv[:1] if local else argv)
    try:
        check(__debug__ and sys.flags.isolated and sys.flags.no_site and sys.version_info>=(3,11),
              "请使用 bash start.sh 入口，并确认可用的 Python 版本至少为 3.11。")
        if local:
            # The tuner and pool client invoke start.sh themselves. Holding the
            # runtime lock here would block their own batch and status commands.
            path=LOCAL_TOOLS[local][0]
            needed=[path]
            if local=="tune-short":
                needed.append(LOCAL_TOOLS["score"][0])
            if local=="short-pool":
                check(not any(arg.split("=",1)[0]=="--start" for arg in argv[1:]),
                      "short-pool 使用本版已核验的 start.sh，请省略 --start。")
            release(ROOT,needed)
            executable=sys.executable
            os.execv(executable,[executable,"-IBS",str(ROOT/path),*argv[1:]])
        required=[LOCAL_TOOLS["tune-short"][0]] if getattr(args,"calibration_selection",None)=="representative" else []
        info=release(ROOT,required)
        if args.action=="verify":
            result={"files_verified":True,"device_tested":False,"kit_sha256":site_key(info)}
        else:
            home=Path(os.environ.get("ASCENDVOX_HOME",str(Path.home()/".local/share/ascendvox"))).expanduser()
            check(not home.is_relative_to(ROOT) and not ROOT.is_relative_to(home),
                  "ASCENDVOX_HOME 请与发行目录分开放置。")
            with lock(private(home)) as lock_fd:
                result=dispatch(args,home,info,ROOT,lock_fd)
        met=result.get("latency_targets_met",True)
        show(ok=met,release_id=info["release_id"],**result)
        return 0 if met else 1
    except Problem as exc:
        print(f"AscendVox 未完成。{exc}",file=sys.stderr)
    except (OSError,ValueError,TypeError,KeyError,ImportError,EOFError,RuntimeError,OverflowError,
            sp.SubprocessError, wave.Error, http.client.HTTPException, tarfile.TarError, zipfile.BadZipFile) as exc:
        print(f"AscendVox 未完成（{type(exc).__name__}）。请核对文件、可写空间、驱动和本机日志。",file=sys.stderr)
    return 2


if __name__=="__main__":
    raise SystemExit(main())
