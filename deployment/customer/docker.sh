#!/usr/bin/env bash
# Host entry point. The supplied image verifier and launcher own all container runs.
set -euo pipefail
umask 077
command -v python3 >/dev/null || { echo '需要宿主机 Python 3.10 或更新版本，无需安装第三方包。' >&2; exit 2; }
exec python3 -IBSu - "$0" "$@" <<'ASCENDVOX_DOCKER'
import sys
if sys.version_info < (3, 10):
    sys.exit("需要宿主机 Python 3.10 或更新版本。")

import argparse
from contextlib import contextmanager, redirect_stdout
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import secrets
import shutil
import socket
import stat
import subprocess
import tarfile

HELP = """AscendVox 单卡服务 · Linux ARM64 / 910B3
  bash docker.sh doctor [--card 0]                 检查本地 Docker 和可用物理卡
  bash docker.sh verify                            离线深度校验交付包，无需 Docker
  bash docker.sh verify --npu [--card 0]           深度校验并在空闲卡上自检
  bash docker.sh up /绝对路径/模型目录               自动选空闲卡，校验、自检、注册并启动
  bash docker.sh up /模型目录 --card 2 --ports 19080 19081
  bash docker.sh up /模型目录 --short-window [--batch-size 4]  试验 1–4 秒短窗，默认分层取样
  bash docker.sh transcribe /模型目录 /音频/示例.wav --language en  离线生成 JSON、SRT 和 VTT
  bash docker.sh prepare-short /模型目录 --manifest /录音/cal.jsonl  用前四条录音拟合短窗
  bash docker.sh up /模型目录 --short-window --short-profile /校准/short-profile.json --short-profile-sha256 SHA256
  bash docker.sh status [--card 0]                 检查本版启动的服务与双端口
  bash docker.sh stop [--card 0]                   只停止本版有完整凭据的容器

up、transcribe 和 prepare-short 可加 --languages en ha ig pcm yo 限定语种，须与已核验的模型 ID 匹配。
up、transcribe 和 prepare-short 可加 --expect-id 登记ID、--expect-sha256 单文件权重摘要及 --metadata 配套目录。
默认端口 18080 和 18081，仅本机回环。--card 可选 auto 或物理编号 0 到 7。
请使用独立的只读本地模型目录。状态默认写入 ~/.local/state/ascendvox。
通过 ASCENDVOX_HOME 指定独立的绝对路径。切换包前请用原包停止原服务。
"""
HEX = r"[a-f0-9]{64}"
MODEL = r"(?:wsp|lv3)-" + HEX
TAG = "ascendvox:registered-arm64"
ARCHIVE = "ascendvox-arm64.tar"
KIT = "AscendVox-910B3-ARM64.pyz"
DOCKER_FILES = {
    "app.sha256", "app.tgz", ARCHIVE, "dependencies.json", "deploy.sh", "image.json",
    "requirements.lock", "verify_container.sh", "verify_release.py",
    "examples/short_client.py", "examples/transcribe_local.py",
}


class Failure(Exception):
    pass


def require(condition, message):
    if not condition:
        raise Failure(message)


def decode(data):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "JSON 含有重复字段。")
        return obj
    return json.loads(data, object_pairs_hook=unique)


def regular(path):
    require(path.is_file() and path.resolve(strict=True) == path, f"缺少普通文件或路径含链接：{path}")
    return path


def read(path):
    require(regular(path).stat().st_size <= 4 << 20, f"元数据过大：{path}")
    return path.read_bytes()


def sha(path):
    digest = hashlib.sha256()
    with regular(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(path):
    data = read(path)
    files = {}
    for line in data.decode("utf-8").splitlines():
        entry = re.fullmatch(f"({HEX})  (.+)", line)
        require(entry, f"校验清单格式错误：{path}")
        pin, name = entry.groups()
        rel = PurePosixPath(name)
        require(rel.parts and str(rel) == name and not rel.is_absolute() and ".." not in rel.parts
                and "\\" not in name and name.isprintable() and name not in files and name != "SHA256SUMS",
                f"校验清单中有重复或不安全的路径：{path}")
        files[name] = pin
    return hashlib.sha256(data).hexdigest(), files


def call(argv, env=None, *, timeout=45, log=None):
    process = subprocess.run(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=timeout, text=True, errors="replace")
    if log:
        with log.open("x", encoding="utf-8") as output:
            output.write(process.stdout)
    if process.returncode:
        label = " ".join(str(x) for x in argv[:3])
        message = f"{label} 退出码 {process.returncode}"
        if log:
            message += f"，请查看 {log}"
        elif argv[0] == "docker":
            message += "，请核对本机 Docker 权限、容器状态和服务日志。"
        elif argv[0] == "npu-smi":
            message += "，请先核实宿主驱动和设备访问权限。"
        elif "--deep" in argv:
            message += "，请检查交付文件或从原包重新解压到新目录。"
        raise Failure(message)
    return process.stdout.strip()


class Release:
    """Bind the top-level inventory to the exact original Docker bundle."""
    def __init__(self, script, deep):
        script = regular(Path(script).absolute())
        require(script.name == "docker.sh", "请使用交付包根目录的 docker.sh。")
        self.root = script.parent
        self.dist = self.root / "docker"
        self.pin, files = manifest(self.root / "SHA256SUMS")
        expected = os.environ.get("ASCENDVOX_RELEASE_SHA256")
        require(expected is None or self.pin == expected, "顶层 SHA256SUMS 与指定的可信摘要不同。")
        print("交付清单 SHA256", self.pin)
        if expected is None:
            print("未指定外部可信摘要。请从可信渠道独立核对交付清单。")
        inner, items = manifest(self.dist / "SHA256SUMS")
        require(set(items) == DOCKER_FILES and files.get("docker/SHA256SUMS") == inner,
                "Docker 文件集合或其校验清单有误。")
        require({k[7:]: v for k, v in files.items() if k.startswith("docker/") and k != "docker/SHA256SUMS"} == items,
                "顶层与 Docker 清单不一致。")
        small = {"docker.sh", "RELEASE.json", "docker/SHA256SUMS", "docker/deploy.sh",
                 "docker/verify_release.py", "docker/verify_container.sh", "docker/image.json"}
        require(small <= files.keys(), "交付清单缺少入口或版本文件。")
        # The deep verifier streams the whole image and compares it to image.json.
        names = files.keys() - {"docker/" + ARCHIVE} if deep else small
        for name in sorted(names):
            require(sha(self.root / name) == files[name], f"文件校验失败：{name}")
        info = decode(read(self.root / "RELEASE.json"))
        image = decode(read(self.dist / "image.json"))
        require(info["schema"] == "ascendvox-customer-v1"
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", info["release_id"])
                and all(re.fullmatch(r"[0-9a-f]{40}", info[k]) for k in ("commit", "tree"))
                and all(re.fullmatch(HEX, info[k]) for k in ("app_inventory_sha256", "app_archive_sha256",
                                                            "docker_manifest_sha256", "arm_kit_sha256")),
                "RELEASE.json 版本信息不完整。")
        require(info["docker_manifest_sha256"] == inner
                and image["config"].startswith("sha256:") and re.fullmatch(HEX, image["config"][7:])
                and image["tag"] == TAG and image["architecture"] == "linux/arm64"
                and image["app_sha256"] == info["app_archive_sha256"] == items["app.tgz"]
                and image["archive"] == ARCHIVE and image["archive_sha256"] == items[ARCHIVE],
                "版本、镜像或应用摘要未能匹配。")
        if deep and (KIT in files or (self.root / KIT).exists() or (self.root / KIT).is_symlink()):
            require(files.get(KIT) == info["arm_kit_sha256"], "宿主机直接安装包摘要与版本不一致。")
        self.items = items
        self.manifest_sha256 = inner
        self.inventory = info["app_inventory_sha256"]
        self.image = image["config"]
        self.version = info["release_id"]
        self.key = self.version + "-" + self.pin[:16]
        print("版本", self.version, "镜像", self.image)
        if deep:
            archive = regular(self.dist / ARCHIVE)
            require(archive.stat().st_size == image["bytes"], "镜像归档大小错误。")
            with tarfile.open(self.dist / "app.tgz", "r:gz") as tar:
                table = tar.getmember("SHA256SUMS")
                require(table.isfile() and table.size <= 4 << 20
                        and hashlib.sha256(tar.extractfile(table).read()).hexdigest() == info["app_inventory_sha256"],
                        "应用文件清单与发布版本不符。")
            print("正在离线验证镜像与全部解压层，可能需要几分钟。")
            self.scripts()
            out = call([sys.executable, "-IBS", self.dist / "verify_release.py", "--deep",
                        "--expected-manifest-sha256", inner], timeout=None)
            result = decode(out.splitlines()[-1])
            require(result["ok"] is True and result["deep"] is True and result["image"] == self.image
                    and result["external_digest_checked"] is True and result["release_sha256"] == inner
                    and result["application"] == image["app_sha256"] and result["architecture"] == "linux/arm64",
                    "镜像深度校验没有得到预期的版本。")
            print("离线深度校验通过。")

    def scripts(self):
        for name in ("deploy.sh", "verify_container.sh", "verify_release.py"):
            require(sha(self.dist / name) == self.items[name], f"执行前发现交付脚本变更：{name}")


def idle_cards(output):
    """Accept an explicit per-card empty process row, never a global idle hint."""
    rows = [[" ".join(cell.split()) for cell in line.strip()[1:-1].split("|")]
            for line in output.splitlines() if line.strip().startswith("|") and line.strip().endswith("|")]
    header = [i for i, row in enumerate(rows) if row[:2] == ["NPU Name", "Health"]]
    proc = [i for i, row in enumerate(rows) if row[:2] == ["NPU Chip", "Process id"]]
    error = "无法确认 npu-smi 的逐卡状态，请检查驱动输出和宿主机权限。"
    require(len(header) == len(proc) == 1 and proc[0] >= header[0] + 4, error)
    desc = rows[header[0] + 1]
    require(len(desc) == 3 and desc[0] in ("Chip", "Chip Device") and desc[1] == "Bus-Id"
            and desc[2].startswith("AICore(%)") and desc[2].endswith("HBM-Usage(MB)"), error)
    table = rows[header[0] + 2:proc[0]]
    require(len(table) % 2 == 0, error)
    cards, empty, busy = {}, set(), set()
    for first, second in zip(table[::2], table[1::2]):
        require(len(first) == len(second) == 3, error)
        board = re.fullmatch(r"([0-9]+) (\S+)", first[0])
        require(board and board[1] not in cards, error)
        number = board[1]
        stats = re.fullmatch(r"(\d+) \d+ */ *\d+ +(\d+) */ *(\d+)", second[2])
        physical = "0" if desc[0] == "Chip" else "0 " + number
        cards[number] = bool(re.fullmatch("[0-7]", number) and board[2] == "910B3" and first[1] == "OK"
                             and second[0] == physical and stats and int(stats[1]) == 0
                             and 0 <= 5 * int(stats[2]) < int(stats[3]))
    for row in rows[proc[0] + 1:]:
        free = re.fullmatch(r"No running processes found in NPU ([0-9]+)", row[0])
        if free and len(row) == 1:
            require(free[1] in cards and free[1] not in empty, error)
            empty.add(free[1])
        else:
            used = re.fullmatch(r"([0-9]+) [0-9]+", row[0])
            require(used and used[1] in cards and len(row) >= 3, error)
            busy.add(used[1])
    return {card for card, healthy in cards.items() if healthy} & (empty - busy)


def daemon():
    require(sys.platform == "linux" and platform.machine() == "aarch64", "请在 Linux ARM64 宿主机运行。")
    require(shutil.which("docker"), "找不到 Docker CLI。请先由管理员准备宿主机。")
    env = {k: v for k, v in os.environ.items() if k in
           {"HOME", "PATH", "LANG", "LC_ALL", "XDG_RUNTIME_DIR", "DOCKER_CONFIG", "DOCKER_CONTEXT", "DOCKER_HOST"}}
    remote = "只允许当前宿主机的本地 Docker Unix 套接字，请先切回本机上下文。"
    require(not (env.get("DOCKER_HOST") and env.get("DOCKER_CONTEXT")), remote)
    endpoint = env.get("DOCKER_HOST")
    if not endpoint:
        context = call(["docker", "context", "show"], env)
        require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", context), remote)
        endpoint = call(["docker", "context", "inspect", "--format",
                         '{{(index .Endpoints "docker").Host}}', context], env)
    require(endpoint in {"unix:///var/run/docker.sock", "unix:///run/docker.sock",
                         f"unix:///run/user/{os.getuid()}/docker.sock"}, remote)
    local = Path(endpoint[7:])
    require(local.is_socket() and str(local.resolve()) in
            ("/run/docker.sock", "/var/run/docker.sock", f"/run/user/{os.getuid()}/docker.sock"),
            "本地 Docker 套接字不可用或指向非标准位置。")
    env.pop("DOCKER_CONTEXT", None)
    env["DOCKER_HOST"] = endpoint
    version = call(["docker", "version", "--format", "{{.Server.Os}}/{{.Server.Arch}}"], env)
    require(version in ("linux/arm64", "linux/aarch64"), "Docker 服务端须为本机 Linux ARM64。")
    return env


def inspect(env, key, fields):
    # Request only the fields needed for resource ownership. No container environments or logs.
    template = "[" + ",".join("{{json ." + f + "}}" for f in fields) + "]"
    result = decode(call(["docker", "container", "inspect", "-f", template, key], env))
    require(isinstance(result, list) and len(result) == len(fields), "无法核实容器身份。")
    return dict(zip(fields, result))


def reservations(env):
    occupied = set()
    table = call(["docker", "container", "ls", "-a", "--no-trunc", "--format",
                  "{{.ID}} {{.Names}} {{.State}}"], env)
    for row in table.splitlines():
        fields = row.split()
        require(len(fields) == 3 and re.fullmatch(HEX, fields[0]), "无法读取 Docker 容器清单。")
        cid, name, state = fields
        match = re.fullmatch(r"ascendvox-card-([0-7])", name)
        if match:
            occupied.add(match[1])
        if state in ("exited", "dead"):
            continue
        info = inspect(env, cid, ["HostConfig.Privileged", "HostConfig.Runtime", "HostConfig.Devices",
                                  "HostConfig.DeviceRequests", "HostConfig.DeviceCgroupRules", "Mounts"])
        require(info["HostConfig.Privileged"] is False and info["HostConfig.Runtime"] in ("", "runc")
                and not info["HostConfig.DeviceRequests"] and not info["HostConfig.DeviceCgroupRules"],
                "有容器使用特权、设备请求或自定义运行时，无法确认 NPU 独占。")
        devices = [x["PathOnHost"] for x in info["HostConfig.Devices"] or []]
        devices.extend(x["Source"] for x in info["Mounts"] or [] if x["Type"] == "bind")
        for device in devices:
            path = str(Path(device).resolve())
            require(path not in ("/", "/dev"), "有容器映射了整套宿主设备，无法确认 NPU 独占。")
            card = re.fullmatch(r"/dev/davinci(0|[1-9][0-9]*)", path)
            if card:
                occupied.add(card[1])
            elif path.startswith(("/dev/vdavinci", "/dev/davinci")):
                require(path == "/dev/davinci_manager", "无法确认虚拟设备或非常规设备映射对应的物理卡。")
    return occupied


def choose(env, requested):
    require(not any(os.environ.get(k) for k in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES",
                                                "NPU_VISIBLE_DEVICES")),
            "宿主机存在卡号映射，不能确认物理卡。请在未重映射的宿主终端执行。")
    require(shutil.which("npu-smi") and Path("/usr/local/Ascend/driver").is_dir(),
            "找不到 npu-smi 或昇腾宿主驱动。")
    for node in ("davinci_manager", "devmm_svm", "hisi_hdc"):
        host = Path("/dev", node)
        require(host.is_char_device() and not host.is_symlink(), f"缺少昇腾字符设备 /dev/{node}")
    reserved = reservations(env)
    # Use the host's driver search path, never a user-provided Docker context.
    found = idle_cards(call(["npu-smi", "info"], timeout=25)) - reserved
    choices = sorted(x for x in found if Path("/dev/davinci" + x).is_char_device()
                     and not Path("/dev/davinci" + x).is_symlink())
    require(choices and (requested == "auto" or requested in choices),
            f"无法确认物理卡 {requested} 空闲。请核对 npu-smi info、设备节点和 Docker 容器占用。")
    return choices[0] if requested == "auto" else requested


def free_ports(ports):
    require(len(set(ports)) == 2 and all(type(n) is int and 1 <= n <= 65535 for n in ports),
            "需要两个不同的有效端口。")
    for port in ports:
        try:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
        except OSError:
            raise Failure(f"本机端口 {port} 不可用，请用 --ports 指定两个空闲端口。") from None


def safe_path(value, *, exists=True):
    path = Path(value).expanduser()
    require(path.is_absolute() and path != Path("/") and ".." not in path.parts
            and not re.search(r'[,"\x00-\x1f\x7f]', str(path)) and path.resolve(strict=exists) == path,
            "请使用绝对路径，避开根目录、链接、逗号、双引号及控制字符。")
    return path


def separate(*paths):
    for i, first in enumerate(paths):
        for other in paths[:i]:
            require(not first.is_relative_to(other) and not other.is_relative_to(first),
                    "交付包、模型、录音、外部元数据与工作目录应相互独立且不能嵌套。")


def private(path, create=False):
    if create:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    status = path.stat()
    require(path.is_dir() and path.resolve(strict=True) == path and status.st_uid == os.geteuid()
            and not status.st_mode & 0o077, f"请改用本用户独占的 700 目录：{path}")


def save(path, item):
    with path.open("x", encoding="utf-8") as out:
        json.dump(item, out, sort_keys=True, ensure_ascii=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())


@contextmanager
def workspace(home, release, create):
    area = home / release.key
    require(create or area.is_dir(), "未找到本用户用当前版本启动的服务。请核对原交付包和 ASCENDVOX_HOME。")
    private(home, create)
    private(area, create)
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | (os.O_CREAT if create else 0)
    fd = os.open(home / ".deploy.lock", flags, 0o600)
    try:
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode) and st.st_uid == os.geteuid() and st.st_nlink == 1
                and not st.st_mode & 0o077, "工作目录锁文件不安全。")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Failure("另一次部署或状态操作尚未结束，请稍后重试。") from None
        yield area
    finally:
        os.close(fd)


def source(args, root, home):
    path = safe_path(args.model)
    require(path.is_dir() or path.is_file(), "请指定本地模型目录或其中的单个权重文件。")
    models = path if path.is_dir() else path.parent
    require(models != Path.home() and models != Path("/"), "请把模型放入专用目录，不能挂载整个主目录或根目录。")
    if path.is_file():
        # Docker binds the parent directory for a standalone file. Avoid
        # silently attaching other data from a general downloads folder.
        allowed = {"config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json",
                   "tokenizer.json",
                   "vocabulary.json", "vocabulary.txt", "normalizer.json", "tokenizer_config.json",
                   "added_tokens.json", "special_tokens_map.json", "vocab.json", "merges.txt",
                   "README.md", "LICENSE", ".gitattributes"}
        require(all(p.is_file() and not p.is_symlink() and
                    (p == path or p.name in allowed or p.suffix == ".tiktoken") for p in models.iterdir()),
                "单文件模式会挂载其父目录，请仅保留该权重和配套文件。")
    params = ["--source", "/models" if path.is_dir() else "/models/" + path.name]
    data = None
    if args.metadata is not None:
        data = safe_path(args.metadata)
        require(data.is_dir() and data != Path.home(), "--metadata 需要专用的本地元数据目录。")
        params += ["--metadata", "/data"]
    if args.languages is not None:
        require(len(args.languages) == len(set(args.languages))
                and all(re.fullmatch("[a-z]{2,3}", lang) for lang in args.languages),
                "请用空格分隔不重复的小写语种代码。")
        params += ["--languages", *args.languages]
    separate(root, home, models, *([data] if data else []),
             *([args.audio] if args.command == "transcribe" else []))
    require(args.expect_id is None or re.fullmatch(MODEL, args.expect_id), "请指定完整的登记 ID。")
    require(args.expect_sha256 is None or re.fullmatch(HEX, args.expect_sha256), "指定的权重摘要格式错误。")
    return models, data, params


def registration_flags(args):
    result = []
    if args.expect_id:
        result.extend(["--expect-id", args.expect_id])
    if args.expect_sha256:
        result.extend(["--expect-sha256", args.expect_sha256])
    return result


def canonical(item):
    return json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def profile_frames(profile):
    frames = {"whisper-c288-v1": 288, "whisper-c256-v1": 256, "whisper-c256-lab-v1": 256}.get(profile["schema"])
    require(frames is not None and all(type(profile.get(k)) is list and len(profile[k]) == frames-212
                                       for k in ("positions", "mass")), "短窗校准版本与位置数量不匹配。")
    return frames


def profile_bytes(raw, pin, model_id=None, calibration=None):
    require(0 < len(raw) <= 16384 and hashlib.sha256(raw).hexdigest() == pin,
            "短窗校准文件与指定 SHA256 不符。")
    profile = decode(raw)
    require(isinstance(profile, dict) and profile_frames(profile)
            and profile["method"] == "position_fit4_v1" and profile["teacher_rows"] == 4
            and re.fullmatch(MODEL, profile["model_id"]) and re.fullmatch(HEX, profile["calibration_sha256"])
            and (model_id is None or profile["model_id"] == model_id)
            and (calibration is None or profile["calibration_sha256"] == calibration)
            and canonical(profile) == raw, "短窗校准与注册模型、前四条录音或文件格式不符。")
    return raw


def calibration_rows(manifest):
    """Stage only four signed audio inputs. Never mount a general user directory."""
    import wave
    rows, ids, pins = [], set(), set()
    with regular(safe_path(manifest)).open("rb") as stream:
        for i in range(4):
            line = stream.readline(65537)
            require(line and len(line) <= 65536, "请提供四条短窗校准记录，每行最多 64 KiB。")
            row = decode(line)
            require(isinstance(row, dict) and all(isinstance(row.get(k), str) and row[k]
                    for k in ("request_id", "language", "path")) and row["request_id"] not in ids,
                    f"第 {i+1} 行需要独立编号、已注册语种和音频路径。")
            ids.add(row["request_id"])
            path = regular(safe_path(Path(stream.name).parent / row["path"]))
            error = f"第 {i+1} 行请用 1–4 秒的 16 kHz 单声道 PCM16 WAV 或 .pcm。"
            if path.suffix.lower() == ".wav":
                try:
                    with wave.open(str(path), "rb") as src:
                        n = src.getnframes()
                        require((src.getnchannels(), src.getsampwidth(), src.getframerate(), src.getcomptype())
                                == (1, 2, 16000, "NONE") and 16000 <= n <= 64000, error)
                        pcm = src.readframes(n+1)
                        require(len(pcm) == n*2, error)
                except (wave.Error, EOFError):
                    raise Failure(error) from None
            else:
                require(path.suffix.lower() == ".pcm", error)
                pcm = read(path)
                require(32000 <= len(pcm) <= 128000 and not len(pcm) % 2, error)
            pin = hashlib.sha256(pcm).hexdigest()
            expected = row.get("pcm_sha256", pin)
            require(pin not in pins and isinstance(expected, str) and expected.lower() == pin,
                    f"第 {i+1} 条校准录音重复或 PCM 摘要不符。")
            pins.add(pin)
            rows.append((dict(request_id=f"cal{i}", language=row["language"], path=f"{i}.pcm", pcm_sha256=pin), pcm))
    return rows


def prepare_short(rows, session, launcher, env, release, card, model_id, frames=288):
    from tempfile import TemporaryDirectory
    calibration = hashlib.sha256("".join(row["pcm_sha256"] for row, _ in rows).encode("ascii")).hexdigest()
    with TemporaryDirectory(dir=session / "data", prefix="cal-") as folder:
        with (Path(folder) / "order.jsonl").open("xb") as order:
            for row, pcm in rows:
                (Path(folder) / row["path"]).write_bytes(pcm)
                order.write(canonical(row))
        release.scripts()
        choose(env, card)
        choice = ["--short-frames", "256"] if frames == 256 else []
        output = call([*launcher, "prepare-short", "--registered", "/state/models/" + model_id,
                       "--expect-id", model_id, *choice, "--manifest", f"/data/{Path(folder).name}/order.jsonl",
                       "--run", "/state/fit", "--emit-profile"], env, timeout=None, log=session / "fit.log")
    # Root-owned state may be inaccessible to the host operator. Export only
    # the native profile from stdout, bound to the native file's exact digest.
    result = response(output, "short_profile_sha256")
    require(result["short_profile"] == "/state/fit/short-profile.json" and result["model_id"] == model_id
            and result["teacher_rows"] == 4 and result["calibration_sha256"] == calibration,
            "短窗拟合回执与本次模型或输入不符。")
    pin = result["short_profile_sha256"]
    path = session / "short-profile.json"
    raw = profile_bytes(canonical(result["profile"]), pin, model_id, calibration)
    require(profile_frames(result["profile"]) == frames, "校准返回的编码位置数量与请求不符。")
    with path.open("xb") as out:
        out.write(raw)
    print("短窗校准文件", path)
    print("短窗校准 SHA256", pin)


def copy_audio(args, path):
    # Model registration may take a while. Bind the selected regular file
    # again, and expose only its private snapshot through the read-only mount.
    fd = os.open(args.audio, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    digest = hashlib.sha256()
    with os.fdopen(fd, "rb") as src, path.open("xb") as dst:
        def check_source():
            before, now = args.audio_stat, os.fstat(fd)
            require(os.path.samestat(before, now) and before.st_size == now.st_size
                    and before.st_mtime_ns == now.st_mtime_ns and before.st_ctime_ns == now.st_ctime_ns,
                    "选定的录音已变化，请确认原文件后重试。")
        check_source()
        for block in iter(lambda: src.read(1 << 20), b""):
            dst.write(block)
            digest.update(block)
        check_source()
        require(dst.tell() == args.audio_stat.st_size, "录音复制不完整。")
    return digest.hexdigest()


def transcribe(args, session, launcher, env, release, card, record):
    from tempfile import TemporaryDirectory

    model_id = record["model_id"]
    require(args.language is None or args.language in record["languages"], "--language 不在已注册语种中。")
    flags = ["transcribe", "--registered", "/state/models/" + model_id, "--expect-id", model_id,
             "--device", "910B3", "--run", "/state/transcribe-run", "--emit-files",
             "--task", args.task, "--beam-size", str(args.beam_size), "--temperature", "0",
             "--feature-padding", args.feature_padding, "--batch-size", str(args.batch_size),
             "--vad-filter" if args.vad else "--no-vad-filter"]
    if args.language:
        flags += ["--language", args.language]
    if args.no_context:
        flags.append("--no-context")
    if args.timestamp_mode:
        flags += ["--timestamp-mode", args.timestamp_mode]
    if args.word_timestamps:
        flags.append("--word-timestamps")
    kinds = ["json"]
    if args.subtitles != "none":
        flags += ["--subtitles", args.subtitles]
        kinds += ["srt", "vtt"] if args.subtitles == "both" else [args.subtitles]

    # Keep ownership on the host even with a root container and umask 077.
    out = session / "transcript"
    stage = session / "state" / ".transcript-export"
    stage.mkdir(mode=0o700)
    try:
        slots = {kind: stage / f"transcript.{kind}" for kind in kinds}
        for path in slots.values():
            path.touch(mode=0o600, exist_ok=False)
        before = {kind: path.stat() for kind, path in slots.items()}
        with TemporaryDirectory(dir=session / "data", prefix="audio-") as folder:
            path = Path(folder) / "input"
            audio_pin = copy_audio(args, path)
            release.scripts()
            choose(env, card)
            try:
                output = call([*launcher, *flags, "--audio", f"/data/{path.parent.name}/input"], env, timeout=None)
            except Failure as exc:
                raise Failure(f"{exc}。请确认录音可解码、工作区空间足够、模型支持所选任务和语种。") from None
        info = response(output, "files_sha256")
        captions = {k: "/state/.transcript-export/" + v.name for k, v in slots.items() if k != "json"}
        language, count, duration = info["language"], info["segments"], info["duration"]
        require(info["model_id"] == model_id and info["output"] == "/state/.transcript-export/transcript.json"
                and info.get("subtitles", {}) == captions and type(count) is int and count >= 0
                and type(duration) in (int, float) and 0 <= duration < float("inf")
                and (language in record["languages"] or language == "und" and not count)
                and (args.language is None or language == args.language), "转录回执与本次调用不符。")
        private(stage)
        require(set(stage.iterdir()) == set(slots.values()), "转录结果缺失或多出文件。")
        for kind, path in slots.items():
            st = regular(path).stat()
            require(os.path.samestat(st, before[kind]) and st.st_uid == os.geteuid() and st.st_nlink == 1
                    and stat.S_IMODE(st.st_mode) == 0o600 and (st.st_size or kind == "srt" and not count),
                    "转录结果文件异常。")
        pins = {k: sha(p) for k, p in slots.items()}
        require(info["files_sha256"] == pins, "转录结果 SHA256 不符。")
        receipt = dict(ok=True, release_sha256=release.pin, image=release.image, model_id=model_id,
                       card=card, task=args.task, language=language, segments=count, duration=duration,
                       beam_size=args.beam_size, vad=args.vad, word_timestamps=args.word_timestamps,
                       batch_size=args.batch_size, condition_on_previous_text=not args.no_context,
                       feature_padding=args.feature_padding, audio_sha256=audio_pin, files_sha256=pins,
                       files={k: str(out / p.name) for k, p in slots.items()})
        save(stage / "receipt.json", receipt)
        stage.rename(out)
        return receipt
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def up_args(item):
    args = ["up", "--registered", "/state/models/" + item["model_id"], "--expect-id", item["model_id"],
            "--ports", *map(str, item["ports"])]
    if item.get("short_window"):
        args += ["--short-window", "--batch-size", str(item["batch_size"])]
        if item.get("short_repeat_guard"):
            args.append("--short-repeat-guard")
        if item.get("preview_boost_ms"):
            args += ["--preview-boost-ms", str(item["preview_boost_ms"])]
        if item.get("early_eos"):
            args += ["--early-eos", item["early_eos"]]
        if item.get("short_profile_sha256"):
            args += ["--short-profile", "/data/short-profile.json", "--short-profile-sha256", item["short_profile_sha256"]]
        else:
            args += ["--short-positions", "graded"]
    return args


def service_mapping(item, details, mounts):
    """Verify the deployed device policy, independently of permission to stop a known owner."""
    error = "设备策略或驱动挂载与本次启动不符。请核实后用原包 stop 停止本服务。"
    # deploy.sh uses the daemon's default runtime, which can be an Ascend runtime.
    require(isinstance(item["runtime"], str) and details["HostConfig.Runtime"] == item["runtime"]
            and details["HostConfig.DeviceRequests"] in (None, [])
            and details["HostConfig.DeviceCgroupRules"] in (None, []), error)
    driver = "/usr/local/Ascend/driver"
    expected = {driver: driver, "/usr/local/bin/npu-smi": item["npu_smi"]}
    config = "/etc/ascend_install.info"
    if config in mounts:
        expected[config] = config
    for dest, source in expected.items():
        bind = mounts.get(dest, {})
        require(bind.get("Type") == "bind" and bind.get("Source") == source
                and bind.get("RW") is False, error)
    for dest, mount in mounts.items():
        # The three data folders are already checked against the private
        # session. They may live on a tmpfs such as /dev/shm.
        if dest in ("/state", "/models", "/data") or mount["Type"] != "bind":
            continue
        # Reject additional devices exposed outside the explicit --device list.
        require(all(p != "/" and not PurePosixPath(p).is_relative_to("/dev")
                    for p in (dest, mount["Source"])), error)


def owner(env, release, item, session, *, check_mapping=False):
    """Check the immutable ID, the exact launch arguments and all customer mounts."""
    card = item["card"]
    cid = item["container_id"]
    run = item["run"]
    slot = session.name
    error = "容器与本次启动凭据不一致，未执行服务操作。请核对原包和工作目录。"
    require(item["schema"] == "ascendvox-container-v1" and item["release_sha256"] == release.pin
            and item["image"] == release.image and item["slot"] == slot
            and re.fullmatch(HEX, cid) and re.fullmatch(MODEL, item["model_id"])
            and re.fullmatch(HEX, item["weights_sha256"])
            and re.fullmatch(f"up-card-{card}-" + r"\d{8}T\d{6}Z-\d+", run), error)
    fields = ["Id", "Name", "Image", "State.Running", "Config.Cmd", "Config.Labels",
              "HostConfig.Devices", "HostConfig.NetworkMode", "HostConfig.Privileged", "Mounts"]
    if check_mapping:
        fields.extend(["HostConfig.Runtime", "HostConfig.DeviceRequests", "HostConfig.DeviceCgroupRules"])
    details = inspect(env, cid, fields)
    labels = details["Config.Labels"]
    require(details["Id"] == cid and details["Name"] == "/ascendvox-card-" + card
            and details["Image"] == release.image and details["State.Running"] is True
            and isinstance(labels, dict) and labels.get("io.ascendvox.task") == "up"
            and labels.get("io.ascendvox.run") == run
            and details["Config.Cmd"] == up_args(item) + ["--run", "/state/" + run]
            and details["HostConfig.NetworkMode"] == "host" and details["HostConfig.Privileged"] is False, error)
    nodes = {"/dev/davinci" + card, "/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"}
    devices = details["HostConfig.Devices"]
    require(len(devices) == len(nodes) and {(d["PathOnHost"], d["PathInContainer"], d["CgroupPermissions"])
            for d in devices} == {(n, n, "rw") for n in nodes}, error)
    mounts = {m["Destination"]: m for m in details["Mounts"]}
    require(len(mounts) == len(details["Mounts"]), error)
    for dest, host, writable in (("/state", str(session / "state"), True),
                                 ("/models", item["models"], False), ("/data", item["data"], False)):
        bind = mounts[dest]
        require(bind["Type"] == "bind" and bind["Source"] == host and bind["RW"] is writable, error)
    volume = mounts["/opt/whisper/app"]
    require(volume["Type"] == "volume"
            and volume["Name"] == f"ascendvox-{release.image[7:23]}-card-{card}-{slot}", error)
    if check_mapping:
        service_mapping(item, details, mounts)


def status(env, release, item, session):
    owner(env, release, item, session, check_mapping=True)
    release.scripts()
    # The original launcher checks the live PID and both HTTP listeners.
    # Keep its log tail private. Read only this immutable container's readiness record.
    result = call(["bash", release.dist / "deploy.sh", "status"], dict(env, ASR_CARD=item["card"]))
    require(result.splitlines()[-1] == "Loopback ports " + str(item["ports"]), "两个本地监听端口未能通过健康检查。")
    ready = decode(call(["docker", "exec", item["container_id"], "cat", "/state/" + item["run"] + "/ready.json"], env))
    plan = ready["execution_plan"]
    require(ready["ports"] == item["ports"] and ready["model"] == plan["model_id"] == item["model_id"]
            and plan["weights_sha256"] == item["weights_sha256"] and plan["device"] == "910B3",
            "就绪记录与模型、设备或端口不一致，请检查本次运行日志。")
    if item.get("short_window"):
        pin = item.get("short_profile_sha256")
        window = plan.get("short_window", {})
        require(ready["batch_size"] == item["batch_size"] and ready["queue_capacity"] == 48
                and ready["batch_wait_ms"] == 0 and plan.get("online_warmup") == "silence_all_widths_v1"
                and plan.get("engine") == "eager" and plan.get("dtype") == "float16"
                and plan.get("eager_frontend") == "npu-dft" and plan["encoder_trial"]["mode"] == "short-graph"
                and plan["encoder_trial"]["format_request"] == "allow_internal_format=False"
                and plan["decoder_trial"]["mode"] == "vector-graph" and plan.get("eos_interval") == 4
                and window.get("method") == ("position_fit4_v1" if pin else "graded_5_2_v1")
                and plan.get("preview_boost_ms") == item.get("preview_boost_ms")
                and plan.get("early_eos") == item.get("early_eos")
                and plan.get("short_repeat_guard") == ("periodic_suffix_20_v1" if item.get("short_repeat_guard") else None)
                and window.get("profile_sha256") == pin and window.get("rows") == item.get("short_frames", 288)
                and window.get("npu_dft_frames") == 448 and (window["min_samples"], window["max_samples"]) == (16000, 64000),
                "实际短窗配置与本次请求不符。请检查就绪记录。")
        print("短窗 1–4 秒", window["method"], "批宽", ready["batch_size"])
        if item.get("short_repeat_guard"):
            print("循环抑制", plan["short_repeat_guard"])
        if item.get("preview_boost_ms"):
            print("首段预览优先级", plan["preview_boost_ms"], "ms")
        if item.get("early_eos"):
            print("提前返回模式", plan["early_eos"])
    owner(env, release, item, session, check_mapping=True)
    print("服务就绪，物理卡", item["card"], "模型", item["model_id"])
    print("就绪记录", session / "state" / item["run"] / "ready.json")
    for port in item["ports"]:
        print(f"http://127.0.0.1:{port}/healthz")


def current(area, card):
    available = [str(n) for n in range(8) if (area / f"card-{n}.json").exists()]
    if card == "auto":
        require(len(available) == 1, "请用 --card 指定本版已启动的物理卡。记录：" + (", ".join(available) or "无"))
        card = available[0]
    require(card in available, f"未找到本版在物理卡 {card} 上的启动凭据。")
    pointer = area / f"card-{card}.json"
    item = decode(read(pointer))
    require(item["card"] == card and re.fullmatch(r"av[0-9a-f]{24}", item["slot"]), "启动凭据的卡号或目录有误。")
    session = area / item["slot"]
    private(session)
    require(read(pointer) == read(session / "owner.json"), "启动凭据不一致。")
    return item, session, pointer


def manage(env, release, area, args):
    item, session, pointer = current(area, args.card)
    if args.command == "status":
        status(env, release, item, session)
        return
    owner(env, release, item, session)
    # deploy.sh stop resolves the name again. A replacement with the same
    # name and image must never be stopped, even if it races this command.
    cid = item["container_id"]
    print("正在停止本版容器", cid)
    require(call(["docker", "stop", "--time", "180", cid], env, timeout=210) == cid,
            "未收到预期的停止回执，请检查容器状态。")
    pointer.rename(session / "stopped.json")
    print("已停止。保留登记、日志和运行记录：", session)


def response(output, field):
    # Ignore compiler diagnostics and retain exactly one machine-readable receipt.
    candidates = []
    for line in output.splitlines():
        if line.startswith("{"):
            data = decode(line)
            if isinstance(data, dict) and field in data:
                candidates.append(data)
    require(len(candidates) == 1, f"预期一份有效回执，缺少或重复字段 {field}。")
    return candidates[0]


def operate(env, release, area, args, card, model):
    slot = "av" + secrets.token_hex(12)
    session = area / slot
    session.mkdir(mode=0o700)
    for folder in ("models", "data", "state"):
        (session / folder).mkdir(mode=0o700)
    print("物理卡", card, "本次记录", session)
    env = dict(env, ASR_CARD=card, ASR_BUILD_SLOT=slot, ASR_MODELS=str(session / "models"),
               ASR_DATA=str(session / "data"), ASR_STATE=str(session / "state"))
    launcher = ["bash", release.dist / "deploy.sh"]
    print("检查容器、依赖和 CPU 接口。首次载入镜像需要几分钟。")
    release.scripts()
    cpu = call(["bash", release.dist / "verify_container.sh"],
               dict(env, ASR_RELEASE_SHA256=release.manifest_sha256), timeout=None, log=session / "verify.log")
    require({"RELEASE_DIGEST_CHECKED", "CONTAINER_CPU_PASS"} <= set(cpu.splitlines()), "容器 CPU 预检未通过。")
    # Image loading and CPU diagnostics can be slow. Recheck idleness at the
    # device boundary before invoking the same probe used by verify_container.sh.
    release.scripts()
    choose(env, card)
    probe = call([*launcher, "doctor", "--npu"], env, timeout=None, log=session / "npu.log")
    info = response(probe, "npu")
    require(info["ok"] is True and info["integrity"] == release.inventory
            and info["npu"]["card"] == "910B3" and info["npu"]["device"] == "npu", "昇腾设备自检回执异常。")
    print("910B3 单设备 FP16 自检通过。")
    if args.command == "verify":
        return
    models, data, params = model
    inputs = dict(env, ASR_MODELS=str(models), ASR_DATA=str(data or env["ASR_DATA"]))
    print("检查模型格式、词表和权重，注册为独立快照。")
    release.scripts()
    scan = response(call([*launcher, "probe", *params], inputs, timeout=None, log=session / "probe.log"), "source_format")
    require(scan["check"] == "structure_only" and scan["weights_verified"] is False, "无法确认模型结构。")
    require(args.languages is None or scan.get("languages") == sorted(args.languages),
            "模型词表与指定语种不一致。")
    result = call([*launcher, "register", *params, "--registry", "/state/models", *registration_flags(args)],
                  inputs, timeout=None, log=session / "register.log")
    record = response(result, "model_id")
    model_id = record["model_id"]
    require(re.fullmatch(MODEL, model_id) and record["root"] == "/state/models/" + model_id
            and record["source_format"] == scan["source_format"]
            and (args.languages is None or record.get("languages") == sorted(args.languages))
            and re.fullmatch(HEX, record["weights_sha256"])
            and (args.expect_id is None or args.expect_id == model_id)
            and (args.expect_sha256 is None or args.expect_sha256 == record["verified_source_sha256"]),
            "注册回执与指定模型不一致。")
    print("已注册", record["source_format"], model_id)
    if args.command == "prepare-short":
        return prepare_short(args.rows, session, launcher, env, release, card, model_id, args.short_frames)
    if args.command == "transcribe":
        return transcribe(args, session, launcher, env, release, card, record)
    # Only registration sees the original input directories. The service
    # consumes its immutable snapshot with the exact expected identity.
    item = dict(schema="ascendvox-container-v1", release_sha256=release.pin, image=release.image,
                models=env["ASR_MODELS"], data=env["ASR_DATA"], slot=slot, card=card, ports=args.ports,
                model_id=model_id, weights_sha256=record["weights_sha256"])
    if args.short_window:
        item.update(short_window=True, batch_size=args.batch_size or 1)
        if args.short_repeat_guard:
            item["short_repeat_guard"] = True
        if args.preview_boost_ms:
            item["preview_boost_ms"] = args.preview_boost_ms
        if args.early_eos:
            item["early_eos"] = args.early_eos
        if args.short_profile is not None:
            require(decode(args.profile)["model_id"] == model_id, "短窗校准与本次注册模型不符。")
            (session / "data" / "short-profile.json").write_bytes(args.profile)
            item["short_profile_sha256"] = args.short_profile_sha256
            item["short_frames"] = profile_frames(decode(args.profile))
    free_ports(args.ports)
    release.scripts()
    choose(env, card)
    smi = shutil.which("npu-smi", path=env.get("PATH"))
    require(smi, "启动前找不到宿主机 npu-smi。")
    item["npu_smi"] = str(Path(smi).resolve(strict=True))
    print("即将启动，首次编译较慢。日志目录", session / "state")
    out = call([*launcher, *up_args(item)], env, timeout=None, log=session / "up.log")
    name = "ascendvox-card-" + card
    ready = re.fullmatch("READY " + re.escape(env["ASR_STATE"]) + r"/(up-card-\d+-\d{8}T\d{6}Z-\d+)/ready\.json",
                         out.splitlines()[-1])
    require(ready and f"Starting {name}. Evidence in {env['ASR_STATE']}/{ready[1]}" in out.splitlines(),
            "找不到此次服务的启动回执。请保留工作目录并核对 up.log。")
    launch = inspect(env, name, ["Id", "HostConfig.Runtime"])
    item.update(run=ready[1], container_id=launch["Id"], runtime=launch["HostConfig.Runtime"])
    owner(env, release, item, session)
    # Publish control only after matching the immutable identity. Keep it if
    # a later readiness or driver check fails, so explicit stop remains safe.
    save(session / "owner.json", item)
    save(session / "active.json", item)
    (session / "active.json").replace(area / f"card-{card}.json")
    status(env, release, item, session)
    print(f"检查服务可执行 bash docker.sh status --card {card}")
    print(f"停止本服务可执行 bash docker.sh stop --card {card}")


def options(argv):
    parser = argparse.ArgumentParser(prog="bash docker.sh", description=HELP, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    groups = parser.add_subparsers(dest="command", required=True)
    for command in ("doctor", "verify", "prepare-short", "transcribe", "up", "status", "stop"):
        sub = groups.add_parser(command, allow_abbrev=False)
        sub.add_argument("--card", choices=["auto", *map(str, range(8))], default="auto", help="宿主机物理卡号")
        if command == "verify":
            sub.add_argument("--npu", action="store_true", help="完成离线深验后在本地 Docker 运行设备探测")
        if command == "prepare-short":
            sub.add_argument("--short-frames", type=int, default=288, choices=(288, 256),
                             help="编码位置数，默认 288。试用 256 时请独立评估质量")
            sub.add_argument("--manifest", required=True, help="前四行分别对应不同的 1–4 秒录音，JSONL 绝对路径")
        if command == "up":
            sub.add_argument("--short-window", action="store_true", help="实验性 1–4 秒短窗，仅适用于已指定语种的单条录音")
            sub.add_argument("--batch-size", type=int, choices=range(1, 21), metavar="1..20", help="短窗批宽，默认 1")
            sub.add_argument("--preview-boost-ms", type=int, choices=range(1,25), metavar="1..24",
                             help="短窗队列优先处理标有 X-First-Preview: 1 的首段预览")
            sub.add_argument("--early-eos", choices=("shadow","dispatch"), help="短窗实验。只观察或提前返回已结束的行")
            sub.add_argument("--short-repeat-guard", action="store_true", help="短窗试用循环抑制，可能改变正常重复语音")
            sub.add_argument("--short-profile", help="prepare-short 生成的短窗校准文件绝对路径")
            sub.add_argument("--short-profile-sha256", help="短窗校准文件的可信 SHA256")
            sub.add_argument("--ports", nargs=2, type=int, default=[18080, 18081])
        if command in ("up", "prepare-short", "transcribe"):
            sub.add_argument("model", help="专用模型目录或单权重文件的绝对路径")
            sub.add_argument("--metadata", help="配套元数据目录的绝对路径")
            sub.add_argument("--languages", nargs="+", metavar="代码", help="仅注册指定语种，默认使用词表全部语种")
            sub.add_argument("--expect-id", help="审核过的完整登记 ID")
            sub.add_argument("--expect-sha256", help="可信的单文件权重 SHA256")
        if command == "transcribe":
            sub.add_argument("audio", help="本地录音文件的绝对路径")
            sub.add_argument("--language", help="例如 en、ha、pcm，省略时自动识别")
            sub.add_argument("--task", choices=("transcribe", "translate"), default="transcribe")
            sub.add_argument("--vad", action=argparse.BooleanOptionalAction, default=True, help="默认启用声学端点检测")
            sub.add_argument("--beam-size", type=int, choices=range(1, 17), default=1, metavar="1..16")
            sub.add_argument("--word-timestamps", action="store_true", help="在 JSON 中输出词时间")
            sub.add_argument("--subtitles", choices=("srt", "vtt", "both", "none"), default="both")
            sub.add_argument("--timestamp-mode", choices=("window", "tokens"))
            sub.add_argument("--feature-padding", choices=("waveform", "faster_whisper"), default="waveform")
            sub.add_argument("--no-context", action="store_true", help="不让上段文本影响下段")
            sub.add_argument("--batch-size", type=int, choices=range(1, 17), default=1, metavar="1..16",
                             help="文件内分段批宽，超过 1 需 --no-context")
    require(sum(token in ("--vad", "--no-vad") for token in argv) <= 1, "请只指定一次 VAD 选项。")
    for flag in ("--language", "--task", "--feature-padding", "--timestamp-mode", "--subtitles",
                 "--beam-size", "--word-timestamps", "--no-context", "--card", "--ports", "--metadata",
                 "--languages", "--expect-id", "--expect-sha256", "--manifest", "--short-frames",
                 "--short-window", "--short-repeat-guard", "--preview-boost-ms", "--early-eos", "--batch-size", "--short-profile", "--short-profile-sha256"):
        require(sum(token.split("=", 1)[0] == flag for token in argv) <= 1, f"请只指定一次 {flag}。")
    return parser.parse_args(argv)


def main(script, argv):
    if not argv or argv == ["help"]:
        print(HELP)
        return
    args = options(argv)
    if args.command == "verify" and not args.npu:
        require(args.card == "auto", "离线深验不使用卡号。如需设备验证，请加 --npu。")
        Release(script, True)
        return
    if args.command == "transcribe":
        require(args.batch_size == 1 or args.no_context, "分段批宽超过 1 需 --no-context。")
        require(args.language is None or re.fullmatch("[a-z]{2,3}", args.language),
                "--language 需要两到三位小写语种代码，自动识别时省略。")
        require(args.language is None or args.languages is None or args.language in args.languages,
                "--language 必须属于 --languages 指定的注册语种。")
        args.audio = regular(safe_path(args.audio))
        args.audio_stat = args.audio.stat()
        require(args.audio_stat.st_size, "录音为空。")
    if args.command == "prepare-short":
        args.rows = calibration_rows(args.manifest)
    if args.command == "up":
        require(not args.preview_boost_ms or (args.short_window and (args.batch_size or 1)>1),
                "--preview-boost-ms 需要 --short-window 及 --batch-size 2 至 20。")
        require(not args.early_eos or (args.short_window and (args.batch_size or 1)>1),
                "--early-eos 需要 --short-window 及 --batch-size 2 至 20。")
        require(not args.short_repeat_guard or args.short_window, "--short-repeat-guard 仅用于 --short-window。")
        require(args.batch_size is None or args.short_window, "--batch-size 仅用于 --short-window。")
        if args.short_profile is not None or args.short_profile_sha256 is not None:
            require(args.short_window and args.short_profile is not None and re.fullmatch(HEX, args.short_profile_sha256 or ""),
                    "复用短窗校准需同时指定 --short-window、--short-profile 和 --short-profile-sha256。")
            args.profile = profile_bytes(read(safe_path(args.short_profile)), args.short_profile_sha256, args.expect_id)
    inherited = os.environ.get("ASR_CARD")
    if inherited is not None:
        require(re.fullmatch("[0-7]", inherited) and args.card in ("auto", inherited),
                "ASR_CARD 格式错误或与 --card 冲突，请只指定一个物理卡号。")
        args.card = inherited
    env = daemon()
    if args.command in ("status", "stop", "doctor"):
        release = Release(script, False)
    if args.command == "doctor":
        print("本机 Docker 和基础文件可用。当前可选物理卡", choose(env, args.card))
        print("此项未实测 NPU，请使用 bash docker.sh verify --npu 或直接 up。")
        return
    home = safe_path(os.environ.get("ASCENDVOX_HOME", Path.home() / ".local/state/ascendvox"), exists=False)
    root = Path(script).absolute().parent
    separate(root, home)
    if args.command in ("status", "stop"):
        with workspace(home, release, False) as area:
            manage(env, release, area, args)
        return
    model = source(args, root, home) if args.command in ("up", "prepare-short", "transcribe") else None
    if args.command == "up":
        limit = os.environ.get("ASR_READY_SECONDS", "1200")
        require(re.fullmatch("[1-9][0-9]{0,4}", limit), "ASR_READY_SECONDS 需要 1 到 99999 之间的整数。")
        env["ASR_READY_SECONDS"] = limit
        free_ports(args.ports)
    choose(env, args.card)
    with redirect_stdout(sys.stderr if args.command == "transcribe" else sys.stdout):
        release = Release(script, True)
        with workspace(home, release, True) as area:
            card = choose(env, args.card)
            receipt = operate(env, release, area, args, card, model)
    if args.command == "transcribe":
        print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main(sys.argv[1], sys.argv[2:])
    except KeyboardInterrupt:
        sys.exit("操作已中断，请核对原包的 status 和本次记录。")
    except (Failure, OSError, ValueError, TypeError, KeyError, IndexError, RecursionError, tarfile.TarError,
            subprocess.TimeoutExpired) as exc:
        print("操作未完成。", str(exc), file=sys.stderr)
        sys.exit(2)
ASCENDVOX_DOCKER
