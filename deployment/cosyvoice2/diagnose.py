"""Local, optional launch guidance. No downloads, driver calls, credentials or service startup."""
from importlib.util import find_spec
import os
from pathlib import Path
import platform
import shutil
import sys


def _parent(path):
    return next(p for p in (path, *path.parents) if p.exists())


def _usable(node):
    return node.is_char_device() and os.access(node, os.R_OK | os.W_OK)


def _driver_hint():
    paths = ("/usr/local/Ascend/driver/lib64", "/usr/local/Ascend/driver/lib64/driver",
             "/usr/local/Ascend/driver/lib64/common", *os.environ.get("LD_LIBRARY_PATH", "").split(":"))
    return any(os.access(Path(p) / "libascend_hal.so", os.R_OK) for p in paths if p.startswith("/"))


def diagnose(args, root, check_port, check_recording):
    issues = 0

    def check(label, ok, hint, *, advisory=False):
        nonlocal issues
        if not ok and not advisory:
            issues += 1
        result = "OK" if ok else "NOTE" if advisory else "FIX"
        print(f"[{result}] {label}" + ("" if ok else f"  {hint}"))

    print(f"AscendVox · {args.backend} · local checks / 本机检查")
    native = args.backend == "native"
    docker = args.backend == "docker"
    wheels = native or args.backend == "arm-cpu" or (docker and args.import_weights is not None)
    if wheels or docker:
        check("Linux ARM64", platform.machine() == "aarch64",
              "Use the ARM64 host, or select cpu with your own dependencies. / 请核对目标机架构。")
    if wheels:
        version = os.confstr("CS_GNU_LIBC_VERSION") or ""
        major, _, minor = version.removeprefix("glibc ").partition(".")
        check("glibc 2.28+", major.isdigit() and minor.isdigit() and (int(major), int(minor)) >= (2, 28),
              "Use a recent glibc distribution or the Docker image. / 检查系统 C 库版本。")
        online = (root / "wheelhouse.py").is_file() and (root / "runtime.sha256").is_file()
        ready = (root / "runtime/wheels.sha256").is_file() if online else (root / "runtime/wheels").is_dir()
        check("Python 3.11 + ARM64 " + ("wheel lock" if online else "wheels"),
              sys.version_info[:2] == (3, 11) and ready, "Extract the ARM64 kit. / 核对 ARM64 安装包。")
        if online:
            print("[NOTE] Index availability and downloads are checked during preparation. / 预备阶段才会联网。")
    elif not docker:
        modules = ["torch", "torchaudio", "numpy", "yaml", "onnxruntime", "safetensors", "tokenizers", "soundfile"]
        if args.backend == "installed":
            modules.append("torch_npu")
        missing = [name for name in modules if find_spec(name) is None]
        check("Python modules / 推理依赖", not missing, "Missing / 缺少 " + ", ".join(missing))

    if docker:
        check("Docker CLI", shutil.which("docker"), "Install Docker or choose native. / 检查 Docker 安装。")
        check("Docker socket / 本机接口", os.access("/var/run/docker.sock", os.R_OK | os.W_OK),
              "Check your Docker context and account. / 检查当前账户对 Docker 的访问权限。", advisory=True)
        image = args.image or root / "image"
        check("Offline image / 离线镜像", (image / "ascendvox-cosyvoice2-arm64.tar").is_file(),
              "Supply the archive or allow the pinned image build. / 准备镜像包或首次构建所需基础镜像。",
              advisory=args.image is None)
        check("Ascend driver / 驱动", Path("/usr/local/Ascend/driver").is_dir(),
              "Run on an Ascend host with the driver installed. / 检查宿主机驱动目录。")
        devices = [f"davinci{args.card}", "davinci_manager", "devmm_svm", "hisi_hdc"]
        for item in devices:
            check("/dev/" + item, _usable(Path("/dev") / item),
                  "Check physical card mapping and access. / 检查物理卡号与设备权限。")
    elif args.backend in ("native", "installed"):
        ready = os.environ.get("ASCEND_HOME_PATH") or (native and Path(
            "/usr/local/Ascend/ascend-toolkit/set_env.sh").is_file())
        check("CANN", ready, "Activate your CANN environment. / 激活 CANN 运行环境。", advisory=True)
        check("libascend_hal.so", _driver_hint(),
              "Confirm your driver library path. / 检查驱动库路径。", advisory=True)
        check("Ascend device access / 设备访问", any(p.name[7:].isdigit() and _usable(p)
              for p in Path("/dev").glob("davinci[0-9]*")),
              "Check assignment and device permissions. / 检查设备分配和权限。", advisory=True)
        print(f"[NOTE] Confirm logical card {args.card} is assigned and idle. / 请确认逻辑卡号与空闲状态。")

    state = args.state.expanduser().resolve()
    private = not state.exists() or (state.is_dir() and state.stat().st_uid == os.getuid()
                                     and not state.stat().st_mode & 0o077)
    parent = _parent(state)
    check("Private state / 工作目录", private and parent.is_dir() and os.access(parent, os.W_OK | os.X_OK)
          and not state.is_relative_to(root),
          "Choose an owned, writable --state outside the kit (0700). / 包外指定可写私有目录。")
    model = args.model.resolve() if args.model else state / "model"
    if args.download and not model.exists():
        storage = _parent(model.parent)
        check("Model download / 模型下载目录",
              (storage == model.parent or not args.model) and os.access(storage, os.W_OK | os.X_OK)
              and shutil.disk_usage(storage).free >= 3 << 30,
              "Check the parent and allow 3 GiB for the model. / 检查父目录和剩余空间。", advisory=True)
    elif args.model or model.exists():
        check("Model layout / 模型目录", os.access(model / "cosyvoice2.yaml", os.R_OK),
              "Point --model to the folder containing cosyvoice2.yaml. / 核对模型根目录。")
    else:
        print("[NOTE] Select --model DIR or --download at launch. / 启动时指定模型目录或下载。")
    if args.import_weights:
        check("Derived weights / 衍生权重", os.access(args.import_weights.expanduser(), os.R_OK),
              "Point --import-weights to a local export. / 请提供可读的本地导出文件或目录。")
        print("[NOTE] Allow another 4 GiB in the state directory for conversion. / 首次导入请另预留 4 GiB。")
    if args.reference:
        try:
            check_recording(args.reference)
            usable = os.access(args.reference, os.R_OK)
        except (OSError, ValueError):
            usable = False
        check("Reference / 参考音", usable,
              "Use 3–10 seconds of clear 16 or 24 kHz speech. / 检查录音路径、采样率和时长。")
    if args.model_speaker:
        trained = model / "spk2info.pt"
        check("Trained speakers / 训练音色表", args.model and not args.download and trained.is_file()
              and not trained.is_symlink() and os.access(trained, os.R_OK),
              "Use --model with the fine-tune containing spk2info.pt. / 请指定含训练音色表的微调模型。")
    if args.voices:
        check("Voice registry / 音色目录", sum((args.voices / f).is_file()
              for f in ("voices.json", "voices.safetensors")) == 1,
              "Supply one voices.json or voices.safetensors. / 提供一份音色表。")
    try:
        check_port(args.port)
        available = True
    except (OSError, ValueError):
        available = False
    check(f"Loopback / 回环端口 {args.port}", available, "Choose a free --port. / 选择未占用端口。")
    print(f"{issues} blocking issue(s). No inference ran. / 发现 {issues} 个阻塞项，未执行推理。")
    return 2 if issues else 0
