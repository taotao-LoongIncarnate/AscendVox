# 昇腾直装、Docker 与原生套件

[English](installation.md) · [组件矩阵](components.zh-CN.md) · [CPU 首跑](start.zh-CN.md)

[下载 SDK 并设置 REL 和 LEDGER](start.zh-CN.md#安装组件)。

## ARM64 直装

目标为 Linux aarch64、910B3、匹配驱动、CANN 8.5.1、CPython 3.11、venv 和 pip。使用同一候选的源码和已核验 SDK。`REL` 和 `LEDGER` 的来源见[清单校验](components.zh-CN.md#校验和增删)。x86 CPU 的依赖不可复用于昇腾。

### 准备材料

在带有 CPython 3.12、pip 和 FFmpeg Flite 的联网构建机选择模型，先[核实许可](start.zh-CN.md#选择模型与权重)。工具交叉下载 ARM64 的 wheel，检查包元数据、ELF 架构和依赖闭包。

```bash
export FAMILY=canary
export CACHE="$(mktemp -d)"
python3.12 -m venv "$CACHE/tools"
"$CACHE/tools/bin/python" -Im pip install packaging==24.2
"$CACHE/tools/bin/python" -IB tools/inference_stack.py ascend "$FAMILY" --download "$CACHE/wheels"
python3.12 -IBS examples/samples.py "$CACHE/samples"
python3.12 -IBS examples/checkpoint.py "$FAMILY" --download "$CACHE/weights"
```

将 `wheels`、`samples` 和获准转移的 `weights` 通过受控渠道送到目标机。若权重不允许转移，改在目标机获取。构建机的虚拟环境不随包复制。驱动、CANN、权重和第三方 wheel 独立管理。

### 在加载 CANN 前安装

从目标机的源码根目录开始。沿用模型名，将 `CACHE` 设为本机材料目录。按需把 `FORM` 改为 `standalone`、`components` 或 `bundle`。

```bash
set -eu
export ROOT="$PWD" WORK="$(mktemp -d)" FORM=components
printf '%s  %s\n' "$LEDGER" "$REL/SHA256SUMS" | sha256sum --check --strict -
(cd "$REL" && sha256sum --check --strict --quiet SHA256SUMS)
DIST="$REL/$FORM"
if [ "$FORM" = standalone ]; then DIST="$DIST/$FAMILY"; fi
python3.11 -m venv "$WORK/env"
export V="$WORK/env/bin"
cd "$WORK"
"$V/python" -Im pip install --no-index --only-binary=:all: --require-hashes \
  --find-links "$DIST" --find-links "$CACHE/wheels" -r "$REL/locks/$FORM/$FAMILY-ascend.lock"
"$V/python" -Im pip check
"$V/python" -IB "$ROOT/tools/inference_stack.py" ascend "$FAMILY" --host
"$V/ascendvox" doctor "$FAMILY" --files --probe
export MODEL="$("$V/python" -IBS "$ROOT/examples/checkpoint.py" "$FAMILY" --verify "$CACHE/weights")"
```

`--probe` 做 CPU 自检，子进程屏蔽可选加速后端。核对依赖通过后，仍需用设备完成下一步。昇腾配置已包含 torch、torch-npu、模型需要的音频组件及 CANN 所需的 Python 依赖，包括 Tornado。

### 使用已分配的单卡

先通过所在平台确认一张空闲卡和对应的使用权。保留调度器给出的映射。仅当 `ASCEND_RT_VISIBLE_DEVICES` 指向获分配的物理卡且当前仅可见一张卡时继续，进程内使用逻辑设备 `npu:0`。`CANN_ENV` 指向管理员提供的可信初始化脚本。在 Bash 中执行。

```bash
set +u
. "$CANN_ENV"
set -u
: "${ASCEND_RT_VISIBLE_DEVICES:?需要已分配的单张卡}"
export PATH="$V:$PATH"
"$V/ascendvox" doctor "$FAMILY" --files --npu
"$V/python" -IB "$ROOT/tools/accept_installed.py" "$FAMILY" "$MODEL" "$CACHE/samples" \
  "$WORK/acceptance" --device npu:0 --release "$REL" --ledger "$LEDGER" --form "$FORM"
```

检查 `acceptance/receipt.json` 中的 `device_verified`、`fp16_matmul`、卡型、版本、wheel 摘要、执行路径、精度和输出指纹。本地结果在 `acceptance/sdk/result.json`。完成后及时结束任务并释放使用权。

直接调用 SDK 时，清除 `PYTHONPATH` 中的空路径和不可信条目，在已加载 CANN 的环境运行 `"$V/python" -sPB "$ROOT/examples/infer.py" "$FAMILY" "$MODEL" "$CACHE/samples" "$WORK/sdk" --device npu:0`。单独使用 `-I` 会忽略工具链导入路径。验收脚本会在隔离的子进程中仅恢复 `ASCEND_HOME_PATH` 下已检查的两个目录。若编译时出现 `tbe` 缺失，检查工具链、解释器和 OPP 路径，不要从 PyPI 安装同名包。

## Docker

在 Linux x86-64 构建机上，先核对候选目录。以下 CPU 镜像只接收专用的构建上下文，不传入源码树、权重或用户数据。

```bash
export FAMILY=canary WORK="$(mktemp -d)"
wheel=("$REL/standalone/$FAMILY/"*.whl)
test "${#wheel[@]}" = 1
digest=$(awk -v name="standalone/$FAMILY/${wheel[0]##*/}" '$2==name {print $1}' "$REL/SHA256SUMS")
python3.12 -IBS deployment/cpu/prepare.py "$FAMILY" --sdk "${wheel[0]}" \
  --sha256 "$digest" --download --output "$WORK/context"
docker build --network=none -t "ascendvox-local/$FAMILY:trial" "$WORK/context"
docker run --rm --read-only --network=none --tmpfs /tmp --cap-drop ALL \
  --security-opt=no-new-privileges "ascendvox-local/$FAMILY:trial" doctor "$FAMILY" --files --probe
```

离线构建用 `--wheelhouse "$CPU_WHEELS"` 替代 `--download`，预置[锁定摘要的基础镜像](../deployment/cpu/Dockerfile)。为存储驱动的层复制留足临时空间。见 [Canary 只读挂载推理](installation.md#docker-on-cpu)及[各容器示例](../deployment/cpu/README.md)。

Canary 示例中，`MODEL` 为已获授权的 .nemo 文件，`AUDIO` 为生成的 WAV 文件。请确保容器用户能够读取这两个挂载文件。

```bash
docker run --rm --read-only --network=none --tmpfs /tmp --cap-drop ALL \
  --security-opt=no-new-privileges --mount "type=bind,src=$MODEL,dst=/model.nemo,readonly" \
  --mount "type=bind,src=$AUDIO,dst=/example.wav,readonly" ascendvox-local/canary:trial \
  translate --family canary /model.nemo /example.wav --language en --target-language es --device cpu
```

## Whisper 离线原生库检查

使用 dev2 的 Large-v3 或 NaijaVox 离线 DHI 时，在目标环境完成 `prepare.py` 后另做一次检查。
兼容工具在 `main` 分支，旧标签没有这些脚本。按[下载流程](profiles.md#get-the-runtime)在新目录检出 `main`，设置 `SRC="$PWD"`，仍下载 `v0.1.0.dev2` 的原始介质。再进入解包后的 `whisper/` 目录。
程序会核验安装器哈希，在目标解释器进程中立即解析符号，并编译、加载一份向量注意力库。
这一步不分配 NPU。

```bash
export ASCENDVOX_PYTHON="$(command -v python3.11)"
python3.11 -BS "$SRC/tools/check_dhi_abi.py" --kit "$PWD/kit" --check-compiler "$PWD/kit"
```

原包的 `bucket8.so`、`sa.so` 和 `libsmallln.so` 都依赖
`GLIBC_2.34` 与 `GLIBCXX_3.4.29`。任一缺失都会阻止加载。
建议使用同时满足两项要求的 ARM64 环境。不要覆盖系统 libc 或全局设置新加载器。
若错误指向现场编译的 `decode64.so`，还需检查 bisheng 的目标库和实际 Python 运行环境是否一致。
遇到本机选择与预设不一致，请检查调优目录里的 `batch/report.json` 和
`batch/dhi/inference.log`。换环境后用新的 `--work`，不同执行路径应单独报告结果。

### 从 dev2 生成独立的部署目录

准备好上面的 `whisper/kit`，保留下载的原始压缩包。以下命令只在新目录启用依赖检查、
失败原因和显式回退开关，保留原始模型和动态库。设 `RUN` 为压缩包的绝对路径所在目录。

```bash
python3.11 -BS "$SRC/tools/install_whisper_dev2.py" \
  --archive "$RUN/AscendVox-whisper-0.1.0.dev2.tar.gz" \
  --installer "$RUN/whisper/kit/Direct/AscendVox-Direct-2026.12.27-rc3.run" \
  --out "$RUN/checked" --diagnostics-only
cd "$RUN/checked"
python3.11 -BS compare/deploy.py bulk --key large --plan
```

原始下载不含兼容扩展。如果另行取得了匹配的 ARM64 兼容扩展，可在**另一个新目录**
将 `--diagnostics-only` 换成 `--runtime "$UPDATE/runtime"`。安装器核对安装包、更新包和
三个动态库的固定摘要，拒绝覆盖原目录。进入新目录，使用
`python3.11 -BS compare/check_dhi_abi.py --portable compare/dhi/arm64 --check-compiler "$PWD/kit"`
复查预编译库和现场编译目标。

正常的 `compare/deploy.py bulk --weights ...` 请求默认在 DHI 加载失败时退出。
如果业务允许改走全图，可显式加 `--allow-full-graph`。必须通过本机调优，选中的全图路径和
批宽均来自实际测量。此时只参考回退路径自身的吞吐。纯 `--plan` 不创建工作目录、不确认设备能力。

用 `--runtime` 安装后，Large-v3 的 DHI 和 NaijaVox 的长音频 DHI 使用兼容扩展。
NaijaVox 的原始吞吐数字不能沿用。需要保留原版对照时，在 NaijaVox 的 `bulk` 命令后
追加 `--stock-dhi`。使用自有语料和之前的本地调优结果时，以实际选中的主机和执行路径为准。
若本机调优已经选中 DHI，追加回退开关也不会改写该选择。换环境后请先解决加载错误，
或在新目录重新调优。部署目录内的 `DEPLOYMENT.json` 列出安装器、主机和部署模块摘要。

### 复核流式性能

在[准备好输入](profiles.md#reproduce-a-preset)以后，进入部署目录。
下方使用 OpenAI Large-v3 原始权重和冻结的英语短句。每次另选一个新输出目录。
首轮为 136 路、300 秒、种子 1579，共 44,929 次请求。调优器可能追加另一种子确认。

```bash
python3.11 -BS compare/weights.py large "$RUN/large" --fetch
out="$RUN/live-136"
rc=0
python3.11 -BS compare/npu.py large tune-live --model "$RUN/large" \
  --kit "$PWD/kit" --inputs "$RUN/inputs" --out "$out" --wait-idle 120 \
  --lanes 136 --seconds 300 || rc=$?
printf 'tuning exit %s\n' "$rc"
test -s "$out/tune-live/report.json"
python3.11 -BS compare/deploy.py live --key large --kit "$PWD/kit" \
  --tuning "$out/tune-live" --plan
```

保留 `tune-live.log` 和试验目录。若未入选，查看 `native` 或 `short` 下的
`report.json`。在上述检查目录中，最后一条命令会把可用的路数、种子和失败项列出来。
`stream_miss` 表示逐连接检查未通过，仍须单独核对请求失败、拒绝和最慢连接的样本数。
改变并发时保留相同的时长和种子。按实际完成的每秒请求数、包含所有前缀的完整交付量、
首字与定稿分位数和识别率一起比较。遇到拒绝时须另外报告缺失的定稿。
自动入选的两档相除无法估算容量差。

## Parakeet、Canary 和 Nemotron 的启动入口

dev2 的包根目录有一个 `profile.py`。当 PyTorch 导入 `cProfile` 时，它会被误当作
Python 标准库再次执行，可能报出未识别的模型或音频参数。使用下载的原始压缩包生成独立目录。
以下步骤只改启动器文件名，并验证 77 件源码和标准库导入。

```bash
python3.11 -IBS "$SRC/tools/stage_speech.py" \
  "$RUN/AscendVox-nvidia-speech-0.1.0.dev2.tar.gz" "$RUN/speech-fixed"
cd "$RUN/speech-fixed"
python3.11 -BS run_profile.py --plan parakeet
```

之后在新目录中按[模型部署步骤](profiles.md#build-the-speech-kernels)编译并启动。
不要在同一目录留下原名的脚本副本。

## 套件和服务

- Whisper 先按[固定提交准备 33 个外部文件](rebuild.md#3-assemble-whisper)，再构建原生运行目录。[ARM64 Docker](../tools/README.md#arm64-docker-image)和[直装服务](customer-direct.md)使用各自的入口。
- CosyVoice 2 先[生成代码包和客户端](rebuild.md#4-assemble-cosyvoice-2)。`tools/kit_python.py` 获取并验证两个 ARM64 Python 归档，随后按[套件说明](../deployment/cosyvoice2/README.md)选择在线、离线或镜像版。
- [NVIDIA 语音套件](rebuild.md#5-assemble-nvidia-speech)可按模型选择。见[权重导入、批处理和流式](nvidia-speech.md)。套件与 SDK wheel 独立校验。
- 常驻服务按依赖栈隔离进程，保持[原生服务接口](sdk.md#start-native-workers)，在接入端验证身份和做准入控制。变更前演练排空和回退。容量承诺需另做[生产就绪检查](production-readiness.md)。
