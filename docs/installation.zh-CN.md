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

## 套件和服务

- Whisper 先按[固定提交准备 33 个外部文件](rebuild.md#3-assemble-whisper)，再构建原生运行目录。[ARM64 Docker](../tools/README.md#arm64-docker-image)和[直装服务](customer-direct.md)使用各自的入口。
- CosyVoice 2 先[生成代码包和客户端](rebuild.md#4-assemble-cosyvoice-2)。`tools/kit_python.py` 获取并验证两个 ARM64 Python 归档，随后按[套件说明](../deployment/cosyvoice2/README.md)选择在线、离线或镜像版。
- [NVIDIA 语音套件](rebuild.md#5-assemble-nvidia-speech)可按模型选择。见[权重导入、批处理和流式](nvidia-speech.md)。套件与 SDK wheel 独立校验。
- 常驻服务按依赖栈隔离进程，保持[原生服务接口](sdk.md#start-native-workers)，在接入端验证身份和做准入控制。变更前演练排空和回退。容量承诺需另做[生产就绪检查](production-readiness.md)。
