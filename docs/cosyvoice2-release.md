# 制作 CosyVoice 2 交付套件

客户收到 `AscendVox-CosyVoice2` 目录后，按[中英快速启动](../deployment/cosyvoice2/START-HERE.md)操作。以下是维护者复建程序。命令从仓库根目录运行，产物须在仓库外。使用 Python 3.11 或更新版本，在私人目录放置固定的 ARM64 CPython 3.11 轮子缓存。构建镜像另需安装 packaging。以下示例使用已存在的私有目录 `WORK` 和轮子目录 `WHEELS`。

## 运行目录与客户端

```bash
set -eu
umask 077
python3 -B -S tools/check_research.py
python3 -B tests/test_cpu.py
python3 -B -S tests/test_cv2_kit.py
RUNTIME_SHA256="$(python3 -B -S deployment/cosyvoice2/package.py \
  --output "$WORK/runtime" --wheelhouse "$WHEELS")"
bash "$WORK/runtime/deploy.sh" verify --wheels --expect "$RUNTIME_SHA256"
```

需补齐依赖时，在装配命令加 `--download`。运行目录含程序、部署入口和锁定的离线 ARM64 轮子。套件组装时会从认证源再构建独立客户端，不需要另行打包。客户模型及其衍生权重、声线、凭证、原始请求和设备私有数据均不分发。

## 可选的官方离线模型

独立归档保留 [FunAudioLLM 官方模型](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B/tree/eec1ae6c79877dbd9379285cf8789c9e0879293d) 的 13 个推理文件，原始模型卡、Apache 2.0 许可证和说明置于模型目录外。模型卡声明上游权重许可为 Apache 2.0。发行方须核对自身适用条款。该包可随离线安装介质独立提供。客户也可直接下载同一版本，或另行提供自己的权重和参考音。

用新的输出路径。代码复用下载器的文件大小和 SHA-256 清单，逐文件流式核对和装配，只打包固定版本的指定文件。模型目录自带同版本原始 README.md 时可省略模型卡下载及 `--model-card` 参数。

```bash
REV=eec1ae6c79877dbd9379285cf8789c9e0879293d
python -IBS tools/cv2_fetch.py fetch --source auto --model-dir "$WORK/model"
curl -fLsS "https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B/resolve/$REV/README.md" -o "$WORK/CARD.txt"
python -IBS deployment/cosyvoice2/snapshot.py --model-dir "$WORK/model" \
  --model-card "$WORK/CARD.txt" --output "$WORK/CosyVoice2-0.5B-eec1ae6.tar"
```

核对输出摘要再交付。上游模型权重、业务录音和任何真实客户音色均不入库。

## 可选的预构建镜像

```bash
python3 -B deployment/cosyvoice2/oci.py build --work "$WORK/oci" \
  --package "$WORK/runtime" --expect "$RUNTIME_SHA256"
```

将末行摘要记作 `IMAGE_SHA256`。使用固定 CANN 基础镜像，基础层来源和已有构建目录的更新方式见[镜像说明](../deployment/cosyvoice2/README.md)。确认发行渠道和第三方分发许可后，再交付预构建的镜像。不要向外分发整份构建工作区。

## 随包提供 ARM64 解释器

完整包在 `host/` 内携带可重定位的 CPython 3.11.18。它负责在没有系统 Python 或 pip 的目标机上启动本机模式、Docker、客户端与评测。已有推理环境的 `installed` 和 `cpu` 保留使用激活解释器的行为。`arm-cpu` 显式复用本机模式的 ARM64 依赖，禁用 PyTorch 设备插件自动加载，只用于 CPU 接入检查。

以下取件在维护者的 Linux 构建机进行，需要 curl、Python 3.11+ 和 zstd。使用 [20261110 版 python-build-standalone](https://github.com/astral-sh/python-build-standalone/releases/tag/20261110)，两个文件的字节摘要固定在 [host_python.py](../deployment/cosyvoice2/host_python.py)。构建时只读取剥离版中的解释器和标准库子集，完整上游包用于提取组件许可。解释器分发范围见 [HOST-PYTHON.md](../deployment/cosyvoice2/HOST-PYTHON.md)。

```bash
umask 077
mkdir "$WORK/python"
BASE=https://releases.astral.sh/github/python-build-standalone/releases/download/20261110
PREFIX=cpython-3.11.18+20261110-aarch64-unknown-linux-gnu-
for END in install_only_stripped.tar.gz pgo+lto-full.tar.zst; do
  NAME="$PREFIX$END"
  curl --proto '=https' --proto-redir '=https' --fail --location --retry 2 \
    "$BASE/${NAME//+/%2B}" --output "$WORK/python/$NAME" || exit 1
done
```

## 交付归档

```bash
VERSION=2026.12.27-rc2
python3 -IBS deployment/cosyvoice2/kit.py --package "$WORK/runtime" \
  --expect "$RUNTIME_SHA256" --image "$WORK/oci/image" --expect-image "$IMAGE_SHA256" \
  --python-archives "$WORK/python" --output "$WORK/AscendVox-CosyVoice2-$VERSION.tar"
```

仅在目标已有 Python 3.11 时可以省略 `--python-archives`，生成不带解释器的精简版。`bash start.sh` 会选择现有解释器。不提供镜像时同时省略 `--image` 和 `--expect-image`。该命令只写新文件。将输出的归档 SHA-256 通过可信渠道单独交付。套件内含离线命令生成页 `START.html`、`start.sh`、`run.py`、`evaluate.py`、`runtime/`、`client/`、部署指南和轮子清单。使用镜像参数时还会带上相匹配的镜像校验信息、许可证与部署脚本。大文件 `$WORK/oci/image/ascendvox-cosyvoice2-arm64.tar` 单独交付并提供文件摘要，客户保留原文件名放在套件的 `image/` 目录。

## 一条命令安装

有完整离线归档时，可按实际版本和三份文件的摘要生成 [安装脚本](../deployment/cosyvoice2/installer.py)。发行者需先确认三份输入均为目标版本。该脚本从自身所在目录查找文件，无需用户在部署机上重新计算参数。

```bash
python3 -IBS deployment/cosyvoice2/installer.py \
  --kit "$WORK/AscendVox-CosyVoice2-$VERSION.tar" \
  --model "$WORK/CosyVoice2-0.5B-eec1ae6.tar" \
  --image "$WORK/oci/image/ascendvox-cosyvoice2-arm64.tar" \
  --output "$WORK/install-cv2.sh"
```

安装脚本的摘要需通过可信渠道提供给客户。默认安装 native，只需交付脚本、套件和模型。已有合规模型时可省略模型归档并在安装和再次启动时都指定 `--model`。提供离线 Docker 选项时将相同版本的镜像放在脚本旁。安装到新目录，写入 `launch.sh`，仅保存后端名称。客户的路径、业务文本和令牌均不写入重启脚本。已有目录原封保留，升级和回滚分别指向独立的安装目录。

交付前从一份全新解开的目录运行 `sha256sum --quiet -c SHA256SUMS`，用已授权的目标设备跑 `--once`，再验证业务接入和实际语种。报告分开记录模拟器、Docker 宿主机、现有设备容器和真实用户环境的结果。历史数值与验证边界见[运行包复核步骤](engineering-notes.md#cosyvoice-packaging)。

## 单个 910B3 离线交付包

希望客户只下载一个文件时，发行方把上节的安装脚本、套件和模型放在同一个目录。使用[单包构建脚本](../deployment/cosyvoice2/offline.sh)在临时目录执行一次 `--install-only`，随即归档原生版并清除暂存目录。构建端需要 Bash、GNU tar、约 3.2 GiB 临时空间和等量输出空间。无需调用设备。输入必须是已确认的发行版文件。工具不会读取已有的运行目录，包内不附客户录音、令牌、服务状态或 Docker 镜像。

```bash
bash deployment/cosyvoice2/offline.sh "$WORK/install-cv2.sh" "$WORK/AscendVox-CosyVoice2-910B3.tar"
```

向客户单独提供最终文件的 SHA-256 和[中英文首启说明](../deployment/cosyvoice2/FIRST-RUN.md)。收到文件时先核对摘要，解到私有的新目录。以下命令在客户的 Linux ARM64 环境中运行。按实际版本替换文件名和已分配的空闲逻辑卡号。

```bash
umask 077
tar -xf AscendVox-CosyVoice2-910B3.tar
cd AscendVox-CosyVoice2-910B3
bash launch.sh --card 0 --reference "$HOME/approved.wav"
```

该目录可直接重新启动。支持与原版安装命令相同的 `--state`、`--preset`、`--once` 和自备模型路径。已有分体包的客户无需再下载单包。

## 已有发行包的离线增量升级

当客户保留了原始下载的 `.tar` 时，可只发增量。发行方先验证新旧两个完整包，再用[升级工具](../deployment/cosyvoice2/upgrade.py)生成单个 Python zipapp。每对文件都按归档内容匹配，不依赖原路径和文件次序。可用多个 `--pair` 同时覆盖不同起点。相同的源文件只能对应一个目标。

```bash
python3 -IBS deployment/cosyvoice2/upgrade.py \
  --pair "$WORK/old/voice.tar" "$WORK/new/voice.tar" \
  --pair "$WORK/old/ascendvox-cosyvoice2-arm64.tar" "$WORK/new/ascendvox-cosyvoice2-arm64.tar" \
  --output "$WORK/update.pyz"
```

通过可信渠道另发升级程序和新版完整包的 SHA-256。客户先核对程序摘要。使用带 zlib 的 Python 3.8 或更高版本，标准库即可。在客户机器本地运行下列命令，用新文件名接收结果。

```bash
python3 -IBS update.pyz old/voice.tar --output new/voice.tar
python3 -IBS update.pyz old/ascendvox-cosyvoice2-arm64.tar --output new/ascendvox-cosyvoice2-arm64.tar
```

输出目录需预先建立，留出目标归档大小的空间。工具读取旧包的 SHA-256 选定配方，在本机复用相同内容，校验新包摘要后才创建目标文件。用 `--check` 替换 `--output 路径` 可以只在内存中分块复核。升级过程离线运行，不解包旧文件、不启动服务、不覆盖既有文件。客户需用核验过的新包在新目录安装，配套使用同版本启动器与镜像。保留旧包和原服务状态用于回滚。
