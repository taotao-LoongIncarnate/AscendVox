# 单卡离线验收

先核对[生成流程](rebuild.md#3-assemble-whisper)。以下使用 `RELEASE="$OUT/native"`，即含应用目录与 `app.tgz` 的输出。需要 `ascendvox.sh` 和完整交付归档时，见[同版装配](customer-build.md)。

平台已分配一张卡时，可先在实例的受信任终端运行下面的自检程序。它需要 Python 3.8 或更新版，不安装软件，不联网。输出仅包含筛选过的系统架构、工具可用性、软件版本、卡型和算术验证状态。它不输出环境变量、用户名、地址、设备序列号或原始日志。

```bash
python3 deployment/field/probe.py
```

已有 torch 和 torch-npu 时，程序要求当前进程只看见一张卡，计算 32×32 的 FP16 矩阵乘，并把全部元素读回检查。单卡平台返回的设备序号不一定等于宿主机物理卡号。无需修改宿主机映射。看到 `missing_torch_npu_stack` 时先检查当前选择的 Python。

## 构建可传输文件

先按 [复建说明](rebuild.md) 在独立目录装配并生成一份 `app.tgz`。下列操作在研究树根目录运行，输出放在仓库外，`RELEASE` 指向含有该归档的目录，`OUT` 指向已有的输出目录。构建过程检查每一项应用摘要。轻量版使用现场已有的 Python 依赖。

```bash
python -B -S tools/build_field_kit.py --release "$RELEASE" --output "$OUT/AscendVox-910B3.pyz"
```

需要内置依赖时，在构建机安装 `packaging==24.1`。将 `WHEELS` 指向 [镜像构建](../tools/README.md#arm64-docker-image) 缓存的 38 个固定轮子所在目录，`LAYER` 指向缓存和仓库外的新目录。已有这些轮子时可以单独离线构建依赖层，不需要基础镜像、Docker 或设备。

```bash
python -B deployment/image/dependencies.py --wheels "$WHEELS" --output "$LAYER"
python -B -S tools/build_field_kit.py --release "$RELEASE" --arm-layer "$LAYER" \
  --output "$OUT/AscendVox-910B3-ARM64.pyz"
```

构建器检查每个轮子的长度、摘要、包名、版本和依赖关系，逐文件核实内容和 ELF 架构。通过后按锁文件还原展示字段，避免 Python 版本对多行许可头的解析差异改变归档。完整许可仍保留在原包内。构建和打包都核对同一个未压缩层摘要。升级依赖时须重新审计该层和更新固定摘要。

内置依赖版只支持 Linux ARM64、CPython 3.11。两个版本都不包含驱动、CANN、业务权重或录音。部署方须从受信任来源单独取得整个文件的 SHA-256 并在运行前核对。文件内的校验不能替代来源认证。

依赖版将 `torch_npu` 代码放在单独的搜索目录内。显式选择 `--device cpu` 时，程序会关闭 PyTorch 的设备插件自动加载，在启动导入时省去这个目录，避免 Transformers 在无驱动的 CPU 环境中加载昇腾动态库。选择 `--system-site` 后，宿主 Python 中其他预装的设备扩展仍可能被发现。

## 带标注验收的一体包

在同一份组装完成的目录中使用 `--with-validation`，可把[本机验收](acceptance.md)需要的计分和复核工具装进同一个文件。安装了匹配依赖时可省去 `--arm-layer`。仅在需要合成语音演示时添加 `--demo-model`。构建器比对发布归档和验收目录中每一份应用文件，整个包只存一份应用。

```bash
python -IBS "$STAGE/tools/build_field_kit.py" --release "$RELEASE" \
  --arm-layer "$LAYER" --with-validation --output "$OUT/AscendVox.pyz"
```

在卡上先核对可信 SHA-256。使用内置依赖的单卡包需要 Linux ARM64、CPython 3.11 含 `venv`、匹配的驱动和已初始化的 CANN。请在有 3 GiB 以上可写空间且允许执行程序的目录下运行，或通过 `TMPDIR` 指向这样的目录。模型、录音、验收结果另计。

```bash
umask 077
echo "$EXPECTED_SHA256  AscendVox.pyz" | sha256sum --check --strict -
python3.11 -IB AscendVox.pyz accept --check
python3.11 -IB AscendVox.pyz accept --device 910B3 --source "$MODEL" \
  --manifest "$ORDER" --references "$LABELS" --output "$WORK/check01"
```

`accept --check` 只检查包和应用清单，不会声称已检测到设备。带输入执行时会核对设备，再顺序执行单条、批处理与独立计分。带依赖的包将固定 Python 依赖还原到用户独占的临时目录，建立不含 pip 的独立解释器环境。设备模式只额外引入 `ASCEND_HOME_PATH` 下两个 CANN 目录。临时环境用后清理，结果、日志和注册产物都保留在新输出目录中。请将原始录音、标注和输出按客户数据管理。

可用 `accept --help` 查看参数，应用版本固定在包内，不接受 `--app` 替换。需要调优时加 `--profile tune --validation-manifest "$CAL"`，调优音频不得和验收音频重复。非零返回码须先检查参数及本地日志。已生成的 `acceptance.json` 中 `ok` 为假时要按失败处理。该入口不启动网络监听器。独立双端口测试仍使用下节命令。

## 在卡上执行

独立探针、离线包和镜像的 `doctor --npu` 共用矩阵检查。它们在逻辑设备 0 上执行 FP16 全一矩阵乘法，显式同步，核验结果所在设备、类型和 32×32 形状，再在 CPU 上检查 1,024 个结果均为 32。硬件算术通过后，还要单独验收实际模型、输入和识别质量。

使用平台已初始化 CANN 的终端。若环境尚未加载，按当前安装位置执行厂商的 `set_env.sh`。依赖版应与目标 CANN 8.5.1 和驱动配套，在用户环境核对 PyTorch 和 torch-npu 兼容表。运行目录须可写并由当前用户独占。程序不接收任何账号、密钥或连接参数，无需对外开放端口。

```bash
python3.11 AscendVox-910B3.pyz --check
python3.11 AscendVox-910B3.pyz
python3.11 AscendVox-910B3-ARM64.pyz --tiny
```

不带参数会在新建的 `ascendvox-*` 目录内核验应用、检查单卡、生成固定输出的合成模型与四段合成输入，执行一次离线订单和两个回环 HTTP 监听器，核对 4 个离线和 8 个在线结果、加载读回和退出状态。`--tiny` 把合成网络扩展到 Tiny 的尺寸。合成输入只能检查路由、词元、缓存和退出，不能评估识别质量、可用路数或吞吐。CPU 复核须显式传入 `--device cpu`。ARM 包在其他架构上默认拒绝执行，`--system-site` 只使用已有宿主依赖。

```bash
python3.11 AscendVox-910B3.pyz --model "$MODEL" --manifest "$WAV_JSONL" \
  --expect-sha256 "$SINGLE_WEIGHT_SHA256" --output "$NEW_DIR"
```

提供本地模型时，输入清单每行含 `request_id`、`language` 与相对清单的 `path`，选用有可识别语音的单声道 16 kHz PCM16 WAV，每条最长 30 秒。分片权重不传单文件摘要，此时应在运行前另行核对所有分片。`verify-model` 逐项校验非空结果、词元、终止和输入一致性。由本地用户保管完整工作目录，其中可能包含权重副本、转写和原始日志。默认仅分享经审阅的 `report.json`。超过单步时限会中止该步及其子进程。下一轮须创建新目录。

成功只覆盖本次显式设备上的注册 eager 路径。固定 large-v3 原生图、DHI、短句 144 路、稳定时窗与质量对照须按各自协议另测。

## 选配公开 Tiny.en 和测试语音

只在构建机安装带 `flite` 音频源及 slt、rms 声音的 FFmpeg，目标机完全离线。演示包构建器只接收锁定的公开权重。请先核对模型许可。原始演示权重和测试语音仅进入指定的演示包，默认版仍不含它们。

```bash
python -B app/asr.py fetch tiny.en --download --output "$PUBLIC_MODEL"
python -B -S tools/build_field_kit.py --release "$RELEASE" --demo-model "$PUBLIC_MODEL" \
  --output "$OUT/AscendVox-Tiny.en.pyz"
python -B -S tools/build_field_kit.py --release "$RELEASE" --demo-model "$PUBLIC_MODEL" \
  --arm-layer "$ARM_LAYER" --output "$OUT/AscendVox-Tiny.en-ARM64.pyz"
python -B -S tools/build_field_notebook.py --kit "$OUT/AscendVox-Tiny.en.pyz" \
  --arm-kit "$OUT/AscendVox-Tiny.en-ARM64.pyz" --output "$OUT/AscendVox-Check-910B3.ipynb"
```

现场将 Notebook 和一个适合当地环境的包上传到 JupyterLab 同一目录。保留文件名并运行全部单元格。ARM64 依赖包要求 Linux aarch64 与 CPython 3.11，普通包由系统提供同版本的依赖。Notebook 固定校验包摘要，二者都上传时在 ARM64 优先选带依赖版。终端也可直接运行 `python3.11 AscendVox-Tiny.en.pyz`。默认只在可识别为 910B3 的单一可见设备上运行。显式指定 `--device cpu` 用于 CPU 功能复核，不能替代设备验收。请先用 `--check` 检查环境。

演示模式把四句合成英语输入已训练的 Tiny.en，检查 4 条离线与 8 条双监听器回包、词元和文本、录音摘要、终止及退出。针对这四条机器语音，词错率大于 20% 则演示失败。报告包含参考词数和编辑数，不含音频或文本。这个阈值只用于发现环境或模型加载严重异常。显式 `--batch-size 2` 还会核对离线物理批次。在线验收按顺序分别访问两个端口，无法据此测试并发批宽。指定 `--tiny` 仍运行固定词元的合成网络。

每次运行单独创建目录，现场日志和录音保留在本机。核对 `report.json` 中的 `requested`、`device`、`mode`、`ok`、`diagnostic`、`equal` 和 `stopped_cleanly`。含模型和依赖的包请预留 3 GiB 可写空间。ARM 包不包含系统驱动或 CANN。环境初始化失败时检查 Python 内核、CANN 的 `set_env.sh`、驱动和容器里可见的设备数。
