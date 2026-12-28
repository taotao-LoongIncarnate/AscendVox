# AscendVox 本机验收

这套工具用同一份 Whisper 权重，在同一设备上先跑单条基准，再开独立进程跑批处理。它把模型导入、设备检查、真实录音转写、结果核验和质量计分串成一条命令。适合首次部署、迁移权重和版本回归。验收包不含模型、录音、系统依赖或历史客户记录。

## 选择验收文件

已取得内置依赖和验收工具的单文件包时，按[一体包说明](field.md#带标注验收的一体包)执行 `python3.11 -IB AscendVox.pyz accept`，其余参数和判定与下文相同，不能另选 `--app`。普通压缩包采用以下流程。

## 准备环境

需要已安装配套 Python 依赖的环境。910B3 路径使用 Linux ARM64、Python 3.11、torch 和 torch_npu 2.9.0、Transformers 4.57.6，加载厂商 CANN 8.5.1 环境。先确认只映射了一张空闲的 910B3。完整依赖可使用同版镜像。单独下载的工具不安装系统组件，不修改驱动，也不会联网获取模型。

从可信渠道单独核对压缩包的 SHA256，在私有空目录中解压。保留隐藏的 `.agents` 目录，配对计分脚本在其中。包内清单用来检查传输和文件完整性，不能独立证明发布来源。

```bash
umask 077
echo "$EXPECTED_SHA256  AscendVox-validation.tar.gz" | sha256sum --check --strict -
mkdir validation
tar --no-same-owner -C validation -xzf AscendVox-validation.tar.gz
cd validation/AscendVox
python -IBS tools/accept_whisper.py --check
```

检查期间不要在包内生成缓存或放置其他文件。输入和输出都放在包外。自建时可从同一份已装配的 stage 和 release 生成上述文件。

```bash
python -IBS "$STAGE/tools/build_validation.py" --release "$RELEASE" \
  --output "$OUT/AscendVox-validation.tar.gz"
```

## 一条命令验收自己的权重

将以下变量设为本地路径。权重目录可以是支持的完整导出，详见 [模型导入](whisper-import.md)。已经注册的模型用 `--registered "$REG" --expect-id "$ID"` 替换 `--source "$MODEL"`。散装权重、外置分词器和适配器先按导入流程合并或登记。请预留注册副本、临时数据和私有回执所需的磁盘空间。

```bash
python -IB tools/accept_whisper.py --source "$MODEL" \
  --device 910B3 --manifest "$ORDER" --references "$LABELS" \
  --output "$WORK/check01"
```

- 录音清单每行一个 JSON 对象，只包含 `request_id`、`language` 和 `path`。录音为非空、单声道、16 kHz PCM16 WAV，每条最长 30 秒。路径相对清单或使用绝对路径。编号与录音内容均需唯一。语种须为模型支持的短代码。
- 参考清单每行包含同一 `request_id` 和非空 `reference`，可附一致的 `language`。每个编号恰好一行。设备推理子进程只接收录音清单。参考文本用于冻结政策和离线复核。工具无法判断人工标注是否真实。
- 示例录音行 `{"request_id":"clip1","language":"zh","path":"wavs/clip1.wav"}`。对应的参考行 `{"request_id":"clip1","language":"zh","reference":"请打开客厅的灯"}`。不要把示例当作实测数据。
- `--device cpu` 仅供功能演练。不会在硬件检查失败后改跑 CPU。每次指定不存在的新输出目录，既有结果不会被覆盖。独立使用源码树的工具时请补充 `--app "$RELEASE/app"`，提供同版已解包的运行目录。

## 选择测试路径

默认 `--profile auto` 根据显存或可用内存估计批宽，不保证选到最快方案。基准一直使用完整波形前端、宽度 1。候选可通过 `--frontend` 指定 full、compact、compact-stft 或 npu-dft，默认 full。其余路径都不更换权重。

| 目标 | 追加参数 | 说明 |
| --- | --- | --- |
| 首次验证 | `--orders 1` | 每侧一笔。没有热态指标 |
| 复现逐字结果 | `--strict` | 在绝对和相对质量限值外，逐条要求原始文本和词元一致 |
| 单卡图试验 | `--profile graph --frontend npu-dft` | 显式请求融合注意力、普通布局、预填充和逐步解码图，每 4 步检查结束。仅支持匹配的 910B3 配置 |
| 交叉注意力试验 | `--profile cross-graph --frontend npu-dft` | 使用与 graph 相同的编码器和结束间隔，另在解码阶段使用 NPU 增量交叉注意力。显式启用，条件不满足时失败。请对照单条结果并复测尾批 |
| 单词元解码试验 | `--profile step-graph --frontend npu-dft` | 在交叉注意力图上合并自注意力 Q/K/V 投影，保留掩码与固定缓存。用于 FP16 通用解码，独立验证首次建图、热态、批宽、词错和文本变化。没有条件时拒绝运行。若需与基线逐字、逐词元一致，请加 `--strict` |
| 预计算词表掩码试验 | `--profile mask-graph --frontend npu-dft --graph-batch-size 1` | 在 step-graph 的独立图中复用禁用词元掩码。首词元保持原始规则。需要验证文本和质量 |
| 自动搜索 | `--profile tune --validation-manifest "$CAL"` | 用独立样本实测多个批宽、结束间隔和算子组合，正反两次逐一运行。先检查与验收录音无 PCM 重叠，然后复核完整调优回执与选择摘要，并用本地分词器逐条复解调优输出。需要多个独立进程，可能耗时数十分钟 |

显式图方案 graph、cross-graph、step-graph 和 mask-graph 可加 `--graph-batch-size N` 固定候选批宽（1 至 32），省略时按内存估计。参考始终逐条执行。显式宽度不保证显存足够，尾批按实际剩余行数执行。不能与自动调优或 auto 同用。比较两种图时请固定同一宽度、输入和运行环境。

选择 `--profile tune-extended --validation-manifest "$CAL"` 会在 910B3 上额外实测 ND 布局和交叉注意力图。第二阶段共 40 个独立进程，比常规搜索多 22 个。详情见[算子选择](whisper-batches.md)。两个调优档位和手工图档位互斥，均须另做独立录音验证。

默认每侧两笔相同订单。第一笔覆盖首次调用。完整进程实时倍数包含加载和首用，热倍数只用后续订单。原始记录保留物理批宽及尾批。基准与候选的启动顺序固定，单次结果不能证明持续收益。调整候选后请用新目录保存报告，另做逆序复测和独立录音验证。未单独实测时，不宣称吞吐上限、整卡独占或设备稳定性。

## 读报告

`acceptance.json` 给出判定、模型身份、请求和实际批宽、算子模式、质量、时延与吞吐，以及比较文件和各步日志摘要。默认对中文、粤语、日语使用 CER，对其他语言使用 WER。混合时先按每条指定的单位计错，再累加分子与分母。可显式设 `--metric wer`、`--metric cer` 或 `--metric mixed --cer-languages zh ja`。显式混合时字符计分语种必须是清单中非空的真子集。

当启用搜索时，摘要中的 `tuning_text` 给出核对的调优进程数、订单数及逐笔词元还原一致数。它不评价调优集的识别质量。

默认开发门槛为两侧整体和各语种错误率均不超过 12%，候选相对基准增加不超过 0.5 个百分点。`--max-clip-percent 15` 仅定义逐条质量合格用量，不能解释成要求每个片段都达到这一数值。项目可在运行前通过 `--max-error-percent` 和 `--max-delta-pp` 设置适合业务的门槛。默认不把标点等所有变化判作质量失败，仍逐项保留差异数。配对计分使用独立脚本核对总数，不从重复订单推导置信区间。

- 退出 0 表示本次检查通过。退出 2 表示实测未达标，查看 `issues` 与 `review/comparison.json`。退出 1 表示未能完整执行，若已创建目录，查看 `failure.json` 和对应步骤日志。命令行参数错误会直接显示用法。
- `baseline-run` 和 `candidate-run` 是各自的原始记录。`baseline`、`candidate` 是复核后的证据，`review/differences.csv` 可定位差异。原始文件可能含私有文本、编号、模型和路径，请在本地保管。切勿将完整工作目录当作交付包。
- 通过只覆盖本机、这份录音和已冻结的质量门槛。长录音、流式、自动语种、在线容量和原版 faster-whisper 对照另行验证。相关入口见 [Python 接口](python-api.md)、[流式](whisper-stream.md)、[在线质量](online-quality.md) 、[配对基准](whisper-bench.md)与 [NVIDIA 对照准备](nvidia.md)。
