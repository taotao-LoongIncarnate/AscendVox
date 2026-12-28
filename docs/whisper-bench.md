# Whisper 同源对照与验收

[使用公开 FLEURS 数据准备多语言清单与按句子隔离的开发集](fleurs.md)

[whisper_bench.py](../tools/whisper_bench.py) 可以在不同机器分别运行原版 faster-whisper 和 AscendVox，再在无卡机器从原始记录复核。两端共享一份计划。模型、音频顺序、提示词、解码约束、质量门槛和回放到达时刻均在推理前确定。原版进程从安装的发行包加载模型，AscendVox 进程从指定应用目录加载兼容层。两边都把延迟生成的结果迭代到底。

## 准备环境

从源码仓库或 `tools/stage_runtime.py` 生成的完整构建树根目录执行下列 Bash 命令。精简运行目录只含应用时，使用同版本完整构建树内的工具，以 `--app` 指定该应用。使用 Python 3.11 或以上版本。示例中的目录和数值按实际部署替换。目录需已授权并且可供本机独占测试，输出目录必须全新且位于仓库、模型和校准目录之外。工具只读取本地模型，关闭 Hugging Face 联网加载。

| 变量 | 用途 | 已验证的 CPU 环境 |
|---|---|---|
| `AV` | 注册、计划、AscendVox 推理和注册结果复核 | Python 3.11，PyTorch 2.9.0+cpu，Transformers 4.57.6，tokenizers 0.22.2 |
| `CT` | 本地转换 FP16 权重 | Python 3.12，PyTorch 2.9.0+cpu，Transformers 4.57.6，CTranslate2 4.6.2 |
| `FW` | 原版推理，单独的虚拟环境 | Python 3.12，faster-whisper 1.2.1，CTranslate2 4.6.2，tokenizers 0.22.2，PyAV 16.1.0，NumPy 1.26.4 |

```bash
umask 077
AV=/opt/venvs/ascendvox/bin/python
CT=/opt/venvs/convert/bin/python
FW=/opt/venvs/upstream/bin/python
B=tools/whisper_bench.py
APP="$PWD/app"
P=/data/private/trial01
REG=/state/models/安装时得到的完整模型ID
ID=$(basename "$REG")
M=/data/eval.jsonl
L=/data/labels.jsonl
```

`--app "$APP"` 是全局参数，放在子命令之前。默认指向当前源码树的 app，亦可指向本机已装配应用。跨机器需使用同一工具版本、同一回放客户端和同一份计划。运行环境、依赖版本、卡型、隔离方式和费用口径由操作者独立存档。保留原始记录并限制访问，输出中会有本地假设文本和词元。文件摘要用于检测混用和变化，无法证明设备归属或抵御整套记录被替换。

先用[声学输入冒烟测试](../tests/whisper_pair_cpu.py)检查两套解释器。测试本地构造一套真实的小型 Whisper 网络，以不同频率触发不同词元。加 `--cpu-fp32` 可同时验证完整 FP32 CPU 路径。加 `--online` 后再执行两个 30 秒的双端口回放。该测试要求结果正确，保留 CPU 上错过时延目标的记录。

```bash
python -IBS tests/test_whisper_bench.py
"$AV" -IB tests/whisper_pair_cpu.py --ct-python "$CT" --fw-python "$FW" \
  --output /data/private/smoke01 --online --driver asyncio
```

## 准备模型和语料

按照[注册流程](registered-performance.md)保留完整模型 ID。若只有一个 HF 模型，先注册，再从已验证的注册快照转换。转换使用本地 CTranslate2，保留同一分词器和预处理配置。工具将打包的注意力参数拆开，比对每一层归一化的 FP16 字节和解码元数据。量化源先按注册器声明的变换得到规范权重，此路径评估的是规范权重。

```bash
"$CT" -IB "$B" --app "$APP" convert --registered "$REG" --expect-id "$ID" \
  --output "$P/ct"
```

如果已有厂商发布的 **FP16 CT2** 模型，先从该目录创建其自己的注册，再改用下列命令。输出目录只创建一次。工具按原字节复制模型，支持 vocabulary.txt 或 vocabulary.json 二选一。缺少 preprocessor_config.json 时，仅允许原版默认的 80 个 mel 滤波器。输入目录还须有 model.bin、config.json 和 tokenizer.json。压测使用的发布目录只放所需文件。量化 CT2 可通过前一条规范权重转换路径对比。

```bash
"$AV" -IB "$B" --app "$APP" pin-ct2 --registered "$REG" --expect-id "$ID" \
  --ct2 /models/local-ct2 --output "$P/ct"
```

即使权重摘要相同，BPE 合并表、生成配置或预处理不同的注册也不能互换。自定义词元高于 EOT 的模型还需核实原版解码器是否保留这些词元，本工具会拒绝直接转换对比。加载时还会核对实际 prompt、抑制列表、语言、mel 形状、计算类型和实际模型路径。不会切换到另一个模型或设备重试。原版 faster-whisper 1.2.1 不接受 `pcm` 等额外语言代码，此时不能把提示改成另一种语言继续比较。

CT2 第 6 版不存储 BOS。部分英文 HF 权重的 BOS 取 SOT 50257，独立导入 CT2 时用 EOT 50256 填补这个字段。仅在本地 `convert` 生成的英文单语模型中，允许还原这两个配置文件的 BOS 后与注册快照逐项核对。实际解码必须以 50257 开始，词表、提示、掩码、其他元数据和每个参数仍须完全匹配。`lineage.json` 同时记录转换器版本和 `implicit_bos`。`pin-ct2` 继续按原目录自身的元数据严格核对。

**输入清单**为 UTF-8 JSONL，只含三个字段。WAV 路径相对清单解析。每条必须是唯一 ID、不同 PCM、单声道 16 kHz PCM16 和已注册语言。离线默认每条最多 30 秒，连续录音另见下方长录音模式。在线每条 2 至 4 秒。注册快路径还会拒绝与启动校准重复的 PCM。

```json
{"request_id":"u001","language":"en","path":"audio/clip001.wav"}
```

**标注清单**单独保存。每行一份非空标注且完整覆盖评估 ID。可选的 `cluster` 按说话人、节目或其他独立抽样单位分组，有值时每条都要提供。只在计划及复核阶段使用标注。SDK 测量进程拿不到参考文本，注册回放客户端也不会向引擎发送标注。

```json
{"request_id":"u001","reference":"example speech","cluster":"speaker01"}
```

无标注可同时去掉所有命令的 `--references` 和各项质量阈值，仅做诊断。默认检验有语音且真实语言已知的单窗转写。静音误报、VAD、翻译及词时间戳要另建专项语料。转写为空、分段不符合冻结口径、遇到受抑制词元或可能达到长度上限，均按失败记录。原版公开 API 未暴露每条的 EOS 终止证据。

### 防止开发和留出样本重合

若标注另带 `language`，必须与清单一致。用同一套稳定的 ID 编码开发和评估数据。不要在切分后把相同录音重新编号或重建分群。把客户姓名等敏感信息留在语料库之外。

- 若按同一提示句分组，在标注中填 `cluster`，冻结时同时加 `--cluster-unit prompt` 和对应的 `--cluster-namespace`。若提示编号只在同一语言内唯一，给每个分群 ID 加语言前缀。若有意按跨语平行句分组，同一平行句使用同一 ID 并另设命名空间。参见 [FLEURS 按来源或语种分组](fleurs.md)。一个人可能读过多句，按提示句留出和按说话人留出的结论不同。
- 其他分组单位有 `speaker`、`session`、`source`、`other`。命名空间为两份清单共用的、可公开的编号体系名称，以英文字母或数字开头，最多 128 个英文字母、数字、点、下划线或短横线。显式声明分群时，ID 用 NFC 格式、无首尾空白，区分大小写。旧计划随附分群但未声明单位时只按原始组号重采样，标为 `undeclared`。
- `--exclude-plan PLAN` 逐项核对当前与历史计划中的请求 ID 和完整 PCM 摘要。任一重合即拒绝。`--exclude-clusters PLAN LABELS` 还会核实历史标注摘要、分群单位、命名空间和分群 ID 是否重合。两种参数均可重复以覆盖多份开发或调参计划。每份历史计划只列一次。
- 检查仅覆盖明确给出的历史计划。重新剪辑、重采样、相似内容、别名或未纳入计划的训练数据仍需另外核查。报告的 `sampling` 保留检查范围及计数，不含原始分群 ID。`--corpus held-out` 记录操作者声明，不能证明样本独立性。

以下示例先冻结开发集，随后检查留出集。还需按目标选择解码参数和质量阈值。

```bash
"$AV" -IB "$B" --app "$APP" freeze --registered "$REG" --expect-id "$ID" \
  --converted "$P/ct" --corpus development --manifest /data/dev.jsonl \
  --references /data/dev-labels.jsonl --cluster-unit prompt \
  --cluster-namespace fleurs.lang-prompt.v1 --output "$P/dev-plan"
"$AV" -IB "$B" --app "$APP" freeze --registered "$REG" --expect-id "$ID" \
  --converted "$P/ct" --corpus held-out --manifest "$M" --references "$L" \
  --cluster-unit prompt --cluster-namespace fleurs.lang-prompt.v1 \
  --exclude-clusters "$P/dev-plan" /data/dev-labels.jsonl --output "$P/test-plan"
```

评分报告 `duration_groups` 按语言和原始时长分列 0 至 4、4 至 10、10 至 20、20 至 30 秒，左开右闭。每组列出不重复音频时长、参考单位、输入数、计划和有效定稿数。缺标注、输入未被覆盖或有一次失败时，保留分母，不给该组估算完整错误率或增量。时长分组用于发现局部问题，原定的全体和分语种门槛不变。

## 对齐两个引擎的解码步数

建议对新的贪心 SDK 成对试验在 `freeze` 时传 `--decode-steps 224 --ascend-padding faster_whisper`。每窗最多做 224 次选词，含最后一次选择结束标记 EOS。两端均需在限额内结束。只把成功且少于 224 个输出词元的结果计为有效交付。批宽、图内补齐执行步数、提前退出和实际用时仍需分别核对。

两个 Python 接口对长度的解释不同。以固定语言、无前文、无时间戳、四个提示词元为例。

| 计划 | AscendVox 的 `max_new_tokens` | 原版的 `max_new_tokens` | 允许的搜索步数，含 EOS |
| --- | ---: | ---: | --- |
| `--decode-steps 224` | 223 | 444 | 双方均为 224 |
| `--decode-steps 64` | 63 | 124 | 双方均为 64 |
| 延用旧 API 参数 | 256 | 256 | AscendVox 额外允许一次 EOS，CT2 最多 130 步 |

[faster-whisper 1.2.1](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/transcribe.py#L1414-L1461) 将提示长度加到给定的词元数上得到 L。[CTranslate2 4.6.2](https://github.com/OpenNMT/CTranslate2/blob/v4.6.2/src/models/whisper.cc#L288-L345) 再以 `min(L // 2, L - start_step)` 作为决策上限。当前无历史、无词法前缀、统一 2 或 4 个控制词元的转写计划可以用 `L = 2K`。原版实际参数为 `2K - 提示长度`。AscendVox 贪心搜索给最后一次 EOS 留了位置，实际参数为 `K - 1`。K 可选 4 到 224。不要照搬到长提示、其他后端版本或束搜索。

冻结计划中的 `generation_budget` 记录策略、提示长度、引擎版本和双方实际 API 参数。此模式的 `decoding.max_new_tokens` 为公共的输出长度排除界限 K。具体值见每次 `completed.json` 里的 `evidence.generation_budget`。复核时要与计划一致。原版无词法前缀的整窗输出达到上限仍可有可读文字，记为 `possible_truncation`。AscendVox 无 EOS 时保留 `no_eos`。两者都进入失败分母。普通 API 兼容试验可不传 `--decode-steps`，工具保留原参数，并按上述固定版本的实际上限核对原版贪心结果。历史成绩需保留原有设置和版本。

## 离线成对测量

下面示例选择 greedy、固定语言、禁用 VAD 和时间戳、温度 0、两端 API 的 `max_new_tokens` 都设为 256。以百分比表示绝对错误率和逐条门槛，以百分点表示相对增量。示例的 12%、0.5 个百分点和 15% 均是试验设置。实际验收应先约定业务门槛和主指标。中文等无空格分词语种可改用 `--metric cer`。普通话和西班牙语在音频清单中使用 Whisper 的 `zh`、`es` 语言码。数据集页面的区域名不能直接用作模型提示。标注固定使用事先选定的原始版本或官方规范化版本，双方同一份。评分不自动转换繁简、拼写数字或去除西语重音。

多语种混合清单可用 `--metric mixed --cer-languages zh ja`，按每条录音的语言字段选择单位。示例中，中文、日文按去掉分隔空白后的 Unicode 码点计 CER，其余语种按归一化的词计 WER。要求提供独立标注，列出的语种都在清单中，且至少另有一种语种使用 WER。合计错误率为各条错误数之和除以参考单位数之和。重播同一录音时先按录音平均错误数，参考单位只计一次。假设英语 3 个词全对，中文 2 个字错 1 个，合计为 1 / 5，中文仍为 1 / 2。绝对线、相对线分别约束每种语言及合计值，`paired.csv`、逐条质量修正成本与在线档位筛选采用同一套分母。

`mixed` 按整条录音确定评分单位，未做单条录音内的语码切换识别。报告同时保留标准 WER、CER 和各组实际使用的单位。只有错词总数的历史在线回执无法补算错字数，不能用于这一模式。

```bash
"$AV" -IB "$B" --app "$APP" freeze --registered "$REG" --expect-id "$ID" \
  --converted "$P/ct" --manifest "$M" --references "$L" --corpus development \
  --beam-size 1 --orders 3 --metric wer --max-error-percent 12 --max-delta-pp 0.5 \
  --max-clip-percent 15 --output "$P/plan"

"$FW" -IB "$B" --app "$APP" run --provider faster-whisper --model "$P/ct" \
  --manifest "$M" --plan "$P/plan" --device cpu --cpu-threads 1 --output "$P/fw"

"$AV" -IB "$B" --app "$APP" run --provider ascendvox --model "$REG" \
  --manifest "$M" --plan "$P/plan" --device cpu --cpu-threads 1 --output "$P/av"

python -IBS "$B" compare --plan "$P/plan" --baseline "$P/fw" --candidate "$P/av" \
  --references "$L" --output "$P/review"
```

- 原版 GPU 端用 `--device cuda`，只暴露一张目标卡。AscendVox Python 端用 `--device npu`。两端应显式传 `--deployment native`、`container` 或 `passthrough`。GPU、NPU 和 CPU 实测分开归档。CPU 原版默认 float32，AscendVox CPU 采用 FP16 存储和浮点参考计算。原版并行 worker 或其他计算类型要单开一组比较，记录资源差异。
- GPU 分支在 Linux 上调用 CUDA Driver API，要求 CTranslate2 和驱动都只看到一个设备。记录设备名称、总显存、计算能力、驱动 API 版本、CTranslate2 支持的计算类型并复查模型实际放置。NPU 端复核注册执行计划与运行时上报的设备和显存。网格中可用内存允许波动，总量须一致。这些检查无法证明整卡独占、功耗或物理设备归属。实机测试仍需独立保存分配记录，并核对容器可见范围、MPS、分区、其他负载和降频。
- `observed_ratios` 只提供通过质量和交付条件的实机离线观测比值。要求预先设置绝对线和增量线，显式声明 SDK 设备所在的部署方式。跨计时口径仅在双方都有可比热单时对比热单。未提供比值的原因见 `ratio_exclusions`。CPU 的验证记录只用于核对功能、质量和测量方法。
- `--ascend-padding waveform` 是本工具的默认值，按波形补零。支持新接口的版本可用 `--ascend-padding faster_whisper` 建立另一份 SDK 计划，按原版方式补 mel 帧。原版始终运行其自带特征提取器。切换前端后须重新冻结计划、执行两臂，并将两组结果独立保留。
- `--corpus synthetic` 用于合成自测，`development` 用于选型与诊断，`held-out` 用于事先保留的独立集。标签是一项声明。人工复核仍需确认数据授权、训练和校准隔离、覆盖场景及抽样相关性。
- `complete_x` 为有效输入总秒数除以外部单调时钟测得的进程创建至退出秒数，包括权重验证、加载和写出。每单 `processing_s` 从读取清单开始计到结果写完并排空。首单 `cold_x` 从外部起点算到首单完成，`warm_x` 用后续所有订单的总音频除以总处理时间。失败时不计算完整倍率。单条 P95 包括 WAV 读取与解码，订单时间还包含调度和输出。
- SDK 每单还记录 `process_cpu_s` 和 `sum_successful_api_s`。前者为全部线程累计使用的 CPU 秒数，后者为各成功请求从 PCM 转浮点到迭代完所有分段和结果校验的墙钟秒数之和。多线程下两者都可能超过订单耗时。这些量用于诊断，不参与端到端倍率计算。
- `paired.csv` 导出匿名的逐录音编辑数。每条先对重复结果求平均，再将错误合计除以一次性的参考总量。另列按真实曝光次数加权的比例。WER 按 NFC、大小写折叠和 Unicode 字母、标记、数字的连续段计词。CER 在同样归一化后去掉空白按 Unicode 码点计数。整体和每个语种均须满足阈值。漏项或缺少成功样本会阻止完整质量验收。`differences.csv` 记录离线订单号、输入序号、首个分叉词元位置和两侧长度，序号从 0 开始。
- 额外的 `normalized_words_changed` 列标出归一化词序列发生变化的行。相同的 WER 可以对应不同的转写，大小写和标点的变化也可能导致原文不同但词序列相同。
- 复核时可加 `--hourly-rates 2.1 1.8 --currency USD`，依次传入两臂整机小时单价。同口径连续满载时，每千小时有效音频的情景成本为 `1000 × 小时单价 / 有效实时倍数`。有逐条质量上限时还报告满足该上限的有效音频成本。分母为零时该项为空，已消耗时间仍计费。
- 可再加 `--billing-quantum-s 60 1` 估算按分钟、按秒向上取整计费的影响。每臂对整个计时区间取整一次，给出 `interval_charge` 和 `billed_per_1000_*`。网格按各格独立计费估算，在线区间含排空、未计启动，不应简单加总为持续服务账单。示例费用仅为假设。比较客户开支还需计入实付整机价格、闲置、启动、故障恢复、带宽和存储。

### NVIDIA 与昇腾的同批对照

[原版 CUDA 独立环境、受限网络、单卡预检与双端收据复核](nvidia.md)提供单独的准备和验收工具。

使用独立留出集，提供标注、绝对错误率和增量上限。自动识别语种时还须指定语种错误上限。确认两边使用同一批音频、相同版本的评测程序、同一模型来源和解码设置。把原版 faster-whisper CUDA 的独立 SDK 进程作为基线，AscendVox NPU SDK 作为候选。保留已验证的注册快照和转换产物。下面是离线示例，部署方式、单价和计费单位按实际情况填写。示例不代表已经完成 GPU 实测。

```bash
# 在准备机冻结留出集。曾用于调优的数据另用 --exclude-plan 或 --exclude-clusters 排除。
"$AV" -IB "$B" --app "$APP" freeze --registered "$REG" --expect-id "$ID" \
  --converted "$P/ct" --manifest "$M" --references "$L" --corpus held-out \
  --ascend-padding faster_whisper --require-text-verification --beam-size 1 --decode-steps 224 --orders 3 \
  --metric wer --max-error-percent 12 --max-delta-pp 0.5 --max-clip-percent 15 \
  --output "$P/held-plan"

# CUDA 主机使用独立的原版环境，只暴露目标卡。
"$FW" -IB "$B" --app "$APP" run --provider faster-whisper --device cuda \
  --model "$P/ct" --plan "$P/held-plan" --manifest "$M" --deployment native \
  --compute-type float16 --workers 1 --cpu-threads 4 --output "$P/cuda"

# 昇腾主机使用对应注册快照。两台机器可以使用不同的本地路径。
"$AV" -IB "$B" --app "$APP" run --provider ascendvox --device npu \
  --model "$REG" --plan "$P/held-plan" --manifest "$M" --deployment native \
  --compute-type float16 --workers 1 --cpu-threads 4 --output "$P/npu"

# 将两份完整原始目录带回私有复核机。保留失败记录。
"$AV" -IB "$B" --app "$APP" compare --nvidia-comparison \
  --plan "$P/held-plan" --baseline "$P/cuda" --candidate "$P/npu" \
  --references "$L" --verify-text "$REG" --verify-ct2 "$P/ct" \
  --hourly-rates 2.10 1.80 --currency USD --minimum-billing-s 61 0 \
  --billing-quantum-s 60 1 --output "$P/paired-review"
```

若用 910B3 Docker 交付包测 NPU 端，将同一版本的完整构建树放入宿主 `ASR_DATA` 对应目录下的 `bench/`。镜像仅内置应用。通过 `bash deploy.sh python -IB /data/bench/tools/whisper_bench.py --app /opt/whisper/app run` 调用上述 NPU 命令的参数，改用 `--deployment container`、容器内的模型及数据路径，新输出放在 `/state`。保留原始目录结构，尤其是 `tools/whisper_eval/` 和独立复核所需的隐藏文件 `tools/whisper_eval/paired_quality.py`。原版主机须自行准备兼容驱动、CUDA、cuDNN 和 CTranslate2 的独立环境。单卡可见性检查不能证明设备独占。

`--nvidia-comparison` 将同条件检查保存在 `comparison.json` 的 `nvidia_comparison`。两端请求的 `compute_type`、`workers`、`cpu_threads` 必须逐项一致，运行回执必须支持对应计算类型。不同部署方式会在 `settings.different_deployment` 中标记。相同请求不能证明底层算术完全等价或主机实际分配的 CPU 资源相同。保存两侧机器规格、资源配额、设备分配记录、驱动、运行库及部署方式，发布结论时一起说明。普通 `compare` 也不会在 CUDA 与 NPU 的 SDK 请求设置不一致时给出倍率比值。

需要比较采用不同精度或并行配置的整机开支时，将比较命令的 `--nvidia-comparison` 替换为 `--nvidia-host-economics`，同时提供 `--hourly-rates`、`--currency` 及新的输出目录。两种模式互斥。后者单独写入 `nvidia_host_economics`，标记 `exploratory=true`，列出双方实际申报的配置和 `settings.differing_settings`，只给配对成本，不给速度比值。其通过仅说明可按给定费用情景比较这两种整机配置，不能推断同精度或同资源性能。

两种模式均须复验离线的原始转写和转换权重。CPU、开发集、注册专用引擎、计时口径不同或未声明部署方式的记录不能通过。任何一方未满足质量、交付或在线时延要求，均不提供配对费用和测速比值。结构合法但条件未通过时保存报告并退出 2。两边各自的费用可继续用于排查。

费用可选。按实际确认的整机时价输入，一次任务先取计时秒数与 `--minimum-billing-s` 的较大者，再按 `--billing-quantum-s` 向上取整。例中基线计时 20 秒按 120 秒收费。每千小时共同有效音频成本为任务费用乘 3,600,000 再除以双方都通过的音频秒数。交集按同一次定稿计算，重复录音在不同回合各自通过不能配对。有逐条上限时另算双方在同一回合都满足质量要求的时长，交集为零或未设上限时对应成本留空。`break_even_candidate_hourly_rate` 给出在相同计费条件下与基线总费用持平的候选整机时价。该估算无法核验真实成交价、整卡独占或留出集独立性。

### 连续长录音与自然会议

清单中包含超过一个 Whisper 窗口的连续语音时，显式冻结 `--long-form --ascend-padding faster_whisper`。维持固定语言、单次整段 SDK 调用，禁用 VAD、时间戳和前文提示。任一录音至少 10 毫秒，清单中至少一条在 30 秒以后仍有完整的 10 毫秒帧。可混入短录音作对照。录音长度不再受单窗限制，但需考虑两端整段前端的内存、超时和原始 WAV 容量。本模式尚未覆盖在线接口、自动语种和注册专用引擎。

- `--orders` 仍按文件计数。SDK 自行在整段特征上按 30 秒处理，调用方迭代到结束，逐窗原样连接文本及词元，不插入空格、不修剪首尾空白。每窗检查 256 个新词元的上限和抑制列表。原版末尾只计完整帧，AscendVox 末段可保留实际样本终点。重算每窗起止样本、序号、帧偏移和内容摘要，另列帧尾不足 10 毫秒的总样本数。这里的窗口时间只说明输入覆盖范围。
- 任一窗缺失、重叠、越界、返回空白或可能截断均使整条失败。纯静音引起的合法空段在此严格口径下也不能算成功。保留失败行和完整分母，未完成的录音不贡献时长和完整 WER。复核产出 `windows.csv` 和 `comparison.json.long_form`，按窗口列出两边文件是否完整、文本和词元差异。WER/CER 仍按完整录音计分，不逐窗平均。
- 时长分组在 30 秒以上再按 60、120、300、900 和 3600 秒划分，更长为无上限组。长序列的编辑计数使用 Myers 位向量算法，按同一单位计一次插入、删除或替换。短序列保留原有动态规划。

如需观察长文件何时逐段交付，在 `freeze` 中同时加 `--long-form --segment-times --ascend-padding faster_whisper`。从工作线程开始读取已经存在的 WAV 计时，记录同一单调时钟下每次 SDK 迭代器返回分段的纳秒偏移。计入读取、PCM 摘要核验、特征处理和推理，不计文件排队前的启动、实时采集、网络与显示。这里的首段时间不能充当短句在线首响。

- `windows.csv` 的 `baseline_yield_ns`、`candidate_yield_ns` 是各自的文件起点偏移。`comparison.json` 中 `long_form.segment_times` 按臂分别报告计划、完整和失败文件数。只对完整文件统计首段、末段和相邻两次返回间隔的样本数、最近秩 P95 与最大值，单位毫秒。间隔按相邻段对计数，单段文件不产生段间隔。
- 若迭代器在首段之后抛出异常，保留原始订单行的 `api_offset_ns`、`api_ns` 和已观察到的 `segment_ns` 列表。复核检查时间顺序、API 起止与文件总时长。失败文件的返回时间在导出表中留空，不进入成功首段统计，不给部分时长加分。分段数不符时记录返回数和未见对应帧偏移的窗口序号。段内校验失败时尽量保留发生问题的序号。没有任何段时也保留原始失败记录。
- 开启后两端都包含相同的逐窗计时操作。对照历史记录时使用原始计划和对应版本的工具包。SDK 调用最终校验、序列化和排空仍使用离线订单的端到端口径。

**示例用 AMI Consortium 的 [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) 自然讨论 EN2002a。** [许可说明](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml)为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。保留出处、许可和修改记录。依许可自行取得原始[混合耳麦 WAV](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/EN2002a/audio/EN2002a.Mix-Headset.wav)与[人工标注 ZIP](https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip)，按原文件名置于同一本地目录。`tools/ami_meeting.py` 只接受固化的原件 SHA256，不联网、不会把归档整包解到磁盘。下载页标为 1.6.2，标注包 `00README_MANUAL.txt` 写 1.7，构建者 Jonathan Kilgour，复核以文件摘要为准。

```bash
A=/data/private/ami01
python -IBS tools/ami_meeting.py --source /data/ami-original --output "$A/clips"
M="$A/clips/order.jsonl"
L="$A/clips/refs.jsonl"
"$AV" -IB "$B" --app "$APP" freeze --registered "$REG" --expect-id "$ID" \
  --converted "$P/ct" --manifest "$M" --references "$L" --corpus development \
  --cluster-unit session --cluster-namespace ami.room.v1 --long-form --orders 1 \
  --ascend-padding faster_whisper --cpu-fp32 --cpu-threads 1 --beam-size 1 \
  --metric wer --max-delta-pp 0.5 --output "$A/plan"
"$FW" -IB "$B" --app "$APP" run --provider faster-whisper --model "$P/ct" \
  --manifest "$M" --plan "$A/plan" --device cpu --output "$A/fw"
"$AV" -IB "$B" --app "$APP" run --provider ascendvox --model "$REG" \
  --manifest "$M" --plan "$A/plan" --device cpu --output "$A/av"
python -IBS "$B" --app "$APP" compare --plan "$A/plan" --references "$L" \
  --baseline "$A/fw" --candidate "$A/av" --quality-draws 2000 --output "$A/review"
```

`provenance.json` 记录原始文件、PCM、清单与标注摘要。两段固定为 0 至 46.913 秒、85.615 至 161.710 秒，左闭右开。边界取标注中的自然停顿，原样截取单声道 PCM。只读取 A 至 D 四位说话人的 `words` 层，保留 `w` 元素中没有标点标记的词面，包括犹豫词、发音有误及被打断的片段。按开始样本、声道、XML 顺序连接成单条参考。忽略标点、非词声音和不流利标记本身，保留原始音频。任何标注缺口 `gap`（包括零长度）或切断的词和声音事件都会使准备失败，不把无标注区间当静音评分。词面经 WER 归一化后参考单位数可与 XML 元素数不同。

[AMI 的词界由自动强制对齐产生](https://groups.inf.ed.ac.uk/ami/corpus/transcription.shtml)。报告用不同说话人词区间的交集估计重叠，未落在词区间中的样本也可能有声音。多人口语重叠时输出顺序没有唯一解，单路转写对按起点排好的多声道参考会受漏词和顺序影响。两段共用一个会议分群，仅用于跨窗口、同源兼容性和困难场景诊断。示例只设两臂最大相对差，不能判定绝对精度或会议泛化能力。

### 从原始词元重建文本

单靠文件摘要能发现传输错误，但重新写入一条文本后也可以重新计算它的摘要。离线 SDK 比较可另加独立回解检查，覆盖固定语种、自动语种和连续长录音。先在 `freeze` 命令中附加 `--require-text-verification`，让后续复核必须提供该注册的实际文件。两端推理仍走原版接口，不向后端传入参考文本。计时结束后运行以下命令。

```bash
"$AV" -IBS "$B" --app "$APP" compare --plan "$P/plan" \
  --baseline "$P/fw" --candidate "$P/av" --references "$L" \
  --verify-text "$REG" --verify-ct2 "$P/ct" --output "$P/readback"
```

- 调用者与两端推理环境应安装 `tokenizers==0.22.2`。当前解释器启动独立的 `-I` 子进程，加载已安装的分词器，核对包路径及版本，重验注册、词表、抑制表和词元范围。原版会丢弃 EOT 以上的词元。本模式不允许将这些词元、特殊控制符或被禁用的首词元计作有效文本。
- 使用原始 CT2 发布目录创建的计划，必须附加 `--verify-ct2`，参数为 `pin-ct2` 的输出根目录。按冻结的谱系对照全部张量和元数据，再用发布版实际词表解码原版结果，兼容注册时补齐的时间戳词元。本地 `convert` 生成且两端词表摘要相同的计划，可省略这个参数。
- 逐窗精确比对原始文本。前后空白、标点、大小写和字形差异都保留。若只移动一段的尾部空格，下一段又补回它，即使整句和词元序列没有变化，仍会报告分段不符。没有返回文本的失败行保留在计划分母，不尝试补写。
- 检查通过或存在交付失败时，在 `comparison.json` 的 `text_verification` 中查看 `verified` 或 `incomplete`。发生任何回解冲突时退出码为 1，只写 `text-verification.json`，按臂保留最多八个不含文本的冲突位置，停止发布本次比较的质量和性能结论。检查回解一致性不能证明标注正确，不能排除原始词元和文本同时被替换。
- 已完成的旧计划可直接加 `--verify-text` 追溯，记录 `required=false`。若当前工具包与两臂记录的 `tool_sha256` 不同，再传 `--recorded-tools /archive/build/tools/whisper_eval`。只读取旧包的 Python 源文件计算摘要，不导入、不执行其中的程序。保存原始计划、回执及对应的可信只读构建包。在原始目录外生成新的复核报告。
- 专用注册订单、匿名事件计数或在线回放使用不同的文本与证据口径，不能代替此处的原始 SDK 记录。计数复核只检验编辑统计和抽样方法。

### 单独复核计数和不确定性

在 `compare` 或 `compare-sweep` 增加 `--quality-draws 2000 --quality-seed 1217`，由已安装的独立程序从匿名计数重新计算。只复核计数时传 `--quality-draws 0`。种子默认 1217。若需据此制定决策，应事先约定样本、分群方式、重采样次数与判定标准。参数在复核阶段传入，不能证明这些选择已事先固定。

- 只接受对应版本随包提供的 `tools/whisper_eval/paired_quality.py`。本工具不从清单、标签或模型配置加载程序。设置 `--app` 不会改变所调用的复核程序。
- 查看 `comparison.json` 的 `paired_audit`。当 `status` 为 `checked` 时，计数程序已独立核对整体与各语种的参考单位数、录音数、分群数、播放次数、按录音和按曝光计算的错误率。缺失或失败导致不成对时保留 `incomplete_pairing`，不做成功样本筛选。多档试验不把各档或多个种子合并为独立样本。
- `observation` 列出不重复音频时长、离线订单数或在线计划时长、各臂实际计时区间。每条录音预先标注 `cluster` 时，按该字段分群配对重采样，报告 `labeled_cluster`。缺省按录音重采样，报告 `recording`。分群数仅表示测到的不同标识数。重复录音、来自同一说话人的多条录音或合成变体可能仍高度相关。
- 程序核对每行的录音序号、分群代码、语种与冻结清单和标签是否对应。更改分群后即使分群数、总体错误率和各语种汇总相同，原结果也不可沿用。`paired_csv_sha256` 固定本次生成的匿名计数文件。
- `base95_pct` 和 `test95_pct` 是两臂各自的错误率百分比区间。`paired95_pp` 对每次同一批抽样的候选减基线作差，单位为百分点。每条录音先按回放次数平均编辑数，再按一次性参考总量计算错误率。重复回放不增加独立簇数。三者分别取 2.5% 和 97.5% 的最近秩，属于描述性区间，不具有跨门槛或跨语种同时覆盖保证。
- `overall` 直接对全部簇重采样，`groups` 分语种分别重采样。`stratified` 按每个簇覆盖的语种集合分层，每层按原簇数有放回抽样。同一提示涉及多个语种时，所有相关录音作为一簇共同抽取。每个语种的簇数保持不变，词数与时长可以变动。某一层只有一个簇时分层区间为空，不能用 `overall` 的区间补缺。
- 每个语种按组内录音顺序重新编号分群，并从同一种子重新抽样。只合并跨语种来源、保持语种内录音顺序与成员关系时，该语种区间保持一致。重放旧结果须同时核对脚本摘要、输入清单和抽样参数。

#### 区分实测失败和证据不足

使用 `--quality-draws` 后，`compare` 输出 `quality_confidence`，依据在 `paired_audit.confidence.checks`。整体判断采用 `stratified`，逐语种判断采用 `groups`。绝对门槛同时检查基线与候选，增量门槛检查两者差值。逐条门槛只用于合格音频交集。多档试验只按状态统计 `quality_confidence_cells`，不合并不同负载或调度种子的样本。

|状态|解释|
|---|---|
|`failed`|出现交付失败，或任一已观察到的错误率、错误率增量超过冻结门槛。即便同时缺少区间也保留失败。|
|`insufficient_evidence`|未看到上述失败，但缺少配对、分群单位或质量门槛，或区间缺失、上下端相同、上端超过门槛。抽样少于 40 次时每侧 2.5% 尾部期望不足一次，也归入此项。|
|`intervals_within_limits`|上述整体及逐语种的各项描述性区间均在所设上限内。仍须另查试验设计、独立性、样本量、时延和稳定性。|

例如实测两臂错误率完全相同，所有分群的编辑差均为零，此时差值区间 `[0, 0]` 无法说明未见说话人上的风险。上述状态不改变观察值门槛、命令退出码、容量或上线结论。开发集重放无法替代独立留出验证。

可按下列命令单独核查一组 73 条的匿名计数，按实际录音数替换 `--units`。

```bash
python -IBS tools/whisper_eval/paired_quality.py "$P/review/paired.csv" \
  --units 73 --draws 2000 --seed 1217
```

### 自动语种与转写质量

默认 `--language-mode fixed` 将清单语种作为语言提示。使用 `--language-mode auto` 时，只在多语种模型、离线 SDK、单条最长 30 秒的同源试验中运行。清单仍填真实语言，用于评分和核对输入。SDK 的 `transcribe` 调用传 `language=None`，使用一个检测窗口和 0.5 的原版检测阈值。即使第一候选概率低于阈值，单窗口投票仍可能选中它。不要将该参数解读为拒识线。

```bash
"$AV" -IB "$B" --app "$APP" freeze --registered "$REG" --expect-id "$ID" \
  --converted "$P/ct" --manifest "$M" --references "$L" --corpus development \
  --language-mode auto --max-language-error-percent 10 --orders 1 --beam-size 1 \
  --metric mixed --cer-languages zh --max-delta-pp 0.5 --max-clip-percent 15 \
  --cpu-fp32 --cpu-threads 1 --ascend-padding faster_whisper --output "$P/auto-plan"
```

上例的 10% 为试验设置。按下文的 CPU FP32 方法分别运行两个 SDK，运行和评分时均将计划目录换为 `"$P/auto-plan"`，两端的输出目录分别选 `"$P/auto-fw"` 和 `"$P/auto-av"`。模型须具备注册语言对应的提示。工具分别记录 SDK 声明的支持范围，逐条检查返回的完整概率表与注册语言集合一致、无重复、值在 0 至 1 之间、总和与 1 的差不超过 0.002、排序和首位概率与实际选择相符。仅有固定提示的注册订单和诊断命令不能用于自动检测对照。

- 每次计划调用计入分母。错误语种、没有可核实的预测均计入语言错误率。可选门槛 `--max-language-error-percent` 同时约束两端的总体和每种语言。它与转写的 WER、CER 门槛分别判断。
- 即便识别语种错误，仍按清单指定的语种和原始标注计算实际输出的文本错误，不会改用正确提示重试。若已取得有效预测，但后续分段迭代报错或转写为空，保留预测，转写记为失败。`joint_error_percent` 按语种正确且交付有效文本的交集计算未达标比例。
- `comparison.json` 的每臂 `language_detection` 汇总计划数、缺失预测、错判、转写失败、正确且交付的次数及混淆表。混淆表只列有预测的样本，缺失另列。顶层同名字段和 `language.csv` 保留配对情况，CSV 只写订单与清单位置、真实语言代码、预测代码、置信度和交付状态。不同设备的置信度未经校准。
- 若设置逐条转写上限，质量修正成本只计交付有效、判对语言且通过该上限的原始音频。实际调用明细包含完整语言概率表，离线写盘时间也计入试验。未冻结语言上限的自动模式不输出吞吐对比值。

集合中存在同一说话人、相同文本的多次录音时，应结合前面的分组声明解释数据。自动语种与固定语种属于两种不同工作量，建议固定模型、前端和输入，分别冻结计划。不要在同一份比较中混用两个模式。

### 短前缀的语言风险

先完成上一节的 CPU FP32 自动语种双端转写。下面改用公开的 `detect_language` 方法，在两个独立的单模型进程中依次检查同一批原始录音。保留当时的应用和模型版本。示例选择第 0 笔订单作为整句转写参照，`--timeout-s` 限制每端整个进程的时间。

```bash
"$AV" -IB "$B" --app "$APP" probe-language --plan "$P/auto-plan" \
  --baseline "$P/auto-fw" --candidate "$P/auto-av" --registered "$REG" \
  --converted "$P/ct" --manifest "$M" --fw-python "$FW" --order 0 \
  --output "$P/auto-prefix"
```

客户端按清单顺序，从实际录音的第一个样点取 1、2、4 秒，再取整条。录音长度小于或等于某档时，该档计入 `not_longer`，不将完整录音冒充短前缀。关闭 VAD，不平移起点，不在客户端补录静音。编码器内部仍按各自的模型前端补齐。另给每端输入 1、2、4 秒的纯零 PCM 对照，检查静音下仍可能产生的语言判断。这三个控制输入没有真实语种，不混入录音分母。

- `windows.jsonl` 记录录音位置、首个非零样点、首个 RMS 不低于 −45 dBFS 的 10 毫秒帧起点、原试次语种及各前缀判断。尾部不满一帧时按实际样点计算 RMS。没有非零样点或未达到电平线时，相应位置为空。电平会受到环境噪声、音乐、增益和脉冲的影响。这里没有逐帧人工起声标注，不能把这一帧当作确认的人声起点。
- `prefixes.json` 按总体及真实语种分列 `inputs`、`attempted`、纯零前缀和未达电平的数量。每端的 `correct_percent` 将所有实际尝试计入分母，含预测失败。`active_correct_percent` 只在已有过线帧的前缀中计算，分母见 `with_active_frame`。不可用后者替代原始观察。
- 对两次都返回有效预测的样本，`changed_on_whole` 统计短前缀与整句检测不同的次数。`corrected_on_whole` 及 `lost_on_whole` 分别列出后续改对和改错。整句检测另与原先 `transcribe` 的自动语种对比。两臂的 `predictions.jsonl` 含完整概率表，便于独立复算。输出目录需限制访问。
- 该诊断只测语言回判，不做转写、实时采集或时延验收。有效返回但判错的样本保留在计数中，退出码 2 表示发生了检测调用失败。要决定产品首次锁定语种的时刻，还需在分组独立的语料上核准语音起点、质量和响应时间。

## 定位首个分叉词元

在两端都已完整跑完的 CPU 离线 greedy 对照中，若 AscendVox 使用 `waveform`，可以从 `differences.csv` 选取一个有真实词元分歧的样本。两侧仅有文本格式差异或其中一侧先结束时，跳过该样本。把下面的序号替换成所选行的 `order`、`index`。

```bash
"$AV" -IB "$B" --app "$APP" probe --plan "$P/plan" --registered "$REG" \
  --manifest "$M" --baseline "$P/fw" --candidate "$P/av" --fw-python "$FW" \
  --order 0 --index 4 --output "$P/probe"
```

工具核对输入、运行记录和模型参数回读，在隔离的原版进程计算该条特征，再固定同一 AscendVox CPU 模型，交叉组合两种有效帧与两种尾帧。只将共同前缀喂入解码器。`probe.json` 给出每种组合能否复现前缀、分歧处胜出一侧及原版候选减 AscendVox 候选的 logit 差。先确认 `reproduced_choice`、`matching_runtime` 和 `prefix_equal`，同时检查 `upstream_features_pinned`。较早记录没有单独固定原版特征提取模块，最后一项会为假。探针只解释这个位置附近的选择，效果仍要在同一批录音上完整复测。

### 单独检查 CPU 舍入差异

如果两端采用原版的 mel 补零策略后仍有差异，使用同一版应用和两端解释器，指定这轮新建的 `plan`、`fw`、`av` 和对应清单。要求原版计算类型为 float32，且试次保存了特征提取模块摘要。下面假定目录位于 `$P/mel`。

```bash
"$AV" -IB "$B" --app "$APP" probe-precision --plan "$P/mel/plan" --registered "$REG" \
  --manifest "$M" --baseline "$P/mel/fw" --candidate "$P/mel/av" --fw-python "$FW" \
  --order 0 --output "$P/mel/precision"
```

默认重跑指定订单中发生词元分歧的全部行。可加 `--indices 2 4` 只复核所列行。两侧若仅有结束位置差异，也会比较该处的 EOS。原版进程按同一输入生成两个精度的特征摘要。两个新开的 AscendVox 进程分别回放原始 CPU 路径及拓宽至 float32 的诊断路径，核对送入编码器的实际数据。每次先复查注册、运行时和加载参数。拓宽只发生在短生命周期进程的内存里，保持规范 FP16 权重的数值，不能恢复原训练精度。

`precision.json` 记录完整词元和归一化词序列是否与各臂一致。共同前缀仍一致时，记录分叉处两候选的 logit 差，以及输出投影回写到较低精度之前的差值。正值偏向原版，零表示两项相同。判断某次选择还要核对实际胜者和更早的前缀变化。该诊断只选取曾经发生分歧的样本，不能据此估计整批质量、性能或昇腾设备精度。

### 对照长重复和未终止输出

单窗离线 SDK 试验可在冻结计划时传入 `--no-repeat-ngram-size 6`，示例值表示每个连续六词元组合最多出现一次。两端同时使用同一个设置，复审从原始 ID 独立检查，包括重叠的组合。0 保留原有解码协议。该策略可能抑制口吃、重复数字或业务术语，请与普通解码分开报告。它不能直接用于注册订单、连续音频或在线评测。

对明确报告耗尽词元预算仍未结束的 SDK 解码，评测标记 `no_eos`，不返回截断的转写。无有效文本的段记为 `empty`。其余异常只保留类型。出现任一缺失时，受影响的语言及整体质量和完整吞吐均不可作为验收结论。发现故障后原始失败保留，原样本复跑仅作诊断，优化后需在独立输入上完整复测。

### 在 910B3 上诊断计算精度

使用普通 SDK 计划，保持同一个注册快照、前端、固定语言、解码设置和原版对照。分别以 `run --provider ascendvox --device npu --compute-type float16` 与 `run --provider ascendvox --device npu --compute-type float32` 运行，给出其余相同参数并使用独立输出目录。后者在独立子进程里关闭并读回 matmul 和 conv 的 HF32 开关，复核运行元数据、图键、参数抽样回读与设备。无法验证时判失败。两臂输入权重都是同一 FP16 快照，FP32 只拓宽运行时张量，不能还原原始低位。每臂独立与原版计分。跨设备、跨计算类型的结果不能用来推断等精度速度。下面的 `--cpu-fp32` 专用计划仍只允许两端 CPU。

### 对完整清单验证 CPU FP32

`probe-precision` 只重跑有差异的样本。要判断算术变化会不会引入新的分歧，可再以 `--cpu-fp32` 冻结完整的离线计划。此模式需要支持 `WhisperModel(..., device="cpu", compute_type="float32")` 的 AscendVox 版本。例中两臂都用一条 CPU 线程、一个实例、同一个原版特征配置和同一份已登记的 FP16 数值。使用的错误上限仅为试验示例。

```bash
"$AV" -IB "$B" --app "$APP" freeze --registered "$REG" --expect-id "$ID" \
  --converted "$P/ct" --manifest "$M" --references "$L" --corpus development \
  --orders 1 --beam-size 1 --ascend-padding faster_whisper --cpu-fp32 --cpu-threads 1 \
  --max-error-percent 12 --max-delta-pp 0.5 --output "$P/fp32/plan"
"$FW" -IB "$B" --app "$APP" run --provider faster-whisper --device cpu --compute-type float32 \
  --plan "$P/fp32/plan" --manifest "$M" --model "$P/ct" --output "$P/fp32/fw"
"$AV" -IB "$B" --app "$APP" run --provider ascendvox --device cpu --compute-type float32 \
  --plan "$P/fp32/plan" --manifest "$M" --model "$REG" --output "$P/fp32/av"
python -IBS "$B" compare --plan "$P/fp32/plan" --references "$L" \
  --baseline "$P/fp32/fw" --candidate "$P/fp32/av" --output "$P/fp32/result"
```

冻结阶段独立按块将注册快照的所有 FP16 张量展开为 FP32，对每层的名称、维度和实际字节计算摘要。加载后从 PyTorch 运行中的参数重算，逐层核对全部位，检查词嵌入与输出投影是否共享存储。另从注册快照复算采样字节摘要，与应用加载回执比对。原版进程核实转换文件、CPU 放置及 CTranslate2 模型实际使用的 `float32`。这两臂仍来自注册时的 FP16 快照，不能恢复训练时被舍入的低位。

对照要求同一线程数、同一转换、原版作为基线。比较程序拒绝混入在线计划、加速卡、量化运算或旧版注册订单。保留文件读取、独立核验和模型加载的耗时，这一模式只作 CPU 数值验证，不用于发布吞吐对比。只要某条错词或错字统计不同，即使均通过门槛也应结合 `differences.csv` 查看具体分歧。

## 短句在线筛选

同样用 `freeze`，将 `--orders 3` 换成 `--lanes 2 --seconds 30 --seed 1217 --driver asyncio`，输出到 `$P/live`。真实长测可用 `--seconds 1800`，并调整起始并发。驱动可选默认的 `threads` 或 `asyncio`。单档直接复用 `run` 和 `compare`，改传在线计划。多档用下列命令，首档和首种子要与模板一致。

```bash
python -IBS "$B" sweep --plan "$P/live" --lanes 2 4 --seeds 1217 1218 --output "$P/grid"

"$FW" -IB "$B" --app "$APP" run-sweep --provider faster-whisper --model "$P/ct" \
  --sweep "$P/grid" --manifest "$M" --device cpu --cpu-threads 1 --output "$P/fw-live"

"$AV" -IB "$B" --app "$APP" run-sweep --provider ascendvox --model "$REG" \
  --sweep "$P/grid" --manifest "$M" --device cpu --cpu-threads 1 --output "$P/av-live"

python -IBS "$B" compare-sweep --sweep "$P/grid" --baseline "$P/fw-live" \
  --candidate "$P/av-live" --references "$L" --output "$P/live-review"
```

网格按种子交替升档和降档，拒绝重复日程。两套 SDK 每格重启独立的环回服务，监听两端口，复用同一套回放客户端。两臂以固定时刻提供累计音频前缀，从计划可发送到收齐并核验 HTTP 回复计时，包含迟发与排队。每个入口每个固定 30 秒窗口要求首响 P95 ≤120 ms、定稿 P95 ≤200 ms、没有失败且连接复用完整。最近秩 P95 的容许超时数为 `floor(n/20)`。另列首次非空回复、无可见文本、发送滞后和实际排空时间。此处未测麦克风采集、外部网络和终端显示。

在线在 `compare-sweep` 中选择 `--nvidia-comparison` 或 `--nvidia-host-economics`。沿用上述条件及价格规则。在线审核依据每次计划请求、回复和定稿记录，不使用离线的 `--verify-text`。单次在线 `compare` 即使跑足时长也不能代替网格，指定任一 NVIDIA 模式时会记录 `online_requires_sweep` 并退出 2。每个并发档、每个种子至少连续回放 1800 秒，至少两个不同种子，保留所有档位。配对费用仅在完整网格的 `shared_prices_by_load` 中发布。每个通过档先按各任务分别计费再求和，除以同次有效音频交集之和。只要某一种子未通过，整档不报告配对费用。

查看 `sweep-review.json` 中的 `nvidia_comparison.tested` 或 `nvidia_host_economics.tested`。分别对两臂及双方同时达标的档位，从最低实测档开始，逐档要求全部种子通过。通过区间内没有跳过的偶数并发档，紧邻的下一合法偶数并发档在所有种子均未达标，且更高实测档没有全部种子通过，才标记 `repeatable_adjacent_miss`。缺档、种子结论分歧、质量无法判定、只测到全部通过的档位均不能据此推断上限。压力档未通过时整体退出 2，保留逐格原因与已通过的低档记录。该标记只描述在固定质量和交付条件下测到的边界，不能证明硬件饱和、长期稳定容量或允许投产。

### 用户何时看到文本

历史 `timing_pass` 继续按首个 HTTP 回复计算。复核和网格排名另要求每个入口每个窗口的 `visible_pass` 通过。为此，按首次请求的计划时刻归窗，从该时刻算至首次可见文本到达，沿用 120 ms 目标。分母含全部计划首包。观察期内没有文本也计作一次未达标，包含观察期结束时仍未完成的对话。若缺失量超出允许的超时数，报告的 `visible_first.p95_ms` 为空。SDK 还核验服务就绪、实际处理数和排空，注册服务须同时有后端排空证明和本轮收发计数。缺少完整证明的历史数据仍可复算，不能用于晋档。

当回放客户端在事件中记录 `words_prefix`、`chars_prefix` 时，复核还给出 `stability`。两列分别记录归一化后的单元数、与上一次成功回复的公共前缀长度以及与首次有词回复的公共前缀长度。每轮重置，包含空回复。无需写出任何预览原文。只评估起止完整且全程无失败的回合，另列边界及失败数量。没有这两列的旧记录会显示无诊断结果。

| 指标 | 计算方法 |
|---|---|
| `first_stable_p95_ms` | 首单元与定稿一致且之后从未消失或被改写的最早回复，计时起点为首包计划时刻。只统计有可用定稿单元的完整回合，先消失再恢复时从恢复的回复算 |
| `any_revision_percent` | 有预览的回合中，至少一次撤回已有单元的比例。单纯向后追加不算修订 |
| `first_preview_changed_percent` | 有预览的回合中，第一次预览未被完整保留为定稿前缀的比例 |
| `first_preview_retracted_percent` | 首次预览与定稿的公共前缀之后，未保留的首屏单元总数除以首次预览单元总数 |
| `erased_percent` | 每次更新时，上一次回复在两次公共前缀之后的单元数之和，除以上一次回复显示过的单元数之和 |

以上诊断分语种并列报告连续词段和去空白 Unicode 码点两种单位，与 WER / CER 使用相同归一化。中文等无空格书写的语言优先看 `chars`。该单位不保证对应完整字形。无分母时返回空值。稳定性是已知定稿后回算的指标，不参与晋档。

`valid_eligible_x` 只计入首尾都在观察区间内、首个回复及时且非空、期间没有失败、定稿及时的原始语音秒数，除以计划时长与实际收尾耗时的较大值。`quality_eligible_x` 还要求该次定稿达到逐条上限。前缀不会重复计入。跨边界定稿、未结束会话和仅定稿及时的吞吐均单列。

`sweep-review.json` 保留全部试次、两臂分别通过的档位、邻近高档、较低档回退和每个未过原因。排名要求绝对线，候选还要求成对增量线。只有所有种子都通过的档位才有资格。缺档、改驱动、改模型、换环境或复用同一 SDK 进程记录均拒绝汇总。最高已通过测试档只描述本次网格，不可当作稳定容量。正式判定还需跨时段、跨顺序、边界档、独立语料、持续负载和故障恢复复测。

## 通用模型离线批处理

对[通用注册批处理](whisper-batches.md)的完整订单可使用 `audit-eager`。要求使用创建订单时相同的应用版本，保留 `metadata.json`、`loaded.json`、`summary.json` 以及所有逐单输出和跟踪文件。使用波形补零、greedy 的离线评测计划，清单的顺序和数量须与全部订单一致。示例计划为三单，下面的 `--manifest` 对应重复三次。

```bash
"$AV" -B "$APP/asr.py" offline --registered "$REG" --expect-id "$ID" --device cpu \
  --engine eager --batch-size auto --manifest "$M" --manifest "$M" --manifest "$M" \
  --run "$P/batched"

"$AV" -IB "$B" --app "$APP" audit-eager --registered "$REG" --device cpu --batch-size auto \
  --plan "$P/plan" --references "$L" --manifest "$M" --run "$P/batched" --output "$P/batch-review"

python -IBS "$B" compare --plan "$P/plan" --baseline "$P/fw" --candidate "$P/batch-review" \
  --references "$L" --output "$P/batch-pair"
```

改测显式批宽时两个命令都传原始整数宽度。910B3 上的应用命令用 `--device 910B3`，复核已运行的订单用 `--device npu`。复核会从注册权重重算抽查片段、执行图、批宽选择、实际物理批次和每笔请求的顺序及时间戳。未产生 EOS、空输出、疑似截断均保留为失败。只有一单时可以复核冷启动及结果，不能给出热单倍率。应用内外起止时钟不同，完整倍率独立列出。结果使用完整音频窗口，不能据此报告在线首响。若计划在订单后补建，标明这是历史回读。

默认 `audit-eager` 分开报告 `delivery` 与 `absolute_quality`。交付完整时仍可退出 0，即使原始记录的错误率超过冻结上限。查看 `absolute_quality.status` 中的 `met`、`failed`、`incomplete` 或 `not_configured`，以及 `percent` 的总体和逐语种结果。`text_verified=false` 表示这些文字未经独立解码。此处只判单侧绝对上限，`max_delta_pp` 必须另做 `compare`。

面向验收时可要求严格检查。先在有标注的计划中冻结 `--max-error-percent`，在安装 tokenizers 0.22.2 的复核解释器中执行以下命令。

```bash
"$AV" -IB "$B" --app "$APP" audit-eager --registered "$REG" --device cpu --batch-size auto \
  --plan "$P/plan" --references "$L" --manifest "$M" --run "$P/batched" \
  --require-absolute-quality --output "$P/batch-strict"
```

`--require-absolute-quality` 自动使用 `--registered` 指定的词表在独立进程中重新解码。全部交付、文本核验通过且每个语种和总体都在上限以内才退出 0。只需核实词元与原文时可单独使用 `--verify-text "$REG"`。交付失败、指定核验发现文本冲突或严格检查未通过时退出 2。词元和原文冲突时显示 `withheld`，只保留 `text-verification.json` 的摘要和脱敏位置，不发布分数、订单副本或 `audit.json`。若仅错误率超过上限，保留已复核的订单以便并列比较。无效证据或缺少指定核验依赖会中止命令。原始订单与复核目录含私有数据，请妥善保存。

要独立核对每条成功结果的文本和 token，可在装有固定版本 tokenizers 的复核环境中运行下列命令。使用测量时的应用目录。原版一侧须指定对应的转换目录，旧版 SDK 另加 `--recorded-tools /path/to/old/tools/whisper_eval`，只读摘要。两个已审计的 Eager 订单也可以互相比对，此时省略两个 SDK 专用选项。

```bash
"$AV" -IB "$B" --app "$APP" compare --plan "$P/plan" --baseline "$P/fw" \
  --candidate "$P/batch-review" --references "$L" --verify-text "$REG" \
  --verify-ct2 "$P/ct" --output "$P/batch-checked"
```

独立进程对 SDK 按原样解码。批处理命令会删去整句首尾空白，复核时只对重新解码所得的整句执行一次同样的处理，不修改存档文本，也不折叠句内空格。两端均拒绝被屏蔽的控制符及非法首 token。未送达的请求仍计入失败。结果见 `text_verification` 中各端的 `join`、匹配数量和失败数量。发现冲突时只写脱敏的差异位置与原因，不发布该对比的分数。此项核对不能取代原始 `audit-eager`、录音标注或设备验收。冻结时声明 `--require-text-verification` 的 SDK 计划仍要求双方提供原始 SDK 回执。

若应用用实测选择文件决定批宽，复核时去掉 `--batch-size auto`，追加下面三个参数。

```bash
--selection "$TUNE/selection.json" --selection-sha256 "$APPROVED_SHA256" --tuning-manifest "$CALIBRATION"
```

应从可信渠道独立取得选择文件摘要。复核会核对应用、模型、设备、调参清单、入选宽度及运行缓存键，并拒绝调参与评测音频 PCM 摘要重合。该检查不能识别通过裁切、重采样或混音引入的泄漏。还需按原录音和说话人分组，并保留调参原始订单以独立核实选择文件。

追加 `--tuning-run "$TUNE"` 会从原始目录复算正向和反向的每个进程、每一单、尾批、实际步数及选择结果。与 `--verify-text "$REG"` 或 `--require-absolute-quality` 同用时，独立解码还覆盖调优首单、所有复测和未入选项，可在命令行的 `selection_review` 和 `text-verification.json` 的 `tuning` 中查看数量。省略 `--tuning-run` 时只核对选择文件和评测订单，不能声称已检查调优原始输出。遇到老版本求和口径不一致，保留原始应用、解释器版本和当时的复核工具按原口径回读，禁止修改实测记录或近似匹配时钟。

## 复用 910B3 注册性能路径

需要满足[原生性能路径](registered-performance.md)的 Large-v3 注册及独立启动校准集，固定 greedy。先按相同清单生成一单 plain eager 基准 `$NATIVE`。确认服务已停止、目标卡空闲并初始化匹配的 CANN 环境。下列命令对已有记录做复核。

```bash
"$AV" -IB "$B" --app "$APP" audit --plan "$P/plan" --registered "$REG" \
  --calibration "$CAL" --manifest "$M" --references "$L" --native-run "$NATIVE" \
  --run "$DHI" --output "$P/fast-audit"

"$AV" -IB "$B" --app "$APP" audit --plan "$P/live" --registered "$REG" \
  --calibration "$CAL" --manifest "$M" --references "$L" --native-run "$NATIVE" \
  --run "$REPLAY" --service-run "$STOPPED_OWNER" --output "$P/short-audit"
```

DHI 须按计划重复同一清单相同次数。不同订单规模的历史混合运行继续用 `compare-registered` 单独核算。短句要求完整逐请求追踪、同一运行 ID 与干净排空证据。原生回放保留逐定稿错误和分母，无法从中重新生成假设文本。复核目录可作为 `compare` 的一臂。DHI 使用运行时起止时钟，SDK 使用进程外起止时钟，这两种完整口径不计算彼此的速度比。

有独立标注的新短句回放在 `replay.json` 中标明 `character_counts=true`，并为每个成功定稿在 `events.jsonl` 保存 `errors`、`ref_words`、`char_errors`、`ref_chars`。各语种的 `reference_chars` 为不重复参考字数，`char_errors_equal_clip` 为每条录音先平均再累加的错字数，`cer_percent` 为对应百分比。字符计量在回放后完成，未向推理服务发送标注。复核时按标注核实每项分母、编辑次数上下界、分组总量及证据位置。预览、失败及无标注记录不能带这些计数。出现缺项或矛盾时拒绝评分。

只有词错误的旧回放继续支持 WER，不能补算 CER。新回放可用 `--metric cer` 或 `--metric mixed --cer-languages zh` 冻结对应的短句计划。只有两臂都支持且已登记的语言才能对照，评分选项不会增加模型的可用语言。对匿名在线记录能重算计数和分母，不能验证原始假设是否与计数一致。如需复审转写内容，另行在获授权环境保存具有同一回合标识的原始转写。

注册短句还可由一个前台 owner 顺序跑完整网格。先运行只读验证，已有校准和原生对照资料时不触卡。

```bash
"$AV" -IB "$B" --app "$APP" short-sweep --sweep "$P/grid" --registered "$REG" \
  --calibration "$CAL" --manifest "$M" --references "$L" --native-run "$NATIVE" \
  --check --output "$P/short-check"
```

实机测试时移除 `--check`，换一个新输出目录，例如 `$P/short-series`。工具调用随应用提供的 launcher、online 和 replay-registered，回放结束后向自己启动的进程发 SIGTERM，等待干净排空并逐档复核。可用 `--fallback` 另测 W_flow,A，默认 W_stage,D。在 `compare-sweep` 中传 `--candidate "$P/short-series"`。一个持续运行的原生 owner 与逐格启动的 SDK 服务有不同的预热历史，结论限定在实际测过的服务方式。

## 退出状态

`run` 的 `receipt.json` 和 `request.json` 共同标注 `receipt_schema=whisper-sdk-receipt-v2`。回执中的 `returncode` 是子进程退出码。父进程收到匹配的完成记录且子进程正常退出后，`worker_completed` 才为真。`failed` 是失败请求数，未完成时为 `null`。`all_delivered` 表示全部请求交付成功，在线还须确认服务端属主及处理总数。未完成时该值为 `null`。只有交付完整且在线计时门槛通过时，`success` 才为真。离线执行只检查交付。质量、可见首字和其他验收项须另看 `compare`。

`run` 输出中的 `worker_returncode` 和 `failures` 分别是上述子进程退出码与失败数，布尔值 `failed` 决定命令是否返回 2。例如，子进程以 0 退出但全部请求失败时，回执保留 `worker_completed=true`、`all_delivered=false`、`success=false`。全部交付但在线窗口超限时，`all_delivered=true`、`timing_pass=false`、`success=false`。两种情况都应保留记录并继续复核。

旧版未标注格式的回执以 `success=true` 标记子进程完成，可能同时有失败请求。`compare` 按完成记录、逐条结果及在线计时重新判定，在 `comparison.json` 对应 SDK 臂的 `delivery` 中给出统一结果，不改写旧回执。旧记录回解文本时，若评测工具发生变化，传入与原始摘要匹配的 `--recorded-tools`，不能以新工具摘要替换原记录。

- 0 表示命令完成且没有触发已配置的失败条件。无标注或未设质量门槛时，不据此作质量结论。
- 2 表示已完成的试验有失败、窗口未过、质量不符或网格未全部通过。保留原始记录，继续执行另一臂和复核。命令行参数错误也会返回 2，需要先检查对应的完成文件。
- 1 表示模型、配置、进程或证据不完整等错误。未完成的网格保留中断记录，禁止从余下试次选取有利结果。使用全新目录重做并保留原记录。

本工具不会自动批准生产上线。CPU、模拟、容器、直通或原生设备分别核实。实际认证还需核对卡型、驱动、设备独占、并行策略、原始文件保管和独立验收报告。

### 复核试验算子

订单使用 `--encoder-attention fused` 或 `--encoder-attention packed` 时，在 `audit-eager` 中传相同选项。使用 `--decoder-mode static`、`--decoder-mode graph`、`--decoder-mode prefill-graph` 或 `--decoder-mode cross-graph` 时也要显式声明。交叉注意力图会额外核对算子名、实际批宽和每层捕获时的调用次数。审查器按实际尾批重建预填充回放次数，单列首次捕获与自检。遗漏或替换时执行计划核验不通过。若只指定解码模式，默认每步检查一次 EOS。手工试验不能覆盖已选策略。

验证器从注册模型重建布局，按录音长度稳定排序，将各批宽度、层数、合并权重字节数及 KV 字节数和执行记录比对。再从每条实际词元的长度、EOS 和轮询间隔独立复算各宽度的增量步数。每种已用物理宽度各有一次捕获时才认定为单步图，静态模式的捕获与回放次数必须为零。不把排练步计入正式解码。归档复查能发现元数据与记录的矛盾，不能替代对原始数据、设备和运行环境的独立保管。

## 独立测量带评分的 SDK 贪心加速

在已有的单窗口离线计划中使用相同的注册模型、清单和设备，分别启动新进程。下面的变量指向已生成的计划目录、原始订单清单、注册目录和外部空输出目录。原版 faster-whisper 另用同版工具、相同计划及对应 CT2 转换物运行，命令不加加速开关。

```bash
python -IB tools/whisper_bench.py --app "$APP" run --provider ascendvox --device npu \
  --cpu-threads 1 --deployment passthrough --plan "$PLAN" --manifest "$ORDER" \
  --model "$REG" --output "$OUT/standard"
python -IB tools/whisper_bench.py --app "$APP" run --provider ascendvox --device npu \
  --cpu-threads 1 --deployment passthrough --plan "$PLAN" --manifest "$ORDER" \
  --model "$REG" --accelerate-greedy graph --greedy-check-every 4 --output "$OUT/graph"
```

部署形态按实填写。仅适用于 FP16、单工作线程、单窗口、无时间戳、beam 1 和默认重复策略。每个录音的第一步属于预填充，最后一个文本词元后仍须预测结束标志。复核器从逐条词元数、上限和检查间隔还原步数，再核对图捕获、重放、常驻 KV 空间、预填充次数和缺失的结束标志。失败行计入交付统计，不能据此宣称完整吞吐。严格模式不允许回退到其他搜索。仅加 `--accelerate-greedy` 时 CPU 选择静态缓存，NPU 选择图。省略该选项沿用普通路径。

贪心与束搜索加速均可测试 `--language-mode auto`。要求已登记的每个语种均有不同的语言词元，四词元转写前缀中的其余位置相同。两臂都不接收清单中的语种提示。先由模型识别语种，再按预测语种解码。语言识别包含在完整耗时中，单独核对全部候选概率和预测结果，计步器只记录转写路径。请在冻结计划时明确 `--max-language-error-percent` 并分语种复核。固定语种和自动识别要用不同计划，不能混作同一配对的两臂。

先做双向对照，再按相同引用文本分别运行 `compare`。检查报告的 `candidate.binding.greedy` 和 `candidate.invocation.greedy`。首次捕获计入第一轮和端到端耗时。热订单倍数只用于分析稳态，不代表短任务的整段效率。普通客户 SDK 的上下文用法见 Python 接口说明。

## 独立测量 SDK 束搜索

为束宽 5 单独执行 `freeze --beam-size 5`，沿用相同的来源核查、原版转换物、语种、参考、数据划分与验收线。把上一节第一条命令中的计划换成新计划，输出写到新目录。用相同的新计划测量候选。

```bash
python -IB tools/whisper_bench.py --app "$APP" run --provider ascendvox --device npu \
  --cpu-threads 1 --deployment passthrough --plan "$BEAM_PLAN" --manifest "$ORDER" \
  --model "$REG" --accelerate-beam graph --output "$OUT/beam-graph"
```

严格试验只接受 2 至 16 路束宽、单条短录音、FP16、无采样且无自定义重复策略。可用 `--accelerate-beam static` 检查缓存，不能同时选择贪心选项。单独启动原版时使用同一束宽，保留双方未结束的请求。

其他候选路径可能在获胜文本后继续搜索。每条订单记录独立的 `beam_work`，从处理前后的累计值作差。复核器检查获胜词元数、搜索步数、缺失的结束标志和补齐数量，汇总逐条数据后再与 `binding.beam` 的捕获、回放、父路径变化、候选回传和物理缓存宽度对照。计数验证无法证明候选排名等价，仍须核对逐条结果、失败及质量。静音概率与对数概率的数值对照需在 SDK 中另做。

## 比较不同注册模型

同一部署条件下的微调、蒸馏、量化或版本升级参见[多模型离线质量验收](model-quality.md)。每个模型单独冻结计划并核对自己的注册快照和解码词表。硬件对照仍要求同一个模型。

## 用现有录音验证易混语种

可从两笔已完成的 AscendVox 自动语种订单中提取完整排名，给注册模型生成[独立语种标签配置](python-api.md)。仅适用于短录音、单窗口、无量化的本地 Python SDK。这个检查不会执行模型。普通转写的元数据、解码提示和文字保持原样。若需要判断新提示对识别质量的影响，须另建成对实验。

1. 分开发组和留出组。使用同一多语模型、设备类型、布局、计算精度、特征补齐和解码选项。冻结时两组均用 `--orders 1 --language-mode auto --require-text-verification`，提供逐条参考、分组单位与命名空间。留出组指定 `--exclude-clusters "$DEV" "$DEV_LABELS"`、`--max-language-error-percent` 和 `--max-error-percent`。两组均用普通 SDK 的离线 `run` 测量。
2. 每类至少八条互异的有效校准录音。每笔订单只用一个清单，保留完整录音、排名、词元与回执。其他语种不参与拟合，留出组内的所有语种均参与验收。开发组只用于拟合，开发组上的识别质量需要单独报告。
3. 使用含 NumPy 和已锁定的 tokenizers 的解释器，在实际测量构建或更新的完整验收包中运行。参数按计划目录、原始清单、参考文件、SDK 结果目录排列。

```bash
umask 077
python -IB tools/check_language_pair.py --registered "$REG" --pair zh yue \
  --training "$DEV" "$DEV_ORDER" "$DEV_LABELS" "$DEV_RUN" \
  --held-out "$TEST" "$TEST_ORDER" "$TEST_LABELS" "$TEST_RUN" \
  --output "$NEW_CHECK"
```

- 若测试计划还排除了其他组，逐一传入 `--prior PLAN REFERENCES`。补查未列入原计划的历史试验可重复传入 `--history PLAN REFERENCES`。每份历史都要提供原有的分组标注。命名空间或单位不同时，额外历史的分组交叉数为 `null`，无法由此证明分组独立。其余三类交叉仍会复核。重叠数量按留出组命中的录音计数，对计划内多个排除项逐份相加。
- 用 `--training-tools` 和 `--held-out-tools` 分别指定旧的 `tools/whisper_eval` 目录。只读取旧版工具摘要。模型身份、音频、文本和运行证据仍须通过当前的复核。
- `language-pair.json` 汇总校准和留出证据。请求编号、PCM、分组或规范化参考文本存在已知交叉，留出转写不完整或未通过词元复算，任一语种的正确率下降、识别误差超限、语言判断与交付的联合失败率超限，或整体正确条数未增加，均不生成配置。不可用、误判、未转写均保留在联合失败分母内。
- 通过时生成私有 `profile.json`。请保管此次给出的 `profile_sha256`，使用 SDK 的 `model.language_pair` 加载。不同计算库的求解结果可能有末位差异，请固定实际生成的文件。配置只反映给定材料。验证包未读取的历史、不同设备、不同语料、不同说话人和真实服务仍需单独核实。

退出 0 表示这组输入通过，退出 2 时可查看新目录中的失败报告。证据无效、校准条件不足或无法核对文件时直接拒绝并不生成配置。
