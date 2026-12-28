# CosyVoice 2 从本地权重到可重放的选择

`tools/cv2_optimize.py` 接受已核验来源的本地输入，在同一工作负载上准备模型、声线和可选的 W8A8 校准表，再依次加载候选并计算选择。结果只能在匹配的运行时使用。语音授权、留出集质量验收和上线负载测试仍要独立完成。

## 在安装包里直接选型并启动

空闲昇腾卡上，从解压后的套件目录运行。下例使用经过授权的单个参考音、现有本地模型和八条尼日利亚与加纳英语业务句。也可打开 `START.html`，选择“本卡实测”。

```bash
bash start.sh --backend native --model "$HOME/cv2-model" --reference "$HOME/approved.wav" \
  --card 0 --tune-for west-africa --tune-workers 4 --once
```

- 使用音色库时，把 `--reference` 换成 `--voices DIR --voice NAME`。预计算音色包还要提供 `--voice-pack-sha256`。使用自带训练音色的完整模型时指定 `--model-speaker NAME`。
- 也可以把 `west-africa` 替换为一份 1–64 条的 JSONL。每条选择已注册音色，设置整数种子和 `"stream":true`。单个参考音默认注册为 `demo`。并发数不能超过请求数。昇腾默认最多四路，CPU 参考模式默认一路。
- 昇腾快速选型使用 BF16、一轮预热、两轮实测和 120 ms 起播门槛，包含近似候选。需要同时校准并比较 W8A8 时加 `--tune-int8`。请用实际语料验证业务质量。这里测量完整文本输入后的流式音频，不代表边输入边播放或公网时延。
- 首次运行生成 `STATE/search-*/optimized` 并从该目录加载通过筛选的方案。加 `--once` 保存首句后退出。没有候选通过时不启动服务，查看目录内的 `tuning.json`。成功后保留模型、设备和后端，用打印的 `--optimization DIR --optimization-sha256 DIGEST` 替换音色和寻优选项即可重启。如有词典需带上同一词典和摘要，Docker 使用方案目录内的副本。SFT 重放的首句用 `--first-request` 指定对应的训练音色和 `sft` 模式。
- 离线选型、微调增量、派生文件和自定候选请用下文的完整命令。

## 准备

1. 在 Linux 上使用[完整运行包](../deployment/cosyvoice2/)或安装了[推理依赖](cosyvoice2.md)的源码环境。模型与任务工作目录分开，均在代码之外。只使用获准的模型、录音、文本和设备。
2. 按[权重识别](cosyvoice2-prepare.md)检查来源。直接使用完整 SDK 模型时 `--source` 指向该目录。可额外提供 `--input-id` 固定已核对的模型身份。自定义前端需要显式指定两个受信摘要。新模型的全部组件均在 CPU 重新装载，统计参数、类型及结构。
3. 按[声线说明](cosyvoice2-voices.md)准备 `voices.json` 及其相对路径录音，或已有的 `voices.safetensors` 及独立摘要。使用内置 SFT 表时可省略两者。特征包需要与本次**输出模型**匹配。不要把底模的特征包直接用于新导入的模型。
4. 按[寻优请求格式](cosyvoice2-tuning.md)准备 `requests.jsonl`。每条显式填写 `voice`、`text`、整数 `seed` 和布尔 `stream`，按模式补充指令等字段。所有请求的 `stream` 相同。在线与离线使用不同目录、不同计划。至少准备与并发数相等的请求。留出另外一批文本用于验收。
5. 使用独立、可写且有足够空间的私有工作目录。目标路径必须不存在。模型、声线与可复现选型的摘要应通过受信渠道保管。

## 校准与实测

以下用一次执行覆盖声线预处理、BF16 昇腾目标的校准和选型。在代码根目录运行。装配后的代码包可从 `app` 目录运行相同命令，也可以用 `bash deploy.sh local optimize` 替换命令开头的 `python -B tools/cv2_optimize.py`，其余文件使用绝对路径。

```bash
umask 077
export WORK=/srv/tts MODEL=/srv/models/CosyVoice2-0.5B
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -B tools/cv2_optimize.py --source "$MODEL" \
  --voices "$WORK/input/voices.json" --requests "$WORK/input/requests.jsonl" \
  --device npu:0 --precision bf16 --npu-base-format \
  --workers 2 --warmup 1 --repeat 3 --quick --allow-approximate \
  --fit-w8a8 bf16 --fit-steps 8 --output "$WORK/online"
```

- `--quick` 复用基准预热观测到的声学和声码器帧长，低精度昇腾候选最多八组。对于允许近似的 BF16 负载，至少四个工作线程时会在有合适声学图档位的情况下加入融合解码与四路声学合批。允许近似时尝试与实际提示长度匹配的六步 fitted 和四步 multistep，流式首跳为 22 个语音词元。需要完整搜索时去掉该选项。见[候选范围](cosyvoice2-tuning.md)。
- 准备声线时选 `--voices` 或 `--voice-pack FILE --voice-pack-sha256 DIGEST`。先核对所有订单的声线与模式。整份订单只解析一次。校准与寻优使用同一份分段、指令、提示和种子。
- 校准使用 CPU FP32 的 Qwen 激活样本，逐投影比较平滑参数，`--fit-steps` 控制每段最多观测的解码输入数，范围 0 到 256，0 只采预填充。复用已有表时改用 `--calibration FILE --calibration-sha256 DIGEST`。校准身份覆盖语言模型中实际重排的投影权重、精度、模型和增益内容。保留的校准文件不含原始录音或文本。
- 已使用标准解码图的昇腾 BF16 或 FP16 部署可在 `--quick` 后加 `--graph-reference`，使用单路解码图配十步 FP32 声学求解做对照。请读回 `tuning.json` 的 `target.baseline`，分别对照相同基准的语音。
- 昇腾 BF16 或 FP16 的校准量化需 `--allow-approximate`，其余默认值见[候选与检查规则](cosyvoice2-tuning.md)。若只希望比较 W8A8 与基准，可传入 `--candidates "$WORK/input/options.json"`，内容为 `[{"w8a8":true}]`。如需只测默认浮点配置，省略校准及允许近似的开关。
- CPU 可以用 `--device cpu --precision fp32`，去掉 `--npu-base-format`。保留 `--fit-w8a8 bf16` 时会在结果目录准备供以后使用的校准表，CPU 只实测浮点路径。CPU 计划不能部署到昇腾。若只有一个工作线程和一个基准，选中它仅表明本次基准通过。
- 有独立训练基座时，`--source` 改为[支持的派生输入](cosyvoice2-prepare.md)，同时提供 `--model-dir "$MODEL" --base-id "$BASE_ID" --input-id "$SOURCE_ID"`，单组件按需增加 `--component`。导入[缺少偏置的三个 GGUF](cosyvoice2-gguf.md#缺偏置的三个版本)时需显式指定 `--gguf-base-bias`，来源格式会记录补齐方式。仅在许可允许且输入支持时加 `--include-speakers`。导入后的模型位于结果目录下的 `model`。本轮不能覆盖旧权重。

### 输出与拒绝

测量时打印每个候选的汇总，最后一行给出整体状态和 `sha256`。这是 `optimization.json` 的文件摘要。若退出码为 0，`status` 为 `selected`。退出码 1 表示没有合格选择，保留报告与诊断但拒绝加载。退出码 2 表示选项、输入、运行环境或处理阶段异常。若进程被强制终止，检查私有输出父目录中的本任务临时文件。

| 文件 | 内容 |
| --- | --- |
| `optimization.json` | 来源与模型身份、参数分析、测量目标、文件摘要、选择和总耗时 |
| `tuning.json` | 候选约束、完成与失败、分阶段计数、性能和质量代理指标 |
| `voices.safetensors` | 可选。按原始录音同等级保护 |
| `calibration.safetensors` | 可选。校准增益与来源摘要 |
| `model/` | 只在导入派生输入时创建 |

结果目录经同一文件系统上的原子改名发布，禁止覆盖其他结果。目录必须整体私有保存。模型直接输入时不会复制到结果目录。回放只读取固定文件名。按受信的最外层摘要核对计划、声线包、校准表与调用者提供的模型，另行重新判定胜者，拒绝未经授权的参数覆盖。模型、声线或设备身份以及依赖、代码、CPU 可见核数、线程或格式配置变动后应重新测量。

## 回放

独立核对并保存成功报告的 `sha256` 到 `OPT_SHA256`。完整 SDK 目录仍显式指定原模型；派生导入时令 `MODEL="$WORK/online/model"`。保持设备、精度和进程设置与寻优时相同。不要再传声线、校准、调优计划或引擎覆盖参数。调整入站并发和队列后要重新检查服务。

```bash
python -B -m sdk.cosyvoice2 serve --model-dir "$MODEL" --device npu:0 \
  --precision bf16 --npu-base-format --optimization "$WORK/online" \
  --optimization-sha256 "$OPT_SHA256" --token-file "$WORK/secrets/token" \
  --host 127.0.0.1 --concurrency 2
```

`speak` 和 `batch` 同样支持这两个选项。Python 使用独立新进程，基础格式设置只在测量时启用过该开关的情况下调用。

```python
from sdk import open_cosyvoice2
from sdk.cosyvoice2 import use_npu_base_format

use_npu_base_format("npu:0")
with open_cosyvoice2(model_dir, device="npu:0", precision="bf16",
                     optimization=directory, optimization_sha256=trusted_sha256) as engine:
    for packet in engine.synthesize(text, voice=voice_name, seed=1111, stream=True):
        consume_pcm16le(packet)
```

## 同镜像测量和启动

[Docker 启动脚本](../deployment/cosyvoice2/README.md)为完整 SDK 模型提供相同入口。用测量时的镜像和设备启动，避免宿主环境与镜像不同导致计划失效。只在确认可用的独立卡上执行。下例物理卡号 0，模型内逻辑设备 `npu:0`。

```bash
mkdir -m 700 "$WORK/trial"
bash deploy.sh optimize "$MODEL" "$WORK/input" "$WORK/trial" 0 -- \
  --precision bf16 --npu-base-format --workers 2 --warmup 1 --repeat 3 \
  --allow-approximate --fit-w8a8 bf16
```

输入目录固定读取 `requests.jsonl`、可选的 `voices.json` 或 `voices.safetensors`，若使用后者须传 `--voice-pack-sha256`。存在 `options.json` 时以它指定额外候选。若用已有校准，传 `--calibration-sha256`，输入文件名固定为 `calibration.safetensors`。输出父目录归当前用户、权限 0700、完全空，且与输入、模型和包目录隔离。测量容器不开放端口，禁用网络，不挂载服务令牌。仅指定的输出挂载可写。运行包构建或基础镜像拉取仍应在部署前单独完成。

独立审核测量结果和质量后，用本次 `sha256` 启动，第二个路径指向新生成的 `optimized` 子目录。

```bash
bash deploy.sh up "$MODEL" "$WORK/trial/optimized" "$WORK/secrets/token" 0 8000 -- \
  --precision bf16 --npu-base-format --optimization-sha256 "$OPT_SHA256" --concurrency 2
```

两个批准字段始终为 `false`。性能选择只支持本次工作负载中的候选排序。上线还需要[独立质量验收](cosyvoice2-accept.md)、[听审](cosyvoice2-listening.md)、[同镜像容量与长稳测试](cosyvoice2-capacity.md)以及旧版本回滚验证。

## 保持自定义读法一致

提供[客户词典](cosyvoice2-pronunciation.md)时，给 `cv2_optimize.py` 加上 `--lexicon "$WORK/lexicon.json" --lexicon-sha256 "$LEXICON_SHA256"`。独立的校准、寻优及 SDK 命令也支持这组参数。优化器将完整目标文本按相同词典处理。它不修改提示或指令，也不把词典明文自动复制进优化目录。优化目标包含词典的文件摘要，复用时必须提供相同版本。需要换词典时重新测量相应的工作负载。

容器的 `deploy.sh optimize` 和 `deploy.sh up` 仅需附加 `--lexicon-sha256 "$LEXICON_SHA256"`。两次命令均从各自挂载的声线目录读取 `lexicon.json`。若 `up` 挂载优化结果目录，可在确认收据后将自己的词典作为同级额外文件一并部署。
