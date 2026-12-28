# CosyVoice 2 原生单请求对照

[研究工具](../tools/cv2_reference.py)用同一份模型、音色清单和请求分别运行上游 PyTorch 或 AscendVox。它测量本地接口调用到可播放 PCM 的时间，适合在自有 CUDA 机器建立原版基线，在昇腾执行候选，也可先在 CPU 核对流程。一次只用一个设备、一个模型实例和一个调用者。结果不能用于推算整卡并发。

## 准备可复核的输入

1. 在私有目录准备[上游版本与 CPU 依赖](engineering-notes.md#cosyvoice-parity)列出的 CosyVoice `06becc8` 和 Matcha-TTS `dd9105b`。用干净只读副本，包目录内的字节码、软链接及源码变化都会导致摘要核对失败。GPU 侧换用匹配 CUDA 的 PyTorch、torchaudio 和 onnxruntime-gpu，核对已注册的 ONNX 执行提供程序。工具只使用本地输入，不尝试下载。建议 Linux、Python 3.11 或 3.12。
2. 两端都准备[官方模型](cosyvoice2-fetch.md) `FunAudioLLM/CosyVoice2-0.5B@eec1ae6c79877dbd9379285cf8789c9e0879293d`。工具只接受该身份，运行后再做完整性复核。不要在模型目录另存说话人表。上游端先按固定推理结构实例化原始类，再通过 `CosyVoice2Model.load` 严格载入三个完整检查点。Qwen2 按本地 BlankEN 配置建网，加载时使用完整 LLM 权重，不需要训练用初始权重。此路径不执行模型 YAML、训练管道、示例脚本或远程代码。
3. 准备 SDK 的 `voices.json`，每个条目使用 `prompt_wav` 和 `prompt_text`。只用已授权的真实录音，路径位于清单所在目录之内，建议单声道 16 kHz 或以上、0.1 至 30 秒。先完成提示词规范化，要求注册时文本不再变化。两端都只注册一次，计时期间按音色名读取缓存。
4. 目标文本另放 JSONL。每行给出 `text`、`voice`、固定的整数 `seed` 和布尔 `stream`，整份文件采用同一种输出模式。可用 `zero_shot` 和 `cross_lingual`。每句预先处理数字、标点、缩写等，最长 80 个 Qwen 词元，关闭自动规范化，避免两端分段不同。流式固定 1 倍速。原版此提交在注册音色路径下会保留提示词，`instruct2` 指令可能未生效，因此不纳入该对照。
5. 保留相同请求顺序。工具对规范 JSON、提示音原始字节、音色映射、提示文本、实际提示文本词元、提示语音词元和目标文本词元建立摘要。摘要不同会拒绝计算比值。连续特征、音色向量和模型输出应另外做[数值对照](engineering-notes.md#cosyvoice-parity)与[质量评测](tts-evaluation.md)。即使种子相同，CUDA 侧原始采样、上游全局随机流和 AscendVox 的分请求生成器仍可能产生不同音频。

## 执行

以下命令在源码根目录运行。模型、源码副本、音色、工作负载和报告均放在仓库外。两台机器分别使用当地的路径，且在比对前把基线报告放入受控的评测目录。

```sh
python -I -B -S tests/test_cv2_reference.py

# 原生 CUDA，复用同一实例，保留上游默认行为
python -I -B tools/cv2_reference.py "$WORK/online.jsonl" \
    --engine upstream --device cuda --precision fp32 --upstream "$COSYVOICE" \
    --model-dir "$MODEL" --voices "$WORK/voices.json" --buffer-ms 120 \
    --warmup 4 --repeat 5 --output "$WORK/cuda-native.json"

# 上游控制组，每次从 25 个词元的初始步长开始
python -I -B tools/cv2_reference.py "$WORK/online.jsonl" \
    --engine upstream --device cuda --precision fp32 --upstream "$COSYVOICE" \
    --model-dir "$MODEL" --voices "$WORK/voices.json" --buffer-ms 120 \
    --warmup 4 --repeat 5 --reset-hop --output "$WORK/cuda-reset.json"

# 单卡原生昇腾，同精度单请求
python -I -B tools/cv2_reference.py "$WORK/online.jsonl" \
    --engine ascendvox --device npu:0 --precision fp32 --profile eager \
    --model-dir "$MODEL" --voices "$WORK/voices.json" --buffer-ms 120 \
    --warmup 4 --repeat 5 --compare "$WORK/cuda-reset.json" \
    --output "$WORK/npu-eager.json"
```

- 离线对照把两端工作负载改为每行 `stream=false` 的单独文件，换新报告名，去掉 `--reset-hop`。报告包含单调用完整合成、PCM 转换与消费开销。批量订单的排序、批处理和落盘需另测。
- CPU 冒烟时两端都用 `--device cpu --precision fp32`，保留上游端的 `--upstream`，AscendVox 用默认的 `eager`。默认两个计算线程、一个算子间线程，可用 `--threads` 调整。记录实际资源配额，避免在同一设备上同时跑两组。
- CUDA 可另测 `--precision fp16`，保留官方语言模型和 Flow 的自动混合精度，HiFT 为 FP32。工具关闭 CUDA TF32。昇腾可另测 `--precision bf16 --profile graph --flow-graph-frames 256 512`，可选 `--flow-graph-precision fp16`。超出图长的 Flow 仍走动态 FP32。不同策略应分别列出，不能仅因精度标签相同就推断所有算子等精度。显式指定设备缺失或任一网络的参数设备不符会失败。
- 使用 `--audio-dir` 另做一轮质量留样。按请求顺序生成私有的 `000000.wav` 等文件，报告的 `items[].seams` 保存真实输出块之间的零基采样点偏移。写文件在请求计时结束后进行，会影响后续请求的发出时间。性能轮保持两端都不留样。
- `--hourly-cost` 输入同一币种、同一计费范围的整套环境每小时成本。每合成小时成本用该值除以实际音频秒数与墙钟秒数之比。另核对完成请求数、去头尾吞吐及音频时长，避免把变慢的语速、漏读或冗长停顿误作加速。

## 读报告

上游[流式代码](https://github.com/FunAudioLLM/CosyVoice/blob/06becc8476ae40d1cb9afe8143e7311e650a301c/cosyvoice/cli/model.py)在同一个实例上递增 `self.token_hop_len`，未在下次请求开头复位。预热也会改变步长。上游还复用 CUDA 流上下文、全局采样器以及共享的会话字典。工具限制串行执行，保留原来的 LLM 子线程、流式轮询、同步与缓存清理。默认上游测量保留跨请求步长变化，`--reset-hop` 只改请求开始时的步长。两组结果必须分开标明。

例如提示音有 87 个语音词元，初始步长 25 时需等到 25 + 13 + 3 个词元才有中间块，初始步长 50 时要等到 50 + 13 + 3 个。若在此之前结束，流式也只会输出一个完整音频块。报告按实际请求记录 `initial_hop` 和拼接点，初始步长不同会拒绝计算比值。

| 字段 | 解释 |
| --- | --- |
| `deployment` | 设备型号取自运行时。记录后端、版本、精度、采样设备、已注册的语音分词提供程序、加载和注册耗时。加载从工作进程导入框架前开始，含模型摘要核对。注册耗时包含清单读取与请求预检 |
| `conditions` | 语料、音色与词元摘要、模型身份、预热次数、重复次数、播放条件、是否保留 WAV 等。两端须一致，另核对计算线程数 |
| `warmup` | 依次取前若干条请求作为预热，超过语料大小则循环。预热与正式结果分列。设为 0 表示测首次用户请求，仍已完成加载和注册 |
| `results` | 正式调用的 [PCM 播放模拟](tts-evaluation.md)、整段吞吐、逐窗完成情况和可选成本。每条调用从已注册音色的推理入口计时，含目标分词、采样、LLM、Flow、HiFT、取回 24 kHz PCM16LE、生成器结束与设备排空。墙钟从第一条计时开始到最后一条结束，包含请求间的空隙 |
| `planned`、`attempted`、`failed`、`unsubmitted` | 正式计划数、已发起数、已发起中的失败数、未提交数。预热失败或请求失败时停止，避免复用上游未清干净的缓存。未发起的请求不会伪造时延 |
| `complete` | 预热、正式请求、最终模型复核和工作进程退出均成功才为真。请求的 `--timeout` 默认 180 秒，各初始化阶段的 `--startup-timeout` 默认 600 秒，超时只结束本次启动的工作进程。上游 LLM 子线程异常可能导致主线程一直等待，因此由独立进程监督 |
| `comparison` | 仅对两份条件相同、均已完整完成的 `cv2-native-v1` 报告计算。倍数为候选除以基线，差值为候选减基线。若有全程低能量响应则不比较首个达阈窗口的播放时延。比值不证明质量或设备来源，报告没有外部签名 |
| `quality_approved` | 始终为假。性能轮不授予质量通过结论 |

TTFA 以达到设定播放缓冲为准，短片段可在 EOF 起播。另看首个 20 ms RMS 达阈窗口的实际播放时间、全程低能量率、欠载次数与累计时长。无欠载并不能说明首包足够快，只有一包的响应也不会发生中途欠载。报告只保留汇总、逐请求时序、拼接偏移和摘要，不记录提示、请求文本、文件路径、音色向量或底层异常原文。

退出码 0 表示本次测量完成并且指定的对照可计算，1 表示测量未完成，2 表示参数、输出或基线有问题。HTTP 的 `tts-http-v2`、文件订单以及本工具的报告不可直接混算。原版单请求基线之外，TensorRT、vLLM 及其他服务后端须另行固定版本和模型，通过同一[HTTP 回放工具](../benchmarks/tts.py)测量并发、可靠性和网络开销，避免将协议差异误算为硬件收益。

## CPU 流程复核

2026-12-26 在共享 x86-64 CPU 上顺序执行，Python 3.12.14，PyTorch 2.7.1+cpu，onnxruntime 1.22.1，上游 transformers 4.51.3。两端使用上述官方模型和示例提示，注册后得到 87 个语音词元。每种模式各一条中文输入，每端每条执行一次，FP32、2 个计算线程、种子 1111、预热 0 次、120 ms 播放缓冲。上游流式显式使用 `--reset-hop`，AscendVox 使用 `eager`。流式留样并核对 WAV，非流式不落盘。流式目标句含标点 15 个字符，非流式 7 个字符。

| 模式与后端 | 完成 / 失败 | 音频秒数 | 首包可播放秒数 | 欠载次数 / 秒数 | 总耗时秒数 | 音频秒 / 墙钟秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 流式上游 | 1 / 0 | 3.68 | 62.615 | 2 / 59.452 | 125.428 | 0.0293 |
| 流式 AscendVox | 1 / 0 | 3.68 | 72.659 | 2 / 50.568 | 126.590 | 0.0291 |
| 非流式上游 | 1 / 0 | 1.60 | 32.539 | 0 / 0 | 32.542 | 0.0492 |
| 非流式 AscendVox | 1 / 0 | 1.60 | 35.336 | 0 / 0 | 35.339 | 0.0453 |

两份流式输出都包含三包，拼接点在第 32640 和 80640 个采样点。用 `evaluation.tts_quality.waveform` 独立复核 WAV 后，两端的首个达阈窗口均在 440 ms，极值采样占比均为零，最大接缝跃变分别为 0.02646 和 0.03024。非流式为一包。两组对照都通过输入身份、计时条件和完成数检查。

另一次含预热的流式试验在产出音频后出现工作进程退出异常，整轮排除。为给框架留出释放资源的时间，正常退出的等待上限由 5 秒改为 30 秒，再以表中条件复跑。16 项无模型测试在隔离标准库及带推理依赖的环境中通过。上述样本仅验证测量流程。共享 CPU 的资源波动很大，且每种模式只有一个样本。CUDA 和昇腾的同条件对照、长期容量、独立 ASR 回读及盲听尚未通过本工具验证。
