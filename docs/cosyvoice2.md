# CosyVoice 2 使用与迁移

本分支提供 CPU 参考路径与 Ascend 910B3 原生 PyTorch 推理路径。本地推理安装后可断网运行。已有服务可用时，可在业务端通过[标准库 HTTP 客户端](cosyvoice2-client.md)接收流式 PCM、保存 WAV 或逐段输入文字，业务端无需加载模型。模型结构限定在 CosyVoice 2 0.5B，新权重可用[统一入口](cosyvoice2-prepare.md)识别和准备，也可[一次完成模型分析、校准、实测和部署](cosyvoice2-optimize.md)，具体适配范围见[权重导入](cosyvoice2-import.md)。请只使用取得合法授权的声线及文本，妥善保护提示录音、声纹向量、生成物和模型。

尼日利亚和加纳团队可直接使用[英文试用指南](cosyvoice2-field-guide.en.md)。试用时，先核对[金额读法、当地英语和七个语种的试验集](cosyvoice2-west-africa.md)。其中包含可以独立运行的业务文案和公开测试语料。

## 先生成一条语音

在仓库外准备 Python 3.11 或 3.12 虚拟环境，以下为 x86_64 CPU 示例。昇腾部署请用 [ARM64 构建与启动](../deployment/cosyvoice2/README.md)，确保驱动、CANN 和 PyTorch 插件匹配。源码命令从本分支根目录运行。

```bash
python -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 PyYAML==6.0.3 safetensors==0.7.0 tokenizers==0.21.4 \
  onnxruntime==1.22.1 soundfile==0.13.1
export MODEL=/srv/models/CosyVoice2-0.5B WORK=/srv/tts
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
# 已有完整模型目录时跳过 fetch
python -I -B -S tools/cv2_fetch.py fetch --source auto --model-dir "$MODEL"
python -m sdk.cosyvoice2 inspect --model-dir "$MODEL" --analyze
```

官方快照的完整性、续传与镜像源见[下载说明](cosyvoice2-fetch.md)。在 `$WORK` 中放置授权的提示录音和 `voices.json`。使用清晰、自然、无背景音乐的 3 至 10 秒录音，提示文字与语音内容严格对应。文件名相对清单所在目录。注册时只读一次录音，前端在 CPU 提取并缓存说话人向量、分词、语音词元和声学特征。

```json
{"demo":{"prompt_text":"愿你今天一切顺利。","prompt_wav":"prompt.wav"}}
```

```bash
python -m sdk.cosyvoice2 speak --model-dir "$MODEL" --voices "$WORK/voices.json" \
  --device cpu --voice demo --text '今天我们一起去公园散步。' --seed 42 --output "$WORK/first.wav"
```

输出为新建的 24 kHz 单声道 PCM16 WAV。文件已存在时拒绝覆盖。使用昇腾时将设备改为 `--device npu:0`，编号是容器内可见的逻辑编号。请勿在同一设备上同时启动多个常驻模型，先确定可用内存和资源归属。服务建议复用常驻进程，冷启动包括验权重、初始化设备和首次算子编译。

同一组授权音色需要反复部署时，可以先在 CPU 上准备[模型绑定的声线包](cosyvoice2-voices.md)，再用 `--voice-pack` 加载。声线包包含可用于合成的个人语音特征，按照原始录音的授权范围和保留期限管理。

## 与原版 Python 接口对接

```python
import os
from pathlib import Path
from sdk import open_cosyvoice2
from sdk.cosyvoice2 import AutoModel, CosyVoice2

work = Path(os.environ["WORK"])
with open_cosyvoice2(os.environ["MODEL"], device="npu:0") as model:
    print(model.ref.model_id, model.plan.profile, model.plan.rejected)
    model.add_zero_shot_spk("愿你今天一切顺利。", work / "prompt.wav", "demo")
    for packet in model.inference_zero_shot(
        "你好，很高兴认识你。", "", "", zero_shot_spk_id="demo", stream=True, seed=42
    ):
        samples = packet["tts_speech"]  # CPU Float32 [1, T]，按原顺序交给播放器
        print(samples.shape[-1], model.sample_rate)
```

支持以下调用方式。接口返回生成器，必须迭代才会合成。提前退出时用 `contextlib.closing` 包裹生成器。使用 `model.synthesize(text, voice="demo", stream=True)` 可直接得到有序的单声道 PCM16LE 字节块。

| 场景 | 调用 | 语义 |
| --- | --- | --- |
| 零样本 | `inference_zero_shot(text, prompt_text, prompt_wav)` | LLM 与 Flow 都利用参考语音 |
| 跨语言 | `inference_cross_lingual(text, prompt_wav)` | LLM 不接收提示文字和参考语音词元，Flow 仍保留音色 |
| 指令与方言 | `inference_instruct2(text, "请用广东话表达。", prompt_wav)` | 默认补齐 `<\|endofprompt\|>` 分隔符。注册声线下仍可更换指令，效果需听测 |
| 已训练说话人 | `inference_sft(text, spk_id)` | 需本地说话人表中的 embedding，原版零样本目录默认没有 SFT 声线 |
| 声音转换 | `inference_vc(source_wav, prompt_wav)` | 源语音提供词元，目标音色由提示提供，跳过 Qwen2 |
| 双向流 | `inference_zero_shot(iter(["今天", "天气很好。"]), prompt_text, prompt_wav, stream=True)` | 增量文本按每 5 个文本词元和 15 个语音词元交织；输入单句有界 |
| 长文本 | 直接传入字符串 | 优先按标点和空格分段，每段最多 80 个 BPE 词元，依次生成，输出端顺序拼接 |

- `prompt_wav`、`source_wav` 可为本地音频、可读取文件对象或 16 kHz 单声道浮点张量。文件采样率为 16–192 kHz，时长为 0.1–30 秒。每段输出已在模型内部处理重叠区，客户端不要再做一轮交叉淡化。
- 对完整正文，可选 `text_language="auto"`、`"en"` 或 `"zh"` 控制数字、日期和金额读法。命令行用 `--text-language`。例如[西非客户服务](cosyvoice2-west-africa.md)中的带重音姓名和奈拉可用 `"en"` 一起处理。选项只作用于目标文字。
- `text_frontend=False` 关闭轻量文本规范化。中文和英文数字、日期、单位等由[内置规则](cosyvoice2-text.md)处理。中文、日文等的重要数字、缩写、姓名和读音歧义建议先人工核准。增量文本由调用者负责规范化，尽量在词边界分块，每句不超过 256 个文本词元。整句模式和增量模式生成结果可能不同。
- `speed` 支持 0.5–2.0 的非流式变速，流式固定 1。独立种子隔离并发请求的抽样状态。设备和精度不同，或者异步算子执行顺序不同，不能保证波形逐字节相同。
- `list_available_spks()` 列出本地声线。重名注册会失败。`save_spkinfo(path)` 仅新建文件，导出的张量具有音色信息，应按录音同级保护。使用默认路径导出后，重新加载模型时会重新计算身份。
- `load_jit=True`、`load_trt=True`、`load_vllm=True` 与不匹配的显式设备、精度或算子路径会被拒绝。默认 CPU FP32，NPU 默认 LLM BF16、Flow 和 HiFT FP32。图、KV 和模型实例各自绑定；独立创建 CosyVoice 2 客户端不会更改现有 Whisper 客户端的注册表。

### 客户读音和电话接入

可在服务启动或本地合成时提供[客户读音词典](cosyvoice2-pronunciation.md)，用于经客户确认的人名、地名和品牌读法。为同一工作负载校准或寻优时带上同一文件和摘要。服务原生输出 24 kHz，电话系统可通过[8 kHz 接口](cosyvoice2-telephony.md)获取 G.711 或 PCM 字节流。

## 性能与服务

[HTTP 接口](cosyvoice2-http.md)支持提交整段文本并分块读取音频。启动服务时可加 `--studio`，在 `/studio` 试听和下载 WAV。[增量接口](cosyvoice2-duplex.md)适合逐段接收文字的客户端。默认只绑定回环。业务网络请通过 TLS 和鉴权网关接入。离线 WAV 订单、并发实测、重放与质量验收见[评测说明](tts-evaluation.md)。

`--max-batch` 控制 Qwen2 一批最多多少条完整文本，`--batch-wait-ms` 控制等待上限。需配合相应的 HTTP 并发或离线工作线程。不同请求独立采样，增量文本独立解码。声学计算默认逐请求处理。默认批宽 1，默认 10 步 Flow，首块按提示对齐到训练块边界并留 3 个词元前瞻。`--first-hop` 和 `--flow-steps` 可做实验，改变这些值可能影响音质、延迟和稳定性。首包与最大稳定并发以实测为准。

客户套件可用 `bash start.sh --card 0 --reference ~/approved.wav --preset throughput` 试用八路服务。它使用融合 BF16 解码，声学图最多四路合批，首跳 22 个语音词元，四步求解。八路是服务同时接纳请求的上限，稳定并发需按实际录音、文本和播放缓冲验证。也可用[自动寻优](cosyvoice2-tuning.md)在现场比较。

### 随请求发送的参考音

在昇腾上，可通过 `CosyVoice2(..., device="npu:0", npu_prompts=True)` 在卡上运行官方语音分词器和 CAMPPlus 声纹编码器。声音转换的源语音也走设备分词路径。必须使用官方 `speech_tokenizer_v2.onnx`。已核准的自定义声纹编码器仍在 CPU 上运行。官方组合约 500 MiB 的 FP32 参数常驻，另需图缓存、运行时和临时张量空间。两个模块共享专用流，每份录音都重新计算。频谱由 CPU 提取。持久注册、导入导出声线包与预注册声线推理继续沿用原路径。

默认关闭。此参数不能与已保存的寻优方案一起传入。接近量化边界的语音词元可能因算术差异而改变，请先用现场录音对比试听。服务用法见[表单接口](cosyvoice2-http.md#原版表单接口)。

### 声学求解步数

默认十步余弦网格与上游相同。手动试用 `--flow-steps 6 --flow-schedule fitted` 可以用预先拟合的时刻减少求解次数。Python 参数为 `flow_steps=6, flow_schedule="fitted"`。拟合网格可选 4、5、6 步。语音内容、停顿和音色需要用目标文案和已授权提示复核。[西非样本复测要点](engineering-notes.md#cosyvoice-transactions)包含吞吐与语音差异。显式设置适用于文件、服务及 SDK。用自动选择计划启动时无需手动覆盖参数。

四步实验可指定 `--flow-steps 4 --flow-schedule multistep`，Python 参数为 `flow_steps=4, flow_schedule="multistep"`。每次只保留该片段上一步的引导速度。与十步结果的[声学差异复核](engineering-notes.md#cosyvoice-graphs)在小样本中平均低于原四步、高于原六步。系数基于官方权重，微调模型和其他声线需要另外复核。自动搜索不启用该选项。

两步实验可指定 `--flow-steps 2 --flow-schedule fsu-mid`，Python 参数为 `flow_steps=2, flow_schedule="fsu-mid"`。在初始噪声处只计算条件分支，第二次用中点的引导速度更新原始噪声。使用 `fsu` 时第二次计算接着第一步的结果继续推进。两者都会改变 Mel 和音色。昇腾图会为每个帧档位增加一次独立捕获，需留意驻留显存。详见[两步试验](engineering-notes.md#cosyvoice-graphs)。这两种配置需要显式指定，快速搜索不会自动启用。

### 在昇腾上试用计算图

先验证普通推理和基准，再单独测试固定形状计算图。下面给出一组可复现的试验参数。请依据业务到达率、声线、空闲显存和端到端验收结果选择实际容量。

```bash
python -B -m sdk.cosyvoice2 serve --model-dir "$MODEL" --voices "$WORK/voices.json" \
  --device npu:0 --profile graph --flow-graph-frames 256 512 \
  --max-batch 2 --concurrency 2 --warmup-requests "$WORK/warmup.jsonl"
```

- `--profile graph` 要求 BF16 或 FP16 的语言模型、融合算子、设备端 KV 写入和 NPUGraph。实例启动时捕获多档解码图并验证重放。普通请求与增量文本使用独立的图和缓存。显式图配置不可用时启动失败。
- 完整文本的解码图把当前位置和上一步的语音词元一起送入设备，按需在 512 和 4096 个位置之间切换。两档在初始化时各自占用一份连续缓存。官方 0.5B 模型使用 BF16 或 FP16 时，每个解码槽多用 6 MiB 设备内存，另用少量锁页主机内存。调大 `--max-batch` 前请保留相应空间。增量文本仍单独维护上下文。
- 在专用进程中可以尝试 `--npu-base-format`，让 torch_npu 使用基础张量格式。本机 910B3 的首句编译等待明显缩短，具体条件与样本见[冷启动复测](engineering-notes.md#cosyvoice-graphs)。先单独校验音质及速度。它改变整个进程的格式策略，默认关闭。Python 用户需要在任何 NPU 初始化之前调用一次 `sdk.cosyvoice2.use_npu_base_format("npu:0")`，已有模型的进程会拒绝。服务和调优命令必须使用相同设置。
- 设置 `--max-batch 2` 或更大时，可另加 `--continuous` 试用连续合批。对应 Python 参数是 `continuous=True`。某条完整文本结束后，下一条可以进入空闲位置，其他行保留解码历史和随机状态。仅空批首次组队会等待，加入的新请求仍需计算提示前缀。增量文本保留原有独立路径。不同的批内填充和舍入可能改变抽样结果和音频时长，请单独评测。可以在调优候选中启用，使用计划回放时不再传入显式的合批开关。
- 可以用 `model.execution_counts(reset=True)` 在两段独立负载之间读取并清空计数。连续模式的 `decode` 按 `prefill/本次新行数` 记录预填充次数，按 `replay/本次继续解码的行数` 记录重放步数。两者同时发生时还记录一次 `join/本次新行数/本次继续解码的行数`，统计订单和词元时不要重复累加。普通合批按实际请求数记录批次。一次请求可能含多段，不能用记录数代替订单完成数。
- `--prefill-graph-lengths 16 19 111 115` 捕获常用长度的单行 Qwen 预填充图，Python 参数为 `prefill_graph_lengths=(16, 19, 111, 115)`。最多 16 个严格递增的 3 至 512 之间的长度，含正文、实际指令或零样本提示、任务词元。可从单路 `trace` 的 `first_token.lengths` 读取，或用[快速寻优](cosyvoice2-tuning.md)。按精确长度匹配，未命中或同长度超过四行时直接按实长计算。启动时会验证真实分数和全部前缀缓存。仅适用于完整文本图路径。
- `--fast-decode` 只在 BF16 语言模型图的单词元迭代中启用旋转位置编码、分组查询注意力与残差归一化融合。Python 参数为 `fast_decode=True`。舍入差异可能改变固定种子下的采样、字音和时长，默认关闭。
- `--hift-graph-frames 76 108 208` 捕获 FP32 声码器图，Python 参数为 `hift_graph_frames=(76, 108, 208)`。此处填声码器实际收到的长度，含上一包的 8 帧重叠，最多四个严格递增的 9 至 512 帧长度。首包长度随参考音频和首跳改变。解码图不会为声码器补零。精确命中时 `execution_counts()["hift"]` 记录 `graph/帧数/实际批宽`，其他长度及批宽按实际输入执行。捕获单行和指定声学批宽，跳过总量大于 1024 帧的组合。
- `--flow-graph-frames 256 512` 将声学求解按总 Mel 帧数放入最小可容纳档位，长度包括参考提示。超出上限的前缀按真实长度在 FP32 路径求解，由 SDK 的 `trace` 回调报告。最多设 6 个 32 至 2048 的整数。语音词元对应两帧，每档可容纳的词元数须严格递增。例如 32 和 33 均只容纳 16 个词元，不能同时设定。
- 设置了声学档位后，`--flow-batch-size` 允许 1、2、4、8。单请求使用宽度 1。启用 BF16 融合解码、FP16 声学图及四路声学合批时，两条任务走宽度 2，三至四条走宽度 4。其他配置有两条以上可合并的任务时使用指定宽度。不同文本和音色分别构造提示和有效区域。非因果声码器只合并真实长度相同的片段，并保留各自的重叠状态。此项独立于语言模型批宽。单独的 `--flow-graph-precision fp16` 采用融合推理注意力，求解器累加仍为 FP32。两项均需复核精度、音质、冷启动和长句回退。
- 结合 `--flow-graph-frames` 可试用 `--flow-encoder-graph`，让 FP32 声学编码器也按帧档位捕获和合批。Python 参数是 `flow_encoder_graph=True`。末块补零与中间块前瞻分别对待。超出最大档位时仍按实际长度执行原始声学路径。矩阵化卷积与不同批宽会改变舍入，需复测音质。
- 把 1 至 64 条代表性 JSON 请求按行写入 `warmup.jsonl`，格式同 `POST /v1/tts`。声线需已注册。模型预热会生成完整音频并立即丢弃，成功后才开始监听。未配置时跳过。Python 可调用 `model.warmup(requests, workers=2)`。
- [自动寻优](cosyvoice2-tuning.md)依照实测数据和质量门限筛选配置。[W8A8 验证方法](engineering-notes.md#cosyvoice-quantization)与[前导静音取舍](engineering-notes.md#cosyvoice-onset)均默认关闭。若开启静音裁剪，请在弱音、气声、耳语及多种音量下复测首字和首个有效声音。

部署前核对[当前版本验证范围](evidence.md)。本实现尚未通过生产容量、长时间稳定性、全语种盲听或通用微调模型验收。
