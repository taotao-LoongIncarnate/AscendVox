# 用 AscendVox 迁移 faster-whisper 调用

这条 Python 路径使用已注册权重和常驻模型，面向本地文件、长录音以及分块送入的 PCM。它和整卡服务的 C288、B2 原生执行路径分别测试。历史并发和倍实时不能套用到这里。

## 从一个文件开始

在独立环境中使用装配后运行包的 `app` 目录。先检查导入位置，避免与原版同名包混用。模型、录音、注册库和结果目录都放在应用目录之外。

```bash
export PYTHONPATH="$RELEASE/app"
export WHISPER_REGISTRY="$WORK/models"
python -B -c 'import faster_whisper as fw; print(fw.__file__, fw.__version__)'
```

```python
from faster_whisper import WhisperModel

with WhisperModel("/data/export", device="cpu", cpu_threads=1) as model:
    print(model.model_id, model.device, model.supported_languages)
    rows, info = model.transcribe(
        "/data/input.wav",
        language="en", beam_size=1, temperature=0.,
        vad_filter=True, word_timestamps=True,
        condition_on_previous_text=False,
    )
    print(info.language, info.duration, info.duration_after_vad)
    for row in rows:
        print(row.start, row.end, row.language, row.text)
        for word in row.words:
            print(word.start, word.end, word.probability, word.word)
```

`rows` 是延迟迭代器。请在模型关闭前消费它，并把异常处理和计时范围覆盖到最后一行。显式 `device="cpu"` 适合本地功能诊断，使用昇腾时按部署说明指定设备。切换模型请新建实例。可传注册目录并设置 `expected_id` 锁定先前打印的完整模型 ID。

Python 默认 `device="auto"`。注册路径的命令行可显式传 `--device auto`，原有默认目标仍为 910B3。自动选择检查 PyTorch 昇腾扩展、可见设备数和实际型号。无昇腾环境时使用 CPU，可从 `model.device_reason` 或命令行标准错误读取理由。已映射设备但缺少依赖、驱动不可用、机型不符或有多张可见卡时会报错。请为每个进程只映射一张卡。

`python app/asr.py doctor --resources` 可查看来自 CPU 亲和性、cgroup v2 和指令集的资源信息。`inspect`、静态检查和此命令仅提供候选设备提示，实机请另用 `doctor --npu`。CPU 默认线程数按亲和性和可见配额向下取整，最少 1，最多 4。显式指定 `cpu_threads` 优先，其次为 `ASCENDVOX_CPU_THREADS`。资源限制、软件栈、应用代码或已记录的 NPU 容量与驱动信息变化后需重新实测选择和校准。

命令行使用同一解码器，`--run` 应指向尚不存在的新目录。

```bash
python -B "$RELEASE/app/asr.py" transcribe \
  --source "$EXPORT" --registry "$WHISPER_REGISTRY" --audio "$WAV" \
  --device cpu --run "$WORK/result-001" --language en --word-timestamps \
  --beam-size 1 --no-context --batch-size 4 --temperature 0
```

### 导出可播放字幕

```bash
python -B "$RELEASE/app/asr.py" transcribe \
  --registered "$MODEL" --audio "$WAV" --device cpu --cpu-threads 1 \
  --run "$WORK/captions-001" --language en --timestamp-mode tokens \
  --word-timestamps --beam-size 1 --no-context --subtitles both
```

运行目录始终保留成功转写生成的 `transcript.json`。指定 `--subtitles srt`、`vtt` 或 `both` 时，还会写入 UTF-8 的 `transcript.srt`、`transcript.vtt` 或两者。每个转写段生成一个字幕条目，时间沿用原始音频的时钟，四舍六入五成双到毫秒，段号从 1 开始。静音结果不生成条目。正文会合并空白并转义尖括号和 &，防止误解析字幕格式。换行和原始空白可查看 JSON。如果起止时间无效、互相重叠或舍入后不能区分，字幕导出会报错并保留已生成的 JSON。

分段受 `--timestamp-mode`、`--clip-timestamps`、`--chunk-length` 和 VAD 控制。`--vad-threshold`、`--vad-neg-threshold`、`--min-speech-ms` 与 `--max-speech-seconds` 可以细调检测器。开启词对齐时可给 `--prepend-punctuations` 和 `--append-punctuations` 指定附着到后词或前词的标点。多个独立窗口需要重复提示时请一起使用 `--no-context --repeat-initial-prompt --initial-prompt "术语表"`。

命令行先把逐段输出写入运行目录中的临时文件。转写结束后发布完整 JSON，校验所有字幕后再发布字幕文件，关闭写入后才输出成功摘要。若解码失败，未完成的 JSON 不会发布。若字幕时钟无效，已完成的 JSON 仍可用于排查。已有同名文件不会覆盖。长录音应预留 JSON、字幕及临时文件的磁盘空间。此命令的输入侧仍采用完整录音模式。

### 单独导出简体或繁体字幕

中文、粤语转写可以在识别完成后选择显示字形。原始转写、模型词元、词级对齐和评测输入保持不变。没有指定字形时沿用原文。镜像已包含 `opencc-python-reimplemented==0.1.7`。在已有 Python 环境中使用字形转换时需安装同一版本，避免和其他同名 `opencc` 模块混装。

```bash
python -B "$RELEASE/app/asr.py" render \
  --transcript "$WORK/captions-001/transcript.json" --variant zh-Hans \
  --run "$WORK/display-001" --subtitles both
```

`--variant` 可以取 `original`、`zh-Hans` 或 `zh-Hant`。先读取每段语言，没有时才用文件语言。只有 `zh` 和 `yue` 片段会转换。不同语言在同一段内混用时，请人工复核专名、异体字及一对多映射。转换可能改变字数，因此 `display.json` 只记录段级时间、展示文本、原文件摘要和转换记录。另有 `display.txt` 和所选字幕文件。使用应用目录外的新目录，每份结果独立保存。

长录音按段读取原始 JSON，在输出目录的父目录暂存字幕数据。总文件可以超过 32 MiB，每一段和其余单个顶层字段分别限制在 32 MiB 以内。请给临时文件和最终字幕预留空间。完成时再次核验输入摘要，最后写出 `display.json`。输入损坏、中途改变或转换失败时，不能把缺少此文件的目录当作完整结果。

```python
from faster_whisper.ascend import display_segments

rows = list(segments)  # 保存原始结果，避免重复消费生成器
captions = list(display_segments(rows, language=info.language, variant="zh-Hant"))
```

### CPU 精度复核

命令行使用 `--device cpu --compute-type float32 --cpu-threads 1`，Python 使用 `WhisperModel(path, device="cpu", compute_type="float32", cpu_threads=1)`，可将注册快照的 FP16 数值精确扩展为 FP32 做完整前向。适合核对精度敏感的样本和原版的 CPU FP32 运行。来源权重注册时已经发生的舍入无法恢复，模型 ID 仍绑定原快照。加宽后的活参数逐段回读，比较时保留完整 FP32 精度。此选项的计算图和运行键独立，关闭 FP16 解码器的额外缓存，不允许配合 INT8 校准使用。参数驻留内存约为 FP16 的两倍。默认精度不变。

在单张 910B3 上可显式使用 `--device 910B3 --compute-type float32` 或 `WhisperModel(path, device="npu", compute_type="float32")` 诊断计算精度。仅限 eager，拒绝自动选设备或混用 INT8 校准。加载回执记录 FP32 参数类型，运行元数据的 `npu_hf32` 记录 matmul 和 conv 的 HF32 开关。SDK 不改进程全局设置。若需关闭这两个开关，请使用[独立评测进程](whisper-bench.md)。FP32 指张量计算类型，不保证所有底层算子逐位符合 IEEE 舍入，也不能恢复注册前已损失的低位。

### 模型输入

- 可使用本地合并后的 Hugging Face safetensors、受限的 PyTorch ZIP 权重、支持的 CTranslate2 Whisper 导出、带匹配元数据的 whisper.cpp GGML 或完整注册目录。[模型导入说明](whisper-import.md)列出所需的配套文件及独立 LoRA 合并方式。量化导入和量化运行分别记录。`compute_type="int8"` 不会启用量化内核。
- `files=` 接受单层文件名到二进制流或字节串的映射。与目录入口共用权重、分词器和模型身份检查。临时目录接收数据文件，成功或失败后清理，已注册快照保留在注册库。流从当前位置读到末尾，支持定位的流会复位。只传模型所需的数据文件，排除说明文件、脚本、原始 pickle 文件和带目录的键。大权重建议直接使用目录，减少临时空间。
- `WhisperModel` 默认 `local_files_only=True`。直接提供的本地路径和 `download_root` 下的同名导出优先，其次查找校验过的固定版本缓存。可用 `faster_whisper.available_models()` 列出 19 个短名称，或 `faster_whisper.download_model("tiny.en", cache_dir=cache)` 显式下载。后者默认允许联网。构造模型时也可显式传 `local_files_only=False` 下载公开清单中的名称或仓库。仅接受与清单一致的完整 `revision`，禁止传入鉴权令牌。对已有本地导出使用 `expected_id` 固定身份。
- 英文专用权重只接受英语转写。多语权重可选择 `task="translate"` 译为英语。具体能力取决于训练数据，部分蒸馏权重没有训练过翻译。

## 兼容范围

按 [faster-whisper 1.2.1 接口差距矩阵](python-api.md)核对，普通转写覆盖 35 个参数，批量转写覆盖 36 个参数，`detect_language` 覆盖 6 个参数。构造器接收 11 个同名参数，其中本地运行不支持的值会报错。迁移时在 `audio`、`language`、`task` 后请统一用关键字。第 4 个位置传布尔值时按原版 `log_progress` 和后续参数顺序解析，普通模型传整数时保留 AscendVox 原有 `beam_size` 用法。参数同名不代表逐词、逐分或逐采样点等价。

| 调用 | 本版本行为和迁移注意事项 |
| --- | --- |
| 语言识别 | 省略 `language` 时，从注册语言中选取。默认最多 1 窗。超过 `language_detection_threshold=0.5` 提前结束，否则按票数选取并返回胜出语言最高分所在窗的排名。传 `None` 使用等窗均值。空音频自动识别返回 `und` 和空排名。多语模型可用 `multilingual=True` 逐窗判断，查看 `row.language`。 |
| 音频 | 本地路径、二进制容器或 16 kHz 单声道数组。浮点数据须在 [-1, 1]，也可传 int16。压缩、混音或重采样建议安装运行包匹配版本的 PyAV。双通道分开转写可先 `left, right = decode_audio(path, split_stereo=True)`。 |
| 静音和分段 | 普通 Python 调用默认不开 VAD。批处理、流式和 CLI 默认开启。默认使用声学特征和滞回阈值，分数与 Silero 后验不可直接对换。可显式启用本地 Silero。Python 普通和流式调用默认最短静音 2000 毫秒，批处理未传 VAD 参数时默认 160 毫秒。三者前后填充均为 400 毫秒。CLI 默认 600 和 180 毫秒。 |
| 选区 | `clip_timestamps="0.25,5,10"` 表示 0.25 到 5 秒以及第 10 秒至结尾。也可传秒数列表或含 `start`、`end` 的字典列表。明确选区优先于默认声学 VAD，与显式 Silero 互斥。返回时间沿用原始录音，超长段继续按 `chunk_length` 切分，最多 30 秒。直接调用 VAD 工具时区间用采样点。 |
| 并行 | `BatchedInferencePipeline(model).transcribe(audio, batch_size=4, beam_size=3)` 默认独立分段、重复初始提示。一组至多 16 个活动候选，自动按搜索宽度细分。启用上下文时分段顺序解码。单输入校准配置要求批宽 1。共享同一模型的调用串行访问设备。 |
| 提示 | `initial_prompt` 接受文本或词元序列，不接收控制符。默认只用于第一窗，`condition_on_previous_text` 控制后续上下文。独立窗可传 `repeat_initial_prompt=True`。首窗 `prefix` 与生成模板拼接，在该窗覆盖 `hotwords`。时间词模式的前缀自零点开始，前缀文本不重复计入返回内容。 |
| 解码 | 单文件 Python 默认 beam 5，CLI 默认 1。默认确定性温度 0，`no_speech_threshold=None`。可显式设置温度序列、压缩比和平均对数概率阈值，仅重试未通过的行。正温度启用 `best_of` 采样。默认按真实提示长度使用剩余上下文，需要固定上限时显式传 `max_new_tokens=256` 等数值。没有完整 EOS 时抛错，避免把截断行当作成功。 |
| 抑制 | `suppress_tokens` 含 -1 时使用模型抑制表并叠加显式 ID。传空表可去掉模型抑制表。控制符掩码和首步禁止 EOS 仍保留。显式设置 `suppress_blank`、`repetition_penalty`、`no_repeat_ngram_size` 可调整搜索。 |
| 时间戳 | 省略时间参数时采用窗口模式。显式传 `without_timestamps=False`、`timestamp_mode="tokens"` 或非默认 `max_initial_timestamp` 可生成 20 毫秒网格的时间戳对，要求完整时间词表。旧版显式传 False 仍需整窗时请补充 `timestamp_mode="window"`。启用 `word_timestamps` 时以交叉注意力和动态时间规整对齐，词时间受分段限制。时间词分段共享一次对齐前向。有足够声学帧时要求跨词边界至少前进一帧，帧数过少时可能有同一时刻的词。请求词时间时，整窗静音的处理见下文。其余缺少可用声学帧或注意力的情况会显式报错。 |
| 异常片段 | `hallucination_silence_threshold` 需要词时间戳。仅过滤前后均有足够静音且词置信度或持续时间极弱的孤立片段，使用前请按自己的语料复核。 |

### 录音中间有整窗静音时

普通转写、批量转写和流式识别启用 `word_timestamps=True` 后，如果一个待识别窗口的 PCM16 采样值全部相同（包括全零），框架会跳过该窗，继续处理后面的语音。即使 `vad_filter=False` 也适用。后续时间戳保留原录音的偏移。比如一份 64 秒录音中，第 30 到 60 秒完全静音，按默认 30 秒切窗时，最后一窗仍从第 60 秒开始。

部分 8 kHz 电话录音切换静音码时会产生直流偏移，重采样后只有两端几毫秒出现波动。连续文件的普通窗口和时间词模式额外检查完整的内部静音窗。只有窗口中间完全平坦，前后有相同的恒定底值，且切入和切出的边缘波形逐点互补时，才会按静音跳过。该检查不按音量或重复文字过滤。中间出现一个采样值变化，窗口就会保留。

这一额外检查不用于手动选区、VAD 分段、流式送入或原始对齐模式。带底噪的停顿、单侧跳变和窗口内部的短静音仍须按需要开启 VAD。直接调用 `transcribe` 时将本地 WAV 文件路径传给模型即可按文件头重采样。不要把 8 kHz 波形数组当作 16 kHz 音频传入。

## 可选的本地 Silero VAD

在独立的 AscendVox Python 环境中安装可信来源的 `onnxruntime==1.32.0` CPU 包及其依赖。离线安装可用已核验的本地 wheel 目录。另从独立的原版 faster-whisper 1.2.1 安装中指定 `faster_whisper/assets/silero_vad_v6.onnx` 这个普通文件。保留供应方许可证。运行包和基础镜像不附带此模型或 ONNX Runtime，检测器也不会下载它们。

```bash
python -m pip install --no-index --only-binary=:all: --find-links "$WHEELS" onnxruntime==1.32.0
export VAD_MODEL="$FW_SITE/faster_whisper/assets/silero_vad_v6.onnx"
python -B "$RELEASE/app/asr.py" transcribe \
  --registered "$MODEL" --expect-id "$(basename "$MODEL")" --audio "$WAV" \
  --device cpu --cpu-threads 1 --run "$WORK/vad-001" --silero-model "$VAD_MODEL" \
  --language en --word-timestamps --beam-size 1 --no-context
```

在已打开的 `model` 上，普通转写、批处理、流式和 `detect_language(audio=...)` 共用以下参数。也可把 `vad_parameters` 换成 `{"silero_model": os.environ["VAD_MODEL"], "min_silence_duration_ms": 160}`。

```python
import os
from faster_whisper.vad import SileroVadOptions, get_speech_timestamps

vad = SileroVadOptions(silero_model=os.environ["VAD_MODEL"], min_silence_duration_ms=160)
rows, info = model.transcribe(audio, vad_filter=True, vad_parameters=vad)
print(info.vad_options.backend, info.vad_options.model_sha256, info.duration_after_vad)
for row in rows:
    print(row.start, row.end, row.text)
spans = get_speech_timestamps(audio, vad_options=vad)  # 16 kHz，起点包含，终点不含
```

- 模型为 1,245,151 字节，SHA-256 为 `4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2`。整段检测和新流都会先读入并核对字节，再交给 CPU 会话。末级符号链接、错误摘要、缺包、版本不符、无法使用 CPU 或同时指定禁用 VAD 和 Silero 都会报错。删去 `silero_model` 或 `--silero-model` 可恢复默认行为。
- 每帧 512 点，单线程，使用前 64 点上下文。毫秒参数取整数。接近上限时优先回到上次超过 98 毫秒的停顿，不能切换为最长停顿策略。上限至少容纳一帧加两侧填充。显式传参时最短静音默认为 2000 毫秒，复现原版批处理默认值请传 160。CLI 保留 600 和 180 毫秒的默认配置。
- 单独调用 `get_speech_timestamps` 可直接处理标准化浮点数组，默认没有时长上限。转写和实时流按 16 kHz PCM16 处理，每个解码窗口受 `chunk_length`、30 秒和 `max_speech_duration_s` 共同限制。对照时务必给检测器传入相同的采样值和上限。转写保留各段原始时钟，不会把静音删除后当作连续音频解码。
- `info.vad_options` 和命令行 JSON 记录生效参数、检测器、摘要、运行库版本和 CPU 提供方，省略本地模型路径。重复使用时请继续传入原来的 `vad`。这条可选路径仅覆盖注册模型和独立 VAD 工具，整卡固定服务的入口保持不变。已在 Linux x86-64 CPU 复核，ARM64 安装和实机组合需单独验证。

在源码或装配目录用独立原版解释器进行端点复核。每个清单为 JSONL，每行包含相对清单目录的 `path`，指向同目录树内不超过 30 秒的 16 kHz 单声道 PCM16 WAV。可重复指定 `--manifest`。程序比较四组参数的所有区间和上限 5 秒的流式输出，并检查手工拼接后两侧端点是否能还原到原始样本位置。另在每个清单的前 12 条之间插入 500 毫秒静音后拼接复测，条数可用 `--concat-count` 在 2 到 80 之间调整。失败时返回非零，成功时输出聚合计数和摘要。该对照检查采样边界，不能用来推断识别率或整卡吞吐。

```bash
python -B tests/compare_python_vad.py --reference-python "$FW_PYTHON" \
  --stage "$RELEASE" --silero-model "$VAD_MODEL" --manifest "$WAV_MANIFEST"
```

## 对齐原版音频特征

当需要与原版校对文本时，固定同一权重、输入样本、语言、分段、搜索和抑制表，再选择前端。默认 `feature_padding="waveform"` 保留原有 Hugging Face 波形补齐方式。显式使用 `feature_padding="faster_whisper"` 可切换到原版特征帧和零填充值。这个选项适用于 `transcribe`、`detect_language(audio=...)`、批量和流式调用，命令行对应 `--feature-padding faster_whisper`。

```python
rows, info = model.transcribe(
    audio, language="en", beam_size=1, temperature=0.,
    without_timestamps=True, condition_on_previous_text=False,
    vad_filter=False, feature_padding="faster_whisper",
)
print(info.transcription_options.feature_padding)
```

- 兼容前端处理 16 kHz PCM16，按 160 个样本一帧提取 80 或 128 个梅尔频带。计算动态范围时使用末尾的保护帧，内容识别只用完整帧，之后在梅尔谱右侧填零到 3000 帧。独立输入或尾段不足 10 毫秒时没有完整内容帧，因此不发起全零输入解码。
- 连续音频共用一个短时傅里叶变换网格和全局动态范围，跨 30 秒边界保留相邻帧的声音。显式选区、VAD、流式窗口沿用原始样本边界，各自提取特征，方式与按独立片段组批一致。需要长文件有界内存时请选流式入口。
- 上述行为只对齐前端。原版普通模式可拼接 VAD 后的音频，原版批处理还可能截断过长的显式选区。AscendVox 分开保留原始时间轴并继续处理选区尾部。分段边界、数值精度、词元打分等仍可能改变文本。

## 长文件与实时输入

长文件可用 `model.transcribe_stream("/data/long.wav", language="en", beam_size=1)` 逐段获取确认结果。该调用渐进读取本地文件，也接受二进制文件对象、数组或一系列新 PCM 块。直接传单个字节串时按 16 kHz 单声道 PCM16LE 解释。对容器字节串请用 `io.BytesIO`。要自行选择每次读取的块大小，可用 `iter_audio(path, chunk_samples=1600)`。

```python
from faster_whisper import iter_audio

with model.stream(language="en", beam_size=1, chunk_length=15,
                  vad_filter=True, vad_parameters={"min_silence_duration_ms": 500,
                                                    "speech_pad_ms": 120},
                  preview_interval=1.) as stream:
    for chunk in iter_audio("/data/input.wav", chunk_samples=1600):
        update = stream.feed(chunk)
        for segment in update.committed:
            print(segment.start, segment.end, segment.text)
        provisional = update.preview
    for segment in stream.flush().committed:
        print(segment.start, segment.end, segment.text)
    provisional = ()
```

在有效的模型上下文中运行示例。实时采集时用麦克风产生的新 PCM 块代替 `iter_audio`。传入已经累计过的前缀会造成重复识别。一个会话按采集顺序串行送入，可在多个会话之间交错调用。

- `committed` 只追加一次。`preview` 每次整体替换，开启后会重复计算待定区间，默认关闭。每次 `feed` 最多产生一轮预览。`samples` 是本次录音已接收的累计采样点数，包含静音。
- `flush()` 或 `feed(chunk, final=True)` 提交尾段并结束录音。退出上下文或 `close()` 直接取消。要开始一段独立录音可 `reset()`。解码失败后旧会话不能继续追加。
- 默认不继承上下文，可启用 `condition_on_previous_text=True`。只有确认结果能更新历史。实时会话按一窗检测语言，启用 `multilingual=True` 后可逐窗重新检测。实时输入不支持整段选区或多行批解码。
- 解码窗口由 `chunk_length` 和 VAD 上限决定，最长 30 秒。默认声学 VAD 仅在贴近上限的语音已经停顿、前后填充不均衡时等待额外的真实音频，最多取 `speech_pad_ms`、窗口的四分之一、500 毫秒中的最小值。声学模式默认最多缓存 30.4 秒单声道 PCM，调整参数后最多 30.5 秒。持续讲话仍在原上限切分。提前 `flush()` 不等待额外输入。调用方仍需限制每次传入的块大小。
- 默认声学 VAD 只缓存当前窗口内完整检测帧的声级和频谱统计，默认最多 7600 字节。对不完整帧重新提取，噪声估计和静音判定使用当前完整窗口。停顿边界仍可能与整文件 VAD 不同。模型推理按窗口重算，需单独评估短句首响、断词和长会话负载。
- 显式 Silero 为每条流保留独立的循环状态，按最多 4 帧一组处理。预览使用副本，提交后不重算旧检测帧。两段填充可能相交时需要等待下一段满足最短语音条件或间隔足够长。待判定音频的保守上限为两个窗口再加 2048 个样本，最长 60.128 秒。该上限描述 PCM 缓存，实际响应时间取决于静音、分块和解码。结束时调用 `flush()` 提交余段。

### 避免第一句误判影响后续语种

未指定语种时，默认从第一个有转写结果的确认窗继承语言。预览不会锁定语言。开场很短、有长静音或口音较重时，可以只在流式入口设置 `language_lock_threshold`。例如以下设置要求候选语言在已注册语种中归一化后的概率至少达到 0.9。

```python
with model.stream(beam_size=1, vad_filter=True, preview_interval=1.,
                  language_lock_threshold=.9) as live:
    for chunk in iter_audio("/data/input.wav", chunk_samples=1600):
        update = live.feed(chunk)
        for segment in update.committed:
            print(segment.language, segment.text)
        preview = update.preview
    for segment in live.flush().committed:
        print(segment.language, segment.text)
```

- 自动检测仍使用一窗。低于门槛时，预览返回空元组，跳过本次预览的文本解码。确认窗和 `flush()` 仍按该窗最佳语种及时转写，已确认结果不会撤回。尚未锁定时，低置信确认窗不会向后传递语种或识别文本。下一窗独立重判，可能增加编码计算。
- 只有达到门槛且有转写结果的确认窗才能锁定语种。锁定后同一录音继续使用它，`reset()` 开始新录音。启用这一门槛的自动模式还会跳过整窗都是同一数值的 PCM，包括纯静音，保留样本时钟。噪声或少量非零样本仍可能触发误判，建议同时使用 VAD。
- 参数范围为 0 到 1，默认 `None`。指定 `language`、仅注册一种语言或开启 `multilingual=True` 时不启用这项策略。多语混说请选 `multilingual=True`。已知固定语种时直接指定 `language`。模型分数不能当作经校准的可靠率，门槛示例需结合客户样本校验。

### 按流写字幕

长音频可以按段生成字幕，不需要把全部片段收集到列表。下面示例在已加载的模型上下文内写逐段确认的 WebVTT，使用 `"srt"` 可改成 SubRip。写入由调用方管理，若中途取消，文件只包含已写出的部分。

```python
from contextlib import closing
from faster_whisper.utils import iter_subtitles

segments = model.transcribe_stream("/data/long.wav", language="en", beam_size=1)
with open("output.vtt", "x", encoding="utf-8", newline="\n") as output:
    with closing(iter_subtitles(segments, "vtt")) as captions:
        for text in captions:
            output.write(text)
            output.flush()
```

`iter_subtitles` 先按需给出 WebVTT 文件头，再逐个给出完整条目。这个迭代器消费传入的字幕数据源，写入中断时应像上例一样主动关闭，使已启动的转写释放声学缓存。不要把预览结果写入持久字幕。需要一个完整字符串时可以使用 `render_subtitles(segments, "srt")`，会保留全部渲染文本。

`transcribe_stream` 会分批处理大块 PCM，每次最多送入一秒或一个模型窗口中的较小值。外部原始缓冲区仍由调用方持有。直接调用 `stream.feed` 会一次性返回整个输入块上的所有确认结果。要保持内存有界，须限制传给 `feed` 的数据量并及时消费结果。词和段以整数采样点拼接时间，再换算成秒，避免相邻窗口在小数计算中产生虚假的重叠。

有关实验条件、误差和复测命令见[Python 推理复测](engineering-notes.md#whisper-python)。

### 在专用进程内缩短 910B3 的首轮推理

如果每个进程只处理少量录音，可在全新 Python 进程中、任何 NPU 初始化之前，显式试用普通张量布局。需指定 NPU、单个可见的 910B3、FP16，并且不加载校准。默认保留运行时的选择。

```python
from faster_whisper import WhisperModel

with WhisperModel(registration, device="npu", compute_type="float16",
                  npu_layout="nd", expected_id=model_id) as model:
    segments, info = model.transcribe("speech.wav", language="en", beam_size=5)
    for segment in segments:
        print(segment.text)
```

选项在首次加载前设置进程级 `torch.npu.config.allow_internal_format=False`。当前版本只能记录设置请求，没有可用的格式读回。不要把它和其他使用 NPU 的代码放在同一进程。关闭模型后设置仍生效，同进程内再次加载 NPU 模型必须传相同选项。要改变策略请新建进程。设置失败也要换进程。它不会选择编码器融合、校准或自动启用解码图。

使用独立的 `whisper_bench.py run` 进程加 `--npu-layout nd` 复测，可单独使用，也能和 `--accelerate-greedy graph` 或 `--accelerate-beam graph` 组合。保持两端录音、解码和硬件环境一致，分别复核加载、首单、后续轮次及识别差异。首单加速不保证热吞吐改善。

### 在一个 Python 推理循环中复用逐词元解码图

`WhisperModel.accelerate_greedy()` 是可选的试验接口，适合一批独立短句。先按上文加载注册的 FP16 模型。把迭代器的消费也放在作用域内，作用域结束时同步设备并释放这些缓存。

```python
with model.accelerate_greedy(max_slots=4, check_every=4) as stats:
    for path in audio_files:
        parts, info = model.transcribe(
            path, language="en", beam_size=1, temperature=0.0,
            condition_on_previous_text=False, without_timestamps=True,
            feature_padding="faster_whisper",
        )
        consume(list(parts), info)
print(stats.calls, stats.rows, stats.widths, stats.fallbacks, stats.missing_eos)
```

默认 `mode="auto"` 在 910B3 使用单步图，CPU 使用同一固定缓存的普通实现。可用 `mode="static"` 单独检查缓存。要求固定版本 Transformers 4.57.6、标准 1500 帧、每头 64 维和未校准的 FP16 所有者。每种实际批宽占一个常驻槽，首次捕获增加耗时。该作用域只影响当前上下文、线程和模型。不同线程保留原始路径。避免嵌套和跨线程传递作用域。

波束或采样、时间戳词元约束、重复惩罚、特殊屏蔽表、较长提示以及超出槽上限的批宽会保留普通搜索，`stats.fallbacks` 按原因记录行数。设置 `strict=True` 可在遇到这些请求时直接报错。运行失败不会自动更换模型。适用路径保留静音概率、FP32 对数概率累计、逐条结束位置和未完成错误。多温度尝试分别计入行数。与原生动态缓存的数值差异、真实语料质量、吞吐和显存须用目标权重复核。关闭该作用域即可沿用现有行为。

### 在同一模型上启用短窗

仅当录音已切成 1–4 秒独立短句、语种已知、只需要整句文本时试用 `mode="short-graph"`。该模式将 1500 个编码位置压缩到 288 个，可能改变识别结果。它是 AscendVox 的显式选项。`auto` 和普通 `transcribe` 仍使用完整窗口。请先用同一批独立标注录音对比 `mode="graph"`，分别记录冷启动、后续时延、未完成数和识别错误。

在全新的 910B3 进程加载一份已注册的标准 FP16 Whisper 模型。环境须有 CANN、可用的 `bisheng` 编译器和可写的运行目录。首次合格请求会编译算子、打包投影并捕获编码器、提示和单步解码图。把需要连续处理的录音放在同一作用域，逐条消费完迭代器。在同一模型实例再次进入短窗作用域时会复用已编译的算子库，重新建立图和每个作用域的张量。用 `stats.vector_reused` 确认是否复用了库，`stats.vector_setup_ns` 包括算子库准备和位置权重构造，单位为纳秒。

```python
from faster_whisper import WhisperModel

with WhisperModel(registration, expected_id=model_id, device="npu",
                  compute_type="float16", npu_layout="nd") as model:
    with model.accelerate_greedy(mode="short-graph", strict=False) as stats:
        for path in audio_files:
            parts, info = model.transcribe(
                path, language="en", task="transcribe", batch_size=1,
                beam_size=1, temperature=0.0, max_new_tokens=256,
                condition_on_previous_text=False, feature_padding="waveform",
                without_timestamps=True, word_timestamps=False, vad_filter=False,
            )
            segments = list(parts)
            print(info.duration, len(segments))
    print(stats.calls, stats.missing_eos, stats.fallbacks,
          stats.full_completed, stats.full_errors, stats.strict_errors)
```

默认采用分级位置 `graded_5_2_v1`。如已对同一注册模型用四条不同录音[拟合短窗位置](customer-direct.md)，在 `accelerate_greedy` 中同时传 `short_profile=profile_path` 和 `short_profile_sha256=trusted_pin`。换模型或注册语言集后须重新拟合。短窗位置拟合与 INT8 校准相互独立。该模式只接收未启用量化校准的 FP16 模型。

- 按 16 kHz 单声道计，边界为 16000 和 64000 个样本，含两端。仅使用一个完整窗口、默认提示和屏蔽表。自动语言检测、翻译、显式选区、VAD、时间词、词级对齐、热词、重复限制、束搜索、多温度及 `feature_padding="faster_whisper"` 请用完整窗口。避免将流式预览或批处理管线包在本作用域中。
- 短窗最多生成 256 个新词元并检查 EOS。上例适用于提示后有至少 256 个解码位置的模型。指定更小预算时遵守该上限。片段分数按实际路径计算，平均对数概率包括 EOS，静音概率取自未屏蔽的起始位置。
- `strict=False` 时，不适用的请求或短窗未结束的请求由同一个模型按原选项走完整窗口。短窗缺少 EOS 时从原音重新编码，保留调用方的词元预算。不会交付未完成片段。完整窗口仍失败则抛错。`stats.calls` 和 `missing_eos` 仅计短窗尝试和未结束数。`fallbacks` 按原因记录请求次数，迭代到结尾后才计入 `full_completed`，重解异常计入 `full_errors`。
- 用 `strict=True` 核实每一条确实经过短窗。请求不适用时抛出 `ValueError`，缺少 EOS 时抛出 `TokenLimitError`（`RuntimeError` 子类），查看 `strict_errors` 获取原因。环境、模型、拟合文件、设备或运行错误始终上报。退出作用域后，普通转写继续使用原模型与完整窗口。

### 为单段束搜索复用解码图

显式使用 `accelerate_beam()`，可以在保留常用 `beam_size=5`、长度惩罚和 `patience` 的情况下试验固定形状的解码。每次只处理一个输入窗口，要求与上节相同的 FP16 环境。默认参数不会开启这条路径。

```python
with model.accelerate_beam(mode="auto", max_slots=2, strict=True) as stats:
    for path in audio_files:
        parts, info = model.transcribe(
            path, language="en", beam_size=5, temperature=0.0,
            patience=1.0, condition_on_previous_text=False,
            without_timestamps=True, feature_padding="faster_whisper",
        )
        consume(list(parts), info)
print(stats.calls, stats.widths, stats.fallbacks, stats.missing_eos)
```

每个槽固定一个束宽（2 到 16）。每次从同一输入展开，复用其交叉注意力缓存，按选中的父路径重排自注意力缓存。每步将前若干候选送回主机，沿用普通搜索的结束条件和排序。路径不足时用负无穷分补齐。提示及初始静音概率只计算一次，再复制缓存。束宽会放大缓存容量和每步计算的开销。请单独测量起机和常驻吞吐。

`mode="static"` 用于对照，`"auto"` 在 910B3 选择逐步图。温度采样、单路贪心、合批、时间戳词元、较长提示、重复惩罚、改写屏蔽表和超出槽数的请求，在默认 `strict=False` 下回到普通搜索，并记录原因。严格模式会报错。作用域与贪心优化互斥，设备异常直接上报。每个宽度有独立的 `prefill_calls`、`steps`、`captures`、`replays`、候选读回次数 `candidate_reads`、父路径位置变化数 `reordered_rows` 和无效填充行数 `padded_rows`。分数接近时精度和排名的细微差异可能改变最终文本，使用前应核对逐条结果。

### 仅在贪心解码未结束时阻止重复

可选参数 `retry_no_repeat_ngram_size=6` 同时支持单条、批量和流式识别。CLI 对应 `--retry-no-repeat-ngram-size 6 --beam-size 1 --temperature 0 --without-timestamps`。默认值 0 表示不重试。仅用于逐窗口计时、单个零温度的贪心模式，不能同时设置非零 `no_repeat_ngram_size`。

如果用完整预算仍未产生 EOS，只对未结束的行重新解码一次。沿用原编码结果、提示、硬件和词元上限，第二次才禁止相同的六词元序列再次出现。已经完整解码的行不会因低置信度、重复或压缩比改写。第二次仍未结束会保留错误，设备异常不会触发重试。结果 `segment.retry_no_repeat_ngram_size` 和 CLI JSON 对应字段标记该段实际使用的限制，普通段为 0。语音中本来就存在的重复也可能受到影响。建议先检查客户样本中反复出现的数字、术语和人名。与 `accelerate_greedy()` 同用时，允许普通搜索处理重试，严格模式拒绝此类回退。
