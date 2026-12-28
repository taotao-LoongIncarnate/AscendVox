# faster-whisper 1.2.1 接口差距与迁移检查

测试基准是独立环境中的 faster-whisper 1.2.1。对应 Python SDK 的入口和部署方式见[使用说明](python-whisper.md)。这里分别列出签名和实际行为。同名参数不保证同一模型在两套后端上逐词一致。

## 入口对照

| 调用 | 1.2.1 具名参数数 | AscendVox 兼容范围 |
| --- | ---: | --- |
| `WhisperModel(...)` | 11 | 同序接收。单设备、单 worker、仅支持当前已实现的推理精度。无任意 `**model_kwargs` 透传。 |
| `WhisperModel.transcribe(...)` | 35 | 同序接收。第 4 个位置传布尔值表示 `log_progress`。只传 4 个位置且第 4 个为整数时保留旧版 `beam_size` 语义。 |
| `BatchedInferencePipeline(model)` | 1 | 常驻已装载的本地模型。 |
| `BatchedInferencePipeline.transcribe(...)` | 36 | 同序接收。默认按独立窗口调度。单组最大 16 路候选，搜索宽度较大时自动细分。 |
| `WhisperModel.detect_language(...)` | 6 | 可用波形或二维特征。两者同时给出时优先使用波形。 |
| `feature_extractor.FeatureExtractor(...)` | 5 | 支持标准 16 kHz、400 点 FFT、160 点帧移、80 或 128 个 Mel 频带。 |
| `model.feature_extractor(...)` | 3 | 接收单声道浮点波形、右侧补齐样本数和窗口长度，默认留一帧。修改此对象的窗口长度不改变模型几何。 |
| `WhisperModel.encode(features)` | 1 | 接收完整 3000 帧、含或不含批维的浮点特征。返回设备上的无梯度 Torch 张量。 |
| `model.find_alignment(...)` | 5 | 对齐同一模型的编码结果与按行提供的文本词元。接受每行实际 Mel 帧数，返回原始词组、词元、时间和概率。 |
| `model.add_word_timestamps(...)`、`transcribe.merge_punctuations(...)` | 7、3 | 在原始词组上合并标点，原地写回各窗的片段词典。 |
| `model.generate_with_fallback(...)` | 4 | 单窗已编码输入，按温度序列重试。返回本地候选记录、平均对数概率、温度和压缩比。 |
| `model.generate_segments(...)` | 5 | 接收整段 Mel 特征和可选首窗编码结果，按需生成 `Segment`。 |
| `BatchedInferencePipeline.generate_segment_batched(...)`、`forward(...)` | 3、4 | 一次输入 1 到 16 个独立窗口。前者返回编码和候选，后者将片段放回指定时间轴。 |
| `tokenizer.Tokenizer(...)` | 4 | 使用当前分词器的实际词表、特殊标记和时间词 ID。支持中英文等文字边界、时间词解码和非语音符号集合。 |
| `model.get_prompt(...)` | 5 | 用当前模型的分词器预览提示。接受前文、前缀和热词，前文只允许普通文字词元。 |
| `transcribe.get_suppressed_tokens(...)` | 2 | 根据实际分词器展开 -1 代表的非语音符号。返回新元组，不修改调用方列表。 |
| `audio.decode_audio`、`audio.pad_or_trim` | 各 3 | 支持本地音频、混音、重采样和通道分离。URL 不能作为音频。 |
| `vad.get_speech_timestamps`、`vad.collect_chunks` | 3、4 | 支持按样本计的语音区间和手动拼接。默认声学 VAD，可显式选择[本地 Silero v6](python-whisper.md#可选的本地-silero-vad)。 |

`Word`、`Segment`、`TranscriptionInfo`、`TranscriptionOptions` 和 `VadOptions` 可读取原版同名字段。请按字段名访问，不依赖自行构造时的位置顺序。模型返回的 `Segment` 还包含 `language`。没有开启词级对齐时 `words` 为 `None`。

`model.accelerate_greedy(mode="short-graph")` 是 AscendVox 专用的[短句试验选项](python-whisper.md#在同一模型上启用短窗)。它只适合 1–4 秒的已分段、固定语种、单条贪心转写。短窗使用波形补齐，限制为最多 256 个新词元，可能影响文本。迁移时先保留完整窗口作为质量对照，按需启用短窗，并核对回退计数。

## 默认值与实际生效的行为

| 选项 | 1.2.1 | AscendVox 与迁移选择 |
| --- | --- | --- |
| `local_files_only` | False | True。建议传已注册目录和 `expected_id` 复现部署。 |
| `temperature` | 普通模式按 `0, 0.2, 0.4, 0.6, 0.8, 1` 回退，批量模式仅使用首项 | 两种模式均默认 0。显式给序列时仅重试质量未过的行，正温度将启用采样和 `best_of`。 |
| `no_speech_threshold` | 签名默认 0.6 | 默认 None。显式传 0.6 时结合 `log_prob_threshold` 跳过弱置信度静音。 |
| 批量 `condition_on_previous_text` | 签名为 True，内部固定 False | 默认 False。显式 True 时允许以前文为条件顺序生成。 |
| `suppress_tokens` | 默认列表 `[-1]`，按分词器展开符号 | 默认等值元组 `(-1,)`，按注册模型的表展开。严格对照应指定相同 ID。控制符保护仍生效。 |
| `max_new_tokens` | None 时按模型上限和提示长度计算 | None 时按每组实际提示长度取剩余上下文。需要固定上限时显式传 256 等数值。超过预算仍无 EOS 会抛错。 |
| 普通 `without_timestamps` | False，解码时间词 | 显式 False 时解码时间词。省略时保留旧版窗口模式。需要复现旧调用时显式传 `timestamp_mode="window"`。 |
| 批量 `without_timestamps` | True | 默认 True。显式 False 或传 `timestamp_mode="tokens"` 可启用时间词。 |
| `max_initial_timestamp` | 普通默认 1 秒，批量内部固定 0 | 默认 1 秒。改变此值会自动启用时间词。手动指定冲突的时间模式会报错。 |
| 批量 `vad_filter` | 开启。未给参数时最短静音 160 毫秒 | 同样开启且默认 160 毫秒。显式给 `vad_parameters={}` 使用 `VadOptions` 的 2000 毫秒。阈值需按自己的语料校准。 |
| `clip_timestamps` | 普通默认 `"0"`，批量默认 None | 同样默认。显式选区以秒计，覆盖默认声学 VAD，与显式 Silero 互斥。长于窗口的选区继续处理剩余部分。 |
| `language`、`task` | 英文模型遇其他语言可警告后改用英语 | 只接受注册语言。英文专用模型拒绝非英语、翻译和多语模式。 |

## 语言、时间与长录音

- 直接调用 `model.detect_language(audio=...)`，默认只读前 30 秒。传 `language_detection_segments=N` 可查看前 N 窗。不开 VAD 时本地 WAV 和 PyAV 容器可渐进读取。不可定位的流和仅有 libsndfile 的回退路径可能读取全量。VAD 需要先看完整录音，从保留的语音中拼接前 N 窗作判断。多窗投票时返回胜出语言最高分那一窗的排名。
- 省略语言且开启 VAD 转写时可以拼接多段作为语言证据。转写仍在原始区间上逐段进行。显式选区按各自窗口识别。已知语种时可用 `language="pcm", multilingual=False` 固定尼日利亚皮钦语，或用 `language="ig"` 固定伊博语。`multilingual=True` 会对多语模型逐窗重新辨语，即便已传入 `language`。此时 `info.language` 只表示文件级选项或判断，逐段解码实际使用的语种见 `segment.language`。没有语音且未指定语言时返回 `und` 和空排名。
- 使用原生文件入口 `transcribe --multilingual` 时，终端摘要会多出 `segment_language_counts`，按实际解码提示统计已输出的段数。没有输出段时返回空对象。要查看每段详情，请核对 `transcript.json` 的 `segments[].language`。段数不能反映辨语准确率。
- 普通转写默认仍按波形补齐。需要对照原版的末尾特征值时，显式传 `feature_padding="faster_whisper"`。对超过 60 秒的连续录音，先扫描全局 Mel 峰值，再按当前窗口计算特征。普通文件入口仍保留原始 PCM。长时在线输入需要控制整个进程的缓冲量时，请用 `model.stream()` 或 `model.transcribe_stream(...)`。
- `word_timestamps=True` 时，窗口和时间词模式跳过整窗完全相同的 PCM16 值。静音前后的语音仍按各自的原始位置识别，连续上下文在此中断。`duration_after_vad` 仍按传入的选区或 VAD 结果计算。例如未指定选区且不开 VAD 时，整窗静音计入录音时长。此处理不改变未请求词时间的解码或底层强制对齐接口。
- 不开启 VAD 且不指定选区的连续录音，在上述词时间模式下还检查内部窗口的直流偏移。按 16 kHz 计，左右各留 3 毫秒检查边缘，要求窗内至少 20 毫秒完全恒定，两侧窗外分别至少 20 毫秒恒定且底值相同。中间值必须不同于底值。切入和切出的对应样本之和须等于两个平台值之和。仅允许边界前一个插值点恰好舍入到同一半值时相差 1。偏离各自平台超过整个阶跃的信号仍保留。无法看到前后窗口时只应用整窗常量规则。
- 开启时间词需要覆盖 0 到 30 秒、步长 20 毫秒的完整词表。原版的部分时间词与回退搜索、跨窗口重定位和异常片段过滤规则仍存在差异。词时间由注意力和动态时间规整推断。时间单调、无越界、词面可重建只能证明结构有效。校验对齐精度需有人工词级标注。
- 官方 Distil-Small.en 的 19 个教师头分别指向第 6 到 11 层，超出 4 层学生解码器范围。导入器仅对匹配的元数据表使用最后两层共 24 个头并报告警告。此规则没有经过人工词级边界质量验收。

### 单窗口近似语种校正

相近语种可能共享一个高概率提示。例如某些多语种模型会把粤语选为 `zh`，强制 `yue` 提示反而损害输出。可在自己的模型和录音上显式拟合两类语种标签。普通的 `transcribe` 和 `detect_language` 保持原行为。默认模式只调整附加标签，保留原始语种、概率、文本、词元与时间戳。

```python
from pathlib import Path
from faster_whisper import WhisperModel

folder = Path("calibration")
pair = ("zh", "yue")
examples = ((lang, str(path)) for lang in pair for path in sorted((folder / lang).glob("*.wav")))
with WhisperModel("my-registered-model", device="npu", compute_type="float16") as model:
    pin = model.fit_language_pair(pair, examples, "my-pair.json", feature_padding="faster_whisper")
    resolver = model.language_pair("my-pair.json", sha256=pin)
    segments, info, label = resolver.transcribe("sample.wav", beam_size=1)
    text = "".join(segment.text for segment in segments)
    print(label.language, info.language, label.score)
    # 仅需语种时，单独调用下行，无需执行转写
    # label = resolver.detect_language("another.wav")
```

每类至少 8 条各不相同的 10 毫秒至 30 秒本地录音，共不超过 4096 条。建议每类至少 32 条，覆盖多个说话人、音量、设备和环境。先分出独立校验集，避免说话人、文本、录音重叠。请把校准文件和可信 SHA256 分开保管，后续进程可仅调用 `language_pair` 载入。它绑定模型身份、语种表、设备类别、计算精度、布局和填充方式。更换权重或前端时应重新校准。单语模型和已校准的 INT8 不支持此功能。`resolver.transcribe` 和 `resolver.detect_language` 面向整条短音频，不支持手动语言提示、VAD、局部截取或多窗口估计。长音频可使用下方的逐窗流式入口。

只在原始首选属于这对语种时尝试修正。校准器对完整语种概率取有下限的自然对数并逐行去均值，根据两类样本均值和类内散布加单位阵求解线性判别方向。正分指向第二类，负分指向第一类。零分保持首选，其他语种保持原值且分数为 `None`。分数没有校准成概率，`info.language_probability` 与 `label.prompt_probability` 仍解释原始首选。返回的迭代器必须消费完成，取得语种标签不代表识别成功。

拟合阶段要求训练集总错减少、每类错误率不超过 5%。这只过滤明显不适用的输入。上线前请在预留集逐语种核对误判和漏判、识别质量、完整交付与延时。语种判断与转写质量应分开验收，不用这一分数改写解码提示或置信度。

### 已知输入只会来自两种语言时选择解码提示

只有业务保证输入属于指定二语之一，才考虑启用 `closed_set=True`。拟合和载入都要显式指定，旧标签文件无法切换为提示路由。下例使用上文导入的类和按语种分目录的校准录音。

```python
pair = ("ha", "yo")
examples = ((lang, str(path)) for lang in pair for path in sorted((folder / lang).glob("*.wav")))
with WhisperModel("my-registered-model", device="npu", compute_type="float16") as model:
    pin = model.fit_language_pair(pair, examples, "closed.json", closed_set=True,
                                  feature_padding="faster_whisper")
    router = model.language_pair("closed.json", sha256=pin, closed_set=True)
    segments, info, decision = router.transcribe("sample.wav", beam_size=1)
    text = "".join(segment.text for segment in segments)
    print(decision.detected_language, decision.prompt_language, info.language)
```

路由器用完整的语种后验分类，分数为零时取二语中原始排名较高者。即使原始首选在这两语之外，仍会选择其一。它会先检测一次，再用所选提示转写同一段音频。会有额外编码开销，文字和时间戳可能改变。`decision.detected_language` 和 `detected_probability` 是开放检测首选及原始概率，`decision.prompt_language` 和 `prompt_probability` 是解码所选语言及其在开放检测中的概率。`info.language_probability` 遵循指定提示转写的语义，不能用来表示路由正确率。

仅支持单条短录音，不提供闭集流式路由。不要给它混合语种、未知语种或纯噪声。常量波形会被拒绝，其他域外音频仍可能被强制分入其中一类。请用独立真实录音分别验收选语准确率与识别错误率。

### 给流式定稿增加语种标签

`resolver.stream()` 是 AscendVox 的可选扩展。沿用上面的模型和已校验的 `resolver`，在模型关闭前传入单声道 16 kHz PCM16LE 数据包。常规 [stream 接口](whisper-stream.md) 的可替换预览和定稿规则不变。

```python
def publish(update):
    for segment, label in zip(update.committed, update.labels, strict=True):
        print(segment.id, segment.language, label.language, label.status)

with resolver.stream(beam_size=1, chunk_length=12, preview_interval=3) as stream:
    with open("audio.pcm", "rb") as source:
        while packet := source.read(3200):
            publish(stream.feed(packet))
    publish(stream.flush())
```

- `labels` 只随定稿返回，按 `segment_id` 对齐。预览、被拒绝的续识、无输出都不产生标签。`evidence` 是本次检测的绝对样本区间，包含左端、不含右端。时间词切分或尾部续识后，该范围可能长于对应段。它无法说明窗口内每个词的语种。
- `detected_language` 和 `detected_probability` 来自初次检测。`segment_language` 保留段的原始语种。解码器可能根据另一组编码状态重新选语种，两者不一定一致。`status="scored"` 表示按画像判断，`language` 为建议显示语种，`score` 的方向同上。`outside_pair` 沿用原始语种，分数为 `None`。
- 常量信号 `constant`、不足 2 秒的窗口 `short`、检测与段语种冲突 `language_mismatch` 或排名无效 `invalid_rank` 时，建议语种和分数均为 `None`，仍交付原始段。2 秒是保守的显示条件，不能判定有无语音。上线前需用独立样本核对两类的标签方向，尤其检查原本正确却被误改的录音。
- 对照时用 `model.stream(language=None, multilingual=True, feature_padding=resolver.padding, condition_on_previous_text=False, ...)` 的同一设置。每窗独立检测，固定 `language_detection_segments=1` 和 `language_detection_threshold=0.5`，不支持语言锁定。评分复用已有排名，没有额外模型调用。与默认首次锁定语言的流程相比，逐窗检测本身可能增加开销并改变识别结果。

## 复用已提取的特征

```python
from faster_whisper import WhisperModel, decode_audio
from faster_whisper.audio import pad_or_trim

with WhisperModel("/data/registered-model", device="cpu", cpu_threads=1) as model:
    waveform = decode_audio("/data/short.wav")
    mel = model.feature_extractor(waveform)
    language, probability, ranking = model.detect_language(features=mel)
    if mel.shape[1] > 1:
        first = pad_or_trim(mel[:, :-1])
        states = model.encode(first)
        print(language, probability, tuple(states.shape))
```

`encode` 返回的张量可继续送入本地解码和强制对齐。CT2 的 `StorageView`、底层 `model.generate`、私有算子和跨框架零拷贝仍不能直接替换。

### 从编码结果解码

以下示例在已加载的 `model` 作用域内处理 20 毫秒到 30 秒的单语英文文件。通过空输入取得本 SDK 校验后的 `TranscriptionOptions`，以后可用 `dataclasses.replace` 生成变体。语言、任务和分词器必须匹配。

```python
import numpy as np
from faster_whisper import BatchedInferencePipeline, decode_audio
from faster_whisper.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer

samples = decode_audio("/data/short.wav")
assert 320 <= len(samples) <= 480000
tok = Tokenizer(model.hf_tokenizer, model.is_multilingual, "transcribe", "en")
_, info = model.transcribe(
    np.empty(0, np.int16), language="en", beam_size=1,
    without_timestamps=True, condition_on_previous_text=False,
)
opts = info.transcription_options
mel = model.feature_extractor(samples)
padded = pad_or_trim(mel[:, :-1])
state = model.encode(padded)
prompt = model.get_prompt(tok, [], without_timestamps=True)
result, score, temperature, ratio = model.generate_with_fallback(state, prompt, tok, opts)
print(tok.decode(result.sequences_ids[0]), score, temperature, ratio)
rows = model.generate_segments(mel, tok, opts, False, encoder_output=state)
print([s.text for s in rows])

pipe = BatchedInferencePipeline(model)
features = np.stack([padded, padded])
duration = len(samples) / 16000
metadata = [dict(offset=0., duration=duration), dict(offset=31., duration=duration)]
sections = pipe.forward(features, tok, metadata, opts)
print([(s["start"], s["end"]) for window in sections for s in window])
```

- 三条解码调用相互独立，示例为对照而重复推理。只想从文件生成字幕时用 `model.transcribe` 即可。
- `generate_with_fallback` 只接收一个编码窗口，提示必须符合该模型、任务和语言的模板。单独的编码结果没有有效时长元数据。开启时间词时该入口按完整 30 秒限制时间范围。它返回带 `sequences_ids`、`sequences`、`scores`、`no_speech_prob` 和 `logits` 字段的 Python 记录，保留一个完整候选，不传回逐步 logits。这里的长度归一化、候选排序和得分可能与 CT2 不同。
- `generate_segments` 要求特征包含最末保护帧，传入 `model.feature_extractor(samples)` 的完整结果。选区和分窗按 10 毫秒 Mel 帧定位。传入的 `encoder_output` 只复用在从零开始的首窗，必须由同一窗口的有效特征补齐后得到。跨窗采用本地完整时间词对规则。已经删去静音的特征不能恢复原始时间轴。
- `generate_segment_batched` 和 `forward` 都接收形状为 `[batch, mel_bins, 3000]` 的浮点矩阵。各行独立，使用温度列表的首项，正温度按本地 `best_of` 采样。初始字符串按原样分词。前缀和热词按本地提示预算处理。直接调用不会自动过滤高静音分数的行。
- `forward` 的每个窗口都要给出以秒计的原始 `offset` 和 `duration`。从实际样本数推算有效帧，词时间至少需要 20 毫秒输入。低层词界采用原始注意力对齐和 10 毫秒 `seek` 网格。为避免混用独立录音的停顿上下文，请每条录音创建新的批处理对象。模型可复用。

## 对齐已有文本

文本、音频应出自同一段，且使用当前模型对应的语言。下例处理 20 毫秒至 30 秒的单个英文片段。文本必须去掉控制词和结束标记。

```python
from faster_whisper import WhisperModel, decode_audio
from faster_whisper.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer

with WhisperModel("/data/registered-model", device="cpu", cpu_threads=1) as model:
    samples = decode_audio("/data/short.wav")
    assert 320 <= len(samples) <= 480000
    frames = len(samples) // 160
    features = model.feature_extractor(samples)[:, :frames]
    state = model.encode(pad_or_trim(features))
    tok = Tokenizer(model.hf_tokenizer, model.is_multilingual, "transcribe", "en")
    text_tokens = tok.encode(" A short example.")
    words, = model.find_alignment(tok, [text_tokens], state, frames)
```

- `num_frames` 计入补齐前的实际 Mel 帧，范围为 2 到 3000。单个整数适用于整个批次，可改用等长列表。一次接收最多 16 行。每行按顺序对齐，限制注意力临时空间。传入当前模型新近生成的 `encode` 输出，不要跨模型混用。形状和设备校验无法区分同一形状下的权重版本。
- 上下文需容纳实际语言与任务提示、禁用时间词标记、文本和最后一个结束标记。`median_filter_width` 默认 7，只接受正奇数。缺失明确的对齐头配置时，退到解码器后半层全部头。该退路须另行评估。
- 每行返回原始分词结果，每个词典包含 `word`、`tokens`、`start`、`end`、`probability`。时间步长为 20 毫秒，标点可独立占一行。词概率是目标词元在文本词表内的条件概率均值，无法证明时间准确。
- 这种原始路径从 0 开始，带前置静音时首词仍可能从 0 开始，也允许零时长。制作字幕请用 `transcribe(..., word_timestamps=True)`，该路径会考虑数字静音、时间范围、标点合并和词间推进，概率还包含控制词竞争。两种路径都需要用[独立词界标注](word-timestamps.md)核实精度。

### 将词时间写回已有片段
在 `transcribe` 同时使用时间词和逐词字幕时，若独立尾标点在对齐中占据超过一个声学帧，且缩短后仍有正时长，就以标点前的词尾结束高亮。词本身包括标点，概率仍按所有词元计算。该调整不改变窗口计时、内部撇号和直接返回的原始对齐。


`add_word_timestamps` 的 `segments` 是嵌套列表，每个编码窗口对应一个非空片段列表。同一窗共享按 10 毫秒计的非负整数 `seek`，各片段有原始词元列表 `tokens` 及以秒计的 `start`、`end`。允许在片段中保留时间词和提示控制词。方法会过滤这些标记，并保留微调词表中注册的扩展文本词元。直接传给 `find_alignment` 时仍只允许文本词元。

```python
windows = [[dict(seek=0, start=0., end=len(samples)/16000, tokens=text_tokens)]]
last = model.add_word_timestamps(windows, tok, state, frames, "“(", "”。,.)", 0.)
print(last, windows[0][0]["words"])
```

在原有模型上下文中执行。该入口会原地更新各片段的 `words`，也可能调整片段起止位置。它返回最后语音位置，不会修改原始 `tokens`。原始词界允许零时长。只做标点合并时，`faster_whisper.transcribe.merge_punctuations` 会把标点文本和词元移到相邻词组，并保留原空槽。

## 复核提示与抑制表

```python
from faster_whisper.tokenizer import Tokenizer
from faster_whisper.transcribe import get_suppressed_tokens

tok = Tokenizer(model.hf_tokenizer, model.is_multilingual, task="transcribe", language="en")
prompt = model.get_prompt(tok, tok.encode(" prior text"), without_timestamps=True, hotwords="AscendVox")
mask = get_suppressed_tokens(tok, [-1])
rows, info = model.transcribe(audio, language="en", suppress_tokens=mask, without_timestamps=True)
```

这里的 `prompt` 用于预览，不能把完整的控制词序列作为 `initial_prompt` 回传。要实际携带同样的前文和热词，请在 `transcribe` 中分别传 `initial_prompt="prior text"` 和 `hotwords="AscendVox"`。对微调模型，原厂的符号抑制策略可能与业务词表冲突。请先对照非语音符号、罕见字符、数字和自有扩展词的转写结果。普通 `transcribe` 仍保留按注册模型抑制表展开 -1 的历史规则。

较长的前缀或热词按词元截到解码上下文的一半减一。显式指定生成长度时还需满足上下文总预算。热词优先保留起始部分，前文优先保留最近内容。前缀占用时间词起点时该标记另计。若显式生成预算和已截断前缀仍冲突，调用会报错。

显式使用多档温度时，只有未通过质量检查或没有完整结束标记的行会再次尝试。高静音概率和低于对数概率阈值同时成立时可提前结束。若所有质量检查都未通过，优先保留压缩比合格的完整候选，再选平均对数概率最高者。返回温度为最后尝试的一档，用于判断是否重置后续提示。任何行最终没有完整结束标记都将报错。

## 复核差距

在不同环境安装两套同名包。以下命令从真实安装读取签名并比较参数顺序、默认值和结果字段，输出未覆盖的公开调用。需要用独立语音试验核对语义。

```bash
python -B tests/compare_python_api.py --upstream-python "$FW_ENV/bin/python"
python -B tests/compare_python_mels.py --upstream-python "$FW_ENV/bin/python"
python -B tests/compare_python_tokenizer.py --upstream-python "$FW_ENV/bin/python" \
  --tokenizer "$MULTI/tokenizer.json" --languages en zh de ja
python -B tests/compare_python_words.py --upstream-python "$FW_ENV/bin/python"
python -B tests/compare_python_fallback.py --upstream-python "$FW_ENV/bin/python"
python -B tests/compare_python_encoded.py --upstream-python "$FW_ENV/bin/python" \
  --model "$REGISTERED" --expect-id "$MODEL_ID" --original-model "$CT2_MODEL" \
  --manifest "$AUDIO_ROOT/manifest.jsonl"
python -B tests/profile_python_frontend.py --seconds 90 600
```

`compare_python_encoded.py` 读取清单前两条，每条含 `path` 与 `language`。使用同语种的不同录音，16 kHz 单声道 PCM16 WAV，时长 20 毫秒到 30 秒，文件在清单目录内。原版模型需由同一权重转换并独立确认。脚本报告识别、词界、特征和质量分数差异，不输出音频、文本或词元内容。没有标注的端间一致性不能替代质量验收。
