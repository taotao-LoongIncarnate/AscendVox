# 长录音的流式交付与复核

本页使用 AscendVox 为注册模型提供的 `WhisperModel.stream()` 扩展。请先完成[本地模型导入和 SDK 安装](python-whisper.md)。固定整卡服务的客户端、并发协议和性能口径见[独立评测说明](whisper-bench.md)。

## 8 kHz 电话线路

对已经按序的单声道电话载荷，用 `audio.telephony.PhoneDecoder` 做 G.711 解码和连续的两倍插值。每路、每个声道单独建一个实例。格式由上游协商，`pcma` 为 A 律，`pcmu` 为 μ 律，`s16le` 为 8 kHz 有符号 16 位小端裸采样。只传音频载荷。上游须去掉 RTP 头，处理抖动、丢包和重排。WAV、MP3 等完整文件交给常规转写接口。

```python
from audio.telephony import PhoneDecoder

phone = PhoneDecoder("pcma")
with model.stream(language="en", beam_size=1, require_offsets=True,
                  max_feed_samples=3200, preview_interval=1.) as session:
    for offset8, data in ordered_payloads():  # 160 bytes per 20 ms of PCMA
        offset16 = phone.samples_out
        pcm = phone.feed(data, start_sample=offset8)
        if pcm:
            change = session.feed(pcm, start_sample=offset16)
            append_once(change.committed)
            replace_display(change.preview)
    offset16 = phone.samples_out
    tail = phone.feed(b"", start_sample=total_samples8, final=True)
    change = session.feed(tail, start_sample=offset16, final=True)
    append_once(change.committed)
    replace_display(())
```

上游提供相对开头的 8 kHz 样本序号和结束样本数，采集时自行保留到达时刻。每包至多 8,000 个输入样本，示例用 160 个以适配会话上限。跨包延续滤波器，不得每包重置。偏移不连续时解码器报错，原状态可用于接收正确的包。结束时调用一次带 `final=True` 的解码，取回尾部。最终输出样本数是输入两倍。用 `phone.clipped` 查看插值饱和次数。无 NumPy 时可用纯 Python，设置 `backend="numpy"` 可要求向量化实现。

插值用 32 个输入样本的后文，需 4 毫秒。20 毫秒分包时，1 秒完整前缀通常要等第 51 包到达。评测首响请从真实采集的分界时刻计时，另列网络、抖动缓冲和解码开销。已完成端点检测的 1 到 4 秒短句也可以把 `pcm` 交给[短句客户端](customer-pool.md)的 `utterance().feed()`，句尾把 `tail` 和 `final=True` 一起提交。

## 对新到的音频做顺序检查

下例假定采集器已把输入转换为单声道 16 kHz PCM16LE。每个包提供独立的起始样本序号和采集完成时刻。时刻使用与消费者相同的单调时钟。跨机器时应在接收端建立可比的时间基准。

```python
from time import monotonic_ns

with model.stream(language="en", beam_size=1, vad_filter=True,
                  vad_parameters={"min_silence_duration_ms": 600, "speech_pad_ms": 180},
                  preview_interval=1., max_preview_tokens=96,
                  max_feed_samples=3200, require_offsets=True) as session:
    for offset, ready_ns, pcm in capture_packets():
        wait_ms = (monotonic_ns() - ready_ns) / 1e6
        if wait_ms > 5000:
            raise TimeoutError("capture backlog")
        change = session.feed(pcm, start_sample=offset, allow_preview=wait_ms <= 100)
        append_once(change.committed)
        replace_display(change.preview)
    change = session.flush(end_sample=total_capture_samples)
    append_once(change.committed)
    replace_display(change.preview)
```

`capture_packets`、`total_capture_samples` 和显示函数由调用方提供。末尾样本总数来自采集端。示例中的 100 毫秒和 5 秒仅用于演示积压处理。默认 API 不要求序号，也不替调用方设置队列或时延门槛。

- `start_sample` 从 0 开始，包含静音，不按字节或毫秒计。已指定的序号必须等于前一次成功返回的 `samples`。开启 `require_offsets=True` 后，每包都要提供序号，空包也一样。无数据结尾用 `flush(end_sample=...)` 校验总长。也可用最后一个有数据的包调用 `feed(..., start_sample=..., final=True)`，这只校验该包起点。
- `max_feed_samples` 可取 1 至 480000。示例每包最多 200 毫秒。过大包、重复包、缺口和错误的结束序号都会在消费前报错，原会话可以从正确位置重试。该检查无法判断同长度的音频内容是否正确。真正的解码错误会关闭会话，禁止盲目追加。退出上下文时未定稿内容会取消。新录音可用 `reset()`，序号和预览计数均从零开始。
- `allow_preview=False` 只推迟本次临时识别。已到达的真实音频仍会被消费，产生的定稿照常返回。没有新定稿时，旧预览可继续显示。恢复允许后，满足间隔的下一次调用即可更新预览。保持 `preview_interval=None` 可完全关闭预览。定稿只追加一次，预览整体替换，不能把每次返回的预览当作新增词。
- `max_preview_tokens` 是可选的单次临时解码新词元上限，需要开启预览，且不能超过显式的 `max_new_tokens` 或模型预算。达到该上限仍没有 EOS 时，放弃本轮全部未完成的临时结果，保留已有的有效显示，`preview_exhaustions` 增加一次。不会提交截断文本或覆盖同次已经确认的结果。下轮重新尝试，定稿继续使用原完整预算。只使用常规间隔且未设置预算时，缺少 EOS 仍会使整次调用失败。其他解码错误一律传播。词元限额不能保证墙钟时延，太小还可能长期无法显示预览。
- `pending_samples` 和 `pending_limit_samples` 描述分段器内部仍持有的 PCM 样本数及其上限。上游待消费数据另计。`preview_rounds` 是自上次重置以来实际进行的预览评估轮数，包括无语音的轮次。一轮可以产生多个临时片段。`preview_interval` 依据已接收的录音样本计算，定稿后参照分段器释放位置重新计时。跨定稿边界的两轮评估可能相距更短，不能当作每秒设备调用次数的硬限制。
- 单个会话顺序使用，同一模型的不同会话会竞争设备。请限制输入队列和显示缓存，按业务要求决定过载时取消会话、请求重传或改做离线识别。调用前检查积压无法中断已经开始的设备工作。`transcribe_stream()` 会按包上限自动细分输入，只返回定稿。需要核验外部序号时使用上面的 `stream()`。

## 分别调节首次预览和停顿后的定稿

一句话刚开始时希望尽快看到内容，持续讲话时却不一定需要每秒重算整窗。若业务上更担心漏掉停顿后的续句，请保留原来的静音门槛，先试以下可选策略。接收、追加和结束方式与上例一致。

```python
from time import monotonic_ns

options = dict(
    language="en", beam_size=1, temperature=0.,
    word_timestamps=True, without_timestamps=True, feature_padding="faster_whisper",
    chunk_length=12, vad_filter=True,
    vad_parameters={"min_silence_duration_ms": 600, "speech_pad_ms": 180},
    preview_interval=3., first_preview_interval=1.2, endpoint_preview_delay=.1,
    max_feed_samples=1600, require_offsets=True,
)
with model.stream(**options) as session:
    for offset, ready_ns, pcm in capture_packets():
        delay = (monotonic_ns() - ready_ns) / 1e6
        if delay > 5000:
            raise TimeoutError("capture backlog")
        change = session.feed(pcm, start_sample=offset, allow_preview=delay <= 100)
        append_once(change.committed)
        replace_display(change.preview)
    change = session.flush(end_sample=total_capture_samples)
    append_once(change.committed)
    replace_display(change.preview)
    print(session.endpoint_previews, session.endpoint_reuses)
```

- 两个新时间均以秒计，默认关闭，需先启用 `preview_interval`。可独立指定。首次预览等待第一段暂定语音的长度达到 `first_preview_interval`，该长度包括 VAD 保留的边缘。没有 VAD 时按整段待处理输入计。首次间隔不能大于常规间隔。之后按常规间隔安排，定稿后重新等待首次预览。首次显示也可能先由停顿或定稿触发。
- `endpoint_preview_delay` 从暂定片段**含右侧填充的末样本边界**开始计算。仅剩一个待判定语音区间，且其后已收到足够新音频时，可以提前算一次完整预览。静音检测、常规间隔和包投递共同决定何时触发。额外检测通常每 100 毫秒录音检查一次，常规间隔更短时按该间隔检查。大包、积压、语音提前结束都会影响实际次数。
- 只有分段器之后确认了同一个起止样本区间，才可直接交付那次计算的完整结果。若说话人继续发声、边界变化或先提交了其他区间，定稿依原规则解码。预览不能写入历史、锁定语言或抢先消耗开头提示。每个会话只保留一个候选，不跨会话共享，关闭和重置都会清空。显示层绝不能根据 `pending_endpoint` 自行定稿。
- 端点复用需要声学 VAD 或显式本地 Silero、单一零温度、与定稿一致的解码预算。可完全省略 `max_preview_tokens`，或为 `max_new_tokens` 和 `max_preview_tokens` 指定相同正整数。只需要短预算预览或正温度重试时，省略 `endpoint_preview_delay`。
- 指定首次间隔或端点延迟后，临时识别即使使用完整上下文也可能因输入很短而一直等不到 EOS。此时整轮预览放弃，`preview_exhaustions` 增加，保留上一次有效显示。定稿若仍未完整结束，调用失败。此保护不能降低已经发生的计算开销。若等待过长，优先检查短输入是否经常耗尽预算。普通话开发样例曾在首次预览等待约 11 秒才放弃结果。先在业务语料上验证常规短预算预览和关闭预览两种模式，再逐项尝试新选项。
- `pending_endpoint` 返回当前候选的绝对样本半开区间或 `None`。`endpoint_previews` 和 `endpoint_reuses` 分别累计进入候选的完整预览、实际被复用的窗口。没有足够停顿或频繁续说时，复用次数可能为零。此时可只用首次预览策略，或完全关闭预览。先检查录音覆盖、首个稳定词、撤回次数、排队和末次交付，具体取舍见[端点对照](engineering-notes.md#whisper-endpoints)。

单层分段可避免误删停顿。采集端按顺序传底层 PCM，由会话统一决定保留哪些样本和如何计时。每个片段解码时不再二次调用 VAD，也不把预览当作上一窗上下文。如果外部已经确定每个完整发话，应当只交付一次该发话或在结束时调用 `flush`。业务层自行移除静音的情况见下文的原音映射。

## 长语音在窗口上限附近遇到讲话

如果录音中有连续讲述、细短停顿或相邻重复词，可以让 `stream()` 和 `transcribe_stream()` 在到达上限时先寻找最近的安静区间。下例从本地文件 `input_file` 只接收定稿，每段按出现顺序处理一次。

```python
for segment in model.transcribe_stream(
    input_file, language="en", beam_size=1, temperature=0.,
    condition_on_previous_text=False, word_timestamps=True,
    without_timestamps=True, feature_padding="faster_whisper",
    chunk_length=12, pause_lookback_ms=5000,
    vad_filter=True, vad_parameters={"min_silence_duration_ms": 600, "speech_pad_ms": 180},
):
    append_once((segment,))
```

- `pause_lookback_ms` 默认 0，沿用原切分策略。可设 1 至 30000 的整数，实际最多回看窗口后一半，且要留出至少 250 毫秒的剩余输入。很小的窗口或回看范围可能找不到候选点。示例的 12 秒和 5 秒仅供起步，先按真实语种和录音复核。
- 声学 VAD 先按原规则寻找端点。仅在整个活动片段被窗口上限截住时，额外按 10 毫秒帧检查相对于两侧语音的音量变化。候选停顿满足 `min_silence_at_max_speech`，并兼顾 `min_speech_duration_ms`。跳过证据不足的停顿。如找不到合适位置，继续按原窗口交付。显式 Silero 有自己的停顿规则，不能叠加该选项。
- 需要完整保留全部样本时，可省略 `vad_parameters` 并设 `vad_filter=False`，此时按至少 100 毫秒的停顿来找切点。两个窗口不共享音频样本，尚未提交的尾部留给下一窗。开启 VAD 后仍可能滤除静音或弱语音。任何模式都不会因两段的文字碰巧相同而自动删词。
- 声学 VAD 的 `min_speech_duration_ms` 用于判断整段发声。流式使用时，最短发声不能超过 `chunk_length` 和 `max_speech_duration_s` 两者中的较小值。若设置冲突，会话在接收音频前报错。离线 VAD 可以先检查完整发声再切块，不受这项限制。一次已经通过判断的长发声因窗口被拆开，保留尾部的第一段不重复套用最低时长。硬切时只有前一窗末帧和下一窗首帧都持续活动，才视作相连。已分离的短噪音仍受时长过滤。这个修复也适用于未开启回看的声学 VAD。
- 可选的 `early_pause=True` 要求开启回看。在同一个允许回看的区间中，已观察到合适的停顿和足够的后续证据时可以马上切开，无需等到满窗。关闭 VAD 时按 100 毫秒录音探测，声学 VAD 仍按其内部时钟探测。早切会改变窗口数量和解码上下文，实测也出现过整条短语音未被识别。默认关闭，务必用相同的真实录音检查覆盖率和错误率。Silero 不支持此选项。
- 若恰好在上限收到最后一个包，开启回看且未提前切开时先保留这一窗。下一个非空包到达后再判断是否需要分段。若直接 `flush`，按完整末窗输出。这样可避免在整窗结束处制造额外短尾巴，但可能多等一次采集投递。请及时结束录音并按时调用 `flush`。
- [长语音边界验证](engineering-notes.md#whisper-boundaries)包含回看效果不佳的条件和实测限制。首字慢时可开预览并监控排队。定稿慢时先检查分段等待和静音门槛。缩短窗口会增加模型调用，也可能影响上下文。优先看首稳定词、撤回量、末次定稿和连续错误率的组合。

## 末词之后仍有语音

如果整段字幕提前结束，先确认音频确实送达，检查 VAD 是否滤掉了后续讲话。对于已送入同一窗口、模型已完整结束输出、末词之后仍有语音的情况，可以单独试验 `retry_tail_ms`。它适用于 `stream()` 和 `transcribe_stream()`。建议先在保留参考文本的本地录音上比较 0 和 2000 毫秒。

```python
for segment in model.transcribe_stream(
    input_file, language="en", feature_padding="faster_whisper",
    chunk_length=12, pause_lookback_ms=5000, retry_tail_ms=2000,
    vad_parameters={"min_silence_duration_ms": 600, "speech_pad_ms": 180},
):
    append_once((segment,))
```

- 默认 0，沿用原有词时间和解码次数。正值须为至少 96 毫秒且小于窗口长度的整数。启用时自动选择 `timestamp_mode="alignment"`、`word_timestamps=True` 和 `without_timestamps=True`，不能同时请求时间戳词元或关闭词时间。保留原有 beam 和特征填充选择。
- 复用已计算的编码器输出，按底层 `add_word_timestamps` 的方式对齐词和标点。即使没有再次识别，词时间和概率也可能改变。允许零时长词。常量输入和不足一个编码步长的片段不产生结果，16 kHz 下为 320 个样本。在普通 `transcribe()` 中单独使用 `timestamp_mode="alignment", word_timestamps=True` 也可选择该词时间，但不会续识。
- 只在定稿时检查。若末词之后出现连续至少 96 毫秒的声学活动，且其结束位置距离末词达到设定值，才将从末词结束至原窗口末尾的原始 PCM 再识别一次。内部停顿照原样保留，尾部纯静音不延长活动证据。该检查在关闭 VAD 或选择 Silero 时也有效，不再对输入进行第二次分段。
- 新识别有内容时，原段结束时间收至末词结束，新段从该处开始，二者同一次交付。保留所有原有文字，不因内容重复删词。没有新结果时保持原段边界。临时结果只包含首轮，确认了预览也可能再追加一段。额外计算若失败，按定稿失败处理，不接收不完整文本。
- 每个原窗口最多再识别一次。持续讲话、细小停顿或过长静音仍可能引起漏字或重复。尤其是已把末词对齐到整窗尾部的情况，续识不会触发。优先调整分段，验证覆盖率、两种计分、重复、末次交付和积压，再决定是否启用。参见[尾部续识验证](engineering-notes.md#whisper-tails)。
- `StreamUpdate.tail_retries` 按本次回复列出 `(原段编号, 续识起始样本, 续识结束样本)`。样本从录音起点计算，结束位置不包含在内。为空表示该次没有续识。该字段不含音频或文本。

### 续识引入额外文字时

若续识减少漏字却在停顿处多写了一段，可在同一组参数中另加 `retry_no_speech_threshold=0.6`，专门检查续识候选。此选项默认关闭，要求已经启用 `retry_tail_ms`，接受 0 至 1 的有限数值。它使用与 faster-whisper 1.2.1 相同的无声判别条件，作用范围限于额外一次识别。原版 `no_speech_threshold` 会对首轮也生效。

- 只有当候选的无声概率**大于**这个值，且平均对数概率**不高于**解码参数 `log_prob_threshold`（默认 −1）时，才放弃追加。若将 `log_prob_threshold` 设为 `None`，只按无声概率判断。原有的 `no_speech_threshold` 是独立的全局选项，保持其现值。放弃追加后原段的文字、边界、编号及后续上下文照旧。计算成本已经发生。
- `session.retry_thresholds` 返回实际使用的两个门槛，未开启时为 `None`。启用后，`StreamUpdate.tail_checks` 对每个续识区间给出 `(原段编号, 无声概率, 平均对数概率)`。若模型未返回候选，两个数值都为 `None`。这也可能是全局判别已过滤该段，不能计入额外规则的拒绝数。定稿计算错误或未得到结束符仍报错。
- 若只想观察分数，可设 `retry_no_speech_threshold=1.0`。任何有效概率都不会超过该值，因此这道判别不会拒绝候选。全局无声判别和声学触发条件仍照常执行。
- 低音量、方言、口音和录音噪声都可能影响分数。请用含这些条件的真实标注录音分组验证。先对照无续识和无过滤续识，再固定续识时长比较有无过滤。检查新增错误、覆盖和末次交付。若有真语音被拒绝，先关闭该选项，保留原始证据排查。

## 手动拼接语音后还原字幕

普通 `model.transcribe(..., vad_filter=True)` 和 `stream()` 的时间已在原录音上，请勿再次映射。只有自行删除静音并拼接 PCM 时才需要下面的转换。语音区间的 `start`、`end` 以样本计，`Word` 和 `Segment` 的时间以秒计。

```python
from dataclasses import replace
from itertools import count
from faster_whisper import decode_audio
from faster_whisper.transcribe import restore_speech_timestamps
from faster_whisper.vad import collect_chunks, get_speech_timestamps

pcm = decode_audio(input_file, sampling_rate=16000)
speech = get_speech_timestamps(pcm, min_silence_duration_ms=600, speech_pad_ms=180)
chunks, metadata = collect_chunks(pcm, speech, sampling_rate=16000, max_duration=30)
ids = count(1)
for chunk, group in zip(chunks, metadata, strict=True):
    if not len(chunk):
        continue
    parts, _ = model.transcribe(chunk, language="en", beam_size=1, temperature=0.,
                                condition_on_previous_text=False, vad_filter=False,
                                word_timestamps=True, without_timestamps=True,
                                feature_padding="faster_whisper")
    for row in restore_speech_timestamps(parts, group["segments"], 16000, sample_exact=True):
        append_once((replace(row, id=next(ids)),))
```

各组分别识别时，每次从该组的压缩时间零点开始，传入本组的 `segments`，无需叠加 `group["offset"]`。若先把所有组拼回一条压缩音轨并一次识别，才使用完整的 `speech`。该例需在内存中保留输入，长时间采集建议直接用前面的流式接口。

默认还原沿用原版的词中点归属和百分之一秒精度，保留压缩音轨上的 `seek`。接缝处的零时长段会保持零时长，避免逆序。原版中点法有时会把词的边缘带到已经删除的静音中。AscendVox 提供 `sample_exact=True` 选项。

- 以整数样本决定归属。词中点恰在接缝时归后一段，两个边缘都限制在这段连续保留的音频内。原音上首尾相接、没有删除任何样本的多个区间视为连续，不会因此裁短词。文字、词元、概率和词序保留。窗口 `seek` 还原到原始 10 毫秒帧序号。可直接调用 `SpeechTimestampsMap.get_original_samples(start_seconds, end_seconds, word=True)` 得到左右样本编号。
- 无词时间的段只能还原整体首尾，可能跨过中间的静音。压缩时间上恰在接缝的非空段尾归前一段，段首归后一段。已被四舍五入而略超过录音末尾的结束时间会收回到末样本边界。
- 限制区间能避免越界，不能判断一个词实际在哪一侧发音。识别器跨接缝合并词时，请用真实标注核对。不要把边缘裁短当作自动提升了词对齐精度。

## 如何回放

在源码或装配目录运行。每次创建新目录，录音、标签、模型和证据保持私有。两份 JSONL 的字段与[同条件评测](whisper-bench.md)相同。

- 输入每行包含 `request_id`、`language` 和 `path`。建议使用相对路径，文件须在清单目录或其下级目录内，不能使用符号链接。只接受同一语言的本地单声道 16 kHz PCM16 WAV，单条最多 120 秒。每次可提供 1 至 512 个互异输入，含插入静音的总时长不超过 1 小时。每个源文件和参考序列形成一个独立计分区间。
- 参考每行包含相同的 `request_id` 和非空 `reference`。同一 ID 只能出现一次。若另含 `language`，它要和输入一致。两份清单各限 4 MiB。按输入清单顺序送入所有音频，默认插入 1500 毫秒静音，不在区间之间重置模型或强制定稿。测试真实连续会议时可按已有标注无损切开原始 PCM，设 `--gap-ms 0` 恢复原时钟。
- 工具校验注册 ID，固定语言、波形来源、温度 0、禁用前文上下文、原版特征填充、整窗解码和词时间，默认贪心。会话先完整预热第一条，再重置。模型只收到 PCM 和约定的语言，参考内容仅在本地计分。默认使用声学 VAD，最短静音 600 毫秒，两侧各填充 180 毫秒。可选 `--vad off` 或 `--vad silero --silero-model "$VAD_MODEL"`。Silero 安装和资产身份见[迁移手册](python-whisper.md#可选的本地-silero-vad)。

```bash
python -B tools/measure_whisper_stream.py run \
  --registered "$MODEL" --expect-id "$MODEL_ID" \
  --manifest "$ORDER" --references "$REFS" --metric wer \
  --device cpu --compute-type float32 --clock projected \
  --packet-ms 100 --preview-ms 1000 --max-preview-tokens 96 --preview-queue-ms 100 \
  --queue-limit-ms 5000 --output "$WORK/stream-cpu"
python -B -S tools/measure_whisper_stream.py review --output "$WORK/stream-cpu"
```

单张已明确授权、可见且完成运行环境核验的 910B3 可按下例独立实测。每次同步调用后执行 NPU 同步。CPU 的数字不能带入新环境。

```bash
python -B tools/measure_whisper_stream.py run \
  --registered "$MODEL" --expect-id "$MODEL_ID" \
  --manifest "$ORDER" --references "$REFS" --metric wer \
  --device 910B3 --compute-type float16 --clock realtime \
  --packet-ms 100 --preview-ms 1000 --max-preview-tokens 96 --preview-queue-ms 100 \
  --queue-limit-ms 5000 --output "$WORK/stream-npu"
python -B -S tools/measure_whisper_stream.py review --output "$WORK/stream-npu"
```

`--clock realtime` 按包的末样本采集完成时刻投递，每次实际等待上一调用结束。计入系统调度和客户端处理对后续投递的影响。`--clock projected` 直接运行同步调用，以实测耗时推算一条串行队列。第一个包按实际样本长度排程，后续包的推算开始时刻取计划到达与上一次完成时刻中的较晚者。后者只作诊断，两种模式都不代表整卡并发容量。均不含加载、读盘、预热、网络、前端展示和离线计分。

加入 `--pause-lookback-ms 5000` 可在声学 VAD 或 `--vad off` 条件下比较回看策略。可在打开 VAD 时用 `--min-speech-ms 600` 验证最短发声时长。对照试验中请保留清单顺序，每次只改一个因素。`--early-pause` 在回看范围内提前找切点。`--first-preview-ms`、`--endpoint-preview-ms` 对应上述两个预览时间，命令行单位为毫秒，0 表示关闭。`--max-new-tokens` 用于设置定稿预算。输入包长 `--packet-ms` 可取 20 至 1000 毫秒，末包允许缩短。`--window-ms` 最多 30000 毫秒。`--preview-ms 0` 关闭预览，需同时去掉预览专属的 `--max-preview-tokens` 和 `--preview-queue-ms`。`--max-preview-tokens` 控制临时解码的词元预算。积压超过 `--preview-queue-ms` 时仅关闭当前包的新预览。未设置时每次都允许预览。超过 `--queue-limit-ms` 时拒绝该次调用并终止试验，保留实际已处理量和失败原因。默认硬上限 5000 毫秒。尾包和单独的 `flush` 共用采集终点，最后一次解码也可能导致结束调用超限。

## 比较两种预览策略

下例以同一设备、注册、顺序、切分和解码选项跑两次。由调用方准备全新的私有输出目录。使用隔离模式时，依赖须安装在该 Python 环境里。若依赖只通过 `PYTHONPATH` 提供，请在可信环境使用 `-B`。上卡时使用对应的 Ascend 环境，两次都指定 `--device 910B3 --compute-type float16`，末条验证也须指定同一设备。

```bash
common=(
  --registered "$MODEL" --expect-id "$MODEL_ID"
  --manifest "$ORDER" --references "$REFS"
)
run=(
  --device cpu --compute-type float32 --metric wer --clock projected
  --window-ms 12000 --gap-ms 1500 --pause-lookback-ms 5000
  --packet-ms 100 --preview-ms 3000 --preview-queue-ms 100
  --queue-limit-ms 5000
)
python -IB tools/measure_whisper_stream.py run "${common[@]}" "${run[@]}" \
  --output "$WORK/base"
python -IB tools/measure_whisper_stream.py run "${common[@]}" "${run[@]}" \
  --first-preview-ms 1200 --endpoint-preview-ms 100 --output "$WORK/trial"
python -IBS tools/compare_whisper_streams.py \
  --baseline "$WORK/base" --trial "$WORK/trial"
python -IB tests/probe_whisper_endpoint_reuse.py "${common[@]}" \
  --device cpu --output "$WORK/trial"
```

`compare_whisper_streams.py` 先独立复算两份证据。默认只允许预览相关参数不同。比较时要求两轮均满足限制、每包保留的样本数和提交元数据一致、按段及连续计分一致。若显式指定 `--allow-code-change`，可在其他条件不变时跨工具和运行缓存版本做回归检查，代码不同时不计算配对时延。修改切分时使用 `--compare-pauses`，此时只允许改动 `--pause-lookback-ms` 和 `--early-pause`，并要求词和字符的按段及连续错误数均未增加。

- `segment_end_ms` 从每个定稿片段的音频末边界起算。`held` 是到本次输入包末尾的音频时长，含等待静音、回看和包内等待。`queue` 是投递等待，`call` 是本次完整同步调用，`delivered` 是以上三个量在每段上相加后的分布。同次调用返回多段时共享调用时长。不要将三个 P95 直接相加。
- `clip_ms` 沿用输入录音时钟。两次覆盖完整、运行版本、逐包提交和计分元数据一致时，`paired_ms` 按输入对应计算试验值减基线值，负值表示该次交付更早。预览策略不同可能导致实际排队准入次数不同。
- `unassigned_tail_ms` 是片段末边界距最后一个可计分词尾的时间。无可计分词时按整个片段计。可用 `--max-unassigned-tail-ms 2000` 要求试验侧最长空白尾部不超过 2 秒。大段静音也能触发该提示，漏字有时也不会留下明显的尾部空白，仍需结合真实参考检查。不要据此自动删改字幕。
- 比较脚本的退出码 0 表示上述约束都满足，1 表示检测到失败或回退，2 表示输入或比较条件不成立。它不会从匿名计数推断文本完全相等。
- 最后一条命令在原环境重新加载模型与输入，严格按记录中的包时钟和预览准入决定重放，再由 `transcribe_stream` 关闭预览并重新分包，在内存中逐字段比较全部定稿，独立核算编辑距离。使用 Silero 时需再次提供 `--silero-model`。只用于小型复核，要求完整字符编辑矩阵规模不超过 800 万个元素。退出码 0 还要求实际发生过复用，1 表示无命中或原证据未通过门槛，2 表示输入、复现或逐项检查失败。身份、时钟与内容验证均不输出原文或词元。

比较续识时，在同一条回放命令上只改 `--retry-tail-ms 2000` 和输出目录。用 `--compare-tails` 单独比较这对结果，不能同时改变预览或切分策略。脚本会把追加段归回原窗口，要求每包原窗口、保留样本数和录音一致，并分别检查词及字符在两种计分下均未退化。若对照本身覆盖不全，即使试验侧补齐了缺口，整体仍返回 1。此时单独查看 `quality_nonregression`、`same_parent_windows` 和两侧覆盖数。上面的复核工具也可用于没有端点预览的续识回放，此时成功退出要求确实发生过续识。

比较无声判别时，两侧都设 `--retry-tail-ms 2000`，只在试验侧加 `--retry-no-speech-threshold 0.6`。回放工具固定对数概率门槛为 −1。仍用 `--compare-tails`，它会额外核对 `same_retry_windows`，确保追加尝试来自相同输入包和样本区间。若没有触发续识，即使比较成功也未验证判别效果。用[弱音与尾字排查](engineering-notes.md#whisper-tails)检查误拒绝。

即使总错误数下降，也要查看判别比较中的 `per_clip_changes`。按词和字符分别汇总有多少条录音的错误数下降、持平或上升，另列删除数增加的条数、在这些录音上增加的删除总数和其中任一侧存在对齐歧义的条数。它们用于定位风险，不改变总错误数的比较规则。某条录音删除数增加时，先结合原音和对应标注检查，最优编辑对齐可能有多种解。

## 在本地核对录音和逐条漏识

有原始清单、录音、标注和预期的模型 ID 时，可以进一步核对回执。下面两条命令都只使用 Python 标准库，不加载权重或连接设备。第一条检查前面按真实节拍回放的 NPU 结果，第二条检查前面的 CPU 预览对照。请给出与测量时相同的设备和时钟。

```bash
python -IBS tools/audit_whisper_stream.py \
  --manifest "$ORDER" --references "$REFS" --expect-id "$MODEL_ID" \
  --device 910B3 --clock realtime --output "$WORK/stream-npu" --include-clips

python -IBS tools/audit_whisper_stream.py \
  --manifest "$ORDER" --references "$REFS" --expect-id "$MODEL_ID" \
  --device cpu --clock projected --baseline "$WORK/base" --output "$WORK/trial" \
  --max-additional-deletions 0 --max-additional-insertions 0
```

工具首先复算匿名事件，再从本地输入重建录音字节、顺序、语言、区间、标注摘要与计划。它还核对测量入口、流式计分模块、流式 API、VAD 和运行包清单这五个文件的组合摘要。默认取本工具所在的源码树或装配目录。若复核同一回执格式的历史版本，另传 `--measured-at "$OLD_STAGE"` 指定当时的完整装配根，只读取上述文件。运行包和工具包本身仍需按交付说明单独校验。该检查不能证明模型实际执行、每条词面相同或回执来源可靠。请保留可信来源的模型 ID、原始回执和包摘要。

- `trial.missing` 是没有非空定稿的区间数。其子集 `missing_with_segment` 表示与返回片段的样本范围有交集却没有归属词，`missing_after_display` 表示曾显示内容但最终消失。两项可以重叠。若误差集中在片段交界，先比较按区间和连续错误数，再回看原音。仅覆盖到音频不能代表完整识别。
- `--include-clips` 按清单从 1 开始编号，提供各条覆盖样本数、定稿交付时延、编辑数和对齐歧义计数。间隔中的词归给前一条，可能出现词已归属但实际片段未覆盖该条录音的情况，见 `assigned_without_overlap`。工具不输出文件名、原始标识、参考内容、识别文本或词元。数字明细也请留在受控环境。
- 传入 `--baseline` 时沿用同一套预览比较规则。改切分用 `--compare-pauses`，改续识用 `--compare-tails`。`paired.common`、`lost`、`recovered` 分别是两侧都有定稿、只有对照有定稿、只有试验有定稿的条数。共同区间上的时延差取试验减对照，负值表示较早。若文字或切分改变，不能将差值解释为等质量加速。
- `paired.edits` 同时统计词和字符。若每条标注都有 `cluster`，`sensitivity` 还给出按组汇总的退化数，以及依次剔除一个组、用剩余参考单元总数重新加权后的错误率差范围，单位为百分点。只有一个组时范围为空。它描述按区间计分对分组的敏感性，不能作为置信区间。只对统计量剔除一组，不会移除录音重新识别。

可在测量前约定额外门槛。默认不设。单侧的 `--queue-budget-ms` 按已观测等待时间检查每次调用，`--max-clip-error-percent` 按计划主指标检查每条录音。成对审核时这两项对两侧都生效。`--max-additional-deletions` 和 `--max-additional-insertions` 只用于成对审核，分别累加每条录音按主指标计算的正增量，不允许其他录音的改善抵消。插入和重复候选并不能证明发生了重复输出，不应据此删词。检查等待时间不会模拟改变预览调度或从中止点恢复。

退出码 0 表示原测量、所选比较及附加门槛都通过，1 表示有有效证据但至少一项未满足，2 表示输入、绑定、计分或比较条件不一致。请以最外层 `passed` 为准。投影时钟通过不能替代按真实节拍测试。

## 阅读证据

输出目录包括运行前冻结的 `plan.json`、去正文的 `trace.json` 和复算后的 `report.json`。保留模型与输入绑定、采样区间、匿名计数及时间，省略原始路径、请求 ID、录音、参考文本、识别文本和词元 ID。标准库 `review` 无需实机、模型、NumPy 或录音，会复算时序、变更计数和指标，并核对摘要及结果。它无法从匿名计数恢复或证明具体词面，摘要也不能代替来源签名。核对实际错误需用原始本地材料重跑。

| 输出字段 | 解释 |
| --- | --- |
| `planned_calls`、`successful_calls`、`accepted_samples` | 按计划包数加一次结束调用计数。失败时保留成功前缀，未完成的录音不给质量结论。 |
| `queue_ms`、`max_waiting_packets` | 相对每包计划投递时刻的等待时间，以及开始处理时已到达且排在本包之后的最多包数。 |
| `service_ms`、`service_by_call_ms`、`reply_lag_ms`、`drain_ms` | 含本地分发开销的同步调用成本、按临时评估和定稿分类的成本、从包到达至回复的时间，以及最后一个真实样本到定稿结束的时间。 |
| `pending_ms`、`preview_rounds`、`preview_exhaustions`、`packets_with_previews_disabled` | 分段待判定音频时长、实际预览轮数、因词元预算不足而放弃的轮数和因积压禁止本次预览的包数。被禁止的包未必正好需要预览。 |
| `tail_retries`、`tail_additions`、`retried_samples` | 仅在启用续识时汇总额外识别次数、实际追加的段数、重复计算的总样本数。计入本次定稿服务时间，不重复计入源录音时长。 |
| `tail_checked`、`tail_filtered` | 启用续识无声判别时，分别为有分数的候选数及其中被过滤的数量。续识次数减有分数的候选数得到空结果次数。离线复核按两个分数重新判定，并检查追加段是否确实存在。 |
| `latency_ms.first_visible` | 首次显示归一化后非空字符，含后来被撤回的预览。起点是该输入文件的第一个样本，不推测真实发声时刻。 |
| `stable_word`、`stable_char` | 事后回看，首个归一化词或字符与定稿一致且此后从未消失或改变的最早回复。实时界面不能提前知道该时刻。 |
| `first_commit`、`last_commit_from_end` | 首次不可撤回结果相对输入起点的时延，以及最后一次相关定稿相对输入终点的有符号时延。负值保留，可能来自尾部静音。 |
| `revisions` | 用公共前缀长度计数，显示发生变化或发生定稿时观察。重复返回同一未更新预览不会稀释撤回比例。外层沿用首屏为预览的统计口径。`all_displays` 还计入第一屏为定稿、随后出现预览的长区间，撤回率分母只包含上一屏可撤回的尾部。 |
| `boundaries` | 首末词与给定录音区间的偏移、跨段和跨录音合并数、落入静音间隔的词，以及相邻定稿末尾与下一段开头的最长重合，最多 8 词或 24 字符。真实重复说话也可能重合，禁止据此自动删词。 |
| `quality` | 词按项目 NFC、大小写折叠及 Unicode 字母、组合记号、数字规则归一，字符去掉分词空隙。词的时间中点归属最近一个已开始的输入，间隔中的词计入前一段。各段分开对齐后累计替换、删除和插入，分母为全部参考单元。`continuous_error_percent` 忽略边界再比一次。`boundary_excess_errors` 为两种计分错误数之差，可用于排查边界归属。 |

`--metric wer` 按词检查，中文等无空格语种可改用 `cer`。词级切分可能与人工分词不同。每个输入的编辑路径矩阵最多 800 万个元素，整批参考或输出各限 10 万个归一字符，超限会拒绝给出质量结论。无输出的区间记作全部删除。百分位用最近秩，同时报告实际观察数，少于 20 条时 P95 即最大值。

通过 `--max-first-ms`、`--max-stable-ms`、`--max-final-ms` 和 `--max-error-percent` 可预先限制首字、主指标首个稳定单元、最后定稿的 P95 及按区间计分的总错误率。退出码 0 代表所有区间都有非空定稿、无错误且满足明确给出的门槛。1 表示中止、区间缺失或越限，2 表示输入、加载、预热或证据检查失败。未设置业务门槛的结果只用于诊断。请另行检查静音误报、真实标注的词界、重叠说话和多路压力。

## 定位失败

- `queue_limit` 表示下一次调用尚未开始，录音已超过约定的等待上限。先检查 `queue_ms`、`max_waiting_packets` 和 `service_by_call_ms`。可固定同一清单关闭预览，或明确设置 `--preview-queue-ms`，比较积压和首字变化。不要删掉失败记录。
- `token_limit` 表示会话因未生成结束符而中断。可重放原始输入并关闭预览，以区分临时输出和定稿。若仅临时识别耗尽预算且启用了保护，查看 `preview_exhaustions` 即可。
- `inference` 或 `invalid_update` 表示运行时异常或返回值时钟、词位置等校验失败。保留私有证据，检查本地模型注册、驱动、内存和服务日志。若要重跑，请从第一包重建独立会话，避免接续部分提交。
- `alignment_limit` 表示已完成识别，但超出计分资源上限。只能报告时序证据。若拆分输入重新计分，需另存计划并记录新增边界。
- 退出码 2 的提示包含失败阶段和错误类别。`review` 依赖三个完整的 JSON 文件。不要在原目录中续写另一次运行的数据。

### 在另一台机器上复核时间

流式记录第二版先累加每次服务的整数纳秒，再换算成毫秒。复核不需要推理环境、音频或标注。第一版在累加前转换成浮点毫秒，Python 3.11 和 3.12 有时得到不同的末位数字。新工具读取旧记录时只允许这两种历史算法从每一包耗时复算的精确值。其他字段和摘要仍须完全一致。
