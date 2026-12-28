# CosyVoice 2 电话音频

电话网关常用 8 kHz 单声道音频。若需要降低服务到网关的流量，请在 [HTTP 合成](cosyvoice2-http.md)时选择输出格式。在接收端转换已经传输的 24 kHz 音频时，只能节省后续链路的带宽。

## 在浏览器中核听

启用 `--studio` 并打开 [试听页](http://127.0.0.1:8000/studio)。一次合成完成后，选中播放区的 `Original · 24 kHz`、`Call · 8 kHz μ-law` 或 `Call · 8 kHz A-law`。切换时保留播放位置，便于复听相同的人名、短码和金额。页面仅在本地转换原声，下载 WAV 得到对应采样率的单声道 PCM16。电话模式还可下载 `.ulaw` 或 `.alaw` 裸码流，适用于网关对接前的本机调试。网页始终从服务器接收 24 kHz 原声。要测试低带宽传输，请直接请求下表的电话格式。

移动应用若自带 Ogg Opus 播放器，也可直接请求[移动端输出](cosyvoice2-http.md#移动端-ogg-opus)，使用 24 kHz 源音频。下面列出定长电话分包适用的格式。

## 选择格式

整段文本可在 `POST /v1/tts` 或[原版表单](cosyvoice2-http.md#原版表单接口)请求中添加 `X-Audio-Format`，整段返回和 `stream=true` 均可用。[增量文本](cosyvoice2-duplex.md)请将该头放在 `GET /v1/tts/stream` 上，创建、追加和取消请求都不带该头。下表仅计音频净荷，实际线路还要计入传输协议开销。

| 请求格式 | 响应 Content-Type | 采样率 | 字节 / 帧 | 净荷码率 | 20 ms 音频 |
| --- | --- | ---: | ---: | ---: | ---: |
| 省略 | `audio/pcm` | 24 kHz | 2 | 384 kbit/s | 960 字节 |
| `mulaw` | `audio/basic` | 8 kHz | 1 | 64 kbit/s | 160 字节 |
| `alaw` | `audio/pcma` | 8 kHz | 1 | 64 kbit/s | 160 字节 |
| `pcm_s16le` | `audio/pcm` | 8 kHz | 2 | 128 kbit/s | 320 字节 |

三种电话格式都返回 `X-Sample-Rate: 8000`，`X-Audio-Format` 与选择一致。`pcm_s16le` 表示小端有符号 16 位线性采样。µ-law 和 A-law 是 [ITU-T G.711](https://www.itu.int/rec/T-REC-G.711/en) 的两种编码，按网关协商结果选择。两种接口省略格式头时均维持原有 24 kHz PCM。

下面的示例使用本机回环服务和已注册的声线。根据部署配置添加鉴权，换成实际声线代号。

```sh
curl -fsSN --http1.1 http://127.0.0.1:8000/v1/tts \
  -H 'Content-Type: application/json' -H 'X-Audio-Format: mulaw' \
  --data '{"text":"Welcome. Please choose your language.","voice":"demo","mode":"cross_lingual","stream":true}' \
  | ffplay -nodisp -autoexit -f mulaw -ar 8000 -i -
```

响应体是连续的原始媒体字节。HTTP 分块长度与电话包长度无关。接入 [RTP](https://www.rfc-editor.org/rfc/rfc3551#section-4.5.14) 时，网关按约定帧长重新分包、添加头、计时发送，并按网关协议处理最后不足一包的采样。每个 20 ms 的 8 kHz 包推进 160 个时间戳单位。服务不会生成 WAV 头、RTP 头或为电话包补齐整段静音。只有收到正常结束标记后才能把录音标为完整。

## 用 Python 客户端接收电话音频

使用提供 `telephony` 方法的[独立客户端](cosyvoice2-client.md)。下例只核对完整帧数。业务代码可在循环内将字节交给网关的分包器。

```python
from ascendvox_tts import TTSClient

client = TTSClient("http://127.0.0.1:8000")
with client.telephony("Please hold.", voice="demo", codec="mulaw") as stream:
    total = sum(len(packet) for packet in stream)
    print(stream.complete, stream.frames, total)
```

## 接入固定时长的电话网关

Node.js 服务可参考[电话网关示例](cosyvoice2-gateway.md)，按 20 ms 发送 G.711 帧，复用同一通话的 RTP 计数器，来电打断时停止播放。调用方负责线路协商、媒体传输和接收端听评。

整句电话音频可直接传给[定长分包工具](cosyvoice2-frames.md)。若文本仍在生成，使用 `client.duplex(first, voice="demo", codec="mulaw")` 创建会话，接收线程将 `session.audio()` 交给 `telephony_frames`，发送线程继续追加文字。见[并行发送与接收](cosyvoice2-client.md#文字尚未生成完)。每包默认 20 ms，支持 μ-law、A-law 和 8 kHz PCM16。发送节奏由网关负责。

## 使用核听过的数字录音

0.6.0 起可用 `SpokenKeypad` 在本地按顺序播报数字、星号、井号和国际区号开头的加号。适合需要保留前导零和重复数字的业务。每个按键用一段已经核听的录音。可以选用经授权的当地录音，也可以先用同一声线逐个合成。特别短的模型输出可能漏读或重复，请先试听每一个片段。

下例使用独立客户端。用源码或装配目录时把导入改为 `from sdk.tts_client import SpokenKeypad, telephony_frames`。准备一个仅含已确认录音的本地目录。示例文件名可以替换。

```python
from pathlib import Path
from ascendvox_tts import SpokenKeypad, telephony_frames

root = Path("spoken-keys")
names = "zero one two three four five six seven eight nine star hash plus".split()
files = {key: root / (name + ".wav") for key, name in zip("0123456789*#+", names)}
bank = SpokenKeypad.from_wavs(files, codec="mulaw", gap_ms=80, group_gap_ms=220)
audio = bank.telephony("*000*02#")
for frame in telephony_frames(audio):
    assert len(frame) == 160
```

- 输入为 24 kHz 单声道 PCM16 WAV，每段不超过 5 秒。也可将 `{符号: PCM16LE 字节串}` 交给 `SpokenKeypad(clips)`。只须提供实际使用的符号。录音的语种、音色、读法和音量由提供者决定。
- 支持数字、`*`、`#` 和开头的 `+`。相邻组以单个空格或短横线隔开，例如 `+233 012340567`。传字符串，保留前导零。缺少录音或格式不合法时，调用时直接报错，未输出任何片段。播报产生语音，无拨号行为。
- 初始化时按 10 ms 窗口裁去首尾低能区，保留约 20 ms 余量，边界加短淡入淡出，再按指定的电话编码预计算。数字间和分组间增加的停顿分别由 `gap_ms`、`group_gap_ms` 控制。准备后可重复使用，具体数字串不发给合成服务器。
- `bank.pcm(sequence)` 提供 24 kHz PCM16LE，`bank.telephony(sequence)` 提供 8 kHz 编码音频。两者返回可重复迭代的字节块集合。每个声线和编码各建立一个实例。若还需在前后播放提示语，用相同编码接续后再统一分包。播放节奏由网关控制。
- 按序拼接能固定实际输出的片段，但人耳和回读器仍可能混淆数字。对真实线路复核连号、首末位、星号和井号。请避免将真实账户号或验证码放进调试记录。

## 在本地播报奈拉和塞地金额

从客户端 0.7.0 起，`SpokenAmount` 用同一位说话人的已审录音拼读英文金额，适合回读余额和支付金额。输入 `minor_units` 是 **整数** kobo（NGN）或 pesewas（GHS），范围 0 至 99,999,999,999。例如 120540 表示 1,205.40 塞地。应用负责选择币种并传入精确金额。不要从浮点金额直接截断换算。

为每个音色和币种准备一个目录。以下示例使用 24 kHz 单声道 PCM16 WAV，每个文件最长 5 秒，输出不含文件头的 8 kHz G.711 μ-law 音频。

```python
from pathlib import Path
from ascendvox_tts import SpokenAmount, telephony_frames

currency = "GHS"
paths = {key: Path("voices") / f"{key}.wav"
         for key in SpokenAmount.vocabulary(currency)}
bank = SpokenAmount.from_wavs(paths, currency=currency, codec="mulaw")
print(bank.plan(minor_units=120540))
with open("example.ulaw", "wb") as out:
    for frame in telephony_frames(bank.telephony(minor_units=120540)):
        out.write(frame)
```

`vocabulary` 给出覆盖全部金额的文件名（不含后缀），NGN 共 34 个，GHS 共 36 个。数字文件按数值命名，如 `20.wav` 读 “twenty”。按需增加 `205.wav` 等完整数字组，可保留常用金额的连读。仅需部分词表也可以，`plan` 会在播放前检查整笔金额。零值读主币，仅有辅币时省略零主币。`pcm` 直接返回 24 kHz 音频块。

客户端只在内存中组合录音，调用时金额不会发送到语音服务。正式使用前，让当地听众在实际电话线路上复听金额、币种、单复数和停顿，尤其注意 13 和 30、15 和 50 等易混数字。

## 在 Python 中转换 24 kHz 音频

在源码或服务运行包内使用 [TelephonyEncoder](../audio/telephony.py)，只需 Python 标准库。每段音频单独建立一个实例。输入是 24 kHz 单声道 PCM16LE 字节，不能重复转换已经编码的电话音频。以下函数可接收本地 `model.synthesize(...)` 或 [Python HTTP 客户端](cosyvoice2-client.md)的默认 PCM 迭代器。

```python
from audio.telephony import TelephonyEncoder

def convert(pcm_chunks, codec="alaw"):
    encoder = TelephonyEncoder(codec)
    for chunk in pcm_chunks:
        payload = encoder.feed(chunk)
        if payload:
            yield payload
    tail = encoder.finish()
    if tail:
        yield tail
```

- `feed` 保留跨包状态，可以在单个采样的两个字节之间切分。暂时返回空字节串时继续送入数据。
- 正常结束时调用一次 `finish()` 并发送其返回值。若最终输入停在半个 16 位采样，调用会抛出 `ValueError`。取消或上游失败时直接丢弃该实例。
- 输入共 `N` 个完整采样时，输出为 `(N + 2) // 3` 帧。每帧字节数见 `encoder.sample_width`。首尾以零延拓，滤波器的前瞻为 60 个输入采样，即 2.5 ms。实际首包还受上游分块、推理、编码时间和网络影响。
- 先用 121 抽头 Blackman 窗低通滤波器抑制混叠，按 3 倍抽取，再执行可选的 G.711 压扩。语音中高频信息会减少。交付前应在实际网关核听数字、辅音、专名和口音，尤其留意重复转码。

## 复核

在仓库根目录运行 `python -B -S tests/test_cv2_telephony.py`。使用 `--stage 导出目录` 可改为检查已装配的模块。测试用直接整数卷积独立复核分包结果，并用 3400 Hz 通带信号和会混叠到同一频率的 4600 Hz 信号检查滤波。

开发时在本地 CPython 3.12.14 上，把全部 65,536 个 int16 值分别与标准库 `audioop.lin2ulaw`、`audioop.lin2alaw` 的 16 位输入结果比较，每种 0 处差异。运行和单测都不依赖 `audioop`。另以峰值 20,000 的 200 ms 余弦波输入，忽略首尾各 5 ms 后，3400 Hz 电平变化约 −0.001 dB，4600 Hz 混叠分量约 −78 dB，均相对输入有效值。这些是单声道线性滤波结果，尚未覆盖真实运营商网络。
