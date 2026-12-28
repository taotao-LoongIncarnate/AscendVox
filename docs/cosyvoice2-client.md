# 通过 Python 调用 CosyVoice 2 HTTP 服务

已有[运行中的服务](cosyvoice2-http.md)和经授权的声线 ID，即可在 Linux 上用 Python 3.11 或 3.12 接收音频和下载 WAV。独立安装包 `ascendvox_tts` 只用标准库，客户端不需要模型、昇腾驱动、PyTorch 或 NumPy。完整文字与增量文字使用同一个客户端。常用接口发送文字、指令和注册声线名。只有显式调用下文的单次参考音接口会发送录音。

## 安装独立客户端

向部署方取得 `ascendvox_tts-0.15.0-py3-none-any.whl` 及通过独立可信渠道确认的 **wheel 文件摘要**，将后者赋给 `WHEEL_SHA256`。在装有 pip 的新虚拟环境中从本地文件安装。下例在 Linux 上通过标准输入传给 pip 一条带摘要的依赖记录。

```bash
cd /srv/client/wheels
python3 -m venv /srv/client/venv
PY=/srv/client/venv/bin/python
printf './ascendvox_tts-0.15.0-py3-none-any.whl --hash=sha256:%s\n' "$WHEEL_SHA256" |
  "$PY" -I -B -m pip --isolated --disable-pip-version-check --no-cache-dir install \
  --no-index --no-deps --only-binary=:all: --require-hashes -r /dev/stdin
"$PY" -I -B -c 'from ascendvox_tts import TTSClient'
```

使用源码或装配好的运行包时，也可从源码根目录或包内的 `app` 目录运行，改用 `from sdk.tts_client import TTSClient, TTSClientError`。SDK 总入口 `sdk.open_tts_client(...)` 接受相同的构造参数。这些入口来自同一实现。

## 按当前模型预览读法和分句

Studio 中选择 **Ghana** 或 **Nigeria**，输入完整文本，点击 **Check reading**。服务只收到正文与读法选项，用当前分词器和已加载的发音词典返回各段文字及词元数。检查读法不需要提交参考录音，也不会启动语音合成。修改正文或语言后重新检查。

```python
reading = client.preview_text("Ama, collect GHc 20.05 on 02/03/2027.", text_language="en-GH")
for part in reading["segments"]:
    print(part["tokens"], part["text"])  # 只对虚构样例打印
```

上述金额应为 20 塞地 5 比塞瓦，日期为 2027 年 3 月 2 日。返回的 `lexicon` 表示是否加载了词典。该方法需要 0.15.0 客户端和配套服务，本地模型 `CosyVoice2.preview_text` 也返回相同结构。离线的模块函数 `ascendvox_tts.preview_text` 只做规则展开。增量文本的处理时机不同。实际发音、漏读和口音仍需听取音频确认。

## 用常驻服务处理多份订单

保持服务运行并注册好订单内的音色。参照[配套命令行示例](../deployment/cosyvoice2/CLIENT.md#submit-orders-to-a-running-service)，客户端可将多份 JSONL 交给常驻服务，沿用每行的语言、音色和种子。请使用非流式行和新的输出目录。只发送各有效行的合成参数，WAV 和报告保存在客户端。默认两路并发。大量离线合成建议安排专用服务，避免占用通话容量。

Python 调用 `client.save_batch(["morning.jsonl", "evening.jsonl"], "result", workers=2)`，也可只传一个路径。返回值和 `report.json` 按输入顺序列出结果，多文件合计见 `summary.json`。附带模板的命令行还会生成 `index.html` 试听页。失败行保留原序号，命令返回非零，可换新目录单独重试。耗时包含网络和写盘，不含服务启动和闲置。

## 加纳和尼日利亚的日期、金额和号码

配套客户端 0.15.0 和服务可用 `text_language="en-GH"`（加纳）或 `"en-NG"`（尼日利亚）。SDK、表单、JSONL、Studio 和双向流共用读法。两者都把 `02/03/2027` 读作 3 月 2 日，须用四位年份。不同日期习惯混合时，请先转为 ISO 日期。两种模式只改变文字读法，音色与口音取决于模型和参考音。

`GHc 20.05` 表示 20 塞地 5 比塞瓦，`NGN 2.5k` 表示 2500 奈拉。千位简写须带明确货币前缀。当前加纳塞地建议使用 `GHS`。历史金额请在业务侧完成换算。带有 `Account No.`、`Ref:` 等标签的号码按位读，保留开头的零。`to` 等提示词之后的本地电话按所选国家处理。

在部署包用 `--batch examples/markets.jsonl` 配合参考录音和输出目录，可生成八条试听。交给当地听者复核姓名、日期和费用。关键交易数字可用已核听的固定录音。

### 在发起请求前预览读法

在 `client` 目录用 Python 3.11 或更高版本执行。脚本和 wheel 放在一起即可，不需要安装依赖、模型、服务或密钥。

```bash
printf '%s\n' 'Pay NGN 2.5k by 02/03/2027.' |
  python3 -IBS say.py --preview --text-language en-NG
python3 -IBS say.py --preview-order ../examples/markets.jsonl
```

第一条命令显示 2500 奈拉和 3 月 2 日的英文读法。第二条按输入顺序输出 JSONL，每条含从一开始的行号、读法选项和预览文本。已安装 wheel 时也可调用 `ascendvox_tts.preview_text("GHc 20.05", text_language="en-GH")`。预览内容包含订单正文，注意保密。服务端自定义词典、分句和模型处理在此之后才执行。实际发音请核听成品。

## 移动网络上的 Ogg Opus

从 0.12.0 起可让配套服务直接编码，保持 24 kHz 单声道输入。传给播放器的是 **Ogg Opus**，`sample_width` 为 `None`。下载可用以下方法，返回值是原始 24 kHz 采样帧数。已有文件不会被覆盖。

```python
from pathlib import Path
from ascendvox_tts import TTSClient

client = TTSClient("http://127.0.0.1:8000")
n = client.save_opus("Your parcel is in Accra today.", Path.home() / "parcel.opus",
                     voice="demo", mode="cross_lingual", text_language="en")
print(n / 24000)
```

实时接入用 `with client.opus(text, voice="demo") as audio`，将每轮迭代返回的整页按顺序交给同一个 Ogg 解码器。前两页是标识和注释，计时要以拿到足够解码音频为准。解码器可能输出 48 kHz。SDK 的 `frames` 统一按源采样率扣除编码器前导和补尾。`synthesize_reference`、`convert_voice` 和 `duplex` 也接受 `codec="opus"`。只有流正常读到末尾才表示成功。

服务端使用套件已有的 SoundFile 和 libsndfile，编码目标约 20 kbit/s，实际网络预算还需计入封装、变码率与传输协议。HTTP 返回 501 时请检查服务端的 Opus 编码支持。电话中继按网关协商用 [G.711](cosyvoice2-telephony.md)。Ogg 页不能直接交给电话定长分包工具。

## 用一段录音合成一次

客户端 0.8.0 起可使用 `synthesize_reference` 流式接收，或 `save_reference_wav` 写入新文件。先在服务端启用 [`--cosyvoice-api`](cosyvoice2-http.md#原版表单接口)，在受信任的服务上用获授权的录音进行测试。只接受 WAV 字节和对应的文字。录音、文件路径和远端网址有明确区别，Python 客户端只发送显式传入的字节。

```python
from pathlib import Path
from ascendvox_tts import TTSClient

client = TTSClient("http://127.0.0.1:8787", token_file=Path.home() / ".local/share/ascendvox/cv2/token")
reference = Path("approved.wav").read_bytes()
transcript = Path("approved.txt").read_text(encoding="utf-8").strip()
client.save_reference_wav(
    "Ama, your refund is GH₵35.50.", "refund.wav",
    wav=reference, prompt_text=transcript, text_language="en", seed=1111,
)
```

跨语言时改用 `mode="cross_lingual"` 并省略 `prompt_text`。指令模式使用 `mode="instruct2"` 和 `instruct_text`。每次重新处理录音，默认响应为 24 kHz。多次使用同一音色时，采用注册声线可省去每次传输和提取的开销。

## 把一段语音转换到另一种音色

服务端启用 `--cosyvoice-api`，客户端使用 0.9.0 或更高版本。两份录音都需取得授权。源录音提供说话内容，参考录音提供目标音色。沿用上例的 `client` 和 `reference`。

```python
source = Path("source.wav").read_bytes()
frames = client.save_converted_wav(source, reference, "converted.wav", seed=1111)
print(round(frames / 24000, 2))
```

实时播放时用 `with client.convert_voice(source, reference) as audio:`，迭代 `audio` 得到 24 kHz 单声道 PCM16LE。两种调用都默认流式输出。若需改语速，传入 `stream=False, speed=1.1`。录音一次上传，流式选项只控制输出。

## 保存一条语音

[一键启动的服务](../deployment/cosyvoice2/README.md#一键启动)默认发布在同机 `http://127.0.0.1:8000`，所有接口均需要令牌。把示例中的 `demo` 换成服务已注册的声线。使用部署方提供的受保护令牌文件，建议权限 0600。只在服务明确未启用鉴权时省略 `token_file`。

```python
from ascendvox_tts import TTSClient, TTSClientError

client = TTSClient(
    "http://127.0.0.1:8000",
    token_file="/srv/client/secrets/token",
    timeout=340,
    max_audio_seconds=120,
)
frames = client.save_wav(
    "欢迎使用语音合成。",
    "/srv/client/audio/welcome.wav",
    voice="demo",
    stream=False,
    speed=0.95,
    seed=1111,
)
print(round(frames / client.sample_rate, 3))
```

`save_wav` 返回采样点数。请先准备专用输出目录，文件名必须全新，路径不经过符号链接，输出位于软件目录外。下载时分块写入同目录的 0600 临时文件。收到完整结束标志、验证音频并封好 WAV 文件头后，才以硬链接原子发布。并发创建同名文件时保留已有文件。失败会清理本次临时文件。支持小端 Linux 和允许硬链接的文件系统。

## 边收边播

以调用方自己的播放器作为 `play` 回调。每次传入一段非空、完整采样点对齐的字节串，格式为 24,000 Hz 单声道有符号 PCM16LE，无 WAV 头。单次最多 65,536 字节。网络包大小与模型分包无固定对应关系。

```python
def speak(client, text, play):
    with client.synthesize(text, voice="demo", seed=1111) as audio:
        for packet in audio:
            play(packet)
        return audio.frames
```

- 客户端可复用。每次 `synthesize` 产生独立的单次迭代器，第一次取包才发送请求。一个迭代器只允许一个读取线程。其他线程可调用 `audio.cancel()` 或 `audio.close()` 中断已建立的连接。提前退出 `with` 同样会关闭流。
- `audio.frames` 统计已经交给调用方的采样点。仅在读完完整结束标志后，`audio.complete` 才为真。即使收到了可播放的前几包，后续仍可能报错。已播放的音频无法撤回。
- 普通合成和 WAV 下载均默认 `stream=True`，此时 `speed` 只能为 1。调整速度时显式指定 `stream=False`，可取 0.5 至 2。两种模式都按 HTTP 分块接收，无需在客户端收齐全文音频才处理。
- 0.3.0 起，`synthesize`、`save_wav` 和 `telephony` 可传 `text_language="en"` 或 `"zh"` 指定完整目标文本的数字读法。例如 `Adé, your refund is ₦20.05.` 可指定英语。默认 `"auto"`，向旧服务器发送时省略此字段。增量输入默认沿用原始分词，0.11.0 起可[指定展开语言](#文字尚未生成完)。
- `voice` 必填。`mode` 取 `zero_shot`、`cross_lingual`、`instruct2` 或 `sft`，默认 `zero_shot`。只有 `instruct2` 接受并要求非空 `instruct_text`，最多 1,024 字符。`seed` 可省略，指定时为 0 至 2⁶³−1 的整数。正文最多 4,096 个 Unicode 字符，请求体最多 65,536 字节，服务可设更小上限。

## 对接电话系统

客户端 0.2.0 起可调用 `telephony` 请求服务端直接输出 8 kHz 单声道数据。默认是 G.711 μ-law，可选 `alaw` 和 `pcm_s16le`，均为裸码流。每个返回块含完整采样，分块长度随网络而变。使用 [telephony_frames](cosyvoice2-frames.md) 将网络分块转成固定时长负载。例如 20 ms 的 μ-law 负载为 160 字节。参见[电话格式与分包](cosyvoice2-telephony.md)。

```python
with client.telephony("Your parcel is ready.", voice="demo", codec="mulaw") as audio:
    with open("notice.ulaw", "xb") as destination:
        for chunk in audio:
            destination.write(chunk)
    print(audio.sample_rate, audio.frames, audio.complete)
```

0.10.0 客户端和配套的新服务支持 `synthesize_reference` 和 `convert_voice` 直接请求电话音频。输入仍为原采样率的高质量 WAV。保存 WAV 的方法固定为 24 kHz，省略 `codec`。

```python
from ascendvox_tts import telephony_frames

with client.synthesize_reference("Your parcel is in Accra.", mode="cross_lingual",
                                 wav=reference_bytes, codec="alaw") as audio:
    for packet in telephony_frames(audio):
        send_to_gateway(packet)

with client.convert_voice(source_bytes, reference_bytes, codec="mulaw") as audio:
    for packet in telephony_frames(audio):
        send_to_gateway(packet)
```

这里的 `send_to_gateway` 是调用方的发送函数。每个网络流完成后再复用通话资源。`synthesize` 和 `save_wav` 仍为原生 24 kHz。若连接旧服务，收到非预期格式会报错。上例由调用方创建文件，中途失败时要丢弃部分数据。

从 0.6.0 起还可用 [SpokenKeypad](cosyvoice2-telephony.md#使用核听过的数字录音) 在本地按顺序播放已核听的数字与符号。播放时不依赖 HTTP 服务。0.7.0 新增 [SpokenAmount](cosyvoice2-telephony.md#在本地播报奈拉和塞地金额)，可直接使用整数 kobo 或 pesewas。

## 文字尚未生成完

从 0.11.0 起，配套服务允许在创建会话时一次性指定 `text_language="en"` 或 `"zh"`。例如上游依次发来 `["Your refund is GH", "₵35.", "50."]`，英文模式会保留没收齐的金额，先提交前面完整的词。保留原文空格。数字后尚无完整单词或标点时，请及时发送最后一段和结束标记。默认 `auto` 仍逐段传入原文。

`client.duplex` 复用[双向会话](cosyvoice2-duplex.md#python-实时输入)。只需提供普通端点地址，客户端会选择增量接口。首段文字必须非空。读取与发送并行，让后端在等待下段文字时也能输出已有的音频。

```python
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from ascendvox_tts import telephony_frames

def speak_parts(client, parts, play, *, codec=None, text_language="auto"):
    pieces = iter(parts)
    with client.duplex(next(pieces), voice="demo", seed=1111, codec=codec,
                       text_language=text_language) as session:
        def receive():
            with closing(session.audio()) as audio:
                packets = telephony_frames(audio) if codec else audio
                for packet in packets:
                    play(packet)

        with ThreadPoolExecutor(max_workers=1) as workers:
            reader = workers.submit(receive)
            try:
                for text in pieces:
                    if reader.done():
                        reader.result()
                    session.send(text)
                session.send(final=True)
                reader.result()
            finally:
                session.cancel()
```

默认 `codec=None` 仍输出 24 kHz PCM16LE。给上面的函数传入 `codec="mulaw"`、`"alaw"` 或 `"pcm_s16le"` 时，GET 连接接收服务端编码的 8 kHz 电话音频，示例按 20 ms 分包。比如 `speak_parts(client, ["Your order", " is ready in Accra."], queue.put, codec="alaw")`。队列和网关负责按时播放。读取器 `audio` 提供 `codec`、`sample_rate` 和 `sample_width`，也可以直接消费变长片段。发送失败时不会补齐未满的尾包。

增量接口固定流式输出和正常速度。最后一次发送确认和音频接收均须成功。若发送确认丢失或接收失败，客户端取消会话，错误可能先到达任一线程。请分别限制上游文字生成和下游播放器等待时间。

## 连接和失败处理

- 地址可为服务根地址或以 `/v1/tts` 结尾的完整端点，支持代理路径前缀。明文 HTTP 只接受回环 IP 或 `localhost`，后者固定为 `127.0.0.1`。其他地址须用 HTTPS，例如 `https://tts.example.org/speech/v1/tts`。使用系统信任根校验证书，不跟随重定向，不接受 URL 凭据、查询串或片段。
- 每次请求单独建立连接。默认使用 HTTP/1.1、`audio/pcm`、`X-Sample-Rate: 24000` 及 `Transfer-Encoding: chunked`，无 `Content-Length`、压缩、块扩展或尾部字段。电话模式校验[指定编码的响应头](cosyvoice2-telephony.md#选择格式)，并按 8 kHz 读取。网关需关闭缓冲、压缩及自动重试。客户端会跨块拼接拆开的 16 位采样。空流、PCM16 尾部剩余单字节或结束标志缺失均失败。
- `timeout` 默认 340 秒，上限 86,400 秒。普通请求从首次取包、读完令牌文件后开始计时，双向会话从进入上下文开始计时。计时覆盖等待首包和接收，不能强制中断系统域名解析、尚未建立的连接、文件 I/O 或调用方阻塞的回调。`max_audio_seconds` 默认及最大为 3,600 秒，最小为一个 24 kHz 采样点，按原生采样率向下取整为 `N` 个采样。两种电话入口的上限均为 `(N + 2) // 3` 个 8 kHz 采样，网关本地补齐的静音不计入。
- 捕获 `TTSClientError` 时以 `str(exc)` 读取固定错误码。`http_401` 检查鉴权，`http_429` 和 `http_503` 检查容量，`deadline_exceeded` 表示超时，`cancelled` 表示主动中断，`audio_too_long` 表示超过音频上限。`invalid_audio_headers`、`invalid_chunk`、`incomplete_audio` 和 `transport_failed` 均不能算完整交付。`output_exists` 表示目标已存在。客户端不会自动重试。
- 原始文字会发给指定的服务。仅连接可信端点。客户端不记录请求正文、鉴权头和音频，也不回显服务的错误正文。应用和反向代理应采用相同的日志规则。

## 部署方离线构建与复核

从受信任的本版源码根目录执行。输入为[装配工具](../deployment/cosyvoice2/package.py)生成的完整代码包，可含目标机依赖轮子。`RELEASE_SHA256` 必须来自发布方独立确认的 `SHA256SUMS` 文件摘要。此值与客户安装时用的 `WHEEL_SHA256` 不同。输出父目录须存在，输出目录须全新，位于源码和输入包之外。

```bash
python3 -I -B -S deployment/cosyvoice2/client.py --package /srv/out/cv2-code \
  --expect "$RELEASE_SHA256" --output /srv/out/client
```

[构建工具](../deployment/cosyvoice2/client.py)验证整个目录、运行清单、如有的依赖轮子和九份客户端源码的已登记摘要。它仅将 SDK 中五条指定的内部绝对导入改成包内相对导入，并复核依赖。生成物只有 `ascendvox_tts` 下的九个 Python 模块和标准 `.dist-info` 元数据，不会安装顶级 `sdk`、`models`、`core` 或 `tools`。命令打印轮子本身的 SHA-256。请通过独立可信渠道交付摘要。

```bash
python3 -I -B -S tests/test_cv2_client_package.py
python3 -I -B -S tests/test_cv2_client.py --stage /srv/out/cv2-code
python3 -I -B -S tests/test_cv2_duplex.py --stage /srv/out/cv2-code
python3 -I -B -S tests/test_cv2_lifecycle.py --stage /srv/out/cv2-code
```

2026-12-26 在 Linux 上用标准库和合成 PCM 验证。独立打包 9 项、装配后普通客户端 20 项、双向会话 23 项、连接生命周期 8 项均通过。`ascendvox_tts-0.1.0-py3-none-any.whl` 为 34,745 字节，重复构建得到 SHA-256 `01f8ae75104b9c9921e0edd86473ef5489b3f8f436cd168d24473e91eab9a27c`。另在临时虚拟环境中按文档用 pip 离线安装，普通合成、WAV 下载和增量会话三个示例均通过本机回环，修改轮子一个字节后安装被拒绝。未连接外部 TLS 服务或使用真实录音、模型和设备。

0.3.0 新增 `text_language`，0.4.0 增加网关定长分包，0.5.0 支持增量输入时直接取电话音频。0.6.0 新增本地数字播报。Linux 工作区构建的 0.6.0 客户端为 50,279 字节，SHA-256 为 `f2495d0b127685f470496882e2fd03435073b84308553025775decf2a2260a91`。使用原始 wheel 路径和解包目录两种入口，均通过 24 kHz 流、WAV 写入、8 kHz μ-law 和增量会话回环。此摘要对应本次构建。发行方变更源码或版本后，需要重新取得相应摘要。

0.7.0 新增本地金额播报。当时的 `ascendvox_tts-0.7.0-py3-none-any.whl` 为 54,191 字节，SHA-256 为 `45bd5cc854b13b2b294d20c2a81e6dc35dbd8fc757a75dcd75021573632f5bcd`。本地金额模块使用调用方提供的录音，金额留在本地。

0.8.0 增加单次授权 WAV 上传，支持三种合成模式。`ascendvox_tts-0.8.0-py3-none-any.whl` 为 57,831 字节，SHA-256 为 `ba4a774ea8735418905ce0eed6a1b3ddc8a51255e4cf75f7e809ea37b2fa5bbc`。

0.9.0 新增声音转换流和 WAV 导出。对应 `ascendvox_tts-0.9.0-py3-none-any.whl` 为 59,587 字节，SHA-256 为 `d33feebe3e1e835ea8a66ee792e992de90d3c6151817d42743f2329e1afef8e1`。

0.10.0 新增随请求上传参考音和声音转换的电话输出。`ascendvox_tts-0.10.0-py3-none-any.whl` 为 59,842 字节，SHA-256 为 `acdfb1cd210e89a1cd44294d87e0ef78d89064a831fca9718019f3b3a8416df1`。

0.11.0 支持双向流的数字和金额展开。`ascendvox_tts-0.11.0-py3-none-any.whl` 为 60,412 字节，SHA-256 为 `1be6a4ac6eb00fbe55c39723cab1abf45f96180e5e30e99087331d392d1ea3da`。

0.12.0 加入 Ogg Opus 流和文件接口。`ascendvox_tts-0.12.0-py3-none-any.whl` 为 64,449 字节，SHA-256 为 `0622d64d859efa912b8bcd9cbc6d73231157a5c6eadbe929da185756215b918c`。

0.12.1 使并行发送文字的线程也能收到音频连接已经报告的限流、超时或传输原因。例如会话数超过上限时，读取端收到 `http_429` 后，发送端继续调用也会得到 `http_429`。不自动重发文字。`ascendvox_tts-0.13.0-py3-none-any.whl` 为 64,464 字节，SHA-256 为 `bbddc4a5de9d92b7860039d3d75e1c4259a5642c982b8996f4ce746e386444df`。
